"""Run the stage-1 tiny policy in the original SimplerEnv on the four standard WidowX tasks.

This is the first version of the simulator client that every later stage reuses. It runs in the
pipeline-check environment (stages/00-set-the-table/pipeline-check: Python 3.10, torch 2.5.0,
SAPIEN 2.2.2, the open-pi-zero authors' SimplerEnv fork, which adds the gripper pose to the
observation), so the policy and the simulator share one process. That environment lacks two
packages the policy code imports, torchvision and pyarrow; `setup.sh --steps overlay` puts them,
and a serif font for the captions, in a folder of their own that the job adds to PYTHONPATH.
The instruction embeddings come from SigLIP 2, which needs a newer transformers than the
simulator's; sim_text.py computes them once in stage 0's environment and this script reads them.

The robot-side conversions copy open-pi-zero's Bridge adapter (src/agent/env_adapter/simpler.py
and src/agent/eval.py at commit c3df7fb), because that model trains on the same Bridge actions:
  image    the 640 x 480 frame of 3rd_view_camera, resized (squashed, not cropped) to 256 x 256
           with cv2 Lanczos interpolation; open-pi-zero resizes the same way, to 224 x 224
  state    obs["agent"]["eef_pos"] = position (3), quaternion w-x-y-z (4), gripper opening (1).
           The rotation is turned into Bridge's top-down frame, R @ DEFAULT_ROT.T, and written
           as sxyz Euler angles. Then the 6 motion numbers are normalised with our stats.json
           exactly as in training (loader.Normaliser.state7); the gripper opening stays raw.
  action   the model's 8 x 7 chunk -> loader.Normaliser.action_inverse (clip to -1 ... 1, then
           the 1st-99th percentile range back to metres and radians; gripper clipped to 0 ... 1)
           -> position change as is, roll-pitch-yaw change to an axis-angle vector, gripper
           +1 (open) if above 0.5, else -1 (closed). No sticky gripper.
  timing   simpler_env.make's prepackaged WidowX setup: 5 control steps a second (500 Hz physics)
  chunks   8 predicted, the first 4 executed, then a new call; no blending (docs/evaluation.md,
           section 2.1; open-pi-zero also executes 4)
  layouts  env.reset(options={"obj_init_options": {"episode_id": i}}) for i = 0 ... 23, the 24
           fixed object layouts of each task, as open-pi-zero's eval does
  success  the task condition at the last step (the step limit: 60, or 120 for the eggplant);
           "ever succeeded" and the first success step are logged too
  noise    the starting noise of each call comes from a generator keyed on (task, layout,
           evaluation seed, call number), the same for every model (evaluation.md, 2.2)

Run with the pipeline-check Python from the repo root (our job script does all of it):
  $PY stages/01-noise-into-motion/policy/sim_eval.py --ckpt outputs/stage1/RUN/final.pt     # 24 layouts x 1 seed
  $PY stages/01-noise-into-motion/policy/sim_eval.py --ckpt ... --full                       # 24 layouts x seeds 0, 1, 2
  $PY stages/01-noise-into-motion/policy/sim_eval.py --ckpt ... --offline-check              # conversions only
  python sim_eval.py --dry-run [--ckpt ...]   # no simulator: a drawn stand-in scene, random weights
                                              # unless --ckpt is given; for a laptop

What it writes, under outputs/stage1/<run id>/sim/<tag>/ (tag: step020000-quick, or -full):
  results.json             per-task success rates, every episode, the settings and versions
  <task>/<name>.mp4        every episode at 5 frames a second (real time), captioned
  <task>/<name>.npz        the raw states, the model's chunks and the executed simulator actions
  share/<task short>.gif   the first episode of each task (layout 0, seed 0), success or not,
                           at twice real speed, about 480 px wide and under 3.9 MB, to post
  share/<task short>.mp4   the same episode as a short MP4 at twice real speed
  page/<task short>.gif    the same clip at 256 px and under 1 MB, for the run page
and into the run page folder (outputs/run-page/runs/<run id>/), for tools/publish_run.sh:
  sim-eval-<tag>.json      results.json without the per-episode details
  samples/stepNNNNNN/sim-*.gif and their "rollouts" entries in samples/index.json
  one "eval" line in metrics.jsonl (split "test")
With --publish it then runs tools/publish_run.sh --force on that folder.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transforms3d.euler import euler2axangle, mat2euler
from transforms3d.quaternions import quat2mat

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "stages" / "00-set-the-table" / "data"))
from common import Paths, normalise_instruction  # noqa: E402
from loader import Normaliser, load_stats  # noqa: E402

import model as M  # noqa: E402

TASKS = ["widowx_spoon_on_towel", "widowx_carrot_on_plate", "widowx_stack_cube", "widowx_put_eggplant_in_basket"]
SHORT = {"widowx_carrot_on_plate": "carrot", "widowx_put_eggplant_in_basket": "eggplant",
         "widowx_spoon_on_towel": "spoon", "widowx_stack_cube": "stack"}
# The registered instruction of each task (ManiSkill2_real2sim put_on_in_scene.py at 91d154b),
# for sim_text.py, which embeds them without the simulator. The run checks them against the env.
INSTRUCTIONS = {"widowx_carrot_on_plate": "put carrot on plate",
                "widowx_put_eggplant_in_basket": "put eggplant into yellow basket",
                "widowx_spoon_on_towel": "put the spoon on the towel",
                "widowx_stack_cube": "stack the green block on the yellow block"}
STEP_LIMIT = {"widowx_put_eggplant_in_basket": 120}   # all others 60
CONTROL_HZ = 5

# Bridge's gripper pose is relative to a top-down pose, not to the robot base. open-pi-zero
# simpler.py:160-162, from bridge_data_robot's widowx_controller.py.
DEFAULT_ROT = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
IMAGE_SIZE = 256
TEXT_CACHE = "text_siglip2_base"          # P7's cache in datasets/bridge_jpeg/meta
TEXT_SIM = "text_siglip2_base_sim.npz"   # sim_text.py's file next to it
RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")

# The open-π1 look (docs/assets/css/site.css): warm paper, dark ink, brown accent, serif type.
PAPER, INK, INK_SOFT = (253, 251, 247), (26, 26, 26), (74, 70, 64)
ACCENT, ACCENT_LIGHT, LINE = (139, 115, 85), (176, 154, 126), (232, 227, 220)
OK_RGB, NO_RGB = (95, 130, 68), (155, 59, 47)
PAGE_GIF_BYTES = 1_000_000     # tools/publish_run.sh leaves out GIFs over 1 MiB
SHARE_GIF_BYTES = 3_900_000

# Only for --dry-run on a machine without the data: made-up percentile ranges of roughly
# Bridge's size, so the conversions have numbers to work with. Never used for a real result.
STANDIN_STATS = {
    "action": {"p01": [-0.03, -0.04, -0.03, -0.08, -0.09, -0.2, 0.0], "p99": [0.03, 0.04, 0.04, 0.08, 0.08, 0.2, 1.0]},
    "state": {"p01": [0.15, -0.2, -0.05, -0.4, -0.4, -1.0, 0.0], "p99": [0.45, 0.2, 0.2, 0.4, 0.4, 1.0, 1.0]},
}


# ---------- Conversions (no simulator needed) ----------
def camera_frame(obs: dict) -> np.ndarray:
    """The WidowX camera image; simpler_env's get_image_from_maniskill2_obs_dict picks the same one."""
    return obs["image"]["3rd_view_camera"]["rgb"]


def resize_frame(frame: np.ndarray) -> np.ndarray:
    """640 x 480 x 3 uint8 -> 256 x 256 x 3 uint8, squashed with Lanczos (open-pi-zero simpler.py:61-65)."""
    return cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LANCZOS4)


def sim_state_raw(eef_pos: np.ndarray) -> np.ndarray:
    """The 7-number Bridge state from the fork's eef_pos (open-pi-zero simpler.py:167-180):
    x, y, z in the robot base frame (metres), roll, pitch, yaw of the pose in Bridge's top-down
    frame (sxyz Euler angles), gripper opening (0 closed ... 1 open)."""
    eef = np.asarray(eef_pos, np.float64)
    rpy = mat2euler(quat2mat(eef[3:7]) @ DEFAULT_ROT.T)    # transforms3d: quaternion w-x-y-z, axes sxyz
    return np.concatenate([eef[:3], rpy, eef[7:8]]).astype(np.float32)


def actions_to_simpler(raw: np.ndarray) -> np.ndarray:
    """Bridge actions in metres and radians [T, 7] -> the simulator's action [T, 7]
    (open-pi-zero simpler.py:128-142 and 182-187): position change as is; the roll-pitch-yaw
    change as an axis-angle vector, which the delta-pose controller reads; gripper +1 open
    if the model's 0 ... 1 output is above 0.5, else -1 closed."""
    out = np.zeros((len(raw), 7), np.float64)
    for i, a in enumerate(np.asarray(raw, np.float64)):
        axis, angle = euler2axangle(a[3], a[4], a[5])
        out[i, :3] = a[:3]
        out[i, 3:6] = np.asarray(axis) * angle
        out[i, 6] = 2.0 * (a[6] > 0.5) - 1.0
    return out


def noise_for(task: str, state_id: int, seed: int, call: int) -> torch.Tensor:
    """Starting noise [1, 8, 7] keyed on (task, layout, evaluation seed, call number)."""
    key = int.from_bytes(hashlib.sha256(f"{task}|{state_id}|{seed}|{call}".encode()).digest()[:8], "little")
    g = torch.Generator().manual_seed(key & ((1 << 63) - 1))
    return torch.randn((1, M.CHUNK, M.ACT_DIM), generator=g)


# ---------- Policy ----------
def find_checkpoint(run_id: str | None, ckpt: str | None) -> Path:
    if ckpt:
        p = Path(ckpt)
        if not p.exists():
            sys.exit(f"checkpoint not found: {ckpt}")
        return p
    run = REPO / "outputs" / "stage1" / (run_id or "")
    for p in (run / "final.pt", run / "ckpt" / "latest.pt"):
        if run_id and p.exists():
            return p
    sys.exit("no checkpoint: pass --ckpt, or --run-id with outputs/stage1/<run id>/final.pt (or ckpt/latest.pt)")


def run_id_from(ckpt: Path) -> str | None:
    """outputs/stage1/<run id>/final.pt or .../<run id>/ckpt/latest.pt -> <run id>."""
    parent = ckpt.resolve().parent
    if parent.name == "ckpt":
        parent = parent.parent
    return parent.name if RUN_ID_RE.match(parent.name) else None


class Policy:
    """The tiny policy with the training-time normalisation. act() takes one resized frame, the
    raw 7-number state and the instruction's text embedding, and returns the normalised chunk
    and the chunk in metres and radians."""

    def __init__(self, ckpt_path: Path | None, paths: Paths, device="cuda", precision="fp32", flow_steps=10,
                 stats: dict | None = None):
        self.device, self.precision, self.flow_steps = device, precision, flow_steps
        self.model = M.TinyPolicy(resnet_weights=None)    # every weight comes from the checkpoint
        if ckpt_path is None:   # --dry-run without a checkpoint: the initial random weights
            self.step, self.ckpt_name = 0, "random weights (dry run)"
        else:
            try:
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            except Exception:  # noqa: BLE001 - a resumable checkpoint holds more than tensors
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.step, self.ckpt_name = int(ck.get("step", 0)), ckpt_path.name
            state = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
            self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()
        self.model.image.to(memory_format=torch.channels_last)
        self.params = sum(p.numel() for p in self.model.parameters())
        self.paths = paths
        if stats is None:
            stats_file = paths.store_meta / "stats.json"
            self.stats_sha256 = hashlib.sha256(stats_file.read_bytes()).hexdigest()
            stats = load_stats(paths)
        else:
            self.stats_sha256 = "stand-in statistics (dry run)"
        self.norm = Normaliser(stats)

    def autocast(self):
        if self.precision == "fp32":
            return torch.autocast(device_type=self.device.split(":")[0], enabled=False)
        return torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16)

    @torch.no_grad()
    def act(self, frame256: np.ndarray, state_raw: np.ndarray, text: np.ndarray, noise: torch.Tensor):
        assert frame256.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and frame256.dtype == np.uint8, frame256.shape
        state = self.norm.state7(state_raw)
        images = torch.from_numpy(np.ascontiguousarray(frame256))[None].to(self.device)
        txt = torch.from_numpy(np.asarray(text, np.float32))[None].to(self.device)
        st = torch.from_numpy(state)[None].to(self.device)
        with self.autocast():
            prefix = self.model.encode(images, txt, st)
            chunk = M.sample_actions(self.model, prefix, noise.to(self.device), steps=self.flow_steps)
        norm_chunk = chunk[0].float().cpu().numpy()
        return norm_chunk, self.norm.action_inverse(norm_chunk), state


def load_text_table(paths: Paths) -> dict:
    """instruction -> (768-number embedding, source). P7's cache first, so instructions that
    occur in Bridge use exactly the vectors the policy trained with; then sim_text.py's file."""
    table = {}
    npy, pqf = paths.store_meta / f"{TEXT_CACHE}.npy", paths.store_meta / f"{TEXT_CACHE}.parquet"
    if npy.exists() and pqf.exists():
        import pyarrow.parquet as pq
        emb = np.load(npy)
        t = pq.read_table(pqf)
        for text, row in zip(t["instruction"].to_pylist(), t["row"].to_pylist()):
            table[text] = (emb[row], "bridge cache (P7)")
    sim = paths.store_meta / TEXT_SIM
    if sim.exists():
        z = np.load(sim)
        sources = z["source"].tolist() if "source" in z.files else ["sim_text.py"] * len(z["emb"])
        for text, vec, src in zip(z["instruction"].tolist(), z["emb"], sources):
            table.setdefault(str(text), (vec, f"sim_text.py ({src})"))
    return table


def text_for(table: dict, instruction: str):
    key = normalise_instruction(instruction)
    if key not in table:
        sys.exit(f"no text embedding for '{key}'. Run: uv run stages/01-noise-into-motion/policy/sim_text.py "
                 f"--extra '{key}'")
    return key, table[key][0].astype(np.float32), table[key][1]


# ---------- Captioned frames, videos and GIFs ----------
_FONTS: dict = {}


def _font_file(italic: bool) -> str | None:
    """Crimson Pro (the site's body font) from OPI_FONT_DIR, set by the job to the overlay's
    fonts/ folder; then serif fonts that are often installed; None means Pillow's own font."""
    names = ["CrimsonPro-Italic[wght].ttf"] if italic else ["CrimsonPro[wght].ttf"]
    cands = [Path(os.environ["OPI_FONT_DIR"]) / n for n in names] if os.environ.get("OPI_FONT_DIR") else []
    try:
        import matplotlib
        cands.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSerif-Italic.ttf" if italic else "DejaVuSerif.ttf"))
    except ImportError:
        pass
    cands += [Path(p) for p in (
        ["/System/Library/Fonts/Supplemental/Georgia Italic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
         "/usr/share/fonts/dejavu/DejaVuSerif-Italic.ttf", "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif-Italic.ttf"]
        if italic else
        ["/System/Library/Fonts/Supplemental/Georgia.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
         "/usr/share/fonts/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf"])]
    return next((str(p) for p in cands if p.exists()), None)


def font(size: int, italic: bool = False):
    key = (size, italic)
    if key not in _FONTS:
        f = _font_file(italic)
        if f:
            _FONTS[key] = ImageFont.truetype(f, size)
        else:
            try:
                _FONTS[key] = ImageFont.load_default(size=size)
            except TypeError:   # Pillow without FreeType
                _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def font_name() -> str:
    f = _font_file(False)
    return Path(f).name if f else "Pillow default"


def compose(frame: np.ndarray, width: int, instruction: str, meta: str, step: int, limit: int,
            result: bool | None) -> np.ndarray:
    """One frame in the open-π1 look: the camera image on warm paper, a thin progress line under
    it, the instruction in italic serif, and a line with the run, the step and, on the last
    frame, the result. The height is a multiple of 16, as H.264 likes."""
    m = max(6, round(width * 0.03))
    iw = width - 2 * m
    ih = round(frame.shape[0] * iw / frame.shape[1])
    s1, s2 = max(13, round(width / 24)), max(10, round(width / 36))
    cap = round(m * 0.9 + 4 + s1 * 1.3 + s2 * 1.4 + m * 0.8)
    height = -(-(m + ih + cap) // 16) * 16
    out = Image.new("RGB", (width, height), PAPER)
    out.paste(Image.fromarray(frame).resize((iw, ih), Image.LANCZOS), (m, m))
    d = ImageDraw.Draw(out)
    d.rectangle([m - 1, m - 1, m + iw, m + ih], outline=LINE)
    y = m + ih + max(3, m // 2)
    d.line([m, y, m + iw, y], fill=LINE, width=2)
    d.line([m, y, m + round(iw * min(1.0, step / max(1, limit))), y], fill=ACCENT_LIGHT, width=2)
    y += 4 + round(m * 0.3)
    d.text((m, y), f"“{instruction}”", fill=INK, font=font(s1, italic=True))
    y += round(s1 * 1.3)
    d.text((m, y), meta, fill=ACCENT, font=font(s2))
    if result is None:
        d.text((m + iw, y), f"step {step} of {limit}", fill=INK_SOFT, font=font(s2), anchor="ra")
    else:
        d.text((m + iw, y), "success" if result else "failure", fill=OK_RGB if result else NO_RGB,
               font=font(s2, italic=True), anchor="ra")
    return np.asarray(out)


def episode_frames(frames, rec, meta, width):
    """Caption every frame; the result shows on the last one only."""
    n = len(frames) - 1
    return [compose(f, width, rec["instruction"], meta, k, rec["step_limit"],
                    rec["success_final"] if k == n else None) for k, f in enumerate(frames)]


def write_mp4(frames, path: Path, fps=CONTROL_HZ):
    import imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, pixelformat="yuv420p",
                           macro_block_size=16, ffmpeg_log_level="error", ffmpeg_params=["-threads", "1"])
    for f in frames:
        w.append_data(f)
    w.close()


def write_gif(frames, path: Path, max_bytes: int, speed: float = 2.0):
    """A looping GIF with one shared palette (so unchanged pixels stay unchanged between frames
    and compress well; Pillow then stores only the part of each frame that changed). Plays at
    `speed` times real time and holds the last frame for 2 seconds. Keeps every k-th frame,
    raising k (and each frame's duration with it) up to 4 until the file fits in max_bytes.
    Returns (k, bytes), or (None, bytes) if it never fits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pal_src = Image.fromarray(np.concatenate([frames[0], frames[len(frames) // 2], frames[-1]], 0))
    palette = pal_src.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    frame_ms = 1000 / CONTROL_HZ / speed
    size = 0
    for stride in range(1, 5):
        idx = list(range(0, len(frames), stride))
        if idx[-1] != len(frames) - 1:
            idx.append(len(frames) - 1)       # always end on the last frame, which shows the result
        ims = [Image.fromarray(frames[i]).quantize(palette=palette, dither=Image.Dither.NONE) for i in idx]
        durations = [round(frame_ms * (b - a)) for a, b in zip(idx, idx[1:])] + [2000]
        buf = io.BytesIO()
        ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:], duration=durations, loop=0,
                    optimize=False, disposal=1)
        size = buf.tell()
        if size <= max_bytes:
            path.write_bytes(buf.getvalue())
            return stride, size
    return None, size


def fit_gif(frames, rec, meta, path: Path, widths, max_bytes):
    """The widest of `widths` whose GIF fits in max_bytes. Returns (width, stride, bytes) or None."""
    for w in widths:
        stride, size = write_gif(episode_frames(frames, rec, meta, w), path, max_bytes)
        if stride:
            return w, stride, size
    return None


# ---------- Run page ----------
ENSEMBLE_KEYS = ("ensemble", "query_every", "alpha", "ensemble_horizon", "vote_tau", "gripper_rule")
# Stage 2's other inference-only options and their defaults; a line without one ran the default.
OPTION_DEFAULTS = {"noise": "fresh", "gripper_hysteresis": None, "center_crop": 1.0, "max_steps": None, "best_of": 1}


def set_options(d: dict) -> dict:
    """The inference options of a summary or an eval line that are not at their default."""
    return {k: d[k] for k, v in OPTION_DEFAULTS.items() if d.get(k, v) != v}


def same_ensemble(a: dict, b: dict) -> bool:
    """Whether two eval lines ran the same test-time ensemble and the same inference options."""
    if set_options(a) != set_options(b):
        return False
    if a.get("ensemble", "none") == "none" and b.get("ensemble", "none") == "none":
        return True
    return all(a.get(k) == b.get(k) for k in ENSEMBLE_KEYS)


def add_clips(run_dir: Path, step: int, clips: list):
    """The GIFs into samples/stepNNNNNN/, with entries under that checkpoint's "rollouts"."""
    folder = run_dir / "samples" / f"step{step:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    rollouts = []
    for c in clips:
        name = f"sim-{SHORT[c['task']]}.gif"
        shutil.copyfile(c["page_gif"], folder / name)
        rollouts.append({"gif": f"{folder.name}/{name}", "task": c["instruction"], "success": c["success"], "split": "test"})
    idx_path = run_dir / "samples" / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"checkpoints": []}
    cps = idx.setdefault("checkpoints", [])
    cp = next((c for c in cps if c.get("step") == step), None)
    if cp is None:
        cp = {"step": step, "examples": [], "rollouts": []}
        cps.append(cp)
        cps.sort(key=lambda c: c["step"])
    cp["rollouts"] = rollouts
    _write_json(idx_path, idx)


def update_run_page(run_dir: Path, step: int, summary: dict, clips: list, tag: str):
    """Copy the clips and the summary into the run folder (tools/RUN_FORMAT.md): the GIFs into
    samples/stepNNNNNN/ with entries under that checkpoint's "rollouts", the summary as
    sim-eval-<tag>.json, and one "eval" line in metrics.jsonl. A run with a test-time ensemble
    or another inference option (stage 2's --ensemble, --noise, ...) adds its summary and its own
    line, and leaves the step's clips alone."""
    if summary.get("ensemble", "none") == "none" and not set_options(summary):
        add_clips(run_dir, step, clips)
    _write_json(run_dir / f"sim-eval-{tag}.json", summary)

    line = {"step": step, "time": _iso_now(),
            "eval": {"split": "test", "success": summary["mean_success"], "episodes": summary["episodes_total"],
                     "tasks": {t["instruction"]: t["success"] for t in summary["tasks"].values()},
                     "sim": summary["sim"], "protocol": summary["protocol_name"]}}
    if summary.get("ensemble", "none") != "none":     # stage 2's sim_client.py --ensemble: test-time blending
        line["eval"].update({k: summary.get(k) for k in ENSEMBLE_KEYS})
    line["eval"].update(set_options(summary))
    mf = run_dir / "metrics.jsonl"
    keep = []
    if mf.exists():
        for raw in mf.read_text().splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            ev = row.get("eval") or {}
            if (row.get("step") == step and ev.get("sim") == line["eval"]["sim"] and ev.get("protocol") == line["eval"]["protocol"]
                    and same_ensemble(ev, line["eval"])):
                continue   # an earlier run of the same evaluation: replace it
            keep.append(raw)
    keep.append(json.dumps(line))
    tmp = mf.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(l + "\n" for l in keep))
    os.replace(tmp, mf)


def publish(run_dir: Path):
    """tools/publish_run.sh --force on the run folder. A failed publish only warns."""
    if not os.environ.get("OPI_LEAK_PATTERNS"):
        print("publish skipped: OPI_LEAK_PATTERNS is not set", flush=True)
        return
    try:
        r = subprocess.run(["bash", str(REPO / "tools" / "publish_run.sh"), "--force", "-v", str(run_dir)],
                           capture_output=True, text=True, timeout=600)
        print(f"publish_run.sh exit {r.returncode}{': ' + r.stderr.strip()[-400:] if r.stderr.strip() else ''}", flush=True)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"publish_run.sh failed to run: {type(e).__name__}", flush=True)


def _write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _iso_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def card_label(device: str) -> str:
    if device.startswith("cuda") and torch.cuda.is_available():
        return f"{round(torch.cuda.get_device_properties(0).total_memory / 2**30)} GB card"
    return "laptop (test run)" if device in ("cpu", "mps") else device


# ---------- A drawn stand-in for the simulator (--dry-run) ----------
class FakeEnv:
    """SimplerEnv's interface with no physics, for a laptop: a table seen from above, a target
    ring, and a gripper marker that follows the commanded position changes (its size shows the
    height, its shape the gripper). Success means the marker is within 3 cm of the target. It
    tests the episode loop, the conversions, the clips and the files, not the policy."""

    robot_uid = "widowx_standin"

    def __init__(self, task: str):
        from transforms3d.quaternions import mat2quat
        self._mat2quat = mat2quat
        self.task = task
        self.spec = SimpleNamespace(max_episode_steps=STEP_LIMIT.get(task, 60), id=f"standin-{task}")
        self.unwrapped = SimpleNamespace(control_mode="stand-in: position follows the action", control_freq=CONTROL_HZ)

    def get_language_instruction(self):
        return INSTRUCTIONS[self.task]

    def reset(self, seed=None, options=None):
        eid = int(((options or {}).get("obj_init_options") or {}).get("episode_id", 0))
        rng = np.random.default_rng(1000 + eid)
        self.pos = np.array([0.30, 0.0, 0.10]) + rng.uniform(-0.03, 0.03, 3)
        self.rot = DEFAULT_ROT.copy()       # pointing straight down: roll, pitch, yaw 0 in Bridge's frame
        self.grip = 1.0
        self.target = np.array([0.30, 0.0]) + rng.uniform(-0.1, 0.1, 2)
        self.t, self.trail = 0, [self.pos.copy()]
        return self._obs(), {"episode_id": eid, "stand_in": True}

    def step(self, action):
        from transforms3d.axangles import axangle2mat
        a = np.asarray(action, np.float64)
        self.pos = np.clip(self.pos + a[:3], [0.1, -0.25, 0.0], [0.5, 0.25, 0.3])
        ang = float(np.linalg.norm(a[3:6]))
        if ang > 1e-9:
            self.rot = axangle2mat(a[3:6] / ang, ang) @ self.rot
        self.grip = 1.0 if a[6] > 0 else 0.0
        self.t += 1
        self.trail.append(self.pos.copy())
        success = bool(np.linalg.norm(self.pos[:2] - self.target) < 0.03)
        truncated = self.t >= self.spec.max_episode_steps
        return self._obs(), 0.0, success, truncated, {"success": success, "episode_stats": {"near_target": success}}

    def _px(self, p):
        return int(320 + p[1] / 0.25 * 300), int(470 - (p[0] - 0.1) / 0.4 * 460)

    def _obs(self):
        img = np.full((480, 640, 3), (214, 202, 182), np.uint8)
        for k in range(0, 640, 40):
            cv2.line(img, (k, 0), (k, 479), (204, 192, 172), 1)
        for k in range(0, 480, 40):
            cv2.line(img, (0, k), (639, k), (204, 192, 172), 1)
        cv2.circle(img, self._px(self.target), 18, (95, 130, 68), 3)
        for a, b in zip(self.trail, self.trail[1:]):
            cv2.line(img, self._px(a), self._px(b), (139, 115, 85), 2)
        r = int(8 + self.pos[2] * 60)
        c = self._px(self.pos)
        if self.grip > 0.5:
            cv2.circle(img, c, r, (40, 38, 34), 2)
        else:
            cv2.circle(img, c, r, (40, 38, 34), -1)
        cv2.putText(img, "simulator stand-in (dry run)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 80, 70), 1, cv2.LINE_AA)
        eef = np.concatenate([self.pos, self._mat2quat(self.rot), [self.grip]]).astype(np.float32)
        return {"image": {"3rd_view_camera": {"rgb": img}}, "agent": {"eef_pos": eef}}

    def close(self):
        pass


# ---------- The episode loop ----------
def run_episode(env, policy, text_table, task, state_id, seed, act_steps):
    obs, reset_info = env.reset(options={"obj_init_options": {"episode_id": state_id}})
    instruction, text, text_src = text_for(text_table, env.get_language_instruction())
    limit = env.spec.max_episode_steps
    frames = [camera_frame(obs)]
    states, chunks, sim_actions, ever, first, step, call = [], [], [], False, None, 0, 0
    t_policy, done, terminated, info = 0.0, False, False, {}
    while not done:
        raw_state = sim_state_raw(obs["agent"]["eef_pos"])
        t0 = time.time()
        _, raw_chunk, _ = policy.act(resize_frame(frames[-1]), raw_state, text, noise_for(task, state_id, seed, call))
        t_policy += time.time() - t0
        env_actions = actions_to_simpler(raw_chunk)
        states.append(raw_state)
        chunks.append(raw_chunk)
        call += 1
        for a in env_actions[:act_steps]:
            obs, _, terminated, truncated, info = env.step(a)
            step += 1
            sim_actions.append(a)
            frames.append(camera_frame(obs))
            if info.get("success") and not ever:
                ever, first = True, step
            if truncated:
                done = True
                break
        # The instruction can change in multi-step tasks (not in these four); follow it like open-pi-zero.
        new = normalise_instruction(env.get_language_instruction())
        if new != instruction:
            instruction, text, text_src = text_for(text_table, new)
    stats = {k: bool(v) for k, v in (info.get("episode_stats") or {}).items()}
    rec = dict(task=task, instruction=instruction, state_id=state_id, eval_seed=seed,
               success_final=bool(terminated), success_ever=ever, first_success_step=first,
               exec_steps=step, step_limit=limit, policy_calls=call, text_source=text_src,
               episode_stats=stats, state0_raw=np.round(states[0], 5).tolist(),
               state0_clipped_dims=int(np.sum(np.abs(policy.norm.state7(states[0])[:6]) >= 1.0)),
               policy_seconds=round(t_policy, 2))
    traj = dict(states_raw=np.stack(states), chunks_raw=np.stack(chunks), sim_actions=np.stack(sim_actions))
    return rec, frames, traj


def versions(device) -> dict:
    from importlib.metadata import PackageNotFoundError, version
    # Three-part versions only: the publisher's leak scan reads a four-part one (opencv-python's
    # 4.11.0.86) as an IP address and refuses to publish.
    out = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
           "opencv": cv2.__version__}
    for pkg in ("sapien", "torchvision", "transforms3d", "pillow"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    if device.startswith("cuda") and torch.cuda.is_available():
        out["cuda"] = torch.version.cuda
    for k in ("SIMPLER_COMMIT", "MS2_COMMIT", "OPZ_COMMIT"):
        if os.environ.get(k):
            out[k.lower()] = os.environ[k]
    return out


def run_sim(args):
    t_start = time.time()
    paths = Paths(args.data_root)
    stats = None
    if args.dry_run:
        make_env = FakeEnv
        if not (paths.store_meta / "stats.json").exists():
            print("dry run: no stats.json in the data root; using made-up stand-in statistics", flush=True)
            stats = STANDIN_STATS
    else:
        import simpler_env
        make_env = simpler_env.make
    ckpt = None if (args.dry_run and not args.ckpt) else find_checkpoint(args.run_id, args.ckpt)
    if args.run_id is None:
        args.run_id = (run_id_from(ckpt) if ckpt else None) or ("s1-sim-dry-run" if args.dry_run else None)
    if not args.run_id or not RUN_ID_RE.match(args.run_id):
        sys.exit(f"cannot tell the run id from {ckpt}; pass --run-id (lowercase letters, digits and dashes)")
    if args.dry_run:
        torch.manual_seed(0)   # the same random weights every dry run
    policy = Policy(ckpt, paths, args.device, args.precision, args.flow_steps, stats=stats)
    text_table = load_text_table(paths)
    for task in args.tasks:   # fail early, before any simulator work, if an embedding is missing
        text_for(text_table, INSTRUCTIONS[task])
    tag = f"step{policy.step:06d}-{'full' if args.full else 'quick'}" + ("-dry-run" if args.dry_run else "")
    out = Path(args.out or REPO / "outputs" / "stage1" / args.run_id / "sim" / tag)
    out.mkdir(parents=True, exist_ok=True)
    states = list(range(args.state_start, args.state_start + args.states))
    sim_name = "drawn stand-in, not a simulator (dry run)" if args.dry_run else "original SimplerEnv"
    ck = f"{policy.step / 1000:g}k" if policy.step >= 1000 else str(policy.step)
    meta = f"open-π1 · stage 1 · ckpt {ck} · layout {{sid}}" + (" · stand-in" if args.dry_run else "")
    print(f"== sim eval | run {args.run_id} | {policy.ckpt_name} step {policy.step} | {args.device} {args.precision} | "
          f"{len(args.tasks)} tasks x {len(states)} layouts x seeds {args.seeds} | act {args.act_steps} of {M.CHUNK} | "
          f"{args.flow_steps} flow steps | {sim_name} | caption font {font_name()} | out {out}", flush=True)

    episodes, clips, task_meta = [], [], {}
    for task in args.tasks:
        env = make_env(task)
        uw = env.unwrapped
        task_meta[task] = dict(step_limit=env.spec.max_episode_steps, control_mode=getattr(uw, "control_mode", None),
                               control_freq=getattr(uw, "control_freq", getattr(uw, "_control_freq", None)),
                               sim_freq=getattr(uw, "sim_freq", getattr(uw, "_sim_freq", None)))
        if env.spec.max_episode_steps != STEP_LIMIT.get(task, 60):
            print(f"warning: {task} has a step limit of {env.spec.max_episode_steps}, "
                  f"not the standard {STEP_LIMIT.get(task, 60)}", flush=True)
        for seed in args.seeds:
            for sid in states:
                t0 = time.time()
                rec, frames, traj = run_episode(env, policy, text_table, task, sid, seed, args.act_steps)
                if rec["instruction"] != INSTRUCTIONS[task]:
                    print(f"warning: {task} instruction is '{rec['instruction']}', expected '{INSTRUCTIONS[task]}'", flush=True)
                name = f"{SHORT[task]}-s{sid:02d}-seed{seed}-{'ok' if rec['success_final'] else 'fail'}"
                m = meta.format(sid=sid)
                (out / task).mkdir(parents=True, exist_ok=True)
                if args.videos == "all":
                    write_mp4(episode_frames(frames, rec, m, 640), out / task / f"{name}.mp4")
                    rec["video"] = f"{task}/{name}.mp4"
                np.savez_compressed(out / task / f"{name}.npz", **traj)
                if not any(c["task"] == task for c in clips):   # the first episode of the task, whatever its result
                    clips.append(make_clips(frames, rec, m, out, task, args))
                rec["seconds"] = round(time.time() - t0, 1)
                episodes.append(rec)
                print(f"{task} layout {sid:2d} seed {seed}: {'SUCCESS' if rec['success_final'] else 'fail'} "
                      f"(ever {rec['success_ever']}, first {rec['first_success_step']}) | {rec['exec_steps']} steps, "
                      f"{rec['policy_calls']} calls, policy {rec['policy_seconds']} s, total {rec['seconds']} s", flush=True)
        env.close()

    summary = summarise(args, policy, episodes, task_meta, clips, tag, sim_name, time.time() - t_start)
    _write_json(out / "results.json", dict(summary, episodes=episodes))
    print("== success at the last step: " + ", ".join(f"{SHORT[t]} {v['success']:.3f}" for t, v in summary["tasks"].items())
          + f" | mean {summary['mean_success']:.3f} | {summary['wall_seconds'] / 60:.1f} min | {out / 'results.json'}", flush=True)
    for c in clips:
        print(f"clip {SHORT[c['task']]}: share {c['share_gif']} ({c['share_bytes'] / 1e6:.2f} MB, {c['share_width']} px, "
              f"every {c['share_stride']}. frame), {c['share_mp4']}; page {c['page_bytes'] / 1e6:.2f} MB", flush=True)

    if args.no_page:
        return
    run_dir = Path(args.page_out or REPO / "outputs" / "run-page") / "runs" / args.run_id
    if not (run_dir / "run.json").exists():
        print(f"note: no run page folder at {run_dir}; the clips stay in {out}", flush=True)
        return
    update_run_page(run_dir, policy.step, summary, [c for c in clips if c.get("page_gif")], tag)
    print(f"run page updated: {sum(1 for c in clips if c.get('page_gif'))} clips, sim-eval-{tag}.json, "
          f"one eval line in metrics.jsonl", flush=True)
    if args.publish:
        publish(run_dir)


def make_clips(frames, rec, meta, out: Path, task: str, args) -> dict:
    """The shareable GIF and MP4 and the run page GIF of one episode."""
    short = SHORT[task]
    c = dict(task=task, instruction=rec["instruction"], success=rec["success_final"], layout=rec["state_id"],
             seed=rec["eval_seed"])
    share = out / "share" / f"{short}.gif"
    got = fit_gif(frames, rec, meta, share, (480, 400, 320, 256), args.max_gif_kb * 1000)
    if got:
        c.update(share_gif=share, share_width=got[0], share_stride=got[1], share_bytes=got[2])
    else:
        print(f"warning: the shareable GIF of {short} stays over {args.max_gif_kb} KB; skipped", flush=True)
        c.update(share_gif=None, share_width=None, share_stride=None, share_bytes=0)
    if args.videos != "none":
        c["share_mp4"] = out / "share" / f"{short}.mp4"
        write_mp4(episode_frames(frames, rec, meta, 640), c["share_mp4"], fps=2 * CONTROL_HZ)
    else:
        c["share_mp4"] = None
    page = out / "page" / f"{short}.gif"
    got = fit_gif(frames, rec, meta, page, (256, 224, 192), PAGE_GIF_BYTES)
    c.update(page_gif=page if got else None, page_bytes=got[2] if got else 0)
    if not got:
        print(f"warning: the run page GIF of {short} stays over 1 MB; left off the page", flush=True)
    return c


def summarise(args, policy, episodes, task_meta, clips, tag, sim_name, wall):
    tasks = {}
    for task in args.tasks:
        eps = [e for e in episodes if e["task"] == task]
        if not eps:
            continue
        per_state = {}
        for e in eps:
            per_state.setdefault(str(e["state_id"]), []).append(int(e["success_final"]))
        tasks[task] = dict(instruction=eps[0]["instruction"], episodes=len(eps),
                           success=round(float(np.mean([e["success_final"] for e in eps])), 4),
                           success_ever=round(float(np.mean([e["success_ever"] for e in eps])), 4),
                           successes=int(sum(e["success_final"] for e in eps)),
                           per_layout=per_state, text_source=eps[0]["text_source"], **task_meta[task])
    mean = round(float(np.mean([t["success"] for t in tasks.values()])), 4) if tasks else 0.0
    return dict(
        run_id=args.run_id, tag=tag, sim=sim_name, protocol_name="full" if args.full else "quick", finished=_iso_now(), wall_seconds=round(wall, 1),
        card=card_label(args.device),
        checkpoint=dict(file=policy.ckpt_name, step=policy.step, params=policy.params),
        mean_success=mean, episodes_total=len(episodes), tasks=tasks,
        protocol=dict(
            sim=("a drawn stand-in with SimplerEnv's interface and no physics" if args.dry_run else
                 "original SimplerEnv (open-pi-zero authors' fork, ManiSkill2_real2sim on SAPIEN 2)"),
            layouts=f"episode_id {args.state_start} to {args.state_start + args.states - 1} of simpler_env.make(task)",
            eval_seeds=args.seeds, success_rule="task condition at the last step; ever-succeeded also logged",
            step_limit="60, eggplant 120 (the simulator's registered limits)",
            control=f"{CONTROL_HZ} actions a second", chunk=M.CHUNK, executed_per_chunk=args.act_steps,
            blending="none", flow_steps=args.flow_steps, precision=args.precision,
            noise="torch.randn from a generator seeded by sha256(task|layout|seed|call)",
            image="3rd_view_camera 640x480 -> 256x256, cv2 Lanczos, squashed; no augmentation",
            state="eef_pos -> xyz, sxyz Euler of R @ DEFAULT_ROT.T, gripper opening; first 6 normalised with stats.json p01/p99",
            action="action_inverse (p01/p99), roll-pitch-yaw -> axis-angle, gripper > 0.5 -> +1 open else -1",
            stats_json_sha256=policy.stats_sha256),
        clips=[dict(task=c["task"], layout=c["layout"], seed=c["seed"], success=c["success"],
                    gif=c["share_gif"].name if c["share_gif"] else None, gif_bytes=c["share_bytes"],
                    gif_width=c["share_width"], gif_frame_stride=c["share_stride"],
                    mp4=c["share_mp4"].name if c["share_mp4"] else None, page_gif_bytes=c["page_bytes"],
                    speed="2x real time", pick=c.get("pick", "first")) for c in clips],
        versions=versions(args.device),
    )


# ---------- Offline check (no simulator) ----------
def offline_check(args):
    """Everything up to the simulator: the checkpoint, stats and text embeddings load; a fake
    640 x 480 frame and a fake state go through the exact preprocessing and one policy call; the
    state conversion inverts a Bridge pose; and recorded Bridge chunks go through
    normalise -> inverse -> simulator conversion."""
    paths = Paths(args.data_root)
    policy = Policy(find_checkpoint(args.run_id, args.ckpt), paths, args.device, args.precision, args.flow_steps)
    print(f"checkpoint {policy.ckpt_name}, step {policy.step}, {policy.params:,} parameters, {args.device} {args.precision}")
    table = load_text_table(paths)
    for task in args.tasks:
        key = normalise_instruction(INSTRUCTIONS[task])
        src = table[key][1] if key in table else "MISSING (run sim_text.py)"
        print(f"text '{key}': {src}")
    check_conversions(policy, table, args.tasks[0])

    # Recorded Bridge chunks: normalise -> inverse -> simulator.
    try:
        from loader import BridgeFrames
        ds = BridgeFrames("val", root=args.data_root, normalise=False)
    except Exception as e:  # noqa: BLE001
        print(f"recorded chunks: skipped ({type(e).__name__}: {e})")
        return
    pick = np.linspace(0, len(ds) - 1, 400).astype(int)
    raw = np.stack([ds[i]["actions"] for i in pick])            # [n, 8, 7], dataset units
    there = policy.norm.action_inverse(policy.norm.action(raw))
    simacts = np.stack([actions_to_simpler(c) for c in there])
    inside = np.all((raw[..., :6] >= policy.norm.a_lo) & (raw[..., :6] <= policy.norm.a_hi), -1)
    err = np.abs(there - raw)[inside].max()
    step_len = np.linalg.norm(simacts[..., :3], axis=-1)
    rot_len = np.linalg.norm(simacts[..., 3:6], axis=-1)
    print(f"recorded chunks: {len(pick)} chunks from the val split ({inside.mean() * 100:.1f}% of steps inside p01-p99)")
    print(f"  round trip error inside the range: {err:.1e}")
    print(f"  position change per step: median {np.median(step_len) * 100:.2f} cm, 95th pct {np.percentile(step_len, 95) * 100:.2f} cm, "
          f"max {step_len.max() * 100:.2f} cm")
    print(f"  rotation change per step: median {np.degrees(np.median(rot_len)):.2f} deg, max {np.degrees(rot_len.max()):.2f} deg")
    grip = simacts[..., 6]
    agree = np.mean((grip > 0) == (raw[..., 6] > 0.5))
    print(f"  gripper: values {sorted(set(grip.ravel().tolist()))}, open share {np.mean(grip > 0):.2f}, agrees with the recording {agree:.3f}")
    small_rot = np.abs(there[..., 3:6]).max(-1) < 0.1
    d = np.abs(simacts[..., 3:6] - there[..., 3:6])[small_rot].max()
    print(f"  axis-angle vs roll-pitch-yaw for rotations under 0.1 rad: max difference {d:.1e} rad")


def check_conversions(policy, table, task):
    """A fake frame and pose through the exact preprocessing, one policy call and the action
    conversion, with checks that fail loudly."""
    from transforms3d.euler import euler2mat
    from transforms3d.quaternions import mat2quat
    np.set_printoptions(precision=4, suppress=True, linewidth=150)

    # 1. Image path.
    fake = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    small = resize_frame(fake)
    x = M.prepare_image(torch.from_numpy(small)[None])
    assert small.shape == (256, 256, 3) and small.dtype == np.uint8 and tuple(x.shape) == (1, 3, 256, 256)
    print(f"image: {fake.shape} -> {small.shape} {small.dtype}; model input {tuple(x.shape)}, "
          f"range {x.min().item():.2f} ... {x.max().item():.2f}")

    # 2. State path: a Bridge pose written the way the simulator reports it, and back.
    bridge_state = np.array([0.30, 0.02, 0.07, 0.05, -0.10, 0.20, 1.0])
    eef = np.concatenate([bridge_state[:3], mat2quat(euler2mat(*bridge_state[3:6]) @ DEFAULT_ROT), bridge_state[6:]])
    back = sim_state_raw(eef)
    assert np.abs(back - bridge_state).max() < 1e-5, "state conversion does not invert"
    print(f"state: Bridge {np.round(bridge_state, 4).tolist()} -> eef_pos -> {np.round(back, 4).tolist()} "
          f"(max error {np.abs(back - bridge_state).max():.1e})")
    top_down = sim_state_raw(np.concatenate([[0.3, 0.0, 0.1], mat2quat(DEFAULT_ROT), [1.0]]))
    assert np.abs(top_down[3:6]).max() < 1e-6
    print(f"state: a gripper pointing straight down (R = DEFAULT_ROT) reads roll, pitch, yaw = {np.round(top_down[3:6], 4).tolist()}")

    # 3. One policy call on the fake frame, then the action conversion.
    key = normalise_instruction(INSTRUCTIONS[task])
    text = table[key][0] if key in table else np.zeros(M.TEXT_DIM, np.float32)
    t0 = time.time()
    norm_chunk, raw_chunk, state_n = policy.act(small, back, text, noise_for(task, 0, 0, 0))
    dt = time.time() - t0
    sim = actions_to_simpler(raw_chunk)
    assert norm_chunk.shape == (8, 7) and sim.shape == (8, 7) and np.isfinite(sim).all()
    assert set(np.unique(sim[:, 6])) <= {-1.0, 1.0}
    assert np.all(raw_chunk[:, :6] >= policy.norm.a_lo - 1e-6) and np.all(raw_chunk[:, :6] <= policy.norm.a_hi + 1e-6)
    print(f"policy call: {dt * 1000:.0f} ms (first call); normalised state {state_n}")
    print(f"  model chunk {norm_chunk.shape}, range {norm_chunk.min():.3f} ... {norm_chunk.max():.3f}")
    print(f"  in metres and radians (first 2 steps):\n{raw_chunk[:2]}")
    print(f"  simulator actions (first 2 steps):\n{sim[:2]}")

    # 4. Known actions: a pure yaw turn, a small mixed turn, and the gripper threshold.
    known = np.array([[0.01, -0.02, 0.0, 0.0, 0.0, 0.1, 0.9], [0, 0, 0, 0.02, -0.03, 0.05, 0.5]])
    ks = actions_to_simpler(known)
    assert np.allclose(ks[0, :6], [0.01, -0.02, 0, 0, 0, 0.1]) and ks[0, 6] == 1.0 and ks[1, 6] == -1.0
    assert np.abs(ks[1, 3:6] - known[1, 3:6]).max() < 2e-3
    print(f"known actions -> simulator: {ks.tolist()}")
    a = noise_for("t", 0, 0, 0)
    assert torch.equal(a, noise_for("t", 0, 0, 0)) and not torch.equal(a, noise_for("t", 0, 0, 1)), "noise keying"
    print("conversion checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=None, help="a final.pt or ckpt/latest.pt (the run id comes from its folder)")
    ap.add_argument("--run-id", default=None, help="default: the checkpoint's run folder name")
    ap.add_argument("--data-root", default=None, help="default $OPI_DATA, else open-pi-data in the home folder")
    ap.add_argument("--out", default=None, help="default outputs/stage1/<run id>/sim/<tag>")
    ap.add_argument("--page-out", default=None, help="run page folder (default outputs/run-page)")
    ap.add_argument("--no-page", action="store_true", help="do not touch the run page folder")
    ap.add_argument("--publish", action="store_true", help="run tools/publish_run.sh --force on the run folder at the end")
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--episodes", "--states", dest="states", type=int, default=24,
                    help="episodes (object layouts) per task and seed, default the standard 24")
    ap.add_argument("--state-start", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="evaluation seeds (they key the policy's noise)")
    ap.add_argument("--full", action="store_true", help="the full protocol of docs/evaluation.md: 24 layouts x seeds 0, 1, 2")
    ap.add_argument("--act-steps", type=int, default=4, help="actions executed per chunk of 8")
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--videos", default="all", choices=["all", "share", "none"],
                    help="MP4s of every episode, of the shared clip only, or none (GIFs are always made)")
    ap.add_argument("--max-gif-kb", type=int, default=SHARE_GIF_BYTES // 1000, help="size cap of the shareable GIFs")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    ap.add_argument("--offline-check", action="store_true", help="check the conversions without the simulator")
    ap.add_argument("--dry-run", action="store_true",
                    help="a drawn stand-in instead of the simulator, random weights unless --ckpt; for a laptop")
    args = ap.parse_args()
    if args.full:
        args.states, args.state_start, args.seeds = 24, 0, [0, 1, 2]
    torch.set_num_threads(max(1, args.threads))
    cv2.setNumThreads(1)
    if args.offline_check:
        offline_check(args)
        return
    if args.dry_run:
        paths = Paths(args.data_root)
        stats = None if (paths.store_meta / "stats.json").exists() else STANDIN_STATS
        ckpt = Path(args.ckpt) if args.ckpt else None
        torch.manual_seed(0)
        policy = Policy(ckpt, paths, args.device, args.precision, args.flow_steps, stats=stats)
        print(f"== dry run: {policy.ckpt_name}, step {policy.step}, {policy.params:,} parameters | "
              f"torch {torch.__version__} | stats {'stand-in' if stats else 'stats.json'}", flush=True)
        check_conversions(policy, load_text_table(paths), args.tasks[0])
    run_sim(args)


if __name__ == "__main__":
    main()
