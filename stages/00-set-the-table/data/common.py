"""Shared pieces of the stage-0 data pipeline: where files live, pinned versions, and small helpers.

Every step script in this folder imports this module. It needs only the Python standard library
(numpy and Pillow are imported inside the few functions that use them), so every step can use it.

The data root is the folder named by the environment variable OPI_DATA (default ~/open-pi-data).
docs/data.md calls it $DATA_ROOT. Every path below is relative to it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

# ---------- Pinned versions ----------
# The commit of each Hugging Face repository that the pipeline downloads (read from the Hub API on
# 20 December 2026). Pinning them means a rerun months later sees the same files.
REVISIONS = {
    "IPEC-COMMUNITY/bridge_orig_lerobot": "0e9d76d07e9df3ea3eba257b2520d4913833fad2",
    "Embodied-CoT/embodied_features_bridge": "854ee59c7c76868d63fac37c33e0f031ed678014",
    "Embodied-CoT/steering_features_bridge": "094f1f7259148e03619e73b45d7dff54995e7003",
    "Qwen/Qwen3-1.7B-Base": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
    "Qwen/Qwen3-4B-Base": "906bfd4b4dc7f14ee4320094d8b41684abff8539",     # run v2; read 23 December 2026
    "ibm-granite/granite-4.0-1b-base": "15148e99f8ca689325e2067ba282b23dec6670c7",   # read 20 December 2026
    "google/siglip2-large-patch16-256": "787800c8990e6f058423089178e718139608408c",
    "google/siglip2-base-patch16-256": "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
    "physical-intelligence/fast": "ec4d7aa71691cac0b8bed6942be45684db2110f4",
    "google/owlv2-base-patch16-ensemble": "cfd3195ba4ea9592eec887ded089f4c08eff231d",   # P12 verify; read 20 December 2026
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": "0fad780a534b6463e45facd96134c9f345acfa5b",     # P8, subfolder vae; read 21 December 2026
    # P12 varied robot scenes (group F, R18-R20); read 21 December 2026
    "wentao-yuan/robopoint-data": "7b06a4831afe7d5d46f19db0f0042ab4f58388e8",
    "JingkunAn/RefSpatial": "519a6fd43aee2d0ed1366776e50f9456d212f94f",
    "Embodied-CoT/embodied_features_and_demos_libero": "52e8a9caf92b81d665af679fac760f7740e3e3aa",
}
# Size of the ECoT label file in bytes, as the Hub listed it on 20 December 2026, and its SHA-256.
ECOT_FILE = "embodied_features_bridge.json"
ECOT_BYTES = 1_402_179_594
ECOT_SHA256 = "5b4da720513e552984c60436e1959561359004a3e47f4ac7ef5af1d7fbf6c8c5"
STEERING_FILES = ["traj_idx_key_map.json", "step_to_subtask_dict.json",
                  "subtask_level_commands.json", "rationales.json"]

# ---------- Facts about the IPEC copy of Bridge (meta/info.json) ----------
N_EPISODES = 53_192
N_FRAMES = 1_893_026
N_CHUNKS = 54
CHUNK_SIZE = 1000              # episodes per chunk folder
CAMERA = "observation.images.image_0"
STATE_KEEP = [0, 1, 2, 3, 4, 5, 7]   # x, y, z, roll, pitch, yaw, gripper: the padding number (index 6) is dropped

# ---------- How the frames are stored ----------
JPEG_QUALITY = 90
# Chroma subsampling for Pillow: 0 keeps full colour resolution (4:4:4), 2 halves it (4:2:0, the
# Pillow default). The README explains why 4:4:4 is the default here.
JPEG_SUBSAMPLING = 0


def data_root() -> Path:
    return Path(os.environ.get("OPI_DATA", "~/open-pi-data")).expanduser()


class Paths:
    """Every folder and file of the layout in docs/data.md, section 2, under one root."""

    def __init__(self, root: Path | None = None):
        r = Path(root) if root else data_root()
        self.root = r
        self.raw_ipec = r / "raw" / "ipec"
        self.raw_ecot = r / "raw" / "labels" / "ecot"
        self.raw_steering = r / "raw" / "labels" / "steering"
        self.raw_weights = r / "raw" / "weights"
        self.store = r / "datasets" / "bridge_jpeg"
        self.store_meta = self.store / "meta"
        self.store_frames = self.store / "frames"      # chunk-XXX.tar: the JPEG bytes
        self.store_data = self.store / "data"          # chunk-XXX.parquet: one row per frame
        self.store_labels = self.store / "labels"      # chunk-XXX.parquet: subtask columns (P7)
        self.store_reports = self.store / "reports"    # chunk-XXX.json: what P4 measured per chunk
        self.join = r / "derived" / "join"
        self.checks = r / "derived" / "checks"
        self.logs = r / "logs"
        self.raw_imagetext = r / "raw" / "image_text"      # P12 downloads (R13-R17)
        self.imagetext = r / "derived" / "imagetext"       # P12 output (D7, D8): images/, records/, reports/

    def all_dirs(self):
        return [self.raw_ipec, self.raw_ecot, self.raw_steering, self.raw_weights,
                self.raw_imagetext, self.root / "raw" / "sim_assets",
                self.store_meta, self.store_frames, self.store_data, self.store_labels, self.store_reports,
                self.root / "datasets" / "bridge_latents", self.imagetext,
                self.root / "datasets" / "sim_rollouts", self.root / "datasets" / "sim_value_holdout",
                self.join, self.checks, self.logs]

    # The IPEC copy's own file names (meta/info.json, "data_path" and "video_path")
    def ipec_parquet(self, ep: int) -> Path:
        return self.raw_ipec / f"data/chunk-{ep // CHUNK_SIZE:03d}/episode_{ep:06d}.parquet"

    def ipec_video(self, ep: int) -> Path:
        return self.raw_ipec / f"videos/chunk-{ep // CHUNK_SIZE:03d}/{CAMERA}/episode_{ep:06d}.mp4"

    # The frame store
    def chunk_tar(self, c: int) -> Path:
        return self.store_frames / f"chunk-{c:03d}.tar"

    def chunk_table(self, c: int) -> Path:
        return self.store_data / f"chunk-{c:03d}.parquet"

    def chunk_labels(self, c: int) -> Path:
        return self.store_labels / f"chunk-{c:03d}.parquet"

    def chunk_report(self, c: int) -> Path:
        return self.store_reports / f"chunk-{c:03d}.json"

    def weights(self, repo_id: str) -> Path:
        return self.raw_weights / repo_id.replace("/", "--")


HERE = Path(__file__).resolve().parent
ENV_MAP_CSV = HERE / "env_map.csv"     # committed: environment folder name -> scene group


# ---------- IPEC metadata ----------
def read_ipec_episodes(paths: Paths) -> list[dict]:
    """meta/episodes.jsonl as a list indexed by episode: instruction (raw text, "" if none) and length."""
    rows = [json.loads(line) for line in open(paths.raw_ipec / "meta" / "episodes.jsonl")]
    rows.sort(key=lambda r: r["episode_index"])
    assert [r["episode_index"] for r in rows] == list(range(len(rows))), "episode indices are not 0..N-1"
    out = []
    for r in rows:
        assert len(r["tasks"]) <= 1, f"episode {r['episode_index']} has {len(r['tasks'])} tasks"
        out.append(dict(ep=r["episode_index"], instruction=r["tasks"][0] if r["tasks"] else "", length=r["length"]))
    return out


JOIN_SAMPLE_SIZE = 2153   # the size of the research run's 4% sample (docs/data.md, 4.3)


def join_sample(n: int = JOIN_SAMPLE_SIZE, seed: int = 0) -> list[int]:
    """A fixed random 4% of the IPEC episodes for the first run of the join. The research run's own
    episode list was not saved, so this is a new sample of the same size."""
    import random
    return sorted(random.Random(seed).sample(range(N_EPISODES), n))


def normalise_instruction(text: str) -> str:
    """Lower case, single spaces, no trailing full stop. SigLIP 2 was trained on lower-case text.
    The join compares the raw strings, not these, because the two copies store identical raw text."""
    return " ".join(text.split()).lower().rstrip(".").strip()


# ---------- ECoT and steering keys ----------
def ecot_rel_path(abs_path: str) -> str:
    """The label files key episodes by an absolute path on the dataset authors' machines, which
    contains a personal account name. Keep only the part inside the dataset (docs/data.md, 9.2):
      .../bridge_data_all/numpy_256/bridge_data_v1/berkeley/...   ->  bridge_data_v1/berkeley/...
      .../bridge_data_all/scripted_numpy_256/pnp_utensils_11-18/... ->  scripted/pnp_utensils_11-18/..."""
    tail = abs_path.split("bridge_data_all/", 1)[1]
    if tail.startswith("numpy_256/"):
        return tail[len("numpy_256/"):]
    if tail.startswith("scripted_numpy_256/"):
        return "scripted/" + tail[len("scripted_numpy_256/"):]
    raise ValueError(f"unexpected ECoT path layout: {tail[:60]}")


def ecot_key(rel_path: str, episode_id: int) -> str:
    return f"{rel_path}#{episode_id}"


def is_scripted(rel_path: str) -> bool:
    return rel_path.startswith("scripted/")


def env_key(rel_path: str) -> str:
    """The scene folder named in an episode's path (docs/data.md, step P5).
      bridge_data_v2/<env>/...                 -> v2/<env>
      bridge_data_v1/<institution>/<env>/...   -> v1/<env>
      rss/<env>/...                            -> rss/<env>
      icra/<collection>/<env>/...              -> icra/<env>
      flap/<collection>/<env>/...              -> flap/<env>
      scripted/<folder>/...                    -> scripted/<folder>
    In icra/ and flap/ the folder after the source is a collection name, not a scene, so the scene
    is one level deeper."""
    p = rel_path.split("/")
    if p[0] == "bridge_data_v2":
        return f"v2/{p[1]}"
    if p[0] == "bridge_data_v1":
        return f"v1/{p[2]}"
    if p[0] == "rss":
        return f"rss/{p[1]}"
    if p[0] in ("icra", "flap"):
        return f"{p[0]}/{p[2]}"
    if p[0] == "scripted":
        return f"scripted/{p[1]}"
    raise ValueError(f"unknown source folder in {rel_path}")


COLLECTION_PREFIXES = ("datacol1_", "datacol2_", "deepthought_", "minsky_")
ROOM_SUFFIXES = ("_room8052", "_bww", "_white_tray", "_dishwasher", "_counter")


def default_scene_group(key: str) -> str:
    """Physical scene of an environment key: drop the source, the collection prefix and a room or
    setup suffix, so that for example v2/datacol2_robot_desk and v2/deepthought_robot_desk are both
    robot_desk. Scripted folders name no scene, so they all start in the group "scripted"; after
    looking at their first frames, edit env_map.csv to move a folder into a held-out scene."""
    if key.startswith("scripted/"):
        return "scripted"
    name = key.split("/", 1)[1]
    for p in COLLECTION_PREFIXES:
        if name.startswith(p):
            name = name[len(p):]
    for s in ROOM_SUFFIXES:
        if name.endswith(s):
            name = name[: -len(s)]
    return name


def read_env_map(path: Path = ENV_MAP_CSV) -> dict[str, str]:
    import csv
    with open(path) as f:
        return {r["env_key"]: r["scene_group"] for r in csv.DictReader(f)}


def stable_fold(key: str, n: int = 2) -> int:
    """hash(ECoT key) mod n with a fixed hash, so the folds are the same on every machine and run."""
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % n


# ---------- Subtask text ----------
_LEADING = re.compile(r"^\s*(subtask\s*:\s*|\d+\s*[.)]\s*)", re.IGNORECASE)


def clean_subtask(text: str) -> str:
    """docs/data.md, 5.3: lower case; drop a leading "Subtask:" or a number such as "1."; drop the
    trailing full stop."""
    t = " ".join(text.split())
    t = _LEADING.sub("", t)
    return t.lower().rstrip(".").strip()


_MOVE_WORDS = set("move moving forward backward back left right up down tilt rotate rotating clockwise "
                  "counterclockwise anticlockwise close closing open opening the gripper arm stop and then "
                  "slightly a bit".split())


def is_only_movement(text: str) -> bool:
    """True if a subtask is just movement words, such as "move down, close the gripper"."""
    words = re.findall(r"[a-z]+", text.lower())
    return not words or all(w in _MOVE_WORDS for w in words)


# ---------- Files ----------
def atomic_write_bytes(path: Path, data: bytes):
    """Write to a temporary name in the same folder, then rename. A crash never leaves half a file
    under the final name, which is what lets every step skip work that is already finished."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    atomic_write_bytes(path, (json.dumps(obj, indent=1, default=_json_default) + "\n").encode())


def _json_default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def atomic_copy(src: Path, dst: Path):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def write_parquet(table, path: Path):
    import pyarrow.parquet as pq
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def scratch_dir(tag: str) -> Path:
    """A temporary folder on fast local disk. Uses $OPI_SCRATCH if set (the job scripts point it at
    the machine's local scratch disk), else the system's temporary folder."""
    base = Path(os.environ.get("OPI_SCRATCH") or tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"opi-{tag}-", dir=base))


def n_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))   # what the scheduler gave this job
    except AttributeError:
        return os.cpu_count() or 1


def sha256_file(path: Path, block=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


# ---------- Checks ----------
class Checks:
    """Collects the checks of one step, prints them, and writes them to derived/checks/<step>.json.
    finish() exits with an error if any automatic check failed, so the next job in the chain
    (submitted with --dependency=afterok) does not start. Checks that need a person to look at
    pictures are recorded as "look"; they never fail the job."""

    def __init__(self, step: str, paths: Paths, out_name: str | None = None):
        self.step, self.paths, self.items = step, paths, []
        self.out = paths.checks / f"{out_name or step}.json"

    def check(self, name: str, ok: bool, detail=None):
        self.items.append(dict(name=name, status="pass" if ok else "FAIL", detail=detail))
        print(f"  [{'pass' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail is not None else ""), flush=True)
        return ok

    def info(self, name: str, detail):
        self.items.append(dict(name=name, status="info", detail=detail))
        print(f"  [info] {name}: {detail}", flush=True)

    def look(self, name: str, detail):
        self.items.append(dict(name=name, status="look", detail=detail))
        print(f"  [look] {name}: {detail}", flush=True)

    def failed(self):
        return [c["name"] for c in self.items if c["status"] == "FAIL"]

    def finish(self, extra: dict | None = None, exit_on_fail: bool = True):
        atomic_write_json(self.out, dict(step=self.step, checks=self.items, **(extra or {})))
        bad = self.failed()
        print(f"{self.step}: {len(bad)} failed check(s){': ' + ', '.join(bad) if bad else ''}. Written to {self.out}")
        if bad and exit_on_fail:
            sys.exit(1)


# ---------- Pictures for the visual checks ----------
def contact_sheet(images, captions, cols: int = 5, out: Path | None = None):
    """Paste 256 x 256 frames in a grid with a caption under each, and save a PNG."""
    from PIL import Image, ImageDraw
    import numpy as np
    n = len(images)
    if n == 0:
        return None
    h, w = np.asarray(images[0]).shape[:2]
    cap = 28
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (im, text) in enumerate(zip(images, captions)):
        x, y = (i % cols) * w, (i // cols) * (h + cap)
        sheet.paste(Image.fromarray(np.asarray(im)), (x, y))
        for k, line in enumerate(str(text).split("\n")[:2]):
            draw.text((x + 3, y + h + 1 + 13 * k), line[:44], fill="black")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out)
    return sheet


def banner(step: str, paths: Paths):
    # Logs stay private (they are never committed), so printing the full path here is fine.
    print(f"== {step} | data root {paths.root}", flush=True)
