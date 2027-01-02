# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
#   "diffusers==0.39.0",
#   "accelerate==1.14.0",
#   "av==19.1.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Adapt the policy to YOUR SO-100/SO-101 with 10 to 20 demos of one task, recorded with LeRobot on that arm and its cameras.

  uv run tools/so100_kit/finetune.py --ckpt final.pt --ema --data <LeRobot dataset folder> --out my_arm
  uv run stages/02-base-vla/sim_server.py --ckpt my_arm/policy.pt --robot so101 --so100-arm degrees --port 8000        # as any other checkpoint

What trains   a low-rank change (LoRA) of the vision encoder (rank 16) and of the action expert (rank 32), and the expert's own state and action
              layers in full. The language model, its word table and everything else stay. The value expert is left out of the result.
The loss      the action flow alone, four noise draws a sample, without training's stop-gradient: the vision encoder learns from the actions,
              through the frozen language model.
The data      LeRobot's v2.0, v2.1 or v3.0 format. A 30 Hz recording gives 5 Hz chunks from each of its six offsets. Past frames, resize, crop
              and colours are training's; no mirror and no state jitter, for this arm and these cameras stay as they are.
The ranges    this arm's joints and gripper are scaled by its own demos (1st to 99th percentile). They are written into policy.pt in the place of the
              typical arm's, so the server needs no other file, and the jaws open as wide as in the demos. The targets keep the run's five degrees.
The verdict   two demos are held out. "ready" means that on them the result beats standing still, the model before, and a table without
              pictures (the moves of the most similar joint positions in the training demos), in the match of the move and in the error alike.
              It is a check on recordings, not a success rate.

Memory by the micro-batch (--micro-batch; the default goes by the card, and halves itself when the memory runs out). These are estimates, no
GPU has measured them yet: 16 needs 30 to 35 GB, 8 about 20 GB, 4 about 13 GB. After 20 steps the tool prints what it really takes.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "stages" / "02-base-vla"), str(REPO / "stages" / "06-v2-data")]
import vla as V  # noqa: E402  (also puts the stage-0 folder on the path)
import v2 as W  # noqa: E402
import sim_server as SS  # noqa: E402
from batches import ImageAug, make_prompter, to_device  # noqa: E402
from common import JPEG_QUALITY, JPEG_SUBSAMPLING, normalise_instruction  # noqa: E402
from replay_check import corr  # noqa: E402
from so100_client import GRIPPER, OLD_CALIBRATION, TAGS, JointMap, per_unit, six, to_slots  # noqa: E402

RATE = 5.0                                 # the policy's steps a second
RANK = dict(vision=16, expert=32)          # of the LoRA parts
LR_LORA, LR_FULL, DECAY, WARMUP, CLIP = 2e-4, 5e-5, 0.01, 25, 1.0
DRAWS = 4                                  # noise draws a sample
MIN_SPAN, MIN_JAW = 10.0, 10.0             # a joint that hardly moves is not stretched further than this (degrees); a jaw that hardly moves keeps the typical range
NEAREST = 5                                # the table without pictures: the mean of so many neighbours
FULL = ("expert.action_in", "expert.action_time.0", "expert.action_time.2", "expert.state_in", "expert.action_out")


# ---------- the demos ----------
@dataclass
class Demo:
    """One recorded episode: state, action [n, 6] at the recording's rate, in the model's convention (after signs and offsets); front, wrist: each
    frame as a 256 x 256 JPEG like the packed training pictures (wrist: None without one)."""
    name: str
    task: str
    step: int                              # recorded frames in one step of the policy
    state: np.ndarray
    action: np.ndarray
    front: list
    wrist: list | None


def jpeg(im: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(im).save(b, "JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)
    return b.getvalue()


def picture(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


def read_demos(root: Path, jmap: JointMap, units="degrees", front=None, wrist=None, task=None, use_wrist=True, episodes=None) -> list[Demo]:
    """The episodes of a LeRobot dataset folder, checked."""
    import lerobot_io as L
    if not (root / "meta" / "info.json").exists():
        raise SystemExit(f"{root}: no LeRobot dataset (meta/info.json)")
    feats = json.loads((root / "meta" / "info.json").read_text())["features"]
    cams = [k for k, f in feats.items() if f["dtype"] in ("video", "image")]
    side = (wrist or next((c for c in cams if "wrist" in c), None)) if use_wrist else None
    front = front or next((c for c in cams if c != side and "wrist" not in c), None)
    if front not in cams or side not in (None, *cams) or front == side:
        raise SystemExit(f"{root} has the cameras {', '.join(cams) or '(none)'}: name them with --front-key and --wrist-key")
    print(f"front camera {front}, wrist camera {side or '(none)'}; joints in {units}", flush=True)
    use = [c for c in (front, side) if c]
    ds = L.LeRobotSet(root, tuple(c for c in use if feats[c]["dtype"] == "video"))
    step = max(1, round(ds.fps / RATE))
    if abs(ds.fps / step - RATE) > 0.25:
        raise SystemExit(f"{root}: recorded at {ds.fps:g} frames a second, and the policy works at {RATE:g}: record at 30")
    out = []
    for e in (x["episode_index"] for x in ds.episodes):
        if episodes and e not in episodes:
            continue
        t = ds.table(e, ["observation.state", "action"] + [c for c in use if feats[c]["dtype"] == "image"])
        state, action = (np.asarray(L.column(t, c), np.float64) for c in ("observation.state", "action"))
        if state.shape[1] != 6 or action.shape[1] != 6 or not (np.isfinite(state).all() and np.isfinite(action).all()):
            raise SystemExit(f"{root} episode {e}: {state.shape[1]} joints in the state and {action.shape[1]} in the action, all of them numbers? One SO arm has 6")
        state, action = jmap.to_model(state), jmap.to_model(action)
        if len(state) < 10 * step:
            print(f"left out: episode {e} is shorter than two seconds", flush=True)
            continue
        said = task or (ds.episode(e)["tasks"] or [""])[0]
        if not said.strip():
            raise SystemExit(f"{root} episode {e} has no task text: give one with --task")
        check_units(np.concatenate([state, action]), units, f"{root} episode {e}")

        def frames(cam):
            if feats[cam]["dtype"] == "image":
                return [jpeg(L._resize(np.asarray(Image.open(io.BytesIO(x["bytes"]) if x.get("bytes") else root / x["path"]).convert("RGB")), 256)) for x in t[cam].to_pylist()]
            path, t0 = ds.video(e, cam)
            return [jpeg(x) for x in L.decode_range(path, t0, len(state), ds.fps, 256)]
        out.append(Demo(f"episode {e}", normalise_instruction(said), step, state, action, frames(front), frames(side) if side else None))
    return out


def check_units(x, units, where):
    """Stops on numbers that LeRobot's present calibration cannot give: training on them would teach a wrong arm."""
    deg = np.abs(x[:, :5]) * per_unit(units)
    if deg[:, :4].max() > OLD_CALIBRATION or deg[:, 4].max() > 200:
        raise SystemExit(f"{where}: a joint reads {deg.max():.0f} degrees from its middle, which LeRobot's present calibration never gives. Calibrate again and record "
                         "again; if the client needs --joint-signs or --joint-offsets, give them here too")
    if x[:, GRIPPER].min() < -10 or x[:, GRIPPER].max() > 110:
        raise SystemExit(f"{where}: the gripper reads {x[:, GRIPPER].min():.0f} to {x[:, GRIPPER].max():.0f}; it must be in 0 (shut) ... 100 (open)")


def split(n: int, held: int) -> tuple[list[int], list[int]]:
    """(training demos, held-out demos), the held-out ones spread over the recording."""
    if held <= 0:
        return list(range(n)), []
    if n < held + 2:
        raise SystemExit(f"{n} usable demos, {held} of them to hold out: record at least {held + 2}, better 10")
    out = sorted({int((k + 0.5) * n / held) for k in range(held)})
    return [i for i in range(n) if i not in out], out


def own_arm(demos: list[Demo], typical: dict, units: str, degrees, gripper=None) -> dict:
    """This arm in the layout of the checkpoint's so100_arm["new"] (v2_frames.so100_arm): 1st and 99th percentile of the training demos. The joints in
    degrees by the RUN's number of degrees a percent (degrees), for that is what the server divides by."""
    per = np.asarray(degrees, np.float64) if units == "percent" else np.ones(5)
    S, A = (np.concatenate([getattr(d, k) for d in demos]) for k in ("state", "action"))
    lo, hi = np.percentile(S[:, :5], [1, 99], axis=0) * per
    mid, half = (lo + hi) / 2, np.maximum(hi - lo, MIN_SPAN) / 2
    jaw = {f"gripper_{k}": np.percentile(x[:, GRIPPER], [1, 99]).tolist() for k, x in (("state", S), ("action", A))}
    if gripper:
        jaw = dict.fromkeys(jaw, list(gripper))
    elif min(b - a for a, b in jaw.values()) < MIN_JAW:
        print("the jaws hardly move in these demos: they keep the typical arm's range (--so100-gripper gives another)", flush=True)
        jaw = {k: typical[k] for k in jaw}
    return dict(sets=1, state=np.round([mid - half, mid + half], 3).tolist(), **{k: np.round(v, 3).tolist() for k, v in jaw.items()})


class Samples(torch.utils.data.Dataset):
    """Policy samples of the demos under one normalisation: start k is (demo, offset, row) on the 5 Hz grid, built like the v2 loader's (V2Frames) and
    the server's (Policy.raw_v2). A key (k, draw) crops, colours and drops past frames as training does; a plain k does not."""

    def __init__(self, demos, norm, prompter, s, robot, offsets=None, aug=None, seed=0):
        from convert import so100
        self.demos, self.norm, self.p, self.s, self.robot, self.seed = demos, norm, prompter, s, robot, seed
        self.aug, self.side_aug = aug, None
        if aug is not None:
            from v2_frames import wrist_aug
            self.side_aug = wrist_aug(aug)
        self.grid = [[so100(d.state[o:], d.action[o:], d.step)[:2] for o in range(d.step if offsets is None else offsets)] for d in demos]
        self.starts = [(e, o, r) for e, g in enumerate(self.grid) for o, (S, _) in enumerate(g) for r in range(len(S) - 1)]

    def __len__(self):
        return len(self.starts)

    def chunk(self, k):
        """(raw state [7], raw targets [8, 7], which of them the demo has)."""
        e, o, r = self.starts[k]
        S, A = self.grid[e][o]
        at = np.arange(r, r + V.CHUNK)
        return S[r], A[np.minimum(at, len(A) - 1)], at < len(A)

    def raw(self, k, draw=None) -> dict:
        (e, o, r), (state, action, ok) = self.starts[k], self.chunk(k)
        d, n = self.demos[e], self.norm
        back = r - np.round(np.array(W.PAST_SECONDS) * RATE).astype(int)
        frames = np.stack([picture(d.front[o + max(b, 0) * d.step]) for b in (*back, r)])
        side = picture(d.wrist[o + r * d.step]) if d.wrist and self.s.get("wrist") else None
        if draw is not None and self.aug is not None:
            frames, side = self.aug(frames, draw), side if side is None else self.side_aug(side, draw)
        return dict(image=frames[-1], past_images=frames[:-1], past_valid=back >= 0, past_seconds=np.array(W.PAST_SECONDS, np.float32), instruction=d.task,
                    embodiment=self.robot, state=n.n.state(state), state_dim_mask=n.dim_mask.copy(), actions=n.n.action(action, state),
                    action_mask=ok if draw is not None else np.ones(V.CHUNK, bool),          # the server plans all eight steps, near a demo's end too
                    action_dim_mask=n.dim_mask.copy(), codes=None, reason=None, value=None, fps=RATE, **(dict(wrist_image=side, has_wrist=True) if side is not None else {}))

    def __getitem__(self, key):
        k, draw = key if isinstance(key, tuple) else (key, None)
        rng = None if draw is None else np.random.default_rng((self.seed, 9, draw))
        return W.v2_example(self.p, self.raw(k, draw), self.s, rng, mode="none")


def draws(n: int, batch: int, steps: int, seed: int) -> list[list[tuple[int, int]]]:
    """Each step's (start, draw number): every start once before any comes again."""
    need, order = batch * steps, []
    while len(order) < need:
        order += np.random.default_rng((seed, 17, len(order))).permutation(n).tolist()
    return [[(order[i], i) for i in range(j, j + batch)] for j in range(0, need, batch)]


# ---------- the model ----------
class LoRA(nn.Module):
    """A low-rank change of one nn.Linear, added by a hook: the layer, its name and the checkpoint's layout stay as they are."""

    def __init__(self, layer: nn.Linear, rank: int, g):
        super().__init__()
        self.a = nn.Parameter((2 * torch.rand(rank, layer.in_features, generator=g) - 1) / math.sqrt(layer.in_features))          # the usual start of a LoRA
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank))
        self.on = layer.register_forward_hook(lambda m, x, out: out + nn.functional.linear(nn.functional.linear(x[0], self.a), self.b).to(out.dtype))

    def change(self):
        return self.b.detach().float() @ self.a.detach().float()


def load(path: str, ema: bool) -> tuple[nn.Module, dict, dict, int]:
    """(the model without its value expert, the run's settings, the weights as they lie in the file, the step)."""
    ck = V.read_checkpoint(path)
    a = ck["args"]
    if a["stage"] != "2b":
        raise SystemExit(f"{path} is a stage-{a['stage']} checkpoint, which has no action expert")
    if a.get("wrist") and W.wrist_layout_problem(a):
        raise SystemExit(f"{path}: {W.wrist_layout_problem(a)}")
    sd = dict(ck["model"])
    shadow = V.ema_weights(ck, path)[0] if ema else {}
    if not ema and V.has_eval_ema(ck):
        print("note: the checkpoint also holds averaged weights; this starts from the raw ones (--ema starts from the average)", flush=True)
    a = dict(a, value=0)
    vla = V.build_from_args(a, stage="2b")
    if vla.v2 is None:
        raise SystemExit(f"{path} is not a run-v2 checkpoint")
    sd, shadow = ({k: v for k, v in d.items() if not k.startswith("v2.value.")} for d in (sd, shadow))
    filled = V.load_weights(vla, sd)
    if ema:
        V.apply_ema(vla, shadow, filled)                 # stops if one that trains is missing
        sd.update(shadow)
    return vla, a, sd, int(ck["step"])


def linears(vla) -> dict[str, tuple[nn.Linear, int]]:
    """{name: (layer, rank)} of what gets a low-rank change: the attention and MLP layers of the vision encoder and of the action expert."""
    return {n: (m, RANK["expert" if n.startswith("expert.") else "vision"]) for n, m in vla.named_modules()
            if isinstance(m, nn.Linear) and (n.startswith("expert.layers.") or n.startswith("vision.") and ".encoder.layers." in n)}


def make_trainable(vla, dtype, seed=0) -> dict[str, LoRA]:
    """Freezes the model, puts the frozen matrices into `dtype` (what autocast would make of them at each step anyway, so the numbers are the server's), and
    returns the LoRA parts. The expert's state and action layers train in float32."""
    vla.requires_grad_(False)
    g, parts = torch.Generator().manual_seed(seed), {}
    for name, m in vla.named_modules():
        if name in FULL:
            m.requires_grad_(True)
        elif isinstance(m, nn.Linear) and m.weight is not vla.lm.word_table:
            for p in m.parameters():
                p.data = p.data.to(dtype)
    for name, (m, rank) in linears(vla).items():
        parts[name] = LoRA(m, rank, g)
    return parts


def merge(vla, parts: dict[str, LoRA], sd: dict):
    """Adds every change to the file's own weights (not to the rounded ones in memory) and takes the hooks off."""
    layers = dict(vla.named_modules())
    for name, lo in parts.items():
        w = layers[name].weight
        w.data = (sd[f"{name}.weight"].float() + lo.change().cpu()).to(w.device, w.dtype)
        lo.on.remove()


def quality(vla, n):
    return torch.zeros(n) if vla.v2.quality is not None else None


def prefix(vla, b, train: bool):
    """The language model's keys and values on a batch, as the server and training make them."""
    img = W.image_tokens(vla, b, train)[1]
    emb = W.lm_inputs(vla, b, img, quality(vla, len(b["ids"])))
    return vla.lm(emb, b["attn"], b["pos"], capture=True)[1]


def predict(vla, data: Samples, amp, device, noise, batch=16, steps=10) -> np.ndarray:
    """[starts, 8, 7]: the chunks in the arm's units, the mean over the noise draws; noise [starts, draws, 8, dims]."""
    vla.eval()
    out = []
    for j in range(0, len(data), batch):
        ks = range(j, min(j + batch, len(data)))
        b = to_device(W.collate([data[k] for k in ks]), device)
        with torch.no_grad(), amp():
            ctx = vla.expert.context(prefix(vla, b, False), b["pos"], b["read_mask"], vla.lm.rope)
            x = [V.mask_dims(V.S1.sample_actions(V._Velocity(vla, b), ctx, noise[j:j + len(ks), i].to(device), steps=steps), b) for i in range(noise.shape[1])]
        for i, k in enumerate(ks):
            state = data.chunk(k)[0]
            out.append(np.mean([data.norm.n.action_inverse(y[i, :, :7].float().cpu().numpy(), state) for y in x], 0))
    return np.stack(out)


# ---------- the verdict ----------
def table_moves(train: list[Demo], test: Samples) -> np.ndarray:
    """What a table without pictures would do: the mean move of the training demos' most similar joint positions."""
    ref = Samples(train, test.norm, None, {}, test.robot)
    S, M = zip(*((s, a - s) for s, a, ok in map(ref.chunk, range(len(ref))) if ok.all()))
    S, M, out = np.stack(S), np.stack(M), []
    for k in range(len(test)):
        s = test.chunk(k)[0]
        near = np.argpartition(((S - s) ** 2).sum(1), min(NEAREST, len(S)) - 1)[:NEAREST]
        out.append(s + M[near].mean(0))
    return np.stack(out)


def score(chunks: np.ndarray, data: Samples, deg) -> dict:
    """match: the correlation of the five joints' move with the person's, per episode around its mean (replay_check.corr); error: degrees."""
    pairs, err = {}, []
    for k, c in enumerate(chunks):
        s, a, ok = data.chunk(k)
        p, t = ((x - s)[ok, :5] * deg for x in (c, a))
        pairs.setdefault(data.starts[k][0], []).append((p, t))
        err.append(np.abs(p - t))
    m = corr([tuple(np.concatenate(x) for x in zip(*v)) for v in pairs.values()], pool=True)[0]
    return dict(match=round(float(m or 0.0), 4), error=round(float(np.concatenate(err).mean()), 3))


def verdict(got: dict) -> bool:
    new = got["after"]
    return all(new["match"] > got[k]["match"] and new["error"] < got[k]["error"] for k in ("standing still", "before", "table without pictures"))


# ---------- the run ----------
def rate(step, steps):
    """The learning rates' factor: a short warm-up, then a cosine down to a tenth."""
    warm = min(WARMUP, max(1, steps // 4))
    return (step + 1) / warm if step < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


def fit(vla, parts, data: Samples, a, amp, device, scaler) -> list[float]:
    full = [p for p in vla.parameters() if p.requires_grad]
    low = [p for m in parts.values() for p in (m.a, m.b)]
    opt = torch.optim.AdamW([dict(params=low, lr=LR_LORA), dict(params=full, lr=LR_FULL)], weight_decay=DECAY)
    lrs, gen = [g["lr"] for g in opt.param_groups], torch.Generator()
    # four draws need the plain or the future-row expert; actions with adaptive norms alone (--action-adarms) take one
    vla.flow_draws = 1 if vla.video is not None and vla.video.action_adarms else DRAWS
    V.enable_checkpointing(vla)
    vla.train()
    loader = torch.utils.data.DataLoader(data, batch_sampler=draws(len(data), a.batch, a.steps, a.seed), collate_fn=list, num_workers=a.workers)
    log, t0, micro = [], time.time(), min(a.micro_batch, a.batch)
    for step, rows in enumerate(loader):
        for g, lr in zip(opt.param_groups, lrs):
            g["lr"] = lr * rate(step, a.steps)
        n = sum(float(x["action_mask"].sum()) for x in rows)
        while True:
            total, full_card = 0.0, False
            gen.manual_seed(a.seed * 1_000_003 + step)
            try:
                for j in range(0, len(rows), micro):
                    b = to_device(W.collate(rows[j:j + micro]), device)
                    with amp():
                        loss = W.expert_terms(vla, b, prefix(vla, b, True), gen, insulate=False)["flow_sum"] / n
                    scaler.scale(loss).backward()
                    total += float(loss.detach())
            except torch.OutOfMemoryError:
                full_card = True
            if not full_card:
                break
            opt.zero_grad(set_to_none=True)              # outside the except: the error holds the failed step's memory
            torch.cuda.empty_cache()
            if micro == 1:
                raise SystemExit("this card's memory does not hold one sample: a card with more is needed")
            micro = max(1, micro // 2)
            print(f"the card's memory ran out: on with a micro-batch of {micro}", flush=True)
        if not math.isfinite(total):
            raise SystemExit(f"step {step + 1}: the loss is {total}; nothing was saved")
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(low + full, CLIP)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        log.append(total)
        if step == 0:
            t0 = time.time()                             # the first step also warms up
        if step + 1 == 20 and a.steps > 20:
            left = (time.time() - t0) / 19 * (a.steps - 20)
            print(f"about {left / 60:.0f} more minutes" + (f"; {torch.cuda.max_memory_allocated() / 2**30:.1f} GB of the card at the most" if device.startswith("cuda") else ""), flush=True)
        if (step + 1) % 25 == 0 or step + 1 == a.steps:
            print(f"step {step + 1}/{a.steps}  loss {np.mean(log[-25:]):.4f}", flush=True)
    return log


def save(path: Path, vla, args: dict, step: int):
    """In the layout of final.pt, so sim_server.py reads it like one."""
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model={k: v.detach().cpu() for k, v in vla.state_dict().items()}, args=args, step=step), tmp)
    os.replace(tmp, path)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="README.md, section 6, is the guide.")
    ap.add_argument("--ckpt", required=True, help="the checkpoint to start from (final.pt)")
    ap.add_argument("--ema", action="store_true", help="start from its averaged weights, as the kit serves final.pt")
    ap.add_argument("--data", required=True, help="the LeRobot dataset folder with your demos (the one that holds meta/)")
    ap.add_argument("--out", required=True, help="a folder for policy.pt and report.json")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=None, help="samples on the card at once (default: by its memory)")
    ap.add_argument("--holdout", type=int, default=2, help="demos kept out of training for the verdict (0: train on all, without one)")
    ap.add_argument("--arm", default="so101", choices=TAGS, help="the robot in the prompt; serve with the same --robot")
    ap.add_argument("--units", default="degrees", choices=["degrees", "percent"], help="how the recording counts the joints (LeRobot 0.7.1: degrees)")
    ap.add_argument("--joint-signs", type=six, default=None, help="as for so100_client.py, if its --check-calib printed them")
    ap.add_argument("--joint-offsets", type=six, default=None, help="the same")
    ap.add_argument("--so100-gripper", default=None, metavar="SHUT,OPEN", help="the jaws' range in place of the demos' own, such as 0,80")
    ap.add_argument("--task", default=None, help="the instruction, in place of the recording's")
    ap.add_argument("--episodes", type=int, nargs="+", default=None, help="only these episode numbers")
    ap.add_argument("--front-key", default=None, help="the front camera's feature (default: the first camera that is no wrist camera)")
    ap.add_argument("--wrist-key", default=None, help="the wrist camera's feature (default: one with \"wrist\" in its name)")
    ap.add_argument("--no-wrist", action="store_true", help="leave the wrist pictures out; then use the arm with --no-wrist too")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--flow-steps", type=int, default=10, help="of the check on the held-out demos")
    ap.add_argument("--workers", type=int, default=min(4, max(0, (os.cpu_count() or 1) - 1)), help="processes that prepare pictures")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    out, t0 = Path(a.out), time.time()
    if (out / "policy.pt").exists():
        raise SystemExit(f"{out / 'policy.pt'} is there already: give another --out")
    if a.steps < 1 or a.batch < 1 or (a.micro_batch is not None and a.micro_batch < 1):
        raise SystemExit("--steps, --batch and --micro-batch start at 1")
    gripper = SS.gripper_ends(a.so100_gripper) if a.so100_gripper is not None else None
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    kind = device.split(":")[0]
    prec = a.precision if a.precision != "auto" else "fp32" if kind != "cuda" else "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    dtype = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)[prec]
    amp = (lambda: torch.autocast(kind, dtype=dtype)) if prec != "fp32" else contextlib.nullcontext
    if a.micro_batch is None:
        gb = torch.cuda.get_device_properties(device).total_memory / 2**30 if kind == "cuda" else 0
        a.micro_batch = 16 if gb >= 36 else 8 if gb >= 20 else 4
    torch.manual_seed(a.seed)

    demos = read_demos(Path(a.data).expanduser(), JointMap(a.joint_signs, a.joint_offsets), a.units, a.front_key, a.wrist_key, a.task, not a.no_wrist, a.episodes)
    mine, held = split(len(demos), a.holdout)
    train, test = [demos[i] for i in mine], [demos[i] for i in held]
    if not train:
        raise SystemExit(f"{a.data}: no usable demo")
    if len(train) < 8:
        print(f"WARNING {len(train)} demos to train on: 8 (10 with the two held out) is the least that was planned for", flush=True)

    vla, args, sd, step = load(a.ckpt, a.ema)
    args = dict(args, action_scale=SS.trained_scale(args, True))
    trained = SS.trained_so100(args)
    degrees = SS.trained_degrees(args)
    normal = lambda arm: SS.RobotNorm.new_arm(a.units, arm, trained.get("so100_scale") if trained.get("so100_relative") else None, args.get("state_clip"),
                                              args.get("action_clip"), args["action_scale"], degrees=degrees)
    before = normal(args.get("so100_arm"))               # also refuses a checkpoint without relative SO-100 targets
    arm = own_arm(train, args["so100_arm"]["new"], a.units, degrees, gripper)
    args["so100_arm"] = dict(args["so100_arm"], new=arm)
    norm = normal(args["so100_arm"])
    clean = vla.clean_route()
    vla.skip_clean_latent = clean                        # the Wan latent of the current frame: trained and served without it, so no video encoder is needed
    s, p = dict(vla.v2.s), make_prompter(args["lm"], vla.n_image)
    if any(d.wrist for d in demos) and not s.get("wrist"):
        print("note: this checkpoint was trained without a wrist camera: the wrist pictures are not used", flush=True)
    aug = ImageAug(seed=a.seed, scale=tuple(args.get("crop_scale") or (0.8, 1.0)), ratio=tuple(args.get("crop_ratio") or (0.9, 1.1)))
    data = Samples(train, norm, p, s, a.arm, aug=aug, seed=a.seed)
    print(f"{len(train)} demos to train on, {len(test)} held out; {len(data):,} training samples; {a.steps} steps of {a.batch} on {device} in {prec}, "
          f"at most {min(a.micro_batch, a.batch)} at once", flush=True)
    print("this arm's range (degrees, 1st to 99th percentile): " + "; ".join(f"{lo:.0f} to {hi:.0f}" for lo, hi in zip(*arm["state"]))
          + f"; jaws {arm['gripper_action'][0]:.0f} to {arm['gripper_action'][1]:.0f}", flush=True)

    parts = make_trainable(vla, dtype, a.seed)
    vla.to(device)
    for m in parts.values():
        m.to(device)
    deg, got = per_unit(a.units), {}
    if test:
        old, new = (Samples(test, n, p, s, a.arm, offsets=1) for n in (before, norm))
        noise = torch.randn(len(new), 3, V.CHUNK, int(s["act_dim"]), generator=torch.Generator().manual_seed(a.seed))
        check = lambda x: score(predict(vla, x, amp, device, noise, min(a.micro_batch, 16), a.flow_steps), x, deg)
        got = {"standing still": score(np.stack([np.tile(new.chunk(k)[0], (V.CHUNK, 1)) for k in range(len(new))]), new, deg),
               "table without pictures": score(table_moves(train, new), new, deg), "before": check(old)}
    log = fit(vla, parts, data, a, amp, device, torch.amp.GradScaler(kind, enabled=prec == "fp16"))
    merge(vla, parts, sd)
    if test:
        got["after"] = check(new)                        # with the weights that are saved
    out.mkdir(parents=True, exist_ok=True)
    args["so100_finetune"] = dict(demos=len(train), held_out=len(test), steps=a.steps, batch=a.batch, seed=a.seed, base_ema=a.ema, **(dict(clean_latent="skip") if clean else {}))
    save(out / "policy.pt", vla, args, step)
    ready = verdict(got) if test else None
    serve = (f"uv run stages/02-base-vla/sim_server.py --ckpt {out / 'policy.pt'} --robot {a.arm} --so100-arm {a.units}" + (" --clean-latent skip" if clean else "") + " --port 8000")
    report = dict(ready=ready, held_out=got, demos=len(train), steps=a.steps, loss_first=round(float(np.mean(log[:25])), 4), loss_last=round(float(np.mean(log[-25:])), 4),
                  arm=arm, units=a.units, minutes=round((time.time() - t0) / 60, 1), serve=serve)
    (out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    if test:
        print(f"\non the {len(test)} held-out demos       match of the move   error (degrees)")
        for k in ("standing still", "table without pictures", "before", "after"):
            print(f"  {k:<26} {got[k]['match']:12.2f} {got[k]['error']:17.1f}")
    print({True: "\nREADY: better than standing still, than the model before and than a table without pictures. The first run on the arm still needs a hand on the power switch.",
           False: "\nNOT READY: it does not beat all three in both columns. Record more demos (25, then 50) and run this again. Do not trust it on the arm.",
           None: "\nNOT CHECKED: no demo was held out."}[ready])
    print(f"wrote {out / 'policy.pt'} in {report['minutes']:g} minutes. Serve it with\n  {serve}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
