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
# ]
#
# # On Linux, take torch and torchvision from the PyTorch CUDA 12.6 index. The plain PyPI wheels
# # of this torch version are built for CUDA 13, which needs a newer NVIDIA driver than many
# # shared machines have. On a Mac the plain PyPI wheels are used. scipy is for the FAST tokenizer.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Train the stage-2 base model: stage 2a (image-text only) or stage 2b (robot data with
image-text co-training). docs/architecture.md, sections 6.3 and 6.4.

Run from the repo root (--lm qwen3 or --lm granite; the same settings and data for both):
  uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --fetch       # download the pinned weights, then stop
  uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --run-id s2a-qwen3-1
  uv run stages/02-base-vla/gate.py --ckpt outputs/stage2/s2a-qwen3-1/final.pt --run-id s2a-qwen3-1
  uv run stages/02-base-vla/train.py --stage 2b --lm qwen3 --run-id s2b-qwen3-1 \\
      --init outputs/stage2/s2a-qwen3-1/final.pt
  uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --smoke      # a laptop test, a minute or so

Stage 2a. Image-text examples only, next-token loss on the answers at weight 1, two passes over
the training records by default (--passes). Steps 0 to 499: only the projector trains (1e-4);
then the LM layers (2e-5) and the vision encoder (1e-5) join. The word table never trains.
Stage 2b. Starts from a stage-2a checkpoint and adds the state token, the FAST parts and the
action expert. Each step: a robot batch, loss CE_FAST + L_flow; every other step also an
image-text batch drawn with the group shares A 40%, B 20%, C 10%, D 15%, E 15%, whose answer loss
is added at weight 0.1 (0.3 with --high-text-weight). Steps 0 to 999: the new parts and the projector train (1e-4), the LM and
the vision encoder are frozen; then their rates rise linearly from 0 over 2,000 steps to 1e-5
(LM) and 0.05 x 1e-4 = 5e-6 (vision), then stay constant.
Both: AdamW (0.9, 0.95), weight decay 0, gradient clipping at 1.0, float32 weights with bfloat16
autocast, activations recomputed in the LM and the vision encoder. Losses are averaged over the
answer tokens, FAST tokens and valid chunk steps of the whole batch, so splitting a batch into
micro-batches does not change them.

What it writes (as stage 1 does):
  <out>/ckpt/latest.pt   weights, optimiser, step, random state. Every --ckpt-every-min minutes,
                         at the end, and when the job is told to stop. The same command resumes.
                         About 36 to 40 GB at full size.
  <out>/final.pt         the weights alone and the settings, at the end (stage 2b starts from it),
                         and final-step<N>.pt, a second name for the same file that a later
                         continuation (a larger --steps) does not replace
  <out>/results.json
  <page-out>/runs/<run id>/  the run page (tools/RUN_FORMAT.md) through tools/run_logger.py
A run that has finished exits at once when started again, unless --steps asks for more steps;
then it continues from its last checkpoint with the learning rate where it was.

--smoke builds small random models of the same classes and a made-up data root (smoke_data.py)
and trains a few steps on the CPU, for tests on a laptop. smoke_test.py runs the checks.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402  (puts the stage-0 and stage-1 folders on the path)
import fast_tokens as FT  # noqa: E402
import gate as G  # noqa: E402
from batches import Numbered, Prompter, ResumableWeighted, RobotSamples, TextSamples, collate, to_device  # noqa: E402
from common import REVISIONS, Paths, n_cpus  # noqa: E402
from imagetext_loader import STAGE_2B_MIX, ImageTextRecords  # noqa: E402
from loader import BridgeFrames  # noqa: E402

sys.path.insert(0, str(V.REPO / "tools"))
from run_logger import RunLogger  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _stage1_train():
    """The stage-1 training script, for its helpers (sampler, checkpoints, pictures, devices)."""
    path = V.REPO / "stages" / "01-noise-into-motion" / "policy" / "train.py"
    spec = importlib.util.spec_from_file_location("s1_train", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S1T = _stage1_train()
ResumableOrder, save_checkpoint, trim_metrics = S1T.ResumableOrder, S1T.save_checkpoint, S1T.trim_metrics
draw_example, fixed_subset, short_val, DIMS = S1T.draw_example, S1T.fixed_subset, S1T._short, S1T.DIMS

DEFAULTS = {   # per stage: docs/architecture.md, section 6.4
    "2a": dict(lr_new=1e-4, lr_lm=2e-5, lr_vision=1e-5, freeze_steps=500, ramp_steps=0, text_weight=1.0, text_every=1),
    "2b": dict(lr_new=1e-4, lr_lm=1e-5, lr_vision=0.05 * 1e-4, freeze_steps=1000, ramp_steps=2000, text_weight=0.1,
               text_every=2),
}
LM_NAMES = {k: v["name"] for k, v in V.LMS.items()}
# --smoke: settings small enough for a laptop CPU in a minute or two. freeze_steps and ramp_steps
# are short so that the unfreezing and the ramp also run.
SMOKE = dict(steps=8, batch=4, micro_batch=2, text_max_len=160, freeze_steps=2, ramp_steps=2, log_every=1, val_every=4,
             val_samples=8, val_batch=4, gate_vqa=8, gate_box=8, examples=2, sample_steps=3, device="cpu")


# ---------- Hardware ----------
def card_label(device: str) -> str:
    """The hardware for the public page, by memory size only: "71 GB GPU slice" or "48 GB card"."""
    if device != "cuda":
        return "laptop (test run)"
    p = torch.cuda.get_device_properties(0)
    slice_ = "MIG" in p.name or "MIG-" in os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gb = p.total_memory / 1e9 if slice_ else p.total_memory / 2**30
    return f"{round(gb)} GB " + ("GPU slice" if slice_ else "card")


def autocast(device, precision):
    if precision == "fp32":
        return torch.autocast(device_type=device, enabled=False)
    return torch.autocast(device_type=device, dtype=torch.bfloat16)


# ---------- Schedule ----------
class Schedule:
    """Learning rate of each group at optimiser step s (0-based). "new": constant. "lm" and
    "vision": 0 (frozen) before freeze_steps, then a linear ramp over ramp_steps, then constant."""

    def __init__(self, a):
        self.a = a
        self.base = dict(new=a.lr_new, lm=a.lr_lm, vision=a.lr_vision)

    def factor(self, group, s):
        if group == "new":
            return 1.0
        if s < self.a.freeze_steps:
            return 0.0
        if self.a.ramp_steps > 0:
            return min(1.0, (s - self.a.freeze_steps + 1) / self.a.ramp_steps)
        return 1.0

    def lr(self, group, s):
        return self.base[group] * self.factor(group, s)

    def frozen(self, group, s):
        return self.factor(group, s) == 0.0


def groups_of(vla):
    """Optimiser groups. The word table is in none of them."""
    parts = vla.parts()
    new = parts["projector"] + parts.get("state", []) + parts.get("fast", []) + parts.get("expert", [])
    return dict(new=new, lm=parts["lm"], vision=parts["vision"]), parts["word_table"]


def set_trainable(vla, groups, table, sched, s):
    table[0].requires_grad_(False)
    for name, ps in groups.items():
        on = not sched.frozen(name, s)
        for p in ps:
            p.requires_grad_(on)
    return not sched.frozen("vision", s)


# ---------- Data ----------
def loader(ds, sampler, batch, workers, device):
    kw = dict(num_workers=workers, collate_fn=collate, pin_memory=device == "cuda")
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(ds, batch_size=batch, sampler=sampler, drop_last=True, **kw)


def take(it, n):
    return [next(it) for _ in range(n)]


def count(bs, key, fn):
    return float(sum(fn(b[key]).sum().item() for b in bs))


# ---------- Validation ----------
@torch.no_grad()
def validate_text(vla, bs, device, amp):
    s, n, c = 0.0, 0, 0
    vla.eval()
    for b in bs:
        b = to_device(b, device)
        with amp:
            o = vla.text_loss(b)
        s, n, c = s + o["text_sum"].item(), n + o["text_n"], c + o["text_correct"]
    vla.train()
    return dict(text=s / max(n, 1), text_acc=c / max(n, 1), text_tokens=n)


@torch.no_grad()
def validate_robot(vla, val_loader, norm, mean_raw, device, amp, sample_steps, examples=()):
    """As stage 1's validate(): held-out flow loss with fixed noise and times per batch, the FAST
    loss and accuracy, and the sampled chunk's error against the recorded one and against always
    predicting the average action. Errors are over valid chunk steps; norm_* in the model's units,
    raw_* in metres and radians."""
    vla.eval()
    base_raw = torch.tensor(mean_raw, dtype=torch.float32)
    base_norm = torch.tensor(norm.action(mean_raw), dtype=torch.float32)
    acc = dict(flow=0.0, n_flow=0.0, fast=0.0, n_fast=0, fast_correct=0, dropped=0, n=0)
    sums = {k: torch.zeros(7, dtype=torch.float64) for k in
            ["norm_mae", "norm_mse", "raw_mae", "base_norm_mae", "base_norm_mse", "base_raw_mae"]}
    grip_ok = base_grip_ok = 0.0
    got = {}
    for bi, b in enumerate(val_loader):
        b = to_device(b, device)
        g = torch.Generator().manual_seed(10_000 + bi)
        with amp:
            o = vla.robot_loss(b, g)
            noise = torch.randn(b["actions"].shape, generator=g).to(device)
            pred = vla.sample_actions(b, noise, steps=sample_steps).float().cpu()
        acc["flow"] += o["flow_sum"].item()
        acc["n_flow"] += o["flow_n"]
        acc["fast"] += o["fast_sum"].item()
        acc["n_fast"] += o["fast_n"]
        acc["fast_correct"] += o["fast_correct"]
        acc["dropped"] += int(b["fast_dropped"].sum())
        acc["n"] += len(b["actions"])
        true = b["actions"].float().cpu()
        m = b["action_mask"].float().cpu()
        w = m[..., None]
        pred_c = torch.cat([pred[..., :6].clamp(-1, 1), pred[..., 6:].clamp(0, 1)], -1)
        to_raw = lambda a: torch.from_numpy(norm.action_inverse(a.numpy()))
        sums["norm_mae"] += ((pred_c - true).abs() * w).sum((0, 1)).double()
        sums["norm_mse"] += (((pred_c - true) ** 2) * w).sum((0, 1)).double()
        sums["raw_mae"] += ((to_raw(pred) - to_raw(true)).abs() * w).sum((0, 1)).double()
        sums["base_norm_mae"] += ((base_norm - true).abs() * w).sum((0, 1)).double()
        sums["base_norm_mse"] += (((base_norm - true) ** 2) * w).sum((0, 1)).double()
        sums["base_raw_mae"] += ((base_raw - to_raw(true)).abs() * w).sum((0, 1)).double()
        closed = true[..., 6] < 0.5
        grip_ok += (((pred[..., 6] < 0.5) == closed).float() * m).sum().item()
        base_grip_ok += (((base_raw[6] < 0.5) == closed).float() * m).sum().item()
        for row, idx in enumerate(b["index"].tolist()):
            if idx in examples:
                got[idx] = dict(image=b["image"][row].cpu().numpy(), true=to_raw(true[row]).numpy(),
                                pred=to_raw(pred[row]).numpy())
    vla.train()
    n = max(acc["n_flow"], 1)
    per = {k: (v / n).tolist() for k, v in sums.items()}
    mean = lambda v: float(np.mean(v))
    out = dict(flow=acc["flow"] / n, fast=acc["fast"] / max(acc["n_fast"], 1),
               fast_acc=acc["fast_correct"] / max(acc["n_fast"], 1), fast_dropped=acc["dropped"] / max(acc["n"], 1),
               norm_mse=mean(per["norm_mse"]), base_norm_mse=mean(per["base_norm_mse"]),
               norm_mae=mean(per["norm_mae"]), base_norm_mae=mean(per["base_norm_mae"]),
               gripper_accuracy=grip_ok / n, base_gripper_accuracy=base_grip_ok / n,
               per_dim={k: dict(zip(DIMS, [round(x, 6) for x in v])) for k, v in per.items()})
    return out, got


# ---------- Main ----------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=["2a", "2b"])
    ap.add_argument("--lm", default="qwen3", choices=list(V.LMS), help="the language model: qwen3 (Qwen3-1.7B-Base) or granite (Granite-4.0-1B-Base)")
    ap.add_argument("--run-id", default=None, help="lowercase letters, digits and dashes; public")
    ap.add_argument("--init", default=None, help="2b: the stage-2a final.pt to start from ('none' = random, tests only)")
    ap.add_argument("--out", default=None, help="checkpoints and results (default outputs/stage2/<run id>)")
    ap.add_argument("--page-out", default=None, help="run page folder (default outputs/run-page)")
    ap.add_argument("--data-root", default=None, help="default $OPI_DATA (Bridge frame store and derived/imagetext)")
    ap.add_argument("--imagetext-root", default=None, help="if the image-text data is under another root")
    ap.add_argument("--steps", type=int, default=0, help="2a default: --passes over the records; 2b default: 5,000")
    ap.add_argument("--passes", type=float, default=2.0, help="2a: passes over the image-text training records")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=64, help="robot examples per forward pass")
    ap.add_argument("--text-batch", type=int, default=0, help="image-text examples per text step (default --batch)")
    ap.add_argument("--text-micro-batch", type=int, default=0, help="default --micro-batch")
    ap.add_argument("--text-max-len", type=int, default=384, help="tokens per image-text sequence, image included")
    for k in ["lr_new", "lr_lm", "lr_vision", "text_weight"]:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    for k in ["freeze_steps", "ramp_steps", "text_every"]:
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=None)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--fast-scale", type=float, default=10.0)
    ap.add_argument("--fast-dir", default=None, help="a fitted FAST tokenizer (default $OPI_DATA/derived/fast/...)")
    ap.add_argument("--no-checkpointing", action="store_true", help="do not recompute activations")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader workers per stream (-1: 3 on a GPU machine, 0 on a Mac)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-samples", type=int, default=2048, help="2b: validation frames; 2a: held-out records")
    ap.add_argument("--val-batch", type=int, default=64)
    ap.add_argument("--gate-every", type=int, default=1, help="run the short gate check at every n-th validation (0 = never)")
    ap.add_argument("--gate-vqa", type=int, default=1000, help="questions in the short gate check during training")
    ap.add_argument("--gate-box", type=int, default=1000)
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--sample-steps", type=int, default=10)
    ap.add_argument("--ckpt-every-min", type=float, default=60)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--stop-at", type=int, default=0, help="save and stop at this step (resume tests)")
    ap.add_argument("--overfit", type=int, default=0, help="train on this many fixed examples per stream")
    ap.add_argument("--fetch", action="store_true", help="download the pinned weights and tokenizer (and the FAST code), "
                    "then stop; for a login node with internet before jobs on nodes without it")
    ap.add_argument("--high-text-weight", action="store_true",
                    help="2b: image-text loss weight 0.3 instead of 0.1, for when the gate scores drop by more than 5 points")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="laptop test: small random models of the same classes, a made-up data root, a few short steps")
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--publish-every-min", type=float, default=60)
    a = ap.parse_args(argv)
    a.tiny = a.smoke
    if a.smoke:      # small settings, unless given on the command line
        for k, v in SMOKE.items():
            if getattr(a, k) == ap.get_default(k):
                setattr(a, k, v)
        a.no_publish = True
        a.data_root = a.data_root or str(V.REPO / "outputs" / "smoke" / "data")
        a.page_out = a.page_out or str(V.REPO / "outputs" / "smoke" / "run-page")
        if a.stage == "2b" and a.init is None:
            a.init = "none"
    for k, v in DEFAULTS[a.stage].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.high_text_weight:
        a.text_weight = 0.3
    a.text_batch = a.text_batch or a.batch
    a.text_micro_batch = a.text_micro_batch or a.micro_batch
    a.run_id = a.run_id or f"s{a.stage}-{a.lm}-{'smoke' if a.smoke else 'test'}"
    if a.overfit:
        a.batch = a.micro_batch = a.text_batch = a.text_micro_batch = a.overfit
    for big, small in ((a.batch, a.micro_batch), (a.text_batch, a.text_micro_batch)):
        if big % small:
            ap.error("a batch must be a whole number of micro-batches")
    return a


def build_model(a, device):
    """The model at step 0: 2a from the pretrained LM and vision encoder; 2b from a stage-2a
    checkpoint (vision encoder, projector, LM) with new action parts."""
    stage_weights = "random" if a.tiny else "hub"
    if a.stage == "2a":
        what = ("small random stand-ins of the same classes (a laptop test)" if a.tiny else
                f"the pretrained {LM_NAMES[a.lm]} and SigLIP 2; a new projector")
        return V.build(a.lm, "2a", weights=stage_weights, tiny=a.tiny, seed=a.seed), what
    vla = V.build(a.lm, "2b", weights="random", tiny=a.tiny, seed=a.seed)
    if a.init in (None, ""):
        raise SystemExit("stage 2b needs --init <stage-2a final.pt> (or --init none for a test)")
    if a.init == "none":
        return vla, "random weights (a test)"
    ck = torch.load(a.init, map_location="cpu", weights_only=False, mmap=True)
    if ck["args"]["lm"] != a.lm or ck["args"]["tiny"] != a.tiny:
        raise SystemExit(f"--init was trained with {ck['args']['lm']} (tiny={ck['args']['tiny']}), not {a.lm}")
    own = vla.state_dict()
    wanted = {k for k in own if k.startswith(("vision.", "projector.", "lm."))}
    got = {k: v for k, v in ck["model"].items() if k.startswith(("vision.", "projector.", "lm."))}
    missing, extra = wanted - set(got), set(got) - wanted
    if missing or extra:
        raise SystemExit(f"--init does not match: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")
    vla.load_state_dict({**own, **got}, strict=True)
    torch.manual_seed(a.seed + 1)
    vla.match_input_scale(which=("state", "fast"))   # at the size of the (loaded) word table
    return vla, f"the stage-2a checkpoint (step {ck['step']}); new action expert, state token and FAST parts"


def main(argv=None):
    a = parse_args(argv)
    if a.fetch:
        V.fetch(a.lm)
        FT.fast_class()
        print(f"fetched the pinned files for {a.lm}", flush=True)
        return
    t_start = time.time()
    device = S1T.pick_device(a.device)
    precision = a.precision if a.precision != "auto" else ("bf16" if device == "cuda" else "fp32")
    if device == "cuda" and precision == "bf16" and torch.cuda.get_device_capability()[0] < 8:
        sys.exit("this card has no native bfloat16; stage 2 trains in bf16 only")
    amp = autocast(device, precision)
    workers = a.workers if a.workers >= 0 else (max(1, min(3, (n_cpus() - 1) // 2)) if device == "cuda" else 0)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)

    out = Path(a.out or V.REPO / "outputs" / ("smoke" if a.smoke else "stage2") / a.run_id)
    page_out = Path(a.page_out or V.REPO / "outputs" / "run-page")
    ckpt_path = out / "ckpt" / "latest.pt"
    if (out / "results.json").exists() and ckpt_path.exists():
        last = json.loads((out / "results.json").read_text())["step"]
        if a.steps <= last:      # 0 = the default length, which the finished run reached
            print(f"run {a.run_id} finished at step {last}; pass a larger --steps to continue it", flush=True)
            return
    if a.smoke:
        import smoke_data
        smoke_data.make_root(a.data_root)
    paths = Paths(a.data_root)
    it_root = Paths(a.imagetext_root or a.data_root).root
    from transformers import AutoTokenizer
    repo = V.LMS[a.lm]["repo"]
    prompter = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), a.lm)

    # ---- model
    resume = ckpt_path.exists()
    if resume:
        vla = V.build(a.lm, a.stage, weights="random", tiny=a.tiny, seed=a.seed)
        starts_from = None
    else:
        vla, starts_from = build_model(a, device)
    counts = V.count_parts(vla)
    if not a.no_checkpointing:
        V.enable_checkpointing(vla)
    vla.to(device).train()
    sched = Schedule(a)
    groups, table = groups_of(vla)
    opt = torch.optim.AdamW([dict(params=ps, lr=0.0, name=n) for n, ps in groups.items()], betas=(0.9, 0.95),
                            weight_decay=0.0, **({"fused": True} if device == "cuda" else {}))
    gen = torch.Generator().manual_seed(a.seed + 1)          # flow noise and times (CPU, so resumes match)
    step = 0
    if resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        for k in ("lm", "stage", "batch", "text_batch", "overfit", "tiny", "text_every"):
            if ck["args"][k] != getattr(a, k):
                sys.exit(f"the checkpoint was made with {k}={ck['args'][k]}, not {getattr(a, k)}; use a new --run-id")
        vla.load_state_dict(ck["model"], strict=True)
        set_trainable(vla, groups, table, sched, ck["step"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        torch.set_rng_state(ck["torch_rng"])
        step, starts_from = ck["step"], ck["starts_from"]
        del ck
        print(f"resumed from step {step}", flush=True)

    # ---- data
    fast = None
    if a.stage == "2b":
        folder = FT.ensure(paths, a.fast_scale, a.fast_dir)
        fast = FT.Fast(folder)
        fit_info = json.loads((folder / "fit.json").read_text())
        print(f"FAST: {folder.name}, round trip on validation chunks: {json.dumps(fit_info['check'])}", flush=True)
    text_recs = ImageTextRecords("train", root=it_root)
    print(f"image-text records: {len(text_recs)} (Bridge boxes checked by a second detector: {text_recs.bridge_verified})",
          flush=True)
    text_ds = TextSamples(text_recs, prompter, a.text_max_len, seed=a.seed, shuffle_turns=not a.overfit)
    if a.stage == "2a" and not a.steps:
        a.steps = max(1, math.ceil(a.passes * len(text_recs) / a.batch))
    a.steps = a.steps or 5000
    if a.overfit:
        text_pool = np.array(fixed_subset(len(text_recs), a.overfit, a.seed))
        text_inner = lambda start: ResumableOrder(text_pool, a.seed, start)
    elif a.stage == "2a":
        text_inner = lambda start: ResumableOrder(np.arange(len(text_recs)), a.seed, start)
    else:
        w = text_recs.group_weights(STAGE_2B_MIX)
        text_inner = lambda start: ResumableWeighted(w, a.seed, start)
    text_steps_done = step // a.text_every
    tpos = text_steps_done * a.text_batch
    text_loader = loader(text_ds, Numbered(text_inner(tpos), tpos), a.text_micro_batch, workers, device)
    text_it = iter(text_loader)
    robot_it, train_frames, val_loader, norm, mean_raw, example_idx = None, None, None, None, None, set()
    if a.stage == "2b":
        train_frames = BridgeFrames("train", root=a.data_root)
        val_frames = BridgeFrames("val", root=a.data_root)
        norm = train_frames.norm
        mean_raw = np.array(json.load(open(paths.store_meta / "stats.json"))["action"]["mean"], np.float32)
        pool = np.arange(len(train_frames)) if not a.overfit else np.array(fixed_subset(len(train_frames), a.overfit, a.seed))
        robot_loader = loader(RobotSamples(train_frames, prompter, fast), ResumableOrder(pool, a.seed, step * a.batch),
                              a.micro_batch, workers, device)
        robot_it = iter(robot_loader)
        val_idx = fixed_subset(len(val_frames), a.val_samples, a.seed + 2)
        example_idx = set(val_idx[:: max(1, len(val_idx) // max(1, a.examples))][: a.examples])
        val_loader = DataLoader(torch.utils.data.Subset(RobotSamples(val_frames, prompter, fast), val_idx),
                                batch_size=a.val_batch, collate_fn=collate, num_workers=workers)
    heldout = ImageTextRecords("heldout", root=it_root)
    held_idx = fixed_subset(len(heldout), min(a.val_samples, len(heldout)), a.seed + 3)
    held_ds = TextSamples(heldout, prompter, a.text_max_len, shuffle_turns=False)
    held_batches = lambda: (collate([held_ds[i] for i in held_idx[s:s + a.val_batch]]) for s in range(0, len(held_idx), a.val_batch))

    # ---- run page
    run_dir = page_out / "runs" / a.run_id
    if step > 0:
        trim_metrics(run_dir, step)
    lm_name = LM_NAMES[a.lm]
    if a.stage == "2a":
        data_text = f"{len(text_recs):,} image-text training records, about {a.passes:g} passes"
        losses = [{"key": "text", "label": "Answers to image questions (language model)"}]
        title = f"Stage 2a: {lm_name} learns to read images"
        highlight = ["vision", "projector", "lm"]
        notes = (f"The text-only language model {lm_name} learns to read the image tokens that a new projector makes "
                 "from SigLIP 2 features. This part uses image-text examples only, with the loss on the answers. For the "
                 f"first {a.freeze_steps} steps only the projector trains. The learning-rate chart shows the language "
                 "model's rate. Before robot training starts, the model must pass three checks on held-out questions.")
    else:
        n_eps = len(np.unique(train_frames.ep))
        data_text = (f"the Bridge training split ({n_eps:,} episodes, {len(train_frames):,} frames), with image-text "
                     f"examples on every {'other' if a.text_every == 2 else str(a.text_every) + 'th'} step")
        losses = [{"key": "flow", "label": "Flow matching (action expert)"},
                  {"key": "fast", "label": "FAST action tokens (language model)"},
                  {"key": "text", "label": "Image-text answers (language model)"}]
        title = f"Stage 2b: {lm_name} learns to act"
        highlight = ["vision", "projector", "lm", "fast", "expert"]
        notes = ("Robot training with knowledge insulation: the action expert reads every language-model layer through a "
                 "stop-gradient, and the language model learns about actions only from FAST action tokens. For the first "
                 f"{a.freeze_steps} steps we keep the language model and the vision encoder fixed; then their learning rates "
                 f"rise over {a.ramp_steps} steps. Image-text examples come in on every other step at a loss weight of "
                 f"{a.text_weight:g}, so the model keeps what it learned in stage 2a. The learning-rate chart shows the "
                 "language model's rate.")
    if a.overfit:
        data_text = f"{a.overfit} fixed examples (an overfitting check)"
    log = RunLogger(page_out, a.run_id, a.steps, publish=not a.no_publish, publish_every_hours=a.publish_every_min / 60, info={
        "stage": 2, "stage_name": "The base model", "title": title,
        "model": f"{lm_name} with SigLIP 2" + (" and an action expert" if a.stage == "2b" else ""),
        "params": f"{counts['total'] / 1e9:.2f}B", "cards": 1, "card": card_label(device), "batch_size": a.batch,
        "data": data_text, "starts_from": starts_from or "", "losses": losses, "architecture": "base",
        "highlight": highlight, "notes": notes, "lm_name": lm_name,
        "lm_params": f"about {counts['lm'] / 1e9 + counts['word_table'] / 1e9:.2f}B",
    })

    stop = {"why": None}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda s, f: stop.update(why=f"signal {s}"))

    def checkpoint(at):
        save_checkpoint(ckpt_path, dict(model=vla.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                                        torch_rng=torch.get_rng_state(), step=at, args=vars(a), params=counts,
                                        starts_from=starts_from, saved=datetime.now(timezone.utc).isoformat()))

    def run_validation(at):
        log.status(at, "evaluating", message=f"validating at step {at}")
        t0 = time.time()
        row = {}
        tv = validate_text(vla, held_batches(), device, amp)
        row["val"] = {"text": round(tv["text"], 5)}
        detail = dict(text_acc=round(tv["text_acc"], 4))
        if a.stage == "2b":
            res, got = validate_robot(vla, val_loader, norm, mean_raw, device, amp, a.sample_steps, example_idx)
            row["val"].update(flow=round(res["flow"], 5), fast=round(res["fast"], 5))
            detail.update(short_val(res), fast_acc=round(res["fast_acc"], 4), fast_dropped=round(res["fast_dropped"], 4))
            print(f"[val {at}] flow {res['flow']:.4f} | FAST {res['fast']:.3f} (acc {res['fast_acc']:.3f}) | chunk MSE "
                  f"{res['norm_mse']:.4f} (average action {res['base_norm_mse']:.4f}) | MAE {res['norm_mae']:.4f} "
                  f"({res['base_norm_mae']:.4f}) | gripper {res['gripper_accuracy']:.3f}", flush=True)
            if got:
                folder = log.sample_dir(at)
                exs = []
                for k, idx in enumerate(sorted(got)):
                    g = got[idx]
                    draw_example(g["image"], g["true"], g["pred"], folder / f"example-{k}.jpg")
                    exs.append({"image": f"{folder.name}/example-{k}.jpg",
                                "instruction": val_frames.episode_instruction[int(val_frames.ep[idx])], "dims": DIMS,
                                "true": np.round(g["true"], 5).tolist(), "pred": np.round(g["pred"], 5).tolist()})
                log.add_checkpoint(at, examples=exs)
        n_val = getattr(run_validation, "n", 0)
        run_validation.n = n_val + 1
        if a.gate_every and n_val % a.gate_every == 0 and not a.overfit:
            gr = G.run_gate(vla, prompter, it_root, device, amp, a.gate_vqa, a.gate_box, shuffled=False,
                            batch=a.val_batch // 2 or 1)
            row["gate"] = G.gate_metrics(gr)
            detail["gate_seconds"] = gr["seconds"]
        print(f"[val {at}] held-out answers: loss {tv['text']:.4f}, token accuracy {tv['text_acc']:.3f}"
              + (f" | gate check: {row['gate']}" if "gate" in row else "") + f" | {time.time() - t0:.0f} s", flush=True)
        log.log(at, val_detail=detail, **row)
        return row

    print(f"== stage {a.stage} | {a.lm} | run {a.run_id} | {device}, {precision}, batch {a.batch} "
          f"({a.batch // a.micro_batch} x {a.micro_batch}), text batch {a.text_batch} ({a.text_batch // a.text_micro_batch} x "
          f"{a.text_micro_batch}) every {a.text_every} step(s) | {a.steps} steps | {workers} workers", flush=True)
    print("parameters: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)

    # ---- training
    last_ckpt, t_log = time.time(), time.time()
    agg = dict(n=0, samples=0, gnorm=0.0)
    sums = {k: 0.0 for k in ("flow", "fast", "text", "n_text_steps", "fast_tok", "fast_ok", "text_tok", "text_ok",
                             "dropped", "robot")}
    status = "done"
    first = {}
    try:
        if step == 0 and not a.overfit and a.val_every:
            run_validation(0)
            log.publish()
        while step < a.steps:
            vision_on = set_trainable(vla, groups, table, sched, step)
            for g in opt.param_groups:
                g["lr"] = sched.lr(g["name"], step)
            opt.zero_grad(set_to_none=True)
            text_step = (step + 1) % a.text_every == 0
            losses_now = {}
            if a.stage == "2b":
                rb = take(robot_it, a.batch // a.micro_batch)
                n_fast = count(rb, "fast_tgt", lambda t: t >= 0)
                n_flow = count(rb, "action_mask", lambda t: t.float())
                f_sum = fl_sum = 0.0
                for b in rb:
                    b = to_device(b, device)
                    with amp:
                        o = vla.robot_loss(b, gen, train_vision=vision_on)
                        loss = o["fast_sum"] / max(n_fast, 1) + o["flow_sum"] / max(n_flow, 1)
                    loss.backward()
                    f_sum += o["fast_sum"].item()
                    fl_sum += o["flow_sum"].item()
                    sums["fast_ok"] += o["fast_correct"]
                    sums["dropped"] += int(b["fast_dropped"].sum())
                losses_now.update(fast=f_sum / max(n_fast, 1), flow=fl_sum / max(n_flow, 1))
                sums["fast_tok"] += n_fast
                sums["robot"] += a.batch
                agg["samples"] += a.batch
            if text_step:
                tb = take(text_it, a.text_batch // a.text_micro_batch)
                n_text = count(tb, "text_tgt", lambda t: t >= 0)
                t_sum = 0.0
                for b in tb:
                    b = to_device(b, device)
                    with amp:
                        o = vla.text_loss(b, train_vision=vision_on)
                        loss = a.text_weight * o["text_sum"] / max(n_text, 1)
                    loss.backward()
                    t_sum += o["text_sum"].item()
                    sums["text_ok"] += o["text_correct"]
                losses_now["text"] = t_sum / max(n_text, 1)
                sums["text_tok"] += n_text
                sums["n_text_steps"] += 1
                agg["samples"] += a.text_batch
            trainable = [p for ps in groups.values() for p in ps if p.requires_grad]
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, a.clip)
            opt.step()
            step += 1
            for k, v in losses_now.items():
                sums[k] += v
                first.setdefault(k, v)
            agg["gnorm"] += float(gnorm)
            agg["n"] += 1
            if step % a.log_every == 0 or step == a.steps:
                dt = time.time() - t_log
                loss_row = {}
                if a.stage == "2b":
                    loss_row.update(flow=round(sums["flow"] / agg["n"], 5), fast=round(sums["fast"] / agg["n"], 5))
                if sums["n_text_steps"]:
                    loss_row["text"] = round(sums["text"] / sums["n_text_steps"], 5)
                lrs = {g["name"]: g["lr"] for g in opt.param_groups}
                extra = dict(lrs=lrs, grad_norm=round(agg["gnorm"] / agg["n"], 4), samples_per_s=round(agg["samples"] / dt, 1))
                if sums["fast_tok"]:
                    extra.update(fast_acc=round(sums["fast_ok"] / sums["fast_tok"], 4),
                                 fast_dropped=round(sums["dropped"] / max(sums["robot"], 1), 4))
                if sums["text_tok"]:
                    extra["text_acc"] = round(sums["text_ok"] / sums["text_tok"], 4)
                if device == "cuda":
                    extra["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                print(f"step {step:6d} | " + " | ".join(f"{k} {v:.4f}" for k, v in loss_row.items())
                      + f" | grad norm {extra['grad_norm']:.3f} | lr lm {lrs['lm']:.2e} vision {lrs['vision']:.2e} new "
                      f"{lrs['new']:.2e} | {extra['samples_per_s']:.1f} samples/s"
                      + (f" | FAST acc {extra['fast_acc']:.3f}, dropped {extra['fast_dropped']:.3f}" if "fast_acc" in extra else "")
                      + (f" | peak {extra['peak_gib']} GiB" if "peak_gib" in extra else ""), flush=True)
                log.log(step, loss=loss_row, lr=lrs["lm"], **extra)
                t_log = time.time()
                agg = dict(n=0, samples=0, gnorm=0.0)
                sums = {k: 0.0 for k in sums}
            if not a.overfit and a.val_every and (step % a.val_every == 0 or step == a.steps):
                run_validation(step)
                t_log = time.time()
            if time.time() - last_ckpt > a.ckpt_every_min * 60:
                checkpoint(step)
                last_ckpt = time.time()
            if a.max_hours and time.time() - t_start > a.max_hours * 3600:
                stop["why"] = "time budget"
            if a.stop_at and a.stop_at <= step < a.steps:
                stop["why"] = f"--stop-at {a.stop_at}"
            if stop["why"]:
                break

        checkpoint(step)
        if stop["why"]:
            print(f"stopping at step {step} ({stop['why']}); run the same command to resume", flush=True)
            log.status(step, "training", message=f"paused at step {step}; resumes in the next job")
            log.publish(force=True, wait=True)
            return
        final = out / "final.pt"
        save_checkpoint(final, dict(model=vla.state_dict(), step=step, args=vars(a), params=counts, starts_from=starts_from))
        named = out / f"final-step{step:06d}.pt"
        if not named.exists():    # a hard link: no extra disk; save_checkpoint replaces final.pt, never writes into it
            try:
                os.link(final, named)
            except OSError as e:
                print(f"could not link {named.name}: {e}", flush=True)
        results = dict(run_id=a.run_id, stage=a.stage, lm=a.lm, step=step, params=counts, first_losses=first,
                       hours=round((time.time() - t_start) / 3600, 3))
        (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        print(f"wrote {out / 'final.pt'} and results.json", flush=True)
    except BaseException:
        status = "failed"
        raise
    finally:
        if status == "failed" or not stop["why"]:
            log.close(status, message="stopped by an error; see the job log" if status == "failed" else None)


if __name__ == "__main__":
    main()
