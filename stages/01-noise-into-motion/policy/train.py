# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
# ]
#
# # On Linux, take torch and torchvision from the PyTorch CUDA 12.6 index. The plain PyPI wheels
# # of this torch version are built for CUDA 13, which needs a newer NVIDIA driver than many
# # shared machines have. On a Mac the plain PyPI wheels are used.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Train the stage-1 tiny policy on Bridge (docs/architecture.md, section 5).

Run from the repo root:
  uv run stages/01-noise-into-motion/policy/train.py --run-id s1-tiny-1
  uv run stages/01-noise-into-motion/policy/train.py --overfit 32 --steps 600 --warmup 20 --no-publish   # check 1 of section 5

The data root is $OPI_DATA (default: open-pi-data in the home folder), as in the stage-0 pipeline. The script reads
the training and validation splits through stages/00-set-the-table/data/loader.py.

What it writes:
  <out>/ckpt/latest.pt     everything needed to resume: weights, optimiser, schedule, step, random
                           state. Written every --ckpt-every-min minutes, at the end, and when the
                           job is told to stop. Run the same command again and it resumes from here.
  <out>/final.pt           the weights alone, at the end
  <out>/results.json       the final validation numbers (and test_env, if that split exists)
  <page-out>/runs/<run id>/  the run page files (tools/RUN_FORMAT.md), through tools/run_logger.py,
                           which publishes them every 30 minutes unless --no-publish is given

Precision: bfloat16 autocast on cards that have it (48 GB cards), float16 autocast with loss
scaling on cards that do not (11 GB cards), float32 on a Mac or with --precision fp32.
"""
from __future__ import annotations

import argparse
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
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Sampler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "stages" / "00-set-the-table" / "data"))
sys.path.insert(0, str(REPO / "tools"))
from common import Paths  # noqa: E402
from loader import BridgeFrames  # noqa: E402
from run_logger import RunLogger  # noqa: E402

import model as M  # noqa: E402

DIMS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


# ---------- Data ----------
def collate(samples):
    """Only what the policy reads, as tensors. Module level, so DataLoader workers can use it."""
    return dict(
        image=torch.from_numpy(np.stack([s["image"] for s in samples])),
        state=torch.from_numpy(np.stack([s["state"] for s in samples])),
        actions=torch.from_numpy(np.stack([s["actions"] for s in samples])),
        mask=torch.from_numpy(np.stack([s["action_mask"] for s in samples])),
        text_row=torch.tensor([s["text_row"] for s in samples], dtype=torch.long),
        index=torch.tensor([s["index"] for s in samples], dtype=torch.long),
    )


class Indexed(torch.utils.data.Dataset):
    """BridgeFrames, with each sample's own index added so validation can find its examples."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = self.ds[i]
        s["index"] = i
        return s


class ResumableOrder(Sampler):
    """An endless stream of indices: a fresh random order of the pool for every pass, from a fixed
    seed. It can start at any position, so a resumed run continues the data order exactly where
    the checkpoint left it (position = steps done x batch size)."""

    def __init__(self, pool: np.ndarray, seed: int, start: int = 0):
        self.pool, self.seed, self.start = np.asarray(pool), seed, int(start)

    def __iter__(self):
        n, pos = len(self.pool), self.start
        while True:
            epoch, k = divmod(pos, n)
            order = np.random.default_rng((self.seed, epoch)).permutation(n)
            for i in order[k:]:
                yield int(self.pool[i])
            pos = (epoch + 1) * n


def make_loader(ds, sampler=None, indices=None, batch=256, workers=0, device="cpu"):
    kw = dict(num_workers=workers, collate_fn=collate, pin_memory=device == "cuda")
    if workers > 0:
        kw.update(persistent_workers=sampler is not None, prefetch_factor=4)
    if sampler is not None:
        return DataLoader(Indexed(ds), batch_size=batch, sampler=sampler, drop_last=True, **kw)
    return DataLoader(torch.utils.data.Subset(Indexed(ds), list(indices)), batch_size=batch, shuffle=False, **kw)


def to_device(b, device, text_table):
    out = {k: v.to(device, non_blocking=True) for k, v in b.items() if k != "index"}
    if (b["text_row"] < 0).any():
        raise ValueError("a sample has no text embedding: run stage 0, step P7 (p7_text.py) first")
    out["text"] = text_table[out["text_row"]]
    out["index"] = b["index"]
    return out


# ---------- Precision and hardware ----------
def pick_device(want: str) -> str:
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_precision(want: str, device: str) -> str:
    if want != "auto":
        return want
    if device == "cuda":
        # Native bfloat16 needs compute capability 8.0 or newer. (torch.cuda.is_bf16_supported()
        # also says yes for older cards that only emulate it, slowly.)
        return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return "fp32"


def card_label(device: str) -> str:
    """The hardware for the public run page, as a memory size only."""
    if device == "cuda":
        gib = torch.cuda.get_device_properties(0).total_memory / 2**30
        return f"{round(gib)} GB card"
    return "laptop (test run)"


def autocast(device, precision):
    if precision == "fp32":
        return torch.autocast(device_type=device, enabled=False)
    return torch.autocast(device_type=device, dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


# ---------- Validation ----------
@torch.no_grad()
def validate(model, loader, text_table, norm, mean_raw, device, precision, sample_steps, examples=()):
    """Held-out flow loss, and the error of sampled chunks against the recorded ones.
    The noise and times for each batch come from a generator seeded by the batch number, so every
    checkpoint is measured on the same draws. Errors are over the valid (unpadded) chunk steps:
      norm_*   in the model's units: x ... yaw mapped to -1 ... 1, gripper 0 ... 1
      raw_*    in the dataset's units: metres and radians; gripper 0 ... 1
    The baseline always predicts the average action of the training split (stats.json, "mean")."""
    model.eval()
    lo, hi = torch.tensor(norm.a_lo, device=device), torch.tensor(norm.a_hi, device=device)
    to_raw = lambda a: torch.cat([(a[..., :6].clamp(-1, 1) + 1) / 2 * (hi - lo) + lo, a[..., 6:].clamp(0, 1)], -1)
    base_raw = torch.tensor(mean_raw, device=device, dtype=torch.float32)
    base_norm = torch.tensor(norm.action(mean_raw), device=device, dtype=torch.float32)
    acc = dict(flow=0.0, n_flow=0.0, n=0.0)
    sums = {k: torch.zeros(7, dtype=torch.float64) for k in   # on the CPU: MPS has no float64
            ["norm_mae", "norm_mse", "raw_mae", "base_norm_mae", "base_norm_mse", "base_raw_mae"]}
    grip_ok, base_grip_ok = 0.0, 0.0
    got = {}
    for bi, b in enumerate(loader):
        b = to_device(b, device, text_table)
        g = torch.Generator().manual_seed(10_000 + bi)
        with autocast(device, precision):
            prefix = model.encode(b["image"], b["text"], b["state"])
            loss = M.flow_loss(model, prefix, b["actions"], b["mask"], g)
            noise = torch.randn(b["actions"].shape, generator=g).to(device)
            pred = M.sample_actions(model, prefix, noise, steps=sample_steps)
        m = b["mask"].float()
        nm = m.sum().item()
        acc["flow"] += loss.item() * nm
        acc["n_flow"] += nm
        acc["n"] += nm
        true = b["actions"].float()
        pred_c = torch.cat([pred[..., :6].clamp(-1, 1), pred[..., 6:].clamp(0, 1)], -1)
        w = m[..., None]
        sums["norm_mae"] += ((pred_c - true).abs() * w).sum((0, 1)).cpu().double()
        sums["norm_mse"] += (((pred_c - true) ** 2) * w).sum((0, 1)).cpu().double()
        sums["raw_mae"] += ((to_raw(pred) - to_raw(true)).abs() * w).sum((0, 1)).cpu().double()
        sums["base_norm_mae"] += ((base_norm - true).abs() * w).sum((0, 1)).cpu().double()
        sums["base_norm_mse"] += (((base_norm - true) ** 2) * w).sum((0, 1)).cpu().double()
        sums["base_raw_mae"] += ((base_raw - to_raw(true)).abs() * w).sum((0, 1)).cpu().double()
        closed_true = true[..., 6] < 0.5
        grip_ok += (((pred[..., 6] < 0.5) == closed_true).float() * m).sum().item()
        base_grip_ok += (((base_raw[6] < 0.5) == closed_true).float() * m).sum().item()
        for row, idx in enumerate(b["index"].tolist()):
            if idx in examples:
                got[idx] = dict(image=b["image"][row].cpu().numpy(), true=to_raw(true[row]).cpu().numpy(),
                                pred=to_raw(pred[row]).cpu().numpy())
    model.train()
    n = max(acc["n"], 1)
    per = {k: (v / n).tolist() for k, v in sums.items()}
    mean = lambda v: float(np.mean(v))
    out = dict(
        flow=acc["flow"] / max(acc["n_flow"], 1),
        chunk_steps=int(acc["n"]),
        norm_mse=mean(per["norm_mse"]), base_norm_mse=mean(per["base_norm_mse"]),
        norm_mae=mean(per["norm_mae"]), base_norm_mae=mean(per["base_norm_mae"]),
        gripper_accuracy=grip_ok / n, base_gripper_accuracy=base_grip_ok / n,
        per_dim={k: dict(zip(DIMS, [round(x, 6) for x in v])) for k, v in per.items()},
    )
    out["beats_baseline_mse"] = out["norm_mse"] < out["base_norm_mse"]
    out["beats_baseline_mae"] = out["norm_mae"] < out["base_norm_mae"]
    return out, got


def fixed_subset(n_total: int, n: int, seed: int) -> list[int]:
    if n <= 0 or n >= n_total:
        return list(range(n_total))
    return sorted(np.random.default_rng(seed).choice(n_total, n, replace=False).tolist())


# ---------- Pictures for the run page ----------
TRUE_RGB, PRED_RGB, PAPER = (74, 70, 64), (154, 91, 46), (253, 251, 247)


def draw_example(image: np.ndarray, true: np.ndarray, pred: np.ndarray, path: Path):
    """The camera frame with a small panel in the corner: the x-y path of the 8 recorded actions
    (dark) and of the 8 predicted ones (brown), added up from the current hand position and seen
    from above, and the gripper command per step (filled square = closed). The panel is not drawn
    to the image's scale; the run page plots every number exactly."""
    im = Image.fromarray(image).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    W, H, pad = 104, 118, 6
    x0, y0 = im.width - W - pad, im.height - H - pad
    d.rounded_rectangle([x0, y0, x0 + W, y0 + H], 6, fill=PAPER + (225,))
    d.text((x0 + 6, y0 + 3), "x-y path, 8 steps", fill=(40, 40, 40, 255))
    paths = [np.vstack([[0, 0], np.cumsum(a[:, :2], 0)]) for a in (true, pred)]
    scale = max(1e-4, max(float(np.abs(p).max()) for p in paths)) * 1.1
    cx, cy, r = x0 + W / 2, y0 + 16 + 34, 32
    d.line([cx - r, cy, cx + r, cy], fill=(200, 195, 186, 255))
    d.line([cx, cy - r, cx, cy + r], fill=(200, 195, 186, 255))
    for p, col in zip(paths, (TRUE_RGB, PRED_RGB)):
        pts = [(cx + r * x / scale, cy - r * y / scale) for x, y in p]
        d.line(pts, fill=col + (255,), width=2)
        for px, py in pts[1:]:
            d.ellipse([px - 1.5, py - 1.5, px + 1.5, py + 1.5], fill=col + (255,))
    for row, (a, col) in enumerate(zip((true, pred), (TRUE_RGB, PRED_RGB))):
        yy = y0 + 92 + row * 12
        for k in range(len(a)):
            xx = x0 + 8 + k * 11
            closed = a[k, 6] < 0.5
            d.rectangle([xx, yy, xx + 8, yy + 8], outline=col + (255,), fill=col + (255,) if closed else None)
    im.save(path, quality=90)


# ---------- Checkpoints ----------
def save_checkpoint(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def trim_metrics(run_dir: Path, last_step: int):
    """On resume, drop metric lines logged after the checkpoint, so the curve has no repeats."""
    f = run_dir / "metrics.jsonl"
    if not f.exists():
        return
    keep = []
    for line in f.read_text().splitlines():
        try:
            if int(json.loads(line)["step"]) <= last_step:
                keep.append(line)
        except (ValueError, KeyError):
            pass
    f.write_text("".join(l + "\n" for l in keep))


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="s1-tiny-test", help="lowercase letters, digits and dashes; public")
    ap.add_argument("--out", default=None, help="checkpoints and results (default outputs/stage1/<run id>)")
    ap.add_argument("--page-out", default=None, help="run page folder (default outputs/run-page)")
    ap.add_argument("--data-root", default=None, help="default $OPI_DATA, else open-pi-data in the home folder")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=0, help="split each batch to fit memory (0 = no split)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-resnet", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader workers (-1: up to 8 on a GPU machine, 0 on a Mac)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-samples", type=int, default=4096, help="validation frames during training (0 = all)")
    ap.add_argument("--val-batch", type=int, default=256)
    ap.add_argument("--examples", type=int, default=3, help="validation frames drawn for the run page")
    ap.add_argument("--sample-steps", type=int, default=10, help="Euler steps when sampling")
    ap.add_argument("--ckpt-every-min", type=float, default=30)
    ap.add_argument("--max-hours", type=float, default=0, help="save and stop cleanly after this long (0 = no limit)")
    ap.add_argument("--stop-at", type=int, default=0, help="save and stop at this step without finishing (resume tests)")
    ap.add_argument("--overfit", type=int, default=0, help="train on this many fixed frames only (check 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-final-eval", action="store_true", help="skip the full validation at the end")
    ap.add_argument("--no-publish", action="store_true", help="write the run page files but never push them")
    ap.add_argument("--publish-every-min", type=float, default=30, help="how often to publish the run page "
                    "(publish_run.sh also waits OPI_PUBLISH_EVERY_MIN, default 60, between pushes)")
    args = ap.parse_args()
    t_start = time.time()

    device = pick_device(args.device)
    precision = pick_precision(args.precision, device)
    if precision == "bf16" and device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        sys.exit("this card has no native bfloat16; use --precision fp16 or fp32")
    micro = args.micro_batch or args.batch
    if args.overfit:
        args.batch = micro = args.overfit
    assert args.batch % micro == 0, "--batch must be a multiple of --micro-batch"
    accum = args.batch // micro
    workers = args.workers if args.workers >= 0 else (min(8, max(1, (os.cpu_count() or 2) - 1)) if device == "cuda" else 0)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    out = Path(args.out or REPO / "outputs" / "stage1" / args.run_id)
    page_out = Path(args.page_out or REPO / "outputs" / "run-page")
    ckpt_path = out / "ckpt" / "latest.pt"
    paths = Paths(args.data_root)
    print(f"== stage-1 tiny policy | run {args.run_id} | {device}, {precision}, batch {args.batch} "
          f"({accum} x {micro}), {workers} workers", flush=True)

    # Data
    train_ds = BridgeFrames("train", root=args.data_root)
    val_ds = BridgeFrames("val", root=args.data_root)
    norm = train_ds.norm
    stats = json.load(open(paths.store_meta / "stats.json"))
    mean_raw = np.array(stats["action"]["mean"], np.float32)
    text_table = torch.from_numpy(np.load(paths.store_meta / "text_siglip2_base.npy")).float().to(device)
    n_train_eps = len(np.unique(train_ds.ep))
    print(f"train: {n_train_eps} episodes, {len(train_ds)} frames | val: {len(np.unique(val_ds.ep))} episodes, "
          f"{len(val_ds)} frames | {len(text_table)} instruction embeddings", flush=True)
    # The inverse normalisation must undo the forward one exactly inside the clipping range.
    probe = norm.action(train_ds.action[:4096])
    back = norm.action(norm.action_inverse(probe))
    assert np.abs(back - probe).max() < 1e-5, "normalisation round trip failed"

    # Model and optimiser
    rw = paths.raw_weights / "torchvision" / M.RESNET18_FILE
    model = M.TinyPolicy(resnet_weights=rw if rw.exists() else "imagenet").to(device)
    model.image.to(memory_format=torch.channels_last)
    counts = M.count_parameters(model)
    print(f"parameters: {counts}", flush=True)
    resnet_params, other_params = model.param_groups()
    opt = torch.optim.AdamW([dict(params=resnet_params, lr=args.lr_resnet), dict(params=other_params, lr=args.lr)],
                            betas=(0.9, 0.95), weight_decay=0.0, **({"fused": True} if device == "cuda" else {}))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))
    scaler = torch.amp.GradScaler(device, enabled=precision == "fp16")
    gen = torch.Generator().manual_seed(args.seed + 1)   # flow noise and times (CPU, so resumes match)

    step = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():   # empty when the checkpoint came from a bf16 or fp32 run
            scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen"])
        torch.set_rng_state(ck["torch_rng"])
        step = ck["step"]
        if ck["batch"] != args.batch or ck.get("overfit", 0) != args.overfit:
            sys.exit("the checkpoint was made with another batch size or data setting; use a new --out")
        print(f"resumed from step {step}", flush=True)

    # Which frames train: all of the training split, or a fixed few for the overfit check.
    pool = np.arange(len(train_ds)) if not args.overfit else np.array(fixed_subset(len(train_ds), args.overfit, args.seed))
    sampler = ResumableOrder(pool, args.seed, start=step * args.batch)
    train_loader = make_loader(train_ds, sampler=sampler, batch=micro, workers=workers, device=device)
    val_idx = fixed_subset(len(val_ds), args.val_samples, args.seed + 2)
    example_idx = set(val_idx[:: max(1, len(val_idx) // max(1, args.examples))][: args.examples])
    val_loader = make_loader(val_ds, indices=val_idx, batch=args.val_batch, workers=workers, device=device)

    # Run page
    run_dir = page_out / "runs" / args.run_id
    if step > 0:
        trim_metrics(run_dir, step)
    data_text = (f"the Bridge training split, teleoperated episodes with an instruction "
                 f"({n_train_eps:,} episodes, {len(train_ds):,} frames)")
    if args.overfit:
        data_text = f"{args.overfit} fixed Bridge frames (an overfitting check)"
    log = RunLogger(page_out, args.run_id, args.steps, publish=not args.no_publish,
                    publish_every_hours=args.publish_every_min / 60, info={
        "stage": 1, "stage_name": "Turning noise into motion", "title": "Tiny policy on Bridge",
        "model": "a tiny flow-matching policy", "params": f"{counts['total'] / 1e6:.1f}M",
        "cards": 1, "card": card_label(device), "batch_size": args.batch, "data": data_text,
        "starts_from": "ImageNet weights for the ResNet-18, random weights elsewhere",
        "losses": [{"key": "flow", "label": "Flow matching"}],
        "architecture": "tiny", "highlight": ["image", "transformer"],
        "notes": ("A ResNet-18 reads the camera frame, a frozen SigLIP 2 text embedding stands for the instruction, "
                  "and a small transformer turns random noise into the next 8 actions in 10 steps. "
                  "It should beat always predicting the average action on held-out episodes."),
    })

    # Stop cleanly when the scheduler asks (SIGTERM, SIGUSR1) or the time budget runs out.
    stop = {"why": None}
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda s, f: stop.update(why=f"signal {s}"))

    def checkpoint(at_step):
        save_checkpoint(ckpt_path, dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                        scaler=scaler.state_dict(), gen=gen.get_state(), torch_rng=torch.get_rng_state(),
                                        step=at_step, batch=args.batch, overfit=args.overfit, args=vars(args),
                                        params=counts, saved=datetime.now(timezone.utc).isoformat()))

    def run_validation(at_step, loader, examples=True, split="val"):
        log.status(at_step, "evaluating", message=f"validating at step {at_step}")
        t0 = time.time()
        res, got = validate(model, loader, text_table, norm, mean_raw, device, precision, args.sample_steps,
                            examples=example_idx if examples else ())
        res["seconds"] = round(time.time() - t0, 1)
        print(f"[{split} {at_step}] flow {res['flow']:.4f} | chunk MSE {res['norm_mse']:.4f} (average action "
              f"{res['base_norm_mse']:.4f}) | MAE {res['norm_mae']:.4f} ({res['base_norm_mae']:.4f}) | gripper "
              f"{res['gripper_accuracy']:.3f} ({res['base_gripper_accuracy']:.3f}) | {res['seconds']} s", flush=True)
        if examples and got:
            folder = log.sample_dir(at_step)
            exs = []
            for k, idx in enumerate(sorted(got)):
                g = got[idx]
                draw_example(g["image"], g["true"], g["pred"], folder / f"example-{k}.jpg")
                exs.append({"image": f"{folder.name}/example-{k}.jpg", "instruction": val_ds.episode_instruction[int(val_ds.ep[idx])],
                            "dims": DIMS, "true": np.round(g["true"], 5).tolist(), "pred": np.round(g["pred"], 5).tolist()})
            log.add_checkpoint(at_step, examples=exs)
        return res

    # Training
    model.train()
    it = iter(train_loader)
    last_ckpt, t_log, n_log, loss_log, gnorm_log = time.time(), time.time(), 0, 0.0, 0.0
    first_loss = None
    status = "done"
    try:
        if step == 0 and not args.overfit:
            res = run_validation(0, val_loader)
            log.log(0, val={"flow": round(res["flow"], 5)}, val_detail=_short(res))
            log.publish()   # show the run on the page from the start, not only after the first interval
        while step < args.steps:
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for _ in range(accum):
                b = to_device(next(it), device, text_table)
                with autocast(device, precision):
                    prefix = model.encode(b["image"], b["text"], b["state"])
                    loss = M.flow_loss(model, prefix, b["actions"], b["mask"], gen) / accum
                scaler.scale(loss).backward()
                total += loss.item()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            first_loss = total if first_loss is None else first_loss
            loss_log += total
            gnorm_log += float(gnorm)
            n_log += 1
            if step % args.log_every == 0 or step == args.steps:
                dt = time.time() - t_log
                sps = n_log * args.batch / dt
                lr = opt.param_groups[1]["lr"]
                mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
                print(f"step {step:6d} | flow {loss_log / n_log:.4f} | grad norm {gnorm_log / n_log:.3f} | lr {lr:.2e} | "
                      f"{sps:.0f} samples/s, {dt / n_log:.3f} s/step" + (f" | peak {mem:.1f} GiB" if mem else ""), flush=True)
                log.log(step, loss={"flow": round(loss_log / n_log, 5)}, lr=lr, samples_per_s=round(sps, 1),
                        grad_norm=round(gnorm_log / n_log, 4))
                t_log, n_log, loss_log, gnorm_log = time.time(), 0, 0.0, 0.0
            if not args.overfit and (step % args.val_every == 0 or step == args.steps):
                res = run_validation(step, val_loader)
                log.log(step, val={"flow": round(res["flow"], 5)}, val_detail=_short(res))
                t_log = time.time()
            if time.time() - last_ckpt > args.ckpt_every_min * 60:
                checkpoint(step)
                last_ckpt = time.time()
            if args.max_hours and time.time() - t_start > args.max_hours * 3600:
                stop["why"] = "time budget"
            if args.stop_at and step >= args.stop_at and step < args.steps:
                stop["why"] = f"--stop-at {args.stop_at}"
            if stop["why"]:
                break

        checkpoint(step)
        if stop["why"]:
            print(f"stopping at step {step} ({stop['why']}); run the same command to resume", flush=True)
            log.status(step, "training", message=f"paused at step {step}; resumes in the next job")
            log.publish(force=True, wait=True)
            return
        torch.save(dict(model=model.state_dict(), step=step, params=counts, args=vars(args)), out / "final.pt")
        results = dict(run_id=args.run_id, step=step, params=counts, precision=precision, batch=args.batch,
                       first_train_loss=first_loss, hours=round((time.time() - t_start) / 3600, 3))
        if args.overfit:
            results["overfit_last_loss"] = total
        elif not args.no_final_eval:
            full = make_loader(val_ds, indices=range(len(val_ds)), batch=args.val_batch, workers=workers, device=device)
            results["val_full"] = run_validation(step, full, examples=False)
            try:
                test_ds = BridgeFrames("test_env", root=args.data_root)
                tl = make_loader(test_ds, indices=range(len(test_ds)), batch=args.val_batch, workers=workers, device=device)
                results["test_env_full"] = run_validation(step, tl, examples=False, split="test_env")
            except (ValueError, FileNotFoundError) as e:
                results["test_env_full"] = f"not measured: {e}"
        (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        print(f"wrote {out / 'results.json'}", flush=True)
    except BaseException:
        status = "failed"
        raise
    finally:
        if status == "failed" or not stop["why"]:
            log.close(status, message="stopped by an error; see the job log" if status == "failed" else None)


def _short(res):
    """The validation numbers that go into metrics.jsonl next to the held-out flow loss."""
    keys = ["norm_mse", "base_norm_mse", "norm_mae", "base_norm_mae", "gripper_accuracy", "base_gripper_accuracy"]
    out = {k: round(res[k], 5) for k in keys}
    out["raw_mae"] = {k: round(v, 6) for k, v in res["per_dim"]["raw_mae"].items()}
    return out


if __name__ == "__main__":
    main()
