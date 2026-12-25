# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""P9: loader smoke test (docs/data.md, step P9).

Draws 10,000 random samples from each of train, val and test_env through a PyTorch DataLoader
with 8 worker processes, the way training will, and reports failures and samples per second.
It also checks the shapes, that every number is finite and inside -1 ... 1 after
normalisation, and that the action chunk stands still (zero deltas, the last gripper command) past an episode's end.
If the Wan latent cache of P8 exists, it also reads the stage-3 targets (frames j + 5 and
j + 10) of 2,000 samples from each of train and val, and checks their shape and values.

Run from the repo root:  uv run stages/00-set-the-table/data/p9_loader_test.py
"""
import argparse
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from common import Checks, Paths, banner
from loader import BridgeFrames


class Guarded(Dataset):
    """Wraps the dataset so a failing sample is counted instead of stopping the test."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        try:
            s = self.ds[i]
            ok = (s["image"].shape == (256, 256, 3) and s["image"].dtype == np.uint8
                  and s["state"].shape == (7,) and s["actions"].shape == (8, 7) and s["action_mask"].shape == (8,)
                  and np.isfinite(s["state"]).all() and np.isfinite(s["actions"]).all()
                  and np.abs(s["state"][:6]).max() <= 1 and np.abs(s["actions"][:, :6]).max() <= 1
                  and isinstance(s["instruction"], str) and s["instruction"] != "")
            return dict(ok=ok, error="" if ok else f"bad sample {i}", image=torch.from_numpy(s["image"]),
                        actions=torch.from_numpy(s["actions"]), mask=torch.from_numpy(s["action_mask"]),
                        has_subtask=s["subtask"] != "", text_row=s["text_row"])
        except Exception:
            return dict(ok=False, error=traceback.format_exc()[-500:], image=torch.zeros(256, 256, 3, dtype=torch.uint8),
                        actions=torch.zeros(8, 7), mask=torch.zeros(8, dtype=torch.bool), has_subtask=False, text_row=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    paths = Paths()
    banner("P9 loader smoke test", paths)
    checks = Checks("p9_loader_test", paths)
    results = {}
    for split in ("train", "val", "test_env"):
        t0 = time.time()
        ds = BridgeFrames(split)
        build = time.time() - t0
        if len(ds) == 0:
            checks.check(f"{split}: has samples", False)
            continue
        # Padding past the end: take the last frame of the first episode.
        last = int(ds.row_start[0] + ds.row_len[0] - 1)
        s = ds[last]
        pad_ok = s["action_mask"].sum() == 1 and np.allclose(
            s["actions"][1:], ds.norm.action(np.r_[np.zeros(6, np.float32), ds.action[last, 6]]))
        n = min(args.samples, len(ds))
        dl = DataLoader(Guarded(ds), batch_size=args.batch, num_workers=args.workers,
                        sampler=RandomSampler(range(len(ds)), num_samples=n, generator=torch.Generator().manual_seed(0)),
                        persistent_workers=False)
        t1 = time.time()
        seen, bad, errors, with_sub, with_text = 0, 0, [], 0, 0
        t_first, n_first = None, 0
        for b in dl:
            if t_first is None:          # time the steady state, after the workers have started
                t_first, n_first = time.time(), len(b["ok"])
            seen += len(b["ok"])
            bad += int((~b["ok"]).sum())
            errors += [e for e in b["error"] if e][:3]
            with_sub += int(b["has_subtask"].sum())
            with_text += int((b["text_row"] >= 0).sum())
        t_end = time.time()
        steady = (seen - n_first) / (t_end - t_first) if seen > n_first and t_end > t_first else float("nan")
        results[split] = dict(frames=len(ds), samples=seen, failures=bad, samples_per_s=round(steady, 1),
                              samples_per_s_with_startup=round(seen / (t_end - t1), 1), worker_start_s=round(t_first - t1, 1),
                              build_s=round(build, 1), with_subtask=with_sub, with_text_row=with_text)
        checks.check(f"{split}: zero failures in {seen} samples", bad == 0 and seen == n,
                     dict(results[split], first_errors=errors[:2]))
        checks.check(f"{split}: the chunk past an episode's end stands still and is masked", bool(pad_ok))
    from latents import latents_dir
    if (latents_dir(paths) / "index.parquet").exists():
        for split in ("train", "val"):
            ds = BridgeFrames(split, latents=True)
            rng = np.random.default_rng(0)
            bad, t0 = 0, time.time()
            idx = rng.choice(len(ds), size=min(2000, len(ds)), replace=False)
            for i in idx:
                z = ds[int(i)]["future_latents"]
                bad += not (z.shape == (2, 16, 32, 32) and z.dtype == np.float16 and np.isfinite(z).all()
                            and np.abs(z).max() > 0)
            checks.check(f"{split}: stage-3 latents of {len(idx)} samples", bad == 0,
                         dict(failures=bad, samples_per_s=round(len(idx) / (time.time() - t0), 1),
                              episodes=len(set(ds.ep.tolist()))))
    else:
        checks.info("stage-3 latents", "no P8 cache yet; not checked")
    checks.finish(dict(results=results))


if __name__ == "__main__":
    main()
