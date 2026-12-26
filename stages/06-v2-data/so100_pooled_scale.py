"""One scale, in degrees per joint, for the relative arm targets of every SO-100 set ($OPI_V2_SO100_SCALE).

Reads the training rows of each source with the run's own environment (filters, units check, holdout), turns every set into
degrees, pools target - state over the 8 steps with the sources weighed as in $OPI_V2_MIX, and prints the larger of |p01| and
|p99| per joint: the five numbers for OPI_V2_SO100_SCALE. Then how much of the targets that scale clips, against each set's own.

  python so100_pooled_scale.py [--root <data root>/datasets/v2] [--rows 200000] [--out scale.json]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import so100_ee as EE
import v2_frames as F
from load_options import LoadOptions, per_source


def moves(f, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """n rows the loader samples: target - state in degrees [row, step, 5], nan past the episode's end, and each row's set."""
    rows = f.sample_rows if f.sample_rows is not None else np.arange(len(f.ep))
    rows = rng.choice(rows, min(n, len(rows)), replace=False)
    last, steps = (f.row_start + f.row_len - 1)[rows], min(f.chunk_len, f.horizon)
    keys = np.array([f.stats_key[int(e)] for e in f.ep[rows]], object)
    nm = {f.stats_key[int(e)]: f.norm_of[int(e)] for e in np.unique(f.ep[rows])}
    v = np.stack([np.where((rows + j <= last)[:, None], f.action[np.minimum(rows + j, last)][:, :5] - f.state[rows][:, :5], np.nan)
                  for j in range(steps)], 1).astype(np.float64)
    for k, x in nm.items():
        at = keys == k
        v[at] *= (EE.LIMIT / 100 if f.so100_percent(k, x) else 1)
        for t in x.turn:
            if t < 5:
                v[at, :, t] *= -1
    return v, keys


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root) if a.root else F.store_root(argparse.Namespace(data_root=None))
    opts, mix, rng = LoadOptions.from_env().resolved(root), per_source(os.environ["OPI_V2_MIX"]), np.random.default_rng(0)
    V, K = [], []
    for s, w in mix.items():
        v, k = moves(F.V2Frames(s, "train", root=root, options=opts), 10 ** 9, rng)
        at = rng.choice(len(v), int(round(a.rows * w / sum(mix.values()))))          # with replacement: the mix's shares
        V.append(v[at]), K.append(k[at])
    V, K = np.concatenate(V), np.concatenate(K)
    scale = np.round(np.abs(np.nanpercentile(V.reshape(-1, 5), [1, 99], axis=0)).max(0), 1)
    clip = {k: float((np.abs(x[np.isfinite(x).all(-1)]) > scale).mean()) for k in sorted(set(K)) for x in [V[K == k]] if (K == k).sum() >= 100}
    used = {k: (np.abs(np.nanpercentile(V[K == k].reshape(-1, 5), [1, 99], axis=0)).max(0) / scale).tolist() for k in clip}
    c, u = np.array(list(clip.values())), np.array(list(used.values()))
    print("OPI_V2_SO100_SCALE=" + ",".join(f"{x:g}" for x in scale))
    print(f"clipped: {100 * np.mean(np.abs(V[np.isfinite(V)].reshape(-1, 5)) > scale):.2f}% of targets; per set median {100 * np.median(c):.2f}%, "
          f"p95 {100 * np.percentile(c, 95):.1f}%, most {100 * c.max():.1f}%")
    print("a set's own scale / the pooled one, per joint: p10 " + " ".join(f"{x:.2f}" for x in np.percentile(u, 10, 0)) + " | median "
          + " ".join(f"{x:.2f}" for x in np.median(u, 0)) + " | p90 " + " ".join(f"{x:.2f}" for x in np.percentile(u, 90, 0)))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(scale=scale.tolist(), clipped=clip, own_over_pooled=used), indent=1) + "\n")


if __name__ == "__main__":
    main()
