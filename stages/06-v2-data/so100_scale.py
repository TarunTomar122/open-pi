# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""The one scale, in degrees per joint, of the relative SO-100/101 arm targets (load_options.SO100_SCALE).

Reads the rows that a run draws from the train episodes of the community stores (its filters, its calibration check, its
trims, no near-still chunk), turns every set into degrees and to one direction, and pools target minus state over the valid
steps of the chunk, each store weighed as in the mix. The scale of a joint is the larger of |p01| and |p99|, so 0 stays "do not
move". Then it says how often that scale is passed (|x| > 1) and how often the loader clips (|x| > --clip), by joint, store
and set, and how the ArmnetBench stores compare. Only tables are read, no pictures; about two minutes.

  uv run stages/06-v2-data/so100_scale.py --data <datasets/v2> [--filter <folder>] [--out scale.json]

A new scale needs a FAST refit, and no run can be resumed across it.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import so100_calib as K  # noqa: E402
import v2_frames as F  # noqa: E402
from load_options import SO100_SCALE, LoadOptions  # noqa: E402

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
FITTED = ("so100_v1", "so100_v2", "so100_v3")                  # the stores the scale comes from
COMPARED = ("armnetbench", "armnetbench_fail")                 # the rest of the family, which is served with it


def moves(f, calib: str) -> tuple[np.ndarray, np.ndarray]:
    """(target minus state in degrees [rows, steps, 5], every joint counted as the model sees it, nan past the episode's end;
    the statistics key of each row) for the rows V2Frames f draws samples from."""
    rows = f.sample_rows if f.sample_rows is not None else np.arange(len(f.ep))
    last, steps = (f.row_start + f.row_len - 1)[rows], min(f.chunk_len, f.horizon)
    v = np.stack([np.where((rows + j <= last)[:, None], f.action[np.minimum(rows + j, last)][:, :5] - f.state[rows][:, :5], np.nan)
                  for j in range(steps)], 1).astype(np.float64)
    eps, inv = np.unique(f.ep[rows], return_inverse=True)
    keys = np.array([f.stats_key[int(e)] for e in eps], object)[inv]
    stats = json.loads((f.dir / "meta" / "stats.json").read_text())
    norm = {f.stats_key[int(e)]: f.norm_of[int(e)] for e in eps}
    for k in norm:
        at = keys == k
        one = F.SO100_DEGREES if F.so100_percent(calib, f.source, k, stats) else np.ones(5)
        sign = np.array([-1 if t in norm[k].turn else 1 for t in range(5)])
        v[at] *= one * sign
    return v, keys


def ends(parts: list[np.ndarray], weights=None) -> np.ndarray:
    """[2, 5]: p01 and p99 per joint over the valid targets of the stores, each store weighed by its weight, however large it is.
    Every row counts and nothing is drawn, so the same stores give the same numbers."""
    parts = [p.reshape(-1, 5) for p in parts]
    parts = [p[np.isfinite(p[:, 0])] for p in parts]
    w = np.concatenate([np.full(len(p), x / len(p)) for p, x in zip(parts, weights or [1.0] * len(parts))])
    x = np.concatenate(parts)
    return np.stack([np.quantile(x[:, j], [0.01, 0.99], weights=w, method="inverted_cdf") for j in range(5)], 1)


def spread(parts, weights=None) -> np.ndarray:
    """The larger of |p01| and |p99| per joint."""
    return np.abs(ends(parts, weights)).max(0)


def over(v: np.ndarray, limit) -> np.ndarray:
    """The share of the valid targets past the limit, per joint."""
    x = v.reshape(-1, 5)
    return (np.abs(x[np.isfinite(x[:, 0])]) > limit).mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the store root, datasets/v2")
    ap.add_argument("--filter", default=None, help="filter_v2.py's lists (default: as the loader finds them)")
    ap.add_argument("--clip", type=float, default=2.0, help="the run's --action-clip")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.filter:
        os.environ["OPI_V2_FILTER"] = a.filter
    root = Path(a.data).expanduser()
    opts = LoadOptions.from_env().resolved(root)
    print(f"calibration file {K.digest(opts.calib)} ({opts.calib}), filter lists {opts.filter_dir}")
    got, percent = {}, {}
    for s in FITTED + COMPARED:
        if not (root / s / "meta" / "stats.json").exists():
            print(f"{s}: not here, skipped")
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            f = F.V2Frames(s, "train", root=root, options=opts)
        got[s] = moves(f, opts.calib)
        stats = json.loads((f.dir / "meta" / "stats.json").read_text())
        percent[s] = sum(F.so100_percent(opts.calib, s, k, stats) for k in set(got[s][1].tolist()))
    fitted = [s for s in FITTED if s in got]
    if not fitted:
        raise SystemExit("no community store found")
    w = [F.DEFAULT_MIX[s] for s in fitted]
    parts = [got[s][0] for s in fitted]
    lo, hi = ends(parts, w)
    exact = np.maximum(np.abs(lo), np.abs(hi))
    scale = np.round(exact, 1)
    pooled = lambda limit: sum(x * over(v, limit) for v, x in zip(parts, w)) / sum(w)
    fmt = lambda x, p=1: "  ".join(f"{y:7.{p}f}" for y in x)
    print("joints                             " + "  ".join(f"{j[-7:]:>7}" for j in JOINTS))
    print(f"pooled p01                         {fmt(lo)}\npooled p99                         {fmt(hi)}")
    print("SO100_SCALE = " + ",".join(f"{x:g}" for x in scale) + ("" if ",".join(f"{x:g}" for x in scale) == SO100_SCALE else f"   (load_options.py has {SO100_SCALE})"))
    print(f"pooled, % over 1                   {fmt(100 * pooled(scale), 2)}\npooled, % clipped at {a.clip:g}             {fmt(100 * pooled(a.clip * scale), 2)}")
    if "armnetbench" in got:
        print(f"with ArmnetBench's wins pooled in  {fmt(spread([*parts, got['armnetbench'][0]], [*w, F.DEFAULT_MIX['armnetbench']]))}")
    out = dict(scale=scale.tolist(), exact=exact.tolist(), p01=lo.tolist(), p99=hi.tolist(), calib=K.digest(opts.calib), stores={})
    for s, (v, keys) in got.items():
        own = spread([v])
        sets = sorted(set(keys.tolist()))
        print(f"{s}: {len(v):,} rows, {len(sets)} sets, {percent[s]} in -100 ... 100")
        print(f"  own spread (degrees)             {fmt(own)}\n  % over 1                         {fmt(100 * over(v, scale), 2)}\n"
              f"  % clipped at {a.clip:g}                  {fmt(100 * over(v, a.clip * scale), 2)}\n"
              f"  mean |x| over the chunk          {fmt(np.nanmean(np.abs(v), axis=(0, 1)) / scale, 3)}")
        out["stores"][s] = dict(rows=len(v), sets=len(sets), percent_sets=percent[s], spread=own.tolist(), over_1=over(v, scale).tolist(),
                                clipped=over(v, a.clip * scale).tolist(), mean=(np.nanmean(np.abs(v), axis=(0, 1)) / scale).tolist())
        if len(sets) > 1:
            each = np.array([over(v[keys == k], a.clip * scale) for k in sets])
            near = np.array([np.abs(np.nanpercentile(v[keys == k].reshape(-1, 5), [1, 99], axis=0)).max(0) for k in sets]) / scale
            print(f"  a set's spread / scale, p10      {fmt(np.percentile(near, 10, 0), 2)}\n                          median   {fmt(np.median(near, 0), 2)}\n"
                  f"                          p90      {fmt(np.percentile(near, 90, 0), 2)}\n"
                  f"  sets clipped over 1% on a joint: {int((each.max(1) > 0.01).sum())}, over 5%: {int((each.max(1) > 0.05).sum())}, most {100 * each.max():.1f}%")
            out["stores"][s].update(sets_over_1pct=[k for k, e in zip(sets, each) if e.max() > 0.01])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
