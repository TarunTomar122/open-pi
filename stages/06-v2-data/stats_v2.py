# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Normalisation statistics for one packed v2 source: datasets/v2/<source>/meta/stats.json.

Like Bridge's step P6, computed on the `train` episodes only, over the grid rows (so the action
statistics are those of the model-step actions the loader serves). One entry per statistics key:
the source itself, or for the community SO-100/101 sets one entry per set, because their joint
units differ between sets (degrees, or -100 ... 100 with the newer calibration). A set with fewer
than MIN_ROWS training rows uses the entry pooled over the sets of its robot type
("<source>:<robot>") instead.

Each entry holds, for the 7 state and 7 action slots: mean, std, p01, p99, min and max, plus
  state_center  for the angle slots (3, 4, 5 of an end-effector state): the circular mean. The
                loader subtracts it and wraps to -pi ... pi before scaling, so a roll that sits near
                +-pi (DROID, Taco Play) does not jump from one end of the range to the other.
                Its percentiles are those of the centred values.
How the loader uses them (v2_frames.Normaliser): slots 0-5 of state and action map p01 ... p99 to
-1 ... 1 and are clipped; the gripper slot is left alone where the source already gives 1 = open
and 0 = closed, and otherwise maps p01 ... p99 to 0 ... 1 (turned over for the community sets of
sources.GRIPPER_LOW_OPEN_OWNERS). A community set whose gripper spans less than
sources.MIN_GRIPPER_SPAN (state or action, separately) takes the gripper p01 and p99 of its robot
type's pooled entry, so a gripper that never moves stays near one end instead of having its noise
stretched to 0 ... 1; those sets are listed under "gripper_static".

Run from the repo root:  uv run stages/06-v2-data/stats_v2.py --source droid [--out <store root>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from common import atomic_write_json, data_root  # noqa: E402
from convert import wrap  # noqa: E402
from sources import MIN_GRIPPER_SPAN, SOURCES, gripper_low_open  # noqa: E402

MIN_ROWS = 500


def circular_mean(x: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(x).mean(0), np.cos(x).mean(0))


def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    return dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(), p01=np.percentile(x, 1, axis=0).tolist(),
                p99=np.percentile(x, 99, axis=0).tolist(), min=x.min(0).tolist(), max=x.max(0).tolist())


def entry(S: np.ndarray, A: np.ndarray, angles: list[int]) -> dict:
    S = np.array(S, np.float64)
    center = [0.0] * S.shape[1]
    for k in angles:
        c = float(circular_mean(S[:, k]))
        center[k] = c
        S[:, k] = wrap(S[:, k] - c)
    return dict(rows=int(len(S)), state=describe(S), action=describe(A), state_center=center)


def inside_share(S, A, e, angles) -> float:
    """Share of normalised slot-0-5 values that fall in -1 ... 1 before clipping (P6 check 3)."""
    S = np.array(S, np.float64)
    for k in angles:
        S[:, k] = wrap(S[:, k] - e["state_center"][k])
    z = []
    for X, d in ((S, "state"), (A, "action")):
        lo, hi = np.array(e[d]["p01"][:6]), np.array(e[d]["p99"][:6])
        span = np.where(hi - lo > 1e-8, hi - lo, 1.0)
        z.append((2 * (X[:, :6] - lo) / span - 1).ravel())
    z = np.concatenate(z)
    return float(np.mean(np.abs(z) <= 1))


def build(store: Path) -> dict:
    info = json.load(open(store / "meta" / "info.json"))
    angles = info["state_angles"]
    eps = pq.read_table(store / "meta" / "episodes.parquet",
                        columns=["episode", "shard", "split", "stats_key", "robot"]).to_pylist()
    train = {e["episode"]: e["stats_key"] for e in eps if e["split"] == "train"}
    robot_of = {e["stats_key"]: e["robot"] for e in eps}
    by_key: dict[str, list] = {}
    for shard in sorted({e["shard"] for e in eps}):
        t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "state", "action"])
        ep = t["episode"].to_numpy()
        S = t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        A = t["action"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        keys = np.array([train.get(int(e), "") for e in ep], object)
        for k in set(keys.tolist()) - {""}:
            m = keys == k
            by_key.setdefault(k, []).append((S[m], A[m]))
    if not by_key:
        raise ValueError(f"{store}: no training rows")
    pooled_S = np.concatenate([s for v in by_key.values() for s, _ in v])
    pooled_A = np.concatenate([a for v in by_key.values() for _, a in v])
    source = info["source"]
    entries = {source: entry(pooled_S, pooled_A, angles)}
    by_robot: dict[str, list] = {}
    for k, parts in sorted(by_key.items()):
        if k == source:
            continue
        by_robot.setdefault(f"{source}:{robot_of[k]}", []).extend(parts)
        S = np.concatenate([s for s, _ in parts])
        A = np.concatenate([a for _, a in parts])
        if len(S) >= MIN_ROWS:
            entries[k] = entry(S, A, angles)
    # Include sets with no training episodes, without adding their rows to the pools.
    fallback = {}
    for k, robot in robot_of.items():
        if k not in entries:
            rk = f"{source}:{robot}"
            if rk not in by_robot:
                raise ValueError(f"{k}: no training rows for robot {robot}")
            fallback[k] = rk
    for rk, parts in by_robot.items():                # pooled per robot type: small sets, still grippers
        entries[rk] = entry(np.concatenate([s for s, _ in parts]), np.concatenate([a for _, a in parts]), angles)
    static = {}
    if info["gripper_state"] == "minmax" or info["gripper_action"] == "minmax":
        for k in list(entries):
            pooled = entries.get(f"{source}:{robot_of.get(k)}")
            if "/" not in k or pooled is None:        # only the community sets' own entries
                continue
            for d in ("state", "action"):
                e = entries[k][d]
                if e["p99"][6] - e["p01"][6] < MIN_GRIPPER_SPAN:
                    e["p01"][6], e["p99"][6] = pooled[d]["p01"][6], pooled[d]["p99"][6]
                    static.setdefault(k, []).append(d)
    checks = {}
    for k, parts in by_key.items():
        S = np.concatenate([s for s, _ in parts])
        A = np.concatenate([a for _, a in parts])
        checks[k] = round(inside_share(S, A, entries[fallback.get(k, k)] if fallback.get(k, k) in entries
                                       else entries[source], angles), 4)
    stats = dict(source=source, from_split="train", keys=entries, fallback=fallback,
                 dim_mask=info["dim_mask"], state_angles=angles, gripper_action=info["gripper_action"],
                 gripper_state=info["gripper_state"], gripper_static=static,
                 gripper_low_open=sorted(k for k in by_key if gripper_low_open(k)),
                 slot_names=["x", "y", "z", "roll", "pitch", "yaw", "gripper"] if info["action"] == "delta_eef"
                 else ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "(unused)", "gripper"],
                 normalise="slots 0-5: p01..p99 to -1..1, clipped (angle state slots centred first); gripper: "
                           "unchanged if gripper_* is 'none', else p01..p99 to 0..1, clipped",
                 inside_share=checks)
    atomic_write_json(store / "meta" / "stats.json", stats)
    worst = min(checks.values())
    print(f"{source}: {len(entries)} statistics entries ({len(fallback)} small sets use the pooled one, "
          f"{len(static)} still grippers take the pooled gripper range); "
          f"lowest share of normalised values inside -1..1: {100 * worst:.1f}%", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=[s for s in SOURCES if SOURCES[s].kind != "bridge"])
    ap.add_argument("--out", help="the store root, default $OPI_DATA/datasets/v2")
    args = ap.parse_args()
    root = Path(args.out).expanduser() if args.out else data_root() / "datasets" / "v2"
    build(root / args.source)


if __name__ == "__main__":
    main()
