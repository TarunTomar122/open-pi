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
How the loader uses them (v2_frames.Normaliser): slots 0-5 of state and action map p01 ... p99 to (a movement of the arm,
under OPI_V2_ACTION_SCALE=symmetric, -m ... m, m the larger of |p01| and |p99|) to
-1 ... 1; actions are clipped at +-2 (sources.ACTION_CLIP) and the state at +-5 (sources.STATE_CLIP); the gripper slot is
left alone where the source already gives 1 = open and 0 = closed, and otherwise maps p01 ... p99 to
0 ... 1 (turned over for the community sets of sources.GRIPPER_LOW_OPEN_OWNERS). A community set whose gripper spans less than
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
from convert import RELATIVE, ROTATIONS, wrap  # noqa: E402
from sources import MIN_GRIPPER_SPAN, SOURCES, arm_slots, gripper_low_open, gripper_slots  # noqa: E402

MIN_ROWS = 500
POSE_SLOTS = [f"{a}_{j}" for a in ("left", "right") for j in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")]
YAM_SLOTS = [f"{a}_{j}" for a in ("left", "right") for j in ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5",
                                                             "joint_6", "gripper")]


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
    """Share of normalised arm values (slots 0-5, and 7-12 of a second arm) that fall in -1 ... 1 before clipping (P6 check 3)."""
    S = np.array(S, np.float64)
    for k in angles:
        S[:, k] = wrap(S[:, k] - e["state_center"][k])
    arm = [k for k in range(S.shape[1]) if k not in gripper_slots(S.shape[1])]
    z = []
    for X, d in ((S, "state"), (A, "action")):
        lo, hi = np.array(e[d]["p01"])[arm], np.array(e[d]["p99"])[arm]
        span = np.where(hi - lo > 1e-8, hi - lo, 1.0)
        z.append((2 * (X[:, arm] - lo) / span - 1).ravel())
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
        raise SystemExit(f"{store}: no training rows")
    pooled_S = np.concatenate([s for v in by_key.values() for s, _ in v])
    pooled_A = np.concatenate([a for v in by_key.values() for _, a in v])
    source = info["source"]
    entries = {source: entry(pooled_S, pooled_A, angles)}
    fallback = {}
    by_robot: dict[str, list] = {}
    for k, parts in sorted(by_key.items()):
        if k == source:
            continue
        by_robot.setdefault(f"{source}:{robot_of[k]}", []).extend(parts)
        S = np.concatenate([s for s, _ in parts])
        A = np.concatenate([a for _, a in parts])
        if len(S) >= MIN_ROWS:
            entries[k] = entry(S, A, angles)
        else:
            fallback[k] = f"{source}:{robot_of[k]}"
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
                 else POSE_SLOTS if info["embodiment"] in ROTATIONS
                 else YAM_SLOTS if len(info["dim_mask"]) == 14
                 else ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "(unused)", "gripper"],
                 normalise="slots 0-5: p01..p99 to -1..1, clipped (angle state slots centred first); gripper: "
                           "unchanged if gripper_* is 'none', else p01..p99 to 0..1, clipped",
                 inside_share=checks)
    if info["embodiment"] in RELATIVE:                # the arm targets as served: target - state
        from v2_frames import relative_stats
        slots = arm_slots(info["dim_mask"])
        rot = ROTATIONS.get(info["embodiment"], ())
        rel = relative_stats(store, horizon=int(info["horizon"]), slots=slots, rotations=rot)
        stats["relative"] = dict(slots=slots, keys={k or source: dict(p01=lo.tolist(), p99=hi.tolist())
                                                    for k, (lo, hi) in sorted(rel.items())})
        if rot:                                       # these triples are R_state^T R_target, not a difference
            stats["relative"]["rotations"] = list(rot)
        stats["normalise"] = ("arm states: p01..p99 to -1..1, clipped; arm actions: target minus the state of the chunk's "
                              "first row, 'relative' p01..p99 to -1..1, clipped; grippers (slots 6 and 13): absolute, "
                              "p01..p99 to 0..1, clipped")
    atomic_write_json(store / "meta" / "stats.json", stats)
    worst = min(checks.values())
    print(f"{source}: {len(entries)} statistics entries ({len(fallback)} small sets use the pooled one, "
          f"{len(static)} still grippers take the pooled gripper range); "
          f"lowest share of normalised values inside -1..1: {100 * worst:.1f}%", flush=True)
    return stats


def video_only_stats(store: Path) -> dict:
    """The stats.json of a human video store (role video_only): nothing to normalise. The file marks the
    store as ready for v2_frames.build_mix."""
    info = json.load(open(store / "meta" / "info.json"))
    stats = dict(source=info["source"], role="video_only", keys={}, fallback={}, dim_mask=info["dim_mask"], state_angles=[],
                 gripper_action="none", gripper_state="none", normalise="no state, no action")
    atomic_write_json(store / "meta" / "stats.json", stats)
    return stats


HAND_ROWS = 240_000             # chunks sampled over all stores of tracked hands


def human_pose_stats(root: Path, seed: int = 0) -> dict:
    """The stats.json of every tracked-hands store under root (role human_pose), one set of numbers for all: they share
    one robot tag, one pose converter and one FAST tokenizer, so a centimetre must be the same number everywhere.
    Rows are drawn from the train episodes of each store by its share of the mix, only chunks with a tracked hand,
    and each hand's numbers come from the chunks that hold it. States and targets are those hand_pose.serve
    gives the loader."""
    import hand_pose as H
    from convert import relative_target
    from sources import CHUNK, HUMAN_POSE
    from v2_frames import DEFAULT_MIX
    stores = {n: root / n for n, s in SOURCES.items() if s.role == HUMAN_POSE and H.meta_file(root / n, "info.json").exists()
              and json.load(open(H.meta_file(root / n, "info.json"))).get("role") == HUMAN_POSE}
    if not stores:
        raise SystemExit(f"no store with hand poses under {root}")
    rng, tot = np.random.default_rng(seed), sum(DEFAULT_MIX[n] for n in stores)
    S, A, R, ok, rows_of = [], [], [], [], {}
    slots, rot = arm_slots(H.POSE_MASK), ROTATIONS["human_hands"]
    for name, store in stores.items():
        eps = pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "shard", "split"]).to_pylist()
        train = np.array([e["episode"] for e in eps if e["split"] == "train"])
        shards = sorted({e["shard"] for e in eps})
        want = int(np.ceil(HAND_ROWS * DEFAULT_MIX[name] / tot / len(shards)))
        n = 0
        for k in shards:
            t = H.read_sidecar(store, k)
            vec = lambda c, d: t[c].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(len(t), d)
            w, h, o, ep = vec("wrist", 14), vec("head", 6), vec("hand_ok", 2).astype(bool), t["episode"].to_numpy()
            start = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1]
            length = np.diff(np.r_[start, len(ep)])
            first = np.repeat(start, length)
            full = H.full_rows(o, first, first + np.repeat(length, length) - 1, CHUNK)
            at = np.flatnonzero(full.any(1) & np.isin(ep, train))
            for i in rng.permutation(at)[:want]:
                s, a, hands = H.serve(w, h, o, int(i), i + np.arange(1, CHUNK + 1))
                S.append(s), A.append(a), ok.append(hands)
                R.append(relative_target(a[:, slots], s[slots], [slots.index(x) for x in rot]))
            n += min(want, len(at))
        rows_of[name] = n
    S, A, R, ok = (np.stack(x) for x in (S, A, R, ok))
    use = np.repeat(ok, 7, 1)

    def by_slot(X, cols, masks):                      # each number from the rows whose hand is there
        got = [describe(X[masks[:, c]][..., j].reshape(-1, 1)) for j, c in enumerate(cols)]
        return {q: [g[q][0] for g in got] for q in got[0]}
    e = dict(rows=len(S), state=by_slot(S, range(14), use), action=by_slot(A, range(14), use), state_center=[0.0] * 14)
    rel = by_slot(R, slots, use)
    angle = lambda x: float(np.degrees(circular_mean(np.radians(x))))
    centre = [round(angle(S[use[:, c], c]), 1) for c in (3, 4, 5, 10, 11, 12)]
    for name, store in stores.items():
        atomic_write_json(H.meta_file(store, "info.json").with_name("stats.json"), dict(
            source=name, role=HUMAN_POSE, from_split="train", pooled_over=rows_of, keys={name: e}, fallback={}, dim_mask=list(H.POSE_MASK),
            state_angles=[], gripper_action="none", gripper_state="none", slot_names=POSE_SLOTS, angle_means=centre,
            relative=dict(slots=slots, keys={name: dict(p01=rel["p01"], p99=rel["p99"])}, rotations=list(rot)),
            normalise="both wrists in the levelled head frame of the chunk's first row, cm and degrees: states p01..p99 to -1..1, "
                      "clipped; actions: target minus state (rotations R_state^T R_target), 'relative' p01..p99 to -1..1, clipped; "
                      "gripper slots unused"))
    print(f"tracked hands: {len(S):,} chunks ({rows_of}); mean angles {centre} (hand_pose.HAND_CENTER {H.HAND_CENTER.tolist()}); "
          f"relative p01 {np.round(rel['p01'], 1).tolist()} p99 {np.round(rel['p99'], 1).tolist()}", flush=True)
    return dict(rows=rows_of, angle_means=centre, rel_p01=rel["p01"], rel_p99=rel["p99"], state_p01=e["state"]["p01"], state_p99=e["state"]["p99"],
                steep=[round(float((np.abs(S[use[:, c], c]) > 75).mean()), 4) for c in (4, 11)])


def borrowed(store: Path, root: Path, data_root_dir: Path | None = None) -> dict | None:
    """The statistics of a value-only source taken from its sibling (sources.Source.stats_from), so its
    numbers are scaled exactly as the successes it is compared with: droid_fail uses droid's entry;
    soar_fail uses v1's Bridge statistics (the same WidowX, action space and units), with no angle
    centring and the gripper unscaled, as v1's loader does. None if the sibling has no statistics yet
    (then the source's own are computed, and the loader warns)."""
    info = json.load(open(store / "meta" / "info.json"))
    src = SOURCES[info["source"]]
    if not src.stats_from:
        return None
    if src.stats_from == "bridge_v1":
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        from common import Paths
        base = Path(data_root_dir or root.parent.parent)
        p = Paths(base).store_meta / "stats.json"
        if not p.exists():
            return None
        b = json.load(open(p))
        part = lambda d: {q: [float(x) for x in b[d][q][:6]] + [0.0 if q == "p01" else 1.0] for q in ("p01", "p99")}
        e = dict(rows=0, state=part("state"), action=part("action"), state_center=[0.0] * 7)
        out = dict(source=info["source"], from_split="train", stats_from="bridge_v1", stats_path=str(p.relative_to(base)) if p.is_relative_to(base) else p.name,
                   keys={info["source"]: e}, fallback={}, dim_mask=info["dim_mask"], state_angles=[],
                   gripper_action="none", gripper_state="none", gripper_static={}, gripper_low_open=[],
                   normalise="v1 Bridge: slots 0-5 p01..p99 to -1..1, clipped; gripper unchanged")
    else:
        p = root / src.stats_from / "meta" / "stats.json"
        if not p.exists():
            return None
        st = json.load(open(p))
        out = dict(st, source=info["source"], stats_from=src.stats_from, keys={info["source"]: st["keys"][src.stats_from]},
                   fallback={})
        if "relative" in st:                         # two arms: the relative targets' ranges are borrowed too
            out["relative"] = dict(st["relative"], keys={info["source"]: st["relative"]["keys"][src.stats_from]})
    # how much of this store's own numbers fall inside the borrowed range (a check, as for every store)
    S, A = train_rows(store)
    out["inside_share"] = {info["source"]: round(inside_share(S, A, out["keys"][info["source"]], out["state_angles"]), 4)}
    return out


def train_rows(store: Path):
    """The state and action rows of a store's train episodes."""
    eps = pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "shard", "split"]).to_pylist()
    train = {e["episode"] for e in eps if e["split"] == "train"}
    S, A = [], []
    for shard in sorted({e["shard"] for e in eps}):
        t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "state", "action"])
        m = np.isin(t["episode"].to_numpy(), list(train))
        S.append(t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)[m])
        A.append(t["action"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)[m])
    return np.concatenate(S), np.concatenate(A)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=[s for s in SOURCES if SOURCES[s].kind != "bridge"])
    ap.add_argument("--out", help="the store root, default $OPI_DATA/datasets/v2")
    ap.add_argument("--data-root", help="for soar_fail: the data root whose v1 Bridge statistics it borrows")
    args = ap.parse_args()
    root = Path(args.out).expanduser() if args.out else data_root() / "datasets" / "v2"
    store = root / args.source
    if SOURCES[args.source].role == "video_only":
        video_only_stats(store)
        print(f"{args.source}: human video, no state or action to scale", flush=True)
        return
    if SOURCES[args.source].role == "human_pose":
        human_pose_stats(root)
        return
    b = borrowed(store, root, Path(args.data_root).expanduser() if args.data_root else None)
    if b is not None:
        atomic_write_json(store / "meta" / "stats.json", b)
        print(f"{args.source}: statistics borrowed from {b['stats_from']}", flush=True)
        return
    if SOURCES[args.source].stats_from:
        print(f"{args.source}: WARNING {SOURCES[args.source].stats_from} has no statistics yet; using its own "
              "(run stats_v2.py again once it has)", flush=True)
    build(store)


if __name__ == "__main__":
    main()
