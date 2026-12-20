# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""P6: normalisation statistics (docs/data.md, step P6).

Computed on the training split of the stage 1-4 episode set (teleoperated, with an instruction,
matched). For every action and state number: mean, standard deviation, 1st and 99th percentiles,
minimum and maximum. Written to datasets/bridge_jpeg/meta/stats.json.

How they are used (loader.Normaliser): the first 6 action numbers and the 6 motion numbers of the
state are mapped from their 1st-99th percentile range to -1 ... 1 and clipped. The gripper action
(1 = open, 0 = closed) is not normalised. The state's padding number is dropped. Simulator data
reuses these numbers; there are never separate simulator statistics.

The standard Bridge fixes are already in the IPEC copy and must not be applied again. Check 1
shows that each action already equals the next state minus the current one.

Run from the repo root:  uv run stages/00-set-the-table/data/p6_stats.py
"""
import argparse
import random

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import CHUNK_SIZE, Checks, Paths, atomic_write_json, banner

SEED = 0


def describe(x: np.ndarray) -> dict:
    return dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(), p01=np.percentile(x, 1, axis=0).tolist(),
                p99=np.percentile(x, 99, axis=0).tolist(), min=x.min(0).tolist(), max=x.max(0).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.parse_args()
    paths = Paths()
    banner("P6 statistics", paths)
    checks = Checks("p6_stats", paths)

    et = pq.read_table(paths.store_meta / "episode_table.parquet")
    et = et.filter(pc.and_(pc.equal(et["split"], "train"), pc.and_(pc.equal(et["src"], "bridge_teleop"), et["has_instruction"])))
    eps = np.sort(et["episode_index"].to_numpy())
    want = set(eps.tolist())
    states, actions, ep_of = [], [], []
    for c in sorted(set((eps // CHUNK_SIZE).tolist())):
        t = pq.read_table(paths.chunk_table(c), columns=["episode_index", "frame_index", "observation.state", "action"])
        t = t.filter(pc.is_in(t["episode_index"], pa.array(eps)))
        t = t.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
        states.append(t["observation.state"].combine_chunks().values.to_numpy().reshape(-1, 8))
        actions.append(t["action"].combine_chunks().values.to_numpy().reshape(-1, 7))
        ep_of.append(t["episode_index"].to_numpy())
    S, A, E = np.concatenate(states).astype(np.float64), np.concatenate(actions).astype(np.float64), np.concatenate(ep_of)
    print(f"{len(eps)} episodes, {len(S)} frames", flush=True)
    checks.check("every selected episode has frames in the store", len(np.unique(E)) == len(eps))

    stats = dict(action=describe(A), state=describe(S), episodes=len(eps), frames=len(S),
                 from_split="train", episode_set="teleoperated, with an instruction, matched",
                 action_names=["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
                 state_names=["x", "y", "z", "roll", "pitch", "yaw", "pad", "gripper"],
                 normalise="action[:6] and state[:6]: 1st-99th percentile to -1..1, clipped; gripper not normalised; "
                           "state pad (index 6) dropped")
    atomic_write_json(paths.store_meta / "stats.json", stats)

    # 1. The action is the next state minus the current one (the fix is present exactly once).
    starts = np.flatnonzero(np.r_[True, E[1:] != E[:-1]])
    bounds = list(zip(starts, np.r_[starts[1:], len(E)]))
    def worst(b):
        s, e = b
        return float(np.abs(A[s:e - 1, :6] - np.diff(S[s:e, :6], axis=0)).max()) if e - s > 1 else 0.0
    rng = random.Random(SEED)
    sample = rng.sample(bounds, min(100, len(bounds)))
    w100 = max(worst(b) for b in sample)
    checks.check("1. on 100 episodes, action[:-1, :6] equals diff(state[:, :6]) within 1e-5", w100 <= 1e-5, f"largest gap {w100:.2e}")
    all_w = np.array([worst(b) for b in bounds])
    checks.info("same test over every training episode", {"episodes_over_1e-5": int((all_w > 1e-5).sum()),
                                                              "largest_gap": float(all_w.max())})

    # 2. Percentiles from a separate random 10% of training episodes agree within 3% of the range.
    sub_eps = set(rng.sample(sorted(want), max(1, len(want) // 10)))
    m = np.isin(E, list(sub_eps))
    worst_rel = 0.0
    for name, X in (("action", A[:, :6]), ("state", S[:, :6])):
        lo, hi = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
        lo2, hi2 = np.percentile(X[m], 1, axis=0), np.percentile(X[m], 99, axis=0)
        rel = np.maximum(np.abs(lo2 - lo), np.abs(hi2 - hi)) / (hi - lo)
        worst_rel = max(worst_rel, float(rel.max()))
    checks.check("2. 1st and 99th percentiles of a random 10% agree within 3% of the range", worst_rel <= 0.03,
                 f"largest difference {100 * worst_rel:.2f}% of the range")

    # 3. Most normalised values fall inside -1 ... 1 (before clipping).
    def unclipped(X, d):
        lo, hi = np.array(stats[d]["p01"][:6]), np.array(stats[d]["p99"][:6])
        return 2 * (X[:, :6] - lo) / (hi - lo) - 1
    z = np.concatenate([unclipped(A, "action").ravel(), unclipped(S, "state").ravel()])
    inside = float(np.mean(np.abs(z) <= 1))
    checks.check("3. over 95% of normalised training values fall in -1 ... 1", inside > 0.95, f"{100 * inside:.2f}%")
    checks.info("gripper action values seen", sorted(set(np.round(np.unique(A[:, 6]), 3).tolist()))[:10])
    checks.info("state padding number is always 0", bool(np.all(S[:, 6] == 0)))
    checks.finish()


if __name__ == "__main__":
    main()
