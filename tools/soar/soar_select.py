# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Choose the SOAR episodes for v2's value expert: drop broken ones, then pair successes with failures.

SOAR's outcome comes from a vision-language model. Its failures are nearly always right; about a third of its
successes are not (the paper's hand check: precision 0.63, recall 1.0; ours agrees, docs/pilots/2026-12-24-soar.md).
So a claimed success stays only if the gripper shows a grasp, a carry and a release (carried() below). A failure
is never dropped for passing that test: "carried it, but to the wrong place" is what V must learn to tell apart.

Dropped, whatever the outcome:
  text      an instruction that is empty or under two words (soar_index.py blanks a typed e-mail address)
  gripper   a gripper reading in other units (outside -0.1 to 1.15), or stuck while the command closes it
  length    under 20 steps (4 s)
Dropped among claimed successes only:
  no carry  the test above
  drawer    opening and closing a drawer needs no grasp, so the test cannot check those claims

Pairing: in each robot and scene (match_group), as many failures as kept successes, taken first from the same
instruction; a group without both outcomes is left out. So neither the robot, nor the scene, nor (mostly) the
instruction tells V the outcome. Every kept success carried something, so where we can a third of the failures did
too (CARRIED_SHARE; their natural share is about a sixth), or V could read "it carried something" as success.

  soar_select.py --raw <raw>/soar            writes select.parquet, select.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

GRIP_RANGE = (-0.1, 1.15)
EMPTY, OPEN = 0.12, 0.93        # closed on nothing reads about 0.06 to 0.10; fully open 0.95 to 1.0
HOLD_STEPS = 5                  # 1 s
CARRY_M = 0.03                  # the hand moves at least 3 cm while it holds something
MIN_STEPS = 20
CARRIED_SHARE = 1 / 3


def runs(b: np.ndarray):
    d = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0]))
    return zip(d[::2], d[1::2])


def carried(state: np.ndarray) -> bool:
    """True if the gripper stopped part-closed (something between the fingers) for a second, the hand moved at
    least 3 cm meanwhile, and the gripper then opened again."""
    g = state[:, 6]
    still = np.r_[True, np.abs(np.diff(g)) < 0.02]
    for a, b in runs((g > EMPTY) & (g < OPEN) & still):
        if b - a < HOLD_STEPS:
            continue
        width = float(np.median(g[a:b]))
        if np.linalg.norm(state[a:b, :3] - state[a, :3], axis=1).max() < CARRY_M:
            continue
        if (g[b:] > max(0.9, width + 0.05)).any() or (b < len(g) and g[-1] > width + 0.1):
            return True
    return False


def problem(row: dict, state: np.ndarray, action: np.ndarray) -> str | None:
    """Why an episode is unusable, or None."""
    text = row["instruction"]
    if len(text.split()) < 2:
        return "text"
    if row["steps"] < MIN_STEPS:
        return "length"
    g = state[:, 6]
    if g.min() < GRIP_RANGE[0] or g.max() > GRIP_RANGE[1]:
        return "gripper units"
    if (action[:, 6] < 0.5).sum() >= HOLD_STEPS and np.ptp(g) < 0.1:
        return "gripper stuck"
    if row["folder_success"]:
        if "drawer" in text.lower():
            return "success not checkable (drawer)"
        if not carried(state):
            return "success without a carry"
    return None


def norm(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")


def pair(rows: list[dict], seed: int = 20261224) -> list[dict]:
    """As many failures as successes in every match_group, the same instruction first."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(lambda: ([], []))
    for r in rows:
        groups[r["match_group"]][0 if r["success"] else 1].append(r)
    out = []
    for g in sorted(groups):
        ok, bad = groups[g]
        n = min(len(ok), len(bad))
        if n == 0:
            continue
        ok = [ok[i] for i in rng.permutation(len(ok))[:n]]
        pool = {True: defaultdict(list), False: defaultdict(list)}          # carried or not -> instruction -> failures
        for i in rng.permutation(len(bad)):
            pool[bad[i]["carried"]][norm(bad[i]["instruction"])].append(bad[i])
        left = lambda c: [r for v in pool[c].values() for r in v]
        took = []
        for want, part in ((True, ok[: round(n * CARRIED_SHARE)]), (False, ok[round(n * CARRIED_SHARE):])):
            for r in part:
                for c in (want, not want):
                    if pool[c][norm(r["instruction"])]:
                        took.append(dict(pool[c][norm(r["instruction"])].pop(), same_task=True))
                        break
        rest = left(True) + left(False)
        for i in rng.permutation(len(rest))[: n - len(took)]:
            took.append(dict(rest[i], same_task=False))
        out += [dict(r, same_task=True) for r in ok] + took
    return out


def choose(raw: Path):
    from soar_source import match_group
    rows = pq.read_table(raw / "index.parquet").to_pylist()
    m = np.load(raw / "motion.npz")
    S, A, st = m["state"], m["action"], m["start"]
    why, good = Counter(), []
    for i, r in enumerate(rows):
        p = problem(r, S[st[i]:st[i + 1]], A[st[i]:st[i + 1]])
        why[("success" if r["folder_success"] else "failure", p or "kept")] += 1
        if p is None:
            good.append(dict(index=i, folder=r["folder"], instruction=r["instruction"], success=r["folder_success"],
                             match_group=match_group(r["robot_dir"], r["scene"]), policy=r["policy"], steps=r["steps"],
                             first_row=int(st[i]), header_offset=r["header_offset"], compress_size=r["compress_size"],
                             compress_type=r["compress_type"], carried=carried(S[st[i]:st[i + 1]])))
    return rows, why, good, pair(good)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True)
    raw = Path(ap.parse_args().raw).expanduser()
    rows, why, good, sel = choose(raw)
    pq.write_table(pa.Table.from_pylist(sel), raw / "select.parquet", compression="zstd")
    ok = [r for r in sel if r["success"]]
    bad = [r for r in sel if not r["success"]]
    rep = dict(indexed=len(rows), usable=len(good), why={f"{a}: {b}": n for (a, b), n in sorted(why.items())},
               pairs=len(ok), episodes=len(sel), groups=len({r["match_group"] for r in sel}),
               success_steps=sum(r["steps"] for r in ok), failure_steps=sum(r["steps"] for r in bad),
               failures_same_task=sum(r["same_task"] for r in bad), failures_that_carried=sum(r["carried"] for r in bad),
               per_group={g: n for g, n in sorted(Counter(r["match_group"] for r in ok).items())})
    json.dump(rep, open(raw / "select.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
