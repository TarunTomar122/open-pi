"""Steps that the person did, not the robot, in a store of a robot working beside a person (HABIT).

HABIT's step labels come from a pedal, so a step's text can say "put an item into the box" while the robot waits and the person does it. The policy
would learn to stand still on that text. A step counts as done by the person when all three hold:

  text     it begins with a verb of handling (VERBS). "release" and "lift both hands away" need no held object and never count
  grippers both stay over OPEN (95 of 100) in every row, measured and commanded: the robot holds nothing at any moment
  arms     neither hand's positions in the step fill a box with a diagonal of NEAR (10 cm) or more: small drifts, no reach. Open
           grippers alone are not enough: the robot also spreads flaps, presses and shuts lids with open hands (S5696, S8186, S8097), over 30 cm of travel

Its rows are not drawn (the filter list's skip_rows). An episode in which every step is one leaves, and so does a whole scenario when more than half of
its rows are in such steps, both with the reason human_done. An open step in which an arm did move is counted as "open_moved", for a person to look at.

filter_v2.py applies this to the sources in SCREENED. A dry run that writes nothing to the volume:
  modal run stages/06-v2-data/habit_modal.py::screen --out <folder>
What it cannot see: a person who does the step while the robot moves for another reason, and an arm that holds something meanwhile. Look at the sheets.
"""
from __future__ import annotations

import re

import numpy as np

SCREENED = ("habit",)
OPEN, NEAR, MOST = 95.0, 10.0, 0.5
REASON = "human_done"
VERBS = re.compile(r"^(?!lift both hands)(put|pick|take|clean|move|lift|dust|hand|fold|press|close|open|offer|spread|stack|grab|push|grasp|pull|hold|"
                   r"place|pack|wipe|insert|pour|turn)\b", re.I)


def reach(xyz) -> float:
    """The diagonal of the box around the positions (the store's units, centimetres)."""
    return float(np.linalg.norm(np.ptp(np.asarray(xyz, np.float64), axis=0))) if len(xyz) else 0.0


def judge(state, action, a: int, b: int, text: str) -> str:
    """"" (the robot's, or nothing to judge), "human" or "open_moved" for the rows [a, b) of an episode; 14 numbers, grippers 100 = open."""
    if b <= a or not VERBS.match((text or "").strip()):
        return ""
    if min(state[a:b][:, [6, 13]].min(), action[a:b][:, [6, 13]].min()) <= OPEN:
        return ""
    return "human" if max(reach(state[a:b, o: o + 3]) for o in (0, 7)) < NEAR else "open_moved"


def screen(state, action, rows, texts) -> dict:
    """An episode's steps: human (how many the person did), open_moved, steps, and skip, the rows of the first kind as [a0, b0, a1, b1, ...]."""
    out = dict(steps=len(rows or ()), human=0, open_moved=0, skip=[])
    for a, b, t in zip(rows or (), [*(rows or ())[1:], len(state)], texts or ()):
        v = judge(state, action, a, b, t)
        out["open_moved"] += v == "open_moved"
        if v == "human":
            out["human"] += 1
            if out["skip"] and out["skip"][-1] == a:
                out["skip"][-1] = int(b)
            else:
                out["skip"] += [int(a), int(b)]
    return out


def skipped(pairs) -> int:
    return sum(b - a for a, b in zip(pairs[::2], pairs[1::2]))


def decide(found: list[dict]):
    """found: an entry of filter_v2.run_source per episode, with scenario and screen. Adds the reason human_done, and skip_rows where the episode stays."""
    share = {}
    for x in found:
        s = share.setdefault(x["scenario"], [0, 0])
        s[0] += skipped(x["screen"]["skip"])
        s[1] += x["n_rows"]
    for x in found:
        c, (human, rows) = x["screen"], share[x["scenario"]]
        if human > MOST * rows or c["steps"] and c["human"] == c["steps"]:
            x["reasons"].append(REASON)
        else:
            x["skip_rows"] = c["skip"]


def table(found: list[dict]) -> list[dict]:
    """A line per scenario: its steps, the person's, the rows that go, and the verdict."""
    out = []
    for s in sorted({x["scenario"] for x in found}, key=lambda s: (len(s), s)):
        X = [x for x in found if x["scenario"] == s]
        human, gone = sum(x["screen"]["human"] for x in X), [x for x in X if REASON in x["reasons"]]
        lost = sum(x["n_rows"] if REASON in x["reasons"] else skipped(x["screen"]["skip"]) for x in X)
        out.append(dict(scenario=s, episodes=len(X), rows=sum(x["n_rows"] for x in X), steps=sum(x["screen"]["steps"] for x in X), human_steps=human,
                        open_moved=sum(x["screen"]["open_moved"] for x in X), episodes_dropped=len(gone), rows_dropped=lost,
                        verdict="drop scenario" if len(gone) == len(X) else "drop steps" if human else "keep"))
    return out
