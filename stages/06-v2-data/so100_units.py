"""In what units does an SO-100/101 set count its arm joints: degrees, or -100 ... 100 of each joint's range? Read off the set's own numbers.

A set that goes past 100 is in degrees, but one that stays below says nothing by its size, and a wrong guess scales its wrist roll 1.8 times
wrong (v2_frames.SO100_DEGREES). The servo tells: a Feetech STS3215 has 4,096 positions a turn, so a joint moves in whole steps of
  degrees   360 / 4096 = 0.08789 (LeRobot's first calibration) or 360 / 4095 = 0.08791 (so_follower, so101_follower with use_degrees),
            the same on every joint;
  percent   200 / (the positions in the joint's calibrated range): 0.0488 on the wrist roll, whose range is the whole turn, and about 0.075 to
            0.09 on the others, another number on every joint.
`joint_step` finds each joint's step from the differences between the values of one episode (a recalibration between episodes moves the
grid), `units` puts the five joints together: degrees, percent, or unsure. An unsure set is not packed and not trained on:
it has no servo steps (simulated, filtered, rounded or resampled states), or counts in radians. On 49 sets of the candidate file (1 January 2027) 33 were
degrees, 12 percent and 4 unsure; 4 of the 33 stay below 100, so their size alone would have said percent. Only so100_v4 is read
this way; the verdicts on the other community sets stay as they are (so100_calib.py)."""
from __future__ import annotations

import numpy as np

DEGREE_STEPS = (360 / 4096, 360 / 4095)
SAME = 4e-5                     # how near a joint's measured step must be to a degree step (they lie 2.1e-5 apart)
ALIKE = 1e-5                    # percent steps as near as this are the same (ranges of 2,300 and 2,301 positions differ by 3.8e-5)
ROLL_STEP = 200 / 4095          # the smallest step a percent joint can have: a range of the whole turn
MOST_STEP = 200 / 800           # the largest: a range of 800 positions (70 degrees)
OFF_GRID = 6e-4                 # how far a difference may lie from a whole number of steps
MANY = 30                       # a difference of more steps than this is not used: the measured step's own error adds up
MIN_GAPS, FIT = 30, 0.95        # differences needed, and the share of them that must lie on the grid
ROLL = 4


def gaps(values, episode) -> np.ndarray:
    """The differences between neighbouring distinct values of one joint, each episode by itself."""
    v, e = np.asarray(values, np.float64), np.asarray(episode)
    order = np.lexsort((v, e))
    v, e = v[order], e[order]
    d = np.diff(v)[e[1:] == e[:-1]]
    return d[d > ROLL_STEP / 2]                       # less is the same position in float32


def joint_step(values, episode) -> float | None:
    """The step between one joint's possible values, or None: too few values, or none fits (filtered, rounded or resampled numbers)."""
    d = gaps(values, episode)
    d = d[d < MANY * MOST_STEP]
    if len(d) < MIN_GAPS:
        return None
    for q in (2, 10, 25, 50):                         # the smallest differences are single steps, on a joint that moves slowly at times
        s = float(np.percentile(d, q, method="lower"))
        near = d[np.abs(d - s) < OFF_GRID]
        s = float(np.median(near))
        if not ROLL_STEP - OFF_GRID <= s <= MOST_STEP:
            continue
        for _ in range(3):                            # sharpen it on the differences of a few steps, then of more
            n = np.round(d / s)
            ok = (n >= 1) & (n <= MANY) & (np.abs(d - n * s) < OFF_GRID)
            if ok.sum() < MIN_GAPS // 2:
                break
            s = float((d[ok] * n[ok]).sum() / (n[ok] ** 2).sum())
        n = np.round(d / s)
        use = n <= MANY
        if use.sum() >= MIN_GAPS and (np.abs(d - n * s)[use] < OFF_GRID).mean() >= FIT and (n == 1).any():
            return s
    return None


def units(state, episode) -> tuple[str, dict]:
    """("degrees" | "percent" | "unsure", dict(why, steps, most)) of a set's states [n, >= 5] (arm joints first) and the episode of each row.
    steps: each joint's step or None; most: the largest |value|."""
    S = np.asarray(state, np.float64)[:, :5]
    if not len(S) or not np.isfinite(S).all():
        return "unsure", dict(why="no rows, or numbers that are not finite", steps=[None] * 5, most=None)
    most = float(np.abs(S).max())
    steps = [joint_step(S[:, j], episode) for j in range(5)]
    degree = [s is not None and min(abs(s - d) for d in DEGREE_STEPS) < SAME for s in steps]
    percent = [s is not None and not g for s, g in zip(steps, degree)]
    got = dict(steps=[None if s is None else round(s, 6) for s in steps], most=round(most, 2))
    nd, np_ = sum(degree), sum(percent)
    said = f"{nd} joints step like a servo in degrees, {np_} in another step"
    if most > 400 or most < 7:
        return "unsure", dict(got, why=f"values up to {most:.1f}: neither degrees nor percent")
    if most > 100.5:                                  # percent ends at 100; a real arm steps, a simulated one does not
        return ("degrees", dict(got, why=f"past 100, {said}")) if nd >= 3 and np_ <= 1 else ("unsure", dict(got, why=f"past 100, but {said}"))
    if nd >= 3 and np_ <= 1 and not percent[ROLL]:
        return "degrees", dict(got, why=said)
    other = [s for s, g in zip(steps, percent) if g]
    if any(sum(abs(s - o) < ALIKE for o in other) >= 3 for s in other):
        return "unsure", dict(got, why=f"{said}, the same on three joints or more: rounded numbers, no servo's range")
    if np_ >= 3 and nd <= 1 and not degree[ROLL]:
        return "percent", dict(got, why=said)
    return "unsure", dict(got, why=said)
