"""Start states for direct practice on the four SimplerEnv WidowX tasks (side run s5-direct-simpler-1).

  python tools/sim_practice/direct_states.py write --out DIR          # practice, dev and test lists + the check
  python tools/sim_practice/direct_states.py extend --out DIR         # append the big-turn practice states and the matched dev states
  python tools/sim_practice/direct_states.py check --out DIR          # the check again, on the written files

extend keeps every written state and its id, and appends (27 Dec, after round 1 lost on objects turned by 90 degrees):
  practice 3000 ...  N_TURN states whose object needs a wrist turn of TURN_BAND degrees (the eggplant: its hard yaws)
  dev      100 ...   N_MATCH states with the turns of the standard test, in equal parts (within 20 degrees), and source
                     and target at least 0.13 m apart on the table; never near a standard state, as every other

The test states are the 24 standard episodes of each task (SimplerEnv's own grids, copied below from
put_on_in_scene.py) and are only ever scored. Practice and dev states are drawn at random inside the same
region as each task's standard grid, and none may be near a test state: a state counts as near when the
source is within R metres of a test source, the target within R of a test target and the source's turn
within THETA of the test turn (all three at once). Dev states (for keep or drop) are drawn the same way from
their own random stream; they are fresh draws, never one of the practice states (the eggplant's region is so small
that a distance rule between dev and practice states could not be met).

A state is [source x, source y, target x, target y, source yaw, target yaw] in metres and radians; the
quaternions SimplerEnv wants come from yaw alone (rotation about z), as in its own lists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TASKS = ("widowx_spoon_on_towel", "widowx_carrot_on_plate", "widowx_stack_cube", "widowx_put_eggplant_in_basket")
SEEDS = (0, 1, 2)
N_PRACTICE, N_DEV = 3000, 100
N_TURN, N_MATCH = 3000, 96
TURN_BAND = (45.0, 90.0)          # degrees of wrist turn
EGG_HARD = (-45.0, -15.0)         # the eggplant's yaws with the fewest wins
VERSION = 1


def _corners(center, half):
    g = (np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) * 2 - 1) * np.asarray(half, float) + np.asarray(center, float)
    return [np.array([a, b]) for i, a in enumerate(g) for j, b in enumerate(g) if i != j]


# Each task: SimplerEnv's xy_configs and the source yaws of its quat_configs (episode e = xy e // nq, yaw e % nq),
# the practice region, how far apart source and target must be, and the near-rule's R and THETA.
SPEC = {
    "widowx_spoon_on_towel": dict(
        xy=_corners((-0.16, 0.0), (0.075, 0.075)), yaw=[0.0, np.pi / 2],
        region=dict(src=((-0.235, -0.085), (-0.075, 0.075)), tgt=((-0.235, -0.085), (-0.075, 0.075))),
        yaw_range=(-np.pi, np.pi), sep=0.10, R=0.02, theta=np.deg2rad(20), sym=2 * np.pi),
    "widowx_carrot_on_plate": dict(
        xy=_corners((-0.16, 0.0), (0.075, 0.075)), yaw=[np.pi, -np.pi / 2],
        region=dict(src=((-0.235, -0.085), (-0.075, 0.075)), tgt=((-0.235, -0.085), (-0.075, 0.075))),
        yaw_range=(-np.pi, np.pi), sep=0.10, R=0.02, theta=np.deg2rad(20), sym=2 * np.pi),
    "widowx_stack_cube": dict(
        xy=_corners((-0.16, 0.0), (0.05, 0.05)) + _corners((-0.16, 0.0), (0.1, 0.1)), yaw=[0.0],
        region=dict(src=((-0.26, -0.06), (-0.1, 0.1)), tgt=((-0.26, -0.06), (-0.1, 0.1))),
        yaw_range=(-np.pi / 4, np.pi / 4), sep=0.06, R=0.02, theta=np.deg2rad(20), sym=np.pi / 2),   # a cube looks the same every 90 degrees
    "widowx_put_eggplant_in_basket": dict(
        xy=[np.array([[x - 0.105, y + 0.206], [-0.125, 0.025]]) for x in np.linspace(-0.01, 0.01, 2)
            for y in np.linspace(-0.015, 0.015, 4)],
        yaw=[0.0, np.pi / 4, -np.pi / 4],
        region=dict(src=((-0.115, -0.095), (0.191, 0.221)), tgt=((-0.125, -0.125), (0.025, 0.025))),   # the target is fixed
        yaw_range=(-np.pi / 4, np.pi / 4), sep=0.0, R=0.004, theta=np.deg2rad(10), sym=2 * np.pi),
}


def test_states(task: str) -> np.ndarray:
    """The 24 standard episodes, in episode-id order, as [24, 6]."""
    s = SPEC[task]
    nq = len(s["yaw"])
    out = [np.r_[s["xy"][e // nq][0], s["xy"][e // nq][1], s["yaw"][e % nq], 0.0] for e in range(len(s["xy"]) * nq)]
    return np.array(out)


def _yaw_gap(a, b, sym):
    d = np.abs((np.asarray(a) - np.asarray(b) + sym / 2) % sym - sym / 2)
    return d


def near(states: np.ndarray, others: np.ndarray, task: str) -> np.ndarray:
    """For each row of states: is it near any row of others?"""
    s = SPEC[task]
    if len(others) == 0:
        return np.zeros(len(states), bool)
    ds = np.linalg.norm(states[:, None, 0:2] - others[None, :, 0:2], axis=-1)
    dt = np.linalg.norm(states[:, None, 2:4] - others[None, :, 2:4], axis=-1)
    dy = _yaw_gap(states[:, None, 4], others[None, :, 4], s["sym"])
    return ((ds < s["R"]) & (dt < s["R"] + 1e-9) & (dy < s["theta"])).any(1)


def draw(task: str, n: int, salt: str, avoid: list[np.ndarray]) -> np.ndarray:
    s = SPEC[task]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"open-pi1 s5-direct v{VERSION}|{task}|{salt}".encode()).digest()[:8], "little"))
    (sx, sy), (tx, ty) = s["region"]["src"], s["region"]["tgt"]
    out = []
    while len(out) < n:
        m = 4 * n
        st = np.c_[rng.uniform(*sx, m), rng.uniform(*sy, m), rng.uniform(*tx, m), rng.uniform(*ty, m),
                   rng.uniform(*s["yaw_range"], m), np.zeros(m)]
        st = st[np.linalg.norm(st[:, 0:2] - st[:, 2:4], axis=1) >= s["sep"]]
        for a in avoid:
            st = st[~near(st, a, task)]
        out += list(st)
    return np.round(np.array(out[:n]), 5)


def needed_turn(yaw):
    """The wrist turn (radians) that grasps the spoon or the carrot across its short side, from the start pose: its yaw
    modulo 180 degrees, in [-100, 80). The two ways round are equally far at 90; the policy's few good turns are negative."""
    return (np.asarray(yaw, float) + np.deg2rad(100)) % np.pi - np.deg2rad(100)


def extend(d: dict, task: str) -> dict:
    """The appended states (see the top)."""
    if len(d["practice"]) != N_PRACTICE or len(d["dev"]) != N_DEV:
        raise SystemExit(f"{task}: extended already")
    test, s = test_states(task), SPEC[task]
    pool = draw(task, 12 * N_TURN, "practice-turn", [test])
    if task in TASKS[:2]:
        t = np.abs(np.rad2deg(needed_turn(pool[:, 4])))
        pool = pool[(t >= TURN_BAND[0]) & (t <= 100)]
    elif task == TASKS[3]:
        t = np.rad2deg(pool[:, 4])
        pool = pool[(t >= EGG_HARD[0]) & (t < EGG_HARD[1])]
    dev = draw(task, 400 * N_MATCH, "dev-matched", [test])
    if task != TASKS[3]:
        dev = dev[np.linalg.norm(dev[:, 0:2] - dev[:, 2:4], axis=1) >= (0.13 if task in TASKS[:2] else 0.10)]
    k = N_MATCH // len(s["yaw"])
    dev = np.concatenate([dev[_yaw_gap(dev[:, 4], y, s["sym"]) < np.deg2rad(20)][:k] for y in s["yaw"]])
    if len(pool) < N_TURN or len(dev) != N_MATCH:
        raise SystemExit(f"{task}: too few states drawn")
    return dict(d, practice=d["practice"] + pool[:N_TURN].tolist(), dev=d["dev"] + dev.tolist(), extended=dict(turn=N_TURN, matched=N_MATCH))


def quats(state) -> list:
    """SimplerEnv's [2, 4] init_rot_quats (w, x, y, z) of one state."""
    return [[float(np.cos(y / 2)), 0.0, 0.0, float(np.sin(y / 2))] for y in (state[4], state[5])]


def check(out: Path) -> dict:
    """The written lists, read back: counts, that every state is inside its region, and the distances to the test states."""
    rep = {}
    for task in TASKS:
        d = json.loads((out / "states" / f"{task}.json").read_text())
        test, prac, dev = (np.array(d[k]) for k in ("test", "practice", "dev"))
        s = SPEC[task]
        if not np.allclose(test, test_states(task)):
            raise SystemExit(f"{task}: the written test states are not SimplerEnv's 24")
        for name, a in (("practice", prac), ("dev", dev)):
            (sx, sy), (tx, ty) = s["region"]["src"], s["region"]["tgt"]
            inside = ((a[:, 0] >= sx[0] - 1e-9) & (a[:, 0] <= sx[1] + 1e-9) & (a[:, 1] >= sy[0] - 1e-9) & (a[:, 1] <= sy[1] + 1e-9)
                      & (a[:, 2] >= tx[0] - 1e-9) & (a[:, 2] <= tx[1] + 1e-9) & (a[:, 3] >= ty[0] - 1e-9) & (a[:, 3] <= ty[1] + 1e-9))
            if not inside.all():
                raise SystemExit(f"{task}: {int((~inside).sum())} {name} states outside the region")
            if near(a, test, task).any():
                raise SystemExit(f"{task}: {int(near(a, test, task).sum())} {name} states are near a test state")
        if (np.abs(dev[:, None, :] - prac[None, :, :]).max(-1) < 1e-6).any():
            raise SystemExit(f"{task}: a dev state is also a practice state")
        ds = np.linalg.norm(prac[:, None, 0:2] - test[None, :, 0:2], axis=-1)
        exact = (np.abs(prac[:, None, :5] - test[None, :, :5]).max(-1) < 1e-6).any()
        rep[task] = dict(test=len(test), practice=len(prac), dev=len(dev), exact_matches=int(exact),
                         practice_near_test=0, dev_near_test=0, dev_equal_practice=0,
                         min_source_gap_m=round(float(ds.min()), 4), R_m=s["R"], theta_deg=round(float(np.rad2deg(s["theta"])), 1))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["write", "extend", "check"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.what == "write":
        (out / "states").mkdir(parents=True, exist_ok=True)
        for task in TASKS:
            test = test_states(task)
            prac = draw(task, N_PRACTICE, "practice", [test])
            dev = draw(task, N_DEV, "dev", [test])
            s = SPEC[task]
            d = dict(version=VERSION, task=task, columns=["src_x", "src_y", "tgt_x", "tgt_y", "src_yaw", "tgt_yaw"],
                     rule=f"near = source within {s['R']} m, target within {s['R']} m and source yaw within "
                          f"{np.rad2deg(s['theta']):.0f} deg (yaw modulo {np.rad2deg(s['sym']):.0f} deg) of a test state",
                     region=s["region"], test_seeds=list(SEEDS), test=test.tolist(), practice=prac.tolist(), dev=dev.tolist())
            (out / "states" / f"{task}.json").write_text(json.dumps(d) + "\n")
    if a.what == "extend":
        new = {t: extend(json.loads((out / "states" / f"{t}.json").read_text()), t) for t in TASKS}      # all or none
        for t, d in new.items():
            tmp = out / "states" / f"{t}.tmp"
            tmp.write_text(json.dumps(d) + "\n")
            tmp.replace(out / "states" / f"{t}.json")
    rep = check(out)
    (out / "states" / "CHECK.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
