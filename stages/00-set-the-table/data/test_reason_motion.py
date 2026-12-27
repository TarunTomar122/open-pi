"""Tests of reason_motion.py and of the motion hints of reason_v2.py: "hold still" only where the robot does. No network, no GPU; the
command is in test_reason_v2.py."""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason_ends as ends  # noqa: E402
import reason_more as MORE  # noqa: E402
import reason_motion as M  # noqa: E402
import reason_v2 as V  # noqa: E402
from test_reason_v2 import args, fake_reply, make_store  # noqa: E402
from yam_fk import rpy_matrix, turned  # noqa: E402

DROID, GOOGLE, SO, YAM = (V.PROFILES[k] for k in ("franka_droid", "google_fractal", "so100", "yam_bimanual"))


def episode(n=20, jaws=1.0, cmd=1.0):
    S, A = np.zeros((n, 7)), np.zeros((n, 7))
    S[:, 6], A[:, 6] = jaws, cmd
    return S, A


def hint(S, A, r, rate=5.0, prof=DROID, old=False):
    return V.move_hints(S, A, [r], rate, prof, old=old)[r]


def old_rule(state, action, r, rate, joint_min=None):
    """moves_ahead as it was before 26 December, to compare with (old=True)."""
    n, half, out, a = len(state), max(1, round(V.AHEAD_S * rate / 2)), [], r
    for _ in range(2):
        b = min(a + half, n - 1)
        if b <= a:
            return out + ["end"]
        d, g0 = state[b, :6] - state[a, :6], action[a - 1, 6] if a > 0 else action[a, 6]
        if joint_min is None:
            d[3:6] = V._wrap(d[3:6])
        w = V.eef_words(d, g0, action[b - 1, 6]) if joint_min is None else V.joint_words(d, g0, action[b - 1, 6], joint_min)
        out.append(", ".join(w) if w else "stop")
        a = b
    return out


def walks(n=40, seed=0):
    """Made-up episodes with stops, slow and fast motion, turns and gripper changes."""
    g = np.random.default_rng(seed)
    for _ in range(60):
        S, A = episode(n)
        speed = np.repeat(g.choice([0, 0.001, 0.004, 0.02], (n // 5, 1)), 5, 0) * g.choice([-1, 0, 1], (n // 5, 3)).repeat(5, 0)
        S[:, :3] = np.cumsum(speed, 0)
        S[:, 3:6] = np.cumsum(np.repeat(g.choice([0, 0.005, 0.02, 0.2], (n // 5, 3)), 5, 0), 0)
        A[:, 6] = np.repeat(g.integers(0, 2, n // 8 + 1), 8)[:n]
        for k in range(1, n):                          # the jaws follow the command, a few rows late
            S[k, 6] = S[k - 1, 6] + np.clip(A[max(k - 3, 0), 6] - S[k - 1, 6], -0.3, 0.3)
        yield S, A


def test_slow_approach_is_not_a_stop():
    S, A = episode()
    S[:, 2] = -0.006 * np.arange(20)                                     # 3 cm a second down: 1.2 cm in each half
    assert hint(S, A, 4, old=True) == ["stop", "stop"] and hint(S, A, 4) == ["down slightly", "down slightly"]
    S[:, 2] = -0.0025 * np.arange(20)                                    # 5 mm in each half: seen over the whole window
    assert hint(S, A, 4) == ["down slightly", "down slightly"]
    S[:, 2] = -0.001 * np.arange(20)                                     # 4 mm in 0.8 s: no
    assert hint(S, A, 4) == ["stop", "stop"]
    S[:, 2] = 0.004 * (np.arange(20) % 2)                                # shaking goes nowhere
    assert hint(S, A, 4) == ["stop", "stop"]
    S[:, 2], S[:, 5] = 0, 0.03 * np.arange(20)                           # a slow turn of the wrist
    assert hint(S, A, 4) == ["rotate counterclockwise slightly"] * 2
    S[:, 5] = np.where(np.arange(20) < 6, np.pi - 0.01, -np.pi + 0.01)   # over the edge of the circle is no turn
    assert hint(S, A, 4) == ["stop", "stop"]
    S[:, 5], S[:, 2] = 0, -0.012 * np.arange(20)                         # what a glance sees is said as before
    assert hint(S, A, 4) == hint(S, A, 4, old=True) == ["down", "down"]


def test_jaws_on_their_way():
    """The command changes at row 5, the jaws set off at row 9 and are shut at row 12, as Fractal's do; the arm waits."""
    S, A = episode(24)
    A[5:, 6] = 0
    S[9:, 6] = [0.75, 0.5, 0.25] + [0.0] * 12
    assert hint(S, A, 8, 3.0, GOOGLE, old=True) == ["stop", "stop"]
    for r in (4, 6, 8, 10):                                              # before, waiting, moving
        assert "close gripper" in hint(S, A, r, 3.0, GOOGLE), r
    assert hint(S, A, 6, 3.0, GOOGLE) == ["close gripper"] * 2           # told to, and not off yet: closing, not a pause
    assert hint(S, A, 14, 3.0, GOOGLE) == ["stop", "stop"]               # shut: nothing goes on
    S[9:, 6] = 1.0                                                       # jaws that never follow (a lost command) are no motion
    assert hint(S, A, 10, 3.0, GOOGLE) == ["stop", "stop"]
    S, A = episode(24, jaws=0.4, cmd=0.0)                                # a steady grip on an object
    assert hint(S, A, 8) == ["stop", "stop"]
    A[8:, 6] = 1.0                                                       # letting go: the command, then the jaws
    S[10:, 6] = np.linspace(0.5, 1.0, 14)
    assert hint(S, A, 6) == ["stop", "open gripper"] and hint(S, A, 10)[0] == "open gripper"
    S, A = episode(24, cmd=1.0)                                          # pushed together from outside while told to be open
    S[8:, 6] = 0.5
    assert hint(S, A, 7) == ["stop", "stop"]


def test_so100_joints_and_jaws():
    S, A = episode(20, jaws=0.9 / 0.3, cmd=0.9 / 0.3)                    # scaled as `scaled` does it: 0.15 of the range is 0.5
    S[:, 1] = 1.0 * np.arange(20)                                        # 2 degrees in each half, under the 4 that joint_words asks for
    assert hint(S, A, 4, prof=SO, old=True) == ["stop", "stop"] and hint(S, A, 4, prof=SO) == ["shoulder lift + slightly"] * 2
    S[:, 1] = 0
    S[6:, 6] = 0.5 / 0.3                                                 # half shut by the measured jaws, "open" by the command all along
    assert hint(S, A, 4, prof=SO) == ["close gripper", "stop"]
    s, a = V.scaled(np.array([[0.0] * 6 + [0.3]]), np.array([[0.0] * 6 + [0.3]]), SO, None, False)
    assert np.isclose(s[0, 6], 1.0) and np.isclose(V.scaled(np.array([[0.0] * 6 + [1.0]]), a, SO, None, True)[0][0, 6], 0)
    # turn_text (stages/06-v2-data/v2_frames.py) must still find the direction
    assert M.clause(["shoulder lift +, elbow - slightly"]) == "move shoulder lift +, elbow - slightly"


def test_a_pause_names_what_comes_next():
    S, A = episode()
    S[9:, 2] = 0.03 * np.arange(1, 12)
    assert hint(S, A, 4) == ["stop", "stop", "up"]                       # rows 4 to 8 rest, then up
    assert hint(S, A, 0) == ["stop", "stop"]                             # its chunk ends at row 8
    S, A = episode(8)
    assert hint(S, A, 6) == ["stop", "end"] and hint(S, A, 7) == ["end"] and hint(S, A, 5) == ["stop", "end"]


def test_two_arms():
    n = 20
    S, A = np.zeros((n, 14)), np.zeros((n, 14))
    S[:, :6] = S[:, 7:13] = [0, 60, 60, 0, 0, 0]
    S[:, 6] = S[:, 13] = A[:, 6] = A[:, 13] = 1.0
    S[:, 7] = np.arange(n) * 0.75                                        # a slow turn of the right arm's base: about 1 cm in each half
    S[6:, 6] = 0.6                                                       # the left jaws move without a large change of the command
    old, new = (V.move_hints(S, A, [4], 5.0, YAM, old=o)[4] for o in (True, False))
    assert old == ["left arm: stop; right arm: stop"] * 2
    assert new == ["left arm: close gripper; right arm: left slightly", "left arm: stop; right arm: left slightly"]
    say = "The {cup} is near. Goal: hold position. Left arm: hold still. Right arm holds still."
    assert M.repair(say, new, "grasp the cup") == ("The {cup} is near. Goal: grasp the cup. Left arm: close gripper, then hold still. "
                                                   "Right arm: move left slightly.")
    assert M.repair("The cup stands. Goal: lift it. Both arms hold still.", new) == (
        "The cup stands. Goal: lift it. Left arm: close gripper, then hold still. Right arm: move left slightly.")
    one = ["left arm: stop; right arm: down", "left arm: stop; right arm: down"]
    ok = "The cup. Goal: reach it. Right arm moves down; left arm holds still."
    assert M.repair(ok, one) == ok
    assert M.repair("The cup. Goal: reach it. Right arm: move down, then hold still. Left arm: hold still.", one) == (
        "The cup. Goal: reach it. Right arm: move down. Left arm: hold still.")


@pytest.mark.parametrize("move, moves, want", [
    # an arm named once for each half: the whole clause from the hint, once
    ("Left arm: hold still; right arm: hold still. Left arm: hold still; right arm: move backward.", ["left arm: stop; right arm: stop", "left arm: stop; right arm: backward"],
     "Left arm: hold still. Right arm: hold still, then move backward."),
    ("Right arm: open gripper. Left arm holds still. Right arm: move up.", ["left arm: up slightly; right arm: open gripper", "left arm: stop; right arm: up"],
     "Left arm: move up slightly, then hold still. Right arm: open gripper, then move up."),
    # a rest with a tail, and what stands after it
    ("The left arm holds still for a moment, then moves down; the right arm holds still.", ["left arm: down; right arm: stop"] * 2,
     "The left arm: move down; the right arm holds still."),
    ("The left arm holds still for a moment, then moves down; the right arm holds still.", ["left arm: stop; right arm: stop", "left arm: down; right arm: stop"], None),
    ("Left arm holds still briefly. Right arm holds still here.", ["left arm: up; right arm: stop"] * 2, "Left arm: move up. Right arm holds still here."),
    # jaws that move and are not named
    ("Left arm moves up. Right arm: move left.", ["left arm: up; right arm: left, close gripper", "left arm: up, open gripper; right arm: left"],
     "Left arm moves up, then open gripper. Right arm: move left, close gripper."),
    ("Both arms move down.", ["left arm: down; right arm: down"] * 2, None),
    ("Both arms hold still, then left arm moves backward.", ["left arm: stop; right arm: stop", "left arm: backward; right arm: left"],
     "Left arm: hold still, then move backward. Right arm: hold still, then move left."),
])
def test_two_arm_texts(move, moves, want):
    text = f"The {{cup}} is near. Goal: reach it. {move}"
    want = f"The {{cup}} is near. Goal: reach it. {want or move}"
    assert M.repair(text, moves) == want and M.repair(want, moves) == want


@pytest.mark.parametrize("move, moves, want", [
    # the other gripper as a place: nothing goes between "toward" and it
    ("Left arm moves toward the right gripper. Right arm holds still.", ["left arm: right, close gripper; right arm: stop"] * 2,
     "Left arm moves toward the right gripper, close gripper. Right arm holds still."),
    ("Right arm: move down. Left arm: hand it to the right gripper.", ["left arm: right; right arm: down, close gripper"] * 2,
     "Right arm: move down, close gripper. Left arm: hand it to the right gripper."),
    # a text cut off after a preposition; a text with its own "then"
    ("Left arm moves toward. Right arm holds still.", ["left arm: right, close gripper; right arm: stop"] * 2, "Left arm: move right, close gripper. Right arm holds still."),
    ("Right arm: move up, then left. Left arm holds still.", ["left arm: stop; right arm: up, close gripper", "left arm: stop; right arm: left"],
     "Right arm: move up, close gripper, then left. Left arm holds still."),
])
def test_jaw_words_find_their_place(move, moves, want):
    text = "The {cup} is near. Goal: reach it. "
    assert M.repair(text + move, moves) == text + want and M.repair(text + want, moves) == text + want


def test_two_arms_without_a_goal():
    assert M.repair("Grippers idle. Left arm: hold still. Right arm holds still.", ["left arm: up; right arm: stop"] * 2) == (
        "Grippers idle. Left arm: move up. Right arm holds still.")


def test_a_turn_is_the_true_one():
    """Near a vertical pitch roll and yaw swing while the gripper hardly turns: the old rule named a turn there."""
    convert = pytest.importorskip("convert")
    g = np.random.default_rng(0)
    for rpy in g.uniform(-3, 3, (20, 3)):
        assert np.allclose(rpy_matrix(rpy), convert.rpy_to_matrix(rpy))
    S, A = episode()
    S[:, 4] = np.radians(88)
    S[:, 3] = S[:, 5] = 0.11 * np.arange(20)                             # both by 0.22 in each half, and they cancel out: 0.008 truly
    assert np.linalg.norm(turned(rpy_matrix(S[4, 3:6]), rpy_matrix(S[8, 3:6]))) < 0.02
    assert hint(S, A, 4, old=True) == ["rotate counterclockwise, tilt"] * 2 and hint(S, A, 4) == ["stop", "stop"]
    S[:, 3] = 0                                                          # yaw alone is a turn about the vertical at any pitch
    assert hint(S, A, 4) == ["rotate counterclockwise"] * 2
    S[:, 4], S[:, 5] = np.radians(88) - 0.05 * np.arange(20), 0
    assert hint(S, A, 4) == ["tilt slightly"] * 2
    # the texts that say so follow
    say = "The {can} is held. Goal: lift it. "
    none = {"": [set(), set()]}
    assert M.repair(say + "Move up, rotate clockwise, tilt.", ["up", "up"], turns=none) == say + "Move up."
    assert M.repair(say + "Rotate clockwise.", ["rotate counterclockwise slightly"] * 2, turns=none) == say + "Rotate counterclockwise slightly."
    assert M.repair(say + "Rotate clockwise, tilt.", ["stop", "stop"], turns=none) == "The {can} is held. Goal: prepare to lift it. Hold still."
    # an SO-100's hints name joints, and without the poses nothing is known: no turn is taken for wrong
    assert V.true_turns(S, [4], 5.0, SO) == {} and M.repair(say + "Rotate the wrist.", ["wrist roll +"] * 2) == say + "Rotate the wrist."


def test_a_true_turn_beside_a_fast_move_stays():
    """The hint names a turn beside a coarse move only from 0.2 rad. The text may name one of 0.15 rad; one near the vertical that is none goes."""
    say, texts = "The {can} is held. Goal: lift it. ", ("Move up, and tilt.", "Move up, rotate clockwise, then up.", "Move up, tilt, then hold still.")
    S, A = episode()
    S[:, 2] = 0.02 * np.arange(20)                                       # 4 cm up in each half
    S[:, 4] = 0.075 * np.arange(20)                                      # and 0.15 rad of pitch
    h, turns = hint(S, A, 4), V.true_turns(S, [4], 5.0, DROID)[4]
    assert h == ["up", "up"] and turns == {"": [{"tilt"}, {"tilt"}]}
    assert [M.repair(say + x, h, turns=turns) for x in texts] == [say + "Move up, and tilt.", say + "Move up.", say + "Move up, tilt."]
    S[:, 3:6] = 0                                                        # 0.15 rad about the vertical: that way, and not the other
    S[:, 5] = -0.075 * np.arange(20)
    turns = V.true_turns(S, [4], 5.0, DROID)[4]
    assert turns == {"": [{"rotate clockwise"}] * 2} and M.repair(say + texts[1], h, turns=turns) == say + texts[1]
    assert M.repair(say + "Rotate counterclockwise, up.", h, turns=turns) == say + "Move up."
    assert M.repair(say + "Rotate, moving up.", h, turns=turns) == say + "Rotate, moving up."
    S[:, 4], S[:, 3] = np.radians(88), 0.11 * np.arange(20)              # 0.22 of roll and of yaw in each half, 0.008 truly
    S[:, 5] = S[:, 3]
    h, turns = hint(S, A, 4), V.true_turns(S, [4], 5.0, DROID)[4]
    assert "tilt" in hint(S, A, 4, old=True)[0] and h == ["up", "up"] and turns == {"": [set(), set()]}
    assert [M.repair(say + x, h, turns=turns) for x in texts] == [say + "Move up."] * 3
    S[:, 3:6] = 0                                                        # in the second half only
    S[7:, 4] = 0.15
    assert V.true_turns(S, [4], 5.0, DROID)[4] == {"": [set(), {"tilt"}]}
    assert M.repair(say + "Hold still, then move up, tilt.", h, turns={"": [set(), {"tilt"}]}) == say + "Move up, then up, tilt."
    # by arm
    Z = np.zeros((20, 14))
    Z[:, :6] = Z[:, 7:13] = [0, 60, 60, 0, 0, 0]
    Z[:, 7] = 4.3 * np.arange(20)                                        # the right arm's base: 0.15 rad in each half
    t2 = V.true_turns(Z, [4], 5.0, YAM)[4]
    assert t2["left"] == [set(), set()] and t2["right"] == [{"rotate counterclockwise"}] * 2
    two = "Left arm: move up, rotate counterclockwise. Right arm: move left, rotate counterclockwise."
    assert M.repair(say + two, ["left arm: up; right arm: left"] * 2, turns=t2) == say + "Left arm: move up. Right arm: move left, rotate counterclockwise."


def test_uneven_halves():
    S, A = episode()
    for a, b, want in ((0.0082, 0.0078, ["up slightly"] * 2), (0.0078, 0.0082, ["up slightly"] * 2), (0.03, 0.005, ["up", "up slightly"]),
                       (0.03, 0.003, ["up", "stop"]), (0.0082, -0.0045, ["up slightly", "stop"])):
        S[4:, 2] = a * 0.5 * np.minimum(np.arange(16), 2) + b * 0.5 * np.clip(np.arange(16) - 2, 0, 2)
        assert hint(S, A, 4) == want, (a, b)


def test_old_rule_is_the_old_rule():
    for S, A in walks():
        for r in range(0, len(S), 3):
            assert hint(S, A, r, old=True) == old_rule(S, A, r, 5.0) and hint(S, A, r, 3.0, GOOGLE, True) == old_rule(S, A, r, 3.0)
            assert hint(S * 50, A, r, prof=SO, old=True) == old_rule(S * 50, A, r, 5.0, 4.0)


def test_new_hints_only_add():
    """Every word the old rule gave is still there; only "stop" can become something else. Turns are measured anew (the test above)."""
    for S, A in walks(seed=1):
        S[:, 3:6] = 0
        for r in range(0, len(S), 3):
            for a, b in zip(old_rule(S, A, r, 5.0), hint(S, A, r)):
                assert a == b or (a == "stop" and b != "end") or b.startswith(a + ", ") or re.sub(r", (?:open|close) gripper$", "", a) in b, (a, b)


@pytest.mark.parametrize("text, moves, sub, want", [
    # the rows of the issue
    ("The held green object is over the hole. Goal: lower it. Hold still.", ["stop", "down"], "lower it", "The held green object is over the hole. Goal: lower it. Hold still, then move down."),
    ("The open gripper is directly above the banana. Goal: close fingers. Hold still.", ["close gripper", "close gripper"], "grasp the banana",
     "The open gripper is directly above the banana. Goal: close fingers. Close gripper."),
    ("The open gripper is directly above the banana. Goal: close fingers. Hold still.", ["stop", "stop"], "grasp the banana",
     "The open gripper is directly above the banana. Goal: prepare to close fingers. Hold still."),
    ("The held banana remains steady. Goal: initiate backward motion. Hold still.", ["stop", "stop", "backward"], "lift it",
     "The held banana remains steady. Goal: initiate backward motion. Hold still, then move backward."),
    # a goal to rest, when the arm moves, is the subtask; not at the end, and not a goal about an object
    ("The {cup} is near. Goal: hold position. Hold still.", ["down slightly", "stop"], "reach for the cup", "The {cup} is near. Goal: reach for the cup. Move down slightly, then hold still."),
    ("The {cup} is near. Goal: hold position. Hold still.", ["down slightly", "down slightly"], "done", "The {cup} is near. Goal: hold position. Move down slightly."),
    ("The {cup} is held. Goal: maintain grip. Hold still.", ["up", "up"], "lift the cup", "The {cup} is held. Goal: maintain grip. Move up."),
    # a part that rests although the hint has none; "Stop." as the first replies wrote it; no "Goal:"
    ("The {cup}. Goal: reach it. Move down, then hold still.", ["down", "down slightly"], "x", "The {cup}. Goal: reach it. Move down."),
    ("The {cup}. Goal: reach it. Stop.", ["left, down", "down, close gripper"], "x", "The {cup}. Goal: reach it. Move left, down, then down, close gripper."),
    ("The red cube is held; goal: release. Hold still.", ["stop", "open gripper"], "x", "The red cube is held; goal: release. Hold still, then open gripper."),
    # the rest at the wrong end; other words for it
    ("The {cup}. Goal: reach it. Hold still, then move up.", ["down", "stop"], "x", "The {cup}. Goal: reach it. Move down, then hold still."),
    ("The {cup}. Goal: reach it. Move down, then hold still.", ["stop", "down"], "x", "The {cup}. Goal: reach it. Hold still, then move down."),
    ("The {cup}. Goal: reach it. Remain motionless.", ["down", "down"], "x", "The {cup}. Goal: reach it. Move down."),
    ("The {cup}. Goal: carry it. Keep the gripper closed. Hold still.", ["up", "up"], "x", "The {cup}. Goal: carry it. Move up."),
    ("The {cup}. Goal: reach it. Hold still for a moment.", ["down", "down"], "x", "The {cup}. Goal: reach it. Move down."),
    ("The {cup}. Goal: reach it. Hold still for a moment.", ["stop", "down"], "x", "The {cup}. Goal: reach it. Hold still, then move down."),
    # jaws that move and are not named
    ("The {cup}. Goal: reach it. Move toward the {cup}.", ["down", "down, close gripper"], "x", "The {cup}. Goal: reach it. Move toward the {cup}, then close gripper."),
    ("The {cup}. Goal: reach it. Move down.", ["down, close gripper", "down, close gripper"], "x", "The {cup}. Goal: reach it. Move down, close gripper."),
    ("The {cup}. Goal: reach it. Move down.", ["open gripper", "down"], "x", "The {cup}. Goal: reach it. Open gripper, then move down."),
    ("The {cup}. Goal: reach it. Move up, then left.", ["up, close gripper", "left"], "x", "The {cup}. Goal: reach it. Move up, close gripper, then left."),
    ("The {cup}. Goal: reach it. Move toward.", ["down, close gripper", "down"], "x", "The {cup}. Goal: reach it. Move down, close gripper."),
    ("The {cup}. Goal: reach it. Move down, then hold still.", ["down, close gripper", "stop"], "x", "The {cup}. Goal: reach it. Move down, close gripper, then hold still."),
])
def test_repair(text, moves, sub, want):
    assert M.repair(text, moves, sub) == want and M.repair(want, moves, sub) == want


@pytest.mark.parametrize("text, moves", [
    ("The {cup} is held. Goal: keep it steady. Hold still.", ["stop", "stop"]), ("The {cup} is held. Goal: hold position. Hold still.", ["stop", "end"]),
    ("The {cup} is in the sink. Goal: clear the sink. Hold still.", ["stop", "end"]), ("The {cup}. Goal: reach it. Move down, then hold still.", ["down", "stop"]),
    ("The {cup}. Goal: reach it. Hold still, then move slightly to the left.", ["stop", "left"]), ("The {cup}. Goal: reach it. Move toward the {cup}.", ["down", "down"]),
    ("The {cup} is held. Goal: grasp secured. Hold still.", ["stop", "stop"]), ("The {cup}. Goal: lift complete. Hold still.", ["stop", "stop"]),
    ("The closed gripper releases the {cup}. Goal: let go. Hold still.", ["stop", "stop"]), ("The gripper is closed on the {cup}. Goal: close fingers. Hold still.", ["stop", "stop"]),
    ("The {cup}. Goal: grasp it. Move down and close the jaws.", ["down", "down, close gripper"]), ("The {gripper} holds still. Goal: lift it. Move up.", ["up", "up"]), ("Goal: rest. Hold still.", ["end"]), ("", ["down"]), (None, ["down"]), ("Hold still.", [])])
def test_repair_leaves(text, moves):
    assert M.repair(text, moves, "wash the cup") == text


def test_no_contradiction_survives():
    """On random episodes and every way to say it: nothing rests against its hint, and nothing changes the second time."""
    says = ("Hold still.", "Hold still, then move down.", "Move left, then hold still.", "Stop.", "Hold position briefly.", "Move hold still.")
    goals = ("close fingers", "hold position", "lift it", "wait", "stay clear")
    n = 0
    for k, (S, A) in enumerate(walks(seed=2)):
        for r in range(0, len(S) - 3, 2):
            h, text = hint(S, A, r), f"The cup is near. Goal: {goals[(k + r) % 5]}. {says[(k + r // 2) % 6]}"
            new = M.repair(text, h, "grasp the cup")
            state, goal, move = M._split(new)
            assert not M.against(move, h) and M.repair(new, h, "grasp the cup") == new, (text, h, new)
            if M._ONLY_REST.fullmatch(move) and "end" not in h:
                assert not M.real(h) and not M._ACT_GOAL.match(goal), (h, new)
            n += new != text
    assert n > 100


def test_check_leaves_the_words():
    """check() neither changes nor refuses a motion that rests against its hint: build_rows puts it right, and motion_raw keeps it."""
    ex = json.loads(json.dumps(V.EXAMPLE))
    e = dict(task_ids=[x["id"] for x in ex["task_steps"]], motion_ids=[m["id"] for m in ex["motion_steps"]], episodes=1, names=[],
             plan_range=[1, 5], ordered=True, parts=2, open_rows={})
    for m in ex["motion_steps"]:
        m["motion"] = "The {marker} is near. Goal: hold position. Hold still."
    was = json.dumps(ex)
    assert V.check(ex, e) == ([], []) and json.dumps(ex) == was


def slow_store(root):
    """make_store's episodes, but slow: 6 mm a row forward, then up; the jaws shut two rows after the command."""
    d = make_store(root)
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    for r in t:
        k = r["row"]
        r["state"] = [0.006 * min(k, 15), 0, 0.006 * max(0, k - 15), 0, 0, 0, 1.0 if k < 14 else 0.4]
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    json.dump(dict(embodiment="franka_droid"), open(d / "meta/info.json", "w"))
    json.dump(dict(gripper_state="none", keys={}), open(d / "meta/stats.json", "w"))
    return d


def test_files(tmp_path, monkeypatch):
    slow_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    d = tmp_path / "derived/reason-v2/droid"
    new = pq.read_table(d / "keyframes.parquet").to_pylist()
    assert json.load(open(d / "chains.json"))["move_rule"] == M.RULE and new[1]["moves"] == ["forward slightly"] * 2
    # as the old code left it
    S, A = (np.array([r[k] for r in pq.read_table(tmp_path / "datasets/v2/droid/data/shard-0000.parquet").to_pylist() if r["episode"] == 0], float) for k in ("state", "action"))
    old = [dict(r, moves=old_rule(S.copy(), A, r["frame"], 5.0)) for r in new]
    assert sum(r["moves"] == ["stop", "stop"] for r in old) > 20
    pq.write_table(pa.Table.from_pylist(old), d / "keyframes.parquet")
    info = {k: v for k, v in json.load(open(d / "chains.json")).items() if k != "move_rule"}
    json.dump(info, open(d / "chains.json", "w"))
    for go in (lambda: V.SourceRun(tmp_path, "droid", "t", None), lambda: V.build_rows(tmp_path, "droid", "t")):
        with pytest.raises(SystemExit, match="rehint"):                  # no request goes out with the old hints, and no table is built with them
            go()
    count = M.rehint(V, "droid", tmp_path, dry=True)
    assert count["hints changed"] > 20 and pq.read_table(d / "keyframes.parquet").to_pylist() == old
    M.rehint(V, "droid", tmp_path)
    assert pq.read_table(d / "keyframes.parquet").to_pylist() == new and V.SourceRun(tmp_path, "droid", "t", None).chains
    assert M.rehint(V, "droid", tmp_path)["hints changed"] == 0
    assert pq.read_table(d / "before-motion-keyframes.parquet").to_pylist() == old       # as it was before the first change
    hints = [dict(r, moves=["left", "left"]) if r["episode_index"] == 0 else r for r in old]
    pq.write_table(pa.Table.from_pylist(hints), d / "keyframes.parquet")
    with pytest.raises(SystemExit, match="droid"):                       # not from this store
        M.rehint(V, "droid", tmp_path)
    assert pq.read_table(d / "keyframes.parquet").to_pylist() == hints

    # a table of old labels: every text rests; episode 5 was labelled from another packing
    rows = [dict(episode_index=r["episode_index"], frame=r["frame"], image_shard=r["shard"], other=k, instruction=r["instruction"], latest_subtask="put the block in the bowl",
                 moves=["left", "left"] if r["episode_index"] == 5 else r["moves"], motion="The block is near. Goal: hold position. Hold still.",
                 motion_raw="The {block} is near. Goal: hold position. Hold still.") for k, r in enumerate(old)]
    p = d / "label-off" / "reasoning.parquet"
    p.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata({b"open-pi reasoning": b"x"}), p)
    before = p.read_bytes()
    with pytest.raises(SystemExit, match="1 of 5 episodes"):             # one of five is no slip
        M.repair_table(V, p, "droid", tmp_path)
    assert p.read_bytes() == before and not (p.parent / "reasoning-before-motion.parquet").exists()
    monkeypatch.setattr(M, "MISMATCH", 0.5)
    assert M.repair_table(V, p, "droid", tmp_path, dry=True)["texts changed"] > 20 and p.read_bytes() == before
    count = M.repair_table(V, p, "droid", tmp_path)
    t = pq.read_table(p)
    got = t.to_pylist()
    assert t.schema.metadata[b"open-pi reasoning"] == b"x" and t.schema.metadata[b"open-pi motion hints"] == M.RULE.encode()
    assert count["episodes of another packing (left as they are)"] == 1 and [r["other"] for r in got] == list(range(len(rows)))
    assert [r for r in got if r["episode_index"] == 5] == [r for r in rows if r["episode_index"] == 5]
    ep = [r for r in got if r["episode_index"] == 0]
    assert ep[1]["motion"] == "The block is near. Goal: put the block in the bowl. Move forward slightly."
    assert [r["motion_raw"] for r in got] == [r["motion_raw"] for r in rows]                     # the labeller's own words stay
    assert (p.parent / "reasoning-before-motion.parquet").read_bytes() == before
    assert "lose gripper" in ep[3]["motion"] and ep[-1]["motion"] == rows[0]["motion"]         # the last keyframe may rest
    assert not any(M.against(M._split(r["motion"])[2], r["moves"]) for r in ep[:-1])
    after = p.read_bytes()
    assert M.repair_table(V, p, "droid", tmp_path)["texts changed"] == 0 and p.read_bytes() == after
    assert (p.parent / "reasoning-before-motion.parquet").read_bytes() == before


def test_the_last_keyframe_may_rest():
    rows = [dict(episode_index=e, frame=f, latest_subtask="lift it", moves=["up", "end"], motion="Goal: lift it. Hold still.") for e, f in ((1, 4), (1, 8), (2, 0))]
    count = collections.Counter()
    assert [r["motion"] for r in M.repair_rows(rows, count)] == ["Goal: lift it. Move up.", rows[1]["motion"], rows[2]["motion"]] and count["texts changed"] == 1


def test_before_the_early_ends_are_cleaned():
    """clean_ends reads from the motion whether the arm moves: a retreat that the text called a rest gets the goal of a retreat."""
    base = dict(episode_index=1, task_done_at_end=True, is_task=True, subtask="done", latest_subtask="done", think="The cup is in the sink.", memory_in=None,
                memory_out="<memory>\nPut the cup in the sink.\n<plan>\n[x] put the cup in the sink\n</plan>\n</memory>")
    rows = [dict(base, frame=f, motion="The cup is in the sink. Goal: hold position. Hold still.", moves=["up slightly", "up slightly"]) for f in (0, 8)]
    assert ends.clean_ends(rows)[0]["motion"].endswith("Goal: hold position. Hold still.")
    assert ends.clean_ends(M.repair_rows(rows, collections.Counter()))[0]["motion"] == (
        "The cup is in the sink. Goal: let go and move clear of the cup. Move up slightly.")


def cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["reason_motion.py", *map(str, argv)])
    M.main()


def test_the_command_refuses(tmp_path, monkeypatch, capsys):
    """While a label run is going nothing is written; a source without files is a failure, and the others still get their turn."""
    slow_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    d = tmp_path / "derived/reason-v2"
    json.dump(dict(), open(d / "droid/chains.json", "w"))                # as if by the old rule
    more = tmp_path / "derived/reason-v2-more/derived/reason-v2"
    more.mkdir(parents=True)
    run = ("rehint", "--root", tmp_path, "--sources", "droid")
    for st in (dict(final=False, stopped=None), dict(final=True, stopped=V.TIME_UP)):
        for f in (d / "status-x.json", more / "status-off.json"):
            f.write_text(json.dumps(st))
            with pytest.raises(SystemExit, match="a label run is going"):
                cli(monkeypatch, *run)
            cli(monkeypatch, *run, "--dry-run")                          # counting is no harm
            f.unlink()
    (d / "status-x.json").write_text(json.dumps(dict(final=False)))      # a run that died long ago
    os.utime(d / "status-x.json", (time.time() - 2 * M.LIVE_S,) * 2)
    (more / "status-off.json").write_text(json.dumps(dict(final=True, stopped=None)))
    with pytest.raises(SystemExit, match="FAILED: hydra") as e:
        cli(monkeypatch, "rehint", "--root", tmp_path, "--sources", "hydra,droid")
    assert e.value.code not in (0, None) and "no files" in capsys.readouterr().err
    assert json.load(open(d / "droid/chains.json"))["move_rule"] == M.RULE


def test_a_resting_episode_needs_its_instruction():
    """Hints that never move fit any episode that rests: only the store's own instruction tells it is the same one."""
    stop = {0: ["stop", "stop"], 4: ["end"]}
    rows = [dict(episode_index=e, frame=f, moves=stop[f], instruction=text) for e, text in ((1, "Lift the cup."), (2, "open the door")) for f in stop]
    hints = {e: dict(old=[stop], new={0: ["down slightly"] * 2, 4: ["end"]}, turns={}, texts={"lift the cup"}) for e in (1, 2)}
    count = collections.Counter()
    with pytest.raises(SystemExit):
        M.settle(V, "s", rows, hints, count)
    fixed, bad = M.settle(V, "s", rows + [dict(rows[0], episode_index=k) for k in range(3, 200)], hints | {k: hints[1] for k in range(3, 200)}, count)
    assert bad == {2} and fixed[0]["moves"] == ["down slightly"] * 2 and fixed[2]["moves"] == ["stop", "stop"]


def test_minmax_gripper_through_new_hints(tmp_path):
    """A set that keeps its gripper in its own units (Hydra: metres) gets the same hints as one in 0 ... 1, per statistics key."""
    a, b = (slow_store(tmp_path / x) for x in "ab")
    t = pq.read_table(b / "data/shard-0000.parquet").to_pylist()
    for r in t:
        for k in ("state", "action"):
            r[k][6] = 0.01 + 0.07 * r[k][6]
    pq.write_table(pa.Table.from_pylist(t), b / "data/shard-0000.parquet")
    q = dict(p01=[0.0] * 6 + [0.01], p99=[1.0] * 6 + [0.08])
    json.dump(dict(gripper_state="minmax", gripper_action="minmax", keys=dict(droid=dict(state=q, action=q))), open(b / "meta/stats.json", "w"))
    want = {0: set(range(0, 31, 4))}
    ha, hb = (M.new_hints(V, "droid", tmp_path / x, want, {0})[0] for x in "ab")
    assert ha == hb and any("close gripper" in p for h in hb["new"].values() for p in h) and hb["texts"] >= {"put the block 0 in the bowl"}
    json.dump(dict(gripper_state="none", keys={}), open(b / "meta/stats.json", "w"))
    assert M.new_hints(V, "droid", tmp_path / "b", want, {0})[0]["new"] != ha["new"]             # and not without the scaling


def test_rule_covers_the_gripper_lists():
    """A change of sources.py's gripper lists changes hints: RULE must go up with it, or need_rule and the repairs take old hints for new."""
    import sources
    assert (M.RULE, sources.GRIPPER_LOW_OPEN_OWNERS, sources.REASON_GRIPPER_WRONG) == ("measured-4", (), ("psg777",))


def test_need_rule(tmp_path):
    d = V.out_root(tmp_path) / "so100_v3"
    d.mkdir(parents=True)
    for mark, ok in (({}, False), (dict(move_rule="measured-3"), False), (dict(move_rule=M.RULE), True)):
        json.dump(mark, open(d / "chains.json", "w"))
        if ok:
            M.need_rule(V, tmp_path, "so100_v3")
        else:
            with pytest.raises(SystemExit, match="rehint"):
                M.need_rule(V, tmp_path, "so100_v3")


@pytest.mark.parametrize("stats_lists", [True, False])
@pytest.mark.parametrize("listed", [True, False])
def test_labels_from_before_the_flip(tmp_path, monkeypatch, listed, stats_lists):
    """Hints made with open and shut the wrong way round still belong to this store, and come out right: of a set whose value falls as the
    jaws open, from before reason_v2 turned it over (listed), and of one that the list no longer takes for such a set (psg777's, 26 December), whether
    or not the store's statistics still do."""
    assert not M.gripper_low_open("so100_v3/psg777/x")
    import sources
    monkeypatch.setattr(sources, "GRIPPER_LOW_OPEN_OWNERS", ("psg777",) if listed else ())
    d = slow_store(tmp_path)
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    for r in t:
        for k in ("state", "action"):
            r[k][6] = 1 - r[k][6]
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    json.dump(dict(gripper_state="none", keys={}, gripper_low_open=["droid/psg777/x"] if stats_lists else []), open(d / "meta/stats.json", "w"))
    eps = pq.read_table(d / "meta/episodes.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(e, stats_key="droid/psg777/x") for e in eps]), d / "meta/episodes.parquet")
    h = M.new_hints(V, "droid", tmp_path, {0: set(range(0, 31, 4))}, {0})[0]
    (right,), (plain, now) = h["old"], h["wrong"]
    words = ("close gripper", "open gripper") if listed else ("open gripper", "close gripper")
    assert any(words[0] in p for x in right.values() for p in x) and any(words[1] in p for x in plain.values() for p in x)
    for old, wrong in ((right, 0), (plain, 1), (now, 1), (h["new"], 0)):
        count = collections.Counter()
        fixed, bad = M.settle(V, "droid", [dict(episode_index=0, frame=f, moves=x, instruction="") for f, x in old.items()], {0: h}, count)
        assert not bad and [r["moves"] for r in fixed] == list(h["new"].values()) and count["episodes with open and shut the wrong way round"] == wrong


@pytest.fixture
def second_round(tmp_path, monkeypatch):
    """A data root with a first table of droid (as the first run left it) and a second round that was labelled with every text at rest."""
    slow_store(tmp_path)
    more = tmp_path / "derived/reason-v2-more"
    more.mkdir(parents=True)
    (more / "datasets").symlink_to(tmp_path / "datasets")
    V.cmd_chains(args(more))
    d = more / "derived/reason-v2/droid"
    kf = pq.read_table(d / "keyframes.parquet").to_pylist()
    (d / "label-off").mkdir()
    out = []
    for cid in {r["chain_id"]: 0 for r in kf}:
        rs = [r for r in kf if r["chain_id"] == cid]
        y = json.loads(json.dumps(fake_reply([r["step_id"] for r in rs if r["is_task"]], [r["step_id"] for r in rs])))
        for s in y["motion_steps"]:
            s["motion"] = "The {block} is near. Goal: close fingers. Hold still."
        out.append(dict(chain_id=cid, round=1, raw="{}", reply=y, errors=[], fixes=[], model="m", mode="off"))
    (d / "label-off/replies.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    (d / "label-off/attempts.jsonl").write_text("")
    monkeypatch.setattr("reason_ends.NO_REASONING", {})
    monkeypatch.setattr("reason_ends.NEW_ONLY", ())                      # as for a source that keeps both rounds
    now = tmp_path / "derived/reason-v2/droid/label-off/reasoning.parquet"
    now.parent.mkdir(parents=True)
    rows, _ = V.build_rows(more, "droid", "off")
    first = [dict(r, motion="The block is near. Goal: close fingers. Hold still.") for r in rows if r["episode_index"] == 0]
    pq.write_table(pa.Table.from_pylist(first), now)
    return tmp_path, d, now


def test_publish(second_round):
    root, d, now = second_round
    was = now.read_bytes()
    MORE.cmd_publish(args(root))
    t = pq.read_table(now)
    got = t.to_pylist()
    assert t.schema.metadata[MORE.KEY] == MORE.JOINED and len({r["episode_index"] for r in got}) == 5
    last = {r["episode_index"]: r["frame"] for r in got}
    for r in got:                                                        # both rounds, by one rule, once
        assert r["frame"] == last[r["episode_index"]] or not M.against(M._split(r["motion"])[2], r["moves"]), r
        assert "prepare to" not in r["motion"] or r["moves"][:2] == ["stop", "stop"], r
        assert r["motion_raw"] == "The {block} is near. Goal: close fingers. Hold still."
    assert "The block is near. Goal: close fingers. Move forward slightly." in {r["motion"] for r in got}
    assert (now.parent / "reasoning-first.parquet").read_bytes() == (now.parent / "reasoning-before-motion.parquet").read_bytes() == was
    again = now.read_bytes()
    MORE.cmd_publish(args(root))
    assert now.read_bytes() == again and not list(now.parent.glob("*.new"))


def test_publish_with_old_keyframes(second_round):
    root, d, now = second_round
    was = now.read_bytes()
    info = json.load(open(d / "chains.json"))
    json.dump({k: v for k, v in info.items() if k != "move_rule"}, open(d / "chains.json", "w"))
    with pytest.raises(SystemExit, match="rehint"):
        MORE.cmd_publish(args(root))
    assert now.read_bytes() == was and [p.name for p in now.parent.iterdir()] == ["reasoning.parquet"]


def test_publish_with_a_repair_that_fails(second_round, monkeypatch):
    """The loader's file stays as it was: no table goes live before its texts are right."""
    root, d, now = second_round
    was = now.read_bytes()

    def broken(*a, **k):
        raise OSError("a shard is missing")
    monkeypatch.setattr(M, "new_hints", broken)
    with pytest.raises(OSError):
        MORE.cmd_publish(args(root))
    assert now.read_bytes() == was and not list(now.parent.glob("*.new*"))
