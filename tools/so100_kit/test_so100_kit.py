# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
#   "av==19.1.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Tests of the SO-100/SO-101 kit, on the CPU, without an arm, a camera or LeRobot. About five minutes.

  uv run --python 3.12 tools/so100_kit/test_so100_kit.py              # every test
  uv run --python 3.12 tools/so100_kit/test_so100_kit.py -k guard     # only tests whose name holds "guard"

The last ones train a tiny run-v2 checkpoint (train.py --smoke, Bridge and SO-100/101 stores with a wrist camera), start the real
sim_server.py on a free port and run so100_client.py and replay_check.py against it as programs of their own. Everything is written to a
temporary folder.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VLA, V2_DATA = REPO / "stages" / "02-base-vla", REPO / "stages" / "06-v2-data"
sys.path[:0] = [str(HERE), str(VLA), str(V2_DATA)]
import blending as B  # noqa: E402
import replay_check as R  # noqa: E402
import so100_client as C  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="so100kit-"))
CAL = dict(shoulder_pan=117, shoulder_lift=103, elbow_flex=97, wrist_flex=107, wrist_roll=180, gripper=60)      # half ranges, degrees


def raises(kind, fn, *words):
    try:
        quiet(fn)
    except kind as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f"no {kind}")


def quiet(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        got = fn(*a, **k)
    return got, out.getvalue()


# ---------- blending.py ----------
def test_blend_math():
    """ACT's weights exp(-k i) with i = 0 the oldest, against the formula written out; each chunk gives the step it planned for."""
    rng = np.random.default_rng(0)
    chunks = rng.normal(size=(5, 8, 6))
    for k in (0.01, 0.5, -0.5):
        b = B.ChunkBlender(k)
        for s in range(5):
            b.add(chunks[s], s)
        want = [chunks[s][6 - s] for s in range(5)]
        w = np.exp(-k * np.arange(5))
        assert np.allclose(b.get(6)[:5], ((w[:, None] * want).sum(0) / w.sum())[:5], atol=1e-12)
        assert (np.diff(b.weights(5)) < 0).all() == (k > 0)
    b = B.ChunkBlender(0.3)
    b.add(np.tile(np.arange(6.0), (8, 1)), 0)
    b.add(np.tile(np.arange(6.0), (8, 1)), 1)
    assert np.allclose(b.get(3), np.arange(6.0))                    # chunks that agree are not changed
    b.add(np.full((8, 6), 7.0), 1)                                  # a second chunk of the same step replaces the first
    assert len(b.chunks) == 2
    assert np.isfinite(B.ChunkBlender(-500).weights(8)).all() and B.ChunkBlender(-500).weights(8)[-1] == 1


def test_blend_gripper_and_default():
    """The gripper is never averaged: it is the newest chunk's, open or shut, whatever k is, while the arm joints are averaged. By default the newest
    chunk weighs most, and --blend-k, the class and the replay agree on that default."""
    for k in (None, 0.01, 0.5, -0.5, 0):
        b = B.ChunkBlender() if k is None else B.ChunkBlender(k)
        for s, v in enumerate((100.0, 100.0, 100.0, 0.0)):              # three chunks say open, the newest says shut
            b.add(np.full((8, 6), v), s)
        got = b.get(4)
        assert got[5] == 0 and (k == 0 or 0 < got[0] < 100), (k, got)
        assert b.get(3)[5] == 0
    b = B.ChunkBlender()
    w = b.weights(8)
    assert b.k == -0.3 and (np.diff(w) > 0).all() and np.isclose(w[-1] / w[-2], np.exp(0.3)) and np.isclose(w.sum(), 1)
    assert C.parser().parse_args([]).blend_k == b.k


def test_blend_receding_horizon():
    """--blend-k 0: the newest chunk alone; a step that nothing covers gives None; old chunks are forgotten; bad chunks refused."""
    b = B.ChunkBlender(0)
    assert b.get(0) is None
    c = lambda v: np.full((8, 6), float(v)) + np.arange(8)[:, None]
    b.add(c(0), 0)
    assert [b.get(s)[0] for s in range(4)] == [0, 1, 2, 3]
    b.add(c(100), 4)
    assert [b.get(s)[0] for s in range(4, 12)] == [100 + s for s in range(8)]
    assert b.get(12) is None and not b.chunks
    b.add(c(5), 20)                                                 # late or early: only the steps it covers
    assert b.get(19) is None and b.get(22)[0] == 7
    for bad in (np.zeros((8, 7)), np.zeros(6), np.full((8, 6), np.nan)):
        raises(ValueError, lambda: b.add(bad, 0))


def test_blend_move_correlation():
    """The replay's corr_move of averaged chunks counts from where these chunks started. A policy that stands still scores None, one that moves half as far as
    the person 1, whatever k is; counted from the newest position alone, both would come out negative, for the average of older places lies behind a moving arm.
    A chunk's first target belongs to the step it was asked at: one step early or late is seen."""
    n = 80
    t = np.arange(n + 8)[:, None] * 0.2
    path = 40 * np.sin(t * np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))
    state, action = path[:n], path[1:]                              # the command of a step is where the arm is at the next one
    ahead = np.stack([action[i:i + 8] for i in range(n)][:n - 1])
    at = np.arange(n - 1)[:, None] + np.arange(8)
    run = lambda chunks: dict(state=state[:n - 1], action=action, chunks=chunks)
    wide = (100, -1e4, 1e4)

    def moved(chunks, k):
        got = R.score([run(chunks)], (k,), 4, 8, 5.0, wide[0], wide[1:], np.ones(5))
        return got["blended"][f"{k:g}"]["corr_move"]["elbow_flex"], got["chunk"]
    now = state[:n - 1, None]
    still, half = np.repeat(now, 8, 1), now + 0.5 * (ahead - now)
    for k in (-0.3, 0.01, 0.0):
        assert moved(still, k)[0] is None and moved(half, k)[0] > 0.9999 and moved(ahead, k)[0] > 0.9999, k
        assert moved(now - (ahead - now), k)[0] < -0.9999
    for chunks in (still, half):                                    # the measure as it was: from the newest chunk's position
        out, newest, _, _ = R.through_blender(run(chunks), 0.01, 1, 8, B.SafetyGuard(*wide))
        assert R.corr([(out - newest, action[:n - 1] - newest)])[2] < -0.3
    c = moved(half, 0.0)[1]
    assert c["corr_move"]["elbow_flex"] > 0.9999 < c["arm_corr_move"] and moved(still, 0.0)[1]["arm_corr_move"] is None
    out = lambda chunks: R.through_blender(run(chunks), -0.3, 1, 8, B.SafetyGuard(*wide))[0]
    assert np.abs(out(ahead) - action[:n - 1]).max() < 1e-9
    for by in (-1, 1):
        assert np.abs(out(path[np.clip(1 + at + by, 0, n + 7)]) - action[:n - 1])[10:].max() > 1
    r = run(ahead)
    assert R.person_clamped(r, B.SafetyGuard(*wide)) == 0 < R.person_clamped(r, B.SafetyGuard(1, -1e4, 1e4))


def test_guard_step_and_limits():
    """No target passes max_step from the step before, the joint limits or max_lead from the measured arm, whatever comes in; a second
    target in one step gets no second allowance; numbers that are not finite hold the arm."""
    lo, hi = np.r_[np.full(5, -90.0), 0], np.r_[np.full(5, 90.0), 100]
    g = B.SafetyGuard([15] * 5 + [50], lo, hi)
    raises(RuntimeError, lambda: g.filter(np.zeros(6), np.zeros(6), 0))
    g.reset(np.zeros(6))
    x, changed = g.filter([5, -5, 14, 15, 0, 40], np.zeros(6), 0)
    assert np.allclose(x, [5, -5, 14, 15, 0, 40]) and not changed.any()
    x, changed = g.filter([500, -500, 14, 15, 0, 100], x, 1)
    assert np.allclose(x, [20, -20, 14, 15, 0, 90]) and changed.tolist() == [True, True, False, False, False, True]
    again, _ = g.filter([500, -500, 14, 15, 0, 100], x, 1)
    assert np.allclose(again, x)
    rng, at, before = np.random.default_rng(1), np.zeros(6), x
    for s in range(2, 400):                                          # wild targets, an arm that follows
        x, _ = g.filter(rng.normal(size=6) * 1000, at, s)
        assert (np.abs(x - before) <= g.max_step + 1e-9).all() and (x >= lo - 1e-9).all() and (x <= hi + 1e-9).all()
        at, before = at + 0.6 * (x - at), x
    held, changed = g.filter([np.nan] * 6, at, 400)
    assert np.allclose(held, before) and changed.all() and g.held == 1
    # a blocked arm: the target stays within max_lead of where the arm is
    g = B.SafetyGuard(15, -90, 90)
    g.reset(np.zeros(6))
    for s in range(20):
        x, _ = g.filter(np.full(6, 80.0), np.zeros(6), s)
    assert np.allclose(x, 30)
    # an arm resting a little outside its limits is not made to jump
    g = B.SafetyGuard(15, -90, 90)
    g.reset([0, -104, 0, 0, 0, 0])
    x, changed = g.filter([0, -104, 0, 0, 0, 0], [0, -104, 0, 0, 0, 0], 0)
    assert x[1] == -104 and not changed.any()
    raises(ValueError, lambda: B.SafetyGuard(0, -90, 90))
    raises(ValueError, lambda: B.SafetyGuard(15, 90, -90))


def test_ramp():
    """A ramp ends on its goal in one step's ticks, in equal parts; goals that change in the middle never make it faster than max_step a step."""
    r = B.Ramp(np.zeros(6), 15, 6)
    r.to(np.full(6, 12.0))
    path = np.stack([r.tick() for _ in range(8)])
    assert np.allclose(path[:6, 0], np.arange(1, 7) * 2) and np.allclose(path[6:], 12)
    rng, last = np.random.default_rng(0), r.at
    for i in range(300):
        if i % 4 == 0:
            r.to(rng.normal(size=6) * 500)
        x = r.tick()
        assert (np.abs(x - last) <= 15 / 6 + 1e-9).all()
        last = x
    t = np.linspace(0, 1, 50)[:, None] * np.ones(6)
    assert np.allclose(B.jerk(t, 5), 0, atol=1e-9) and (B.jerk(np.random.default_rng(0).normal(size=(50, 6)), 5) > 1).all()


def test_pace():
    """The clock's speed limit: 20% at first, all of it after 2.5 s of motion; commands that bunch up or come late add nothing; a hold (restart) or a
    gap starts it slowly again. The ramp obeys it."""
    p, dt = B.Pace(30, 0.03), 0.03
    got = [p.allow(100 + i * dt)[0] / dt for i in range(200)]
    assert np.isclose(got[0], 6) and (np.diff(got) >= -1e-6).all() and got[40] < 20 and np.isclose(got[-1], 30)
    now = 100 + 199 * dt
    assert p.allow(now)[0] == 0 and np.isclose(p.allow(now + 0.01)[0], 0.3) and np.isclose(p.allow(now + 0.21)[0], 30 * dt)
    assert p.share() == 1 and np.isclose(p.allow(now + 5)[0], 6 * dt) and p.share() < 0.25       # nothing was sent for 5 s
    for i in range(100):
        p.allow(now + 5 + i * dt)
    assert p.share() == 1
    p.restart()
    assert np.isclose(p.share(), 0.2)
    r = B.Ramp(np.zeros(6), 15, 6)
    r.to(np.full(6, 12.0))
    assert np.allclose(r.tick(np.full(6, 0.5)), 0.5)
    g = B.SafetyGuard(15, -90, 90)
    g.reset(np.zeros(6))
    assert np.allclose(g.filter(np.full(6, 50.0), np.zeros(6), 0, 0.2)[0], 3)
    raises(ValueError, lambda: B.Pace(0, 0.03))


# ---------- so100_client.py: numbers ----------
def test_joint_map():
    """--joint-signs and --joint-offsets: the way out is the exact inverse of the way in; a movement the model asks for is the same movement of
    the real joint, turned over where the joint counts the other way; the six joints sit in the server's seven slots as in training."""
    rng = np.random.default_rng(0)
    for signs, offsets in (([1] * 6, [0] * 6), ([1, -1, 1, -1, 1, 1], [0, 5, -3, 0, 90, 0]), ([-1] * 6, [1, 2, 3, 4, 5, 6])):
        m, x = C.JointMap(signs, offsets), rng.uniform(-90, 90, (4, 6))
        assert np.allclose(m.to_arm(m.to_model(x)), x) and np.allclose(m.to_model(m.to_arm(x)), x)
        step = np.array([10.0, 10, 10, 10, 10, 10])
        assert np.allclose(m.to_arm(m.to_model(x) + step) - x, step * signs)
        args = C.parser().parse_args(m.flags().split())              # the printed flags are the map
        assert np.allclose(C.JointMap(args.joint_signs, args.joint_offsets).to_model(x), m.to_model(x))
    g = C.JointMap([1, 1, 1, 1, 1, -1])
    assert g.to_model([0, 0, 0, 0, 0, 100])[5] == 0 and g.to_model([0, 0, 0, 0, 0, 0])[5] == 100
    raises(ValueError, lambda: C.JointMap([1, 1, 2, 1, 1, 1]))
    raises(SystemExit, lambda: quiet(C.parser().parse_args, ["--joint-signs=1,1"]))
    from convert import DIM_MASK, so100
    x = np.arange(1.0, 7)
    s7 = np.asarray(so100(np.tile(x, (6, 1)), np.tile(x, (6, 1)), 6)[0])[0]
    assert np.allclose(C.to_slots(x), s7) and np.allclose(C.from_slots(s7), x) and DIM_MASK["so100"] == C.SLOTS and C.to_slots(x).dtype == np.float32


def test_same_numbers_as_training():
    """The kit's copies of the training numbers are the repository's, its joint order too, and its pictures are resized as the packed ones."""
    import v2 as W
    import v2_frames as F
    from lerobot_io import _resize
    from so100_scale import JOINTS
    assert np.allclose(C.HALF_RANGE / 100, F.SO100_DEGREES) and C.BLANK_STD == F.WRIST_BLANK_STD and B.JOINTS[:5] == JOINTS
    assert C.History().seconds == W.PAST_SECONDS and "wrist_image" in W.WRIST_VIEWS
    im = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    assert np.array_equal(C.prepare(im), _resize(im, 256)) and C.prepare(C.prepare(im)).shape == (256, 256, 3)
    for bad in (im[..., 0], im.astype(np.float32)):
        raises(ValueError, lambda: C.prepare(bad))


def test_history():
    """The five past frames, 5 ... 1 s back and oldest first, against sim_client.py's own past_frames at 5 Hz; a loop that ran late picks by
    the clock; nothing older than needed is kept."""
    import importlib.util
    import vla  # noqa: F401 - it puts the stage-0 data folder on the path, as sim_eval does
    stub = types.ModuleType("sim_eval")
    stub.SHORT, stub.INSTRUCTIONS = {}, {}
    sys.modules.setdefault("sim_eval", stub)
    spec = importlib.util.spec_from_file_location("sim_client_kit", VLA / "sim_client.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    h, seen = C.History(slack=0.1), []
    for k in range(40):
        seen.append(np.full((256, 256, 3), k, np.uint8))
        h.push(100 + k * 0.2, seen[-1])
        got, valid = h.past(100 + k * 0.2)
        want, ok = S.past_frames(seen, 5.0, C.History().seconds)
        assert np.array_equal(valid, ok) and np.array_equal(got, want), k
    assert len(h.frames) <= 27 and valid.all()
    h = C.History(slack=0.1)
    for t in (0.0, 0.25, 1.05, 1.35, 2.2):
        h.push(t, np.full((256, 256, 3), int(t * 100) % 256, np.uint8))
    got, valid = h.past(2.2)
    assert valid.tolist() == [False] * 3 + [True, False] and got[3, 0, 0, 0] == 25 and not got[4].any()      # 1 s ago: the nearest is 0.15 s off
    got, valid = h.past(2.4)
    assert valid.tolist() == [False] * 4 + [True] and got[4, 0, 0, 0] == 135


def test_limits():
    """The joint limits: this arm's own calibrated range less a degree, the roll under the cable's limit, in degrees and in percent."""
    cal = {j: types.SimpleNamespace(range_min=round(2047.5 - h * 4095 / 360), range_max=round(2047.5 + h * 4095 / 360)) for j, h in CAL.items()}
    lo, hi = C.arm_limits("degrees", cal)
    assert np.allclose(hi[:4], [116, 102, 96, 106], atol=0.1) and hi[4] == 160 and np.allclose(lo[:5], -hi[:5]) and (lo[5], hi[5]) == (0, 100)
    lo, hi = C.arm_limits("percent", cal)
    assert np.allclose(hi[:5], [100 * 116 / 117, 100 * 102 / 103, 100 * 96 / 97, 100 * 106 / 107, 100 * 160 / 180], atol=0.1)
    for u in ("degrees", "percent"):
        lo, hi = C.arm_limits(u)
        assert (hi[:5] <= C.HALF_RANGE / C.per_unit(u)).all() and (lo < hi).all()


# ---------- --check-calib ----------
def test_check_rest():
    """The folded pose: a right arm passes; a joint that counts the other way, a wrong zero, a gripper the wrong way round and the old calibration are
    each named, and the flags it prints put the arm right. The recorded arms of the newer calibration pass it too."""
    fold = C.MockArm().at
    got, fix = C.check_rest(fold)
    assert all(f["ok"] for f in got) and fix.flags() == "" and len(got) == 4
    for units in ("degrees", "percent"):
        for turn, shift in (((1,), None), ((2,), None), ((1, 2), None), ((5,), None), ((), [0, 40, 0, 0, 0, 0]), ((), [0, 0, -45, 0, 0, 0]), ((), [60, 0, 0, 0, 0, 0]),
                            ((1,), [0, 0, 30, 0, 0, 0])):
            arm = C.MockArm(units, turn=turn, shift=shift)
            got, fix = C.check_rest(arm.read(), units)
            bad = {f["joint"] for f in got if not f["ok"]}
            assert bad == {B.JOINTS[j] for j in (*turn, *np.flatnonzero(shift if shift else [0] * 6))}, (turn, shift, got)
            assert [j for j in range(6) if fix.signs[j] < 0] == list(turn), (turn, fix.flags())
            again, same = C.check_rest(arm.read(), units, fix)
            assert all(f["ok"] for f in again) and same.flags() == fix.flags(), (turn, shift, again)
            if turn:
                assert any("OTHER WAY ROUND" in f["says"] for f in got)
    got, fix = C.check_rest([0, 190, 180, 60, 0, 2])                 # LeRobot before June 2025
    assert len(got) == 1 and not got[0]["ok"] and "June 2025" in got[0]["says"] and fix.flags() == ""
    import test_v2_fixes as TF                                       # the same convention as so100_calib.py's: folded about -100 and +90, the lift rises
    S, _ = TF.arm_rows("new", 0)
    got, _ = C.check_rest(S[0][C.USED])
    assert {f["joint"]: f["ok"] for f in got}["shoulder_lift"] and {f["joint"]: f["ok"] for f in got}["elbow_flex"]
    old, _ = TF.arm_rows("old", 0)
    assert not C.check_rest(old[0][C.USED])[0][0]["ok"]
    out = S[30][C.USED]                                              # reached out: hand-moved from the fold, lift + and elbow -
    for j, _, want in C.MOVES[1:3]:
        assert C.check_move(j, S[0][C.USED], out, want)[0]["ok"]


def test_check_calib():
    """The whole --check-calib talk with an arm moved by hand: it never sends a command and never asks for torque; a right arm gives 0, one with
    joints that count the other way gives 1 and flags that make the second round pass."""
    class Hand(C.MockArm):
        def open(self, torque):
            assert not torque
            super().open(torque)

        def move(self, joint, by):                                  # by: degrees as a right arm counts
            self.at[joint] += by * (-1 if joint in self.turned else 1)
    moves = {j: 30 * want for j, _, want in C.MOVES}

    def check(turn, argv=(), small=False):
        arm = Hand(turn=turn)
        arm.turned, asked = turn, []

        def ask(text):
            asked.append(text)
            for j, name in enumerate(B.JOINTS):
                if text.strip().startswith(name):
                    first = small and sum(x.strip().startswith(name) for x in asked) == 1
                    arm.move(j, 3 if first else moves[j])
            return ""
        rc, said = quiet(C.main, ["--check-calib", "--port", "x", *argv], arm=arm, ask=ask)
        assert not arm.sent and not arm.torque
        return rc, said, asked
    rc, said, asked = check(())
    assert rc == 0 and "WARN" not in said and "== PASS" in said and len(asked) == 7, said
    rc, said, asked = check((), small=True)
    assert rc == 0 and len(asked) == 13 and "do it again" in said      # each move asked twice
    for turn in ((0,), (3, 4), (1, 5), (0, 1, 2, 3, 4, 5)):
        rc, said, _ = check(turn)
        flags = [x.strip() for x in said.splitlines() if x.strip().startswith("--joint")]
        assert rc == 1 and len(flags) == 1 and flags[0] == "--joint-signs=" + ",".join("-1" if j in turn else "1" for j in range(6)), said
        rc, said, _ = check(turn, flags[0].split())
        assert rc == 0, said
    rc, said = quiet(C.main, ["--check-calib", "--port", "x", "--rest-only"], arm=Hand())
    assert rc == 0 and "only checked by the hand-moved part" in said
    cal = {j: types.SimpleNamespace(range_min=round(2047.5 - h * 4095 / 360), range_max=round(2047.5 + h * 4095 / 360)) for j, h in CAL.items()}
    assert all(f["ok"] for f in C.check_ranges(cal))
    cal["elbow_flex"].range_max = 2100
    assert [f["joint"] for f in C.check_ranges(cal) if not f["ok"]] == ["elbow_flex"]


# ---------- LeRobot, made up ----------
class FakeBus:
    """What LeRobotArm uses of a Feetech bus; every write is kept."""

    def __init__(self, at):
        self.at, self.is_connected, self.is_calibrated, self.torque, self.writes, self.fail = dict(zip(B.JOINTS, at)), False, True, False, [], 0
        self.goal, self.off_fails = {j: 77.0 for j in B.JOINTS}, False      # the goal of a run before: the arm has been moved by hand since

    def connect(self):
        self.is_connected = True

    def disconnect(self, disable_torque=True):
        self.is_connected = False
        if disable_torque:
            if self.off_fails:
                raise ConnectionError("Failed to disable torque")
            self.writes.append("torque off")
            self.torque = False

    @contextlib.contextmanager
    def torque_disabled(self):                                       # as LeRobot's
        self.torque = False
        try:
            yield
        finally:
            self.enable_torque()

    def enable_torque(self, motors=None, num_retry=0):
        self.torque = True
        self.writes.append("torque on")
        self.at = dict(self.goal)                                    # the motors go to whatever goal they have

    def write(self, what, motor, value, *, normalize=True, num_retry=0):
        assert what == "Goal_Position" and not normalize and isinstance(value, int)
        self.goal[motor] = float(value)

    def sync_read(self, what, motors=None, *, normalize=True, num_retry=0):
        assert what == "Present_Position" and self.is_connected
        if self.fail:
            self.fail -= 1
            raise ConnectionError("Incorrect status packet!")
        return dict(self.at)

    def sync_write(self, what, values, **_):
        assert what == "Goal_Position" and self.torque and set(values) == set(B.JOINTS)
        self.writes.append(values)
        self.at = self.goal = dict(values)


@contextlib.contextmanager
def fake_lerobot(module: str, at):
    """A lerobot package with one follower class in `module`; gives the list of the robots made."""
    made, version = [], C.lerobot_version
    C.lerobot_version = lambda: C.LEROBOT

    class Config:
        def __init__(self, port, id=None, use_degrees=False, calibration_dir=None):
            self.port, self.id, self.use_degrees = port, id, use_degrees

    class Follower:
        def __init__(self, config):
            self.config, self.bus = config, FakeBus(at)
            self.calibration = {j: types.SimpleNamespace(range_min=round(2047.5 - h * 4095 / 360), range_max=round(2047.5 + h * 4095 / 360)) for j, h in CAL.items()}
            made.append(self)

        def configure(self):
            assert self.bus.is_connected
            with self.bus.torque_disabled():
                self.bus.writes.append("configure")
    names = ["lerobot", "lerobot.robots", module]
    mods = {n: types.ModuleType(n) for n in names}
    for n in names[:2]:
        mods[n].__path__ = []
    for cls in ("SO100Follower", "SO101Follower"):
        setattr(mods[module], cls, Follower)
        setattr(mods[module], cls + "Config", Config)
    was = {n: sys.modules.get(n) for n in names}
    sys.modules.update(mods)
    try:
        yield made
    finally:
        C.lerobot_version = version
        for n in names:
            sys.modules.pop(n, None)
            if was[n] is not None:
                sys.modules[n] = was[n]


def test_lerobot_arm():
    """The LeRobot adapter on a made-up lerobot, old and new module names: reading writes nothing at all to the motors, the torque comes on with the
    present pose as the goal and not with the goal of the last run, a dropped packet is read again, an arm without its calibration is refused, and closing switches the torque off once."""
    at = [1.0, -100, 96, 60, 0, 2]
    for module in ("lerobot.robots.so_follower", "lerobot.robots.so101_follower"):
        with fake_lerobot(module, at) as made:
            arm = C.LeRobotArm("/dev/x", "my_arm", "degrees")
            bus = made[0].bus
            assert made[0].config.use_degrees and made[0].config.id == "my_arm"
            arm.open(torque=False)
            assert np.allclose(arm.read(), at)
            raises(RuntimeError, lambda: arm.send(at), "reading only")
            bus.fail = 2
            assert np.allclose(arm.read(), at)
            bus.fail = 3
            raises(ConnectionError, arm.read)
            arm.close()
            arm.close()
            assert bus.writes == [] and not bus.is_connected
            arm.open(torque=True)
            assert bus.writes == ["configure", "torque on"] and np.allclose(arm.read(), at) and "enable_torque" not in vars(bus)
            raises(ValueError, lambda: arm.send([np.nan] * 6))
            arm.close()
            assert bus.writes[-1] == "torque off" and not arm.torque
            bus.is_calibrated, n = False, len(bus.writes)
            raises(RuntimeError, lambda: arm.open(torque=True), "lerobot-calibrate")
            assert len(bus.writes) == n and not bus.is_connected
            assert C.LeRobotArm("/dev/x", None, "percent").robot.config.use_degrees is False
            rc, said = quiet(C.main, ["--check-calib", "--rest-only", "--port", "x"])
            assert rc == 0 and made[-1].bus.writes == [] and "elbow_flex" in said, said
            made.clear()
            C.lerobot_version = lambda: "0.4.4"
            raises(SystemExit, lambda: C.main(["--check-calib", "--rest-only", "--port", "x"]), "0.4.4", "0.7.1", "--allow-lerobot-version")
            assert not made
            rc, said = quiet(C.main, ["--check-calib", "--rest-only", "--port", "x", "--allow-lerobot-version"])
            assert rc == 0 and "WARNING LeRobot 0.4.4" in said and made
            C.lerobot_version = lambda: C.LEROBOT
            arm = C.LeRobotArm("/dev/x", "my_arm", "degrees")             # motors that cannot be switched off: no claim that they are
            arm.open(torque=True)
            made[-1].bus.off_fails = True
            ok, said = quiet(C.switch_off, arm)
            assert not ok and "COULD NOT SWITCH THE MOTORS OFF" in said and "power switch" in said
    if "lerobot" not in sys.modules and not importlib_has("lerobot"):
        raises(SystemExit, lambda: C.LeRobotArm("/dev/x", None, "degrees"), "lerobot[feetech]")


def importlib_has(name):
    import importlib.util
    return importlib.util.find_spec(name) is not None


# ---------- a stand-in for the server, which keeps every request ----------
class StubServer:
    """/info and /act as sim_server.py answers them, for a policy that is a function of the state: fn(state [7], n) -> chunk [8, 7]."""

    def __init__(self, fn=None, key="new arm, degrees", delay=0.0, **v2):
        self.fn = fn or (lambda s, n: np.tile(s, (8, 1)))
        self.got, self.delay = [], delay
        self.v2 = dict(dict(embodiment="so101", dim_mask=C.SLOTS, stats_key=key, wrist=True, horizon=8, past_seconds=[5, 4, 3, 2, 1], fps=5.0), **v2)
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def send(self, code, body):
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.send(200, json.dumps(dict(ckpt="stub.pt", step=1, weights="raw", v2=stub.v2)).encode())

            def do_POST(self):
                z = dict(np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))), allow_pickle=False))
                time.sleep(stub.delay)
                stub.got.append(z)
                chunk = stub.fn(z["state"], len(stub.got) - 1)
                if isinstance(chunk, str):
                    return self.send(500, chunk.encode())
                b = io.BytesIO()
                np.savez(b, chunk_raw=np.asarray(chunk, np.float32), chunk_norm=np.zeros((8, 7), np.float32), state_norm=np.zeros(7, np.float32), seconds=np.float32(0),
                         nonfinite=np.int32(getattr(stub, "nonfinite", 0)), wrist=np.bool_("wrist_image" in z), text=np.array(""))
                self.send(200, b.getvalue())

            def log_message(self, *a):
                pass
        self.http = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.http.shutdown()
        self.http.server_close()


def client(stub, *argv, arm=None, ask=input, camera=None):
    log = TMP / "log.json"
    log.unlink(missing_ok=True)
    was, C.Camera = C.Camera, camera or (lambda source, width, height, name: C.MockCamera(name.split()[0]))       # with an arm given: the way of a real one but for OpenCV
    try:
        rc, said = quiet(C.main, ["--server", stub.url, "--log", str(log), *argv] + ([] if arm else ["--mock-robot"]), arm=arm, ask=ask)
    finally:
        C.Camera = was
    return rc, said, json.loads(log.read_text())


def test_client_requests():
    """What the client sends: names, shapes, types and units of each field; the frame of a second ago is the picture that was sent a second ago;
    the wrist picture is left out when asked, when the checkpoint has none, and when it is blank."""
    with StubServer() as s:
        rc, said, log = client(s, "--dry-run", "--seconds", "2.4", "--task", "Pick up the red cube", "--preview", str(TMP / "p.jpg"))
        assert rc == 0 and "DRY RUN" in said and log["stopped"] == "time"
        for z in s.got:
            assert set(z) == {"image", "wrist_image", "state", "instruction", "noise", "past_images", "past_valid", "episode", "step"}
            assert z["image"].shape == z["wrist_image"].shape == (256, 256, 3) and z["image"].dtype == z["past_images"].dtype == np.uint8
            assert z["past_images"].shape == (5, 256, 256, 3) and z["past_valid"].dtype == bool and z["state"].dtype == z["noise"].dtype == np.float32
            assert z["noise"].shape == (8, 7) and str(z["instruction"]) == "Pick up the red cube"
            assert np.allclose(z["state"], C.to_slots([2, -100, 96, 60, 0, 2]))
        by = {int(z["step"]): z for z in s.got}
        assert max(by) >= 9 and all(np.array_equal(by[k]["past_valid"], [False] * 3 + [k >= 10, k >= 5]) for k in by)
        pairs = [k for k in by if k - 5 in by]
        assert pairs and all(np.array_equal(by[k]["past_images"][4], by[k - 5]["image"]) for k in pairs)
        assert not by[0]["past_images"].any() and Image.open(TMP / "p.jpg").size == (512, 256)
    for argv, v2 in ((["--no-wrist"], {}), ([], dict(wrist=False))):
        with StubServer(**v2) as s:
            client(s, "--dry-run", "--seconds", "0.6", *argv)
            assert s.got and all("wrist_image" not in z for z in s.got)
    was, C.MockCamera.read = C.MockCamera.read, lambda self: np.full((480, 640, 3), 3, np.uint8)
    try:
        with StubServer() as s:
            _, said, _ = client(s, "--dry-run", "--seconds", "0.6")
            assert s.got and all("wrist_image" not in z for z in s.got) and "nearly one colour" in said
    finally:
        C.MockCamera.read = was
    with StubServer() as s:
        client(s, "--dry-run", "--seconds", "0.6", "--compress")       # np.load reads both
        assert s.got[0]["image"].shape == (256, 256, 3)


def test_client_dry_run_and_live():
    """--dry-run sends the motors nothing. A live run follows the policy, comes back to where it started and goes limp; joints that count the other way
    move the right way; a mad policy moves no joint faster than --max-step-deg a step nor past its limits."""
    push = lambda s, n: np.tile(s, (8, 1)) + np.outer(np.arange(1, 9), [4, 4, -4, 0, 0, 0, 5])
    with StubServer(push) as s:
        arm = C.MockArm()
        _, _, log = client(s, "--dry-run", "--seconds", "1", arm=arm)
        assert arm.sent == [] and log["steps"][-1]["command"] is not None
    with StubServer(push) as s:                                        # it asks before it moves, and Ctrl+C there leaves the arm alone
        arm = C.MockArm()

        def leave(text):
            assert "WILL MOVE" in text and not arm.torque
            raise KeyboardInterrupt
        raises(KeyboardInterrupt, lambda: client(s, "--seconds", "1", arm=arm, ask=leave))
        assert arm.sent == [] and arm.reads == 0
    for blend in ("0.01", "0"):
        with StubServer(push) as s:
            arm, right = C.MockArm(), C.MockArm()
            rc, said, log = client(s, "--seconds", "2", "--blend-k", blend, "--yes", arm=arm)
            sent = np.stack(arm.sent)
            assert rc == 0 and not arm.torque and log["exec_steps"] == (1 if blend == "0.01" else 4)
            reach = sent - right.at
            assert reach[:, 0].max() > 8 and reach[:, 1].max() > 8 and reach[:, 2].min() < -8 and np.abs(reach[:, 3:5]).max() < 1e-6
            assert np.allclose(sent[-1], right.at) and np.abs(arm.at - right.at).max() < 2 and "back to the start pose" in said
    with StubServer(push) as s:                                        # lift and gripper mounted the other way round
        arm = C.MockArm(turn=(1, 5))
        start = arm.at.copy()
        client(s, "--seconds", "1.6", "--joint-signs=1,-1,1,1,1,-1", "--yes", arm=arm)
        assert np.allclose(s.got[0]["state"], C.to_slots([2, -100, 96, 60, 0, 2])), s.got[0]["state"]
        reach = np.stack(arm.sent) - start
        assert reach[:, 0].max() > 5 and reach[:, 1].min() < -5 and reach[:, 5].min() < -5 and reach[:, 1].max() < 1e-6
    rng = np.random.default_rng(0)
    with StubServer(lambda s, n: rng.normal(size=(8, 7)) * 2000) as s:
        arm = Timed()
        _, said, log = client(s, "--seconds", "4", "--yes", "--control-hz", "20", arm=arm)
        sent, (lo, hi) = np.stack(arm.sent), C.arm_limits("degrees")
        most = np.r_[np.full(5, 5.0), 50] / 4 + 1e-6
        assert (np.abs(np.diff(sent, axis=0)) <= most).all() and "clamped" in said and "25 degrees a second" in said
        assert (sent >= np.minimum(lo, C.MockArm().at) - 1e-6).all() and (sent <= np.maximum(hi, C.MockArm().at) + 1e-6).all()
        assert sum(log["guard"]["changed_share"].values()) > 3


class Timed(C.MockArm):
    """A mock arm that notes when each command came."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.when = []

    def send(self, target):
        self.when.append(time.monotonic())
        super().send(target)

    def track(self, joint=0):
        return np.array(self.when), np.stack(self.sent)[:, joint]


def fastest(t, x, tick, window=0.2) -> float:
    """The highest speed over any stretch of at least `window` seconds. A command may count for the tick before it."""
    top = 0.0
    for i in range(len(t)):
        for j in np.flatnonzero(t >= t[i] + window)[:3]:
            top = max(top, abs(x[j] - x[i]) / (t[j] - t[i] + tick))
    return top


def travelled(t, x, start, seconds) -> float:
    """How far in the first seconds after the time start."""
    at = np.flatnonzero((t >= start) & (t <= start + seconds))
    return abs(x[at[-1]] - x[at[0]])


FAR = lambda s, n: np.tile(s, (8, 1)) + np.array([60.0, 0, 0, 0, 0, 0, 0])


def test_client_slow_start():
    """A policy that wants the arm far away at once: 5 degrees a second at first and 25 only after 2.5 s; the same again after a hold for want of a chunk, and
    on the way back, which starts after a second of standing still and obeys the run's limit whatever --return-speed says."""
    def fn(s, n):
        time.sleep(2.4 if n == 17 else 0)                              # one answer comes too late, after 3.4 s
        return FAR(s, n)
    with StubServer(fn) as s:
        arm = Timed()
        rc, said, log = client(s, "--seconds", "7", "--return-speed", "90", "--yes", arm=arm)
        (t, x), tick = arm.track(), 1 / 30
        assert rc == 0 and log["returned"] and x[-1] == 2 and log["motors_off"]
        go = t[np.flatnonzero(np.abs(x - 2) > 1e-6)[0]]
        assert 1 < travelled(t, x, go, 0.5) < 5.5, travelled(t, x, go, 0.5)         # 12.5 at full speed
        assert 8.5 < travelled(t, x, go + 2.6, 0.5) <= 13, travelled(t, x, go + 2.6, 0.5)
        assert fastest(t, x, tick) < 25.5, fastest(t, x, tick)
        stand = [k for k, y in enumerate(log["steps"]) if y["target"] is None and k > 10]
        assert len(stand) >= 2 and "slow network" in said, stand
        again = t[0] + 0.2 * (stand[-1] + 1)
        assert 0.5 < travelled(t, x, again, 0.5) < 6, travelled(t, x, again, 0.5)
        gap = int(np.argmax(np.diff(t)))                                 # the second of standing still
        assert t[gap + 1] - t[gap] > 0.95 and "holding still for a second" in said
        back = travelled(t, x, t[gap + 1], 0.5), fastest(t[gap + 1:], x[gap + 1:], tick), len(t) - gap, x[gap]
        assert 1 < back[0] < 5.5 and back[1] > 18, back
    said = said[said.index("== "):]
    assert "BACK TO WHERE IT STARTED" in said and "LIMP" in said and said.index("LIMP") < said.index("holding still")


def test_speed_caps():
    """--hz does not make the arm faster, late loops neither; flags above the hard limits are refused with a reason, before anything is opened."""
    a = C.parser().parse_args([])
    for hz in (1, 5, 10, 50, 500):
        for step, top, want in ((5, None, 25), (18, None, 90), (18, 40, 40), (1000, None, 90)):
            a.hz, a.max_step_deg, a.max_speed_deg = hz, step, top
            most, speed, _ = C.limits_of(a, C.true_degrees("degrees"))
            assert (speed[:5] <= want + 1e-9).all() and np.allclose(most * hz, speed) and (most[:5] <= 18).all() and speed[5] * 1.2 <= 90 + 1e-9 and (hz < 5 or np.isclose(speed[0], want)), (hz, step, top, speed)
    for argv, most in ((("--hz", "50"), 25), (("--hz", "20", "--max-step-deg", "18"), 90)):
        with StubServer(FAR) as s:
            arm = Timed()
            client(s, "--seconds", "4", "--yes", *argv, arm=arm)
            top = fastest(*arm.track(), 1 / 30)
            assert 0.6 * most < top < 1.02 * most, (argv, top)
    for argv in (["--max-step-deg", "18.1"], ["--max-step-deg", "1000"], ["--max-speed-deg", "91"], ["--return-speed", "91"], ["--max-step-gripper", "51"], ["--max-step-deg", "inf"], ["--hz", "nan"], ["--control-hz", "19"]):
        err, arm = io.StringIO(), Timed()
        with contextlib.redirect_stderr(err):
            raises_quietly(lambda: C.main(["--port", "x", "--server", "http://127.0.0.1:9", "--wait", "0", *argv], arm=arm))
        assert argv[0] in err.getvalue() and ("hard limit" in err.getvalue() or "in jumps" in err.getvalue() or argv[1] in ("inf", "nan")), err.getvalue()
        assert not arm.reads and not arm.sent


def ranges(**half):
    """A calibration with these half ranges in degrees."""
    return {j: types.SimpleNamespace(range_min=round(2047.5 - h * 4095 / 360), range_max=round(2047.5 + h * 4095 / 360)) for j, h in dict(CAL, **half).items()}


def test_true_degrees():
    """The cap is in real degrees whatever the arm counts in: an arm in percent whose joints were calibrated 1.29 times wider than usual, and jaws of any
    range. In percent without a known range: no live run. At least --control-hz commands a second at any --hz."""
    wide = ranges(**{j: 1.29 * h for j, h in zip(B.JOINTS[:4], C.HALF_RANGE)})

    class Wide(Timed):
        def calibration(self):
            return wide
    pan = 1.29 * 117 / 100
    assert np.isclose(C.true_degrees("percent", wide)[0], pan, atol=1e-3) and np.allclose(C.true_degrees("degrees", wide), [1] * 5 + [1.2], atol=1e-3)
    with StubServer(FAR, key="new arm, percent") as s:
        for argv, most in ((("--max-step-deg", "18"), 90), ((), 25)):
            arm = Wide("percent")
            rc, said, log = client(s, "--seconds", "4", "--yes", *argv, arm=arm)
            t, x = arm.track()
            top = fastest(t, x * pan, 1 / 30)
            assert rc == 0 and log["returned"] and 0.6 * most < top < 1.02 * most, (argv, top)

        class Unknown(Timed):
            known_range = False
        arm = Unknown("percent")
        raises(RuntimeError, lambda: client(s, "--seconds", "0.4", "--yes", arm=arm), "range is not known")
        assert not arm.sent and not arm.torque
        assert client(s, "--seconds", "0.4", "--dry-run", arm=Unknown("percent"))[0] == 0
    a = C.parser().parse_args(["--max-step-gripper", "50"])
    for half in (30, 60, 90):
        unit = C.true_degrees("degrees", ranges(gripper=half))
        most, speed, _ = C.limits_of(a, unit)
        assert np.isclose(unit[5], half / 50, atol=1e-3) and np.isclose(speed[5] * unit[5], 90)
    clap = lambda s, n: np.tile(np.r_[s[:6], 100.0 * (n // 6 % 2 == 0)], (8, 1))
    for argv in ((), ("--max-step-gripper", "50")):
        with StubServer(clap) as s:
            arm = Timed()
            client(s, "--seconds", "6", "--yes", *argv, arm=arm)
            t, x = arm.track(5)
            assert 45 < fastest(t, x * 1.2, 1 / 30) < 92, fastest(t, x * 1.2, 1 / 30)
    with StubServer(FAR) as s:
        arm = Timed()
        client(s, "--seconds", "2", "--hz", "14", "--control-hz", "20", "--yes", arm=arm)
        assert np.median(np.diff(arm.when)) < 1 / 20 + 0.005
        assert client(s, "--seconds", "0.4", "--control-hz", "5", "--dry-run", arm=Timed())[0] == 0


def raises_quietly(fn):
    try:
        fn()
    except SystemExit as e:
        assert e.code == 2, e.code
        return
    raise AssertionError("not refused")


def test_go_back():
    """The way back: a straight line, slow at first, never above the given speed, and it ends where the run began. Something in the way: the commands stay
    within `lead` of the arm, it says so, and gives time to take hold."""
    start, at, speed = np.zeros(6), np.array([30.0, -15, 0, 0, 0, 6]), np.full(6, 20.0)
    arm = Timed(start=at)
    arm.torque = True
    ok, _ = quiet(C.go_back, arm, at, start, speed, np.full(6, 10.0), 1 / 30)
    (t, x), y = arm.track(), np.stack(arm.sent)
    assert ok and np.allclose(y[-1], start) and np.allclose(y[:, 1], -x / 2) and np.allclose(y[:, 5], x / 5)
    assert fastest(t, x, 1 / 30) < 20.4 and 0.5 < travelled(t, x, t[0], 0.5) < 4.5
    assert (np.diff(x) <= 1e-9).all() and np.abs(np.diff(x)).max() <= 20 / 30 + 1e-6

    class Stuck(Timed):
        def read(self):
            return at.copy()
    was, C.BLOCKED, C.GRAB = (C.BLOCKED, C.GRAB), 0.3, 0.1
    try:
        arm = Stuck(start=at)
        arm.torque = True
        ok, said = quiet(C.go_back, arm, at, start, speed, np.full(6, 10.0), 1 / 30)
        assert ok is False and "HOLD IT" in said and np.abs(np.stack(arm.sent) - at).max() <= 10
    finally:
        C.BLOCKED, C.GRAB = was


def test_go_back_held_object():
    """An object that keeps the jaws open does not stop the way back: the arm gets home with the squeeze kept, and it says that the object will drop. A joint
    whose command is too far ahead of it may move when that brings the two together."""
    class Holding(Timed):                                              # an object 40 wide in the jaws
        def read(self):
            super().read()
            return np.r_[self.at[:5], max(self.at[5], 40.0)]
    start, at = np.array([0, 0, 0, 0, 0, 2.0]), np.array([30.0, -15, 0, 0, 0, 35])
    arm = Holding(start=at)
    arm.torque = True
    ok, said = quiet(C.go_back, arm, at, start, np.full(6, 40.0), np.r_[np.full(5, 10.0), 20], 1 / 30)
    y = np.stack(arm.sent)
    assert ok and np.allclose(y[-1, :5], 0) and 20 <= y[-1, 5] < 22 and "IT DROPS" in said and "HOLD IT" not in said, (ok, y[-1], said)
    shut = lambda s, n: np.tile(np.r_[s[0] + 60, s[1:6], 0], (8, 1))
    with StubServer(shut) as s:                                        # the whole client; the run began with the jaws shut, then took the object
        arm = Holding()
        arm.read = lambda n=[0]: (n.__setitem__(0, n[0] + 1), arm.at.copy() if n[0] < 3 else np.r_[arm.at[:5], 40.0])[1]
        rc, said, log = client(s, "--seconds", "3", "--max-step-gripper", "10", "--yes", arm=arm)
        assert rc == 0 and log["returned"] and abs(arm.sent[-1][0] - 2) < 1e-9 and "HOLD IT" not in said, said
    arm = Timed(start=np.zeros(6))
    arm.torque = True
    at, start = np.r_[20.0, np.zeros(5)], np.r_[-20.0, np.zeros(5)]
    arm.read = lambda: np.zeros(6) if not arm.sent or arm.sent[-1][0] > 5 else arm.at.copy()      # the arm hangs 20 behind its command at first
    ok, said = quiet(C.go_back, arm, at, start, np.full(6, 40.0), np.full(6, 10.0), 1 / 30)
    assert ok and arm.sent[-1][0] == -20 and "HOLD IT" not in said, said


def test_lost_reads_and_early_stop():
    """The arm does not answer for a third of a second on the way back: it still gets home. It never answers again: time to take hold before the torque goes. A
    Ctrl+C right after the motors came on, before the run begins: they are switched off."""
    class Deaf(Timed):
        def __init__(self, seconds):
            super().__init__(start=[20.0, 0, 0, 0, 0, 0])
            self.torque, self.seconds, self.since = True, seconds, None

        def read(self):
            if len(self.sent) >= 5:
                self.since = self.since or time.monotonic()
                if time.monotonic() - self.since < self.seconds:
                    raise ConnectionError("no answer")
            return super().read()
    arm = Deaf(0.35)
    ok, _ = quiet(C.go_back, arm, arm.at.copy(), np.zeros(6), np.full(6, 40.0), np.full(6, 10.0), 1 / 30)
    assert ok and np.allclose(arm.sent[-1], 0)

    class Lost(Timed):
        off = None

        def read(self):
            if self.reads > 12:
                self.gone = getattr(self, "gone", time.monotonic())
                raise ConnectionError("port gone")
            return super().read()

        def close(self):
            self.off = self.off or time.monotonic()
            super().close()
    was, C.GRAB = C.GRAB, 1.5
    try:
        with StubServer(FAR) as s:
            arm = Lost()
            rc, said, log = client(s, "--seconds", "10", "--yes", arm=arm)
            assert rc == 1 and "HOLD THE ARM" in said and arm.off - arm.gone > 1 + C.PATIENCE + C.GRAB - 0.05 and not log["returned"], arm.off - arm.gone
    finally:
        C.GRAB = was

    class Early(Timed):
        def open(self, torque):
            super().open(torque)
            raise KeyboardInterrupt
    with StubServer(FAR) as s:
        arm = Early()
        raises(KeyboardInterrupt, lambda: client(s, "--seconds", "1", "--yes", arm=arm))
        assert not arm.torque and not arm.sent


class FakeCv2(types.ModuleType):
    """OpenCV with two cameras, 3 and 7, each of one hue, in BGR as OpenCV gives them. left: how many pictures each gives before it goes silent."""
    CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS, COLOR_BGR2RGB = 3, 4, 5, 4
    RGB = {3: (200, 90, 30), 7: (20, 60, 180)}

    def __init__(self, left=None):
        super().__init__("cv2")
        outer = self
        self.left = {3: 10 ** 9, 7: 10 ** 9, **(left or {})}

        class VideoCapture:
            def __init__(self, source):
                self.source = source

            def isOpened(self):
                return self.source in outer.RGB

            def set(self, *_):
                pass

            def read(self):
                time.sleep(0.02)
                outer.left[self.source] -= 1
                if outer.left[self.source] < 0:
                    return False, None
                im = np.empty((480, 640, 3), np.uint8)
                im[:] = outer.RGB[self.source][::-1]
                im[::2] //= 2                                            # not one colour, or the wrist would count as covered
                return True, im

            def release(self):
                pass
        self.VideoCapture = VideoCapture

    def cvtColor(self, im, code):
        assert code == self.COLOR_BGR2RGB
        return im[..., ::-1].copy()


@contextlib.contextmanager
def fake_cv2(**k):
    was, sys.modules["cv2"] = sys.modules.get("cv2"), FakeCv2(**k)
    try:
        yield
    finally:
        sys.modules.pop("cv2")
        if was is not None:
            sys.modules["cv2"] = was


def hue(im):
    x = im.reshape(-1, 3).mean(0)
    return x / x.max()


def test_client_cameras():
    """The real Camera class on a made-up OpenCV: --front-cam reaches `image` and --wrist-cam `wrist_image`, both in RGB; before a live run it says which is
    which and saves what they see, and asks; a camera that goes silent ends the run within two seconds, and the arm comes back and goes limp."""
    want = {k: np.array(v) / max(v) for k, v in FakeCv2.RGB.items()}
    asked = []

    def ask(text):
        said = sys.stdout.getvalue()
        assert "front camera: --front-cam 3" in said and "wrist camera: --wrist-cam 7" in said and "goes LIMP" in said and "cameras" in text and not arm.sent
        im = np.asarray(Image.open(TMP / "look.png"))
        assert np.allclose(hue(im[:, :256]), want[3], atol=0.02) and np.allclose(hue(im[:, 256:]), want[7], atol=0.02)
        asked.append(text)
    flags = ("--front-cam", "3", "--wrist-cam", "7")
    with StubServer(FAR) as s, fake_cv2():
        arm = Timed()
        rc, _, _ = client(s, "--seconds", "0.6", *flags, "--preview", str(TMP / "look.png"), arm=arm, ask=ask, camera=C.Camera)
        assert rc == 0 and len(asked) == 1 and s.got
        for z in s.got:
            assert np.allclose(hue(z["image"]), want[3], atol=0.02) and np.allclose(hue(z["wrist_image"]), want[7], atol=0.02), (hue(z["image"]), hue(z["wrist_image"]))
        raises(RuntimeError, lambda: C.Camera(5), "no camera at 5")
    for dead in (3, 7):
        with StubServer(FAR) as s, fake_cv2(left={dead: 60}):
            arm = Timed()
            rc, said, log = client(s, "--seconds", "20", *flags, "--yes", arm=arm, camera=C.Camera)
            assert rc == 1 and "no new picture" in log["stopped"] and {3: "front", 7: "wrist"}[dead] in log["stopped"] and len(log["steps"]) < 20, log["stopped"]
            assert np.stack(arm.sent)[:, 0].max() > 3 and arm.sent[-1][0] == 2 and log["returned"] and not arm.torque and "the motors are off" in said


def test_client_lost_arm_and_range():
    """The USB cable comes out in a run: it does not claim that the motors are off, the exit code is 1 and the log is there. A server that never answers: back and
    limp. A joint whose calibrated range is wrong: no torque and no motion, unless a flag says so; a dry run only warns."""
    class Lost(Timed):
        def read(self):
            if self.reads > 12:
                raise ConnectionError("port gone")
            return super().read()

        def send(self, target):
            if self.reads > 12:
                raise ConnectionError("port gone")
            super().send(target)

        def close(self):
            if self.torque:
                raise ConnectionError("Failed to disable torque")
    with StubServer(FAR) as s:
        rc, said, log = client(s, "--seconds", "10", "--yes", arm=Lost())
        assert rc == 1 and "COULD NOT SWITCH THE MOTORS OFF" in said and "power switch" in said and "the motors are off" not in said, said
        assert "port gone" in log["stopped"] and len(log["steps"]) > 8 and log["motors_off"] is False and not log["returned"]
    with StubServer(lambda s, n: time.sleep(3) or FAR(s, n) if n == 4 else FAR(s, n)) as s:
        arm = Timed()
        rc, said, log = client(s, "--seconds", "10", "--timeout", "1", "--yes", arm=arm)
        assert rc == 1 and "imeout" in log["stopped"] and log["returned"] and arm.sent[-1][0] == 2 and not arm.torque, log["stopped"]

    class Ranged(Timed):
        opened = 0

        def calibration(self):
            half = dict(CAL, elbow_flex=50)
            return {j: types.SimpleNamespace(range_min=round(2047.5 - h * 4095 / 360), range_max=round(2047.5 + h * 4095 / 360)) for j, h in half.items()}

        def open(self, torque):
            self.opened += 1
            super().open(torque)
    with StubServer() as s:
        arm = Ranged()
        raises(RuntimeError, lambda: client(s, "--seconds", "0.4", "--yes", arm=arm), "--allow-odd-range")
        assert not arm.opened and not arm.sent
        rc, said, _ = client(s, "--seconds", "0.4", "--yes", "--allow-odd-range", arm=Ranged())
        assert rc == 0 and "calibrate again and move this joint" in said
        rc, said, _ = client(s, "--seconds", "0.4", "--dry-run", arm=Ranged())
        assert rc == 0 and "calibrate again and move this joint" in said


def test_client_slow_and_broken():
    """A server slower than a step: the arm goes on with the chunk it has, on the right step of it. Slower than a chunk: it holds and says so. An error,
    numbers that are not finite, a server that is no SO-100's: no motion, a reason, and the torque off."""
    t0 = time.monotonic()
    ramp = lambda s, n: np.tile(s, (8, 1)) + np.outer(np.arange(1, 9), [2, 0, 0, 0, 0, 0, 0])
    with StubServer(ramp, delay=0.5) as s:
        arm = C.MockArm()
        _, _, log = client(s, "--seconds", "3", "--yes", "--blend-k", "0", "--exec-steps", "1", arm=arm)
        first = next(x for x in log["steps"] if x["target"])
        assert first["step"] in (2, 3) and np.isclose(first["target"][0], 2 + 2 * (first["step"] + 1), atol=1e-3), first
        assert all(x["target"] for x in log["steps"][3:]) and log["late_chunks"] == 0 and len(log["steps"]) == 15
    with StubServer(ramp, delay=1.8) as s:
        arm = C.MockArm()
        _, said, log = client(s, "--seconds", "2.6", "--yes", arm=arm)
        assert "slow network" in said and log["late_chunks"] >= 1 and np.allclose(np.stack(arm.sent), C.MockArm().at)
    for fn, nonfinite, why, code in ((lambda s, n: "ValueError: no", 0, "refused the request", 1), (lambda s, n: np.full((8, 7), np.nan), 0, "not finite", 1), (ramp, 3, "not used", 0)):
        with StubServer(fn) as s:
            s.nonfinite, arm = nonfinite, C.MockArm()
            arm.closed = 0
            rc, said, log = client(s, "--seconds", "1", "--yes", arm=arm)
            assert rc == code and why in said and not arm.torque and (not arm.sent or np.allclose(np.stack(arm.sent), C.MockArm().at)), (rc, said)
    for v2, why in ((dict(embodiment="widowx", dim_mask=[True] * 7), "not an SO-100"), (dict(key="new arm, old"), "June 2025"), (dict(key="so100_v1/a/b"), "--units")):
        with StubServer(**v2) as s:
            raises(SystemExit, lambda: client(s, "--dry-run"), why)
    with StubServer(key="new arm, percent") as s:
        raises(SystemExit, lambda: client(s, "--dry-run", "--units", "degrees"), "--so100-arm percent")
        arm = C.MockArm("percent")
        client(s, "--seconds", "0.6", "--yes", arm=arm)
        assert np.allclose(s.got[0]["state"][:3], np.array([2, -100, 96]) / C.per_unit("percent")[:3], atol=1e-4)
    with StubServer() as s:                                            # joints no calibrated arm can have: refused before the torque does harm
        arm = C.MockArm(start=[0, 190, 180, 60, 0, 2])
        raises(RuntimeError, lambda: client(s, "--seconds", "1", "--yes", arm=arm), "--check-calib")
        assert not arm.sent and not arm.torque
    raises(SystemExit, lambda: C.PolicyServer(f"http://127.0.0.1:{free_port()}", wait=0.1), "no policy server")
    assert time.monotonic() - t0 < 60


def test_client_ctrl_c():
    """Ctrl+C in a live run (a real signal to a real process): back to the start pose, limp, exit 0. A second one on the way back: limp at once."""
    push = lambda s, n: np.tile(s, (8, 1)) + np.outer(np.arange(1, 9), [6, 0, 0, 0, 0, 0, 0])
    for twice in (False, True):
        with StubServer(push) as s:
            log = TMP / "c.json"
            log.unlink(missing_ok=True)
            p = subprocess.Popen([sys.executable, "-u", str(HERE / "so100_client.py"), "--mock-robot", "--server", s.url, "--seconds", "60", "--log", str(log), "--return-speed", "10"],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            end = time.monotonic() + 30
            while len(s.got) < 8 and time.monotonic() < end:
                time.sleep(0.05)
            p.send_signal(signal.SIGINT)
            if twice:
                time.sleep(0.5)
                p.send_signal(signal.SIGINT)
            out = p.communicate(timeout=60)[0]
            assert p.returncode == 0 and "back to the start pose" in out and ("switching the motors off at once" in out) == twice and "the motors are off" in out and "Traceback" not in out, out
            doc = json.loads(log.read_text())
            assert doc["stopped"] == "Ctrl+C" and doc["returned"] != twice and doc["motors_off"]


def test_client_hang_up():
    """The terminal is closed: SIGHUP, twice as shells do, and nobody reads the output any more. The arm still comes back and goes limp. SIGTERM, Ctrl+Z and Ctrl+\\ the same."""
    push = lambda s, n: np.tile(s, (8, 1)) + np.outer(np.arange(1, 9), [6, 0, 0, 0, 0, 0, 0])
    for name in ("SIGHUP", "SIGTERM", "SIGTSTP", "SIGQUIT"):
        with StubServer(push) as s:
            log = TMP / "hup.json"
            log.unlink(missing_ok=True)
            p = subprocess.Popen([sys.executable, "-u", str(HERE / "so100_client.py"), "--mock-robot", "--server", s.url, "--seconds", "60", "--log", str(log)], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
            end = time.monotonic() + 30
            while len(s.got) < 8 and time.monotonic() < end:
                time.sleep(0.05)
            p.stdout.close()
            p.send_signal(getattr(signal, name))
            if name == "SIGHUP":
                time.sleep(0.3)
                p.send_signal(signal.SIGHUP)
            try:
                p.wait(timeout=30)
            finally:
                p.kill()                                                 # one that was put to sleep never ends
            doc = json.loads(log.read_text())
            assert doc["stopped"] == "Ctrl+C" and doc["returned"] and doc["motors_off"], (name, doc["stopped"], doc["returned"])


# ---------- replay_check.py ----------
def jpeg(seed: int, size=256) -> bytes:
    """A smooth picture that differs from seed to seed, with some noise."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).resize((size, size), Image.Resampling.BICUBIC)
    b = io.BytesIO()
    small.save(b, "JPEG", quality=90)
    return b.getvalue()


_STORES = {}


def stores() -> Path:
    """The stores' root (<data root>/datasets/v2) of a made-up data root: so100_v1 with one set of the old calibration in degrees and one of the present one in
    percent, armnetbench (SO-101, the present calibration in degrees), five episodes of 120 rows a set, the last one held out, wrist pictures on both; Bridge
    beside them; and the calibration file, where the loader looks."""
    if not _STORES:
        import smoke_data
        import so100_calib as K
        import test_v2_fixes as TF
        import v2_frames as F
        root = smoke_data.make_root(TMP / "data")
        out = root / "datasets" / "v2"
        percent = lambda S, A: tuple(np.c_[x[:, :5] / F.SO100_DEGREES, x[:, 5:]] for x in (S, A))
        seed = iter(range(10_000_000))

        def arms(kind, how=lambda *x: x, **kw):
            eps = []
            for j in range(5):
                S, A = how(*TF.arm_rows(kind, j, alike=0.95))
                eps.append(TF.episode(120, S, A, frames=[jpeg(next(seed)) for _ in range(120)], split="val" if j == 4 else "train", text=("Pick up the red cube.", "Put the cup on the plate.")[j % 2], **kw))
            return eps
        sets = dict(so100_v1=arms("old", set_name="a/old") + arms("new", percent, set_name="c/new"), armnetbench=arms("new", robot="so101"))
        for name, eps in sets.items():
            TF.make_store(out, name, eps)
            TF.make_wrist(out / name, {(e, r): None if r % 40 == 39 else jpeg(next(seed)) for e in range(len(eps)) for r in range(120)})
        calib = root / "derived" / "v2-quality" / "so100_calib.json"
        calib.parent.mkdir(parents=True, exist_ok=True)
        calib.write_text(json.dumps(K.document(*K.decide(K.measure(K.set_rows(out / "so100_v1"))))))
        assert K.load_verdicts(calib) == {"so100_v1/a/old": "keep", "so100_v1/c/new": "flip"}
        _STORES["root"] = out
    return _STORES["root"]


def replay(url, *argv, out="replay.json") -> tuple[dict, str]:
    rc, said = quiet(R.main, ["--server", url, "--out", str(TMP / out), *map(str, argv)])
    assert rc == 0
    return json.loads((TMP / out).read_text()), said


def test_replay_store():
    """A packed store through the replay: each request is the loader's own sample of that row (pictures, past frames, wrist view, joints), a
    policy that knows the answer scores 0 with correlation 1, one that stands still scores the baseline, one that goes the wrong way a negative
    corr_move; sets that count another way are turned into the server's units or left out."""
    import test_v2_fixes as TF
    import v2_frames as F
    root = stores()
    with TF.clean_env(OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="off", OPI_V2_LABELS="off"), contextlib.redirect_stdout(io.StringIO()):
        f = F.V2Frames("armnetbench", "val", root=root, normalise=False)
    n = len(f)
    act = f.action.copy()
    truth = lambda s, i: act[np.minimum(np.arange(i, i + 8), n - 1)]
    with StubServer(truth) as s:
        doc, said = replay(s.url, "--data", root / "armnetbench", "--blend-k", "0.01", "0", "-0.5")
        assert len(s.got) == n == doc["steps"] == 120 and "better than standing still" in said
        for i, z in enumerate(s.got):
            x = f[i]
            assert np.array_equal(z["image"], x["image"]) and np.array_equal(z["past_valid"], x["past_valid"]), i
            ok = x["past_valid"]                                       # where there is none the loader has some picture, the server gets zeros; neither is read
            assert np.array_equal(z["past_images"][ok], x["past_images"][ok]) and not z["past_images"][~ok].any(), i
            assert np.allclose(z["state"], f.state[i]) and str(z["instruction"]) == "Pick up the red cube." and int(z["step"]) == i
            assert ("wrist_image" in z) == bool(f.has_wrist(i)) == (i % 40 != 39) and (i % 40 == 39 or np.array_equal(z["wrist_image"], f.wrist_images(i)["wrist_image"]))
    assert doc["format"] == R.FORMAT and doc["wrist_share"] == 0.975 and set(doc["blended"]) == {"0.01", "0", "-0.5"}
    assert doc["blended"]["0"]["new_chunk_every"] == 4 and doc["blended"]["0.01"]["new_chunk_every"] == 1
    for b in doc["blended"].values():
        assert b["arm_mae"] < 1e-3 and all(c > 0.9999 for j, c in b["corr"].items()) and b["corr_move"]["shoulder_lift"] > 0.9999
        assert b["gripper"]["accuracy"] == b["gripper"]["f1_shut"] == 1 and all(b["beats_standing_still"].values()) and set(b["mae"]) == set(B.JOINTS)
    assert doc["disagree"]["elbow_flex"] < 1e-3 and doc["chunk"]["arm_mae"] < 1e-3 < 1 < doc["chunk"]["arm_hold_mae"]
    with StubServer() as s:                                            # stands still
        doc, _ = replay(s.url, "--data", root / "armnetbench", "--max-steps", 60, "--no-wrist")
        assert doc["chunk"]["mae"] == doc["chunk"]["hold_mae"] and doc["wrist_share"] == 0 and doc["steps"] == 60
        b = doc["blended"]["0"]
        assert b["mae"] == b["hold_mae"] and b["corr_move"]["elbow_flex"] is None and not any(b["beats_standing_still"].values())
    with StubServer(lambda s, i: s - (truth(s, i) - s)) as s:           # every joint the wrong way
        doc, _ = replay(s.url, "--data", root / "armnetbench")
        assert doc["blended"]["0.01"]["corr_move"]["shoulder_lift"] < -0.9 and doc["blended"]["0"]["corr"]["shoulder_lift"] > 0.5
    # so100_v1: the old set is left out by a server for the present calibration, the percent one goes in degrees; and the other way round
    ep = [r for r in R.store_episodes(root / "so100_v1") if r["stats_key"].endswith("c/new")][0]
    raw = R.store_episode(root / "so100_v1", ep)
    with StubServer() as s:
        now = ("--max-steps", 5, "--blend-k", "0", "--exec-steps", "1")          # so a policy that stands still sends the state
        doc, said = replay(s.url, "--data", root / "so100_v1", *now)
        assert doc["sets"] == ["so100_v1/c/new"] and "so100_v1/a/old" in doc["left_out"] and "--so100-arm old" not in doc["left_out"]["so100_v1/a/old"] and "use old" in said
        assert np.allclose(s.got[3]["state"][:5], raw.state[3, :5] * F.SO100_DEGREES, atol=1e-4) and np.isclose(s.got[3]["state"][6], raw.state[3, 5])
        moved = np.abs(raw.action[:5, 1] - raw.state[:5, 1]).mean() * F.SO100_DEGREES[1]
        assert np.isclose(doc["blended"]["0"]["mae"]["shoulder_lift"], moved, atol=1e-3)
    with StubServer(key="new arm, percent") as s:
        doc2, _ = replay(s.url, "--data", root / "so100_v1", *now)
        assert np.allclose(s.got[3]["state"][:5], raw.state[3, :5], atol=1e-4) and np.isclose(doc2["blended"]["0"]["mae"]["shoulder_lift"], moved, atol=1e-3)      # degrees either way
    for key in ("new arm, old", "so100_v1/a/old"):
        with StubServer(key=key) as s:
            assert replay(s.url, "--data", root / "so100_v1", "--max-steps", 5)[0]["sets"] == ["so100_v1/a/old"]
    # the verdict file is read from <data root>/derived, where the loader has it, and nothing is measured then
    from load_options import LoadOptions
    with TF.clean_env():
        calib = Path(LoadOptions.from_env().resolved(root).calib)
    assert calib.is_file() and calib == root.parents[1] / "derived" / "v2-quality" / "so100_calib.json"
    want = {"so100_v1/a/old": "old", "so100_v1/c/new": "percent"}
    got, said = quiet(R.store_units, root / "so100_v1", list(want), None)
    assert got == want and "measuring" not in said
    # without the verdict file it measures the sets itself; with a set nobody has it says so
    other = TMP / "elsewhere" / "datasets" / "v2"
    shutil.copytree(root / "so100_v1", other / "so100_v1")
    got, said = quiet(R.store_units, other / "so100_v1", list(want), None)
    assert got == want and "measuring" in said
    with StubServer() as s:
        raises(SystemExit, lambda: replay(s.url, "--data", root / "so100_v1", "--sets", "nobody/x"), "no episode")
        raises(SystemExit, lambda: replay(s.url, "--data", TMP), "neither")
        raises(SystemExit, lambda: replay(s.url, "--data", root / "so100_v1", "--sets", "a/old"), "no episode is left")


def test_replay_lerobot():
    """A person's own LeRobot recordings, with pictures in the Parquet file and as videos: 30 Hz becomes the policy's 5 Hz with the last command of each step."""
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    n, fps = 90, 30
    t = np.linspace(0, 2 * np.pi, n)
    S = np.c_[20 * np.sin(t), -60 + 30 * np.cos(t), 50 * np.cos(t), 10 * t, 0 * t, 50 + 50 * np.sin(t)].astype(np.float32)
    A = np.roll(S, -3, 0)
    pics = {c: [np.asarray(Image.open(io.BytesIO(jpeg(1000 * k + i // 6, 64)))) for i in range(n)] for k, c in enumerate(("observation.images.top", "observation.images.wrist"))}
    for kind in ("image", "video"):
        d = TMP / f"mine-{kind}"
        (d / "meta").mkdir(parents=True)
        (d / "data" / "chunk-000").mkdir(parents=True)
        cols = {"observation.state": pa.FixedSizeListArray.from_arrays(pa.array(S.ravel()), 6), "action": pa.FixedSizeListArray.from_arrays(pa.array(A.ravel()), 6),
                "frame_index": pa.array(range(n)), "episode_index": pa.array([0] * n)}
        for c, ims in pics.items():
            if kind == "image":
                def png(im):
                    b = io.BytesIO()
                    Image.fromarray(im).save(b, "PNG")
                    return dict(bytes=b.getvalue(), path=None)
                cols[c] = pa.array([png(im) for im in ims], pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
            else:
                f = d / "videos" / "chunk-000" / c / "episode_000000.mp4"
                f.parent.mkdir(parents=True)
                with av.open(str(f), "w") as v:
                    st = v.add_stream("libx264", rate=fps)
                    x = st.codec_context
                    x.width = x.height = 64
                    x.pix_fmt, x.options = "yuv444p", {"g": "2", "crf": "1"}
                    for im in ims:
                        v.mux(st.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))
                    v.mux(st.encode())
        pq.write_table(pa.table(cols), d / "data" / "chunk-000" / "episode_000000.parquet")
        feats = {"observation.state": dict(dtype="float32", shape=[6]), "action": dict(dtype="float32", shape=[6]), **{c: dict(dtype=kind, shape=[64, 64, 3]) for c in pics}}
        (d / "meta" / "info.json").write_text(json.dumps(dict(codebase_version="v2.1", fps=fps, features=feats, chunks_size=1000, data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                                                              video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")))
        (d / "meta" / "episodes.jsonl").write_text(json.dumps(dict(episode_index=0, tasks=["put the cup away"], length=n)) + "\n")
        last = A[5::6]
        with StubServer(lambda s, i: np.stack([C.to_slots(last[min(i + j, 14)]) for j in range(8)])) as s:
            doc, said = replay(s.url, "--data", d)
            assert doc["steps"] == 15 == len(s.got) and doc["blended"]["0.01"]["arm_mae"] < 1e-3 and "wrist camera observation.images.wrist" in said
            for i, z in enumerate(s.got):
                assert np.allclose(z["state"], C.to_slots(S[6 * i])) and str(z["instruction"]) == "put the cup away"
                assert np.abs(z["image"].astype(int) - C.prepare(pics["observation.images.top"][6 * i])).mean() < 4, (kind, i)
                assert np.abs(z["wrist_image"].astype(int) - C.prepare(pics["observation.images.wrist"][6 * i])).mean() < 4, (kind, i)
            raises(SystemExit, lambda: replay(s.url, "--data", d, "--front-key", "nothing"), "--front-key")


# ---------- the real thing ----------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def checkpoint() -> Path:
    """A tiny run-v2 checkpoint trained by train.py --smoke for a few steps on Bridge, so100_v1 and armnetbench, with the wrist camera, the EMA weights and, as the
    launch recipe has it, actions that read the clean latent of the current picture by each source's own statistics."""
    if "ckpt" not in _STORES:
        import source_latent_stats as SLS
        import test_v2_fixes as TF
        import video_encoder as VE
        root = stores().parents[1]
        with TF.clean_env(OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="off", OPI_V2_LABELS="off"), contextlib.redirect_stdout(io.StringIO()):
            for name in ("so100_v1", "armnetbench"):
                SLS.write_source(name, stores(), VE.VideoEncoder("tiny", "cpu"), n=64)
        ship = TMP / "ship" / "so100_v1" / "meta"                       # what a friend's computer gets of a store: this one file
        ship.mkdir(parents=True)
        shutil.copy(stores() / "so100_v1" / "meta" / VE.STATS_FILE, ship)
        env = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONPATH": str(V2_DATA), "OPI_V2_ALLOW_NO_FAST": "1", "OPI_V2_LABELS": "off", "OPI_V2_RESEARCH_UNFILTERED": "1",
               "OPI_V2_FILTER": "off", "OPI_V2_TRIM": "off", "OPI_V2_IDLE": "off", "OPI_V2_SO100_SETS": "off", "OPI_V2_REASON_PASSES": "0", "OPI_V2_MIX": "bridge=0.4,so100_v1=0.35,armnetbench=0.25"}
        cmd = [sys.executable, str(VLA / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--quality-start", "2", "--v2-data", "v2_frames:source", "--run-id", "so100kit",
               "--allow-mix-drift", "--wrist", "1", "--steps", "4", "--val-every", "0", "--data-root", str(root), "--out", str(TMP / "run"), "--page-out", str(TMP / "page"), "--eval-ema", "0.5"]
        p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
        _STORES["ckpt"] = TMP / "run" / "final.pt"
    return _STORES["ckpt"]


@contextlib.contextmanager
def sim_server(*argv, refused=0):
    """The real sim_server.py as a program on a free port; stopped with Ctrl+C, which must end it cleanly. refused: how many requests it was sent on purpose
    that it cannot answer (it prints a traceback for each and goes on)."""
    port = free_port()
    p = subprocess.Popen([sys.executable, "-u", str(VLA / "sim_server.py"), "--ckpt", str(checkpoint()), "--device", "cpu", "--flow-steps", "4", "--port", str(port), "--data-root", str(stores().parents[1]), *argv],
                         cwd=REPO, env={**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    said = []
    try:
        for line in p.stdout:
            said.append(line)
            if "serving on" in line:
                break
        assert p.poll() is None and "serving on" in said[-1], "".join(said)
        yield f"http://127.0.0.1:{port}", "".join(said)
        p.send_signal(signal.SIGINT)
        rest = p.communicate(timeout=30)[0]
        assert p.returncode == 0 and rest.count("Traceback") == refused, rest
    finally:
        if p.poll() is None:
            p.kill()


def program(script, *argv):
    p = subprocess.run([sys.executable, str(HERE / script), *map(str, argv)], cwd=TMP, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def test_real_server():
    """README.md's commands against the real server: --robot so101 --so100-arm degrees --ema. /info is what the client expects; a chunk over HTTP is the one
    the policy gives in this process, bit for bit, and equals the state plus the run's five degrees times the model's output with the lift turned over; the
    wrist picture and the past frames change it; so100_client.py --mock-robot and replay_check.py run as programs, one after the other, and leave the server free."""
    import argparse as ap
    import load_options as LO
    import sim_server as SS
    ck = checkpoint()
    with sim_server("--robot", "so101", "--so100-arm", "degrees", "--robot-store", str(TMP / "ship" / "so100_v1"), "--ema", refused=1) as (url, said):
        assert "robot so101 (new arm, degrees, horizon 8, turned slots [1]" in said and "clean latent read" in said and "wrist camera accepted" in said and "EMA" in said, said
        s = C.PolicyServer(url, wait=5)
        assert C.check_server(s.info) == dict(units="degrees", wrist=True, horizon=8, seconds=(5, 4, 3, 2, 1), fps=5.0) and s.info["v2"]["relative"]
        pol, _ = quiet(SS.Policy, ap.Namespace(random=None, ckpt=str(ck), ema=True, tiny=False, device="cpu", precision="fp32", flow_steps=4, stats=None, data_root=None, center_crop=1.0,
                                               **dict({k: None for k in SS.V2_FLAGS}, robot="so101", so100_arm="degrees", robot_store=str(TMP / "ship" / "so100_v1"))))
        rng = np.random.default_rng(3)
        im, side, past = (rng.integers(0, 256, x, dtype=np.uint8) for x in ((256, 256, 3), (256, 256, 3), (5, 256, 256, 3)))
        state, valid = np.array([10.0, -70, 60, 20, -15, 40]), np.array([False, False, True, True, True])
        deg, sign = np.array([float(x) for x in LO.SO100_SCALE.split(",")]), np.array([1, -1, 1, 1, 1])
        chunks = {}
        for name, w, v in (("all", side, valid), ("no wrist", None, valid), ("no past", side, valid & False)):
            s.rng = np.random.default_rng(9)
            got = s.act(im, w, past, v, state, "Pick up the red cube.", 0)
            here = pol.act_v2(im, C.to_slots(state), "Pick up the red cube.", np.random.default_rng(9).standard_normal((8, 7)).astype(np.float32), past, v, "", 0, w)
            assert got["chunk"].shape == (8, 6) and np.allclose(got["chunk"], here["chunk_raw"][:, C.USED], atol=1e-5) and got["wrist"] == (w is not None), name
            assert np.allclose(got["chunk"][:, :5], state[:5] + deg * sign * np.clip(got["chunk_norm"][:, :5], -2, 2), atol=1e-3)
            assert (np.abs(got["chunk"][:, 5] - 50) <= 60).all() and got["nonfinite"] == 0                # the gripper is absolute, in its 0 ... 100
            chunks[name] = got["chunk"]
        assert np.abs(chunks["all"] - chunks["no wrist"]).max() > 1e-4 < np.abs(chunks["all"] - chunks["no past"]).max()
        raises(RuntimeError, lambda: s.act(im, side, past[:4], valid[:4], state, "x", 0), "past_images")
        s.act(im, side, past, valid, state, "x", 0)                      # after an error a new connection works
        s.close()

        out = program("so100_client.py", "--mock-robot", "--server", url, "--seconds", "6", "--task", "pick up the red cube", "--log", TMP / "live.json")
        log = json.loads((TMP / "live.json").read_text())
        assert "back to the start pose" in out and log["stopped"] == "time" and len(log["steps"]) == 30 and log["server"]["v2"]["embodiment"] == "so101"
        last = log["calls"][-1]
        assert last["step"] >= 25 and last["past_valid"] == [True] * 5 and last["wrist"] and np.array(last["chunk"]).shape == (8, 6) and sum(c.get("used", False) for c in log["calls"]) > 10
        for i, x in enumerate(log["steps"][1:], 1):                        # each step's command within 5 degrees of the one before
            a, b = log["steps"][i - 1]["command"], x["command"]
            assert b is None or a is None or (np.abs(np.subtract(b, a)) <= [5 + 1e-6] * 5 + [15 + 1e-6]).all()
        assert "DRY RUN" in program("so100_client.py", "--mock-robot", "--server", url, "--seconds", "1", "--dry-run", "--no-wrist")

        out = program("replay_check.py", "--server", url, "--data", stores() / "armnetbench", "--max-steps", 40, "--out", TMP / "real.json")
        doc = json.loads((TMP / "real.json").read_text())
        assert set(doc) == {"format", "server", "data", "split", "episodes", "steps", "sets", "left_out", "joints", "units", "rate", "wrist_share", "answer_seconds", "chunk", "disagree", "blended",
                            "per_episode"}, sorted(doc)
        assert doc["steps"] == 40 and doc["wrist_share"] == 0.975 and doc["server"]["v2"]["stats_key"] == "new arm, degrees" and doc["rate"] == 5
        for b in doc["blended"].values():
            assert set(b) == {"new_chunk_every", "mae", "hold_mae", "arm_mae", "arm_hold_mae", "beats_standing_still", "corr", "corr_move", "gripper", "jerk", "true_jerk", "clamped", "true_clamped"}
            assert all(0 < b["mae"][j] < 120 for j in B.JOINTS) and all(set(b[k]) == set(B.JOINTS) for k in ("mae", "corr", "jerk"))
        assert "whole chunks" in out and set(doc["chunk"]["corr_move"]) == set(B.JOINTS) and -1 <= doc["chunk"]["arm_corr_move"] <= 1
        assert R.main.__name__ and json.loads(program_info(url))["calls"] > 40        # the server is free again and counted the calls
    return dict(arm_mae=doc["chunk"]["arm_mae"], hold=doc["chunk"]["arm_hold_mae"])


def program_info(url) -> str:
    import urllib.request
    with urllib.request.urlopen(url + "/info", timeout=10) as r:
        return r.read().decode()


def test_real_server_recorded_sets():
    """The other two ways to serve: one recorded set by its own statistics (--robot-store, --stats-key), and an arm in percent. The replay sends each in its units."""
    root = stores()
    with sim_server("--robot", "so100", "--robot-store", str(root / "so100_v1"), "--stats-key", "so100_v1/c/new") as (url, said):
        doc, _ = replay(url, "--data", root / "so100_v1", "--max-steps", 10)
        assert doc["sets"] == ["so100_v1/c/new"] and doc["server"]["v2"]["turned_slots"] == [1] and "a/old" in " ".join(doc["left_out"])
        raises(SystemExit, lambda: client_only(url), "--units")
    with sim_server("--robot", "so101", "--so100-arm", "percent", "--so100-gripper", "0,95", "--clean-latent", "skip") as (url, said):
        assert "clean latent skipped" in said and "own 0 to 95" in said and json.loads(program_info(url))["v2"]["gripper_range"] == [0, 95]
        log = TMP / "pct.json"
        program("so100_client.py", "--mock-robot", "--server", url, "--seconds", "1.6", "--log", log)
        x = json.loads(log.read_text())
        assert x["units"] == "percent" and np.isclose(x["start"][1], -100 / 1.031)


def client_only(url):
    quiet(C.main, ["--mock-robot", "--dry-run", "--server", url, "--seconds", "1"])


TESTS = [test_blend_math, test_blend_gripper_and_default, test_blend_receding_horizon, test_blend_move_correlation, test_guard_step_and_limits, test_ramp, test_pace, test_joint_map, test_same_numbers_as_training, test_history, test_limits, test_check_rest,
         test_check_calib, test_lerobot_arm, test_client_requests, test_client_dry_run_and_live, test_client_slow_start, test_speed_caps, test_true_degrees, test_go_back, test_go_back_held_object, test_lost_reads_and_early_stop, test_client_cameras,
         test_client_lost_arm_and_range, test_client_slow_and_broken, test_client_ctrl_c, test_client_hang_up, test_replay_store, test_replay_lerobot,
         test_real_server, test_real_server_recorded_sets]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-k", default=None, help="only tests whose name contains this")
    a = ap.parse_args()
    tests = [t for t in TESTS if a.k is None or a.k in t.__name__]
    if not tests:
        sys.exit(f"no test's name contains {a.k!r}")
    failed = 0
    try:
        for t in tests:
            t0 = time.time()
            try:
                more = t() or ""
                print(f"PASS  {t.__name__}  {time.time() - t0:.1f} s  {more}", flush=True)
            except (Exception, SystemExit):
                import traceback
                failed += 1
                print(f"FAIL  {t.__name__}\n{traceback.format_exc()[-6000:]}", flush=True)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
