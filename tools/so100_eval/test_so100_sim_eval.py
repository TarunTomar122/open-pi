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
#   "mujoco==4.2.0",
#   "av==19.1.0",
#   "pytest",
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
"""Tests of the SO-101 simulator and its evaluator, on the CPU: against the training code (convert.py, v2_frames.Normaliser,
so100_calib.py, lerobot_io.py), against sim_server.py with a tiny random model over real HTTP, on the stub and on MuJoCo.

  uv run tools/so100_eval/test_so100_sim_eval.py            # needs the Qwen3 tokenizer in the Hugging Face cache, as test_v2.py

The MuJoCo tests are skipped when the arm's files are not there: so100_env.py --fetch gets them.
"""
import http.client
import io
import json
import os
import subprocess
import sys
import threading
import types
from http.server import HTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
STAGES = HERE.parents[1] / "stages"
sys.path[:0] = [str(HERE), str(STAGES / "02-base-vla"), str(STAGES / "06-v2-data")]
import so100_env as E  # noqa: E402
import so100_sim_eval as M  # noqa: E402
import test_v2 as T2  # noqa: E402
import convert  # noqa: E402
import lerobot_io  # noqa: E402
import so100_calib as K  # noqa: E402
import sim_server as SS  # noqa: E402
import v2 as W  # noqa: E402
import v2_frames as VF  # noqa: E402

parametrize = pytest.mark.parametrize
SCALE = [58.0, 98.2, 94.1, 67.9, 61.5]
real = pytest.param("mujoco", marks=pytest.mark.skipif(not E.assets_ready(), reason="no arm files: so100_env.py --fetch"))
backends = parametrize("backend", ["stub", real])
# The typical arm of each calibration, in degrees, as v2_frames.so100_arm writes it into a checkpoint (made-up round numbers).
ARM = dict(new=dict(state=[[-60, -100, -40, 0, -60], [60, 45, 98, 100, 60]], gripper_state=[1, 60], gripper_action=[0, 60], sets=9),
           old=dict(state=[[-60, 45, 50, 0, -60], [60, 190, 188, 100, 60]], gripper_state=[1, 60], gripper_action=[0, 60], sets=9))


def options(**kw):
    a = dict(exec_steps=4, blend=0.0, no_wrist=False, seconds=30.0)
    return types.SimpleNamespace(**{**a, **kw})


# ---------- joints and units ----------
def test_joint_order_and_slots():
    """Six joints go to the server's seven numbers exactly as the converter packed the training rows, and back."""
    x = np.random.default_rng(0).uniform(-90, 90, (12, 6)).astype(np.float32)
    state, action = convert.so100(x, x, 1)
    assert np.array_equal(E.wire(x), state) and np.array_equal(E.wire(x), action) and np.array_equal(E.unwire(E.wire(x)), x)
    assert M.MASK == convert.DIM_MASK["so100"] and not E.wire(x)[:, 5].any()
    assert E.JOINTS[:5] == ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll") and E.JOINTS[5] == "gripper"
    assert list(E.SIGNS) == list(E.JOINTS) and E.UNITS == SS.SO100_ARMS
    assert (K.LIFT, K.ELBOW, K.WRIST) == tuple(E.JOINTS.index(j) for j in ("shoulder_lift", "elbow_flex", "wrist_flex"))


def test_units():
    assert np.allclose(E.SO100_DEGREES, VF.SO100_DEGREES, atol=0)
    deg = np.array([10.0, -98, 95, 70, -20, 40])
    for u in E.UNITS:
        a = E.ArmUnits(u)
        assert np.allclose(a.to_degrees(a.from_degrees(deg)), deg)
        assert a.from_degrees(deg)[5] == 40                                  # the gripper counts 0 ... 100 everywhere
    old = E.ArmUnits("old").from_degrees(deg)
    assert old.tolist() == [10, 188, 185, 70, -20, 40]                       # LeRobot: new lift = -(old - 90), new elbow = old - 90
    assert np.allclose(E.ArmUnits("percent").from_degrees(deg)[:5], deg[:5] / VF.SO100_DEGREES)
    assert E.ArmUnits("degrees").from_degrees(deg).tolist() == deg.tolist()  # degrees are the simulator's own: no joint flipped or moved
    sign = np.array([E.SIGNS[j][0] for j in E.JOINTS])
    assert sign.tolist() == [1] * 6                                          # the signs measured on the model (test_joint_signs_on_the_model)
    for u in ("degrees", "percent"):
        assert np.array_equal(np.sign(E.ArmUnits(u).gain), sign) and not E.ArmUnits(u).zero.any(), u
    # percent and degrees say the same through the simulator's radians: shut is the jaw's lower stop, open its upper one
    lo, hi = (E.MujocoEnv._sim(np.r_[np.zeros(5), g])[5] for g in (0, 100))
    assert np.isclose(lo, -0.174533, atol=1e-6) and np.isclose(hi, 1.7453292, atol=1e-6)
    assert E.clip_joints([500, -500, 0, 0, 0, 120]).tolist() == [E.LIMITS[0, 1], E.LIMITS[1, 0], 0, 0, 0, 100]
    with pytest.raises(ValueError):
        E.ArmUnits("radians")


def rows_of(backend, units, n=4):
    """so100_calib.set_rows' record of simulated episodes done by the scripted hand."""
    S, A, first = [], [], []
    for task in list(E.TASKS)[:3]:
        env = E.make_env(backend, task, units=units)
        env._picture = lambda view: None
        for lid in range(n):
            s = [env.reset(lid)["state"]]
            targets = env.units.from_degrees(E.expert(task, env.layout))
            s += [env.step(t)["state"] for t in targets]
            S.append(np.stack(s[:-1])), A.append(targets), first.append(s[0])
        env.close()
    L = K.LAG
    return dict(robot="so101", episodes=len(S), frames=sum(map(len, S)), state=np.concatenate(S), first=np.stack(first),
                step=np.concatenate([(x[L:] - x[:-L])[:, [K.LIFT, K.ELBOW, K.WRIST]] for x in S]),
                target=np.concatenate([a[:-1, :5] for a in A]), after=np.concatenate([x[1:, :5] for x in S]))


@backends
def test_calibration_check_agrees(backend):
    """so100_calib.py itself, run on episodes of the simulated arm: an arm of the present calibration is one whose shoulder_lift the
    loader turns over, one of the old calibration is kept as it is, and the targets lead to the states."""
    for units in E.UNITS:
        m = K.measure({"x/y/z": rows_of(backend, units)})
        got = K.decide(m)[1]["x/y/z"]
        assert (got["verdict"], got.get("slots")) == (("keep", None) if units == "old" else ("flip", [1])), (units, got)
        v = K.votes(got)
        assert v["pitch"] == (1 if units == "old" else -1) and v["range"] == v["pitch"] and not K.fault(got), (units, v)


@pytest.mark.skipif(not E.assets_ready(), reason="no arm files: so100_env.py --fetch")
def test_joint_signs_on_the_model():
    """What +20 of each joint does on the maker's model, and that fk() is that model's own geometry."""
    s = E.signs()
    assert s["shoulder_pan"]["turn_anticlockwise"] == -20 and s["shoulder_pan"]["tip_cm"][1] < -5                 # to the right, seen from behind
    for j in ("shoulder_lift", "elbow_flex", "wrist_flex"):
        assert s[j]["tilt_down"] == 20, s[j]                                                                     # so100_calib's "++": the three add up
    assert s["shoulder_lift"]["tip_cm"][2] < -4 and s["elbow_flex"]["tip_cm"][2] < -4
    assert s["wrist_roll"]["turn_anticlockwise"] == 20 and abs(s["wrist_roll"]["tilt_down"]) < 0.1
    assert s["gripper"]["gap_mm"] > 25
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(E.fetch()))
    d = mujoco.MjData(m)
    assert [m.joint(j).id for j in E.JOINTS] == [m.actuator(j).trnid[0] for j in E.JOINTS] == list(range(6))
    assert np.allclose(np.degrees(m.jnt_range[:5]), E.LIMITS, atol=0.01) and np.allclose(np.degrees(m.jnt_range[5]), [E.GRIP_SHUT, E.GRIP_OPEN], atol=0.01)
    g = np.random.default_rng(1)
    for _ in range(50):
        q = np.r_[g.uniform(*E.LIMITS.T), g.uniform(0, 100)]
        d.qpos[:] = E.MujocoEnv._sim(q)
        mujoco.mj_forward(m, d)
        f, R = E.fk(q), d.body("gripper").xmat.reshape(3, 3)
        assert np.linalg.norm(f["tip"] - d.site("gripperframe").xpos) < 0.0015
        assert np.allclose(f["approach"], -R[:, 2], atol=0.01) and np.allclose(f["across"], R[:, 0], atol=0.01)


def test_ik():
    for xy in ((0.24, 0.05), (0.2, -0.12), (0.26, 0.0)):
        for z in (0.01, 0.085):
            q, tilt = E.ik([*xy, z])
            assert np.allclose(E.fk(np.r_[q, 0])["axis"], [*xy, z], atol=1e-9) and np.isclose(q[1:].sum(), tilt)
    with pytest.raises(ValueError):
        E.ik([0.6, 0, 0.05])


# ---------- history, pictures, noise ----------
def test_history_is_the_training_one():
    """5 frames, 1 s apart at 5 Hz, oldest first, as sim_client.past_frames gives them, from the first frame to long after the ring is full."""
    C = T2._client_module()
    assert tuple(W.PAST_SECONDS) == (5, 4, 3, 2, 1)
    h, frames = M.History(W.PAST_SECONDS, 5.0), []
    assert h.back == [25, 20, 15, 10, 5] and h.size == 26
    for k in range(70):
        frames.append(np.full((256, 256, 3), k + 1, np.uint8))
        h.add(frames[-1])
        past, valid = h.past()
        want, there = C.past_frames(frames, 5.0, W.PAST_SECONDS)
        assert np.array_equal(past, want) and np.array_equal(valid, there), k
        assert past.shape == (5, 256, 256, 3) and past.dtype == np.uint8 and valid.dtype == bool
        assert [int(x) for x in past[:, 0, 0, 0]] == [max(0, k + 1 - b) for b in (25, 20, 15, 10, 5)]
    three = M.History(W.PAST_SECONDS, 3.0)                                       # another control rate
    assert three.back == [15, 12, 9, 6, 3]


def test_pictures_and_noise():
    f = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    assert np.array_equal(M.shrink(f), lerobot_io._resize(f, 256)) and M.shrink(f).shape == (256, 256, 3)
    a = M.noise_for("cube_in_bowl", 1, 0, 0)
    assert a.shape == (8, 7) and a.dtype == np.float32 and np.array_equal(a, M.noise_for("cube_in_bowl", 1, 0, 0))
    others = [M.noise_for(*x) for x in (("ball_in_bowl", 1, 0, 0), ("cube_in_bowl", 2, 0, 0), ("cube_in_bowl", 1, 1, 0), ("cube_in_bowl", 1, 0, 1))]
    assert all(np.abs(a - b).max() > 0.1 for b in others)


# ---------- chunks ----------
def test_plan():
    """Rows go to their own steps; with --blend each moment is the running mean of what the chunks said of it."""
    chunk = lambda start, off: np.arange(start, start + 8)[:, None] + np.full((8, 6), off, float)
    p = M.Plan()
    p.add(0, chunk(0, 0))
    p.add(4, chunk(4, 10))
    assert p.now(4).tolist() == [14.0] * 6 and p.now(11).tolist() == [21.0] * 6 and 3 not in p.at
    p = M.Plan(0.25)
    for step, off in ((0, 0), (2, 8), (4, 16)):
        p.add(step, chunk(step, off))
    # step 5: said 0, then 8, then 16 above the line
    want = 5 + 0.75 * 16 + 0.25 * (0.75 * 8 + 0.25 * 0)
    assert np.allclose(p.now(5), want) and np.allclose(p.now(9), 9 + 0.75 * 16 + 0.25 * 8) and np.allclose(p.now(10), 26)
    same = M.Plan(0.6)
    for step in range(0, 9, 3):
        same.add(step, chunk(step, 0))                                       # chunks that agree are not changed
    assert np.allclose(same.now(8), 8) and same.now(8).shape == (6,)
    with pytest.raises(ValueError):
        M.Plan(1.0)


class Fake:
    """A policy that notes what it is asked and answers with the scripted hand."""
    v2, rows, past_seconds, hz = dict(wrist=True), 8, W.PAST_SECONDS, 5.0

    def __init__(self, env):
        self.env, self.asked, self.targets = env, [], None

    def act(self, image, wrist, past, valid, state, text, noise, episode, step):
        if step == 0:
            self.targets = self.env.units.from_degrees(E.expert(self.env.name, self.env.layout))
        self.asked.append(dict(image=image, wrist=wrist, past=past, valid=valid, state=state, text=text, noise=noise, episode=episode, step=step))
        at = np.minimum(np.arange(step, step + 8), len(self.targets) - 1)
        return dict(targets=self.targets[at], nonfinite=0, text="")


@parametrize("n", [1, 3, 4, 8])
def test_exec_steps(n):
    env = E.StubEnv("cube_in_bowl")
    pol, sent, front = Fake(env), [], []
    step, observe = env.step, env.observe
    env.step = lambda t: (sent.append(np.array(t)), step(t))[1]
    env.observe = lambda: (lambda o: (front.append(M.shrink(o["front"])), o)[1])(observe())
    e = M.run_episode(env, pol, 3, 0, options(exec_steps=n, blend=0.5))
    assert e["success"] and e["policy_calls"] == len(pol.asked) == -(-e["steps"] // n)
    assert [x["step"] for x in pol.asked] == list(range(0, e["steps"], n))
    at = np.minimum(np.arange(len(sent)), len(pol.targets) - 1)
    assert np.allclose(np.stack(sent), pol.targets[at])                      # chunks that agree: every step gets its own row
    for x in pol.asked:                                                       # the pictures belong to the step of the call
        k = x["step"]
        assert np.array_equal(x["image"], front[k]) and x["wrist"].shape == (256, 256, 3)
        assert x["valid"].tolist() == [k - b >= 0 for b in (25, 20, 15, 10, 5)]
        assert all(np.array_equal(x["past"][i], front[k - b]) for i, b in enumerate((25, 20, 15, 10, 5)) if k >= b)
    assert len({x["noise"].tobytes() for x in pol.asked}) == len(pol.asked) and {x["episode"] for x in pol.asked} == {"cube_in_bowl/3/0"}


# ---------- the real sim_server.py ----------
@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    """Tiny random run-v2 checkpoints that trained on relative SO-100 targets: wrist (with the wrist camera) and plain."""
    d = tmp_path_factory.mktemp("so100")
    said = dict(so100_relative=True, so100_scale=SCALE, so100_degrees=VF.SO100_DEGREES.tolist(), so100_arm=ARM)
    for name, s, more in (("wrist", T2.S_WRIST, dict(wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT)), ("plain", T2.S_ALL, {})):
        m = T2.wake(T2.build(s))
        torch.save(dict(model=m.state_dict(), args=dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2, **said, **more), step=1200), d / f"{name}.pt")
    return d


def policy(path, units="degrees", **kw):
    return T2._policy(path, **{**dict(robot="so101", so100_arm=units), **kw})


class Serving:
    """A sim_server.Policy behind its own HTTP handler on a free port of this machine, and our client."""

    def __init__(self, pol):
        self.srv = HTTPServer(("127.0.0.1", 0), SS.make_handler(pol))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def __enter__(self):
        self.client = M.Server(self.url, 5)
        return self.client

    def __exit__(self, *_):
        self.client.close()
        self.srv.shutdown()
        self.srv.server_close()


def test_request_reaches_the_model(ckpt):
    """What the server's own act_v2 gives for the same arguments, over HTTP: the wrist picture, the history and the state all arrive."""
    pol, env = policy(ckpt / "wrist.pt"), E.StubEnv("red_not_blue")
    o = env.reset(0)
    im, wr, past = M.shrink(o["front"]), M.shrink(o["wrist"]), np.random.default_rng(0).integers(0, 256, (5, 256, 256, 3), dtype=np.uint8)
    valid, nz = np.array([0, 0, 1, 1, 1], bool), M.noise_for("t", 0, 0, 0)
    with Serving(pol) as c:
        assert M.server_units(c.info, None) == "degrees" and c.v2["wrist"] and c.rows == 8 and c.hz == 5 and list(c.past_seconds) == list(W.PAST_SECONDS)
        got = c.act(im, wr, past, valid, o["state"], env.task.text, nz, "e", 0)
        want = pol.act_v2(im, E.wire(o["state"]), env.task.text, nz, past, valid, "e", 0, wrist_image=wr)
        assert bool(got["wrist"]) and np.allclose(got["chunk_raw"], want["chunk_raw"], atol=1e-5) and got["chunk_raw"].shape == (8, 7)
        assert np.allclose(got["targets"], got["chunk_raw"][:, list(E.SLOTS)]) and got["targets"].shape == (8, 6)
        for other in (dict(wrist=None), dict(past=past[::-1].copy()), dict(valid=np.zeros(5, bool)), dict(state=o["state"] + 30)):
            x = {**dict(image=im, wrist=wr, past=past, valid=valid, state=o["state"]), **other}
            again = c.act(*x.values(), env.task.text, nz, "e", 0)
            assert np.abs(again["chunk_norm"] - got["chunk_norm"]).max() > 1e-6, list(other)
        with pytest.raises(RuntimeError, match="wrist_image must be"):
            c.act(im, o["wrist"], past, valid, o["state"], "x", nz, "e", 0)
    with Serving(policy(ckpt / "plain.pt")) as c:
        assert not c.v2["wrist"]
        with pytest.raises(RuntimeError, match="without the wrist camera"):
            c.act(im, wr, past, valid, o["state"], "x", nz, "e", 0)
        e = M.run_episode(env, c, 0, 0, options(seconds=2.0))                 # the evaluator does not send it there
        assert e["steps"] == 10 and e["policy_calls"] == 3


class Oracle:
    """sim_server.Policy whose model answers what training would have shown for the scripted hand: the chunk as the loader's
    Normaliser scales it (relative targets, shoulder turned over). The server's way back and the client's are the real ones."""

    def __init__(self, pol, env):
        self.norm, self.width, self.env, self.turn = pol.norm.n, pol.D, env, list(pol.norm.n.turn)

    def trained(self, fn, *x):
        """fn of the Normaliser as the run had it, whatever the server turns over now."""
        now, self.norm.turn = self.norm.turn, self.turn
        try:
            return fn(*x)
        finally:
            self.norm.turn = now

    def __call__(self, vla, p, raw, *a, **k):
        env, step = self.env, self.env.steps
        t = env.units.from_degrees(E.expert(env.name, env.layout))
        self.want, state = E.wire(t[np.minimum(np.arange(step, step + 8), len(t) - 1)]), E.wire(env.units.from_degrees(env._joints()))
        if self.norm.turn == self.turn:
            assert np.allclose(raw["state"], self.trained(self.norm.state, state), atol=1e-5) and raw["embodiment"] == "so101" and raw["has_wrist"]
        full = np.zeros((8, self.width), np.float32)
        full[:, :7] = self.trained(self.norm.action, self.want, state)
        return dict(actions=torch.from_numpy(full), text="", scores=None, best=0, value=None)


@backends
@parametrize("units", E.UNITS)
def test_round_trip_does_the_task(ckpt, backend, units):
    """The training targets of a good demonstration, through sim_server.py over HTTP and back into the arm, do the task, in every
    unit; with shoulder_lift the wrong way round they do not."""
    pol = policy(ckpt / "wrist.pt", units)
    env = E.make_env(backend, "cube_in_bowl", units=units)
    brain, seen = Oracle(pol, env), []
    with Serving(pol) as c, mock.patch.object(W, "act_plan", brain):
        assert M.server_units(c.info, None) == units
        act = c.act

        def watched(*a):
            out = act(*a)
            seen.append(np.abs(E.wire(out["targets"]) - brain.want).max())
            return out
        c.act = watched
        e = M.run_episode(env, c, 0, 0, options())
        assert e["success"] and e["grasped"] and e["lifted"] and e["placed"] and e["clipped_steps"] == 0, e
        assert max(seen) < 2e-4 and len(seen) == e["policy_calls"]           # float32, in the arm's units
        # leaning 10 degrees forward is less in the model's numbers on every arm, as on the old calibration
        s, up = env.reset(0)["state"], np.zeros((8, 6))
        up[:, 1] = (-1 if units == "old" else 1) * 10 / (E.SO100_DEGREES[1] if units == "percent" else 1)
        n = pol.norm.n.action(E.wire(s + up), E.wire(s))
        assert np.allclose(n[:, 1], -10 / SCALE[1], atol=1e-5) and np.allclose(n[:, [0, 2, 3, 4]], 0, atol=1e-6)
        pol.norm.n.turn = [] if brain.turn else [1]                           # a server that turns the shoulder wrongly
        assert not M.run_episode(env, c, 0, 0, options())["grasped"]
    env.close()


def test_server_that_does_not_fit(ckpt):
    info = json.loads(json.dumps(policy(ckpt / "wrist.pt").info))
    v = info["v2"]
    assert v["turned_slots"] == [1] and v["relative"] and np.allclose(v["arm_scale"], SCALE)

    def refused(asked=None, **change):
        with pytest.raises(SystemExit) as e:
            M.server_units(dict(info, v2={**v, **change}), asked)
        return str(e.value)
    assert "WidowX only" in str(pytest.raises(SystemExit, M.server_units, dict(info, v2=None), None).value)
    assert "--robot so101" in refused(embodiment="widowx") and "slots" in refused(dim_mask=[True] * 7)
    assert "wrong way" in refused(turned_slots=[]) and "wrong way" in refused(stats_key="new arm, old")
    assert "--so100-arm degrees" in refused("percent") and "--units must say" in refused(stats_key="so100_v3/a/b")
    assert M.server_units(dict(info, v2={**v, "stats_key": "so100_v3/a/b"}), "percent") == "percent"
    assert M.server_units(json.loads(json.dumps(policy(ckpt / "wrist.pt", "old").info)), None) == "old"


def test_command_line_with_a_real_server(ckpt, tmp_path):
    """sim_server.py as its own process, asked by the command line: results, the video, and no second run into the same folder."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPI_V2_")}
    srv = subprocess.Popen([sys.executable, str(STAGES / "02-base-vla" / "sim_server.py"), "--ckpt", str(ckpt / "wrist.pt"), "--robot", "so101", "--so100-arm", "degrees",
                            "--device", "cpu", "--flow-steps", "2", "--port", str(port)], env=env)
    argv = ["--server", f"http://127.0.0.1:{port}", "--backend", "stub", "--tasks", "cube_in_bowl", "red_not_blue", "--layouts", "2", "--seconds", "4", "--exec-steps", "2",
            "--blend", "0.3", "--out", str(tmp_path / "a")]
    try:
        r = M.main(argv)
        with pytest.raises(SystemExit, match="already has a results.json"):
            M.main(argv)
    finally:
        srv.terminate()
        srv.wait(30)
    saved = json.loads((tmp_path / "a" / "results.json").read_text())
    assert saved == json.loads(json.dumps(r)) and saved["finished"] and len(saved["episodes"]) == 4 == saved["overall"]["episodes"]
    assert saved["server"]["step"] == 1200 and saved["settings"]["wrist"] and saved["settings"]["blend"] == 0.3 and saved["nonfinite_calls"] == 0
    assert all(e["steps"] == 20 and e["policy_calls"] == 10 for e in saved["episodes"])
    import av
    with av.open(str(tmp_path / "a" / "rollouts.mp4")) as f:
        shapes = [x.to_ndarray(format="rgb24").shape for x in f.decode(video=0)]
    assert shapes == [(720, 960, 3)] * 21


def test_a_server_that_is_started_here():
    """--ckpt: the command, and that nothing of it is left when it is stopped."""
    a = types.SimpleNamespace(ckpt="x.pt", robot="so101", units=None, robot_store=str(HERE / "so100_v3"), server_args="--reasoning on")
    with mock.patch.object(M.subprocess, "Popen") as p:
        _, url = M.start_server(a)
    cmd = p.call_args[0][0]
    assert cmd[:2] == ["uv", "run"] and cmd[3:9] == ["--ckpt", str(Path("x.pt").resolve()), "--robot", "so101", "--so100-arm", "degrees"] and p.call_args[1]["start_new_session"]
    assert cmd[-4:] == ["--robot-store", str(HERE / "so100_v3"), "--reasoning", "on"] and cmd[cmd.index("--port") + 1] == url.rsplit(":", 1)[1]
    q = subprocess.Popen(["sh", "-c", "sleep 60 & echo $!; wait"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    child = int(q.stdout.readline())
    M.stop_server(q)
    assert q.poll() is not None
    for _ in range(100):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        threading.Event().wait(0.05)
    else:
        raise AssertionError("the server's child is still there")
    M.stop_server(q)                                                          # already gone


# ---------- tasks and success ----------
def test_layouts():
    """The same numbers every time and on every machine, in reach, apart from each other."""
    assert E.layout("cube_in_bowl", 7) == E.layout("cube_in_bowl", 7) != E.layout("cube_in_bowl", 8)
    assert np.allclose(E.layout("cube_in_bowl", 0)["thing"], PINNED, atol=1e-9), E.layout("cube_in_bowl", 0)["thing"]
    for name, t in E.TASKS.items():
        for lid in range(200):
            x = E.layout(name, lid)
            assert np.hypot(x["thing"][0] - x["place"][0], x["thing"][1] - x["place"][1]) >= t.place.outer + 0.05
            assert (x["other"] is not None) == (t.other is not None)
            assert np.isfinite(E.expert(name, x)).all()                        # raises when out of reach


PINNED = [0.26827445798152527, -0.004095299441124396, -24.074314722456634]


def feed(p, n, pos, jaws=False, touched=False, speed=0.0, other=False):
    for _ in range(n):
        p.update(0.1, np.array(pos, float), np.zeros(3), jaws, touched, speed, other)


def test_success_rules():
    t = E.TASKS["cube_in_bowl"]
    up, down, bowl = [0.2, 0, 0.08], [0.2, 0, 0.0125], [0.3, 0.1, 0.004 + 0.0125]
    new = lambda: E.Progress(t, [0.3, 0.1])
    p = new()
    feed(p, 1, down, True, True)
    assert not p.first                                                       # a touch is no grasp
    feed(p, 2, down, True, True)
    assert set(p.first) == {"grasped"}
    feed(p, 2, up, True, True)
    assert set(p.first) == {"grasped", "lifted"}
    feed(p, 20, bowl, True, True)
    assert "placed" not in p.first                                            # still held
    feed(p, 3, bowl, speed=0.2)
    assert "placed" not in p.first                                            # still rolling
    feed(p, 9, bowl)
    assert "placed" in p.first and not p.success
    feed(p, 1, bowl)
    r = p.record()
    assert p.success and all(r[k] for k in M.STAGES) and not r["pushed"] and r["max_height_cm"] > 6
    p = new()                                                                 # pushed in, never lifted
    feed(p, 3, down, True, True)
    feed(p, 30, bowl)
    assert p.record()["pushed"] and not p.success and "placed" not in p.first
    p = new()                                                                 # thrown up without a grasp
    feed(p, 5, up)
    feed(p, 30, bowl)
    assert not p.first
    p = new()                                                                 # a stay that is broken off does not add up
    feed(p, 3, up, True, True)
    for _ in range(4):
        feed(p, 6, bowl)
        feed(p, 1, bowl, touched=True)
    assert "placed" in p.first and not p.success
    p = new()
    feed(p, 3, down, other=True)
    assert p.record()["wrong_grasp"] and not p.record()["grasped"]
    assert not p.inside([0.35, 0.1, 0.0165]) and not p.inside([0.3, 0.1, 0.06]) and p.inside([0.34, 0.1, 0.0165])      # beside, on the rim, in
    z = E.Progress(E.TASKS["cube_on_square"], [0, 0])
    assert z.inside([0.044, -0.044, 0.0125]) and not z.inside([0.046, 0, 0.0125])


@backends
def test_reset_is_the_same_again(backend):
    """The same layout gives the same pictures, state and episode, also after another one was played."""
    env = E.make_env(backend, "red_not_blue")
    a = env.reset(2)
    run = lambda: [env.step(t)["state"] for t in E.expert("red_not_blue", env.layout)[:20]]
    first = run()
    env.reset(3), run()
    b = env.reset(2)
    assert all(np.array_equal(a[k], b[k]) for k in ("state", "front", "wrist")) and np.array_equal(first, run())
    for k in ("front", "wrist"):
        assert a[k].shape == (480, 640, 3) and a[k].dtype == np.uint8 and a[k].std() > 5
    assert np.abs(env.units.to_degrees(a["state"]) - env.layout["arm"]).max() < 0.1
    assert not np.array_equal(env.reset(3)["front"], a["front"])
    with pytest.raises(ValueError, match="six finite"):
        env.step([np.nan] * 6)
    env.step([999, 0, 0, 0, 0, 0])
    assert env.clipped == 1
    env.close()


@backends
@parametrize("task", E.TASKS)
def test_every_task_can_be_done(backend, task):
    """The scripted hand does the first layouts of every task; a hand that stays open does not grasp; an arm that stays put gets nowhere."""
    env = E.make_env(backend, task)
    env._picture = lambda view: np.zeros((480, 640, 3), np.uint8)
    for lid in range(4):
        e = M.run_episode(env, None, lid, 0, options())
        assert e["success"] and not e["wrong_grasp"] and e["first_seconds"]["grasped"] < e["first_seconds"]["lifted"] < e["first_seconds"]["placed"], e
    for how in ("open", "still"):
        env.reset(0)
        for t in E.expert(task, env.layout):
            env.step(np.r_[t[:5], 60] if how == "open" else env.layout["arm"])
        r = env.progress.record()
        assert not (r["grasped"] or r["lifted"] or r["success"]), (how, r)
    env.close()


@pytest.mark.skipif(not E.assets_ready(), reason="no arm files: so100_env.py --fetch")
def test_mujoco_pictures():
    """Every camera shows the scene, and the wrist camera sees the jaws and what they hold (a near plane too far out once hid both)."""
    env = E.MujocoEnv("cube_in_bowl")
    o = env.reset(0)
    for t in E.expert("cube_in_bowl", env.layout)[:30]:
        o = env.step(t)
    assert "lifted" in env.progress.first
    low = o["wrist"][300:].astype(int)
    red = (low[..., 0] > 80) & (low[..., 1] < 60)
    jaws = (low[..., 0] > 70) & (low[..., 1] > 50) & (low[..., 2] < 40)
    assert red.mean() > 0.05 and jaws.mean() > 0.05, (red.mean(), jaws.mean())
    seen = [env._picture(v) for v in E.VIEWS]
    assert all(np.abs(a.astype(int) - b).mean() > 3 for i, a in enumerate(seen) for b in seen[:i])
    env.close()


def test_files_are_checked(tmp_path):
    """A file that is not the pinned one is refused; without internet the message says what to do; only download=True goes online."""
    with mock.patch.object(E, "FILES", {"so101.xml": "0" * 64}):
        with mock.patch.object(E.urllib.request, "urlopen", side_effect=AssertionError("went online")) as net, \
                pytest.raises(SystemExit, match="--fetch"):
            E.fetch(tmp_path)
        assert not net.called
        with mock.patch.object(E.urllib.request, "urlopen", side_effect=OSError("no net")), pytest.raises(SystemExit, match="--fetch"):
            E.fetch(tmp_path, download=True)
        with mock.patch.object(E.urllib.request, "urlopen", return_value=io.BytesIO(b"other")), pytest.raises(SystemExit, match="not the pinned file"):
            E.fetch(tmp_path, download=True)


# ---------- the score ----------
def test_summary():
    ep = lambda task, n: dict(task=task, **{k: i < n for i, k in enumerate(M.STAGES)}, pushed=False, wrong_grasp=False, nearest_cm=2.0,
                              first_seconds=dict(success=9.0) if n == 4 else {})
    s = M.summarise([ep("a", 4), ep("a", 2), ep("a", 1), ep("a", 0), ep("b", 4)])
    a = s["tasks"]["a"]
    assert (a["episodes"], a["grasped"], a["lifted"], a["placed"], a["success"], a["seconds_to_success"]) == (4, 0.75, 0.5, 0.25, 0.25, 9.0)
    assert s["overall"]["success"] == 0.4 and s["tasks"]["b"]["success_95"][1] == 1.0
    assert M.interval(10, 20) == [0.2993, 0.7007] and M.interval(0, 20)[0] == 0 and 0.15 < M.interval(0, 20)[1] < 0.17


def test_expert_command_line(tmp_path):
    r = M.main(["--policy", "expert", "--backend", "stub", "--layouts", "3", "--tasks", "ball_in_bowl", "brick_in_bin", "--out", str(tmp_path / "e")])
    assert r["overall"]["success"] == 1.0 and r["server"] is None and (tmp_path / "e" / "rollouts.mp4").stat().st_size > 5000
    for bad in (["--policy", "expert", "--exec-steps", "9"], ["--policy", "expert", "--blend", "1"], []):
        with pytest.raises(SystemExit):
            M.main(bad)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
