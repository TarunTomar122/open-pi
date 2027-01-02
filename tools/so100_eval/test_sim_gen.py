# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5", "pillow==13.0.0", "av==19.1.0", "pyarrow==26.0.1", "pytest"]
# ///
"""Tests of sim_gen.py and of so100_env.py's drawn scenes, on the CPU: the guards, the scenes, the pushes, and real MuJoCo episodes read back with the
packer's own code (lerobot_io.py, pack_v2.py). That the evaluator's scene did not change is test_so100_sim_eval.py's part.

  uv run tools/so100_eval/test_sim_gen.py
  SIM_GEN_SHEET=samples.jpg uv run tools/so100_eval/test_sim_gen.py      # also keeps a picture of 12 of the episodes

The MuJoCo tests are skipped when the arm's files are not there: so100_env.py --fetch gets them.
"""
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "stages" / "06-v2-data")]
import lerobot_io  # noqa: E402
import pack_v2  # noqa: E402
import sim_gen as G  # noqa: E402
import so100_env as E  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
mujoco_test = pytest.mark.skipif(not E.assets_ready(), reason="no arm files: so100_env.py --fetch")
ALL = list(E.TASKS)
# hands that look ahead, up and to the sides, as a policy's hand may; the scripted one nearly always looks down
LOOKING_UP = ([0, -60, 40, 0, 0, 20], [0, -30, 10, -20, 0, 20], [0, -60, 60, 20, 90, 20], [0, -60, 40, -60, 0, 20], [40, -40, 20, 0, -90, 20])


# ---------- the test stays unseen ----------
def test_layout_guard(tmp_path):
    for first in (0, 100, 199, 200, 999, -1):
        with pytest.raises(SystemExit, match="kept for the evaluator"):
            G.main(["--out", str(tmp_path / "x"), "--layout-start", str(first)])
        with pytest.raises(SystemExit, match="kept for the evaluator"):
            G.main(["--out", str(tmp_path / "x"), "--layout-start", str(first), "--check", "--allow-heldout-tasks"])
    with pytest.raises(SystemExit, match="kept for the evaluator"):           # and where an episode is played
        G.play(dict(task="cube_in_bowl", pinned=True, view="front", noisy=False, episode=0), 999, 0)
    assert not (tmp_path / "x").exists()
    G.guard(1000, G.TASKS)


def test_held_out_tasks(tmp_path):
    assert G.TASKS == ("cube_in_bowl", "brick_in_bin", "cube_on_plate", "cube_on_square") and set(G.HELD_OUT) == {"ball_in_bowl", "red_not_blue"}
    for t in G.HELD_OUT:
        with pytest.raises(SystemExit, match="held out"):
            G.main(["--out", str(tmp_path / "x"), "--tasks", "cube_in_bowl", t])
        G.guard(1000, [t], allow_heldout=True)
    for bad in (["cube"], [], ["cube_in_bowl", "cube_in_bowl"]):
        with pytest.raises(SystemExit, match="name each"):
            G.guard(1000, bad)
    assert not (tmp_path / "x").exists()
    assert {j["task"] for j in G.plan(2400, G.TASKS, 0.15, 0.5, 0)} == set(G.TASKS)


def test_plan():
    """Exact shares, the same on every call, spread over the tasks."""
    jobs = G.plan(2400, G.TASKS, 0.15, 0.5, 0)
    assert jobs == G.plan(2400, G.TASKS, 0.15, 0.5, 0) != G.plan(2400, G.TASKS, 0.15, 0.5, 1) and [j["episode"] for j in jobs] == list(range(2400))
    count = lambda **kw: sum(all(j[k] == v for k, v in kw.items()) for j in jobs)
    assert count(pinned=True) == 360 and count(pinned=True, view="front") == count(pinned=True, view="top") == 180 and count(noisy=True) == 1200 == 180 + count(pinned=False, noisy=True)
    assert [count(pinned=False, view=v) for v in ("front", "top", "side")] == [1224, 408, 408]
    for t in G.TASKS:
        assert count(task=t) == 600 and 60 <= count(task=t, pinned=True) <= 120 and 240 <= count(task=t, noisy=True) <= 360
    assert all(j["pinned"] for j in G.plan(8, G.TASKS, 1.0, 0.5, 0)) and not any(j["noisy"] for j in G.plan(8, G.TASKS, 0.0, 0.0, 0))


# ---------- pushes ----------
def test_pushes():
    """One or two bursts of 2 ... 4 steps, 0.4 s clear of the jaws' closing and opening, never the gripper, with the asked spread."""
    seen, bursts = [], []
    for seed in range(600):
        phases, speed = [], [0.7, 1.0, 1.3][seed % 3]
        script = E.expert("cube_in_bowl", E.layout("cube_in_bowl", 1000 + seed), speed=speed, phases=phases)
        assert len(phases) == len(script)
        n = G.pushes(np.random.default_rng(seed), phases)
        on = np.flatnonzero(n.any(1))
        runs = np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)
        assert n.shape == script.shape and not n[:, 5].any() and 1 <= len(runs) <= 2 and all(2 <= len(r) <= 4 for r in runs), runs
        hands = [k for k, p in enumerate(phases) if p in ("close", "open")]
        # a push lasts from step k's start to k + 1; the jaws move from h to h + 1
        assert all(k - (h + 1) >= 2 or h - (k + 1) >= 2 for k in on for h in hands) and on.max() < hands[-1]
        moving = np.flatnonzero(np.abs(np.diff(script[:, 5])) > 1e-9) + 1
        assert set(moving) - set(hands) <= {k for k, p in enumerate(phases) if p in ("up", "over")}          # only the wide opening on the way there is not guarded
        seen.append(n[on, :5])
        bursts.append(len(runs))
    assert np.allclose(np.concatenate(seen).std(0), G.SPREAD, rtol=0.06) and np.abs(np.concatenate(seen).mean(0)).max() < 0.4 and 0.4 < np.mean(np.array(bursts) == 2) < 0.6


# ---------- scenes ----------
def test_phrases():
    for name, t in E.TASKS.items():
        c, p = E.PLAIN[name]
        said = [x.format(c=c, p=p) for x in E.PHRASES[name]]
        assert said[0] == t.text and len(set(said)) == 8 and all(x == x.lower().strip() and "{" not in x for x in said)
        noun = t.place.name if t.place.shape != "zone" else "square"
        assert all(noun in x and t.thing.name.split()[-1] in x for x in said), said
        assert np.abs(np.subtract(E.COLOURS[c], t.thing.color)).max() <= 0.06 and np.abs(np.subtract(E.COLOURS[p], t.place.color)).max() <= 0.16


def test_scenes():
    """Everything is inside its range, the text names the drawn colours, and the same seed gives the same scene."""
    S = [E.random_scene(ALL[i % 6], 1000 + i, 5) for i in range(360)]
    assert S[3] == E.random_scene(ALL[3], 1003, 5) != E.random_scene(ALL[3], 1003, 6)
    near = lambda rgb: min(E.COLOURS, key=lambda n: np.linalg.norm(np.subtract(E.COLOURS[n], rgb)))
    within = lambda x, lo, hi: lo <= np.min(x) and np.max(x) <= hi
    for s in S:
        base, t, lay, look = E.TASKS[s["name"]], s["task"], s["layout"], s["look"]
        c, p = s["colours"]
        others = [x.name.split()[0] for x in s["extras"]] + ([t.other.name.split()[0]] if t.other else [])
        assert c != p and not {c, p} & set(others) and len(set(others)) == len(others) and near(t.thing.color) == c and near(t.place.color) == p
        assert t.text == E.PHRASES[s["name"]][s["phrase"]].format(c=c, p=p) and t.thing.name == base.thing.name.replace(E.PLAIN[s["name"]][0], c).replace("lego", f"{c} lego")
        assert c in t.text or not any(x.shape == "box" for x in s["extras"])                       # no second block when the text does not say which
        assert within(s["motion"]["tilt"], 60, 90) and within(s["motion"]["speed"], 0.7, 1.3) and within(list(s["physics"].values()), 0.7, 1.3)
        assert np.isclose(t.thing.mass / base.thing.mass, s["physics"]["mass"])
        if base.thing.half == E.CUBE:
            assert within(t.thing.half, 0.010, 0.015) and len(set(t.thing.half)) == 1
        if t.place.shape in ("bowl", "plate"):
            assert within(t.place.inner / base.place.inner, 0.8, 1.25) and np.isclose(t.place.outer / base.place.outer, t.place.inner / base.place.inner)
        obj, goal = np.array(lay["thing"][:2]), np.array(lay["place"])
        assert np.hypot(*(obj - goal)) >= t.place.outer + 0.05 and len(lay["extras"]) == len(s["extras"]) <= 2
        for xy in np.array(lay["extras"]).reshape(-1, 3)[:, :2]:                                     # beside the way from the object to its place
            assert min(np.hypot(*(xy - obj - a * (goal - obj))) for a in np.linspace(0, 1, 50)) >= 0.08 and np.hypot(*(xy - goal)) >= t.place.outer + 0.05
        if lay["above"]:
            f = E.fk(lay["arm"])
            assert within(f["axis"][2], 0.0999, 0.2001) and np.array_equal(E.clip_joints(lay["arm"]), lay["arm"])
        else:
            assert np.abs(np.subtract(lay["arm"], E.START)).max() <= 2
        cam, light = look["camera"], look["light"]
        pos, at = np.array(cam["pos"]), np.array(cam["at"])
        d, side = pos - at, np.degrees(np.arctan2(*(pos - at)[1::-1]))
        assert within(np.linalg.norm(d), 0.5, 0.9) and within(cam["fovy"], 40, 70) and np.abs(at - [0.18, 0, 0.04]).max() <= 0.04
        assert E.in_view(cam, [[*obj, t.thing.half[2]], [*goal, 0]]) and not E.in_view(cam, [pos + d])
        if cam["family"] == "top":
            assert d[2] >= np.cos(np.radians(20)) * np.linalg.norm(d) - 1e-9
        else:
            assert within(pos[2], 0.25, 0.65) and abs(side if cam["family"] == "front" else abs(side) - 90) <= 35
        for k, v in (("ambient", 0.38), ("headlight", 0.22)):
            assert within(light[k] / v, 0.5, 1.6)
        assert within(np.array(light["diffuse"]) / 0.42, 0.5 * 0.85, 1.6 * 1.1) and light["pos"][2] < 1.99
        assert np.abs(look["wrist"]["shift"]).max() <= 0.005 and np.abs(look["wrist"]["turn"]).max() <= 5 and abs(look["wrist"]["fovy"]) <= 10
        x = E.expert(s["name"], lay, 5, t, **s["motion"])
        assert np.isfinite(x).all() and np.allclose(E.clip_joints(x), x)
    share = lambda f: np.mean([f(s) for s in S])
    assert [0.5 < share(lambda s: s["look"]["camera"]["family"] == "front") < 0.7, 0.13 < share(lambda s: s["look"]["camera"]["family"] == "top") < 0.27] == [True, True]
    assert 0.13 < share(lambda s: s["layout"]["above"]) < 0.27 and 0.7 < share(lambda s: s["look"]["light"]["shadows"]) < 0.9
    assert {s["look"]["table"]["kind"] for s in S} == {"photo", "plain", "checker", "noise"} and {len(s["extras"]) for s in S} == {0, 1, 2}
    assert len({s["look"]["table"]["file"] for s in S if s["look"]["table"]["kind"] == "photo"}) == 16 and {s["phrase"] for s in S} == set(range(8))
    with pytest.raises(ValueError, match="layout"):
        E.StubEnv("cube_in_bowl", rand=S[0]).reset(0)
    with pytest.raises(ValueError, match="drawn for"):
        E.StubEnv("cube_on_plate", rand=S[0])


def test_cube_in_bowl_has_no_second_block():
    """red_not_blue is a cube, a bowl and a second cube: training must not show that under cube_in_bowl's name. Nor a second block when the text names none."""
    S = [E.random_scene("cube_in_bowl", 1000 + i, 9) for i in range(400)]
    assert {x.shape for s in S for x in s["extras"]} == {"sphere", "cylinder"} and all(s["task"].other is None and s["layout"]["other"] is None for s in S)
    assert not any("cube" in x.name or "box" in x.name or "block" in x.name for s in S for x in s["extras"])
    assert {len(s["extras"]) for s in S} == {0, 1, 2}
    if E.assets_ready():                                                                          # and on the finished table: one loose box
        s = next(s for s in S if len(s["extras"]) == 2)
        env = E.MujocoEnv("cube_in_bowl", view="scene", rand=s)
        m = env.model
        assert sum(m.body_dofnum[m.geom_bodyid[g]] == 6 and m.geom_type[g] == env.mj.mjtGeom.mjGEOM_BOX for g in range(m.ngeom)) == 1
        env.close()
    brick = [s for s in (E.random_scene("brick_in_bin", 1000 + i, 9) for i in range(400)) if s["phrase"] == 0]
    assert len(brick) > 20 and not any(x.shape == "box" for s in brick for x in s["extras"])


def test_surfaces_tile():
    g = np.random.default_rng(0)
    for s in [E._surface(g, (0.5, 1)) for _ in range(30)]:
        x = E.surface(s).astype(int)
        assert x.ndim == 3 and x.shape[2] == 3 and np.array_equal(x, E.surface(s))
        if s["kind"] in ("photo", "noise"):                                                        # mirrored: no step at the edges
            assert np.array_equal(x[0], x[-1]) and np.array_equal(x[:, 0], x[:, -1]) and x.std() > 1


@parametrize("tilt", [60, 70, 80, 89.9])
def test_leaning_hand(tilt):
    """Seen from above, a leaning hand's jaws close in the same direction as a straight one's, on the cube's sides; it leans as asked; and straight down is the evaluator's script."""
    for lid in range(1000, 1040):
        lay, phases = E.layout("cube_in_bowl", lid), []
        x = E.expert("cube_in_bowl", lay, tilt=tilt, phases=phases)
        f, straight = (E.fk(y[phases.index("close")]) for y in (x, E.expert("cube_in_bowl", lay)))
        a, b = (np.degrees(np.arctan2(y["across"][1], y["across"][0])) for y in (f, straight))
        turn = (a - lay["thing"][2]) % 90
        assert abs(a - b) < 0.1 and min(turn, 90 - turn) < 4 and abs(np.degrees(np.arcsin(-f["approach"][2])) - tilt) < 0.01
        assert 0.005 < f["axis"][2] < 0.02 and (tilt < 85 or np.abs(x - E.expert("cube_in_bowl", lay)).max() < 4)          # reach is tried in steps of a degree
    plain = E.expert("cube_in_bowl", lay)
    assert np.array_equal(plain, E.expert("cube_in_bowl", lay, 5, E.TASKS["cube_in_bowl"], 90.0, 1.0)) and len(E.expert("cube_in_bowl", lay, speed=0.7)) > 1.3 * len(plain)


# ---------- the room ----------
black = lambda x: float((x.max(-1) <= 2).mean())


def looks(env, lid):
    """The wrist camera's pictures from hands that look ahead and up."""
    out = []
    for pose in LOOKING_UP:
        env.reset(lid)
        for _ in range(7):
            env.step(pose)
        out.append(env._picture("wrist"))
    return out


@mujoco_test
def test_closed_room_has_no_void():
    """room_closed takes the black out of the wrist picture and leaves the arm, its motion and the front picture as they were."""
    a, b = E.MujocoEnv("cube_in_bowl"), E.MujocoEnv("cube_in_bowl", room_closed=True)
    old, new = ([black(x) for x in looks(e, 3)] for e in (a, b))
    print("black share of the wrist picture, open and closed room:", np.round(old, 3), np.round(new, 3))
    assert min(old) > 0.3 and np.mean(old) > 0.5 and max(new) < 0.001
    assert b.model.ngeom == a.model.ngeom + 2 and b.model.ncam == a.model.ncam == 4 and b.model.nbody == a.model.nbody
    p, q = a.reset(3), b.reset(3)
    for t in E.expert("cube_in_bowl", a.layout)[:25]:
        assert np.array_equal(p["state"], q["state"]) and np.abs(p["front"].astype(int) - q["front"]).max() <= 3
        p, q = a.step(t), b.step(t)
    a.close(), b.close()


@mujoco_test
def test_drawn_rooms_have_no_void():
    """In both kinds of light: a lamp without shadows once painted the ceiling black."""
    kinds = set()
    for lid in range(1000, 1012):
        s = E.random_scene(ALL[lid % 6], lid, 7)
        s["look"]["light"]["shadows"] = bool(lid % 2)
        env = E.MujocoEnv(s["name"], view="scene", rand=s)
        kinds.add(int(env.model.light_type[0]))
        assert max(float((x.max(-1) == 0).mean()) for x in looks(env, lid)) < 0.001, lid
        env.close()
    assert len(kinds) == 2


@mujoco_test
def test_drawn_numbers_reach_the_model():
    s = E.random_scene("cube_in_bowl", 1002, 1)
    a, b = E.MujocoEnv("cube_in_bowl"), E.MujocoEnv("cube_in_bowl", view="scene", rand=s)
    look, k, c = s["look"], a.motor[0], "wrist_cam"
    assert np.isclose(b.model.actuator_gainprm[k, 0] / a.model.actuator_gainprm[k, 0], s["physics"]["gain"]) and np.isclose(b.model.actuator_biasprm[k, 1], -b.model.actuator_gainprm[k, 0])
    for g in ("thing", "table", "fixed_jaw_box4"):
        assert np.allclose(b.model.geom(g).friction / a.model.geom(g).friction, s["physics"]["friction"])
    assert np.isclose(b.model.body("thing").mass[0], s["task"].thing.mass) and np.allclose(b.model.geom("thing").size, s["task"].thing.half)
    assert np.allclose(b.model.camera(c).pos - a.model.camera(c).pos, look["wrist"]["shift"]) and np.isclose(b.model.camera(c).fovy[0] - a.model.camera(c).fovy[0], look["wrist"]["fovy"])
    turn = 2 * np.degrees(np.arccos(min(1, abs(float(b.model.camera(c).quat @ a.model.camera(c).quat)))))
    assert np.isclose(turn, np.linalg.norm(look["wrist"]["turn"]), atol=0.05)
    assert np.allclose(b.model.camera("scene").pos, look["camera"]["pos"]) and np.isclose(b.model.camera("scene").fovy[0], look["camera"]["fovy"])
    assert np.allclose(b.model.mat("base_so101_v2_material").rgba[:3], look["arm"]["links"]) and np.allclose(b.model.mat("sts3215_03a_v1_material").rgba[:3], 0.1)
    b.reset(1002)
    for n, spot in enumerate(s["layout"]["extras"]):
        assert np.allclose(b.data.body(f"extra{n}").xpos[:2], spot[:2], atol=0.01)
    a.close(), b.close()


# ---------- episodes ----------
@fixture(scope="module")
def made(tmp_path_factory):
    """24 real episodes from two workers: every task, 8 of them plain, half pushed."""
    if not E.assets_ready():
        pytest.skip("no arm files: so100_env.py --fetch")
    out = tmp_path_factory.mktemp("sim_gen") / "set"
    stats = G.main(["--out", str(out), "--episodes", "24", "--pinned-frac", str(1 / 3), "--workers", "2"])
    return out, stats


def test_dataset(made):
    """What lerobot_io.LeRobotSet reads: 5 fps, six joints in degrees, both videos at their times, each episode's own text."""
    out, stats = made
    d, info = lerobot_io.LeRobotSet(out, cameras=tuple(G.CAMERAS)), json.loads((out / "meta" / "info.json").read_text())
    said = json.loads((out / "meta" / "sim_gen.json").read_text())
    assert d.version == "v2.1" and info["fps"] == 5 and info["robot_type"] == "so101" and len(d.episodes) == 24 == info["total_episodes"] and info["total_videos"] == 48
    assert all(info["features"][c]["dtype"] == "video" and info["features"][c]["shape"] == [256, 256, 3] for c in G.CAMERAS)
    assert info["features"]["action"]["names"] == [f"{j}.pos" for j in E.JOINTS]
    assert stats["success"]["all"]["success"] > 0.85 and {(e["task"], e["pinned"]) for e in said["episodes"]} >= {(t, False) for t in G.TASKS}
    assert min(said["layouts"]) >= 1000 and len(set(said["layouts"])) == 24 and said["settings"]["layout_start"] == 1000
    assert G.verify(out) == dict(episodes=24, frames_decoded=2 * info["total_frames"])
    texts, first = pack_v2.tasks_v2(out), 0
    for e, s in zip(d.episodes, said["episodes"]):
        ep, n = e["episode_index"], e["length"]
        t = pq.read_table(d.data_path(ep))
        state, action = (lerobot_io.column(t, c) for c in ("observation.state", "action"))
        assert state.shape == action.shape == (n, 6) and state.dtype == np.float32 and np.allclose(t["timestamp"], np.arange(n) / 5) and t["index"].to_pylist() == list(range(first, first + n))
        first += n
        assert e["tasks"] == [s["drawn"]["text"]] == [texts[t["task_index"][0].as_py()]] and e["tasks"][0] in {
            x.format(c=s["drawn"]["colours"][0], p=s["drawn"]["colours"][1]) for x in E.PHRASES[s["task"]]}
        assert np.abs(state[:, :5]).max() > 50 and state[:, 5].min() >= 0 and state[:, 5].max() <= 100 and 25 < n < 110
        for c in G.CAMERAS:
            path, t0 = d.video(ep, c)
            import av
            with av.open(str(path)) as f:
                v = f.streams.video[0]
                assert t0 == 0 and v.average_rate == 5 and v.codec_context.name == "h264" and v.codec_context.pix_fmt == "yuv420p" and v.codec_context.width == v.codec_context.height == 256
                assert [round(x.time * 5) for x in f.decode(v)] == list(range(n))
            one = lerobot_io.decode_at(path, t0, [n // 2], d.fps)[0]
            assert np.array_equal(one, lerobot_io.decode_range(path, t0, n, d.fps, keep=[n // 2])[0]) and one.std() > 3


def test_clean_targets(made):
    """In a pushed episode the rows keep the script's own targets, while the arm, and so the state and the pictures, were beside them."""
    out, _ = made
    d, said = lerobot_io.LeRobotSet(out), json.loads((out / "meta" / "sim_gen.json").read_text())["episodes"]
    pushed = [s for s in said if s["noisy"]]
    assert len(pushed) == 12 and all(s["pushes"] for s in pushed) and not any(s["pushes"] for s in said if not s["noisy"])
    off, quiet = [], []
    for s in said:
        name, lid = s["task"], s["layout"]
        scene = None if s["pinned"] else E.random_scene(name, lid, s["seed"], s["view"])
        lay, more = (E.layout(name, lid), {}) if s["pinned"] else (scene["layout"], dict(spec=scene["task"], **scene["motion"]))
        phases = []
        script = E.expert(name, lay, 5, phases=phases, **more)
        t = d.table(s["episode"], ["observation.state", "action"])
        state, action = (lerobot_io.column(t, c) for c in ("observation.state", "action"))
        at = np.minimum(np.arange(len(action)), len(script) - 1)
        assert np.allclose(action, script[at], atol=1e-4)                                            # the clean script, not what the arm was given
        steps = {int(k): np.array(v) for k, v in s["pushes"].items()}
        for k in range(len(action) - 1):
            after = state[k + 1, :5] - action[k, :5]                                                # where the arm came to, against its clean target
            if k in steps:
                assert phases[k] not in ("close", "open")
                off.append((after, steps[k]))
            elif k and phases[min(k, len(phases) - 1)] in ("over", "carry") and not {k - 1, k - 2} & set(steps):
                quiet.append(after)
    after, asked = np.stack([x for x, _ in off]), np.stack([x for _, x in off])
    print(f"degrees off the clean target: {np.abs(after).mean(0).round(2)} after a push, {np.abs(np.stack(quiet)).mean(0).round(2)} otherwise")
    assert all(np.corrcoef(after[:, j], asked[:, j])[0, 1] > 0.9 for j in (0, 3, 4)) and (np.abs(after).mean(0) > 2 * np.abs(np.stack(quiet)).mean(0))[[0, 3, 4]].all()


def test_pictures_are_the_evaluators(made):
    """A plain episode's first video frames are the evaluator's own pictures of that layout, up to the video's loss."""
    out, _ = made
    d, said = lerobot_io.LeRobotSet(out), json.loads((out / "meta" / "sim_gen.json").read_text())["episodes"]
    assert {s["view"] for s in said if s["pinned"]} == {"front", "top"}
    for view in ("front", "top"):
        s = next(s for s in said if s["pinned"] and s["view"] == view)
        env = E.make_env("mujoco", s["task"], view=view)
        o = env.reset(s["layout"])
        for c, k in G.CAMERAS.items():
            x = lerobot_io.decode_at(*d.video(s["episode"], c), [0], d.fps)[0]
            assert np.abs(x.astype(int) - G.shrink(o[k])).mean() < 4, (view, c)
        env.close()


def test_packer_takes_it(made):
    """pack_v2.py's own code for community sets, with this folder as one: every episode, one row a step, both cameras."""
    out, _ = made
    src, d = pack_v2.SOURCES["so100_v3"], lerobot_io.LeRobotSet(out)
    for camera in G.CAMERAS:
        with mock.patch.object(pack_v2, "set_roots", return_value=[("sim", out, "so101")]), mock.patch.object(pack_v2, "set_camera", return_value=camera):
            units = pack_v2.list_units(src, out, None)
        assert len(units) == 24 and all(u["step"] == 1 and u["fps"] == 5 and u["instructions"] == d.episode(u["src_episode"])["tasks"] for u in units)
        for u in units[:4]:
            r = pack_v2.pack_episode((src.name, dict(u, episode=u["src_episode"])))
            assert "error" not in r and r["short"] == 0 and len(r["jpegs"]) == u["length"] == len(r["state"]), r
            t = d.table(u["src_episode"], ["observation.state", "action"])
            assert np.allclose(E.unwire(r["state"]), lerobot_io.column(t, "observation.state")) and np.allclose(E.unwire(r["action"]), lerobot_io.column(t, "action"))


def test_sheet(made, tmp_path):
    """12 episodes, plain and drawn, both cameras."""
    from PIL import Image
    out, _ = made
    said = json.loads((out / "meta" / "sim_gen.json").read_text())["episodes"]
    plain, drawn = ([s["episode"] for s in said if s["pinned"] == p] for p in (True, False))
    views = [[e for e in drawn if said[e]["view"] == v] for v in ("front", "top", "side")]
    path = Path(os.environ.get("SIM_GEN_SHEET") or tmp_path / "sheet.jpg")
    G.sheet(out, path, [*plain[:3], *views[0][:5], *views[1][:2], *views[2][:2]])
    assert Image.open(path).size == (3 * 520, 4 * 290) and path.stat().st_size > 50_000


def test_goes_on_where_it_stopped(made):
    """A folder without its last files is finished by the same command, with the same rows; other settings and finished folders are refused."""
    out, _ = made
    argv = ["--out", str(out), "--episodes", "24", "--pinned-frac", str(1 / 3)]
    with pytest.raises(SystemExit, match="finished already"):
        G.main(argv)
    table = out / G.DATA.format(episode_chunk=0, episode_index=5)
    before = pq.read_table(table)
    (out / "meta" / "info.json").unlink(), G.part_path(out, 5).unlink(), table.unlink()
    with pytest.raises(SystemExit, match="other settings"):
        G.main([*argv, "--seed", "1"])
    assert G.main(argv)["made"] == 1 and pq.read_table(table).equals(before)
    (out.parent / "mine").mkdir(exist_ok=True)
    (out.parent / "mine" / "a.txt").write_text("x")
    with pytest.raises(SystemExit, match="not from this program"):
        G.main(["--out", str(out.parent / "mine")])


ARGS = ["--episodes", "24", "--pinned-frac", str(1 / 3)]


def unfinished(made, folder):
    """A copy of the made folder as it is just before its last steps."""
    shutil.copytree(made[0], folder)
    (folder / "meta" / "info.json").unlink()
    return folder / "meta" / "info.json"


def test_broken_folder_gets_no_info(made, tmp_path):
    """info.json comes only after the folder was read back. A damaged video: none is written, the packer finds no set, and the same command repairs it."""
    out, seen = tmp_path / "set", []
    info = unfinished(made, out)
    argv, verify = ["--out", str(out), *ARGS], G.verify

    def watched(root, decode=None):
        seen.append(info.exists())
        return verify(root, decode)
    video = G.video_path(out, "observation.images.wrist", 7)
    good = video.read_bytes()
    video.write_bytes(good[: len(good) // 2])
    with mock.patch.object(G, "verify", watched), pytest.raises(SystemExit, match="1 of 24 episodes do not read back: 7 "):
        G.main(argv)
    assert seen == [False] and not info.exists() and not (out / G.STAGED).exists() and not G.part_path(out, 7).exists() and G.part_path(out, 6).exists()
    with pytest.raises(FileNotFoundError):
        lerobot_io.LeRobotSet(out)
    with mock.patch.object(pack_v2, "manifest_rows", return_value=[dict(set="set", robot="so101")]):
        src = mock.Mock(kind="community", raw_from="", embodiment="so101")
        src.name = ""
        assert pack_v2.set_roots(src, tmp_path) == []
        with mock.patch.object(G, "verify", watched):
            assert G.main(argv)["made"] == 1                                                     # not "finished already"
        assert pack_v2.set_roots(src, tmp_path) == [("set", tmp_path / "set", "so101")]
    assert seen == [False, False] and info.exists() and not (out / G.STAGED).exists() and G.verify(out)["episodes"] == 24
    assert json.loads(info.read_text()) == json.loads((made[0] / "meta" / "info.json").read_text())


@parametrize("error", [SystemExit("bad"), RuntimeError("bad"), KeyboardInterrupt()])
def test_any_failed_verify_gets_no_info(made, tmp_path, error):
    info = unfinished(made, tmp_path / "set")
    with mock.patch.object(G, "verify", side_effect=error), pytest.raises(type(error)):
        G.main(["--out", str(tmp_path / "set"), *ARGS])
    assert not info.exists() and not (tmp_path / "set" / G.STAGED).exists()


@mujoco_test
def test_poor_check_gets_no_info(tmp_path):
    argv = ["--out", str(tmp_path / "c"), "--check", "2"]
    with mock.patch.object(G, "rates", return_value=dict(all=dict(kept=2, tries=4, success=0.5))), pytest.raises(SystemExit, match="only 50%"):
        G.main(argv)
    assert not (tmp_path / "c" / "meta" / "info.json").exists() and (tmp_path / "c" / "check.jpg").exists()
    assert G.main(argv)["made"] == 0 and (tmp_path / "c" / "meta" / "info.json").exists()


def test_one_run_at_a_time(made, tmp_path):
    """A second run on the folder stops at once and changes nothing, in this process and in another; the lock goes when its holder ends."""
    out = tmp_path / "set"
    info = unfinished(made, out)
    argv = ["--out", str(out), *ARGS]
    with G.locked(out):
        with pytest.raises(SystemExit, match="another sim_gen.py"):
            G.main(argv)
        r = subprocess.run([sys.executable, str(HERE / "sim_gen.py"), *argv], capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and "another sim_gen.py" in r.stderr and not info.exists()
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl, sys, time; f = open(sys.argv[1], 'a'); fcntl.flock(f, fcntl.LOCK_EX); print(1, flush=True); time.sleep(60)",
                               str(out / G.LOCK)], stdout=subprocess.PIPE)
    holder.stdout.readline()
    with pytest.raises(SystemExit, match="another sim_gen.py"):
        G.main(argv)
    holder.kill(), holder.wait(), holder.stdout.close()
    assert G.main(argv)["made"] == 0 and info.exists()
    with open(out / G.LOCK) as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)                                              # free again
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "a.txt").write_text("x")
    with pytest.raises(SystemExit, match="not from this program"):
        G.main(["--out", str(tmp_path / "mine")])
    assert [x.name for x in (tmp_path / "mine").iterdir()] == ["a.txt"]                            # not even a lock is left in a folder of something else


def test_layout_gap():
    """Two runs --layout-start 25 x episodes apart share no layout, however many tries fail; the help says so."""
    last = lambda start, n: start + (n - 1) + (G.TRIES - 1) * n
    assert G.TRIES == 25 and last(1000, 2400) == 60999 and "61000" in G.__doc__ and "25 x --episodes apart" in G.__doc__
    r = subprocess.run([sys.executable, str(HERE / "sim_gen.py"), "--help"], capture_output=True, text=True)
    assert "25 x --episodes apart" in " ".join(r.stdout.split())


def test_failed_episodes_are_left_out(tmp_path):
    """A failed try moves on by --episodes layouts, which no other episode uses, and is counted."""
    job, tried = dict(episode=3, task="cube_in_bowl", pinned=True, view="front", noisy=False), []
    pic = np.zeros((256, 256, 3), np.uint8)
    pic[:128] = 200

    def play(job, lid, seed, assets=None):
        tried.append(lid)
        return dict(state=[np.zeros(6)] * 4, action=[np.zeros(6)] * 4, front=[pic] * 4, wrist=[pic] * 4, success=len(tried) == 3, text="x", said=dict(episode=3, layout=lid))
    with mock.patch.object(G, "play", play):
        said = G.make(job, str(tmp_path), 10, 1000, 0)
        assert tried == [1003, 1013, 1023] and said["layout"] == 1023 and said["failed_layouts"] == [1003, 1013] and said["wrist_black"] == 0.5
        assert json.loads(G.part_path(tmp_path, 3).read_text())["said"] == said
        tried[:] = [0] * 5
        with pytest.raises(RuntimeError, match="failed on 25 layouts"):
            G.make(job, str(tmp_path / "b"), 10, 1000, 0)
        assert not (tmp_path / "b").exists()
    kind = dict(task="cube_in_bowl", noisy=False)
    r = G.rates([dict(kind, pinned=True, failed_layouts=[1, 2]), dict(kind, pinned=False, failed_layouts=[])])
    assert r["all"] == dict(kept=2, tries=4, success=0.5) and r["drawn"]["success"] == 1 and "pushed" not in r


@mujoco_test
def test_check_mode(tmp_path):
    stats = G.main(["--out", str(tmp_path / "c"), "--check", "4"])
    assert stats["success"]["pinned"]["kept"] == stats["success"]["drawn"]["kept"] == 2 and (tmp_path / "c" / "check.jpg").stat().st_size > 20_000


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
