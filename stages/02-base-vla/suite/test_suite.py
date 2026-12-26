# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.14.1", "torchvision==0.29.1", "transformers==4.57.6", "numpy==2.5.5", "pyarrow==26.0.1",
#                 "pillow==13.0.0", "scipy==1.18.1"]
# ///
"""Laptop tests of the suite (about three minutes; no simulator, random tiny weights):

  uv run stages/02-base-vla/suite/test_suite.py --model-dir <v2 checkout>/stages/02-base-vla \\
      --stores <folder with fractal/, droid/ and yam_abc/ meta> --stats <Bridge's stats.json>
  uv run stages/02-base-vla/suite/test_suite.py --model-dir <v2 checkout>/stages/02-base-vla --made-up    # small made-up stores
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suite_common as C  # noqa: E402
import freeze  # noqa: E402


def test_frozen():
    assert freeze.text(freeze.build()) == (HERE / "episodes.json").read_text(), "episodes.json changed"
    n = {}
    for e in freeze.build()["episodes"]:
        n[e["robot"]] = n.get(e["robot"], 0) + 1
    assert all(v >= 200 for v in n.values()), n
    print("frozen episodes:", n)


def test_past():
    p = C.PastFrames(3.0, side=2)
    for k in range(20):
        p.add(np.full((2, 2, 3), k, np.uint8))
        im, ok = p.get()
        want = [k - 15, k - 12, k - 9, k - 6, k - 3]
        assert ok.tolist() == [w >= 0 for w in want]
        assert [int(i[0, 0, 0]) for i in im] == [max(w, 0) for w in want]


def test_noise():
    a = C.noise("yam", "t", "0", 0, 0, 14)
    assert a.shape == (8, 14) and np.array_equal(a, C.noise("yam", "t", "0", 0, 0, 14))
    assert not np.array_equal(a, C.noise("yam", "t", "0", 0, 1, 14))


def test_wrist():
    l, r = np.zeros((10, 20, 3), np.uint8), np.full((10, 20, 3), 255, np.uint8)
    w = C.wrist_pictures([l, r])
    assert list(w) == ["wrist_left_image", "wrist_right_image"] and all(x.shape == (256, 256, 3) for x in w.values())
    assert w["wrist_left_image"].max() == 0 and w["wrist_right_image"].min() == 255
    assert list(C.wrist_pictures([l])) == ["wrist_image"] and C.wrist_pictures([]) == {}
    raw = C.wrist_pictures([l, r], how="raw")               # the reference models make their own pictures
    assert np.array_equal(raw["wrist_left_image"], l) and np.array_equal(raw["wrist_right_image"], r)
    try:
        C.wrist_pictures([l, l, r])
        raise AssertionError("three wrist views were taken")
    except ValueError:
        pass


def settings(a, v2=True, **kw):
    n = argparse.Namespace(ckpt=None, random="qwen3", tiny=True, v2=v2, ema=False, model_dir=a.model_dir, stores=a.stores,
                           stats=a.stats, data_root=None, robots=None, tags="split", quality=0.0, reasoning="off",
                           flow_steps=4, device="cpu", precision="fp32", so100_arm=None, allow_mismatch=False)
    vars(n).update(kw)
    return n


def test_settings(a):
    """Every robot is served with the checkpoint's clips, action scale and tags: they reach each normaliser, a server that would scale a robot
    otherwise does not start, nor one with other tags than the checkpoint's; the defaults are split tags and quality 0."""
    import suite_server as S
    sys.path.insert(0, a.model_dir)
    import sim_server as SS

    def refused(*words, **kw):
        try:
            S.SuitePolicy(settings(a, **kw))
        except SystemExit as e:
            assert all(w in str(e) for w in words), e
        else:
            raise AssertionError(f"not refused: {words}")
    was, load, norm = dict(SS.RANDOM_V2), SS.load_model, SS.RobotNorm
    try:
        SS.RANDOM_V2.update(state_clip=4.0, action_clip=3.0)             # neither is the loader's default (5 and 2)
        p = S.SuitePolicy(settings(a))
        assert set(p.norms) == set(C.robots())
        for n, (x, mask, _) in p.norms.items():
            inner = getattr(x, "n", x)
            assert (inner.state_clip, inner.action_clip) == (4.0, 3.0), n
            assert abs(np.abs(x.state7(np.full(len(mask), 1e6, np.float32))[:6]).max() - 4.0) < 1e-6, n      # the gripper has its own range
        if "action_scale" in was:                                        # a model folder from 26 December on
            back = {}
            for how in ("symmetric", "range"):
                SS.RANDOM_V2.update(action_scale=how)
                p = S.SuitePolicy(settings(a))
                for n, (x, mask, _) in p.norms.items():
                    inner, st, z = getattr(x, "n", x), np.full(len(mask), 1.0, np.float32), np.zeros((8, len(mask)), np.float32)
                    assert inner.action_scale == how, n
                    raw = x.action_inverse(z, st) if isinstance(x, norm) else x.action_inverse(z)
                    if getattr(inner, "rel", None) is not None:
                        raw = raw - st                                   # the target minus the state
                    back[n, how] = np.abs(raw[:, [k for k in range(len(mask)) if k % 7 != 6]]).max()
            assert all(back[n, "symmetric"] < 1e-5 for n in p.norms), back               # the model's 0 is no movement
            assert any(back[n, "range"] > 1e-4 for n in p.norms), back
        SS.load_model = lambda args: (lambda m, i: (m, dict(i, tags="split")))(*load(args))
        p = S.SuitePolicy(settings(a))
        assert {n: x["tag"] for n, x in p.info["robots"].items()} == {n: t["split_tag"] for n, t in C.robots().items()}
        refused("--tags split", tags="plain")

        class Deaf(norm):                                                # takes the clips and does not use them
            def __init__(self, store, key=None, **kw):
                super().__init__(store, key)
        SS.RobotNorm = Deaf
        refused("state_clip", "the checkpoint's is 4.0")
    finally:
        SS.RANDOM_V2.clear(), SS.RANDOM_V2.update(was)
        SS.load_model, SS.RobotNorm = load, norm
    # a checkpoint trained with both wrist views in one picture is not served, nor any through a model folder of that time
    import torch
    import v2 as W
    m, i = load(argparse.Namespace(random="qwen3", tiny=True, v2=True, ema=False))
    args = dict(was, lm=i["lm"], stage="2b", tiny=True, wrist=1, projector=None)
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "old.pt"
        torch.save(dict(model=m.state_dict(), args=args, step=1), ck)
        refused("wrist layout 1", ckpt=str(ck), random=None)
        torch.save(dict(model=m.state_dict(), args=dict(args, wrist_layout=W.WRIST_LAYOUT), step=1), ck)
        assert S.SuitePolicy(settings(a, ckpt=str(ck), random=None)).wrist
        keep, W.WRIST_LAYOUT, W.wrist_layout_problem = (W.WRIST_LAYOUT, W.wrist_layout_problem), 1, lambda saved: ""
        try:
            refused("this server sends layout 2", ckpt=str(ck), random=None)
        finally:
            W.WRIST_LAYOUT, W.wrist_layout_problem = keep
        # the action scale is the checkpoint's; one from before the setting is range; code that does not know the setting is refused
        for extra, how in ((dict(action_scale="symmetric"), "symmetric"), (dict(action_scale="range"), "range"), ({}, "range")):
            torch.save(dict(model=m.state_dict(), args={**{k: v for k, v in args.items() if k != "action_scale"}, "wrist_layout": W.WRIST_LAYOUT, **extra}, step=1), ck)
            if "action_scale" in was:
                p = S.SuitePolicy(settings(a, ckpt=str(ck), random=None))
                assert {getattr(x, "n", x).action_scale for x, _, _ in p.norms.values()} == {how}, extra
            now = SS.Normaliser

            class Before(now):                                           # the class of an older checkout
                def __init__(self, stats, state_clip=1.0, action_clip=1.0):
                    super().__init__(stats, state_clip, action_clip)
            SS.Normaliser = Before
            try:
                if how == "symmetric":
                    refused("action scale symmetric", "does not know", ckpt=str(ck), random=None)
                else:
                    S.SuitePolicy.check_scale(argparse.Namespace(SS=SS), argparse.Namespace(ckpt=str(ck), model_dir="x"))
            finally:
                SS.Normaliser = now
    seen, policy, argv = [], S.SuitePolicy, sys.argv

    class Stop(Exception):
        pass

    def take(x):
        seen.append(x)
        raise Stop
    try:
        S.SuitePolicy, sys.argv = take, ["suite_server.py", "--random", "qwen3"]
        S.main()
    except Stop:
        pass
    finally:
        S.SuitePolicy, sys.argv = policy, argv
    assert (seen[0].tags, seen[0].quality) == ("split", 0.0)
    print("settings: clips, action scale and tags from the checkpoint, others refused")


def test_so100(a):
    """An SO-100/101 that the run never saw, served with no statistics of its own (--so100-arm): a chunk of the checkpoint's one scale in
    degrees comes back as the joint targets to 1e-5 degrees, whichever way the arm counts its joints; 0 is hold still, exactly.
    An arm in percent goes by the degrees a unit that the checkpoint saved, not the code's; without them it is refused.
    So does a set of a packed store. Another scale in the environment, a checkpoint without one, and model code that does not
    know it stop the server."""
    import json
    import os
    from unittest import mock
    import torch
    import suite_server as S
    sys.path[:0] = [a.model_dir, str(Path(a.model_dir).parent / "06-v2-data")]
    import sim_server as SS
    if not hasattr(SS.Policy, "robot_norm"):
        print("SO-100: skipped, the model folder is from before 26 December's scale")
        return
    import so100_calib as K
    import test_v2_fixes as TF
    import v2 as W
    import v2_frames as VF
    from load_options import SO100_SCALE
    deg = np.array([float(x) for x in SO100_SCALE.split(",")])
    saved = hasattr(SS, "trained_degrees")                             # a model folder from before that has only its own numbers
    percent = np.array([1.25, 0.9, 1.05, 1.0, 1.7]) if saved else VF.SO100_DEGREES
    lives = lambda lo, hi, g: dict(sets=9, state=[lo, hi], gripper_state=g, gripper_action=g)
    arm = dict(new=lives([-34.0, -99, -41, 18, -60], [37.0, 41, 96, 83, 85], [1.0, 42]), old=lives([-37.0, 45, 37, 28, -56], [41.0, 189, 177, 97, 31], [0.5, 40]))

    def refused(word, **kw):
        try:
            S.SuitePolicy(settings(a, random=None, **kw))
        except SystemExit as e:
            assert word in str(e), e
        else:
            raise AssertionError(f"not refused: {word}")
    m, i = SS.load_model(argparse.Namespace(random="qwen3", tiny=True, v2=True, ema=False))
    args = dict(SS.RANDOM_V2, lm=i["lm"], stage="2b", tiny=True, wrist=SS.RANDOM_V2.get("wrist", 0), wrist_layout=W.WRIST_LAYOUT, projector=None,
                so100_relative=True, so100_scale=deg.tolist(), so100_degrees=percent.tolist(), so100_scales=dict(so100_v1={"so100_v1/a/old": deg.tolist()}), so100_arm=arm,
                so100_record=dict(sources=["so100_v1"], calib="made-up", turned={}, gripper_low_open=[]))
    worst, n = 0.0, 0
    with tempfile.TemporaryDirectory() as tmp, TF.clean_env():
        ck = Path(tmp) / "run.pt"
        save = lambda **kw: torch.save(dict(model=m.state_dict(), args={**args, **kw}, step=1), ck)
        save()
        TF.make_store(Path(tmp) / "v2", "so100_v1", [TF.episode(120, *TF.arm_rows("old", j), set_name="a/old") for j in range(3)])
        (Path(tmp) / "calib.json").write_text(json.dumps(dict(format=K.FORMAT, sets={"so100_v1/a/old": dict(verdict="keep", units="degrees", slots=[])})))
        packed = dict(store="so100_v1", stats_key="so100_v1/a/old", tag="so100", split_tag="so100", dim=7, act_steps=4, hz=5.0, resize="bicubic")
        for units in (*SS.SO100_ARMS, "packed"):
            with mock.patch.object(C, "robots", lambda all=C.robots(): dict(all, arm=packed) if units == "packed" else all), \
                    mock.patch.dict(os.environ, {"OPI_V2_SO100_CALIB": str(Path(tmp) / "calib.json")} if units == "packed" else {}):
                p = S.SuitePolicy(settings(a, ckpt=str(ck), random=None, **(dict(stores=str(Path(tmp) / "v2"), robots=["arm"]) if units == "packed" else dict(so100_arm=units))))
            names = ["arm"] if units == "packed" else ["so100", "so101"]
            assert set(p.norms) == (set(names) if units == "packed" else {*C.robots(), *names}) and all(p.info["robots"][x]["tag"] == ("so100" if x == "arm" else x) for x in names)
            new, unit = units in ("degrees", "percent"), percent if units == "percent" else np.ones(5)
            sign = np.array([1, -1 if new else 1, 1, 1, 1])
            St, Ac = TF.arm_rows("new" if new else "old", 99, alike=0.6)              # its own motion, and its own zero
            St, Ac = (np.c_[(z[:, :5] * 0.8 + [7, -4, 3, 6, -9]) / unit, z[:, 5:]].astype(np.float32) for z in (St, Ac))
            # the model's own answer, then a chunk whose targets are known
            reqs = [dict(p.example(names[k % len(names)], k), state=St[k]) for k in range(0, 110, 13)]
            for r, o in zip(reqs[:2], p.act(reqs[:2])):
                assert np.allclose(o["chunk_raw"][:, :5], r["state"][:5] + np.clip(o["chunk_norm"][:, :5], -2, 2) * deg * sign / unit, atol=1e-4), units
            want = [Ac[k: k + 8, :5] for k in range(0, 110, 13)]
            chunks = np.zeros((len(reqs), 8, p.D), np.float32)
            for c, r, w in zip(chunks, reqs, want):
                c[:, :5] = (w.astype(np.float64) - r["state"][:5]) * unit * sign / deg
            assert np.abs(chunks).max() < 2
            p.chunks = lambda x: torch.from_numpy(chunks)
            for o, w in zip(p.act(reqs), want):
                worst, n = max(worst, float((np.abs(o["chunk_raw"][:, :5].astype(np.float64) - w) * unit).max())), n + 1
            p.chunks = lambda x: torch.zeros(len(x), 8, p.D)
            assert all(np.array_equal(o["chunk_raw"][:, :5], np.tile(r["state"][:5], (8, 1))) for o, r in zip(p.act(reqs), reqs)), units
        assert worst < 1e-5, worst
        kw = dict(ckpt=str(ck), so100_arm="degrees", robots=["so101"])
        for env in (dict(OPI_V2_SO100_SCALE="50,90,90,60,60"), dict(OPI_V2_SO100_RELATIVE="0")):
            with mock.patch.dict(os.environ, env):
                refused(next(iter(env)), **kw)
                p = S.SuitePolicy(settings(a, random=None, allow_mismatch=True, **kw))
                assert np.allclose(p.norms["so101"][0].n.rel_m, deg, rtol=1e-12), env                     # a warning, and still the checkpoint's
        with mock.patch.object(SS.Policy, "robot_norm"):
            del SS.Policy.robot_norm                                                          # an older checkout's server
            refused("cannot scale an SO-100", **kw)
        if saved:
            save(so100_degrees=None)
            refused("--so100-arm degrees", **dict(kw, so100_arm="percent"))
            assert np.allclose(S.SuitePolicy(settings(a, random=None, **kw)).norms["so101"][0].n.rel_m, deg)
        save(so100_relative=False, so100_scale=None, so100_scales={})
        refused("one scale in degrees", **kw)
    print(f"SO-100: {n} chunks of arms without statistics come back to {worst:.1e} degrees")


def made_up(a, tmp: Path):
    """Stores with made-up episodes for every robot, and Bridge's statistics, from the model checkout's own test writers."""
    sys.path[:0] = [a.model_dir, str(Path(a.model_dir).parent / "06-v2-data")]
    import smoke_data
    import test_v2_fixes as TF
    TF.make_store(tmp / "v2", "fractal", [TF.eef_episode(20, robot="google_robot", fps=3.0, step=1) for _ in range(3)])
    TF.make_store(tmp / "v2", "droid", [TF.eef_episode(20) for _ in range(3)])
    x = np.random.default_rng(0).normal(0, 20, (3, 20, 14)).astype(np.float32)
    x[:, :, [6, 13]] = np.where(np.arange(20) < 10, 90, 5)[None, :, None]
    TF.make_store(tmp / "v2", "yam_abc", [TF.episode(20, s, s, robot="yam_bimanual") for s in x])
    a.stores, a.stats = str(tmp / "v2"), str(smoke_data.make_root(tmp / "data") / "datasets" / "bridge_jpeg" / "meta" / "stats.json")


def test_batches(a, v2: bool):
    """A batch gives each request the answer it gets alone, also when robots of 7 and 14 numbers, with and
    without a wrist view, and with different numbers of past frames, share it."""
    import suite_server as S
    n = settings(a, v2)
    if v2:
        sys.path.insert(0, a.model_dir)
        import sim_server
        sim_server.RANDOM_V2["wrist"] = 1
    p = S.SuitePolicy(n)
    reqs = [p.example(r, 7 * i + j) for i, r in enumerate(p.norms) for j in range(2)]
    alone = [p.act([r])[0] for r in reqs]
    for r, x, y in zip(reqs, alone, p.act(reqs)):
        dim = C.robots()[r["robot"]]["dim"]
        assert x["chunk_raw"].shape == (8, dim) and np.isfinite(x["chunk_raw"]).all()
        d = np.abs(x["chunk_norm"] - y["chunk_norm"]).max()
        assert d < 1e-3, (r["robot"], d)
    if v2:
        y = [r for r in reqs if r["robot"] == "yam"][0]
        full = p.act([y])[0]["chunk_norm"]
        sides = ("wrist_left_image", "wrist_right_image")
        for gone in (sides[:1], sides[1:], sides):          # each view counts, and so does the side it is on
            no = p.act([{k: v for k, v in y.items() if k not in gone}])[0]["chunk_norm"]
            assert np.abs(full - no).max() > 1e-6, f"{gone} change nothing"
        turned = dict(y, wrist_left_image=y[sides[1]], wrist_right_image=y[sides[0]])
        assert np.abs(p.act([turned])[0]["chunk_norm"] - full).max() > 1e-6, "left and right are the same to the model"
        d = [r for r in reqs if r["robot"] == "franka"][0]
        for bad in (dict({k: v for k, v in y.items() if k not in sides}, wrist_image=y[sides[0]]),
                    dict({k: v for k, v in d.items() if k != "wrist_image"}, wrist_left_image=d["wrist_image"])):
            try:
                p.act([bad])
                raise AssertionError("a wrist picture of the other kind of robot was taken")
            except ValueError as e:
                assert "wrist camera" in str(e), e
        s2 = dict(y, state=y["state"] + np.where(np.arange(14) == 9, 30, 0).astype(np.float32))
        assert np.abs(p.act([s2])[0]["chunk_norm"] - full).max() > 1e-6, "the right arm's state changes nothing"
    print(f"batches {'v2' if v2 else 'v1'}: {len(reqs)} calls over {list(p.norms)} equal to one at a time")


def test_thinkers():
    """More episodes at once than the server keeps the written memory of: that of the one unused for longest goes, the others go
    on, however long ago they started. The robot's rate sets how often it thinks."""
    import types
    import torch
    import suite_server as S

    class Reasoner:
        def __init__(self, rate=5.0):
            self.rate, self.steps = rate, []

        def reason(self, step):
            return dict(role="task")

        def update(self, step, role, text):
            self.steps.append(step)
    p = S.SuitePolicy.__new__(S.SuitePolicy)
    p.W = types.SimpleNamespace(Reasoner=Reasoner, act_plan=lambda *a, **k: dict(text="", actions=torch.zeros(8, 14)))
    p.a, p.table, p.thinkers = types.SimpleNamespace(reasoning="on", flow_steps=1), C.robots(), {}
    p.vla = p.p = p.s = None
    ask = lambda e, step, robot="widowx": p.think(dict(episode=e, step=step, robot=robot), {}, None, 0.0)
    ask("first", 0), ask("google", 0, "google_robot")
    for k in range(S.MAX_THINKERS - 1):
        ask(f"e{k}", 0)
    assert len(p.thinkers) == S.MAX_THINKERS and "first" not in p.thinkers and p.thinkers["google"].rate == 3.0
    ask("google", 4, "google_robot"), ask("e0", 4)
    assert p.thinkers["google"].steps == p.thinkers["e0"].steps == [0, 4] and p.thinkers["e0"].rate == 5.0
    ask("e0", 0)
    assert p.thinkers["e0"].steps == [0]
    # a long episode that started first and is still being asked outlives any number of later ones; one left alone goes
    for k in range(3 * S.MAX_THINKERS):
        ask(f"later{k}", 0), ask("google", 8 + k, "google_robot")
    assert len(p.thinkers) == S.MAX_THINKERS and len(p.thinkers["google"].steps) == 2 + 3 * S.MAX_THINKERS
    assert "e0" not in p.thinkers and "later0" not in p.thinkers and list(p.thinkers)[-1] == "google"
    print("thinkers: the memory of the episode unused for longest goes, the rest stay")


# ---------- the report: whose score, how sure, and how broken ----------
INFO = dict(policy="open-pi", run_id="arm-a", step=4000, weights="raw", ckpt="final.pt", ckpt_bytes=1000, weights_digest="aaaa", flow_steps=4,
            precision="bf16", action_scale="symmetric", state_clip=5.0, action_clip=2.0, served_tags="split", reasoning="off", quality=0.0,
            server_code="c1", server_files={"v2.py": "1"})


def quiet(fn, *a, **k):
    """(what fn returned or the SystemExit it ended with, what it printed)"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            r = fn(*a, **k)
        except SystemExit as e:
            r = e
    return r, out.getvalue()


def command(*argv):
    """run.py with these arguments: its exit code (or message) and what it printed."""
    import run as R
    was, sys.argv = sys.argv, ["run.py", *map(str, argv)]
    try:
        e, out = quiet(R.main)
    finally:
        sys.argv = was
    return e.code, out


def folder(path: Path, won, info=None, robots=("widowx", "google_robot", "franka", "yam"), **line) -> Path:
    """A finished run without a simulator: won(episode) says which episodes succeed; line: more fields, each a value or fn(episode)."""
    import identity
    import run as R
    info = dict(INFO, robots=C.robots(), **(info or {}))
    R.claim(path, info)
    stamp = {r: identity.stamp(info, r, identity.client_files()) for r in robots}
    with (path / "episodes.jsonl").open("w") as f:
        for e in R.frozen():
            if e["robot"] in robots:
                ok = bool(won(e))
                d = dict(id=e["id"], robot=e["robot"], task=e["task"], layout=e["layout"], seed=e["seed"], success=ok, success_ever=ok, progress=float(ok),
                         progress_best=float(ok), calls=20, nonfinite_calls=0, stamp=stamp[e["robot"]], served=dict(run_id=info["run_id"], step=info["step"]))
                f.write(json.dumps({**d, **{k: v(e) if callable(v) else v for k, v in line.items()}}) + "\n")
    return path


def test_ranges(tmp: Path):
    """Wilson's range by hand; three seeds of a layout count as three draws only as far as they differ; and the range of the WidowX's
    score holds the truth about 19 times in 20 when the layout decides, where the old one, which counted every seed, held it far less."""
    import run as R
    lo, hi = R.wilson(0.5, 50)
    assert abs(lo - 0.3664) < 1e-3 and abs(hi - 0.6336) < 1e-3 and R.wilson(0.0, 50)[0] == 0 and abs(R.wilson(0.0, 50)[1] - 0.0713) < 1e-3
    rows = lambda x: [dict(layout=str(i), success=bool(v)) for i, l in enumerate(x) for v in l]
    assert R.spread(rows([[1], [0], [1], [1]])) == 4
    assert abs(R.spread(rows([[1, 1, 1], [0, 0, 0]] * 12)) - 24) < 1.5 and R.spread(rows([[1, 1, 1]] * 24)) == 24
    assert R.spread(rows([[1, 1, 0], [0, 1, 1], [1, 0, 1]] * 8)) == 72                   # the layouts are all alike
    g, eps = np.random.default_rng(0), [e for e in R.frozen() if e["robot"] == "widowx"]
    held, old, n = 0, 0, 200
    tasks = sorted({e["task"] for e in eps})
    for _ in range(n):
        s = var = var_old = 0.0
        for _t in tasks:
            hard = g.beta(0.5, 0.5, 24)                                                  # how likely each layout is to work; mean 0.5
            rs = rows((g.random((24, 3)) < hard[:, None]).tolist())
            p, k = R.mean(r["success"] for r in rs), R.spread(rs)
            s += p / 4
            q = (p * k + 1) / (k + 2)
            var += q * (1 - q) / k
            q = (p * 72 + 1) / 74
            var_old += q * (1 - q) / 72
        held += abs(s - 0.5) < 1.96 * var ** 0.5 / 4
        old += abs(s - 0.5) < 1.96 * var_old ** 0.5 / 4
    assert held / n >= 0.9 > 0.88 > old / n, (held / n, old / n)
    rep = R.report(folder(tmp / "r", lambda e: sum(e["layout"].encode()) % 2 == 0))
    t = rep["robots"]["widowx"]["tasks"]["stack_cube"]
    assert t["low"] < t["success"] < t["high"] and t["high"] - t["low"] > 0.35 and rep["score"] is not None       # 24 layouts, not 72 episodes
    print(f"ranges: the WidowX's holds the truth in {100 * held / n:.0f}% of made-up runs, counting every seed {100 * old / n:.0f}%")


def test_compare(tmp: Path):
    """Two runs on the same list are compared episode by episode: a gain that is inside both scores' own ranges is told apart, equal
    runs say so, a run without a score gives no difference, and success at any time stands beside the last step."""
    import run as R
    eps = {e["id"]: i for i, e in enumerate(R.frozen())}
    base = lambda e: eps[e["id"]] % 2 == 0
    a, same = folder(tmp / "a", base), folder(tmp / "same", base, dict(run_id="arm-b"))
    better = folder(tmp / "better", lambda e: base(e) or (e["robot"] == "yam" and eps[e["id"]] % 10 == 1), dict(run_id="arm-c"))
    noisy = folder(tmp / "noisy", lambda e: (eps[e["id"]] * 7919) % 101 < 50, dict(run_id="arm-d"))
    part = folder(tmp / "part", base, dict(run_id="arm-e"), robots=("yam",), success_ever=True)
    (d_same, d_better, d_noisy, d_part), reps = quiet(R.compare, [a, same, better, noisy, part])[0]
    assert not any(r["nonfinite"] or r["missing"] for r in reps) and all(d_same[r] == dict(diff=0, changed=0, low=0, high=0, p=1.0) for r in R.ROBOTS) and d_same["average"]["diff"] == 0
    y = d_better["yam"]
    ra, rb = (R.report(x)["robots"]["yam"] for x in (a, better))
    assert abs(y["diff"] - 0.10) < 0.011 and y["changed"] == 20 and 0 < y["low"] < y["diff"] < y["high"], y
    assert rb["score"] - ra["score"] < ra["plus_minus"] + rb["plus_minus"]                   # by the two scores alone it is not a difference
    assert d_better["average"]["low"] > 0 and d_better["widowx"]["changed"] == 0
    assert all(d_noisy[r]["low"] < 0 < d_noisy[r]["high"] for r in R.ROBOTS), d_noisy
    assert set(d_part) == {"run", "against", "yam"}
    code, out = command("compare", a, better, part)
    assert code == 0 and "better minus a" in out and "95% range" in out and "no difference: one of the two has no score" in out, out
    assert "+-" in out and "at any time" in out and "yam 100.0" in out.split("part  ")[1], out
    # few changes, all one way: the redrawn range excludes 0 from the first, the sign-flip test only from the sixth
    for n, p, word in ((1, 1.0, "too few changes to tell (p 1.00)"), (4, 0.125, "too few changes to tell (p 0.12)"), (6, 0.03125, "")):
        yam = [e["id"] for e in R.frozen() if e["robot"] == "yam" and not base(e)][:n]
        d = R.difference(R.results(a), {k: dict(r, success=r["success"] or k in yam) for k, r in R.results(a).items()}, "yam")
        assert d["changed"] == n and abs(d["p"] - p) < 1e-9 and R.verdict(d) == (f": {word}" if word else "") and (n < 4 or d["low"] > 0), (n, d["p"], d["low"])
    seeds = [e["id"] for e in R.frozen() if e["robot"] == "widowx" and not e.get("extra")][:3]                # one layout: one seed up, one down
    one, two = ({k: dict(r, success=(k == seeds[i]) if k in seeds else r["success"]) for k, r in R.results(a).items()} for i in (0, 1))
    assert R.verdict(R.difference(one, two, "widowx")) == ": too few changes to tell (p 1.00)" and R.verdict(R.difference(one, one, "widowx")) == ": the same result everywhere"
    assert d_better["yam"]["p"] < 0.05 and d_better["average"]["p"] < 0.05 and d_noisy["average"]["p"] > 0.05 and R.flips([1.0] * 8 + [-1.0] * 8) == 1.0
    # the redrawn range against the one by formula, for one seed a layout
    v = [int(rb_ok) - int(ra_ok) for ra_ok, rb_ok in zip(*([r["success"] for r in R.results(x).values() if r["robot"] == "yam"] for x in (a, better)))]
    by_hand = 1.96 * np.sqrt(sum(np.var(v[i:i + 50]) / 50 for i in range(0, 200, 50))) / 4
    assert abs((y["high"] - y["low"]) / 2 - by_hand) < 0.2 * by_hand, (y, by_hand)
    print("compare: paired differences with their ranges")


def test_broken(tmp: Path):
    """A broken call used to be a number in report.json that nobody printed. One is a warning at the top, in its task's line and at the
    end, and exit code 4 (2 is a mistyped command); more than one call in a thousand and the robot has no score, nor has the suite."""
    import run as R
    first = next(e["id"] for e in R.frozen() if e["robot"] == "yam")
    one = folder(tmp / "one", lambda e: True, nonfinite_calls=lambda e: int(e["id"] == first))
    many = folder(tmp / "many", lambda e: True, dict(run_id="arm-b"), nonfinite_calls=lambda e: 2 * (e["robot"] == "yam"))
    desk = folder(tmp / "desk", lambda e: True, dict(run_id="arm-c"), nonfinite_calls=lambda e: int(e["task"] == "desk"))
    clean = folder(tmp / "clean", lambda e: True, dict(run_id="arm-d"))
    code, out = command("report", "--out", one)
    assert code == R.BROKEN == 4 and out.count("1 BROKEN CALLS") == 2 and "yam/handover 1 of 1,000 in 1 episodes" in out and "BROKEN CALLS 1 of 1,000" in out, out
    assert R.report(one)["robots"]["yam"]["score"] == 1.0
    code, out = command("report", "--out", many)
    rep = R.report(many)
    assert code == 4 and "yam: NO SCORE, 400 of 4,000 calls broken" in out and "four-robot average: not yet" in out, out
    assert rep["score"] is None and rep["robots"]["yam"]["score"] is None and rep["robots"]["franka"]["score"] == 1.0 and rep["nonfinite"] == 400
    assert command("report", "--out", desk)[0] == 4 and "franka/desk" in command("report", "--out", desk)[1]        # beside the score, not silent
    code, out = command("compare", clean, many)
    assert code == 4 and "WARNING many: 400 BROKEN CALLS" in out and "400 of 4,000 calls broken" in out, out
    code, out = command("report", "--out", clean)
    assert code == 0 and "BROKEN" not in out and "WARNING" not in out, out
    # cut reasoning texts and robots the run never saw are said too
    cut = folder(tmp / "cut", lambda e: True, dict(run_id="arm-e", not_trained=["franka"]), texts_written=20, texts_cut=3)
    code, out = command("report", "--out", cut)
    assert code == 0 and "2,802 of 18,680 reasoning texts" in out and "did not train on franka" in out, out
    print("broken calls: said at the top, in the line and at the end; no score above one in a thousand")


STAND_IN = """import os, sys, types
sys.path.insert(0, {here!r})
import numpy as np
import worker
class Sim:
    ROBOT, HZ, limit = "yam", 5.0, 8
    def reset(self, ep):
        if os.environ.get("OPI_STAND_IN_FAILS", "-") in ep["id"]:
            raise RuntimeError("made to fail")
        self.last = 0.0
        return dict(image=np.zeros((8, 8, 3), np.uint8), wrist=[np.zeros((8, 8, 3), np.uint8)] * 2, state=np.zeros(14, np.float32))
    def instruction(self): return "put the mug on the rack"
    def apply(self, row, first):
        self.last = float(row[0])
        return dict(image=np.zeros((8, 8, 3), np.uint8), wrist=[np.zeros((8, 8, 3), np.uint8)] * 2, state=np.zeros(14, np.float32)), False, {{}}
    def success(self): return self.last > 0
    def progress(self): return float(self.last > 0), {{}}
sys.modules["stand_in_sim"] = types.SimpleNamespace(Sim=Sim)
worker.MODULES["yam"] = "stand_in_sim"
worker.main()
"""


def stand_in(tmp: Path, suite: Path = HERE):
    """A policy server that can turn into another model (served: its /info; become), and go(*arguments) -> (exit code or message, what it
    printed), which runs run.py with one YAM simulator that succeeds when the model says so. state: good (the chunk), after (calls, good,
    /info: another server takes the address then), during (a function, called once inside the next call), slow (seconds a call), bad (broken
    numbers a call). suite: another copy of this folder, run as a process of its own."""
    import socket
    import threading
    import time
    import serving
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    served, state = {}, dict(good=1.0, after=None, during=None, calls=0, slow=0.0, bad=0, url=f"http://127.0.0.1:{port}")

    def become(good, **kw):
        served.clear()
        served.update(dict(INFO, robots={r: dict(t, act_steps=8) for r, t in C.robots().items() if r == "yam"}), **kw)
        state.update(good=good)

    def act(reqs):
        state["calls"] += len(reqs)
        time.sleep(state["slow"])
        if state["during"] is not None:
            fn, state["during"] = state["during"], None
            fn()
        if state["after"] is not None and state["calls"] >= state["after"][0]:
            (_, good, kw), state["after"] = state["after"], None
            become(good, **kw)
        return [dict(chunk_raw=np.full((8, 14), state["good"], np.float32), chunk_norm=np.zeros((8, 14), np.float32), nonfinite=np.int32(state["bad"])) for _ in reqs]
    become(1.0)
    threading.Thread(target=serving.serve, args=(act, served, "127.0.0.1", port), kwargs=dict(wait_ms=0.0), daemon=True).start()
    (tmp / "stand_in.py").write_text(STAND_IN.format(here=str(suite)))
    python = tmp / "python"
    python.write_text(f'#!/bin/sh\nshift\nexec "{sys.executable}" "{tmp / "stand_in.py"}" "$@"\n')
    python.chmod(0o755)
    (tmp / "envs.json").write_text(json.dumps(dict(yam=dict(python=str(python), workers=2))))
    C.Policy(state["url"])

    def go(*more, to=tmp / "run"):
        argv = ["go", "--server", state["url"], "--out", to, "--envs", tmp / "envs.json", *more]
        if suite == HERE:
            return command(*argv)
        p = subprocess.run([sys.executable, suite / "run.py", *map(str, argv)], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    return served, state, become, go


def test_one_folder_one_model(tmp: Path):
    """The two arms of an A/B test: the same step, both raw, both a file called final.pt. run.py compared no more than that, so arm B
    pointed at arm A's folder found every episode done and printed A's score as B's. Run through run.py, worker.py and HTTP with a
    simulator that always succeeds for arm A and never for arm B."""
    import identity
    import run as R
    served, state, become, go = stand_in(tmp)
    out = tmp / "run"
    score = lambda x: R.report(x)["robots"]["yam"]["score"]

    code, said = go("--tasks", "handover")                                           # arm A, first a part
    assert code == 0 and "NO SCORE, incomplete: 50 episodes" in said, said
    code, said = go()                                                                # the same model goes on where it stopped
    assert code == 0 and "150 episodes to do" in said and score(out) == 1.0, said
    keep = (out / "episodes.jsonl").read_bytes()
    line = json.loads(keep.splitlines()[0])
    assert len(keep.splitlines()) == 200 and line["stamp"] == identity.stamp(served, "yam", identity.client_files()) and line["served"]["run_id"] == "arm-a"
    assert json.loads((out / "report.json").read_text())["policy"]["weights_digest"] == "aaaa"

    other = dict(run_id="arm-b", weights_digest="bbbb")
    become(0.0, **other)
    before = ("policy", "step", "weights", "ckpt", "reasoning", "quality")           # all that was compared until this fix
    assert {k: served[k] for k in before} == {k: json.loads((out / "run.json").read_text())["info"][k] for k in before}
    code, said = go()
    assert "run_id: arm-a there, arm-b here" in str(code) and "weights_digest" in str(code) and "--force" in str(code) and "100.0" not in said, (code, said)
    assert (out / "episodes.jsonl").read_bytes() == keep
    for kw, word in ((dict(flow_steps=10), "flow_steps: 4 there, 10 here"), (dict(weights="EMA (0.999)"), "weights: raw there"), (dict(weights_digest="cccc"), "weights_digest"),
                     (dict(robots={"yam": dict(C.robots()["yam"], act_steps=4)}), "yam act_steps: 8 there, 4 here")):
        become(0.0)
        served.update(kw)                                                            # one thing at a time: other flow steps, the EMA, a retrained file, a shorter chunk
        code, said = go()
        assert word in str(code) and "100.0" not in said, (kw, code)
    become(0.0, **other)
    code, said = go("--force")                                                       # A's episodes are set aside, not deleted and not counted
    aside = [d for d in out.iterdir() if d.name.startswith("old-")]
    assert code == 0 and "200 episodes to do" in said and score(out) == 0.0 and len(aside) == 1 and score(aside[0]) == 1.0, said
    assert (aside[0] / "episodes.jsonl").read_bytes() == keep

    # another model takes the server's address in the middle of a run: the episode is not kept, and the run stops
    become(1.0)
    state.update(calls=0, after=(31, 0.0, other))
    code, said = go(to=tmp / "swap")
    lines = [json.loads(x) for x in (tmp / "swap" / "episodes.jsonl").read_text().splitlines()]
    assert "serves another model or other code now (step 4000 of arm-b)" in str(code) and "not kept" in str(code) and 0 < len(lines) <= 30 and all(x["success"] for x in lines), (code, len(lines))
    assert {x["stamp"] for x in lines} == {identity.stamp(dict(INFO, robots=dict(yam=dict(C.robots()["yam"], act_steps=8))), "yam", identity.client_files())}
    # lines of two models in one folder (copied by hand): no report
    mixed = tmp / "mixed"
    shutil.copytree(out, mixed, ignore=shutil.ignore_patterns("old-*", "traj", "clips"))
    rows = R.results(out)
    rows.update(list(R.results(aside[0]).items())[:3])
    (mixed / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows.values()))
    code, said = command("report", "--out", mixed)
    assert "3 of 200 episodes were not played by the model in run.json" in str(code) and "arm-a" in str(code), code
    # a folder from before: it can be read, with a warning, and not be continued
    old = tmp / "old"
    old.mkdir()
    (old / "episodes.jsonl").write_bytes(keep)
    (old / "run.json").write_text(json.dumps(dict(info={k: INFO[k] for k in before}, episodes_sha256=freeze.digest(), robots=served["robots"], started="x")))
    code, said = command("report", "--out", old)
    assert code == 0 and "does not say which run" in said, said
    become(1.0)
    assert "does not name the run" in str(go(to=old)[0])
    (old / "run.json").unlink()
    assert "nobody knows whose" in str(go(to=old)[0])
    # a folder whose only run never finished an episode holds nothing to protect
    empty = tmp / "empty"
    quiet(R.claim, empty, dict(served, run_id="crashed"))
    R.claim(empty, dict(served))
    assert json.loads((empty / "run.json").read_text())["info"]["run_id"] == "arm-a"
    # two servers with other robots, the same model: one folder
    R.claim(empty, dict(served, robots={"franka": C.robots()["franka"]}))
    assert "franka" in json.loads((empty / "run.json").read_text())["robots"]
    print("one folder, one model: arm B is refused in arm A's folder; --force sets A aside; a swapped server stops the run")


def test_one_code(tmp: Path):
    """The same weights behind other code are another policy. A bug fixed in the server or in the episode loop halfway used to give one
    normal-looking score out of two policies. Now go refuses and names the files; a change in another robot's simulator does not matter;
    --force-code goes on, keeps both versions and says so in every report. Run from a copy of the suite whose files are then edited."""
    import identity
    import run as R
    suite, out = tmp / "suite", tmp / "run"
    shutil.copytree(HERE, suite, ignore=shutil.ignore_patterns("__pycache__"))
    served, state, become, go = stand_in(tmp, suite)
    edit = lambda f: (suite / f).open("a").write("\n# a bug fixed\n")
    lines = lambda: [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines()]
    kept = lambda: json.loads((out / "run.json").read_text())
    assert go("--tasks", "handover")[0] == 0 and len(lines()) == 50

    become(0.0, server_code="c2", server_files={"v2.py": "2", "batches.py": "9"})          # the server's code
    code, said = go()
    assert code == 1 and "played by other code" in said and "the server's batches.py, v2.py (c1 there, c2 here)" in said and "--force-code" in said, said
    become(1.0)
    edit("sim_franka.py")                                                                  # no Franka episode here
    code, said = go("--tasks", "handover")
    assert code == 0 and "VERSIONS" not in said and len(kept()["code"]) == 1 and len(lines()) == 50, said
    edit("suite_common.py")                                                                # the client's code
    code, said = go()
    assert code == 1 and "the client's suite_common.py\n" in said and "server's" not in said, said
    # a worker that starts after the edit (the next robot of a running go) stops too, and writes nothing
    p = subprocess.run([tmp / "python", "x", "--robot", "yam", "--server", state["url"], "--out", out, "--tasks", "mug"], capture_output=True, text=True)
    assert p.returncode == 3 and "names another model or other code" in p.stdout and len(lines()) == 50, p
    become(1.0, run_id="arm-b")                                                            # --force-code is for the code alone
    assert go("--force-code")[0] == 1 and len(lines()) == 50
    become(1.0)
    code, said = go("--force-code", "--tasks", "handover", "mug")
    assert code == 0 and "2 VERSIONS OF THE CODE" in said and "yam 50 episodes; then changed the client's suite_common.py" in said, said
    assert len(kept()["code"]) == 2 and len({x["stamp"] for x in lines()}) == 2 and len(lines()) == 100
    code, said = go()                                                                      # no change since: no flag needed, and the warning stays
    p = subprocess.run([sys.executable, suite / "run.py", "report", "--out", out, "--json"], capture_output=True, text=True)
    rep = json.loads(p.stdout)
    assert code == 0 and "2 VERSIONS OF THE CODE" in said and rep["code"]["episodes"] == [{"yam": 50}, {"yam": 150}] and rep["robots"]["yam"]["score"] == 1.0, (code, said)
    # two runs that are compared may differ in code: a note, no more
    a, b = folder(tmp / "a", lambda e: True), folder(tmp / "b", lambda e: True, dict(run_id="arm-b", server_code="c2", server_files={"v2.py": "2"}))
    code, said = command("compare", a, b)
    assert code == 0 and "note: the two were played by other code: the server's v2.py" in said, said
    # what is hashed is there, and the server says it
    names = {Path(f).name for f in identity.SUITE_FILES + identity.MODEL_FILES}
    assert {"vla.py", "v2.py", "sim_server.py", "v2_frames.py", "suite_server.py"} <= names
    import worker
    assert set(identity.ROBOT_FILES) == set(worker.MODULES) and all(f"{m}.py" in identity.ROBOT_FILES[r] for r, m in worker.MODULES.items())
    print("one folder, one code: an edit is refused by file name; --force-code keeps both versions apart")


def test_one_run_at_a_time(tmp: Path):
    """Two runs on one new folder used to spoil it, which showed only in the report at the end. Now the second is refused while the first
    lives, also with --force. The lock of a dead run is taken over, by one run only. Should two still meet, a worker reads run.json again
    before every line and stops when the folder is no longer its model's."""
    import signal
    import socket
    import threading
    import time
    import run as R
    served, state, become, go = stand_in(tmp)
    out, lock = tmp / "run", tmp / "run" / "run.lock"
    lines = lambda x=out: [json.loads(d) for d in (x / "episodes.jsonl").read_text().splitlines()]
    with R.Hold(out_(out), served):
        there = json.loads(lock.read_text())
        assert there["host"] == socket.gethostname() and there["pid"] == os.getpid() and there["run_id"] == "arm-a" and there["stamp"]
        for more in ((), ("--force",)):
            code, said = go(*more)
            assert "is in use" in str(code) and str(os.getpid()) in str(code) and str(lock) in str(code) and [f.name for f in out.iterdir()] == ["run.lock"], code
    assert not lock.exists()
    gone = subprocess.Popen(["true"])
    gone.wait()
    hold = lambda age=0.0, **kw: (lock.write_text(json.dumps({**there, **kw})), os.utime(lock, (time.time() - age,) * 2))
    hold(pid=gone.pid)                                                                     # killed on this machine: at once
    code, said = go("--tasks", "handover")
    assert code == 0 and "took over" in said and not lock.exists() and len(lines()) == 50, (code, said)
    hold(host="another", machine="another", age=60)                                                           # on another machine: by the clock
    assert "is in use" in str(go()[0])
    hold(host="another", machine="another", age=600)
    assert go("--tasks", "mug")[0] == 0 and len(lines()) == 100
    lock.write_text("")                                                                    # its writer died, or is very slow
    assert "is in use" in str(go()[0])
    os.utime(lock, (time.time() - 600,) * 2)
    assert go("--tasks", "mug")[0] == 0 and not lock.exists()
    # eight runs find the same dead lock, or none: one gets it
    for k in range(60):
        hold(pid=gone.pid) if k % 3 else lock.unlink(missing_ok=True)
        won, lost, begin = [], [], threading.Barrier(8)

        def take():
            h = R.Hold(out, served)
            begin.wait()
            try:
                won.append(h.__enter__())
            except SystemExit as e:
                lost.append(str(e))
        ts = [threading.Thread(target=take) for _ in range(8)]
        quiet(lambda: ([t.start() for t in ts], [t.join() for t in ts]))
        assert len(won) == 1 and len(lost) == 7 and json.loads(lock.read_text())["token"] == won[0].me["token"], (k, won, lost)
        assert all("is in use" in x and str(os.getpid()) in x for x in lost), lost
        won[0].__exit__()
        assert not lock.exists() and not [f for f in out.iterdir() if f.name.startswith(".")]
    beat, R.Hold.BEAT = R.Hold.BEAT, 0.05
    try:
        with R.Hold(out, served) as h:
            old = lock.stat().st_mtime
            time.sleep(0.3)
            assert lock.stat().st_mtime > old and not h.lost
            lock.unlink()
            time.sleep(0.3)
            assert h.lost
    finally:
        R.Hold.BEAT = beat

    # the audit's case without a lock: arm B claims the folder inside arm A's first episode. A writes nothing into it
    other = tmp / "other"
    hers = dict(served, run_id="arm-b", weights_digest="bbbb")
    state.update(during=lambda: quiet(R.claim, other, hers))
    code, said = go(to=other)
    assert "names another model or other code (step 4000 of arm-b)" in str(code) and not (other / "episodes.jsonl").exists(), code
    # the folder set aside under it
    state.update(during=lambda: quiet(R.set_aside, other))
    become(1.0, run_id="arm-b", weights_digest="bbbb")
    code, said = go(to=other)
    assert "run.json is gone" in str(code) and not (other / "episodes.jsonl").exists(), code
    # another model's line in the folder: go and a worker stop before they play anything
    become(1.0)
    state["calls"] = 0
    with (out / "episodes.jsonl").open("a") as f:
        f.write(json.dumps(dict(lines()[0], id=next(e["id"] for e in R.frozen() if e["task"] == "rack"), stamp="another", served=dict(run_id="arm-x", step=7))) + "\n")
    assert "1 of 101 episodes were not played by the model in run.json" in str(go()[0]) and "step 7 of arm-x" in str(go()[0])
    p = subprocess.run([tmp / "python", "x", "--robot", "yam", "--server", state["url"], "--out", out], capture_output=True, text=True)
    assert p.returncode == 3 and "1 episodes in" in p.stdout and state["calls"] == 0 and len(lines()) == 101, p

    # a SIGTERM (a job's time limit) ends the workers and frees the folder
    state.update(slow=0.2)
    suite = tmp / "suite"
    shutil.copytree(HERE, suite, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp / "stand_in.py").write_text(STAND_IN.format(here=str(suite)))
    last = tmp / "last"
    p = subprocess.Popen([sys.executable, suite / "run.py", "go", "--server", state["url"], "--out", last, "--envs", tmp / "envs.json"], stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    while not (last / "episodes.jsonl").exists() and time.time() - t0 < 60:
        time.sleep(0.05)
    assert (last / "run.lock").exists()
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=30)
    n = len(lines(last))
    time.sleep(0.8)
    assert p.returncode == 143 and not (last / "run.lock").exists() and len(lines(last)) == n < 200, (p.returncode, n)
    assert not [f for f in last.iterdir() if f.name.startswith(".")]
    print("one run at a time: a second is refused, a dead one's folder is taken over, a stray worker writes nothing")


def out_(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def test_exit_codes(tmp: Path):
    """0 done, 4 done with broken calls, 5 episodes missing (of those asked for), 2 only for a wrong command line. A robot that this server
    does not serve keeps its "not trained on" warning."""
    import run as R
    served, state, become, go = stand_in(tmp)
    out = tmp / "run"
    assert go("--tasks", "handover")[0] == 0
    state.update(bad=3)
    code, said = go("--tasks", "handover", "mug")
    assert code == R.BROKEN == 4 and "BROKEN CALLS" in said, (code, said)
    state.update(bad=0)
    envs = json.loads((tmp / "envs.json").read_text())
    (tmp / "envs.json").write_text(json.dumps(dict(yam=dict(envs["yam"], env=dict(OPI_STAND_IN_FAILS="yam/rack/07/")))))
    code, said = go("--tasks", "rack")                                                     # the simulator crashes on one layout, three times
    assert code == R.MISSING == 5 and "NOT FINISHED: 1 of 50 yam episodes are missing" in said and "yam-*.log" in said, (code, said)
    code, said = go()
    assert code == 5 and "BROKEN CALLS" in said                                            # both: not finished comes first
    (tmp / "envs.json").write_text(json.dumps(envs))
    assert go()[0] == 4 and command("report", "--out", out)[0] == 4                        # all there now, with the broken calls of before
    assert go("--robots", "yam", "franka")[0] == 5 and "The server does not serve this robot" in go("--robots", "yam", "franka")[1]
    with contextlib.redirect_stderr(io.StringIO()):
        assert go("--robots", "yma")[0] == 2
    assert "no such task" in str(go("--tasks", "handovr")[0]) and "nothing to play" in str(go("--robots", "franka")[0])
    hole = folder(tmp / "hole", lambda e: True, dict(run_id="arm-c"), robots=("yam",))
    (hole / "episodes.jsonl").write_text("".join(x + "\n" for x in (hole / "episodes.jsonl").read_text().splitlines()[:-1]))
    assert command("report", "--out", hole)[0] == 5 and command("compare", out, hole)[0] == 5
    both, info = tmp / "both", lambda r, **kw: dict(INFO, robots={r: C.robots()[r]}, **kw)
    R.claim(out_(both), info("franka", not_trained=["franka"]))
    R.claim(both, info("yam", not_trained=[]))
    assert json.loads((both / "run.json").read_text())["not_trained"] == ["franka"]
    R.claim(both, info("franka", not_trained=[]))
    assert json.loads((both / "run.json").read_text())["not_trained"] == []
    print("exit codes: 0, 4 broken calls, 5 not finished")


def test_served_v1(a):
    """check_served guards every v1 checkpoint too: latest.pt beside a teacher, final.pt, one from before 21 December without the ViT's
    text parts, and a bfloat16 copy, each raw and with --ema: the model holds what was asked for."""
    import torch
    import suite_server as S
    sys.path.insert(0, a.model_dir)
    import sim_server as SS
    import vla as V
    m, i = SS.load_model(argparse.Namespace(random="qwen3", tiny=True, v2=False, ema=False))
    args = dict(lm=i["lm"], stage="2b", tiny=True, projector=None)
    full = m.state_dict()
    weights = {n: p.detach().clone() for n, p in m.named_parameters() if p is not getattr(m.lm, "word_table", None)}
    shadow = {n: p * 0.5 + 0.01 for n, p in weights.items()}
    teacher = {n: p * 0.9 - 0.02 for n, p in list(weights.items())[::2]}
    late = set(getattr(V, "OPTIONAL_KEYS", ()))
    less, half = lambda d: {n: x for n, x in d.items() if n not in late}, lambda d: {n: x.to(torch.bfloat16) if x.is_floating_point() else x for n, x in d.items()}
    whole = dict(ema_info=dict(decay=0.999))
    with tempfile.TemporaryDirectory() as tmp:
        d, seen = Path(tmp) / "run", {}
        (d / "ckpt").mkdir(parents=True)
        for name, ck in {"ckpt/latest.pt": dict(model=full, ema=teacher, eval_ema=dict(shadow=shadow, decay=0.999, every=1, updates=7)),
                         "final.pt": dict(model=full, ema=shadow, **whole), "old.pt": dict(model=less(full), ema=less(shadow), **whole),
                         "bf16.pt": dict(model=half(full), ema=half(shadow), **whole)}.items():
            torch.save(dict(ck, args=args, step=7), d / name)
            for ema, want in ((False, weights), (True, shadow)):
                try:
                    p = quiet(S.SuitePolicy, settings(a, v2=False, ckpt=str(d / name), random=None, ema=ema))[0]
                    if isinstance(p, SystemExit):
                        raise p
                except SystemExit as e:                      # a --model-dir from before 26 December
                    assert name == "ckpt/latest.pt" and ema and "does not hold the evaluation EMA" in str(e), (name, ema, e)
                    continue
                want = less(want) if name == "old.pt" else half(want) if name == "bf16.pt" else want
                assert p.info["weights"].startswith("EMA") == ema and list(p.info["robots"]) == ["widowx"], (name, p.info)
                assert all(torch.equal(q, want[n].to(q.dtype)) for n, q in p.vla.named_parameters() if n in want), (name, ema)
                assert p.info["server_code"] == S.identity.word(p.info["server_files"]) and "vla.py" in p.info["server_files"]
                seen[name, ema] = p.info["weights_digest"]
                # and it notices a model that holds something else
                with torch.no_grad():
                    p.vla.get_parameter(next(iter(shadow))).add_(1.0)
                try:
                    p.check_served(p.a)
                    raise AssertionError(f"not noticed: {name}, ema {ema}")
                except SystemExit as e:
                    assert "does not hold" in str(e) and "1 tensors" in str(e), e
        assert seen["ckpt/latest.pt", False] == seen["final.pt", False] != seen["final.pt", True]
        assert seen.get(("ckpt/latest.pt", True), seen["final.pt", True]) == seen["final.pt", True]
        (d / "ckpt" / "sharded").mkdir()
        torch.save(dict(step=7, args=args), d / "ckpt" / "sharded" / "meta.pt")
        for path in (d / "ckpt" / "sharded", d / "ckpt" / "sharded" / "meta.pt"):
            for ema in (False, True):
                e = quiet(S.SuitePolicy, settings(a, v2=False, ckpt=str(path), random=None, ema=ema))[0]
                assert isinstance(e, SystemExit) and "is a sharded checkpoint" in str(e), e
    print(f"served weights, v1: {len(seen)} of 8 ways to serve a v1 checkpoint hold what was asked for, the rest are refused")


def test_served_weights(a):
    """--ema on a ckpt/latest.pt whose "ema" is the self-flow teacher: refused, whatever the code of --model-dir does with it. With
    an evaluation EMA the model holds that one, and its digest is another than the raw weights'."""
    import torch
    import suite_server as S
    sys.path.insert(0, a.model_dir)
    import sim_server as SS
    import v2 as W
    m, i = SS.load_model(argparse.Namespace(random="qwen3", tiny=True, v2=True, ema=False))
    args = dict(SS.RANDOM_V2, lm=i["lm"], stage="2b", tiny=True, projector=None, wrist_layout=W.WRIST_LAYOUT)
    weights = {n: p.detach().clone() for n, p in m.named_parameters() if p is not getattr(m.lm, "word_table", None)}
    shadow = {n: p * 0.5 + 0.01 for n, p in weights.items()}
    teacher = {n: p * 0.9 - 0.02 for n, p in list(weights.items())[::2]}
    serve = lambda path, ema: S.SuitePolicy(settings(a, ckpt=str(path), random=None, ema=ema))

    def refused(*words, path, ema=True):
        try:
            serve(path, ema)
        except SystemExit as e:
            assert all(w in str(e) for w in words), e
        else:
            raise AssertionError(f"not refused: {words}")
    with tempfile.TemporaryDirectory() as tmp:
        latest = Path(tmp) / "ckpt" / "latest.pt"
        latest.parent.mkdir()
        file = lambda **kw: torch.save(dict(model=m.state_dict(), args=args, step=7, **kw), latest)
        file(ema=teacher)
        refused("no evaluation EMA", "teacher", path=latest)
        raw = serve(latest, False)
        assert raw.info["weights"] == "raw" and raw.info["run_id"] == Path(tmp).resolve().name and raw.info["weights_digest"] == serve(latest, False).info["weights_digest"]
        file(ema=teacher, eval_ema=dict(shadow=shadow, decay=0.999, every=1, updates=7))
        load = SS.load_model

        def before(b):                                       # the loader as it was: "ema", whatever it is
            ck = torch.load(b.ckpt, weights_only=False)
            v, info = load(argparse.Namespace(**{**vars(b), "ema": False}))
            if b.ema:
                v.load_state_dict({**v.state_dict(), **ck["ema"]}, strict=True)
                info["weights"] = f"EMA ({(ck.get('ema_info') or {}).get('decay', '?')})"
            return v, info
        SS.load_model = before
        try:
            refused("does not hold the evaluation EMA", path=latest)
            assert serve(latest, False).info["weights_digest"] == raw.info["weights_digest"]
        finally:
            SS.load_model = load
        try:
            p = serve(latest, True)
        except SystemExit as e:                              # a --model-dir from before 26 December
            assert "does not hold the evaluation EMA" in str(e), e
            p = None
        if p is not None:
            assert p.info["weights"].startswith("EMA") and p.info["weights_digest"] != raw.info["weights_digest"]
            assert all(torch.equal(q, shadow[n].to(q.dtype)) for n, q in p.vla.named_parameters() if n in shadow)
        torch.save(dict(model=m.state_dict(), args=args, step=7, ema=shadow, ema_info=dict(decay=0.999)), latest.with_name("final.pt"))
        q = serve(latest.with_name("final.pt"), True)
        assert p is None or q.info["weights_digest"] == p.info["weights_digest"]
        rank = Path(tmp) / "ckpt" / "sharded" / "rank0.pt"
        rank.parent.mkdir()
        torch.save(dict(step=7), rank)
        refused("sharded", path=rank)
        # the robots that the run did not train on
        import fast_record
        stats = {getattr(n, "source", "bridge"): getattr(n, "action_stats", None) or fast_record.bridge_hash(n) for r, (n, _, _) in raw.norms.items() if r != "google_robot"}
        torch.save(dict(model=m.state_dict(), args=dict(args, fast_settings=dict(stats=stats, tags="split")), step=7), latest)
        said = quiet(serve, latest, False)
        assert said[0].info["not_trained"] == ["google_robot"] and "WARNING google_robot" in said[1], said
    print(f"served weights: the teacher is refused as an EMA{'' if p is not None else ' (this --model-dir cannot serve the EMA of a latest.pt)'}")


def test_new_instruction():
    """The YAM's rack task changes its instruction halfway: the written plan and memory of the old one are dropped, and the
    client is told what was written and whether the token cap cut it."""
    import types
    import torch
    import suite_server as S

    class Reasoner:
        def __init__(self, rate=5.0):
            self.steps, self.texts = [], []

        def reason(self, step):
            return dict(role="task" if not self.steps else "low")

        def update(self, step, role, text):
            self.steps.append(step), self.texts.append(text)
    said = iter(["<subtask> lift </subtask>", "<subtask> lift", "", "<subtask> hang </subtask>", "x </motion>"])
    p = S.SuitePolicy.__new__(S.SuitePolicy)
    p.W = types.SimpleNamespace(Reasoner=Reasoner, act_plan=lambda *a, **k: dict(text=next(said), actions=torch.zeros(8, 14)))
    p.a, p.table, p.thinkers, p.vla, p.p, p.s = types.SimpleNamespace(reasoning="on", flow_steps=1), C.robots(), {}, None, None, None
    cut = []
    for step, text in ((0, "pick up the mug"), (8, "Pick up the mug."), (16, "pick up the mug"), (24, "hang the mug on the rack"), (32, "hang the mug on the rack")):
        r = dict(episode="e", step=step, robot="yam", instruction=text)
        p.think(r, {}, None, 0.0)
        cut.append(S.cut_text(r["written"]))
    assert cut == [False, True, False, False, False] and p.thinkers[next(iter(p.thinkers))].steps == [24, 32], (cut, p.thinkers)
    print("a new instruction starts a new plan; a cut text is counted")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(HERE.parent))
    ap.add_argument("--stores")
    ap.add_argument("--stats")
    ap.add_argument("--made-up", action="store_true", help="write small made-up stores to a temporary folder and use those")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="opi-suite-"))
    if a.made_up:
        made_up(a, tmp)
    test_past(), test_noise(), test_wrist(), test_thinkers(), test_new_instruction()
    for t in (test_ranges, test_compare, test_broken, test_one_folder_one_model, test_one_code, test_one_run_at_a_time, test_exit_codes):
        (tmp / t.__name__).mkdir()
        t(tmp / t.__name__)
    if a.stores and (Path(a.model_dir) / "v2.py").exists():
        test_served_weights(a)
    if a.stats:
        test_served_v1(a)
    if a.stores:
        test_batches(a, (Path(a.model_dir) / "v2.py").exists())
        if (Path(a.model_dir) / "v2.py").exists():
            test_settings(a)
            test_so100(a)
    elif a.stats:
        test_batches(a, False)
    test_frozen()
    shutil.rmtree(tmp, ignore_errors=True)
    print("ok")
