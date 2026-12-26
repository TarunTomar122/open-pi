# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.14.1", "torchvision==0.29.1", "transformers==4.57.6", "numpy==2.5.5", "pyarrow==26.0.1",
#                 "pillow==13.0.0", "scipy==1.18.1"]
# ///
"""Laptop tests of the suite (about a minute; no simulator, random tiny weights):

  uv run stages/02-base-vla/suite/test_suite.py --model-dir <v2 checkout>/stages/02-base-vla \\
      --stores <folder with fractal/, droid/ and yam_abc/ meta> --stats <Bridge's stats.json>
  uv run stages/02-base-vla/suite/test_suite.py --model-dir <v2 checkout>/stages/02-base-vla --made-up    # small made-up stores
"""
from __future__ import annotations

import argparse
import shutil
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
    test_past(), test_noise(), test_wrist(), test_thinkers()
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
