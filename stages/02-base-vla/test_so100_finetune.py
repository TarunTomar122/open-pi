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
#   "diffusers==0.39.0",
# ]
# ///
"""Tests of the SO-100 fine-tune of a v1 checkpoint (train.py --finetune-from, so100_eval.py and the loader's holdout,
units check and Bridge FAST codes), on small random models and made-up stores.

  uv run stages/02-base-vla/test_so100_finetune.py [-k name]
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "06-v2-data")]
import vla as V  # noqa: E402
import v2 as W  # noqa: E402
import train as T  # noqa: E402
import smoke_data  # noqa: E402

DATA = V.REPO / "outputs" / "smoke" / "so100-ft-data"
OUT = V.REPO / "outputs" / "smoke" / "so100-ft"
TASKS = ["Pick up the red block.", "Put the cup on the plate."]
ENV = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONWARNINGS": "ignore", "OPI_V2_LABELS": "off",
       "OPI_V2_RESEARCH_UNFILTERED": "1", "PYTHONPATH": str(HERE.parent / "06-v2-data"),
       **{k: "off" for k in ("OPI_V2_FILTER", "OPI_V2_TRIM", "OPI_V2_IDLE", "OPI_V2_SO100_CALIB", "OPI_V2_SO100_SETS")},
       "OPI_V2_SO100_RELATIVE": "1", "OPI_V2_FAST_BRIDGE": "1", "OPI_V2_SOURCES": "so100_v1", "OPI_V2_MIX": "so100_v1=1"}
FT = ["--stage", "2b", "--lm", "qwen3", "--smoke", "--v2-data", "v2_frames:source", "--allow-mix-drift", "--wrist", "1",
      "--wrist-dropout", "0.15", "--lr-new", "5e-5", "--lr-projector", "1e-5", "--data-root", str(DATA), "--page-out", str(OUT / "page")]


def data() -> Path:
    """The smoke root with one SO-100 store: sets of three people (one held out), a wrist view on most rows, and one set
    whose targets have nothing to do with its states."""
    import test_v2_fixes as TF
    import so100_units as U
    smoke_data.make_root(DATA)
    d = DATA / "datasets" / "v2"
    if not (d / "so100_v1" / "wrist").exists():
        big = lambda seed: [TF.jpeg(40 + (seed * 37 + r * 11) % 170, 25, seed * 100 + r, size=256) for r in range(30)]
        g = np.random.default_rng(0)
        eps = []
        for k, (who, split) in enumerate([("ann/a", "train")] * 4 + [("ann/a", "val")] + [("bob/b", "train")] * 4
                                         + [("held/c", "train")] * 3 + [("ann/broken", "train")] * 3):
            e = TF.episode(30, set_name=who, frames=big(k), text=TASKS[k % 2], split=split)
            if who == "ann/broken":
                e["action"] = np.asarray(g.normal(0, 40, e["action"].shape), np.float32)
            eps.append(e)
        TF.make_store(d, "so100_v1", eps)
        TF.make_wrist(d / "so100_v1", {(k, r): (None if r % 7 == 3 else TF.jpeg(60 + (k * 29 + r * 5) % 150, 40, 9000 + k * 100 + r, size=256))
                                       for k in range(len(eps)) for r in range(30)}, order_seed=1)
    (DATA / "holdout.json").write_text(json.dumps(dict(uploaders=["held"], tasks={})))
    (DATA / "units.json").write_text(json.dumps(dict(format=U.FORMAT, sets=U.measure(d / "so100_v1"))))
    ENV.update(OPI_V2_SO100_HOLDOUT=str(DATA / "holdout.json"), OPI_V2_SO100_UNITS=str(DATA / "units.json"))
    return d


def run(script, args, ok=True):
    p = subprocess.run([sys.executable, str(HERE / script)] + [str(x) for x in args], cwd=V.REPO, env=ENV, capture_output=True, text=True)
    assert (p.returncode == 0) == ok, p.stdout[-3000:] + p.stderr[-5000:]
    return p.stdout + p.stderr


def base_ckpt() -> Path:
    """A stage-3 checkpoint (video parts, an EMA), with made-up value weights beside it as stage 4 has them."""
    data()
    path = OUT / "base" / "stage4.pt"
    if not path.exists():
        run("train.py", ["--stage", "2b", "--lm", "qwen3", "--smoke", "--video", "--steps", "4", "--run-id", "ft-base",
                         "--data-root", DATA, "--page-out", OUT / "page", "--out", OUT / "base"])
        ck = torch.load(OUT / "base" / "final.pt", weights_only=False)
        for d in (ck["model"], ck["ema"]):
            d["value.v_head.weight"] = torch.randn(3, 3)
        torch.save(ck, path)
    return path


def test_loader():
    import so100_units as U
    import v2_frames as F
    from load_options import LoadOptions
    d = data()
    s = json.loads((DATA / "units.json").read_text())["sets"]
    assert {k for k, v in s.items() if v["verdict"] == "bad"} == {"so100_v1/ann/broken"}, s
    x = np.cumsum(np.random.default_rng(0).normal(0, 1, (500, 5)), 0)
    assert U.follow(x + 2, x)["verdict"] == "ok" and U.follow(2 * x, x)["verdict"] == "bad"
    assert U.follow(x + 100, x)["verdict"] == "bad" and U.follow(x[:10], x[:10])["verdict"] == "bad"
    kw = dict(so100_holdout=str(DATA / "holdout.json"), so100_units=str(DATA / "units.json"), so100_relative=True, fast_bridge=True)
    load = lambda split, **k: F.V2Frames("so100_v1", split, root=d, labels="off", options=LoadOptions(**{**kw, **k}))
    people = lambda f: {k.split("/")[1] for k in f.stats_key.values()}
    with redirect_stdout(io.StringIO()):
        tr, va, seen, old = load("train"), load("val"), load("val_seen"), load("val", so100_holdout="")
    assert people(tr) == {"ann", "bob"} and people(va) == {"held"} and people(seen) == {"ann"} == people(old)
    assert not set(tr.ep_start) & set(va.ep_start) and len(va.ep_start) == 3 and len(tr.ep_start) == 8
    assert "so100_v1/ann/broken" not in tr.stats_key.values()

    class Fake:
        def encode(self, c):
            assert c.shape == (8, 7) and not c[:, 5].any()
            return [1, 2, 3]
    src = F.V2Source(tr, fast=Fake(), wrist=True)
    assert src.get(0)["codes"] == [1, 2, 3]
    with redirect_stdout(io.StringIO()):
        assert F.V2Source(load("train", fast_bridge=False), fast=Fake()).get(0)["codes"] is None


def test_scale():
    """The relative scale: symmetric, from the episodes the run trains on alone, the same in every split; a slot the arm lacks
    reads 0."""
    import v2_frames as F
    from load_options import LoadOptions
    d = data()
    kw = dict(so100_holdout=str(DATA / "holdout.json"), so100_units=str(DATA / "units.json"), so100_relative=True)
    F._REL_SCALE.clear()
    with redirect_stdout(io.StringIO()):
        va = F.V2Frames("so100_v1", "val", root=d, labels="off", options=LoadOptions(**kw))          # first: it must ask for the training split
        tr = F.V2Frames("so100_v1", "train", root=d, labels="off", options=LoadOptions(**kw))
        old = F.relative_stats(d / "so100_v1", 8, 8)
    assert va.rel_scale is tr.rel_scale and not {k for k in tr.rel_scale if "held" in k or "broken" in k}, sorted(tr.rel_scale)
    # by hand: every step of every chunk of the two people trained on
    v = np.concatenate([tr.action[r + j] - tr.state[r] for j in range(8) for r in (np.flatnonzero(tr.frame + j < tr.row_len),)])[:, :5]
    assert np.allclose(tr.rel_scale[""], np.abs(np.percentile(v, [1, 99], 0)).max(0), rtol=1e-5)
    assert np.abs(old[""][1]).max() > 1.5 * np.max(tr.rel_scale[""])        # the bad set's targets were in it
    n = va.norm_of[int(va.ep[0])]
    assert np.allclose(n.rel[1], tr.rel_scale[""]) and np.allclose(n.rel[0], -n.rel[1])
    p = __import__("batches").make_prompter("qwen3", 64)
    s = F.V2Source(tr, wrist=True).get(3)
    assert s["state"][5] == -1 and not s["state_dim_mask"][5]                # an empty range scales to -1
    ex = W.v2_example(p, s, W.settings_from_args(dict(wrist=1)), None)
    assert ex["state"][5] == 0 and np.allclose(ex["state"][[0, 1, 2, 3, 4, 6]], s["state"][[0, 1, 2, 3, 4, 6]]) and ex["state"].dtype == np.float32


def test_scale_choices():
    """OPI_V2_SO100_SCALE: "range" gives a set's own p01 ... p99 (a turned joint the right way round), five degrees give one
    scale in every set's own units; both come back exactly, and compare() counts degrees and hold still."""
    import so100_compare as C
    import so100_ee as EE
    import v2_frames as F
    from load_options import LoadOptions
    d = data()
    kw = dict(so100_holdout=str(DATA / "holdout.json"), so100_units=str(DATA / "units.json"), so100_relative=True)
    calib = DATA / "calib-scale.json"
    calib.write_text(json.dumps(dict(format=__import__("so100_calib").FORMAT, sets={"so100_v1/ann/a": dict(verdict="flip", units="unknown"), "so100_v1/bob/b": dict(verdict="keep", units="degrees"),
                                           "so100_v1/held/c": dict(verdict="flip", units="degrees")})))
    F._REL_SCALE.clear()
    load = lambda split, how: F.V2Frames("so100_v1", split, root=d, labels="off", options=LoadOptions(**kw, calib=str(calib), so100_scale=how))
    with redirect_stdout(io.StringIO()):
        tr, va, one, onev = load("train", "range"), load("val", "range"), load("train", "40,50,60,30,20"), load("val", "40,50,60,30,20")
    assert np.shape(tr.rel_scale[""]) == (2, 5) and va.rel_scale is tr.rel_scale
    f = lambda t, k: next(t.norm_of[e] for e in t.norm_of if t.stats_key[e].endswith(k))
    ann = f(tr, "ann/a")
    rows = np.flatnonzero([tr.stats_key[int(e)].endswith("ann/a") for e in tr.ep])
    v = np.concatenate([tr.action[r + j] - tr.state[r] for j in range(8) for r in (rows[tr.frame[rows] + j < tr.row_len[rows]],)])[:, :5]
    assert ann.turn == [1] and set(tr.rel_scale) == {""}                     # too few rows for scales of their own: the pooled one
    F._REL_SCALE.clear()
    norms = {tr.stats_key[e]: n for e, n in tr.norm_of.items()}
    F.use_scale(ann, tr._relative_scale("train", "off", norms, min_rows=20)["so100_v1/ann/a"])
    assert np.allclose(ann.rel, np.percentile(v, [1, 99], 0), rtol=1e-4)     # raw units, the joint not turned
    a, b = f(one, "ann/a"), f(one, "bob/b")
    deg, wide = np.array([40, 50, 60, 30, 20.]), one.so100_percent("so100_v1/ann/a", f(one, "ann/a"))
    assert np.allclose(b.rel[1], deg) and np.allclose(f(onev, "held/c").rel[1], deg)
    assert np.allclose(a.rel[1], deg / (EE.LIMIT / 100 if wide else 1)) and not one.so100_percent("so100_v1/bob/b", b)
    for t in (tr, va, one, onev):
        i = 5
        n, st = t.norm_of[int(t.ep[i])], t.state[i]
        lo, hi = n.rel
        c = np.repeat(st[None], 8, 0)
        c[:, :5] += np.linspace(lo, hi, 8)
        assert np.allclose(n.action_inverse(n.action(c, st), st)[:, :5], c[:, :5], atol=2e-2)
    for bad in ("1,2,3", "1,2,3,4,0", "pooled"):
        try:
            __import__("load_options").so100_scale(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    g, files = np.random.default_rng(1), []
    err, still = g.gamma(4, 0.05, 300), g.gamma(4, 0.06, 300)
    for name, add in (("A", 0.03), ("B", 0.0)):
        p = OUT / "cmp2" / name
        p.mkdir(parents=True, exist_ok=True)
        dg = np.where(np.arange(300) < 200, 50 * (err + add), np.nan)
        np.savez(p / "eval8.npz", heldout_id=np.array([f"s/{k}" for k in range(300)]), heldout_group=np.repeat([f"g{k}" for k in range(12)], 25),
                 heldout_err=err + add, heldout_still=still, heldout_deg=dg, heldout_deg_still=np.where(np.isnan(dg), np.nan, 50 * still))
        files.append(p / "eval8.json")
    r, q = C.compare(files, base="A"), C.compare(files, what="deg", base="A")
    assert abs(r["runs"]["B"]["minus_best"] + 0.03) < 1e-4 and r["runs"]["B"]["minus_best_ci"][1] < 0 and "hold still" in r["runs"]
    assert q["frames"] == 200 and q["groups"] == 8 and abs(q["runs"]["B"]["minus_best"] + 1.5) < 1e-3


def test_sampler():
    """Without the value expert (partner -1) a batch is independent draws; with TD partners half of it follows the other half."""
    import itertools
    pool, td = np.arange(10_000), lambda i: i + 4
    take = lambda partner, start=0: [i for i, _ in itertools.islice(iter(W.PairedNumbered(pool, 0, partner, start)), 256)]
    near = lambda x: sum((j + 4) in set(x) for j in x)
    a, b = take(lambda i: -1), take(td)
    assert near(b) >= 128 and near(a) < 30 and len(set(a)) > 250 and take(lambda i: -1, 101)[:50] == a[101:151], (near(a), near(b))
    assert "partner(src)" in (HERE / "train.py").read_text() and "src.partner" not in (HERE / "train.py").read_text()


def test_compare():
    import so100_compare as C
    g = np.random.default_rng(0)
    base, group, files = g.gamma(4, 0.05, 600), np.repeat([f"g{k}" for k in range(12)], 50), []
    for name, add in (("best", 0), ("tie", g.normal(0, 0.01, 600)), ("worse", g.normal(0.02, 0.01, 600))):
        p = OUT / "cmp" / name
        p.mkdir(parents=True, exist_ok=True)
        o = g.permutation(600)
        np.savez(p / "eval8.npz", heldout_id=np.array([f"s/{k}" for k in o]), heldout_group=group[o], heldout_err=(base + add)[o])
        files.append(p / "eval8.json")
    r = C.compare(files)["runs"]
    assert r["worse"]["minus_best_ci"][0] > 0.015 and abs(r["tie"]["minus_best"]) < 0.003 and r["worse"]["ci"][1] - r["worse"]["ci"][0] > 0.01, r


def tiny(**kw):
    a = dict(lm="qwen3", stage="2b", tiny=True, projector="merge", **kw)
    return V.build_from_args(a)


def test_settings():
    assert W.settings_from_args(dict(stage="2b")) is None and W.settings_from_args(dict(v2_data="bridge", wrist=0)) is None
    assert W.settings_from_args(dict(wrist=1))["wrist"] == 1 and W.settings_from_args(dict(v2_data="v2_frames:source"))
    assert tiny().v2 is None and tiny(wrist=1).v2 is not None
    assert T.slot_list("0-5") == [0, 1, 2, 3, 4, 5] and T.slot_list("0,2-3") == [0, 2, 3] and T.slot_list(None) == []
    base = ["--stage", "2b", "--smoke"]
    for bad in (["--reinit-slots", "0-5"], ["--finetune-from", "x", "--init", "y"]):
        try:
            with redirect_stdout(io.StringIO()):
                T.parse_args(base + bad)
        except SystemExit:
            continue
        raise AssertionError(f"accepted {bad}")
    a = T.parse_args(base + ["--finetune-from", "x", "--lr-projector", "1e-5", "--lr-new", "5e-5", "--freeze-steps", "5", "--ramp-steps", "5"])
    s = T.Schedule(a)
    assert s.lr("projector", 4) == 0 and abs(s.lr("projector", 9) - 1e-5) < 1e-12 and s.lr("new", 4) == 5e-5
    m = tiny(wrist=1)
    g, _ = T.groups_of(m, True)
    assert {id(p) for p in g["projector"]} == {id(p) for p in m.projector.parameters()} and not {id(p) for p in g["new"]} & {id(p) for p in g["projector"]}
    assert {id(p) for ps in g.values() for p in ps} == {id(p) for ps in T.groups_of(m)[0].values() for p in ps}


def test_load_and_reinit():
    path = base_ckpt()
    ck = torch.load(path, weights_only=False)
    a = T.parse_args(["--finetune-from", str(path)] + FT)
    m = V.build("qwen3", "2b", weights="random", tiny=True, seed=3, v2=T.v2_settings(a), projector="merge")
    said = T.load_finetune(m, a)
    assert "EMA" in said and "step 4" in said, said
    sd = m.state_dict()
    assert not [k for k in sd if k.startswith(("video.", "value."))]
    for k, v in sd.items():
        if k != "v2.word_rms":
            assert torch.equal(v, ck["ema"].get(k, ck["model"][k]).to(v.dtype)), k
    assert float(sd["v2.word_rms"]) != 1.0
    before = {k: v.clone() for k, v in sd.items()}
    T.reinit_slots(m, [0, 1, 2, 3, 4, 5], 0)
    after = m.state_dict()
    changed = {k for k in after if not torch.equal(before[k], after[k])}
    assert changed == {"expert.action_in.weight", "expert.state_in.weight", "state_lm.weight", "expert.action_out.weight",
                       "expert.action_out.bias", "vit_head.mlp.2.weight", "vit_head.mlp.2.bias"}, changed
    for k in ("expert.action_in.weight", "expert.state_in.weight", "state_lm.weight"):
        assert torch.equal(before[k][:, 6], after[k][:, 6]) and not (before[k][:, :6] == after[k][:, :6]).any()
    assert torch.equal(before["expert.action_out.weight"][6], after["expert.action_out.weight"][6])
    rows = [t * 7 + 6 for t in range(8)]
    assert torch.equal(before["vit_head.mlp.2.weight"][rows], after["vit_head.mlp.2.weight"][rows])
    out = run("train.py", ["--finetune-from", path, "--projector", "patch", "--run-id", "ft-bad", "--out", OUT / "bad"] + FT, ok=False)
    assert "was made with projector merge" in out, out[-500:]


def test_insulate():
    """--insulate 0: the flow loss reaches the LM and the vision encoder, with the same gradient whether or not the layers are
    recomputed and packed; with 1 it reaches neither."""
    import batches as B
    import v2_frames as F
    from load_options import LoadOptions
    d = data()
    with redirect_stdout(io.StringIO()):
        src = F.V2Source(F.V2Frames("so100_v1", "train", root=d, labels="off", options=LoadOptions(so100_relative=True)), wrist=True)
    s = W.settings_from_args(dict(wrist=1))
    p = B.make_prompter("qwen3", 64)
    b = W.collate([W.v2_example(p, src.get(i), s, None) for i in (0, 3, 40, 77)])
    got = {}
    for name, ins, ckpt, pack in (("on", 1, 0, 0), ("off", 0, 0, 0), ("off, recomputed", 0, 1, 0), ("off, recomputed, packed", 0, 1, 1),
                                  ("on, recomputed, packed", 1, 1, 1)):
        torch.manual_seed(0)
        m = tiny(wrist=1).train()
        if ckpt:
            V.enable_checkpointing(m)
        t = W.Trainer(m, s, insulate=bool(ins))
        o = t.robot_loss(dict(b, **V.host_parts(b)) if pack else b, torch.Generator().manual_seed(1), 0)
        o["flow_sum"].backward()
        got[name] = {k: v.grad.clone() for k, v in m.named_parameters() if v.grad is not None and v.grad.abs().sum() > 0}
    lm = lambda g: [k for k in g if k.startswith(("lm.", "vision.", "projector.", "state_lm."))]
    assert not lm(got["on"]) and not lm(got["on, recomputed, packed"])
    assert len(lm(got["off"])) > 10 and any(k.startswith("vision.") for k in got["off"])
    for name in ("off, recomputed", "off, recomputed, packed"):
        assert set(got[name]) == set(got["off"])
        for k, v in got["off"].items():
            assert torch.allclose(v, got[name][k], atol=1e-4 * float(v.abs().max()) + 1e-7, rtol=2e-3), (name, k)
    return f"{len(lm(got['off']))} LM and vision tensors get the flow gradient"


def test_end_effector():
    """OPI_V2_SO100_EE: the arm's geometry, joints -> steps -> joints, both calibrations, and through the loader."""
    import so100_ee as EE
    import v2_frames as F
    from load_options import LoadOptions
    d = data()
    x, R = EE.pose(np.array([0.0, 0, 0, 90, 0]))
    assert np.allclose(R, np.eye(3), atol=0.06) and x[0] > 0.15 and abs(x[1]) < 1e-3, (x, R)
    assert 0.35 < EE.pose(np.zeros(5))[0][0] < 0.45                    # stretched out, 0.39 m from the base
    g = np.random.default_rng(0)
    q = g.uniform(-50, 50, (20, 5))
    back = EE.solve(*EE.pose(q), q + g.normal(0, 4, q.shape), iters=100)
    assert np.abs(back - q).max() < 0.1, np.abs(back - q).max()
    calib = DATA / "calib.json"
    sets = {f"so100_v1/{k}": dict(verdict=v, units=u) for k, v, u in (
        ("ann/a", "keep", "degrees"), ("bob/b", "flip", "unknown"), ("held/c", "keep", "degrees"), ("ann/broken", "unsure", "degrees"))}
    calib.write_text(json.dumps(dict(format="open-pi so100 calibration 1", slots=[1], sets=sets)))
    with redirect_stdout(io.StringIO()):
        f = F.V2Frames("so100_v1", "train", root=d, labels="off", options=LoadOptions(so100_relative=True, so100_ee=True, calib=str(calib)))
    assert f.dim_mask.all() and set(f.stats_key.values()) == {"so100_v1/ann/a", "so100_v1/bob/b", "so100_v1/held/c"}
    for i in (0, 45, len(f) - 20):
        s = f[i]
        n = f.norm_of[int(f.ep[i])]
        raw = f.action[int(f.row_start[i]) + np.minimum(np.arange(f.frame[i], f.frame[i] + 8), f.row_len[i] - 1)]
        assert s["state"].shape == (7,) and s["action_dim_mask"].all() and np.abs(s["actions"][:, :6]).max() <= 1
        err = np.abs(n.action_inverse(s["actions"], f.state[i]) - raw)
        assert err[:, 6].max() < 0.1 and err[:, :5].mean() < 3, err.round(2)
        q = g.uniform(-80, 80, (4, 5))
        assert np.allclose(n.degrees(n.native(q)), q)
    assert (EE.POSE_LO[[3, 5]] < -np.pi).all() and (EE.POSE_HI[[3, 5]] > np.pi).all()
    # a set whose units are not known and whose joints pass 100 is in degrees
    far = {k: max(np.abs(x[:5]).max() for x in (n.joints.a_lo, n.joints.a_hi, n.joints.s_lo, n.joints.s_hi)) for k, n in
           ((f.stats_key[e], f.norm_of[e]) for e in f.ep_start)}
    n = next(f.norm_of[e] for e in f.ep_start if f.stats_key[e] == "so100_v1/bob/b")
    assert (n.scale != 1).any() == (far["so100_v1/bob/b"] <= 101), far


def test_lora():
    """Fresh LoRA layers change nothing; only they and the parts named train; keys and values are still read; merging gives the
    trained model in the plain layout."""
    import lora as L
    torch.manual_seed(0)
    m = tiny(wrist=1).eval()
    p = {k: v.clone() for k, v in m.state_dict().items()}
    x, n = torch.randn(2, 9, m.lm.width), 9
    mask, pos = torch.ones(2, n, dtype=torch.long), torch.arange(n)[None].expand(2, -1)
    call = lambda mod: mod.lm(x, mask, pos, capture=True)
    h0, kv0 = call(m)
    names = L.add(m, rank=4, alpha=4, dtype=torch.float32)
    h1, kv1 = call(m)
    assert torch.equal(h0, h1) and torch.equal(kv0[1][1], kv1[1][1]) and len(names) == 7 * m.lm.n_layers
    train = {k for k, v in m.named_parameters() if v.requires_grad}
    assert all(".lora_" in k or k.startswith(("expert.", "state_lm.", "fast_")) for k in train), train
    (h1.pow(2).sum() + kv1[-1][1].sum()).backward()
    assert all(v.grad is not None for k, v in m.named_parameters() if k.endswith("lora_b"))
    with torch.no_grad():
        for k, v in m.named_parameters():
            if ".lora_b" in k:
                v.normal_(0, 0.05)
    h2, _ = call(m)
    assert (h2 - h0).abs().max() > 1e-3
    small = L.trained(m)
    assert set(small) == train
    fresh = tiny(wrist=1).eval()
    fresh.load_state_dict(L.merge(p, small, alpha=4), strict=True)
    h3, _ = call(fresh)
    assert torch.allclose(h2, h3, atol=1e-4), (h2 - h3).abs().max()


def test_run_eval_serve():
    """The whole path: fine-tune, stop and resume, test on held-out people, serve in the robot's own units."""
    path = base_ckpt()
    for r in ("a", "b"):
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(OUT / "page" / "runs" / f"ft-{r}", ignore_errors=True)
    args = ["--finetune-from", path, "--reinit-slots", "0-5", "--steps", "6", "--val-every", "3", "--pack", "1", "--decay-frac", "0.3"] + FT
    log = run("train.py", args + ["--run-id", "ft-a", "--out", OUT / "a"])
    assert "v1's Bridge tokenizer" in log and "every robot of 7 numbers" in log and "image_swap_mae" in log, log[-3000:]
    run("train.py", args + ["--run-id", "ft-b", "--out", OUT / "b", "--stop-at", "3"])
    assert "resumed from step 3" in run("train.py", args + ["--run-id", "ft-b", "--out", OUT / "b"])
    a, b = (torch.load(OUT / r / "final.pt", weights_only=False) for r in "ab")
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert a["args"]["loader_env"]["OPI_V2_SO100_RELATIVE"] == "1" and a["args"]["loader_env"]["OPI_V2_SO100_UNITS"] == "units.json"
    said = run("train.py", args + ["--run-id", "ft-b", "--out", OUT / "b", "--insulate", "0", "--steps", "8"], ok=False)
    assert "insulate" in said, said[-500:]
    out = run("so100_eval.py", ["--ckpt", OUT / "a" / "final.pt", "--out", OUT / "a" / "eval.json", "--data-root", DATA,
                                "--per-group", "16", "--swaps", "8", "--steps", "3", "--batch", "4"])
    r = json.loads((OUT / "a" / "eval.json").read_text())
    h = r["heldout"]
    assert list(h["per_group"]) == ["held"] and h["frames"] == 16 and set(r["seen"]["per_group"]) == {"ann"}, r
    assert {"instr_swap_mae", "image_swap_mae", "wrist_off_swap_mae", "wrist_swap_swap_mae"} <= set(h["swaps"]), h["swaps"]
    assert h["still_mae"] > 0 and h["degrees"]["still_mean"] > 0 and "arm error" in out
    # hold still, by hand on one frame
    import v2_frames as F
    from load_options import LoadOptions
    import sim_server as SS
    with redirect_stdout(io.StringIO()):
        f = F.V2Frames("so100_v1", "val", root=DATA / "datasets" / "v2", labels="off",
                       options=LoadOptions(so100_relative=True, so100_holdout=ENV["OPI_V2_SO100_HOLDOUT"], so100_units=ENV["OPI_V2_SO100_UNITS"]))
        nm = SS.RobotNorm(DATA / "datasets" / "v2" / "so100_v1", "so100_v1/held/c", relative=True, calib="off",
                          scales=a["args"]["so100_scale"])
        served = LoadOptions(so100_relative=True, so100_holdout=ENV["OPI_V2_SO100_HOLDOUT"], so100_units=ENV["OPI_V2_SO100_UNITS"])
        same = F.V2Frames("so100_v1", "val", root=DATA / "datasets" / "v2", labels="off", options=served).rel_scale
    assert a["args"]["so100_scale"] == {"so100_v1": same}                    # the checkpoint keeps what it trained with
    import so100_eval as E
    with redirect_stdout(io.StringIO()):
        own = F.V2Frames("so100_v1", "val", root=DATA / "datasets" / "v2", labels="off", options=served)
        E._UNITS.clear()
        unit = F.relative_stats(own.dir, 8, 8, 20)["so100_v1/held/c"]
        assert E.own_scale(own) == 0 and E.own_scale(own, 20) == 1            # 500 rows are needed, as in training
    n = own.norm_of[int(own.ep[5])]
    assert np.allclose(n.rel[1], np.maximum(np.abs(unit[0]), np.abs(unit[1]))) and np.allclose(n.rel[0], -n.rel[1]), (n.rel, unit)
    assert (OUT / "a" / "eval.npz").exists() and "each" not in h
    st = f.state[5]
    chunk = f.norm_of[int(f.ep[5])].action(np.repeat(st[None], 8, 0), st)
    assert np.allclose(nm.action_inverse(chunk, st)[:, :5], st[:5], atol=1e-2) and np.allclose(nm.state7(st), f.norm_of[int(f.ep[5])].state(st))
    return log[-400:].splitlines()[-1]


def main():
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    failed = 0
    for n, f in [(n, f) for n, f in globals().items() if n.startswith("test_") and (only is None or only in n)]:
        t = time.time()
        try:
            r = f()
            print(f"PASS  {n}  ({time.time() - t:.1f} s){'  ' + str(r) if r else ''}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {n}", flush=True)
            traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
