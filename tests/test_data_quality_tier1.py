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
#   "h5py==3.16.0",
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
"""Tests of the data-quality options, all off by default: --jepa-sample-cap (jepa_future.py; V2.md, section 5p), the chess squares of --so100-mirror and
--so100-cam-drop (so100_aug.py; 5o), --so100-owner-power, --mix-shares and --drop-dirty-captions (data_quality.py; 5r), and tools/build_hand_grounding.py.
Small random models and made-up data on the CPU.

  uv run tests/test_data_quality_tier1.py

"Before" is the code of $OPI_DQ_REF (default REF), a commit without these options.
"""
import csv
import io
import json
import math
import os
import pickle
import sys
import tarfile
import types
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent), str(REPO / "stages" / "06-v2-data"), str(REPO / "stages" / "00-set-the-table" / "data"), str(REPO / "tools")]
import build_hand_grounding as BG  # noqa: E402
import data_quality as DQ  # noqa: E402
import jepa_future as J  # noqa: E402
import so100_aug as SA  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_human_weight as TH  # noqa: E402
import test_v2_fixes as TF  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import v2_frames as F  # noqa: E402
from test_jepa_future import differs, runs, without  # noqa: E402, F401
from test_so100_aug import Codes, Source, same  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_DQ_REF", "abfbab7")
V2 = ["--stage", "2b", "--recipe", "v2", "--v2-data", "v2_frames:source"]
JEPA = ["--no-video", "--jepa-future", "1"]


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before-dq"), "a commit without --jepa-sample-cap in OPI_DQ_REF")


# ---------- off ----------
def test_defaults():
    a = T.parse_args([*V2, *JEPA])
    assert (a.jepa_sample_cap, a.so100_cam_drop, a.so100_mirror, a.so100_owner_power, a.mix_shares, a.drop_dirty_captions) == (0, 0, 0, 1, "", 0)
    old = {k: v for k, v in vars(a).items() if k not in ("jepa_sample_cap", "so100_cam_drop", *DQ.OFF)}          # a checkpoint from before the options
    assert J.check_resume(a, old) == ([], []) and SA.check_resume(a, old) == [] and DQ.check_resume(a, old) == []
    assert J.keys(a) == J.keys(types.SimpleNamespace(**{**vars(a), "jepa_sample_cap": 0.0})) and not set(J.CAP_KEYS) & set(J.keys(a))


def test_nothing_moves_the_mix_cache(before):
    import mix_cache as MC
    files = lambda root: {str(p.relative_to(root.parent)): p.read_bytes() for pat in MC.CODE for p in root.parent.glob(pat)}
    old, new = files(before), files(HERE)
    assert old == new and len(new) > 100, (len(old), len(new))


@parametrize("flags", [("--flow-draws", "4", "--two-backward", "1"), (*TH.ALL, "--jepa-bidir", "0", "--two-backward", "1")])
def test_off_is_before(runs, before, flags):  # noqa: F811
    """Without the options: every weight, average, optimiser state, random stream and log line of the code before them."""
    go, name = TH.humans(runs), str(len(flags))
    _, was, old = go(f"q-was-{name}", *TH.FLAGS, "--wrist", "1", *flags, old=before)
    _, now, new = go(f"q-now-{name}", *TH.FLAGS, "--wrist", "1", *flags)
    assert differs(old, new) == [] and TH.old_log(was) == TH.old_log(now)
    _, zero, off = go(f"q-zero-{name}", *TH.FLAGS, "--wrist", "1", *flags, "--jepa-sample-cap", "0", "--so100-cam-drop", "0", "--so100-owner-power", "1", "--mix-shares", "",
                      "--drop-dirty-captions", "0")
    assert differs(old, off) == [] and [without(r) for r in now] == [without(r) for r in zero]


# ---------- --jepa-sample-cap ----------
SOURCES = ["bridge", "droid", "so100_v1", "fractal", "holoassist", "epic_kitchens", "human1m_real", "egodex"]


def sized(energy, sources=SOURCES, ok=None):
    """(a prediction, a batch): the change of sample i has a squared size of energy[i] in every future frame; the prediction leaves 0.25 of it."""
    B, g = len(sources), torch.Generator().manual_seed(3)
    d = torch.randn(B, 2, 64, 8, generator=g)
    d = d / d.pow(2).sum((2, 3), keepdim=True).sqrt() * torch.tensor(energy, dtype=torch.float)[:, None, None, None].sqrt()
    ok = torch.ones(B, 2, dtype=torch.bool) if ok is None else ok
    z = torch.randn(B, 2, 64, 8, generator=g)
    return 0.5 * d, dict(source=sources, jepa_ok=ok, jepa_delta=d, has_video=torch.ones(B, dtype=torch.bool), video_valid=ok, jepa_both=z, jepa_now=z[:, :1])


def capped(b, c=4.0):
    return dict(b, jepa_cap=c, jepa_cap_human=J.human_rows(b))


def test_cap_by_hand():
    """A head that turns: 1,000 among 10, 12 and 14. The lower median of human video is 12, so it counts 48, and the robots' numbers stay theirs, whose own
    outlier (900 among 100, 200, 300: at most 800) is cut by its own group."""
    energy = [100.0, 200.0, 300.0, 900.0, 10.0, 12.0, 14.0, 1000.0]
    pred, b = sized(energy)
    size = b["jepa_delta"].pow(2).sum(-1)
    k = J.sample_cap(capped(b), b["jepa_ok"], size, 64 * 8)
    want = torch.tensor([1, 1, 1, 800 / 900, 1, 1, 1, 48 / 1000])[:, None].expand(-1, 2)
    assert torch.allclose(k, want, rtol=1e-5) and not k.requires_grad
    assert J.sample_cap(b, b["jepa_ok"], size, 64 * 8) is None                                   # off: not even a 1 is multiplied
    err = [0.25 * e for e in energy]
    err[7] = 1000.0                                                                              # the turning head is not predicted at all: a copy
    pred = pred.clone()
    pred[7] = 0
    now, was = (float(TH.ROWS.terms(pred, x)["jepa_sum"]) for x in (capped(b), b))
    w = want[:, 0].tolist()
    assert math.isclose(now, 2 * sum(x * e for x, e in zip(w, err)) / sum(x * e for x, e in zip(w, energy)), rel_tol=1e-5)
    assert math.isclose(was, 2 * sum(err) / sum(energy), rel_tol=1e-5) and now < was
    both = lambda x: dict(x, jepa_human=J.human_rows(x), jepa_human_weight=1.0)                  # with --jepa-human-weight: the FVU of human video alone
    human = lambda x: float(TH.ROWS.terms(pred, x)["jepa_sum"])
    r, h = (sum(w[i] * err[i] for i in ix) / sum(w[i] * energy[i] for i in ix) for ix in (range(4), range(4, 8)))
    assert math.isclose(human(both(capped(b))), 2 * (4 * r + 4 * h), rel_tol=1e-5)
    assert (now, h) < (was, (sum(err[4:]) / sum(energy[4:])))
    for x in (b, capped(b), both(capped(b)), capped(b, 1.0)):                                    # a copy of now still scores 1, whatever is cut
        n = J.count([x], human=x.get("jepa_human_weight"))
        assert math.isclose(float(TH.ROWS.terms(torch.zeros_like(pred), x)["jepa_sum"]) / n, 1, rel_tol=1e-5)


def test_cap_log():
    """The logged sums are those of the whole changes, with the share that was cut beside them, over all and by source."""
    pred, b = sized([100.0, 200.0, 300.0, 900.0, 10.0, 12.0, 14.0, 1000.0])
    a, c = TH.ROWS.terms(pred, b), TH.ROWS.terms(pred, dict(capped(b), rows=(rows := {})))
    assert all(torch.equal(a[k], c[k]) for k in a if k != "jepa_sum") and set(c) - set(a) == set(J.CAP_KEYS)
    s = J.shares({k: float(v) for k, v in {**dict.fromkeys(J.KEYS, 0.0), **c}.items()})
    assert s["jepa_capped"] == 0.25 and s["jepa_capped_human"] == 0.25 and "jepa_capped" not in J.shares({k: float(v) for k, v in {**dict.fromkeys(J.KEYS, 0.0), **a}.items()})
    assert rows["jepa_capped"].tolist() == [[0, 0, 0, 2, 0, 0, 0, 2], [2] * 8]


@parametrize("energy", [[0.0] * 8, [0.0] * 7 + [1.0], [0.0, 0, 0, 5000, 0, 0, 0, 5000], [1e-30] * 8, [1e12, 1, 1, 1, 1e12, 1, 1, 1]])
@parametrize("which", ["all", "none", "one frame"])
def test_cap_static(energy, which):
    """Pictures that stand still, frames past an episode's end and a batch with no target: finite losses and gradients, weights in (0, 1]."""
    ok = torch.ones(8, 2, dtype=torch.bool) if which == "all" else torch.zeros(8, 2, dtype=torch.bool)
    ok[:3, 0] |= which == "one frame"
    pred, b = sized(energy, ok=ok)
    pred = (pred + 0.1).requires_grad_(True)
    for x in (capped(b), dict(capped(b), jepa_human=J.human_rows(b), jepa_human_weight=1.0)):
        out = TH.ROWS.terms(pred, x)
        loss = out["jepa_sum"] + J.joint_terms(pred, x, ok)["jepa_joint_sum"]
        g, = torch.autograd.grad(loss, pred)
        assert all(torch.isfinite(v).all() for v in (*out.values(), loss, g)) and not (which == "none" and bool(g.any()))
        k = J.sample_cap(x, ok, b["jepa_delta"].pow(2).sum(-1) * ok[..., None], 64 * 8)
        assert bool(((k > 0) & (k <= 1)).all()) and bool((k[~ok] == 1).all())
    if which == "all" and energy[3] == 5000:          # a still group's floor: 0.1% of a unit a number, 4 x that is what the moving sample keeps
        assert math.isclose(float(k[3, 0]) * 5000, 4 * 1e-3 * 64 * 8, rel_tol=1e-4)


def test_cap_is_even():
    """Changes of one size: the cap does nothing, to the last bit, in the change's loss and in the joint target's."""
    pred, b = sized([7.0] * 8)
    assert torch.equal(TH.ROWS.terms(pred, capped(b))["jepa_sum"], TH.ROWS.terms(pred, b)["jepa_sum"])
    assert torch.equal(J.joint_terms(pred, capped(b), b["jepa_ok"])["jepa_joint_sum"], J.joint_terms(pred, b, b["jepa_ok"])["jepa_joint_sum"])


@parametrize("flags,why", [(("--jepa-sample-cap", "0.5"), "1 or more"), (("--jepa-sample-cap", "nan"), "1 or more"), (("--jepa-sample-cap", "-4"), "1 or more"),
                           (("--jepa-future", "0", "--jepa-sample-cap", "4"), "needs --jepa-future 1"), (("--so100-cam-drop", "1.5"), "a probability"),
                           (("--so100-cam-drop", "nan"), "a probability"), (("--so100-cam-drop", "0.2", "--wrist", "0"), "--wrist 1"),
                           (("--so100-owner-power", "1.5"), "--so100-owner-power"), (("--so100-owner-power", "nan"), "--so100-owner-power"),
                           (("--mix-shares", "bc_z"), "SOURCE=SHARE"), (("--mix-shares", "bc_z=0,bc_z=0.1"), "SOURCE=SHARE"), (("--mix-shares", "bc_z=nan"), "SOURCE=SHARE"),
                           (("--mix-shares", "bc_z=0", "--v2-data", "bridge"), "a v2 loader")])
def test_refused(flags, why, capsys):
    with pytest.raises(SystemExit):
        T.parse_args([*V2, *JEPA, *flags])
    assert why in capsys.readouterr().err


def test_resume_must_be_meant():
    a = T.parse_args([*V2, *JEPA])
    b = T.parse_args([*V2, *JEPA, "--wrist", "1", "--jepa-sample-cap", "4", "--so100-cam-drop", "0.2", "--so100-owner-power", "0.5", "--mix-shares", "droid=0.18, bc_z=0", "--drop-dirty-captions", "1"])
    assert b.mix_shares == "bc_z=0,droid=0.18"
    assert J.check_resume(b, vars(a)) == ([], ["jepa_sample_cap=0, not 4"]) and J.check_resume(b, vars(b)) == ([], [])
    assert SA.check_resume(b, vars(a)) == ["so100_cam_drop=0, not 0.2"] and DQ.check_resume(b, vars(b)) == []
    assert DQ.check_resume(b, vars(a)) == ["so100_owner_power=1, not 0.5", "mix_shares=none, not bc_z=0,droid=0.18", "drop_dirty_captions=0, not 1"]


# ---------- --so100-mirror: chess squares ----------
@parametrize("text,turns", [("pick up the red block", True), ("move from e2 to e4", False), ("Move the pawn from E2 to E4.", False), ("e2e4", False), ("take the piece on h8", False), ("move Qd4", False), ("Nf3", False), ("take with Qxd4", False), ("exd5", False), ("Rb2xb7", False),
                            ("put the cube on A1", False), ("place the block in box 4", True), ("pick up the k2 bottle", True), ("move the e23 part", True), ("grab the vitamin b12", True),
                            ("turn the knob clockwise", False), ("put it on the left", False)])
def test_mirror_squares(text, turns):
    src = Source(text=text)
    got = SA.Mirror(src, 1.0, 0, Codes()).get(0, 3)
    assert same(got, src.get(0)) != turns and np.array_equal(got["image"], src.s["image"][:, ::-1] if turns else src.s["image"])


# ---------- --so100-cam-drop ----------
MAIN = ("image", "past_images", "video_frames")


@parametrize("robot", ["so100", "so101"])
def test_cam_drop(robot):
    """The main camera's pictures are black, there is no future to predict, and everything else is the sample's own."""
    src = Source(robot=robot, has_video=True, has_clean=True)
    was, got = src.get(0), SA.CamDrop(src, 1.0, 0).get(0, 3)
    assert got.keys() == was.keys() and all(not got[k].any() and got[k].shape == was[k].shape and got[k].dtype == np.uint8 for k in MAIN)
    assert got["has_video"] is False and got["has_clean"] is False
    rest = lambda s: {k: v for k, v in s.items() if k not in (*MAIN, "has_video", "has_clean", "future_images")}
    assert same(rest(got), rest(was)) and got["wrist_image"].any() and same(src.get(0), was)          # the source's own arrays are untouched
    assert all(same(SA.CamDrop(src, 0.0, 0).get(0, d), was) for d in range(50))
    some = SA.CamDrop(src, 0.2, 0)
    n = [not some.get(0, d)["image"].any() for d in range(4000)]
    assert abs(np.mean(n) - 0.2) < 0.02 and n[:300] == [not pickle.loads(pickle.dumps(some)).get(0, d)["image"].any() for d in range(300)]


def test_cam_drop_left_alone():
    """Never in validation, without a usable wrist view, on another robot, or with text about places in the picture."""
    blank = np.full((16, 16, 3), 7, np.uint8)
    for src in (Source(robot="widowx"), Source(robot="franka"), Source(robot="yam_bimanual"), Source(boxes=[1]), Source(points=[1])):
        assert same(SA.CamDrop(src, 1.0, 0).get(0, 3), src.get(0)), src.s["embodiment"]
    for change in (dict(has_wrist=False), dict(wrist_image=None), dict(wrist_image=blank), dict(reason=dict(plan="the cup at (3, 4)"))):
        src = Source()
        src.s.update(change)
        assert same(SA.CamDrop(src, 1.0, 0).get(0, 3), src.get(0)), change
    src = Source()
    for gone in (("has_wrist",), ("wrist_image",), ("has_wrist", "wrist_image")):
        one = Source()
        for k in gone:
            del one.s[k]
        assert same(SA.CamDrop(one, 1.0, 0).get(0, 3), one.get(0)), gone
    assert all(same(SA.CamDrop(src, 1.0, 0).get(0), src.get(0)) for _ in range(20))          # no draw number: validation


def test_cam_drop_keeps_one_view():
    """With V2Samples' own wrist dropout: no sample loses both of its views, and the wrist dropout falls on the same draws as without."""
    src, seen, old = Source(), [], W.v2_example
    W.v2_example = lambda p, r, s, rng: seen.append((bool(r["image"].any()), bool(r["has_wrist"]))) or dict(action_mask=np.ones(1), has_video=False)
    try:
        out = []
        for read in (src, SA.CamDrop(src, 0.5, 0, 0.4)):
            data = W.V2Samples(read, None, dict(wrist=1, wrist_dropout=0.4), seed=0)
            seen.clear()
            for d in range(1500):
                data[(0, d)]
            out.append(list(seen))
    finally:
        W.v2_example = old
    assert [w for _, w in out[0]] == [w for _, w in out[1]] and all(i or w for i, w in out[1])
    assert abs(np.mean([not i for i, _ in out[1]]) - 0.5 * 0.6) < 0.04 and all(i for i, _ in out[0])


# ---------- the mix: owners and shares ----------
OWNED = dict(ann=12, bob=4, cem=2, dan=1)          # owner -> episodes of 30 rows


@fixture(scope="module")
def root(tmp_path_factory):
    """SO-100 sets of four owners with a wrist view on the first two, DROID, Fractal and BC-Z."""
    d = tmp_path_factory.mktemp("dq-stores")
    eps = [TF.episode(30, set_name=f"{o}/set{k % 2}", text=f"task {k % 3}") for o, n in OWNED.items() for k in range(n)]
    TF.make_store(d, "so100_v1", [*eps, TF.episode(30, set_name="ann/set0", split="val")])
    TF.make_wrist(d / "so100_v1", {(e, r): TF.jpeg(60 + r, 40, e * 100 + r) if e < 16 else None for e in range(len(eps) + 1) for r in range(30)})
    TF.make_store(d, "droid", [TF.eef_episode(30, split="val" if k == 3 else "train") for k in range(4)])
    TF.make_store(d, "fractal", [TF.eef_episode(30, robot="google_robot", fps=3.0, step=1, split="val" if k == 3 else "train") for k in range(4)])
    TF.make_store(d, "bc_z", [TF.eef_episode(30, robot="google_robot", fps=10.0, step=2, split="val" if k == 3 else "train") for k in range(4)])
    return d


def mix_of(root, split="train", args=None, **env):
    with TF.clean_env(OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="off", OPI_V2_LABELS="off", OPI_V2_FAILURES="off", OPI_V2_REASON_PASSES="0", OPI_V2_SO100_RELATIVE="0",
                      **{"OPI_V2_MIX": "so100_v1=0.3,droid=0.4,fractal=0.2,bc_z=0.1", **env}), redirect_stdout(io.StringIO()):
        return F.build_mix(split, args, root=root, bridge=False)


def by_owner(mix, name="so100_v1"):
    s, k = mix.sources[name], mix.names.index(name)
    rows = np.bincount([mix.locate(i)[1] for i in range(int(mix.offsets[k]), int(mix.offsets[k + 1]))], minlength=len(s))
    who = [s.f.stats_key[e].split("/")[-2] for e in (s.f.ep if s.rows is None else s.f.ep[s.rows]).tolist()]
    return {o: rows[[w == o for w in who]].sum() / rows.sum() for o in OWNED}, rows


def test_owners(root):
    """An owner's share goes with the root of its rows, up to twice the average for a row; every row is still drawn, an episode's rows alike; no other source moves."""
    m = mix_of(root)
    same_, said = DQ.rebuilt(m, "", 1.0)
    assert same_ is m and said == []
    out, said = DQ.rebuilt(m, "", 0.5)
    w, got = DQ.owner_weights(m.sources["so100_v1"], 0.5)
    n = np.array(list(OWNED.values()), float)
    k = F.levelled(n ** -0.5, np.full(4, 2.0), n)
    assert np.allclose(sorted(set(np.round(w, 9))), sorted(set(np.round(k, 9)))) and abs(w.mean() - 1) < 1e-9 and w.max() <= 2 + 1e-9 and k[3] == 2
    (was, _), (now, rows) = by_owner(m), by_owner(out)
    assert all(abs(was[o] - e / 19) < 0.02 and abs(now[o] - e * f / 19) < 0.02 for (o, e), f in zip(OWNED.items(), k)) and now["ann"] < was["ann"] and rows.min() >= 1
    assert abs(sum(out.share.values()) - 1) < 1e-9 and all(abs(out.share[s] - m.share[s]) < 1e-3 for s in m.names) and list(out.row_weights) == ["so100_v1"]
    assert "so100_v1: 4 owners count as" in said[0]
    assert out.contents()["hash"] != m.contents()["hash"] and out.contents()["draw_options"]["so100_owner_power"] == "0.5"
    assert list(out.cooldown().row_weights) == ["so100_v1"] and any(out.partner(i) is not None and out.partner(i) >= 0 for i in range(0, len(out), 97))
    for i in range(0, len(out), 97):                                             # a TD partner is a row of the same episode
        if (j := out.partner(i)) is not None and j >= 0:
            (a, x), (b, y) = out.locate(i), out.locate(j)
            f = out.sets[a].f
            assert a == b and f.ep[x if out.sets[a].rows is None else out.sets[a].rows[x]] == f.ep[y if out.sets[a].rows is None else out.sets[a].rows[y]]
    left = lambda x: {k_: v for k_, v in vars(x).items() if k_ not in (*DQ.MADE, "draw_options")}
    assert left(out).keys() == left(m).keys() and all(left(out)[k_] is v for k_, v in left(m).items())          # what the loader noted comes along
    with pytest.raises(ValueError, match="OPI_V2_TASK_TEMP"):
        DQ.rebuilt(mix_of(root, OPI_V2_TASK_TEMP="so100_v1=0.5", OPI_V2_ROW_PASSES="0"), "", 0.5)


def test_owners_labelled(root):
    """An episode that the reasoning view draws once more is not drawn more often than the average."""
    src = mix_of(root).sources["so100_v1"]
    w, _ = DQ.owner_weights(src, 0.5, labelled=[18])          # dan's only episode, which would count twice
    ep = src.f.ep if src.rows is None else src.f.ep[src.rows]
    assert w[ep == 18].max() == 1 and abs(w.mean() - 1) < 1e-9


def test_shares(root):
    """BC-Z at 0: its draws go to the other demonstrations in proportion, and the launch guard does not call it missing; the two options together."""
    m = mix_of(root)
    out, said = DQ.rebuilt(m, "bc_z=0", 1.0)
    assert set(out.names) == {"droid", "fractal", "so100_v1"}
    assert all(abs(out.share[s] - m.share[s] / 0.9) < 2e-3 for s in out.names) and "bc_z 10.0" in said[0] and "-> 0.00%" in said[0]
    assert not any("bc_z" in p for p in out.drift()[1])
    cool = out.cooldown()
    assert "bc_z" not in cool.names and not any("bc_z" in p for p in cool.drift()[1])
    both, said = DQ.rebuilt(m, "bc_z=0,droid=0.5", 0.5)
    assert abs(both.share["droid"] - 0.5) < 2e-3 and abs(both.share["so100_v1"] / both.share["fractal"] - 1.5) < 0.01 and len(said) == 2 and list(both.row_weights) == ["so100_v1"]


def test_shares_of_the_launch_mix():
    """On the approved table: the audit's shares; the value pool, human video and armnetbench keep theirs, and the guard's limits hold."""
    fixed = lambda n: F.group_of(n) in (F.HUMAN, F.VALUE_POOL)
    asked = DQ.parse_shares("fractal=0.077,bc_z=0,droid=0.187")
    w = DQ.new_shares(F.DEFAULT_MIX, asked, fixed)
    assert math.isclose(sum(w.values()), 1) and all(w[n] == v for n, v in asked.items()) and w.keys() == F.DEFAULT_MIX.keys()
    assert all(math.isclose(w[n], v, abs_tol=1e-12) for n, v in F.DEFAULT_MIX.items() if fixed(n) or n == "armnetbench")
    assert 1.18 < w["droid"] / F.DEFAULT_MIX["droid"] < 1.2 and 1.0 < w["so100_v3"] / F.DEFAULT_MIX["so100_v3"] < 1.2
    for bad in ("soar=0", "human1m_real=0.2", "armnetbench=0", "armnetbench_fail=0", "nobody=0.1", "droid=0.8"):
        with pytest.raises(ValueError, match="--mix-shares"):
            DQ.new_shares(F.DEFAULT_MIX, DQ.parse_shares(bad), fixed)


def test_cam_drop_in_the_loader(root):
    """In the loader's own mix with --wrist 1: SO-100 rows with a wrist view alone, and the batch then has no future to predict there."""
    m = mix_of(root, args=types.SimpleNamespace(wrist=1))
    read, n = SA.CamDrop(m, 1.0, 0), {True: 0, False: 0}
    for i in range(0, len(m), 23):
        a, b = m.get(i, 5), read.get(i, 5)
        hit = a["embodiment"] == "so100" and bool(a.get("has_wrist"))
        n[hit] += 1
        assert b["image"].any() != hit and np.array_equal(a["state"], b["state"]) and np.array_equal(a["actions"], b["actions"]) and a["instruction"] == b["instruction"]
        assert not hit or np.array_equal(a["wrist_image"], b["wrist_image"])
        assert np.array_equal(read.get(i)["image"], m.get(i)["image"])
    assert min(n.values()) > 5 and read.names is m.names and len(read) == len(m) and read.partner(3) == m.partner(3)


# ---------- the captions ----------
class Records:
    def __len__(self):
        return len(self.offset)


def records(ids, texts):
    turns = pa.array([[dict(q="Describe it.", a=t)] for t in texts], pa.list_(pa.struct([("q", pa.string()), ("a", pa.string())])))
    n = len(ids)
    r = Records()
    vars(r).update(ids=pa.chunked_array([ids]), turns=turns, tar_code=np.arange(n), offset=np.arange(n) * 10, size=np.arange(n) + 1, source=np.array(["ln"] * n, object),
                              group=np.array(["E"] * n, object), task=np.array(["caption"] * n, object))
    return r


def test_captions(capsys):
    ids, texts = ["ln-0/1", "ln-0/2", "ln-0/3", "ln-0/4"], ["a cat", "a bad one", "a dog", "a new text"]
    listed = {"ln-0/2": DQ.caption_hash(["a bad one"]), "ln-0/4": DQ.caption_hash(["its old text"]), "ln-9/9": "0"}
    r, n = DQ.drop_captions(records(ids, texts), listed)
    assert n == 1 and r.ids.to_pylist() == ["ln-0/1", "ln-0/3", "ln-0/4"] and r.offset.tolist() == [0, 20, 30] and r.turns[1].as_py()[0]["a"] == "a dog" and len(r) == 3
    assert "1 of its ids have another text" in capsys.readouterr().out
    r, n = DQ.drop_captions(records(ids, texts))
    assert n == 0 and len(r) == 4
    rows = list(csv.DictReader(open(DQ.CAPTIONS)))
    assert len(rows) == len(DQ.read_captions()) == 56 and {r_["kind"] for r_ in rows} == {"adult", "word"} and "ln-042/000163" in DQ.read_captions()
    assert all(len(r_["text"]) == 12 and r_["id"].startswith("ln-") for r_ in rows)


def test_who_asks():
    """The list of a run's reads is made from the same draws as the run: both ask data_quality for the mix, and train.text_records drops the captions for both."""
    import inspect
    for f in (HERE / "train.py", HERE / "modal" / "v2_stage_reads.py"):
        s = f.read_text()
        assert s.count("DQ.training_mix(a, src)") == 1 and s.index("DQ.training_mix(a, src)") < s.index("src.cooldown()")
    assert "DQ.drop_captions" in inspect.getsource(T.text_records)
    a = types.SimpleNamespace(so100_owner_power=1.0, mix_shares="")
    assert DQ.training_mix(a, a) is a


# ---------- a run with everything on ----------
def test_run(runs):  # noqa: F811
    """All of it at once: it trains, logs the capped share, and one backward or two give the same losses; a resume without the cap must be meant."""
    go = TH.humans(runs)
    new = ("--wrist", "1", "--jepa-sample-cap", "1", "--jepa-human-weight", "1", "--so100-mirror", "0.5", "--so100-cam-drop", "0.5", "--so100-owner-power", "0.5",
           "--mix-shares", "fractal=0,droid=0.3", "--drop-dirty-captions", "1")
    out, one, a = go("q-on", *TH.FLAGS, *TH.ALL, *new)
    _, two, _ = go("q-two", *TH.FLAGS, *TH.ALL, *new, "--two-backward", "1")
    _, _, c = go("q-uncapped", *TH.FLAGS, *TH.ALL, *new, "--jepa-sample-cap", "0")
    assert "mix shares (--mix-shares): " in out and "owners (--so100-owner-power 0.5): so100_v1" in out and "0 captions with adult words left out" in out
    assert a["args"]["jepa_sample_cap"] == 1 and a["args"]["mix_shares"] == "droid=0.3,fractal=0" and "fractal" not in a["args"]["mix_used"]["rows"]
    log = [r for r in one if "jepa_fvu" in r and "loss" in r]
    assert log and all(0 <= r["jepa_capped"] <= 1 for r in log) and any(r["jepa_capped"] > 0 for r in log)
    assert all(abs(x["loss"]["jepa"] - y["loss"]["jepa"]) < 1e-3 for x, y in zip(log, [r for r in two if "jepa_fvu" in r and "loss" in r], strict=True))
    assert not torch.equal(a["model"]["jepa.head.2.weight"], c["model"]["jepa.head.2.weight"]) and any("jepa_capped" in d for r in one if "by_source" in r for d in r["by_source"].values())
    go("q-half", *TH.FLAGS, *TH.ALL, *new, "--stop-at", "2")
    said = go("q-other", *TH.FLAGS, *TH.ALL, *new, "--jepa-sample-cap", "0", copy="q-half", fail=True)
    assert "jepa_sample_cap=1, not 0" in said and "--allow-resume-changes" in said
    _, _, on = go("q-again", *TH.FLAGS, *TH.ALL, *new, copy="q-half")
    assert differs(on["model"], a["model"]) == [] and differs(on["opt"], a["opt"]) == []


# ---------- tools/build_hand_grounding.py ----------
CAM = (0.42, 0.75, 0.5, 0.48)          # fx / w, fy / h, cx / w, cy / h


def turn(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def hand(center):
    """21 keypoints of a flat hand (metres) whose wrist and four knuckles have their mean at `center`."""
    k = np.zeros((21, 3))
    for f, x in enumerate((-0.045, -0.03, -0.01, 0.01, 0.03)):                   # thumb, index, ..., little
        for j in range(4):
            k[1 + 4 * f + j] = x, -0.09 - 0.02 * j, 0
    return k - k[BG.PALM].mean(0) + np.asarray(center)


def moving(n=90, still=False):
    """A clip of n frames at 30 Hz: the head turns and walks, both hands move on their own paths in the world. (hands in the camera's frame,
    masks, C, R, the palms in the world)."""
    t = np.arange(n) / 30
    R = np.stack([turn("z", 8 * s) @ turn("x", -100 + 5 * s) @ turn("y", 4 * np.sin(s)) for s in t])
    C = np.stack([0.05 * t, 0.02 * t, 1.6 + 0 * t], 1)
    ahead = R[0] @ np.array([0, 0.05, 0.5]) + C[0]
    palms = {s: ahead + R[0] @ np.array([d, 0, 0]) + (0 if still else 1) * np.stack([0.05 * np.sin(2 * t + p), 0.03 * t, 0.04 * np.cos(t)], 1)
             for s, d, p in (("left", -0.12, 0), ("right", 0.12, 1))}
    cam = [np.stack([hand(R[i].T @ (palms[s][i] - C[i])) for i in range(n)]) for s in BG.SIDES]
    return cam, [np.ones(n, np.int64)] * 2, C, R, palms


def pixel(P, C, R, w=1280, h=720):
    """The same projection written the other way: a 3 x 4 matrix on homogeneous points, in pixels of the camera's own picture."""
    K = np.array([[CAM[0] * w, 0, CAM[2] * w], [0, CAM[1] * h, CAM[3] * h], [0, 0, 1]])
    E = np.linalg.inv(np.block([[R, C[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))[:3]
    u = K @ E @ np.append(P, 1)
    return u[:2] / u[2]


def test_projection():
    """The points are where a separately written camera matrix puts the hand's place in the world at that time, in the picture of now, to 1e-9 of the picture; on
    the 0-1000 grid they round to the nearest step, which is under a quarter of a pixel of the packed picture."""
    assert np.allclose(BG.project([0.1, -0.2, 0.5], (0.5, 1.0, 0.5, 0.5)), [0.6, 0.1]) and np.isnan(BG.project([0, 0, -1.0], CAM)).all() and np.isnan(BG.project([0, 0, 0.0], CAM)).all()
    cam, masks, C, R, palms = moving()
    frames = np.arange(0, 90, 6)
    c = BG.clip_rows(cam, masks, C, R, frames)
    seen = 0
    for kind, ahead in BG.ROWS.items():
        for side in BG.SIDES:
            for r in range(len(frames)):
                got = BG.answer_points(kind, c["palm"][side], c["ok"][side], c["C"], c["R"], CAM, r)
                if not 0 <= r + ahead[0] <= r + ahead[-1] < len(frames):
                    assert got == "past the clip's end"
                    continue
                want = np.array([pixel(palms[side][frames[r + k]], C[frames[r]], R[frames[r]]) for k in ahead]) / (1280, 720)
                assert not isinstance(got, str) and np.abs(got - want).max() < 1e-9, (kind, side, r, got)
                text = BG.fmt_trace(got, 1, 1)
                assert np.abs(np.array(BG.parse_points(text)) / 1000 - want).max() <= 0.0005 + 1e-9
                seen += 1
    assert seen == 2 * (15 + 10 + 5 + 7)
    later = BG.answer_points("point_1s", c["palm"]["right"], c["ok"]["right"], c["C"], c["R"], CAM, 2)          # not simply where that later picture has it
    then = pixel(palms["right"][frames[7]], C[frames[7]], R[frames[7]]) / (1280, 720)
    assert np.abs(later[0] - then).max() > 0.03


def test_left_out():
    """A hand that is hidden, stands still, jumps, leaves the picture or is behind the camera gives no question."""
    cam, masks, C, R, _ = moving()
    frames = np.arange(0, 90, 6)
    ask = lambda c, kind, r=4: BG.answer_points(kind, c["palm"]["left"], c["ok"]["left"], c["C"], c["R"], CAM, r)
    m = masks[0].copy()
    m[36] = 0                                                                     # row 6, between two points of a trace
    c = BG.clip_rows(cam, [m, m], C, R, frames)
    assert ask(c, "trace", 4) == ask(c, "point_1s", 3) == ask(c, "point", 6) == "hand not tracked" and not isinstance(ask(c, "point", 5), str)
    k, _, _, _, _ = moving(still=True)
    fixed = np.repeat(k[0][:1], 90, 0)
    c = BG.clip_rows([fixed, fixed], masks, np.zeros((90, 3)), np.repeat(np.eye(3)[None], 90, 0), frames)
    assert ask(c, "trace") == "stands still" and ask(c, "trace_path") == "stands still" and not isinstance(ask(c, "point_1s"), str)
    for shift, why in (((0.9, 0, 0), "outside the picture"), ((0, 0, -2.0), "hand not tracked")):
        c = BG.clip_rows([fixed + shift] * 2, masks, np.zeros((90, 3)), np.repeat(np.eye(3)[None], 90, 0), frames)
        assert ask(c, "point") == why
    jump = fixed.copy()
    jump[42:] += (0.3, 0, 0)
    c = BG.clip_rows([jump] * 2, masks, np.zeros((90, 3)), np.repeat(np.eye(3)[None], 90, 0), frames)
    assert ask(c, "trace") in ("jumps", "outside the picture") and ask(c, "point_1s", 4) in ("jumps", "outside the picture")
    with pytest.raises(ValueError):
        BG.clip_rows(cam, masks, C, R, [0, 90])


def quaternion(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def human_root(d, stores=("human1m_real", "human1m_studio", "egodex")):
    """Small stores in the packed layout: two train clips and a validation clip of 90 frames each, with the 30 Hz hands beside them."""
    g = np.random.default_rng(0)
    for store in stores:
        s = d / "datasets" / "v2" / store
        for sub in ("meta", "data", "frames"):
            (s / sub).mkdir(parents=True)
        units, cols, poses = [], [], []
        with tarfile.open(s / "frames" / "shard-0000.tar", "w", format=tarfile.USTAR_FORMAT) as tar:
            for e in range(3):
                clip = f"{'test/task/' if store == 'egodex' else ''}clip{e}"
                units.append(dict(episode=e, src_episode=clip, length=90, n_rows=15, archive="part1"))
                cam, masks, C, R, _ = moving()
                for r in range(15):
                    b = io.BytesIO()
                    Image.fromarray(np.kron(g.integers(0, 256, (16, 16, 3), np.uint8), np.ones((16, 16, 1), np.uint8))).save(b, "JPEG", quality=90)
                    info = tarfile.TarInfo(f"{e:07d}/{r:05d}.jpg")
                    info.size = len(b.getvalue())
                    tar.addfile(info, io.BytesIO(b.getvalue()))
                    cols.append(dict(episode=e, row=r, frame=6 * r, name=info.name))
                if store == "egodex":
                    write_notes(d / "notes" / "part1" / f"{clip}.hdf5", cam, C, R)
                else:
                    q = quaternion(R)
                    poses += [dict(id=clip, frame=i, left=cam[0][i].ravel().tolist(), right=cam[1][i].ravel().tolist(), left_mask=1, right_mask=1, cam_pos=C[i].tolist(), cam_quat=q[i].tolist())
                              for i in range(90)]
        with tarfile.open(s / "frames" / "shard-0000.tar") as tar:
            at = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
        t = {k: [c[k] for c in cols] for k in ("episode", "row", "frame")}
        pq.write_table(pa.table(dict(t, jpeg_offset=pa.array([at[c["name"]][0] for c in cols], pa.int64()), jpeg_size=pa.array([at[c["name"]][1] for c in cols], pa.int32()))),
                       s / "data" / "shard-0000.parquet")
        pq.write_table(pa.table(dict(episode=[0, 1, 2], split=["train", "train", "val"])), s / "meta" / "episodes.parquet")
        (s / "meta" / "plan.json").write_text(json.dumps(dict(shards=[units])))
        if store == "human1m_real":
            (s / "meta" / "cameras.json").write_text(json.dumps({u["src_episode"]: [CAM[0] * 1280, CAM[1] * 720, CAM[2] * 1280, CAM[3] * 720] for u in units}))
        if poses:
            (d / "poses30" / store).mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(poses), d / "poses30" / store / "shard-0000.parquet")
    return d


def write_notes(path, cam, C, R):
    """An EgoDex annotation file: 4 x 4 poses in a world with y up, joints by name."""
    import h5py
    import hand_pose as H
    path.parent.mkdir(parents=True, exist_ok=True)
    down = H.Y_UP.T                                                                # hand_pose turns y up into z up; here back
    pose = lambda p, r=None: np.concatenate([np.concatenate([np.broadcast_to(np.eye(3), (len(p), 3, 3)) if r is None else r, p[..., None]], 2),
                                             np.broadcast_to([[[0, 0, 0, 1.0]]], (len(p), 1, 4))], 1)
    with h5py.File(path, "w") as f:
        f["transforms/camera"] = pose(C @ down.T, down @ R)
        for side, K in zip(BG.SIDES, cam):
            world = np.einsum("nij,nkj->nki", R, K) + C[:, None]
            for j, name in enumerate(H.EGODEX_JOINTS):
                f[f"transforms/{side}{name}"] = pose(world[:, j] @ down.T)
                f[f"confidences/{side}{name}"] = np.ones(len(C))


def test_builder(tmp_path, capsys):
    """The whole job on three small stores: the schema of every other grounding set, readable by its loader's reader, the same twice, the points on the hand,
    EgoDex private and in a folder of its own, a manifest at the end only."""
    import imagetext as IT
    from imagetext_loader import TarReader
    root = human_root(tmp_path)
    go = lambda *a: BG.main([*map(str, a), "--root", str(root)])
    go("build", "--store", "human1m_real", "--poses30", root / "poses30", "--share", 1, "--workers", 1)
    with pytest.raises(SystemExit, match="not published"):
        go("build", "--store", "human1m_studio", "--poses30", root / "poses30")
    with pytest.raises(SystemExit, match="no records yet"):
        go("finish", "--set", "hand_human1m", "--stores", "human1m_real,human1m_studio")
    go("build", "--store", "human1m_studio", "--poses30", root / "poses30", "--share", 1, "--workers", 1, "--guessed-camera")
    with pytest.raises(SystemExit, match="--egodex-notes"):                        # nothing is downloaded unless asked
        go("build", "--store", "egodex", "--share", 1, "--workers", 1)
    go("build", "--store", "egodex", "--egodex-notes", root / "notes", "--share", 1, "--workers", 1)
    one, two = root / "derived/grounding/hand_human1m", root / "derived/grounding/hand_egodex"
    assert not (one / "manifest.json").exists()
    with pytest.raises(SystemExit, match="records on the disk"):
        go("finish", "--set", "hand_human1m", "--stores", "human1m_real")
    with pytest.raises(SystemExit, match="is made from"):
        go("finish", "--set", "hand_human1m", "--stores", "egodex")
    go("finish", "--set", "hand_human1m", "--stores", "human1m_real,human1m_studio")
    go("finish", "--set", "hand_egodex", "--stores", "egodex")
    a, b = (json.loads((x / "manifest.json").read_text()) for x in (one, two))
    assert not a["private"] and a["licence"] == "CC BY 4.0" and not (one / "PRIVATE.txt").exists()
    assert b["private"] and "PRIVATE" in b["notice"] and (two / "PRIVATE.txt").read_text().startswith("PRIVATE ONLY") and "private" in b["licence"]
    for name in ("hand_human1m", "hand_egodex"):
        go("check", "--set", name)
        go("sheet", "--set", name, "--to", root / f"{name}.png", "--n", 6)
        assert Image.open(root / f"{name}.png").size[0] == 4 * 392
    assert "PRIVATE ONLY" in capsys.readouterr().out
    files = sorted(one.glob("records/hand_human1m-*.parquet"))
    t = pa.concat_tables([pq.read_table(f) for f in files])
    assert t.schema == IT.record_schema() and len(t) == a["records"] > 40 and set(t["split"].to_pylist()) == {"train", "heldout"} and not list(root.rglob("*.tmp"))
    assert not any("egodex" in x for x in t["image_tar"].to_pylist()) and set(pq.read_table(next(two.glob("records/*.parquet")))["source"].to_pylist()) == {"hand_egodex"}
    cam, _, C, R, palms = moving()
    got, kinds = TarReader(root), set()
    for r in pa.concat_tables([t, pq.read_table(next(two.glob("records/*.parquet")))]).to_pylist():
        kind, store, rest = r["id"].split("/")[1:]
        ep, row, side = rest.split("-")
        shares = CAM if store == "human1m_real" else BG.STUDIO_CAMERA if store == "human1m_studio" else BG.EGODEX_CAMERA
        want = [BG.project((palms[side][6 * (int(row) + k)] - C[6 * int(row)]) @ R[6 * int(row)], shares) for k in BG.ROWS[kind]]
        pts = IT.parse_points(r["turns"][0]["a"])
        assert len(r["turns"]) == 1 and np.abs(np.array(pts) / 1000 - want).max() <= 0.00051, (r["id"], pts, want)
        assert (r["split"] == "heldout") == (int(ep) == 2) and side in r["turns"][0]["q"] and r["group"] == "H" and (r["width"], r["height"]) == (256, 256)
        assert Image.open(io.BytesIO(got.read(r["image_tar"], r["image_offset"], r["image_size"]))).size == (256, 256)
        kinds.add(kind)
    assert kinds == set(BG.ROWS)
    was = {f: f.read_bytes() for f in files}
    with pytest.raises(SystemExit, match="is whole"):
        go("build", "--store", "human1m_real", "--poses30", root / "poses30")
    for f in (one / "manifest.json", *files, *one.glob("reports/*")):
        f.unlink()
    go("build", "--store", "human1m_real", "--poses30", root / "poses30", "--share", 1, "--workers", 2)
    go("build", "--store", "human1m_real", "--poses30", root / "poses30", "--share", 1, "--workers", 1)          # again: kept
    assert files[0].read_bytes() == was[files[0]]
    with pytest.raises(SystemExit, match="was made with"):
        go("build", "--store", "human1m_real", "--poses30", root / "poses30", "--share", 0.5, "--workers", 1)


def test_share():
    """--share picks rows by a hash: about that share of them, and every row of a smaller share is one of a larger."""
    keys = [f"human1m_real/clip/{r}" for r in range(20_000)]
    small, large = ({k for k in keys if BG.stable_unit(f"hand-row/{k}") < x} for x in (0.05, 0.2))
    assert small < large and abs(len(large) / 20_000 - 0.2) < 0.01


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
