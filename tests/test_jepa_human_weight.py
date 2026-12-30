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
"""Tests of --jepa-human-weight and of the FVU by source in the training log (stages/02-base-vla/jepa_future.py; V2.md, section 5p). Small random models and
made-up data on the CPU; no weights of V-JEPA 2 are read.

  uv run tests/test_jepa_human_weight.py

"Before" is the code of $OPI_JEPA_HUMAN_REF (default REF), the last one without the flag.
"""
import json
import os
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent), str(REPO / "stages" / "06-v2-data")]
import jepa_future as J  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_v2_upgrades as T5  # noqa: E402
import test_v2 as T2  # noqa: E402
import v2 as W  # noqa: E402
from test_jepa_future import differs, enc, gen, runs, without  # noqa: E402, F401
from test_jepa_v2_upgrades import raws  # noqa: E402, F401

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_JEPA_HUMAN_REF", "fbee5eb")
MIX = "bridge=20,droid=20,fractal=10,so100_v1=10,holoassist=40"
KEYS = tuple(f"jepa_fvu{f}" for f in range(2)) + tuple(f"jepa_lm_fvu{f}" for f in range(2))


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before-human"), "the last commit before --jepa-human-weight in OPI_JEPA_HUMAN_REF")


def made(sources, scale=1.0, ok=None, seed=5):
    """(a prediction, a batch of targets): human video's changes, and what is predicted for them, times scale."""
    B, g = len(sources), gen(seed)
    s = torch.where(J.human_rows(dict(source=sources)), scale, 1.0)[:, None, None, None]
    delta, both, now = (torch.randn(B, k, 64, 8, generator=g) for k in (2, 2, 1))
    b = dict(source=sources, jepa_ok=torch.ones(B, 2, dtype=torch.bool) if ok is None else ok, jepa_delta=delta * s, jepa_both=both, jepa_now=now, has_video=torch.ones(B, dtype=torch.bool))
    return (0.3 * delta + 0.5 * torch.randn(B, 2, 64, 8, generator=g)) * s, dict(b, video_valid=b["jepa_ok"])


def with_weight(b, w):
    return dict(b, jepa_human=J.human_rows(b), jepa_human_weight=w)


ROWS = J.JepaRows(16, 4, 64, 8)
FIVE = ["bridge", "human1m_real", "droid+reason", "egodex+reason", "so100_v3"]


# ---------- the sums ----------
def test_names():
    """The human video sources are the loader's, by role and by the mix's group."""
    import sources as SR
    import v2_frames as F
    assert J.HUMAN == {n for n, s in SR.SOURCES.items() if s.role in ("video_only", "human_pose")} and set(F.MIX_GROUPS[F.HUMAN]) <= J.HUMAN
    assert J.human_rows(dict(source=FIVE)).tolist() == [False, True, False, True, False]


def test_two_ratios():
    """The loss is the two FVUs weighed by their samples; the size of human video's changes no longer counts; 1 for a copy."""
    ok = torch.ones(5, 2, dtype=torch.bool)
    ok[3, 1] = ok[4, 0] = False
    pred, b = made(FIVE, ok=ok)
    fvu = lambda rows, f: float((pred[rows, f] - b["jepa_delta"][rows, f]).pow(2).sum() / b["jepa_delta"][rows, f].pow(2).sum())
    robots, human = ([0, 2], [0, 2, 4]), ([1, 3], [1])
    for w in (0.0, 0.5, 1.0, 3.0):
        x = with_weight(b, w)
        n = J.count([x], human=w)
        assert n == 5 + 3 * w and n == float(J.ratios(x, ok)) and J.count([x, x], J.lm_ok, w) == 2 * n
        want = sum(len(robots[f]) * fvu(robots[f], f) + w * len(human[f]) * fvu(human[f], f) for f in (0, 1)) / n
        assert abs(float(ROWS.terms(pred, x)["jepa_sum"]) / n - want) < 1e-5
        assert abs(float(ROWS.terms(torch.zeros_like(pred), x)["jepa_sum"]) / n - 1) < 1e-6          # a copy of now
    plain, big = ROWS.terms(pred, b), ROWS.terms(*made(FIVE, 3.0, ok))
    assert abs(float(big["jepa_sum"]) - float(plain["jepa_sum"])) > 1e-2          # one ratio: a larger change weighs more
    assert abs(float(ROWS.terms(made(FIVE, 3.0, ok)[0], with_weight(made(FIVE, 3.0, ok)[1], 1.0))["jepa_sum"]) - float(ROWS.terms(pred, with_weight(b, 1.0))["jepa_sum"])) < 1e-4
    assert float(plain["jepa_sum"]) == float(ROWS.terms(pred, dict(b, source=["bridge"] * 5))["jepa_sum"])          # off: nobody asks for the source


@parametrize("part", ["rows", "joint"])
def test_who_pulls(part):
    """At 0 human video has no gradient and at 1 it has; without human video, or with nothing else, the loss is the one without the flag."""
    loss = lambda p, b: ROWS.terms(p, b)["jepa_sum"] if part == "rows" else J.joint_terms(p, b, b["jepa_ok"])["jepa_joint_sum"]

    def pull(sources, w):
        pred, b = made(sources)
        pred.requires_grad_(True)
        b = b if w is None else with_weight(b, w)
        x = loss(pred, b) / max(J.count([b], human=w), 1)
        x.backward()
        return float(x.detach()), pred.grad
    human = J.human_rows(dict(source=FIVE))
    zero, one = pull(FIVE, 0.0)[1].abs().sum((1, 2, 3)), pull(FIVE, 1.0)[1].abs().sum((1, 2, 3))
    assert (zero > 0).tolist() == (~human).tolist() and bool((one > 0).all())
    for sources in (["bridge", "droid", "fractal"], ["egodex", "holoassist", "human1m_real"]):
        (x, g), (y, h) = pull(sources, None), pull(sources, 1.0)
        assert abs(x - y) < 1e-6 and torch.allclose(g, h, atol=1e-7)
    x, g = pull(["egodex", "holoassist"], 0.0)          # a whole step of human video at 0
    assert x == 0 and not g.any()


def test_the_lms_queries(raws, enc):
    """The LM's queries take the same split, their joint target too."""
    m = T5.build()
    b = dict(J.with_targets(TJ.collate(raws), enc, joint=True), source=["bridge", "human1m_real", "droid", "epic_kitchens"])
    got = {}
    for w in (None, 0.0, 1.0):
        x = T5.ask(m, b if w is None else with_weight(b, w))
        T5.lm_pass(m, x)
        got[w] = {k: float(v.detach()) for k, v in J.lm_terms(dict(x, rows={}), 0.5).items()}
    ok = J.lm_ok(b)
    assert got[None]["jepa_lm_n"] == 2 and got[0.0]["jepa_lm_n"] == float(ok[[0, 2]].sum()) and got[1.0]["jepa_lm_n"] == float(ok.sum()) == got[1.0]["jepa_lm_frames"]
    assert all(got[None][k] == got[1.0][k] for k in got[None] if k not in ("jepa_lm_sum", "jepa_lm_n")) and got[0.0]["jepa_lm_sum"] < got[1.0]["jepa_lm_sum"]


def test_report():
    """by_source over two GPUs' sums: the groups, the change's shares, and a warning only after the warm-up and with enough samples."""
    a = {"droid": {"n": 100, "jepa_fvu0": [8.0, 10.0], "jepa_fvu1": [9.0, 10.0]}, "holoassist": {"n": 40, "jepa_fvu0": [33.0, 30.0], "jepa_fvu1": [30.0, 30.0]}, "soar": {"n": 9}}
    b = {"droid+reason": {"n": 5, "jepa_fvu0": [0.0, 0.0]}, "holoassist": {"n": 30, "jepa_fvu0": [0.0, 0.0], "jepa_fvu1": [3.0, 0.0]}, "epic_kitchens": {"n": 63, "jepa_fvu0": [2.0, 1.0]}}
    groups, worse = J.by_source([a, b], warm=True)
    assert groups["robots"] == dict(n=114, jepa_fvu=0.85, jepa_energy=round((10 / 41 + 10 / 40) / 2, 4)) and groups["human"]["n"] == 133
    assert abs(groups["robots"]["jepa_energy"] + groups["human"]["jepa_energy"] - 1) < 2e-4
    assert len(worse) == 1 and worse[0].startswith("holoassist: 1.100") and J.by_source([a, b])[1] == [] and J.by_source([{}, {}]) == ({}, [])


# ---------- whole runs ----------
FLAGS = ("--steps", "4", "--val-every", "2", "--quality-start", "9", "--source-losses", "2", *TJ.JEPA)
ALL = ("--jepa-joint", "0.5", "--jepa-lm-queries", "0.1", "--jepa-lm-warmup", "2", *T5.NEW, "--jepa-target-layer", "12")


def humans(runs):
    """runs(...) on a mix with 40% human video."""
    def go(*a, **k):
        old = os.environ.get("OPI_V2_MIX")
        T2.ENV["OPI_V2_MIX"] = MIX
        try:
            return T2._with_human(lambda: runs(*a, data="v2_frames:source", **k))
        finally:
            T2.ENV.pop("OPI_V2_MIX") if old is None else T2.ENV.update(OPI_V2_MIX=old)
    return go


def old_log(rows):
    """The log without what is new in it."""
    rows = [{k: v for k, v in r.items() if k not in ("jepa_groups", "jepa_worse_than_copy")} for r in rows]
    rows = [{**r, "by_source": {s: {k: v for k, v in d.items() if k not in KEYS} for s, d in r["by_source"].items()}} if "by_source" in r else r for r in rows]
    return [without(r) for r in rows if set(r) - {"step", "time"}]


@parametrize("flags", [("--flow-draws", "4", "--two-backward", "1"), (*ALL, "--two-backward", "1"), ("--jepa-bidir", "0.5")])
def test_off_is_before(runs, before, flags):
    """Without the flag, human video in the mix: every weight, average, optimiser state, random stream and log line of the code before it. A checkpoint of that code
    goes on here to the same end."""
    go, name = humans(runs), flags[-2].strip("-") + str(len(flags))
    _, was, old = go(f"h-was-{name}", *FLAGS, *flags, old=before)
    _, now, new = go(f"h-now-{name}", *FLAGS, *flags)
    assert differs(old, new) == [] and [without(r) for r in was] == old_log(now)
    assert "jepa_human_weight" not in old["args"] and new["args"]["jepa_human_weight"] is None
    go(f"h-half-{name}", *FLAGS, *flags, "--stop-at", "2", old=before)
    _, _, on = go(f"h-on-{name}", *FLAGS, *flags, copy=f"h-half-{name}")
    assert all(differs(old[k], on[k]) == [] for k in ("model", "opt", "eval_ema"))


def test_nothing_moves_the_mix_cache(before):
    import mix_cache as MC
    files = lambda root: {str(p.relative_to(root.parent)): p.read_bytes() for pat in MC.CODE for p in root.parent.glob(pat)}
    assert files(before) == files(HERE) and len(files(HERE)) > 10


def test_run(runs):
    """With the flag: it trains, logs both groups and each source, at 0 too; one backward or two and one process or two give the same losses; a resume with
    another weight must be meant."""
    go = humans(runs)
    out, one, a = go("w-one", *FLAGS, *ALL, "--jepa-human-weight", "1")
    _, two, b = go("w-two", *FLAGS, *ALL, "--jepa-human-weight", "1", "--two-backward", "1")
    _, dist, _ = go("w-ranks", *FLAGS, *ALL, "--jepa-human-weight", "1", "--two-backward", "1", procs=2)
    _, off, c = go("w-off", *FLAGS, *ALL)
    _, zero, d = go("w-zero", *FLAGS, *ALL, "--jepa-human-weight", "0")
    log = lambda rows: [r for r in rows if "jepa_fvu" in r and "loss" in r]
    for other in (two, dist):
        for x, y in zip(log(one), log(other), strict=True):
            assert abs(x["loss"]["jepa"] - y["loss"]["jepa"]) < 1e-3 and all(abs(x[k] - y[k]) < 1e-3 for k in ("jepa_fvu", "jepa_lm_loss", "jepa_lm_fvu", "jepa_joint_loss")), (x, y)
    assert max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) for k in a["model"]) < 1e-5
    heads = [x["model"]["jepa.head.2.weight"] for x in (a, c, d)]
    assert not torch.equal(heads[0], heads[1]) and not torch.equal(heads[0], heads[2])
    for rows in (one, off, zero):
        by = [r["by_source"] for r in rows if "by_source" in r]
        groups = [r["jepa_groups"] for r in rows if "jepa_groups" in r]
        assert len(by) == len(groups) == 2 and all(abs(sum(x["jepa_energy"] for x in g.values()) - 1) < 1e-3 for g in groups)
        assert any(set(g) == {"robots", "human"} for g in groups), groups          # four samples a step: a window can miss one kind
        for d_, g in zip(by, groups):
            assert all(k in d_["holoassist"] for k in KEYS) == ("human" in g) and any(KEYS[0] in x for n, x in d_.items() if n != "holoassist") == ("robots" in g), (d_, g)
            if "human" in g:
                assert abs(g["human"]["jepa_fvu"] - (d_["holoassist"]["jepa_fvu0"] + d_["holoassist"]["jepa_fvu1"]) / 2) < 2e-5
    assert "future: robots" in out or "future: human" in out
    go("w-half", *FLAGS, *ALL, "--jepa-human-weight", "1", "--stop-at", "2")
    said = go("w-other", *FLAGS, *ALL, copy="w-half", fail=True)
    assert "jepa_human_weight=1.0, not None" in said and "--allow-resume-changes" in said
    _, _, on = go("w-on", *FLAGS, *ALL, "--jepa-human-weight", "1", copy="w-half")
    assert differs(on["model"], a["model"]) == [] and differs(on["opt"], a["opt"]) == []


@parametrize("flags,why", [(("--jepa-human-weight", "-0.5"), "0 or more"), (("--jepa-human-weight", "nan"), "0 or more"), (("--jepa-human-weight", "inf"), "0 or more"),
                           (("--jepa-future", "0", "--jepa-human-weight", "1"), "--jepa-human-weight needs --jepa-future 1")])
def test_refused(flags, why, capsys):
    import train as T
    with pytest.raises(SystemExit):
        T.parse_args(["--stage", "2b", "--recipe", "v2", "--no-video", "--jepa-future", "1", *flags])
    assert why in capsys.readouterr().err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
