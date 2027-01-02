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
"""Tests of the fixes that followed the two audits of 2 January: --jepa-global-denom (V2.md, section 5p), the warning about --reason-denom, FlashAttention 4 on several GPUs,
the start without $OPI_V2_MIX, and the held-out tasks of the paired sets. Small random models and made-up data on the CPU; no weights of V-JEPA 2 are read.

  uv run tests/test_wave1_hardening.py
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent), str(REPO / "stages" / "06-v2-data")]
import jepa_future as J  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_human_weight as TH  # noqa: E402
import test_jepa_v2_upgrades as T5  # noqa: E402
import test_v2 as T2  # noqa: E402
import train as T  # noqa: E402
from test_jepa_future import before, runs  # noqa: E402, F401

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
ONE = SimpleNamespace(rank=0, world=1, add=lambda t: t)          # multigpu.Dist of one process


# ---------- 1. --jepa-global-denom: the sums ----------
def step_of(n=32, seed=5):
    """(predictions, targets) of a step of 32 samples, a third of them human video with three times the change, one robot with forty times, some frames past their end."""
    g = TJ.gen(seed)
    ok = torch.rand(n, 2, generator=g) > 0.15
    pred, b = TH.made([["droid", "holoassist", "so100_v4"][i % 3] for i in range(n)], 3.0, ok, seed)
    size = torch.ones(n)
    size[2] = 40.0
    grow = size[:, None, None, None]
    return pred * grow, dict(b, jepa_delta=b["jepa_delta"] * grow, jepa_ok=ok)


def part(b, i, j):
    return {k: v[i:j] for k, v in b.items()}


def losses(pred, b, cuts, weight, cap, whole):
    """(the FVU's sum, the joint target's, the FVU's gradient, what the step divides by) of one step in micro-batches of `cuts` samples."""
    pred = pred.clone().requires_grad_(True)
    ends = np.cumsum([0, *cuts])
    bs = [part(b, i, j) for i, j in zip(ends, ends[1:])]
    over = J.over_step(bs, ONE, 40, cap) if whole else {}          # 40: more places than samples, as with --sort-buckets
    fvu = joint = 0.0
    for x, i, j in zip(bs, ends, ends[1:]):
        x = dict(x, **over)
        if weight is not None:
            x = TH.with_weight(x, weight)
        if cap:
            x = dict(x, jepa_cap=cap, jepa_cap_human=J.human_rows(x))
        fvu = fvu + TH.ROWS.terms(pred[i:j], x)["jepa_sum"]
        joint = joint + J.joint_terms(pred[i:j], x, x["jepa_ok"], x.get("jepa_whole"))["jepa_joint_sum"]
    fvu.backward()
    n = J.whole_count(np.sum([J.frames_by_kind([x]) for x in bs], 0).tolist(), weight) if whole else J.count(bs, human=weight)
    return float(fvu.detach()), float(joint.detach()), pred.grad, n


@parametrize("cap", [0.0, 4.0])
@parametrize("weight", [None, 0.0, 1.0, 0.5])
def test_the_cut_does_not_matter(weight, cap):
    """1+31, 16+16 and other cuts: the same loss and the same gradient, which are those of one micro-batch of all 32. Without the flag they are not."""
    pred, b = step_of()
    want = losses(pred, b, [32], weight, cap, False)
    for cuts in ([32], [1, 31], [16, 16], [31, 1], [8] * 4, [1] * 32):
        got = losses(pred, b, cuts, weight, cap, True)
        assert got[3] == want[3] and all(abs(x - y) < 1e-5 * abs(y) for x, y in zip(got[:2], want[:2])), (cuts, got, want)
        assert float((got[2] - want[2]).norm() / want[2].norm()) < 1e-5, cuts
    a, c = (losses(pred, b, cuts, weight, cap, False) for cuts in ([1, 31], [16, 16]))
    assert abs(a[0] / a[3] - c[0] / c[3]) > 5e-5 and float((a[2] / a[3] - c[2] / c[3]).norm() / (c[2] / c[3]).norm()) > 1e-2


@parametrize("weight", [None, 1.0])
def test_a_copy_scores_one(weight):
    """A prediction of no change scores 1, also when a micro-batch, a group or a whole future frame has no target at all."""
    pred, b = step_of()
    for none in (lambda ok: ok, lambda ok: ok.index_fill(0, torch.arange(16), False), lambda ok: ok & torch.tensor([True, False]), lambda ok: ok & False,
                 lambda ok: ok & ~J.human_rows(b)[:, None]):
        x = dict(b, jepa_ok=none(b["jepa_ok"]))
        x["video_valid"] = x["jepa_ok"]
        got = losses(torch.zeros_like(pred), x, [1, 15, 16], weight, 4.0, True)
        assert abs(got[0] / max(got[3], 1) - bool(x["jepa_ok"].any())) < 1e-5 and not got[2].isnan().any(), got


def test_argument(capsys):
    """Off by default; it needs --jepa-future 1; a resume never changes it, and a checkpoint from before the flag had it off."""
    base = ["--stage", "2b", "--recipe", "v2", "--no-video"]
    off, on = (T.parse_args([*base, "--jepa-future", "1", *more]) for more in ((), ("--jepa-global-denom", "1")))
    assert (off.jepa_global_denom, on.jepa_global_denom) == (0, 1)
    old = {k: v for k, v in vars(off).items() if k != "jepa_global_denom"}
    assert J.check_resume(off, old) == J.check_resume(off, vars(off)) == J.check_resume(on, vars(on)) == ([], [])
    assert J.check_resume(on, old) == (["jepa_global_denom=0, not 1"], []) and J.check_resume(off, vars(on)) == (["jepa_global_denom=1, not 0"], [])
    with pytest.raises(SystemExit):
        T.parse_args([*base, "--jepa-global-denom", "1"])
    assert "--jepa-global-denom needs --jepa-future 1" in capsys.readouterr().err


# ---------- 2. whole steps on two processes ----------
WRAP = """
import os, runpy, sys
sys.path.insert(0, os.path.dirname(sys.argv[1]))
import torch
import fast_lm as FL
from torch.optim.optimizer import register_optimizer_step_pre_hook
import vla as V
real, built, kept = FL.turn_on_varlen, V.build, {}
FL.turn_on_varlen = lambda device, compiled=False: real(device, reference=True)

def build(*a, **k):
    m = kept["m"] = built(*a, **k)
    g = torch.Generator().manual_seed(3)          # the predictions have left their zeros, so that every weight of the rows has a gradient
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.startswith("jepa") and not p.is_meta and not p.any():          # rank 0 holds them until they are sharded
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return m
V.build = build

def keep(opt, args, kwargs):
    whole = lambda t: t.full_tensor() if hasattr(t, "full_tensor") else t
    got = {n: whole(p.grad).detach().clone() for n, p in kept["m"].named_parameters() if p.grad is not None and n.startswith("jepa")}
    if os.environ.get("RANK", "0") == "0" and not os.path.exists(os.environ["OPI_T_GRADS"]):
        torch.save(got, os.environ["OPI_T_GRADS"])
register_optimizer_step_pre_hook(keep)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@fixture
def grads(runs, tmp_path, monkeypatch):  # noqa: F811
    """go(name, *flags, procs): (the first step's gradients of the future's own weights, its log line), on a mix with human video."""
    (tmp_path / "wrap.py").write_text(WRAP)
    plain = subprocess.run

    def run(cmd, *a, **k):
        at = next((i for i, x in enumerate(cmd) if str(x).endswith("train.py")), None)
        if at is not None:
            cmd = [*cmd[:at], str(tmp_path / "wrap.py"), *cmd[at:]]
            k["env"] = {**k["env"], "OPI_T_GRADS": os.environ["OPI_T_GRADS"]}
        return plain(cmd, *a, **k)
    monkeypatch.setattr(subprocess, "run", run)

    def go(name, *flags, procs=1):
        monkeypatch.setenv("OPI_T_GRADS", str(tmp_path / f"{name}.pt"))
        out, rows, _ = TH.humans(runs)(name, *flags, procs=procs)
        return torch.load(tmp_path / f"{name}.pt"), next(r for r in rows if "jepa_fvu" in r), out
    return go


STEP = ("--steps", "1", "--val-every", "0", "--quality-start", "99", "--clip", "1e9", "--batch", "16", "--micro-batch", "4", "--wrist", "1", "--wrong-instruction", "0.4",
        "--fail-policy", "none", "--two-backward", "1", "--sparse-last-lm", "1", "--varlen-lm", "1", "--jepa-lm-fast", "1",
        "--jepa-joint", "0.5", "--jepa-lm-queries", "0.1", "--jepa-lm-warmup", "0", "--jepa-lm-hide-fast", "1", *T5.NEW, "--jepa-target-layer", "12",
        "--no-video", "--jepa-future", "1", "--jepa-action-warm-steps", "1000")          # the actions do not read the rows yet: no noise in these gradients
SPLIT = ("--balance-ranks", "1", "--lm-nograd-split", "1")


def far(a, b):
    """The largest relative distance of two steps' gradients, over the weights."""
    assert a.keys() == b.keys() and len(a) > 10
    top = max(float(v.norm()) for v in a.values())
    return max(float((a[k].float() - b[k].float()).norm()) / max(float(a[k].norm()), 1e-3 * top) for k in a)


@parametrize("more", [(), ("--jepa-human-weight", "1", "--jepa-sample-cap", "4")], ids=["plain", "human-weight"])
def test_ranks_balanced_or_not(grads, more):
    """Two processes (gloo), the step's draws shared out as drawn or by cost: with the flag every gradient of the future's weights is the same to 1e-5, sorted by length
    too, and the one process's. Without it they are another loss's."""
    got = {n: grads(f"{n}-{len(more)}", *STEP, *more, "--jepa-global-denom", str(int(n[:2] == "on")), *extra, procs=procs) for n, extra, procs in (
        ("on-plain", (), 2), ("on-split", SPLIT, 2), ("on-sorted", (*SPLIT, "--sort-buckets", "1", "--micro-batch", "8"), 2), ("on-single", (), 1), ("off-plain", (), 2), ("off-split", SPLIT, 2))}
    assert "future, ratios: over the samples of the whole step" in got["on-split"][2] and "future, ratios" not in got["off-split"][2] and "balanced by estimated cost" in got["on-split"][2]
    d = {n: far(got["on-plain"][0], got[n][0]) for n in ("on-split", "on-sorted", "on-single")}
    off = far(got["off-plain"][0], got["off-split"][0])
    print(f"{more or 'plain'}: with the flag {', '.join(f'{k} {v:.1e}' for k, v in d.items())}; without it {off:.1e}")
    assert max(d.values()) < 1e-5 and off > 1e-4, (d, off)
    for n in ("on-split", "on-sorted", "on-single"):
        x, y = got["on-plain"][1], got[n][1]
        assert abs(x["loss"]["jepa"] - y["loss"]["jepa"]) < 2e-5 and all(abs(x[k] - y[k]) < 2e-5 for k in ("jepa_lm_loss", "jepa_joint_loss")), (x, y)


def test_off_is_before(runs, tmp_path_factory):  # noqa: F811
    """Without the flag, human video in the mix: every weight, average, optimiser state, random stream and log line of the code of 2c25d66."""
    old_code = TJ.code_of(os.environ.get("OPI_WAVE1_REF", "2c25d66"), tmp_path_factory.mktemp("before-wave1"), "the last commit before these fixes in OPI_WAVE1_REF")
    go, flags = TH.humans(runs), (*TH.FLAGS, *TH.ALL, "--jepa-human-weight", "1", "--jepa-sample-cap", "4", "--two-backward", "1")
    _, was, old = go("w1-was", *flags, old=old_code)
    _, now, new = go("w1-now", *flags)
    assert TJ.differs(old, new) == [] and [TJ.without(r) for r in was] == [TJ.without(r) for r in now]
    assert set(new["args"]) - set(old["args"]) == {"jepa_global_denom"}


def test_runs_with_it(runs):  # noqa: F811
    """It trains; a stop and a resume are the run without one, bit for bit; encoding ahead gives the same; a resume without it is refused, even with --allow-resume-changes."""
    go, flags = TH.humans(runs), (*TH.FLAGS, *TH.ALL, "--jepa-human-weight", "1", "--jepa-sample-cap", "4", "--two-backward", "1")
    on = (*flags, "--jepa-global-denom", "1")
    _, rows, a = go("g-one", *on)
    assert all(np.isfinite(r["loss"]["jepa"]) for r in rows if "jepa_fvu" in r)
    go("g-half", *on, "--stop-at", "2")
    _, _, b = go("g-on", *on, copy="g-half")
    _, _, c = go("g-ahead", *on, "--jepa-prefetch", "1", "--device-prefetch", "1")
    assert TJ.differs(a["model"], b["model"]) == [] and TJ.differs(a["opt"], b["opt"]) == [] and TJ.differs(a["model"], c["model"]) == []
    said = go("g-refused", *flags, "--allow-resume-changes", copy="g-half", fail=True)
    assert "jepa_global_denom=1, not 0" in said


# ---------- 3. --reason-denom ----------
def test_reason_drift():
    """Judged on 500 steps at a time, only with a set divisor and only beyond 10%. One log line's steps say little: they write 137 to 729 tokens."""
    for mean in (390, 428, 352):
        seen = [mean * 500, 500]
        assert T.reason_drift(seen, 390, 5000) is None and seen == [0, 0]
    for seen, denom in (([900 * 499, 499], 390), ([0, 0], 390), ([900 * 5000, 5000], 0), ([900 * 5000, 5000], None)):
        was = list(seen)
        assert T.reason_drift(seen, denom, 5000) is None and seen == was
    for mean, times in ((430, "1.10"), (350, "0.90"), (780, "2.00"), (0, "0.00")):
        seen = [mean * 525, 525]
        said = T.reason_drift(seen, 390, 1000)
        assert said.startswith("WARNING step 1000: the last 525 steps wrote") and f"{mean:.1f} reasoning tokens" in said and "--reason-denom is 390" in said and f"weighs {times} times" in said
        assert seen == [0, 0] and T.reason_drift(seen, 390, 1001) is None
    draw = np.random.default_rng(0).gamma(4.7, 390 / 4.7, (200, 500))          # steps that differ as the real ones do, around the right number: no false alarm in 100,000
    assert 120 < np.percentile(draw, 5) < 170 and 700 < np.percentile(draw, 95) < 760 and not any(T.reason_drift([x.sum(), 500], 390, 500) for x in draw)


def test_reason_drift_in_a_run(tmp_path):
    """train.py prints it at its log lines, for a divisor that is far off, and not for the number the steps write."""
    (tmp_path / "go.py").write_text(f"import sys\nsys.path.insert(0, {str(HERE)!r})\nimport train\ntrain.REASON_DRIFT_OVER = 2\ntrain.main()\n")
    T2.smoke_data.make_root(T2.DATA)

    def go(name, denom):
        p = subprocess.run([sys.executable, str(tmp_path / "go.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--run-id", name, "--out", str(tmp_path / name), "--page-out",
                            str(tmp_path / "page"), "--data-root", str(T2.DATA), "--steps", "5", "--freeze-steps", "0", "--val-every", "0", "--no-video", "--reason-denom", str(denom)],
                           cwd=REPO, env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
        return [x for x in p.stdout.splitlines() if "--reason-denom is" in x]
    far_off = go("far", 100_000)
    assert len(far_off) == 2 and [x.split(":")[0] for x in far_off] == ["WARNING step 2", "WARNING step 4"] and all("the last 2 steps" in x for x in far_off), far_off
    assert go("none", 0) == []


# ---------- 4. FlashAttention 4 on several GPUs ----------
def test_fa4_guard(monkeypatch, capsys):
    args = ["--smoke", "--stage", "2b", "--recipe", "v2", "--run-id", "x", "--flash-attn-impl"]
    monkeypatch.delenv("OPI_ALLOW_FA4", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert T.parse_args([*args, "FA4"]).flash_attn_impl == "FA4" and T.parse_args([*args, "FA3", "--gpus", "2"]).flash_attn_impl == "FA3"
    for env in (None, "0"):
        monkeypatch.setenv("OPI_ALLOW_FA4", env) if env else None
        with pytest.raises(SystemExit):
            T.parse_args([*args, "FA4", "--gpus", "2"])
        assert "OPI_ALLOW_FA4=1" in capsys.readouterr().err
    monkeypatch.setenv("OPI_ALLOW_FA4", "1")
    assert T.parse_args([*args, "FA4", "--gpus", "2"]).flash_attn_impl == "FA4"


def test_fa4_resume(monkeypatch, capsys):
    """A resume may not change the attention kernels by accident; a checkpoint from before the flag had none."""
    args = ["--stage", "2b", "--recipe", "v2", "--flash-attn-impl"]
    off, on = T.parse_args(args[:-1]), T.parse_args([*args, "FA4"])
    old = {k: v for k, v in vars(off).items() if k != "flash_attn_impl"}
    for a, was, said in ((on, old, "flash_attn_impl=none, not FA4"), (on, vars(off), "flash_attn_impl=none, not FA4"), (off, vars(on), "flash_attn_impl=FA4, not none")):
        with pytest.raises(SystemExit) as e:
            T.check_resume_args(a, dict(was))
        assert said in str(e.value) and "--allow-resume-changes" in str(e.value)
    for a, was in ((off, old), (on, vars(on))):
        T.check_resume_args(a, dict(was))
    on.allow_resume_changes = True
    capsys.readouterr()
    T.check_resume_args(on, old)
    assert "flash_attn_impl=none, not FA4" in capsys.readouterr().out


# ---------- 5. a start without $OPI_V2_MIX ----------
def test_so100_v4_left_out(tmp_path, capsys):
    """The store is there and the mix has no share for it: refused, or a warning with --allow-mix-drift. Nothing to say where it has one or the store is not there."""
    a = SimpleNamespace(data_root=str(tmp_path), allow_mix_drift=False)
    old, new, text, zero = (SimpleNamespace(share=s) for s in (dict(bridge=1.0), dict(bridge=0.5, so100_v4=0.5), {"bridge": 0.5, "so100_v4+reason": 0.5}, dict(bridge=1.0, so100_v4=0.0)))
    T.check_v4(a, old)
    at = tmp_path / "datasets" / "v2" / "so100_v4" / "meta"
    at.mkdir(parents=True)
    T.check_v4(a, old)          # a folder alone is no store
    (at / "stats.json").write_text("{}")
    for src in (old, zero):
        with pytest.raises(SystemExit) as e:
            T.check_v4(a, src)
        assert "so100_v4 is on the disk" in str(e.value) and "OPI_V2_MIX" in str(e.value) and "--allow-mix-drift" in str(e.value)
    T.check_v4(a, new)
    T.check_v4(a, text)
    assert capsys.readouterr().out == ""
    a.allow_mix_drift = True
    T.check_v4(a, old)
    assert capsys.readouterr().out.startswith("WARNING --allow-mix-drift: so100_v4 is on the disk")
    T.check_v4(a, new)
    assert capsys.readouterr().out == ""


def test_so100_v4_left_out_of_a_run(tmp_path):
    """train.py itself, on the smoke stores with the older mix: it stops right after the mix, and goes on with the flag."""
    T2.smoke_data.make_root(T2.DATA)
    T2.smoke_data.make_v2_root(T2.DATA)
    at = T2.DATA / "datasets" / "v2" / "so100_v4"
    assert not at.exists()
    env = {**T2.ENV, "PYTHONPATH": str(REPO / "stages" / "06-v2-data"), "OPI_V2_ALLOW_NO_FAST": "1", "OPI_V2_LABELS": "off", "OPI_V2_RESEARCH_UNFILTERED": "1", **T2.NO_FILTERS}
    env.pop("OPI_V2_MIX", None)

    def go(name, *more):
        p = subprocess.run([sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--run-id", name, "--out", str(tmp_path / name), "--page-out",
                            str(tmp_path / "page"), "--data-root", str(T2.DATA), "--v2-data", "v2_frames:source", "--steps", "1", "--val-every", "0", "--no-video", *more],
                           cwd=REPO, env=env, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    try:
        (at / "meta").mkdir(parents=True)
        (at / "meta" / "stats.json").write_text("{}")
        code, said = go("stops")
        assert code != 0 and "this is the older mix" in said and "step 1" not in said, said[-3000:]
        code, said = go("goes-on", "--allow-mix-drift")
        assert code == 0 and "WARNING --allow-mix-drift: so100_v4 is on the disk" in said, said[-3000:]
    finally:
        shutil.rmtree(at)


# ---------- 6. the held-out tasks of the paired sets ----------
def test_held_out_tasks_of_the_whole_store(tmp_path):
    """ArmnetBench's two stores: a task with its wins in training and a failure in validation stays in validation when the run asks for so100_v4. What the whole
    store never won, or a person alone did, still goes; training is judged on itself, as before, and so is validation in every other run."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import stats_v2
    import test_v2_fixes as TF
    import v2_frames as F
    pairs = ("armnetbench", "armnetbench_fail")
    # [(text, split, policy_type)] of the wins and of the failures
    eps = dict(armnetbench=[("Both.", "train", "act"), ("Both.", "val", "act"), ("Won in training", "train", "act"), ("lost in training", "val", "act"),
                            ("a person's", "train", "teleoperated"), ("Never lost", "train", "act"), ("never lost", "val", "act")],
               armnetbench_fail=[("both", "train", "act"), ("both", "val", "act"), ("won in training.", "val", "act"), ("Lost in training.", "train", "act"),
                                 ("A person's", "val", "act"), ("never won", "train", "act"), ("never won", "val", "act")])
    with contextlib.redirect_stdout(io.StringIO()):
        for name in pairs:
            d = TF.make_store(tmp_path, name, [TF.episode(20, robot="so101", fps=20.0, step=4, text=t, split=s, success=name == "armnetbench") for t, s, _ in eps[name]]) / name
            t = pq.read_table(d / "meta" / "episodes.parquet")
            pq.write_table(t.append_column("policy_type", pa.array([who for _, _, who in eps[name]])), d / "meta" / "episodes.parquet")
            if name.endswith("_fail"):
                (d / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(d, tmp_path)))

    def rated(split, mix=None):
        """{outcome: the tasks that give value data}, and what was printed."""
        log = io.StringIO()
        with TF.clean_env(**({"OPI_V2_MIX": mix} if mix else {})), contextlib.redirect_stdout(log):
            got = F.build_mix(split, SimpleNamespace(data_root=str(tmp_path)), root=tmp_path, bridge=False, weights={n: 1.0 for n in pairs})
        out = {True: set(), False: set()}
        for s in got.sets:
            for k in range(len(s)):
                v = s.get(k)["value"]
                if v is not None:
                    out[v["success"]].add(v["task"])
        return out, log.getvalue(), got
    asked = "armnetbench=1,armnetbench_fail=1,so100_v4=1"
    both = {True: {"both"}, False: {"both"}}
    assert rated("train")[0] == rated("train", asked)[0] == both and rated("val")[0] == both
    got, said, _ = rated("val", asked)
    assert got == {True: {"both", "lost in training"}, False: {"both", "won in training"}}, got
    assert "its training split included" in said and "its training split included" not in rated("val")[1]
    again = [rated("val", asked)[2] for _ in range(2)]
    assert [s.rows.tolist() if s.rows is not None else None for s in again[0].sets] == [s.rows.tolist() if s.rows is not None else None for s in again[1].sets]


def test_held_out_pairs():
    """one_sided: the other split's half of a pair goes with its task, is never named itself, and takes its own half along."""
    import v2_frames as F
    s = F.V2Source.__new__(F.V2Source)
    s.rows = None
    s.f = SimpleNamespace(ep=np.arange(4), domain="x_paired", unrated=set(), match_group={}, success={0: True, 1: False, 2: True, 3: False}, task=dict(enumerate("abcd")), pair={2: 7, 3: 8})
    s.f.elsewhere = {10: (False, "a", None, None), 11: (True, "b", None, None), 12: (False, "c", None, None), 13: (True, "d", None, 9), 14: (False, "lost alone", None, 9)}
    assert F.one_sided({"x": s}) == {"x": {3}}          # d's only win was the other half of a task that was never won
    del s.f.elsewhere
    assert F.one_sided({"x": s}) == {"x": {0, 1, 2, 3}}


# ---------- 7. the mix cache ----------
def test_older_runs_keep_their_mix_cache():
    """mix_cache_same.json vouches for the files that this changes; its test on whole mixes is in test_so100_v4_data.py."""
    import mix_cache as MC
    assert json.loads((REPO / "stages" / "06-v2-data" / "mix_cache_same.json").read_text()) == MC.same_as("ab3d47e27a47b5e8c6145e779e905c802b0dd0b5")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
