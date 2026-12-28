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
"""Laptop tests of what a score says and whose it is (the eval audit of 26 December), on test_v2.py's small models and
made-up data. CPU only.

  uv run stages/02-base-vla/test_eval.py              # every test
  uv run stages/02-base-vla/test_eval.py -k ema       # only tests whose name holds "ema"

  the evaluation EMA   --ema loads train.py --eval-ema's weights or nothing: a resumable checkpoint's "ema" is the self-flow
                       teacher; an EMA with holes and a sharded checkpoint are refused; the gate says which weights it scored
  the value checks     a V that knows only the source scores 0.5 where it is judged; ranges over whole episodes; the mean
                       over the paired domains
  what is the truth    copycat and view checks take successful demonstrations only; the wrist-turn frames come from sources
                       that train the policy
  the policy server    a new instruction halfway starts a new plan; a text cut at the token cap is reported
  small tools          part3/compare.py over several sources; compare_ckpts.py's own processes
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
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import smoke_data  # noqa: E402
import test_v2 as T2  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

DATA, OUT, RUN = T2.DATA, T2.OUT, "eval-tests"


def refused(fn, *say, error=SystemExit):
    """fn() raises `error`, and the text holds each of `say`."""
    try:
        fn()
    except error as e:
        assert all(s in str(e) for s in say), f"{say} not in: {e}"
        return str(e)
    raise AssertionError(f"not refused ({say})")


def the_run() -> tuple[Path, str]:
    """A small v2 run, stopped after 4 of 6 steps: latest.pt with a self-flow teacher and an evaluation EMA, and weights/ of step 4."""
    if "run" not in T2._CACHE:
        smoke_data.make_v2_root(DATA)
        T2._fresh(RUN)
        T2._CACHE["run"] = T2._v2_loader_run(["--steps", "6", "--val-every", "2", "--weights-every", "2", "--stop-at", "4"], RUN)
    return OUT / RUN, T2._CACHE["run"]


def serve(path, ema):
    import sim_server as SS
    return SS.load_model(argparse.Namespace(random=None, ckpt=str(path), ema=ema, tiny=False))


# ---------- whose weights ----------
def test_ema_of_latest():
    """--ema on ckpt/latest.pt. Its "ema" is the self-flow teacher, under the names of the model's own weights: --ema used to load
    those, leave every other weight raw and call the result "EMA (?)". Now the policy server and the gate load the evaluation EMA,
    the same weights that weights/step<N>.pt of that step gives, up to bfloat16."""
    import gate as G
    run, _ = the_run()
    latest, kept = run / "ckpt" / "latest.pt", run / "weights" / "step0000004.pt"
    ck = torch.load(latest, weights_only=False)
    shadow, teacher = ck["eval_ema"]["shadow"], ck["ema"]
    assert ck["step"] == 4 and "ema_info" not in ck and len(set(teacher) & set(shadow)) > 50
    raw, info = serve(latest, False)
    params = dict(raw.named_parameters())
    # the bug: the teacher's names all exist in the model, so nothing told it apart, and every weight it lacks stayed raw
    was, _ = serve(latest, False)
    was.load_state_dict({**was.state_dict(), **teacher}, strict=True)
    left_raw = [n for n, p in was.named_parameters() if n in shadow and torch.equal(p, params[n]) and not torch.equal(p, shadow[n].to(p.dtype))]
    assert info["weights"] == "raw" and set(teacher) <= set(raw.state_dict()) and len(left_raw) > 100, len(left_raw)
    refused(lambda: V.apply_ema(raw, teacher), "lacks", "trained weights", error=ValueError)
    out = {}
    for name, m in (("server", serve(latest, True)), ("gate", (G.load_checkpoint_model(latest, "cpu", ema=True)[0], None))):
        m, info = m
        assert info is None or info["weights"] == "EMA (0.9998)", info
        for n, p in m.named_parameters():
            assert torch.equal(p, (shadow[n] if n in shadow else params[n]).to(p.dtype)), (name, n)
        assert not any(torch.equal(p, params[n]) for n, p in m.named_parameters() if n in left_raw), name
        out[name] = sum(not torch.equal(p, params[n]) for n, p in m.named_parameters())
    assert out["server"] == out["gate"] >= len(left_raw), out
    a, b = (dict(serve(f, True)[0].named_parameters()) for f in (latest, kept))
    assert all(torch.equal(a[n].to(torch.bfloat16), b[n].to(torch.bfloat16)) for n in shadow)
    assert set(V.ema_weights(ck)[1]) == {"decay", "every", "updates"} and V.has_eval_ema(ck)
    return dict(tensors=len(shadow), teacher=len(teacher), left_raw_before=len(left_raw), differ_from_raw=out["server"])


def test_ema_absent():
    """Without a true evaluation EMA --ema stops, in the server and in the gate: a latest.pt with the teacher alone, a file whose
    "ema" has no "ema_info", one with none at all. The raw weights still load. An EMA with a hole is refused, except for parts that
    the checkpoint itself is too old to have; a sharded checkpoint is refused by name."""
    import gate as G
    run, _ = the_run()
    ck = torch.load(run / "ckpt" / "latest.pt", weights_only=False)
    tmp = Path(tempfile.mkdtemp(prefix="opi-e-"))
    try:
        plain = {k: ck[k] for k in ("model", "args", "step")}
        shadow, info = V.ema_weights(ck)
        for name, more, say in (("teacher", dict(ema=ck["ema"]), "self-flow teacher"), ("none", {}, "--eval-ema"),
                                ("empty", dict(ema={}, ema_info={}, eval_ema=None), "--eval-ema")):
            path = tmp / f"{name}.pt"
            torch.save({**plain, **more}, path)
            for fn in (lambda: serve(path, True), lambda: G.load_checkpoint_model(path, "cpu", ema=True)):
                assert name == "teacher" or "teacher" not in refused(fn, str(path), "no evaluation EMA", say)
                refused(fn, "no evaluation EMA", say)
            assert serve(path, False)[1]["weights"] == "raw" and not V.has_eval_ema(torch.load(path, weights_only=False))
        big = max(shadow, key=lambda n: shadow[n].numel())
        torch.save(dict(plain, ema={n: v for n, v in shadow.items() if n != big}, ema_info=info), tmp / "hole.pt")
        refused(lambda: serve(tmp / "hole.pt", True), "lacks 1 ", big, error=ValueError)
        refused(lambda: V.apply_ema(serve(run / "ckpt" / "latest.pt", False)[0], {"no.such": torch.zeros(1)}), "no.such", error=ValueError)
        # a checkpoint from before the ViT head read the instruction: neither its weights nor its EMA have those parts
        old = [n for n in V.OPTIONAL_KEYS if n in ck["model"]]
        assert old and all(n in shadow for n in old)
        less = lambda d: {n: v for n, v in d.items() if n not in old}
        torch.save(dict(plain, model=less(ck["model"]), ema=less(shadow), ema_info=info), tmp / "old.pt")
        assert serve(tmp / "old.pt", True)[1]["weights"] == "EMA (0.9998)"
        (tmp / "ckpt" / "sharded").mkdir(parents=True)
        torch.save(plain, tmp / "ckpt" / "sharded" / "rank0.pt")
        torch.save(dict(step=4, args={}), tmp / "ckpt" / "sharded" / "meta.pt")          # no "model": it used to end in a KeyError
        shutil.copytree(tmp / "ckpt" / "sharded", tmp / "ckpt" / "sharded-step3")
        for path in (tmp / "ckpt" / "sharded", *(tmp / "ckpt" / d / f for d in ("sharded", "sharded-step3") for f in ("rank0.pt", "meta.pt"))):
            refused(lambda: serve(path, False), "sharded", "--weights-every")
            refused(lambda: G.load_checkpoint_model(path, "cpu"), "sharded", "--weights-every")
        return dict(holes=1, old=len(old))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_gate_names_the_weights():
    """gate.py on latest.pt, raw and with --ema: the header, the result line and "weights" in the file say which, the two results
    have files of their own; the projector-only baseline is raw by rule; the decision to start 2b reads the raw one."""
    sys.path.insert(0, str(HERE / "box"))
    import gate as G
    import pipeline_tools as PT
    run, _ = the_run()
    d = run / "ckpt"
    for f in d.glob("gate-*"):
        f.unlink()
    args = ["--ckpt", d / "latest.pt", "--data-root", DATA, "--device", "cpu", "--no-fail-exit"]
    raw, ema = T2.run(args, "gate.py"), T2.run([*args, "--ema"], "gate.py")
    a, b = json.loads((d / "gate-000004.json").read_text()), json.loads((d / "gate-000004-ema.json").read_text())
    assert (a["weights"], a["ema"], a["ckpt"]) == ("raw", None, "latest.pt") and (b["weights"], b["ema"]["decay"]) == ("eval_ema", 0.9998), (a, b)
    assert "| raw weights |" in raw and "holds an evaluation EMA; scoring the raw weights" in raw and "raw weights: VQAv2" in raw, raw
    assert "| evaluation EMA (decay 0.9998) |" in ema and "evaluation EMA: VQAv2" in ema and "raw" not in ema.split("VQAv2")[0], ema
    p = subprocess.run([sys.executable, str(HERE / "gate.py"), *map(str, args), "--ema", "--as-baseline"], capture_output=True, text=True, env=T2.ENV)
    assert p.returncode == 2 and "--as-baseline" in p.stderr and not (d / "gate-baseline.json").exists(), p.stderr
    os.utime(d / "gate-000004.json", (1, 1))                     # the EMA's result is the newer one
    assert "gate-000004.json (raw weights)" in PT.gate(str(d)), PT.gate(str(d))
    # a baseline from before the record is raw, and an EMA's verdict says what it was held against
    base = {k: v for k, v in a.items() if k != "weights"}
    assert G.verdict(b, base)["baseline"]["weights"] == "raw"
    return dict(raw=a["vqa"], ema=b["vqa"])


# ---------- the value checks ----------
def made_up_values(n=2000, seed=0, knows="source"):
    """Mid-episode value samples in about the launch mix's proportions: 78% ordinary demonstrations (all wins) and the paired
    domains (PAIRED_DOMAINS), half failed. knows "source": V reads only whether a sample is ordinary or paired. "success": V reads the outcome."""
    g = np.random.default_rng(seed)
    dom = np.where(g.random(n) < 0.78, "real", np.array(W.PAIRED_DOMAINS)[g.integers(0, len(W.PAIRED_DOMAINS), n)])
    ok = (dom == "real") | (g.random(n) < 0.5)
    v = np.where(dom == "real" if knows == "source" else ok, -0.2, -0.7) + g.normal(0, 0.05, n)
    ep = np.arange(n) // 2 * 2 + ok                                # an episode has one outcome
    return dict(v=v, frame=np.full(n, 25), ep_len=np.full(n, 51), success=ok, fps=np.full(n, 5.0)), dom, [f"x/{d}" for d in dom], ep


def test_value_knows_only_the_source():
    """The audit's proof: a V that only knows whether a sample is an ordinary demonstration or from a paired set. The number over
    all sources says 0.97. It is no longer called value_auroc_mid, it says it is deprecated and no score, the fixed frames leave
    it out, and the numbers V is judged by say chance. One source alone keeps auroc_mid."""
    import fixed_val as FV
    x, dom, key, ep = made_up_values()
    d = W.value_diagnostics(**x, group=list(zip(dom, key)))
    assert "auroc_mid" not in d and d[W.POOLED_AUROC] > 0.9 and "deprecated" in W.POOLED_AUROC, d
    assert W.value_diagnostics(**x)["auroc_mid"] == d[W.POOLED_AUROC]                # what the log said before
    c, n = W.anti_cheat_diagnostics(x["v"], x["frame"], x["ep_len"], x["success"], x["fps"], dom, key, ep), len(W.PAIRED_DOMAINS)
    assert all(abs(c[f"{q}_auroc"] - 0.5) < 0.15 and c[f"{q}_auroc_lo"] < 0.5 < c[f"{q}_auroc_hi"] for q in W.PAIRED_DOMAINS), c
    assert abs(c["paired_auroc"] - 0.5) < 0.05 and c["paired_auroc_domains"] == n and "real_auroc" not in c, c
    lines = W.value_lines({f"value_{k}": v for k, v in {**d, **c}.items()})
    assert any("value real: no AUROC, wins only" in s for s in lines) and any("is no score" in s and "0.9" in s for s in lines), lines
    assert sum("n " in s and "episodes" in s and " to " in s for s in lines) == n and any(f"mean of the {n} paired domains" in s for s in lines), lines
    few = {k: v for k, v in c.items() if not k.startswith(("paired_auroc", "armnetbench_paired"))}                       # a store is missing
    few = {f"value_{k}": v for k, v in few.items()}
    few.update(W.paired_mean(few))
    assert few["value_paired_auroc_domains"] == n - 1 and any(f"mean of only {n - 1} paired domains" in s and f"with all {n} domains" in s for s in W.value_lines(few)), few
    one = dom == "soar_paired"
    s = W.value_diagnostics(**{k: v[one] for k, v in x.items()}, group=[("soar_paired", "x/soar_paired")] * int(one.sum()))
    assert "auroc_mid" in s and W.POOLED_AUROC not in s
    # a win is compared with its own key's failures: two robots in one domain, V knowing the robot alone
    k2 = np.where(x["success"], np.where(ep % 8 < 6, "a", "b"), np.where(ep % 8 < 2, "a", "b"))
    v2_ = np.where(k2 == "a", 0.0, -1.0) + np.random.default_rng(1).normal(0, 0.01, len(k2))
    assert W.auroc(v2_[x["success"]], v2_[~x["success"]]) > 0.6 and abs(W.auroc_range(v2_, x["success"], k2, ep)["auroc"] - 0.5) < 0.06
    # an honest V passes
    x, dom, key, ep = made_up_values(knows="success")
    h = W.anti_cheat_diagnostics(x["v"], x["frame"], x["ep_len"], x["success"], x["fps"], dom, key, ep)
    assert h["paired_auroc_lo"] > W.BY_POLICY_NAME[1], h
    # fixed_val.evaluate: the mean over the domains it measured, and no number over all sources
    def validate(vla, s, loader, *a, **kw):
        if loader == "source":
            return dict(per_source={}, per_robot={}, **{f"value_{W.POOLED_AUROC}": 0.97, "value_auroc_mid": 0.97, "value_auroc_x_soar": 0.6})
        at = dom == loader
        got = W.anti_cheat_diagnostics(x["v"][at], x["frame"][at], x["ep_len"][at], x["success"][at], x["fps"][at], dom[at], np.array(key)[at], ep[at])
        return {f"value_{k}": v for k, v in got.items()}
    import types
    with mock.patch.object(W, "validate", validate):
        got = FV.evaluate(types.SimpleNamespace(v2=types.SimpleNamespace(value=1)), {}, {"source": "source", **{f"domain {q}": q for q in W.PAIRED_DOMAINS}},
                          None, "cpu", None)
    want = np.mean([got["domain"][q][f"value_{q}_auroc"] for q in W.PAIRED_DOMAINS])
    assert abs(got["value"]["value_paired_auroc"] - want) < 1e-4 and "value_auroc_x_soar" in got["value"], got["value"]
    assert not any("auroc_mid" in k for k in got["value"]) and sum("episodes" in s for s in W.value_lines(FV.domain_numbers(got))) == n, got["value"]
    return dict(over_all_sources=round(d[W.POOLED_AUROC], 3), judged_by=round(c["paired_auroc"], 3), honest=round(h["paired_auroc"], 3))


def test_value_ranges():
    """The 95% ranges. They rest on episodes: three copies of every frame change nothing. On made-up values with the held-out sets'
    own episode counts, where 70% of the noise belongs to the episode, the range holds the truth about as often as it says, for one
    set and for the mean over all of them, where a range over frames would not. All pairs right is not certainty; one episode of an
    outcome gives no range."""
    from math import erf, sqrt
    g = np.random.default_rng(3)
    sets = dict(soar_paired=(80, 71), roboarena_paired=(15, 15), robocolosseum_franka_paired=(10, 10), robocolosseum_yam_paired=(7, 7),
                armnetbench_paired=(9, 18), raiden_paired=(14, 14))
    assert set(sets) == set(W.PAIRED_DOMAINS)
    gap = 1.0                                                    # wins sit this far above failures, in standard deviations
    truth = 0.5 * (1 + erf(gap / 2))

    def draw(won, failed, frames=8):
        ok = np.repeat(np.arange(won + failed) < won, frames)
        ep = np.repeat(np.arange(won + failed), frames)
        v = gap * ok + sqrt(0.7) * np.repeat(g.normal(size=won + failed), frames) + sqrt(0.3) * g.normal(size=len(ok))
        return v, ok, np.full(len(ok), "k"), ep
    v, ok, key, ep = draw(10, 10)
    r = W.auroc_range(v, ok, key, ep)
    many = W.auroc_range(np.tile(v, 3), np.tile(ok, 3), np.tile(key, 3), np.tile(ep, 3))
    assert all(abs(r[k] - many[k]) < 1e-9 for k in r) and r["won"] == r["failed"] == 10 and r["lo"] < r["auroc"] < r["hi"], (r, many)
    assert abs(r["auroc"] - W.auroc(v[ok], v[~ok])) < 1e-9 and r == W.auroc_range(v, ok, key, ep)
    frames = W.auroc_range(v, ok, key, np.arange(len(v)))                          # every frame an episode of its own
    assert frames["hi"] - frames["lo"] < 0.75 * (r["hi"] - r["lo"]), (frames, r)
    n, held, mean_held = 150, dict.fromkeys(sets, 0), 0
    with mock.patch.object(W, "RESAMPLES", 400):
        for _ in range(n):
            rows = {q: W.auroc_range(*draw(*c), draws=400) for q, c in sets.items()}
            for q, x in rows.items():
                held[q] += x["lo"] <= truth <= x["hi"]
            m = W.mean_range(rows.values())
            mean_held += m["lo"] <= truth <= m["hi"]
    share = {q: round(x / n, 3) for q, x in held.items()}
    assert min(share.values()) > 0.80 and mean_held / n > 0.88, (share, mean_held / n)
    # the ends
    sure = W.auroc_range(np.r_[np.ones(12), np.zeros(12)], np.arange(24) < 12, ["k"] * 24, np.repeat(np.arange(6), 4))
    assert sure["auroc"] == 1 and sure["hi"] == 1 and 0.3 < sure["lo"] < 0.6, sure          # 3 + 3 episodes
    none = W.auroc_range([1, 1, 0, 0], [True, True, False, False], ["k"] * 4, [0, 0, 1, 1])
    assert none["auroc"] == 1 and none["lo"] is None and W.auroc_range([1.0], [True], ["k"], [0]) is None
    assert W.mean_range([sure]) is None and W.mean_range([sure, none])["lo"] is None
    a, b = dict(auroc=0.8, lo=0.7, hi=0.86), dict(auroc=0.6, lo=0.6 - 0.24, hi=0.68)
    m = W.mean_range([a, b])
    assert abs(m["auroc"] - 0.7) < 1e-9 and abs(m["lo"] - (0.7 - 0.13)) < 1e-9 and abs(m["hi"] - 0.75) < 1e-9, m
    return dict(truth=round(truth, 3), range_holds_the_truth=share, mean=round(mean_held / n, 3))


def test_validation_log():
    """What train.py writes: the value checks in words with their counts, "weights": "raw", v1's action accuracy, and the video
    loss of every source."""
    run, out = the_run()
    rows = [json.loads(x) for x in open(OUT / "run-page" / "runs" / RUN / "metrics.jsonl")]
    d = [x["val_detail"] for x in rows if "val_detail" in x][-1]
    assert d["weights"] == "raw" and list(d["action_accuracy"]) == ["0.05", "0.1", "0.2", "0.3", "0.5"], d
    acc = list(d["action_accuracy"].values())
    assert acc == sorted(acc) and 0 <= acc[0] and acc[-1] <= 1
    src = {k: x.get("video") for k, x in d["per_source"].items()}
    assert set(src) == {"bridge", "droid", "fractal", "so100_v1"} and all(x and x > 0 for x in src.values()), src
    assert "[val 4] value real: no AUROC, wins only (n " in out and "[fixed 0] value real: no AUROC, wins only" in out, out[-4000:]
    assert "value_auroc_mid" not in out and "value_auroc_mid" not in json.dumps(d)
    return dict(video=src, accuracy=acc)


# ---------- what counts as the truth ----------
def test_only_demonstrations_are_the_truth():
    """validate()'s copycat and view checks measure a prediction against the recorded actions. Given failures, samples of a
    value-only source, a wrong-instruction negative, an unfinished episode and human video as well, all with wild actions, they
    report what the demonstrations alone give. BridgeV2Source marks an episode that is unfinished or failed, whichever list says so."""
    p, m = T2.prompter(), T2.build()
    src = T2.source()
    good = [src.get(i) for i in range(5, 380, 60)][:6]
    assert all(r["completed"] and W.shown_right(r) for r in good)
    wild = np.full((V.CHUNK, V.ACT_DIM), 4.0, np.float32)
    v = good[0]["value"]
    bad = {
        "failure": dict(value=dict(v, success=False)),
        "failure of a value source": dict(value=dict(v, success=False, bc=False)),
        "win of a value-only source": dict(value=dict(v, success=True, bc=False, value_only=True)),
        "win of a paired source marked bc": dict(value=dict(v, value_only=True)),
        "wrong instruction": dict(value=dict(v, wrong_instruction=True)),
        "unfinished": dict(value=None, completed=False),
        "human video": dict(value=None, action_mask=np.zeros(V.CHUNK, bool)),
    }
    bad = {k: dict(good[i % 6], actions=wild, **x) for i, (k, x) in enumerate(bad.items())}
    assert not any(W.shown_right(r) for r in bad.values()), {k: W.shown_right(r) for k, r in bad.items()}
    assert W.shown_right(dict(good[0], value=None)) and W.shown_right({k: x for k, x in good[0].items() if k != "completed"})
    s = dict(T2.S_ALL, wrist=1)                                        # the instruction half of the view check needs no wrist view
    run = lambda raws: W.validate(m, s, [W.collate([W.v2_example(p, good[0], T2.S_ALL, None)])], raws, p, "cpu", contextlib.nullcontext(), sample_steps=2)
    a, b = run(good), run([x for pair in zip(good, [*bad.values()][:6]) for x in pair] + [bad["human video"]])
    assert a["copycat"] == b["copycat"] and a["copycat"]["n"] == 6 and a["views"] == b["views"] and a["views"]["n"] == 6, (a, b)
    poisoned = W.copycat_report(m, p, T2.S_ALL, [*good, *[bad[k] for k in ("failure", "unfinished")]], steps=2)
    assert poisoned["history"]["mse"] > 2 * a["copycat"]["history_mse"]                    # what one wild failure would have done
    f = src.f
    eps = [int(e) for e in np.unique(f.ep)][:4]
    marked = W.BridgeV2Source(f, src.fast, fps=1, unrated=[eps[1], eps[3]], real_failures=[eps[2], eps[3]])
    first = {e: int(np.flatnonzero(f.ep == e)[0]) for e in eps}
    got = {e: marked.get(first[e]) for e in eps}
    assert [got[e]["completed"] for e in eps] == [True, False, False, False] and got[eps[3]]["value"] is None
    assert [W.shown_right(got[e]) for e in eps] == [True, False, False, False]
    return dict(copycat_mse=a["copycat"]["history_mse"], with_two_wild_ones=round(poisoned["history"]["mse"], 3))


def test_wrist_turns_of_policy_sources():
    """fixed_val's wrist-turn set gives no place to a source that trains the value expert alone, however far its wrists turn."""
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import fixed_val as FV
    import test_v2_fixes as TF
    import v2_frames as F
    tmp = Path(tempfile.mkdtemp(prefix="opi-e-"))
    try:
        n = 40
        yaw = np.interp(np.arange(n), [0, 10, 14, n], [0.0, 0.0, 1.6, 1.6])
        turn = lambda **kw: TF.episode(n, np.c_[0.01 * np.arange(n), np.zeros((n, 4)), yaw, np.ones(n)], np.c_[np.full((n, 6), 0.01), np.ones(n)],
                                       robot="franka", fps=15.0, step=3, **kw)
        with contextlib.redirect_stdout(io.StringIO()):
            TF.make_store(tmp, "droid", [turn(), turn(), TF.eef_episode(n)])
            TF.make_store(tmp, "droid_fail", [turn(success=False), turn(success=False)])
            src = {k: F.V2Source(F.V2Frames(k, "train", root=tmp, labels="off", options=TF.opts())) for k in ("droid", "droid_fail")}
        assert F.large_turns(src["droid_fail"].f, np.arange(len(src["droid_fail"]))).any()
        mix = F.V2Mix(src, {"droid": 0.7, "droid_fail": 0.3})
        doc = FV.build(mix, dict(source=10, domain=20, turn=8, reason=0))
        assert {k: len(v) for k, v in doc["sets"]["turn"].items()} == dict(droid=8), doc["sets"]["turn"]
        assert set(doc["sets"]["source"]) == {"droid", "droid_fail"} and FV.VERSION == 1            # V's own frames stay
        return dict(turns=8)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_action_accuracy():
    """action_accuracy: the share of the valid steps with every number of the robot within t. A prediction that is off by 0.15 in
    one number, and by 9 in a slot the robot does not have, is within 0.2 and not within 0.1."""
    m, p, src = T2.build(), T2.prompter(), T2.source()
    b = W.collate([W.v2_example(p, src.get(i), T2.S_ALL, None) for i in (5, 60, 100)])
    off = torch.zeros_like(b["actions"])
    off[..., 2], off[..., 20] = 0.15, 9.0
    off[0, 3, 0] = 1.0                                            # one step of the first sample is far off
    b["action_mask"][0] = True
    n = int(b["action_mask"].sum())
    with mock.patch.object(V.S1, "sample_actions", lambda *a, **k: b["actions"] + off):
        got = W.validate(m, T2.S_ALL, [b], [], p, "cpu", contextlib.nullcontext(), sample_steps=1, copycat=False)
    assert got["action_accuracy"] == {"0.05": 0.0, "0.1": 0.0, "0.2": round((n - 1) / n, 4), "0.3": round((n - 1) / n, 4), "0.5": round((n - 1) / n, 4)}, got
    import train as T
    assert T.ACC_THRESHOLDS == W.ACC_WITHIN
    return got["action_accuracy"]


# ---------- the policy server ----------
def test_new_instruction_new_plan():
    """sim_server.py --reasoning on: the same episode with another instruction starts afresh (a task step, no memory of the old
    plan); the same instruction goes on. The reply says whether the text was cut at the token cap."""
    import sim_server as SS
    from loader import BridgeFrames
    m = T2.wake(T2.build())
    tmp = Path(tempfile.mkdtemp(prefix="opi-e-"))
    done = "<effort>low</effort>\n<think>t</think>\n<subtask>open the top drawer</subtask>\n<memory>\nstep\n</memory>\n<motion>Move left.</motion>\n"
    try:
        path = tmp / "final.pt"
        torch.save(dict(model=m.state_dict(), args=dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2), step=7), path)
        pol = T2._policy(path, reasoning="on")
        x, raw = T2.source().get(40), BridgeFrames("train", root=DATA, normalise=False)[40]["state"]
        nz, seen = np.zeros((V.CHUNK, V.ACT_DIM), np.float32), []
        real = W.act_plan

        def plan(vla, p, sample, s, **kw):
            seen.append(sample["reason"])
            return dict(real(vla, p, dict(sample, reason=None), s, **dict(kw, mode="off")), text=text)
        with mock.patch.object(W, "act_plan", plan):
            act = lambda what, step: pol.act_v2(x["image"], raw, what, nz, x["past_images"], x["past_valid"], "ep", step)
            text = done
            assert not bool(act("open the top drawer", 0)["cut"])
            act("open the top drawer", 4)
            assert seen[-1]["role"] == "motion" and seen[-1]["latest_subtask"] == "open the top drawer" and "step" in seen[-1]["memory_in"]
            act("Open the top drawer", 5)                            # the same instruction after normalising
            assert seen[-1]["role"] == "motion"
            act("put the apple into the drawer", 6)
            assert seen[-1]["role"] == "task" and seen[-1]["memory_in"] is None, seen[-1]
            act("put the apple into the drawer", 7)
            assert seen[-1]["role"] == "motion"
            text = done[: done.index("<motion>") + 12]
            assert bool(act("put the apple into the drawer", 14)["cut"])
        assert [W.cut_text(t) for t in (done, "<subtask>go</subtask>\n", "", "<think>and so")] == [False, False, False, True]
        return dict(calls=len(seen))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- small tools ----------
def test_part3_over_sources():
    """part3/compare.py with several sources: the video numbers are their mean by samples, not the last source's; an arm with other
    sources than A gets a warning."""
    tmp = Path(tempfile.mkdtemp(prefix="opi-e-"))
    try:
        def arm(name, sources):
            d = tmp / name / "page" / "runs" / "r"
            d.mkdir(parents=True)
            rows = [dict(step=s, loss=dict(flow=1.0 / s)) for s in (1, 2, 3)]
            rows.append(dict(step=3, val=dict(flow=0.5), val_detail=dict(chunk_mse=0.1, per_source=sources)))
            (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        two = {"bridge": dict(samples=9, check_samples=30, moving_true=1.0), "droid": dict(samples=4, check_samples=10, moving_true=2.0),
               "soar": dict(samples=5, value=0.1)}
        arm("a", two)
        arm("b", two)
        arm("c", {"bridge": two["bridge"]})
        out = subprocess.run([sys.executable, str(HERE / "part3" / "compare.py"), str(tmp), "A=a", "B=b", "C=c"], capture_output=True, text=True)
        assert out.returncode == 0 and "| A | moving_true | 1.2500 |" in out.stdout and "| B | moving_true | 1.2500 |" in out.stdout, out.stdout + out.stderr
        assert out.stdout.count("WARNING") == 1 and "WARNING C's video numbers are over bridge, A's over bridge, droid" in out.stdout, out.stdout
        return dict(mean=1.25)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_compare_ckpts_spawns():
    """compare_ckpts.py starts fresh processes: Linux would fork this one, and a fork of a process whose torch threads have run can
    wait for ever (test_multigpu.py as a whole file). It still tells equal folders from different ones."""
    import compare_ckpts as CC
    tmp = Path(tempfile.mkdtemp(prefix="opi-e-"))
    seen, real = [], CC.ProcessPoolExecutor
    pool = lambda *a, **k: seen.append(k["mp_context"].get_start_method()) or real(*a, **k)
    try:
        x = torch.randn(400, 400) @ torch.randn(400, 400)                       # torch's own threads have run
        for name, add in (("a", 0.0), ("b", 0.0), ("c", 1.0)):
            (tmp / name).mkdir()
            for r in range(2):
                torch.save(dict(model=dict(w=x + add * r), step=3), tmp / name / f"rank{r}.pt")
        with mock.patch.object(CC, "ProcessPoolExecutor", pool):
            same, other = CC.compare(tmp / "a", tmp / "b", workers=2), CC.compare(tmp / "a", tmp / "c", workers=2)
        assert seen == ["spawn"] * 2 and same["same"] and same["files"] == 2 and not other["same"] and other["different"] == 1, (seen, same, other)
        return dict(start=seen[0], tensors=same["tensors"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [test_ema_of_latest, test_ema_absent, test_gate_names_the_weights, test_value_knows_only_the_source, test_value_ranges, test_validation_log,
         test_only_demonstrations_are_the_truth, test_wrist_turns_of_policy_sources, test_action_accuracy, test_new_instruction_new_plan,
         test_part3_over_sources, test_compare_ckpts_spawns]


if __name__ == "__main__":
    T2.TESTS = TESTS
    T2.main()
