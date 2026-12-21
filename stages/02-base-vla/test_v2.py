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
"""Laptop tests of run v2's parts (v2.py, V2.md), on the small random models and the made-up data
root of smoke_data.py. Nothing large is downloaded; everything runs on the CPU.

Run from the repo root:
  uv run stages/02-base-vla/test_v2.py              # every test
  uv run stages/02-base-vla/test_v2.py -k value     # only tests whose name holds "value"

Tests:
  v1 unchanged    train.py --smoke for 2a, 2b and 2b --video, from the committed code (git HEAD) and
                  from the working tree: every logged loss and every final weight is bit-identical
  history         the time embedding is 0 at 0 s; a sample with no past frame gives the same sequence
                  and output as a model without history; image slots = 64 + 16 per past frame; past
                  frames run through the vision encoder without a graph; past frames change the
                  actions; history dropout's shares
  copycat         copycat_report runs (history, none, shuffled; sharp-change split; repeat rate; probe)
  reasoning       the loss falls on the written fields only (task, motion, context roles; full, subtask
                  and no-text modes); the dropout split; the action expert reads the text and not the
                  FAST tokens; earlier LM positions do not see later text; the text loss never reaches
                  the action expert; memory corruption; act() with reasoning off, subtask and on
  value           leaks (V ignores reasoning, FAST, actions and q; Q ignores reasoning and q, reads
                  the actions); insulation (the value loss reaches the value expert only); with q = 0 the
                  value weights change no policy output; the TD projection; the advantage buffer; the
                  value loss falls on a small synthetic success-and-failure set; quality-conditioned
                  acting (q changes the actions once the quality input has trained)
  multi-robot     padded numbers never reach the loss or the robot's own numbers; a batch mixing a
                  7-number and a 6-number robot; the embodiment tag in the prompt
  v2 run          train.py --smoke --recipe v2 trains, and a stop and resume gives the same losses
  counts          parameter counts at full size (meta build) and the step-cost estimate
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402
import v2 as W  # noqa: E402
import smoke_data  # noqa: E402

DATA = V.REPO / "outputs" / "smoke" / "data"
OUT = V.REPO / "outputs" / "smoke"
LM = "qwen3"
ENV = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONWARNINGS": "ignore"}
S_ALL = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32))
_CACHE = {}


def prompter():
    if "p" not in _CACHE:
        from transformers import AutoTokenizer
        from batches import Prompter
        from common import REVISIONS
        repo = V.LMS[LM]["repo"]
        _CACHE["p"] = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), LM)
    return _CACHE["p"]


def source(outcomes=None, fps=1):
    import fast_tokens as FT
    from common import Paths
    from loader import BridgeFrames
    if "frames" not in _CACHE:
        _CACHE["frames"] = BridgeFrames("train", root=DATA)
        _CACHE["fast"] = FT.Fast(FT.ensure(Paths(DATA)))
    fr = _CACHE["frames"]
    return W.BridgeV2Source(fr, _CACHE["fast"], reasoning=W.synthetic_reasoning(fr), outcomes=outcomes, fps=fps)


def build(s=S_ALL, seed=0):
    torch.manual_seed(seed)
    m = V.build(LM, "2b", weights="random", tiny=True, seed=seed, v2=s)
    return m.eval()


def wake(m, seed=5):
    """Give the zero-initialised parts (value heads, quality output) random weights, so the tests
    can see whether they reach anything."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in ([m.v2.value.v_head, m.v2.value.q_head] if m.v2.value is not None else []) + \
                   ([m.v2.quality[-1]] if m.v2.quality is not None else []):
            mod.weight.copy_(torch.randn(mod.weight.shape, generator=g) * 0.5)
    return m


def batch(src, idx, s=S_ALL, mode=None, keep_past=None):
    p = prompter()
    return W.collate([W.v2_example(p, src.get(i), s, None, mode=mode, keep_past=keep_past) for i in idx])


def velocity(m, b, q=None, noise=None, tau=0.7):
    feats, img = W.image_tokens(m, b, False)
    if q is None and m.v2.quality is not None:
        q = torch.zeros(b["ids"].shape[0])
    emb = W.lm_inputs(m, b, img, q)
    h, kv = m.lm(emb, b["attn"], b["pos"], capture=True)
    ctx = m.expert.context(kv, b["pos"], b["read_mask"], m.lm.rope)
    n = noise if noise is not None else torch.randn(b["actions"].shape, generator=torch.Generator().manual_seed(2))
    return m.action_velocity(ctx, n, torch.full((len(n),), tau), b), h


def grads(m):
    out = {}
    for name, ps in m.parts().items():
        g = [p.grad for p in ps if p.grad is not None]
        out[name] = 0.0 if not g else float(sum(x.abs().sum() for x in g))
    return out


def run(args, script="train.py", root=HERE):
    cmd = [sys.executable, str(root / script)] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    return p.stdout


def metrics(page, run_id):
    out = {}
    for line in open(Path(page) / "runs" / run_id / "metrics.jsonl"):
        r = json.loads(line)
        out.setdefault(r["step"], {}).update({k: r[k] for k in ("loss", "val", "gate") if k in r})
    return {k: v for k, v in out.items() if v}


# ---------- v1 is unchanged ----------
def test_v1_unchanged():
    """train.py --smoke from git HEAD's stage-2 folder (or $OPI_V1_REF's, e.g. origin/main while a
    merge from main is open) and from the working tree: the same losses, validation numbers and
    final weights, bit for bit, for 2a, 2b and 2b --video."""
    tmp = Path(tempfile.mkdtemp(prefix="opi-head-"))
    try:
        head = tmp / "repo"
        (head / "stages").mkdir(parents=True)
        arch = subprocess.run(["git", "archive", os.environ.get("OPI_V1_REF", "HEAD"), "stages/02-base-vla"], cwd=V.REPO, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(head)], input=arch.stdout, check=True)
        for d in ("stages/00-set-the-table", "stages/01-noise-into-motion", "tools"):
            os.symlink(V.REPO / d, head / d)
        out = {}
        cases = {"2a": ["--stage", "2a", "--steps", "4"],
                 "2b": ["--stage", "2b", "--steps", "4", "--init", "none"],
                 "2b-video": ["--stage", "2b", "--video", "--steps", "4", "--init", "none"]}
        for name, args in cases.items():
            for which, root in (("head", head / "stages" / "02-base-vla"), ("now", HERE)):
                rid = f"v1check-{name}-{which}"
                o, page = tmp / "out" / rid, tmp / "page"
                run(["--smoke", "--lm", LM, "--run-id", rid, "--out", o, "--page-out", page, "--data-root", DATA,
                     "--val-every", "2"] + args, root=root)
                out[(name, which)] = (metrics(page, rid), torch.load(o / "final.pt", weights_only=False)["model"])
        res = {}
        for name in cases:
            (mh, wh), (mn, wn) = out[(name, "head")], out[(name, "now")]
            assert mh == mn, (name, mh, mn)
            assert set(wh) == set(wn), name
            assert all(torch.equal(wh[k], wn[k]) for k in wh), name
            res[name] = dict(steps=len(mh), weights=len(wh), last=mh[max(mh)])
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_v1_build_identical():
    """Building with v2=None gives the same parameters and the same state_dict keys as before the
    change (a model with every v2 flag off is a v1 model); with v2 on, every v1 part still starts
    bit-identical (the v2 parts come from their own seed)."""
    torch.manual_seed(0)
    a = V.build(LM, "2b", weights="random", tiny=True, seed=0)
    s7 = W.settings_from_args(dict(history=5, reasoning=True, value=True, quality=True, act_dim=7))
    b = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=s7)
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    extra = sorted({k.split(".")[1] for k in sb if k not in sa})
    assert W.settings_from_args(dict(history=0, reasoning=0, value=0, quality=0, act_dim=7)) is None
    return dict(v1_keys=len(sa), v2_extra_groups=extra)


# ---------- visual memory ----------
def test_history():
    src = source()
    p = prompter()
    m = build()
    assert float(m.v2.time_embedding(torch.zeros(1)).abs().max()) == 0.0, "e(0) is not 0"
    assert float(m.v2.time_embedding(torch.ones(1)).abs().max()) > 0.0, "e(1 s) is 0"
    # Slots: 64 + 16 per valid past frame
    i = 40 + 6           # frame 14 of episode 2; at fps 1 the past frames 1 ... 5 frames back are all valid
    raw = src.get(i)
    assert raw["past_valid"].all(), raw["past_valid"]
    ex = W.v2_example(p, raw, S_ALL, None)
    assert ex["kind"].count(V.KIND_IMAGE) == 64 + 5 * 16 and len(ex["past_images"]) == 5
    ex4 = W.v2_example(p, raw, dict(S_ALL, history_tokens=4), None)
    assert ex4["kind"].count(V.KIND_IMAGE) == 64 + 5 * 4
    # No past frame: the same sequence and actions as a model without history
    s_nohist = dict(S_ALL, history=0)
    pair = [i, i + 48]   # two episodes (each smoke episode has one picture, so the past frames differ only across them)
    b0 = batch(src, pair, s_nohist, mode="full")
    b1 = batch(src, pair, S_ALL, mode="full", keep_past=np.zeros(5, bool))
    assert torch.equal(b0["ids"], b1["ids"]) and torch.equal(b0["kind"], b1["kind"])
    with torch.no_grad():
        v0, _ = velocity(m, b0)
        v1, _ = velocity(m, b1)
        bf = batch(src, pair, S_ALL, mode="full")
        vf, _ = velocity(m, bf)
        bs = dict(bf, past_images=bf["past_images"].flip(0))       # other past pictures, same slots
        vs, _ = velocity(m, bs)
    assert torch.equal(v0, v1), "no past frame should equal no history"
    assert not torch.equal(vf, v0) and not torch.equal(vf, vs), "past frames do not reach the actions"
    # Past frames: vision encoder without a graph (history_grad off); current frame with one
    calls = []
    hook = m.vision.register_forward_hook(lambda mod, i_, o: calls.append(torch.is_grad_enabled()))
    m.train()
    W.image_tokens(m, bf, train_vision=True)
    hook.remove()
    assert calls == [True, False], calls
    # History dropout: 20% of samples see 0 to 4 past frames, each frame also dropped at 0.1
    full = []
    for d in range(3000):
        rng = np.random.default_rng((0, d))
        e = W.v2_example(p, dict(raw, reason=None), S_ALL, rng)
        full.append(len(e["past_images"]))
    full = np.array(full)
    share5 = float((full == 5).mean())
    assert abs(share5 - 0.8 * 0.9 ** 5) < 0.04, share5
    return dict(slots=64 + 80, share_all_five=round(share5, 3), expected=round(0.8 * 0.9 ** 5, 3),
                mean_past_frames=round(float(full.mean()), 2))


def test_copycat():
    src = source()
    m = build()
    raws = [src.get(i) for i in range(5, 380, 24)][:16]
    res = W.copycat_report(m, prompter(), S_ALL, raws, steps=3)
    for k in ("history", "none", "shuffled"):
        assert set(res[k]) == {"mse", "mse_sharp", "repeat_rate"}
    assert res["n_sharp"] >= 1 and np.isfinite(res["probe_r2_history"])
    return {k: v for k, v in res.items() if not isinstance(v, dict)} | {"history_mse": round(res["history"]["mse"], 4)}


# ---------- reasoning ----------
def test_reasoning_layout():
    src = source()
    p = prompter()
    rows = W.index_reasoning(W.synthetic_reasoning(src.f))
    ep = int(src.f.ep[0])
    r_task, r_motion, r_ctx = W.reason_at(rows[ep], 0), W.reason_at(rows[ep], 4), W.reason_at(rows[ep], 5)
    assert (r_task["role"], r_motion["role"], r_ctx["role"]) == ("task", "motion", "context")
    raw = src.get(0)
    out = {}
    for role, r in (("task", r_task), ("motion", r_motion), ("context", r_ctx)):
        for mode in ("full", "subtask", "none"):
            ex = W.v2_example(p, dict(raw, reason=r), S_ALL, None, mode=mode)
            mem, pieces = W.reason_pieces(r, mode)
            want = "".join(t for t, loss, _ in pieces if loss)
            got_ids = [t for t in ex["reason_tgt"] if t >= 0]
            assert p.tok.decode(got_ids) == want, (role, mode, p.tok.decode(got_ids), want)
            # the targets sit one position before their tokens
            for j, t in enumerate(ex["reason_tgt"]):
                if t >= 0:
                    assert ex["ids"][j + 1] == t
            assert ex["fast_tgt"][ex["prefix_len"] - 1] >= 0 or ex["fast_dropped"]
            assert ex["kind"].count(W.KIND_QUALITY) == 1 and ex["kind"][ex["vlen"]] == W.KIND_QUALITY
            out[f"{role}/{mode}"] = len(got_ids)
    # the dropout split
    modes = [W.v2_example(p, dict(raw, reason=r_task), S_ALL, np.random.default_rng((1, d)))["reason_mode"]
             for d in range(2000)]
    share = {k: round(modes.count(k) / len(modes), 3) for k in ("full", "subtask", "none")}
    assert abs(share["full"] - 0.5) < 0.04 and abs(share["subtask"] - 0.25) < 0.04, share
    # memory corruption changes the input memory, never the target
    mem = r_task["memory_out"]
    rng = np.random.default_rng(3)
    assert any(W.corrupt_memory(mem, rng) != mem for _ in range(5))
    return dict(written_tokens=out, split=share)


def test_reasoning_model():
    src = source()
    m = build()
    # role "task" samples at frame 0 and 8 (both task steps), full text
    idx = [0, 8, 40, 48]
    b = batch(src, idx, mode="full")
    with torch.no_grad():
        v0, h0 = velocity(m, b)
        # FAST ids changed: the action expert is unchanged
        bf = dict(b, fast_code=torch.where(b["fast_code"] >= 0, (b["fast_code"] + 17) % V.FAST_CODES, b["fast_code"]))
        vf, _ = velocity(m, bf)
        # a reasoning token changed (same length): the actions change, earlier LM positions do not
        ids = b["ids"].clone()
        j = int((b["reason_tgt"][0] >= 0).nonzero()[5]) + 1       # a written token of sample 0
        ids[0, j] = (ids[0, j] + 7) % 1000
        br = dict(b, ids=ids)
        vr, hr = velocity(m, br)
    assert torch.equal(v0, vf)
    assert not torch.equal(v0[0], vr[0]) and torch.equal(v0[1:], vr[1:])
    assert torch.equal(h0[0, :j], hr[0, :j])
    # The text loss never reaches the action expert; the flow loss never reaches the LM
    m.train()
    for q in m.parameters():
        q.requires_grad_(True)
    m.lm.word_table.requires_grad_(False)
    tr = W.Trainer(m, S_ALL, quality_start=0)
    res = {}
    for which in ("reason", "flow", "value"):
        m.zero_grad(set_to_none=True)
        o = tr.robot_loss(b, torch.Generator().manual_seed(1), step=0)
        o[which + "_sum"].backward()
        res[which] = grads(m)
    g = res["reason"]
    assert g["expert"] == 0 and g["value"] == 0 and g["lm"] > 0 and g["projector"] > 0, g
    g = res["flow"]
    assert all(g[k] == 0 for k in g if k != "expert") and g["expert"] > 0, g
    return dict(reason_grad_lm=round(res["reason"]["lm"], 4), flow_grad_expert=round(res["flow"]["expert"], 4))


def test_act():
    src = source()
    p = prompter()
    m = build()
    raw = src.get(8)
    out = {}
    noise = torch.randn(1, V.CHUNK, 32, generator=torch.Generator().manual_seed(4))
    a_off, t_off = W.act(m, p, raw, S_ALL, mode="off", noise=noise, steps=3)
    assert t_off == "" and a_off.shape == (V.CHUNK, 32)
    for mode in ("subtask", "on"):
        a, t = W.act(m, p, raw, S_ALL, mode=mode, noise=noise, steps=3, max_new=6)
        assert a.shape == (V.CHUNK, 32) and torch.isfinite(a).all()
        out[mode] = len(p.ids(t))
    motion_raw = dict(raw, reason=W.reason_at(W.index_reasoning(W.synthetic_reasoning(src.f))[int(src.f.ep[4])], 4))
    a, t = W.act(m, p, motion_raw, S_ALL, mode="on", noise=noise, steps=3, max_new=4)
    assert torch.isfinite(a).all()
    # with reasoning off, act() equals the training pass of a no-text example
    with torch.no_grad():
        b = batch(src, [8], mode="none")
        ctx = None
        feats, img = W.image_tokens(m, b, False)
        emb = W.lm_inputs(m, b, img, torch.zeros(1))
        _, kv = m.lm(emb, b["attn"], b["pos"], capture=True)
        ctx = m.expert.context(kv, b["pos"], b["read_mask"], m.lm.rope)
        ref = V.S1.sample_actions(V._Velocity(m, b), ctx, noise, steps=3)[0]
    assert torch.allclose(ref, a_off, atol=1e-5)
    return dict(decoded_tokens=out)


# ---------- value expert ----------
def test_value_leaks_and_insulation():
    src = source()
    m = wake(build())
    b = batch(src, [0, 4, 8, 40], mode="full")
    with torch.no_grad():
        feats, img = W.image_tokens(m, b, False)
        emb = W.lm_inputs(m, b, img)
        vl, ql, _, _ = W.value_pass(m, b, emb)
        ids = b["ids"].clone()
        j = int((b["reason_tgt"][0] >= 0).nonzero()[3]) + 1
        ids[0, j] = (ids[0, j] + 11) % 1000
        fc = torch.where(b["fast_code"] >= 0, (b["fast_code"] + 5) % V.FAST_CODES, b["fast_code"])
        b2 = dict(b, ids=ids, fast_code=fc)
        emb2 = W.lm_inputs(m, b2, img, torch.full((4,), 0.9))           # also a different q
        vl2, ql2, _, _ = W.value_pass(m, b2, emb2)
        b3 = dict(b, actions=b["actions"] + 0.3)
        vl3, ql3, _, _ = W.value_pass(m, b3, emb)
    assert torch.equal(vl, vl2) and torch.equal(ql, ql2)          # reasoning, FAST and q reach neither
    assert torch.equal(vl, vl3) and not torch.equal(ql, ql3)      # actions reach Q only
    # Insulation: the value loss reaches the value expert alone
    m.train()
    for q in m.parameters():
        q.requires_grad_(True)
    m.lm.word_table.requires_grad_(False)
    tr = W.Trainer(m, S_ALL, quality_start=0)
    m.zero_grad(set_to_none=True)
    o = tr.robot_loss(b, torch.Generator().manual_seed(1), step=0)
    o["value_sum"].backward()
    g = grads(m)
    assert g["value"] > 0 and all(g[k] == 0 for k in g if k != "value"), g
    # Independence: with q = 0, other value weights change no policy output
    m.eval()
    with torch.no_grad():
        o1 = W.Trainer(m, S_ALL).robot_loss(b, torch.Generator().manual_seed(1), step=0, q=torch.zeros(4))
        for prm in m.v2.value.parameters():
            prm.add_(0.1)
        o2 = W.Trainer(m, S_ALL).robot_loss(b, torch.Generator().manual_seed(1), step=0, q=torch.zeros(4))
    for k in ("flow_sum", "fast_sum", "reason_sum"):
        assert torch.equal(o1[k], o2[k]), k
    return dict(value_grad=round(g["value"], 4))


def test_value_math():
    z = torch.tensor([-0.5, -1.0, 0.0, -0.123])
    th = W.two_hot(z)
    assert torch.allclose(th.sum(-1), torch.ones(4)) and torch.allclose((th * W.atoms()).sum(-1), z, atol=1e-6)
    p = W.two_hot(torch.tensor([-0.3, -0.95]))
    t = W.project(p, torch.tensor([-0.1, -0.1]))
    e = (t * W.atoms()).sum(-1)
    assert torch.allclose(e, torch.tensor([-0.4, -1.0]), atol=1e-6), e        # clipped at -1
    assert abs(W.scaled_return(10, 31, True, 5, 50, 25) - (-4 / 50)) < 1e-9
    assert abs(W.scaled_return(0, 100, False, 5, 50, 25) - (-(99 / 5 + 25) / 50)) < 1e-9
    assert W.scaled_return(0, 1000, False, 5, 50, 25) == -1.0 and W.scaled_return(30, 160, True, 5) > -1.0
    buf = W.AdvantageBuffer(size=5)
    assert buf.rank_and_push(["a"], [0.0])[0] == 0.5
    buf.rank_and_push(["a"] * 4, [1.0, 2.0, 3.0, 4.0])
    r = buf.rank_and_push(["a", "b"], [2.5, 0.0])
    assert abs(r[0] - 3 / 5) < 1e-6 and r[1] == 0.5 and len(buf.data["a"]) == 5
    q = W.draw_quality(np.ones(4000, np.float32), torch.ones(4000), torch.Generator().manual_seed(0))
    assert abs(float((q == 0).float().mean()) - 0.25) < 0.03 and float(q.max()) <= 1.0
    d = W.value_diagnostics([-0.9, -0.6, -0.1, -0.5, -0.95], [0, 4, 9, 6, 5], [10, 10, 10, 10, 10],
                            [1, 1, 1, 1, 0])
    assert d["rank_corr_time_to_go"] > 0.9 and d["auroc_mid"] == 1.0
    return d


def test_value_seconds():
    """Value timing is in seconds: a 5, a 15 and a 30 Hz robot with the same time to go get the same
    return, the same TD reward and a TD partner 0.8 s on; a 30 s Bridge chain (151 frames at 5 Hz)
    is not clipped; a sample with value data and no fps is refused."""
    p = prompter()
    raw = source().get(46)
    rows = {}
    for hz in (5, 15, 30):
        n = W.td_frames(hz)
        assert abs(n / hz - 0.8) < 1e-9, (hz, n)
        L, f = 30 * hz + 1, 10 * hz          # a 30 s episode, 20 s to go
        exs = [W.v2_example(p, dict(raw, fps=hz, value=dict(episode=f"r{hz}", frame=fr, ep_len=L, success=ok,
                                                             key=f"r{hz}")), S_ALL, None)
               for fr, ok in ((f, True), (f + n, True))]
        b = W.collate(exs)
        assert b["v_next"].tolist() == [1, -1]
        fail = W.v2_example(p, dict(raw, fps=hz, value=dict(episode="x", frame=f, ep_len=L, success=False)), S_ALL, None)
        rows[hz] = (b["v_return"].tolist(), b["v_reward"].tolist(), fail["v_return"], b)
    ref = rows[5]
    assert abs(ref[0][0] - (-20 / 50)) < 1e-6 and abs(ref[1][0] - (-0.8 / 50)) < 1e-6
    assert abs(ref[2] - (-(20 + 25) / 50)) < 1e-6
    g = torch.Generator().manual_seed(0)
    vl, ql, ev = (torch.randn(2, W.N_BINS, generator=g) for _ in range(3))
    sums = {}
    for hz, (ret, rew, fret, b) in rows.items():
        assert np.allclose(ret, ref[0], atol=1e-6) and np.allclose(rew, ref[1], atol=1e-6) and abs(fret - ref[2]) < 1e-6, hz
        sums[hz] = float(W.value_loss(b, vl, ql, ev)["value_sum"])
    assert max(sums.values()) - min(sums.values()) < 1e-4, sums
    try:
        W.v2_example(p, {k: v for k, v in raw.items() if k != "fps"}, S_ALL, None)
        raise AssertionError("a sample with value data and no fps was accepted")
    except KeyError:
        pass
    src = source()
    i = next(k for k in range(len(src)) if src.partner(k) >= 0)
    assert src.partner(i) == i + W.td_frames(src.fps)
    return dict(td_frames={hz: W.td_frames(hz) for hz in (5, 15, 30)}, ret_20s=round(ref[0][0], 4),
                reward=round(ref[1][0], 4), value_sum=sums)


def test_no_video_skip():
    """A v2 micro-batch where no sample has video latents runs no video tokens and no EMA teacher
    pass (as in v1's 2b with video): the video and teacher calls are never made, the video RNG is
    untouched, and every loss equals the same batch without video bit for bit. A batch with latents
    does reach the video pass (the control)."""
    from common import Paths
    from latents import LatentCache
    torch.manual_seed(0)
    vid = V.video_settings(dict(video=True))
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0, video=vid, v2=S_ALL).eval()
    src = source()
    src.latents = LatentCache(paths=Paths(DATA))
    cached = np.isin(src.f.ep, src.latents.episodes("train"))
    p = prompter()
    mk = lambda idx: W.collate([W.v2_example(p, src.get(int(i)), S_ALL, None) for i in idx])
    b_off = mk(np.flatnonzero(~cached)[[0, 5, 10, 15]])
    b_on = mk(np.flatnonzero(cached)[[0, 5, 10, 15]])
    assert not bool(b_off["has_video"].any()) and bool(b_on["has_video"].all())

    class Boom:
        def __getattr__(self, k):
            raise RuntimeError("teacher used")
    calls = []
    real = m.video_pass
    m.video_pass = lambda *a, **k: calls.append(1) or real(*a, **k)
    tr = W.Trainer(m, S_ALL)
    vgen = torch.Generator().manual_seed(7)
    before = vgen.get_state().clone()
    with torch.no_grad():
        o = tr.robot_loss(b_off, torch.Generator().manual_seed(1), step=0, video_gen=vgen, teacher=Boom())
        ref = tr.robot_loss(b_off, torch.Generator().manual_seed(1), step=0, video_gen=None, teacher=None)
    assert not calls and torch.equal(vgen.get_state(), before)
    assert not any(k.startswith(("video", "selfflow")) for k in o), sorted(o)
    for k in ("flow_sum", "fast_sum", "reason_sum", "vit_sum", "value_sum"):
        assert torch.equal(torch.as_tensor(o[k]), torch.as_tensor(ref[k])), k
    with torch.no_grad():
        o_on = tr.robot_loss(b_on, torch.Generator().manual_seed(1), step=0, video_gen=vgen, teacher=None)
    assert calls and any(k.startswith("video") for k in o_on), sorted(o_on)
    return dict(video_calls_without_latents=0, video_keys_with_latents=sorted(k for k in o_on if k.startswith("video")))


def test_fast_refit():
    """One shared FAST tokenizer refit on mixed made-up robots (widths 7, 6 and 14, smooth motion):
    each passes the per-robot check (largest round-trip error < 0.15, < 2% of chunks over 32 codes).
    A rare robot with unusual chunks fails the shared tokenizer and gets its own, which passes;
    MultiFast then encodes and decodes each robot at its own width."""
    import pickle
    import fast_refit as R
    train, val = R.synthetic_chunks("train", 20_000, 0), R.synthetic_chunks("val", 2_000, 1)
    with tempfile.TemporaryDirectory() as d:
        man = R.refit(train, val, d, n_fit=20_000, weights={"odd": 0.001}, log=lambda *_: None)
        rb = man["robots"]
        for k in ("arm7", "arm6", "bimanual14"):
            assert rb[k]["tokenizer"] == "shared" and rb[k]["passes"], (k, rb[k])
        assert rb["odd"]["tokenizer"] == "robot-odd" and not R.passes(rb["odd"]["check_shared"]) and rb["odd"]["passes"]
        assert man["all_pass"]
        mf = pickle.loads(pickle.dumps(R.MultiFast(d)))
        errs = {}
        for k, c in val.items():
            codes = [mf.encode(x, k) for x in c[:50]]
            dec = mf.decode(codes, k)
            assert dec.shape == (50, 8, c.shape[-1])
            errs[k] = round(float(np.abs(dec - c[:50]).max()), 3)
        assert max(errs.values()) < R.MAX_ERROR, errs
    short = lambda c: {x: round(c[x], 3) for x in ("max_error", "share_over_32", "codes_mean")}
    return dict({k: dict(tokenizer=v["tokenizer"], shared=short(v["check_shared"]),
                         **({"own": short(v["check_own"])} if "check_own" in v else {})) for k, v in rb.items()},
                multifast_max_error=errs)


def test_value_learns_synthetic():
    """A stub of the practice-run data: smoke episodes, every second one a failure, through the
    real source and collate (TD pairs included). Only the value expert trains (on fixed keys and
    values, to keep the test short); its loss falls and V comes to rank successes above failures."""
    eps = np.unique(source().f.ep)
    src = source(outcomes={int(e): False for e in eps[::2]})
    p = prompter()
    s = dict(S_ALL, reasoning=False, history=0, quality=False)
    m = build(s)
    for prm in m.parameters():
        prm.requires_grad_(False)
    for prm in m.v2.value.parameters():
        prm.requires_grad_(True)
    tr = W.Trainer(m, s)
    idx = []
    for e in eps[:8]:
        rows = np.flatnonzero(src.f.ep == e)
        for j in (2, 8):
            idx += [int(rows[j]), int(rows[j + src.td])]       # a sample and its TD partner
    b = W.collate([W.v2_example(p, src.get(i), s, None) for i in idx])
    assert int((b["v_next"] >= 0).sum()) == len(idx) // 2
    with torch.no_grad():
        feats, img = W.image_tokens(m, b, False)
        emb = W.lm_inputs(m, b, img)
    opt = torch.optim.Adam(m.v2.value.parameters(), lr=3e-3)
    losses = []
    for it in range(200):
        opt.zero_grad()
        vl, ql, ev, eq = W.value_pass(m, b, emb, tr.ema)
        o = W.value_loss(b, vl, ql, ev)
        (o["value_sum"] / o["value_n"]).backward()
        opt.step()
        tr.after_step(it)
        losses.append(float((o["value_sum"] / o["value_n"]).detach()))
    ev = W.expectation(vl.detach())
    ok = b["v_success"]
    assert losses[-1] < 0.6 * losses[0], losses[::25]
    assert float(ev[ok].mean()) > float(ev[~ok].mean()) + 0.05, (float(ev[ok].mean()), float(ev[~ok].mean()))
    return dict(loss_first=round(losses[0], 3), loss_last=round(losses[-1], 3), td_share=o["td_share"],
                v_success=round(float(ev[ok].mean()), 3), v_failure=round(float(ev[~ok].mean()), 3))


def test_quality_conditioned_acting():
    src = source()
    p = prompter()
    m = build()
    raw = src.get(8)
    noise = torch.randn(1, V.CHUNK, 32, generator=torch.Generator().manual_seed(4))
    a0, _ = W.act(m, p, raw, S_ALL, mode="off", q=0.0, noise=noise, steps=3)
    a9, _ = W.act(m, p, raw, S_ALL, mode="off", q=0.9, noise=noise, steps=3)
    assert torch.equal(a0, a9)               # at step 0 the quality output is zero: q changes nothing
    wake(m)
    a0, _ = W.act(m, p, raw, S_ALL, mode="off", q=0.0, noise=noise, steps=3)
    a9, _ = W.act(m, p, raw, S_ALL, mode="off", q=0.9, noise=noise, steps=3)
    assert not torch.equal(a0, a9)
    return dict(change=round(float((a0 - a9).abs().max()), 6))


# ---------- multi-robot ----------
def test_multirobot():
    src = source()
    p = prompter()
    m = build()
    r7 = src.get(8)
    r6 = dict(src.get(48), embodiment="so100", state=src.get(48)["state"][:6], actions=src.get(48)["actions"][:, :6],
              state_dim_mask=np.ones(6, bool), action_dim_mask=np.ones(6, bool), prev_action=np.zeros(6, np.float32))
    exs = [W.v2_example(p, r, S_ALL, None) for r in (r7, r6)]
    b = W.collate(exs)
    assert b["actions"].shape[-1] == 32 and b["action_dim_mask"].sum(1).tolist() == [7, 6]
    assert "Robot: so100\nTask:" in p.tok.decode(exs[1]["ids"]) and "Robot: widowx\nTask:" in p.tok.decode(exs[0]["ids"])
    g = lambda: torch.Generator().manual_seed(1)
    with torch.no_grad():
        o = m.robot_loss  # noqa: F841  (the v1 path is not used for v2 batches)
        feats, img = W.image_tokens(m, b, False)
        emb = W.lm_inputs(m, b, img, torch.zeros(2))
        t1 = W.policy_terms(m, b, emb, feats, g())
        # other numbers in the padded slots of the actions: the loss is unchanged
        junk = b["actions"].clone()
        pad = ~b["action_dim_mask"][:, None].expand_as(junk)
        junk[pad] = 3.0
        t2 = W.policy_terms(m, dict(b, actions=junk), emb, feats, g())
    assert torch.equal(t1["flow_sum"], t2["flow_sum"]) and torch.equal(t1["vit_sum"], t2["vit_sum"])
    # noise in the padded slots never reaches the robot's own numbers
    with torch.no_grad():
        n1 = torch.randn(2, V.CHUNK, 32, generator=g())
        n2 = n1.clone()
        n2[pad] = 5.0
        va, _ = velocity(m, b, noise=n1)
        vb, _ = velocity(m, b, noise=n2)
    keep = b["action_dim_mask"][:, None].expand_as(va)
    assert torch.equal(va[keep], vb[keep])
    return dict(flow=round(float(t1["flow_sum"]), 4))


# ---------- the v2 recipe through train.py ----------
def test_v2_run_and_resume():
    ids = ("v2check-straight", "v2check-resumed")
    page = OUT / "run-page"
    for r in ids:
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(page / "runs" / r, ignore_errors=True)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "6", "--quality-start", "2",
            "--val-every", "3"]
    t0 = time.time()
    out = run(base + ["--run-id", ids[0]])
    secs = time.time() - t0
    run(base + ["--run-id", ids[1], "--stop-at", "3"])
    run(base + ["--run-id", ids[1]])
    a, b = metrics(page, ids[0]), metrics(page, ids[1])
    for s_ in range(1, 7):
        assert a[s_]["loss"] == b[s_]["loss"], (s_, a[s_], b[s_])
    keys = set().union(*(a[s_]["loss"] for s_ in a if "loss" in a[s_]))
    assert {"flow", "fast", "vit", "text", "value", "video", "reason"} <= keys, keys
    assert "copycat" in out
    return dict(one_run_seconds=round(secs, 1), step6=a[6]["loss"], val6=a[6].get("val"))


# ---------- sizes ----------
def test_counts():
    full = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32))
    vid = V.video_settings(dict(video=True))
    try:
        v1 = V.count_parts(V.build(LM, "2b", meta=True, video=vid))
        v2 = V.count_parts(V.build(LM, "2b", meta=True, video=vid, v2=full))
    except OSError as e:          # the pinned config is not in the local cache and the hub is offline
        return dict(skipped=str(e)[:120])
    run_time = v2["total"] - v2["value"] - v2.get("video", 0) - v2["vit_head"]
    est = W.estimate_cost()
    return dict(v1_2b_video=v1, v2=v2, v2_robot_runs=run_time, v2_minus_v1=v2["total"] - v1["total"],
                cost={k: (round(v, 2) if v < 1e6 else f"{v:.3g}") for k, v in est.items()})


TESTS = [test_v1_build_identical, test_history, test_copycat, test_reasoning_layout, test_reasoning_model, test_act,
         test_value_leaks_and_insulation, test_value_math, test_value_seconds, test_no_video_skip, test_fast_refit,
         test_value_learns_synthetic, test_quality_conditioned_acting,
         test_multirobot, test_counts, test_v2_run_and_resume, test_v1_unchanged]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-k", default=None, help="only tests whose name contains this")
    args = ap.parse_args()
    smoke_data.make_root(DATA)
    tests = [t for t in TESTS if args.k is None or args.k in t.__name__]
    report, ok = {}, True
    for t in tests:
        t0 = time.time()
        try:
            res = t()
            report[t.__name__] = dict(pass_=True, seconds=round(time.time() - t0, 1), **(res or {}))
        except AssertionError as e:
            ok = False
            report[t.__name__] = dict(pass_=False, error=repr(e)[:1500])
        print(t.__name__, json.dumps(report[t.__name__], default=str), flush=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
