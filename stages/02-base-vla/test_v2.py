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
  end of episode  a chunk of movement deltas holds still past the episode's end, in the FAST codes too
  marker rows     (4B) no special token our text uses shares its word vector with another token, input or
                  output; their own rows train, resume and pass from 2a to 2b, on 1 process and on 2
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
                  the action expert; memory corruption; act() with reasoning off, subtask and on; a sample with a
                  written field over its cap trains without text
  value           leaks (V ignores reasoning, FAST, actions and q; Q ignores reasoning and q, reads
                  the actions); insulation (the value loss reaches the value expert only); with q = 0 the
                  value weights change no policy output; the TD projection; the advantage buffer; the
                  value loss falls on a small synthetic success-and-failure set; quality-conditioned
                  acting (q changes the actions once the quality input has trained)
  multi-robot     padded numbers never reach the loss or the robot's own numbers; a batch mixing a
                  7-number and a 6-number robot; the embodiment tag in the prompt
  v2 run          train.py --smoke --recipe v2 trains, and a stop and resume gives the same losses
  video, all      every robot source gets video targets: Bridge from the latent cache, the v2 loader's
                  other sources as frames that a frozen encoder (a tiny stand-in here) turns into latents
                  in the step; their offsets at each source's rate; targets past the end weigh 0; no
                  video for negatives; the encoder is no part of the model; train.py with the v2 loader
                  trains, logs the encoder, and resumes bit for bit
  video, 25 Dec   the clean video frame and the targets get the crop and jitter of the model's picture, Bridge
                  as frames too; clean-latent dropout by the draw number; the video checks per source
  upgrades        (24 Dec, V2.md 5d) the value expert's own clip; the expert width under --recipe v2;
                  instruction dropout (demonstrations only, nothing else changes); perturbed-action
                  negatives (reproducible, a minimum change, Q only, toward the failure return);
                  FrameSkip's sampler (the same pairs before the warm-up, kept frames after, resumable)
                  and train.py --frame-importance on Bridge, stopped and resumed
  audit, 28 Dec   the value loss by where its target comes from; the chunk error against standing still, the gripper held,
                  arm and gripper apart; how much of a recorded wrist turn a chunk makes
  v1's bugs       (25 Dec) a pose beyond p01 ... p99 is clipped at 5, not 1, in training and serving; weight decay on the
                  weight matrices only; --turn-boost draws chunks with a large wrist turn more often
  latent stats    per-source Wan latent statistics (--latent-stats per_source): the map, the script, the
                  loader's video_stats, encode_video, the start-up check against each source's own, the
                  refusals (missing, another encoder, a resume with others); bridge = the old run
  history pool    train.py --deterministic pools the past frames another way: the same tokens and gradients
  serving v2      sim_server.py on a v2 checkpoint: the training sample and v2.act's chunk; Best-of-N;
                  guidance; the reasoning cadence; sim_client's frame buffer over HTTP; v1 refuses
                  the v2 flags
  human video     role video_only rows (stage 06): a video loss and no action or value loss, alone and in a
                  batch with robot rows; train.py with them in the mix
  action latent   (V2.md, section 5g) the actions read the clean current-frame latent and nothing noisy
                  or future, bit for bit; which samples have one; the policy server without the denoiser
  image-text      (24 Dec) --text-ratio, the 2b-v2 mix with the grounding pool, and v2_stage_reads' draws
                  against the steps that take a batch; a missing pool set stops the run
  ViT head text   every robot's samples carry the cached embedding of the instruction they show (phrasings and
                  paraphrases too); train.py stops when a source's cache is missing, incomplete or dropped by
                  the loader; a source without instructions keeps the null vector; text_embed.py's files
  counts          parameter counts at full size (meta build) and the step-cost estimate
  flow draws      (V2.md, section 5l) --flow-draws and --tau-strata: no draw reaches another or the video, every
                  other loss and gradient stays, the mean gradient too, and its variance falls; each spread time
                  keeps its distribution; with and without the experts' mask tensor
  speed options   (V2.md, section 6c) recomputation off, the advantages read later, pinned batches: the same
                  numbers bit for bit; the cost estimate of --balance-ranks against the samples themselves
  speed, C1       (V2.md, section 6e) --two-backward, --sparse-last-lm, --varlen-lm and --wan-prefetch: every loss and
                  gradient against the step without them; --lm-checkpoint-skip auto; the compiled layers take any
                  number of rows without compiling again
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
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
TWO_ARMS = V.REPO / "outputs" / "smoke-two-arms" / "data"      # smoke_data.make_two_arm_root
LM = "qwen3"
os.environ["OPI_V2_REASON_PASSES"] = "0"      # the made-up stores have a few hundred labelled rows: no limit on them
ENV = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONWARNINGS": "ignore"}
# The made-up v2 stores have no filter lists: the quality filters (on by default) are off on them.
NO_FILTERS = {k: "off" for k in ("OPI_V2_FILTER", "OPI_V2_TRIM", "OPI_V2_IDLE", "OPI_V2_SO100_CALIB", "OPI_V2_SO100_SETS",
                                    "OPI_V2_SO100_RELATIVE")}          # its degrees need the calibration verdicts; test_serve_new_arm has them
S_ALL = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32,
                                  pad_mask=1))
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
        _CACHE["frames"] = BridgeFrames("train", root=DATA, state_clip=5.0, action_clip=2.0, action_scale="symmetric")      # as --recipe v2
        _CACHE["fast"] = FT.Fast(FT.ensure(Paths(DATA), action_clip=2.0, action_scale="symmetric"))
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


def run(args, script="train.py", root=HERE, **more_env):
    cmd = [sys.executable, str(root / script)] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=V.REPO, env={**ENV, **more_env}, capture_output=True, text=True)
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
    # never a text cut short: a field the model writes that is over its cap leaves the whole sample without text
    long_ = "the red cup is still on the left of the sink " * 60
    plain = W.v2_example(p, dict(raw, reason=None), S_ALL, None)
    assert all(len(p.ids(long_)) > c for c in W.CAPS.values())
    for r, field in ((r_task, "think"), (r_task, "subtask"), (r_task, "memory_out"), (r_task, "motion"), (r_motion, "motion")):
        for rng in (None, np.random.default_rng((1, 0))):
            ex = W.v2_example(p, dict(raw, reason=dict(r, **{field: long_})), S_ALL, rng, mode="full", keep_past=np.ones(5, bool))
            assert ex["reason_mode"] == "none" and all(ex[k] == plain[k] for k in ("ids", "kind", "reason_tgt", "fast_code", "fast_tgt")), (field, ex["reason_mode"])
    ex = W.v2_example(p, dict(raw, reason=dict(r_task, subtask=long_)), S_ALL, None, mode="subtask")
    assert ex["reason_mode"] == "none" and ex["ids"] == plain["ids"]
    # what it only reads does not count: the subtask alone fits beside a long thought, and a context text is no target
    ex = W.v2_example(p, dict(raw, reason=dict(r_task, think=long_)), S_ALL, None, mode="subtask")
    assert ex["reason_mode"] == "subtask" and max(ex["reason_tgt"]) >= 0
    ex = W.v2_example(p, dict(raw, reason=dict(r_ctx, latest_subtask=long_)), S_ALL, None, mode="full")
    assert ex["reason_mode"] == "full" and max(ex["reason_tgt"]) < 0
    # exactly at the cap it stays, whole
    n = next(n for n in range(1, 400) if len(p.ids(f"<think>{'a ' * n}b</think>\n")) == W.CAPS["think"])
    for more, mode in ((0, "full"), (4, "none")):
        ex = W.v2_example(p, dict(raw, reason=dict(r_task, think="a " * (n + more) + "b")), S_ALL, None, mode="full")
        text = p.tok.decode([t for t in ex["reason_tgt"] if t >= 0])
        assert ex["reason_mode"] == mode and ("b</think>\n" in text) == (mode == "full"), (more, ex["reason_mode"])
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
        ref = V.mask_dims(V.S1.sample_actions(V._Velocity(m, b), ctx, noise, steps=3), b)[0]
    assert torch.allclose(ref, a_off, atol=1e-5) and a_off[:, :7].all() and not a_off[:, 7:].any()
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
    with torch.autocast("cpu", dtype=torch.bfloat16):      # as under a GPU's bf16 autocast: float32 targets
        assert torch.equal(W.project(p, torch.tensor([-0.1, -0.1])), t)
        b = dict(v_has=torch.ones(2, dtype=torch.bool), v_return=torch.tensor([-0.5, -0.2]),
                 v_next=torch.tensor([1, -1]), v_reward=torch.tensor([-0.016, -0.016]))
        lg = torch.randn(2, W.N_BINS, dtype=torch.bfloat16)
        assert torch.isfinite(W.value_loss(b, lg, lg, lg)["value_sum"])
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


def test_value_loss_parts():
    """The value loss for the log by where its target comes from (the return, or the slow copy): the two parts and the
    negatives' term add up to value_sum, each part is the same loss on its samples alone, and neither has a gradient or changes one: value_sum
    and its gradients are, bit for bit, those of the loss written out without the parts, with and without the slow copy, the weights and the negatives."""
    import train as T
    b = dict(v_has=torch.tensor([True, True, True, False]), v_return=torch.tensor([-0.5, -0.4, -0.2, 0.0]), v_next=torch.tensor([1, -1, -1, -1]),
             v_reward=torch.full((4,), -0.016), v_fail_return=torch.full((4,), -1.0))
    g = torch.Generator().manual_seed(0)
    vl, ql, ev, qn = (torch.randn(4, W.N_BINS, generator=g) for _ in range(4))
    w = torch.tensor([0.5, 2.0, 1.0, 1.0])
    o = W.value_loss(b, vl.requires_grad_(), ql, ev, w)
    ce = lambda t, lg: -(t * lg.detach().log_softmax(-1)).sum(-1)
    ret = W.two_hot(b["v_return"])
    direct = [float(ce(ret, vl)[i] + ce(ret, ql)[i]) * float(w[i]) for i in (1, 2)]
    tgt = W.project(ev[1:2].softmax(-1), b["v_reward"][:1])
    boot = float(ce(tgt, vl[:1]) + ce(tgt, ql[:1])) * 0.5
    assert abs(o["value_direct_sum"] - sum(direct)) < 1e-4 and abs(o["value_boot_sum"] - boot) < 1e-4, o
    assert (o["value_direct_n"], o["value_boot_n"], o["value_n"]) == (3.0, 0.5, 3.5) and abs(o["td_share"] - 0.5 / 3.5) < 1e-6
    assert abs(float(o["value_sum"].detach()) - sum(direct) - boot) < 1e-4 and not any(torch.is_tensor(o[k]) for k in T.VALUE_PARTS)
    neg = W.value_loss(b, vl, ql, ev, w, dict(idx=torch.tensor([1]), q=qn[1:2]))
    assert all(neg[k] == o[k] for k in T.VALUE_PARTS) and float(neg["value_sum"].detach()) > float(o["value_sum"].detach())
    none = W.value_loss(b, vl, ql, None, w)                # as in validation, without the slow copy: every target is a return
    assert none["value_boot_n"] == 0 == none["value_boot_sum"] and abs(none["value_direct_sum"] - float(none["value_sum"].detach())) < 1e-5
    def plain(vl, ql, ev, w, neg):                         # value_loss without its numbers for the log
        has = b["v_has"].float() if w is None else b["v_has"].float() * w
        tgt = W.two_hot(b["v_return"])
        if ev is not None:
            tgt[:1] = W.project(ev[1:2].softmax(-1), b["v_reward"][:1])
        ce = lambda lg: -(tgt * lg.log_softmax(-1)).sum(-1)
        out = ((ce(vl) + ce(ql)) * has).sum()
        if neg is not None:
            out = out + (-(W.two_hot(b["v_fail_return"][neg["idx"]]) * neg["q"].log_softmax(-1)).sum(-1) * has[neg["idx"]]).sum()
        return out
    compared = 0
    for ev_ in (ev, None):
        for w_ in (w, None):
            for with_neg in (False, True):
                got = []
                for f in (lambda *x: W.value_loss(b, *x)["value_sum"], plain):
                    leaves = [x.detach().clone().requires_grad_() for x in (vl, ql, qn[1:2])]
                    loss = f(*leaves[:2], ev_, w_, dict(idx=torch.tensor([1]), q=leaves[2]) if with_neg else None)
                    loss.backward()
                    got.append([loss.detach(), *(x.grad for x in leaves)])
                assert (got[0][3] is not None) == with_neg == (got[1][3] is not None)
                assert all(torch.equal(x, y) for x, y in zip(*got) if x is not None) and all(float(x.abs().max()) > 0 for x in got[0] if x is not None), (w_, with_neg)
                compared += 2 + with_neg
    assert compared == 20
    flat = W.value_loss(b, torch.zeros(4, W.N_BINS), torch.zeros(4, W.N_BINS), ev)
    line = T.value_parts(flat)
    assert abs(line["value_direct"] - 2 * np.log(201)) < 1e-3 and abs(line["value_bootstrapped"] - 2 * np.log(201)) < 1e-3, line
    assert line["value_bootstrapped_share"] == 0.3333 and T.value_parts(none).keys() == {"value_direct", "value_bootstrapped_share"}
    assert T.value_parts(dict.fromkeys(T.VALUE_PARTS, 0.0)) == {}
    return line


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


def test_td_partner_rates():
    """The v2 loader's TD partner sits as many rows on as v2.collate looks for, at each source's own rate: Fractal's 3 Hz
    samples (2 rows; until 25 Dec the loader gave 4) bootstrap from the next state like the 5 Hz ones, plain and in the mix."""
    import contextlib
    import io
    sys.path.insert(0, str(smoke_data.V2_DATA))
    smoke_data.make_v2_root(DATA)
    import v2_frames as F
    from load_options import LoadOptions
    assert F.VALUE_STEP_S == W.VALUE_STEP_S and all(F.td_frames(hz) == W.td_frames(hz) for hz in (3, 3.0, 5, 10, 15, 30))
    p, out, srcs = prompter(), {}, {}
    with contextlib.redirect_stdout(io.StringIO()):
        for name in ("fractal", "droid", "so100_v1"):
            srcs[name] = F.V2Source(F.V2Frames(name, "train", root=DATA / "datasets" / "v2", labels="off", options=LoadOptions()))
    mix = F.V2Mix(srcs, dict(fractal=0.5, droid=0.3, so100_v1=0.2))
    for s_ in (*srcs.values(), mix):
        for i in range(0, len(s_), max(1, len(s_) // 40)):
            j = s_.partner(i)
            a = s_.get(i)
            n = W.td_frames(a["fps"])
            assert (j >= 0) == (a["value"]["frame"] + n < a["value"]["ep_len"]), (a["source"], i, j)
            if j < 0:
                continue
            b = W.collate([W.v2_example(p, x, S5, None) for x in (a, s_.get(j))])
            assert b["v_next"].tolist() == [1, -1], (a["source"], a["value"]["frame"])
            assert abs(float(b["v_reward"][0]) + 0.4 * (n / a["fps"]) / a["value"]["t_ref"]) < 1e-6
            out[a["source"]] = n
    assert out == dict(fractal=2, droid=4, so100_v1=4), out
    return dict(rows=out)


def test_history_pool_deterministic():
    """train.py --deterministic pools the past frames another way (the usual one's backward pass on a GPU changes from run
    to run): the same tokens and gradients, to rounding."""
    from types import SimpleNamespace
    worst = 0.0
    for n, k in ((256, 16), (64, 16)):
        tok, w = torch.randn(3, n, 12, requires_grad=True), torch.randn(3, k, 12)
        res = []
        for exact in (False, True):
            torch.use_deterministic_algorithms(exact)
            try:
                x = W.V2Parts.pool(SimpleNamespace(history_tokens=k), tok)
                res.append((x.detach(), torch.autograd.grad((x * w).sum(), tok)[0]))
            finally:
                torch.use_deterministic_algorithms(False)
        worst = max(worst, *(float((a - b).abs().max()) for a, b in zip(*res)))
    assert worst < 1e-6, worst
    return dict(worst=worst)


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
    each passes the per-robot check (largest round-trip error < 0.15, < 2% of chunks over the cap of 48 codes).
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
        # source by source: one bad source fails, though its robot passes as a whole
        good = {("a", "arm7"): val["arm7"][:200], ("b", "arm7"): val["arm7"][200:400], ("c", "arm6"): val["arm6"][:200]}
        ms = R.check_sources(d, good, log=lambda *_: None)
        assert ms["all_pass"] and set(ms["sources"]) == {"a", "b", "c"} and ms == json.loads((Path(d) / "tokenizers.json").read_text())
        noise = np.random.default_rng(5).uniform(-1, 1, (200, 8, 7)).astype(np.float32)
        ms = R.check_sources(d, {**good, ("b", "arm7"): noise}, max_long=0.0, max_error=0.05, log=lambda *_: None)
        assert not ms["all_pass"] and not ms["sources"]["b"]["arm7"]["passes"]
    short = lambda c: {x: round(c[x], 3) for x in ("max_error", "share_over_cap", "codes_mean")}
    return dict({k: dict(tokenizer=v["tokenizer"], shared=short(v["check_shared"]),
                         **({"own": short(v["check_own"])} if "check_own" in v else {})) for k, v in rb.items()},
                multifast_max_error=errs)


def test_video_targets():
    """Video targets for the data fixes: a wrong-instruction negative has no video target (the
    recorded future follows the true instruction); every Bridge sample with latents says which of its
    targets fall inside the episode (video_valid, collated), and with video_past_end="drop" a sample
    with a target past the end gets has_video False while the default keeps it as before."""
    from common import Paths
    from latents import LatentCache
    src = source()
    src.latents = LatentCache(paths=Paths(DATA))
    cached = np.flatnonzero(np.isin(src.f.ep, src.latents.episodes("train")))
    f = src.f
    end = [int(i) for i in cached if int(f.frame[i]) + 10 > int(f.row_len[i]) - 1][0]     # t + 10 past the end
    mid = [int(i) for i in cached if int(f.frame[i]) + 10 <= int(f.row_len[i]) - 1][0]
    r_end, r_mid = src.get(end), src.get(mid)
    assert r_mid["has_video"] and r_mid["video_valid"].tolist() == [True, True]
    assert r_end["has_video"] and not r_end["video_valid"][-1]                       # kept, as before
    neg = W.wrong_instruction(r_mid, "put the spoon in the pot")
    assert r_mid["has_video"] and not neg["has_video"] and neg["latents"] is r_mid["latents"]
    drop = W.BridgeV2Source(f, src.fast, latents=src.latents, video_past_end="drop")
    assert not drop.get(end)["has_video"] and drop.get(mid)["has_video"]
    p = prompter()
    b = W.collate([W.v2_example(p, r, S_ALL, None) for r in (r_mid, r_end, neg)])
    assert b["video_valid"].tolist() == [[True, True], r_end["video_valid"].tolist(), [True, True]]
    assert b["has_video"].tolist() == [True, True, False]
    plain = dict(r_mid)
    plain.pop("has_video")
    assert "has_video" not in W.wrong_instruction(plain, "x y z")
    return dict(end_valid=r_end["video_valid"].tolist())


def _video_model_and_rows():
    """A tiny model with video parts and cached Bridge samples: one whose targets are all inside its
    episode, one whose t + 10 falls past the end."""
    from common import Paths
    from latents import LatentCache
    torch.manual_seed(0)
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0, video=V.video_settings(dict(video=True)), v2=S_ALL).eval()
    with torch.no_grad():        # video_out starts at zero, which would hide where the frames sit
        m.video.video_out.weight.normal_(0, 0.02, generator=torch.Generator().manual_seed(9))
    src = source(fps=5)
    src.latents = LatentCache(paths=Paths(DATA))
    f = src.f
    cached = np.flatnonzero(np.isin(f.ep, src.latents.episodes("train")))
    end = [int(i) for i in cached if int(f.frame[i]) + 10 > int(f.row_len[i]) - 1][0]
    mid = [int(i) for i in cached if int(f.frame[i]) + 10 <= int(f.row_len[i]) - 1][0]
    return m, src.get(mid), src.get(end)


def _video_terms(m, b, seed=3):
    """The video pass's terms and its video token positions, with fixed draws."""
    with torch.no_grad():
        o = W.Trainer(m, S_ALL).robot_loss(b, torch.Generator().manual_seed(1), step=0,
                                           video_gen=torch.Generator().manual_seed(seed), teacher=None)
        vd = m.video_draws(b, torch.Generator().manual_seed(seed))
        pos = m.video_inputs(b, vd, torch.zeros(len(b["index"])))["pos"]
    return o, pos


def test_video_offsets():
    """Video targets sit at their own seconds on the action time axis: a sample with future_seconds
    and fps gets round(seconds x fps) steps (4 and 8 for 0.8 and 1.6 s at 5 Hz, 3 and 6 for 1 and 2 s
    at 3 Hz) as the frames' positions; without future_seconds the batch has no video_offsets and the
    frames sit at V.VIDEO_OFFSETS, and 1 and 2 s at 5 Hz give the same terms bit for bit."""
    assert W.video_offsets([0.8, 1.6], 5).tolist() == [4, 8] and W.video_offsets([1, 2], 3).tolist() == [3, 6]
    assert W.video_offsets([1, 2], 5).tolist() == list(V.VIDEO_OFFSETS)
    m, r, _ = _video_model_and_rows()
    p = prompter()
    mk = lambda raws: W.collate([W.v2_example(p, x, S_ALL, None) for x in raws])
    assert r.pop("future_seconds").tolist() == [1, 2]          # Bridge names them itself; a source may leave them out
    b_old = mk([r, r])
    assert "video_offsets" not in b_old
    b_same = mk([dict(r, future_seconds=np.array([1.0, 2.0], np.float32), fps=5.0)] * 2)
    b_new = mk([dict(r, future_seconds=np.array([0.8, 1.6], np.float32), fps=5.0),
                dict(r, future_seconds=np.array([1.0, 2.0], np.float32), fps=3.0)])
    assert b_new["video_offsets"].tolist() == [[4, 8], [3, 6]]
    assert mk([r, dict(r, future_seconds=np.array([0.8, 1.6], np.float32), fps=5.0)])["video_offsets"].tolist() \
        == [list(V.VIDEO_OFFSETS), [4, 8]]
    o_old, pos_old = _video_terms(m, b_old)
    o_same, pos_same = _video_terms(m, b_same)
    o_new, pos_new = _video_terms(m, b_new)
    a0 = b_old["act_pos"][:, :1]
    N = V.N_PER_FRAME
    want = lambda offs: torch.cat([a0.expand(-1, N)] + [(a0 + o).expand(-1, N) for o in offs], 1)
    assert torch.equal(pos_old[0], want(V.VIDEO_OFFSETS)[0]) and torch.equal(pos_same, pos_old)
    assert torch.equal(pos_new[0], want((4, 8))[0]) and torch.equal(pos_new[1], want((3, 6))[1])
    for k in ("video_sum", "video_n", "flow_sum"):
        assert torch.equal(torch.as_tensor(o_old[k]), torch.as_tensor(o_same[k])), k
    assert not torch.equal(o_old["video_sum"], o_new["video_sum"])
    assert torch.equal(o_old["flow_sum"], o_new["flow_sum"])         # the action rows never see the video rows
    return dict(offsets=b_new["video_offsets"].tolist())


def test_video_valid_weights():
    """vla.video_loss weights each predicted frame's tokens by video_valid: a target past the
    episode's end adds nothing to video_sum, video_n, the noise-level bins or the self-flow term, and
    train.py's count (V.video_tokens) agrees with video_n. With every target valid the terms equal
    those without video_valid (v1, or pad_mask 0) bit for bit."""
    m, r_mid, r_end = _video_model_and_rows()
    assert r_end["video_valid"].tolist() == [True, False]
    p = prompter()
    b = W.collate([W.v2_example(p, x, S_ALL, None) for x in (r_mid, r_end)])
    assert b["video_valid"].tolist() == [[True, True], [True, False]]
    N, F = V.N_PER_FRAME, len(V.VIDEO_OFFSETS)
    o, _ = _video_terms(m, b)
    assert o["video_n"] == 3 * N == V.video_tokens(b) and float(o["video_bin_n"].sum()) == 3 * N
    # the same draws with every target valid, and without video_valid
    b_all = dict(b, video_valid=torch.ones_like(b["video_valid"]))
    b_none = {k: v for k, v in b.items() if k != "video_valid"}
    o_all, o_none = _video_terms(m, b_all)[0], _video_terms(m, b_none)[0]
    assert o_all["video_n"] == o_none["video_n"] == 4 * N == V.video_tokens(b_none) == V.video_tokens(b_all)
    for k in ("video_sum", "video_bin_sum", "video_bin_n"):
        assert torch.equal(o_all[k], o_none[k]), k
    # by hand: the masked sum is the full sum less the second sample's second frame
    with torch.no_grad():
        vd = m.video_draws(b_none, torch.Generator().manual_seed(3))
        vd_w = dict(vd, valid=b["video_valid"].float())
        h = torch.randn(2, N * (1 + F), m.expert.width, generator=torch.Generator().manual_seed(4))
        tau = torch.tensor([0.3, 0.6])
        full = m.video_loss(dict(video_h=h), vd, tau)
        part = m.video_loss(dict(video_h=h), vd_w, tau)
        per_tok = ((full["video_pred"] - V.patchify(vd["noise"] - vd["x"])) ** 2).mean(-1)
    assert abs(float(part["video_sum"]) - float(full["video_sum"] - per_tok[1, N:].sum())) < 1e-3
    assert part["video_n"] == 3 * N and full["video_n"] == 4 * N
    with torch.no_grad():         # self-flow over the same tokens
        teacher = V.EmaTeacher(m)
        o_sf = W.Trainer(m, S_ALL).robot_loss(b, torch.Generator().manual_seed(1), step=0,
                                              video_gen=torch.Generator().manual_seed(3), teacher=teacher)
        o_sf_all = W.Trainer(m, S_ALL).robot_loss(b_all, torch.Generator().manual_seed(1), step=0,
                                                  video_gen=torch.Generator().manual_seed(3), teacher=teacher)
    assert float(o_sf["selfflow_sum"]) < float(o_sf_all["selfflow_sum"])
    return dict(video_n=o["video_n"], video_n_all=o_all["video_n"])


def test_pad_mask_attention():
    """Padded action steps (action_mask False: past the episode's end, or past a robot's horizon) are
    no attention key: with pad_mask the valid steps' velocity and the value expert's Q do not change
    when the padded steps' numbers do (an off-policy sample's steps count too: action_valid is the
    data's mask, not the policy's); without action_valid (pad_mask 0) they do, as before."""
    src = source(outcomes={0: False}, fps=5)
    p = prompter()
    m = wake(build())
    r = src.get(8)
    r["action_mask"] = np.arange(V.CHUNK) < 5          # Fractal's 5 of 8 steps
    b = W.collate([W.v2_example(p, r, S_ALL, None), W.v2_example(p, dict(r, value=dict(r["value"], bc=False)), S_ALL, None)])
    assert b["action_valid"].tolist() == [[True] * 5 + [False] * 3] * 2
    s0 = dict(S_ALL, pad_mask=0)
    b0 = W.collate([W.v2_example(p, r, s0, None)] * 2)
    assert "action_valid" not in b0
    g = torch.Generator().manual_seed(2)
    x = torch.randn(b["actions"].shape, generator=g)
    x2 = x.clone()
    x2[:, 5:] += 3.0
    tau = torch.tensor([0.4, 0.7])
    out = {}
    with torch.no_grad():
        for name, bb in (("mask", b), ("none", b0)):
            feats, img = W.image_tokens(m, bb, False)
            emb = W.lm_inputs(m, bb, img)
            _, ql, _, _ = W.value_pass(m, bb, emb)
            _, ql2, _, _ = W.value_pass(m, dict(bb, actions=torch.where(torch.arange(V.CHUNK)[None, :, None] >= 5,
                                                                         bb["actions"] + 3.0, bb["actions"])), emb)
            emb = W.lm_inputs(m, bb, img, torch.zeros(2))
            _, kv = m.lm(emb, bb["attn"], bb["pos"], capture=True)
            ctx = m.expert.context(kv, bb["pos"], bb["read_mask"], m.lm.rope)
            v, v2 = m.action_velocity(ctx, x, tau, bb), m.action_velocity(ctx, x2, tau, bb)
            out[name] = (float((v[:, :5] - v2[:, :5]).abs().max()), float((ql - ql2).abs().max()))
    assert out["mask"][0] < 1e-6 and out["mask"][1] < 1e-6, out
    assert out["none"][0] > 1e-6 and out["none"][1] > 1e-4, out
    return dict(change_valid_steps=out)


def test_validate_per_source():
    """v2.validate splits its numbers by the samples' source: every source of the held-out batches
    gets its sample count, flow, FAST, chunk error and value, and the per-source chunk error and
    value, weighted by their counts, give back the overall numbers."""
    import contextlib
    src = source(outcomes={0: False}, fps=5)
    p = prompter()
    m = build(S_ALL).eval()
    raws = []
    for k, i in enumerate((8, 30, 48, 70, 90, 110)):
        r = src.get(i)
        r["source"] = "alpha" if k % 3 else "beta"
        raws.append(r)
    loader = [W.collate([W.v2_example(p, r, S_ALL, None) for r in raws[:3]]),
              W.collate([W.v2_example(p, r, S_ALL, None) for r in raws[3:]])]
    assert loader[0]["source"] == ["beta", "alpha", "alpha"]
    res = W.validate(m, S_ALL, loader, [], p, "cpu", contextlib.nullcontext(), sample_steps=2, copycat=False)
    ps = res["per_source"]
    assert set(ps) == {"alpha", "beta"} and ps["alpha"]["samples"] == 4 and ps["beta"]["samples"] == 2
    for k in ("flow", "fast", "chunk_mse", "value"):
        assert all(ps[n][k] is not None and np.isfinite(ps[n][k]) for n in ps), (k, ps)
    n_steps = {n: sum(float(r["action_mask"].sum()) for r in raws if r["source"] == n) for n in ps}
    mse = sum(ps[n]["chunk_mse"] * n_steps[n] for n in ps) / sum(n_steps.values())
    assert abs(mse - res["chunk_mse"]) < 1e-4, (mse, res["chunk_mse"])
    keys = {"samples", "flow", "fast", "chunk_mse", "still_mse", "chunk_rel", "arm_mse", "arm_still_mse", "gripper_mse", "gripper_still_mse", "value"}
    assert all(set(x) == keys for x in [*ps.values(), *res["per_robot"].values()])
    assert all(abs(x["chunk_rel"] * x["still_mse"] / x["chunk_mse"] - 1) < 2e-3 for x in ps.values())
    # one arm of 7 numbers: six of them the arm's and one the gripper's
    for x in (*ps.values(), res):
        assert abs(x["chunk_mse"] - (6 * x["arm_mse"] + x["gripper_mse"]) / 7) < 1e-4 and abs(x["still_mse"] - (6 * x["arm_still_mse"] + x["gripper_still_mse"]) / 7) < 1e-4, x
    assert "turn_rate" not in res and not any("turn_rate" in x for x in ps.values())      # nobody asked
    # the wrist's turns (v2_frames.V2Mix.chunk_turns stands for `turns`): shares of the frames, and the mean over the recorded turns alone
    seen, by = [], {8: (90.0, 50.0, 0.5), 30: (60.0, 10.0, -0.1), 48: (10.0, 80.0, 9.0), 70: None, 90: (0.0, 0.0, 0.0), 110: (44.0, 45.0, 9.0)}
    def turns(i, x):
        seen.append((i, x.shape))
        return by[i]
    t = W.validate(m, S_ALL, loader, [], p, "cpu", contextlib.nullcontext(), sample_steps=2, copycat=False, turns=turns)
    assert [i for i, _ in seen] == [int(r["index"]) for r in raws] and all(s == (int(r["action_mask"].sum()), 32) for (_, s), r in zip(seen, raws)), seen
    assert (t["turn_rate"], t["turn_rate_recorded"], t["turn_frames"], t["turn_share_done"]) == (0.4, 0.4, 2, 0.2), t
    assert t["per_source"]["beta"]["turn_share_done"] == 0.5 and t["per_source"]["alpha"]["turn_share_done"] == -0.1
    rest = lambda x: str({k: v for k, v in x.items() if "turn" not in k and not k.startswith("per_")})      # as text: some are nan
    assert rest(t) == rest(res), (t, res)
    # by robot: two sources of one robot are one line, the pooled numbers
    assert set(res["per_robot"]) == {"widowx"} and res["per_robot"]["widowx"]["samples"] == 6
    assert abs(res["per_robot"]["widowx"]["chunk_mse"] - res["chunk_mse"]) < 1e-4
    val = sum(ps[n]["value"] * ps[n]["samples"] for n in ps) / 6
    assert abs(val - res["value"]) < 1e-4, (val, res["value"])
    return {n: {k: v for k, v in x.items() if k in ("samples", "flow", "chunk_mse")} for n, x in ps.items()}


def test_standing_still():
    """v2.chunk_errors: standing still holds each gripper where the chunk begins, so a gripper that stays open has no error
    in the baseline (an all-zero chunk had: it closes it). The arm and the gripper apart, on one arm, two arms, an SO-100 with its
    empty slot and tracked hands without a gripper; steps outside the mask do not count."""
    D, T_ = 32, V.CHUNK
    dims = {"one": range(7), "two": range(14), "so100": (0, 1, 2, 3, 4, 6), "hands": (*range(6), *range(7, 13))}
    true, dm = torch.zeros(4, T_, D), torch.zeros(4, D, dtype=torch.bool)
    for r, d in enumerate(dims.values()):
        dm[r, list(d)] = True
    true[:, :, 0] = 0.5                                     # the arm moves in one number
    true[0, :, 6] = 1.0                                     # open all along
    true[1, :, 6], true[1, 4:, 13] = 1.0, 1.0               # the left one open, the right one opens half way
    true[2, :, 6], true[2, :, 5] = 1.0, 9.0                 # the empty slot's number is not the robot's
    true[3, :, 6], true[3, :, 13] = 9.0, 9.0
    mask = torch.ones(4, T_, dtype=torch.bool)
    mask[0, 5:] = False
    true[0, 5:] = 7.0
    b = dict(actions=true, action_mask=mask, action_dim_mask=dm)
    pred = true.clone()
    pred[:, :, 6] -= 0.5 * dm[:, 6:7]                       # the first gripper half wrong, the arm right
    e = {k: x.tolist() for k, x in W.chunk_errors(pred, b).items()}
    assert e["n"] == [5, 8, 8, 8] and e["grip_n"] == [5, 8, 8, 0], e
    near = lambda got, want: np.allclose(got, want, atol=1e-5)
    assert near(e["grip_still"], [0, 4 * 0.5, 0, 0]) and near(e["arm_still"], [5 * 0.25 / 6, 8 * 0.25 / 12, 8 * 0.25 / 5, 8 * 0.25 / 12]), e
    assert near(e["still"], [5 * 0.25 / 7, (8 * 0.25 + 4) / 14, 8 * 0.25 / 6, 8 * 0.25 / 12]), e
    assert near(e["grip_mse"], [5 * 0.25, 8 * 0.125, 8 * 0.25, 0]) and near(e["arm_mse"], [0] * 4) and near(e["mse"], [5 * 0.25 / 7, 8 * 0.25 / 14, 8 * 0.25 / 6, 0]), e
    got = W.error_means({k: x[0] for k, x in e.items()})
    assert got["gripper_still_mse"] == 0.0 and got["arm_mse"] == 0.0 and got["gripper_mse"] == 0.25 and got["chunk_rel"] == 1.0, got
    assert W.error_means({k: x[3] for k, x in e.items()})["gripper_mse"] is None
    one = dict(actions=true[:1, :, :7], action_mask=mask[:1])               # v1's batch: 7 numbers and no action_dim_mask
    assert near(W.chunk_errors(pred[:1, :, :7], one)["still"], e["still"][:1])
    return got


def test_chunk_turns():
    """v2_frames.chunk_turns: the wrist's turn in a chunk, from the actions, for end-effector deltas (Franka, and Bridge through v1's
    frames), an SO-100's wrist-roll joint and a two-arm robot's hand poses across +-180 degrees; the recorded chunk itself makes all of its turn,
    half of it half, one the other way less than none; it finds the frames that large_turns finds from the states."""
    import contextlib
    import io
    import types
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    import v2_frames as F
    from loader import Normaliser
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    n, tmp = 40, Path(tempfile.mkdtemp(prefix="opi-turns-"))
    try:
        yaw = np.radians(np.interp(np.arange(n + 1), [0, 20, 24, n], [150, 150, 250, 250]))      # 100 degrees over rows 20 to 24, through +-180
        S = np.c_[0.01 * np.arange(n), np.zeros((n, 4)), wrap(yaw[:n]), np.ones(n)]
        A = np.c_[np.full((n, 3), 0.01), np.zeros((n, 2)), np.diff(yaw), np.ones(n)]
        t = np.linspace(0, 1, n)
        roll = np.interp(np.arange(n + 1), [0, 10, 14, n], [0, 0, 80, 80])
        so = np.c_[np.outer(t, [30, 40, 50, 20]), roll[:n], np.zeros(n), np.full(n, 40.0)]
        with contextlib.redirect_stdout(io.StringIO()):
            TF.make_store(tmp, "droid", [TF.episode(n, S, A, robot="franka", fps=15.0, step=3)])
            TF.make_store(tmp, "so100_v1", [TF.episode(n, so, np.c_[so[:, :4], roll[1:], so[:, 5:]], set_name="a/x")])
            fr = {k: F.V2Frames(k, "train", root=tmp, labels="off", options=TF.opts()) for k in ("droid", "so100_v1")}
        for k, f in fr.items():                             # wide ranges, so that the clip cuts no turn
            for z in f.norm_of.values():
                z.a_lo[z.arm], z.a_hi[z.arm] = -400.0, 400.0
        mix = F.V2Mix({k: F.V2Source(f) for k, f in fr.items()}, dict(droid=0.5, so100_v1=0.5))
        for k, f in fr.items():
            first, big = len(mix) + int(mix.raw[mix.names.index(k)]), F.large_turns(f, np.arange(n), 45)
            found = []
            for i in range(n):
                s = mix.get(first + i)
                x = np.zeros((V.CHUNK, 32), np.float32)     # as the model gives it: padded to its own width
                x[:, :7] = s["actions"]
                x = x[: int(s["action_mask"].sum())]
                rec, made, share = mix.chunk_turns(first + i, x)
                assert abs(rec - made) < 0.05 and (rec < 1 or abs(share - 1) < 1e-3), (k, i, rec, made, share)
                found.append(rec > 45)
                if big[i]:
                    state, z = f.state[i], f.norm_of[0]
                    raw = z.action_inverse(x[:, :7], state)
                    slot = 5 if k == "droid" else 4
                    zero = 0.0 if k == "droid" else state[4]
                    for part in (0.5, 0.0, -0.3):
                        y = raw.copy()
                        y[:, slot] = zero + part * (raw[:, slot] - zero)
                        _, d, sh = mix.chunk_turns(first + i, z.action(y, state))
                        assert abs(sh - part) < 2e-3 and abs(d - abs(part) * rec) < 0.1, (k, i, part, d, sh)
            assert found == big.tolist(), (k, np.flatnonzero(found), np.flatnonzero(big))
        # two arms with hand poses in degrees: the right hand turns 60 degrees through +-180, the left one rests
        pose = np.zeros((9, 14))
        pose[:, 12] = (170 + 7.5 * np.arange(9) + 180) % 360 - 180
        f = types.SimpleNamespace(info=dict(embodiment="agibot_g1", action="joint_abs"), state=pose[:-1], action=pose[1:], ep=np.zeros(8, int), norm_of={})
        rec, made, share = F.chunk_turns(f, 0, pose[1:].astype(np.float32))
        assert abs(rec - 60) < 1e-3 and abs(made - 60) < 1e-3 and abs(share - 1) < 1e-4, (rec, made, share)
        swap = pose[1:][:, [*range(7, 14), *range(7)]]      # the wrong hand makes the turn: it is made, but none of the recorded one
        _, made, share = F.chunk_turns(f, 0, swap)
        assert made > 100 and share < -1.5, (made, share)   # the right hand goes from 170 back to 0
        assert F.chunk_turns(types.SimpleNamespace(**{**vars(f), "human_pose": True}), 0, swap) is None
        # Bridge through v1's frames: a state of 8 numbers, one normaliser
        st = dict(p01=[-0.1] * 5 + [-1.0], p99=[0.1] * 5 + [1.0])
        f = types.SimpleNamespace(state=np.c_[S[:, :6], np.zeros(n), S[:, 6]], action=A.astype(np.float32), ep=np.zeros(n, int),
                                  norm=Normaliser(dict(action=st, state=st), 5.0, 2.0, "symmetric"))
        rec, made, share = F.chunk_turns(f, 18, f.norm.action(A[18:26]))
        assert abs(rec - 100) < 1e-2 and abs(made - 100) < 1e-2 and abs(share - 1) < 1e-3, (rec, made, share)
        return dict(droid=int(F.large_turns(fr["droid"], np.arange(n), 45).sum()), so100=int(F.large_turns(fr["so100_v1"], np.arange(n), 45).sum()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_fast_codes_at_clip_2():
    """The same motion takes the same number of codes whether the actions of the fit reach 1 or 2: the byte-level
    tokenizer's text rule (digits, letters and punctuation never in one code) is off (fast_refit.fit)."""
    import fast_refit as R
    sizes = dict(arm7=7, bimanual14=14)
    train, val = R.synthetic_chunks("train", 6_000, 0, sizes), R.synthetic_chunks("val", 500, 1, sizes)
    data, got = R.mix(train, 12_000), {}
    for c in (1.0, 2.0):
        p = R.fit(data + [np.full((8, 7), c), np.full((8, 7), -c)])
        got[c] = {k: R.roundtrip(p, x) for k, x in val.items()}
        assert p.min_token == -round(c * 10 * 8 ** 0.5) and all(x["decode_failures"] == 0 for x in got[c].values())
    for k in sizes:
        assert got[2.0][k]["codes_mean"] < 1.02 * got[1.0][k]["codes_mean"], got
    return {k: [round(got[c][k]["codes_mean"], 1) for c in got] for k in sizes}


def test_fast_whole_range():
    """A joint held at the clip for a whole chunk decodes, although the fit saw no such chunk (fast_refit.fit): a cosine number that
    its sample does not hold used to have no code, and a chunk with one decoded to nothing."""
    import fast_refit as R
    train = R.mix(R.synthetic_chunks("train", 4_000, 0, dict(arm6=6)), 4_000)
    train = [np.clip(x, -0.9, 0.9) for x in train] + [np.r_[np.zeros((7, 6)), np.full((1, 6), 2.0)]]      # one row at the clip
    p = R.fit(train)
    assert p.min_token == -57
    quiet = np.stack(train[:40])
    held = np.repeat(quiet, 6, 0)
    for k in range(len(held)):                         # joint k % 6 at a constant of its own, the clips included
        held[k, :, k % 6] = np.linspace(-2, 2, len(held))[k]
    ends = np.concatenate([held, np.full((1, 8, 6), 2.0), np.full((1, 8, 6), -2.0)])
    got = R.roundtrip(p, ends)
    assert got["decode_failures"] == 0 and got["max_error"] < R.MAX_ERROR, got
    # a sample that stops at 1.7: the run's clip says how far an action can go; one past the clip still counts
    short = [np.clip(x, -1.7, 1.7) for x in train]
    assert R.fit(short).min_token == -48 and R.fit(train, action_clip=1.0).min_token == -57
    low = R.roundtrip(R.fit(short), ends)
    assert low["max_error"] > 0.2, low                 # what it was: the numbers past the sample's have no code
    p = R.fit(short, action_clip=2.0)
    got = R.roundtrip(p, ends)
    assert p.min_token == -57 and got["decode_failures"] == 0 and got["max_error"] < R.MAX_ERROR, got
    with tempfile.TemporaryDirectory() as d:           # and through refit, a robot's own tokenizer included
        R.refit(dict(a=np.stack(short)), dict(a=np.stack(short[:50])), d, n_fit=4_000, max_error=0.0, log=lambda *_: None, action_clip=2.0)
        mf = R.MultiFast(d)
        assert mf.manifest["robots"]["a"]["tokenizer"] == "robot-a" and mf.proc("a").min_token == -57
    return {k: got[k] for k in ("max_error", "codes_mean")}


def test_fast_refit_steps():
    """A robot whose chunks cover fewer steps (Fractal's 5 of 8 with OPI_V2_FAST_STEPS=valid) shares
    the refit: tokenizers.json records its steps and MultiFast decodes it at that length."""
    import fast_refit as R
    train, val = R.synthetic_chunks("train", 6_000, 0, dict(arm7=7)), R.synthetic_chunks("val", 600, 1, dict(arm7=7))
    train["five"], val["five"] = train["arm7"][:, :5].copy(), val["arm7"][:, :5].copy()
    with tempfile.TemporaryDirectory() as d:
        man = R.refit(train, val, d, n_fit=6_000, log=lambda *_: None)
        assert man["robots"]["five"]["steps"] == 5 and man["robots"]["arm7"]["steps"] == 8, man["robots"]
        mf = R.MultiFast(d)
        codes = [mf.encode(x, "five") for x in val["five"][:20]]
        dec = mf.decode(codes, "five")
        assert dec.shape == (20, 5, 7) and np.abs(dec - val["five"][:20]).max() < R.MAX_ERROR
        assert mf.decode([mf.encode(val["arm7"][0], "arm7")], "arm7").shape == (1, 8, 7)
    return dict(five=round(man["robots"]["five"]["check_shared"]["max_error"], 3))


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


# ---------- stage 5: guards against shortcuts ----------
S5 = dict(S_ALL, **W.STAGE5_V2)


def test_stage5_roles():
    """Settings: unset keys mean v2's old behaviour, --recipe v2's values are STAGE5_V2. Who trains the
    policy: successes always; failures under bc as before, value only under none, at a low q under
    low_q (value only without the quality token); negatives never. A value-only sample has no flow,
    ViT or FAST target and no reasoning text, and keeps its value data."""
    assert all(S_ALL[k] == v for k, v in W.STAGE5_OLD.items())
    s_cli = W.settings_from_args(dict(history=5, value=True, quality=True, act_dim=32, **W.STAGE5_V2))
    assert all(s_cli[k] == v for k, v in W.STAGE5_V2.items())
    ok, fail, neg = dict(success=True), dict(success=False), dict(success=False, wrong_instruction=True)
    vo = dict(success=True, bc=False)
    role = lambda v, **kw: W.policy_role(v, dict(S_ALL, **kw))
    assert role(ok) == (True, False) and role(None) == (True, False)
    assert role(fail, fail_policy="bc") == (True, False) and role(fail, fail_policy="none") == (False, False)
    assert role(fail, fail_policy="low_q") == (True, True) and role(fail, fail_policy="low_q", quality=False) == (False, False)
    assert role(vo, fail_policy="low_q") == (True, True) and role(vo, fail_policy="bc") == (True, False)
    assert all(role(neg, fail_policy=m) == (False, False) for m in ("bc", "none", "low_q"))
    p = prompter()
    src = source(outcomes={int(e): False for e in np.unique(source().f.ep)})
    raw = src.get(8)
    for mode, keeps in (("bc", True), ("none", False), ("low_q", True)):
        ex = W.v2_example(p, raw, dict(S5, fail_policy=mode), None, mode="full")
        assert bool(np.asarray(ex["action_mask"]).any()) == keeps, mode
        assert (ex["n_codes"] > 0) == keeps and (any(t >= 0 for t in ex["reason_tgt"]) == keeps), mode
        assert ex["v_has"] and not ex["v_success"] and ex["v_fail_q"] == (mode == "low_q"), mode
        # under none it has no video target either, and its frames are not encoded for the clean latent
        rv = dict(raw, video_frames=np.zeros((3, 256, 256, 3), np.uint8), has_video=True, future_seconds=np.array([0.8, 1.6], np.float32))
        ev = W.v2_example(p, rv, dict(S5, fail_policy=mode, action_latent=1), None)
        assert ev["has_video"] == ev["has_clean"] == ("video_frames" in ev) == keeps and rv["has_video"], mode
    # run v2: none, and through the model a batch of failures gives the value loss alone
    import train as T
    assert T.parse_args(["--stage", "2b", "--recipe", "v2"]).fail_policy == S5["fail_policy"] == "none"
    assert T.parse_args(["--stage", "2b", "--recipe", "v2", "--fail-policy", "low_q"]).fail_policy == "low_q"
    b = W.collate([W.v2_example(p, src.get(i), S5, None) for i in (8, 24)])
    m = wake(build(S5))
    o = W.Trainer(m, S5, quality_start=0).robot_loss(b, torch.Generator().manual_seed(1), step=5)
    assert o["value_n"] == 2 and o["fast_n"] == o["flow_n"] == o["reason_n"] == 0, o
    (o["value_sum"] + o["fast_sum"] + o["flow_sum"] + o["vit_sum"] + o["reason_sum"]).backward()
    other = [n for n, x in m.named_parameters() if x.grad is not None and float(x.grad.abs().max()) > 0 and not n.startswith("v2.value")]
    assert not other, other
    return dict(old=W.STAGE5_OLD, v2=W.STAGE5_V2)


def test_stage5_returns_and_ranks():
    """Returns per (source, task): a typical success starts at -alpha whatever its length; a failure
    ends at -fail; reference_times falls back from the task to the source. The advantage buffer ranks
    within (source, task) once the task has min_task values (within the source before), keeps
    old-format state, and trims to max_tasks tasks."""
    assert abs(W.keyed_return(0, 61, True, 5, 12.0) + 0.4) < 1e-9          # 12 s episode, typical length 12 s
    assert abs(W.keyed_return(0, 601, True, 15, 40.0) + 0.4) < 1e-9        # 40 s at 15 Hz
    assert abs(W.keyed_return(60, 61, False, 5, 12.0) + 0.4) < 1e-9 and W.keyed_return(0, 61, False, 5, 6.0) == -1.0
    sec = {0: 10.0, 1: 12.0, 2: 14.0, 3: 11.0, 4: 13.0, 5: 40.0, 6: 50.0, 7: 30.0}
    task = {e: ("a" if e < 5 else "b") for e in sec}
    t = W.reference_times(sec, task, {e: e != 7 for e in sec}, min_eps=5)
    assert t[0] == 12.0 and t[5] == float(np.median([10, 12, 14, 11, 13, 40, 50])), t
    p = prompter()
    raw = source().get(46)
    v = dict(episode="x", frame=0, ep_len=61, success=True, key="k", t_ref=12.0)
    a = W.v2_example(p, dict(raw, fps=5, value=v), dict(S_ALL, return_norm="per_key"), None)
    b = W.v2_example(p, dict(raw, fps=5, value=v), S_ALL, None)
    assert abs(a["v_return"] + 0.4) < 1e-6 and abs(b["v_return"] + 12 / 50) < 1e-6
    assert abs(a["v_reward"] + 0.4 * 0.8 / 12) < 1e-6
    buf = W.AdvantageBuffer(min_task=3)
    buf.rank_and_push(["s"] * 6, [0, 1, 2, 3, 4, 5], ["easy"] * 3 + ["hard"] * 3)
    r = buf.rank_and_push(["s", "s"], [2.5, 2.5], ["easy", "new"])
    assert abs(r[0] - 1.0) < 1e-6 and abs(r[1] - 0.5) < 1e-6, r           # within "easy"; "new" falls back to the source
    old = W.AdvantageBuffer()
    old.load_state_dict({"s": [1.0, 2.0]})
    assert old.data == {"s": [1.0, 2.0]} and not old.tasks
    b2 = W.AdvantageBuffer(min_task=3)
    b2.load_state_dict(buf.state_dict())
    assert b2.data == buf.data and b2.tasks == buf.tasks
    small = W.AdvantageBuffer(max_tasks=2)
    small.rank_and_push(["s"] * 3, [0, 1, 2], ["a", "b", "c"])
    assert list(small.tasks) == ["s|b", "s|c"]
    return dict(t_ref=t)


def test_stage5_balance():
    """OutcomeBalance: with 10% real failures and 25% simulated failures in the draws, the weighted
    failure share comes to 0.4 (real) and 0.5 (sim) within each domain, weights have mean 1 over the
    value samples, and its counts survive a checkpoint."""
    rng = np.random.default_rng(0)
    bal = W.OutcomeBalance(0.4, 0.5)
    tot = {d: [0.0, 0.0] for d in ("real", "sim")}
    for _ in range(300):
        dom = list(rng.choice(["real", "sim"], 32, p=[0.7, 0.3]))
        succ = [rng.random() >= (0.1 if d == "real" else 0.25) for d in dom]
        has = [True] * 30 + [False] * 2
        bal.update(dom, succ, has)
        w = bal.weights(dom, succ, has)
        assert abs(w[:30].mean() - 1) < 1e-5 and (w[30:] == 0).all()
        for d, s_, w_ in zip(dom[:30], succ[:30], w[:30]):
            tot[d][0] += w_ * (not s_)
            tot[d][1] += w_
    share = {d: f / n for d, (f, n) in tot.items()}
    assert abs(share["real"] - 0.4) < 0.04 and abs(share["sim"] - 0.5) < 0.05, share
    b2 = W.OutcomeBalance(0.4, 0.5)
    b2.load_state_dict(bal.state_dict())
    assert b2.counts == bal.counts and not W.OutcomeBalance().active()
    return {k: round(v, 3) for k, v in share.items()}


def test_soar_paired_balance():
    """SOAR on the launch mix's own draws (of the draws with a value target, 78 demonstrations, droid_fail 4,
    soar 3.5 and armnetbench_fail 1; the other paired sets have domains of their own): as domain "soar_paired" its wins and failures carry half the weight each,
    also when the filters left 56% wins, and the real failures still get 40% of the real weight; as "real"
    its failures would carry most of SOAR's weight."""
    p = {k: v / 86.5 for k, v in dict(demo=78, droid_fail=4, soar=3.5, armnetbench_fail=1).items()}
    out = {}
    for soar_domain in ("soar_paired", "real"):
        rng, bal = np.random.default_rng(1), W.OutcomeBalance(0.4, 0.5)
        tot = {k: [0.0, 0.0] for k in ("soar", "real")}
        for step in range(700):
            src = rng.choice(list(p), 256, p=list(p.values()))
            succ = [s == "demo" or (s == "soar" and rng.random() < 0.56) for s in src]
            dom = [soar_domain if s == "soar" else "real" for s in src]
            bal.update(dom, succ, [True] * 256)
            w = bal.weights(dom, succ, [True] * 256)
            if step < 100:
                continue
            for s, ok, x in zip(src, succ, w):
                k = "soar" if s == "soar" else "real"
                tot[k][0] += x * (not ok)
                tot[k][1] += x
        out[soar_domain] = {k: f / n for k, (f, n) in tot.items()}
    new, old = out["soar_paired"], out["real"]
    assert abs(new["soar"] - 0.5) < 0.02 and abs(new["real"] - 0.4) < 0.02, out
    assert old["soar"] > 0.75, out
    # a checkpoint from before the domain existed loads; without the real balance SOAR is unweighted too
    b = W.OutcomeBalance(0.4, 0.5)
    b.load_state_dict(dict(counts=dict(real=[1.0, 10.0], sim=[0.0, 0.0])))
    assert b.counts["soar_paired"] == [0.0, 0.0] and W.OutcomeBalance().target["soar_paired"] == 0.0
    v = np.r_[np.linspace(0, 1, 20), np.linspace(0, -1, 20)]
    d = W.anti_cheat_diagnostics(v, np.tile(np.arange(20), 2), np.full(40, 20), np.arange(40) < 20, np.full(40, 5.0),
                                 ["soar_paired"] * 40, ["widowx/soar"] * 40, np.repeat([0, 1], 20))
    assert d["soar_paired_auroc"] > 0.9 and d["soar_paired_fail_share"] == 0.5
    return {k: {a: round(b_, 3) for a, b_ in x.items()} for k, x in out.items()}


def test_paired_domains_balance():
    """The approved value pool with all the paired domains in one mix, on the mix's own draws (the draws with a
    value target): each paired domain gets half its weight for its failures and half for its wins, whatever the
    filters left of them, while the real failures keep their 40%, and no domain changes another's share. The
    names are the ones the data sources write."""
    sys.path.insert(0, str(HERE.parent / "06-v2-data"))
    from sources import SOURCES
    assert {s.domain for s in SOURCES.values()} == {"real", "sim", *W.PAIRED_DOMAINS, *W.VIEW_DOMAINS}
    wins = dict(soar=0.56, roboarena_paired=0.45, robocolosseum_franka=0.5, robocolosseum_yam=0.62, raiden_paired=0.44)       # of the draws
    p = dict(demo=78, droid_fail=4, soar=3.5, roboarena_paired=1.5, robocolosseum_franka=1, robocolosseum_yam=1, armnetbench=0.5, armnetbench_fail=1, raiden_paired=1)
    n = sum(p.values())
    rng, bal = np.random.default_rng(1), W.OutcomeBalance(0.4, 0.5)
    tot = {}
    for step in range(2500):
        src = rng.choice(list(p), 256, p=[v / n for v in p.values()])
        succ = [s in ("demo", "armnetbench") or (s in wins and rng.random() < wins[s]) for s in src]
        dom = [SOURCES[s].domain if s in SOURCES else "real" for s in src]
        bal.update(dom, succ, [True] * 256)
        w = bal.weights(dom, succ, [True] * 256)
        assert abs(w.mean() - 1) < 1e-5
        if step < 200:
            continue
        for d, ok, x in zip(dom, succ, w):
            c = tot.setdefault(d, [0.0, 0.0])
            c[0] += x * (not ok)
            c[1] += x
    share = {d: f / a for d, (f, a) in tot.items()}
    assert set(share) == {"real", *W.PAIRED_DOMAINS}
    assert all(abs(share[d] - 0.5) < 0.02 for d in W.PAIRED_DOMAINS) and abs(share["real"] - 0.4) < 0.02, share
    off = W.OutcomeBalance()
    assert not off.active() and all(off.target[d] == 0 for d in W.PAIRED_DOMAINS)
    # every paired domain has its own diagnostics
    k = len(W.PAIRED_DOMAINS)
    v = np.tile(np.r_[np.linspace(0, 1, 20), np.linspace(0, -1, 20)], k)
    d = W.anti_cheat_diagnostics(v, np.tile(np.arange(20), 2 * k), np.full(40 * k, 20), np.tile(np.arange(40) < 20, k), np.full(40 * k, 5.0),
                                 np.repeat(W.PAIRED_DOMAINS, 40), np.repeat([f"x/{q}" for q in W.PAIRED_DOMAINS], 40), np.repeat(np.arange(2 * k), 20))
    assert all(d[f"{q}_auroc"] > 0.9 and d[f"{q}_fail_share"] == 0.5 for q in W.PAIRED_DOMAINS), d
    return {q: round(x, 3) for q, x in share.items()}


def test_armnetbench_balance():
    """ArmnetBench's wins (demonstrations) and failures (value only) on the launch mix's own draws, in micro-batches of
    16 TD pairs on 8 ranks, with instruction dropout taking a tenth of the demonstrations out of the value loss and only the
    policies' wins, 53% of the demonstrations' rows, giving value data: in their
    shared domain the failures carry a little over half of its value weight (0.58); as "real" they carried over 90%, which teaches V
    that this booth means failure. The two draws' shares come from the mix, the domains from sources.py."""
    sys.path.insert(0, str(HERE.parent / "06-v2-data"))
    from sources import SOURCES
    from v2_frames import DEFAULT_MIX
    names = ("armnetbench", "armnetbench_fail")
    assert {SOURCES[n].domain for n in names} == {"armnetbench_paired"} and "armnetbench_paired" in W.PAIRED_DOMAINS
    wins = dict(soar=0.56, roboarena_paired=0.45, robocolosseum_franka=0.5, robocolosseum_yam=0.62, raiden_paired=0.5)
    p = {n: v * (1.0 if n in wins or n.endswith("_fail") else 0.9) for n, v in DEFAULT_MIX.items()
         if v > 0 and SOURCES[n].role in ("bc", "value")}
    p["armnetbench"] *= 0.53
    src_p = np.array(list(p.values())) / sum(p.values())
    share = {}
    for fixed in (True, False):
        rng, bal, tot = np.random.default_rng(1), W.OutcomeBalance(0.4, 0.5), [0.0, 0.0]
        for step in range(3000):
            ranks = []
            for _ in range(8):
                src = np.repeat(rng.choice(list(p), 16, p=src_p), 2)
                win = np.repeat(rng.random(16), 2)
                ok = [bool(win[i] < wins[s]) if s in wins else not s.endswith("_fail") for i, s in enumerate(src)]
                ranks.append((src, [SOURCES[s].domain if fixed or s not in names else "real" for s in src], ok))
            for _, dom, ok in ranks:
                bal.update(dom, ok, [True] * 32)
            if step < 300:
                continue
            for src, dom, ok in ranks:
                for s, o, x in zip(src, ok, bal.weights(dom, ok, [True] * 32)):
                    if s in names:
                        tot[0] += x * (not o)
                        tot[1] += x
        share[fixed] = tot[0] / tot[1]
    assert 0.45 < share[True] < 0.62 and share[False] > 0.9, share        # above a half: a running count of so few wins is noisy
    return dict(shared_domain=round(share[True], 3), as_real=round(share[False], 3))


def test_real_without_failures():
    """The launch mix has no failure in "real" (droid_fail is at 0). On the mix's own draws (TD pairs, 8 micro-batches of 32,
    a tenth of the demonstrations without value data, 15% wrong instructions), weighted over the whole step by
    Trainer.balance_step, its wins keep a quarter of the value weight, as they had with droid_fail, instead of 89%, and
    every paired domain stays at half and half. A real failure brings the 40% rule
    back; Bridge on its own is unweighted; the weight comes from the saved counts, so a resume gives the same one."""
    sys.path.insert(0, str(HERE.parent / "06-v2-data"))
    from types import SimpleNamespace
    from sources import SOURCES
    from v2_frames import COOLDOWN_MIX, DEFAULT_MIX
    wins = dict(soar=0.56, roboarena_paired=0.45, robocolosseum_franka=0.5, robocolosseum_yam=0.62, raiden_paired=0.5)
    assert not [n for n, v in DEFAULT_MIX.items() if v > 0 and SOURCES[n].role == "value" and SOURCES[n].domain == "real"]
    old = dict(DEFAULT_MIX, droid_fail=0.0185, soar=0.0412, roboarena_paired=0.0129, robocolosseum_franka=0.0144)

    def run(mix, alone=W.REAL_ALONE, steps=900):
        p = {n: v * (1.0 if SOURCES[n].role == "value" else 0.9) for n, v in mix.items() if v > 0 and SOURCES[n].role in ("bc", "value")}
        names, q = list(p), np.array(list(p.values())) / sum(p.values())
        tr = W.Trainer(SimpleNamespace(v2=SimpleNamespace(value=torch.nn.Linear(1, 1), quality=None)),
                       dict(value_fail_share=0.4, value_sim_fail_share=0.5))
        rng, bal, tot = np.random.default_rng(1), W.OutcomeBalance(0.4, 0.5, real_alone=alone), {}
        tr.balance = bal
        for step in range(steps):
            parts = []
            for _ in range(8):
                src = [names[j] for j in np.repeat(rng.choice(len(names), 16, p=q), 2)]
                u, neg = np.repeat(rng.random(16), 2), torch.tensor(np.repeat(rng.random(16) < 0.15, 2))
                ok = torch.tensor([bool(x < wins[s]) if s in wins else SOURCES[s].role == "bc" for s, x in zip(src, u)])
                parts.append(dict(v_has=torch.ones(32, dtype=torch.bool), v_neg=neg, v_domain=[SOURCES[s].domain for s in src],
                                  v_success=ok & ~neg, v_orig_success=ok))
            tr.balance_step(parts)
            mean = 0.0
            for b in parts:
                dom, ok = b["v_domain"], b["v_orig_success"].tolist()
                w = bal.weights(dom, ok, [True] * 32, tr.balance_scale)
                mean += float(w.mean()) / 8
                for d, o, x in zip(dom, ok, w) if step >= 300 else ():
                    c = tot.setdefault(d, [0.0, 0.0])
                    c[o] += float(x)
            assert abs(mean - 1) < 1e-4, (step, mean)
        n = sum(map(sum, tot.values()))
        return bal, tot["real"][1] / n, {d: f / (f + w) for d, (f, w) in tot.items()}
    bal, now, fails = run(DEFAULT_MIX)
    was, plain, cool, cool_was = run(old)[1], run(DEFAULT_MIX, 1 - 1e-9)[1], run(COOLDOWN_MIX)[1], run(_cooldown(old))[1]
    assert plain > 0.8 and abs(now - 0.25) < 0.02 and abs(now - was) < 0.02 and abs(cool - cool_was) < 0.03, (plain, now, was, cool, cool_was)
    assert set(W.PAIRED_DOMAINS) == set(fails) - {"real"} and all(abs(f - 0.5) < 0.03 for d, f in fails.items() if d != "real"), fails
    b2 = W.OutcomeBalance(0.4, 0.5)
    b2.load_state_dict(bal.state_dict())
    assert b2.alone() == bal.alone() and 0 < bal.alone() < 0.1
    dom, ok = ["real", "real", "soar_paired", "soar_paired"], [True, True, True, False]
    a, b = bal.weights(dom, ok, [True] * 4), b2.weights(dom, ok, [True] * 4)
    assert (a == b).all() and a[0] == a[1] < a[2] and abs(a.mean() - 1) < 1e-5
    for _ in range(500):                              # real failures come: 40% of the real weight again
        bal.update(["real"] * 10, [True] * 9 + [False], [True] * 10)
    w = bal.weights(["real"] * 10, [True] * 9 + [False], [True] * 10)
    assert abs(w[9] / w.sum() - 0.4) < 0.01, w
    solo = W.OutcomeBalance(0.4, 0.5)
    solo.update(["real"] * 4, [True] * 4, [True] * 4)
    assert solo.alone() == 1.0 and (solo.weights(["real"] * 4, [True] * 4, [True] * 4) == 1).all()
    return dict(real_share=round(now, 3), with_droid_fail=round(was, 3), unscaled=round(plain, 3), cooldown=round(cool, 3))


def _cooldown(mix):
    from v2_frames import cooldown_weights
    return cooldown_weights(mix)


def test_stage5_wrong_instruction():
    """Wrong-instruction negatives: with the share at 1 every value sample takes another instruction
    of its own source, aims at the failure return, has no policy target and no video target, forms
    no TD pair and pushes nothing into the advantage buffer; at 0 the sequences are those of before. In a balanced batch
    through Trainer.robot_loss, failures under low_q get q in (0, 0.2]."""
    p, S = prompter(), dict(S5, fail_policy="low_q")
    eps = np.unique(source().f.ep)
    src = source(outcomes={int(e): bool(k % 2) for k, e in enumerate(eps[::4])}, fps=5)
    keys = [(8, 101), (8 + src.td, 102), (48, 103), (90, 104)]
    plain = [W.V2Samples(src, p, dict(S, wrong_instruction=0.0), seed=0)[k] for k in keys]
    before = [W.V2Samples(src, p, S_ALL, seed=0)[k] for k in keys]
    assert [x["ids"] for x in plain] == [x["ids"] for x in before]
    negs = [W.V2Samples(src, p, dict(S, wrong_instruction=1.0), seed=0)[k] for k in keys]
    for x, n in zip(plain, negs):
        assert n["v_neg"] and not n["v_success"] and n["ids"] != x["ids"]
        assert not np.asarray(n["action_mask"]).any() and n["n_codes"] == -1 and all(t < 0 for t in n["reason_tgt"])
        assert n["v_return"] <= x["v_return"] and (not x["v_success"] or n["v_return"] < x["v_return"] or
                                                   x["v_return"] == -1.0)
    bn = W.collate(negs)
    texts = [p.tok.decode(n["ids"]).split("Task: ")[1].split("\n")[0] for n in negs]
    assert bn["v_next"][0] < 0 or texts[0] == texts[1]
    assert (W.collate([plain[0], negs[1]])["v_next"] < 0).all() and (W.collate([negs[0], plain[1]])["v_next"] < 0).all()
    texts = set(texts)
    assert texts <= {str(t) for t in src.f.episode_instruction.values()}, texts        # as written there, not in lower case
    # a negative keeps its latents but no video target (the true future under the wrong instruction)
    raw = dict(src.get(8, 101), latents=np.zeros((3, 16, 32, 32), np.float16), has_video=True)
    neg = W.wrong_instruction(raw, "another task")
    assert neg["has_video"] is False and raw["has_video"] is True and "latents" in neg
    # through robot_loss: negatives push nothing, low-q failures get a small q
    m = build(S)
    tr = W.Trainer(m, S, quality_start=0)
    mixed = W.collate(plain[:2] + negs[2:])
    with torch.no_grad():
        o = tr.robot_loss(mixed, torch.Generator().manual_seed(1), step=5)
    pushed = sum(len(v) for v in tr.buffer.data.values())
    assert pushed == 2, pushed
    fails = [W.V2Samples(src, p, S, seed=0)[(int(i), 7)] for i in np.flatnonzero(np.isin(src.f.ep, [e for e, ok in src.outcomes.items() if not ok]))[:4]]
    bf = W.collate(fails)
    assert bool(bf["v_fail_q"].all())
    seen = []
    orig = W.with_quality
    W.with_quality = lambda vla, emb, kind, q: seen.append(q.clone()) or orig(vla, emb, kind, q)
    try:
        with torch.no_grad():
            tr.robot_loss(bf, torch.Generator().manual_seed(1), step=0)
    finally:
        W.with_quality = orig
    q = seen[-1]
    assert bool(((q > 0) & (q <= 0.2)).all()), q
    return dict(negatives=len(negs), q_fail=[round(float(x), 3) for x in q], value_n=o["value_n"])


def test_demo_wrong_text_rate():
    """--demo-wrong-text-rate 0.03 beside --wrong-instruction 0.15: demonstrations are swapped on 3% of their draws, all of them among
    the 15% of before with the same text, and every other sequence is the same; paired and value-only samples and practice runs stay at
    15%, with weight 1. On the launch mix and the cool-down's, through Trainer.balance_step, each part of the value weight (swapped and
    true demonstrations, the paired domains' failures) is what it was, and the policy gets about 14% more draws. The weights
    reach robot_loss with the outcome balance on or off; DrawCosts sees the same swaps; off, a batch has no new key."""
    import train as T
    sys.path.insert(0, str(HERE.parent / "06-v2-data"))
    from types import SimpleNamespace
    from sources import SOURCES
    from v2_frames import COOLDOWN_MIX, DEFAULT_MIX
    S = dict(S5, demo_wrong_text_rate=0.03)
    # settings: off by default, through train.py's flags, and refused where it cannot work
    parse = lambda *x: T.parse_args(["--stage", "2b", "--recipe", "v2", *x])
    assert parse().demo_wrong_text_rate == -1 == T.v2_settings(parse())["demo_wrong_text_rate"] == S_ALL["demo_wrong_text_rate"]
    assert T.v2_settings(parse("--demo-wrong-text-rate", "0.03"))["demo_wrong_text_rate"] == 0.03
    for bad in (("--demo-wrong-text-rate", "3"), ("--demo-wrong-text-rate", "0"), ("--demo-wrong-text-rate", "0.03", "--wrong-instruction", "0"),
                ("--demo-wrong-text-rate", "0.3", "--wrong-instruction", "0.15")):
        try:
            with __import__("contextlib").redirect_stderr(__import__("io").StringIO()):
                parse(*bad)
        except SystemExit:
            continue
        raise AssertionError(f"{bad} was let through")
    demo = dict(success=True, bc=True, domain="real")
    q, wrong, true = W.wrong_text_rate(demo, S)
    assert q == 0.03 and abs(wrong - 5) < 1e-9 and abs(q * wrong - 0.15) < 1e-9 and abs((1 - q) * true - 0.85) < 1e-9
    for v in (None, dict(demo, domain="soar_paired"), dict(demo, value_only=True), dict(demo, success=False), dict(demo, bc=False), dict(demo, domain="sim")):
        assert W.wrong_text_rate(v, S) == (0.15, 1.0, 1.0), v
    assert W.wrong_text_rate(demo, S5) == (0.15, 1.0, 1.0)

    class Paired:
        """The same samples as rollouts of a paired, value-only source."""

        def __init__(self, src):
            self.src = src

        def __len__(self):
            return len(self.src)

        def get(self, i, draw=None):
            r = self.src.get(i, draw)
            return dict(r, value=dict(r["value"], domain="soar_paired", value_only=True))

        def other_instruction(self, i, draw=0):
            return self.src.other_instruction(i, draw)
    p, src = prompter(), source()
    keys = [(int(i), n) for n, i in enumerate(np.random.default_rng(0).integers(len(src), size=1500))]
    old, new = (W.V2Samples(src, p, s, seed=0) for s in (S5, S))
    old, new = [old[k] for k in keys], [new[k] for k in keys]
    was, now = (np.array([x["v_neg"] for x in xs]) for xs in (old, new))
    assert abs(was.mean() - 0.15) < 0.03 and abs(now.mean() - 0.03) < 0.013 and not (now & ~was).any(), (was.mean(), now.mean())
    assert all(a["ids"] == b["ids"] for a, b, x, y in zip(old, new, was, now) if x == y)
    w = np.array([x["v_weight"] for x in new])
    assert np.allclose(w[now], 5) and np.allclose(w[~now], 0.85 / 0.97) and not any("v_weight" in x for x in old)
    pair = [W.V2Samples(Paired(src), p, S, seed=0)[k] for k in keys[:400]]
    assert [x["v_neg"] for x in pair] == was[:400].tolist() and all(x["v_weight"] == 1 for x in pair)
    assert "v_weight" not in W.V2Samples(src, p, S, seed=0, train=False)[3]
    assert W.DrawCosts(src, S, seed=0, n_image=p.n_image)._draw(61, 5).random() == np.random.default_rng((0, 61, 5)).random()
    cost = W.DrawCosts(src, S, seed=0, n_image=p.n_image)
    with __import__("unittest").mock.patch.object(W.DrawCosts, "FAST", 0.0):
        bare = cost.both(keys)[1]
    assert ((cost.both(keys)[1] - bare == 0) == now).all()

    def run(mix, rate, steps=1000):
        """Shares of the draws and of the value weight of each part of the mix, from step 200 on."""
        s = dict(S5, demo_wrong_text_rate=rate)
        pr = {n: v for n, v in mix.items() if v > 0 and SOURCES[n].role in ("bc", "value")}
        names, pr = list(pr), np.array(list(pr.values())) / sum(pr.values())
        tr = W.Trainer(SimpleNamespace(v2=SimpleNamespace(value=torch.nn.Linear(1, 1), quality=None)), s)
        g, draws, weight, top = np.random.default_rng(2), {}, {}, 0.0
        for step in range(steps):
            batches, kinds = [], []
            for _ in range(8):
                rows = []
                for j, u, x, d in zip(g.choice(len(names), 32, p=pr), *g.random((3, 32))):
                    value = SOURCES[names[j]].role == "value"
                    v = dict(success=bool(not value or u < 0.5), bc=not value, value_only=value, domain=SOURCES[names[j]].domain)
                    r, wrong, true = W.wrong_text_rate(v, s)
                    neg = bool(x < r)
                    part = "paired" if v["domain"] != "real" else "demo"
                    rows.append((part + (" swapped" if neg else " true" if v["success"] else " failed"), v, neg, wrong if neg else true, neg or value or d > 0.1))
                b = dict(v_has=torch.tensor([r[4] for r in rows]), v_neg=torch.tensor([r[2] for r in rows]), v_domain=[r[1]["domain"] for r in rows],
                         v_success=torch.tensor([r[1]["success"] and not r[2] for r in rows]), v_orig_success=torch.tensor([r[1]["success"] for r in rows]))
                batches.append(b if rate < 0 else dict(b, v_weight=torch.tensor([r[3] for r in rows])))
                kinds.append([r[0] for r in rows])
            tr.balance_step(batches)
            ws = [tr.balance.weights(b["v_domain"], b["v_orig_success"].tolist(), W.value_shares(b), tr.balance_scale) for b in batches]
            assert abs(sum(map(np.sum, ws)) / sum(int(b["v_has"].sum()) for b in batches) - 1) < 1e-4
            for k, x in zip(sum(kinds, []), np.concatenate(ws)) if step >= 200 else ():
                draws[k], weight[k], top = draws.get(k, 0) + 1, weight.get(k, 0.0) + float(x), max(top, float(x))
        n, m = sum(draws.values()), sum(weight.values())
        return {k: x / n for k, x in draws.items()}, {k: x / m for k, x in weight.items()}, top
    res = {}
    for phase, mix in (("main", DEFAULT_MIX), ("cooldown", COOLDOWN_MIX)):
        (d0, w0, t0), (d1, w1, t1) = run(mix, -1.0), run(mix, 0.03)
        rate = lambda d, k: d[f"{k} swapped"] / sum(x for n, x in d.items() if n.startswith(k))
        assert abs(rate(d0, "demo") - 0.15) < 0.005 and abs(rate(d1, "demo") - 0.03) < 0.003, (d0, d1)
        assert abs(rate(d0, "paired") - 0.15) < 0.01 and abs(rate(d1, "paired") - 0.15) < 0.01, (d0, d1)
        assert 1.12 < d1["demo true"] / d0["demo true"] < 1.16, (d0, d1)
        assert all(abs(w1[k] / w0[k] - 1) < 0.06 for k in w0), (phase, w0, w1)
        res[phase] = dict(more_policy_draws=round(d1["demo true"] / d0["demo true"], 3), swapped_weight=[round(w0["demo swapped"], 4), round(w1["demo swapped"], 4)],
                          true_weight=[round(w0["demo true"], 4), round(w1["demo true"], 4)], largest_weight=[round(t0, 2), round(t1, 2)])
    # through robot_loss: each sample's own loss times its weight, at mean 1, whether the outcomes are balanced or not
    pick = [x for x, n in zip(new, now) if n and x["v_has"]][:2] + [x for x, n in zip(new, now) if not n and x["v_has"]][:4]
    for s in (dict(S, action_negatives=0.0), dict(S, action_negatives=0.0, value_fail_share=0.0, value_sim_fail_share=0.0)):
        m = wake(build(s))
        b = dict(W.collate(pick), rows={})
        o = W.Trainer(m, s, quality_start=1000).robot_loss(b, torch.Generator().manual_seed(1), step=0)
        ws = b["v_weight"] * len(pick) / b["v_weight"].sum()
        assert abs(float((b["rows"]["value"][0].cpu() * ws).sum()) / float(o["value_sum"].detach()) - 1) < 1e-4 and abs(o["value_n"] - len(pick)) < 1e-3
        assert float(ws.max() / ws.min()) > 5
    return dict(swapped=[round(float(was.mean()), 4), round(float(now.mean()), 4)], **res)


def test_quality_stays_off():
    """--recipe v2 never switches the quality token on by itself: at every step of the launch run every sample sees q = 0,
    however large its advantage, and a failure trains the value expert only; the policy server's default is q = 0. A start
    inside the run still switches it on, and --fail-policy low_q still gives a failure a low q."""
    import train as T
    v2 = ["--stage", "2b", "--recipe", "v2", "--steps", "750000"]
    a = T.parse_args(v2)
    assert a.quality == 1 and a.quality_start == 750_001 > a.steps, a.quality_start
    assert T.parse_args([*v2, "--quality-start", "3000"]).quality_start == 3000
    p, src, m = prompter(), source(outcomes={0: False}), build(S5)
    ok = np.flatnonzero(src.f.ep != 0)[:3]
    low = dict(S5, fail_policy="low_q")
    batch = lambda s: W.collate([W.v2_example(p, src.get(int(i)), s, None) for i in [*ok, 2]])
    b, bl = batch(S5), batch(low)
    assert b["v_fail_q"].tolist() == [False] * 4 and bl["v_fail_q"].tolist() == [False] * 3 + [True]
    assert b["v_has"].all() and b["v_success"].tolist() == [True] * 3 + [False]
    def seen(start, step, b=b, s=S5):
        got, orig = [], W.with_quality
        W.with_quality = lambda vla, emb, kind, q: got.append(q.clone()) or orig(vla, emb, kind, q)
        try:
            with torch.no_grad():
                W.Trainer(m, s, quality_start=start).robot_loss(b, torch.Generator().manual_seed(1), step=step)
        finally:
            W.with_quality = orig
        return got[-1]
    for step in (0, 3000, a.steps - 1):
        assert float(seen(a.quality_start, step).abs().max()) == 0.0, step
        q = seen(a.quality_start, step, bl, low)
        assert float(q[:3].abs().max()) == 0.0 and 0 < float(q[3]) <= S5["fail_q_max"], (step, q)
    on = seen(3000, 3000)
    assert float(on[:3].max()) > 0
    return dict(fail_q=round(float(q[3]), 3))


def test_stage5_diagnostics():
    """The anti-shortcut checks on made-up values: a V that reads only the domain (real high, sim low)
    shows within-domain AUROC 0.5 and a large real-minus-sim gap at t = 0; a V that tracks success and
    time shows AUROC 1, a gap near 0 and monotone values on successes."""
    rng = np.random.default_rng(0)
    rows = []
    for d in ("real", "sim"):
        for e in range(40):
            ok = e % 2 == 0
            for fr in range(0, 50, 5):
                rows.append((d, f"{d}{e}", fr, 51, ok))
    dom = [r[0] for r in rows]
    ep = [hash(r[1]) % 10_000 for r in rows]
    fr = np.array([r[2] for r in rows])
    ln = np.array([r[3] for r in rows])
    ok = np.array([r[4] for r in rows])
    key = [f"widowx/{d}" for d in dom]
    cheat = np.where(np.array(dom) == "real", -0.2, -0.8) + rng.normal(0, 0.01, len(rows))
    honest = -0.4 * (1 - fr / 50) - 0.4 * (~ok) * (fr / 50 + 0.2) + rng.normal(0, 0.005, len(rows))
    c = W.anti_cheat_diagnostics(cheat, fr, ln, ok, np.full(len(rows), 5.0), dom, key, ep)
    h = W.anti_cheat_diagnostics(honest, fr, ln, ok, np.full(len(rows), 5.0), dom, key, ep)
    assert abs(c["real_auroc"] - 0.5) < 0.15 and abs(c["gap_t0"]) > 0.5, c
    assert h["real_auroc"] > 0.95 and h["sim_auroc"] > 0.95 and abs(h["gap_t0_success"]) < 0.02, h
    assert h["real_monotonic"] > 0.9 and h["sim_monotonic_episode"] > 0.9, h
    assert abs(W.auroc([1, 2, 3], [0, 0.5]) - 1.0) < 1e-9 and abs(W.auroc([1, 1], [1, 1]) - 0.5) < 1e-9
    return dict(cheat={k: round(v, 3) for k, v in c.items() if "auroc" in k or "gap" in k},
                honest={k: round(v, 3) for k, v in h.items() if "auroc" in k or "gap" in k or "monotonic" in k})


BEFORE_GUARDS = "8aca7be"      # branch v2 just before stage 5's guards (21 Dec 2026)


def test_v2_old_behaviour():
    """train.py --smoke --recipe v2 with stage 5's guards turned off (the STAGE5_OLD flags) gives the
    same losses, validation numbers and final weights, bit for bit, as $OPI_V2_REF's code (default
    BEFORE_GUARDS; a fixed commit, since the branch itself moves on)."""
    tmp = Path(tempfile.mkdtemp(prefix="opi-v2ref-"))
    try:
        ref = tmp / "repo"
        (ref / "stages").mkdir(parents=True)
        arch = subprocess.run(["git", "archive", os.environ.get("OPI_V2_REF", BEFORE_GUARDS), "stages/02-base-vla"],
                              cwd=V.REPO, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(ref)], input=arch.stdout, check=True)
        for d in ("stages/00-set-the-table", "stages/01-noise-into-motion", "tools"):
            os.symlink(V.REPO / d, ref / d)
        off = ["--value-fail-share", "0", "--value-sim-fail-share", "0", "--wrong-instruction", "0",
               "--return-norm", "fixed", "--adv-key", "source", "--fail-policy", "bc", "--pad-mask", "0",
               "--value-clip", "0", "--instruction-dropout", "0", "--action-negatives", "0", "--latent-stats", "bridge",
               "--cooldown-frac", "0", "--action-latent", "0", "--text-every", "1", "--mix", "2b", "--pack", "0", "--flow-draws", "1", "--tau-strata", "0",
               "--text-weight", "0.1", "--weight-decay", "0", "--state-clip", "1", "--action-clip", "1", "--value-memory", "1",
               "--reason-split", "0.5", "0.25", "0.25"]
        out = {}
        for which, root, extra in (("ref", ref / "stages" / "02-base-vla", []), ("now", HERE, off)):
            rid = f"v2old-{which}"
            o, page = tmp / "out" / rid, tmp / "page"
            run(["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "4", "--quality-start", "2",
                 "--run-id", rid, "--out", o, "--page-out", page, "--data-root", DATA, "--val-every", "2"] + extra,
                root=root, OPI_TEST_POINTS_STAY="1", OPI_V2_ACTION_SCALE="range")
            out[which] = (metrics(page, rid), torch.load(o / "final.pt", weights_only=False)["model"])
        (mr, wr), (mn, wn) = out["ref"], out["now"]
        assert mr == mn, (mr, mn)
        assert set(wr) == set(wn) and all(torch.equal(wr[k], wn[k]) for k in wr)
        return dict(steps=len(mr), last=mr[max(mr)])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
    # every tag's prompt fits whole (the split tags of the v2 loader too); the first five fit the
    # earlier cap of 8 tokens, so their sequences are as before
    lens = {k: len(p.ids(f"Robot: {t}\n")) for k, t in W.EMBODIMENT_TAGS.items()}
    assert max(lens.values()) <= W.TAG_CAP and all(lens[k] <= 8 for k in ("widowx", "google_robot", "franka", "so100", "so101")), lens
    for k, t in W.EMBODIMENT_TAGS.items():
        assert f"Robot: {t}\nTask:" in p.tok.decode(W.v2_example(p, dict(r7, embodiment=k), S_ALL, None)["ids"]), k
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
            "--val-every", "3", "--text-ratio", "0.25"]      # an image-text step inside the 6 (the launch's 0.125 is every 8th)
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


# ---------- video targets on every robot source (V2.md, section 5c) ----------
def _v2_loader_mix(video_all=1, split="train", seconds=None, idle=None, video_augment=1):
    """v2_frames.build_mix over the smoke root: Bridge (BridgeV2Source; with video_augment 0 its video from the
    latent cache) and the small DROID, Fractal and SO-100 stores of smoke_data.make_v2_root."""
    import contextlib
    import io
    from common import Paths
    from latents import LatentCache
    smoke_data.make_v2_root(DATA)
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import v2_frames as F
    env = {"OPI_V2_LABELS": "off", "OPI_V2_FAILURES": "off", **NO_FILTERS}
    if seconds:
        env["OPI_V2_VIDEO_SECONDS"] = ",".join(str(x) for x in seconds)
    if idle:
        env["OPI_V2_IDLE"] = str(idle)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        args = argparse.Namespace(data_root=str(DATA), video_all=video_all, reasoning=0, video_augment=video_augment)
        with contextlib.redirect_stdout(io.StringIO()):
            from batches import ImageAug
            return F.build_mix(split, args, fast=None, augment=ImageAug(seed=0), latents=LatentCache(paths=Paths(DATA)))
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def _first_rows(mix, name, want):
    """Pool indices of source `name` whose sample satisfies want(sample)."""
    k = mix.names.index(name)
    out = []
    for i in range(int(mix.offsets[k]), int(mix.offsets[k + 1])):
        r = mix.get(i)
        if want(r):
            out.append(i)
    return out


def test_thinned_bridge():
    """The near-still filter on Bridge inside the v2 loader (v2_frames.ThinnedBridge): each sample is exactly
    BridgeV2Source's of its row (pictures, actions, latents, value data), the partner is the frame 0.8 s later or
    none, near-still rows are never drawn, and FrameSkip moves draws among sampled rows only. A large scale on the
    thresholds, since the smoke episodes hardly rest."""
    whole = dict(zip((m := _v2_loader_mix()).names, m.sets))["bridge"]
    mix = _v2_loader_mix(idle=4)
    thin = mix.sets[mix.names.index("bridge")]
    f = whole.f
    assert type(thin).__name__ == "ThinnedBridge" and 0 < len(thin) < len(whole), (len(thin), len(whole))
    for k in np.random.default_rng(0).integers(0, len(thin), 12):
        i = int(thin.rows[k])
        a, b = thin.get(int(k), 5), whole.get(i, 5)
        assert set(a) == set(b)
        for key in a:
            if key not in ("index", "value"):
                assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])) or a[key] == b[key], key
        assert a["value"] == b["value"]
    for k in range(len(thin)):
        p, q = thin.partner(k), whole.partner(int(thin.rows[k]))
        assert (int(thin.rows[p]) == q) if p >= 0 else (q < 0 or q not in set(thin.rows.tolist()))
    FI = W._frame_importance()
    n = len(f)
    old = FI.read_scores, FI.keep_rows
    FI.read_scores = lambda path: True
    FI.keep_rows = lambda sc, ep, row, ratio, tail=None: ((np.arange(n) % 5 == 0) & ~tail, 0)
    try:
        m, info = thin.importance_map(0.2)
    finally:
        FI.read_scores, FI.keep_rows = old
    assert len(m) == len(thin) and (m >= np.arange(len(thin))).all() and (f.ep[thin.rows[m]] == f.ep[thin.rows]).all()
    tail = FI.tail_rows(f.ep, 8)[thin.rows]
    assert (m[tail] == np.flatnonzero(tail)).all() and not tail[m[~tail & (m != np.arange(len(m)))]].any()
    return dict(bridge_rows=len(whole), sampled=len(thin), kept=info["kept"])


def test_reason_points_follow_crop():
    """The points of Bridge's reasoning texts stay on their object under the random crop, through ReasonView (the v2 loader,
    near-still rows left out or not) and through BridgeV2Source's own labels (--v2-data bridge): a dot painted on the frame
    is where the text says, for 60 draws; a point outside the crop is dropped, and the plain text is the label's."""
    from batches import ImageAug
    sys.path.insert(0, str(HERE.parent / "06-v2-data"))
    from v2_frames import ReasonView
    aug, src = ImageAug(seed=3, brightness=0, contrast=0, saturation=0, hue=0), source()
    f = src.f
    x, y = 180, 60                                    # pixels
    frame = np.zeros((256, 256, 3), np.uint8)
    frame[y - 4: y + 5, x - 4: x + 5] = 255
    say = f"The cup ({round(1000 * (x + 0.5) / 256)}, {round(1000 * (y + 0.5) / 256)}) and the pot (4, 996)."
    rows = [dict(r, motion=say) for r in W.synthetic_reasoning(f)]

    class Dot(W.BridgeV2Source):
        def image(self, row):
            return frame
    painted = type("Frames", (), {"__getattr__": lambda s, n: getattr(f, n), "__len__": lambda s: len(f),
                                  "__getitem__": lambda s, i: dict(f[i], image=frame)})()
    direct = Dot(painted, None, augment=aug, reasoning=rows, fps=1)
    view = ReasonView(Dot(painted, None, augment=aug, fps=1), rows)
    moved, dropped = 0, 0
    for draw in [*range(60), None]:
        i = 5 if draw is None else draw % len(view)
        s, t = view.get(i, draw), direct.get(int(view.rows[i]), draw)
        assert s["reason"] == t["reason"] and np.array_equal(s["image"], t["image"])
        m = re.fullmatch(r"The cup \((\d+), (\d+)\) and the pot(.*)\.", s["reason"]["motion"])
        at = np.argwhere(s["image"][..., 0] > 127).mean(0) + 0.5
        assert abs(int(m[1]) * 0.256 - at[1]) < 1 and abs(int(m[2]) * 0.256 - at[0]) < 1, (draw, m[0], at)
        moved += m[0] != say
        dropped += not m[3]
    assert moved > 50 and 5 < dropped, (moved, dropped)
    assert ReasonView(Dot(painted, None, fps=1), rows).get(5, 7)["reason"]["motion"] == say            # no crop, no change
    return dict(moved=moved, corner_points_dropped=dropped)


def test_video_all_sources():
    """--video-augment 0 (before 25 December; test_video_same_view has the default).
    With --video-all every robot source carries video targets: Bridge's latents from the cache, and
    DROID's, Fractal's and SO-100's as frames (the current frame and the targets, never augmented)
    that v2.encode_video turns into latents with the frozen encoder, in place of zero placeholders;
    the targets sit at their seconds at each source's rate (5 Hz: steps 5 and 10, or 4 and 8 for 0.8
    and 1.6 s; Fractal at 3 Hz: 3 and 6, or 2 and 5); a target past the episode's end weighs 0
    (video_valid) and drop gives that sample no video; a wrong-instruction negative has no video and
    nothing to encode; the loss counts video tokens of every source; the encoder is no part of the
    model (no parameter of it in VLA, no graph to it); and a batch still holding frames is refused."""
    import video_encoder as VE
    mix = _v2_loader_mix(video_augment=0)
    assert set(mix.names) == {"bridge", "droid", "fractal", "so100_v1"}, mix.names
    p = prompter()
    rate = {"droid": 5.0, "fractal": 3.0, "so100_v1": 5.0}
    offsets = {}
    for name in rate:
        src = mix.sets[mix.names.index(name)]
        assert src.video == "frames"
        mid = _first_rows(mix, name, lambda r: r["video_valid"].all())[0]
        end = _first_rows(mix, name, lambda r: not r["video_valid"].all())[0]
        r, re = mix.get(mid, draw=7), mix.get(end)
        assert r["fps"] == rate[name] and r["has_video"] and re["has_video"] and "latents" not in r
        assert r["video_frames"].shape == (3, 256, 256, 3) and r["video_frames"].dtype == np.uint8
        f, i = src.f, src.row(mix.locate(mid)[1])
        assert np.array_equal(r["video_frames"][0], f.image(i))              # the stored frame, not the augmented one
        assert not np.array_equal(r["image"], f.image(i))                   # (draw 7 augments the model's frame)
        assert np.array_equal(r["video_frames"][1:], f.future_images(i))
        assert r["future_frames"].tolist() == [int(f.frame[i]) + int(round(x * rate[name])) for x in (0.8, 1.6)]
        ex, ee = W.v2_example(p, r, S_ALL, None), W.v2_example(p, re, S_ALL, None)
        offsets[name] = ex["video_offsets"].tolist()
        assert ex["latents"].shape == (3, 16, 32, 32) and not ex["latents"].any() and "video_frames" in ex
        assert ee["video_valid"].tolist() != [True, True] and ee["has_video"]
        neg = W.wrong_instruction(r, "put the cup in the sink")
        en = W.v2_example(p, neg, S_ALL, None)
        assert not en["has_video"] and "video_frames" not in en and en["latents"].shape == (3, 16, 32, 32)
        drop = W.v2_example(p, dict(re, has_video=bool(re["video_valid"].all())), S_ALL, None)
        assert not drop["has_video"] and "video_frames" not in drop
    assert offsets == {"droid": [4, 8], "fractal": [2, 5], "so100_v1": [4, 8]}, offsets   # 0.8 and 1.6 s at 5 and 3 Hz
    # 0.8 and 1.6 s: 4 and 8 steps at 5 Hz, 2 and 5 at 3 Hz (frames and positions alike)
    mix8 = _v2_loader_mix(seconds=(0.8, 1.6), video_augment=0)
    for name, want in (("droid", [4, 8]), ("fractal", [2, 5])):
        r = mix8.get(_first_rows(mix8, name, lambda r: r["video_valid"].all())[0])
        assert W.v2_example(p, r, S_ALL, None)["video_offsets"].tolist() == want
        assert (r["future_frames"] - r["frame"]).tolist() == want
    # Bridge (5 Hz) names its targets' times as the others do: 4 and 8 steps here, 5 and 10 with v1's (1, 2) s
    for m_, want in ((mix, [4, 8]), (_v2_loader_mix(seconds=(1, 2), video_augment=0), [5, 10])):
        r = m_.get(_first_rows(m_, "bridge", lambda r: r["has_video"] and r["video_valid"].all())[0])
        assert W.v2_example(p, r, S_ALL, None)["video_offsets"].tolist() == want, want
        k = m_.locate(r["index"])[1]
        b_ = m_.sets[m_.names.index("bridge")]
        assert b_.f.future == tuple(want) and np.allclose(r["future_seconds"], np.array(want) / 5)
        ep_, fr_ = int(r["value"]["episode"].split("/")[1]), r["value"]["frame"]
        assert np.array_equal(r["latents"], b_.latents.frames(ep_, [fr_, *[fr_ + x for x in want]])), k
    # a batch of every source; Bridge from the cache (an episode in it), the rest encoded
    cached = mix.sets[mix.names.index("bridge")].latents
    bri = _first_rows(mix, "bridge", lambda r: r["has_video"] and r["video_valid"].all())[0]
    picks = [bri] + [_first_rows(mix, n, lambda r: r["video_valid"].all())[0] for n in rate] + \
            [_first_rows(mix, "fractal", lambda r: not r["video_valid"].all())[0]]
    raws = [mix.get(i) for i in picks]
    raws.append(W.wrong_instruction(mix.get(picks[1]), "put the cup in the sink"))
    b = W.collate([W.v2_example(p, r, S_ALL, None) for r in raws])
    assert b["video_rows"].tolist() == [1, 2, 3, 4] and b["video_frames"].shape == (4, 3, 256, 256, 3)
    assert b["has_video"].tolist() == [True] * 5 + [False]
    enc = VE.VideoEncoder("tiny", "cpu", chunk=5)
    with torch.no_grad():
        ref = enc(b["video_frames"].reshape(12, 256, 256, 3)).view(4, 3, 16, 32, 32)
    be = W.encode_video(b, enc)
    assert "video_frames" not in be and "video_rows" not in be and be["latents"].dtype == torch.float16
    assert torch.equal(be["latents"][1:5], ref) and be["latents"][1:5].abs().sum() > 0
    assert torch.equal(be["latents"][0], b["latents"][0]) and be["latents"][0].abs().sum() > 0      # Bridge: the cache
    assert torch.equal(be["latents"][0], torch.from_numpy(cached.frames(int(raws[0]["value"]["episode"].split("/")[1]),
                                                                        [raws[0]["value"]["frame"], *[raws[0]["value"]["frame"] + k for k in (4, 8)]])))
    assert not be["latents"][5].any() and not b["latents"][1:].any()          # negatives stay zero; b is not changed
    assert W.encode_video(be, enc) is be                                      # nothing left to encode
    assert enc.frames == 24 and VE.VideoEncoder("tiny", "cpu", chunk=1)(b["video_frames"][0]).equal(ref[0])
    # the loss: video tokens of every source that has them, frames past the end weighing 0
    torch.manual_seed(0)
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0, video=V.video_settings(dict(video=True)), v2=S_ALL).eval()
    with torch.no_grad():
        o = W.Trainer(m, S_ALL).robot_loss(be, torch.Generator().manual_seed(1), step=0,
                                           video_gen=torch.Generator().manual_seed(3))
    N = V.N_PER_FRAME
    assert o["video_n"] == V.video_tokens(be) == (2 * 4 + 1) * N, o["video_n"]
    try:
        with torch.no_grad():
            W.Trainer(m, S_ALL).robot_loss(b, torch.Generator().manual_seed(1), step=0, video_gen=torch.Generator().manual_seed(3))
        raise AssertionError("a batch with frames still to encode was trained")
    except RuntimeError as e:
        assert "encode_video" in str(e)
    # frozen and apart from the model: no parameter, no buffer, no state-dict key of it in VLA, no graph
    own = {id(t) for t in list(m.parameters()) + list(m.buffers())}
    assert not any(id(t) in own for t in list(enc.net.parameters()) + list(enc.net.buffers()))
    assert not any(k.startswith(("net.", "encoder")) for k in m.state_dict())
    assert enc.n_params() > 0 and not any(t.requires_grad for t in enc.net.parameters())
    assert be["latents"].grad_fn is None and not be["latents"].requires_grad
    # video_all 0: the earlier behaviour (zeros, no video outside Bridge)
    old = _v2_loader_mix(video_all=0, video_augment=0)
    r0 = old.get(_first_rows(old, "droid", lambda r: True)[0])
    assert not r0["has_video"] and not r0["latents"].any() and "video_frames" not in r0
    return dict(offsets=offsets, video_n=o["video_n"])


def test_video_same_view():
    """--video-augment 1 (the default with --recipe v2 and the v2 loader): on every source, Bridge included, the clean
    video frame is the picture the model sees, pixel for pixel, and the targets have the same crop and jitter; without a
    draw (validation) all are the stored frames. Every Bridge sample then brings frames, in the cache or not, and Bridge
    is encoded as it was cached: its latents keep the training statistics. A resumed run draws the same frames. The
    settings: refused without the v2 loader, and on a resume that changes them; the policy server gives the encoder the
    policy's own (centre-cropped) view."""
    import train as T
    import video_encoder as VE
    from batches import ImageAug
    p, aug, seen = prompter(), ImageAug(seed=0), {}
    mix, val, old_val = _v2_loader_mix(), _v2_loader_mix(split="val"), _v2_loader_mix(split="val", video_augment=0)
    for name, src in zip(mix.names, mix.sets):
        assert src.video == "frames", name
        for i in _first_rows(mix, name, lambda r: r["video_valid"].all())[:2]:
            r, plain = mix.get(i, draw=11), mix.get(i)
            if name == "bridge":
                f, row = src.f, mix.locate(i)[1]
                stored = np.stack([src.image(row + k) for k in (0, *f.future)])
                assert np.array_equal(plain["image"], src.augment(stored[0], row))        # Bridge jitters without a draw too
            else:
                f, row = src.f, src.row(mix.locate(i)[1])
                stored = np.concatenate([f.image(row)[None], f.future_images(row)])
                assert np.array_equal(plain["video_frames"], stored)
            assert np.array_equal(r["video_frames"][0], r["image"]) and "latents" not in r
            assert np.array_equal(r["video_frames"], aug(stored, 11)) and not np.array_equal(r["video_frames"], stored)
            assert np.array_equal(r["video_frames"], mix.get(i, draw=11)["video_frames"])
        seen[name] = r["video_frames"].shape
    # Bridge's validation: the stored frames, on every row
    b, o = (m.sets[m.names.index("bridge")] for m in (val, old_val))
    raws, was = [[m.get(int(i)) for i in range(0, len(m), max(1, len(m) // 40))] for m in (b, o)]
    ex = [W.v2_example(p, r, S_LAT, None) for r in raws]
    assert all(e["has_clean"] and "video_frames" in e for e in ex)
    assert all(np.array_equal(r["video_frames"][0], r["image"]) for r in raws)
    hidden = 1 - np.mean([W.v2_example(p, r, S_LAT, None)["has_clean"] for r in was])
    be = W.collate(ex[:2])
    assert "video_stats" not in be
    z = W.encode_video(be, VE.VideoEncoder("tiny", "cpu"), (torch.ones(16), torch.ones(16)))["latents"][0, 0]
    assert torch.equal(z, VE.VideoEncoder("tiny", "cpu")(torch.from_numpy(raws[0]["image"][None]))[0])
    # train.py's settings
    v2 = ["--stage", "2b", "--init", "none", "--recipe", "v2"]
    assert [T.parse_args(x).video_augment for x in (v2, v2 + ["--v2-data", "a:b"], v2 + ["--v2-data", "a:b", "--no-video"],
                                                    v2[:4], v2 + ["--v2-data", "a:b", "--video-augment", "0"])] == [0, 1, 0, 0, 0]
    _refused(lambda: T.parse_args(v2 + ["--video-augment", "1"]), "--video-all 1")
    a = T.parse_args(v2 + ["--v2-data", "a:b"])
    T.check_resume_args(a, dict(vars(a)))
    _refused(lambda: T.check_resume_args(a, {n: x for n, x in vars(a).items() if n != "video_augment"}), "video_augment")
    return dict(frames=seen, bridge_val_hidden_before=round(float(hidden), 3), bridge_val_hidden=0.0)


def test_clean_latent_dropout():
    """--clean-latent-dropout: on that share of the samples with an action loss the actions do not see the current
    frame's latent, chosen by the draw number (a resumed run hides the same ones), and nothing else of the sample
    changes. The video loss keeps its frames; a sample without a video target has none encoded. Never in validation, nor
    on samples without an action loss. The hidden latent moves no action."""
    p, s = prompter(), dict(S_LAT, clean_latent_dropout=0.15)
    assert W.settings_from_args(dict(history=5, clean_latent_dropout=0.15))["clean_latent_dropout"] == 0.15
    assert W.settings_from_args(dict(history=5))["clean_latent_dropout"] == 0.0
    r = {k: v for k, v in latent_rows()[0].items() if k not in ("latents", "has_clean")}
    small = np.random.default_rng(0).integers(0, 256, (3, 256, 256, 3), dtype=np.uint8)
    r.update(video_frames=small, has_video=True)
    kinds = [r, dict(r, has_video=False), dict(r, action_mask=np.zeros(V.CHUNK, bool))]      # the last: human video

    class Src:
        def __len__(self):
            return len(kinds)

        def get(self, i, draw=None):
            return dict(kinds[i])
    new, off = W.V2Samples(Src(), p, s, seed=3), W.V2Samples(Src(), p, dict(s, clean_latent_dropout=0.0), seed=3)
    n = 1500
    hid = np.array([not new[(k % 2, k)]["has_clean"] for k in range(n)])
    again = W.V2Samples(Src(), p, s, seed=3)
    late = range(n // 2, n // 2 + 200)                                      # as after a resume
    assert [not again[(k % 2, k)]["has_clean"] for k in late] == hid[late.start:late.stop].tolist()
    assert abs(hid.mean() - 0.15) < 4 * np.sqrt(0.15 * 0.85 / n), hid.mean()
    for k in [*np.flatnonzero(hid)[:6].tolist(), *np.flatnonzero(~hid)[:4].tolist()]:
        a, b = new[(k % 2, k)], off[(k % 2, k)]
        gone = {"video_frames"} if hid[k] and k % 2 else set()
        assert b["has_clean"] and set(b) - set(a) == gone and set(a) <= set(b), (k, set(a) ^ set(b))
        for x in set(a) - {"has_clean"}:
            assert np.array_equal(np.asarray(a[x]), np.asarray(b[x])), x
    k = int(np.flatnonzero(hid)[0])
    assert all(new[(2, int(j))]["has_clean"] for j in np.flatnonzero(hid)[:20])
    ev = W.V2Samples(Src(), p, s, seed=3, train=False)
    assert all(ev[(0, int(j))]["has_clean"] for j in np.flatnonzero(hid)[:20])
    # train.py's setting
    import train as T
    v2 = ["--stage", "2b", "--init", "none", "--recipe", "v2"]
    assert [T.parse_args(x).clean_latent_dropout for x in (v2, v2 + ["--no-video"], v2[:4], v2 + ["--clean-latent-dropout", "0"])] == \
        [0.15, 0.0, 0.0, 0.0]
    _refused(lambda: T.parse_args(v2 + ["--action-latent", "0", "--clean-latent-dropout", "0.1"]), "--action-latent 1")
    a = T.parse_args(v2)
    T.check_resume_args(a, dict(vars(a)))
    _refused(lambda: T.check_resume_args(a, {n: x for n, x in vars(a).items() if n != "clean_latent_dropout"}), "clean_latent_dropout")
    # through the model: the hidden latent moves no action, the video loss still counts every token
    import video_encoder as VE
    m, ks = latent_model(), [int(np.flatnonzero(hid)[0]), int(np.flatnonzero(~hid)[0])]
    b = W.encode_video(W.collate([new[(0, k)] for k in ks]), VE.VideoEncoder("tiny", "cpu"))
    if not (hid[ks[0]] and not hid[ks[1]]):
        raise AssertionError(ks)
    with torch.no_grad():
        ctx, _ = _ctx(m, b)
        x, t = torch.randn(b["actions"].shape, generator=torch.Generator().manual_seed(1)), torch.tensor([0.5, 0.5])
        v = [m.action_velocity(ctx, x, t, dict(b, latents=z)) for z in (b["latents"], b["latents"] + 1)]
        o = W.Trainer(m, s).robot_loss(b, torch.Generator().manual_seed(1), step=0, video_gen=torch.Generator().manual_seed(3))
    assert b["has_clean"].tolist() == [False, True]
    assert torch.equal(v[0][0], v[1][0]) and not torch.equal(v[0][1], v[1][1])
    assert o["video_n"] == V.video_tokens(b) > 0
    return dict(share=float(hid.mean()))


@torch.no_grad()
def test_source_checks():
    """The video checks per source in validation (v2.source_checks). Batches hold one source, no reasoning view, and
    every source equally; a partner is of the same source and robot and, where there is one, of another episode; the
    numbers are those of a direct computation; equal actions, latents or targets in the pair make the swapped arm the
    true one; human video without actions gives target checks only; a sample past its episode's end is left out; and
    validate() puts them beside the other numbers of each source and robot without changing those."""
    import contextlib
    import video_encoder as VE
    p, mix = prompter(), _v2_loader_mix(split="val")
    bs = W.source_batches(mix, 24, 4, seed=1)
    where = [{mix.names[mix.locate(i)[0]] for i in x} for x in bs]
    assert all(len(x) == 1 for x in where) and set.union(*where) == set(mix.names) and bs == W.source_batches(mix, 24, 4, seed=1)
    assert all(2 <= len(x) <= 4 for x in bs) and len({i for x in bs for i in x}) == sum(map(len, bs)) == 24, bs
    assert W.source_batches(source(), 6, 4)[0] and sum(map(len, W.source_batches(source(), 6, 4))) == 6
    tags = dict(index=[0] * 6, source=["a", "a", "a", "a", "b", "b"], embodiment=["x", "x", "y", "x", "x", "x"],
                v_epid=torch.tensor([5, 5, 5, 7, -1, -1]))
    assert W.same_robot(tags, [True] * 6) == [3, 3, -1, 0, 5, 4]
    assert W.same_robot(tags, [True, True, True, False, True, False]) == [1, 0, -1, -1, -1, -1]
    # DROID rows of two episodes, all inside
    train = _v2_loader_mix()
    pick = _first_rows(train, "droid", lambda r: r["video_valid"].all() and r["action_mask"].all())
    first = {}
    for i in pick:
        first.setdefault(train.get(i)["value"]["episode"], []).append(i)
    ids = [x[0] for x in list(first.values())[:2]] + [x[3] for x in list(first.values())[:2]]
    m = latent_model()
    m.expert.action_in.weight.mul_(50)                 # untrained, the actions hardly move the video tokens
    m.latent_encoder = VE.VideoEncoder("tiny", "cpu")
    ex = [W.v2_example(p, train.get(i), S_LAT, None) for i in ids]
    b = W.encode_video(W.collate(ex), m.latent_encoder)          # the made-up episodes all move alike: other actions
    b["actions"] = V.mask_dims(b["actions"] + torch.randn(b["actions"].shape, generator=torch.Generator().manual_seed(6)), b)
    run = lambda bb: W.source_checks(m, bb, torch.Generator().manual_seed(4), steps=2)
    mean = lambda x: float(x[0].sum() / x[1].sum())
    got = run(b)
    names = {"moving_true", "moving_noise", "moving_swapped", "moving_target_swapped", "moving_target_noise",
             "mae_clean_real", "mae_clean_swapped", "mae_clean_hidden", "video"}
    assert torch.equal(torch.stack(got.pop("moving_true_acts")), torch.stack(got["moving_true"]))      # every sample has actions
    assert set(got) == names and all((x[1] > 0).all() and torch.isfinite(x[0]).all() for x in got.values())
    assert len({round(mean(x), 7) for x in got.values()}) == len(names), {k: mean(x) for k, x in got.items()}
    assert (got["moving_true"][1] >= 0.2 * 2 * V.N_PER_FRAME).all() and (got["mae_clean_real"][1] == V.CHUNK).all()
    # by hand: sample 0 alone in each arm
    q = W.same_robot(b, [True] * 4)
    ctx, _ = _ctx(m, b)
    g = torch.Generator().manual_seed(4)
    vd = m.video_draws(b, g, tau_t=torch.full((4,), 0.95))
    noise = torch.randn(b["actions"].shape, generator=g)
    torch.randn(vd["x"].shape, generator=g)
    nz = torch.randn(b["actions"].shape, generator=g)
    tok = (vd["x"] - m.video.normalise(b["latents"])[:, :1])[0].pow(2)
    tok = V.patchify(tok[None]).mean(-1)[0]
    top = tok >= tok.quantile(0.8)
    for name, x, t in (("true", b["actions"], 0.0), ("noise", noise, 1.0), ("swapped", b["actions"][q], 0.0)):
        t = torch.full((4,), t)
        _, e = m.expert(ctx, V.mask_dims(x, b), t, b["state"], b["act_pos"], m.lm.rope, video=m.video_inputs(b, vd, t),
                        act_keys=b["action_valid"])
        pred = m.video.video_out(e["video_h"][:, V.N_PER_FRAME:])[0]
        want = (pred - V.patchify(vd["noise"] - vd["x"])[0]).pow(2).mean(-1)[top].sum()
        assert abs(float(got["moving_" + name][0][0]) - float(want)) < 1e-2 * float(want), name
    dm = b["action_dim_mask"][0]
    for name, bb in (("real", b), ("swapped", dict(b, latents=b["latents"][q])), ("hidden", None)):
        m.skip_clean_latent = bb is None
        x = V.S1.sample_actions(V._Velocity(m, bb or b), ctx, nz, steps=2)
        want = (x - b["actions"])[0][:, dm].abs().mean()
        m.skip_clean_latent = False
        assert abs(float(got["mae_clean_" + name][0][0]) / V.CHUNK - float(want)) < 1e-4, name
    # a pair with the same actions, latents and targets: nothing to tell apart
    one = {k: (x[:1].expand_as(x).clone() if torch.is_tensor(x) and x.shape[:1] == (4,) and k in ("actions", "latents", "action_valid") else x)
           for k, x in b.items()}
    s = run(one)
    for a_, b_ in (("moving_true", "moving_swapped"), ("moving_true", "moving_target_swapped"), ("mae_clean_real", "mae_clean_swapped")):
        assert torch.equal(s[a_][0], s[b_][0]), (a_, b_)
    # a target past the end holds no moving token; without any the sample does not count
    end = run(dict(b, video_valid=torch.tensor([[True, False], [False, False], [True, True], [True, True]])))
    assert end["moving_true"][1].tolist()[:2] == [26.0, 0.0] and (end["moving_true"][1][2:] == 26).all(), end["moving_true"][1]
    human = run(dict(b, action_mask=torch.zeros_like(b["action_mask"])))
    assert not any(k.startswith("mae") for k in human) and human["moving_true"][1].sum() > 0 == human["moving_swapped"][1].sum()
    # validate(): the same numbers of before, the new ones beside them
    loader = [W.collate(ex)]
    args = (m, S_LAT, loader, [], p, "cpu", contextlib.nullcontext())
    was = W.validate(*args, sample_steps=2, copycat=False)
    now = W.validate(*args, sample_steps=2, copycat=False,
                     source_loader=[W.collate([W.v2_example(p, mix.get(i), S_LAT, None) for i in x]) for x in bs])
    assert set(now["per_source"]) == set(mix.names) and now["per_source"]["droid"]["samples"] == 4
    assert all(now["per_source"][n]["check_samples"] == 6 and names <= set(now["per_source"][n]) for n in mix.names)
    assert all(now["per_source"]["droid"][k] == x for k, x in was["per_source"]["droid"].items())
    assert {k: x for k, x in now.items() if isinstance(x, float)} == {k: x for k, x in was.items() if isinstance(x, float)}
    assert "widowx" in now["per_robot"] and now["per_robot"]["widowx"]["mae_clean_real"] == now["per_source"]["bridge"]["mae_clean_real"]
    return {k: round(mean(x), 4) for k, x in got.items()}


def _v2_loader_run(extra, run_id, gpus=1, **more_env):
    env = {**ENV, "PYTHONPATH": os.pathsep.join(filter(None, [str(smoke_data.V2_DATA), ENV.get("PYTHONPATH")])),
           "OPI_V2_ALLOW_NO_FAST": "1", "OPI_V2_LABELS": "off", "OPI_V2_RESEARCH_UNFILTERED": "1", **NO_FILTERS, **more_env}
    cmd = [sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM,
           "--quality-start", "2", "--v2-data", "v2_frames:source", "--run-id", run_id, "--allow-mix-drift"] + \
          (["--gpus", str(gpus)] if gpus > 1 else []) + [str(x) for x in extra]
    p = subprocess.run(cmd, cwd=V.REPO, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    return p.stdout


def test_cooldown_run():
    """train.py --recipe v2 with the v2 loader: the cool-down's mix and its lower rates begin at the same
    step; the steps before it are those of a run without one, and a run stopped inside the phase and
    resumed there gives the same losses. Fractal has reasoning labels here, so the cool-down's reasoning share
    shows in the mix and the views run through training. Without --cooldown-frac the recipe takes the last 12%."""
    import train as T
    a = T.parse_args(["--stage", "2b", "--recipe", "v2"])
    assert (a.cooldown_frac, a.decay_frac, a.cooldown_wrist_dropout, a.wrist_dropout) == (0.12, 0.12, 0.05, 0.15)
    a.steps = 5000
    sched = T.Schedule(a)
    assert T.cooldown_start(a) == 4400 and sched.cooldown(4400) == 1.0 and sched.cooldown(4402) < 1.0
    assert a.decay_to == 0.02 and abs(sched.cooldown(4999) - 0.02) < 1e-9
    # the launch's length (V2.md, section 6b), and the run the loader's limit on reasoning repeats is made for
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import v2_frames as F
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--steps", "750000"])
    assert dict(steps=a.steps, batch=a.batch, cooldown=a.cooldown_frac) == F.REASON_RUN
    sched = T.Schedule(a)
    assert T.cooldown_start(a) == 660_000 and sched.cooldown(659_999) == sched.cooldown(660_000) == 1.0 > sched.cooldown(660_100)
    assert abs(sched.cooldown(705_000) - 0.51) < 1e-4 and abs(sched.cooldown(749_999) - 0.02) < 1e-9
    assert [sched.lr("lm", s) for s in (199, 499, 659_999)] == [0.0, 1e-5, 1e-5] and sched.lr("new", 299) == 1e-4
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--cooldown-frac", "0"])
    assert T.cooldown_start(a) is None and a.decay_frac == 0.0
    assert T.parse_args(["--stage", "2b"]).cooldown_frac == 0.0
    smoke_data.make_v2_root(DATA)
    ids = ("v2cool-none", "v2cool-straight", "v2cool-resumed")
    page = OUT / "run-page"
    for r in ids:
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(page / "runs" / r, ignore_errors=True)
    base = ["--steps", "6", "--val-every", "3", "--wrist", "1", "--frame-importance", "--fi-warmup", "1"]
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import pyarrow as pa
    import pyarrow.parquet as pq
    import test_v2_fixes as TF
    tmp = Path(tempfile.mkdtemp(prefix="opi-coolreason-"))
    lab = tmp / "so100_v1" / "label-off"
    lab.mkdir(parents=True)
    texts = ["Pick up the red block.", "Put the cup on the plate."]                       # smoke_data.make_v2_root's
    pq.write_table(pa.Table.from_pylist([r for k in range(5) for r in TF.reason_rows({k: 30}, 1, 2, texts[k % 2])]).replace_schema_metadata({b"open-pi request": b"sensors-15"}),
                   lab / "reasoning.parquet")
    run_ = lambda extra, rid: _v2_loader_run(extra, rid, OPI_V2_REASON_DIR=str(tmp), OPI_V2_REASON_SHARE="0.4",
                                              OPI_V2_MIX="so100_v1=0.8,bridge=0.1,droid=0.05,fractal=0.05")
    none = run_(base + ["--cooldown-frac", "0"], ids[0])
    cool = base + ["--cooldown-frac", "0.5"]
    out = run_(cool + ["--workers", "1"], ids[1])          # with data workers, which the switch replaces
    first = run_(cool + ["--stop-at", "4"], ids[2])
    again = run_(cool, ids[2])
    shutil.rmtree(tmp, ignore_errors=True)
    share = [float(x) for x in re.findall(r"([\d.]+)% of draws on reasoning samples", out)]
    assert max(share) > min(x for x in share if x > 0) > 10 and "so100_v1+reason" in out, share
    assert "== cool-down" not in none
    for o in (out, first, again):
        assert o.count("== cool-down from step 3 of 6") == 1 and "wrist dropout 0.05" in o, o[-3000:]
    assert "resumed from step 4" in again
    m = [metrics(page, r) for r in ids]
    for s_ in range(1, 7):
        assert m[1][s_] == m[2][s_], (s_, m[1][s_], m[2][s_])
        assert s_ > 3 or m[0][s_]["loss"] == m[1][s_]["loss"], (s_, m[0][s_], m[1][s_])
    assert m[0][6]["loss"] != m[1][6]["loss"] and any("reason" in m[1][s_]["loss"] for s_ in range(1, 7))
    return dict(step6=m[1][6]["loss"])


def test_filters_refused():
    """train.py stops at start, naming each one, when the v2 loader's quality filters are off or have no
    files (load_options.check_quality), whatever else the run asks for. Without the SO-100 calibration file the default SO-100 targets
    stop it before that: their scale is in degrees, and only the file says which sets are."""
    smoke_data.make_v2_root(DATA)
    env = {k: v for k, v in ENV.items() if not k.startswith("OPI_V2_")}
    env.update(PYTHONPATH=str(smoke_data.V2_DATA), OPI_V2_ALLOW_NO_FAST="1", OPI_V2_TRIM="0")
    run = lambda **more: subprocess.run([sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM,
                                         "--v2-data", "v2_frames:source", "--run-id", "v2-unfiltered", "--steps", "2"], cwd=V.REPO, env={**env, **more},
                                        capture_output=True, text=True)
    p = run()
    assert p.returncode != 0 and "needs so100_calib.py's verdicts" in p.stderr, p.stderr[-2000:]
    p = run(OPI_V2_SO100_RELATIVE="0")
    assert p.returncode != 0 and "the quality filters are not all on" in p.stderr, p.stderr[-2000:]
    assert "OPI_V2_TRIM is off" in p.stderr and "droid: no filter list" in p.stderr and "so100_v1: no calibration check" in p.stderr, p.stderr[-2000:]


def test_mix_drift_refused():
    """train.py stops at start, with the table of shares for the main mix and the cool-down, when missing stores
    push a source or a group far above its share (v2_frames.check_drift); --allow-mix-drift starts it with a warning."""
    smoke_data.make_v2_root(DATA)
    env = {k: v for k, v in ENV.items() if not k.startswith("OPI_V2_")}
    env.update(PYTHONPATH=str(smoke_data.V2_DATA), OPI_V2_ALLOW_NO_FAST="1", OPI_V2_LABELS="off",
               OPI_V2_RESEARCH_UNFILTERED="1", **NO_FILTERS)
    cmd = [sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM,
           "--v2-data", "v2_frames:source", "--run-id", "v2-drift", "--steps", "2"]
    for d in (OUT / "v2-drift", OUT / "run-page" / "runs" / "v2-drift"):      # a finished run of an earlier test would just exit
        shutil.rmtree(d, ignore_errors=True)
    p = subprocess.run(cmd, cwd=V.REPO, env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "the mix has drifted" in p.stderr and "--allow-mix-drift" in p.stderr, p.stderr[-2000:]
    assert "main mix: group WidowX gets" in p.stderr and "cool-down: group WidowX gets" in p.stderr, p.stderr[-3000:]
    assert "yam_abc" in p.stderr and "missing" in p.stderr and "== step" not in p.stdout
    assert "main mix: hydra is missing" in p.stderr and "cool-down: hydra is missing" in p.stderr
    out = _v2_loader_run(["--steps", "2"], "v2-drift")
    assert "WARNING --allow-mix-drift" in out


def _smoke_fail(extra, run_id, **env):
    """_v2_loader_run for a run that must stop with an error: its output, both streams."""
    try:
        _v2_loader_run(extra, run_id, **env)
    except AssertionError as e:
        return str(e)
    raise AssertionError(f"{run_id} did not stop")


def _fresh(*ids):
    for r in ids:
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(OUT / "run-page" / "runs" / r, ignore_errors=True)


def test_bad_gradient():
    """A step whose gradient is not finite is left out: the weights and EMAs stay those of the step before, the run goes
    on with finite numbers, and a stop and resume across it give the same losses. --max-bad-steps in a row stop the
    run without a save. A checkpoint with a number that is not finite is refused."""
    import train as T
    ids = ("v2bad-straight", "v2bad-resumed", "v2bad-stop")
    _fresh(*ids)
    bad = {"OPI_TEST_BAD_STEPS": "3"}
    base = ["--steps", "5", "--val-every", "0", "--cooldown-frac", "0"]
    out = _v2_loader_run(base, ids[0], **bad)
    assert "WARNING step 3: the gradient is not finite" in out and "1 in a row, 1 since the start" in out, out[-3000:]
    m = metrics(OUT / "run-page", ids[0])
    assert not m.get(3, {}).get("loss") and all(np.isfinite(v) for s_ in (1, 2, 4, 5) for v in m[s_]["loss"].values()), m
    _v2_loader_run(base + ["--stop-at", "3"], ids[1], **bad)
    ck3 = torch.load(OUT / ids[1] / "ckpt" / "latest.pt", weights_only=False)
    assert ck3["step"] == 3 and T.all_finite(ck3["model"]) and T.all_finite(ck3["opt"])
    assert max(float(s_["step"]) for s_ in ck3["opt"]["state"].values()) == 2          # two steps taken, not three
    assert "resumed from step 3" in _v2_loader_run(base, ids[1], **bad)
    m2 = metrics(OUT / "run-page", ids[1])
    assert all(m[s_] == m2[s_] for s_ in (1, 2, 4, 5)), (m, m2)
    f = torch.load(OUT / ids[0] / "final.pt", weights_only=False)
    assert T.all_finite([f["model"], f["ema"]])
    # three in a row: stopped, and the checkpoint of step 2 is untouched
    _v2_loader_run(base + ["--stop-at", "2"], ids[2])
    before = (OUT / ids[2] / "ckpt" / "latest.pt").read_bytes()
    err = _smoke_fail(base + ["--max-bad-steps", "3"], ids[2], OPI_TEST_BAD_STEPS="3,4,5")
    assert "3 steps in a row without a finite gradient" in err and not (OUT / ids[2] / "final.pt").exists(), err[-2000:]
    assert (OUT / ids[2] / "ckpt" / "latest.pt").read_bytes() == before
    x = {"a": [torch.ones(3), {"b": torch.arange(4)}], "c": None}
    assert T.all_finite(x) and not T.all_finite(dict(x, d=torch.tensor([1.0, float("inf")])))
    # the advantage ranks take no NaN from such a step
    assert T.parse_args(["--stage", "2b"]).val_every == 5000
    return dict(step5=m[5]["loss"])


def test_bad_picture():
    """Pictures that cannot be decoded: the sample is replaced by another of its source, the same one on every read of that
    draw, with its line in the log; a bug (any other error) still stops; and a source whose pictures are all gone
    stops the run."""
    mix = _v2_loader_mix()
    k = mix.names.index("droid")
    i = int(mix.offsets[k])
    row = mix.locate(i)[1]
    good = mix.get

    def broken(j, draw=None):
        if mix.locate(int(j)) == (k, row):
            raise OSError("image file is truncated")
        return good(j, draw)
    mix.get = broken
    j, raw = W.read_sample(mix, i, 11, seed=0)
    assert j != i and raw["source"] == "droid" and W.read_sample(mix, i, 11, seed=0)[0] == j
    ds = W.V2Samples(mix, prompter(), S_ALL, seed=0)
    n, ok = ds[(i, 11)], ds[(int(mix.offsets[k + 1]) - 1, 12)]
    assert n["substituted"] and n["index"] == j and "substituted" not in ok
    assert W.collate([n, ok])["substituted"] == 1 and "substituted" not in W.collate([ok, ok])
    pruned = W.Pruned(mix, np.arange(len(mix)))
    assert mix.locate(W.read_sample(pruned, pruned.N + i, 11)[0])[0] == k

    def gone(j, draw=None):
        raise FileNotFoundError("shard-0000.tar")

    def bug(j, draw=None):
        raise KeyError("a bug")
    for f_, kind in ((gone, RuntimeError), (bug, KeyError)):
        mix.get = f_
        try:
            W.read_sample(mix, i, 11)
            raise AssertionError("read")
        except kind:
            pass
    # image-text records the same way
    import batches as B

    class Recs:
        def __len__(self):
            return 9

        def __getitem__(self, r):
            if r == 4:
                raise OSError("cannot identify image file")
            return dict(image=np.zeros((256, 256, 3), np.uint8), turns=[("What is it?", "A cup.")], source="vqav2")
    td = B.TextSamples(Recs(), prompter())
    assert td[(4, 7)]["substituted"] and td[(4, 7)]["index"] == td[(4, 7)]["index"] != 4 and "substituted" not in td[(3, 8)]
    # a run over a damaged store: some of DROID's pictures broken, then its shard files gone
    ids = ("v2pic-some", "v2pic-gone")
    _fresh(*ids)
    tmp = Path(tempfile.mkdtemp(prefix="opi-badpic-"))
    try:
        shutil.copytree(DATA, tmp / "data", symlinks=True)
        shards = sorted((tmp / "data" / "datasets" / "v2" / "droid").rglob("shard-*.tar"))
        assert shards
        f = mix.sets[k].f
        hurt = [r for r in range(9, len(f.ep), 25)]      # each is read by about 8 samples
        for r in hurt:
            t = tmp / "data" / "datasets" / "v2" / "droid" / Path(f.store.folder).name / f"shard-{int(f.shard[r]):04d}.tar"
            with open(t, "r+b") as h:
                h.seek(int(f.offset[r]))
                h.write(b"\0" * 64)
        args = ["--steps", "4", "--val-every", "2", "--data-root", tmp / "data", "--max-bad-samples", "1"]
        out = _v2_loader_run(args, ids[0], OPI_V2_MIX="droid=0.7,bridge=0.1,fractal=0.1,so100_v1=0.1")
        assert "could not be read and were replaced" in out and (OUT / ids[0] / "final.pt").exists(), out[-3000:]
        for t in shards:
            t.unlink()
        err = _smoke_fail(args, ids[1], OPI_V2_MIX="droid=0.7,bridge=0.1,fractal=0.1,so100_v1=0.1")
        assert "is the store whole?" in err and not (OUT / ids[1] / "final.pt").exists(), err[-2000:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(damaged_rows=len(hurt))


def test_recipe_decay_and_ema():
    """Run v2's 2b cools down to 0.02 times its rates and evaluates an EMA of 0.9998; v1's 2b and every 2a keep theirs. A
    checkpoint of before 28 Dec (0.1 and 0.999) does not go on with the new ones by accident, and goes on with its own."""
    import train as T
    parse = lambda *x: T.parse_args(["--stage", *(str(y) for y in x)])
    have = lambda a: (a.decay_to, a.eval_ema)
    new, own = parse("2b", "--recipe", "v2"), ("--decay-to", 0.1, "--eval-ema", 0.999)
    assert have(new) == (0.02, 0.9998), have(new)
    assert have(parse("2b")) == (0.1, 0.999) and have(parse("2a")) == have(parse("2a", "--recipe", "v2")) == (0.1, 0.0)
    old = parse("2b", "--recipe", "v2", *own)
    assert have(old) == (0.1, 0.999)
    T.check_resume_args(old, vars(old))
    T.check_resume_args(new, vars(new))
    for args, named in (((), ("decay_to=0.1", "eval_ema=0.999")), (own[:2], ("eval_ema=0.999",)), (own[2:], ("decay_to=0.1",))):
        try:
            T.check_resume_args(parse("2b", "--recipe", "v2", *args), vars(old))
            raise AssertionError(f"{args}: a resume with the new values was let through")
        except SystemExit as e:
            assert all(n in str(e) for n in named), e


def test_resume_changes_refused():
    """A resume with another seed, learning rate, value setting or robot mix stops, naming the change;
    --allow-resume-changes goes on with a warning. The same command resumes, also on a copy of the stores with new file
    times; a checkpoint without a recorded mix only warns."""
    import contextlib
    import io
    import train as T
    base = ["--stage", "2b", "--recipe", "v2"]
    parse = lambda *x: T.parse_args(base + [str(y) for y in x])
    was = vars(parse())
    T.check_resume_args(parse(), was)
    for flag, v in (("--seed", 1), ("--lr-new", 3e-4), ("--lr-lm", 2e-5), ("--lr-vision", 1e-6), ("--value-fail-share", 0.3),
                    ("--value-ema", 0.99), ("--value-clip", 2), ("--quality-start", 10), ("--fail-policy", "bc"),
                    ("--return-norm", "fixed"), ("--decay-frac", 0.3), ("--decay-to", 0.1), ("--weight-decay", 0.05), ("--value-memory", 1), ("--history-tokens", 8),
                    ("--history-dropout", 0.5), ("--reason-weight", 0.5), ("--pad-mask", 0), ("--video-weight", 0.5), ("--eval-ema", 0.99),
                    ("--clip-mode", "joint" if was["clip_mode"] != "joint" else "split"), ("--text-max-len", was["text_max_len"] + 64),
                    ("--vit-action-loss-weight", 0.5), ("--demo-wrong-text-rate", 0.03)):
        try:
            T.check_resume_args(parse(flag, v), was)
            raise AssertionError(f"{flag} was let through")
        except SystemExit as e:
            assert flag[2:].replace("-", "_") + "=" in str(e) and "--allow-resume-changes" in str(e), e
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.check_resume_args(parse(flag, v, "--allow-resume-changes"), was)
        assert "WARNING --allow-resume-changes" in out.getvalue(), flag
    # never on the way: other optimiser groups, another state clip, other draws
    old = {k: v for k, v in was.items() if k not in ("weight_decay", "state_clip", "action_clip", "turn_boost")}       # before 25 Dec
    for args_, w_, what in ((("--weight-decay", 0), was, "weight_decay=0.01"), (("--state-clip", 1), was, "state_clip=5.0"), (("--action-clip", 1), was, "action_clip=2.0"),
                            ((), dict(was, action_scale="range"), "action_scale=range, not symmetric"),
                            ((), {k: v for k, v in was.items() if k != "action_scale"}, "OPI_V2_ACTION_SCALE=range"),
                            (("--turn-boost", 2, "--v2-data", "v2_frames:source"), was, "turn_boost=1"),
                            ((), dict(old, state_clip=5.0, action_clip=2.0), "weight_decay=0"), ((), old, "state_clip=1.0")):
        try:
            T.check_resume_args(parse(*args_, "--allow-resume-changes"), w_)
            raise AssertionError(f"{args_} was let through")
        except SystemExit as e:
            assert what in str(e), (what, e)
    T.check_resume_args(parse("--weight-decay", 0, "--state-clip", 1, "--action-clip", 1), old)
    before = {k: v for k, v in was.items() if k != "demo_wrong_text_rate"}         # a checkpoint without the setting: it was off
    T.check_resume_args(parse(), before)
    try:
        T.check_resume_args(parse("--demo-wrong-text-rate", 0.03), before)
        raise AssertionError("another share of swapped demonstrations was let through")
    except SystemExit as e:
        assert "demo_wrong_text_rate=-1, not 0.03" in str(e), e
    assert was["value_memory"] == 0
    before = {k: v for k, v in was.items() if k != "value_memory"}                 # a checkpoint of before 26 Dec: V read the memory
    T.check_resume_args(parse("--value-memory", 1), before)
    try:
        T.check_resume_args(parse(), before)
        raise AssertionError("another value prefix was let through")
    except SystemExit as e:
        assert "value_memory=1, not 0" in str(e), e
    T.check_resume_args(parse(), dict(was, crop_scale=list(was["crop_scale"])))
    try:
        T.check_resume_args(parse("--crop-scale", 0.5, 1.0), was)
        raise AssertionError("another crop was let through")
    except SystemExit as e:
        assert "crop_scale=" in str(e), e
    try:
        T.check_resume_args(parse(), dict(was, no_video_context=True))
        raise AssertionError("a run without the clean current-frame tokens went on with them")
    except SystemExit as e:
        assert "no_video_context=True, not False" in str(e), e
    # every loss weight is compared but the image-text one's
    weights = [k for k in was if k.endswith("_weight") and k not in ("text_weight", "high_text_weight")]
    # jepa_weight and jepa_human_weight: jepa_future.check_resume compares them (a change needs --allow-resume-changes); grasp_event_weight: frontier.check_resume
    assert len(weights) >= 6 and not set(weights) - {*T.RESUME_ALWAYS, *T.RESUME_VALUE, *T.RESUME_V2, "jepa_weight", "jepa_human_weight", "grasp_event_weight"}, set(weights) - {*T.RESUME_ALWAYS, *T.RESUME_VALUE, *T.RESUME_V2}
    T.check_resume_args(parse("--log-every", 5, "--high-text-weight"), was)        # made to be changed on the way
    T.check_resume_args(parse(), {k: v for k, v in was.items() if k not in ("seed", "value_clip")})      # an older one
    mix, a = _v2_loader_mix(), parse()
    T.settle_mix(a, mix)
    T.settle_mix(parse(), _v2_loader_mix(), vars(a))
    fewer = _v2_loader_mix(idle=20)
    try:
        T.settle_mix(parse(), fewer, vars(a))
        raise AssertionError("another mix was let through")
    except SystemExit as e:
        assert "another robot mix" in str(e) and "rows, now" in str(e), e
    for b_, w_ in ((parse("--allow-resume-changes"), vars(a)), (parse(), was)):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.settle_mix(b_, fewer, w_)
        assert "WARNING" in out.getvalue()
    # through train.py: the same command goes on, another table of weights does not
    _fresh("v2chg")
    cmd = ["--steps", "4", "--val-every", "0"]
    _v2_loader_run(cmd + ["--stop-at", "2"], "v2chg")
    other = dict(OPI_V2_MIX="droid=0.7,bridge=0.1,fractal=0.1,so100_v1=0.1")
    assert "another robot mix" in _smoke_fail(cmd, "v2chg", **other)
    assert "seed=0, not 5" in _smoke_fail(cmd + ["--seed", "5"], "v2chg")
    assert "resumed from step 2" in _v2_loader_run(cmd, "v2chg")
    rec = torch.load(OUT / "v2chg" / "final.pt", map_location="cpu", weights_only=False)["args"]["so100_record"]
    assert rec["sources"] == ["so100_v1"] and set(rec) == {"sources", "calib", "turned", "gripper_low_open"}, rec


def test_label_files_refused():
    """The hash of each source's reasoning label file is in the checkpoint: a resume on a changed, added or missing file
    stops, naming the source, also when the same rows have labels (so the mix is the same); unchanged files go on."""
    import contextlib
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    from types import SimpleNamespace
    import train as T
    src = lambda **h: SimpleNamespace(label_files=h)
    a = argparse.Namespace(allow_resume_changes=False)
    T.settle_labels(a, src(bridge="aa", droid="bb"))
    assert a.label_files == dict(bridge="aa", droid="bb")
    was = vars(a)
    new = lambda allow=False: argparse.Namespace(allow_resume_changes=allow)
    T.settle_labels(new(), src(droid="bb", bridge="aa"), was)
    for h, what in ((dict(bridge="aa", droid="cc"), "droid bb, now cc"), (dict(bridge="aa"), "droid bb, now none"),
                    (dict(bridge="aa", droid="bb", fmb="dd"), "fmb none, now dd")):
        try:
            T.settle_labels(new(), src(**h), was)
            raise AssertionError(f"{h} was let through")
        except SystemExit as e:
            assert what in str(e) and "bridge" not in str(e), e
    for b_, w_ in ((new(True), was), (new(), {})):                    # let through; a checkpoint from before
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.settle_labels(b_, src(bridge="zz"), w_)
        assert "WARNING" in out.getvalue() and b_.label_files == dict(bridge="zz")
    # through train.py and v2_frames.build_mix
    smoke_data.make_v2_root(DATA)
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    tmp = Path(tempfile.mkdtemp(prefix="opi-labelfiles-"))
    try:
        lab = tmp / "so100_v1" / "label-off" / "reasoning.parquet"
        lab.parent.mkdir(parents=True)
        texts = ["Pick up the red block.", "Put the cup on the plate."]                   # smoke_data.make_v2_root's
        rows = [r for k in range(5) for r in TF.reason_rows({k: 30}, 1, 2, texts[k % 2])]
        pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata({b"open-pi request": b"sensors-15"}), lab)
        env = dict(OPI_V2_REASON_DIR=str(tmp), OPI_V2_REASON_SHARE="0.4",
                   OPI_V2_MIX="so100_v1=0.8,bridge=0.1,droid=0.05,fractal=0.05")
        _fresh("v2lab")
        cmd = ["--steps", "4", "--val-every", "0"]
        _v2_loader_run(cmd + ["--stop-at", "2"], "v2lab", **env)
        kept = torch.load(OUT / "v2lab" / "ckpt" / "latest.pt", weights_only=False)["args"]["label_files"]
        assert list(kept) == ["so100_v1"] and len(kept["so100_v1"]) == 16, kept
        same = lab.read_bytes()
        pq.write_table(pa.Table.from_pylist([dict(r, motion=r["motion"] + " now") for r in rows]), lab)
        said = _smoke_fail(cmd, "v2lab", **env)
        assert "other reasoning label files (so100_v1 " + kept["so100_v1"] in said and "another robot mix" not in said, said
        lab.write_bytes(same)
        assert "resumed from step 2" in _v2_loader_run(cmd, "v2lab", **env)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_video_all_run():
    """train.py --smoke --recipe v2 with the v2 loader (Bridge plus small DROID, Fractal and SO-100
    stores): every source's video targets, the encoder logged per step with its frames, the start-up
    latent check per source, a video loss; a stop at step 3 and a resume give the same losses and
    validation numbers (the encoding is deterministic and carries no state)."""
    smoke_data.make_v2_root(DATA)
    ids = ("v2all-straight", "v2all-resumed")
    page = OUT / "run-page"
    for r in ids:
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(page / "runs" / r, ignore_errors=True)
    base = ["--steps", "6", "--val-every", "3"]
    out = _v2_loader_run(base, ids[0])
    _v2_loader_run(base + ["--stop-at", "3"], ids[1])
    out2 = _v2_loader_run(base, ids[1])
    assert "resumed from step 3" in out2
    assert "video targets: bridge, " in out and "like the model's picture, as frames, encoded in each step by a fixed tiny" in out
    for name in ("bridge", "droid", "fractal", "so100_v1"):
        assert f"latents {name} (" in out, name
    a, b = metrics(page, ids[0]), metrics(page, ids[1])
    for s_ in range(1, 7):
        assert a[s_] == b[s_], (s_, a[s_], b[s_])
    rows = [json.loads(x) for x in open(page / "runs" / ids[0] / "metrics.jsonl")]
    enc = [r for r in rows if "video_encode_s" in r]
    assert len(enc) == 6 and sum(r["video_encoded_frames"] for r in enc) > 0 and all(r["video_fallbacks"] == 0 for r in enc)
    assert any("video" in r.get("loss", {}) for r in rows)
    checks = [r["val_detail"]["per_source"] for r in rows if "val_detail" in r]
    assert checks and all(np.isfinite(c[n][k]) for c in checks for n in ("bridge", "droid", "fractal", "so100_v1")
                          for k in ("moving_true", "moving_noise", "moving_swapped", "mae_clean_real", "mae_clean_swapped",
                                    "mae_clean_hidden")), checks[-1]
    shutil.rmtree(OUT / "v2all-cache", ignore_errors=True)
    old = _v2_loader_run(["--steps", "2", "--val-every", "2", "--video-augment", "0"], "v2all-cache")
    assert "video targets: Bridge from the latent cache; " in old and "latents bridge (" not in old
    return dict(step6=a[6]["loss"], frames_per_step=[r["video_encoded_frames"] for r in enc],
                video_share=[r.get("video_share") for r in enc])


# ---------- the upgrades of 24 Dec (V2.md, section 5d) ----------
def test_value_clip():
    """--value-clip: a spike in the value expert's gradient shrinks the action expert's step under
    clip_grads' split mode (they share a clip) and not under clip_with_value, which clips the value
    expert on its own; the three norms are those of each part's gradient before clipping, and with
    value_clip the backbone and action expert are clipped exactly as clip_grads clips them without
    the value expert."""
    import train as T
    m = build()
    vids, expert = T.value_ids(m), T.expert_ids(m)
    assert vids and vids <= expert
    params = [q for q in m.parameters() if q.requires_grad]
    g = torch.Generator().manual_seed(0)
    base = {id(q): torch.randn(q.shape, generator=g) * 1e-3 for q in params}

    def setg(spike):
        for q in params:
            q.grad = base[id(q)] * (spike if id(q) in vids else 1.0)

    def norm(ids):
        return float(torch.sqrt(sum((base[id(q)].double() ** 2).sum() for q in params if id(q) in ids)))
    exp_only = {i for i in expert if i not in vids}
    back = {id(q) for q in params} - expert
    ref = {}
    setg(1.0)
    T.clip_grads([q for q in params if id(q) not in vids], exp_only, 1.0, "split")
    ref = {id(q): q.grad.clone() for q in params if id(q) not in vids}
    setg(1e4)
    T.clip_grads(params, expert, 1.0, "split")
    shrunk = max(float((q.grad - base[id(q)]).abs().max()) for q in params if id(q) in exp_only)
    assert shrunk > 1e-5, "the spike should shrink the action expert under split"
    setg(1e4)
    total, gb, ge, gv = T.clip_with_value(params, expert, vids, 1.0, "split", 1.0)
    for q in params:
        if id(q) in ref:
            assert torch.equal(q.grad, ref[id(q)])
    vn = float(torch.sqrt(sum((q.grad.double() ** 2).sum() for q in params if id(q) in vids)))
    assert abs(vn - 1.0) < 1e-3, vn
    assert abs(float(gv) - 1e4 * norm(vids)) / (1e4 * norm(vids)) < 1e-4
    # (torch's float32 norm over the 10M-number word table is off by about 0.1% from float64's)
    assert abs(float(gb) / norm(back) - 1) < 3e-3 and abs(float(ge) / norm(exp_only) - 1) < 1e-4, (gb, norm(back), ge, norm(exp_only))
    assert abs(float(total) - float(np.sqrt(float(gb) ** 2 + float(ge) ** 2 + float(gv) ** 2))) < 1e-2
    setg(1e4)                                    # joint mode: the rest under one clip, the value expert apart
    total_j, gb_j, ge_j, gv_j = T.clip_with_value(params, expert, vids, 1.0, "joint", 1.0)
    assert gb_j is None and ge_j is None and abs(float(gv_j) - float(gv)) < 1e-3
    return dict(value_norm=round(float(gv), 2), backbone=round(float(gb), 5), expert=round(float(ge), 5))


def test_expert_width():
    """--expert-width / --expert-mlp: --recipe v2 sets 1,280 and 3,840 (and the other upgrades'
    values); outside it nothing is set and the expert is 1,024 wide as before; small random models
    keep their 32-wide expert; at full size (meta build) Qwen3-4B's expert is about 819M against 570M."""
    import train as T
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--init", "none"])
    assert (a.expert_width, a.expert_mlp, a.value_clip, a.instruction_dropout, a.action_negatives) == \
        (1280, 3840, 1.0, 0.1, 0.25), vars(a)
    assert not a.frame_importance and V.expert_settings(a) == dict(width=1280, mlp=3840)
    o = T.parse_args(["--stage", "2b", "--init", "none"])
    assert o.expert_width is None and o.expert_mlp is None and V.expert_settings(o) is None
    assert (o.value_clip, o.instruction_dropout, o.action_negatives) == (0.0, 0.0, 0.0)
    w = T.parse_args(["--stage", "2b", "--recipe", "v2", "--init", "none", "--expert-width", "1024", "--expert-mlp", "3072",
                      "--value-clip", "0", "--instruction-dropout", "0", "--action-negatives", "0", "--latent-stats", "bridge"])
    assert (w.expert_width, w.expert_mlp, w.value_clip, w.instruction_dropout, w.action_negatives) == (1024, 3072, 0, 0, 0)
    t1 = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S_ALL)
    t2 = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S_ALL, expert=dict(width=1280, mlp=3840))
    assert all(torch.equal(x, y) for x, y in zip(t1.state_dict().values(), t2.state_dict().values()))
    full = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32))
    try:
        old = V.count_parts(V.build("qwen3-4b", "2b", meta=True, v2=full))
        new = V.count_parts(V.build("qwen3-4b", "2b", meta=True, v2=full, expert=dict(width=1280, mlp=3840)))
    except OSError as e:
        return dict(skipped=str(e)[:120])
    assert 560e6 < old["expert"] < 580e6 and 800e6 < new["expert"] < 840e6, (old["expert"], new["expert"])
    assert {k: v for k, v in old.items() if k not in ("expert", "total")} == \
        {k: v for k, v in new.items() if k not in ("expert", "total")}
    return dict(expert_1024=old["expert"], expert_1280=new["expert"], total_1280=new["total"])


def test_instruction_dropout():
    """--instruction-dropout: about the given share of demonstrations train with "Task: \n" and keep
    their policy targets, but carry no reasoning text, no value data (so no TD pair and q = 0) and
    no ViT-head instruction; every other sample is the sequence it was without dropout; failures,
    wrong-instruction negatives and value-only samples are never dropped."""
    p = prompter()
    eps = np.unique(source().f.ep)
    src = source(outcomes={int(e): bool(k % 2) for k, e in enumerate(eps[::4])}, fps=5)
    S = dict(S5, wrong_instruction=0.0)
    keys = [(int(i), 1000 + k) for k, i in enumerate(range(0, len(src), max(1, len(src) // 200)))]
    plain = W.V2Samples(src, p, S, seed=0)
    drop = W.V2Samples(src, p, dict(S, instruction_dropout=0.5), seed=0)
    n_dropped = n_demo = 0
    for k in keys:
        x, d = plain[k], drop[k]
        raw = src.get(k[0], k[1])
        demo = W.is_demonstration(raw)
        n_demo += demo
        if d.get("instruction_dropped"):
            n_dropped += 1
            assert demo
            text = p.tok.decode(d["ids"])
            assert "Task: \n" in text and not d["v_has"] and all(t < 0 for t in d["reason_tgt"]), text[:200]
            assert np.asarray(d["action_mask"]).any() and d["n_codes"] == x["n_codes"]
            assert np.array_equal(np.asarray(d["actions"]), np.asarray(x["actions"]))
        else:
            assert d["ids"] == x["ids"] and d["v_has"] == x["v_has"] and d["reason_tgt"] == x["reason_tgt"]
    share = n_dropped / max(n_demo, 1)
    assert 0.35 < share < 0.65 and n_demo < len(keys), (share, n_demo, len(keys))
    b = W.collate([drop[k] for k in keys[:8]])
    assert bool((b["instr_dropped"] <= ~b["v_has"]).all())
    # negatives are never dropped
    neg = W.V2Samples(src, p, dict(S, wrong_instruction=0.9, instruction_dropout=0.9), seed=0)
    for k in keys[:40]:
        x = neg[k]
        assert not (x.get("instruction_dropped") and x["v_neg"])
    raw = dict(src.get(8, 101), text_emb=np.ones(4, np.float32), has_text=True)
    out = W.drop_instruction(raw)
    assert out["instruction"] == "" and out["value"] is None and not out["has_text"] and not out["text_emb"].any()
    assert raw["instruction"] and raw["has_text"]
    assert not W.is_demonstration(dict(value=dict(success=False))) and not W.is_demonstration(dict(value=dict(bc=False)))
    assert not W.is_demonstration(dict(value=dict(success=True, wrong_instruction=True)))
    return dict(dropped_share=round(share, 3), demonstrations=n_demo, samples=len(keys))


def test_action_negatives_two_arms():
    """perturb_actions on a two-arm robot (14 numbers, grippers in slots 6 and 13): both grippers stay in
    0 ... 1 and each is edited sometimes, nothing past slot 13 moves. The edits themselves on a one-arm batch
    (no range for the arm, no smallest change) give the numbers of the code before the two-arm change, bit for
    bit (git commit 05f1a54; skipped without history)."""
    import ast
    import subprocess
    g = lambda s=3: torch.Generator().manual_seed(s)
    B = 256
    A = torch.randn(B, 8, 32, generator=g(1)) * 0.5
    for k in (6, 13):
        A[:, :, k] = (A[:, :1, k] > 0).float()             # a gripper held open or closed over the chunk
    two = torch.zeros(B, 32, dtype=torch.bool)
    two[:, :14] = True
    sm = torch.ones(B, 8, dtype=torch.bool)
    seen = {}
    for std in (1e-9, W.NEG_STD):
        out = W.perturb_actions(A, two, sm, g(), std=std, min_change=0.0)
        d = out - A
        assert float(d[:, :, 14:].abs().max()) == 0.0
        for k in (6, 13):
            assert 0.0 <= float(out[:, :, k].min()) and float(out[:, :, k].max()) <= 1.0, k
            seen[k] = float((d[:, :, k].abs().amax(1) > 0.05).float().mean())
            assert seen[k] > 0.2, seen
    root = Path(__file__).resolve().parents[2]
    old = subprocess.run(["git", "-C", str(root), "show", "05f1a54:stages/02-base-vla/v2.py"], capture_output=True, text=True)
    if old.returncode:
        return dict(grippers_edited=seen, one_arm="skipped: no git history")
    want = {"perturb_actions", "_u", "_either"}
    ns = dict(torch=torch, NEG_STD=W.NEG_STD, NEG_MIN=W.NEG_MIN)
    body = [n for n in ast.parse(old.stdout).body if (isinstance(n, ast.FunctionDef) and n.name in want)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("GRIP_SLOT", "NEG_OTHER"))]
    exec(compile(ast.Module(body, []), "v2.py@05f1a54", "exec"), ns)
    one = two.clone()
    one[:, 7:] = False
    one[::4, 5] = False                                    # SO-100's padding slot
    one[1::4, 6] = False                                   # no gripper
    sm[::3, 5:] = False
    oth = [(i + 4) % B for i in range(B)]
    for s in range(5):
        a = ns["perturb_actions"](A, one, sm, g(s), other=oth, min_change=0.0)
        b = W.perturb_actions(A, one, sm, g(s), other=oth, min_change=0.0, clip=1e9)
        assert torch.equal(a, b), s
    return dict(grippers_edited=seen, one_arm="identical")


def test_action_negatives_in_range():
    """Every perturbed chunk stays where real actions are, arm numbers in -clip ... clip and grippers in 0 ... 1, and still
    moves at least NEG_MIN per valid step: on chunks at the edges of the range, still ones, short ones, one and two arms,
    at the clip of the settings (--action-clip, else 1). Without the range most copies had a number no real chunk has."""
    gen = lambda s: torch.Generator().manual_seed(s)
    B = 192
    outside = {}
    for clip in (1.0, 2.0):
        for D in (7, 14):
            A = (torch.randn(B, 8, 32, generator=gen(D)) * 0.6 * clip).clamp(-clip, clip)
            A[::4] = A[::4, :1]                              # still chunks
            A[1::4] = torch.sign(A[1::4]) * clip             # at the edges
            for k in (6, 13):
                A[:, :, k] = (A[:, :1, k] > 0).float()
            dm = torch.zeros(B, 32, dtype=torch.bool)
            dm[:, :D] = True
            dm[2::8, 6] = False                              # no gripper
            sm = torch.ones(B, 8, dtype=torch.bool)
            sm[::3, 5:] = False
            sm[5::16, 1:] = False                            # one real step
            A = torch.where(dm[:, None], A, torch.zeros(()))
            kw = dict(other=[(i + 8) % B for i in range(B)])
            wild = W.perturb_actions(A, dm, sm, gen(1), clip=1e9, **kw)
            for s in range(3):
                x = W.perturb_actions(A, dm, sm, gen(s), clip=clip, **kw)
                arm = [k for k in range(D) if k not in (6, 13)]
                assert float(x[:, :, arm].abs().max()) <= clip, (clip, D)
                grip = x[:, :, [k for k in (6, 13) if k < D]]
                assert 0.0 <= float(grip.min()) and float(grip.max()) <= 1.0, (clip, D)
                assert float((x - A)[:, :, D:].abs().max()) == 0.0 and torch.equal(x, W.perturb_actions(A, dm, sm, gen(s), clip=clip, **kw))
                rms = (((x - A) ** 2 * dm[:, None]).sum(-1) / dm.sum(1, keepdim=True) * sm).sum(1).div(sm.sum(1)).sqrt()
                assert float(rms.min()) >= W.NEG_MIN - 1e-4, (clip, D, float(rms.min()), int(rms.argmin()))
            outside[f"{D} numbers, clip {clip:g}"] = round(float((wild[:, :, arm].abs().amax((1, 2)) > clip).float().mean()), 3)
    assert min(outside.values()) > 0.3, outside
    # the setting reaches the negatives: 1 without --action-clip
    assert S_ALL["action_clip"] == 1.0 and W.settings_from_args(dict(value=True, act_dim=32, action_clip=2.0))["action_clip"] == 2.0
    return dict(outside_before=outside)


def test_action_negatives():
    """--action-negatives: V2Samples marks about the given share of the value samples (never a
    wrong-instruction negative); perturb_actions is reproducible from its seed, moves every chunk
    at least NEG_MIN per valid step and never touches a padded number; value_pass scores the
    negatives in the same value-expert call without changing the other rows; the loss adds Q's
    cross-entropy against the failure return (v_fail_return, below the success return) for them
    only, and its gradient reaches the Q head and not the V head."""
    p = prompter()
    src = source(fps=5)
    S = dict(S5, wrong_instruction=0.0, action_negatives=0.25)
    ds = W.V2Samples(src, p, S, seed=0)
    keys = [(int(i), 2000 + k) for k, i in enumerate(range(0, len(src), max(1, len(src) // 300)))]
    xs = [ds[k] for k in keys]
    has = [x for x in xs if x["v_has"]]
    share = sum(x["neg_pick"] for x in has) / len(has)
    assert 0.15 < share < 0.35 and not any(x["neg_pick"] for x in xs if not x["v_has"]), share
    base = W.V2Samples(src, p, dict(S, action_negatives=0.0), seed=0)
    assert all(base[k]["ids"] == x["ids"] for k, x in zip(keys[:20], xs[:20]))
    picked = [x for x in has if x["neg_pick"]][:3] + [x for x in has if not x["neg_pick"]][:3]
    b = W.collate(picked)
    assert bool((b["v_fail_return"][b["v_has"]] < b["v_return"][b["v_has"]]).all())
    n1, n2 = W.negatives(b), W.negatives(b)
    assert n1["idx"].tolist() == [0, 1, 2] and torch.equal(n1["actions"], n2["actions"])
    a0, dm, sm = b["actions"][n1["idx"]].float(), b["action_dim_mask"][n1["idx"]].bool(), b["action_valid"][n1["idx"]].bool()
    d = (n1["actions"] - a0)
    assert float(d[~dm[:, None, :].expand_as(d)].abs().max()) == 0.0
    for r in range(len(d)):
        rms = float((d[r][sm[r]] ** 2).sum(-1).div(dm[r].sum()).mean().sqrt())
        assert rms >= W.NEG_MIN - 1e-4, rms
    # many draws: the min change holds and padded numbers stay put
    g = torch.Generator().manual_seed(3)
    A = torch.randn(16, 10, 32) * 0.5
    dmk = torch.zeros(16, 32, dtype=torch.bool)
    dmk[:, :7] = True
    smk = torch.ones(16, 10, dtype=torch.bool)
    smk[::3, 7:] = False
    out = W.perturb_actions(A, dmk, smk, g, other=[(i + 1) % 16 for i in range(16)])
    assert float((out - A)[:, :, 7:].abs().max()) == 0.0
    # through the model
    m = wake(build(S))
    pr = W.Trainer(m, S, quality_start=0)
    feats, img = W.image_tokens(m, b, False)
    emb = W.lm_inputs(m, b, img, torch.zeros(len(picked)))
    neg = W.negatives(b)
    vl, ql, ev, _ = W.value_pass(m, b, emb, pr.ema if hasattr(pr, "ema") else None, neg)
    vl0, ql0, _, _ = W.value_pass(m, b, emb, None, None)
    assert torch.allclose(vl, vl0, atol=1e-4) and torch.allclose(ql, ql0, atol=1e-4)
    assert neg["q"].shape == (3, ql.shape[-1])
    o_neg = W.value_loss(b, vl, ql, None, None, neg)
    o_plain = W.value_loss(b, vl, ql, None, None, None)
    extra = -(W.two_hot(b["v_fail_return"][neg["idx"]]) * neg["q"].float().log_softmax(-1)).sum()
    assert abs(float((o_neg["value_sum"] - o_plain["value_sum"]).detach()) - float(extra.detach())) < 1e-3
    assert o_neg["neg_n"] == 3.0
    # each negative weighs what its own sample does (OutcomeBalance): the balance between wins and failures holds in Q
    w = np.linspace(0.1, 2.0, len(picked)).astype(np.float32)
    each = -(W.two_hot(b["v_fail_return"][neg["idx"]]) * neg["q"].float().log_softmax(-1)).sum(-1).detach()
    got = W.value_loss(b, vl, ql, None, w, neg)["value_sum"] - W.value_loss(b, vl, ql, None, w, None)["value_sum"]
    assert abs(float(got.detach()) - float((each * torch.tensor(w)[neg["idx"]]).sum())) < 1e-3
    assert abs(float(got.detach()) - float(each.sum())) > 0.1
    m.zero_grad()
    extra.backward()
    gv = sum(float(x.grad.abs().sum()) for x in m.v2.value.v_head.parameters() if x.grad is not None)
    gq = sum(float(x.grad.abs().sum()) for x in m.v2.value.q_head.parameters() if x.grad is not None)
    assert gv == 0.0 and gq > 0, (gv, gq)
    # robot_loss runs with them and logs them
    with torch.no_grad():
        o = pr.robot_loss(b, torch.Generator().manual_seed(1), step=5)
    assert o.get("neg_n") == 3.0, {k: v for k, v in o.items() if "neg" in k}
    # under bfloat16 autocast, as on a GPU (the TD target's fix of 23 Dec, v2.project): the negatives'
    # Q logits come out in bfloat16, their targets stay float32, and the whole value loss is finite
    with torch.autocast("cpu", dtype=torch.bfloat16):
        negb = W.negatives(b)
        vlb, qlb, evb, _ = W.value_pass(m, b, emb, pr.ema if hasattr(pr, "ema") else None, negb)
        ob = W.value_loss(b, vlb, qlb, evb, None, negb)
    assert torch.isfinite(ob["value_sum"]) and ob["neg_n"] == 3.0 and ob["value_sum"].dtype == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ob2 = pr.robot_loss(b, torch.Generator().manual_seed(1), step=5)
    assert torch.isfinite(torch.as_tensor(ob2["value_sum"])) and ob2.get("neg_n") == 3.0
    return dict(pick_share=round(share, 3), neg_q_gap=round(o_neg["neg_gap_sum"] / 3, 4))


def test_big_pool_order():
    """The computed order of a large pool (v2.shuffled): every index once per pass, another order for each pass and
    seed, spread evenly; the stream is the same from any start, across a pass's end; the sampler keeps no pool in
    memory; a small pool's order is numpy's permutation, as before."""
    import tracemalloc
    for n in (2, 5, 1000, 4096, 100_003):
        x = W.shuffled(np.arange(n), n, 3, 0)
        assert np.array_equal(np.sort(x), np.arange(n)), n
    y = W.shuffled(np.arange(n), n, 3, 1)
    assert (x == y).mean() < 0.001 and (x == W.shuffled(np.arange(n), n, 4, 0)).mean() < 0.001
    assert np.array_equal(W.shuffled(np.array([7, 99_999, 7]), n, 3, 0), x[[7, 99_999, 7]])
    big = 143_350_166
    z = W.shuffled(np.arange(200_000), big, 0, 0)
    assert len(np.unique(z)) == len(z) and z.min() >= 0 and z.max() < big
    counts = np.bincount(z * 100 // big, minlength=100)
    assert ((counts - 2000) ** 2 / 2000).sum() < 160, counts                 # chi-squared, 99 degrees of freedom
    assert abs(np.corrcoef(z[:-1], z[1:])[0, 1]) < 0.01
    take = lambda n_, start, m: list(itertools.islice(W._order(range(n_), 5, start), m))
    small = take(1000, 0, 2500)
    assert small[:1000] == np.random.default_rng((5, 0)).permutation(1000).tolist()
    was, W.BIG_POOL = W.BIG_POOL, 100
    try:
        whole = take(20_000, 0, 50_000)
        assert sorted(whole[:20_000]) == sorted(whole[20_000:40_000]) == list(range(20_000)) and whole[:20_000] != whole[20_000:40_000]
        for start in (1, 8191, 8192, 19_999, 20_000, 33_333):
            assert take(20_000, start, 500) == whole[start:start + 500], start
        pairs = lambda start, m: list(itertools.islice(iter(W.PairedNumbered(range(20_000), 5, lambda i: i + 4 if i % 3 else -1, start)), m))
        assert pairs(12_345, 100) == pairs(0, 12_445)[12_345:]
    finally:
        W.BIG_POOL = was
    tracemalloc.start()
    draws = list(itertools.islice(iter(W.PairedNumbered(range(big), 0, lambda i: -1, 2 * big + 10)), 512))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len({i for i, _ in draws}) == 512 and draws[0][1] == 2 * big + 10 and peak < 20e6, peak
    return dict(peak_mb=round(peak / 1e6, 1))


def test_frame_importance_sampler():
    """--frame-importance: PairedImportance draws PairedNumbered's pairs exactly before the warm-up
    ends and on every cycle's full-frame step; on a pruned step both draws are moved to Pruned's
    second range (a kept frame) and the partner is the TD partner of the frame drawn; a start at
    any draw continues the same order. On Bridge: scores from frame_importance.py, reasoning
    keyframes and practice-run episodes never move, and train.py --frame-importance trains and
    resumes bit for bit."""
    N, ep_len = 40, 10
    snap = np.array([(i // 2) * 2 for i in range(N)])           # every even frame kept

    class Src:
        def __len__(self):
            return N

        def partner(self, i):
            return i + 1 if (i % ep_len) < ep_len - 1 else -1

        def get(self, i, draw=None):
            return i
    pr = W.Pruned(Src(), snap)
    pool, batch = np.arange(N), 4

    def take(sampler, n):
        it = iter(sampler)
        return [next(it) for _ in range(n)]
    plain = take(W.PairedNumbered(pool, 0, pr.partner), 200)
    late = take(W.PairedImportance(pool, 0, pr.partner, 0, batch, warmup=10_000, cycle=6, N=N), 200)
    assert plain == late
    fi = take(W.PairedImportance(pool, 0, pr.partner, 0, batch, warmup=2, cycle=6, N=N), 200)
    for k, ((i, d), (pi, pd)) in enumerate(zip(fi, plain)):
        step = d // batch
        assert d == pd
        pruned = W.importance_step(step, 2, 6)
        if not pruned:
            assert (i, d) == (pi, pd)
        elif d % 2 == 0:
            assert i == pi + N and pr.base(i) % 2 == 0, (k, i, pi)
        else:
            first = fi[k - 1][0]
            want = pr.partner(first)
            assert i == want if want >= 0 else i >= N, (k, i, first, want)
    assert [W.importance_step(s, 2, 6) for s in range(10)] == [False, False, True, True, True, True, True, False, True, True]
    for start in (7, 8, 13, 50):
        assert take(W.PairedImportance(pool, 0, pr.partner, start, batch, 2, 6, N), 40) == fi[start:start + 40]
    # Bridge: scored, the keyframes and the practice runs stay
    FI = W._frame_importance()
    from common import Paths
    path = Paths(DATA).store_meta / FI.FILE
    try:
        with open(os.devnull, "w") as dn:
            import contextlib
            with contextlib.redirect_stdout(dn):
                FI.score_bridge(DATA)
        eps = np.unique(source().f.ep)
        src = source(outcomes={int(eps[0]): False}, fps=5)
        m, info = src.importance_map(0.2)
        assert info["pruned"] and 0.2 <= info["kept"] < 0.9 and info["reasoning_keyframes"] > 0, info
        f = src.f
        marks = {(e, fr) for e, rows in src.reason.items() for fr, _ in rows}
        for i in range(len(f)):
            if (int(f.ep[i]), int(f.frame[i])) in marks or int(f.ep[i]) == int(eps[0]):
                assert m[i] == i
            assert f.ep[m[i]] == f.ep[i]
        tail = FI.tail_rows(f.ep, V.CHUNK)                       # the end of an episode stays put, and nothing moves there
        assert (m[tail] == np.flatnonzero(tail)).all() and not tail[m[~tail]].any()
        view, lines = W.importance_view(src, 0.2)
        assert "top 20%" in lines[0] and view.get(len(src) + 3, 5)["instruction"] == src.get(int(m[3]), 5)["instruction"]
        ids = ("v2fi-straight", "v2fi-resumed")
        page = OUT / "run-page"
        for r in ids:
            shutil.rmtree(OUT / r, ignore_errors=True)
            shutil.rmtree(page / "runs" / r, ignore_errors=True)
        base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "6", "--quality-start", "2",
                "--val-every", "3", "--frame-importance", "--fi-warmup", "2", "--fi-cycle", "3"]
        out = run(base + ["--run-id", ids[0]])
        assert "frame importance: source: top 20%" in out, out[-2000:]
        run(base + ["--run-id", ids[1], "--stop-at", "3"])
        run(base + ["--run-id", ids[1]])
        a, b = metrics(page, ids[0]), metrics(page, ids[1])
        for s_ in range(1, 7):
            assert a[s_] == b[s_], (s_, a[s_], b[s_])
        return dict(kept=info["kept"], keyframes=info["reasoning_keyframes"], step6=a[6]["loss"])
    finally:
        path.unlink(missing_ok=True)


# ---------- per-source latent statistics (V2.md, section 5c; 24 Dec) ----------
def test_latent_stats_per_source():
    """--latent-stats per_source: map_latents puts a source's latents where the model's normalisation
    gives (z - its mean) / its std; source_latent_stats.py writes each frame-borne store's
    statistics with the run's encoder; the loader attaches them (video_stats) and encode_video maps
    those rows only (rows without them, and Bridge's cached latents, as before, bit for bit); the
    start-up check compares each source with its own statistics; a missing file or another encoder
    stops a full run (a warning with --smoke); the statistics go into the checkpoint and a resume
    with others is refused. train.py: --latent-stats bridge with the files present is the run of
    before bit for bit (the same as per_source without files under --smoke); per_source trains,
    and a stop and resume gives the same losses."""
    import types
    import source_latent_stats as SLS
    import train as T
    import video_encoder as VE
    smoke_data.make_v2_root(DATA)
    root = DATA / "datasets" / "v2"
    names = [n for n in ("droid", "fractal", "so100_v1") if (root / n / "meta" / "stats.json").exists()]
    files = [root / n / "meta" / VE.STATS_FILE for n in names]
    for f in files:
        f.unlink(missing_ok=True)
    try:
        # the map
        g = torch.Generator().manual_seed(0)
        z = torch.randn(6, V.LAT_C, 4, 4, generator=g) * 0.7 + 0.3
        sm, ss = torch.rand(V.LAT_C, generator=g) - 0.5, torch.rand(V.LAT_C, generator=g) + 0.3
        lm, ls = torch.rand(V.LAT_C, generator=g) - 0.5, torch.rand(V.LAT_C, generator=g) + 0.2
        vp = types.SimpleNamespace(lat_mean=lm, lat_std=ls)
        got = V.VideoParts.normalise(vp, VE.map_latents(z, sm, ss, lm, ls))
        want = (z - sm[:, None, None]) / ss[:, None, None]
        assert torch.allclose(got, want, atol=1e-5), float((got - want).abs().max())
        per = VE.map_latents(z, torch.stack([sm] * 6), torch.stack([ss] * 6), lm, ls)
        assert torch.allclose(per, VE.map_latents(z, sm, ss, lm, ls))
        # the script and the files
        enc = VE.VideoEncoder("tiny", "cpu")
        assert VE.encoder_id(enc) == "tiny"
        os.environ.update(NO_FILTERS, OPI_V2_LABELS="off")
        for n in names:
            path, d = SLS.write_source(n, root, enc, n=96)
            r = VE.read_stats(path)
            assert r["frames"] == 96 and r["encoder"] == "tiny" and (r["std"] > 0).all() and r["source"] == n
            assert SLS.write_source(n, root, enc, n=96)[1] is None          # kept unless forced
        # the loader: video_stats on frame-borne samples; encode_video maps those rows only
        sys.path.insert(0, str(smoke_data.V2_DATA))
        import v2_frames as VF
        args = types.SimpleNamespace(video_all=1, data_root=str(DATA), latent_stats="per_source")
        with open(os.devnull, "w") as dn:
            import contextlib
            with contextlib.redirect_stdout(dn):
                mix = VF.source("train", args, latents=_CACHE.get("cache") or __import__("latents").LatentCache(
                    paths=__import__("common").Paths(DATA)))
                plain = VF.source("train", types.SimpleNamespace(video_all=1, data_root=str(DATA), latent_stats="bridge"),
                                  latents=__import__("latents").LatentCache(paths=__import__("common").Paths(DATA)))
        sets = dict(zip(mix.names, mix.sets))
        assert all(sets[n].latent_src is not None for n in names) and getattr(sets["bridge"], "latent_src", None) is None
        assert all(dict(zip(plain.names, plain.sets))[n].latent_src is None for n in names)
        p = prompter()
        S = dict(S_ALL)
        off = {n: int(mix.offsets[k]) for k, n in enumerate(mix.names)}
        pick = [off["bridge"], off[names[0]], off[names[0]] + 3, off[names[-1]]]
        ex = [W.v2_example(p, mix.get(i), S, None) for i in pick]
        exp = [W.v2_example(p, plain.get(i), S, None) for i in pick]
        b, bp = W.collate(ex), W.collate(exp)
        assert "video_stats" in b and "video_stats" not in bp and len(b["video_stats"]) == len(b["video_rows"])
        stats = (torch.rand(V.LAT_C) - 0.5, torch.rand(V.LAT_C) + 0.3)
        e1, e0 = W.encode_video(b, enc, stats), W.encode_video(bp, enc, stats)
        rows = b["video_rows"].tolist()
        for r in range(len(pick)):
            if r not in rows:            # Bridge from the cache: untouched
                assert torch.equal(e1["latents"][r], e0["latents"][r])
        k = rows.index(1)
        m_s, s_s = b["video_stats"][k, 0], b["video_stats"][k, 1]
        vp = types.SimpleNamespace(lat_mean=stats[0], lat_std=stats[1])
        want = (e0["latents"][1].float() - m_s[:, None, None]) / s_s[:, None, None]
        assert torch.allclose(V.VideoParts.normalise(vp, e1["latents"][1]), want, atol=2e-2)     # float16 latents
        # the start-up check against each source's own statistics
        own = {n: (sets[n].latent_info["mean"], sets[n].latent_info["std"]) for n in names}
        lines, warns = VE.latent_check(enc, {n: sets[n] for n in names}, stats[0].numpy(), stats[1].numpy(), n=64, own=own)
        assert all("its own std" in x for x in lines) and not warns, (lines, warns)
        _, warns_b = VE.latent_check(enc, {n: sets[n] for n in names}, stats[0].numpy(), stats[1].numpy(), n=64)
        assert warns_b                                     # the made-up training statistics fit no source
        # settle: missing, other encoder, resume
        a = types.SimpleNamespace(smoke=False)
        used = T.settle_latent_stats(a, mix, mix, names, "tiny")
        assert sorted(used) == sorted(names) and sorted(a.latent_stats_used) == sorted(names)
        for bad in ("wan@0123456789ab", None):
            try:
                T.settle_latent_stats(types.SimpleNamespace(smoke=False), mix, mix, names, bad or "tiny",
                                      None if bad else dict(latent_stats_used={names[0]: "000000000000"}))
                raise AssertionError("not refused")
            except SystemExit as e:
                assert ("made by tiny" in str(e)) if bad else ("other per-source latent statistics" in str(e))
        files[0].unlink()
        with open(os.devnull, "w") as dn:
            import contextlib
            with contextlib.redirect_stdout(dn):
                mix2 = VF.source("train", args, latents=__import__("latents").LatentCache(paths=__import__("common").Paths(DATA)))
        try:
            T.settle_latent_stats(types.SimpleNamespace(smoke=False), mix2, mix2, names, "tiny")
            raise AssertionError("a missing file was not refused")
        except SystemExit as e:
            assert "no meta/latent_stats.json" in str(e)
        assert names[0] not in T.settle_latent_stats(types.SimpleNamespace(smoke=True), mix2, mix2, names, "tiny")
        SLS.write_source(names[0], root, enc, n=96)
        # train.py: bridge with the files = per_source without them (--smoke) = the old run; per_source resumes
        page = OUT / "run-page"
        ids = ("ls-bridge", "ls-nofiles", "ls-own", "ls-own-resumed")
        for r in ids:
            shutil.rmtree(OUT / r, ignore_errors=True)
            shutil.rmtree(page / "runs" / r, ignore_errors=True)
        base = ["--steps", "4", "--val-every", "2"]
        _v2_loader_run(base + ["--latent-stats", "bridge"], ids[0])
        out_own = _v2_loader_run(base, ids[2])
        assert "normalised with each source's own statistics" in out_own and "its own std" in out_own
        _v2_loader_run(base + ["--stop-at", "2"], ids[3])
        out_res = _v2_loader_run(base, ids[3])
        assert "resumed from step 2" in out_res
        for f in files:
            f.unlink()
        out_none = _v2_loader_run(base, ids[1])
        assert "WARNING per-source latent statistics" in out_none
        mb, mn, mo, mr = (metrics(page, r) for r in ids)
        assert mb == mn, (mb, mn)
        assert mo == mr, (mo, mr)
        assert any(mo[s_]["loss"].get("video") != mb[s_]["loss"].get("video") for s_ in mo if "loss" in mo[s_])
        ck = torch.load(OUT / ids[2] / "final.pt", weights_only=False)
        assert sorted(ck["args"]["latent_stats_used"]) == sorted(names) and ck["args"]["latent_stats"] == "per_source"
        return dict(sources=names, video_bridge=mb[4]["loss"].get("video"), video_own=mo[4]["loss"].get("video"))
    finally:
        for f in files:
            f.unlink(missing_ok=True)
        for k in ("OPI_V2_LABELS", *NO_FILTERS):
            os.environ.pop(k, None)


# ---------- serving run v2 (sim_server.py, sim_client.py; V2.md, section 5d) ----------
def _client_module():
    import importlib.util
    import types
    stub = types.ModuleType("sim_eval")                    # the simulator side is not needed here
    stub.SHORT, stub.INSTRUCTIONS = {}, {}
    sys.modules.setdefault("sim_eval", stub)
    spec = importlib.util.spec_from_file_location("sim_client_v2", HERE / "sim_client.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    return C


def _policy(path, **kw):
    import argparse as ap
    import sim_server as SS
    stats = DATA / "datasets" / "bridge_jpeg" / "meta" / "stats.json"
    a = dict(random=None, ckpt=str(path), ema=False, tiny=False, device="cpu", precision="fp32", flow_steps=4,
             stats=str(stats), data_root=None, center_crop=1.0, **{k: None for k in SS.V2_FLAGS})
    a.update(kw)
    return SS.Policy(ap.Namespace(**a))


def _task_text(plan, ticks, subtask, think, motion, event="- Holding the carrot."):
    boxes = "\n".join(f"[{'x' if k < ticks else ' '}] {x}" for k, x in enumerate(plan))
    return (f"<effort>low</effort>\n<think>{think}</think>\n<subtask>{subtask}</subtask>\n<memory>\n<plan>\n{boxes}\n</plan>\n"
            f"<events>\n{event}\n</events>\n</memory>\n<motion>{motion}</motion>\n")


def test_value_memory():
    """The value expert's prefix (0 ... vlen - 1) under --recipe v2 holds no input memory: only a demonstration with its own
    instruction has one, so with it there V and Q could read the outcome off its presence. The same sample as a
    demonstration with a memory, without one, as a failure and as a value-only one gives the same prefix, V and Q; the memory still
    reaches the policy; the served sample has the same layout; --value-memory 1 is the layout of before."""
    import train as T
    p, src = prompter(), source()
    rows = W.index_reasoning(W.synthetic_reasoning(src.f))
    raw = src.get(8)
    r = W.reason_at(rows[int(src.f.ep[8])], 8)
    assert r["role"] == "task" and W.reason_pieces(r, "full")[0], r
    demo, plain = dict(raw, reason=r), dict(raw, reason=None)
    fail = dict(demo, value=dict(raw["value"], success=False))
    only = dict(demo, value=dict(raw["value"], bc=False, value_only=True))
    a = T.parse_args(["--stage", "2b", "--recipe", "v2"])
    assert a.value_memory == 0 and W.settings_from_args(vars(a))["value_memory"] == 0 and S5["value_memory"] == 0
    assert T.parse_args(["--stage", "2b", "--recipe", "v2", "--value-memory", "1"]).value_memory == 1
    assert W.settings_from_args(dict(history=5, value=True))["value_memory"] == 1         # a checkpoint of before 26 Dec
    exs = [W.v2_example(p, x, S5, None, mode="full") for x in (demo, plain, fail, only)]
    d, n = exs[0], exs[1]
    assert all(e["ids"][: e["vlen"]] == n["ids"][: n["vlen"]] and e["vlen"] == n["vlen"] for e in exs)
    mem = p.ids(W.reason_pieces(r, "full")[0] + "\n")[: W.CAPS["memory"]]
    assert d["ids"][d["vlen"]: d["vlen"] + len(mem)] == mem and d["kind"][d["vlen"] + len(mem)] == W.KIND_QUALITY
    old = [W.v2_example(p, x, dict(S5, value_memory=1), None, mode="full") for x in (demo, plain, fail)]
    assert old[0]["ids"] == d["ids"] and old[0]["vlen"] == d["vlen"] + len(mem) and old[1]["vlen"] == old[2]["vlen"] == n["vlen"]
    served = W._with_memory(p, n, W.reason_pieces(r, "full")[0], S5)
    k = served["prefix_len"]
    assert served["vlen"] == d["vlen"] and served["ids"][:k] == d["ids"][:k]
    m = wake(build(S5))

    def v(ex):
        b = W.collate([ex])
        with torch.no_grad():
            _, img = W.image_tokens(m, b, False)
            vl, ql, _, _ = W.value_pass(m, b, W.lm_inputs(m, b, img))
        return torch.cat([vl[0], ql[0]])
    base = v(n)
    off = {k: float((v(e) - base).abs().max()) for k, e in (("memory", d), ("failure", exs[2]), ("value only", exs[3]), ("before", old[0]))}
    assert max(off[k] for k in ("memory", "failure", "value only")) < 1e-4 < 1e-2 < off["before"], off
    return dict(memory_tokens=len(mem), logit_change={k: round(x, 6) for k, x in off.items()})


def test_draw_costs_settings():
    """v2.DrawCosts follows the run's --reason-split, and counts no value data for a Bridge episode without an outcome
    (unrated), as the sample has none."""
    src = source()
    p = prompter()
    rows = [(i, 0) for i in range(0, 200, 8)]
    size = {}
    for name, split in (("default", None), ("all full", (1.0, 0.0, 0.0)), ("all none", (0.0, 0.0, 1.0))):
        s = dict(S_ALL, **({} if split is None else {"reason_split": split}))
        cost, data = W.DrawCosts(src, s, seed=3, n_image=p.n_image), W.V2Samples(src, p, s, seed=3)
        modes = [data[d]["reason_mode"] for d in rows]
        est = cost(rows)
        with __import__("unittest").mock.patch.dict(W.CAPS, {k: 0 for k in W.CAPS}):
            text = est - cost(rows)
        assert [bool(x) for x in text] == [m != "none" for m in modes], name
        size[name] = float(est.mean())
    assert size["all none"] < size["default"] < size["all full"], size
    f = src.f
    ep = int(f.ep[0])
    un = W.BridgeV2Source(f, None, reasoning=W.synthetic_reasoning(f), unrated={ep})
    i = next(k for k in range(len(un)) if int(f.ep[k]) != ep)
    assert un.outline(0)["value"] is None and un.get(0)["value"] is None
    assert un.outline(i)["value"] is not None and un.get(i)["value"] is not None
    return {k: round(v, 1) for k, v in size.items()}


def test_armnetbench_by_hand():
    """ArmnetBench's wins shown by a person (policy_type "teleoperated") give no value data and still train the policy; its
    policies' wins and failures are the paired domain. The fixed validation frames of the domain and the typical length
    leave the person's out too. A store that does not say who drove is a problem train.py stops on."""
    import contextlib
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import fixed_val as FV
    import stats_v2
    import test_v2_fixes as TF
    import v2_frames as F
    tmp = Path(tempfile.mkdtemp(prefix="opi-byhand-"))
    try:
        by = dict(armnetbench=["teleoperated", "pi05", "teleoperated", "act"], armnetbench_fail=["pi05", "act", "pi05"])
        src, log = {}, io.StringIO()
        with contextlib.redirect_stdout(log):
            for name, types_ in by.items():
                d = TF.make_store(tmp, name, [TF.episode(60 if t == "teleoperated" else 30, robot="so101", fps=20.0, step=4, success=name == "armnetbench")
                                              for t in types_]) / name
                if name.endswith("_fail"):
                    (d / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(d, tmp)))
            load = lambda n: F.V2Source(F.V2Frames(n, "train", root=tmp, labels="off", options=TF.opts()))
            table = {n: tmp / n / "meta" / "episodes.parquet" for n in by}
            for name, types_ in by.items():
                old, plain = load(name), pq.read_table(table[name])
                assert not old.f.unrated and all(old.get(int(i))["value"] for i in range(0, len(old), 10))
                assert any("no policy_type" in x for x in old.f.quality_problems) == (name == "armnetbench"), old.f.quality_problems
                pq.write_table(plain.append_column("policy_type", pa.array(["pi05"] * len(types_))), table[name])      # nobody named
                assert any("no episode has policy_type" in x for x in load(name).f.quality_problems) == (name == "armnetbench")
                pq.write_table(plain.append_column("policy_type", pa.array(types_)), table[name])
            src = {n: load(n) for n in by}
        assert "WARNING armnetbench: its episodes.parquet has no policy_type" in log.getvalue()
        assert not [x for s_ in src.values() for x in s_.f.quality_problems if "policy_type" in x]
        assert src["armnetbench"].f.unrated == {0, 2} and not src["armnetbench_fail"].f.unrated
        for name, s_ in src.items():
            for i in range(0, len(s_), 10):
                x, e = s_.get(i), int(s_.f.ep[i])
                rated = not (name == "armnetbench" and e in (0, 2))
                assert (x["value"] is not None) == (s_.outline(i)["value"] is not None) == rated, (name, e)
                assert W.policy_role(x["value"], dict(fail_policy="none"))[0] == (name == "armnetbench") == bool(W.is_demonstration(x))
                if rated:
                    assert x["value"]["domain"] == "armnetbench_paired" and abs(x["value"]["t_ref"] - 29 / 5) < 1e-6, x["value"]
        mix = F.V2Mix(src, dict(armnetbench=0.5, armnetbench_fail=0.5))
        doc = FV.build(mix, dict(source=4, domain=20, turn=0, reason=0))
        doms = doc["sets"]["domain"]
        assert set(doms) == {"armnetbench_paired"} and {e for e, _ in doms["armnetbench_paired"]["armnetbench"]} == {1, 3}, doms
        assert all(mix.get(int(i))["value"] for i in FV.resolve(mix, doc)["domain armnetbench_paired"])
        # A failure a person drove is never unrated (it would train the policy): a problem train.py stops on.
        fail = pq.read_table(table["armnetbench_fail"])
        pq.write_table(fail.set_column(fail.column_names.index("policy_type"), "policy_type", pa.array(["teleoperated", "act", "pi05"])), table["armnetbench_fail"])
        with contextlib.redirect_stdout(io.StringIO()):
            bad = load("armnetbench_fail")
        assert not bad.f.unrated and any("failed episodes driven by a person" in x for x in bad.f.quality_problems), bad.f.quality_problems
        assert all(not W.policy_role(bad.get(i)["value"], dict(fail_policy="none"))[0] for i in range(0, len(bad), 10))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_bridge_negatives():
    """A wrong instruction on Bridge is the text of a randomly drawn frame's episode, as written there: as often as the
    true draws show it (their share, but for the sample's own task), with its capitals and full stop. Never the
    sample's own task, nor the text of an episode without value data; with ThinnedBridge only of rows it samples."""
    sys.path.insert(0, str(smoke_data.V2_DATA))
    from types import SimpleNamespace
    import v2_frames as F
    lens, said = [40, 10, 30, 20, 100], ["Put it down.", "Open the Drawer", "put it  down", "Fold the cloth.", "Never shown"]
    ep = np.repeat(np.arange(5), lens)

    class Frames(SimpleNamespace):
        def __len__(self):
            return len(self.ep)

    frames = lambda texts: Frames(ep=ep, row_len=np.repeat(lens, lens), frame=np.concatenate([np.arange(n) for n in lens]),
                                  episode_instruction=dict(enumerate(texts)))
    src = W.BridgeV2Source(frames(said), unrated={4})
    share = lambda got: {t: round(got.count(t) / len(got), 3) for t in said}
    got = share([src.other_instruction(85, d) for d in range(8000)])          # a frame of "Fold the cloth."
    for t, n in zip(said, (40, 10, 30, 0, 0)):
        assert abs(got[t] - n / 80) < 0.02, got
    got = share([src.other_instruction(5, d) for d in range(8000)])           # "Put it down.": its other spelling is the same task
    assert abs(got[said[1]] - 1 / 3) < 0.02 and abs(got[said[3]] - 2 / 3) < 0.02 and got[said[0]] == got[said[2]] == 0, got
    thin = F.ThinnedBridge.__new__(F.ThinnedBridge)
    thin.base, thin.rows = src, np.r_[0:40:4, 45:50, 80:100]                  # 10, 5, 0 and 20 rows
    got = share([thin.other_instruction(20, d) for d in range(8000)])
    assert abs(got[said[0]] - 2 / 3) < 0.02 and abs(got[said[1]] - 1 / 3) < 0.02 and got[said[2]] == 0, got
    assert W.BridgeV2Source(frames(["One task"] * 5)).other_instruction(0, 1) is None
    return got


def test_paired_outcomes():
    """Every task of a paired domain that reaches the value expert has a win and a failure there, in both splits of build_mix, in the
    fixed validation frames and in the reasoning views. A win of a demonstration source loses its value data; any other
    episode of a one-sided task is not sampled, so no failure ever trains the policy; the other half of its pair goes too."""
    import contextlib
    import io
    from types import SimpleNamespace
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import fixed_val as FV
    import stats_v2
    import store_manifest
    import test_paired as TP
    import test_v2_fixes as TF
    import v2_frames as F
    from sources import MANIFEST_LAST, SOURCES
    tmp = Path(tempfile.mkdtemp(prefix="opi-outcomes-"))
    paired = [n for n, s_ in SOURCES.items() if s_.domain.endswith("_paired") and not s_.disabled and not s_.view_of]        # a view has no store
    assert {SOURCES[n].domain for n in paired} == set(W.PAIRED_DOMAINS), paired
    # a store's 12 episodes of a split: wins and failures of "both", pairs of one text; then "won" and "lost", one pair of two texts
    texts = ["Both a."] * 4 + ["both B"] * 4 + ["Won.", "lost"] * 2
    lone = {8, 9, 10, 11}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            TF.make_store(tmp, "raiden_teleop", [TP.arms("raiden_teleop")(TF.eef_episode(20), k) for k in range(4)])        # raiden_paired has its statistics
            for name in paired:
                arm = name.startswith("armnetbench")
                two = TP.arms(name)
                eps = []
                for k in range(24):
                    ok = not name.endswith("_fail") if arm else k % 2 == 0
                    text = texts[k % 12] if not arm else ("Both a.", "both B", "Won." if ok else "lost")[k % 3]
                    kw = dict(success=ok, split="val" if k >= 12 else "train", text=text)
                    eps.append(TF.episode(20, robot="so101", fps=20.0, step=4, **kw) if arm else two(TF.eef_episode(20, **kw), k))
                d = TF.make_store(tmp, name, eps) / name
                if name.endswith("_fail") or name == "raiden_paired":
                    (d / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(d, tmp)))
                t = pq.read_table(d / "meta" / "episodes.parquet")
                add = dict(policy_type=["teleoperated" if name == "armnetbench" and k % 12 == 3 else "act" for k in range(24)]) if arm else dict(
                    match_group=[f"{name}/{k // 4}" for k in range(24)], **({} if name == "soar" else dict(pair=[k // 2 for k in range(24)])))
                for c, v in add.items():
                    t = t.append_column(c, pa.array(v))
                pq.write_table(t, d / "meta" / "episodes.parquet")
                if not arm:
                    info = json.loads((d / "meta" / "info.json").read_text())
                    (d / "meta" / "info.json").write_text(json.dumps(dict(info, value_only=True, domain=SOURCES[name].domain)))
                if name in MANIFEST_LAST:
                    store_manifest.write(d)
        with TF.clean_env():
            for split in ("train", "val"):
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    mix = F.build_mix(split, SimpleNamespace(data_root=str(tmp)), root=tmp, bridge=False, weights={n: 1.0 for n in paired})
                assert set(mix.names) == set(paired), log.getvalue()
                seen, first = {}, 12 * (split == "val")
                for name, s_ in zip(mix.names, mix.sets):
                    for k in range(len(s_)):
                        v = s_.get(k)["value"]
                        assert (s_.outline(k)["value"] is None) == (v is None)
                        if v is None:             # it trains the policy, so it has to be a demonstration that worked
                            assert name == "armnetbench" and s_.f.success[int(s_.f.ep[s_.row(k)])], name
                        else:
                            seen.setdefault((v["domain"], v["task"]), set()).add(v["success"])
                    left = set(np.unique(s_.f.ep[s_.rows] if s_.rows is not None else s_.f.ep).tolist())
                    if name == "armnetbench":     # every demonstration stays: the task its policies never failed at, the person's
                        assert left == set(range(first, first + 12)) and s_.f.unrated == {first + k for k in (2, 5, 8, 11, 3)}
                    elif name == "armnetbench_fail":
                        assert left == {first + k for k in range(12) if k % 3 != 2}, left
                    else:
                        assert left == {first + k for k in range(12) if k not in lone}, (name, left)
                    assert "episodes are of a task or scene with one outcome only" in log.getvalue()
                assert len(seen) == 2 * len(W.PAIRED_DOMAINS) and all(v == {True, False} for v in seen.values()), seen
                doc = FV.build(mix, dict(source=0, domain=60, turn=0, reason=0))
                sets = {k: v for k, v in FV.resolve(mix, doc).items() if k.startswith("domain ")}
                assert set(sets) == {f"domain {x}" for x in W.PAIRED_DOMAINS}
                for dom, idx in sets.items():
                    got = {}
                    for i in idx:
                        v = mix.get(int(i))["value"]
                        got.setdefault(v["task"], set()).add(v["success"])
                    assert set(got) == {"both a", "both b"} and all(len(x) == 2 for x in got.values()), (dom, got)
        # the pairs' chain: a task that loses its only failure with another task's pair goes as well
        S_ = lambda f: F.V2Source.__new__(F.V2Source)
        s_ = S_(None)
        s_.rows = None
        s_.f = SimpleNamespace(ep=np.arange(6), domain="x_paired", unrated=set(), match_group={}, success={k: k % 2 == 0 for k in range(6)},
                               task=dict(enumerate("a b b c d d".split())), pair={k: k // 2 for k in range(6)})
        assert F.one_sided({"x": s_}) == {"x": {0, 1, 2, 3}}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_serve_mismatch():
    """sim_server.py stops on what the run did not train: another robot tag than the store's episodes had (or none given),
    other action statistics, a quality level the run never switched on. --allow-mismatch serves with a warning. The right
    settings pass; SO-100 targets are relative as the run's were, without a flag; Fractal's store is served at 3 rows a second, with the labels' cadence at that rate."""
    import contextlib
    import io
    import fast_record as FR
    import sim_server as SS
    from loader import Normaliser
    from reason_v2 import cadence
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    from sources import GRIPPER_LOW_OPEN_OWNERS
    tmp = Path(tempfile.mkdtemp(prefix="opi-mismatch-"))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            TF.make_store(tmp, "droid", [TF.eef_episode(30) for _ in range(3)])
            TF.make_store(tmp, "fractal", [TF.eef_episode(30, robot="google_robot", fps=3.0, step=1) for _ in range(3)])
            TF.make_store(tmp, "armnetbench", [TF.episode(40, robot="so101", fps=20.0, step=4) for _ in range(3)])
            TF.make_store(tmp, "soar", [TF.eef_episode(30) for _ in range(3)])
            TF.make_store(tmp, "so100_v1", [TF.episode(40, set_name=x) for x in ("a/one", "b/two")])
        stats = {n: FR.stats_hash(json.loads((tmp / n / "meta" / "stats.json").read_text())) for n in ("droid", "fractal", "armnetbench")}
        bridge = DATA / "datasets" / "bridge_jpeg" / "meta" / "stats.json"
        stats["bridge"] = FR.bridge_hash(Normaliser(json.loads(bridge.read_text()), 5.0, 2.0, SS.RANDOM_V2["action_scale"]))
        run = dict(tags="split", fast_steps="valid", action_clip=2.0, action_scale=SS.RANDOM_V2["action_scale"], so100_relative=False, stats=stats)
        so100 = dict(sources=["so100_v1"], calib=None, turned={}, gripper_low_open=list(GRIPPER_LOW_OPEN_OWNERS))       # as settle_so100
        sd, path = build().state_dict(), tmp / "final.pt"

        def serve(record=run, start=750_001, step=100, key_stats=None, **kw):
            args = dict(lm=LM, stage="2b", tiny=True, quality_start=start, fail_policy="none", so100_record=so100, **SS.RANDOM_V2)
            torch.save(dict(model=sd, args=dict(args, key_stats=key_stats, **({} if record is None else {"fast_settings": record})), step=step), path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                try:
                    pol = _policy(path, **kw)
                except SystemExit as e:
                    return None, str(e)
            return pol, out.getvalue()
        store = lambda n: str(tmp / n)
        for kw in (dict(), dict(robot="franka_droid", robot_store=store("droid")), dict(robot="so101", robot_store=store("armnetbench")),
                   dict(quality=0.0), dict(quality=1.0, start=50), dict(quality=1.0, start=None)):
            pol, said = serve(**kw)
            assert pol is not None and "not what" not in said and "WARNING" not in said, (kw, said)
            assert pol.info["v2"]["fps"] == 5.0
        bad = lambda s: dict(run, stats=dict(stats, **{s: "0"}))
        for kw, want in ((dict(robot_store=store("droid")), "training said franka_droid"),
                         (dict(robot="franka", robot_store=store("droid")), "training said franka_droid for droid"),
                         (dict(robot="franka_droid", robot_store=store("droid"), record=dict(run, tags="source")), "training said franka for droid"),
                         (dict(record=bad("bridge")), "statistics of bridge"),
                         (dict(robot="franka_droid", robot_store=store("droid"), record=bad("droid")), "statistics of droid"),
                         (dict(quality=1.0), "stayed at 0 up to step 750,001")):
            pol, said = serve(**kw)
            assert pol is None and want in said and "--allow-mismatch" in said, (kw, said)
            pol, said = serve(allow_mismatch=True, **kw)
            assert pol is not None and "WARNING" in said and want in said, (kw, said)
        arm = dict(robot="so101", robot_store=store("armnetbench"))
        assert "absolute SO-100 targets" in serve(so100_relative=True, **arm)[1]
        pol, said = serve(record=dict(run, so100_relative=True), **arm)
        assert pol.norm.relative and not serve(**arm)[0].norm.relative and "WARNING" not in said, said
        # a robot the run never had: served, with a warning; a checkpoint without a record as before
        less = dict(run, stats={k: v for k, v in stats.items() if k != "droid"})
        pol, said = serve(robot="franka_droid", robot_store=store("droid"), record=less)
        assert pol is not None and "not a policy source" in said, said
        assert serve(robot="anything", robot_store=store("droid"), record=None)[0] is not None
        # a WidowX store needs no --robot: the prompt says widowx either way (soar trains no policy, so its statistics are new)
        pol, said = serve(robot_store=store("soar"))
        assert pol is not None and "not what" not in said and pol.robot == "widowx", said
        assert serve(robot_store=store("soar"), record=None)[0] is not None
        # one set of a store of many: another set added since, or changed, does not count against it
        f = tmp / "so100_v1" / "meta" / "stats.json"
        packed = json.loads(f.read_text())            # two sets this small share the pooled entry; as if each had its own
        packed.update(keys={f"so100_v1/{x}": next(iter(packed["keys"].values())) for x in ("a/one", "b/two")}, fallback={})
        f.write_text(json.dumps(packed))
        rec = dict(record=dict(run, stats=dict(stats, so100_v1=FR.stats_hash(packed))), key_stats=dict(so100_v1=FR.key_hashes(packed)))
        kw = dict(robot="so100", robot_store=str(tmp / "so100_v1"), so100_calib="off", stats_key="so100_v1/a/one")
        assert set(rec["key_stats"]["so100_v1"]) == {"so100_v1/a/one", "so100_v1/b/two"}
        warned = lambda said: [x for x in said.splitlines() if "WARNING" in x and "no calibration check (off)" not in x]
        pol, said = serve(**kw, **rec)
        assert pol is not None and not warned(said), said
        two = packed["keys"]["so100_v1/b/two"]
        moved = json.loads(json.dumps(two))
        moved["action"]["p99"][0] += 1.0
        for keys, served, want in (({"so100_v1/c/new": moved}, "a/one", None), ({"so100_v1/b/two": moved}, "a/one", None),
                                   ({"so100_v1/b/two": moved}, "b/two", "statistics of so100_v1/b/two"), ({"so100_v1/c/new": moved}, "c/new", "had no set")):
            f.write_text(json.dumps(dict(packed, keys={**packed["keys"], **keys})))
            pol, said = serve(**dict(kw, stats_key=f"so100_v1/{served}"), **rec)
            assert (pol is None) == (want is not None and "statistics" in want), (keys.keys(), served, said)
            assert (bool(warned(said)) or pol is None) == (want is not None) and (want or "") in said, said
            if want is None:                      # a checkpoint without the entries: the whole file counts, as before
                assert serve(**dict(kw, stats_key=f"so100_v1/{served}"), record=rec["record"])[0] is None
        # relative SO-100 targets: the hash of the whole file holds the scales the run made at load time, as V2Frames.action_stats does
        f.write_text(json.dumps(packed))
        m = dict(so100_v1={"": [1.0, 2.0, 3.0, 4.0, 5.0]})
        with contextlib.redirect_stdout(io.StringIO()):
            rn = SS.RobotNorm(tmp / "so100_v1", "so100_v1/a/one", True, "off", scale="symmetric", action_scale="symmetric", scales=m)
        assert rn.action_stats == FR.stats_hash(packed, m["so100_v1"]) != FR.stats_hash(packed)
        # Fractal: 3 rows a second
        pol, _ = serve(robot="google_robot_fractal", robot_store=store("fractal"), reasoning="on")
        assert pol.rate == pol.info["v2"]["fps"] == 3.0 and pol.horizon == 5
        assert [W.Reasoner(r).every for r in (5.0, 3.0)] == [cadence(5.0)[1], cadence(3.0)[1]] == [8, 4]
        rs, roles = W.Reasoner(3.0), []
        for f in range(0, 10, 2):
            roles.append(rs.reason(f)["role"])
            rs.update(f, roles[-1], "")
        assert roles == ["task", "motion"] * 2 + ["task"], roles
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reason_done_guard():
    """Reasoner: one early "the task is done" is not acted on. It counts at the last step of a plan of several with the
    others ticked before, or when the task step before said it too. The text the actions read has the open step in its
    place, with no claim left; act_plan returns the model's own text."""
    import reason_format as RF
    three = ["Pick up the carrot.", "Move it over the plate.", "Put the carrot on the plate."]
    done = lambda plan: _task_text(plan, len(plan), RF.DONE_SUBTASK, "The carrot is on the plate. The task is complete.",
                                   "Goal: hold position. Stay still.")
    work = lambda plan, n: _task_text(plan, n, plan[n].lower().rstrip("."), "The gripper is near the carrot.",
                                      "Goal: reach the carrot. Move left.")
    # a plan of one step: the first is held back, the second in a row is taken
    rs = W.Reasoner()
    assert rs.guard(work(three[2:], 0)) == work(three[2:], 0)          # nothing claimed, nothing changed
    rs.update(0, "task", work(three[2:], 0))
    said = rs.reason(8)["guard"](done(three[2:]))
    assert not rs.over(said) and "put the carrot on the plate" in W._TAG.search(said).group(1) and "[ ] Put" in said, said
    assert "<motion>Goal: put the carrot on the plate.</motion>" in said and "old position" not in said, said
    moving = _task_text(three[2:], 1, RF.DONE_SUBTASK, "The task is complete.", "Goal: done. Move up.")
    assert "Goal: put the carrot on the plate. Move up." in rs.guard(moving), rs.guard(moving)
    assert W._FIELD.findall(said) and "".join(W._FIELD.findall(said)) == said
    rs.update(8, "task", done(three[2:]))
    assert rs.subtask == "put the carrot on the plate" and "[ ] Put" in rs.memory and "[x]" not in rs.memory, rs.memory
    assert rs.guard(done(three[2:])) == done(three[2:])
    rs.update(16, "task", done(three[2:]))
    assert rs.subtask == RF.DONE_SUBTASK and "[x] Put" in rs.memory
    # not in a row: held back again
    rs = W.Reasoner()
    for f, t in ((0, work(three[2:], 0)), (8, done(three[2:])), (16, work(three[2:], 0)), (24, done(three[2:]))):
        rs.update(f, "task", t)
    assert rs.subtask == "put the carrot on the plate" and "[x]" not in rs.memory
    # a plan of three: held back at its first step and at the second, taken at the last
    for n, taken in ((0, False), (1, False), (2, True)):
        rs = W.Reasoner()
        rs.update(0, "task", work(three, n))
        rs.update(8, "task", done(three))
        assert (rs.subtask == RF.DONE_SUBTASK) == taken, (n, rs.subtask)
        assert W._BOX.findall(rs.memory) == [("x" if taken or k < n else " ", x) for k, x in enumerate(three)], (n, rs.memory)
        assert taken or rs.subtask == three[n].lower().rstrip(".")
    # the very first call, and text with no plan or cut short: no crash, no claim left
    for t in (done(three), "<think>The task is complete.</think>", f"<subtask>{RF.DONE_SUBTASK}</subtask>", "", None):
        rs = W.Reasoner()
        assert t is None or not rs.over(rs.guard(t)), t
        rs.update(0, "task", t)
        assert rs.subtask != RF.DONE_SUBTASK
    # through act: the actions read the guarded text, the caller gets the model's
    m = wake(build())
    src = source()
    p = prompter()
    S = dict(m.v2.s)
    raw = dict(src.get(40), value=None)
    noise = torch.randn(1, V.CHUNK, 32, generator=torch.Generator().manual_seed(0))
    text = done(three[2:])
    old = W.decode
    W.decode = lambda *a, **k: p.ids(text)
    try:
        res = {}
        for name, g in (("raw", None), ("guard", W.Reasoner().guard), ("own", lambda t: t)):
            r = dict(role="task", memory_in=None, **({"guard": g} if g else {}))
            res[name] = W.act(m, p, dict(raw, reason=r), S, mode="on", q=1.0, noise=noise, steps=4)
    finally:
        W.decode = old
    assert res["guard"][1] == res["raw"][1] == text, res["guard"][1]
    assert torch.equal(res["raw"][0], res["own"][0]) and float((res["raw"][0] - res["guard"][0]).abs().max()) > 1e-5


def test_serve_v2():
    """sim_server.py with a run-v2 checkpoint: the sample it builds from the client's frame, past
    frames and raw state is the training sample's (the state as BridgeV2Source normalises it; the
    chunk is v2.act's for the same noise, at q = 1 by default); value-guided Best-of-N returns the
    chunk with the highest score and its first candidate is the N = 1 chunk; guidance at scale 1 is
    no guidance; the reasoning state follows P13's cadence and carries the written memory; over
    HTTP, sim_client's request with its frame buffer gives the same chunk. A v1 checkpoint refuses
    the v2 flags, has no "v2" in /info and needs no past frames."""
    import threading
    from http.server import HTTPServer
    from types import SimpleNamespace as SimpleNS
    import sim_server as SS
    from loader import BridgeFrames
    m = wake(build())
    tmp = Path(tempfile.mkdtemp(prefix="opi-serve-"))
    try:
        path = tmp / "final.pt"
        args = dict(lm=LM, stage="2b", tiny=True, **{k: v for k, v in SS.RANDOM_V2.items()})
        torch.save(dict(model=m.state_dict(), args=args, step=7), path)
        pol = _policy(path)
        assert pol.v2 is not None and pol.info["v2"]["quality"] == 0.0 and pol.info["v2"]["best_of"] == 1
        src = source()
        rawf = BridgeFrames("train", root=DATA, normalise=False)
        sm = pol.vla
        S = dict(sm.v2.s)
        g = np.random.default_rng(0)
        worst = 0.0
        for i in (3, 40, 90):
            x = src.get(i)
            nz = g.standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32)
            out = pol.act_v2(x["image"], rawf[i]["state"], x["instruction"], nz, x["past_images"], x["past_valid"], "e", 0)
            assert np.allclose(out["state_norm"], x["state"], atol=1e-6)
            # at run time every step of the chunk is real (a training sample near its episode's end hides the last ones)
            full = dict(x, reason=None, value=None, action_mask=np.ones(V.CHUNK, bool))
            want, _ = W.act(sm, pol.p, full, S, mode="off", q=0.0, noise=pol.noises(nz)[:1], steps=4)
            worst = max(worst, float(np.abs(out["chunk_norm"] - want[:, :V.ACT_DIM].numpy()).max()))
            assert out["best"] == 0 and len(out["scores"]) == 1
        assert worst < 1e-5, worst
        # Best-of-N
        x = src.get(40)
        nz = g.standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32)
        one = pol.act_v2(x["image"], rawf[40]["state"], x["instruction"], nz, x["past_images"], x["past_valid"])
        pol4 = _policy(path, best_of=4)
        four = pol4.act_v2(x["image"], rawf[40]["state"], x["instruction"], nz, x["past_images"], x["past_valid"])
        assert len(four["scores"]) == 4 and four["best"] == int(np.argmax(four["scores"]))
        raw = dict(x, reason=None, value=None)
        plan = W.act_plan(pol4.vla, pol4.p, raw, S, q=0.0, noise=pol4.noises(nz), steps=4)
        assert np.allclose(plan["chunks"][0][:, :7].numpy(), one["chunk_norm"], atol=1e-5)
        assert np.allclose(plan["chunks"][four["best"]][:, :7].numpy(), four["chunk_norm"], atol=1e-5)
        assert float(plan["chunks"].std(0).mean()) > 1e-3          # the candidates differ
        assert torch.allclose(W.pick_score(torch.zeros(2, W.N_BINS), "mean"), W.pick_score(torch.zeros(2, W.N_BINS), "mean"))
        sharp = torch.full((1, W.N_BINS), -30.0)
        sharp[0, 150] = 30.0
        assert abs(float(W.pick_score(sharp, "q25")[0]) - float(W.atoms(n=W.N_BINS)[150])) < 1e-6
        # guidance
        g1 = W.act_plan(sm, pol.p, raw, S, q=0.0, noise=pol.noises(nz)[:1], steps=4, cfg=1.0)
        g3 = W.act_plan(sm, pol.p, raw, S, q=0.0, noise=pol.noises(nz)[:1], steps=4, cfg=3.0)
        assert torch.allclose(g1["actions"][:, :7], torch.from_numpy(one["chunk_norm"]), atol=1e-5)
        assert float((g3["actions"] - g1["actions"]).abs().max()) > 1e-4
        # the reasoning state
        rs = W.Reasoner()
        roles = []
        for st in (0, 4, 8, 12, 16):
            r = rs.reason(st)
            roles.append(r["role"])
            rs.update(st, r["role"], "<effort>low</effort>\n<think>t</think>\n<subtask>pick up the carrot</subtask>\n"
                                     f"<memory>\nstep {st}\n</memory>\n<motion>m</motion>\n")
        assert roles == ["task", "motion", "task", "motion", "task"], roles
        assert rs.memory == "<memory>\nstep 16\n</memory>" and rs.subtask == "pick up the carrot"
        assert rs.reason(20) == dict(role="motion", memory_in=rs.memory, latest_subtask="pick up the carrot")
        polr = _policy(path, reasoning="on")
        polr.act_v2(x["image"], rawf[40]["state"], x["instruction"], nz, x["past_images"], x["past_valid"], "ep1", 0)
        r1 = polr.act_v2(x["image"], rawf[40]["state"], x["instruction"], nz, x["past_images"], x["past_valid"], "ep1", 4)
        assert str(r1["role"]) == "motion" and polr.episodes["ep1"].last_task == 0
        # the client's frame buffer and the HTTP round trip
        C = _client_module()
        small = [np.full((256, 256, 3), k, np.uint8) for k in range(12)]
        past, valid = C.past_frames(small, 5.0, W.PAST_SECONDS)
        assert valid.tolist() == [False, False, False, True, True] and past[3, 0, 0, 0] == 1 and past[4, 0, 0, 0] == 6
        assert not past[:3].any()
        assert C.v2_tag(pol.info["v2"]) == "-q0" and C.v2_tag(pol4.info["v2"]) == "-q0-bo4"
        srv = HTTPServer(("127.0.0.1", 0), SS.make_handler(pol))
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        rp = SimpleNS(conn=None)
        try:
            rp = C.RemotePolicy(f"http://127.0.0.1:{srv.server_address[1]}", 5)
            assert rp.v2 and rp.v2["past_seconds"] == list(W.PAST_SECONDS)
            cn, craw, _ = rp.act(x["image"], rawf[40]["state"], x["instruction"], nz,
                                 dict(past_images=x["past_images"], past_valid=x["past_valid"], episode="e", step=0))
            assert np.allclose(cn, one["chunk_norm"], atol=1e-6) and "scores" in rp.extra
            try:
                rp.act(x["image"], rawf[40]["state"], x["instruction"], nz)       # a v1 request to a v2 server
                raise AssertionError("a v2 server took a call without past frames")
            except RuntimeError as e:
                assert "past_images" in str(e)
        finally:
            if rp.conn is not None:          # the server is single-threaded: it waits on a kept-open connection
                rp.conn.close()
            srv.shutdown()
        # v1: refuses the flags, serves as before
        v1 = V.build(LM, "2b", weights="random", tiny=True, seed=0)
        p1 = tmp / "v1.pt"
        torch.save(dict(model=v1.state_dict(), args=dict(lm=LM, stage="2b", tiny=True), step=0), p1)
        pv1 = _policy(p1)
        assert pv1.v2 is None and "v2" not in pv1.info
        for kw in (dict(best_of=4), dict(quality=0.5), dict(reasoning="on"), dict(cfg_scale=2.0)):
            try:
                _policy(p1, **kw)
                raise AssertionError(f"v1 took {kw}")
            except SystemExit as e:
                assert "run-v2" in str(e)
        o = pv1.act(x["image"], rawf[40]["state"], x["instruction"], nz)
        assert o["chunk_norm"].shape == (V.CHUNK, V.ACT_DIM) and "text" not in o
        return dict(parity_max_diff=worst, best_of_4=int(four["best"]), scores=[round(float(v), 4) for v in four["scores"]])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- the wrist camera (V2.md, section 5e) ----------
S_WRIST = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32,
                                    pad_mask=1, wrist=1))
BEFORE_WRIST = "382cdcd"       # v2-upgrades just before the wrist camera (24 Dec 2026)


def wrist_view(i, seed=0):
    """A made-up wrist frame for sample i: uint8 256 x 256 x 3, coarse random blocks unlike the scene."""
    base = np.random.default_rng((seed, int(i))).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    return np.kron(base, np.ones((16, 16, 1), np.uint8))


def with_wrist(r, i, n=1):
    """r with n made-up wrist views: 0, 1, or 2 (a two-arm robot's left and right one)."""
    if int(n) == 2:
        return dict(r, has_wrist=True, wrist_left_image=wrist_view(i, 1), wrist_right_image=wrist_view(i, 2))
    return dict(r, has_wrist=True, wrist_image=wrist_view(i)) if n else dict(r)


class WristSource:
    """A BridgeV2Source whose samples all carry a made-up wrist view, or two (n; the v2 loader's has_wrist and
    wrist_image, or wrist_left_image and wrist_right_image), for the model-side tests."""

    def __init__(self, src, n=1):
        self.src, self.n = src, n

    def __len__(self):
        return len(self.src)

    def get(self, i, draw=None):
        return with_wrist(self.src.get(i, draw), i, self.n)

    def partner(self, i):
        return self.src.partner(i)

    def other_instruction(self, i, draw=0):
        return self.src.other_instruction(i, draw)


def _same(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.equal(torch.as_tensor(a), torch.as_tensor(b))
    return a == b


def test_wrist_off_identical():
    """Gate 1a, no wrist view = the model of before, bit for bit. (1) The wrist settings add no
    weight; a batch without a wrist view gives the same sequences, image tokens and every term of
    Trainer.robot_loss as with the wrist camera off; a sample with a wrist view under settings
    without it is the sample without one. (2) train.py --smoke --recipe v2 (Bridge, no wrist view)
    with --wrist 0 and with --wrist 1 gives the same losses, validation numbers and final weights,
    bit for bit, as the code before the wrist camera ($OPI_WRIST_REF, default BEFORE_WRIST), with the settings whose
    rules changed since (failures in the policy, outcome weights, action negatives, the texts of wrong instructions) the same or off in all three."""
    src = source()
    p = prompter()
    m0, mw = build(S_ALL), build(S_WRIST)
    s0, sw = m0.state_dict(), mw.state_dict()
    assert set(s0) == set(sw) and all(torch.equal(s0[k], sw[k]) for k in s0)
    wake(m0), wake(mw)
    idx = (0, 7, 15, 30, 61)
    raws = [src.get(i) for i in idx]
    b0 = W.collate([W.v2_example(p, r, S_ALL, None) for r in raws])
    bw = W.collate([W.v2_example(p, r, S_WRIST, None) for r in raws])
    assert "wrist_count" not in b0 and not bw["wrist_count"].any() and len(bw["wrist_images"]) == 0
    for k in b0:
        assert _same(b0[k], bw[k]) if not isinstance(b0[k], list) else b0[k] == bw[k], k
    with torch.no_grad():
        f0, i0 = W.image_tokens(m0, b0, False)
        f1, i1 = W.image_tokens(mw, bw, False)
    assert torch.equal(f0, f1) and torch.equal(i0, i1)
    o0 = W.Trainer(m0, S_ALL).robot_loss(b0, torch.Generator().manual_seed(1), step=5000)
    o1 = W.Trainer(mw, S_WRIST).robot_loss(bw, torch.Generator().manual_seed(1), step=5000)
    assert set(o0) == set(o1) and all(_same(o0[k], o1[k]) for k in o0), [k for k in o0 if not _same(o0[k], o1[k])]
    # a wrist view under settings without the wrist camera is ignored
    e0 = W.v2_example(p, raws[1], S_ALL, None)
    e1 = W.v2_example(p, with_wrist(raws[1], 7), S_ALL, None)
    e2 = W.v2_example(p, with_wrist(raws[1], 7, 2), S_ALL, None)
    assert e0["ids"] == e1["ids"] == e2["ids"] and "wrist_images" not in e1 and "wrist_images" not in e2
    # the training runs
    tmp = Path(tempfile.mkdtemp(prefix="opi-wristref-"))
    try:
        ref = tmp / "repo"
        (ref / "stages").mkdir(parents=True)
        arch = subprocess.run(["git", "archive", os.environ.get("OPI_WRIST_REF", BEFORE_WRIST), "stages/02-base-vla"],
                              cwd=V.REPO, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(ref)], input=arch.stdout, check=True)
        for d in ("stages/00-set-the-table", "stages/01-noise-into-motion", "tools"):
            os.symlink(V.REPO / d, ref / d)
        out, text = {}, ["--text-every", "1", "--mix", "2b", "--text-weight", "0.1", "--pack", "0",      # that code's image-text stream, and its padding (--pack rounds differently)
                         "--weight-decay", "0", "--state-clip", "1", "--action-clip", "1", "--value-memory", "1",
                         "--reason-split", "0.5", "0.25", "0.25", "--flow-draws", "1", "--tau-strata", "0"]
        same = ["--fail-policy", "low_q", "--value-fail-share", "0", "--value-sim-fail-share", "0", "--action-negatives", "0", "--wrong-instruction", "0"]
        for which, root, extra in (("ref", ref / "stages" / "02-base-vla", []), ("off", HERE, ["--wrist", "0", "--action-latent", "0", *text]),
                                   ("on", HERE, ["--wrist", "1", "--action-latent", "0", *text])):
            rid = f"wristoff-{which}"
            o, page = tmp / "out" / rid, tmp / "page"
            txt = run(["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "4", "--quality-start", "2",
                       "--run-id", rid, "--out", o, "--page-out", page, "--data-root", DATA, "--val-every", "2"] + same + extra,
                      root=root, OPI_TEST_POINTS_STAY="1", OPI_V2_ACTION_SCALE="range")
            out[which] = (metrics(page, rid), torch.load(o / "final.pt", weights_only=False)["model"])
            if which == "on":
                assert "no held-out sample has a wrist view" in txt, txt[-2000:]
        mr, wr = out["ref"]
        for which in ("off", "on"):
            mn, wn = out[which]
            assert mr == mn, (which, mr, mn)
            assert set(wr) == set(wn) and all(torch.equal(wr[k], wn[k]) for k in wr), which
        return dict(steps=len(mr), weights=len(wr), last=mr[max(mr)])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_wrist_layout():
    """The wrist blocks: "[end] Wrist camera: [start] [n_image] [end] Robot: ..." right after the external frame for a
    one-arm robot, token for token as before the two-arm change; "Left wrist camera: ..." and "Right wrist camera: ..." for
    a two-arm one, each with its own n_image slots, left first whatever the order in the sample, or only the one that is
    there. Nothing else moves. Every view's tokens are the projector's tokens of that frame's own SigLIP features at full
    size, from the one vision call of the batch; the ViT head's features stay the external frame's; the views, and which
    side each is on, change the actions."""
    src = source()
    p = prompter()
    m = wake(build(S_WRIST))
    r = src.get(40)
    e0 = W.v2_example(p, r, S_WRIST, None)
    n_ext = sum(k == V.KIND_IMAGE for k in e0["kind"])
    at = e0["ids"].index(p.end_id)                     # the external frame's end marker
    L_, R_ = wrist_view(40, 1), wrist_view(40, 2)
    one, two = with_wrist(r, 40), with_wrist(r, 40, 2)
    turned = {k: two[k] for k in reversed(list(two))}  # the keys the other way round
    cases = dict(one=(one, [("Wrist camera:", wrist_view(40))]),
                 two=(two, [("Left wrist camera:", L_), ("Right wrist camera:", R_)]),
                 turned=(turned, [("Left wrist camera:", L_), ("Right wrist camera:", R_)]),
                 left=(dict(r, has_wrist=True, wrist_left_image=L_), [("Left wrist camera:", L_)]),
                 right=(dict(r, has_wrist=True, wrist_right_image=R_, wrist_left_image=None), [("Right wrist camera:", R_)]))
    v, sizes = {}, {}
    with torch.no_grad():
        v[None], _ = velocity(m, W.collate([e0]))
    for name, (raw, views) in cases.items():
        e = W.v2_example(p, raw, S_WRIST, None)
        block = []
        for tag, _ in views:
            block += p.ids(tag) + [p.start_id] + [p.pad_id] * p.n_image + [p.end_id]
        assert e["ids"] == e0["ids"][:at + 1] + block + e0["ids"][at + 1:], name
        assert e["kind"][:at + 1] == e0["kind"][:at + 1] and e["kind"][at + 1 + len(block):] == e0["kind"][at + 1:]
        assert sum(k == V.KIND_IMAGE for k in e["kind"]) == n_ext + len(views) * p.n_image
        assert e["vlen"] == e0["vlen"] + len(block) and e["prefix_len"] == e0["prefix_len"] + len(block)
        assert np.array_equal(e["wrist_images"], np.stack([im for _, im in views]))
        b = W.collate([e])
        assert b["wrist_count"].tolist() == [len(views)]
        with torch.no_grad():
            feats, img = W.image_tokens(m, b, False)
            ext = m.vision_features(b["image"], False)
            own = torch.cat([m.projector(m.vision_features(torch.from_numpy(im)[None], False))[0] for _, im in views])
            v[name], _ = velocity(m, b)
        assert feats.shape == ext.shape and torch.allclose(feats, ext, atol=1e-5)
        assert torch.allclose(img[n_ext:], own, atol=1e-5) and img.shape[0] == n_ext + len(own)
        sizes[name] = len(block)
    assert sizes["two"] == sizes["left"] + sizes["right"] and torch.equal(v["two"], v["turned"])
    gap = {k: round(float((x - v[None]).abs().max()), 5) for k, x in v.items() if k}
    assert min(gap.values()) > 1e-4, gap
    with torch.no_grad():                              # the same two pictures on the other sides are another sample
        other, _ = velocity(m, W.collate([W.v2_example(p, dict(two, wrist_left_image=R_, wrist_right_image=L_), S_WRIST, None)]))
    assert float((other - v["two"]).abs().max()) > 1e-4
    # what no robot has is refused: a picture that is not whole, three cameras, a promise without a picture
    for bad in (dict(two, wrist_left_image=L_[:, :128]), dict(two, wrist_image=L_), dict(r, has_wrist=True)):
        try:
            W.v2_example(p, bad, S_WRIST, None)
            raise AssertionError("a bad set of wrist views was taken")
        except ValueError:
            pass
    return dict(block_tokens=sizes, wrist_changes_velocity=gap)


def test_wrist_mixed_batch():
    """Gate 1b: in a micro-batch of two-arm samples (two wrist views), one-arm ones (one), a two-arm one with a dead camera
    and samples without any, every row's velocity, LM state and value logits equal those of the row run alone (the
    combined vision call and the slot order mix nothing between rows); the rows with a view differ from themselves without
    it. head() cuts such a batch to its first samples with their own views, also when the number of views is the number
    of samples."""
    src = source(fps=5)
    p = prompter()
    m = wake(build(S_WRIST))
    idx = (3, 40, 61, 90, 120, 150)
    n = (2, 0, 1, 2, 0, 1)
    raws = [with_wrist(src.get(i), i, w) for i, w in zip(idx, n)]
    raws[5] = dict(src.get(150), has_wrist=True, wrist_right_image=wrist_view(150, 2))
    exs = [W.v2_example(p, r, S_WRIST, None) for r in raws]
    b = W.collate(exs)
    assert b["wrist_count"].tolist() == list(n) and len(b["wrist_images"]) == sum(n) == len(idx)
    for k in range(1, len(idx) + 1):                   # six views for six samples: the first size does not say which it is
        h_, want = W.head(b, k), W.collate(exs[:k])
        assert torch.equal(h_["wrist_images"], want["wrist_images"]) and torch.equal(h_["wrist_count"], want["wrist_count"]), k
        assert torch.equal(h_["past_images"], want["past_images"])
    calls = []
    real = m.vision_features
    m.vision_features = lambda x, t=True: (calls.append(len(x)), real(x, t))[1]
    with torch.no_grad():
        W.image_tokens(m, b, False)
        W.image_tokens(m, W.head(b, 2), False)
    m.vision_features = real
    assert calls == [len(idx) + sum(n), 2 + 2], calls    # one call, however many views
    g = torch.Generator().manual_seed(4)
    noise = torch.randn(len(idx), V.CHUNK, W.D_MAX, generator=g)
    with torch.no_grad():
        v, h = velocity(m, b, noise=noise)
        _, img = W.image_tokens(m, b, False)
        vl, ql, _, _ = W.value_pass(m, b, W.lm_inputs(m, b, img))
        hs = h[b["kind"] == V.KIND_STATE]
        worst = 0.0
        for k, ex in enumerate(exs):
            bk = W.collate([ex])
            vk, hk = velocity(m, bk, noise=noise[k:k + 1])
            _, ik = W.image_tokens(m, bk, False)
            vlk, qlk, _, _ = W.value_pass(m, bk, W.lm_inputs(m, bk, ik))
            for x, y in ((v[k], vk[0]), (hs[k], hk[bk["kind"] == V.KIND_STATE][0]), (vl[k], vlk[0]), (ql[k], qlk[0])):
                worst = max(worst, float((x - y).abs().max() / (y.abs().max() + 1e-6)))
        off = W.collate([W.v2_example(p, dict(r, has_wrist=False), S_WRIST, None) for r in raws])
        assert not off["wrist_count"].any()
        v_off, _ = velocity(m, off, noise=noise)
    assert worst < 1e-4, worst
    d = (v - v_off).abs().flatten(1).max(1).values
    assert all(float(d[k]) > 1e-4 for k in range(len(idx)) if n[k]), d
    assert all(float(d[k]) < 1e-4 for k in range(len(idx)) if not n[k]), d
    return dict(worst_relative_diff=worst, wrist_effect=[round(float(x), 5) for x in d])


def test_wrist_one_lm_pass():
    """A micro-batch of two-arm, one-arm and view-less samples through train.py's fast path (the LM on real tokens end to
    end, --pack; the value expert on the policy pass's keys and values) gives the losses of the plain path."""
    src, p, m = source(fps=5), prompter(), wake(build(S_WRIST))
    idx, n = (3, 40, 61, 90), (2, 0, 1, 2)
    b = W.collate([W.v2_example(p, with_wrist(src.get(i), i, w), S_WRIST, None) for i, w in zip(idx, n)])
    out = {}
    for name, bb in (("plain", b), ("packed", dict(b, **V.host_parts(b)))):
        assert ("lengths" in bb) == (name == "packed")
        out[name] = W.Trainer(m, S_WRIST).robot_loss(bb, torch.Generator().manual_seed(1), step=100)
    assert torch.equal(V.host_parts(b)["host"]["wrist_count"], torch.tensor(n))
    worst = 0.0
    for k, x in out["plain"].items():
        if torch.is_tensor(x) and x.is_floating_point() and x.numel():
            worst = max(worst, float((x - out["packed"][k]).detach().abs().max() / (x.detach().abs().max() + 1e-6)))
    assert worst < 1e-4, worst
    return dict(worst_relative_diff=worst)


def test_wrist_dropout():
    """--wrist-dropout: a share of the training samples with a wrist view lose it (never the external
    view), drawn from its own random stream, so every other draw of the sample (history, reasoning,
    negatives, instruction dropout) is as without wrist dropout; no dropout in validation; the
    train.py flags (0.15 under --recipe v2, 0 outside; --wrist belongs to 2b; a resume with another
    wrist setting is refused)."""
    import train as T
    p = prompter()
    s_drop, gone = dict(S_WRIST, wrist_dropout=0.5), {}
    n = 120
    for views in (1, 2):                                 # a two-arm robot loses both views or none, on the same draws
        ws = WristSource(source(fps=5), views)
        keep = W.V2Samples(ws, p, dict(S_WRIST, wrist_dropout=0.0), seed=3)
        drop = W.V2Samples(ws, p, s_drop, seed=3)
        plain = W.V2Samples(ws.src, p, S_WRIST, seed=3)
        gone[views] = set()
        for k in range(n):
            key = (k * 7 % len(ws), k)
            a, b, c = keep[key], drop[key], plain[key]
            assert len(a["wrist_images"]) == views and a["ids"] != c["ids"]
            if len(b["wrist_images"]):
                assert b["ids"] == a["ids"] and np.array_equal(b["wrist_images"], a["wrist_images"])
            else:
                gone[views].add(k)
                assert b["ids"] == c["ids"] and b["reason_tgt"] == c["reason_tgt"]
            assert np.array_equal(b["image"], a["image"])
        val = W.V2Samples(ws, p, s_drop, train=False)
        assert all(len(val[i]["wrist_images"]) == views for i in range(10))
    assert gone[1] == gone[2]
    share = len(gone[1]) / n
    assert 0.35 < share < 0.65, share
    base = ["--stage", "2b", "--lm", LM, "--smoke"]
    a = T.parse_args(base + ["--recipe", "v2"])
    assert a.wrist == 0 and a.wrist_dropout == 0.15
    assert T.parse_args(base + ["--recipe", "v2", "--wrist", "1"]).wrist == 1
    assert T.parse_args(base + ["--wrist", "1"]).wrist_dropout == 0.0
    s = W.settings_from_args(vars(T.parse_args(base + ["--recipe", "v2", "--wrist", "1"])))
    assert s["wrist"] == 1 and s["wrist_dropout"] == 0.15
    for bad in (["--stage", "2a", "--lm", LM, "--smoke", "--wrist", "1"], base + ["--wrist-dropout", "1.0"]):
        try:
            T.parse_args(bad)
            raise AssertionError(f"took {bad}")
        except SystemExit:
            pass
    # the wrist layout: in every checkpoint of a wrist run; one trained on both views in one picture does not go on here
    on = T.parse_args(base + ["--recipe", "v2", "--wrist", "1"])
    assert on.wrist_layout == W.WRIST_LAYOUT == 2 and not hasattr(a, "wrist_layout")
    T.check_resume_args(on, dict(vars(on)))
    for was in ({k: v for k, v in vars(on).items() if k != "wrist_layout"}, dict(vars(on), wrist_layout=1), dict(vars(on), wrist_layout=3)):
        _refused(lambda: T.check_resume_args(on, was), "wrist layout", "--run-id")
    old = dict(vars(a))
    old.pop("wrist"), old.pop("wrist_dropout")          # a checkpoint from before the wrist camera
    T.check_resume_args(a, old)                          # --wrist 0: resumes
    try:
        T.check_resume_args(T.parse_args(base + ["--recipe", "v2", "--wrist", "1"]), old)
        raise AssertionError("a resume turned the wrist camera on")
    except SystemExit as e:
        assert "wrist" in str(e)
    return dict(dropped_share=round(share, 3))


def test_wrist_views():
    """Gate 2, the view checks (v2.view_report, in v2.validate with the wrist camera on): the
    recorded chunk against the truth, the instruction swapped, and on the samples with a wrist view
    the view on, off and swapped with another episode's, each as a mean absolute change of the
    chunk from the same noise; a model that reads the wrist view moves with it; without the wrist
    camera validate reports no views (the run of before)."""
    import contextlib
    src = source(fps=5)
    p = prompter()
    m = wake(build(S_WRIST))
    idx = (3, 40, 61, 90, 120, 150, 170)
    raws = [with_wrist(src.get(i), i, k % 3 != 1) for k, i in enumerate(idx)]
    res = W.view_report(m, p, S_WRIST, raws, steps=3)
    keys = {"n", "n_wrist", "n_wrist_swap", "n_two_wrists", "swap_norm_mae", "instr_swap_mae", "instr_swap_step0_mae", "instr_swap_val_mae",
            "wrist_on_val_mae", "wrist_off_swap_mae", "wrist_off_swap_step0_mae", "wrist_off_swap_val_mae",
            "wrist_swap_swap_mae", "wrist_swap_swap_step0_mae", "wrist_swap_swap_val_mae"}
    assert set(res) == keys, set(res) ^ keys
    assert res["n"] == 7 and res["n_wrist"] == res["n_wrist_swap"] == 5 and res["n_two_wrists"] == 0
    assert res["wrist_off_swap_mae"] > 1e-4 and res["wrist_swap_swap_mae"] > 1e-4 and res["instr_swap_mae"] > 1e-4, res
    # the same noise: the report is repeatable, and no wrist view gives no wrist checks
    assert W.view_report(m, p, S_WRIST, raws, steps=3) == res
    # one-arm and two-arm samples together: a view is swapped only for one of the same camera, so the prompt stays; the
    # one two-arm sample whose right camera is dead has no partner with its cameras and is left out of the swap
    both = [with_wrist(src.get(i), i, (1, 2, 1, 2, 0, 2)[k]) for k, i in enumerate(idx[:6])]
    both.append(dict(src.get(170), has_wrist=True, wrist_left_image=wrist_view(170, 1)))
    seen, real = [], W.v2_example
    W.v2_example = lambda p_, r, *a, **kw: (seen.append(tuple(W.wrist_views(r))), real(p_, r, *a, **kw))[1]
    try:
        two = W.view_report(m, p, S_WRIST, both, steps=3)
    finally:
        W.v2_example = real
    assert set(two) == keys and (two["n_wrist"], two["n_wrist_swap"], two["n_two_wrists"]) == (6, 5, 3), two
    pair, w1 = ("wrist_left_image", "wrist_right_image"), ("wrist_image",)
    assert seen[-5:] == [w1, pair, w1, pair, pair] and two["wrist_swap_swap_mae"] > 1e-4 and two["wrist_off_swap_mae"] > 1e-4, seen[-5:]
    none = W.view_report(m, p, S_WRIST, [dict(r, has_wrist=False) for r in raws], steps=3)
    assert none["n_wrist"] == 0 and "wrist_off_swap_mae" not in none and "instr_swap_mae" in none, none
    loader = [W.collate([W.v2_example(p, r, S_WRIST, None) for r in raws[:4]])]
    with_v = W.validate(m, S_WRIST, loader, raws, p, "cpu", contextlib.nullcontext(), sample_steps=3, copycat=False)
    assert with_v["views"] == W.view_report(m, p, S_WRIST, raws, steps=3), with_v["views"]
    m0 = wake(build(S_ALL))
    loader0 = [W.collate([W.v2_example(p, r, S_ALL, None) for r in raws[:4]])]
    assert "views" not in W.validate(m0, S_ALL, loader0, raws, p, "cpu", contextlib.nullcontext(), sample_steps=3,
                                     copycat=False)
    return {k: v for k, v in res.items() if k.endswith("_mae") and "step0" not in k}


def test_wrist_loader_run():
    """train.py --smoke --recipe v2 --wrist 1 with the v2 loader (the smoke DROID store has a wrist
    sidecar, Fractal and SO-100 none): the log reports each source's wrist share and the view
    checks; it trains, validates with views, and a stop at step 3 with a resume gives the same
    losses and validation numbers."""
    smoke_data.make_v2_root(DATA)
    ids = ("v2wrist-straight", "v2wrist-resumed")
    page = OUT / "run-page"
    for r in ids:
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(page / "runs" / r, ignore_errors=True)
    base = ["--steps", "6", "--val-every", "3", "--wrist", "1"]
    out = _v2_loader_run(base, ids[0])
    _v2_loader_run(base + ["--stop-at", "3"], ids[1])
    out2 = _v2_loader_run(base, ids[1])
    assert "resumed from step 3" in out2
    line = [x for x in out.splitlines() if x.startswith("v2 wrist views (train)")]
    assert line and "droid " in line[0] and "fractal 0.0%" in line[0], line
    assert "wrist camera: on, dropout 0.15" in out and "| views {" in out
    a, b = metrics(page, ids[0]), metrics(page, ids[1])
    for s_ in range(1, 7):
        assert a[s_] == b[s_], (s_, a[s_], b[s_])
    det = [json.loads(x) for x in open(page / "runs" / ids[0] / "metrics.jsonl") if '"views"' in x]
    assert det, "no view checks logged"
    return dict(wrist_line=line[0][:160], step6=a[6]["loss"])


def two_arm_run(ids, gpus=(1, 1)):
    """train.py --smoke --wrist 1 on a root with two-arm stores, once per id: (its output, its metrics)."""
    root, page = smoke_data.make_two_arm_root(TWO_ARMS), OUT / "run-page"
    out = []
    for rid, g in zip(ids, gpus):
        shutil.rmtree(OUT / rid, ignore_errors=True)
        shutil.rmtree(page / "runs" / rid, ignore_errors=True)
        text = _v2_loader_run(["--steps", "4", "--val-every", "2", "--wrist", "1", "--wrist-dropout", "0", "--text-ratio", "0.25", "--pack", "1",
                               "--balance-ranks", "1", "--data-root", root, "--allow-stitched-wrists"], rid, gpus=g,
                              OPI_V2_MIX="yam_abc=0.4,fineart=0.2,droid=0.3,fractal=0.1")
        out.append((text, metrics(page, rid)))
    return out


def test_two_wrist_run():
    """train.py --smoke --recipe v2 --wrist 1 with two-arm stores beside one-arm ones, --pack and --balance-ranks on: it
    trains and validates on batches with two, one and no wrist view; the start-up log says which share of the draws has
    two views and warns, with the numbers, of the store whose views still come out of the old stitched picture. Without
    --allow-stitched-wrists the run does not start; the checkpoint names its wrist layout."""
    ((out, m),) = two_arm_run(("v2two",))
    assert "WARNING --allow-stitched-wrists" in out
    assert torch.load(OUT / "v2two" / "ckpt" / "latest.pt", weights_only=False, map_location="cpu")["args"]["wrist_layout"] == W.WRIST_LAYOUT
    _fresh("v2two-no")
    mix = dict(OPI_V2_MIX="yam_abc=0.4,fineart=0.2,droid=0.3,fractal=0.1")
    no = _smoke_fail(["--steps", "2", "--wrist", "1", "--data-root", TWO_ARMS], "v2two-no", **mix)
    assert "fineart: 100.0% of its samples" in no and "To train on half-width wrist views on purpose: --allow-stitched-wrists" in no, no[-2000:]
    assert not (OUT / "v2two-no" / "ckpt").exists() and "== step" not in no
    assert "stitched" not in _v2_loader_run(["--steps", "1", "--val-every", "0", "--data-root", TWO_ARMS], "v2two-no", **mix)      # without the camera: nothing to refuse
    # --hide-stitched-wrists: it starts without that flag, fineart without a wrist view and yam_abc's pairs as they are
    _fresh("v2two-hide")
    hide = _v2_loader_run(["--steps", "1", "--val-every", "0", "--wrist", "1", "--hide-stitched-wrists", "--data-root", TWO_ARMS], "v2two-hide", **mix)
    assert "hidden, so without a wrist view there: fineart (--hide-stitched-wrists)" in hide and "OLD STITCHED" not in hide, hide[-3000:]
    had = next(x for x in hide.splitlines() if x.startswith("v2 wrist views (train)") and "of rows" in x)
    assert "yam_abc 75.0% of rows (left and right: 50.0%)" in had and "fineart 0.0% of rows" in had, had
    args_ = torch.load(OUT / "v2two-hide" / "ckpt" / "latest.pt", weights_only=False, map_location="cpu")["args"]
    assert args_["hide_stitched_wrists"] is True and args_["load_record"]["hide_stitched_wrists"] is True
    line = next(x for x in out.splitlines() if x.startswith("v2 wrist views (train)") and "of rows" in x)
    assert "yam_abc 75.0% of rows (left and right: 50.0%)" in line and "fineart 100.0% of rows (left and right: 100.0%)" in line, line
    assert "fractal 0.0% of rows" in line and "with two views" in line, line
    assert "WARNING 20.0% of all draws take their two wrist views from an OLD STITCHED picture" in out, out[-3000:]
    assert "  fineart: 100.0% of its samples (1 shards), 20.0% of all draws" in out and "  yam_abc:" not in out
    view = next(x for x in out.splitlines() if x.startswith("wrist camera: on"))
    assert re.search(r"\([1-9]\d* with a left and a right one\)", view), view
    losses = {k: x["loss"] for k, x in m.items() if "loss" in x}
    assert set(losses) == {1, 2, 3, 4} and all(np.isfinite(v) for x in losses.values() for v in x.values()), m
    return dict(line=line[:200], view=view[-90:])


def test_mix_cache():
    """OPI_V2_MIX_CACHE (stages/06-v2-data/mix_cache.py): the mix read back from the file gives the samples, partners,
    shares and cool-down of the mix as built, holds no file handle and this run's own live objects; another
    setting or a changed store has another name; train.py builds one file per split, then only loads them, with the
    same losses as without the cache, stopped and resumed too; two processes of one run share the build."""
    import types
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import mix_cache as MC
    smoke_data.make_v2_root(DATA)
    tmp = Path(tempfile.mkdtemp(prefix="opi-mixcache-"))
    env = dict(OPI_V2_MIX_CACHE=str(tmp / "c"))
    keep = {k: os.environ.get(k) for k in ("OPI_V2_LABELS", *NO_FILTERS)}
    os.environ.update(NO_FILTERS, OPI_V2_LABELS="off")
    try:
        import v2_frames as VF
        from batches import ImageAug
        aug = ImageAug(seed=0)
        a = types.SimpleNamespace(data_root=str(DATA), video_all=1, pad_mask=1, reasoning=0, wrist=1, latent_stats="bridge")
        from latents import LatentCache
        from common import Paths
        live = dict(fast=None, augment=aug, latents=LatentCache(paths=Paths(DATA)))
        mix = VF.build_mix("train", a, None, aug, live["latents"], weights=VF.DEFAULT_MIX)
        mix.get(0, 0)                                   # opens files: their handles must not travel
        MC.save(tmp / "one.mix", mix, live, "said")
        got, said = MC.load(tmp / "one.mix", live)
        assert said == "said" and len(got) == len(mix) and got.names == mix.names and got.share == mix.share
        assert got.drift() == mix.drift() and got.cooldown().share == mix.cooldown().share
        for s_ in got.sets:
            st = getattr(s_.f, "store", None)
            assert st._fds == {} and st._pid is None and s_.augment is aug and s_.latents is live["latents"]
        for n, i in enumerate(np.random.default_rng(0).integers(0, len(mix), 40).tolist()):
            assert mix.partner(i) == got.partner(i) and mix.other_instruction(i, n) == got.other_instruction(i, n)
            x, y = mix.get(i, n), got.get(i, n)
            assert x.keys() == y.keys()
            for k in x:
                assert np.array_equal(x[k], y[k]) if isinstance(x[k], np.ndarray) else x[k] == y[k], k
        root = VF.store_root(a)
        name = MC.fingerprint("train", a, root)
        assert name == MC.fingerprint("train", a, root) != MC.fingerprint("val", a, root)
        assert name != MC.fingerprint("train", types.SimpleNamespace(**{**vars(a), "wrist": 0}), root)
        f = root / "droid" / "meta" / "info.json"
        was = f.stat()
        os.utime(f, (was.st_atime, was.st_mtime + 10))
        assert name != MC.fingerprint("train", a, root)
        os.utime(f, (was.st_atime, was.st_mtime))
        links = tmp / "links" / "datasets"                # a root of links to the same files has the same name
        for d in ("v2", "bridge_jpeg"):
            (links / d).mkdir(parents=True)
            for p in (DATA / "datasets" / d).iterdir():
                (links / d / p.name).symlink_to(p)
        whole = lambda r: list(MC._files(r, ("bridge_jpeg/meta/*", "bridge_jpeg/*/*.parquet", "v2/*/meta/*", "v2/*/data/*.parquet")))
        assert whole(links) == whole(DATA / "datasets") and any("bridge_jpeg/data" in x for x in whole(links))
        os.environ["OPI_V2_IDLE"] = "0.5"
        assert name != MC.fingerprint("train", a, root)
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    ids = ("v2mixc-none", "v2mixc-built", "v2mixc-loaded", "v2mixc-two")
    page = OUT / "run-page"
    for r in ids:
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(page / "runs" / r, ignore_errors=True)
    base = ["--steps", "4", "--val-every", "2", "--wrist", "1"]
    none = _v2_loader_run(base, ids[0])
    built = _v2_loader_run(base, ids[1], **env)
    _v2_loader_run(base + ["--stop-at", "2"], ids[2], **env)
    loaded = _v2_loader_run(base, ids[2], **env)
    assert "mix cache" not in none and built.count("): built in") == 2 and loaded.count(" loaded in ") == 2 and "): built in" not in loaded
    assert len(list((tmp / "c").glob("*.mix"))) == 2
    line = lambda o: [x for x in o.splitlines() if x.startswith("v2 robot mix (train)")]
    assert line(none) == line(built) == line(loaded)
    a_, b_, c_ = (metrics(page, r) for r in ids[:3])
    for s_ in range(1, 5):
        assert a_[s_] == b_[s_] == c_[s_], s_
    shutil.rmtree(tmp / "c")
    two = _v2_loader_run(["--steps", "2", "--val-every", "0", "--wrist", "1"], ids[3], gpus=2, **env)
    assert two.count("v2 mix cache (") >= 2 and len(list((tmp / "c").glob("*.mix"))) == 2
    shutil.rmtree(tmp, ignore_errors=True)
    return dict(samples_compared=40)


def test_mismatched_everywhere():
    """An episode whose instruction the reasoning labeller saw not to match its video gives no draw of any kind (action,
    video, value, reasoning, partner, another sample's wrong instruction) from Bridge or a v2 store, also without
    --reasoning; the other episodes keep every row; the mix's hash and the cache file's name change with the flag."""
    import contextlib
    import io
    import types
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import mix_cache as MC
    import v2_frames as F
    import test_v2_fixes as TF
    from common import Paths
    from latents import LatentCache
    smoke_data.make_v2_root(DATA)
    tmp = Path(tempfile.mkdtemp(prefix="opi-mismatch-"))
    env = {"OPI_V2_LABELS": "off", "OPI_V2_FAILURES": "off", **NO_FILTERS, "OPI_V2_REASON_DIR": str(tmp)}
    old = {k: os.environ.get(k) for k in env}
    asks, left = F._reason_ends().ASKS, F._reason_ends().NO_REASONING
    was, asks["fractal"], why = asks["fractal"], ("test",), left.pop("fractal", None)            # as if Fractal were switched on, with labels that count
    os.environ.update(env)
    try:
        ep = pq.read_table(DATA / "datasets" / "bridge_jpeg" / "meta" / "episode_table.parquet").to_pylist()
        ep = [r for r in ep if r["split"] == "train" and r["has_instruction"]][:4]
        fractal = [r for r in pq.read_table(DATA / "datasets" / "v2" / "fractal" / "meta" / "episodes.parquet").to_pylist() if r["split"] == "train"]
        files = dict(bridge=tmp / "bridge.parquet", fractal=tmp / "fractal" / "label-off" / "reasoning.parquet")
        files["fractal"].parent.mkdir(parents=True)

        def label(bad_bridge, bad_fractal, marked=True):
            for name, eps, bad in (("bridge", [(r["episode_index"], r["length"], r["instruction"]) for r in ep], bad_bridge),
                                   ("fractal", [(r["episode"], r["n_rows"], r["instruction"]) for r in fractal], bad_fractal)):
                rows = [dict(r, instruction_matches_video=e not in bad) for e, n, text in eps for r in TF.reason_rows({e: n}, 1, 2, text)]
                pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata({b"open-pi request": b"test"} if marked else None), files[name])

        def mix(reasoning, split="train"):
            a = types.SimpleNamespace(data_root=str(DATA), video_all=1, reasoning=reasoning, reasoning_parquet=str(files["bridge"]))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                m = F.build_mix(split, a, latents=LatentCache(paths=Paths(DATA)))
            return m, out.getvalue(), MC.fingerprint(split, a, F.store_root(a))
        label((), ())
        whole = {k: mix(k) for k in (0, 1)}
        said = [x for x in whole[1][1].splitlines() if "does not match" in x]            # Fractal is looked through for reason_look.FOUND, which this store does not have
        assert all(": 0 episodes (0 frames)" in x for x in said), said
        b, d = ep[1], fractal[0]
        label((b["episode_index"],), (d["episode"],))
        gone = dict(bridge=(b["episode_index"], b["length"]), fractal=(d["episode"], d["n_rows"]))
        for k in (0, 1):
            (m, said, name), (m0, _, name0) = mix(k), whole[k]
            assert name != name0 and m.contents()["hash"] != m0.contents()["hash"]
            assert set(m.names) == set(m0.names) and any(x.endswith("+reason") for x in m.names) == bool(k), m.names
            for n, s, s0 in zip(m.names, m.sets, m0.sets):
                e, rows = gone.get(n.removesuffix("+reason"), (None, 0))
                got, had = np.asarray(s.f.ep), np.asarray(s0.f.ep)
                assert np.array_equal(got, had[had != e] if e is not None else had) and len(had) - len(got) == rows, n
                assert e is None or e in had
                assert len(s0) - len(s) == rows, (n, len(s0), len(s))
            for n, (e, rows) in gone.items():
                assert f"{n} (train): 1 episodes ({rows:,} frames) left out, their instruction does not match" in said, said
        assert "bridge (val): 0 episodes (0 frames) left out" in mix(0, "val")[1]
        # Fractal's labels of an older request give no reasoning, and the episode whose instruction does not fit stays out
        label((b["episode_index"],), (d["episode"],), marked=False)
        m, said, _ = mix(1)
        assert "fractal+reason" not in m.names and "bridge+reason" in m.names and "WARNING no labels for fractal" in said and "older request" in said, m.names
        assert d["episode"] not in np.asarray(m.sets[m.names.index("fractal")].f.ep)
        label((b["episode_index"],), (d["episode"],))
        # an episode that ends before its task is done keeps its rows and its policy targets, and gives no value data
        t = pq.read_table(files["bridge"]).to_pylist()
        pq.write_table(pa.Table.from_pylist([dict(r, task_done_at_end=r["episode_index"] != ep[2]["episode_index"]) for r in t]), files["bridge"])
        m, said, _ = mix(1)
        src = m.sets[m.names.index("bridge")]
        i = {e: int(np.flatnonzero(np.asarray(src.f.ep) == e)[0]) for e in (ep[2]["episode_index"], ep[3]["episode_index"])}
        a, b2 = (src.get(i[ep[k]["episode_index"]]) for k in (2, 3))
        assert a["value"] is None and a["action_mask"].any() and W.is_demonstration(a) and b2["value"]["success"] is True
        assert "1 episodes end before their task is done" in said and len(src) == len(whole[1][0].sets[whole[1][0].names.index("bridge")]) - b["length"], said
        # each file alone names another cache, at the same size and time too
        names = {mix(1)[2]}
        for bb, dd in (((), (d["episode"],)), ((b["episode_index"],), ())):
            label(bb, dd)
            for p in files.values():
                os.utime(p, (1e9, 1e9))
            names.add(mix(1)[2])
        assert len(names) == 3
        # the cleaned (public) tables: no rows of those episodes, mismatched.json beside names them, and the same episodes leave
        label((b["episode_index"],), (d["episode"],))
        want = {k: {n: np.asarray(s.f.ep) for n, s in zip(mix(k)[0].names, mix(k)[0].sets)} for k in (0, 1)}
        for (n, p), (e, text) in zip(files.items(), ((b["episode_index"], b["instruction"]), (d["episode"], d["instruction"]))):
            t = pq.read_table(p)
            pq.write_table(t.filter(pc.not_equal(t["episode_index"], e)), p)
            p.with_name("mismatched.json").write_text(json.dumps({str(e): text}))
        for k in (0, 1):
            m = mix(k)[0]
            assert set(m.names) == set(want[k]) and all(np.array_equal(s.f.ep, want[k][n]) for n, s in zip(m.names, m.sets))
        name = mix(1)[2]
        files["fractal"].with_name("mismatched.json").unlink()
        assert mix(1)[2] != name and d["episode"] in np.asarray(mix(0)[0].sets[mix(0)[0].names.index("fractal")].f.ep)
    finally:
        asks["fractal"] = was
        left.update(dict(fractal=why) if why else {})
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    return {n: r for n, (_, r) in gone.items()}


def test_v1_reads_no_drops():
    """Run v1's records (v2.load_reasoning, reason_at) are the same with a dropped_steps.json beside its labels, and hold every keyframe."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    tmp = Path(tempfile.mkdtemp(prefix="opi-v1-drops-"))
    try:
        rows, p = TF.reason_rows({0: 40}), tmp / "reasoning.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        was = W.load_reasoning(p)
        (tmp / "dropped_steps.json").write_text(json.dumps({"0": {"16": {"kind": "x", "says": "think 0/16"}, "24": {"kind": "x"}}}))
        now = W.load_reasoning(p)
        assert now == was and [r["frame"] for r in now] == [r["frame"] for r in rows] and not any("until" in r for r in now)
        a, b = (W.index_reasoning(x)[0] for x in (was, now))
        assert [W.reason_at(a, j) for j in range(40)] == [W.reason_at(b, j) for j in range(40)] and W.reason_at(b, 16)["think"] == "think 0/16"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_v1_keeps_its_gripper_points():
    """Run v1's Bridge labels (v2.load_reasoning) hold the gripper points of grip_frozen.csv and grip_camera.csv as before; run v2's loader
    takes them out. On an episode and a frame that the real lists name."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import v2_frames as F
    (e, spans), *_ = sorted(W.RE.bridge_grip().items())
    f, said = spans[0][0], "The open gripper (90, 930) is above the table. Goal: go down."
    row = lambda frame: dict(episode_index=e, frame=frame, is_task=False, memory_in=None, effort=None, think=None, subtask=None, memory_out=None, motion=said,
                             latest_subtask="go down", instruction="go down", gripper=[90, 930], points=json.dumps(dict(think=[], motion=[["gripper", [90, 930]]])))
    tmp = Path(tempfile.mkdtemp(prefix="opi-v1-grip-"))
    try:
        p, rows = tmp / "reasoning.parquet", [row(f), row(max(b for _, b in spans) + 1)]
        pq.write_table(pa.Table.from_pylist(rows), p)
        v1, now = W.load_reasoning(p), F.load_reasoning(p)
        assert v1 == [{k: r[k] for k in v1[0]} for r in rows]
        assert [r["motion"] for r in now] == ["The open gripper is above the table. Goal: go down.", said]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_serve_wrist():
    """sim_server.py with a wrist checkpoint: a call with wrist_image gives v2.act's chunk for the
    sample with the wrist block (not centre-cropped), a call without it the chunk without the block;
    a checkpoint without the wrist camera refuses wrist_image; over HTTP the image reaches the
    model. --robot so100 with --robot-store: the store's normalisation (state as the v2 loader
    gives it, the chunk back in the store's units), its used slots and horizon, the tag in the
    prompt; a robot other than the WidowX without a store is refused."""
    from unittest import mock
    import contextlib
    import io as _io
    import http.client
    import threading
    from http.server import HTTPServer
    import sim_server as SS
    from loader import BridgeFrames
    m = wake(build(S_WRIST))
    tmp = Path(tempfile.mkdtemp(prefix="opi-servew-"))
    try:
        path = tmp / "final.pt"
        args = dict(lm=LM, stage="2b", tiny=True, **SS.RANDOM_V2, wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT)
        old = tmp / "old.pt"                 # trained when a two-arm robot's views shared one picture: not for this code
        for was in ({k: v for k, v in args.items() if k != "wrist_layout"}, dict(args, wrist_layout=1)):
            torch.save(dict(model=m.state_dict(), args=was, step=7), old)
            _refused(lambda: _policy(old), "wrist layout 1", "the code that trained it")
        torch.save(dict(model=m.state_dict(), args=args, step=7), path)
        pol = _policy(path, center_crop=0.9)
        assert pol.info["v2"]["wrist"] and pol.info["v2"]["embodiment"] == "widowx"
        src = source()
        rawf = BridgeFrames("train", root=DATA, normalise=False)
        sm = pol.vla
        S = dict(sm.v2.s)
        assert S["wrist"] == 1
        x = src.get(40)
        nz = np.random.default_rng(0).standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32)
        wimg = wrist_view(40)
        out_w = pol.act_v2(x["image"], rawf[40]["state"], x["instruction"], nz, x["past_images"], x["past_valid"],
                           "e", 0, wimg)
        out_n = pol.act_v2(x["image"], rawf[40]["state"], x["instruction"], nz, x["past_images"], x["past_valid"], "e", 0)
        crop = dict(x, image=SS.center_crop(x["image"], 0.9),
                    past_images=np.stack([SS.center_crop(f, 0.9) for f in x["past_images"]]),
                    reason=None, value=None, action_mask=np.ones(V.CHUNK, bool))
        want_w, _ = W.act(sm, pol.p, dict(crop, has_wrist=True, wrist_image=wimg), S, q=0.0, noise=pol.noises(nz)[:1], steps=4)
        want_n, _ = W.act(sm, pol.p, crop, S, q=0.0, noise=pol.noises(nz)[:1], steps=4)
        dw = float(np.abs(out_w["chunk_norm"] - want_w[:, :V.ACT_DIM].numpy()).max())
        dn = float(np.abs(out_n["chunk_norm"] - want_n[:, :V.ACT_DIM].numpy()).max())
        assert dw < 1e-5 and dn < 1e-5, (dw, dn)
        assert bool(out_w["wrist"]) and not bool(out_n["wrist"])
        assert float(np.abs(out_w["chunk_norm"] - out_n["chunk_norm"]).max()) > 1e-4
        # a two-arm robot's two cameras, or the one that works: the training sample's sequence and chunk
        call = lambda pol_, **kw: pol_.act_v2(x["image"], rawf[40]["state"], x["instruction"], nz, x["past_images"], x["past_valid"], "e", 0, **kw)
        pair = dict(wrist_left_image=wrist_view(40, 1), wrist_right_image=wrist_view(40, 2))
        outs = {}
        for one_arm in (dict(wrist_left_image=wimg), pair):        # the WidowX has one wrist camera at most
            try:
                call(pol, **one_arm)
                raise AssertionError("a one-arm robot took a left or right wrist view")
            except ValueError as e:
                assert "one wrist camera" in str(e), e
        pol.two_wrists = True                 # as a two-arm store sets it (below)
        try:
            call(pol, wrist_image=wimg)
            raise AssertionError("a two-arm robot took a single wrist picture")
        except ValueError as e:
            assert "two wrist cameras" in str(e), e
        for name, views in (("both", pair), ("left", dict(wrist_left_image=pair["wrist_left_image"])), ("right", dict(wrist_right_image=pair["wrist_right_image"]))):
            outs[name] = call(pol, **views)
            want, _ = W.act(sm, pol.p, dict(crop, has_wrist=True, **views), S, q=0.0, noise=pol.noises(nz)[:1], steps=4)
            dw = max(dw, float(np.abs(outs[name]["chunk_norm"] - want[:, :V.ACT_DIM].numpy()).max()))
            assert dw < 1e-5 and bool(outs[name]["wrist"]), (name, dw)
        chunks = [o["chunk_norm"] for o in (out_w, out_n, *outs.values())]
        assert all(float(np.abs(a - b).max()) > 1e-4 for k, a in enumerate(chunks) for b in chunks[:k])
        for bad in (dict(wrist_image=wimg[:128]), dict(wrist_image=wimg.astype(np.float32)), dict(wrist_left_image=wimg[:, :128]),
                    dict(wrist_image=wimg, wrist_left_image=wimg)):
            try:
                call(pol, **bad)
                raise AssertionError("a bad wrist image was taken")
            except ValueError:
                pass
        pol.two_wrists = False
        # over HTTP
        srv = HTTPServer(("127.0.0.1", 0), SS.make_handler(pol))
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            for views, want in ((dict(wrist_image=wimg), out_w), (pair, outs["both"]), ({}, out_n)):
                pol.two_wrists = views is pair
                buf = _io.BytesIO()
                np.savez(buf, image=x["image"], state=rawf[40]["state"], instruction=np.array(x["instruction"]), noise=nz,
                         past_images=x["past_images"], past_valid=x["past_valid"], episode=np.array("e"), step=np.int32(0), **views)
                c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=60)
                c.request("POST", "/act", body=buf.getvalue(), headers={"Content-Length": str(len(buf.getvalue()))})
                r = c.getresponse()
                z = np.load(_io.BytesIO(r.read()))
                c.close()
                assert r.status == 200 and bool(z["wrist"]) == bool(views) and np.allclose(z["chunk_norm"], want["chunk_norm"], atol=1e-6)
        finally:
            srv.shutdown()
        # a checkpoint without the wrist camera refuses the image
        m0 = wake(build())
        p0 = tmp / "nowrist.pt"
        torch.save(dict(model=m0.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **SS.RANDOM_V2), step=0), p0)
        pol0 = _policy(p0)
        assert not pol0.info["v2"]["wrist"]
        for views in (dict(wrist_image=wimg), pair):
            try:
                call(pol0, **views)
                raise AssertionError("a checkpoint without the wrist camera took a wrist image")
            except ValueError as e:
                assert "without the wrist camera" in str(e)
        # another robot: the SO-100 smoke store's normalisation
        smoke_data.make_v2_root(DATA)
        sys.path.insert(0, str(smoke_data.V2_DATA))
        import v2_frames as VF
        store = DATA / "datasets" / "v2" / "so100_v1"
        with contextlib.redirect_stdout(_io.StringIO()), mock.patch.dict(os.environ, NO_FILTERS):      # absolute, as this checkpoint
            fr = VF.V2Frames("so100_v1", "train", root=store.parent)
        key = "so100_v1/smoke/one"
        ps = _policy(path, robot="so100", robot_store=str(store), stats_key=key, so100_calib="off")
        v = ps.info["v2"]
        assert v["embodiment"] == "so100" and v["stats_key"] == key and v["horizon"] == fr.horizon
        assert v["dim_mask"] == fr.dim_mask.tolist()
        i = fr.ep_start[next(iter(fr.ep_start))] + 5
        st_raw = fr.state[i]
        o = ps.act_v2(x["image"], st_raw, "pick up the red block", nz, x["past_images"], x["past_valid"], "s", 0, wimg)
        assert np.allclose(o["state_norm"], fr.norm_of[int(fr.ep[i])].state(st_raw), atol=1e-6)
        assert np.allclose(o["chunk_raw"], fr.norm_of[int(fr.ep[i])].action_inverse(o["chunk_norm"]), atol=1e-5)
        ex = W.v2_example(ps.p, dict(crop, embodiment="so100", has_wrist=True, wrist_image=wimg), S, None, mode="none")
        assert ps.p.tok.decode(ex["ids"]).count("Robot: so100") == 1
        # a two-arm store: the policy knows from it that one wrist picture is not enough (as suite_server.py)
        arms = smoke_data.make_two_arm_root(TWO_ARMS) / "datasets" / "v2" / "yam_abc"
        pa_ = _policy(path, robot="yam_bimanual", robot_store=str(arms))
        assert pa_.two_wrists and not ps.two_wrists and not pol0.two_wrists
        try:
            pa_.act_v2(x["image"], np.zeros(14, np.float32), "fold the towel", nz, x["past_images"], x["past_valid"], "y", 0, wimg)
            raise AssertionError("a two-arm store took a single wrist_image")
        except ValueError as e:
            assert "send wrist_left_image and wrist_right_image" in str(e), e
        for kw in (dict(robot="so100"), dict(stats_key=key)):
            try:
                _policy(path, **kw)
                raise AssertionError(f"took {kw}")
            except SystemExit:
                pass
        return dict(parity=max(dw, dn), so100_horizon=v["horizon"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_serve_calibration():
    """The loader's action for a sample, sent back by sim_server.py --robot-store, is the raw command: for a
    community SO-100 set so100_calib.py marks "flip", one it keeps, and ArmnetBench (wins and failures), with
    absolute and relative targets; the state is the loader's too. Then through the served policy: its chunk
    in the robot's units, given back to the loader, is the model's chunk. The verdict file is found where the
    loader finds it; a missing one stops the server."""
    import contextlib
    import io as _io
    import sim_server as SS
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import so100_calib as K
    import stats_v2
    import test_v2_fixes as TF
    import v2_frames as VF
    from load_options import DEFAULT_CALIB
    tmp = Path(tempfile.mkdtemp(prefix="opi-servec-"))
    made = TF.calib_store()                          # a/old keep, b/new flip, c/still unsure
    quiet = lambda: contextlib.redirect_stdout(_io.StringIO())
    try:
        root = tmp / "datasets" / "v2"
        root.mkdir(parents=True)
        shutil.move(str(made / "so100_v1"), str(root / "so100_v1"))
        rng = np.random.default_rng(3)
        for name, ok in (("armnetbench", True), ("armnetbench_fail", False)):
            eps = []
            for k in range(4):
                t = np.sin(np.linspace(0, 3 * np.pi, 160) + k)
                s = np.c_[rng.normal(0, 5, 160), -13 - 40 * t, 50 * t, rng.normal(0, 5, (160, 2)), np.zeros(160), 16 + 14 * t]
                eps.append(TF.episode(160, s, np.r_[s[1:], s[-1:]], robot="so101", success=ok))
            with quiet():
                d = TF.make_store(root, name, eps) / name
            if not ok:                               # the failures borrow the wins' statistics
                (d / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(d, root)))
        calib = tmp / DEFAULT_CALIB
        with TF.clean_env():                         # the loader's own defaults: the file under the data root
            try:
                SS.RobotNorm(root / "so100_v1", "so100_v1/b/new")
                raise AssertionError("served a community set without its calibration check")
            except SystemExit as e:
                assert "--so100-calib" in str(e)
            SS.RobotNorm(root / "armnetbench")       # not a community set: no file needed
            argv, sys.argv = sys.argv, ["so100_calib.py", "--data", str(root), "--out", str(calib)]
            calib.parent.mkdir(parents=True)
            try:
                with quiet():
                    K.main()
            finally:
                sys.argv = argv
            cases = {("so100_v1", "so100_v1/a/old"): [], ("so100_v1", "so100_v1/b/new"): [1],
                     ("armnetbench", "armnetbench"): [1], ("armnetbench_fail", "armnetbench_fail"): [1]}
            worst, checked = 0.0, 0
            for relative, scale in ((False, "symmetric"), (True, "symmetric"), (True, "80,80,80,80,80")):
                for (name, key), turn in cases.items():
                    with quiet():
                        fr = VF.V2Frames(name, "train", root=root, labels="off",
                                         options=TF.opts(calib=str(calib), action_scale="symmetric", so100_relative=relative, so100_scale=scale))
                    rn = SS.RobotNorm(root / name, key, relative, scale=scale, action_scale="symmetric", scales={name: fr.rel_scale})
                    e = next(x for x in fr.ep_start if fr.stats_key[x] == key)
                    assert rn.turn == fr.norm_of[e].turn == turn, (key, rn.turn, fr.norm_of[e].turn)
                    slots = np.array(fr.dim_mask, bool)
                    seen = np.zeros(V.ACT_DIM, bool)
                    for i in range(fr.ep_start[e], fr.ep_start[e] + 40):
                        st, x = fr.state[i], fr.chunk(i)[0]
                        assert np.allclose(rn.state7(st), fr.norm_of[e].state(st), atol=1e-6)
                        # the first step of the chunk is the row's own recorded command
                        back, raw = rn.action_inverse(x, st)[0], fr.action[i]
                        inside = slots & (np.abs(x[0]) < 0.999)         # beyond p01 ... p99 the loader clips
                        inside[-1] = rn.a_lo[-1] <= raw[-1] <= rn.a_hi[-1]
                        worst = max(worst, float(np.abs(back - raw)[inside].max()))
                        seen |= inside
                        checked += 1
                    assert seen[slots].all() and worst < 1e-2, (key, relative, seen, worst)
            # the gap this closes: without the verdicts b/new's shoulder went the other way
            with quiet():
                old = SS.RobotNorm(root / "so100_v1", "so100_v1/b/new", calib="off")
                assert old.turn == [] and SS.RobotNorm(root / "so100_v1", "so100_v1/c/still").turn == []
            # the served policy
            m = wake(build())
            path = tmp / "final.pt"
            took = dict(so100_record=dict(sources=["so100_v1"], calib=K.digest(calib), turned=K.load_flips(calib), gripper_low_open=[]))
            torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **took, **SS.RANDOM_V2), step=0), path)
            x = source().get(40)
            nz = np.random.default_rng(0).standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32)
            for (name, key), turn in cases.items():
                ps = _policy(path, robot="so101", robot_store=str(root / name), stats_key=key, so100_calib=str(calib))
                assert ps.info["v2"]["turned_slots"] == turn
                with quiet():
                    fr = VF.V2Frames(name, "train", root=root, labels="off", options=TF.opts(calib=str(calib)))
                e = next(z for z in fr.ep_start if fr.stats_key[z] == key)
                st = fr.state[fr.ep_start[e] + 5]
                o = ps.act_v2(x["image"], st, "pick up the red block", nz, x["past_images"], x["past_valid"], "s", 0)
                assert np.allclose(o["state_norm"], fr.norm_of[e].state(st), atol=1e-6)
                again = fr.norm_of[e].action(o["chunk_raw"])
                want = np.clip(o["chunk_norm"], [-2] * 6 + [0], [2] * 6 + [1])
                k = [z for z in range(V.ACT_DIM) if fr.dim_mask[z]]
                assert np.allclose(again[:, k], want[:, k], atol=1e-4), key
            # relative targets under the symmetric scale: the checkpoint brings the scales, which the server cannot make again
            with quiet():
                fr = VF.V2Frames("so100_v1", "train", root=root, labels="off", options=TF.opts(calib=str(calib), action_scale="symmetric", so100_relative=True))
            n = fr.norm_of[next(z for z in fr.ep_start if fr.stats_key[z] == "so100_v1/b/new")]
            kw = dict(robot="so101", robot_store=str(root / "so100_v1"), stats_key="so100_v1/b/new", so100_calib=str(calib))
            rec = dict(tags="split", so100_relative=True, so100_scale="symmetric", action_scale="symmetric")
            for extra, ok in ((dict(fast_settings=rec, so100_scales=dict(so100_v1=fr.rel_scale)), True), (dict(so100_scales=dict(so100_v1=fr.rel_scale)), True),
                              (dict(fast_settings=rec), False), (dict(fast_settings=rec, so100_scales=dict(so100_v2=fr.rel_scale)), False)):
                torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **extra, **took, **SS.RANDOM_V2), step=0), path)
                try:
                    ps = _policy(path, **kw)
                    assert ok and ps.norm.relative and np.array_equal(ps.norm.n.rel, n.rel) and "so100_scales" not in ps.info
                except SystemExit as e:
                    assert not ok and "has none for so100_v1" in str(e)
            # one from before 26 December: each set's own p01 ... p99
            torch.save(dict(model=m.state_dict(), args={**dict(lm=LM, stage="2b", tiny=True, fast_settings=dict(tags="split", so100_relative=True, so100_scale="range"), **took),
                                                        **{k: v for k, v in SS.RANDOM_V2.items() if k != "action_scale"}}, step=0), path)
            was = VF.relative_stats(root / "so100_v1")
            assert np.allclose(_policy(path, **kw).norm.n.rel, was.get("so100_v1/b/new", was[""]))
            # a checkpoint that trained on relative targets says so, and with which scale: no flag needed; and it refuses a wrong one
            rel = dict(tags="split", so100_relative=True, so100_scale="80,80,80,80,80")
            for rec, asked, on in ((rel, None, True), (dict(rel, so100_relative=False), None, False), (dict(rel, so100_relative=False), True, None)):
                torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, fast_settings=rec, **took, **SS.RANDOM_V2), step=0), path)
                kw = dict(robot="so101", robot_store=str(root / "so100_v1"), stats_key="so100_v1/b/new", so100_calib=str(calib), so100_relative=asked)
                try:
                    ps = _policy(path, **kw)
                    assert ps.norm.relative == on and (not on or np.allclose(ps.norm.n.rel[1], 80))      # the set goes past 100: degrees
                except SystemExit as e:
                    assert on is None and "absolute" in str(e)
        for kw in (dict(so100_calib=str(calib)),):
            try:
                _policy(path, **kw)
                raise AssertionError(f"took {kw} without a store")
            except SystemExit:
                pass
        return dict(samples=checked, worst_raw_units=worst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(made, ignore_errors=True)


def test_serve_so100_record():
    """Which way a run took the community SO-100 sets is in its checkpoints (V2Mix.so100_record, train.settle_so100). A resume
    that turns another set over is refused. sim_server.py refuses a set that the verdict file or the gripper list takes another
    way than the run did, and, for a checkpoint that does not say, a file of today's rule and psg777's grippers."""
    import contextlib
    import io as _io
    import types
    import sim_server as SS
    import train as T
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import so100_calib as K
    import sources
    import test_v2_fixes as TF
    import v2_frames as VF
    made = TF.calib_store()                          # a/old keep, b/new flip, c/still unsure
    store, new, both = made / "so100_v1", "so100_v1/b/new", dict(verdict="flip", slots=[1, 2])
    doc = K.document(*K.decide(K.measure(K.set_rows(store))))
    files = dict(today=doc, shuffled=dict(doc, sets=dict(reversed(doc["sets"].items()))),
                 other=dict(doc, sets={**doc["sets"], new: {**doc["sets"][new], **both}}),              # b/new with its elbow
                 elsewhere=dict(doc, sets={**doc["sets"], "so100_v1/z/z": both}),                       # another set only
                 old=dict(doc, format=K.FORMATS[1]))
    f = {}
    for k, d in files.items():
        f[k] = str(made / f"{k}.json")
        Path(f[k]).write_text(json.dumps(d))
    assert K.digest(f["today"]) == K.digest(f["shuffled"]) == K.digest(f["old"]) and len({K.digest(p) for p in f.values()}) == 3

    def run(k):
        with contextlib.redirect_stdout(_io.StringIO()):
            fr = VF.V2Frames("so100_v1", "train", root=made, labels="off", options=TF.opts(calib=f.get(k, "")))
            return VF.V2Mix({"so100_v1": VF.V2Source(fr)}, {"so100_v1": 1.0})

    def said(fn, *x, **kw):
        """(what it returns, or its refusal; what it printed)"""
        out = _io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                got = fn(*x, **kw)
            except SystemExit as e:
                got = str(e)
        return got, out.getvalue()
    try:
        rec = run("today").so100_record()
        assert rec == dict(sources=["so100_v1"], calib=K.digest(f["today"]), turned={new: [1]}, gripper_low_open=[]), rec
        assert run("").so100_record() == dict(sources=["so100_v1"], calib=None, turned={}, gripper_low_open=[])
        # the checkpoint's arguments, and a resume
        args = lambda allow=False: argparse.Namespace(allow_resume_changes=allow)
        a = args()
        T.settle_so100(a, run("today"))
        was = json.loads(json.dumps(vars(a)))
        assert was["so100_record"] == rec
        assert said(T.settle_so100, args(), run("shuffled"), was) == (None, "")
        got, out = said(T.settle_so100, args(), run("elsewhere"), was)
        assert "so100_v1/z/z as recorded, now [1, 2]" in got
        for k, what in (("other", f"{new} [1], now [1, 2]"), ("", f"{new} [1], now as recorded")):
            assert what in said(T.settle_so100, args(), run(k), was)[0], k
        assert "WARNING --allow-resume-changes" in said(T.settle_so100, args(True), run("other"), was)[1]
        assert "does not say" in said(T.settle_so100, args(), run("today"), {})[1]
        b = args()
        T.settle_so100(b, types.SimpleNamespace(), was)                # Bridge alone, as v1: nothing is written
        assert not hasattr(b, "so100_record")
        # the server's check
        norm = lambda k, key=new: said(SS.RobotNorm, store, key, calib=f.get(k, "off"))[0]
        check = lambda k, r, key=new: said(SS.so100_mismatch, norm(k, key), r)
        assert check("today", rec) == check("shuffled", rec) == (None, "")
        assert "shoulder_lift+elbow_flex turned over" in check("other", rec)[0] and "with shoulder_lift turned over" in check("other", rec)[0]
        assert "every joint as recorded" in check("off", rec)[0]                                  # served without the file it trained with
        assert "with every joint as recorded" in check("today", dict(rec, turned={}, calib=None))[0]     # and the other way round
        got, out = check("elsewhere", rec)
        assert got is None and "WARNING another so100_calib.json" in out
        assert "no community SO-100 set" in check("today", dict(rec, sources=[]))[1]
        assert "gripper of so100_v1/b/new the other way round" in check("today", dict(rec, gripper_low_open=["b"]))[0]
        # a checkpoint from before the record: today's file could turn a set the other way than it learned
        for key in (new, "so100_v1/a/old"):
            assert "does not say" in check("today", None, key)[0] and "the run trained with" in check("today", None, key)[0]
        for k in ("old", "off"):
            got, out = check(k, None)
            assert got is None and "not compared" in out, (k, got, out)
        wrong, sources.REASON_GRIPPER_WRONG = sources.REASON_GRIPPER_WRONG, ("b",)                 # psg777's grippers
        try:
            assert "gripper of so100_v1/b/new over" in check("old", None)[0]
        finally:
            sources.REASON_GRIPPER_WRONG = wrong
        # through a checkpoint and the server
        m, path = wake(build()), made / "final.pt"
        kw = dict(robot="so100", robot_store=str(store), stats_key=new)
        for r, k, ok in ((rec, "today", True), (rec, "other", False), (None, "today", False), (None, "off", True)):
            extra = {} if r is None else dict(so100_record=r)
            torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **extra, **SS.RANDOM_V2), step=0), path)
            got, _ = said(_policy, path, so100_calib=f.get(k, "off"), **kw)
            assert isinstance(got, SS.Policy) == ok, (k, got)
        got, out = said(_policy, path, so100_calib=f["today"], allow_mismatch=True, **kw)
        assert isinstance(got, SS.Policy) and "WARNING the checkpoint does not say" in out
        got, _ = said(_policy, None, random=LM, v2=True, tiny=True, so100_calib=f["today"], **kw)       # random weights: no run to compare
        assert isinstance(got, SS.Policy), got
    finally:
        shutil.rmtree(made, ignore_errors=True)


def _so100_mix(tmp):
    """(a V2Mix of small SO-100 stores under the launch's defaults, their root, a function that builds it again under other
    variables): so100_v1 with one set of the old calibration in degrees and one of the new in percent, and ArmnetBench."""
    import contextlib
    import io as _io
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import so100_calib as K
    import test_v2_fixes as TF
    import v2_frames as VF
    root, calib = tmp / "v2", tmp / "calib.json"
    percent = lambda S, A: tuple(np.c_[x[:, :5] / VF.SO100_DEGREES, x[:, 5:]] for x in (S, A))
    arms = lambda kind, how=lambda *x: x, **kw: [TF.episode(120, *how(*TF.arm_rows(kind, j, alike=0.95)), **kw) for j in range(5)]
    TF.make_store(root, "so100_v1", arms("old", set_name="a/old") + arms("new", percent, set_name="c/new"))
    TF.make_store(root, "armnetbench", arms("new", robot="so101"))
    calib.write_text(json.dumps(K.document(*K.decide(K.measure(K.set_rows(root / "so100_v1"))))))
    share = dict(so100_v1=0.6, armnetbench=0.4)

    def load(**env):
        env = {**NO_FILTERS, "OPI_V2_LABELS": "off", "OPI_V2_SO100_CALIB": str(calib), "OPI_V2_SO100_RELATIVE": "", **env}
        with TF.clean_env(**{k: v for k, v in env.items() if v}), contextlib.redirect_stdout(_io.StringIO()):
            return VF.V2Mix({n: VF.V2Source(VF.V2Frames(n, "train", root=root)) for n in share}, share)
    return load(), root, calib, load


def _said(fn, *x, **kw):
    """(what fn returns, or its refusal; what it printed)"""
    import contextlib
    import io as _io
    out = _io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            got = fn(*x, **kw)
        except SystemExit as e:
            got = str(e)
    return got, out.getvalue()


def test_serve_new_arm():
    """The one scale in degrees, from the loader through train.py's arguments into a checkpoint and out of sim_server.py: an SO-100/101
    that no store has (--so100-arm, no statistics of its own) gets its chunk back to 1e-5 degrees, whichever way it counts its joints;
    0 is hold still to the last bit; the gripper stays absolute. So does a set that a known store gained after the run. The server
    scales by the checkpoint's five numbers and stops when the environment asks for others (--allow-mismatch: a warning, and
    still the checkpoint's). A resume and a tokenizer under other numbers are refused by train.py."""
    import types
    from unittest import mock
    import sim_server as SS
    import train as T
    tmp = Path(tempfile.mkdtemp(prefix="opi-newarm-"))
    try:
        mix, root, calib, load = _so100_mix(tmp)
        import load_options as LO
        import test_v2_fixes as TF
        import v2 as W
        import v2_frames as VF
        deg = np.array([float(x) for x in LO.SO100_SCALE.split(",")])
        args = lambda allow=False: argparse.Namespace(allow_resume_changes=allow, fast_dir="made-up", action_clip=2.0, action_scale="symmetric")
        a = args()
        T.settle_so100(a, mix)
        fast = lambda m: types.SimpleNamespace(manifest=dict(fitted_on=json.loads(json.dumps(m.fast_settings()))))
        assert "SO-100" not in str(_said(T.check_fast_record, a, mix, fast(mix))[0])
        took = {k: v for k, v in json.loads(json.dumps(vars(a))).items() if k.startswith("so100_") or k in ("fast_settings", "key_stats")}
        assert took["so100_relative"] is True and took["so100_scale"] == deg.tolist() and set(took["so100_arm"]) == {"old", "new"}
        assert took["so100_degrees"] == VF.SO100_DEGREES.tolist()
        assert "other degrees per unit" in _said(T.settle_so100, args(), mix, dict(took, so100_degrees=[1.1, 1.0, 1.0, 1.0, 1.6]))[0]
        assert took["fast_settings"]["so100_scale"] == LO.SO100_SCALE
        # train.py: a tokenizer or a resume under other numbers
        assert _said(T.settle_so100, args(), mix, took)[0] is None
        for env, fit, res in ((dict(OPI_V2_SO100_SCALE="57,96,92,62.5,62.5"), "OPI_V2_SO100_SCALE: fitted with 58,98.2,94.1,67.9,61.5", "now relative targets, [57.0, 96.0"),
                              (dict(OPI_V2_SO100_RELATIVE="0"), "OPI_V2_SO100_RELATIVE: fitted with True, the run has False", "now absolute targets")):
            other = load(**env)
            assert fit in _said(T.check_fast_record, args(), other, fast(mix))[0], env
            assert res in _said(T.settle_so100, args(), other, took)[0], env
            assert "WARNING --allow-resume-changes" in _said(T.settle_so100, args(True), other, took)[1], env

        m, path = wake(build()), tmp / "final.pt"

        def save(**change):
            torch.save(dict(model=m.state_dict(), args={**dict(lm=LM, stage="2b", tiny=True), **took, **SS.RANDOM_V2, **change}, step=0), path)
        save()
        x = source().get(40)
        nz = np.random.default_rng(0).standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32)

        def answer(ps, chunk, st):
            """act_v2's raw chunk when the model answers `chunk`."""
            full = np.zeros((V.CHUNK, ps.D), np.float32)
            full[:, :7] = chunk
            with mock.patch.object(W, "act_plan", lambda *a, **k: dict(actions=torch.from_numpy(full), text="", scores=None, best=0, value=None)):
                return ps.act_v2(x["image"], st, "pick up the red block", nz, x["past_images"], x["past_valid"], "s", 0)
        with TF.clean_env():
            worst = 0.0
            # late: an arm of the old calibration in a store of the run, recorded after it
            late = tmp / "later" / "so100_v1"
            eps = [TF.episode(120, *TF.arm_rows(k, j, alike=0.95), set_name=n) for k, n in (("old", "a/old"), ("old", "z/late")) for j in range(5)]
            TF.make_store(late.parent, "so100_v1", eps)
            for units in (*SS.SO100_ARMS, "late"):
                kw = dict(so100_arm=units) if units != "late" else dict(robot_store=str(late), stats_key="so100_v1/z/late", so100_calib=str(calib))
                ps = _policy(path, robot="so100" if units == "late" else "so101", **kw)
                new, unit = units in ("degrees", "percent"), VF.SO100_DEGREES if units == "percent" else np.ones(5)
                assert ps.norm.relative and ps.info["v2"]["relative"] and np.allclose(ps.norm.n.rel_m, deg / unit, rtol=1e-12)
                assert not {"so100_scales", "so100_arm"} & set(ps.info) and ps.info["v2"]["turned_slots"] == ([1] if new else [])
                S, A = TF.arm_rows("new" if new else "old", 99, alike=0.6)                      # its own motion, and its own zero
                S, A = ((np.c_[(z[:, :5] * 0.8 + [7, -4, 3, 6, -9]) / unit, z[:, 5:]]).astype(np.float32) for z in (S, A))
                sign, g = np.array([1, -1 if new else 1, 1, 1, 1]), np.linspace(0, 1, 8)
                for i in range(0, 110, 13):
                    st, target = S[i], A[i: i + 8, :5]
                    chunk = np.c_[(target.astype(np.float64) - st[:5]) * unit * sign / deg, np.zeros(8), g].astype(np.float32)     # as V2Frames.chunk (test_so100_default)
                    assert np.abs(chunk[:, :5]).max() < 2
                    o = answer(ps, chunk, st)
                    worst = max(worst, float((np.abs(o["chunk_raw"][:, :5].astype(np.float64) - target) * unit).max()))
                    if units != "late":
                        lo, hi = took["so100_arm"]["new" if new else "old"]["gripper_action"]
                        assert np.allclose(o["chunk_raw"][:, 6], lo + g * (hi - lo), atol=1e-4), units
                    assert np.isfinite(o["state_norm"]).all(), units
                    still = answer(ps, np.zeros((8, 7), np.float32), st)["chunk_raw"]
                    assert np.array_equal(still[:, :5], np.tile(st[:5], (8, 1))), units                  # 0 is hold still, exactly
                if new:                                                                                  # the typical range, turned over as in training
                    lo, hi = np.array(took["so100_arm"]["new"]["state"])
                    assert np.allclose(o["state_norm"][:5], np.clip(sign * (2 * (st[:5] * unit - lo) / (hi - lo) - 1), -5, 5), atol=1e-4)
            assert worst < 1e-5, worst
            # --so100-gripper: this arm's own jaws, in and out; the five joints are the same to the last bit, and without it nothing is new
            st, g = np.array([3, -40, 60, 50, -20, 0, 24], np.float32), np.linspace(-0.2, 1.2, 8).astype(np.float32)
            chunk = np.c_[np.tile(np.linspace(-1, 1, 6), (8, 1)), g].astype(np.float32)
            plain, wide = (_policy(path, robot="so101", so100_arm="degrees", **kw) for kw in ({}, dict(so100_gripper="10,80")))
            a, b = answer(plain, chunk, st), answer(wide, chunk, st)
            lo, hi = took["so100_arm"]["new"]["gripper_state"]
            assert np.isclose(a["state_norm"][6], np.clip((24 - lo) / (hi - lo), 0, 1)) and np.isclose(b["state_norm"][6], 0.2)
            assert np.array_equal(a["state_norm"][:6], b["state_norm"][:6]) and np.array_equal(a["chunk_raw"][:, :6], b["chunk_raw"][:, :6])
            assert np.allclose(b["chunk_raw"][:, 6], 10 + 70 * np.clip(g, 0, 1), atol=1e-4) and a["chunk_raw"][:, 6].max() <= took["so100_arm"]["new"]["gripper_action"][1] + 1e-4
            assert "gripper_range" not in plain.info["v2"] and wide.info["v2"]["gripper_range"] == [10, 80] and plain.info["stats_sha256"] != wide.info["stats_sha256"]
            assert plain.info["stats_sha256"] == hashlib.sha256(json.dumps(["degrees", took["so100_arm"]["new"]], sort_keys=True).encode()).hexdigest()      # as before the option
            # a setting here that is not the checkpoint's
            new = dict(robot="so100", so100_arm="degrees")
            old = dict(robot="so100", robot_store=str(root / "so100_v1"), stats_key="so100_v1/a/old", so100_calib=str(calib))
            for kw in (new, old):
                for env, ok in ((dict(OPI_V2_SO100_SCALE="58.0, 98.20,94.1,67.9,61.5", OPI_V2_SO100_RELATIVE="1"), True), (dict(OPI_V2_SO100_SCALE="50,90,90,60,60"), False),
                                (dict(OPI_V2_SO100_SCALE="symmetric"), False), (dict(OPI_V2_SO100_RELATIVE="0"), False)):
                    with mock.patch.dict(os.environ, env):
                        got, _ = _said(_policy, path, **kw)
                        assert isinstance(got, SS.Policy) if ok else next(iter(env)) in got and "--allow-mismatch" in got, (env, got)
                        got, out = _said(_policy, path, allow_mismatch=True, **kw)
                        assert np.allclose(got.norm.n.rel_m, deg, rtol=1e-12) and (ok or f"WARNING {next(iter(env))}" in out), (env, out)      # still the run's own
            # an arm or a set in percent the run never saw is decoded by the run's own degrees a unit, whatever the code here has
            ours, theirs = VF.SO100_DEGREES, [1.25, 0.9, 1.05, 1.0, 1.7]
            TF.make_store(tmp / "later", "so100_v3", [TF.episode(120, *(np.c_[z[:, :5] / ours, z[:, 5:]] for z in TF.arm_rows("new", j, alike=0.95)), set_name="z/percent")
                                                      for j in range(5)])
            verdicts = json.loads(calib.read_text())
            verdicts["sets"]["so100_v3/z/percent"] = dict(verdict="flip", units="unknown", slots=[1])
            (tmp / "more.json").write_text(json.dumps(verdicts))
            arm, kept = dict(robot="so100", so100_arm="percent"), dict(robot="so100", robot_store=str(tmp / "later" / "so100_v3"), stats_key="so100_v3/z/percent",
                                                                       so100_calib=str(tmp / "more.json"), allow_mismatch=True)      # its shoulder is not in the run's record
            unsaid = ("so100_relative", "so100_scale", "so100_degrees", "so100_arm", "so100_scales")
            for change, per in (({}, ours), (dict(so100_degrees=theirs), theirs), (None, SS.SO100_DEGREES_BEFORE)):
                save(**(change or {}))
                if change is None:                    # from before 26 December's settings: relative over five degrees, by the older numbers
                    ck = torch.load(path, weights_only=False)
                    torch.save(dict(ck, args={k: v for k, v in ck["args"].items() if k not in unsaid}), path)
                for kw in (arm, kept)[change is None:]:
                    ps = _said(_policy, path, **kw)[0]
                    assert isinstance(ps, SS.Policy) and np.allclose(ps.norm.n.rel_m, deg / np.array(per), rtol=1e-12), (change, kw, ps)
                    if kw is arm:                     # the state's range too: it is saved in degrees
                        assert np.allclose(ps.norm.n.s_lo[:5], np.array(took["so100_arm"]["new"]["state"][0]) / per, rtol=1e-6)
            assert np.allclose(SS.SO100_DEGREES_BEFORE, [1.1, 1.0, 0.968, 0.95, 1.6], atol=1e-3)
            # what cannot be served, and why
            for change, kw, why in ((dict(so100_scale=[50.0, 90, 90, 60, 60]), new, "contradicts itself"), (dict(so100_relative=False, so100_scale=None), new, "contradicts itself"),
                                    (dict(so100_relative=False, so100_scale=None, so100_scales={}, fast_settings=None), new, "one scale in degrees"),
                                    (dict(so100_scale="symmetric", fast_settings=None), new, "one scale in degrees"), (dict(so100_arm=None), new, "no typical range"),
                                    (dict(so100_arm=dict(old=took["so100_arm"]["old"])), new, "no typical range"), ({}, dict(new, stats_key="x"), "no --stats-key"),
                                    (dict(so100_degrees=None), arm, "--so100-arm degrees"), (dict(so100_degrees=None), kept, "does not say how many degrees"),
                                    ({}, dict(so100_arm="degrees"), "so100 or so101"), ({}, dict(so100_gripper="0,80"), "needs --so100-arm"),
                                    ({}, dict(kept, so100_gripper="0,80"), "needs --so100-arm"), *(({}, dict(new, so100_gripper=g), "shut and open")
                                                                                                   for g in ("80,0", "0", "0,101", "-1,50", "x,y", "nan,50", "10,12"))):
                save(**change)
                got, _ = _said(_policy, path, **kw)
                assert why in got, (change, kw, got)
            save(so100_degrees=None)                  # an arm in degrees needs none of it
            assert np.allclose(_policy(path, **new).norm.n.rel_m, deg)
        return dict(worst_degrees=worst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_so100_run():
    """train.py on relative SO-100 targets over the default scale: the checkpoint names the five numbers and the typical arm, a resume
    under other numbers stops, and sim_server.py serves an arm without statistics from it."""
    import sim_server as SS
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import load_options as LO
    import so100_calib as K
    smoke_data.make_v2_root(DATA)
    tmp, rid = Path(tempfile.mkdtemp(prefix="opi-so100run-")), "v2-so100"
    stats = DATA / "datasets" / "v2" / "so100_v1" / "meta" / "stats.json"
    was = stats.read_text()
    try:
        s = json.loads(was)                            # the smoke set is too small for statistics of its own: here it gets the pooled ones as its own
        s["keys"]["so100_v1/smoke/one"] = s["keys"][s["fallback"].pop("so100_v1/smoke/one")]
        stats.write_text(json.dumps(s))
        (tmp / "calib.json").write_text(json.dumps(dict(format=K.FORMAT, sets={"so100_v1/smoke/one": dict(verdict="keep", units="degrees", slots=[])})))
        env = dict(OPI_V2_SO100_CALIB=str(tmp / "calib.json"), OPI_V2_SO100_RELATIVE="")            # "": as unset
        for d in (OUT / rid, OUT / "run-page" / "runs" / rid):
            shutil.rmtree(d, ignore_errors=True)
        more = ["--steps", "4", "--val-every", "0"]
        _v2_loader_run(more + ["--stop-at", "2"], rid, **env)
        said = _smoke_fail(more, rid, **env, OPI_V2_SO100_SCALE="57,96,92,62.5,62.5")
        assert "refus" in said or "--allow-resume-changes" in said, said[-1500:]
        _v2_loader_run(more, rid, **env)
        a = torch.load(OUT / rid / "final.pt", weights_only=False)["args"]
        deg = [float(x) for x in LO.SO100_SCALE.split(",")]
        assert a["so100_relative"] is True and a["so100_scale"] == deg and set(a["so100_arm"]) == {"old"}, {k: v for k, v in a.items() if k.startswith("so100")}
        assert a["so100_scales"]["so100_v1"]["so100_v1/smoke/one"] == deg and len(a["so100_degrees"]) == 5
        ps = _policy(OUT / rid / "final.pt", robot="so101", so100_arm="old", clean_latent="skip")
        st = np.array([3, 40, 60, 50, -20, 0, 10], np.float32)
        assert np.allclose(ps.norm.action_inverse(np.ones((8, 7), np.float32), st)[:, :5], st[:5] + deg, atol=1e-4)
        return dict(scale=a["so100_scale"])
    finally:
        stats.write_text(was)
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- human video (stages/06-v2-data, role video_only) ----------
def _with_human(fn):
    """fn() with a small holoassist store (human video) beside the smoke stores; it is removed afterwards."""
    smoke_data.make_v2_root(DATA)
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_human_video as TH
    import test_v2_fixes as TF
    v2 = DATA / "datasets" / "v2"
    pic = lambda k, r: TF.jpeg(40 + (k * 37 + r * 11) % 170, 25, 5000 + k * 100 + r, size=256)
    zero = np.zeros((30, 7), np.float32)
    shutil.rmtree(v2 / "holoassist", ignore_errors=True)
    try:
        TH.human_store(v2, "holoassist", [TF.episode(30, zero, zero, set_name="fold", text="fold the towel", robot="human_hand",
                                                 frames=[pic(k, r) for r in range(30)], split="val" if k == 4 else "train")
                                      for k in range(5)])
        return fn()
    finally:
        shutil.rmtree(v2 / "holoassist", ignore_errors=True)


def test_fixed_val():
    """fixed_val.py: the sizes asked for (every source, every value domain with wins and failures, wrist turns, frames the
    model writes at); the same frames whatever the mix's shares and the run's seed, and a new source moves nobody else's;
    the index finds the very frames again; a changed file, a lost frame and another index are refused."""
    import contextlib
    import io
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import fixed_val as FV
    import test_v2_fixes as TF
    import v2_frames as F
    tmp = Path(tempfile.mkdtemp(prefix="opi-fixed-"))
    try:
        n = 40
        yaw = np.interp(np.arange(n), [0, 10, 14, n], [0.0, 0.0, 1.6, 1.6])
        turn = TF.episode(n, np.c_[0.01 * np.arange(n), np.zeros((n, 4)), yaw, np.ones(n)], np.c_[np.full((n, 6), 0.01), np.ones(n)],
                          robot="franka", fps=15.0, step=3)
        with contextlib.redirect_stdout(io.StringIO()):
            TF.make_store(tmp, "droid", [turn, *(TF.eef_episode(n) for _ in range(5))])
            TF.make_store(tmp, "droid_fail", [TF.eef_episode(n, success=False) for _ in range(4)])
            TF.make_store(tmp, "fractal", [TF.eef_episode(n, robot="google_robot", fps=3.0, step=1) for _ in range(3)])
            src = {k: F.V2Source(F.V2Frames(k, "train", root=tmp, labels="off", options=TF.opts())) for k in ("droid", "droid_fail", "fractal")}
        view = F.ReasonView(src["droid"], TF.reason_rows({k: n for k in range(6)}, 4, 2, TF.TEXT))
        src["droid" + F.REASON_SUFFIX] = view
        mix = F.V2Mix(src, {"droid": 0.6, "droid_fail": 0.1, "fractal": 0.2, "droid+reason": 0.1})
        size = dict(source=50, domain=120, turn=6, reason=5)
        doc = FV.build(mix, size, drawn=[3, 1, 3])
        g = FV.groups(doc)
        idx = FV.resolve(mix, doc)
        for what, rows in g.items():
            for i, (name, e, r) in zip(idx[what].tolist(), rows):
                x = mix.get(i)
                assert x["source"] == name and x["episode"] == e and x["frame"] == r, (what, name, e, r)
        count = lambda d: {k: len(v) for k, v in d.items()}
        s = doc["sets"]
        assert count(s["source"]) == dict(droid=50, droid_fail=50, fractal=50) and not doc["short"], doc["short"]
        assert all(len({tuple(x) for x in v}) == len(v) for v in s["source"].values())
        dom = [mix.get(int(i))["value"] for i in idx["domain real"]]
        assert len(dom) == 120 and sum(v["success"] for v in dom) == 60 and {v["domain"] for v in dom} == {"real"}
        assert doc["outcomes"] == dict(real=[60, 60])
        fails = [v for v in dom if not v["success"]]
        assert min(sum(v["episode"] == e for v in fails) for e in {v["episode"] for v in fails}) >= FV.PER_EPISODE
        big = F.large_turns(src["droid"].f, np.arange(len(src["droid"])))
        assert count(s["turn"]) == dict(droid=6) and all(big[mix.locate(int(i))[1]] for i in idx["turn"])
        assert count(s["reason"]) == {"droid+reason": 5} and all(mix.get(int(i))["reason"]["role"] != "context" for i in idx["reason"])
        assert [mix.locate(int(i)) for i in idx["mix"]] == [mix.locate(i) for i in (3, 1, 3)]
        # other shares, and one source fewer: the same frames
        other = F.V2Mix(src, {"droid": 0.2, "droid_fail": 0.4, "fractal": 0.3, "droid+reason": 0.1})
        assert FV.build(other, size, drawn=())["sets"] == dict(s, mix=[])
        less = F.V2Mix({k: v for k, v in src.items() if k != "fractal"}, {"droid": 0.6, "droid_fail": 0.3, "droid+reason": 0.1})
        assert FV.build(less, size)["sets"]["source"] == {k: v for k, v in s["source"].items() if k != "fractal"}
        same = [other.get(int(i)) for i in FV.resolve(other, doc)["source"][:20]]
        assert all(np.array_equal(x["image"], mix.get(int(i))["image"]) for x, i in zip(same, idx["source"]))
        short = FV.build(mix, dict(size, source=130))
        assert short["short"] == {"source fractal": 3 * n} and "fewer than asked" in FV.describe(short), short["short"]
        # the file, and a resume
        path, said = tmp / "run" / FV.FILE, []
        def stop(what):
            said.append(what)
            raise SystemExit(what)
        first, _ = FV.settle(mix, path, size, drawn=[3, 1, 3])
        assert first["hash"] == doc["hash"] and FV.load(path) == first
        again, i2 = FV.settle(other, path, dict(size, source=9), resume=True, was=doc["hash"], refuse=stop)      # the file decides
        assert again == first and [other.get(int(i))["frame"] for i in i2["source"][:9]] == [r for _, _, r in g["source"][:9]]
        taken, _ = FV.settle(other, tmp / "run2" / FV.FILE, size, given=path)
        assert taken["hash"] == doc["hash"] and (tmp / "run2" / FV.FILE).exists()
        path.unlink()                                 # lost: chosen again, and the hash says that they are the same
        assert FV.settle(mix, path, size, drawn=[3, 1, 3], resume=True, was=doc["hash"], refuse=stop)[0] == first and not said
        _refused(lambda: FV.settle(mix, path, size, resume=True, was="0" * 16, refuse=stop), "other fixed validation frames")
        text = path.read_text()
        path.write_text(text.replace('"droid":[[', '"droid":[[0,0],[', 1))
        for fn, words in ((lambda: FV.load(path), "changed since"), (lambda: FV.resolve(less, doc), "not in this validation split: fractal")):
            try:
                fn()
                raise AssertionError(f"{words}: not refused")
            except ValueError as e:
                assert words in str(e), e
        assert FV.evenly(dict(a=2, b=100, c=100), 103) == dict(a=2, b=51, c=50) and FV.evenly(dict(a=1), 5) == dict(a=1)
        return dict(hash=doc["hash"], sizes={k: len(v) for k, v in g.items()})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_fixed_val_one_lm_pass():
    """fixed_val.evaluate hands one_lm_pass (train.py --pack) to every v2.validate call."""
    import types
    import fixed_val as FV
    seen, was = [], W.validate
    W.validate = lambda *a, **kw: (seen.append(kw["one_lm_pass"]), dict(per_source={}, per_robot={}, reason=1.0))[1]
    try:
        for on in (True, False):
            seen.clear()
            FV.evaluate(types.SimpleNamespace(v2=types.SimpleNamespace(value=1)), {}, {"source": 0, "reason": 0, "domain real": 0}, None, "cpu",
                        None, one_lm_pass=on)
            assert seen == [on] * 3
    finally:
        W.validate = was


def test_stage_reads_validation():
    """modal/v2_stage_reads.py lists every picture a run reads: a train.py --smoke run on the v2 loader with step 0's whole
    validation (the fixed frames and the video checks per source too) reads nothing that reads() did not list."""
    _fresh("reads-run")
    tmp = Path(tempfile.mkdtemp(prefix="opi-readsval-"))
    argv = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--v2-data", "v2_frames:source", "--run-id", "reads-run", "--allow-mix-drift",
            "--val-every", "2", "--batch", "4", "--micro-batch", "4", "--wrist", "1", "--val-samples", "4", "--val-video-samples", "24",
            "--data-root", str(DATA)]
    code = '''
import json, os, sys
from pathlib import Path
sys.path[:0] = [%r, %r]
what, out, argv = sys.argv[1], sys.argv[2], sys.argv[3:]
import train as T
import v2_frames, loader, imagetext_loader
if what == "list":
    import fast_refit, v2_stage_reads as R
    fast_refit.MultiFast = lambda folder: None            # the made-up root has no tokenizer, and no picture depends on it
    got = R.reads([*argv, "--steps", "2"], 2)
else:
    got, inner = set(), {}
    def log(cls, path):
        real = cls.image
        def image(self, k, offset, size):
            got.add((str(path(self, k)), int(offset), int(size)))
            return real(self, k, offset, size)
        cls.image = image
    log(v2_frames.ShardStore, lambda s, k: Path(s.folder) / f"shard-{k:04d}.tar")
    log(loader.FrameStore, lambda s, k: s.paths.chunk_tar(k))
    real = imagetext_loader.ImageTextRecords.image
    def text(self, i):
        got.add((str(Path(self.reader.root) / self.tar_names[self.tar_code[i]]), int(self.offset[i]), int(self.size[i])))
        return real(self, i)
    imagetext_loader.ImageTextRecords.image = text
    T.main([*argv, "--steps", "2", "--workers", "0"])
json.dump(sorted(got), open(out, "w"))
''' % (str(HERE), str(HERE / "modal"))
    try:
        (tmp / "go.py").write_text(code)
        env = {**ENV, "PYTHONPATH": os.pathsep.join(filter(None, [str(smoke_data.V2_DATA), ENV.get("PYTHONPATH")])), "OPI_V2_ALLOW_NO_FAST": "1",
               "OPI_V2_LABELS": "off", "OPI_V2_RESEARCH_UNFILTERED": "1", "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES",
               "OPI_V2_MIX_CACHE": str(tmp / "cache"), **NO_FILTERS}           # as on the GPU machine: building the mix reads pictures too
        smoke_data.make_v2_root(DATA)
        got = {}
        for what in ("list", "run"):
            p = subprocess.run([sys.executable, str(tmp / "go.py"), what, str(tmp / f"{what}.json"), *argv], cwd=V.REPO, env=env,
                               capture_output=True, text=True)
            assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
            got[what] = {(os.path.realpath(f), a, n) for f, a, n in json.load(open(tmp / f"{what}.json"))}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    lost = got["run"] - got["list"]
    assert got["run"] and not lost, (len(lost), sorted(lost)[:5])
    return dict(listed=len(got["list"]), read=len(got["run"]))


def test_video_motion_weight():
    """--video-motion-weight: off by default and then the same loss bit for bit; on, the weights are 1 + m x min(change over the
    sample's mean, 4) scaled to mean 1 over the patches that count, a still sample keeps 1 everywhere, only video_sum (the
    training loss) changes and not its count, the logged sums or the action terms."""
    import train as T
    parse = lambda *x: T.parse_args(["--stage", "2b", "--recipe", "v2", *x])
    assert parse().video_motion_weight == 0 and V.video_settings(parse())["motion"] == 0
    assert V.video_settings(parse("--video-motion-weight", "1.5"))["motion"] == 1.5
    _refused(lambda: parse("--video-motion-weight", "-1"), "0 or more")
    m, r_mid, r_end = _video_model_and_rows()
    p = prompter()
    b = W.collate([W.v2_example(p, x, S_ALL, None) for x in (r_mid, r_end, r_mid)])
    b["latents"] = b["latents"].clone()
    b["latents"][2, 1:] = b["latents"][2, :1]                    # nothing moves in the third
    off, _ = _video_terms(m, b)
    with torch.no_grad():
        vd = m.video_draws(b, torch.Generator().manual_seed(3))
        assert m.motion_weight(b, vd) is None
        m.video.motion = 1.5
        w, on = m.motion_weight(b, vd), m.video_token_weight(vd)
        z = m.video.normalise(b["latents"])
        d = V.patchify(z[:, 1:] - z[:, :1]).abs().mean(-1)
        d = d / ((d * on).sum(1) / on.sum(1)).clamp(min=1e-6)[:, None]
        want = 1 + 1.5 * d.clamp(max=4)
        want = want / ((want * on).sum(1) / on.sum(1))[:, None]
        assert torch.allclose(w, want, atol=1e-5) and torch.allclose((w * on).sum(1), on.sum(1), rtol=1e-5)
        assert torch.equal(w[2], torch.ones_like(w[2])) and float(w[0].max()) > 1 > float(w[0].min()) and float(w[0].max() / w[0].min()) <= 7.001
        h = torch.randn(3, V.N_PER_FRAME * (1 + len(V.VIDEO_OFFSETS)), m.expert.width, generator=torch.Generator().manual_seed(4))
        tau = torch.tensor([0.3, 0.6, 0.9])
        plain, got = m.video_loss(dict(video_h=h), vd, tau), m.video_loss(dict(video_h=h), vd, tau, motion=w)
        err = ((got["video_pred"] - V.patchify(vd["noise"] - vd["x"])) ** 2).mean(-1) * on
        assert abs(float(got["video_sum"] - (err * w).sum())) < 1e-2 and float(got["video_sum"]) != float(plain["video_sum"])
    new, _ = _video_terms(m, b)
    m.video.motion = 0.0
    assert float(new["video_sum"]) != float(off["video_sum"]) and new["video_n"] == off["video_n"]
    for k in ("video_bin_sum", "video_bin_n", "flow_sum"):
        assert torch.equal(new[k], off[k]), k
    return dict(largest=round(float(w.max()), 3), sum_ratio=round(float(new["video_sum"] / off["video_sum"]), 4))


def test_reason_split():
    """--reason-split: the default and an older checkpoint's settings give 50/25/25, --recipe v2 at 2b 65/30/5; other shares reach
    the draws; bad ones are refused, and so is a resume that changes them (an older v2 checkpoint resumes with 0.5 0.25 0.25 given)."""
    import train as T
    parse = lambda *x: T.parse_args(["--stage", "2b", "--recipe", "v2", *x])
    assert W.REASON_SPLIT == (0.5, 0.25, 0.25) == S_ALL["reason_split"] == T.parse_args(["--stage", "2b", "--reasoning", "1"]).reason_split
    assert parse().reason_split == (0.65, 0.3, 0.05)
    a = parse("--reason-split", "0.65", "0.30", "0.05")
    s = W.settings_from_args(a)
    assert s["reason_split"] == (0.65, 0.3, 0.05)
    src, p = source(), prompter()
    raw = dict(src.get(0), reason=W.reason_at(W.index_reasoning(W.synthetic_reasoning(src.f))[int(src.f.ep[0])], 0))
    mode = lambda s, d: W.v2_example(p, raw, s, np.random.default_rng((1, d)))["reason_mode"]
    modes = [mode(s, d) for d in range(2000)]
    share = {k: modes.count(k) / 2000 for k in ("full", "subtask", "none")}
    assert abs(share["full"] - 0.65) < 0.04 and abs(share["subtask"] - 0.3) < 0.04 and 0.03 < share["none"] < 0.07, share
    old = {k: v for k, v in S_ALL.items() if k != "reason_split"}
    assert [mode(old, d) for d in range(50)] == [mode(S_ALL, d) for d in range(50)]
    for bad in (("0.5", "0.25", "0.2"), ("1.2", "-0.1", "-0.1")):
        _refused(lambda: parse("--reason-split", *bad), "add up to 1")
    was = {k: v for k, v in vars(parse()).items() if k != "reason_split"}      # a v2 checkpoint from before the setting
    T.check_resume_args(parse("--reason-split", "0.5", "0.25", "0.25"), was)
    _refused(lambda: T.check_resume_args(a, was), "reason_split=(0.5, 0.25, 0.25)")
    _refused(lambda: T.check_resume_args(parse(), was), "reason_split=(0.5, 0.25, 0.25)")
    T.check_resume_args(parse(), vars(parse()))
    import contextlib, io
    log = io.StringIO()
    with contextlib.redirect_stdout(log):         # the text weight may change on a resume, but never silently
        T.check_resume_args(parse(), dict(vars(parse()), text_weight=0.6))
    assert "text_weight was 0.6 in the checkpoint, now 0.4" in log.getvalue(), log.getvalue()
    _refused(lambda: T.check_resume_args(parse(), was), "--reason-split 0.5 0.25 0.25 keeps")
    a65 = W.estimate_cost(split=(0.65, 0.30, 0.05))
    assert W.estimate_cost() == W.estimate_cost(split=W.REASON_SPLIT) and a65["ratio_robot"] > W.estimate_cost()["ratio_robot"]
    return share


def test_fixed_val_run():
    """train.py with the fixed frames: measured at step 0 and at the end with the numbers of every set; a stopped run finds the
    same frames and gives the same numbers; the checkpoint holds the hash, and another index is refused on the resume."""
    import fixed_val as FV
    ids = ("fixed-straight", "fixed-resumed", "fixed-other")
    for r in ids:
        _fresh(r)
    base = ["--steps", "4", "--val-every", "2", "--batch", "4", "--micro-batch", "4"]
    out = _v2_loader_run(base, ids[0])
    _v2_loader_run([*base, "--stop-at", "2"], ids[1])
    ck = torch.load(OUT / ids[1] / "ckpt" / "latest.pt", weights_only=False)["args"]
    doc = FV.load(OUT / ids[1] / FV.FILE)
    assert ck["val_index_used"] == doc["hash"] and f"index {doc['hash']}" in out, out[-3000:]
    _v2_loader_run(base, ids[1])
    rows = lambda r: {x["step"]: x["val_detail"] for x in map(json.loads, open(OUT / "run-page" / "runs" / r / "metrics.jsonl")) if "val_detail" in x}
    a, b = rows(ids[0]), rows(ids[1])
    assert [s_ for s_ in a if "fixed" in a[s_]] == [0, 4] and a[0]["fixed"] == b[0]["fixed"] and a[4]["fixed"] == b[4]["fixed"], (a, b)
    # the first log line after step 0's validation counts the steps alone: not the fixed frames' encoding, nor its time
    first = next(x for x in map(json.loads, open(OUT / "run-page" / "runs" / ids[0] / "metrics.jsonl")) if x["step"] == 1 and "step_s" in x)
    assert 0 < first["video_encoded_frames"] <= 4 * 3 and first["step_s"] < a[0]["robot_seconds"], (first, a[0])
    f = a[4]["fixed"]
    assert set(f["source"]) == {"bridge", "droid", "fractal", "so100_v1"} and all(x["samples"] == 4 and x["chunk_rel"] > 0 for x in f["source"].values()), f
    # how far the wrist turns: on the random frames of each source, beside the recorded rate, and in the ordinary validation
    assert all(0 <= x["turn_rate"] <= 1 and 0 <= x["turn_rate_recorded"] <= 1 and "arm_mse" in x and "gripper_still_mse" in x for x in f["source"].values()), f
    assert a[4]["turn_rate_recorded"] >= 0 and a[4]["still_mse"] > 0 and a[4]["gripper_mse"] >= 0, a[4]
    if "turn" in f:
        assert {"arm_mse", "gripper_mse", "still_mse", "turn_frames", "turn_rate", "turn_rate_recorded"} <= set(f["turn"]), f["turn"]
    log = [x for x in map(json.loads, open(OUT / "run-page" / "runs" / ids[0] / "metrics.jsonl")) if "value_direct" in x]
    assert log and all(0 <= x["value_bootstrapped_share"] <= 1 for x in log), "no value loss by its target in the log"
    assert f["domain"]["real"]["value_real_n"] == 8 and "value" in f["domain"]["real"] and set(f["robot"]) >= {"widowx", "franka"}, f
    _v2_loader_run([*base, "--seed", "7", "--stop-at", "2"], ids[2])      # another seed: other draws from the mix, the same fixed sets
    other = FV.load(OUT / ids[2] / FV.FILE)["sets"]
    assert {k: v for k, v in other.items() if k != "mix"} == {k: v for k, v in doc["sets"].items() if k != "mix"} and other["mix"] != doc["sets"]["mix"]
    shutil.copy(OUT / ids[2] / FV.FILE, OUT / ids[1] / FV.FILE)
    (OUT / ids[1] / "results.json").unlink()        # as if it had not finished: only the index differs, not --steps
    err = _smoke_fail(base, ids[1])
    assert "other fixed validation frames" in err, err[-2000:]
    return dict(hash=doc["hash"], fixed_seconds=a[4]["fixed_seconds"])


def test_weights_every():
    """--weights-every: the kept file is the checkpoint of the same step in bfloat16 (buffers exact), with the EMA; no later save
    or resume deletes one; the last step has none (final.pt is it); sim_server.py loads it under the run's name."""
    import argparse
    import fnmatch
    import sim_server as SS
    import train as T
    sys.path.insert(0, str(HERE / "box"))
    want = lambda *x: T.parse_args(["--stage", "2b", *x]).weights_every
    assert want("--recipe", "v2") == 50_000 and want() == 0 and want("--recipe", "v2", "--weights-every", "0") == 0
    rid = "keep-weights"
    _fresh(rid)
    base = ["--steps", "6", "--val-every", "0", "--weights-every", "2"]
    _v2_loader_run([*base, "--stop-at", "4"], rid)
    d = OUT / rid / "weights"
    assert sorted(p.name for p in d.iterdir()) == ["step0000002.pt", "step0000004.pt"]
    k = torch.load(d / "step0000004.pt", weights_only=False)
    c = torch.load(OUT / rid / "ckpt" / "latest.pt", weights_only=False)
    first = (d / "step0000002.pt").stat().st_mtime_ns
    m, info = SS.load_model(argparse.Namespace(random=None, ckpt=str(d / "step0000004.pt"), ema=False, tiny=False))
    params = {n for n, _ in m.named_parameters()}
    assert set(k["model"]) == set(c["model"]) and k["step"] == 4 and info["run_id"] == rid and "opt" not in k, info
    for n, v in c["model"].items():
        low = v.is_floating_point() and n in params
        assert k["model"][n].dtype == (torch.bfloat16 if low else v.dtype) and torch.equal(k["model"][n], v.to(k["model"][n].dtype)), n
    shadow = c["eval_ema"]["shadow"]
    assert set(k["ema"]) == set(shadow) and all(torch.equal(k["ema"][n], v.to(torch.bfloat16)) for n, v in shadow.items())
    e, info = SS.load_model(argparse.Namespace(random=None, ckpt=str(d / "step0000004.pt"), ema=True, tiny=False))
    assert info["weights"].startswith("EMA") and all(torch.equal(p, shadow[n].to(torch.bfloat16).to(p.dtype))
                                                     for n, p in e.named_parameters() if n in shadow)
    _v2_loader_run(base, rid)
    assert sorted(p.name for p in d.iterdir()) == ["step0000002.pt", "step0000004.pt"] and (d / "step0000002.pt").stat().st_mtime_ns == first
    assert (OUT / rid / "final.pt").exists()
    text = (HERE / "box" / "hf_runs.py").read_text()
    assert '"weights/*"' in text and fnmatch.fnmatch("weights/step0000002.pt", "weights/*")
    return dict(mb=round((d / "step0000004.pt").stat().st_size / 1e6, 1))


def test_human_video():
    """Human video rows (role video_only) in a batch with robot rows: a batch of them alone has a video loss
    and no action, FAST, ViT-head or value loss; its gradient reaches the video parts and the action expert
    the video tokens run through, and nothing of the value expert or the language model; added to a robot batch they change none of the robot's action and value terms; whatever the
    empty chunk holds, the video tokens do not see it; targets 0.6 and 1.2 s ahead, the robots' at 0.8 and 1.6 s (the default since 24 Dec)."""
    import video_encoder as VE

    def go():
        old = os.environ.get("OPI_V2_MIX")
        os.environ["OPI_V2_MIX"] = "bridge=30,droid=30,fractal=10,so100_v1=20,holoassist=10"
        try:
            mix = _v2_loader_mix()
        finally:
            os.environ.pop("OPI_V2_MIX") if old is None else os.environ.__setitem__("OPI_V2_MIX", old)
        assert "holoassist" in mix.names
        p, enc = prompter(), VE.VideoEncoder("tiny", "cpu", chunk=5)
        rows = lambda name, n: [mix.get(i) for i in _first_rows(mix, name, lambda r: r["video_valid"].all())[:n]]
        human, robot = rows("holoassist", 2), rows("droid", 2)
        ex = [W.v2_example(p, r, S_ALL, None) for r in human + robot]
        assert [e["video_offsets"].tolist() for e in ex] == [[3, 6]] * 2 + [[4, 8]] * 2
        text = p.tok.decode([t for t in ex[0]["ids"] if t != p.pad_id])
        assert "fold the towel" in text.lower() and "human hand" in text, text
        torch.manual_seed(0)
        m = wake(V.build(LM, "2b", weights="random", tiny=True, seed=0, video=V.video_settings(dict(video=True)), v2=S_ALL)).eval()
        with torch.no_grad():
            m.video.video_out.weight.normal_(0, 0.02, generator=torch.Generator().manual_seed(9))
        make = lambda rs: W.encode_video(W.collate([W.v2_example(p, r, S_ALL, None) for r in rs]), enc)
        loss = lambda b: W.Trainer(m, S_ALL).robot_loss(b, torch.Generator().manual_seed(1), step=0,
                                                        video_gen=torch.Generator().manual_seed(3), teacher=None)
        bh = make(human)
        assert not bh["action_mask"].any() and not bh["v_has"].any() and bh["has_video"].all()
        o = loss(bh)
        zero = [k for k in ("flow_n", "fast_n", "vit_n", "value_n", "reason_n") if k in o]
        assert "flow_n" in zero and "value_n" in zero and all(float(o[k]) == 0 for k in zero), {k: float(o[k]) for k in zero}
        assert float(o["video_n"]) == 2 * 2 * V.N_PER_FRAME and float(o["video_sum"].detach()) > 0, sorted(o)
        m.zero_grad()
        o["loss"].backward() if "loss" in o else o["video_sum"].backward()
        g = grads(m)
        assert g["video"] > 0 and not any(g[k] for k in ("value", "vit_head", "fast", "quality", "state", "lm")), g
        # the same numbers in the empty chunk or not: the video tokens cannot read it
        full = [dict(r, actions=np.full_like(r["actions"], 0.7)) for r in human]
        with torch.no_grad():
            a, b_ = loss(bh), loss(make(full))
        assert float(a["video_sum"]) == float(b_["video_sum"])
        # a mixed batch: every term finite, and the policy and value counts are the robots' alone
        with torch.no_grad():
            both, alone = loss(make(robot + human)), loss(make(robot))
        for k in ("flow_n", "fast_n", "value_n"):
            assert float(both[k]) == float(alone[k]), (k, float(both[k]), float(alone[k]))
        assert float(both["flow_n"]) > 0 and float(both["value_n"]) > 0
        assert float(both["video_n"]) == float(alone["video_n"]) + float(o["video_n"])
        one = {k: float(v) for k, v in both.items() if k.endswith(("_sum", "_n")) and np.size(v) == 1}
        assert np.isfinite(list(one.values())).all(), one
        res = W.validate(m, S_ALL, [make(robot + human)], human + robot, p, "cpu", __import__("contextlib").nullcontext(),
                         sample_steps=2, copycat=False)
        return dict(terms={k: round(float(v), 3) for k, v in one.items() if k.endswith("_n")}, grads=g, val=sorted(res))
    return _with_human(go)


def test_human_video_run():
    """train.py --recipe v2 with human video in the mix (OPI_V2_MIX): it trains, validates and logs a video
    loss; its latents are checked at the start as every source's."""
    import source_latent_stats as SLS

    def go():
        rid = "v2-human"
        shutil.rmtree(OUT / rid, ignore_errors=True)
        shutil.rmtree(OUT / "run-page" / "runs" / rid, ignore_errors=True)
        out = _v2_loader_run(["--steps", "6", "--val-every", "3"], rid,
                             OPI_V2_MIX="bridge=20,droid=20,fractal=10,so100_v1=10,holoassist=40")
        assert "latents holoassist (" in out and "FAST coverage holoassist" in out, out[-3000:]
        met = metrics(OUT / "run-page", rid)
        assert np.isfinite(met[6]["loss"]["video"]) and np.isfinite(met[6]["loss"]["flow"])
        return dict(step6=met[6]["loss"])
    assert SLS
    return _with_human(go)


# ---------- tracked human hands (stages/06-v2-data, role human_pose) ----------
def test_human_hands():
    """Human rows with wrist poses: the tag says which hands there are; the step is the instruction, or a written
    <subtask> and nothing else, never cut; the task text has 48 tokens; the flow and ViT losses
    count, a hidden hand does not, and there is no value loss."""
    import tempfile
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import stats_v2
    import test_human1m as TM
    import v2_frames as F
    from load_options import LoadOptions
    s, p, out = dict(S_ALL, act_dim=32), prompter(), {}
    with tempfile.TemporaryDirectory() as tmp:
        TM.store(tmp)
        stats_v2.human_pose_stats(Path(tmp))
        src = F.V2Source(F.V2Frames("human1m_studio", "train", root=tmp, options=LoadOptions(idle=1.0)), video="zeros")
        big = lambda x: dict(x, image=np.full((256, 256, 3), 90, np.uint8), past_images=np.full((W.N_PAST, 256, 256, 3), 90, np.uint8))
        both, right = big(src.get(3)), big(src.get(15))
    dec = lambda e: p.tok.decode([t for t in e["ids"] if t != p.pad_id])
    r = dict(role="task", subtask="Pick up a cup", subtask_only=True)
    for mode, want in (("full", "<subtask>pick up a cup</subtask>\n"), ("subtask", "<subtask>pick up a cup</subtask>\n"), ("none", "")):
        e = W.v2_example(p, dict(both, reason=r), s, None, mode=mode)
        assert p.tok.decode([t for t in e["reason_tgt"] if t >= 0]) == want, mode
        assert "Robot: human two hands\n" in dec(e) and "<think>" not in dec(e) and "<effort>" not in dec(e)
    assert "Robot: human right hand\n" in dec(W.v2_example(p, right, s, None))
    n = lambda k: "pick " + "up " * k
    for k, kept in ((30, True), (60, False)):
        e = W.v2_example(p, dict(both, reason=dict(r, subtask=n(k))), s, None, mode="full")
        got = p.tok.decode([t for t in e["reason_tgt"] if t >= 0])
        assert got.endswith("</subtask>\n") if kept else got == "", (k, got)
    long = dict(both, instruction=n(80), reason=None)
    out["task_tokens"] = [len(W.v2_example(p, dict(long, embodiment=e), s, None)["ids"]) for e in ("human_hands", "yam")]
    assert dec(W.v2_example(p, long, s, None)).count("up") == dec(W.v2_example(p, dict(long, embodiment="yam"), s, None)).count("up") + 16
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=s).eval()
    junk = dict(right, actions=np.where(right["action_dim_mask"], right["actions"], 0.7))
    with torch.no_grad():
        o = {k: W.Trainer(m, s).robot_loss(W.collate([W.v2_example(p, x, s, None)]), torch.Generator().manual_seed(1), step=0,
                                           video_gen=torch.Generator().manual_seed(3), teacher=None)
             for k, x in (("both", both), ("right", right), ("junk", junk))}
    out["flow_n"] = {k: float(v["flow_n"]) for k, v in o.items()}
    assert set(out["flow_n"].values()) == {8.0}, out                # eight steps, averaged over the numbers that are there
    assert all(float(v["vit_sum"]) > 0 and float(v["value_n"]) == 0 and np.isfinite(float(v["flow_sum"])) for v in o.values())
    assert float(o["right"]["vit_sum"]) == float(o["junk"]["vit_sum"])      # a hidden hand's numbers count for nothing
    return out


def test_robot_steps():
    """A robot store that declares its annotators' steps (info.json, step_texts), through the loader and v2_example: the task as the
    instruction, the row's "<subtask>" as the only written text, the value entry as before; without the word, the same store writes nothing."""
    import tempfile
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_step_texts as TS
    import test_yam as TY
    import v2_frames as F
    s, p = dict(S_ALL, act_dim=32), prompter()
    root = TS.robot()
    off = F.V2Source(TY.frames_of(root, "droid", idle=0), video="zeros")
    TS.declare(root, "droid")
    on = F.V2Source(TY.frames_of(root, "droid", idle=0), video="zeros")
    big = lambda x: dict(x, image=np.full((256, 256, 3), 90, np.uint8), past_images=np.full((W.N_PAST, 256, 256, 3), 90, np.uint8))
    dec = lambda e: p.tok.decode([t for t in e["ids"] if t != p.pad_id])
    said = lambda e: p.tok.decode([t for t in e["reason_tgt"] if t >= 0])
    n, wrote = 0, set()
    for i in range(0, 60, 4):                          # episode 0: a step in rows 0-9 and from 40 on, none between
        step = TS.STEPS[0] if i < 10 else TS.STEPS[3] if i >= 40 else None
        for mode in ("full", "subtask", "none"):
            a, b = (W.v2_example(p, big(x.get(i, i)), s, None, mode=mode) for x in (on, off))
            want = f"<subtask>{step}</subtask>\n" if step and mode != "none" else ""
            assert said(a) == want and said(b) == "", (i, mode, said(a), said(b))
            assert dec(a).replace(want, "") == dec(b) and "Task: Pour the water" in dec(a), dec(a)
            assert not any(x in dec(a) for x in ("<think>", "<effort>", "<memory>", "<motion>", "think", "memory"))
            assert a["v_has"] and all(a[k] == b[k] for k in ("vlen", "v_return", "v_task", "v_frame", "v_success", "embodiment")), "the value expert's side is the same"
            assert a["ids"][:a["vlen"]] == b["ids"][:b["vlen"]] and np.array_equal(a["actions"], b["actions"])
            n, wrote = n + 1, wrote | {want}
    assert len(wrote) == 3
    # a draw with a wrong instruction trains V alone and writes nothing; a step over the cap is left out, never cut
    x = big(on.get(0, 0))
    e = W.v2_example(p, dict(x, value=dict(x["value"], wrong_instruction=True, success=False)), s, None, mode="full")
    assert said(e) == "" and "<subtask>" not in dec(e)
    TS.with_steps(root, "droid", [[0], [0], [0], [0]], [["pick " + "up " * 60], ["pick " + "up " * 30], [""], [None]])
    f = F.V2Source(TY.frames_of(root, "droid", idle=0), video="zeros")
    at = [int(np.flatnonzero(f.f.ep == e)[0]) for e in (0, 1, 2)]
    got = [said(W.v2_example(p, big(f.get(f.pos_of[i] if f.rows is not None else i, 1)), s, None, mode="full")) for i in at]
    assert got[0] == got[2] == "" and got[1].endswith("</subtask>\n") and got[1].count("up") == 30, got
    # what the reasoning mode draws in training: a written step in most draws, the plain sample in the others
    rate = np.mean([said(W.v2_example(p, big(on.get(0, k)), s, np.random.default_rng(k))) != "" for k in range(60)])
    assert abs(rate - sum(W.REASON_SPLIT[:2])) < 0.2, rate
    return dict(samples=n, written=round(float(rate), 2))


# ---------- the actions read the clean current-frame latent (V2.md, section 5g) ----------
S_LAT = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32,
                                  pad_mask=1, action_latent=1))


def latent_model(adarms=False, s=None):
    """A tiny float32 model with the route open and its zero-initialised video parts awake, so that a
    leak through the adaptive norms or the video rows would show."""
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=s or S_LAT,
                video=V.video_settings(dict(video=True, action_latent=1, action_adarms=adarms))).eval()
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for t in (m.video.time_proj[-1].weight, m.video.video_out.weight, m.video.offsets, m.video.final_offset):
            t.normal_(0, 0.05, generator=g)
        m.video.video_in.weight.normal_(0, 0.1, generator=g)
    return wake(m)


def latent_rows():
    """Raw Bridge samples: two with cached latents (targets inside; t + 10 past the end, so padded action
    steps too) and one outside the latent cache."""
    from common import Paths
    from latents import LatentCache
    src = source(fps=5)
    src.latents = LatentCache(paths=Paths(DATA))
    f = src.f
    c = np.isin(f.ep, src.latents.episodes("train"))
    left = f.row_len - 1 - f.frame
    pick = [np.flatnonzero(c & (left >= 10))[0], np.flatnonzero(c & (left < 5))[0], np.flatnonzero(~c)[0]]
    return [src.get(int(i)) for i in pick]


def _ctx(m, b):
    _, img = W.image_tokens(m, b, False)
    _, kv = m.lm(W.lm_inputs(m, b, img, torch.zeros(len(b["ids"]))), b["attn"], b["pos"], capture=True)
    return m.expert.context(kv, b["pos"], b["read_mask"], m.lm.rope), kv


@torch.no_grad()
def test_action_latent_mask():
    """The route and its limits, float32 on the CPU, in the training pass with every video part awake
    (with and without --action-adarms): another clean current-frame latent changes that sample's
    actions and no other's; other future latents, video noise, video times or target offsets leave
    every action bit-identical (no leak through the clean rows either: they too are bit-identical);
    other actions leave the clean rows and the LM's prefix bit-identical; padded steps' content
    (--pad-mask) still reaches no real action; a sample without a latent ignores its placeholder. The
    pass without noisy tokens (run time) gives the training pass's actions."""
    p, raws = prompter(), latent_rows()
    b = W.collate([W.v2_example(p, r, S_LAT, None) for r in raws])
    assert b["has_clean"].tolist() == [True, True, False] and not bool(b["action_valid"][1].all())
    worst = 0.0
    for adarms in (False, True):
        m = latent_model(adarms)
        ctx, _ = _ctx(m, b)
        g = torch.Generator().manual_seed(1)
        x = torch.randn(b["actions"].shape, generator=g)
        tau = torch.tensor([0.3, 0.6, 0.9])
        N = V.N_PER_FRAME

        def run(bb=b, x=x, seed=3, **over):
            vd = {**m.video_draws(bb, torch.Generator().manual_seed(seed), dual=True), **over}
            v, ex = m.expert(ctx, V.mask_dims(x, bb), tau, bb["state"], bb["act_pos"], m.lm.rope,
                             video=m.video_inputs(bb, vd, tau), act_keys=bb["action_valid"])
            return v, ex["video_h"]
        v0, h0 = run()
        # nothing noisy or future reaches the actions or the clean rows
        lat = b["latents"].clone()
        lat[:, 1:] = torch.randn(lat[:, 1:].shape, generator=g) * 3
        huge = m.video_draws(b, torch.Generator().manual_seed(3), dual=True)["x_noisy"] * 1e3
        for name, (v, h) in dict(future=run(dict(b, latents=lat)), noise_and_times=run(seed=8), huge=run(x_noisy=huge),
                                 offsets=run(dict(b, video_offsets=torch.tensor([[2, 7]] * 3)))).items():
            assert torch.equal(v, v0), name
            assert torch.equal(h[:, :N], h0[:, :N]), name
            assert not torch.equal(h[:, N:], h0[:, N:]), name           # the change did reach the noisy rows
        # the clean latent does, in its own sample; a sample without one ignores the placeholder
        for r in range(3):
            lat = b["latents"].clone()
            lat[r, 0] += torch.randn(lat[r, 0].shape, generator=g)
            v, _ = run(dict(b, latents=lat))
            changed = [float((v[k] - v0[k]).abs().max()) for k in range(3)]
            assert all((c > 1e-4) if (k == r and r < 2) else c == 0 for k, c in enumerate(changed)), (r, changed)
        # the actions reach the noisy rows, never the clean ones
        v, h = run(x=x + 1)
        assert torch.equal(h[:, :N], h0[:, :N]) and not torch.equal(h[:, N:], h0[:, N:]) and not torch.equal(v, v0)
        # padded steps
        pad = ~b["action_valid"]
        v, h = run(x=torch.where(pad[..., None], x + 5, x))
        assert torch.equal(v[~pad], v0[~pad]) and torch.equal(h, h0) and not torch.equal(v[pad], v0[pad])
        # run time: the clean tokens alone
        alone = m.action_velocity(ctx, x, tau, b)
        worst = max(worst, float((alone - v0).abs().max()))
        plain = latent_model(adarms)
        plain.skip_clean_latent = True
        skipped = plain.action_velocity(ctx, x, tau, b)
        assert torch.allclose(skipped[2], v0[2], atol=1e-5) and not torch.allclose(skipped[0], v0[0], atol=1e-4)
    assert worst < 1e-5, worst
    # the LM's prefix reads neither actions nor latents
    m = latent_model()
    b2 = dict(b, actions=b["actions"] + 1, latents=b["latents"] * 2,
              fast_code=torch.where(b["fast_code"] >= 0, (b["fast_code"] + 7) % 1000, b["fast_code"]))
    (_, k1), (_, k2) = _ctx(m, b), _ctx(m, b2)
    rm = b["read_mask"]
    assert all(torch.equal(x1[rm], x2[rm]) for q1, q2 in zip(k1, k2) for x1, x2 in zip(q1, q2))
    # the route closed is the model of before: no action reads the clean latent
    old = V.build(LM, "2b", weights="random", tiny=True, seed=0, video=V.video_settings(dict(video=True)), v2=S_ALL).eval()
    ctx, _ = _ctx(old, b)
    t = torch.full((3,), 0.5)
    f = lambda bb: old.expert(ctx, b["actions"], t, b["state"], b["act_pos"], old.lm.rope, act_keys=b["action_valid"],
                              video=old.video_inputs(bb, old.video_draws(bb, torch.Generator().manual_seed(3)), t))[0]
    assert torch.equal(f(b), f(dict(b, latents=b["latents"] + 1)))
    return dict(train_vs_run_time=worst)


def test_action_latent_batches():
    """Where the clean latent comes from. A policy sample whose video target is dropped still gets its
    current frame encoded (has_clean True, has_video False, no video loss); a wrong-instruction
    negative does not; the vision-gradient check's slice (head) hides latents it did not encode; a
    batch still holding frames is refused; the flow loss trains the clean tokens' input; the flow
    loss is the same whether samples without latents run the noisy tokens (several GPUs) or not; and
    train.py's flag (on under --recipe v2, off elsewhere, refused without what it needs or on a
    resume with another value)."""
    import train as T
    import video_encoder as VE
    p, raws = prompter(), latent_rows()
    r = {k: v for k, v in raws[0].items() if k not in ("latents", "has_clean")}
    g = np.random.default_rng(0)
    r.update(video_frames=g.integers(0, 256, (3, 256, 256, 3), dtype=np.uint8), has_video=False,
             video_valid=np.array([True, False]))
    neg = W.wrong_instruction(r, "put the spoon in the pot")
    b = W.collate([W.v2_example(p, x, S_LAT, None) for x in (raws[0], r, neg)])
    assert b["has_clean"].tolist() == [True, True, False] and b["has_video"].tolist() == [True, False, False]
    assert b["video_rows"].tolist() == [1]
    off = W.collate([W.v2_example(p, x, S_ALL, None) for x in (raws[0], r, neg)])
    assert "has_clean" not in off and "video_frames" not in off             # the route closed: as before
    assert W.head(b, 2)["has_clean"].tolist() == [True, False] and b["has_clean"].tolist() == [True, True, False]
    m = latent_model()
    enc = VE.VideoEncoder("tiny", "cpu")
    for bad, needle in ((lambda: W.clean_ready(m, b), "latent_encoder"),
                        (lambda: W.Trainer(m, S_LAT).policy_loss(b, torch.Generator().manual_seed(1)), "clean_ready")):
        try:
            bad()
            raise AssertionError("a batch without its clean latents went through")
        except RuntimeError as e:
            assert needle in str(e), e
    m.latent_encoder = enc
    be = W.clean_ready(m, b)
    assert be["latents"][1, 0].any() and not be["latents"][2].any() and torch.equal(be["latents"][0], b["latents"][0])
    assert not any("latent_encoder" in k for k in m.state_dict()) and W.clean_ready(m, be) is be
    out = {}
    for uni in (False, True):
        m.uniform_video = uni
        m.zero_grad()
        o = W.Trainer(m, S_LAT).robot_loss(be, torch.Generator().manual_seed(1), step=0,
                                           video_gen=torch.Generator().manual_seed(3))
        o["flow_sum"].backward()
        out[uni] = float(o["flow_sum"].detach())
        assert o["video_n"] == V.video_tokens(be) and float(m.video.video_in.weight.grad.abs().sum()) > 0
        assert float(m.video.video_out.weight.grad.abs().sum() if m.video.video_out.weight.grad is not None else 0) == 0
    assert abs(out[True] / out[False] - 1) < 1e-5, out
    base = ["--stage", "2b", "--init", "none"]
    v2 = base + ["--recipe", "v2"]
    assert [T.parse_args(x).action_latent for x in (base, base + ["--video"], v2, v2 + ["--no-video"], v2 + ["--no-video-context"],
                                                    v2 + ["--v2-data", "a:b"], v2 + ["--v2-data", "a:b", "--video-all", "0"],
                                                    v2 + ["--action-latent", "0"])] == [0, 0, 1, 0, 0, 1, 0, 0]
    import contextlib
    import io
    for x in (base + ["--video"], v2 + ["--no-video"], v2 + ["--v2-data", "a:b", "--video-all", "0"]):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                T.parse_args(x + ["--action-latent", "1"])
            raise AssertionError(f"took {x}")
        except SystemExit:
            pass
    a = T.parse_args(v2)
    was = dict(vars(a))
    T.check_resume_args(a, was)
    was.pop("action_latent")
    try:
        T.check_resume_args(a, was)
        raise AssertionError("resumed a run without the route with it on")
    except SystemExit as e:
        assert "action_latent" in str(e)
    return dict(flow=out)


def test_serve_action_latent():
    """Inference: the chunk comes from the current picture alone. With every part of the video denoiser
    broken (its draws, its pass, its output layer), v2.act_plan still acts, for one and several
    candidates and with guidance; another picture for the encoder alone changes the chunk; the chunk is
    the one a training sample with the same frame gives. sim_server.py follows the checkpoint by
    default (the encoder it trained with, the whole frame also when --center-crop crops the policy's
    view, a store's own latent statistics), --clean-latent skip serves without an encoder, a v1
    checkpoint refuses the flag, and a checkpoint without the route is served as before."""
    import sim_server as SS
    import video_encoder as VE
    m = latent_model()
    enc = VE.VideoEncoder("tiny", "cpu")
    m.latent_encoder = enc

    def boom(*a, **k):
        raise RuntimeError("the video denoiser ran")
    m.video_draws = m.video_pass = m.video.video_out.forward = boom
    p = prompter()
    raw = {k: v for k, v in latent_rows()[0].items() if k not in ("latents", "has_video", "has_clean", "video_valid")}
    raw.update(reason=None, value=None, action_mask=np.ones(V.CHUNK, bool))
    nz = torch.randn(3, V.CHUNK, 32, generator=torch.Generator().manual_seed(0))
    kw = dict(q=1.0, steps=3)
    one = W.act_plan(m, p, raw, S_LAT, noise=nz[:1], **kw)["actions"]
    assert enc.frames == 1                                               # the current frame, and no other
    three = W.act_plan(m, p, raw, S_LAT, noise=nz, cfg=2.0, **kw)
    assert enc.frames == 2 and three["chunks"].shape[0] == 3
    assert torch.allclose(W.act(m, p, raw, S_LAT, q=1.0, noise=nz[:1], steps=3)[0][:, :7], one[:, :7], atol=1e-5)
    other = np.random.default_rng(1).integers(0, 256, raw["image"].shape, dtype=np.uint8)
    moved = W.act_plan(m, p, dict(raw, video_frames=other[None], has_video=False), S_LAT, noise=nz[:1], **kw)["actions"]
    assert float((moved - one).abs().max()) > 1e-4
    train = dict(raw, video_frames=np.stack([raw["image"], other, other]), has_video=True)        # a training sample
    assert torch.allclose(W.act_plan(m, p, train, S_LAT, noise=nz[:1], **kw)["actions"], one, atol=1e-6)
    m.skip_clean_latent = True
    skip = W.act_plan(m, p, raw, S_LAT, noise=nz[:1], **kw)["actions"]
    assert float((skip - one).abs().max()) > 1e-4
    # the policy server
    tmp = Path(tempfile.mkdtemp(prefix="opi-latserve-"))
    try:
        path = tmp / "final.pt"
        args = dict(SS.RANDOM_V2, lm=LM, stage="2b", tiny=True, video=True, action_latent=1, video_encoder="auto",
                    latent_stats="per_source", latent_stats_used={})
        sd = m.state_dict()
        torch.save(dict(model=sd, args=args, step=1), path)
        from loader import BridgeFrames
        st = BridgeFrames("train", root=DATA, normalise=False)[int(raw["index"])]["state"]
        n7 = nz[0, :, :7].numpy()
        call = lambda pol: pol.act_v2(raw["image"], st, raw["instruction"], n7, raw["past_images"], raw["past_valid"])["chunk_norm"]
        pol = _policy(path)
        assert pol.info["v2"]["clean_latent"] == "read" and pol.vla.clean_route()
        full = pol.noises(n7)[:1]
        m.skip_clean_latent = False
        want = lambda **k: W.act_plan(m, p, dict(raw, **k), S_LAT, noise=full, q=0.0, steps=4)["actions"][:, :7].numpy()
        assert np.allclose(call(pol), want(), atol=1e-5)
        crop = _policy(path, center_crop=0.8)
        cv = lambda f: SS.center_crop(f, 0.8)
        assert np.allclose(call(crop), want(image=cv(raw["image"]), past_images=np.stack([cv(f) for f in raw["past_images"]]),
                                            video_frames=raw["image"][None], has_video=False), atol=1e-5)
        # a run with --video-augment 1: the encoder gets the policy's own view
        torch.save(dict(model=sd, args=dict(args, video_augment=1), step=1), path)
        own = _policy(path, center_crop=0.8)
        assert np.allclose(call(own), want(image=cv(raw["image"]), past_images=np.stack([cv(f) for f in raw["past_images"]]),
                                           video_frames=cv(raw["image"])[None], has_video=False), atol=1e-5)
        assert not np.allclose(call(own), call(crop), atol=1e-5)
        torch.save(dict(model=sd, args=args, step=1), path)
        sk = _policy(path, clean_latent="skip")
        assert sk.info["v2"]["clean_latent"] == "skipped" and sk.vla.latent_encoder is None
        m.skip_clean_latent = True
        assert np.allclose(call(sk), want(), atol=1e-5) and not np.allclose(call(sk), call(pol), atol=1e-4)
        assert _client_module().v2_tag(sk.info["v2"]) == "-q0-nolatent" and _client_module().v2_tag(pol.info["v2"]) == "-q0"
        # a robot's store: its own statistics, checked against the run's
        import types
        store = tmp / "droid"
        (store / "meta").mkdir(parents=True)
        mean, std = np.full(V.LAT_C, 0.3), np.full(V.LAT_C, 2.0)
        (store / "meta" / VE.STATS_FILE).write_text(json.dumps(dict(mean=mean.tolist(), std=std.tolist())))
        pol.norm, bridge = SS.RobotNorm.__new__(SS.RobotNorm), pol.norm
        ns = types.SimpleNamespace(data_root=None, robot_store=str(store))
        pol.info["latent"]["latent_stats_used"] = {"droid": VE.stats_hash(mean, std)}
        pol.setup_latent(ns, "auto")
        assert np.allclose(pol.latent_stats, np.stack([mean, std]))
        pol.info["latent"]["latent_stats_used"] = {"droid": "0" * 12}
        for f in (lambda: pol.setup_latent(ns, "auto"), lambda: (store / "meta" / VE.STATS_FILE).unlink() or pol.setup_latent(ns, "auto")):
            try:
                f()
                raise AssertionError("took other latent statistics, or none")
            except SystemExit:
                pass
        # closed route; v1
        torch.save(dict(model=sd, args=dict(args, action_latent=0), step=1), path)
        old = _policy(path)
        assert old.info["v2"]["clean_latent"] == "none" and old.vla.latent_encoder is None and np.isfinite(call(old)).all()
        v1 = V.build(LM, "2b", weights="random", tiny=True, seed=0)
        torch.save(dict(model=v1.state_dict(), args=dict(lm=LM, stage="2b", tiny=True), step=0), path)
        try:
            _policy(path, clean_latent="skip")
            raise AssertionError("v1 took --clean-latent")
        except SystemExit as e:
            assert "run-v2" in str(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(latent_moves_chunk=float((moved - one).abs().max()))


# ---------- sizes ----------
# ---------- the image-text stream (V2.md, section 2) ----------
def _refused(fn, *words):
    """fn() must stop with SystemExit (or an argparse error) that names every word."""
    import contextlib
    import io
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            fn()
    except SystemExit as e:
        text = err.getvalue() + str(e)
        assert all(w in text for w in words), text[-1500:]
        return text
    raise AssertionError(f"not refused: {words}")


def test_image_text_ratio():
    """--text-ratio (0.25 under --recipe v2) and the 2b-v2 mix, on the made-up records plus made-up pool sets: the
    steps that take a batch, a resume's place in the stream, v2_stage_reads.text_draws, the shares, the refusals."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import imagetext_loader as IT
    import train as T
    sys.path.insert(0, str(HERE / "modal"))
    import v2_stage_reads as R
    v2 = ["--stage", "2b", "--recipe", "v2"]
    got = lambda *x: (lambda a: (a.text_every, a.mix))(T.parse_args([*x]))
    assert got(*v2) == (4, "2b-v2") and T.parse_args(v2).text_ratio == 0.25
    m, v1 = IT.MIXES["2b-v2"], IT.MIXES["2b"]
    assert abs(sum(m.values()) - 1) < 1e-9 and v1 == dict(bridge_grounding=0.40, robot_grounding=0.20, spatial_small=0.15, vqa=0.13, captions=0.12)
    # passes over each bucket in the launch run (records after every repair, as train.py counted them on the training volume on 27 Dec; eo: its manifest): none above 22
    records = dict(bridge_grounding=2_026_540, robot_grounding=196_347, eo_grounding=91_416, spatial_large=483_613, vqa=112_426, captions=199_829)
    assert set(m) == set(records)
    passes = {k: 750_000 / got(*v2)[0] * 256 * m[k] / n for k, n in records.items()}
    assert max(passes.values()) <= 22, passes
    passes = {k: round(x, 1) for k, x in passes.items()}
    assert passes == dict(bridge_grounding=13.1, robot_grounding=20.8, eo_grounding=21.0, spatial_large=17.9, vqa=21.3, captions=21.6), passes
    weight = lambda *x: T.parse_args([*x]).text_weight
    assert weight(*v2) == T.V2_TEXT_WEIGHT == 0.4 and weight(*v2, "--text-weight", "0.1") == 0.1 and weight("--stage", "2b") == 0.1      # v1's is as it was
    assert weight(*v2, "--high-text-weight") == 0.4 and weight("--stage", "2b", "--high-text-weight") == 0.3
    assert got(*v2, "--text-ratio", "0.5")[0] == 2 and got(*v2, "--text-ratio", "1")[0] == 1
    assert got(*v2, "--text-every", "3")[0] == 3 and got(*v2, "--text-batch", "128", "--text-ratio", "0.25")[0] == 2
    assert got("--stage", "2b") == (1, "2b") and got("--stage", "2a", "--recipe", "v2") == (1, "2a")
    for bad in ("0.3", "0", "-1", "2"):
        _refused(lambda: T.parse_args([*v2, "--text-ratio", bad]), "whole number")
    _refused(lambda: T.parse_args([*v2, "--text-ratio", "0.5", "--text-every", "2"]), "give one of them")
    _refused(lambda: T.parse_args(["--stage", "2a", "--text-ratio", "0.5"]), "belongs to stage 2b")

    tmp = Path(tempfile.mkdtemp(prefix="opi-pool-"))
    try:
        (tmp / "derived").mkdir()
        (tmp / "derived" / "imagetext").symlink_to(DATA / "derived" / "imagetext")
        a = T.parse_args([*v2, "--batch", "8", "--micro-batch", "4", "--data-root", str(tmp)])
        _refused(lambda: T.text_records(a, tmp), "needs eo, refspatial2d", "--mix 2b")
        rec = tmp / IT.POOL_RECORDS
        rec.mkdir(parents=True)
        t = pq.read_table(DATA / "derived" / "imagetext" / "index.parquet")
        t = t.filter(pc.equal(t["split"], "train")).slice(0, 60)
        put = lambda c, v: t.set_column(t.schema.get_field_index(c), c, pa.array(v))
        for c, v in (("id", [f"pool-{i}" for i in range(60)]), ("source", ["refspatial2d"] * 60), ("group", ["C"] * 60),
                     ("split", ["train"] * 55 + ["heldout"] * 5)):
            t = put(c, v)
        t = t.append_column("image_key", pa.array(["k"] * 60))           # the pool's records have more columns
        pq.write_table(t, rec / "refspatial2d-000.parquet")
        _refused(lambda: T.text_records(a, tmp), "needs eo of the grounding pool", "v2_eo_grounding.py")       # each set is asked for
        eo = tmp / IT.POOL_HOME["eo"]
        (eo / "records").mkdir(parents=True)
        g = t.slice(0, 40)
        for c, v in (("id", [f"eo-{i}" for i in range(40)]), ("source", ["eo"] * 40), ("group", ["G"] * 40)):
            g = g.set_column(g.schema.get_field_index(c), c, pa.array(v))
        pq.write_table(g, eo / "records" / "eo-000.parquet")
        (eo / "manifest.json").write_text(json.dumps(dict(records=40)))
        recs = T.text_records(a, tmp)
        plain = IT.ImageTextRecords("train", root=tmp)
        assert len(recs) == len(plain) + 55 + 40 and recs[len(recs) - 1]["image"].shape == (256, 256, 3)
        n = IT.mix_counts(recs, a.mix)
        small = IT.mix_counts(plain, "2b")["spatial_small"]["records"]
        assert n["spatial_large"]["records"] == small + 55 and n["spatial_large"]["share"] == IT.MIXES["2b-v2"]["spatial_large"]
        assert n["eo_grounding"] == dict(records=40, share=IT.MIXES["2b-v2"]["eo_grounding"])
        assert not (IT.mix_weights(recs, "2b") > 0)[np.isin(recs.source, ["refspatial2d", "eo"])].any()       # v1's mix is as it was
        pq.write_table(put("source", ["gqa"] * 60), rec / "refspatial2d-001.parquet")
        try:
            T.text_records(a, tmp)
            raise RuntimeError("a wrong set was taken")
        except ValueError as e:
            assert "expected only refspatial2d" in str(e)

        # train.py's stream, run straight and resumed at every step, against the staged draws
        w = IT.mix_weights(recs, a.mix)
        def stream(at):
            pos = T.text_steps(at, a.text_every) * a.text_batch
            return iter(T.Numbered(T.ResumableWeighted(w, a.seed, pos), pos))
        def used(at, to):
            it, out = stream(at), []
            for s_ in range(at, to):
                if T.text_steps(s_ + 1, a.text_every) > T.text_steps(s_, a.text_every):
                    out.append([next(it) for _ in range(a.text_batch)])
            return out
        whole = used(0, 21)
        assert len(whole) == 21 // a.text_every == 5       # at the launch's 0.25
        for cut in range(22):
            assert used(0, cut) + used(cut, 21) == whole, cut
        flat = [x for b in whole for x in b]
        assert R.text_draws(recs, a, 21) == flat and R.text_draws(recs, a, 21, 3)[:len(flat)] == flat
        assert len(R.text_draws(recs, a, 21, 3)) == (len(whole) + 3) * a.text_batch
        return dict(shares={k: v["share"] for k, v in n.items()})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_vit_text_required():
    """--vit-head-text on Bridge: the v2 loader's samples carry the cached instruction embedding (plain, thinned and
    the same row's), and train.py stops when the cache is missing, lacks an instruction, or was dropped by the loader."""
    import types
    import train as T
    from batches import require_text_table
    from loader import BridgeFrames
    smoke_data.make_v2_root(DATA)
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import v2_frames as F
    keep = {k: os.environ.get(k) for k in ("OPI_V2_LABELS", *NO_FILTERS)}
    os.environ.update(NO_FILTERS, OPI_V2_LABELS="off")
    tmp = Path(tempfile.mkdtemp(prefix="opi-vittext-"))
    try:
        a = types.SimpleNamespace(data_root=str(DATA), video_all=0, reasoning=0, seed=3, smoke=True, vit_head_text=True,
                                  vit_text_dropout=0.5)
        table = np.load(DATA / "datasets" / "bridge_jpeg" / "meta" / "text_siglip2_base.npy")
        for idle in ("off", "4"):
            os.environ["OPI_V2_IDLE"] = idle
            mix = F.build_mix("train", a, weights=F.DEFAULT_MIX)
            b = mix.sets[mix.names.index("bridge")]
            seen = {True: 0, False: 0}
            for k in range(len(b)):
                s = b.get(k)
                row = b.f.text_row.get(s["instruction"], -1)
                assert s["has_text"] == (row >= 0) and np.array_equal(s["text_emb"], table[row] if row >= 0 else 0 * table[0])
                seen[bool(s["has_text"])] += 1
            assert seen[True] and seen[False], seen          # the made-up cache leaves one instruction out
            drops = [b.get(int(np.flatnonzero([b.get(k)["has_text"] for k in range(len(b))])[0]), d)["has_text"] for d in range(200)]
            assert 60 < sum(drops) < 140
            line = T.vit_text_report(mix, smoke=True)
            assert "cached embeddings on bridge, " in line and "null vector" not in line, line
        b.base.text = None
        _refused(lambda: T.vit_text_report(mix), "bridge", "--no-vit-head-text")
        a.vit_head_text = False
        assert "text_emb" not in F.build_mix("train", a, weights=F.DEFAULT_MIX).sets[0].get(0)
        a.vit_head_text = True

        # a root of links to the same data without the cache, then with an incomplete one
        for d in ("datasets/v2", "datasets/bridge_latents", "derived", "datasets/bridge_jpeg/data", "datasets/bridge_jpeg/frames", "smoke.json"):
            (tmp / d).parent.mkdir(parents=True, exist_ok=True)
            (tmp / d).symlink_to(DATA / d)
        meta = tmp / "datasets" / "bridge_jpeg" / "meta"
        meta.mkdir()
        for f in (DATA / "datasets" / "bridge_jpeg" / "meta").iterdir():
            if not f.name.startswith("text_siglip2_base"):
                (meta / f.name).symlink_to(f)
        a.data_root = str(tmp)
        _refused(lambda: F.build_mix("train", a, weights=F.DEFAULT_MIX), "Bridge needs its cached instruction embeddings", "p7_text.py")
        env = {**ENV, "PYTHONPATH": str(smoke_data.V2_DATA), "OPI_V2_ALLOW_NO_FAST": "1", "OPI_V2_LABELS": "off",
               "OPI_V2_RESEARCH_UNFILTERED": "1", **NO_FILTERS}
        for data in ("bridge", "v2_frames:source"):
            p = subprocess.run([sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM,
                                "--v2-data", data, "--run-id", "v2-notext", "--steps", "2", "--data-root", str(tmp), "--out",
                                str(tmp / "out"), "--page-out", str(tmp / "page"), "--allow-mix-drift"], cwd=V.REPO, env=env,
                               capture_output=True, text=True)
            assert p.returncode != 0 and "Bridge needs its cached instruction embeddings" in p.stderr, (data, p.stderr[-2000:])
        for n in ("npy", "parquet"):
            (meta / f"text_siglip2_base.{n}").symlink_to(DATA / "datasets" / "bridge_jpeg" / "meta" / f"text_siglip2_base.{n}")
        frames = BridgeFrames("train", root=tmp)
        assert require_text_table(frames, smoke=True).shape == table.shape
        _refused(lambda: require_text_table(frames), "have no cached embedding")
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        shutil.rmtree(tmp, ignore_errors=True)


def test_bridge_v2_switches():
    """The v2 mix leaves Bridge's listed episodes out, wraps the 2 pi jumps of its yaw and shows the texts without the scene's
    name, with their own embedding row, its reasoning labels too; BridgeFrames and load_reasoning as v1 calls them read what is stored
    (episode_faults.py)."""
    import contextlib
    import io
    import types
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path[:0] = [str(smoke_data.V2_DATA)]
    import episode_faults as E
    import test_v2_fixes as TF
    import v2_frames as F
    from loader import BridgeFrames
    tmp = Path(tempfile.mkdtemp(prefix="opi-bridge-v2-"))
    ep = lambda k, text, split="train": dict(episode_index=k, src="bridge_teleop", instruction=text, has_instruction=True, length=12, split=split)
    TF.bridge_v1_store(tmp, [ep(0, "put knife in pot cardboard fence"), ep(1, "put eggplant in pot or pan"), ep(3, "put the pot down"),
                             ep(5, "open small4fbox flaps", "val")])
    p, meta = tmp / "datasets/bridge_jpeg/data/chunk-000.parquet", tmp / "datasets/bridge_jpeg/meta"
    t = pq.read_table(p)
    A = t["action"].combine_chunks().flatten().to_numpy().reshape(len(t), 7).copy()
    A[3, 5] = 2 * np.pi - 0.05
    pq.write_table(t.set_column(t.column_names.index("action"), "action", pa.FixedSizeListArray.from_arrays(pa.array(A.reshape(-1)), 7)), p)
    (tmp / "list.csv").write_text("source,episode,split,fault,n_rows,set,detail\nbridge,1,train,wrong_text,12,,\n")
    texts = ["put knife in pot cardboard fence", "put eggplant in pot or pan", "put the pot down", "open small4fbox flaps"]
    vec = lambda x: np.random.default_rng(list(x.encode())).normal(0, 1, 768).astype(np.float32)
    a = types.SimpleNamespace(data_root=str(tmp), video_all=0, reasoning=0, seed=0, smoke=False, vit_head_text=True, vit_text_dropout=0.0)
    keep = {k: os.environ.get(k) for k in NO_FILTERS}
    os.environ.update(NO_FILTERS)
    files, E.FILES = E.FILES, (tmp / "list.csv",)
    build = lambda split: F.build_mix(split, a, weights={"bridge": 1.0}, root=tmp / "none").sets[0]
    try:
        from p7_text import write_table
        import text_embed
        write_table(meta, texts, np.stack([vec(x) for x in texts]))
        _refused(lambda: build("train"), "have no cached embedding", "text_embed.py --sources bridge")
        (tmp / "datasets" / "v2").mkdir()
        text_embed.build(tmp, ["bridge"], lambda ts: np.stack([vec(x) for x in ts]), write_table)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            train, val = build("train"), build("val")
        rows = TF.reason_rows({0: 12, 3: 12}, text=None)
        for r in rows:
            r["motion"] = "move left"
            if r["is_task"]:
                r["memory_out"] = "<memory>\n[ ] put knife in pot cardboard fence\n</memory>" if r["episode_index"] == 0 else "<memory>\n[ ] reach the cardboard fence\n</memory>"
        a.reasoning, a.reasoning_parquet = 1, str(tmp / "reasoning.parquet")
        pq.write_table(pa.Table.from_pylist(rows), a.reasoning_parquet)
        with contextlib.redirect_stdout(out):
            mix = F.build_mix("train", a, weights={"bridge": 0.5, "bridge" + F.REASON_SUFFIX: 0.5}, root=tmp / "none")
        told = mix.sets[mix.names.index("bridge" + F.REASON_SUFFIX)]
        plain = mix.sets[mix.names.index("bridge")]
    finally:
        E.FILES = files
        for k, v in keep.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})
    assert set(np.unique(train.f.ep).tolist()) == {0, 3} and abs(train.f.action[3, 5] + 0.05) < 1e-5 and train.f.turns_wrapped == 1
    x = train.get(0)
    assert x["instruction"] == "put knife in pot" and np.array_equal(x["text_emb"], vec("put knife in pot"))
    assert val.get(0)["instruction"] == "open small box flaps" and "1 episodes left out for a listed fault (wrong_text 1)" in out.getvalue()
    said = json.dumps([told.get(i)["reason"] for i in range(len(told))])
    assert set(told.index) == {0} and "[ ] put knife in pot\\n" in said and "fence" not in said and set(np.unique(plain.f.ep).tolist()) == {0, 3}
    assert "1 labelled episodes give no reasoning" in out.getvalue()
    assert sum("cardboard fence" in (r["memory_out"] or "") for r in W.load_reasoning(a.reasoning_parquet)) == 4          # v1
    v1 = BridgeFrames("train", root=tmp)
    assert np.array_equal(v1.action, A[:36]) and set(v1.ep.tolist()) == {0, 1, 3} and v1[0]["instruction"] == texts[0] and v1[0]["text_row"] == 0


def test_vit_text_every_source():
    """--vit-head-text beyond Bridge: a V2Source gives the embedding of the text it shows, whichever phrasing or
    paraphrase the draw picks; text_embed.py's files are what the loader reads; a store that has instructions and lacks
    the files or a row stops the run, one without instructions gives no embedding."""
    import types
    import pyarrow as pa
    import pyarrow.parquet as pq
    import train as T
    smoke_data.make_v2_root(DATA)
    sys.path[:0] = [str(smoke_data.V2_DATA)]
    import test_v2_fixes as TF
    import text_embed as E
    import v2_frames as F
    keep = {k: os.environ.get(k) for k in ("OPI_V2_LABELS", "OPI_V2_IDLE", "OPI_V2_PARAPHRASES", *NO_FILTERS)}
    os.environ.update(NO_FILTERS, OPI_V2_LABELS="off", OPI_V2_IDLE="off")
    tmp = Path(tempfile.mkdtemp(prefix="opi-vittext2-"))
    try:
        # the smoke stores: every source, the reasoning views' bases included
        a = types.SimpleNamespace(data_root=str(DATA), video_all=0, reasoning=0, seed=3, smoke=True, vit_head_text=True, vit_text_dropout=0.0)
        mix = F.build_mix("train", a, weights=F.DEFAULT_MIX)
        assert {"bridge", "droid", "fractal", "so100_v1"} <= set(mix.names)
        assert "(100.0% of the draws)" in T.vit_text_report(mix, smoke=True) and "null vector" not in T.vit_text_report(mix, smoke=True)

        # three phrasings on DROID, paraphrases on Fractal, a video-only store without a text
        v2 = tmp / "datasets" / "v2"
        para = tmp / "para.json"
        para.write_text(json.dumps({"pick coke can": ["grab the coke can", "take the can of coke"]}))
        os.environ["OPI_V2_PARAPHRASES"] = str(para)
        TF.make_store(v2, "droid", [TF.eef_episode(12, text="Pick up the cup.") for _ in range(2)])
        TF.make_store(v2, "fractal", [TF.eef_episode(12, robot="google_robot", fps=3.0, step=1, text="pick coke can") for _ in range(2)])
        TF.make_store(v2, "taco_play", [TF.eef_episode(12, text="") for _ in range(2)])
        p = v2 / "droid" / "meta" / "episodes.parquet"
        three = ["Pick up the cup.", "Lift the cup", "Get the cup off the table"]
        t = pq.read_table(p)
        t = t.set_column(t.schema.get_field_index("instructions"), "instructions", pa.array([three, three[:1] + ["", "Lift the cup"]]))
        pq.write_table(t, p)
        table = lambda n: v2 / n / "meta" / f"{F.TEXT_TABLE}.npy"
        for n in ("droid", "fractal", "taco_play"):
            table(n).unlink(), table(n).with_suffix(".parquet").unlink()
        vec = lambda x: np.random.default_rng(list(x.encode())).normal(0, 1, 768).astype(np.float32)
        from p7_text import write_table
        out = E.build(tmp, None, lambda ts: np.stack([vec(x) for x in ts]), write_table)
        assert (out["droid"]["rows"], out["fractal"]["rows"], out["taco_play"]["rows"]) == (3, 3, 0) and not table("taco_play").exists()
        build = lambda n, **k: F.V2Source(f := F.V2Frames(n, root=v2), text=F.require_text_rows(f), **k)
        for n, want in (("droid", {*three, ""}), ("fractal", {"pick coke can", "grab the coke can", "take the can of coke"})):
            s, seen = build(n), set()
            for d in range(120):
                x = s.get(d % len(s), d)
                seen.add(x["instruction"])
                assert x["has_text"] == bool(x["instruction"]) and x["text_emb"].shape == (768,)
                assert np.array_equal(x["text_emb"], vec(x["instruction"]) if x["instruction"] else np.zeros(768, np.float32))
            assert seen == want, (n, seen)
        half = build("fractal", text_dropout=0.5, text_seed=3)
        on = [half.get(0, d)["has_text"] for d in range(200)]
        assert 60 < sum(on) < 140 and on == [half.get(0, d)["has_text"] for d in range(200)] and half.get(0)["has_text"]
        none = build("taco_play")
        assert none.text is None and "text_emb" not in none.get(0)
        plain = F.V2Source(F.V2Frames("droid", root=v2))
        assert "text_emb" not in plain.get(0)
        one = lambda **s: types.SimpleNamespace(names=list(s), sets=list(s.values()), share={n: 1 / len(s) for n in s})
        assert "null vector on taco_play" in T.vit_text_report(one(droid=build("droid"), taco_play=none))
        _refused(lambda: T.vit_text_report(one(droid=plain)), "droid", "--no-vit-head-text")
        lacks = build("droid")
        lacks.text_row.pop("Lift the cup")
        _refused(lambda: T.vit_text_report(one(droid=lacks)), "droid")

        # a new paraphrase, a wrong table, a missing file
        para.write_text(json.dumps({"pick coke can": ["fetch the coke can"]}))
        _refused(lambda: build("fractal"), "1 of fractal's 2 instructions have no cached embedding", "fetch the coke can", "text_embed.py")
        assert len(F.require_text_rows(F.V2Frames("fractal", root=v2), smoke=True)[0]) == 1        # --smoke only warns
        good = np.load(table("droid"))
        np.save(table("droid"), good[:2])
        _refused(lambda: build("droid"), "not one row of 768 each")
        np.save(table("droid"), good * np.nan)
        _refused(lambda: build("droid"), "not finite")
        table("droid").unlink()
        a.data_root = str(tmp)
        _refused(lambda: F.build_mix("train", a, weights=F.DEFAULT_MIX, bridge=False), "droid needs its cached instruction embeddings")

        # Bridge's own rows must come out the same before anything is written
        meta = DATA / "datasets" / "bridge_jpeg" / "meta"
        bt = pq.read_table(meta / f"{F.TEXT_TABLE}.parquet")
        rows = dict(zip(bt["instruction"].to_pylist(), np.load(meta / f"{F.TEXT_TABLE}.npy")))
        assert E.check_bridge(meta, lambda ts: np.stack([rows[x] for x in ts]))["worst_relative_difference"] == 0
        _refused(lambda: E.check_bridge(meta, lambda ts: np.stack([rows[x] * 1.05 for x in ts])), "not Bridge's")
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        shutil.rmtree(tmp, ignore_errors=True)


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


def _speed_batch(idx=(0, 3, 17, 40, 41, 90)):
    """A mixed micro-batch: full reasoning, subtask only and no text, with and without past frames, so that the
    lengths differ, with value data and perturbed-action marks."""
    src = source(outcomes={}, fps=5)
    p, modes = prompter(), ("full", "none", "subtask", "none", "none", "full")
    ex = []
    for k, i in enumerate(idx):
        keep = np.ones(W.N_PAST, bool) if k % 2 else np.zeros(W.N_PAST, bool)
        e = W.v2_example(p, src.get(i), S_ALL, None, mode=modes[k % len(modes)], keep_past=keep)
        e.update(neg_pick=k % 2 == 0, neg_seed=100 + k)
        ex.append(e)
    return W.collate(ex)


def test_packed_lm():
    """--pack: the LM computes the real tokens only (fast_lm.py), and the step takes its counts and places from the
    CPU's copy of the batch (vla.host_parts). Every loss, count and gradient is the padded run's up to rounding, with
    and without gradient checkpointing, and with the layers compiled (--fuse); train.py's default."""
    import train as T
    import fast_lm as FL
    b = _speed_batch()
    n, real = b["attn"].sum(1).tolist(), b["attn"].bool()
    f = FL.Flat(n, "cpu")
    x = torch.randn(*b["ids"].shape, 3, dtype=torch.float64, requires_grad=True)
    assert f.T == sum(n) < real.numel() and torch.equal(f.pos, b["pos"][real]) and torch.equal(f.take(x), x[real])
    assert torch.equal(f.pad(f.take(x))[real], x[real]) and not f.pad(f.take(x))[~real].any()
    assert torch.autograd.gradcheck(lambda y: f.pad(f.take(y)[:, :1] ** 2), (x[..., :1].detach().requires_grad_(),), fast_mode=True)
    s = dict(S_ALL, action_negatives=0.5)
    got = {}
    for packed in (False, True, "recomputed", "compiled"):
        m = wake(build(s))
        if packed == "compiled":
            FL.turn_on_compile()
        if packed in ("recomputed", "compiled"):
            m.train()
            V.enable_checkpointing(m)
            m.expert.checkpoint = True
        bb = dict(b, **(V.host_parts(b) if packed else {}))
        o = W.Trainer(m, s, quality_start=0).robot_loss(bb, torch.Generator().manual_seed(1), step=5)
        assert o["reason_n"] and o["fast_n"] and o["value_n"]
        (o["fast_sum"] + o["reason_sum"] + o["flow_sum"] + o["vit_sum"] + o["value_sum"]).backward()
        got[packed] = (V.numbers(o), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
    assert any(k[1] for k in FL.COMPILED[FL.lm_layer]) and all(len(v) for v in FL.COMPILED.values()) and len(FL.COMPILED) == 2       # both layers ran compiled
    FL.COMPILED.clear()
    (o0, g0), worst, diff = got[False], 0.0, 0.0
    top = max(float(g.abs().max()) for g in g0.values())
    for k_ in (True, "recomputed", "compiled"):
        o1, g1 = got[k_]
        assert set(g0) == set(g1)
        worst = max(worst, *(abs(o1[k] - o0[k]) / max(abs(o0[k]), 1e-3) for k in o0))
        diff = max(diff, *(float((g1[k] - g0[k]).abs().max()) / top for k in g0))
    assert worst < 1e-4 and diff < 1e-5, (worst, diff)
    assert [T.parse_args(x).pack for x in (["--stage", "2b"], ["--stage", "2b", "--recipe", "v2"])] == [0, 1]
    return dict(tokens=f"{real.numel()} -> {f.T}", worst_loss=worst, worst_grad=diff)


def test_compiled_vision():
    """SigLIP's layer as one compiled function (fast_lm.vision_layer): the features and every gradient are transformers'
    own up to rounding, with and without recomputation, for several numbers of pictures, in float32 and bf16 autocast;
    without turn_on_compile(vision=True) the call is transformers' own, bit for bit."""
    import contextlib
    import fast_lm as FL
    m = build(S_ALL)
    vis = m.vision.train()
    names = set(vis.state_dict())
    px = torch.randn(5, 3, 256, 256, generator=torch.Generator().manual_seed(0))

    def go(n, amp, ck):
        for layer in vis.vision_model.encoder.layers:
            layer.gradient_checkpointing = ck
        vis.zero_grad(set_to_none=True)
        with torch.autocast("cpu", torch.bfloat16) if amp else contextlib.nullcontext():
            h = vis(pixel_values=px[:n]).last_hidden_state
            (h.float() ** 2).sum().backward()
        with torch.no_grad():
            h2 = vis(pixel_values=px[:n]).last_hidden_state
        return [h.detach().float(), h2.float()] + [p.grad.clone() for p in vis.parameters() if p.grad is not None]
    cases = [(n, amp, ck) for n in (5, 2, 1) for amp in (False, True) for ck in (True, False)]
    V.enable_checkpointing(m)
    want = [go(*c) for c in cases]
    assert FL.attach_vision(vis) and set(vis.state_dict()) == names
    same = [go(*c) for c in cases[:2]]
    assert all(torch.equal(x, y) for a, b in zip(same, want) for x, y in zip(a, b))
    try:
        FL.turn_on_compile(vision=True)
        got = [go(*c) for c in cases]
        assert len(FL.COMPILED[FL.vision_layer]) == 2
    finally:
        FL.COMPILED.clear()
    worst = [0.0, 0.0]
    for (n, amp, ck), a, b in zip(cases, got, want):
        assert len(a) == len(b) > 30
        top = max(float(x.abs().max()) for x in b[2:])
        off = max([float((x - y).abs().max() / y.abs().max()) for x, y in zip(a[:2], b[:2])]
                  + [float((x - y).abs().max()) / top for x, y in zip(a[2:], b[2:])])
        worst[amp] = max(worst[amp], off)
    assert worst[0] < 1e-5 and worst[1] < 2e-2, worst      # bf16 has 8 bits: 0.4% a number
    return dict(worst_fp32=worst[0], worst_bf16=worst[1])


def test_logits_in_place():
    """LanguageModel.logits writes the markers' columns in place and skips the division by 1: the same logits, losses and
    gradients (of h and of the markers) bit for bit as the copy it made before, in float32 and under bf16 autocast."""
    import contextlib
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    lm = V.LanguageModel(AutoModelForCausalLM.from_config(V.tiny_configs("qwen3-4b")[0]), V.LMS["qwen3-4b"]["own_rows"].values())
    lm.word_table.requires_grad_(False)
    lm.init_markers()

    def old(h):
        out = lm.hf.lm_head(h)
        out = out.index_copy(-1, lm.marker_ids, F.linear(h, lm.markers.to(h.dtype)).to(out.dtype))
        return out / lm.logits_scaling
    h0 = torch.randn(37, lm.width)
    tgt = torch.randint(0, 151_000, (37,))
    tgt[:4] = lm.marker_ids
    new = lm.logits
    for amp in (contextlib.nullcontext(), torch.autocast("cpu", torch.bfloat16)):
        got = []
        for f in (old, new):
            lm.logits = f
            h = h0.clone().requires_grad_()
            lm.markers.grad = None
            with amp:
                out = f(h)
                loss, ok = V.word_ce(lm, h, tgt, piece=16)
            loss.backward()
            got.append((out.detach(), loss.detach(), ok, h.grad, lm.markers.grad))
        assert all(torch.equal(x, y) for x, y in zip(*got)) and bool(got[0][4].any())
    return dict(loss=float(got[1][1]))


def test_advantages_read_later():
    """While nothing will read the advantages but the log (quality token never on, no buffer), robot_loss does not wait for
    them: they come back as a V.Later and numbers() gives the very log entries of the read at once. Losses, gradients and
    random streams are the same bit for bit; with a buffer or the quality token on they are read at once, as before."""
    b, s = _speed_batch(), dict(S_ALL, action_negatives=0.5, fail_policy="none")
    b = dict(b, **V.host_parts(b))
    m = wake(build(s))

    def go(last, start=100, step=0):
        tr = W.Trainer(m, s, quality_start=start)
        tr.last_step = last
        m.zero_grad(set_to_none=True)
        o = tr.robot_loss(b, torch.Generator().manual_seed(1), step=step)
        later = [k for k, v in o.items() if isinstance(v, V.Later)]
        sum(o[f"{k}_sum"] for k in ("fast", "reason", "flow", "vit", "value")).backward()
        return later, V.numbers(o), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, tr
    (k0, o0, g0, t0), (k1, o1, g1, t1) = go(None), go(100)
    assert k0 == [] and k1 == ["adv_rows"] and not t1.buffer.data and t0.buffer.data
    assert o0 == o1 and {"adv_sum", "adv_sq", "v_mean_sum"} <= set(o1) and o1["adv_sum"] != 0
    assert set(g0) == set(g1) and all(torch.equal(g0[k], g1[k]) for k in g0) and torch.equal(t0.qgen.get_state(), t1.qgen.get_state())
    assert go(100, start=5, step=5)[0] == [] and go(101)[0] == []
    return dict(adv_sum=o1["adv_sum"])


def test_pinned_batch():
    """The robot stream's batches go through the DataLoader's pinning thread on a GPU, as the image-text stream's always did:
    a v2 batch comes out with the same keys, numbers, strings and lists, and every tensor in it is pinned."""
    from unittest import mock
    from torch.utils.data._utils.pin_memory import pin_memory
    b, n = _speed_batch(), []
    with mock.patch.object(torch.Tensor, "pin_memory", lambda t, *a: (n.append(1), t.clone())[1]):
        out = pin_memory(b)
    assert type(out) is dict and list(out) == list(b) and len(n) == sum(torch.is_tensor(v) for v in b.values()) > 20
    for k, v in b.items():
        same = torch.equal(out[k], v) and out[k].dtype == v.dtype if torch.is_tensor(v) else out[k] == v and type(out[k]) is type(v)
        assert same, k
    return dict(tensors=len(n), mb=round(sum(v.numel() * v.element_size() for v in b.values() if torch.is_tensor(v)) / 1e6, 1))


def test_lm_checkpoint_skip():
    """--lm-checkpoint-skip and --no-expert-checkpointing only choose what is kept and what is computed twice: every loss and
    gradient is the recomputing run's bit for bit, padded and packed, and up to rounding with the compiled layers; the
    layers that keep their activations run once, and they are the last ones."""
    import fast_lm as FL
    import train as T
    b0, s = _speed_batch(), dict(S_ALL, action_negatives=0.5)
    packed, got, runs = dict(b0, **V.host_parts(b0)), {}, {}
    for name, bb, skip, expert, fuse in (("padded", b0, 0, True, False), ("padded, kept", b0, 1, False, False),
                                         ("packed", packed, 0, True, False), ("packed, kept", packed, 1, False, False),
                                         ("compiled", packed, 0, True, True), ("compiled, kept", packed, 1, False, True)):
        m = wake(build(s)).train()
        layers = m.lm.hf.model.layers
        V.enable_checkpointing(m, skip)
        m.expert.checkpoint = expert
        assert [x.gradient_checkpointing for x in layers] == [True] * (len(layers) - skip) + [False] * skip
        runs[name] = [0] * len(layers)
        for i, x in enumerate(layers):         # forward passes with a graph: a recomputed layer makes two
            feed_forward = x.mlp
            feed_forward.act_fn.register_forward_hook(lambda *_, i=i, name=name: runs[name].__setitem__(i, runs[name][i] + torch.is_grad_enabled()))
        if fuse:
            FL.turn_on_compile()
        try:
            o = W.Trainer(m, s, quality_start=0).robot_loss(bb, torch.Generator().manual_seed(1), step=5)
            (o["fast_sum"] + o["reason_sum"] + o["flow_sum"] + o["vit_sum"] + o["value_sum"]).backward()
            if fuse:          # True: a version that recomputes; False: the value prefix without a graph, and the kept layer
                assert {k[1] for k in FL.COMPILED[FL.lm_layer]} == {False, True}
        finally:
            FL.COMPILED.clear()
        got[name] = (V.numbers(o), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
    for k in ("padded", "packed"):
        (o0, g0), (o1, g1) = got[k], got[k + ", kept"]
        assert o0 == o1 and set(g0) == set(g1) and all(torch.equal(g0[n], g1[n]) for n in g0), k
    (o0, g0), (o1, g1) = got["compiled"], got["compiled, kept"]
    top = max(float(g.abs().max()) for g in g0.values())
    loss = max(abs(o1[k] - o0[k]) / max(abs(o0[k]), 1e-3) for k in o0)
    grad = max(float((g1[k] - g0[k]).abs().max()) / top for k in g0)
    assert loss < 1e-4 and grad < 1e-5, (loss, grad)
    n = len(m.lm.hf.model.layers)
    assert runs["padded"][-1] == 2 and runs["padded, kept"][-1] == 1 and (n == 1 or runs["padded, kept"][0] == 2), runs
    for bad in (-1, n + 1):
        try:
            V.enable_checkpointing(m, bad)
            raise AssertionError(f"{bad} layers accepted")
        except ValueError:
            pass
    a = T.parse_args(["--stage", "2b", "--recipe", "v2"])
    assert (a.lm_checkpoint_skip, a.balance_ranks, a.fuse_encoder, a.fuse_vision, a.no_expert_checkpointing, a.video_encode_chunk) == (0, 0, 0, 0, False, 8)
    return dict(compiled_loss=loss, compiled_grad=grad, forward_passes={k: v for k, v in runs.items() if "padded" in k})


# ---------- Speed patch C1: --two-backward, --sparse-last-lm, --varlen-lm (V2.md, section 6e) ----------
C1_TERMS = ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")
C1_WEIGHTS = dict(fast_sum=0.011, reason_sum=0.007, vit_sum=0.02, flow_sum=0.03, value_sum=0.05, video_sum=0.002, selfflow_sum=0.004)


def c1_step(b, two=False, sparse=False, how="plain", bf16=False, model=None, settings=None, step=5, watch=None, **kw):
    """One robot micro-batch with all seven losses and fixed draws, its backward pass (or two) as train.py runs it, each loss at a
    weight of its own. Returns (every number of the log, every weight's gradient). how: plain, recomputed or compiled."""
    import fast_lm as FL
    s = settings or dict(S_LAT, action_negatives=0.5, fail_policy="none")
    m = model or clean_model(0.5, 0.5)
    m.uniform_video = True
    m.zero_grad(set_to_none=True)
    tr, teacher = W.Trainer(m, s, quality_start=100), V.EmaTeacher(m)
    if how != "plain":
        m.train()
        V.enable_checkpointing(m)
        m.expert.checkpoint = True
    if how == "compiled":
        FL.turn_on_compile()
    if watch is not None:
        watch(m)

    def lm_back(o):
        assert not torch.is_autocast_enabled("cpu") and set(o) >= {"fast_sum", "reason_sum", "vit_sum"} and not set(o) & set(C1_TERMS[2:3] + C1_TERMS[4:])
        sum(C1_WEIGHTS[k] * o[k] for k in ("fast_sum", "reason_sum", "vit_sum")).backward()
    with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        o = tr.robot_loss(dict(b, **V.host_parts(b, sparse)), torch.Generator().manual_seed(1), step, video_gen=torch.Generator().manual_seed(2),
                          teacher=teacher, vit_text=True, **(dict(lm_back=lm_back) if two else {}), **kw)
        loss = sum(C1_WEIGHTS[k] * o[k] for k in C1_TERMS)
    loss.backward()
    return dict(V.numbers(o), loss=float(loss.detach())), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}


def c1_gap(x, y):
    """(largest relative difference of a loss, of a weight's gradient over the largest gradient of all, of a weight's gradient over
    its own largest number, of any number of the log). A key bias's true gradient is 0: what is left there is rounding, so not in
    the third; some numbers of the log are small differences of large ones, so they are not among the first."""
    (o0, g0), (o1, g1) = x, y
    assert set(o0) - {"h_state"} == set(o1) - {"h_state"} and set(g0) == set(g1), (set(o0) ^ set(o1), set(g0) ^ set(g1))
    rel = {k: float((np.abs(np.asarray(o1[k], np.float64) - np.asarray(o0[k], np.float64)) / np.maximum(np.abs(np.asarray(o0[k], np.float64)), 1e-3)).max())
           for k in o0 if k != "h_state"}
    top = max(float(g.abs().max()) for g in g0.values())
    far = {k: float((g1[k] - g0[k]).abs().max()) for k in g0}
    return (max(rel[k] for k in rel if k in C1_TERMS + ("loss", "text_sum")), max(far.values()) / top,
            max(far[k] / max(float(g0[k].abs().max()), 1e-12) for k in g0 if not k.endswith("k_proj.bias")), max(rel.values()))


def c1_text_batch(rows=5):
    from batches import TextSamples, collate
    from imagetext_loader import ImageTextRecords
    ds = TextSamples(ImageTextRecords("train", root=DATA), prompter(), 400, seed=0)
    return collate([ds[(i, i)] for i in range(rows)])


def test_two_backward():
    """--two-backward: the LM side's backward pass before the experts start. All seven losses, every count and every weight's
    gradient are the one pass's bit for bit, float32 and bf16 autocast, plain, recomputed and compiled, with either layout of
    the batch's reads; every LM and SigLIP layer has one backward pass; at the experts' first forward pass the LM's graph is gone,
    and the detached terms hold no graph. A step whose LM pass is not the first and only one is refused, at the start and in the step."""
    import gc
    import weakref
    import fast_lm as FL
    import train as T
    b, out = expert_batch(), {}
    for bf16 in (False, True):
        for how in ("plain", "recomputed", "compiled"):
            try:
                one, two = (c1_step(b, two=t, how=how, bf16=bf16) for t in (False, True))
            finally:
                FL.COMPILED.clear()
            assert all(one[0][k] for k in C1_TERMS) and one[0]["neg_n"] and any(k.startswith("vision.") for k in one[1])
            same = {k for k in one[1] if torch.equal(one[1][k], two[1][k])}
            assert {k: v for k, v in one[0].items() if k != "h_state"} == {k: v for k, v in two[0].items() if k != "h_state"}
            assert set(one[1]) == set(two[1]) == same, sorted(set(one[1]) - same)[:5]
            out[f"{'bf16' if bf16 else 'fp32'}, {how}"] = f"{len(same)} of {len(one[1])} gradients bit for bit"

    # the order: the LM's last output is freed, and each of its layers has had its backward pass, when the first expert starts
    back, state = {}, {}

    def watch(m):
        layers = [*m.lm.hf.model.layers, *m.vision.vision_model.encoder.layers]
        for i, x in enumerate(layers):
            next(x.parameters()).register_hook(lambda _, i=i: back.__setitem__(i, back.get(i, 0) + 1))
        forward = m.lm.forward

        def lm_forward(*a, **k):
            h, kv = forward(*a, **k)
            state.update(h=weakref.ref(h), kv=[weakref.ref(x) for pair in kv for x in pair], n=len(layers))
            return h, kv
        m.lm.forward = lm_forward

        def first(*_):
            gc.collect()
            state.setdefault("at_the_expert", (state["h"]() is None, all(x() is None for x in state["kv"]), dict(back)))
        for ex in (m.v2.value, m.expert):
            ex.register_forward_pre_hook(first)
    o = c1_step(b, two=True, watch=watch)
    gone, detached, done = state["at_the_expert"]
    assert gone and detached and len(done) == state["n"] and set(done.values()) == {1}, (gone, detached, done, state["n"])
    assert set(back.values()) == {1}, back                    # and no second one afterwards
    state.clear(), back.clear()
    c1_step(b, two=False, watch=watch)
    assert state["at_the_expert"][0] is False and not state["at_the_expert"][2] and set(back.values()) == {1}      # the check can fail

    # without a value expert the LM runs once as well
    s0 = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, quality=True, act_dim=32, pad_mask=1))
    m = build(s0)
    bb, got = batch(source(fps=5), (0, 3, 17), s0), []
    for two in (False, True):
        m.zero_grad(set_to_none=True)
        kw = dict(lm_back=lambda o: (o["fast_sum"] + o["reason_sum"] + o["vit_sum"]).backward()) if two else {}
        o = W.Trainer(m, s0, quality_start=100).robot_loss(dict(bb, **V.host_parts(bb)), torch.Generator().manual_seed(1), 0, **kw)
        sum(o[k] for k in ("fast_sum", "reason_sum", "flow_sum", "vit_sum")).backward()
        got.append((V.numbers(o), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}))
    assert got[0][0] == got[1][0] and all(torch.equal(got[0][1][k], got[1][1][k]) for k in got[0][1])

    # refused: in the step, and at the start
    for bad in (dict(step=100), dict(q=torch.zeros(len(b["ids"])))):
        try:
            c1_step(b, two=True, **bad)
            raise AssertionError(f"{bad} accepted")
        except RuntimeError as e:
            assert "--two-backward" in str(e)
    v2 = ["--stage", "2b", "--recipe", "v2", "--two-backward", "1"]
    assert T.parse_args([*v2, "--steps", "750000"]).two_backward == 1
    _refused(lambda: T.parse_args([*v2, "--steps", "750000", "--quality-start", "5000"]), "quality token", "5000")
    _refused(lambda: T.parse_args([*v2, "--steps", "100", "--pack", "0"]), "--pack 1")
    _refused(lambda: T.parse_args(["--stage", "2b", "--two-backward", "1", "--pack", "1"]), "v2 run")
    _refused(lambda: T.parse_args(["--stage", "2a", "--two-backward", "1", "--pack", "1"]), "v2 run")
    return out


def test_sparse_last_lm():
    """--sparse-last-lm: the last LM layer's output projection and MLP, and the final norm, only where a loss reads them. The
    last output at those places, every layer's keys and values, all seven losses and every gradient are those of the full layer
    (bit for bit for the keys and values; the rest up to the rounding of a matrix product over fewer rows), float32 and bf16,
    plain, recomputed and compiled, robot and image-text. Validation's batches have no places and take the full layer; a batch
    whose tokens are all read, or none, is handled; and the layer really computes only those rows."""
    import fast_lm as FL
    b, out = expert_batch(), {}
    parts = V.host_parts(b, True)
    want = (b["fast_tgt"] >= 0) | (b["reason_tgt"] >= 0)
    assert torch.equal(want.flatten().nonzero().squeeze(1), parts["reads_at"]) and "reads_at" not in V.host_parts(b)
    f = FL.Flat(parts["lengths"], "cpu")
    assert torch.equal(f.at[parts["reads_in"]], parts["reads_at"]) and 0 < len(parts["reads_at"]) < f.T
    # the LM alone: outputs at the places, zeros elsewhere, the same keys and values
    m, rows = clean_model(0.5, 0.5), []
    last = m.lm.hf.model.layers[-1]
    emb = torch.randn(*b["ids"].shape, m.lm.width, generator=torch.Generator().manual_seed(3))
    real_linear, F_ = FL.F.linear, FL.F

    def count(x, w, *a):
        if w is last.mlp.down_proj.weight or w is last.self_attn.o_proj.weight or w is last.self_attn.q_proj.weight:
            rows.append(x.shape[0])
        return real_linear(x, w, *a)
    F_.linear = count
    try:
        full = m.lm(emb, b["attn"], b["pos"], capture=True, lengths=parts["lengths"])
        some = m.lm(emb, b["attn"], b["pos"], capture=True, lengths=parts["lengths"], reads=(parts["reads_at"], parts["reads_in"]))
    finally:
        F_.linear = real_linear
    n = len(parts["reads_at"])
    assert rows == [f.T, f.T, f.T, f.T, n, n], rows                    # q for all the tokens; o and the MLP's last product for the read ones
    far = float((full[0][want] - some[0][want]).detach().abs().max() / full[0][want].detach().abs().max())
    assert far < 1e-6 and not some[0][~want].any() and some[0].shape == full[0].shape, far
    assert all(torch.equal(x, y) for p, q in zip(full[1], some[1]) for x, y in zip(p, q))
    for bf16 in (False, True):
        for how in ("plain", "recomputed", "compiled"):
            try:
                a, c = c1_step(b, how=how, bf16=bf16), c1_step(b, sparse=True, how=how, bf16=bf16)
                if how == "compiled":
                    assert FL.COMPILED[FL.lm_layer] and FL.COMPILED[FL.lm_layer_more]
            finally:
                FL.COMPILED.clear()
            out[f"{'bf16' if bf16 else 'fp32'}, {how}"] = c1_gap(a, c)
    bad = {k: v for k, v in out.items() if any(x > t for x, t in zip(v, (1e-6, 1e-6, 2e-5, 1e-5) if k.startswith("fp32") else (1e-3, 1e-2, 5e-2, 1e-2)))}
    assert not bad, (bad, out)
    # image-text
    tb, m, got = c1_text_batch(), build(), []
    m.lm.word_table.requires_grad_(False)
    for sparse in (False, True):
        m.zero_grad(set_to_none=True)
        o = m.text_loss(dict(tb, **V.host_parts(tb, sparse)))
        o["text_sum"].backward()
        got.append((V.numbers(o), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}))
    out["image-text"] = c1_gap(*got)
    assert max(out["image-text"][:2]) < 1e-6, out["image-text"]
    # no target at all: zeros of the same weights as the full layer's, not a missing gradient; one target; every token read
    none = dict(b, fast_tgt=torch.full_like(b["fast_tgt"], -100), reason_tgt=torch.full_like(b["reason_tgt"], -100))
    x, y = c1_step(none), c1_step(none, sparse=True)
    assert len(V.host_parts(none, True)["reads_at"]) == 2 and max(c1_gap(x, y)[:2]) < 1e-6 and x[0]["fast_sum"] == y[0]["fast_sum"] == 0
    assert any(k.startswith("lm.") for k in y[1])
    one = dict(none, fast_tgt=none["fast_tgt"].clone())
    r, c = b["fast_tgt"].ge(0).nonzero()[0].tolist()
    one["fast_tgt"][r, c] = b["fast_tgt"][r, c]
    assert max(c1_gap(c1_step(one), c1_step(one, sparse=True))[:2]) < 1e-6
    every = dict(ids=b["ids"], attn=b["attn"], text_tgt=torch.where(b["attn"].bool(), 5, -100))
    assert V.lm_reads(V.host_parts(every, True)) is None and "text_at" in V.host_parts(every, True)
    return {k: tuple(float(f"{x:.2g}") for x in v) for k, v in out.items()}


_VARLEN_CALLS = []


def _varlen_cpu_kernels():
    """PyTorch's own varlen entry point with a CPU kernel written out here in place of FlashAttention's, so that its checks, its
    autograd formula and torch.compile's view of it run on a laptop. Returns the calls it saw."""
    from torch.nn.attention import varlen as TV
    calls, there = _VARLEN_CALLS, hasattr(TV, "_opi_cpu_kernels")
    calls.clear()
    if there:                     # registered by an earlier test: once a process
        return calls
    TV._opi_cpu_kernels = True

    def each(q, k, v, cu, max_q, causal):
        n = q.shape[1] // k.shape[1]
        assert cu.dtype == torch.int32 and causal and cu[0] == 0 and cu[-1] == q.shape[0] and int(cu.diff().max()) == max_q
        for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
            a, b, c = (t[s:e].transpose(0, 1).double() for t in (q, k, v))
            score = a @ b.repeat_interleave(n, 0).transpose(1, 2) / q.shape[2] ** 0.5
            yield s, e, n, a, b, c, score.masked_fill(torch.ones(e - s, e - s, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)

    def forward(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal=False, scale=None, window_size=None, enable_gqa=False,
                seqused_k=None, block_table=None, num_splits=None):
        assert enable_gqa and list(window_size) == [-1, 0] and torch.equal(cu_seq_q, cu_seq_k) and max_q == max_k
        calls.append((query.shape[0], len(cu_seq_q) - 1, max_q, query.dtype))
        y = torch.cat([(w @ c.repeat_interleave(n, 0)).transpose(0, 1) for _, _, n, _, _, c, w in each(query, key, value, cu_seq_q, max_q, is_causal)])
        return y.to(query.dtype), torch.zeros(query.shape[1], query.shape[0]), torch.zeros(2, dtype=torch.uint64)

    def backward(grad_out, query, key, value, out, lse, cu_seq_q, cu_seq_k, max_q, max_k, is_causal, rng_state, scale=None, window_size=None):
        got = []
        for s, e, n, a, b, c, w in each(query, key, value, cu_seq_q, max_q, is_causal):
            g = grad_out[s:e].transpose(0, 1).double()
            u = g @ c.repeat_interleave(n, 0).transpose(1, 2)
            d = w * (u - (w * u).sum(-1, keepdim=True)) / query.shape[2] ** 0.5
            group = lambda t: t.unflatten(0, (-1, n)).sum(1)
            got.append([x.transpose(0, 1) for x in (d @ b.repeat_interleave(n, 0), group(d.transpose(1, 2) @ a), group(w.transpose(1, 2) @ g))])
        return tuple(torch.cat(x).to(query.dtype) for x in zip(*got))
    TV._varlen_attn.register_kernel("cpu")(forward)
    TV._varlen_attn_backward.register_kernel("cpu")(backward)
    return calls


def test_varlen_lm():
    """--varlen-lm: the packed LM attends on the list of tokens itself, against the padded call.
      1. the list's marks (cu): the first place of each sequence and T, int32, for sequences of 1 token and of many;
      2. the attention alone, reference and PyTorch's own entry point (its FlashAttention kernels replaced by ones written out
         for the CPU): outputs and gradients of q, k, v; no sequence reads another, no token a later one (bit for bit);
      3. the LM: the last output and every layer's keys and values, in the padded layout the experts read;
      4. a robot step with all seven losses and an image-text step: every loss, count and gradient, plain, recomputed and compiled,
         with --sparse-last-lm and --two-backward on top too; a second batch of other lengths compiles nothing new;
      5. the start: without a GPU the run keeps the padded layout and says so; a kernel that is wrong is found and not used."""
    import torch.nn.functional as F
    import fast_lm as FL
    calls, out = _varlen_cpu_kernels(), {}
    b, tb = expert_batch(), c1_text_batch()
    assert FL.VARLEN == [] and FL.Flat([3, 1], "cpu").cu is None
    try:
        lengths, g = [7, 1, 12, 1, 2, 30], torch.Generator().manual_seed(0)
        for kind in ("reference", "flash"):                                                          # 1, 2
            FL.VARLEN[:] = [kind]
            f = FL.Flat(lengths, "cpu")
            assert f.cu.tolist() == [0, 7, 8, 20, 21, 23, 53] and f.cu.dtype == torch.int32 and f.T == 53
            for heads, kv in ((4, 2), (32, 8)):
                x = [torch.randn(f.T, h, 16, generator=g) for h in (heads, kv, kv, heads)]
                q, k, v = (t.clone().requires_grad_(True) for t in x[:3])
                grid = lambda t: f.pad(t).transpose(1, 2)
                pad = F.scaled_dot_product_attention(grid(q), grid(k), grid(v), is_causal=True, enable_gqa=True)
                pad = f.take(pad.transpose(1, 2))
                y = FL.varlen(q, k, v, f.cu, f.L)
                far = float((y - pad).detach().abs().max())
                gy, gp = (torch.autograd.grad(z, (q, k, v), x[3]) for z in (y, pad))
                slope = max(float((s - t).abs().max() / t.abs().max()) for s, t in zip(gy, gp))
                assert far < 1e-5 and slope < 1e-5, (kind, far, slope)
                with torch.no_grad():
                    for i, (s, e) in enumerate(zip(f.cu[:-1].tolist(), f.cu[1:].tolist())):
                        odd = lambda t: torch.cat([t[:s] * -7 + 1, t[s:e], t[e:] * 9 - 2])           # every other sequence changed
                        assert torch.equal(FL.varlen(odd(q), odd(k), odd(v), f.cu, f.L)[s:e], y[s:e]), (kind, i)
                        if e - s > 1:                                                                # and the sequence's own last token
                            late = lambda t: torch.cat([t[:e - 1], t[e - 1:] * 5 + 1])
                            z = FL.varlen(late(q), late(k), late(v), f.cu, f.L)
                            assert torch.equal(z[s:e - 1], y[s:e - 1]) and not torch.equal(z[e - 1], y[e - 1])
                out[f"attention, {kind}, {heads} heads"] = (far, slope)
            assert FL.check_varlen("cpu", dt=torch.float32)[0] < 1e-5
        assert FL.check_varlen("cpu", compiled=True, dt=torch.float32)[0] < 1e-5
        m = clean_model(0.5, 0.5)                                                                    # 3
        n = b["attn"].sum(1).tolist()
        emb = torch.randn(*b["ids"].shape, m.lm.width, generator=g)
        res = {}
        for kind in (None, "reference", "flash"):
            FL.VARLEN[:] = [kind] if kind else []
            calls.clear()
            res[kind] = m.lm(emb, b["attn"], b["pos"], capture=True, lengths=n)
            assert len(calls) == (len(m.lm.hf.model.layers) if kind == "flash" else 0) and all(c[:3] == (sum(n), len(n), max(n)) for c in calls)
        for kind in ("reference", "flash"):
            pairs = [(res[None][0], res[kind][0])] + [(x, y) for p, q in zip(res[None][1], res[kind][1]) for x, y in zip(p, q)]
            assert all(x.shape == y.shape and x.dtype == y.dtype for x, y in pairs) and len(pairs) == 1 + 2 * len(m.lm.hf.model.layers)
            assert all(torch.equal(x == 0, y == 0) for x, y in pairs[1:])                            # zeros at the padding alone
            out[f"LM outputs, keys and values, {kind}"] = max(float((x - y).detach().abs().max() / x.detach().abs().max()) for x, y in pairs)
            assert out[f"LM outputs, keys and values, {kind}"] < 1e-5

        def text(sparse=False, how="plain", tb=tb):
            m = build()
            m.lm.word_table.requires_grad_(False)
            if how != "plain":
                m.train()
                V.enable_checkpointing(m)
            if how == "compiled":
                FL.turn_on_compile()
            o = m.text_loss(dict(tb, **V.host_parts(tb, sparse)))
            o["text_sum"].backward()
            return V.numbers(o), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}
        FL.VARLEN.clear()                                                                            # 4
        want = c1_step(b), text(), c1_step(b, bf16=True)
        for kind in ("reference", "flash"):
            for how in ("plain", "recomputed", "compiled")[:3 if kind == "flash" else 2]:
                for more in ({}, dict(sparse=True)):
                    FL.VARLEN[:] = [kind]
                    calls.clear()
                    try:
                        got = c1_step(b, how=how, two=bool(more), **more), text(how=how, **more)
                    finally:
                        FL.COMPILED.clear()
                    assert bool(calls) == (kind == "flash")
                    for name, x, y in zip(("robot", "image-text"), want, got):
                        out[f"{name}, {kind}, {how}{', the other two flags' if more else ''}"] = r = c1_gap(x, y)
                        assert max(r[:2]) < 1e-5 and r[2] < 1e-4 and r[3] < 1e-3, (name, kind, how, more, r)
        r = out["robot, bf16"] = c1_gap(want[2], c1_step(b, bf16=True))
        assert r[0] < 1e-2 and r[1] < 2e-2, r
        # compiled once: other lengths, another number of rows and another longest one take the same graph
        FL.turn_on_compile()
        m.train()
        for layer in m.lm.hf.model.layers:
            layer.gradient_checkpointing = False
        graphs, stats = [], torch._dynamo.utils.counters["stats"]
        for lengths in ([9, 5, 3], [40, 1, 7, 7], [6, 11], [30] * 9, [2, 90, 14, 5, 5]):
            L = max(lengths)
            m.lm(torch.randn(len(lengths), L, m.lm.width, requires_grad=True), None, None, capture=True, lengths=lengths)[0].sum().backward()
            graphs.append(stats["unique_graphs"])
        assert len(set(graphs)) == 1, graphs
    finally:
        FL.COMPILED.clear()
        FL.VARLEN.clear()
    ok, why = FL.turn_on_varlen("cpu")                                                               # 5
    assert not ok and "GPU" in why and FL.VARLEN == []
    right = FL.varlen
    try:
        FL.VARLEN[:] = ["reference"]
        for wrong in (lambda q, k, v, cu, L: right(q, k, v, torch.tensor([0, len(q)], dtype=torch.int32), L),       # one long sequence
                      lambda q, k, v, cu, L: right(q, k, v.flip(1), cu, L)):                                       # the wrong key head
            FL.varlen = wrong
            try:
                FL.check_varlen("cpu", dt=torch.float32)
                raise SystemError("a wrong attention passed")
            except RuntimeError as e:
                assert "list of tokens" in str(e)
    finally:
        FL.varlen = right
        FL.VARLEN.clear()
    return {k: (tuple(float(f"{x:.2g}") for x in v) if isinstance(v, tuple) else v) for k, v in out.items()}


def test_c1_flags():
    """Speed patch C1's flags: all off by default, also under --recipe v2, none of them tied to a checkpoint (a resume may change
    them), each refused where it cannot work; and --lm-checkpoint-skip auto: the count for each card, the same on every GPU."""
    import types
    import train as T
    names = ("two_backward", "sparse_last_lm", "varlen_lm", "parallel_val", "async_save", "wan_prefetch")
    for args in (["--stage", "2a"], ["--stage", "2b"], ["--stage", "2b", "--recipe", "v2"]):
        a = T.parse_args(args)
        assert not any(getattr(a, k) for k in names) and a.lm_checkpoint_skip == 0 and a.sort_buckets_cap == 1.5
    v2 = ["--stage", "2b", "--recipe", "v2", "--steps", "100", "--gpus", "2", "--micro-batch", "32", "--device-prefetch", "1",
          "--v2-data", "v2_frames:source"]
    on = [x for k in names for x in ("--" + k.replace("_", "-"), "1")] + ["--lm-checkpoint-skip", "auto", "--sort-buckets-cap", "1.25"]
    a, b = T.parse_args(v2), T.parse_args(v2 + on)
    T.check_resume_args(b, vars(a)), T.check_resume_args(a, vars(b))
    old = {k: v for k, v in vars(a).items() if k not in names + ("sort_buckets_cap",)}                  # a checkpoint from before the flags
    T.check_resume_args(b, old)
    for cap in ("0.9", "nan", "inf"):
        _refused(lambda: T.parse_args(v2 + ["--sort-buckets-cap", cap]), "--sort-buckets-cap")
    _refused(lambda: T.parse_args(["--stage", "2b", "--recipe", "v2", "--parallel-val", "1"]), "--parallel-val", "--gpus")
    _refused(lambda: T.parse_args(["--stage", "2b", "--gpus", "2", "--parallel-val", "1"]), "--parallel-val")          # v1's validation
    assert T.parse_args(["--stage", "2a", "--gpus", "2", "--parallel-val", "1"]).parallel_val == 1
    for k in ("--sparse-last-lm", "--varlen-lm"):
        _refused(lambda: T.parse_args(["--stage", "2b", k, "1"]), k, "--pack 1")
        assert T.parse_args(["--stage", "2a", "--pack", "1", k, "1"]).pack == 1
    _refused(lambda: T.parse_args(["--stage", "2b", "--lm-checkpoint-skip", "all"]), "lm-checkpoint-skip")
    _refused(lambda: T.parse_args(["--stage", "2b", "--lm-checkpoint-skip", "-1"]), "lm-checkpoint-skip")
    n = T.auto_lm_skip
    table = {(179, 0, 0): 36, (179, 1, 0): 36, (140, 1, 0): 36, (140, 0, 1): 32, (140, 0, 0): 28, (79, 0, 0): 4, (79, 0, 1): 4,
             (79, 1, 0): 4, (47, 1, 1): 0, (0, 1, 1): 0}
    assert all(n(gib, 36, bool(two), bool(sort)) == want for (gib, two, sort), want in table.items())
    assert n(79, 36, keep_expert=True) == 0 and n(79, 36, True, keep_expert=True) == 4 and n(140, 36, keep_expert=True) == 22
    assert n(140, 36, encoder_gib=12.8) == 4 and n(79, 36, encoder_gib=3.2) == 4 and n(79, 36, encoder_gib=12.8) == 0
    assert n(179, 28) == 28 and n(140, 28, sort_buckets=True) == 28 and n(179, 36, True, rows=64) == 0
    alone = types.SimpleNamespace(on=False, local_rank=0, max=lambda xs: xs)
    a = T.parse_args(v2 + ["--lm-checkpoint-skip", "auto", "--micro-batch", "32"])
    assert T.lm_skip(a, "cpu", 36, alone) == 0 and T.lm_skip(T.parse_args(v2 + ["--lm-checkpoint-skip", "7"]), "cpu", 36, alone) == 7
    from unittest import mock
    two_cards = types.SimpleNamespace(on=True, local_rank=0, max=lambda xs: [max(xs[0], -79.2)])         # the other GPU's card is smaller
    card = lambda gib: mock.patch.object(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=int(gib * 2**30)))
    with card(139.8):
        assert T.lm_skip(a, "cuda", 36, alone) == 28 and T.lm_skip(a, "cuda", 36, two_cards) == 4
        assert T.lm_skip(argparse.Namespace(**dict(vars(a), tiny=True)), "cuda", 3, alone) == 0
        sorted_ = argparse.Namespace(**dict(vars(a), sort_buckets=1))        # 1.5 x 32 = 48 rows on one GPU: nothing kept
        assert T.lm_skip(sorted_, "cuda", 36, alone) == 0
        assert T.lm_skip(argparse.Namespace(**dict(vars(sorted_), micro_batch=16, text_micro_batch=16)), "cuda", 36, alone) == 32
        ahead = argparse.Namespace(**dict(vars(a), wan_prefetch=1, video_encode_chunk=32))   # the encoder's 12.8 GB come first
        assert T.lm_skip(ahead, "cuda", 36, alone) == 4
    return dict(table={str(k): v for k, v in table.items()})


def test_row_counts_compile_once():
    """--sort-buckets gives a GPU another number of rows in every step. The compiled layers take it as one free size: torch
    compiles once more when it first sees the number change, and the CPU's code generator once more when the list of tokens
    first passes 4,096 (its choice of threads); from the fourth batch on no number of rows compiles anything, with the launch's layers
    and with every flag of speed patches A and C1 on top."""
    import fast_lm as FL
    counts, out = (32, 18, 52, 40, 24, 48, 30, 46), {}
    g, ex = np.random.default_rng(4), []
    for k in range(max(counts)):
        r = latent_rows()[k % 3]
        ex.append(W.v2_example(prompter(), dict(r, text_emb=g.normal(0, 1, 768).astype(np.float32), has_text=k != 1), S_LAT, None,
                               mode=("full", "none", "subtask", "none")[k % 4]))
        ex[-1].update(neg_pick=k % 2 == 0, neg_seed=100 + k)
    stats = torch._dynamo.utils.counters["stats"]
    calls = _varlen_cpu_kernels()
    for name, kw, fast, varlen in (("--fuse 1", {}, False, []), ("every speed flag", dict(two=True, sparse=True), True, ["flash"])):
        m = clean_model(0.5, 0.5)
        torch._dynamo.reset()
        FL.COMPILED.clear()
        FL.VARLEN[:] = varlen
        try:
            if fast:
                assert V.fast_experts(m)
                calls.clear()
                FL.turn_on_compile(stack=True)
            graphs = [int(stats["unique_graphs"])]
            for n in counts:
                o, _ = c1_step(W.collate(ex[:n]), how="compiled", model=m, **kw)
                assert math.isfinite(o["loss"])
                graphs.append(int(stats["unique_graphs"]))
        finally:
            FL.COMPILED.clear()
            FL.VARLEN.clear()
        out[name] = [b - a for a, b in zip(graphs, graphs[1:])]
        assert out[name][0] > 0 and not any(out[name][3:]) and bool(calls) == bool(varlen), (name, out[name])
    return {f"{k}: graphs compiled at {', '.join(map(str, counts))} rows": v for k, v in out.items()}


def test_no_negatives_compiles_nothing():
    """A batch in which no row was drawn as an action negative hands the value expert a slice of the LM's keys and values and
    not a fresh copy. The compiled layer must not notice (fast_lm.whole): without it torch compiles the layer once more, at some
    step of its own on every GPU, while all the others wait."""
    import fast_lm as FL
    g, ex = np.random.default_rng(4), []
    for k in range(12):
        ex.append(W.v2_example(prompter(), dict(latent_rows()[k % 3], text_emb=g.normal(0, 1, 768).astype(np.float32), has_text=True), S_LAT, None,
                               mode=("full", "none", "subtask", "none")[k % 4]))
        ex[-1].update(neg_seed=100 + k)
    stats, out, old = torch._dynamo.utils.counters["stats"], {}, FL.WHOLE[0]
    for name, fixed in (("as it was", False), ("fixed", True)):
        m = clean_model(0.5, 0.5)
        torch._dynamo.reset()
        FL.COMPILED.clear()
        FL.WHOLE[0] = fixed
        try:
            graphs = []
            for rows, negatives in ((12, True), (8, True), (10, True), (9, True), (12, False), (8, False)):
                o, _ = c1_step(W.collate([dict(x, neg_pick=negatives and k % 2 == 0) for k, x in enumerate(ex[:rows])]), how="compiled", model=m)
                assert math.isfinite(o["loss"])
                graphs.append(int(stats["unique_graphs"]))
        finally:
            FL.COMPILED.clear()
            FL.WHOLE[0] = old
        out[name] = [b - a for a, b in zip(graphs, graphs[1:])]
    assert out["fixed"][2:] == [0, 0, 0] and out["as it was"][3] > 0, out
    return out


def test_wan_prefetch():
    """--wan-prefetch: the frozen encoder in the feed's thread, one step ahead. The latents of every batch are those of the
    step's own call bit for bit, in the batches' order, with and without a source's own statistics; the time and the frames count for the step that trains on
    them; the thread and the loop may call the encoder at once; an error in it comes out of next(). train.py: losses, validation numbers,
    weights and the log's frame counts of the run without it, bit for bit, over a stop, a resume and the cool-down's change of loader."""
    import threading
    import time as clock
    import train as T
    import video_encoder as VE
    from batches import DeviceFeed
    rng = np.random.default_rng(0)
    stats = torch.linspace(-0.5, 0.5, 16), torch.linspace(0.5, 1.5, 16)

    def batch(n, rows, own):
        b = dict(latents=torch.zeros(n, 3, 16, 32, 32, dtype=torch.float16), ids=torch.full((n, 4), n), name=f"{n}")
        b["latents"][:] = 0.25
        if rows:
            b.update(video_frames=torch.from_numpy(rng.integers(0, 256, (len(rows), 3, 256, 256, 3), np.uint8)), video_rows=torch.tensor(rows))
            if own:
                b["video_stats"] = torch.from_numpy(rng.uniform(0.5, 1.5, (len(rows), 2, 16)).astype(np.float32))
                b["video_stats"][0] = float("nan")             # a row whose source brings none
        return b
    steps = [[batch(4, [0, 2], True), batch(2, [], False)], [batch(3, [1], False), batch(5, [0, 1, 4], True)], [batch(2, [0, 1], False)] * 2] * 2
    plain, ahead, busy = VE.VideoEncoder("tiny", "cpu", chunk=4), VE.VideoEncoder("tiny", "cpu", chunk=4), []
    seen, net = [], ahead.net

    def slow(x):
        assert not busy                                         # never two calls at once
        busy.append(1)
        seen.append(threading.current_thread().name.split("_")[0])
        clock.sleep(0.01)
        z = net(x)
        busy.pop()
        return z
    ahead.net = slow

    def finish(b):
        work = []
        return dict(W.encode_video(b, lambda f: ahead.encode(f, work), stats), encoder_work=work)
    feed, it, want = DeviceFeed("cpu"), iter(steps), []
    feed.line("robot", lambda: next(it), lambda bs: (bs, [dict(b) for b in bs]), finish)
    for k, bs in enumerate(steps):
        cpu, gpu = feed.next("robot")
        z = ahead(steps[0][0]["video_frames"][0])               # the loop's own call beside the thread's
        assert torch.equal(z, plain(steps[0][0]["video_frames"][0])) and all(("video_frames" in c) == ("video_frames" in b) for c, b in zip(cpu, bs))
        for b, got in zip(bs, gpu):
            ref = W.encode_video(b, plain, stats)
            ahead.count(got.pop("encoder_work"))
            assert got.keys() == ref.keys() and all(torch.equal(got[k_], v) if torch.is_tensor(v) else got[k_] == v for k_, v in ref.items()), k
            assert got["latents"].grad_fn is None and not got["latents"].is_inference()
        assert ahead.frames == plain.frames                     # and not those of the batch that is being encoded ahead
    assert ahead.seconds > 0 and set(seen) == {"device-feed", "MainThread"}
    feed.idle()
    _raises(StopIteration, lambda: feed.next("robot"))
    feed.line("bad", lambda: [dict(steps[0][0], video_frames=torch.zeros(2, 3, 256, 256, 3))], finish=finish)
    _raises(ValueError, lambda: feed.next("bad"))
    feed.close()
    # train.py
    smoke_data.make_v2_root(DATA)
    base, runs = ["--steps", "6", "--val-every", "3", "--text-ratio", "0.5", "--cooldown-frac", "0.34", "--batch", "4", "--micro-batch", "2",
                  "--source-losses", "2", "--device-prefetch", "1"], {}
    lines = lambda rid: [json.loads(x) for x in open(OUT / "run-page" / "runs" / rid / "metrics.jsonl")]
    for name, more, stop in (("off", ["0"], None), ("on", ["1"], None), ("again", ["1", "--workers", "2"], "2")):
        rid = f"wan-{name}"
        _fresh(rid)
        more = base + ["--wan-prefetch", *more]
        if stop:
            _v2_loader_run(more + ["--stop-at", stop], rid)
        out = _v2_loader_run(more, rid)
        assert ("and encodes their video targets" in out) == (name != "off") and "== cool-down from step" in out, out[-3000:]
        runs[name] = metrics(OUT / "run-page", rid), torch.load(OUT / rid / "final.pt", weights_only=False)["model"], \
            {x["step"]: x["video_encoded_frames"] for x in lines(rid) if "video_encoded_frames" in x}, [x["by_source"] for x in lines(rid) if "by_source" in x]
    for name in ("on", "again"):
        for k, (x, y) in enumerate(zip(runs["off"], runs[name])):
            assert x.keys() == y.keys() and all(torch.equal(x[n], y[n]) for n in x) if k == 1 else x == y, (name, k)
    assert sum(runs["off"][2].values()) > 0 and all(r["video"] > 0 for r in (v["loss"] for v in runs["on"][0].values() if "loss" in v)), runs["on"][0]
    v2 = ["--stage", "2b", "--init", "none", "--recipe", "v2", "--v2-data", "v2_frames:source", "--wan-prefetch", "1"]
    assert T.parse_args(v2 + ["--device-prefetch", "1"]).wan_prefetch == 1
    for bad in ([], ["--device-prefetch", "1", "--video-all", "0"], ["--device-prefetch", "1", "--v2-data", "bridge"]):
        _refused(lambda: T.parse_args(v2 + bad), "--wan-prefetch")
    return dict(weights=len(runs["on"][1]), frames_a_step=runs["on"][2])


def _raises(kind, f):
    try:
        f()
    except kind:
        return
    raise AssertionError(f"no {kind.__name__}")


def test_two_wrist_memory_note():
    """estimate_memory.py says, whenever it counts samples with two wrist views, that its peak is too low and by how much."""
    import contextlib
    import io
    import estimate_memory as EM
    said = {}
    for t in ("0", "0.27"):
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            EM.main(["--wrist-share", "0.57", "--two-wrist-share", t])
        said[t] = b.getvalue()
    assert "WARNING two wrist views" in said["0.27"] and "6.1 GiB" in said["0.27"] and "WARNING two wrist" not in said["0"]


def test_draw_costs():
    """--balance-ranks: v2.DrawCosts on a mix of every kind of source (Bridge, stores with two, one and no wrist view, a
    reasoning view, a value-only copy, FrameSkip's second range) against the samples V2Samples then builds from the same
    draws: the estimate follows the tokens and pictures each really has, and reads no picture. The parts it takes from the
    draws' own random streams (wrist dropout, the wrong instruction, the reasoning mode) match draw by draw."""
    import contextlib
    import io
    from unittest import mock
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import v2_frames as F
    import test_v2_fixes as TF
    from common import Paths
    from latents import LatentCache
    smoke_data.make_two_arm_root(TWO_ARMS)
    args = argparse.Namespace(data_root=str(TWO_ARMS), video_all=1, reasoning=0, video_augment=1, wrist=1)
    with mock.patch.dict(os.environ, {"OPI_V2_LABELS": "off", "OPI_V2_FAILURES": "off", **NO_FILTERS}), contextlib.redirect_stdout(io.StringIO()):
        mix = F.build_mix("train", args, fast=None, augment=None, latents=LatentCache(paths=Paths(TWO_ARMS)))
    sets = dict(zip(mix.names, mix.sets))
    dead = sets["fineart"].f.stitched_dead                 # the old stitched picture whose left half shows nothing: one view, not two
    assert dead[0].tolist() == [True, False] and not dead[1:].any() and sets["fineart"].outline(3)["n_wrist"] == 1, dead
    texts = ["Pick up the red block.", "Put the cup on the plate."]                       # smoke_data.make_v2_root's
    sets["droid+reason"] = F.ReasonView(sets["droid"], [r for k in range(5) for r in TF.reason_rows({k: 30}, 4, 2, texts[k % 2])])
    mix = F.V2Mix(sets, {n: 1.0 for n in sets})
    src = W.Pruned(mix, np.arange(len(mix))[::-1])
    s = dict(S_ALL, wrist=1, wrist_dropout=0.3, wrong_instruction=0.2, instruction_dropout=0.1, fail_policy="none", action_latent=1)
    p = prompter()
    cost, data = W.DrawCosts(src, s, seed=3, n_image=p.n_image), W.V2Samples(src, p, s, seed=3)
    g = np.random.default_rng(0)
    draws = [(int(i) + (src.N if k % 3 == 0 else 0), k) for k, i in enumerate(g.integers(0, len(mix), 240))]
    with mock.patch.object(F.ShardStore, "image", side_effect=AssertionError("a picture was read")), \
            mock.patch.object(W.BridgeV2Source, "image", side_effect=AssertionError("a picture was read")):
        est = cost(draws)
    assert np.array_equal(est, cost(draws))
    exs = [data[d] for d in draws]
    real = np.array([len(e["ids"]) + cost.PICTURE * len(e["wrist_images"]) + cost.PAST * len(e["past_images"])
                     + cost.ENCODED * len(e.get("video_frames", ())) for e in exs])
    off = est - real
    r = float(np.corrcoef(est, real)[0, 1])
    assert r > 0.9 and off.std() < 0.5 * real.std(), (r, off.std(), real.std())
    same, tokens = cost.both(draws)               # and the length alone, for --sort-buckets
    ids = np.array([len(e["ids"]) for e in exs], float)
    fit = float(np.corrcoef(tokens, ids)[0, 1])
    assert np.array_equal(same, est) and fit > 0.9 and (tokens - ids).std() < 0.5 * ids.std(), (fit, (tokens - ids).std(), ids.std())
    # switching one part off shows whose draws were taken as wrist, encoded or written: they are the samples'
    base = {k: getattr(W.DrawCosts, k) for k in ("PICTURE", "ENCODED")}
    for k, has in (("PICTURE", [len(e["wrist_images"]) for e in exs]), ("ENCODED", [len(e.get("video_frames", ())) for e in exs])):
        with mock.patch.object(W.DrawCosts, k, base[k] + 1000.0):
            assert np.allclose((cost(draws) - est) / 1000.0, np.asarray(has, float)), k
    modes = [e["reason_mode"] for e in exs]
    assert {"full", "subtask", "none"} <= set(modes) and {0, 1, 2} == {len(e["wrist_images"]) for e in exs} and any(e["v_neg"] for e in exs)
    with mock.patch.dict(W.CAPS, {k: 0 for k in W.CAPS}):
        text = est - cost(draws)
    assert [bool(x) for x in text] == [m != "none" for m in modes]
    # and with two GPUs' worth of these draws in a step, the shares come out more even on the real numbers too
    from batches import even_shares
    c, w, step = real.reshape(5, 48), 4, []
    for k in range(5):
        parts = even_shares(est.reshape(5, 48)[k], w, 2)
        step.append((c[k].reshape(w, -1).sum(1).max() / c[k].sum() * w, max(c[k][q].sum() for q in parts) / c[k].sum() * w))
    before, after = np.mean(step, 0)
    assert after < before, (before, after)
    return dict(correlation=round(r, 4), length_correlation=round(fit, 4), slowest_share=(round(float(before), 3), round(float(after), 3)))


def test_one_lm_pass():
    """While the quality token is off, the value expert reads the policy's LM pass (v2.Trainer.one_lm_pass), so the LM
    runs once a micro-batch. Every loss, count and gradient is the two passes' up to rounding (the matrix products run
    on another number of rows, so not bit for bit), the value loss still sends no gradient into the LM, and every case
    that is not provably the same keeps two passes. v2.validate the same, with one pass where it had three."""
    import contextlib
    b, s = _speed_batch(), dict(S_ALL, action_negatives=0.5)
    b = dict(b, **V.host_parts(b))
    assert int(b["vlen"].min()) < int(b["vlen"].max())            # rows whose policy tokens stand inside the cut prefix
    m = wake(build(s))
    calls, lm_forward = [], m.lm.forward
    m.lm.forward = lambda *a, **k: (calls.append(torch.is_grad_enabled()), lm_forward(*a, **k))[1]

    def go(share, step=0, tr=None, bb=b, terms=("fast", "reason", "flow", "vit", "value"), **kw):
        tr = tr or W.Trainer(m, s, quality_start=100)
        if not share:
            tr.one_lm_pass = lambda *a: False
        m.zero_grad(set_to_none=True)
        calls.clear()
        o = tr.robot_loss(bb, torch.Generator().manual_seed(1), step=step, **kw)
        n = len(calls)
        sum(o[f"{k}_sum"] for k in terms).backward()
        return n, V.numbers(o), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, tr
    (n0, o0, g0, t0), (n1, o1, g1, t1) = go(False), go(True)
    assert (n0, n1) == (2, 1) and o0["value_n"] and o0["reason_n"] and o0["neg_n"]
    assert set(o0) == set(o1) and set(g0) == set(g1)
    loss = max(abs(o1[k] - o0[k]) / max(abs(o0[k]), 1e-3) for k in o0)
    top = max(float(g.abs().max()) for g in g0.values())
    grad = max(float((g1[k] - g0[k]).abs().max()) / top for k in g0)
    assert loss < 1e-4 and grad < 1e-5, (loss, grad)
    assert torch.equal(t0.qgen.get_state(), t1.qgen.get_state())
    r0, r1 = (np.concatenate([np.asarray(v) for _, v in sorted(t.buffer.data.items())]) for t in (t0, t1))
    assert len(r0) and np.allclose(r0, r1, atol=1e-5)
    # a run whose quality token never starts keeps no advantages and asks no other GPU for them; nothing else changes
    for start, last, kept in ((100, 100, 0), (100, 101, len(r1)), (100, None, len(r1))):
        asked = []
        t2 = W.Trainer(m, dict(s, value_fail_share=0.0, value_sim_fail_share=0.0), quality_start=start,
                       gather=lambda x: (asked.append(1), [x])[1])
        t2.last_step = last
        _, o2, g2, _ = go(True, tr=t2)
        assert sum(len(v) for v in t2.buffer.data.values()) == kept and len(asked) == bool(kept)
        assert o2 == o1 and all(torch.equal(g2[k], g1[k]) for k in g1)
    # the stop-gradient: the value loss alone reaches the value expert and nothing else
    _, _, gv, _ = go(True, terms=("value",))
    live = {k for k, g in gv.items() if bool(g.any())}
    assert live and all(k.startswith("v2.value.") for k in live), live
    # two passes whenever q may differ from 0, or the pass is not the packed one
    assert go(True, step=100)[0] == 2 and go(True, q=torch.zeros(len(b["ids"])))[0] == 2
    assert go(True, bb=_speed_batch())[0] == 2
    assert go(True, tr=W.Trainer(m, dict(s, fail_policy="low_q"), quality_start=100))[0] == 2
    assert go(True, tr=W.Trainer(m, dict(s, fail_policy="none"), quality_start=100))[0] == 1
    # the v2 recipe as it launches: the quality token never starts, no failure trains the policy, so one pass at any step
    import train as T
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--steps", "750000"])
    sv = T.v2_settings(a)
    assert a.pack == 1 and sv["fail_policy"] == "none" and a.quality_start >= a.steps, (a.pack, sv["fail_policy"], a.quality_start)
    for step in (0, 3000, 749_999):
        tr = W.Trainer(m, dict(s, fail_policy=sv["fail_policy"]), quality_start=a.quality_start)
        tr.last_step = a.steps
        assert go(True, step=step, tr=tr)[0] == 1 and not tr.buffer.data
    # with the outcome weights scaled over the whole step (balance_step): the same weights, losses and gradients in two
    # micro-batches of different outcomes, and the GPUs are asked once a step, not once a micro-batch
    b2 = dict(b, host=dict(b["host"]))
    for d in (b2, b2["host"]):
        d["v_success"], d["v_orig_success"] = torch.zeros_like(b["v_success"]), torch.zeros_like(b["v_orig_success"])
    dom = dict(v_domain=["real", "real", "sim"] * 2)
    parts, got = [dict(b, **dom), dict(b2, **dom)], []
    for share in (False, True):
        asked = []
        tr = W.Trainer(m, dict(s, fail_policy="none", value_fail_share=0.4, value_sim_fail_share=0.5), quality_start=a.quality_start,
                       gather=lambda x: (asked.append(1), [x])[1])
        tr.last_step = a.steps
        tr.balance_step(parts)
        scale, runs = tr.balance_scale, [go(share, tr=tr, bb=x) for x in parts]
        assert tr.balance_scale == scale and scale != 1.0 and len(asked) == 1 and [r[0] for r in runs] == [2 - share] * 2
        got.append((scale, runs, tr.balance.state_dict()))
    assert got[0][0] == got[1][0] and got[0][2] == got[1][2]
    for (_, x0, y0, _), (_, x1, y1, _) in zip(got[0][1], got[1][1]):
        assert max(abs(x1[k] - x0[k]) / max(abs(x0[k]), 1e-3) for k in x0) < 1e-4
        assert max(float((y1[k] - y0[k]).abs().max()) for k in y0) / max(float(g.abs().max()) for g in y0.values()) < 1e-5
    assert got[1][1][0][1]["value_sum"] != o1["value_sum"]          # the weights do something here
    # validation: per batch 1 pass with it, 2 without; the policy's numbers are the same bit for bit
    vb, res = _speed_batch(), []
    for share in (False, True):
        calls.clear()
        r = W.validate(m, S_ALL, [vb], [], prompter(), "cpu", contextlib.nullcontext(), sample_steps=2, copycat=False,
                       one_lm_pass=share)
        assert len(calls) == 2 - share, len(calls)
        res.append(r)
    assert all(res[0][k] == res[1][k] for k in ("flow", "fast", "reason", "chunk_mse"))
    assert abs(res[0]["value"] - res[1]["value"]) < 1e-4 * abs(res[0]["value"])
    # value_only (fixed_val.py's domains): the value prefix alone, never the policy's pass, with either setting
    for share in (False, True):
        calls.clear()
        r = W.validate(m, S_ALL, [vb], [], prompter(), "cpu", contextlib.nullcontext(), sample_steps=2, copycat=False,
                       one_lm_pass=share, value_only=True)
        assert len(calls) == 1 and r["value"] == res[0]["value"] and r["flow"] == 0.0, (len(calls), r["value"], res[0]["value"])
    m.lm.forward = lm_forward
    return dict(worst_loss=loss, worst_grad=grad, value=[r["value"] for r in res])


# ---------- the video tokens read the true actions, and no text (--video-clean-actions, --video-blind-text) ----------
def clean_model(p, q):
    m = latent_model()
    m.video.clean_p, m.video.blind_p = p, q
    return m


@torch.no_grad()
def test_clean_action_mask():
    p, raws = prompter(), latent_rows()
    b = W.collate([W.v2_example(p, r, S_LAT, None) for r in raws])
    B, N = 3, V.N_PER_FRAME
    g = torch.Generator().manual_seed(1)
    x, tau = torch.randn(b["actions"].shape, generator=g), torch.tensor([0.3, 0.6, 0.9])
    off, on = clean_model(0, 0), clean_model(1.0, 1.0)
    T, F_ = torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.bool)

    def run(m, x=x, ctx=None, bb=b, copy=None, clean=F_, blind=F_, seed=3):
        ctx = ctx if ctx is not None else _ctx(m, b)[0]
        vd = off.video_draws(bb, torch.Generator().manual_seed(seed), dual=True)
        if copy != "none":
            t2 = torch.where(clean, torch.zeros_like(tau), tau)
            vd["copy"] = dict(x=V.mask_dims(torch.where(clean[:, None, None], bb["actions"], x), bb), tau=t2, blind=blind)
        v, ex = m.expert(ctx, V.mask_dims(x, bb), tau, bb["state"], bb["act_pos"], m.lm.rope,
                         video=m.video_inputs(bb, vd, tau, keep=(1,)), act_keys=bb["action_valid"])
        return v, ex["video_h"], ex["feats"][1]
    # 1. nothing clean, nothing blind: the copy is the action rows again, so the model is the one of before
    v0, h0, _ = run(off, copy="none")
    v1, h1, _ = run(off)
    same = max(float((v1 - v0).abs().max()), float((h1 - h0).abs().max()))
    assert same < 1e-5, same
    # 2. the policy's velocity never sees the copy: bit-identical whatever is clean, blind or in the copy
    va, ha, _ = run(on)
    b9 = dict(b, actions=b["actions"] + 1)
    for kw in (dict(clean=T), dict(clean=T, blind=T), dict(clean=T, blind=T, bb=b9)):
        assert torch.equal(run(on, **kw)[0], va), kw.keys()
    # 3. clean rows: the video follows the true actions and ignores the policy's noisy ones
    _, hc, fc = run(on, clean=T)
    _, hn, fn = run(on, clean=T, x=x + 1)
    assert torch.equal(hc, hn) and torch.equal(fc, fn)
    _, hd, _ = run(on, clean=T, bb=b9)
    assert torch.equal(hd[:, :N], hc[:, :N]) and all(not torch.equal(hd[r, N:], hc[r, N:]) for r in range(B))
    # 4. blind rows: every key and value after the last picture token replaced: the video does not move
    img = on.picture_mask(b)
    ctx, _ = _ctx(on, b)
    ctx2 = dict(ctx, kv=[tuple(torch.where(img[:, :, None, None], t, torch.randn_like(t)) for t in kv) for kv in ctx["kv"]])
    blind = torch.tensor([True, False, True])
    _, h1, _ = run(on, ctx=ctx, clean=T, blind=blind)
    v2, h2, _ = run(on, ctx=ctx2, clean=T, blind=blind)
    assert torch.equal(h1[0], h2[0]) and torch.equal(h1[2], h2[2]) and not torch.equal(h1[1, N:], h2[1, N:])
    assert torch.equal(h1[1, :N], h2[1, :N]) and not torch.equal(v2, va)        # the clean frame reads no text at all
    # the pictures come first and the LM is causal: another instruction leaves their keys and values alone
    ids = torch.where(img | (b["kind"] != V.KIND_TEXT), b["ids"], (b["ids"] + 17) % 1000)
    (_, k1), (_, k2) = _ctx(on, b), _ctx(on, dict(b, ids=ids))
    assert all(torch.equal(s[img], t[img]) for q1, q2 in zip(k1, k2) for s, t in zip(q1, q2))
    # 5. a padded step of the true chunk reaches nothing
    pad = ~b["action_valid"]
    bp = dict(b, actions=torch.where(pad[..., None], b["actions"] + 5, b["actions"]))
    assert bool(pad.any()) and torch.equal(run(on, clean=T, bb=bp)[1], hc)
    # 6. run time gives the training pass's actions
    alone = on.action_velocity(_ctx(on, b)[0], x, tau, b)
    assert float((alone - va).abs().max()) < 1e-5
    return dict(copy_vs_before=same)


def test_clean_action_loss():
    p, raws = prompter(), latent_rows()
    b = W.collate([W.v2_example(p, r, S_LAT, None) for r in raws])
    def go(m, bb=b, teacher=True):
        t = V.EmaTeacher(m) if teacher else None
        return W.Trainer(m, S_LAT).robot_loss(bb, torch.Generator().manual_seed(1), 0, video_gen=torch.Generator().manual_seed(3),
                                              teacher=t)
    # the flow, FAST and value terms keep every sample and every bit; only the video terms move
    a, c = go(clean_model(0.0, 1e-9)), go(clean_model(1.0, 1.0))
    for k in ("flow_sum", "flow_n", "fast_sum", "value_sum"):
        assert float(a[k]) == float(c[k]), k
    assert float(a["video_sum"]) != float(c["video_sum"]) and float(a["video_n"]) == float(c["video_n"])
    assert float(c["video_bin_n"][1:].sum()) == 0            # clean samples are logged at tau 0
    # the video and self-flow losses reach action_in, never the LM; the flow loss is not in them
    m = clean_model(1.0, 1.0)
    o = go(m)
    (o["video_sum"] + o["selfflow_sum"]).backward()
    g = grads(m)
    assert float(m.expert.action_in.weight.grad.abs().sum()) > 0 and not any(g[k] for k in ("lm", "vision", "projector", "value")), g
    # a sample without any real action (human video) is never clean nor blind
    h = dict(b, action_valid=torch.zeros_like(b["action_valid"]), action_mask=torch.zeros_like(b["action_mask"]))
    d = m.video_draws(h, torch.Generator().manual_seed(3))
    assert not d["clean"].any() and not d["blind"].any()
    with torch.no_grad():
        assert float(go(m, h)["video_sum"]) == float(go(m, dict(h, actions=h["actions"] + 3))["video_sum"])
    # the shares
    big = {k: (v[:1].expand(4000, *v.shape[1:]) if torch.is_tensor(v) else v) for k, v in b.items()}
    big["latents"] = torch.zeros(4000, 3, 16, 32, 32)
    s = clean_model(0.5, 0.5).video_draws(big, torch.Generator().manual_seed(0))
    share = float(s["clean"].float().mean()), float(s["blind"].float().mean())
    assert abs(share[0] - .5) < .03 and abs(share[1] - .25) < .03 and not (s["blind"] & ~s["clean"]).any(), share
    return dict(shares=share)


def test_packed_video():
    """--pack with the video tokens' own copy of the actions (--video-clean-actions, --video-blind-text) and the ViT
    head's text embeddings: every loss, count and gradient of the padded run up to rounding, whether every sample runs
    the video tokens (as on several GPUs) or only those with latents, recomputed and compiled (--fuse) too. The compiled
    layers then serve the passes without the copy: validation of the video and the actions alone."""
    import fast_lm as FL
    p, raws = prompter(), latent_rows() * 2
    g = np.random.default_rng(4)
    modes, ex = ("full", "none", "subtask", "none", "full", "subtask"), []
    for k, r in enumerate(raws):
        r = dict(r, text_emb=g.normal(0, 1, 768).astype(np.float32), has_text=k != 1)
        ex.append(W.v2_example(p, r, S_LAT, None, mode=modes[k]))
    b = W.collate(ex)
    n = b["attn"].sum(1)
    assert len(set(n.tolist())) > 2 and "text_emb" in b and b["has_text"].tolist() == [k != 1 for k in range(6)]
    seed = 2
    d = clean_model(0.5, 0.5).video_draws(b, torch.Generator().manual_seed(seed), dual=True)
    kinds = set(zip(d["clean"].tolist(), d["blind"].tolist()))
    assert kinds == {(False, False), (True, False), (True, True)}, kinds       # noisy, clean, clean without text
    worst, diff, evals = 0.0, 0.0, {}

    def go(uniform, how):
        m = clean_model(0.5, 0.5)
        m.uniform_video = uniform
        if how == "compiled":
            FL.turn_on_compile()
        if how in ("recomputed", "compiled"):
            m.train()
            V.enable_checkpointing(m)
            m.expert.checkpoint = True
        bb = dict(b, **(V.host_parts(b) if how != "padded" else {}))
        copies, tokens = [], m.video.tokens
        m.video.tokens = lambda *a, **k: (copies.append(k.get("copy")), tokens(*a, **k))[1]
        o = W.Trainer(m, S_LAT, quality_start=0).robot_loss(bb, torch.Generator().manual_seed(1), 5, video_gen=torch.Generator().manual_seed(seed),
                                                            teacher=V.EmaTeacher(m), vit_text=True)
        del m.video.tokens
        assert any(c is not None and bool(c["blind"].any()) for c in copies)
        sum(o[k] for k in ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")).backward()
        grad = {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}
        if uniform and how in ("padded", "compiled"):       # the same layers without the copy, in the shapes of validation
            with torch.no_grad():
                sub = V._rows(b, b["has_video"].nonzero().squeeze(1))
                ctx, _ = _ctx(m, b)
                evals[how] = [m.expert(V._ctx_rows(ctx, b["has_video"].nonzero().squeeze(1)), sub["actions"], torch.full((4,), .5), sub["state"],
                                       sub["act_pos"], m.lm.rope, act_keys=sub["action_valid"],
                                       video=m.video_inputs(sub, m.video_draws(sub, torch.Generator().manual_seed(7)), torch.full((4,), .5)))[1]["video_h"],
                              m.action_velocity(ctx, b["actions"], torch.full((6,), .5), b)]
        return V.numbers(o), grad

    try:
        for uniform in (True, False):
            o0, g0 = go(uniform, "padded")
            assert o0["video_n"] and o0["selfflow_sum"] and o0["fast_n"] and o0["reason_n"]
            top = max(float(x.abs().max()) for x in g0.values())
            for how in ("packed", "recomputed", "compiled"):
                o1, g1 = go(uniform, how)
                assert set(o0) - {"h_state"} == set(o1) - {"h_state"} and set(g0) == set(g1)
                for k in o0:
                    x, y = (np.atleast_1d(np.asarray(o[k], np.float64)) for o in (o0, o1))
                    worst = max(worst, float((np.abs(x - y) / np.maximum(np.abs(x), 1e-3)).max()))
                diff = max(diff, *(float((g1[k] - g0[k]).abs().max()) / top for k in g0))
        assert FL.expert_layer in FL.COMPILED and any(k[0][4] == 16 for k in FL.COMPILED[FL.expert_layer])       # 8 actions + 8 copies come first
        served = max(float((x - y).abs().max()) for x, y in zip(evals["padded"], evals["compiled"]))
    finally:
        FL.COMPILED.clear()
    assert worst < 1e-4 and diff < 1e-5 and served < 1e-4, (worst, diff, served)
    return dict(worst_loss=worst, worst_grad=diff, without_copy=served)


def expert_batch():
    """Six samples that hold every per-row case of the experts' mask at once: with a clean latent and without (clean_ok), a
    chunk that runs past the episode's end (act_keys), prefixes of different lengths (padding); clean_model(0.5, 0.5) with
    video seed 2 then draws noisy, clean and clean-and-blind copies (img, blind)."""
    g, ex = np.random.default_rng(4), []
    for k, (r, mode) in enumerate(zip(latent_rows() * 2, ("full", "none", "subtask", "none", "full", "subtask"))):
        ex.append(W.v2_example(prompter(), dict(r, text_emb=g.normal(0, 1, 768).astype(np.float32), has_text=k != 1), S_LAT, None, mode=mode))
        ex[-1].update(neg_pick=k % 2 == 0, neg_seed=100 + k)
    b = W.collate(ex)
    d = clean_model(0.5, 0.5).video_draws(b, torch.Generator().manual_seed(2), dual=True)
    assert set(zip(d["clean"].tolist(), d["blind"].tolist())) == {(False, False), (True, False), (True, True)}
    assert len(set(b["has_clean"].tolist())) == 2 and not bool(b["action_valid"].all()) and len(set(b["attn"].sum(1).tolist())) > 2
    return b


def test_fast_experts():
    """--fast-experts against the boolean mask, over all five per-row cases of the mask in one batch (clean_ok, act_keys, img,
    blind, padding), for the action expert, its self-flow teacher, the value expert, its slow copy and the action negatives:
      1. the rule: at every call, the pairs that the 8 extra numbers rule out are exactly the pairs the boolean mask forbids,
         for every sample, query row and key (not only for the rows unmask() looks at);
      2. every loss term, count and parameter gradient equals the mask's, float32 and bf16, plain, recomputed and compiled
         (the value expert's layers as one function), with every sample or only some running the video tokens;
      3. the check can fail: with RULE_OUT = 0 (nothing ruled out) the losses differ; so do they with any one case dropped;
      4. the no-leak tests of the mask pass with the flag on; PyTorch takes the call with FlashAttention as its only choice."""
    import fast_lm as FL
    from torch.nn.attention import SDPBackend, sdpa_kernel
    b, terms = expert_batch(), ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")
    real, seen, spoil = FL.unmask, [], [None]

    def checked(mask, groups):
        q, k = real(mask, groups)
        assert torch.equal(torch.einsum("tc,bsc->bts", q.float(), k.float()) > 0, ~mask[:, 0]), groups      # 1
        assert (q.sum(1) == 1).all() and mask[:, 0].any(-1).all()                    # every row has something to read
        seen.append((tuple(groups), len({m.numpy().tobytes() for m in mask[:, 0]})))
        return q, (k if spoil[0] is None else spoil[0](k, groups, mask))

    def go(fast, how="plain", uniform=True, bf16=False, model=lambda: clean_model(0.5, 0.5), negatives=0.5):
        m = model()
        m.uniform_video = uniform
        tr, teacher = W.Trainer(m, dict(S_LAT, action_negatives=negatives), quality_start=0), V.EmaTeacher(m)
        if fast:
            assert V.fast_experts(m, teacher, tr.ema) == 4      # the two experts and their two copies
        if how == "compiled":
            FL.turn_on_compile(stack=True)
        if how != "plain":
            m.train()
            V.enable_checkpointing(m)
            m.expert.checkpoint = True
        with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
            o = tr.robot_loss(dict(b, **V.host_parts(b)), torch.Generator().manual_seed(1), 5,
                              video_gen=torch.Generator().manual_seed(2), teacher=teacher, vit_text=True)
        sum(o[k] for k in terms).backward()
        return V.numbers(o), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}

    def gap(x, y):
        (o0, g0), (o1, g1) = x, y
        assert set(o0) == set(o1) and set(g0) == set(g1)
        rel = {k: float((np.abs(p - q) / np.maximum(np.abs(p), 1e-3)).max()) for k, p, q in
               ((k, *(np.atleast_1d(np.asarray(o[k], np.float64)) for o in (o0, o1))) for k in o0 if k != "h_state")}
        return (max(rel[k] for k in terms), max(float((g1[k] - g0[k]).abs().max() / g0[k].abs().max().clamp(min=1e-12)) for k in g0),
                max(rel.values()))            # the losses, the gradients, and every number of the log (some are small differences of large ones)

    out, FL.unmask = {}, checked
    try:
        for bf16 in (False, True):
            for uniform in (True, False):
                want = go(0, uniform=uniform, bf16=bf16)
                assert not seen and all(want[0][k] for k in terms) and want[0]["neg_n"] > 0
                value = [k for k in want[1] if k.startswith("v2.value.")]
                assert value and any(k.startswith("expert.") for k in want[1]) and any(k.startswith("video.") for k in want[1])
                for how in ("plain", "recomputed", "compiled"):
                    if how == "compiled":        # against the mask in the same compiled layers
                        want = go(0, how, uniform, bf16)
                        FL.COMPILED.clear()
                    seen.clear()
                    got = gap(want, go(1, how, uniform, bf16))
                    kinds = {len(g) for g, _ in seen}
                    assert 4 in kinds and 3 in kinds and max(n for _, n in seen) >= 4, seen      # the four groups of the action expert
                    if how == "compiled":
                        assert FL.expert_stack in FL.COMPILED and FL.expert_layer in FL.COMPILED
                    FL.COMPILED.clear()
                    seen.clear()
                    out[f"{'bf16' if bf16 else 'fp32'}, {how}, {'all' if uniform else 'some'} with video"] = got
        tol = lambda k: (1e-6, 1e-5, 1e-3) if k.startswith("fp32") else (1e-3, 2e-2, 2e-2)      # 2
        bad = {k: v for k, v in out.items() if any(x > t for x, t in zip(v, tol(k)))}
        assert not bad, bad
        want, spoiled = go(0), {}                                                    # 3
        L = lambda mask: mask.shape[3] - mask.shape[2]                               # the prefix's keys come first
        def drop(group, part, n_groups):
            def f(k, groups, mask):
                k = k.clone()
                if len(groups) == n_groups:
                    k[:, slice(0, L(mask)) if part == "prefix" else slice(L(mask), None), group] = False
                return k
            return f
        cases = dict(everything=lambda k, g, m: torch.zeros_like(k), padding=drop(0, "prefix", 4), act_keys_and_clean_ok=drop(0, "own", 4),
                     copy_apart=drop(1, "own", 4), img=drop(2, "prefix", 4), clean_frame_apart=drop(2, "own", 4), blind=drop(3, "prefix", 4),
                     v_alone=drop(0, "own", 3))
        for name, f in cases.items():
            spoil[0] = f
            spoiled[name] = max(gap(want, go(1)))
        spoil[0] = None
        assert min(spoiled.values()) > 1e-3, spoiled
        plain, FL.unmask = V.build, real                                             # 4
        V.build = lambda *x, **k: (lambda m: (V.fast_experts(m), m)[1])(plain(*x, **k))
        try:
            for f in (test_action_latent_mask, test_clean_action_mask, test_pad_mask_attention):
                f()
        finally:
            V.build = plain
        far, flash = FL.check_unmask("cpu")                                          # train.py's own check at the start
        assert far < 1e-5 and flash is None
        FL.RULE_OUT = 1.0                                                            # a rule too weak to rule anything out
        try:
            FL.check_unmask("cpu")
            raise AssertionError("the start-up check passed a rule that rules nothing out")
        except RuntimeError as e:
            assert "changes the attention's output" in str(e)
        finally:
            FL.RULE_OUT = 4096.0
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            q, k, v = torch.randn(2, 4, 3, 16), torch.randn(2, 2, 5, 16), torch.randn(2, 2, 5, 16)
            mask = torch.rand(2, 1, 3, 5) > 0.4
            mask[..., 0] = True
            y = FL.attend(q, k, v, FL.unmask(mask, [1, 1, 1]), True)
        assert torch.allclose(y, FL.attend(q, k, v, mask, True), atol=1e-6)
    finally:
        FL.unmask = real
        FL.COMPILED.clear()
    # train.py's flag: off by default, stage 2b only, free to change at a resume
    import train as T
    v2 = ["--stage", "2b", "--init", "none", "--recipe", "v2"]
    x = T.parse_args(v2)
    assert not x.fast_experts and T.parse_args(v2 + ["--fast-experts", "1"]).fast_experts
    T.check_resume_args(T.parse_args(v2 + ["--fast-experts", "1"]), {k: v for k, v in vars(x).items() if k != "fast_experts"})
    _refused(lambda: T.parse_args(["--stage", "2a", "--fast-experts", "1"]), "--fast-experts")
    return dict({k: [float(f"{x:.2g}") for x in v] for k, v in out.items()}, dropped={k: float(f"{v:.2g}") for k, v in spoiled.items()})


# ---------- several noise draws of the actions in one pass (--flow-draws, --tau-strata; V2.md, section 5l) ----------
def test_tau_strata():
    """--tau-strata: each time, at every place of the micro-batch and of a sample's draws, has the distribution of S1.sample_tau
    (tested against its exact CDF, also where the draws do not divide the samples); in every call one draw lies in each of the
    n k equal bins of u, a sample's draws in different k-ths and the first draws evenly over the k-ths; the mean of a
    function of tau over a micro-batch varies less than with independent times."""
    from scipy.stats import kstest
    S1 = V.S1
    cdf = lambda t: np.clip((np.asarray(t, np.float64) - S1.TAU_MIN) / S1.TAU_SCALE, 0, 1) ** S1.BETA_A        # Beta(a, 1): x^a
    tau = V.stratified_tau
    lowest = 1.0
    for n, k, calls in ((32, 4, 3000), (6, 4, 6000), (5, 3, 6000), (7, 1, 6000)):
        g = torch.Generator().manual_seed(n)
        x = torch.stack([tau(n, k, g) for _ in range(calls)]).numpy()                    # [calls, n, k]
        assert x.shape == (calls, n, k) and x.dtype == np.float32 and x.min() >= S1.TAU_MIN and x.max() <= 1
        u = cdf(x)
        places = [kstest(u[:, i, j], "uniform").pvalue for i in range(min(n, 8)) for j in range(k)]
        lowest = min(lowest, min(places) * len(places))                                  # Bonferroni
        for c in u[:500]:
            assert np.array_equal(np.sort((c * n * k).astype(int).ravel()), np.arange(n * k))
            part = (c * k).astype(int)
            assert (np.sort(part, 1) == np.arange(k)).all()
            if n % k == 0:
                assert (np.bincount(part[:, 0], minlength=k) == n // k).all()
    assert lowest > 0.01, lowest
    # about 10,000 draws of each sampler against the exact distribution
    g, qs = torch.Generator().manual_seed(0), np.linspace(0.05, 0.95, 19)
    old, new = S1.sample_tau(10_240, g).double().numpy(), torch.cat([tau(32, 4, g).flatten() for _ in range(80)]).double().numpy()
    exact = np.r_[S1.TAU_SCALE * 0.6 + S1.TAU_MIN, S1.TAU_SCALE * (1.5 / (2.5 ** 2 * 3.5)) ** 0.5, S1.TAU_SCALE * qs ** (1 / 1.5) + S1.TAU_MIN]
    off = lambda x: np.abs(np.r_[x.mean(), x.std(), np.quantile(x, qs)] - exact)
    many = off(S1.sample_tau(4_000_000, g).double().numpy())
    assert many.max() < 1e-3 and off(new).max() < 0.005, (many, off(new))
    # the spread of a micro-batch's mean of tau and of tau^2, 32 samples
    spread = {}
    for k in (1, 4):
        a = torch.stack([S1.sample_tau(32 * k, g) for _ in range(4000)])
        b = torch.stack([tau(32, k, g).flatten() for _ in range(4000)])
        spread[k] = [round(float(f(a).mean(1).var() / f(b).mean(1).var())) for f in (lambda t: t, lambda t: t ** 2)]
        assert min(spread[k]) > 50, spread
    return dict(lowest_p=round(lowest, 3), off_mean_std_worst_quantile=[[round(float(x), 5) for x in (o[0], o[1], o[2:].max())] for o in (off(old), off(new))],
                ks=[round(float(kstest(cdf(x), "uniform").statistic), 5) for x in (old, new)], variance_of_the_mean_falls_by=spread)


FLOW_TERMS = ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")


def _flow_step(b, draws=1, fast=False, how="plain", uniform=True, bf16=False, terms=FLOW_TERMS, strata=False, fixed=None, copy=(0.5, 0.5)):
    """One robot loss of the launch's kind on b with fixed noise, and the gradients of the sum of `terms`. fixed: (tau, noise) of
    the flow loss."""
    import fast_lm as FL
    m = clean_model(*copy)
    m.uniform_video, m.flow_draws, m.tau_strata = uniform, draws, strata
    tr, teacher = W.Trainer(m, dict(S_LAT, action_negatives=0.5), quality_start=0), V.EmaTeacher(m)
    if fast:
        assert V.fast_experts(m, teacher, tr.ema) == 4
    if how == "compiled":
        FL.turn_on_compile(stack=True)
    if how != "plain":
        m.train()
        V.enable_checkpointing(m)
        m.expert.checkpoint = True
    if fixed is not None:
        m.flow_terms = lambda *a, **k: type(m).flow_terms(m, *a, **k, tau=fixed[0], noise=fixed[1])
    gen, vgen = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
    with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        o = tr.robot_loss(dict(b, **V.host_parts(b)), gen, 5, video_gen=vgen, teacher=teacher, vit_text=True)
    sum(o[k] for k in terms).backward()
    return V.numbers(o), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}, (gen.get_state(), vgen.get_state())


def _whole(a, b):
    """The difference of two gradients as one vector, relative to the first."""
    return float((sum((a[k] - b[k]).double().pow(2).sum() for k in a) / sum(x.double().pow(2).sum() for x in a.values())).sqrt())


def test_flow_draws():
    """--flow-draws K, on the batch with every per-row case of the experts' mask:
      1. one draw is today's loss: the same numbers, gradients and random streams with the flags' defaults written out;
      2. isolation: other noise and another time in one draw move no other draw's velocity, no video row and no hidden layer of
         one, by any bit (without the video's own copy of the actions the video reads the first draw, and only that one), for
         every layout of the expert's rows, with and without the mask tensor; each draw's velocity is that of a pass alone;
      3. K = 4 leaves every other loss and its gradients alone: the LM, the vision encoder, the FAST, ViT and value parts bit for
         bit, the experts' video and self-flow gradients up to rounding;
      4. the flow gradient of K draws is the mean of those of the K draws one by one, and flow_n stays;
      5. --fast-experts gives the mask's losses and gradients at K = 4, and rules out exactly the mask's pairs;
      6. validation keeps its one draw; train.py's checks."""
    import fast_lm as FL
    b, K, same = expert_batch(), 4, lambda x, y: x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
    # 1.
    g = torch.Generator().manual_seed(1)
    noise, tau = torch.randn(b["actions"].shape, generator=g), V.S1.sample_tau(len(b["actions"]), g)
    one, was = _flow_step(b), _flow_step(b, fixed=(tau, noise))
    assert one[0] == was[0] and same(one[1], was[1]) and torch.equal(one[2][0], g.get_state()) and torch.equal(one[2][1], was[2][1])
    # 2.
    B, A, D = b["actions"].shape
    g = torch.Generator().manual_seed(5)
    noise, tau = torch.randn(B, K, A, D, generator=g), V.S1.sample_tau(B * K, g).view(B, K)
    noise2, tau2 = noise + torch.randn(noise.shape, generator=g), V.S1.sample_tau(B * K, g).view(B, K)
    layouts = {"copy and clean frame (the launch)": clean_model(0.5, 0.5), "clean frame, no copy": clean_model(0, 0),
               "video, no clean frame for the actions": V.build(LM, "2b", weights="random", tiny=True, seed=0, video=V.video_settings(dict(video=True)), v2=S_ALL).eval()}
    leak, alone = 0.0, 0.0
    with torch.no_grad():
        for name, m in layouts.items():
            for m.expert.fast in (False, True):
                ctx, _ = _ctx(m, b)
                vd = m.video_draws(b, torch.Generator().manual_seed(2), dual=True)
                if m.video.clean_p > 0:
                    vd["copy"] = dict(x=V.mask_dims(b["actions"], b), tau=torch.zeros(B), blind=vd["blind"])

                def go(z, t):
                    x = V.mask_dims((t[..., None, None] * z + (1 - t[..., None, None]) * b["actions"][:, None]).flatten(1, 2), b)
                    v, ex = m.expert(ctx, x, t, b["state"], b["act_pos"], m.lm.rope, video=m.video_inputs(b, vd, t[:, 0], keep=(1, 2)), act_keys=b["action_valid"])
                    return v.unflatten(1, (t.shape[1], A)), [ex["video_h"], *ex["feats"].values()]
                v0, h0 = go(noise, tau)
                for j in range(K):
                    put = lambda x, y: torch.cat([x[:, :j], y[:, j:j + 1], x[:, j + 1:]], 1)
                    v, h = go(put(noise, noise2), put(tau, tau2))
                    others = [i for i in range(K) if i != j]
                    assert float((v[:, j] - v0[:, j]).abs().amax((1, 2)).min()) > 1e-4, (name, j)
                    read = j == 0 and "copy" not in vd                     # the video rows read this draw
                    leak = max([leak, float((v[:, others] - v0[:, others]).abs().max())] + [float((x - y).abs().max()) for x, y in zip(h, h0) if not read])
                    assert not read or not torch.equal(h[0], h0[0]), name
                    v1, h1 = go(noise[:, j:j + 1], tau[:, j:j + 1])
                    alone = max([alone, float((v1[:, 0] - v0[:, j]).abs().max())] + [float((x - y).abs().max()) for x, y in zip(h1, h0) if j == 0])
        assert leak == 0.0 and alone < 2e-6, (leak, alone)
    # 3.
    res, rest = {}, tuple(k for k in FLOW_TERMS if k != "flow_sum")
    mine = lambda k: k.startswith(("expert.", "video."))
    for uniform in (True, False):
        for bf16 in (False, True):
            (o1, g1, s1), (o4, g4, s4) = (_flow_step(b, k, uniform=uniform, bf16=bf16, terms=rest) for k in (1, K))
            assert o1.keys() == o4.keys() and all(o1[k] == o4[k] for k in o1 if not k.startswith(("flow", "video", "selfflow", "rows"))), (o1, o4)
            assert torch.equal(s1[1], s4[1]) and o1["flow_n"] == o4["flow_n"] and o1["flow_sum"] != o4["flow_sum"]
            assert g1.keys() == g4.keys() and all(torch.equal(g1[k], g4[k]) for k in g1 if not mine(k))
            assert sum(not mine(k) for k in g1) > 80 and sum(map(mine, g1)) > 40
            (_, a1, _), (_, a4, _) = (_flow_step(b, k, uniform=uniform, bf16=bf16) for k in (1, K))       # with the flow loss: it reaches no other part
            assert all(torch.equal(a1[k], a4[k]) and torch.equal(a1[k], g1[k]) for k in a1 if not mine(k)) and not same(a1, a4)
            res[f"{'bf16' if bf16 else 'fp32'}, {'all' if uniform else 'some'} with video"] = (
                max(float(np.max(np.abs(np.subtract(o1[k], o4[k])))) / abs(o1["video_sum"]) for k in ("video_sum", "selfflow_sum", "video_bin_sum")),
                _whole(*({k: x for k, x in g.items() if mine(k)} for g in (g1, g4))))
    assert all(x < (1e-6 if k.startswith("fp32") else 1e-2) for k, v in res.items() for x in v), res
    # 4.
    many = _flow_step(b, terms=("flow_sum",), fixed=(tau, noise))
    each = [_flow_step(b, terms=("flow_sum",), fixed=(tau[:, k], noise[:, k])) for k in range(K)]
    mean = {k: sum(e[1][k] for e in each) / K for k in many[1]}
    flow = abs(many[0]["flow_sum"] / (sum(e[0]["flow_sum"] for e in each) / K) - 1), _whole(mean, many[1])
    assert max(flow) < 1e-6 and all(e[0]["flow_n"] == many[0]["flow_n"] for e in each) and {k.split(".")[0] for k in many[1]} <= {"expert", "video"}, flow
    # 5.
    real, seen, fast = FL.unmask, set(), {}

    def checked(mask, groups):
        q, k = real(mask, groups)
        assert torch.equal(torch.einsum("tc,bsc->bts", q.float(), k.float()) > 0, ~mask[:, 0]), groups
        seen.add(tuple(groups))
        return q, k
    FL.unmask = checked
    try:
        for bf16 in (False, True):
            for how, uniform in (("plain", True), ("plain", False), ("recomputed", True), ("compiled", True)):
                (o0, g0, _), (o1, g1, _) = [(_flow_step(b, K, f, how, uniform, bf16, strata=True), FL.COMPILED.clear())[0] for f in (False, True)]
                assert g0.keys() == g1.keys()
                fast[f"{'bf16' if bf16 else 'fp32'}, {how}, {'all' if uniform else 'some'} with video"] = (
                    max(abs(o1[k] / o0[k] - 1) for k in FLOW_TERMS), max(float((g1[k] - g0[k]).abs().max() / g0[k].abs().max().clamp(min=1e-12)) for k in g0))
    finally:
        FL.unmask = real
        FL.COMPILED.clear()
    assert (8,) * K + (8, 64, 128) in seen and (8,) * K + (64,) in seen and (8, 8, 64, 128) in seen, seen        # training, a sample without video, the teacher
    assert all(max(v) < (1e-5 if k.startswith("fp32") else 2e-2) for k, v in fast.items()), fast
    # 6.
    m, val = clean_model(0.5, 0.5), []
    ctx, _ = _ctx(m, b)
    for m.flow_draws, m.tau_strata in ((1, False), (K, True)):
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            val.append((float(m.flow_terms(ctx, b, g)["flow_sum"]), g.get_state()))
    assert val[0][0] == val[1][0] and torch.equal(val[0][1], val[1][1])
    import train as T
    v2 = ["--stage", "2b", "--init", "none", "--recipe", "v2"]
    x, y = T.parse_args(v2), T.parse_args(v2 + ["--flow-draws", "4", "--tau-strata", "1", "--fast-experts", "1"])
    v1 = T.parse_args(["--stage", "2b"])
    assert (x.flow_draws, x.tau_strata) == (y.flow_draws, y.tau_strata) == (4, 1) and (v1.flow_draws, v1.tau_strata) == (1, 0)       # the recipe's, and v1's
    x = T.parse_args(v2 + ["--flow-draws", "1", "--tau-strata", "0"])
    assert (x.flow_draws, x.tau_strata) == (1, 0)
    assert [(a.flow_draws, a.tau_strata) for a in (T.parse_args(["--stage", "2a", "--recipe", "v2"]), T.parse_args(v2 + ["--flow-draws", "1"]))] == [(1, 0), (1, 1)]
    T.check_resume_args(y, {k: v for k, v in vars(x).items() if k not in ("flow_draws", "tau_strata")})
    T.check_resume_args(x, vars(y))
    for bad in (["--flow-draws", "0"], ["--flow-draws", "6", "--fast-experts", "1"], ["--flow-draws", "2", "--action-adarms", "--action-latent", "0"],
                ["--action-adarms", "--action-latent", "0"]):
        _refused(lambda: T.parse_args(v2 + bad), "--flow-draws")
    _refused(lambda: T.parse_args(["--stage", "2a", "--tau-strata", "1"]), "--tau-strata")
    r2 = lambda d: {k: [float(f"{x:.2g}") for x in v] for k, v in d.items()}
    return dict(leak=leak, alone=alone, video_loss_and_gradient=r2(res), mean_of_draws=[float(f"{x:.2g}") for x in flow], fast=r2(fast))


def test_flow_draws_variance():
    """On one fixed micro-batch, over many seeds, with a new action expert and with one trained on it for 1,000 steps: the mean of
    the flow loss's gradient is the same with 1 and 4 draws and with spread times (the means are as far apart as sampling error
    puts them), and its variance falls by 4 with 4 independent draws. Spread times take away the part of the variance that comes from
    tau: little in a new expert, whose error hardly depends on tau, and much in a trained one."""
    b, m = expert_batch(), clean_model(0.5, 0.5)
    ctx, _ = _ctx(m, b)
    ps, n, out, count = list(m.expert.parameters()), 400, {}, 0

    def loss(seed):
        o = m.flow_terms(ctx, b, torch.Generator().manual_seed(seed))
        return o["flow_sum"] / o["flow_n"]
    for state in ("new", "trained"):
        if state == "trained":
            m.flow_draws, m.tau_strata, opt = 1, False, torch.optim.AdamW(ps, lr=1e-3, betas=(0.9, 0.95))
            for step in range(1000):
                opt.zero_grad()
                loss(step).backward()
                opt.step()
        got = {}
        for name, m.flow_draws, m.tau_strata in (("1", 1, False), ("1, spread", 1, True), ("4", 4, False), ("4, spread", 4, True)):
            total, square, losses = torch.zeros(sum(q.numel() for q in ps), dtype=torch.float64), 0.0, []
            count += 1
            for seed in range(n):
                x = loss(100_000 * count + seed)
                g = torch.cat([y.flatten() for y in torch.autograd.grad(x, ps, allow_unused=True, materialize_grads=True)]).double()
                total, square = total + g, square + float(g @ g)
                losses.append(x.item())
            mean = total / n
            got[name] = mean, (square / n - float(mean @ mean)) * n / (n - 1), float(np.mean(losses)), float(np.var(losses, ddof=1))
        (g1, v1, _, l1) = got["1"]
        out[state] = {k: dict(gradient_variance_falls_by=round(v1 / v, 2), loss_variance_falls_by=round(l1 / lv, 2), loss=round(l, 4),
                              means_apart_in_standard_errors=round(float((g - g1).norm()) / ((v1 + v) / n) ** 0.5, 2)) for k, (g, v, l, lv) in got.items()}
        f = {k: x["gradient_variance_falls_by"] for k, x in out[state].items()}
        assert max(x["means_apart_in_standard_errors"] for x in out[state].values()) < 1.7, out       # 1 on average when the true means agree
        assert 3.2 < f["4"] < 5.2 and f["4, spread"] > 0.95 * f["4"] and f["1, spread"] > 0.9, out
    assert f["4, spread"] > 1.25 * f["4"] and out["trained"]["4, spread"]["loss_variance_falls_by"] > 8, out
    return out


def test_source_losses():
    """--source-losses: the per-sample sums add up to the terms, padded or packed, with every sample or only some running
    the video tokens; asking for them changes no loss, draw or gradient; the means by source over several GPUs."""
    import train as T
    g, modes, ex = np.random.default_rng(4), ("full", "none", "subtask", "none", "full", "subtask"), []
    for k, r in enumerate(latent_rows() * 2):
        ex.append(W.v2_example(prompter(), dict(r, text_emb=g.normal(0, 1, 768).astype(np.float32), has_text=True), S_LAT, None, mode=modes[k]))
    b = W.collate(ex)
    names, worst = ["x", "y", "x", "z", "y", "x"], 0.0
    for uniform in (True, False):
        for packed in (False, True):
            got = []
            for rows in (None, {}):
                m = clean_model(0.5, 0.5)
                m.uniform_video = uniform
                bb = dict(b, **(V.host_parts(b) if packed else {}), **({} if rows is None else dict(rows=rows)))
                o = W.Trainer(m, S_LAT, quality_start=0).robot_loss(bb, torch.Generator().manual_seed(1), 5, video_gen=torch.Generator().manual_seed(2),
                                                                    teacher=V.EmaTeacher(m), vit_text=True)
                sum(o[k] for k in ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")).backward()
                got.append((V.numbers(o), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}, rows))
            (o0, g0, _), (o1, g1, rows) = got
            assert {k: v for k, v in o0.items() if k != "h_state"} == {k: v for k, v in o1.items() if k != "h_state"}
            assert g0.keys() == g1.keys() and all(torch.equal(g0[k], g1[k]) for k in g0)
            assert set(rows) == {"flow", "fast", "vit", "value", "video"}
            for k, r in rows.items():
                want = (o1[f"{k}_sum"], o1["flow_n" if k == "vit" else f"{k}_n"])
                assert r.shape == (2, 6) and not r.requires_grad
                worst = max(worst, *(abs(float(x) - w) / max(abs(w), 1e-3) for x, w in zip(r.sum(1), want)))
            parts = []
            for at in ([0, 1, 2], [3, 4, 5]):             # two GPUs' halves
                parts.append({})
                part = {f"rows_{k}": r[:, at].double().flatten().tolist() for k, r in rows.items()}
                T.add_rows(parts[-1], [names[i] for i in at], part)
                assert not part
            means = T.source_means(parts)
            assert {k: d["n"] for k, d in means.items()} == {"x": 3, "y": 2, "z": 1}
            x = rows["flow"][:, [0, 2, 5]].sum(1)
            assert abs(means["x"]["flow"] - float(x[0] / x[1])) < 1e-4
            assert all((k in means["z"]) == (float(rows[k][1, 3]) > 0) for k in rows)
    assert worst < 1e-5, worst
    return dict(worst=worst)


def test_stage_reads_parts():
    """modal/v2_stage_reads.py: a list of reads split in parts, each packed on its own, then planted: every listed byte is in
    the local copies, which are of full size, and nothing else is; the store files stay as they were."""
    sys.path.append(str(HERE / "modal"))
    import v2_stage_reads as R
    g, tmp = np.random.default_rng(0), Path(tempfile.mkdtemp(prefix="opi-reads-")).resolve()
    try:
        store, root, reads = tmp / "store", tmp / "root", set()
        for d in range(3):
            (store / f"s{d}" / "frames").mkdir(parents=True)
            for k in range(4):
                data = g.integers(1, 256, int(g.integers(3000, 300_000)), np.uint8).tobytes()
                (store / f"s{d}" / "frames" / f"shard-{k}.tar").write_bytes(data)
                for _ in range(30 * (k + 1)):
                    at = int(g.integers(0, len(data) - 100))
                    reads.add((str(root / f"s{d}" / "frames" / f"shard-{k}.tar"), at, int(g.integers(1, 100))))
        root.mkdir()
        for d in range(3):
            (root / f"s{d}").symlink_to(store / f"s{d}")
        n = R.write_lists(tmp / "pack", reads, 5)
        lists = [R.read_list(tmp / "pack" / f"list-{k:03d}.npz") for k in range(n)]
        assert n == 5 and sum(map(len, lists)) == len(reads) and set().union(*lists) == reads
        assert sum(len({r[0] for r in x}) for x in lists) == 12          # no file in two parts
        for k in range(n):
            R.pack(tmp / "pack" / f"part-{k:03d}", lists[k], root, 4)
        R.plant(tmp / "pack", root, tmp / "disk", 2)
        for d in range(3):
            for k in range(4):
                rel = f"s{d}/frames/shard-{k}.tar"
                full, here = (store / rel).read_bytes(), (root / rel).read_bytes()
                on = np.zeros(len(full), bool)
                for f, at, size in reads:
                    if f == str(root / rel):
                        on[at:at + size] = True
                assert len(here) == len(full) and (root / rel).resolve().is_relative_to(tmp / "disk")
                assert np.array_equal(np.frombuffer(here, np.uint8), np.where(on, np.frombuffer(full, np.uint8), 0))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        Path("/tmp/data.bin").unlink(missing_ok=True)


# ---------- the three fixes after v1's diagnostic (25 Dec) ----------
def test_no_motion_past_end():
    """Past an episode's end a chunk of movement deltas holds still: raw arm deltas of 0 and the last gripper
    command, on Bridge (loader, precomputed FAST codes, the refit's chunks) and on a delta store (DROID); its FAST codes
    decode to the same. SO-100's absolute targets keep the last pose. Fractal's steps past its horizon but inside the
    episode stay the last valid action, those past the end hold still. Steps inside the episode do not change."""
    import contextlib
    import io
    import fast_codes as FC
    import fast_tokens as FT
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    import v2_frames as F
    src = source()
    f, fast = src.f, _CACHE["fast"]
    moving = np.flatnonzero((f.frame == f.row_len - 3) & (np.abs(f.action[np.minimum(np.arange(len(f)) + 2, len(f) - 1), :6]).max(1) > 1e-3))
    assert len(moving) >= 3, "no made-up episode ends in motion"
    worst = 0.0
    for i in moving[:20]:
        i = int(i)
        s = f[i]
        raw, last = f.norm.action_inverse(s["actions"]), f.action[i + 2]
        want = f.norm.action(np.r_[np.zeros(6, np.float32), last[6]])       # no motion, in the model's units
        assert s["action_mask"].tolist() == [True] * 3 + [False] * 5
        assert np.allclose(s["actions"][3:], want) and np.allclose(s["actions"][:3], f.norm.action(f.action[i:i + 3]))
        assert np.array_equal(FC.chunk_at(f, i), s["actions"]) and np.array_equal(FT.chunks_of(f, [i])[0], s["actions"])
        codes = src.get(i)["codes"]
        assert codes == fast.encode(s["actions"])
        worst = max(worst, float(np.abs(fast.decode([codes])[0][3:] - want).max()))
    assert worst < 0.15, worst                       # the tokenizer's own round-trip bound (fast_refit.MAX_ERROR)
    tmp = Path(tempfile.mkdtemp(prefix="opi-pad-"))
    try:
        n, up = 20, np.linspace(0, 1, 20)
        S = np.c_[0.01 * np.arange(n), 0.02 * up, 0.03 * up, 0.1 * up, 0.2 * up, 0.3 * up, np.where(np.arange(n) < 10, 1.0, 0.0)]
        A = np.c_[np.tile([0.01, -0.02, 0.005, 0.03, 0.02, -0.04], (n, 1)) * (1 + 0.5 * up[:, None]), S[:, 6]]
        eef = [TF.episode(n, S, A, robot="franka", fps=15.0, step=3) for _ in range(3)]
        with contextlib.redirect_stdout(io.StringIO()):
            for name, eps in (("droid", eef), ("fractal", [dict(e, robot="google_robot", fps=3.0, step=1) for e in eef]),
                              ("so100_v1", [TF.episode(n, set_name="a/x") for _ in range(3)])):
                TF.make_store(tmp, name, eps)
            fr = {k: F.V2Frames(k, "train", root=tmp, labels="off", options=TF.opts()) for k in ("droid", "fractal", "so100_v1")}
        nm = {k: x.norm_of[0] for k, x in fr.items()}
        still = lambda k: nm[k].action(np.r_[np.zeros(6), A[-1, 6]])
        a, m = fr["droid"].chunk(n - 3)
        assert m.tolist() == [True] * 3 + [False] * 5
        assert np.allclose(a[:3], nm["droid"].action(A[-3:])) and np.allclose(a[3:], still("droid"))
        a, m = fr["fractal"].chunk(n - 6)            # 6 rows left, horizon 5: step 5 repeats step 4, 6 and 7 are past the end
        assert m.tolist() == [True] * 5 + [False] * 3
        assert np.allclose(a[5], a[4]) and np.allclose(a[6:], still("fractal")) and not np.allclose(a[5], a[6])
        a, m = fr["so100_v1"].chunk(n - 3)
        assert m.sum() == 3 and np.allclose(a[3:], a[2]) and np.allclose(a[2], nm["so100_v1"].action(fr["so100_v1"].action[n - 1]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(bridge_rows=len(moving), decoded_error=round(worst, 4))


def test_state_clip():
    """A state beyond p01 ... p99 reaches the model unclipped up to +-5: Bridge, a v2 store, and the server on a
    v2 checkpoint; actions clip at 2 (test_action_clip). A checkpoint without the setting (v1) is served clipped at 1."""
    import contextlib
    import io
    import sim_server as SS
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    import v2_frames as F
    from loader import BridgeFrames, Normaliser, load_stats, Paths
    want = np.array([3.0, -4.5, 9.0, -9.0, 0.5, 1.7], np.float32)
    v2, v1 = np.clip(want, -5, 5), np.clip(want, -1, 1)
    raw_of = lambda n: np.r_[(want + 1) / 2 * (n.s_hi[:6] - n.s_lo[:6]) + n.s_lo[:6], 1.0].astype(np.float32)
    f = source().f                                       # as --recipe v2
    raw = raw_of(f.norm)
    big = np.full((1, 7), 1e3, np.float32)
    assert np.allclose(f.norm.state7(raw)[:6], v2, atol=1e-3) and np.abs(f.norm.action(big)[:, :6]).max() == 2
    old = Normaliser(load_stats(Paths(DATA)))
    assert old.state_clip == 1 and np.allclose(old.state7(raw)[:6], v1, atol=1e-3)
    assert BridgeFrames("train", root=DATA).norm.state_clip == 1
    # the loader's own samples: a stored state far outside gets through
    fs = BridgeFrames("train", root=DATA, state_clip=5.0)
    fs.state = np.array(fs.state)
    fs.state[0, :6] = raw[:6]
    assert np.allclose(fs[0]["state"][:6], v2, atol=1e-3)
    tmp = Path(tempfile.mkdtemp(prefix="opi-clip-"))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            TF.make_store(tmp, "so100_v1", [TF.episode(20, set_name="a/x") for _ in range(3)])
            fr = F.V2Frames("so100_v1", "train", root=tmp, labels="off", options=TF.opts())
            f1 = F.V2Frames("so100_v1", "train", root=tmp, labels="off", options=TF.opts(), state_clip=1.0)
            n = fr.norm_of[0]
            r = raw_of(n)
            for x in (fr, f1):
                x.state = np.array(x.state)
                x.state[0] = r
            rn = [SS.RobotNorm(tmp / "so100_v1", "so100_v1/a/x", calib="off", state_clip=c) for c in (5.0, 1.0)]
        # SO-100's sixth slot is padding
        assert np.allclose(n.state(r)[:5], v2[:5], atol=1e-3) and np.abs(n.action(big)[:, :6]).max() <= 2
        assert np.allclose(fr[0]["state"][:5], v2[:5], atol=1e-3) and np.allclose(f1[0]["state"][:5], v1[:5], atol=1e-3)
        assert np.allclose(rn[0].state7(r)[:5], v2[:5], atol=1e-3) and np.allclose(rn[1].state7(r)[:5], v1[:5], atol=1e-3)
        # the policy server reads the checkpoint's own setting
        m = V.build(LM, "2b", weights="random", tiny=True, seed=0)
        for args, clip, out in ((dict(state_clip=5.0), 5.0, v2), ({}, 1.0, v1)):
            torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **args), step=1), tmp / "final.pt")
            pol = _policy(tmp / "final.pt")
            assert pol.info["state_clip"] == clip and np.allclose(pol.norm.state7(raw)[:6], out, atol=1e-3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_action_clip():
    """Actions keep the p01 ... p99 scaling and clip at +-2 in a v2 run: a target twice as far as p99 trains and comes back
    from the policy whole, on Bridge, on a delta store and on two arms with relative targets; FAST codes it within its
    bound. The value is the checkpoint's (none, or v1: 1), part of the mix cache's key, and a tokenizer or codes made at
    another clip are not used."""
    import contextlib
    import io
    import types
    import fast_codes as FC
    import fast_refit as R
    import fast_tokens as FT
    import sim_server as SS
    import train as T
    from common import Paths
    from loader import BridgeFrames, Normaliser, load_stats
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import mix_cache as MC
    import test_v2_fixes as TF
    import v2_frames as F
    want = np.array([1.5, -1.9, 3.0, -9.0, 0.5, 1.7], np.float32)
    clip = lambda c: np.clip(want, -c, c)
    raw_of = lambda n: np.r_[(want + 1) / 2 * (n.a_hi[:6] - n.a_lo[:6]) + n.a_lo[:6], 1.0].astype(np.float32)
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())
    a2, a1 = T.parse_args(["--stage", "2b", "--recipe", "v2"]), T.parse_args(["--stage", "2b"])
    assert (a2.action_clip, a1.action_clip, F.ACTION_CLIP, SS.RANDOM_V2["action_clip"]) == (2.0, 1.0, 2.0, 2.0)
    f = source().f
    raw = raw_of(f.norm)
    assert np.allclose(f.norm.action(raw)[:6], clip(2), atol=1e-4)
    assert np.allclose(f.norm.action_inverse(np.r_[clip(2), 1.0])[:6], f.norm.action_inverse(np.r_[want, 1.0])[:6], atol=1e-6)
    v1 = Normaliser(load_stats(Paths(DATA)))
    assert v1.action_clip == 1 and np.allclose(v1.action(raw_of(v1))[:6], clip(1), atol=1e-4)
    tmp = Path(tempfile.mkdtemp(prefix="opi-aclip-"))
    try:
        with quiet():
            g = np.random.default_rng(0)
            TF.make_store(tmp, "droid", [TF.episode(20, np.c_[np.cumsum(x := g.normal(0, 0.02, (20, 6)), 0), np.arange(20) % 2],
                                                    np.c_[x, np.arange(20) % 2], robot="franka", fps=15.0, step=3) for _ in range(3)])
            fr = {c: F.V2Frames("droid", "train", root=tmp, options=TF.opts(), action_clip=c) for c in (2.0, 1.0)}
            rn = {c: SS.RobotNorm(tmp / "droid", action_clip=c) for c in (2.0, 1.0, None)}
        n = fr[2.0].norm_of[0]
        r = raw_of(n)
        for c, x in fr.items():
            x.action = np.array(x.action)
            x.action[0] = r
            assert np.allclose(x.chunk(0)[0][0, :6], clip(c), atol=1e-3) and np.allclose(x.norm_action(0, r)[:6], clip(c), atol=1e-3)
            assert np.allclose(rn[c].action_inverse(np.r_[want, 1.0])[:6], n.action_inverse(np.r_[clip(c), 1.0])[:6], atol=1e-6)
        assert rn[None].n.action_clip == 2
        # relative targets (two arms): a wrist turned 1.8 times as far as p99 is served whole, and comes back whole
        e = dict(p01=[-1.0] * 14, p99=[1.0] * 14)
        st = dict(source="yam_abc", keys=dict(yam_abc=dict(state=e, action=e, state_center=[0.0] * 14)), state_angles=[],
                  gripper_action="minmax", gripper_state="minmax",
                  relative=dict(slots=[k for k in range(14) if k % 7 != 6], keys=dict(yam_abc=dict(p01=[-45.0] * 12, p99=[45.0] * 12))))
        two = {c: F.Normaliser(st, "yam_abc", action_clip=c) for c in (2.0, 1.0)}
        s14, a14 = np.full(14, 10.0, np.float32), np.full(14, 10.0, np.float32)
        a14[5] += 81.0
        got = {c: x.action_inverse(x.action(a14, s14), s14)[5] - 10 for c, x in two.items()}
        assert abs(got[2.0] - 81) < 1e-3 and abs(got[1.0] - 45) < 1e-3, got
        # the policy server reads the checkpoint's own setting
        m = V.build(LM, "2b", weights="random", tiny=True, seed=0)
        for args, c in ((dict(state_clip=5.0, action_clip=2.0), 2.0), (dict(state_clip=5.0), 1.0), ({}, 1.0)):
            torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **args), step=1), tmp / "final.pt")
            pol = _policy(tmp / "final.pt")
            assert pol.info["action_clip"] == c == pol.norm.action_clip
        # the mix cache: another clip, another file
        key = lambda c: MC.fingerprint("train", types.SimpleNamespace(action_clip=c, data_root=None), tmp)
        assert key(2.0) == key(2.0) != key(1.0)
        # FAST on made-up chunks that reach +-2: within its bound, and every number of the alphabet one byte
        big = {k: {n_: 2 * x for n_, x in R.synthetic_chunks(k, 4_000, 0, dict(arm7=7, bimanual14=14)).items()} for k in ("train", "val")}
        with quiet():
            man = R.refit(big["train"], big["val"], tmp / "fast", n_fit=4_000, log=lambda *_: None)
        errs = {k: v["check_shared"]["max_error"] for k, v in man["robots"].items()}
        assert max(errs.values()) < R.MAX_ERROR and all(v["check_shared"]["decode_failures"] == 0 for v in man["robots"].values()), man
        # Bridge's own tokenizer and its precomputed codes
        tok = FT.ensure(Paths(DATA), action_clip=2.0)
        assert FT.fitted_clip(tok) == 2 and tok != FT.ensure(Paths(DATA)) and FT.fitted_clip(FT.ensure(Paths(DATA))) == 1
        try:
            FT.ensure(Paths(DATA), folder=tok)
            raise AssertionError("a tokenizer fitted at another clip was taken")
        except SystemExit as e_:
            assert "--action-clip" in str(e_)
        FC.build(Paths(DATA), tok, "val", out=tmp / "codes")
        val = {c: BridgeFrames("val", root=DATA, action_clip=c) for c in (2.0, 1.0)}
        assert FC.load_checked(tmp / "codes", val[2.0], FT.Fast(tok), "val", quiet=True) is not None
        assert FC.load(tmp / "codes", val[1.0], FT.Fast(tok), "val", quiet=True) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(fast_max_error={k: round(v, 3) for k, v in errs.items()})


def test_action_scale():
    """OPI_V2_ACTION_SCALE from the run to the robot, on Bridge: a v2 run is symmetric unless told otherwise, and no movement is 0; a
    v1 run never reads it. The checkpoint keeps it, a resume and a FAST folder or codes under the other one are refused, and the
    policy server takes the checkpoint's: one from before the setting is served by p01 ... p99."""
    import contextlib
    import io
    import types
    import fast_codes as FC
    import fast_record as FR
    import fast_tokens as FT
    import sim_server as SS
    import train as T
    from common import Paths
    from loader import BridgeFrames, Normaliser, load_stats
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())
    v2_args = ["--stage", "2b", "--recipe", "v2"]
    with TF.clean_env():
        assert T.parse_args(v2_args).action_scale == "symmetric"
        assert T.parse_args(["--stage", "2b"]).action_scale == T.parse_args(["--stage", "2a", "--recipe", "v2"]).action_scale == "range"
    with TF.clean_env(OPI_V2_ACTION_SCALE="range"):
        was_range = T.parse_args(v2_args)
        assert was_range.action_scale == "range"
    with TF.clean_env(OPI_V2_ACTION_SCALE="nonsense"):          # v1 does not even look
        assert T.parse_args(["--stage", "2b"]).action_scale == "range"
    # Bridge: 0 for no movement, there and back, the gripper and the state as before
    st = load_stats(Paths(DATA))
    old, new = Normaliser(st, 5.0, 2.0), Normaliser(st, 5.0, 2.0, "symmetric")
    f = source().f
    a, s = f.action[:200], f.state[:200, :7]
    still = np.r_[np.zeros(6), 1.0]
    assert np.array_equal(new.action(still), np.r_[np.zeros(6), 1.0]) and np.abs(old.action(still)[:6]).max() > 0
    assert np.array_equal(new.action(a)[:, 6], old.action(a)[:, 6]) and np.array_equal(new.state7(s), old.state7(s))
    lo, hi = (np.array(st["action"][q][:6], np.float32) for q in ("p01", "p99"))
    assert np.array_equal(Normaliser(st).action(a)[:, :6], np.clip(2 * (a[:, :6] - lo) / (hi - lo) - 1, -1, 1))              # v1, bit for bit
    x = new.action(a)
    ok = (np.abs(x[:, :6]) < 1.999).all(1)
    assert ok.any() and np.allclose(new.action_inverse(x)[ok], a[ok], atol=1e-5) and f.norm.action_scale == "symmetric"
    with quiet():
        assert not np.any(source().get(9)["actions"][source().get(9)["action_mask"] == False][:, :6])                        # past the end
    # the made-up source's folders: another scale, another folder and other codes
    tok = FT.ensure(Paths(DATA), action_clip=2.0, action_scale="symmetric")
    assert tok.name.endswith("-clip2-sym") and FT.fitted_scale(tok) == "symmetric"
    plain = FT.ensure(Paths(DATA), action_clip=2.0)
    assert "action_scale" not in json.loads((plain / "fit.json").read_text()) and FT.fitted_scale(plain) == "range"
    for folder, how in ((tok, "range"), (plain, "symmetric")):
        try:
            FT.ensure(Paths(DATA), folder=folder, action_clip=2.0, action_scale=how)
            raise AssertionError("a tokenizer fitted on another scale was taken")
        except SystemExit as e:
            assert "OPI_V2_ACTION_SCALE" in str(e)
    tmp = Path(tempfile.mkdtemp(prefix="opi-ascale-"))
    try:
        FC.build(Paths(DATA), tok, "val", out=tmp / "codes")
        val = {how: BridgeFrames("val", root=DATA, action_clip=2.0, action_scale=how) for how in ("symmetric", "range")}
        assert FC.load_checked(tmp / "codes", val["symmetric"], FT.Fast(tok), "val", quiet=True) is not None
        assert FC.load(tmp / "codes", val["range"], FT.Fast(tok), "val", quiet=True) is None
        # train.py: a FAST folder of the other scale (or with no word on it) is refused, and so is a resume
        src = W.make_source(types.SimpleNamespace(v2_data="bridge", data_root=DATA, action_clip=2.0, action_scale="symmetric", state_clip=5.0, reasoning=0,
                                                  reasoning_parquet=None, smoke=False, seed=0), "train", BridgeFrames, None, None, None, None)
        assert src.f.norm.action_scale == "symmetric"
        b = types.SimpleNamespace(action_clip=2.0, action_scale="symmetric", fast_dir="x", allow_resume_changes=False)
        rec = lambda n, **kw: dict(action_clip=2.0, **kw, stats=dict(bridge=FR.bridge_hash(n)))
        took = types.SimpleNamespace(manifest=dict(fitted_on=rec(new, action_scale="symmetric")))
        with quiet():
            T.check_fast_record(b, src, took)
        assert b.fast_settings["action_scale"] == "symmetric"
        for r in (rec(old, action_scale="range"), rec(old)):
            try:
                T.check_fast_record(b, src, types.SimpleNamespace(manifest=dict(fitted_on=r)))
                raise AssertionError("a FAST fit of the other scale was taken")
            except SystemExit as e:
                assert "OPI_V2_ACTION_SCALE: fitted with range, the run has symmetric" in str(e) and "bridge" in str(e)
        # the server: the checkpoint's scale, both ways; a contradiction stops it
        m = wake(build())
        plain_v2 = {k: v for k, v in SS.RANDOM_V2.items() if k != "action_scale"}
        z = source().get(40)
        nz = np.random.default_rng(0).standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32)
        raw_state = f.state[40, [0, 1, 2, 3, 4, 5, 7]]
        for args, how in ((dict(action_scale="symmetric"), "symmetric"), (dict(action_scale="range"), "range"), ({}, "range")):
            torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **plain_v2, **args), step=0), tmp / "final.pt")
            said = io.StringIO()
            with TF.clean_env(), contextlib.redirect_stdout(said):
                pol = _policy(tmp / "final.pt")
                o = pol.act_v2(z["image"], raw_state, "pick up the red block", nz, z["past_images"], z["past_valid"], "s", 0)
            assert pol.info["action_scale"] == pol.norm.action_scale == how and ("does not say how its actions are scaled" in said.getvalue()) == (not args)
            assert np.allclose(o["chunk_raw"], (new if how == "symmetric" else old).action_inverse(o["chunk_norm"]), atol=1e-6)
            for env in ("range", "symmetric"):
                with TF.clean_env(OPI_V2_ACTION_SCALE=env), quiet():
                    try:
                        _policy(tmp / "final.pt")
                        assert env == how, (env, how)
                    except SystemExit as e:
                        assert env != how and "OPI_V2_ACTION_SCALE" in str(e)
        m = V.build(LM, "2b", weights="random", tiny=True, seed=0)                    # a v1 checkpoint, whatever the variable says
        torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True), step=0), tmp / "final.pt")
        with TF.clean_env(OPI_V2_ACTION_SCALE="symmetric"), quiet():
            assert _policy(tmp / "final.pt").norm.action_scale == "range"
        # a v2 store of another robot: the loader's numbers back
        import v2_frames as F
        with quiet():
            TF.make_store(tmp, "droid", [TF.eef_episode(30) for _ in range(3)])
            for how in ("symmetric", "range"):
                fr = F.V2Frames("droid", "train", root=tmp, options=TF.opts(action_scale=how))
                rn = SS.RobotNorm(tmp / "droid", action_scale=how)
                assert np.allclose(rn.action_inverse(fr.chunk(4)[0]), fr.action[4:12], atol=1e-5)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(still_before=[round(float(v), 3) for v in old.action(still)[:6]])


def test_fast_record():
    """fast_refit.py writes what it was fitted on; train.py takes that tokenizer and refuses one fitted at another clip,
    on other Bridge statistics or without a record, also with OPI_V2_ALLOW_NO_FAST=1; a resume keeps the settings; the
    policy server reads the tags from the checkpoint."""
    import contextlib
    import io
    import types
    import fast_record as FR
    import fast_refit as R
    import train as T
    import v2 as W
    from loader import BridgeFrames
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())
    tmp = Path(tempfile.mkdtemp(prefix="opi-record-"))
    argv, old = sys.argv, os.environ.get("OPI_V2_ALLOW_NO_FAST")
    try:
        sys.argv = ["fast_refit.py", "--chunks", "bridge", "--data-root", str(DATA), "--out", str(tmp / "fast"),
                    "--fit-chunks", "20000", "--check-chunks", "50", "--max-long", "1.1", "--max-error", "9"]
        with quiet():
            try:
                R.main()
            except SystemExit as e:
                assert not e.code, e.code
        rec = json.loads((tmp / "fast" / "tokenizers.json").read_text())["fitted_on"]
        assert rec["action_clip"] == 2 and rec["action_scale"] == "symmetric" and list(rec["stats"]) == ["bridge"], rec
        a = types.SimpleNamespace(v2_data="bridge", data_root=DATA, action_clip=2.0, action_scale="symmetric", state_clip=5.0, reasoning=0, reasoning_parquet=None,
                                  smoke=False, seed=0, fast_dir=str(tmp / "fast"), allow_resume_changes=False)
        fast = R.MultiFast(tmp / "fast")
        src = W.make_source(a, "train", BridgeFrames, fast, None, None, None)

        def refused(f, was=None, **kw):
            b = types.SimpleNamespace(**{**vars(a), **kw})
            try:
                with quiet():
                    T.check_fast_record(b, src, f, was)
            except SystemExit as e:
                return str(e)
            return None
        os.environ["OPI_V2_ALLOW_NO_FAST"] = "1"
        assert refused(fast) is None
        assert "--action-clip: fitted with 2.0, the run has 1.0" in refused(fast, action_clip=1.0)

        def other(**kw):
            f = R.MultiFast(tmp / "fast")
            f.manifest = dict(f.manifest, fitted_on={**rec, **kw} if kw else None)
            return f
        assert "does not say" in refused(other())
        assert "other action statistics now than in the fit: bridge" in refused(other(stats=dict(bridge="0")))
        assert "not in the fit: bridge" in refused(other(stats={}))
        with quiet():
            T.check_fast_record(a, src, fast)
        assert a.fast_settings == rec
        assert refused(fast, dict(fast_settings=rec)) is None and refused(fast, {}) is None
        assert "other FAST settings" in refused(fast, dict(fast_settings=dict(rec, tags="split")))
        # a v2 mix: the settings that need the loader
        run = dict(tags="split", fast_steps="valid", action_clip=2.0, so100_relative=False, stats=dict(fractal="x"))
        assert FR.problems(run, run) == [] and len(FR.problems(dict(run, tags="plain", fast_steps="all"), run)) == 2
        m = V.build(LM, "2b", weights="random", tiny=True, seed=0)
        for extra, want in ((dict(fast_settings=run), "split"), ({}, None)):
            torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **extra), step=1), tmp / "final.pt")
            assert _policy(tmp / "final.pt").info["tags"] == want
        assert FR.problems({k: v for k, v in run.items()}, dict(run, action_scale="symmetric")) == ["OPI_V2_ACTION_SCALE: fitted with range, the run has symmetric"]
    finally:
        sys.argv = argv
        os.environ.pop("OPI_V2_ALLOW_NO_FAST", None) if old is None else os.environ.__setitem__("OPI_V2_ALLOW_NO_FAST", old)
        shutil.rmtree(tmp, ignore_errors=True)


def test_weight_decay():
    """--weight-decay reaches the weight matrices of the linear layers and the attention only: no norm, bias,
    embedding or learned token, and the word table is in no group. Without it the groups are as before. A resume keeps
    the run's value, a frozen group does not shrink, and the defaults are 0.01 for v2's 2b and 0 elsewhere."""
    import multigpu as MG
    import train as T
    m = build(S_ALL)
    name = {id(p): n for n, p in m.named_parameters()}
    groups, table = T.groups_of(m)
    decay = T.decay_ids(m)
    pg = MG.optimizer_groups(groups, decay, 0.01)
    assert [(g["name"], g["weight_decay"]) for g in pg] == [(n, w) for n in ("new", "lm", "vision") for w in (0.01, 0.0)]
    on = {name[id(p)] for g in pg if g["weight_decay"] for p in g["params"]}
    off = {name[id(p)] for g in pg if not g["weight_decay"] for p in g["params"]}
    assert not on & off and len(on) + len(off) == len(name) - 1 and name[id(table[0])] not in on | off
    P = dict(m.named_parameters())
    assert all(P[n].dim() == 2 and n.endswith("weight") for n in on), [n for n in on if P[n].dim() != 2]
    bad = [n for n in on if any(x in n.lower() for x in ("norm", "bias", "embed_tokens", "fast_embed", "position_embedding", "patch_embed"))]
    assert not bad, bad
    for n in off:                                    # what is left out: vectors, embeddings, the patch convolution, raw tokens
        assert P[n].dim() != 2 or any(x in n for x in ("embed", "query", "null_text", "spatial", "offset", "tok", "probe", "norm")), n
    must = ("self_attn.q_proj.weight", "mlp.up_proj.weight", "projector.fc1.weight", "state_lm.weight", "fast_head.weight")
    assert all(any(x in n for n in on) for x in must), must
    assert any(n.startswith("expert.") for n in on) and any("value" in n for n in on) and any(n.startswith("vision.") for n in on)
    plain = MG.optimizer_groups(groups, decay, 0.0)
    assert [(g["name"], len(g["params"])) for g in plain] == [(n, len(ps)) for n, ps in groups.items()]
    # a step with zero gradients shrinks exactly the decayed weights of the groups that train
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.95))
    before = {n: p.detach().clone() for n, p in P.items()}
    vis = {name[id(p)] for p in groups["vision"]}
    for g in opt.param_groups:
        g["lr"] = 0.0 if g["name"] == "vision" else 0.1
        for p in g["params"]:
            p.grad = torch.zeros_like(p)
    opt.step()
    for n, p in P.items():
        want = before[n] * (1 - 0.1 * 0.01) if n in on - vis else before[n]
        assert torch.allclose(p, want, rtol=1e-6, atol=0), n
    again = torch.optim.AdamW(MG.optimizer_groups(groups, decay, 0.02), betas=(0.9, 0.95))
    MG.load_opt(again, opt.state_dict())
    assert {g["weight_decay"] for g in again.param_groups} == {0.02, 0.0}
    assert T.DEFAULTS["v2"]["2b"]["weight_decay"] == 0.01
    assert not any(T.DEFAULTS[r][s].get("weight_decay") for r, s in (("v2", "2a"), ("pi1", "2a"), ("pi1", "2b"), ("old", "2b")))
    return dict(decayed=len(on), not_decayed=len(off))


class _Numbers(torch.utils.data.Dataset):
    def __len__(self):
        return 1000

    def __getitem__(self, i):
        return i


def test_end_workers():
    """At the cool-down switch the old mix's data workers are gone before the new ones start, though something still
    holds the old iterator; an iterator without workers, or None, is left alone."""
    import train as T
    from torch.utils.data import DataLoader
    it = iter(DataLoader(_Numbers(), batch_size=2, num_workers=2, persistent_workers=True, prefetch_factor=2))
    next(it)
    held, procs = it, list(it._workers)
    assert all(p.is_alive() for p in procs)
    T.end_workers(it)
    assert not any(p.is_alive() for p in procs) and held is it
    T.end_workers(iter(DataLoader(_Numbers(), batch_size=2)))
    T.end_workers(None)
    return dict(workers=len(procs))


def test_device_feed():
    """--device-prefetch (batches.DeviceFeed). The feed: a plain next()'s batches in their order; the next fetch runs while the
    caller works; one fetch at a time over all lines; idle() leaves nothing running; an error, or the end of the data, comes out
    of the next next(); a new source drops what the old one had ahead; close() in the middle of a fetch waits for it, so the
    loader's workers can end, and leaves no thread. train.py: with 0 and with 2 workers the losses, validation numbers and
    weights of the run without it, bit for bit, over a stop and a resume; an error in the loop ends the run at once, without a hang."""
    import threading
    import time as clock
    import train as T
    from batches import DeviceFeed
    from torch.utils.data import DataLoader
    mine = lambda: [t for t in threading.enumerate() if t.name.startswith("device-feed")]
    running, most, begun = [0], [0], []

    def source(name, n=10 ** 6, wait=0.0):
        k = iter(range(n))

        def fetch():
            running[0] += 1
            most[0] = max(most[0], running[0])
            begun.append(name)
            clock.sleep(wait)
            try:
                return [dict(x=torch.full((2,), next(k)), name=name)]
            finally:
                running[0] -= 1
        return fetch
    f = DeviceFeed("cpu")
    f.line("a", source("a", wait=0.01), lambda bs: (bs, [dict(b, more=b["x"] + 0.5) for b in bs]))
    f.line("b", source("b", n=2, wait=0.01))
    for s in range(6):
        cpu, gpu = f.next("a")
        assert cpu[0]["x"].tolist() == [s, s] and gpu[0]["more"].tolist() == [s + 0.5] * 2 and "more" not in cpu[0]
        if s in (1, 3):
            assert f.next("b")[0][0]["x"].tolist() == [s // 2] * 2
    f.idle()
    assert running[0] == 0 and most[0] == 1 and begun.count("a") == 7 and begun.count("b") == 3 and len(mine()) == 1, begun
    try:
        f.next("b")
        raise AssertionError("the end of the data was swallowed")
    except StopIteration:
        pass
    f.line("a", source("a2"))
    assert f.next("a")[0][0]["name"] == "a2"
    def bad():
        raise OSError("a store is gone")
    f.line("c", bad)
    for _ in range(2):
        try:
            f.next("c")
            raise AssertionError("the error was swallowed")
        except OSError:
            pass
    it = iter(DataLoader(_Numbers(), batch_size=2, num_workers=2, persistent_workers=True, prefetch_factor=2))
    def slow():
        clock.sleep(0.3)
        return [dict(x=next(it))]
    f.line("d", slow)
    f.next("d")
    t0, procs = clock.time(), list(it._workers)
    f.close()
    f.close()
    closed = clock.time() - t0
    assert closed < 5 and not mine(), closed                 # the fetch that ran (0.3 s), and the thread is gone
    T.end_workers(it)                                       # torch waits up to 5 s for each worker, with or without a feed
    assert not any(p.is_alive() for p in procs)
    try:
        f.next("a")
        raise AssertionError("a closed feed gave a batch")
    except RuntimeError:
        pass
    # train.py
    smoke_data.make_v2_root(DATA)
    base, runs = ["--steps", "6", "--val-every", "3", "--text-ratio", "0.5", "--cooldown-frac", "0.34"], {}
    for workers in (0, 2):
        for on in (0, 1):
            rid = f"feed-{workers}-{on}"
            shutil.rmtree(OUT / rid, ignore_errors=True)
            more = base + ["--workers", str(workers), "--device-prefetch", str(on)]
            if on and not workers:
                _v2_loader_run(more + ["--stop-at", "3"], rid)
            _v2_loader_run(more, rid)
            runs[workers, on] = metrics(OUT / "run-page", rid), torch.load(OUT / rid / "final.pt", weights_only=False)["model"]
        (m0, w0), (m1, w1) = runs[workers, 0], runs[workers, 1]
        assert m0 == m1 and w0.keys() == w1.keys() and all(torch.equal(w0[k], w1[k]) for k in w0), workers
    env = {**ENV, "OPI_TEST_BAD_STEPS": "2,3"}
    t0 = clock.time()
    p = subprocess.run([sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "40", "--val-every", "0",
                        "--workers", "2", "--device-prefetch", "1", "--max-bad-steps", "2", "--run-id", "feed-bad"], cwd=V.REPO, env=env, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode != 0 and "2 steps in a row without a finite gradient" in p.stderr + p.stdout, p.stderr[-2000:]
    off = T.parse_args(["--stage", "2b", "--init", "none", "--recipe", "v2"])
    names = ("device_prefetch", "prefetch_fsdp", "fused_adamw", "sort_buckets", "fast_experts")
    assert not any(getattr(off, n) for n in names)
    T.check_resume_args(off, {k: v for k, v in vars(off).items() if k not in names})          # a checkpoint from before the flags
    return dict(weights=len(runs[0, 1][1]), last=runs[2, 1][0][max(runs[2, 1][0])], stopped_after_error_s=round(clock.time() - t0, 1))


def test_new_warmup():
    """Run v2's 2b warms its new parts up over 300 steps, linearly to their full rate; v1's 2b does not, 2a keeps its 50."""
    import train as T
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--steps", "750000"])
    s = T.Schedule(a)
    assert a.new_warmup == 300 and abs(s.lr("new", 0) - a.lr_new / 300) < 1e-12 and abs(s.lr("new", 149) - a.lr_new / 2) < 1e-12
    assert s.lr("new", 298) < s.lr("new", 299) == s.lr("new", 5000) == a.lr_new
    assert s.lr("lm", 199) == 0 and s.lr("lm", 499) == a.lr_lm                 # the LM's own schedule is as before
    assert T.parse_args(["--stage", "2b"]).new_warmup == 0 and T.parse_args(["--stage", "2a", "--recipe", "v2"]).new_warmup == 50
    assert T.parse_args(["--stage", "2b", "--recipe", "v2", "--new-warmup", "0"]).new_warmup == 0


def test_turn_boost():
    """--turn-boost: the chunks with a large wrist turn are found (a hand's orientation, also across +-180 degrees; an SO-100's
    wrist-roll joint), are drawn N times as often as the others of their source, and every source keeps its share; TD
    partners stay true ones and a resumed sampler draws the same. Off, the draws are as before."""
    import contextlib
    import io
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    import v2_frames as F
    from sources import SOURCES
    joint = {s.embodiment for s in SOURCES.values() if s.action == "joint_abs"}
    assert joint <= set(F.WRIST_ROLL) | set(F.ROTATIONS), joint
    tmp = Path(tempfile.mkdtemp(prefix="opi-turn-"))
    try:
        n = 40
        def eef(yaw):
            S = np.c_[0.01 * np.arange(n), np.zeros((n, 4)), yaw, np.ones(n)]
            return TF.episode(n, S, np.c_[np.full((n, 6), 0.01), np.ones(n)], robot="franka", fps=15.0, step=3)
        # a turn of 100 degrees over rows 20 to 24, through +-180 degrees; and a hand that only passes +-180 by a little
        yaw = np.radians(np.interp(np.arange(n), [0, 20, 24, n], [150, 150, 250, 250]))
        slow = np.radians(np.interp(np.arange(n), [0, n], [170, 190]))
        wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
        t = np.linspace(0, 1, n)
        so = np.c_[np.outer(t, [30, 40, 50, 20]), np.interp(np.arange(n), [0, 10, 14, n], [0, 0, 80, 80]), np.zeros(n), np.full(n, 40.0)]
        with contextlib.redirect_stdout(io.StringIO()):
            TF.make_store(tmp, "droid", [eef(wrap(yaw)), eef(wrap(slow)), eef(wrap(slow))])
            TF.make_store(tmp, "so100_v1", [TF.episode(n, so, set_name="a/x"), TF.episode(n, set_name="a/x")])
            fr = {k: F.V2Frames(k, "train", root=tmp, labels="off", options=TF.opts()) for k in ("droid", "so100_v1")}
        big = {k: F.large_turns(f, np.arange(len(f)), 45) for k, f in fr.items()}
        # row r counts when row r + 1 ... r + 8 has turned over 45 degrees from row r: droid from row 14 (22 is 50 on) to 22
        assert np.flatnonzero(big["droid"]).tolist() == list(range(14, 23)), np.flatnonzero(big["droid"])
        assert np.flatnonzero(big["so100_v1"]).tolist() == list(range(5, 12)), np.flatnonzero(big["so100_v1"])
        mix = F.V2Mix({k: F.V2Source(f) for k, f in fr.items()}, dict(droid=0.7, so100_v1=0.3))
        assert mix.turn_shares(45) == {k: float(b.mean()) for k, b in big.items()}
        assert "droid 7.5%" in mix.turn_report(45) and "off" in mix.turn_report(45) and "->" in mix.turn_report(45, 4)
        turn = mix.turn_draws(4, 45, 0)
        take = lambda start, m, **kw: list(itertools.islice(iter(W.PairedNumbered(np.arange(len(mix)), 0, mix.partner, start, **kw)), m))
        draws = take(0, 40_000, turn=turn)
        assert take(7, 50, turn=turn) == draws[7:57] and take(8, 50, turn=turn) == draws[8:58]
        plain = take(0, 40_000)
        where = lambda ds: [mix.locate(i) for i, _ in ds[::2]]          # the first draw of each pair
        a, b = where(plain), where(draws)
        assert [k for k, _ in a] == [k for k, _ in b]                   # the sources' shares, draw by draw
        for k, name in enumerate(mix.names):
            flag, rows = big[name], np.array([r for kk, r in b if kk == k])
            s = flag.mean()
            want = 4 * s / (1 + 3 * s)
            assert abs(flag[rows].mean() - want) < 0.02, (name, flag[rows].mean(), want)
        for (i, _), (p, _) in zip(draws[:2000:2], draws[1:2000:2]):
            (k, r), (kp, rp) = mix.locate(i), mix.locate(p)
            f = mix.sets[k].f
            if f.frame[r] + F.VALUE_N < f.row_len[r]:
                assert (kp, rp) == (k, r + F.VALUE_N)
        assert mix.get(draws[0][0])["state"].shape == (7,)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(boosted=round(float(np.mean([big[mix.names[k]][r] for k, r in b])), 3),
                plain=round(float(np.mean([big[mix.names[k]][r] for k, r in a])), 3))


def test_draw_weights():
    """The loader's draw weights (OPI_V2_AGIBOT_STATIC_WEIGHT, OPI_V2_TASK_TEMP; test_v2_fixes.py) through the samplers: over the
    pairs of PairedNumbered the first draws come in the weighted shares and a partner is the true one, in the main mix and
    in the cool-down's; a resumed sampler draws the same; --sort-buckets gives the GPUs the same draws, each pair on one GPU."""
    from batches import SortBuckets
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    root = TF.weight_store()

    class Cost:
        def both(self, draws):
            x = np.array([20.0 + i * 37 % 50 for i, _ in draws])
            return x, x
    try:
        plain, _ = TF.weight_mix(root)
        mix, _ = TF.weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_TASK_TEMP="0.5", OPI_V2_ROW_PASSES="0")
        out = {}
        for name, m in (("main", mix), ("cool", mix.cooldown())):
            take = lambda start, k, m=m: list(itertools.islice(iter(W.PairedNumbered(range(len(m)), 0, m.partner, start)), k))
            draws = take(0, 40 * len(m) // 2 * 2)          # whole passes over the pool
            assert take(8, 50) == draws[8:58] and take(7, 50) == draws[7:57]
            rows = [m.locate(i) for i, _ in draws]
            for (k, r), (kp, rp) in zip(rows[::2], rows[1::2]):
                f = m.sets[k].f
                assert f.frame[r] + 4 >= f.row_len[r] or (kp, rp) == (k, r + 4)
            for k, n in enumerate(m.names):
                got = np.bincount([r for kk, r in rows[::2] if kk == k], minlength=len(m.sets[k]))
                w = m.row_weights[n]
                assert np.abs(got / got.sum() - w / w.sum()).max() < 0.1 / len(w) + 1 / m.n[k], n
                assert abs(got.sum() / len(rows[::2]) - plain.share[n]) < 0.005
            out[name] = round(float(m.row_weights["yam_abc"].max()), 2)
            its = [iter(SortBuckets(iter(W.PairedNumbered(range(len(m)), 0, m.partner)), 32, r, 2, Cost(), m.partner)) for r in range(2)]
            for step in range(20):
                parts = [[key[:2] for key in next(it)] for it in its]
                assert sorted(sum(parts, []), key=lambda x: x[1]) == draws[32 * step:32 * (step + 1)]
                assert all({d ^ 1 for _, d in part} == {d for _, d in part} for part in parts)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return out


def test_draw_weights_run():
    """train.py with OPI_V2_TASK_TEMP: it logs the weights, trains and resumes; a resume without the option, or with another
    value of it, stops on another robot mix, and so does a run that had none and is resumed with it."""
    root = smoke_data.make_two_arm_root(TWO_ARMS)
    ids = ("v2wt-on", "v2wt-off")
    _fresh(*ids)
    args = ["--steps", "4", "--val-every", "2", "--data-root", root]
    on = dict(OPI_V2_MIX="yam_abc=0.5,droid=0.4,fractal=0.1", OPI_V2_TASK_TEMP="yam_abc=0.5", OPI_V2_ROW_PASSES="0")
    off = {k: v for k, v in on.items() if k == "OPI_V2_MIX"}
    # one of yam_abc's four training episodes alone in its task, or the tasks are even and nothing is weighted
    import pyarrow as pa
    import pyarrow.parquet as pq
    tmp = Path(tempfile.mkdtemp(prefix="opi-wt-"))
    try:
        shutil.copytree(root, tmp / "data", symlinks=True)
        p = tmp / "data" / "datasets" / "v2" / "yam_abc" / "meta" / "episodes.parquet"
        t = pq.read_table(p)
        text = ["Fold the towel." if e != 3 else "Put the cup on the plate." for e in t["episode"].to_pylist()]
        t = t.set_column(t.column_names.index("instruction"), "instruction", pa.array(text))
        t = t.set_column(t.column_names.index("instructions"), "instructions", pa.array([[x] for x in text]))
        p.unlink()
        pq.write_table(t, p)
        args[-1] = tmp / "data"
        said = _v2_loader_run(args + ["--stop-at", "2"], ids[0], **on)
        line = next(x for x in said.splitlines() if x.startswith("v2 draw weights (train): yam_abc"))
        assert "tasks to the power 0.5: the largest 75.0% -> 63.4%" in line and "v2 draw weights (val)" not in said, line
        assert "draw weights" not in _v2_loader_run(args + ["--stop-at", "2"], ids[1], **off)
        assert "v2 draw weights over 4 steps of" in said and "WARNING above the limit" not in said
        has = "OPI_V2_AGIBOT_STATIC_WEIGHT=1 OPI_V2_TASK_TEMP=yam_abc=0.5 OPI_V2_TASK_MAX_RATIO=3 OPI_V2_ROW_PASSES=0"      # the checkpoint's own words
        for rid, env, was, now in ((ids[0], off, has, "none"), (ids[0], dict(on, OPI_V2_TASK_TEMP="yam_abc=0.7"), has, has.replace("yam_abc=0.5", "yam_abc=0.7")), (ids[1], on, "none", has)):
            err = _smoke_fail(args, rid, **env)
            assert f"another robot mix (draw weights {was}, now {now})" in err, err[-2000:]
        err = _smoke_fail(args + ["--frame-importance", "--fi-draw", "uniform", "--fi-warmup", "0"], "v2wt-fi", **on)
        assert "--fi-draw uniform would undo the draw weights of yam_abc" in err, err[-2000:]
        _v2_loader_run(args, ids[0], **on)
        assert (OUT / ids[0] / "final.pt").exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(line=line[25:])


def test_demo_rate_and_draw_weights():
    """--demo-wrong-text-rate 0.03 with OPI_V2_AGIBOT_STATIC_WEIGHT=0.25 and OPI_V2_TASK_TEMP=0.5, in one run. Neither changes the other: the
    draws are the weighted ones with and without the swap rate; 3% of them are swapped, two-arm clips and one-arm ones, common tasks and rare ones
    alike; their loss weights undo that; and a swapped text comes as often as the weighted true draws show it. Then train.py with all
    three: it logs both, resumes, and stops when either is missing."""
    from collections import Counter
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    root, on = TF.weight_store(), dict(OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_TASK_TEMP="0.5", OPI_V2_ROW_PASSES="0")
    try:
        mix, _ = TF.weight_mix(root, **on)
        draws = list(itertools.islice(iter(W.PairedNumbered(range(len(mix)), 0, mix.partner)), 12_000))
        S = dict(S5, demo_wrong_text_rate=0.03)
        texts = {n: [f.task[int(e)] for e in f.ep] for n, f in ((n, s.f) for n, s in zip(mix.names, mix.sets))}
        src = [(mix.names[k], r) for k, r in (mix.locate(i) for i, _ in draws)]
        # which draws are swapped, without their pictures: V2Samples' own stream; the samples below agree with it
        u = np.array([np.random.default_rng((0, 61, d)).random() for _, d in draws])
        neg = dict(all=u < 0.15, few=u < 0.03)
        both = np.array([n == "agibot" and TF.AGIBOT_ARMS[int(mix.sets[mix.names.index(n)].f.ep[r])] == (True, True) for n, r in src])
        agi = np.array([n == "agibot" for n, _ in src])
        rare = np.array([n == "yam_abc" and texts[n][r] != TF.YAM_TASKS[0] for n, r in src])
        w = mix.row_weights["agibot"]
        ep = mix.sets[mix.names.index("agibot")].f.ep
        want = w[[TF.AGIBOT_ARMS[int(e)] == (True, True) for e in ep]].sum() / w.sum()
        assert abs(both[agi].mean() - want) < 0.02 and want > 1.8 * np.mean([TF.AGIBOT_ARMS[int(e)] == (True, True) for e in ep]), (both[agi].mean(), want)
        for part in (both, agi & ~both, rare, ~agi & ~rare):
            assert abs(neg["few"][part].mean() - 0.03) < 0.012, neg["few"][part].mean()
        # the samples themselves, a few hundred of them
        few = [d for d, x in zip(draws, neg["few"]) if x][:40] + draws[:260]
        old, new = ([W.V2Samples(mix, prompter(), s, seed=0)[d] for d in few] for s in (S5, S))
        hit = np.array([x["v_neg"] for x in new])
        at = {d: k for k, d in enumerate(draws)}
        assert [bool(x) for x in hit] == [bool(neg["few"][at[d]]) for d in few] and [bool(x["v_neg"]) for x in old] == [bool(neg["all"][at[d]]) for d in few]
        v = np.array([x["v_weight"] for x in new])
        assert np.allclose(v[hit], 5) and np.allclose(v[~hit], 0.85 / 0.97) and abs(0.03 * 5 + 0.97 * 0.85 / 0.97 - 1) < 1e-12
        assert all(a["ids"] == b["ids"] for a, b in zip(old, new) if a["v_neg"] == b["v_neg"])
        # which other text: YAM's, for the rows of its commonest task, as often as the weighted draws show the others
        said = Counter(mix.other_instruction(i, d) for (i, d), (n, r) in zip(draws, src) if n == "yam_abc" and texts[n][r] == TF.YAM_TASKS[0])
        k = mix.names.index("yam_abc")
        true = Counter()
        for t, x in zip(texts["yam_abc"], mix.row_weights["yam_abc"]):
            true[t] += float(x)
        rest = sum(x for t, x in true.items() if t != TF.YAM_TASKS[0])
        assert len(said) == 3 and all(abs(c / sum(said.values()) - true[t] / rest) < 0.03 for t, c in said.items()), (said, true)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    # train.py with all of it
    tmp, rid = Path(tempfile.mkdtemp(prefix="opi-wt-")), "v2wt-demo"
    _fresh(rid)
    try:
        shutil.copytree(smoke_data.make_two_arm_root(TWO_ARMS), tmp / "data", symlinks=True)
        clips = [((True, True), "Lift the box.", "train"), *[((True, False), "Open the bag.", "train")] * 3, ((True, True), "Lift the box.", "val")]
        TF.make_store(tmp / "data" / "datasets" / "v2", "agibot", [TF.two_arm_episode(30, m, text=t, split=s, frames=[TF.jpeg(60 + 7 * r % 120, 20, r, size=256) for r in range(30)])
                                                                 for m, t, s in clips])
        on.update(OPI_V2_MIX="agibot=0.6,yam_abc=0.2,droid=0.2", OPI_V2_TASK_TEMP="agibot=0.5")
        args = ["--steps", "4", "--val-every", "2", "--data-root", tmp / "data", "--wrong-instruction", "0.15"]
        rate = ["--demo-wrong-text-rate", "0.03"]
        said = _v2_loader_run(args + rate + ["--stop-at", "2"], rid, **on)
        line = next(x for x in said.splitlines() if x.startswith("v2 draw weights (train): agibot"))
        assert "tasks to the power 0.5" in line and "episodes that use both arms are 25.0% of the episodes" in line, line
        err = _smoke_fail(args, rid, **on)
        assert "demo_wrong_text_rate=0.03, not -1" in err and "another robot mix" not in err, err[-2000:]
        err = _smoke_fail(args + rate, rid, **{k: x for k, x in on.items() if k == "OPI_V2_MIX"})
        assert "another robot mix (draw weights OPI_V2_AGIBOT_STATIC_WEIGHT=0.25 OPI_V2_TASK_TEMP=agibot=0.5" in err, err[-2000:]
        _v2_loader_run(args + rate, rid, **on)
        assert (OUT / rid / "final.pt").exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(two_arm_draws=round(float(both[agi].mean()), 3), swapped=round(float(neg["few"].mean()), 4), line=line[25:])


def test_turn_boost_run():
    """train.py --turn-boost on the v2 loader, with reasoning views and a cool-down: the start-up log gives each source's
    share before and after, validation gives its numbers per source and per robot, and a stopped run resumes bit for bit.
    Without the flag the log still gives the shares."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    smoke_data.make_v2_root(DATA)
    ids = ("v2turn-off", "v2turn-straight", "v2turn-resumed")
    for r in ids:
        _fresh(r)
    tmp = Path(tempfile.mkdtemp(prefix="opi-turnreason-"))
    lab = tmp / "so100_v1" / "label-off"
    lab.mkdir(parents=True)
    texts = ["Pick up the red block.", "Put the cup on the plate."]                       # smoke_data.make_v2_root's
    pq.write_table(pa.Table.from_pylist([r for k in range(5) for r in TF.reason_rows({k: 30}, 1, 2, texts[k % 2])]).replace_schema_metadata({b"open-pi request": b"sensors-15"}),
                   lab / "reasoning.parquet")
    run_ = lambda extra, rid: _v2_loader_run(extra, rid, OPI_V2_REASON_DIR=str(tmp), OPI_V2_REASON_SHARE="0.4",
                                              OPI_V2_MIX="fractal=0.4,bridge=0.1,droid=0.1,so100_v1=0.4")
    base = ["--steps", "4", "--val-every", "2", "--cooldown-frac", "0.25", "--turn-deg", "2"]             # the smoke SO-100s turn by 2
    try:
        off = run_(base, ids[0])
        out = run_(base + ["--turn-boost", "3"], ids[1])
        run_(base + ["--turn-boost", "3", "--stop-at", "2"], ids[2])
        assert "resumed from step 2" in run_(base + ["--turn-boost", "3"], ids[2])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    line = lambda o: next(x for x in o.splitlines() if x.startswith("wrist turns over 2 degrees"))
    assert "off" in line(off) and "->" not in line(off) and "boost 3)" in line(out) and "->" in line(out), (line(off), line(out))
    assert all(f"{n} " in line(out) for n in ("droid", "so100_v1+reason", "bridge", "fractal", "so100_v1")), line(out)
    assert "weight decay 0.01 on" in out
    a, b, c = (metrics(OUT / "run-page", r) for r in ids)
    assert all(b[k] == c[k] for k in b) and any(a[k] != b[k] for k in b)
    rows = [json.loads(x) for x in open(OUT / "run-page" / "runs" / ids[1] / "metrics.jsonl")]
    d = [x["val_detail"] for x in rows if "val_detail" in x][-1]
    assert {"droid", "bridge"} & {n for n in d["per_source"]} and set(d["per_robot"]) <= {"franka", "widowx", "google_robot", "so100", "so101"}
    assert all({"samples", "flow", "fast", "chunk_mse", "chunk_rel"} <= set(x) for k in ("per_source", "per_robot") for x in d[k].values() if x["samples"])       # 8 samples: a source may have none of them
    assert sum(x["samples"] for x in d["per_source"].values()) > 0
    return dict(line=line(out))


# ---------- the marker tokens' own rows (V2.md, section 6b) ----------
def _real_4b_table():
    """Qwen3-4B-Base's word table from the local Hugging Face cache, or from the safetensors file that
    $OPI_4B_TABLE names; None if neither is here (nothing is downloaded)."""
    from huggingface_hub import try_to_load_from_cache
    from safetensors import safe_open
    from common import REVISIONS
    key, repo = "model.embed_tokens.weight", V.LMS["qwen3-4b"]["repo"]
    path = os.environ.get("OPI_4B_TABLE")
    if not path:
        cached = lambda f: try_to_load_from_cache(repo, f, revision=REVISIONS[repo])
        index = cached("model.safetensors.index.json")
        path = cached(json.loads(Path(index).read_text())["weight_map"][key]) if isinstance(index, str) else None
    if not isinstance(path, str):
        return None
    with safe_open(path, "pt") as f:
        return f.get_tensor(key).float()


def test_marker_rows():
    """No special token our v2 text uses shares its word vector with another token, in the input or in the
    output. (1) The special tokens in real v2 sequences are the ones with rows of their own, by the
    tokenizer's ids. (2) With a word table as in Qwen3-4B-Base (one row for every never-trained token) and
    with the real table where it is cached, the pretrained rows collide and the model's do not. (3) A
    training step moves the markers and not the table. (4) An older checkpoint loads as it was trained."""
    from batches import text_example
    p, src, own = prompter(), source(), V.LMS["qwen3-4b"]["own_rows"]
    assert p.tok.convert_tokens_to_ids(list(own)) == list(own.values())
    ws, wsrc = dict(S_ALL, wrist=1), WristSource(src)
    ex = [W.v2_example(p, src.get(i), S_ALL, None, mode=m) for i in (0, 4, 8, 40, 48) for m in ("full", "subtask", "none")]
    ex += [W.v2_example(p, wsrc.get(i), ws, None, mode="full") for i in (0, 40)]
    ex.append(text_example(p, [("Where is the cup? Give a box.", "[12, 30, 400, 500]"), ("Point to it.", "(206, 265)")], 200, None))
    text = {i for e in ex for i, k in zip(e["ids"], e["kind"]) if k == V.KIND_TEXT}
    special = {i for i in text if i >= V.QWEN_WORDS}
    assert special == set(own.values()), p.tok.convert_ids_to_tokens(sorted(special))
    ids = sorted(own.values())

    torch.manual_seed(0)
    m = V.build("qwen3-4b", "2b", weights="random", tiny=True, seed=0, v2=S_ALL, projector="merge")     # as prompter()
    m.lm.word_table.requires_grad_(False)
    with torch.no_grad():
        m.lm.word_table[V.QWEN_WORDS + 1:] = m.lm.word_table[124].clone()      # <|endoftext|> has a row of its own
    m.lm.init_markers()
    bad = V.marker_collisions(m.lm.word_table, ids)
    assert set(bad) == set(ids) and all(124 in v for v in bad.values()), {k: len(v) for k, v in bad.items()}
    res = {}
    everything = torch.arange(m.lm.word_table.shape[0])
    with torch.no_grad():
        taught = m.lm.embed(everything[None])[0]                       # the input rows as the LM gets them
        out_rows = m.lm.logits(torch.eye(m.lm.width)).T * m.lm.logits_scaling      # and the output rows
    for name, rows in (("input", taught), ("output", out_rows), ("rows()", m.lm.rows())):
        assert V.marker_collisions(rows, ids) == {}, name
        assert torch.allclose(rows, m.lm.rows(), atol=1e-6), name
    keep = torch.ones(len(everything), dtype=torch.bool)
    keep[ids] = False
    assert torch.equal(taught[keep], m.lm.word_table[keep]) and torch.equal(out_rows[keep], m.lm.word_table[keep])
    V.check_markers(m)
    saved = m.lm.markers.detach().clone()
    with torch.no_grad():
        m.lm.markers[2] = m.lm.markers[3]
    try:
        V.check_markers(m)
        raise RuntimeError("two markers with one row were not refused")
    except SystemExit:
        pass
    with torch.no_grad():
        m.lm.markers.copy_(saved)

    real = _real_4b_table()
    if real is not None:
        lm = V.LanguageModel.__new__(V.LanguageModel)
        torch.nn.Module.__init__(lm)
        lm.hf = torch.nn.Module()
        lm.hf.model = torch.nn.Module()
        lm.hf.model.embed_tokens = torch.nn.Embedding.from_pretrained(real)
        lm.register_buffer("marker_ids", torch.tensor(list(own.values())), persistent=False)
        lm.markers = torch.nn.Parameter(torch.zeros(len(own), real.shape[1]))
        lm.init_markers()
        assert set(V.marker_collisions(real, ids)) == set(ids)
        assert V.marker_collisions(lm.rows(), sorted(text)) == {}      # nor any ordinary token of these texts
        u = torch.nn.functional.normalize(lm.rows(), dim=-1)
        c = u[ids] @ u.T
        c[range(len(ids)), ids] = -1
        res.update(real_table_nearest_cosine=round(float(c.max()), 3), real_norms=[round(float(x), 3) for x in lm.markers.detach().norm(dim=-1)])
    else:
        res["real_table"] = "not cached"

    # one training step: the thinking text's loss trains the markers; the table has no gradient
    import train as T
    groups, _ = T.groups_of(m)
    assert any(q is m.lm.markers for q in groups["new"]) and not any(q is m.lm.markers for q in groups["lm"])
    m.train()
    b = W.collate([W.v2_example(p, src.get(i), S_ALL, None, mode="full") for i in (0, 8)])
    before = m.lm.word_table.detach().clone()
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=1e-3, weight_decay=0.0)
    W.Trainer(m, S_ALL, quality_start=0).robot_loss(b, torch.Generator().manual_seed(1), step=0)["reason_sum"].backward()
    assert m.lm.word_table.grad is None and bool((m.lm.markers.grad.abs().sum(1) > 0).all())
    opt.step()
    assert torch.equal(before, m.lm.word_table) and not (m.lm.markers == saved).all(1).any()

    # a checkpoint from before: the word table's rows, with which it was trained
    old = {k: v for k, v in m.state_dict().items() if k != V.MARKERS_KEY}
    assert V.load_weights(m, old) == [V.MARKERS_KEY] and torch.equal(m.lm.rows(), m.lm.word_table)
    assert V.build(LM, "2b", weights="random", tiny=True).lm.markers is None      # v1's model has none
    return dict(markers=own, special_tokens_in_text=p.tok.convert_ids_to_tokens(sorted(special)), **res)


def test_marker_rows_run():
    """train.py --smoke --lm qwen3-4b: a stage 2a trains the markers' rows, a 2b takes them from it, and a
    stop and resume gives the same losses, rows and rows' EMA, on 1 process and on 2 (FSDP2). A 2a
    checkpoint without them is refused by run v2."""
    page = OUT / "run-page"

    def go(rid, *args, clean=True):
        if clean:
            shutil.rmtree(OUT / rid, ignore_errors=True)
            shutil.rmtree(page / "runs" / rid, ignore_errors=True)
        return run(["--smoke", "--lm", "qwen3-4b", "--run-id", rid, "--val-every", "3", *args])

    final = lambda rid: torch.load(OUT / rid / "final.pt", weights_only=False)
    table, key = "lm.hf.model.embed_tokens.weight", V.MARKERS_KEY
    go("marks-2a", "--stage", "2a", "--steps", "4")
    a = final("marks-2a")
    fresh = V.build("qwen3-4b", "2a", weights="random", tiny=True, seed=a["args"]["seed"], projector=a["args"]["projector"])
    assert torch.equal(a["model"][table], fresh.lm.word_table) and not torch.equal(a["model"][key], fresh.lm.markers)
    base = ["--stage", "2b", "--recipe", "v2", "--steps", "4", "--quality-start", "2", "--text-ratio", "0.5",
            "--init", OUT / "marks-2a" / "final.pt"]
    res = {}
    for gpus in (1, 2):
        g = ["--gpus", gpus] if gpus > 1 else []
        one, two = f"marks-{gpus}-straight", f"marks-{gpus}-resumed"
        go(one, *base, *g)
        go(two, *base, *g, "--stop-at", "2")
        assert "resumed from step 2" in go(two, *base, *g, clean=False)
        x, y = final(one), final(two)
        assert metrics(page, one)[4]["loss"] == metrics(page, two)[4]["loss"]
        for part in ("model", "ema"):
            assert torch.equal(x[part][key], y[part][key]), (gpus, part)
        assert torch.equal(x["model"][table], a["model"][table])
        moved = (x["model"][key] - a["model"][key]).abs().amax(1)
        assert bool((moved > 0).all()) and float(moved.max()) < 0.01, moved       # from the 2a's rows, by a few small steps
        assert V.marker_collisions(_rows_of(x["model"]), list(V.LMS["qwen3-4b"]["own_rows"].values())) == {}
        res[f"moved_{gpus}"] = [round(float(v), 6) for v in moved]
    del a["model"][key]
    torch.save(a, OUT / "marks-2a" / "old.pt")
    for d in (OUT / "marks-old", page / "runs" / "marks-old"):      # a run left there would be resumed, and --init not read
        shutil.rmtree(d, ignore_errors=True)
    p = subprocess.run([sys.executable, str(HERE / "train.py"), "--smoke", "--lm", "qwen3-4b", "--run-id", "marks-old", *map(str, base[:-1]),
                        str(OUT / "marks-2a" / "old.pt")], cwd=V.REPO, env=ENV, capture_output=True, text=True)
    assert p.returncode and f"has no {key}" in p.stderr, p.stderr[-2000:]
    return res


def _rows_of(sd):
    """LanguageModel.rows from a state dict."""
    t = sd["lm.hf.model.embed_tokens.weight"].clone()
    t[list(V.LMS["qwen3-4b"]["own_rows"].values())] = sd[V.MARKERS_KEY]
    return t


TESTS = [test_no_motion_past_end, test_state_clip, test_action_clip, test_action_scale, test_fast_record, test_weight_decay, test_new_warmup, test_end_workers, test_device_feed, test_turn_boost, test_turn_boost_run, test_draw_weights, test_draw_weights_run, test_demo_rate_and_draw_weights, test_v1_build_identical, test_history, test_copycat, test_reasoning_layout, test_reasoning_model, test_act,
         test_value_leaks_and_insulation, test_value_math, test_value_loss_parts, test_value_seconds, test_td_partner_rates, test_history_pool_deterministic, test_no_video_skip, test_fast_refit, test_fast_codes_at_clip_2, test_fast_whole_range, test_fast_refit_steps, test_video_targets,
         test_video_offsets, test_video_valid_weights, test_pad_mask_attention, test_validate_per_source, test_standing_still, test_chunk_turns,
         test_value_learns_synthetic, test_quality_conditioned_acting, test_stage5_roles, test_stage5_returns_and_ranks,
         test_stage5_balance, test_soar_paired_balance, test_paired_domains_balance, test_armnetbench_balance, test_real_without_failures, test_stage5_wrong_instruction, test_quality_stays_off, test_stage5_diagnostics, test_value_clip,
         test_demo_wrong_text_rate, test_expert_width, test_instruction_dropout, test_action_negatives, test_action_negatives_two_arms, test_action_negatives_in_range, test_big_pool_order, test_frame_importance_sampler,
         test_value_memory, test_draw_costs_settings, test_armnetbench_by_hand, test_paired_outcomes, test_bridge_negatives, test_serve_mismatch,
         test_reason_done_guard, test_serve_v2, test_latent_stats_per_source,
         test_v2_old_behaviour, test_v1_keeps_its_gripper_points,
         test_multirobot, test_counts, test_v2_run_and_resume, test_thinned_bridge, test_reason_points_follow_crop, test_video_all_sources, test_video_same_view,
         test_clean_latent_dropout, test_source_checks, test_filters_refused, test_mix_drift_refused, test_bad_gradient, test_bad_picture,
         test_tau_strata, test_flow_draws, test_flow_draws_variance,
         test_mismatched_everywhere, test_v1_reads_no_drops, test_recipe_decay_and_ema, test_resume_changes_refused, test_label_files_refused, test_cooldown_run, test_video_all_run,
         test_wrist_layout, test_wrist_mixed_batch, test_wrist_one_lm_pass, test_wrist_dropout, test_wrist_views, test_serve_wrist, test_serve_calibration, test_serve_so100_record, test_serve_new_arm, test_so100_run,
         test_wrist_off_identical, test_wrist_loader_run, test_two_wrist_run, test_mix_cache, test_fixed_val, test_fixed_val_one_lm_pass, test_fixed_val_run, test_weights_every, test_human_video, test_human_video_run, test_human_hands, test_robot_steps,
         test_action_latent_mask, test_action_latent_batches, test_serve_action_latent,
         test_image_text_ratio, test_vit_text_required, test_packed_lm, test_advantages_read_later, test_pinned_batch, test_lm_checkpoint_skip, test_two_wrist_memory_note, test_draw_costs, test_compiled_vision, test_logits_in_place, test_one_lm_pass, test_vit_text_every_source,
         test_clean_action_mask, test_clean_action_loss, test_packed_video, test_fast_experts, test_two_backward, test_sparse_last_lm, test_varlen_lm, test_c1_flags, test_row_counts_compile_once, test_no_negatives_compiles_nothing, test_wan_prefetch, test_source_losses, test_stage_reads_parts, test_stage_reads_validation,
         test_video_motion_weight, test_reason_split, test_bridge_v2_switches,
         test_marker_rows, test_marker_rows_run, test_v1_unchanged]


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
            import traceback; report[t.__name__] = dict(pass_=False, error=repr(e)[:1500], at=traceback.format_exc()[-600:])
        print(t.__name__, json.dumps(report[t.__name__], default=str), flush=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
