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
"""Laptop tests of training on several GPUs (multigpu.py, train.py --gpus): two processes on the CPU
with gloo, the small random models and the made-up data root of smoke_data.py.

Run from the repo root:
  uv run stages/02-base-vla/test_multigpu.py              # every test
  uv run stages/02-base-vla/test_multigpu.py -k resume    # only tests whose name holds "resume"

Tests:
  rank slice     the samplers on 2 and 4 simulated GPUs: each step's draws split into disjoint
                 slices whose union, in rank order, is the one-GPU step; the same again on a second
                 pass and from a resumed start; TD pairs stay on one GPU
  rank balance   --balance-ranks: the same draws in every step, shared out by cost, pairs together; resumable
  balanced run   train.py with it and the other options of V2.md, section 6c, on 2 processes
  uniform video  every sample running the video tokens (as on several GPUs) leaves the action loss
                 unchanged and gives samples without latents no video weight
  gradients      2 processes against 1 on the same batch at the same noise: every gradient of the
                 image-text loss and of the FAST and flow losses (vision encoder, LM, projector,
                 action expert) agrees; the output head is still the word table
  value clip     the value expert's own clip (--value-clip) over shards on 2 processes: the norms and
                 clipped gradients of the one-process clip_with_value, in split and joint modes
  launcher       the launcher waits 600 s for the save after a SIGTERM
  stop           a SIGTERM to the launcher, data workers running: the run saves, and a resume gives the same steps
  bf16           weights in bf16 with validation on, as on the GPUs
  bad gradient   a NaN in one process's gradient: every process leaves the step out; too many in a row stop the run
                 without a save; --keep-ckpts 2 keeps the checkpoint before, and a run goes on from it
  run            train.py --smoke --recipe v2 --gpus 2: step 1's deterministic losses equal the
                 one-GPU run's; a stop at step 3 and a resume gives the same losses, validation
                 numbers and final weights as the run without the stop; final.pt has the one-GPU
                 keys with "ema" and "ema_info" and loads in sim_server.py (raw and --ema); the
                 sharded checkpoint keeps the self-flow teacher ("ema") apart from the evaluation EMA
  video, all     train.py --smoke --recipe v2 with the v2 loader (Bridge from the latent cache, DROID,
                 Fractal and SO-100 as frames each process encodes with the frozen stand-in) on 1 and
                 2 processes: the terms that draw no noise and the share of samples with video agree at
                 every step; every process holds the whole encoder, outside the shards
  wrist          (V2.md, section 5e) a sharded step where only process 0's rows have a wrist view: it
                 finishes (one vision call on every process, so no FSDP unit waits for ever) and every
                 gradient equals the one-process gradient of the 4 rows; train.py --wrist 1 with the v2
                 loader on 2 processes against 1: the noise-free terms agree at every step
  latent         (V2.md, section 5g) a sharded step where only process 0 has clean current-frame latents
                 for the actions to read: it finishes and gives the one-process gradients
  fp8            --fp8-lm 1 under FSDP2 with compiled, recomputed layers on 2 processes: losses within 5% of bf16's,
                 a stop and resume bit for bit, plain shards
  overfit        train.py --smoke --stage 2b --overfit 4 for 20 steps on 1 and 2 processes: the FAST,
                 ViT-head and image-text losses are the same at every step and fall, and so does the
                 total; sim_server.py's Policy acts with the 2-process final.pt (--ema)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402
import smoke_data  # noqa: E402

DATA = V.REPO / "outputs" / "smoke" / "data"
OUT = V.REPO / "outputs" / "smoke"
PAGE = OUT / "run-page"
LM = "qwen3"
ENV = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONWARNINGS": "ignore"}


def run(args, **more_env):
    cmd = [sys.executable, str(HERE / "train.py")] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=V.REPO, env={**ENV, **more_env}, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    return p.stdout


def fresh(*run_ids):
    for r in run_ids:
        shutil.rmtree(OUT / r, ignore_errors=True)
        shutil.rmtree(PAGE / "runs" / r, ignore_errors=True)


def metrics(run_id):
    out = {}
    for line in open(PAGE / "runs" / run_id / "metrics.jsonl"):
        r = json.loads(line)
        out.setdefault(r["step"], {}).update({k: r[k] for k in ("loss", "val") if k in r})
    return {k: v for k, v in out.items() if v}


# ---------- samplers ----------
def test_rank_slice():
    import v2 as W
    from batches import Numbered, RankSlice, ResumableWeighted
    take = lambda it, n: [next(it) for _ in range(n)]
    w = np.random.default_rng(0).random(50)
    per, steps = 16, 6
    text = lambda start: Numbered(ResumableWeighted(w, 3, start), start)
    partner = lambda i: i + 1 if i % 3 else -1           # every third sample has no TD partner
    paired = lambda start: W.PairedNumbered(np.arange(40), 3, partner, start)
    res = {}
    for name, make in (("text", text), ("paired", paired)):
        one = take(iter(make(0)), per * steps)
        for world in (2, 4):
            n = per // world
            its = [iter(RankSlice(make(0), per, r, world)) for r in range(world)]
            got = [[take(it, n) for it in its] for _ in range(steps)]
            for s in range(steps):
                parts = got[s]
                assert sum(parts, []) == one[s * per:(s + 1) * per], (name, world, s)
                nums = [k for p in parts for _, k in p]
                assert len(set(nums)) == len(nums), (name, world, s)
            again = [iter(RankSlice(make(0), per, r, world)) for r in range(world)]
            assert [[take(it, n) for it in again] for _ in range(steps)] == got, (name, world)
            for r in range(world):      # a resume at step 3 continues each rank's stream
                it = iter(RankSlice(make(3 * per), per, r, world))
                assert [take(it, n) for _ in range(steps - 3)] == [got[s][r] for s in range(3, steps)], (name, world, r)
            if name == "paired":        # each rank's slice holds whole pairs: (sample, partner)
                for s in range(steps):
                    for part in got[s]:
                        for (i, k), (j, k2) in zip(part[::2], part[1::2]):
                            assert k % 2 == 0 and k2 == k + 1 and (partner(i) < 0 or j == partner(i)), (part,)
        res[name] = per * steps
    try:
        RankSlice(text(0), 6, 0, 4)
        raise AssertionError("a step that does not split over the GPUs was accepted")
    except ValueError:
        pass
    return dict(draws_checked=res, worlds=[2, 4])


def test_rank_balance():
    """--balance-ranks (batches.RankBalance): every step holds exactly the draws RankSlice gives it, no draw twice and none
    left out, every GPU gets as many, a TD pair stays together and in order on one GPU; the heaviest share is never above
    the consecutive slices' on average and close to the mean; a second pass and a resume give the same shares; one GPU
    gets the plain stream."""
    import v2 as W
    from batches import RankBalance, RankSlice, even_shares
    take = lambda it, n: [next(it) for _ in range(n)]
    partner = lambda i: i + 1 if i % 3 else -1
    per, steps = 64, 5
    make = lambda start: W.PairedNumbered(np.arange(400), 3, partner, start)
    size = np.random.default_rng(1).choice([256.0, 512.0, 900.0], 400, p=[0.4, 0.45, 0.15]) + np.arange(400) % 7
    cost = lambda draws: np.array([size[i] for i, _ in draws])
    out = {}
    for world in (2, 4, 8):
        n = per // world
        run_ = lambda cls, start, k, **kw: [[take(it, n) for it in its] for its in
                                            [[iter(cls(make(start), per, r, world, **kw)) for r in range(world)]] for _ in range(k)]
        old, new = run_(RankSlice, 0, steps), run_(RankBalance, 0, steps, cost=cost)
        load = lambda parts: max(cost(p).sum() for p in parts) * world / sum(cost(p).sum() for p in parts)
        for a, b in zip(old, new):
            assert sorted(sum(a, []), key=lambda d: d[1]) == sorted(sum(b, []), key=lambda d: d[1]) == sum(a, [])
            for part in b:
                assert len(part) == n and [k for _, k in part] == sorted(k for _, k in part)
                for (i, k), (j, k2) in zip(part[::2], part[1::2]):
                    assert k % 2 == 0 and k2 == k + 1 and (partner(i) < 0 or j == partner(i)), part
        assert run_(RankBalance, 0, steps, cost=cost) == new and run_(RankBalance, 2 * per, steps - 2, cost=cost) == new[2:]
        out[world] = [round(float(np.mean([load(x) for x in xs])), 3) for xs in (old, new)]
        assert out[world][1] < out[world][0] and out[world][1] < 1.06, out
    assert take(iter(RankBalance(make(0), per, 0, 1, cost)), 9) == take(iter(make(0)), 9)
    assert even_shares(np.ones(8), 2, 2) == [[0, 1, 4, 5], [2, 3, 6, 7]]          # equal costs: a fixed answer
    for bad in (lambda: RankBalance(make(0), 12, 0, 4, cost), lambda: even_shares(np.ones(6), 4, 1)):
        try:
            bad()
            raise AssertionError("uneven shares accepted")
        except ValueError:
            pass
    return dict(slowest_over_mean_before_after=out)


def test_balanced_run():
    """The launch's step with the options of V2.md, section 6c, on 2 processes with the v2 loader, wrist views and data
    workers: --balance-ranks 1 trains on the samples of the run without it, so step 1's losses that draw no noise are the
    one-process run's; with --lm-checkpoint-skip, --no-expert-checkpointing and the compiled layers on top a stop and a
    resume give the run without the stop, bit for bit."""
    import test_v2 as T
    ids = ("mg-bal-one", "mg-bal-two", "mg-bal-all", "mg-bal-again")
    fresh(*ids)
    smoke_data.make_v2_root(DATA)
    base = ["--steps", "4", "--val-every", "2", "--wrist", "1", "--text-ratio", "0.25", "--action-negatives", "0"]
    more = ["--balance-ranks", "1", "--lm-checkpoint-skip", "1", "--no-expert-checkpointing", "--fuse", "1", "--fuse-vision", "1",
            "--fuse-encoder", "1", "--video-encode-chunk", "32", "--workers", "1"]
    T._v2_loader_run(base, ids[0])
    out = T._v2_loader_run(base + ["--balance-ranks", "1"], ids[1], gpus=2)
    assert out.count("ranks balanced by estimated cost") == 1, out[-3000:]
    T._v2_loader_run(base + more, ids[2], gpus=2)
    T._v2_loader_run(base + more + ["--stop-at", "2"], ids[3], gpus=2)
    T._v2_loader_run(base + more, ids[3], gpus=2)
    one, two, every, again = (metrics(r) for r in ids)
    for s in range(1, 5):
        for k in ("fast", "vit", "value"):
            if k in one[s]["loss"]:
                assert abs(one[s]["loss"][k] - two[s]["loss"][k]) <= 2e-4, (s, k, one[s], two[s])
        assert every[s] == again[s], (s, every[s], again[s])
    return dict(line=[x for x in out.splitlines() if "ranks balanced" in x][0], step4=(one[4]["loss"], two[4]["loss"], every[4]["loss"]))


def test_uniform_video():
    import v2 as W
    import test_v2 as T
    from common import Paths
    from latents import LatentCache
    vid = V.video_settings(dict(video=True))
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0, video=vid, v2=T.S_ALL).eval()
    src = T.source()
    src.latents = LatentCache(paths=Paths(DATA))
    cached = np.isin(src.f.ep, src.latents.episodes("train"))
    p = T.prompter()
    b = W.collate([W.v2_example(p, src.get(int(i)), T.S_ALL, None)
                   for i in list(np.flatnonzero(~cached)[[0, 5]]) + list(np.flatnonzero(cached)[[0, 5]])])
    tr = W.Trainer(m, T.S_ALL)
    out = {}
    for uni in (False, True):
        m.uniform_video = uni
        with torch.no_grad():
            out[uni] = tr.robot_loss(b, torch.Generator().manual_seed(1), step=0, video_gen=torch.Generator().manual_seed(7))
    for k in ("fast_sum", "reason_sum", "value_sum", "vit_sum"):
        assert torch.equal(torch.as_tensor(out[False][k]), torch.as_tensor(out[True][k])), k
    # the flow pass runs the samples without latents apart when uniform_video is off, so its last float32 digit depends on
    # the numbers (one step, 1e-7, on some noise draws; in float64 the two agree exactly)
    flow = [float(out[u]["flow_sum"]) for u in (False, True)]
    assert abs(flow[1] / flow[0] - 1) < 1e-6, flow
    assert out[True]["video_n"] == out[False]["video_n"] == 2 * V.N_PER_FRAME * len(V.VIDEO_OFFSETS)
    return dict(video_n=out[True]["video_n"], video_sum=[round(float(out[u]["video_sum"]), 4) for u in (False, True)])


# ---------- gradients on two processes ----------
def worker_gradients():
    """Run under torch.distributed.run with 2 processes (test_gradients starts it)."""
    import torch.nn.functional as F
    import multigpu as MG
    import test_stage2 as T2
    from batches import RobotSamples, TextSamples, collate
    from imagetext_loader import ImageTextRecords
    from loader import BridgeFrames
    dist = MG.Dist().start("cpu", 10)
    p = T2.prompter(LM)
    tds = TextSamples(ImageTextRecords("train", root=DATA), p, 160, seed=0)
    tb = collate([tds[(i, i)] for i in range(4)])
    rb = collate([RobotSamples(BridgeFrames("train", root=DATA), p, T2.fast())[(i * 7, i)] for i in range(4)])
    g = torch.Generator().manual_seed(5)
    noise, tau = torch.randn(4, V.CHUNK, V.ACT_DIM, generator=g), torch.rand(4, generator=g)
    n_text, n_fast = float((tb["text_tgt"] >= 0).sum()), float((rb["fast_tgt"] >= 0).sum())
    n_flow = float(rb["action_mask"].float().sum())

    def loss(m, rows):
        pick = lambda b: {k: (v[rows] if torch.is_tensor(v) and v.dim() and v.shape[0] == 4 else v) for k, v in b.items()}
        t, r = pick(tb), pick(rb)
        out = m.text_loss(t)["text_sum"] / n_text
        feats = m.vision_features(r["image"])
        h, kv = m.lm(m.lm_inputs(r, img=m.projector(feats)), r["attn"], r["pos"], capture=True)
        sel = r["fast_tgt"] >= 0
        out = out + F.cross_entropy(m.fast_head(h[sel]).float(), r["fast_tgt"][sel], reduction="sum") / n_fast
        ctx = m.expert.context(kv, r["pos"], r["read_mask"], m.lm.rope)
        return out + m.flow_terms(ctx, r, None, tau=tau[rows], noise=noise[rows])["flow_sum"] / n_flow

    ref = V.build(LM, "2b", weights="random", tiny=True, seed=0).train()
    ref.lm.word_table.requires_grad_(False)
    loss(ref, slice(0, 4)).backward()
    sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True)
    sh = MG.Shards(sk, None, None, dist, "fp32")
    sh.load_full(sk, ref.state_dict() if dist.main else None)
    sk.train()
    hf = sk.lm.hf
    tied = hf.lm_head.weight is hf.model.embed_tokens.weight
    sk.lm.word_table.requires_grad_(False)
    loss(sk, slice(2 * dist.rank, 2 * dist.rank + 2)).backward()
    opt = MG.optimizer({"all": [q for q in sk.parameters() if q.requires_grad]})
    for grp in opt.param_groups:
        grp["lr"] = 1.0
    sh.finish_grads(opt)
    got = sh.full({k: q.grad for k, q in sk.named_parameters() if q.grad is not None})
    if dist.main:
        want = {k: q.grad for k, q in ref.named_parameters() if q.grad is not None}
        # an absolute difference under 1e-9 is rounding: the vision keys' biases have a true gradient of 0 (shifting every
        # key alike changes no attention), so theirs is noise of 1e-10 and has no relative error to speak of
        off = {k: float((got[k] - want[k]).abs().max()) for k in want}
        worst = max((off[k] / (float(want[k].abs().max()) + 1e-12) if off[k] > 1e-9 else 0.0, k) for k in want)
        print(json.dumps(dict(same_keys=set(got) == set(want), tied=tied, n=len(want), worst=worst,
                              parts=sorted({k.split(".")[0] for k in want}),
                              sharded=sum(MG.is_sharded(q) for q in sk.parameters()),
                              replicated=len(sh.replicated))), flush=True)
    dist.close()


def test_gradients():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "gradients"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    r = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    assert r["same_keys"] and r["tied"], r
    assert r["worst"][0] < 1e-5, r
    assert {"vision", "projector", "lm", "expert", "fast_head"} <= set(r["parts"]), r
    return r


def worker_value_clip():
    """Run under torch.distributed.run with 2 processes (test_value_clip starts it)."""
    import multigpu as MG
    import train as T
    import v2 as W
    from torch.distributed.tensor import distribute_tensor
    dist = MG.Dist().start("cpu", 10)
    S = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32))
    ref = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S)
    ref.lm.word_table.requires_grad_(False)
    vids = T.value_ids(ref)
    g = torch.Generator().manual_seed(0)
    full = {}
    for k, q in ref.named_parameters():
        if q.requires_grad:
            full[k] = torch.randn(q.shape, generator=g) * (30.0 if id(q) in vids else 1e-2)
            q.grad = full[k].clone()
    out = {}
    for mode in ("split", "joint"):
        for k, q in ref.named_parameters():
            if q.requires_grad:
                q.grad = full[k].clone()
        tr = [q for q in ref.parameters() if q.requires_grad]
        want = T.clip_with_value(tr, T.expert_ids(ref), vids, 1.0, mode, 1.0)
        wg = {k: q.grad.clone() for k, q in ref.named_parameters() if q.requires_grad}
        sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=S)
        sh = MG.Shards(sk, None, None, dist, "fp32")
        sh.load_full(sk, ref.state_dict() if dist.main else None)
        sk.lm.word_table.requires_grad_(False)
        for k, q in sk.named_parameters():
            if q.requires_grad:
                q.grad = (distribute_tensor(full[k], q.device_mesh, q.placements) if MG.is_sharded(q) else full[k].clone())
        tr = [q for q in sk.parameters() if q.requires_grad]
        squares = lambda gs: sum((g.pow(2).sum() for g in gs), torch.zeros(()))      # one tensor at a time, as before
        for gs in ([V.local(q.grad) for q in tr if MG.is_sharded(q.grad)], [q.grad for q in tr if not MG.is_sharded(q.grad)]):
            a_, b_, true = float(sh._squares(gs)), float(squares(gs)), float(squares([g.double() for g in gs]))
            print(f"squares: new {a_ / true - 1:.1e}, old {b_ / true - 1:.1e} off the float64 sum", flush=True)
            # float32 rounding: a root is taken and squared again, and the CPU's norm adds up in another order
            assert gs and abs(a_ - true) <= 1e-5 * true and abs(b_ - true) <= 1e-5 * true, (a_, b_, true)
        assert float(sh._squares([])) == 0.0 and float(sh._squares([torch.zeros(0), torch.ones(3)])) == 3.0
        assert not math.isfinite(float(sh._squares([torch.ones(3), torch.tensor([1.0, float("nan")])])))
        assert not math.isfinite(float(sh._squares([torch.tensor([float("inf")])])))
        got = sh.clip(tr, T.expert_ids(sk), 1.0, mode, value=T.value_ids(sk), value_clip=1.0)
        gg = sh.full({k: q.grad for k, q in sk.named_parameters() if q.grad is not None})
        if dist.main:
            norms = [None if x is None else float(x) for x in got]
            ref_n = [None if x is None else float(x) for x in want]
            worst = max(float((gg[k] - wg[k]).abs().max() / (wg[k].abs().max() + 1e-12)) for k in wg)
            out[mode] = dict(got=norms, want=ref_n, worst=worst, same_keys=set(gg) == set(wg),
                             sharded=sum(MG.is_sharded(q) for q in sk.parameters()))
    if dist.main:
        print(json.dumps(out), flush=True)
    dist.close()


def test_value_clip():
    """--value-clip over shards: Shards.clip with the value expert as its own group gives, on 2
    processes, the norms and the clipped gradients of train.clip_with_value on 1 (split and joint)."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "value_clip"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    r = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    for mode, x in r.items():
        assert x["same_keys"] and x["sharded"] > 0 and x["worst"] < 1e-5, (mode, x)
        for a, b in zip(x["got"], x["want"]):
            assert (a is None) == (b is None) and (a is None or abs(a - b) <= 1e-3 * max(1.0, abs(b))), (mode, x)
    assert r["split"]["got"][3] > 100 * r["split"]["got"][2], r        # the value spike
    return r


def balance_batches(steps, n=8):
    """Made-up steps of n micro-batches of 32: 3% of the real samples have failed (about the launch mix), some samples have no value data and
    some are wrong-instruction negatives (success False, but their own episode succeeded)."""
    g = np.random.default_rng(0)
    out = []
    for _ in range(steps):
        step = []
        for _ in range(n):
            has, neg, ok = g.random(32) < 0.85, g.random(32) < 0.15, np.repeat(g.random(16) >= 0.03, 2)
            step.append(dict(v_has=torch.tensor(has), v_neg=torch.tensor(has & neg), v_success=torch.tensor(ok & ~neg),
                             v_orig_success=torch.tensor(ok), v_domain=["real" if h else "" for h in has]))
        out.append(step)
    return out


def balance_weights(gather, rank, world):
    """Every step's outcome weights of this rank's micro-batches, by v2.Trainer.balance_step, and the final counts."""
    from types import SimpleNamespace
    import v2 as W
    tr = W.Trainer(SimpleNamespace(v2=SimpleNamespace(value=torch.nn.Linear(1, 1), quality=None)),
                   dict(value_fail_share=0.4, value_sim_fail_share=0.5), gather=gather)
    out = []
    for i, step in enumerate(balance_batches(300)):
        n = len(step) // world
        mine = step[rank * n:(rank + 1) * n]
        tr.balance_step(mine)
        out.append([tr.balance.weights(b["v_domain"], b["v_orig_success"].tolist(), b["v_has"].tolist(), tr.balance_scale).tolist()
                    for b in mine])
        tr.after_step(i) if i % 7 else None          # a step that is left out has no after_step
    return out, tr.balance.counts


def worker_balance():
    """Run under torch.distributed.run with 2 processes (test_outcome_balance starts it)."""
    import multigpu as MG
    dist = MG.Dist().start("cpu", 3)
    w, counts = balance_weights(dist.gather, dist.rank, dist.world)
    every = dist.gather((w, counts))
    if dist.main:
        print(json.dumps(every), flush=True)
    dist.close()


def test_outcome_balance():
    """The outcome weights have mean 1 over the step, not over each micro-batch, so real failures get about their 40%
    of the real weight; two processes with four micro-batches each give the weights and counts of one with eight."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "balance"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:] + p.stdout[-300:]
    (w0, c0), (w1, c1) = json.loads([line for line in p.stdout.splitlines() if line.startswith("[")][-1])
    one, counts = balance_weights(None, 0, 1)
    assert c0 == c1 == counts and [a + b for a, b in zip(w0, w1)] == one
    fail = real = old_fail = old_real = 0.0
    spread = []
    for step, ws in zip(balance_batches(300)[50:], one[50:]):
        n = sum(int(b["v_has"].sum()) for b in step)
        assert abs(sum(map(sum, ws)) / n - 1) < 1e-5
        for b, w in zip(step, ws):
            has, w, f = b["v_has"].numpy(), np.array(w), ~b["v_orig_success"].numpy()
            assert (w[~has] == 0).all()
            spread.append(w[has].mean())
            old = w / w[has].mean()                    # each micro-batch over its own mean, as before
            fail, real = fail + w[f].sum(), real + w.sum()
            old_fail, old_real = old_fail + old[f].sum(), old_real + old.sum()
    assert 0.35 < fail / real < 0.42 and old_fail / old_real < 0.27, (fail / real, old_fail / old_real)
    assert max(spread) > 1.3 and min(spread) < 0.7
    return dict(failures=round(fail / real, 3), per_micro_batch=round(old_fail / old_real, 3))


# ---------- the wrist camera on two processes (V2.md, section 5e) ----------
def worker_wrist():
    """Run under torch.distributed.run with 2 processes (test_wrist_fsdp starts it). Process 0 takes
    rows 0 and 1, which have a wrist view; process 1 rows 2 and 3, which have none."""
    import torch.nn.functional as F
    import multigpu as MG
    import test_v2 as T
    import v2 as W
    dist = MG.Dist().start("cpu", 3)             # a process that waits for ever fails the test in 3 minutes
    S = T.S_WRIST
    p = T.prompter()
    src = T.source(fps=5)
    idx = (3, 40, 61, 90)
    exs = [W.v2_example(p, T.with_wrist(src.get(i), i, k < 2), S, None) for k, i in enumerate(idx)]
    g = torch.Generator().manual_seed(5)
    noise, tau = torch.randn(4, V.CHUNK, W.D_MAX, generator=g), torch.rand(4, generator=g)
    full = W.collate(exs)
    n_fast, n_flow = float((full["fast_tgt"] >= 0).sum()), float(full["action_mask"].float().sum())

    def loss(m, rows):
        b = W.collate([exs[i] for i in rows])
        feats, img = W.image_tokens(m, b, True)
        h, kv = m.lm(W.lm_inputs(m, b, img, torch.zeros(len(rows))), b["attn"], b["pos"], capture=True)
        sel = b["fast_tgt"] >= 0
        out = F.cross_entropy(m.fast_head(h[sel]).float(), b["fast_tgt"][sel], reduction="sum") / n_fast
        ctx = m.expert.context(kv, b["pos"], b["read_mask"], m.lm.rope)
        out = out + m.flow_terms(ctx, b, None, tau=tau[rows], noise=noise[rows])["flow_sum"] / n_flow
        return out + m.vit_terms(feats, b, None) / 4, int(b["has_wrist"].sum())

    ref = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S).train()
    ref.lm.word_table.requires_grad_(False)
    loss(ref, [0, 1, 2, 3])[0].backward()
    sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=S)
    sh = MG.Shards(sk, None, None, dist, "fp32")
    sh.load_full(sk, ref.state_dict() if dist.main else None)
    sk.train()
    sk.lm.word_table.requires_grad_(False)
    t0 = time.time()
    lo, n_wrist = loss(sk, [2 * dist.rank, 2 * dist.rank + 1])
    lo.backward()
    opt = MG.optimizer({"all": [q for q in sk.parameters() if q.requires_grad]})
    for grp in opt.param_groups:
        grp["lr"] = 1.0                          # finish_grads drops the gradients of a group at rate 0
    sh.finish_grads(opt)
    got = sh.full({k: q.grad for k, q in sk.named_parameters() if q.grad is not None})
    wrists = [None] * dist.world
    torch.distributed.all_gather_object(wrists, n_wrist)
    if dist.main:
        want = {k: q.grad for k, q in ref.named_parameters() if q.grad is not None}
        # A key bias's true gradient is 0 (softmax ignores a shift shared by every key): what is left is
        # round-off near 1e-10, so it is held to an absolute bound and the rest to a relative one.
        kb = [k for k in want if k.endswith("k_proj.bias")]
        worst = max((float((got[k] - want[k]).abs().max() / (want[k].abs().max() + 1e-12)), k) for k in want if k not in kb)
        key_bias = max([float((got[k] - want[k]).abs().max()) for k in kb] or [0.0])
        print(json.dumps(dict(same_keys=set(got) == set(want), worst=worst, key_bias=key_bias, wrist_rows=wrists,
                              parts=sorted({k.split(".")[0] for k in want}), step_seconds=round(time.time() - t0, 1),
                              vision_sharded=sum(MG.is_sharded(q) for n_, q in sk.named_parameters()
                                                 if n_.startswith("vision")))), flush=True)
    dist.close()


def test_wrist_fsdp():
    """Gate 1c: a 2-process FSDP step where only one process has wrist rows passes, and its
    gradients are the one-process gradients of the whole batch."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "wrist"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:] + p.stdout[-300:]      # the error first: the report keeps 1,500 characters
    r = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    assert r["same_keys"] and r["worst"][0] < 1e-5 and r["key_bias"] < 1e-8, r
    assert r["wrist_rows"] == [2, 0] and r["vision_sharded"] > 0, r
    assert {"vision", "projector", "lm", "expert", "fast_head"} <= set(r["parts"]), r
    return r


def worker_past():
    """Run under torch.distributed.run with 2 processes (test_past_fsdp starts it). Only process 0 has past frames. Under
    --reshard-after-forward every vision call gathers the weights again, so the calls must match."""
    import multigpu as MG
    import test_v2 as T
    import v2 as W
    dist = MG.Dist().start("cpu", 3)             # a process that waits for ever fails the test in 3 minutes
    p, src = T.prompter(), T.source(fps=5)
    out = {}
    for grad in (False, True):
        S = dict(T.S_ALL, history_grad=grad)
        exs = [W.v2_example(p, src.get(i), S, None, keep_past=np.full(5, k < 2)) for k, i in enumerate((40, 46, 61, 90))]

        def loss(m, rows):
            b = W.collate([exs[i] for i in rows])
            feats, img = W.image_tokens(m, b, True)
            h, _ = m.lm(W.lm_inputs(m, b, img, torch.zeros(len(rows))), b["attn"], b["pos"], capture=True)
            return (h * b["attn"][..., None]).float().pow(2).sum() / 1e3 + m.vit_terms(feats, b, None) / 4, int(b["past_count"].sum())
        ref = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S).train()
        ref.lm.word_table.requires_grad_(False)
        sum(loss(ref, r)[0] for r in ([0, 1], [2, 3])).backward()
        sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=S)
        sh = MG.Shards(sk, None, None, dist, "fp32", True)
        sh.load_full(sk, ref.state_dict() if dist.main else None)
        sk.train()
        sk.lm.word_table.requires_grad_(False)
        lo, n = loss(sk, [2 * dist.rank, 2 * dist.rank + 1])
        lo.backward()
        opt = MG.optimizer({"all": [q for q in sk.parameters() if q.requires_grad]})
        for grp in opt.param_groups:
            grp["lr"] = 1.0
        sh.finish_grads(opt)
        got = sh.full({k: q.grad for k, q in sk.named_parameters() if q.grad is not None})
        counts = dist.gather(n)
        if dist.main:
            want = {k: q.grad for k, q in ref.named_parameters() if q.grad is not None}
            keys = [k for k in want if not k.endswith("k_proj.bias")]          # their true gradient is 0 (worker_wrist)
            worst = max((float((got[k] - want[k]).abs().max() / (want[k].abs().max() + 1e-12)), k) for k in keys)
            out[f"history_grad {grad}"] = dict(worst=worst, past=counts, same_keys=set(want) <= set(got))
    if dist.main:
        print(json.dumps(out), flush=True)
    dist.close()


def test_past_fsdp():
    """A sharded step in which only one process has past frames ends, with the one-process gradients, though every
    vision call gathers its weights (--reshard-after-forward), with and without a graph on the past frames."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "past"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:] + p.stdout[-300:]
    r = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    for how, x in r.items():
        assert x["past"][0] > 0 and x["past"][1] == 0 and x["same_keys"] and x["worst"][0] < 1e-4, (how, x)
    return r


def worker_latent():
    """Run under torch.distributed.run with 2 processes (test_latent_fsdp starts it). Process 0 takes
    rows 0 and 1, which have a clean latent (row 1 has padded steps too); process 1 rows 2 and 3, which have none."""
    import torch.nn.functional as F
    import multigpu as MG
    import test_v2 as T
    import v2 as W
    dist = MG.Dist().start("cpu", 3)             # a process that waits for ever fails the test in 3 minutes
    S = T.S_LAT
    p = T.prompter()
    raws = T.latent_rows()
    exs = [W.v2_example(p, x, S, None) for x in (raws[0], raws[1], raws[2], raws[2])]
    vid = V.video_settings(dict(video=True, action_latent=1))
    g = torch.Generator().manual_seed(5)
    noise, tau = torch.randn(4, V.CHUNK, W.D_MAX, generator=g), torch.rand(4, generator=g)
    full = W.collate(exs)
    n_fast, n_flow = float((full["fast_tgt"] >= 0).sum()), float(full["action_mask"].float().sum())

    def loss(m, rows):
        b = W.collate([exs[i] for i in rows])
        feats, img = W.image_tokens(m, b, True)
        h, kv = m.lm(W.lm_inputs(m, b, img, torch.zeros(len(rows))), b["attn"], b["pos"], capture=True)
        sel = b["fast_tgt"] >= 0
        out = F.cross_entropy(m.fast_head(h[sel]).float(), b["fast_tgt"][sel], reduction="sum") / n_fast
        ctx = m.expert.context(kv, b["pos"], b["read_mask"], m.lm.rope)
        # the noisy tokens run, with draws that differ between 1 and 2 processes: the action loss must not notice
        o = m.flow_terms(ctx, b, None, torch.Generator().manual_seed(len(rows) + rows[0]), tau=tau[rows], noise=noise[rows])
        out = out + o["flow_sum"] / n_flow + 0 * o["video_sum"]
        return out + m.vit_terms(feats, b, None) / 4, int(b["has_clean"].sum())

    ref = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S, video=vid).train()
    ref.uniform_video = True
    with torch.no_grad():
        ref.video.time_proj[-1].weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(9))
    ref.lm.word_table.requires_grad_(False)
    loss(ref, [0, 1, 2, 3])[0].backward()
    sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=S, video=vid)
    sh = MG.Shards(sk, None, None, dist, "fp32")
    sh.load_full(sk, ref.state_dict() if dist.main else None)
    sk.train()
    sk.uniform_video = True
    sk.lm.word_table.requires_grad_(False)
    t0 = time.time()
    lo, n_clean = loss(sk, [2 * dist.rank, 2 * dist.rank + 1])
    lo.backward()
    opt = MG.optimizer({"all": [q for q in sk.parameters() if q.requires_grad]})
    for grp in opt.param_groups:
        grp["lr"] = 1.0                          # finish_grads drops the gradients of a group at rate 0
    sh.finish_grads(opt)
    got = sh.full({k: q.grad for k, q in sk.named_parameters() if q.grad is not None})
    cleans = [None] * dist.world
    torch.distributed.all_gather_object(cleans, n_clean)
    if dist.main:
        want = {k: q.grad for k, q in ref.named_parameters() if q.grad is not None}
        # A key bias's true gradient is 0 (softmax ignores a shift shared by every key): what is left is
        # round-off near 1e-10, so it is held to an absolute bound and the rest to a relative one.
        kb = [k for k in want if k.endswith("k_proj.bias")]
        worst = max((float((got[k] - want[k]).abs().max() / (want[k].abs().max() + 1e-12)), k) for k in want if k not in kb)
        key_bias = max([float((got[k] - want[k]).abs().max()) for k in kb] or [0.0])
        print(json.dumps(dict(same_keys=set(got) == set(want), worst=worst, key_bias=key_bias, clean_rows=cleans,
                              parts=sorted({k.split(".")[0] for k in want}), step_seconds=round(time.time() - t0, 1),
                              vision_sharded=sum(MG.is_sharded(q) for n_, q in sk.named_parameters()
                                                 if n_.startswith("vision")))), flush=True)
    dist.close()


def test_latent_fsdp():
    """The actions read the clean latent (--action-latent) in a 2-process FSDP step where only one
    process has latents, with the noisy tokens running on both: it finishes, and every gradient is
    the one-process gradient although the video draws differ (the action loss does not see them)."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "latent"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:] + p.stdout[-300:]
    r = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    assert r["same_keys"] and r["worst"][0] < 1e-4 and r["key_bias"] < 1e-8, r
    assert r["clean_rows"] == [2, 0] and {"expert", "video"} <= set(r["parts"]), r
    return r


def test_wrist_run():
    """train.py --smoke --recipe v2 --wrist 1 with the v2 loader (DROID's smoke store has a wrist
    sidecar, the others none) on 2 processes against 1: it runs, and the terms the noise never
    reaches agree at every step."""
    import test_v2 as T
    ids = ("mg-wrist-one", "mg-wrist-two")
    fresh(*ids)
    smoke_data.make_v2_root(DATA)
    base = ["--steps", "4", "--val-every", "2", "--wrist", "1", "--text-ratio", "0.25"]
    out1 = T._v2_loader_run(base, ids[0])
    out2 = T._v2_loader_run(base, ids[1], gpus=2)
    assert "wrist camera: on" in out1 and "wrist camera: on" in out2
    rows = lambda r: [json.loads(x) for x in open(PAGE / "runs" / r / "metrics.jsonl") if '"loss"' in x and '"step"' in x]
    one, two = rows(ids[0]), rows(ids[1])
    one = [r for r in one if "fast" in r.get("loss", {})]
    two = [r for r in two if "fast" in r.get("loss", {})]
    assert len(one) == len(two) == 4, (len(one), len(two))
    for r1, r2 in zip(one, two):
        assert ("text" in r1["loss"]) == ("text" in r2["loss"]) == (r1["step"] % 4 == 0)      # --text-ratio 0.25, pinned in base (the launch uses 0.125)
        for k in ("fast", "vit", "value", *(["text"] if "text" in r1["loss"] else [])):
            assert abs(r1["loss"][k] - r2["loss"][k]) <= 2e-4, (r1["step"], k, r1["loss"], r2["loss"])
    return dict(step4_one=one[-1]["loss"], step4_two=two[-1]["loss"])


# ---------- training runs ----------
def test_launcher_waits_for_the_save():
    """relaunch gives the processes 600 s after a SIGTERM (torch's launcher: 30 s, less than a 4B save takes),
    unless the environment names another time."""
    from unittest import mock
    import multigpu as MG
    key = "TORCH_ELASTIC_SHUTDOWN_TIMEOUT"
    for given, want in ((None, "600"), ("60", "60")):
        env = {k: v for k, v in os.environ.items() if k not in (key, "LOCAL_RANK")} | ({key: given} if given else {})
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(os, "execv") as ex:
            MG.relaunch(2, "train.py", ["--smoke"])
            assert ex.called and os.environ[key] == want
            ex.reset_mock()
            MG.relaunch(1, "train.py", [])
            assert not ex.called


def test_stop_from_outside():
    """A SIGTERM to the launcher, with data workers running, as from a machine that is taken away: torch passes it to every
    process of the job, the workers too; the run ends its step, saves and says so, and a resume gives the steps of a
    run without the stop."""
    import signal
    ids = ("mg-term", "mg-term-straight")
    fresh(*ids)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "40", "--val-every", "0", "--gpus", "2",
            "--workers", "2", "--log-every", "1"]
    cmd = [sys.executable, "-u", str(HERE / "train.py")] + base + ["--run-id", ids[0]]
    p = subprocess.Popen(cmd, cwd=V.REPO, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    for line in p.stdout:
        out.append(line)
        if line.startswith("step      5 |"):
            p.send_signal(signal.SIGTERM)          # relaunch replaced the process: this is torch's launcher
    p.wait()
    out = "".join(out)
    at = torch.load(OUT / ids[0] / "ckpt" / "sharded" / "meta.pt", weights_only=False)["step"]
    assert 5 <= at < 40 and f"stopping at step {at} (signal 15)" in out and "killed by signal" not in out, out[-4000:]
    assert f"resumed from step {at} (2 GPUs)" in run(base + ["--run-id", ids[0]])
    run(base + ["--run-id", ids[1]])
    a, b = metrics(ids[0]), metrics(ids[1])
    assert len(b) == 40 and all(a[s] == b[s] for s in b), [s for s in b if a.get(s) != b[s]]
    return dict(stopped_at=at)


def test_bf16_validation():
    """Weights in bf16, as on the GPUs, with validation on: every other test here keeps fp32, and the copycat report once
    ran outside autocast, which stopped such a run at its first validation."""
    fresh("mg-bf16")
    out = run(["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "2", "--quality-start", "1", "--val-every", "1",
               "--precision", "bf16", "--gpus", "2", "--run-id", "mg-bf16"])
    assert "[val 0] v2:" in out and "copycat" in out and "[val 2] v2:" in out, out[-3000:]
    m = metrics("mg-bf16")
    assert all(np.isfinite(v) for r in m.values() for d in r.values() for v in d.values()), m
    # the v2 loader, whose video targets are encoded in the step and in the reports, with the wrist camera
    import test_v2 as T
    fresh("mg-bf16-loader")
    smoke_data.make_v2_root(DATA)
    out = T._v2_loader_run(["--steps", "2", "--val-every", "1", "--precision", "bf16", "--wrist", "1"], "mg-bf16-loader", gpus=2)
    assert out.count("| copycat {") == 3 and out.count("| views {") == 3, out[-3000:]
    # the encoder keeps its own precision inside the model's autocast
    import video_encoder as VE
    x = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (3, 256, 256, 3), np.uint8))
    enc = VE.VideoEncoder("tiny", "cpu")
    with torch.autocast("cpu", torch.bfloat16):
        inside = enc(x)
    assert torch.equal(inside, enc(x))


def test_bad_gradient_and_older_checkpoints():
    """One NaN in one process's gradient: every process leaves the step out (the shards stay finite and the run goes on
    with finite losses); too many in a row stop every process and leave the checkpoint alone. --keep-ckpts 2 keeps the
    one before, whole, and a run goes on from it once it is renamed."""
    import train as T
    fresh("mg-bad")
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "6", "--val-every", "0", "--cooldown-frac", "0",
            "--gpus", "2", "--run-id", "mg-bad", "--keep-ckpts", "2"]
    ck = OUT / "mg-bad" / "ckpt"
    states = lambda d: [torch.load(p, weights_only=False) for p in sorted(d.glob("rank*.pt"))]
    ENV["OPI_TEST_BAD_STEPS"] = "2"
    try:
        out = run(base + ["--stop-at", "2"])
        assert "WARNING step 2: the gradient is not finite" in out
        run(base + ["--stop-at", "4"])
        assert sorted(p.name for p in ck.iterdir()) == ["sharded", "sharded-step0000002"], list(ck.iterdir())
        for d, step in ((ck / "sharded", 4), (ck / "sharded-step0000002", 2)):
            s = states(d)
            assert len(s) == 2 and all(x["step"] == step and T.all_finite([x["model"], x["opt"], x["ema"]]) for x in s)
            assert max(float(v["step"]) for v in s[0]["opt"]["state"].values()) == step - 1
        ENV["OPI_TEST_BAD_STEPS"] = "5,6"
        cmd = [sys.executable, str(HERE / "train.py")] + base + ["--max-bad-steps", "2"]
        p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True)
        assert p.returncode != 0 and "2 steps in a row without a finite gradient" in p.stderr, p.stderr[-3000:]
        assert torch.load(ck / "sharded" / "meta.pt", weights_only=False)["step"] == 4 and not (OUT / "mg-bad" / "final.pt").exists()
    finally:
        del ENV["OPI_TEST_BAD_STEPS"]
    whole = metrics("mg-bad")
    shutil.rmtree(ck / "sharded")
    (ck / "sharded-step0000002").rename(ck / "sharded")
    out = run(base)
    assert "resumed from step 2 (2 GPUs)" in out and (OUT / "mg-bad" / "final.pt").exists()
    again = metrics("mg-bad")
    assert whole[3] == again[3] and whole[4] == again[4], (whole, again)
    # the last save repeats the step of one before it: that one is not kept twice
    assert len([p for p in ck.iterdir() if p.name.startswith("sharded")]) <= 2


def test_run_and_resume():
    import sim_server as SS
    ids = ("mg-one", "mg-straight", "mg-resumed")
    fresh(*ids)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "6", "--quality-start", "2",
            "--val-every", "3", "--text-ratio", "0.25", "--weights-every", "4"]      # as checked on 25 Dec; the launch uses 0.125
    t0 = time.time()
    run(base + ["--run-id", ids[0]])
    t1 = time.time()
    run(base + ["--run-id", ids[1], "--gpus", "2"])
    t2 = time.time()
    run(base + ["--run-id", ids[2], "--gpus", "2", "--stop-at", "3"])
    shards = sorted(p.name for p in (OUT / ids[2] / "ckpt" / "sharded").iterdir())
    assert shards == ["meta.pt", "rank000.pt", "rank001.pt"], shards
    r0 = torch.load(OUT / ids[2] / "ckpt" / "sharded" / "rank000.pt", weights_only=False)
    r1 = torch.load(OUT / ids[2] / "ckpt" / "sharded" / "rank001.pt", weights_only=False)
    # the self-flow teacher ("ema", as in latest.pt) and the evaluation EMA ("eval_ema") are kept apart
    assert {"ema", "eval_ema", "model", "opt", "v2", "gen", "vgen"} <= set(r0), sorted(r0)
    assert all(k.startswith(("expert.", "video.")) for k in r0["ema"]), list(r0["ema"])[:3]
    assert "shadow" in r0["eval_ema"] and not any(k.startswith("lm.hf.model.embed") for k in r0["eval_ema"]["shadow"])
    assert len(r1["model"]) < len(r0["model"])       # the word table is in rank 0's file only
    del r0, r1
    out = run(base + ["--run-id", ids[2], "--gpus", "2"])
    assert "resumed from step 3 (2 GPUs)" in out, out[-2000:]
    one, a, b = metrics(ids[0]), metrics(ids[1]), metrics(ids[2])
    for s in range(1, 7):
        assert a[s] == b[s], (s, a[s], b[s])
    # step 1: the terms that draw no noise equal the one-GPU run's (each GPU draws its own flow noise)
    # (a step may have no reasoning text: instruction dropout drops it with the instruction)
    assert set(one[1]["loss"]) == set(a[1]["loss"]), (one[1]["loss"], a[1]["loss"])
    for k in ("fast", "vit", "reason", "value", "text"):
        if k in one[1]["loss"]:
            assert abs(one[1]["loss"][k] - a[1]["loss"][k]) <= 2e-4, (k, one[1]["loss"], a[1]["loss"])
    for k in ("text", "fast", "reason", "value"):
        assert abs(one[3]["val"][k] - a[3]["val"][k]) <= 2e-3, (k, one[3]["val"], a[3]["val"])
    dropped = lambda r: {x["step"]: x["instruction_dropped"] for x in map(json.loads, open(PAGE / "runs" / r / "metrics.jsonl"))
                         if "instruction_dropped" in x}
    d1, d2 = dropped(ids[0]), dropped(ids[1])
    assert d1 == d2 and len(d1) == 6 and any(d1.values()), (d1, d2)      # the whole step's share, on 1 GPU and 2
    # the two last checkpoints: every weight, moment, EMA and random stream the same (compare_ckpts.py); two steps are not
    import compare_ckpts as CC
    ck = lambda r: OUT / r / "ckpt" / "sharded"
    r = CC.compare(ck(ids[1]), ck(ids[2]), 2)
    assert r["same"] and r["files"] == 2 and {"model", "opt", "ema", "eval_ema", "v2", "gen", "vgen", "torch_rng"} <= set(r["parts"]), r
    run(base + ["--run-id", ids[2], "--gpus", "2", "--steps", "7"])
    r = CC.compare(ck(ids[1]), ck(ids[2]), 2)
    assert not r["same"] and r["parts"]["model"]["different"] and r["parts"]["opt"]["different"], r
    fresh(ids[2])
    run(base + ["--run-id", ids[2], "--gpus", "2", "--ckpt-at", "3", "--stop-at", "4", "--keep-ckpts", "2"])      # --ckpt-at
    assert sorted(p.name for p in (OUT / ids[2] / "ckpt").iterdir()) == ["sharded", "sharded-step0000003"]
    run(base + ["--run-id", ids[2], "--gpus", "2"])
    f1 = torch.load(OUT / ids[0] / "final.pt", weights_only=False)
    fa = torch.load(OUT / ids[1] / "final.pt", weights_only=False)
    fb = torch.load(OUT / ids[2] / "final.pt", weights_only=False)
    assert set(fa) == set(f1) and {"ema", "ema_info"} <= set(fa), (sorted(fa), sorted(f1))
    assert set(fa["model"]) == set(f1["model"]) and set(fa["ema"]) == set(f1["ema"])
    assert all(fa["model"][k].shape == f1["model"][k].shape and fa["model"][k].dtype == f1["model"][k].dtype
               for k in f1["model"])
    assert all(torch.equal(fa["model"][k], fb["model"][k]) for k in fa["model"])
    assert all(torch.equal(fa["ema"][k], fb["ema"][k]) for k in fa["ema"])
    assert fa["ema_info"] == f1["ema_info"], (fa["ema_info"], f1["ema_info"])
    for ema in (False, True):
        m, info = SS.load_model(argparse.Namespace(random=None, ckpt=str(OUT / ids[1] / "final.pt"), ema=ema, tiny=False))
        want = fa["ema"] if ema else fa["model"]
        sd = m.state_dict()
        assert all(torch.equal(sd[k], want[k].to(sd[k].dtype)) for k in want), ema
    # --weights-every: gathered whole, the same after a resume, and in a one-GPU file's layout
    w1, wa, wb = (torch.load(OUT / r / "weights" / "step0000004.pt", weights_only=False) for r in ids)
    for part in ("model", "ema"):
        assert {k: (v.shape, v.dtype) for k, v in wa[part].items()} == {k: (v.shape, v.dtype) for k, v in w1[part].items()}, part
        assert all(torch.equal(wa[part][k], wb[part][k]) for k in wa[part]), part
    assert wa["step"] == 4 and wa["ema_info"] == w1["ema_info"]
    checked = _check_final(OUT / ids[1])
    return dict(check_final=checked, seconds_one=round(t1 - t0, 1), seconds_two=round(t2 - t1, 1), step1_one=one[1]["loss"],
                step1_two=a[1]["loss"], step6_two=a[6]["loss"], ema_info=fa["ema_info"])


def test_speed_paths():
    """The step as the launch runs it, on 2 processes: the quality token off, so the value expert reads the policy's LM pass
    (v2.Trainer.one_lm_pass) and no advantage is kept, and with --fuse 1 --fuse-vision 1 the compiled layers under FSDP2.
    Step 1's noise-free losses are the one-process run's; the compiled run's losses are the plain run's at every step; a
    stop and a resume with the compiled layers give the run without the stop, bit for bit."""
    ids = ("mg-fast-one", "mg-fast-plain", "mg-fast-fused", "mg-fast-resumed")
    fresh(*ids)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "4",      # the recipe's own --quality-start and --fail-policy
            "--val-every", "2", "--text-ratio", "0.5"]
    fused = ["--gpus", "2", "--fuse", "1", "--fuse-vision", "1"]
    run(base + ["--run-id", ids[0]])
    run(base + ["--run-id", ids[1], "--gpus", "2"])
    out = run(base + ["--run-id", ids[2], *fused])
    assert "the experts' layer and SigLIP's layer" in out and "value expert reads the policy's LM pass" in out, out[-2000:]
    run(base + ["--run-id", ids[3], *fused, "--stop-at", "2"])
    run(base + ["--run-id", ids[3], *fused])
    one, plain, fast, again = (metrics(r) for r in ids)
    for k in ("fast", "vit", "reason", "value", "text"):
        if k in one[1]["loss"]:
            assert abs(one[1]["loss"][k] - plain[1]["loss"][k]) <= 2e-4, (k, one[1], plain[1])
    worst = 0.0
    for s in range(1, 5):
        assert fast[s] == again[s], (s, fast[s], again[s])
        assert set(fast[s]["loss"]) == set(plain[s]["loss"])
        worst = max(worst, *(abs(fast[s]["loss"][k] - plain[s]["loss"][k]) for k in plain[s]["loss"]))
    assert worst <= 2e-3, (worst, plain, fast)
    import compare_ckpts as CC
    ck = lambda r: OUT / r / "ckpt" / "sharded"
    assert CC.compare(ck(ids[2]), ck(ids[3]), 2)["same"]
    v2 = torch.load(ck(ids[2]) / "rank000.pt", weights_only=False)["v2"]
    assert v2["buffer"] == {}, {k: len(v) for k, v in v2["buffer"].items()}
    return dict(worst_fused_against_plain=worst, step4=fast[4]["loss"])


def test_fp8_fsdp():
    """--fp8-lm 1 under FSDP2 with the compiled, recomputed layers (--gpus 2 --fuse 1), on the CPU through
    OPI_TEST_FP8_CPU=1: the losses stay within 5% of the bf16 run's at every step; a stop and a resume give the run
    without the stop bit for bit (the scales come from the tensors, so the second forward pass computes the same); the
    shards hold no float8 tensor, and the same keys, shapes and dtypes as the run without FP8."""
    ids = ("mg-fp8-off", "mg-fp8-on", "mg-fp8-resumed")
    fresh(*ids)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "4", "--val-every", "2", "--text-ratio", "0.5",
            "--gpus", "2", "--fuse", "1"]
    fp8 = dict(OPI_TEST_FP8_CPU="1")
    run(base + ["--run-id", ids[0]])
    out = run(base + ["--run-id", ids[1], "--fp8-lm", "1"], **fp8)
    assert out.count("FP8: the LM's") >= 1, out[-2000:]
    run(base + ["--run-id", ids[2], "--fp8-lm", "1", "--stop-at", "2"], **fp8)
    run(base + ["--run-id", ids[2], "--fp8-lm", "1"], **fp8)
    off, on, again = (metrics(r) for r in ids)
    worst = 0.0
    for s_ in range(1, 5):
        assert on[s_] == again[s_], (s_, on[s_], again[s_])
        worst = max(worst, *(abs(on[s_]["loss"][k] - off[s_]["loss"][k]) / max(abs(off[s_]["loss"][k]), 1e-3) for k in off[s_]["loss"]))
    assert worst < 0.05, (worst, off, on)
    import compare_ckpts as CC
    ck = lambda r: OUT / r / "ckpt" / "sharded"
    assert CC.compare(ck(ids[1]), ck(ids[2]), 2)["same"]
    f8 = {torch.float8_e4m3fn, torch.float8_e5m2}
    for rank in ("rank000.pt", "rank001.pt"):
        ta, tb = ({k: (v.dtype, tuple(v.shape)) for k, v in CC.leaves(torch.load(ck(r) / rank, map_location="cpu", weights_only=False))
                   if torch.is_tensor(v)} for r in (ids[0], ids[1]))
        assert ta == tb and len(tb) > 100 and not any(d in f8 for d, _ in tb.values()), rank
    return dict(worst_fp8_against_bf16=worst, step4=on[4]["loss"])


def _check_final(run):
    """check_final.py passes a good final.pt (against the shards, a copy, the model) and names what is wrong with a bad one."""
    import check_final as C
    import tempfile
    good = C.check(run / "final.pt", run / "ckpt" / "sharded", build=True)
    assert not good["problems"] and len(good["checks"]) == 3 and good["ema_equal_to_model"] < good["tensors"]["ema"], good["problems"][:5]
    ck = torch.load(run / "final.pt", weights_only=False)
    big = max((k for k in ck["ema"] if "expert" in k), key=lambda k: ck["ema"][k].numel())
    def nan(c): c["model"][big].view(-1)[-1] = float("nan")
    def swap(c): c["ema"][big] = c["ema"][big].flip(0)
    def lose(c): del c["model"][big]
    with tempfile.TemporaryDirectory() as tmp:
        for what, needs in ((nan, "not finite"), (swap, "not what the GPUs held"), (lose, "only in the shards")):
            c = dict(ck, model={k: v.clone() for k, v in ck["model"].items()}, ema={k: v.clone() for k, v in ck["ema"].items()})
            what(c)
            torch.save(c, Path(tmp) / "bad.pt")
            r = C.check(Path(tmp) / "bad.pt", run / "ckpt" / "sharded", against=good)
            assert any(needs in x and big in x for x in r["problems"]) and any("differs from the checked" in x for x in r["problems"]), (what, r["problems"][:5])
    return {k: good[k] for k in ("tensors", "zero", "ema_equal_to_model")}


def test_video_all():
    """The v2 loader's video targets on 2 processes against 1: each process encodes its own slice's
    frames (no collective inside the encoder), the counts of video tokens are summed over the step,
    and the terms the noise never reaches agree."""
    import test_v2 as T
    ids = ("mg-vall-one", "mg-vall-two")
    fresh(*ids)
    base = ["--steps", "4", "--val-every", "2", "--text-ratio", "0.25"]
    out1 = T._v2_loader_run(base, ids[0])
    out2 = T._v2_loader_run(base + ["--source-losses", "2"], ids[1], gpus=2)
    by = [json.loads(x)["by_source"] for x in open(PAGE / "runs" / ids[1] / "metrics.jsonl") if "by_source" in x]
    assert len(by) == 2 and out2.count("[source 4]") == len(by[1]) > 1, by           # every GPU's samples, once
    batch = json.loads((PAGE / "runs" / ids[1] / "run.json").read_text())["batch_size"]
    assert all(sum(d["n"] for d in x.values()) == 2 * batch for x in by), (batch, by)
    assert "as frames, encoded in each step" in out1 and "as frames, encoded in each step" in out2
    rows = lambda r: [json.loads(x) for x in open(PAGE / "runs" / r / "metrics.jsonl") if "video_share" in x]
    one, two = rows(ids[0]), rows(ids[1])
    assert [r["video_share"] for r in one] == [r["video_share"] for r in two], ([r["video_share"] for r in one],
                                                                             [r["video_share"] for r in two])
    for r1, r2 in zip(one, two):
        assert ("text" in r1["loss"]) == ("text" in r2["loss"]) == (r1["step"] % 4 == 0)      # --text-ratio 0.25, pinned in base (the launch uses 0.125)
        for k in ("fast", "vit", "value", *(["text"] if "text" in r1["loss"] else [])):
            assert abs(r1["loss"][k] - r2["loss"][k]) <= 2e-4, (r1["step"], k, r1["loss"], r2["loss"])
    assert any("video" in r["loss"] for r in two)
    m1, m2 = metrics(ids[0]), metrics(ids[1])
    for k in ("text", "fast", "value"):
        assert abs(m1[2]["val"][k] - m2[2]["val"][k]) <= 2e-3, (k, m1[2]["val"], m2[2]["val"])
    return dict(video_share=[r["video_share"] for r in two], step4_one=one[-1]["loss"], step4_two=two[-1]["loss"])


def test_overfit():
    """20 steps on 4 fixed samples, 1 process and 2. The terms the flow noise never reaches (FAST, the
    ViT head and image-text; knowledge insulation keeps the expert's gradient out of the backbone)
    equal the one-GPU run's at every step and fall, and so does the total. The flow loss on 4 samples
    is dominated by each step's fresh noise and times for this short a run, on one GPU too: reported,
    not checked."""
    import sim_server as SS
    ids = ("mg-overfit-one", "mg-overfit")
    fresh(*ids)
    base = ["--smoke", "--stage", "2b", "--lm", LM, "--init", "none", "--overfit", "4", "--steps", "20", "--lr-new", "1e-3"]
    run(base + ["--run-id", ids[0]])
    run(base + ["--run-id", ids[1], "--gpus", "2"])
    one, m = metrics(ids[0]), metrics(ids[1])
    keys = ("fast", "vit", "text")
    for s in range(1, 21):
        for k in keys:
            assert abs(one[s]["loss"][k] - m[s]["loss"][k]) <= 1e-3, (s, k, one[s]["loss"], m[s]["loss"])
    total = lambda s: sum(m[s]["loss"][k] for k in ("flow", "fast", "vit")) + 0.1 * m[s]["loss"]["text"]
    mean = lambda f, steps: float(np.mean([f(s) for s in steps]))
    first, last = range(1, 6), range(16, 21)
    trend = {k: (round(mean(lambda s: m[s]["loss"][k], first), 4), round(mean(lambda s: m[s]["loss"][k], last), 4))
             for k in ("flow",) + keys}
    trend["total"] = (round(mean(total, first), 4), round(mean(total, last), 4))
    for k in keys + ("total",):
        assert trend[k][1] < trend[k][0], (k, trend)
    stats = DATA / "datasets" / "bridge_jpeg" / "meta" / "stats.json"
    pol = SS.Policy(argparse.Namespace(random=None, ckpt=str(OUT / ids[1] / "final.pt"), ema=True, tiny=False, device="cpu",
                                       precision="fp32", flow_steps=3, stats=str(stats), data_root=None,
                                       center_crop=1.0))
    from loader import BridgeFrames
    s = BridgeFrames("val", root=DATA, normalise=False)[0]
    out = pol.act(s["image"], s["state"], s["instruction"], np.zeros((V.CHUNK, V.ACT_DIM), np.float32))
    assert np.isfinite(out["chunk_raw"]).all() and out["chunk_raw"].shape == (V.CHUNK, V.ACT_DIM)
    return dict(first_and_last_5_steps=trend)


TESTS = [test_rank_slice, test_rank_balance, test_balanced_run, test_uniform_video, test_gradients, test_value_clip, test_outcome_balance, test_wrist_fsdp, test_launcher_waits_for_the_save, test_stop_from_outside, test_bf16_validation,
         test_bad_gradient_and_older_checkpoints, test_run_and_resume, test_speed_paths, test_fp8_fsdp, test_video_all,
         test_wrist_run, test_latent_fsdp, test_past_fsdp, test_overfit]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-k", default=None, help="only tests whose name contains this")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        return {"gradients": worker_gradients, "value_clip": worker_value_clip, "balance": worker_balance, "wrist": worker_wrist,
                "latent": worker_latent, "past": worker_past}[args.worker]()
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
