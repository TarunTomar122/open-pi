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
  sort buckets   --sort-buckets: the same draws, by length, with each draw's home micro-batch; the cut is the best one
  sorted grads   the summed losses and every gradient of a --sort-buckets step are --balance-ranks', fp32 and bf16, every loss on,
                 each draw's noise fixed; negatives, outcome weights, TD links and advantages bit for bit
  fused          --fused-adamw against foreach over shards, and across a resume
  prefetch       --prefetch-fsdp and --device-prefetch: bit for bit the run without them, also over a stop and a resume
  c1 gradients   --two-backward, --sparse-last-lm and --varlen-lm in one step with every loss, sharded, fp32 and bf16; one
                 backward pass per FSDP root; a run with --two-backward, bit for bit, with a step left out
  parallel val   --parallel-val: every number of every validation bit for bit GPU 0's own, with 3 batches and with 1, in
                 bf16 and in stage 2a; the training after it is the same
  background     --async-save: the files byte for byte while training goes on; one save after the other; a full disk on one
  save           GPU stops all and leaves the checkpoint before whole. The run: stop, resume, SIGTERM, a locked folder
  all flags      every lossless speed flag at once, with weights that move
  uniform video  every sample running the video tokens (as on several GPUs) leaves the action loss
                 unchanged and gives samples without latents no video weight
  gradients      2 processes against 1 on the same batch at the same noise: every gradient of the
                 image-text loss and of the FAST and flow losses (vision encoder, LM, projector,
                 action expert) agrees; the output head is still the word table
  flow draws     --flow-draws 4 --tau-strata 1 with every speed flag: the sorted step's gradients again, and every loss but the flow and video
                 ones is that of --flow-draws 1 at every step; stopped and resumed, and taken up at a resume
  value clip     the value expert's own clip (--value-clip) over shards on 2 processes: the norms and
                 clipped gradients of the one-process clip_with_value, in split and joint modes
  value parts    the value loss by where its target comes from (value_direct_*, value_boot_*): the sums over 2 processes are those of all
                 rows on 1, for v2.value_loss itself and in the log of train.py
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
  wrist          (V2.md, section 5e) sharded steps where the processes' rows have different numbers of wrist
                 views (WRIST_ROWS: one against none, two against one, two and one against none, none
                 against two): each finishes (one vision call on every process, so no FSDP unit waits for
                 ever) and every gradient equals the one-process gradient of the 4 rows; train.py --wrist 1
                 with the v2 loader on 2 processes against 1, one-arm stores and then two-arm ones too: the
                 noise-free terms agree at every step
  latent         (V2.md, section 5g) a sharded step where only process 0 has clean current-frame latents
                 for the actions to read: it finishes and gives the one-process gradients
  lopsided       a sharded step in which one process has only value-only failures and the other no value data: it finishes, with the
                 one-process gradients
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


def run(args):
    cmd = [sys.executable, str(HERE / "train.py")] + [str(a) for a in args]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True)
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


class _Sizes:
    """A stand-in for v2.DrawCosts: made-up costs and lengths by index."""

    def __init__(self, size):
        self.size = size

    def both(self, draws):
        return tuple(np.array([self.size[d[0]] + k for d in draws], np.float64) for k in (30.0, 0.0))

    def __call__(self, draws):
        return self.both(draws)[0]


def test_sort_buckets():
    """--sort-buckets (batches.SortBuckets), the sampler alone: every step holds exactly RankSlice's draws, a TD pair stays
    together and in order, a GPU's rows lie under the cap; each draw's home is its place in the same command without the flag
    (with and without --balance-ranks), and two pairs that would lie linked there stay linked; less padding and shares about
    as even as --balance-ranks'; the cut is the best one (against every cut); a second pass and a resume give the same."""
    import itertools
    import v2 as W
    from batches import RankBalance, RankSlice, SortBuckets, equal_runs
    take = lambda it, n: [next(it) for _ in range(n)]
    partner = lambda i: i + 1 if i % 3 else -1
    steps, out = 6, {}
    size = np.random.default_rng(1).choice([330.0, 590.0, 850.0], 6000, p=[0.45, 0.35, 0.2]) + np.arange(6000) % 90
    cost = _Sizes(size)
    make = lambda start: W.PairedNumbered(np.arange(6000), 3, partner, start)
    for world, per, balance in ((2, 16, True), (4, 64, False), (8, 256, True), (8, 256, False)):
        n = per // world
        go = lambda start, k, **kw: [[next(it) for it in its] for its in [[iter(SortBuckets(make(start), per, r, world, cost, partner, balance, **kw)) for r in range(world)]]
                                     for _ in range(k)]
        new = go(0, steps)
        plain = [iter(RankBalance(make(0), per, r, world, cost) if balance else RankSlice(make(0), per, r, world)) for r in range(world)]
        stats = []
        for b in new:
            home = [take(it, n) for it in plain]
            assert sorted((k[:2] for part in b for k in part), key=lambda d: d[1]) == sorted(sum(home, []), key=lambda d: d[1])
            for part in b:
                assert len(part) % 2 == 0 and 0 < len(part) <= 1.5 * n                          # --sort-buckets-cap's default
                assert all(home[p][at] == (i, k) for i, k, p, at in part)                      # home: the run without the flag
                for (i, k, p, at), (j, k2, p2, at2) in zip(part[::2], part[1::2]):
                    assert k % 2 == 0 and (k2, p2, at2) == (k + 1, p, at + 1) and (partner(i) < 0 or j == partner(i)), part
            fill = lambda ps: sum(size[d[0]] for p in ps for d in p) / sum(len(p) * max(size[d[0]] for d in p) for p in ps)
            load = [cost(p).sum() + SortBuckets.GRID * len(p) * max(size[d[0]] for d in p) + SortBuckets.ROW * len(p) for p in b]
            stats.append((fill(home), fill(b), max(load) / np.mean(load), min(map(len, b)), max(map(len, b))))
        assert go(0, steps) == new and go(2 * per, steps - 2) == new[2:]
        # --sort-buckets-cap: the same draws under every cap, a cap that is never reached changes nothing, 1 gives even shares
        draws = lambda b: sorted(k for part in b for k in part)
        caps = {c: go(0, steps, most=c) for c in (1.0, 1.25, 2.0, 8.0)}
        for c, got in caps.items():
            assert [draws(b) for b in got] == [draws(b) for b in new] and max(len(p) for b in got for p in b) <= c * n, (c, world)
        assert {len(p) for b in caps[1.0] for p in b} == {n}
        for b, c in zip(new, caps[8.0]):
            assert b == c or max(map(len, c)) > 1.5 * n
        # forced (OPI_TEST_FULL_BUCKET=1): one GPU holds as many of the longest rows as the cap allows, in every step
        for b, full in zip(new, go(0, steps, forced=True)):
            last = [size[k[0]] for k in full[-1]]
            assert draws(full) == draws(b) and 1.5 * n - 2 <= len(last) <= 1.5 * n and all(map(len, full)), (len(last), n)
            rest = [size[k[0]] for p in full[:-1] for k in p]
            assert max(last) >= max(rest) and np.mean(last) > np.mean(rest) + 50, (max(last), max(rest), np.mean(last), np.mean(rest))
        m = np.mean(stats, 0)
        out[f"{world} GPUs, {per}{', balanced' if balance else ''}"] = [round(float(x), 3) for x in m[:3]] + [min(s[3] for s in stats), max(s[4] for s in stats)]
        assert m[1] > m[0] and (world < 8 or m[1] > m[0] + 0.15 and m[2] < 1.05 and max(s[4] for s in stats) > min(s[3] for s in stats)), out
    # the cut: no other one has a cheaper dearest run
    g = np.random.default_rng(0)
    for _ in range(40):
        k, w = int(g.integers(4, 9)), int(g.integers(2, 5))
        c, l, r = g.uniform(1, 9, k), np.sort(g.uniform(1, 9, k)), g.choice([2, 4], k)
        run_cost = lambda i, j: np.inf if r[i:j].sum() > 12 else c[i:j].sum() + r[i:j].sum() * (0.35 * l[j - 1] + 2)
        worst = lambda at: max(run_cost(i, j) for i, j in zip(at, at[1:]))
        best = min(worst((0, *x, k)) for x in itertools.combinations(range(1, k), w - 1))
        if not np.isfinite(best):
            continue
        at = equal_runs(c, l, r, w, 0.35, 2, 12)
        assert len(at) == w + 1 and at[0] == 0 and at[-1] == k and abs(worst(at) - best) < 1e-9, (at, worst(at), best)
    # pairs that follow each other in an episode, side by side at home: collate links them there, so they stay side by side
    chain = [(10, 0), (11, 1), (12, 2), (13, 3), (40, 4), (41, 5), (50, 6), (51, 7)]
    sb = SortBuckets(iter(chain), 8, 0, 2, _Sizes(np.arange(100.0)), lambda i: i + 1, balance=False)
    (a, b), *_ = sb.shares(chain)
    assert (a, b) == ([0, 1, 2, 3], [4, 5, 6, 7]), (a, b)
    # the same pairs on a pruned step (--frame-importance): the first draws carry numbers of Pruned's second range, N + i, whose frame
    # is snap[i]. The pairs at 10 and 12 follow each other there too, whatever the lengths say
    snap = np.arange(100)
    snap[[7, 30]] = 10, 12
    src = W.Pruned(type("Src", (), dict(__len__=lambda s: 100, partner=lambda s, i: i + 1))(), snap)
    drawn = [(107, 0), (11, 1), (130, 2), (13, 3), (140, 4), (41, 5), (150, 6), (51, 7)]
    assert [src.base(i) for i, _ in drawn] == [i for i, _ in chain]
    far = np.zeros(200)
    far[[107, 11, 140, 41]] = 100.0                         # by length alone the two pairs would go to different GPUs
    links = {}
    for name, base in (("by the frame", src.base), ("by the draw's number", None)):
        (a, b), *_ = SortBuckets(iter(drawn), 8, 0, 2, _Sizes(far), src.partner, base=base).shares(drawn)
        links[name] = any({0, 1, 2, 3} <= set(p) for p in (a, b))
    assert links == {"by the frame": True, "by the draw's number": False}, links
    # linked pairs that do not fit under a tight cap: that step takes the lowest cap they fit, on every GPU alike
    tight = [(i, k) for k, i in enumerate((10, 11, 12, 13, 50, 51, 20, 21, 22, 23, 60, 61))]
    (a, b), *_ = SortBuckets(iter(tight), 12, 0, 2, _Sizes(np.where(np.arange(100) < 40, 100.0, 1.0)), lambda i: i + 1, most=1.0).shares(tight)
    assert sorted(a + b) == list(range(12)) and max(len(a), len(b)) == 8 and all(any(set(x) <= set(p) for p in (a, b)) for x in ((0, 1, 2, 3), (6, 7, 8, 9))), (a, b)
    _raises(ValueError, lambda: SortBuckets(iter(tight), 12, 0, 2, most=0.9))
    import train as T
    v2 = ["--stage", "2b", "--init", "none", "--recipe", "v2", "--batch", "256", "--gpus", "8"]
    assert T.parse_args(v2 + ["--micro-batch", "32", "--sort-buckets", "1"]).sort_buckets
    for bad in (["--micro-batch", "16"], ["--micro-batch", "32", "--gpus", "1"], ["--micro-batch", "32", "--overfit", "16"]):
        p = subprocess.run([sys.executable, str(HERE / "train.py"), *v2, *bad, "--sort-buckets", "1"], cwd=V.REPO, env=ENV, capture_output=True, text=True)
        assert p.returncode == 2 and "--sort-buckets" in p.stderr, (bad, p.stderr[-500:])
    return {"tokens per slot without, with; slowest over mean; rows": out}


def _raises(kind, f):
    try:
        f()
    except kind:
        return
    raise AssertionError(f"no {kind.__name__}")


def _mixed_source():
    """Every kind of v2 source at once, as test_v2.test_draw_costs builds it: Bridge with cached latents, stores with frames, with
    and without wrist views, one and more robots, reasoning, sources without actions for the policy."""
    import contextlib
    import io
    import test_v2 as T
    import v2 as W
    from unittest import mock
    sys.path.insert(0, str(smoke_data.V2_DATA))
    import test_v2_fixes as TF
    import v2_frames as F
    from common import Paths
    from latents import LatentCache
    args = argparse.Namespace(data_root=str(DATA), video_all=1, reasoning=0, video_augment=1, wrist=1)
    with mock.patch.dict(os.environ, {"OPI_V2_LABELS": "off", "OPI_V2_FAILURES": "off", **T.NO_FILTERS}), contextlib.redirect_stdout(io.StringIO()):
        mix = F.build_mix("train", args, fast=T.source(fps=5).fast, augment=None, latents=LatentCache(paths=Paths(DATA)))
    sets = dict(zip(mix.names, mix.sets))
    texts = ["Pick up the red block.", "Put the cup on the plate."]
    sets["droid+reason"] = F.ReasonView(sets["droid"], [r for k in range(5) for r in TF.reason_rows({k: 30}, 4, 2, texts[k % 2])])
    mix = F.V2Mix(sets, {n: 1.0 for n in sets})
    return W.Pruned(mix, np.arange(len(mix)))


def worker_sorted(c1=False):
    """Run under torch.distributed.run with 2 processes (test_sorted_gradients starts it): one step of 32 draws, sharded with
    FSDP2 as train.py does it, with every loss of the launch, shared out as --balance-ranks 1 and as --sort-buckets 1 do it, and a
    third time dealt out otherwise, 16 rows a GPU, every other pair of each: with the same homes that is the same step, so what
    differs is rounding (each GPU rounds its own gradient to bf16 before the sum over the GPUs). The noise, times and token draws are each draw's own.
    full: the worst case for memory, --sort-buckets-cap's 24 rows on one GPU, the step's longest (OPI_TEST_FULL_BUCKET=1).
    c1 (test_c1_gradients): the balanced shares only, with speed patch C1's flags for the step, one by one and together."""
    import copy
    from itertools import islice
    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState as FS
    import multigpu as MG
    import test_v2 as T
    import v2 as W
    import video_encoder as VE
    from batches import RankBalance, SortBuckets
    dist = MG.Dist().start("cpu", 10)
    S = W.settings_from_args(dict(history=5, history_tokens=16, reasoning=True, value=True, quality=True, act_dim=32, pad_mask=1, action_latent=1, wrist=1))
    S = dict(S, wrist_dropout=0.3, wrong_instruction=0.15, instruction_dropout=0.1, action_negatives=0.7, fail_policy="none",
             value_fail_share=0.4, value_sim_fail_share=0.3)
    src, p, per, seed = _mixed_source(), T.prompter(), 32, 12
    data, cost = W.V2Samples(src, p, S, seed=seed), W.DrawCosts(src, S, seed, p.n_image)

    def sample(key):
        """The draw's sample, with an outcome and a domain of the draw's own: the made-up stores hold no failures."""
        ex = data[key]
        k = key[1]
        if ex["v_has"] and not ex["v_neg"]:
            ex.update(v_success=k // 2 % 3 > 0, v_orig_success=k // 2 % 3 > 0)
        ex["v_domain"] = ("real", "sim", "soar_paired")[k // 2 % 5 % 3]
        return ex
    stream = lambda: W.PairedNumbered(np.arange(len(src)), seed, src.partner)
    sorts = SortBuckets(stream(), per, dist.rank, dist.world, cost, src.partner, balance=True)
    sorts.GRID, sorts.ROW = 2.0, 0.0          # a tiny model's rows are nearly alike in cost: this makes the shares as uneven as the launch's
    n = per // dist.world
    homes = [list(islice(iter(RankBalance(stream(), per, q, dist.world, cost)), n)) for q in range(dist.world)]
    dealt = [(*k, q, at) for q, h in enumerate(homes) for at, k in enumerate(h) if (at // 2 + q) % 2 == dist.rank]
    full = SortBuckets(stream(), per, dist.rank, dist.world, cost, src.partner, balance=True, base=src.base, forced=True)
    arms = dict(balanced=homes[dist.rank], sorted=next(iter(sorts)), dealt=dealt, full=next(iter(full)))
    flags = {k: {} for k in arms}
    if c1:
        flags = {"balanced": {}, "two": dict(two=True), "sparse": dict(sparse=True), "varlen": dict(varlen=True), "all": dict(two=True, sparse=True, varlen=True)}
        arms = dict({k: arms["balanced"] for k in flags}, sorted=arms["sorted"], sorted_all=arms["sorted"])
        flags.update(sorted={}, sorted_all=flags["all"])
    # a key's home changes nothing in its sample
    for key in arms["sorted"]:
        a, b = sample(key), sample(key[:2])
        assert a.pop("home") == key[2:] and a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a), key
    terms = ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")
    enc = VE.VideoEncoder("tiny", "cpu")
    ref = T.latent_model(s=S)
    ends, final = [], FS._root_post_backward_final_callback      # which FSDP root ended a backward pass, in order

    def count(state):
        ends.append(state._state_ctx)
        return final(state)
    FS._root_post_backward_final_callback = count

    def arm(m, tr, teacher, sh, name, bf16):
        keys, on = arms[name], flags[name]
        V.FL.VARLEN[:] = ["reference"] if on.get("varlen") else []
        draws = [k[1] for k in keys]
        gen = lambda what: [torch.Generator().manual_seed(1000 * d + what) for d in draws]
        b = W.collate([sample(k) for k in keys])
        tr.balance, tr.buffer = W.OutcomeBalance(0.4, 0.3), W.AdvantageBuffer()
        tr.balance.counts.update(real=[3.0, 9.0], sim=[2.0, 11.0], soar_paired=[1.0, 7.0])
        fn = dict(fast=(b["fast_tgt"] >= 0).sum(), reason=(b["reason_tgt"] >= 0).sum(), flow=b["action_mask"].float().sum(),
                  value=b["v_has"].float().sum(), video=V.video_tokens(b))
        cnt = dict(zip(fn, dist.sum(fn.values())))
        tr.balance_step([b])
        neg = W.negatives(b, *tr.neg_args())                 # over the rows of this micro-batch: without the flag the ones used
        b = tr.ready(b)
        used = b.get("neg_ready", neg)
        negs = {draws[r]: x.numpy() for r, x in zip(used["idx"].tolist(), used["actions"])}
        inside = {draws[r]: x.numpy() for r, x in zip(neg["idx"].tolist(), neg["actions"])}
        link = {draws[r]: draws[j] for r, j in enumerate(b["v_next"].tolist()) if j >= 0}
        b = W.encode_video(dict(b, **V.host_parts(b, bool(on.get("sparse")))), enc, (m.video.lat_mean, m.video.lat_std))
        flow, vdraws = type(m).flow_terms, type(m).video_draws
        K = int(os.environ.get("OPI_TEST_DRAWS", "1"))       # test_flow_draws: K noise draws of the actions a sample, and --fast-experts 1
        noise = torch.stack([torch.randn((K, *b["actions"].shape[1:])[K == 1:], generator=g) for g in gen(1)])
        tau = torch.stack([V.S1.sample_tau(K, g) for g in gen(2)])
        tau = tau if K > 1 else tau[:, 0]

        def one_by_one(bb, _, dual=False, tau_t=None):
            rows = [vdraws(m, V._rows(bb, torch.tensor([r])), g, dual) for r, g in enumerate(gen(3))]
            return {**{k: torch.cat([x[k] for x in rows]) if torch.is_tensor(rows[0][k]) else rows[0][k] for k in rows[0]}, "host": True}
        m.flow_terms = lambda *x, **k: flow(m, *x, **k, tau=tau, noise=noise)
        m.video_draws = one_by_one
        div = dict(cnt, vit=cnt["flow"], selfflow=cnt["video"])
        summed = lambda o, ks: sum(o[k] / max(div[k[:-4]], 1) for k in ks)
        ends.clear()
        first = dict(lm_back=lambda o: summed(o, ("fast_sum", "vit_sum", "reason_sum")).backward()) if on.get("two") else {}
        with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
            o = tr.robot_loss(b, torch.Generator(), 0, video_gen=torch.Generator(), teacher=teacher, vit_text=True, **first)
            loss = summed(o, terms)
        before = len(ends)
        loss.backward()
        passes = (before, len(ends) - before, max(map(ends.count, ends)))          # roots that ended a pass in the first backward, in the second, most per root
        del m.flow_terms, m.video_draws
        opt = MG.optimizer({"all": [q for q in m.parameters() if q.requires_grad]})
        for grp in opt.param_groups:
            grp["lr"] = 1.0
        sh.finish_grads(opt)
        grads = sh.full({k: q.grad for k, q in m.named_parameters() if q.grad is not None})
        opt.zero_grad(set_to_none=True)
        sh.reshard()
        o = V.numbers(o)
        names = [k for k in terms + ("neg_n", "neg_gap_sum", "value_n", "adv_sum", "fast_correct", "reason_correct") if k in o]
        got = dist.gather((negs, inside, link, len(keys), dict(zip(names, dist.sum([float(o[k]) for k in names])))))
        merge = lambda k: {d: x for g in got for d, x in g[k].items()}
        assert dist.gather(tr.balance_scale) == [tr.balance_scale] * dist.world
        return dict(passes=dist.gather(passes), grads=grads, negs=merge(0), inside=merge(1), link=merge(2), rows=[g[3] for g in got], loss=got[0][4], scale=tr.balance_scale,
                    counts=copy.deepcopy(tr.balance.counts), buffer=copy.deepcopy(tr.buffer.data), neg_rows=int(dist.sum([int(b["v_neg"].sum())])[0]))

    def off(x, y):
        """The largest relative difference of a loss, of a weight's gradient, of the gradient as one vector. A key bias's true gradient
        is 0 (worker_wrist): what is left is rounding, held to the largest gradient of all."""
        gx, gy = x["grads"], y["grads"]
        d = {k: float((gy[k] - gx[k]).abs().max()) for k in gx}
        bias = {k for k in d if k.endswith("k_proj.bias")}
        norm = lambda gs: float(torch.stack([g.double().pow(2).sum() for g in gs]).sum().sqrt())
        return dict(loss=max((abs(x["loss"][k] - y["loss"][k]) / abs(x["loss"][k]), k) for k in terms),
                    grad=max((d[k] / (float(gx[k].abs().max()) + 1e-12), k) for k in d if k not in bias),
                    key_bias=max([d[k] for k in bias] or [0.0]) / max(float(g.abs().max()) for g in gx.values()),
                    exact=sum(torch.equal(gx[k], gy[k]) for k in gx), same_losses=x["loss"] == y["loss"],
                    whole=norm([gy[k] - gx[k] for k in gx]) / norm(gx.values()))

    res = {}
    for precision in ("fp32", "bf16"):
        m = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=S, video=V.video_settings(dict(video=True, action_latent=1)))
        m.uniform_video, m.video.clean_p, m.video.blind_p = True, 0.5, 0.5
        teacher = V.EmaTeacher(m)
        tr = W.Trainer(m, S, quality_start=10, gather=dist.gather)
        sh = MG.Shards(m, teacher, tr.ema, dist, precision)
        sh.load_full(m, ref.state_dict() if dist.main else None)
        MG.copy_module(teacher.expert, m.expert)
        MG.copy_module(teacher.video, m.video)
        MG.copy_module(tr.ema.value, m.v2.value)
        m.train()
        if "OPI_TEST_DRAWS" in os.environ:
            assert V.fast_experts(m, teacher, tr.ema) == 4
        m.lm.word_table.requires_grad_(False)
        got = {k: arm(m, tr, teacher, sh, k, precision == "bf16") for k in arms}
        if dist.main:
            if c1:
                res[precision] = {k: dict(off(got["sorted" if k.startswith("sorted") else "balanced"], x), passes=x["passes"], weights=len(x["grads"]), rows=x["rows"],
                                          losses=x["loss"], same_state=x["buffer"] == got["sorted" if k.startswith("sorted") else "balanced"]["buffer"])
                                  for k, x in got.items()}
                continue
            a, s = got["balanced"], got["sorted"]
            assert all(set(x["grads"]) == set(a["grads"]) for x in got.values())
            same = lambda x, y: x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
            res[precision] = dict(
                sorted=off(a, s), dealt=off(a, got["dealt"]), full=off(a, got["full"]), weights=len(a["grads"]),
                parts=sorted({k.split(".")[0] for k in a["grads"]}), losses=s["loss"], rows={k: x["rows"] for k, x in got.items()},
                negatives=len(a["negs"]), negatives_same=same(a["negs"], s["negs"]), negatives_inside_the_buckets_same=same(a["negs"], s["inside"]),
                links=len(a["link"]), links_same=a["link"] == s["link"], scale_same=a["scale"] == s["scale"] != 1.0, counts_same=a["counts"] == s["counts"],
                buffer_same=[k for k in a["buffer"]] == [k for k in s["buffer"]] and all(np.allclose(a["buffer"][k], s["buffer"][k], atol=1e-2 if precision == "bf16" else 1e-5)
                                                                                     for k in a["buffer"]),
                advantages=sum(map(len, a["buffer"].values())), wrong_instructions=(a["neg_rows"], s["neg_rows"]))
    if dist.main:
        print(json.dumps(res), flush=True)
    dist.close()


def _worker(name, **env):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)), "--worker", name]
    p = subprocess.run(cmd, cwd=V.REPO, env={**ENV, **env}, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    return json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])


def test_sorted_gradients():
    """--sort-buckets 1 against --balance-ranks 1 on 2 processes, one step with every loss and each draw's noise fixed: the
    GPUs hold different numbers of rows, and the summed losses and every weight's gradient are the same up to rounding, in
    fp32 and in bf16 (where the size of rounding is measured: the same rows dealt out to the two GPUs in yet another way). Bit for bit the same: the perturbed-action
    negatives with their partners, the outcome counts and their scale, the TD links, the advantages' order; drawing the partners inside
    the sorted buckets would have changed them. The wrong-instruction negatives are each draw's own."""
    smoke_data.make_v2_root(DATA)
    r = _worker("sorted")
    for precision, x in r.items():
        assert x["rows"]["balanced"][0] == x["rows"]["balanced"][1] != x["rows"]["sorted"][0] and max(x["rows"]["sorted"]) >= 1.5 * min(x["rows"]["sorted"]) and sum(x["rows"]["sorted"]) == 32, x["rows"]
        assert {"vision", "projector", "lm", "expert", "fast_head", "video", "v2", "vit_head"} & set(x["parts"]) >= {"vision", "lm", "expert", "video", "v2"}, x["parts"]
        assert all(x["losses"][k] for k in ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")), x["losses"]
        assert x["negatives"] >= 4 and x["negatives_same"] and not x["negatives_inside_the_buckets_same"], x
        assert x["links"] >= 3 and x["links_same"] and x["scale_same"] and x["counts_same"] and x["buffer_same"] and x["advantages"] > 3, x
        assert x["wrong_instructions"][0] == x["wrong_instructions"][1] > 0, x["wrong_instructions"]
        assert x["rows"]["full"] == [8, 24], x["rows"]                # the worst case for memory: the cap, 1.5 times 16, of the longest rows
    f, b = r["fp32"], r["bf16"]
    for how in ("sorted", "full"):
        assert f[how]["loss"][0] < 1e-5 and f[how]["grad"][0] < 1e-4 and max(f[how]["key_bias"], f[how]["whole"]) < 1e-5, (how, f)
    for k in ("loss", "grad", "key_bias", "whole"):
        x, y, floor = (np.atleast_1d(b[how][k])[0].astype(float) for how in ("sorted", "full", "dealt"))
        assert max(x, y) < 3 * max(floor, 1e-4), (k, x, y, floor)
    return {k: {n: x[n] for n in ("rows", "sorted", "dealt", "full", "weights", "negatives", "links", "advantages", "wrong_instructions")} for k, x in r.items()}


def test_c1_gradients():
    """--two-backward, --sparse-last-lm and --varlen-lm (its reference path) on 2 processes with FSDP2, one step with every loss of
    the launch and each draw's noise fixed, against the same step without them, on even shares and on --sort-buckets' uneven ones. Two backward passes:
    every FSDP root (SigLIP, the LM, each expert, ...) still ends exactly one, the LM's side in the first and the experts in the second;
    all seven losses and every gradient are the one pass's bit for bit, fp32 and bf16. The other two: up to rounding."""
    smoke_data.make_v2_root(DATA)
    r, out = _worker("c1"), {}
    for precision, arms in r.items():
        for k, x in arms.items():
            (one, two, most), *others = x["passes"]
            assert most == 1 and all(tuple(p) == (one, two, 1) for p in others) and (one > 0) == (k in ("two", "all", "sorted_all")) and two > 0, (k, x["passes"])
            assert one + two == sum(arms["balanced"]["passes"][0][:2]), (k, x["passes"])
            assert all(x["losses"][t] for t in ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")), (k, x["losses"])
            exact = k in ("balanced", "sorted", "two")
            assert (x["exact"] == x["weights"] and x["same_losses"] and x["same_state"]) or not exact, (precision, k, x)
            tol = (1e-5, 1e-4, 1e-5) if precision == "fp32" else (1e-2, 1e-1, 2e-2)
            assert x["loss"][0] < tol[0] and x["grad"][0] < tol[1] and max(x["key_bias"], x["whole"]) < tol[2], (precision, k, x)
            out[f"{precision}, {k}"] = dict(bit_for_bit=f"{x['exact']} of {x['weights']}", loss=x["loss"][0], grad=x["grad"][0], whole=x["whole"], passes=x["passes"][0], rows=x["rows"])
    return out


def test_two_backward_run():
    """train.py --two-backward on 2 processes against the run without it: every logged number (losses, gradient norms of each clip group,
    the losses by source), the validations, the weights, Adam's moments and the slow copies bit for bit, with image-text steps between
    and with a step that is left out because a gradient is not finite."""
    import compare_ckpts as CC
    import test_v2 as T
    ids = ("mg-two-off", "mg-two-on")
    fresh(*ids)
    smoke_data.make_v2_root(DATA)
    base = ["--steps", "5", "--val-every", "5", "--wrist", "1", "--text-ratio", "0.5", "--source-losses", "2", "--quality-start", "5", "--pack", "1", "--cooldown-frac", "0",
            "--freeze-steps", "0", "--ramp-steps", "1", "--vision-freeze-steps", "0", "--vision-ramp-steps", "1", "--lr-lm", "1e-3", "--lr-vision", "1e-3"]
    said = [T._v2_loader_run([*base, "--two-backward", str(on)], rid, gpus=2, OPI_TEST_BAD_STEPS="3") for on, rid in enumerate(ids)]
    assert "two backward passes a robot micro-batch" not in said[0] and "two backward passes a robot micro-batch" in said[1], said[1][-3000:]
    assert all(x.count("WARNING step 3: the gradient is not finite") == 1 for x in said)
    a, b = (_numbers(_val_rows(i)) for i in ids)
    assert a.keys() == b.keys() and not [k for k in a if a[k] != b[k] and a[k] == a[k]], [(k, a[k], b[k]) for k in a if a[k] != b[k]][:5]
    assert {"flow", "fast", "vit", "value", "video", "selfflow", "text"} <= {k.split("/")[4] for k in a if k.split("/")[3] == "loss"}, sorted(a)[:20]
    ck = CC.compare(*(OUT / i / "ckpt" / "sharded" for i in ids), 2)
    assert ck["same"] and ck["numbers"] > 1e5, ck
    return dict(numbers_logged=len(a), checkpoint_numbers=ck["numbers"])


def _val_rows(run_id):
    """Everything a run logged, without the clock: {step: [each line's numbers]}."""
    clock = ("time", "samples_per_s", "step_s", "data_wait_s", "video_encode_s", "ema_seconds")
    def bare(x):
        return {k: bare(v) for k, v in x.items() if k not in clock and not k.endswith("seconds")} if isinstance(x, dict) else x
    out = {}
    for line in open(PAGE / "runs" / run_id / "metrics.jsonl"):
        r = bare(json.loads(line))
        out.setdefault(r.pop("step"), []).append(r)
    return out


def _numbers(x, at=""):
    if isinstance(x, dict):
        return {k: v for n, y in x.items() for k, v in _numbers(y, f"{at}/{n}").items()}
    if isinstance(x, (list, tuple)):
        return {k: v for n, y in enumerate(x) for k, v in _numbers(y, f"{at}/{n}").items()}
    return {at: x}


def test_val_at_start():
    """--val-at-start 0 leaves out step 0's validation alone: the later ones, the gate check with them, every loss, the weights and Adam's
    moments are those of the run with it, bit for bit, on 2 processes, with GPU 0 validating and with every process its share."""
    import compare_ckpts as CC
    import test_v2 as T
    smoke_data.make_v2_root(DATA)
    base = ["--steps", "4", "--val-every", "2", "--wrist", "1", "--text-ratio", "0.5", "--val-samples", "4"]
    out = {}
    for share in (0, 1):
        ids = [f"mg-v0-{share}-{on}" for on in (1, 0)]
        fresh(*ids)
        for on, rid in zip((1, 0), ids):
            T._v2_loader_run([*base, "--parallel-val", str(share), "--val-at-start", str(on)], rid, gpus=2)
        a, b = (_val_rows(i) for i in ids)
        vals = lambda x: sorted(s for s, rows in x.items() if any("val" in r for r in rows))
        assert vals(a) == [0, 2, 4] and vals(b) == [2, 4], (vals(a), vals(b))
        x, y = (_numbers({s: v for s, v in r.items() if s > 0}) for r in (a, b))
        assert x.keys() == y.keys(), sorted(set(x) ^ set(y))[:10]
        assert not [k for k in x if x[k] != y[k] and x[k] == x[k]], [(k, x[k], y[k]) for k in x if x[k] != y[k]][:5]
        ck = CC.compare(*(OUT / i / "ckpt" / "sharded" for i in ids), 2)
        assert ck["same"], ck
        out[f"parallel {share}"] = dict(numbers_logged=len(x), checkpoint_numbers=ck["numbers"])
    return out


def test_parallel_val():
    """--parallel-val: 2 processes measure the validation batches, each its share, against GPU 0 alone. Every number that a run logs
    is the same bit for bit, at every validation: the held-out answers, v2's losses, the chunk errors, the value checks with their
    AUROCs, the splits by source and robot, the copycat and view reports, the video checks, the fixed sets with their domains, the gate
    check. So is the training after it: losses, weights, Adam's moments, the slow value copy, every process's random streams. With 3 batches on 2
    processes, with 1 (a process with nothing to do), with weights in bf16, with data workers, and in stage 2a."""
    import compare_ckpts as CC
    import test_v2 as T
    smoke_data.make_v2_root(DATA)
    base = ["--steps", "4", "--val-every", "2", "--wrist", "1", "--text-ratio", "0.5", "--val-batch", "4"]
    cases = {"3 batches": base + ["--val-samples", "10"], "1 batch, workers": base + ["--val-samples", "3", "--workers", "1"],
             "bf16": base[:2] + ["--val-every", "4", *base[4:], "--val-samples", "6", "--precision", "bf16"],
             "2a": ["--smoke", "--stage", "2a", "--lm", LM, "--recipe", "v2", "--steps", "4", "--val-every", "2", "--val-samples", "9", "--gpus", "2"]}
    out = {}
    for name, args in cases.items():
        ids, said = [f"mg-pv-{name.split(',')[0].replace(' ', '')}-{on}" for on in (0, 1)], []
        fresh(*ids)
        for on, rid in enumerate(ids):
            more = [*args, "--parallel-val", str(on)]
            said.append(run(more + ["--run-id", rid]) if name == "2a" else T._v2_loader_run(more, rid, gpus=2))
        assert "each GPU measures its share" not in said[0] and "each GPU measures its share" in said[1], said[1][-3000:]
        a, b = (_val_rows(i) for i in ids)
        assert a.keys() == b.keys() and all(len(a[s]) == len(b[s]) for s in a)
        x, y = _numbers({s: v for s, v in a.items()}), _numbers({s: v for s, v in b.items()})
        assert x.keys() == y.keys(), sorted(set(x) ^ set(y))[:10]
        gap = {k: abs(x[k] - y[k]) if isinstance(x[k], float) and isinstance(y[k], float) else 1.0 for k in x if x[k] != y[k] and x[k] == x[k]}
        assert not gap, sorted(gap.items(), key=lambda g: -g[1])[:10]
        kinds = {k.split("/")[3] + "/" + k.split("/")[4] for k in x if k.split("/")[3] in ("val", "val_detail", "gate")}
        need = {"val/text", "gate/vqa"} | (set() if name == "2a" else {"val/flow", "val/fast", "val/value", "val_detail/per_source", "val_detail/copycat", "val_detail/views",
                                                                        "val_detail/fixed", "val_detail/chunk_mse"})
        if name.startswith("1 batch"):                     # too few frames for the copycat check
            need.discard("val_detail/copycat")
        assert need <= kinds, (name, sorted(need - kinds))
        ck = CC.compare(*(OUT / i / "ckpt" / "sharded" for i in ids), 2)
        assert ck["same"] and ck["numbers"] > 1e5, ck
        out[name] = dict(numbers_logged=len(x), validation_numbers=sum(k.split("/")[3] in ("val", "val_detail", "gate") for k in x), checkpoint_numbers=ck["numbers"])
    return out


def worker_save():
    """Run under torch.distributed.run with 2 processes (test_background_save starts it): one training state, written on the spot
    and by the thread, while the training goes on."""
    import tempfile
    from unittest import mock
    import multigpu as MG
    dist = MG.Dist().start("cpu", 5)
    root = Path(dist.gather(tempfile.mkdtemp(prefix="opi-save-"))[0])
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True)
    MG.Shards(m, None, None, dist, "fp32").load_full(m, V.build(LM, "2b", weights="random", tiny=True, seed=0).state_dict() if dist.main else None)
    m.lm.word_table.requires_grad_(False)
    opt, res = MG.optimizer({"all": [p for p in m.parameters() if p.requires_grad]}), {}

    def train(k):
        for p in m.parameters():
            if p.requires_grad:
                p.grad = torch.full_like(p, float(k + dist.rank + 1))
        opt.step()
        return dist.sum([1.0, k])                     # training's own messages, while the threads send theirs

    def state(at):
        return (dict(step=at, model=MG.local_state(m, skip=() if dist.main else MG.table_keys(m)), opt=MG.local_tree(opt.state_dict()), rng=torch.get_rng_state()),
                dict(step=at, args=dict(lr=[at])))
    files = lambda d: {p.name: p.read_bytes() for p in sorted(d.iterdir())}
    slow, right = [0.0], torch.save

    def writes(obj, f, **kw):
        if slow[0] < 0:
            raise OSError(28, "No space left on device")
        time.sleep(slow[0] * (1 + dist.rank))
        return right(obj, f, **kw)
    train(0)
    st, meta = state(1)
    MG.save(root / "now" / "sharded", dist, st, meta, keep=2)
    saver = MG.BackgroundSave(dist, 5)
    with mock.patch.object(torch, "save", writes):
        slow[0], t0 = 0.4, time.time()
        saver.start("step 1", MG.save_steps(root / "later" / "sharded", dist, st, MG.snapshot(meta), keep=2))
        started = time.time() - t0
        meta["args"]["lr"][0] = 99                                        # the run's own settings may change after the call
        assert all(train(k) == [2.0, 2.0 * k] for k in range(1, 30))
        res["free"] = started < 0.3 and saver.thread.is_alive() and not (root / "later" / "sharded").exists()
        saver.join()
        dist.barrier()
        res["same"] = files(root / "now" / "sharded") == files(root / "later" / "sharded")
        # the next save waits for the one before it; the older one is kept beside it, as on the spot
        a, b = state(2), state(3)
        for x, at in ((a, 2), (b, 3)):
            MG.save(root / "now" / "sharded", dist, *x, keep=2)
            saver.start(f"step {at}", MG.save_steps(root / "later" / "sharded", dist, *x, keep=2))
            seen = torch.load(root / "later" / "sharded" / "meta.pt")["step"]
            res[f"while {at}"] = seen in ((1,) if at == 2 else (2,))
        saver.join()
        dist.barrier()
        tree = lambda d: {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}
        res["same tree"] = tree(root / "now") == tree(root / "later") and sorted(p.name for p in (root / "later").iterdir()) == ["sharded", "sharded-step0000002"]
        # one GPU's disk is full: no GPU goes on as if it had saved, and the checkpoint before stays whole
        was = files(root / "later" / "sharded")
        slow[0] = -1.0 if dist.rank == 1 else 0.0
        saver.start("the checkpoint of step 4", MG.save_steps(root / "later" / "sharded", dist, *state(4), keep=2))
        while saver.thread.is_alive():
            time.sleep(0.01)
        try:
            res["marked"] = saver.failed()
            saver.join()
            res["raised"] = ""
        except RuntimeError as e:
            res["raised"] = str(e)
        dist.barrier()
        res["old one whole"] = files(root / "later" / "sharded") == was
        slow[0] = 0.0
        saver.start("step 5", MG.save_steps(root / "later" / "sharded", dist, *state(5), keep=2))      # there is room again
        saver.join()
        dist.barrier()
        res["again"] = not saver.failed() and MG.load(root / "later" / "sharded", dist)[0]["step"] == 5
    got = dist.gather(res)
    if dist.main:
        shutil.rmtree(root)
        print(json.dumps(dict(ranks=got)), flush=True)
    dist.close()


def test_background_save():
    """--async-save (multigpu.BackgroundSave). On 2 processes: the files are those of a save on the spot byte for byte, though the weights,
    the moments and the settings change while the thread writes; training's own messages between the GPUs are not disturbed; a second save waits
    for the first; --keep-ckpts leaves the same folders; a full disk on one GPU is an error on every GPU, with the reason, and leaves the
    checkpoint before whole. On one: snapshot() of a state whose tensors share memory writes the same bytes as the state itself."""
    import collections
    import multigpu as MG
    smoke_data.make_root(DATA)
    got = _worker("save")["ranks"]
    for rank, r in enumerate(got):
        assert all(r[k] is True for k in r if k != "raised"), (rank, r)
        assert "the checkpoint of step 4 could not be written" in r["raised"] and "stays as it is" in r["raised"], r
    assert "No space left" in got[1]["raised"] and "another GPU" in got[0]["raised"], got
    # one process
    import io
    m = V.build(LM, "2b", weights="random", tiny=True, seed=0)
    opt = torch.optim.AdamW([p for p in m.parameters()][:20], lr=0.1)
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    big = torch.arange(12.0)
    whole = dict(model=m.state_dict(), opt=opt.state_dict(), view=big[2:8].view(2, 3), same=big, t=big.view(3, 4).t(), n=[1, (2, "x")], a=argparse.Namespace(k=[1]), d=collections.OrderedDict(a=1))
    def raw(x):
        f = io.BytesIO()
        torch.save(x, f)
        return f.getvalue()
    before, snap = raw(whole), MG.snapshot(whole)
    assert raw(snap) == before and type(snap["model"]) is type(whole["model"]) and snap["model"]._metadata == whole["model"]._metadata
    opt.step()
    big += 1
    whole["n"][0], whole["a"].k[0] = 7, 7
    assert raw(whole) != before and raw(snap) == before
    assert snap["view"].untyped_storage()._cdata == snap["same"].untyped_storage()._cdata and not set(
        x.untyped_storage()._cdata for x in snap["model"].values()) & set(x.untyped_storage()._cdata for x in whole["model"].values())
    import gc
    import weakref
    gc.disable()                                       # snapshot's copies go when the copy does, without a full collection
    try:
        snap2 = MG.snapshot(dict(w=torch.ones(1000), v=[torch.zeros(3)]))
        refs = [weakref.ref(snap2["w"].untyped_storage()), weakref.ref(snap2["v"][0].untyped_storage())]
        assert all(r() is not None for r in refs)
        del snap2
        assert all(r() is None for r in refs), "snapshot() left its copies to the garbage collector"
    finally:
        gc.enable()
    import train as T
    T.settle_garbage()                                 # the start-up objects frozen, and no full collection by itself
    assert gc.get_freeze_count() > 0 and gc.get_threshold()[2] >= 1 << 30, (gc.get_freeze_count(), gc.get_threshold())
    gc.unfreeze()
    gc.set_threshold(*gc.get_threshold()[:2], 10)
    alone = MG.BackgroundSave(MG.Dist(), 5)
    done = []
    alone.start("a", [lambda: (time.sleep(0.2), done.append(1))])
    assert not done and not alone.failed() and alone.writing()
    alone.start("b", [lambda: done.append(2), lambda: 1 / 0, lambda: done.append(3)])
    alone.thread.join()
    assert done == [1, 2] and alone.failed() and not alone.writing()
    sys.path.insert(0, str(V.REPO))
    import tempfile
    from tools.run_logger import RunLogger             # while a save is written the log's lines go on, and status.json waits
    with tempfile.TemporaryDirectory() as d:
        log, busy = RunLogger(d, "x", 9, {}, publish=False), [True]
        log.disk_busy = lambda: busy[0]
        at = lambda: (json.loads((log.dir / "status.json").read_text())["step"], len((log.dir / "metrics.jsonl").read_text().splitlines()))
        log.log(1)
        assert at() == (0, 1), at()
        busy[0] = False
        log.log(2)
        assert at() == (2, 2), at()
    try:
        alone.start("c", [])
        raise AssertionError("the failure was lost")
    except RuntimeError as e:
        assert "b could not be written: division by zero" in str(e)
    alone.join()
    return {k: v for k, v in got[1].items() if k == "raised"}


def test_async_save_run():
    """train.py --async-save, a save after every step: on 1 and 2 processes the checkpoints hold the numbers of a run that saves on
    the spot, and a stop and a resume with them give that run bit for bit; a SIGTERM while a save is under way ends with the last step's
    checkpoint whole, and the resume is right; a folder that cannot be written stops the run at the next step's end with an error."""
    import compare_ckpts as CC
    smoke_data.make_root(DATA)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "5", "--val-every", "3", "--ckpt-every-min", "0"]
    out, content = {}, lambda p: {k: v for k, v in CC.leaves(torch.load(p, weights_only=False)) if not k.startswith(("/args", "/saved"))}
    for gpus in (1, 2):
        ids = [f"mg-save-{gpus}-{x}" for x in ("now", "later", "again")]
        fresh(*ids)
        args = base + (["--gpus", "2"] if gpus == 2 else [])
        run(args + ["--run-id", ids[0]])
        assert "written by a thread" in run(args + ["--async-save", "1", "--run-id", ids[1]])
        run(args + ["--async-save", "1", "--stop-at", "2", "--run-id", ids[2]])
        run(args + ["--async-save", "1", "--run-id", ids[2]])
        now, *others = (metrics(i) for i in ids)
        assert len(now) >= 6 and all(x == now for x in others), others
        name = "sharded/rank000.pt" if gpus == 2 else "latest.pt"
        for i in ids[1:]:
            for f in ("ckpt/" + name, "final.pt") + (("ckpt/sharded/rank001.pt",) if gpus == 2 else ()):
                x, y = content(OUT / ids[0] / f), content(OUT / i / f)
                other = [k for k in x if not CC.same(x[k], y.get(k)) and not (i == ids[2] and k.strip("/") == CC.NOT_USED)]      # as after any resume
                assert x.keys() == y.keys() and not other, (i, f, other[:5])
        assert not list((OUT / ids[1] / "ckpt").rglob("*.tmp*"))
        # a folder without permission to write
        ck = OUT / ids[2] / "ckpt"
        whole = {p.name: p.read_bytes() for p in ck.rglob("*.pt")}
        ck.chmod(0o555)
        try:
            p = subprocess.run([sys.executable, str(HERE / "train.py"), *map(str, args), "--steps", "9", "--allow-more-steps", "--async-save", "1", "--run-id", ids[2]],
                               cwd=V.REPO, env=ENV, capture_output=True, text=True, timeout=600)
        finally:
            ck.chmod(0o755)
        assert p.returncode != 0 and "could not be written" in p.stderr and "Permission denied" in p.stderr, (gpus, p.stdout[-1500:], p.stderr[-3000:])
        assert whole == {q.name: q.read_bytes() for q in ck.rglob("*.pt")}
        out[f"{gpus} processes"] = dict(tensors=len(x))
    out["after a SIGTERM"] = test_stop_from_outside(("mg-term-save", "mg-term-save-straight"), ["--async-save", "1", "--ckpt-every-min", "0"])
    return out


def worker_fused():
    """Run under torch.distributed.run with 2 processes (test_fused_adamw starts it)."""
    import copy
    import multigpu as MG
    from torch.distributed.fsdp import fully_shard
    dist = MG.Dist().start("cpu", 5)
    full = V.build(LM, "2b", weights="random", tiny=True, seed=0).state_dict()

    def make(fused, seed=0):
        sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True)
        sh = MG.Shards(sk, None, None, dist, "fp32")
        sh.load_full(sk, full if dist.main else None)
        sk.lm.word_table.requires_grad_(False)
        small = torch.nn.Linear(3, 1)               # one row over two processes: nothing of it on the second
        torch.nn.init.ones_(small.weight), torch.nn.init.zeros_(small.bias)
        fully_shard(small, mesh=sh.mesh)
        ps = {n: p for n, p in sk.named_parameters() if p is not sk.lm.word_table} | {f"small.{n}": p for n, p in small.named_parameters()}
        decay = {id(p) for p in ps.values() if p.dim() > 1}
        opt = MG.optimizer({"lm": [p for n, p in ps.items() if n.startswith("lm.")], "new": [p for n, p in ps.items() if not n.startswith("lm.")]}, decay, 0.01, fused=fused)
        for g in opt.param_groups:
            g["lr"] = 1e-3
        return sk, ps, opt

    def steps(ps, opt, lo, hi):
        for s in range(lo, hi):
            for k, (n, p) in enumerate(ps.items()):
                x = V.local(p)
                g = torch.randn(x.shape, generator=torch.Generator().manual_seed(1000 * s + k + 500 * dist.rank * MG.is_sharded(p))) * 10.0 ** (k % 5 - 3)
                p.grad = type(p.data).from_local(g, p.device_mesh, p.placements, run_check=False, shape=p.shape, stride=p.stride()) if MG.is_sharded(p) else g
            opt.step()

    def gap(a, b):
        return max(float((V.local(a[n]).detach() - V.local(b[n]).detach()).abs().max()) if V.local(a[n]).numel() else 0.0 for n in a)

    runs, saved = {}, {}
    for fused in (False, True):
        _, ps, opt = runs[fused] = make(fused)
        assert all(bool(g["fused"]) == fused and bool(g["foreach"]) != fused for g in opt.param_groups)
        steps(ps, opt, 0, 3)
        saved[fused] = MG.local_tree(opt.state_dict()), {n: V.local(p).detach().clone() for n, p in ps.items()}
        steps(ps, opt, 3, 5)
    out = dict(five_steps=gap(runs[False][1], runs[True][1]), empty=sum(V.local(p).numel() == 0 for p in runs[True][1].values()),
               moved=max(float((V.local(p) - saved[True][1][n]).abs().max()) for n, p in runs[True][1].items() if V.local(p).numel()))
    for was, now in ((True, True), (False, False), (False, True), (True, False)):      # a resume, also with the flag changed
        _, ps, opt = make(now)
        MG.load_optimizer(opt, copy.deepcopy(saved[was][0]))        # on the CPU the state would be the saved tensors themselves
        with torch.no_grad():
            for n, p in ps.items():
                V.local(p).copy_(saved[was][1][n])
        assert all(bool(g["fused"]) == now and bool(g["foreach"]) != now for g in opt.param_groups)
        steps(ps, opt, 3, 5)
        out[f"resumed, {'fused' if was else 'foreach'} to {'fused' if now else 'foreach'}"] = gap(ps, runs[was][1])
    every = dist.gather(out)
    if dist.main:
        print(json.dumps({k: sum(e[k] for e in every) if k == "empty" else max(e[k] for e in every) for k in out}), flush=True)
    dist.close()


def test_fused_adamw():
    """--fused-adamw over FSDP2's shards on 2 processes, empty shards and a weight decay among them: five steps give the foreach
    update up to rounding; a resume with the same kernel is bit for bit the run without the stop, one with the other
    kernel is that up to rounding; weights that torch has no fused kernel for get the foreach update, with a note."""
    import contextlib
    import io
    import multigpu as MG
    r = _worker("fused")
    assert r["five_steps"] < 2e-6 and r["moved"] > 1e-3 and r["empty"] > 0, r
    assert r["resumed, fused to fused"] == r["resumed, foreach to foreach"] == 0.0, r
    assert max(r["resumed, foreach to fused"], r["resumed, fused to foreach"]) < 2e-6, r
    for bad in (torch.zeros(3, device="meta"), torch.zeros(3, dtype=torch.complex64)):      # a device and a dtype without one
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            opt = MG.optimizer({"a": [torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(bad)]}, fused=True)
        assert "--fused-adamw" in said.getvalue() and opt.param_groups[0]["foreach"] and not opt.param_groups[0]["fused"], said.getvalue()
    opt.param_groups[0]["lr"] = 1e-3
    for p in opt.param_groups[0]["params"]:
        p.grad = torch.ones_like(p)
    opt.step()                                                          # and the run goes on
    assert all(bool((p != 0).all()) for p in opt.param_groups[0]["params"])
    return r


def worker_prefetch():
    """Run under torch.distributed.run with 2 processes (test_prefetch starts it): what --prefetch-fsdp starts, and a unit that no
    pass took."""
    import contextlib
    import io
    import multigpu as MG
    from unittest import mock
    dist = MG.Dist().start("cpu", 5)
    full = V.build(LM, "2b", weights="random", tiny=True, seed=0).state_dict()
    sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True)
    sh = MG.Shards(sk, None, None, dist, "fp32", prefetch=True)
    sh.load_full(sk, full if dist.main else None)
    groups = lambda m: m._get_fsdp_state()._fsdp_param_groups
    pending = lambda: [m for m in sh.model_units if any(g._all_gather_result is not None for g in groups(m))]
    chains = [[part, *layers] for part, layers in MG.parts_of(sk)]
    ahead = [[len(m._get_fsdp_state()._states_to_forward_prefetch) for m in c] for c in chains]
    sh.reshard(ahead=True)
    assert sh.prefetch and len(pending()) == len(sh.model_units) and all(MG.is_sharded(p) for m in sh.model_units for p in m.parameters(recurse=False))
    whole = sh.full(sk.state_dict())                        # a checkpoint while the gathers are on their way
    ok = not dist.main or all(torch.equal(whole[k], full[k]) for k in full)
    with torch.no_grad():                                    # an optimiser step whose gathers no pass took: the next ones hold the new weights
        for p in sk.parameters():
            V.local(p).add_(1.0)
    sh.reshard(ahead=True)
    with sh.rank0():                                         # as a validation: every unit whole, from the pending gathers
        ok = ok and not pending() and all(torch.equal(p, full[k] + 1.0) for k, p in sk.named_parameters() if not MG.is_sharded(p)) if dist.main else ok
        n = sum(not MG.is_sharded(p) for p in sk.parameters())
    sh.reshard()
    assert not pending() and not sh.early
    said = io.StringIO()
    with mock.patch.object(type(sh.units[0]), "set_modules_to_forward_prefetch", None), contextlib.redirect_stdout(said):
        old = MG.Shards.prefetch_on(chains)
    if dist.main:
        print(json.dumps(dict(ok=ok, ahead=ahead, whole=n, all=len(list(sk.parameters())), without_the_calls=old, note=said.getvalue()[:60])), flush=True)
    dist.close()


def test_prefetch():
    """--prefetch-fsdp and --device-prefetch: which gathers start early, that a checkpoint and a validation between them read
    the right weights, that gathers no pass took are thrown away with the old weights, and that a torch without the calls runs
    without them. Then train.py with the launch's step on 2 processes, data workers, a validation in the middle and the cool-down's
    change of loader: both flags on give the run without them bit for bit (weights, Adam's moments, EMAs, random streams), and so
    does a stop with a resume."""
    import compare_ckpts as CC
    import test_v2 as T
    r = _worker("prefetch")
    assert r["ok"] and r["whole"] == r["all"] and r["without_the_calls"] is False and "--prefetch-fsdp" in r["note"], r
    assert all(c == [min(2, len(c) - 1 - k) for k in range(len(c))] for c in r["ahead"]) and max(map(max, r["ahead"])) == 2, r
    ids = ("mg-pre-off", "mg-pre-on", "mg-pre-again")
    fresh(*ids)
    smoke_data.make_v2_root(DATA)
    base = ["--steps", "6", "--val-every", "3", "--wrist", "1", "--text-ratio", "0.5", "--workers", "1", "--cooldown-frac", "0.34", "--fuse", "0"]
    on = ["--prefetch-fsdp", "1", "--device-prefetch", "1"]
    T._v2_loader_run(base, ids[0], gpus=2)
    out = T._v2_loader_run(base + on, ids[1], gpus=2)
    assert "device prefetch: a thread" in out and "== cool-down from step" in out and "WARNING --prefetch" not in out, out[-3000:]
    T._v2_loader_run(base + on + ["--stop-at", "2"], ids[2], gpus=2)
    T._v2_loader_run(base + on, ids[2], gpus=2)
    off, new, again = (metrics(i) for i in ids)
    assert len(off) >= 6 and all(off[s] == new[s] == again[s] for s in off), (off, new, again)
    ck = lambda i: OUT / i / "ckpt" / "sharded"
    same = [CC.compare(ck(ids[0]), ck(i), 2) for i in ids[1:]]
    assert all(x["same"] and x["numbers"] > 1e5 for x in same), same
    return dict(ahead=r["ahead"], numbers_compared=same[0]["numbers"], different=[x["different"] for x in same])


def test_all_speed_flags():
    """Every lossless flag at once on the launch's step, 2 processes: speed patch A's (--sort-buckets, --prefetch-fsdp, --fused-adamw,
    --device-prefetch, --fast-experts) and C1's (--two-backward, --sparse-last-lm, --varlen-lm, --parallel-val, --async-save, --wan-prefetch), with
    --balance-ranks and the compiled layers, against --balance-ranks alone. The learning rates are high and every part trains from step 1, so the
    weights and losses move, by far more than the two runs differ: the losses that draw no noise at every step, and the weights that such a
    loss trains (the vision encoder, the LM, the value expert) after the last one. A stop and a resume with the flags are bit for bit the run without
    the stop. Without a GPU --varlen-lm says so and keeps the padded layout (test_v2.test_varlen_lm and test_c1_gradients test its path)."""
    import compare_ckpts as CC
    import test_v2 as T
    ids = ("mg-all-off", "mg-all-on", "mg-all-again")
    fresh(*ids)
    smoke_data.make_v2_root(DATA)
    base = ["--steps", "4", "--val-every", "2", "--wrist", "1", "--text-ratio", "0.25", "--balance-ranks", "1", "--batch", "16", "--micro-batch", "8",
            "--text-batch", "4", "--text-micro-batch", "2", "--quality-start", "4", "--weights-every", "1", "--lr-lm", "1e-3", "--lr-vision", "1e-3", "--lr-new", "1e-3",
            "--freeze-steps", "0", "--ramp-steps", "1", "--vision-freeze-steps", "0", "--vision-ramp-steps", "1", "--new-warmup", "1", "--cooldown-frac", "0"]
    on = ["--sort-buckets", "1", "--prefetch-fsdp", "1", "--fused-adamw", "--device-prefetch", "1", "--fast-experts", "1", "--fuse", "1", "--workers", "1",
          "--two-backward", "1", "--sparse-last-lm", "1", "--varlen-lm", "1", "--parallel-val", "1", "--async-save", "1", "--wan-prefetch", "1",
          "--lm-checkpoint-skip", "auto"]
    T._v2_loader_run(base, ids[0], gpus=2)
    out = T._v2_loader_run(base + on, ids[1], gpus=2)
    for said in ("shares sorted by length", "fast experts: 4", "the value expert's layers as one function", "device prefetch", "and encodes their video targets",
                 "written by a thread", "each GPU measures its share", "--lm-checkpoint-skip auto: the last 0 of"):
        assert out.count(said) == 1, (said, out[-3000:])
    assert not any(f"WARNING --{k}" in out for k in ("prefetch-fsdp", "fused-adamw", "fast-experts")), out[-3000:]
    T._v2_loader_run(base + on + ["--stop-at", "2"], ids[2], gpus=2)
    T._v2_loader_run(base + on, ids[2], gpus=2)
    off, new, again = (metrics(i) for i in ids)
    worst = {}
    for s in range(1, 5):
        assert new[s] == again[s], (s, new[s], again[s])
        for k in ("fast", "vit", "value", "reason"):
            if k in off[s]["loss"]:
                worst[k] = max(worst.get(k, 0.0), abs(off[s]["loss"][k] - new[s]["loss"][k]))
    ck = lambda i: OUT / i / "ckpt" / "sharded"
    assert CC.compare(ck(ids[1]), ck(ids[2]), 2)["same"]
    first = {k: abs(off[1]["loss"][k] - new[1]["loss"][k]) for k in ("fast", "vit", "value", "reason") if k in off[1]["loss"]}
    assert max(first.values()) <= 2e-4 and {"fast", "vit", "value"} <= set(first), (first, off[1], new[1])
    w0, w1, w2 = (torch.load(p, weights_only=False)["model"] for p in (OUT / ids[0] / "weights" / "step0000001.pt", OUT / ids[0] / "final.pt", OUT / ids[1] / "final.pt"))
    parts = {}
    for part in ("vision.", "projector.", "lm.", "vit_head.", "v2.value.", "expert."):
        ks = [k for k in w1 if k.startswith(part) and w1[k].is_floating_point()]
        far = lambda a, b: float(torch.stack([(a[k].double() - b[k].double()).pow(2).sum() for k in ks]).sum().sqrt())
        parts[part[:-1]] = (far(w1, w0), far(w2, w1))                                    # how far three steps moved it, and the two runs' distance after four
    moved = {k: max(off[s]["loss"][k] for s in range(1, 5) if k in off[s]["loss"]) - min(off[s]["loss"][k] for s in range(1, 5) if k in off[s]["loss"]) for k in worst}
    assert all(m > 1e-2 and worst[k] < 1e-2 * m for k, m in moved.items()), (moved, worst)
    # the action expert's losses draw noise, which --sort-buckets gives to other samples, so its weights go another way
    assert all(m > 0.1 and (apart < 1e-3 * m or part == "expert") for part, (m, apart) in parts.items()), parts
    return dict(line=[x for x in out.splitlines() if "shares sorted" in x][0], step1=first, worst=worst, moved=moved, weights_moved_and_apart=parts)


def test_flow_draws():
    """--flow-draws 4 --tau-strata 1 with --sort-buckets 1 and --fast-experts 1 on 2 processes. One sharded step with each draw's four
    noises fixed: the same losses and gradients as shared out by --balance-ranks 1. Then train.py with every speed flag: over the
    whole run the FAST, reasoning, ViT, value and image-text losses are those of --flow-draws 1, digit for digit (the flow loss
    trains the action expert alone, which has its own clip); a stop and a resume change nothing; a run may take the flags up at a resume."""
    import compare_ckpts as CC
    import test_v2 as T
    smoke_data.make_v2_root(DATA)
    r = _worker("sorted", OPI_TEST_DRAWS="4")
    f, b = r["fp32"], r["bf16"]
    assert f["rows"]["sorted"][0] != f["rows"]["sorted"][1] and all(v for k, v in f["losses"].items() if k.endswith("_sum")) and f["negatives_same"], f
    assert f["sorted"]["loss"][0] < 1e-5 and f["sorted"]["grad"][0] < 1e-4 and max(f["sorted"]["key_bias"], f["sorted"]["whole"]) < 1e-5, f
    assert b["sorted"]["whole"] < 3 * max(b["dealt"]["whole"], 1e-4), b
    ids = ("mg-draws-1", "mg-draws-4", "mg-draws-again", "mg-draws-later")
    fresh(*ids)
    one = ["--steps", "4", "--val-every", "2", "--wrist", "1", "--text-ratio", "0.25", "--balance-ranks", "1", "--batch", "16", "--micro-batch", "8",
           "--text-batch", "4", "--text-micro-batch", "2", "--sort-buckets", "1", "--prefetch-fsdp", "1", "--fused-adamw", "--device-prefetch", "1",
           "--fast-experts", "1", "--fuse", "1", "--workers", "1"]
    one, four = one + ["--flow-draws", "1", "--tau-strata", "0"], one + ["--flow-draws", "4", "--tau-strata", "1"]
    T._v2_loader_run(one, ids[0], gpus=2)
    out = T._v2_loader_run(four, ids[1], gpus=2)
    line = "flow loss: 4 noise draws a sample, times spread evenly over their distribution"
    assert out.count(line) == 1, out[-3000:]
    for rid, first in ((ids[2], four), (ids[3], one)):
        T._v2_loader_run(first + ["--stop-at", "2"], rid, gpus=2)
        assert "resumed from step 2" in T._v2_loader_run(four, rid, gpus=2)
    a, x, again, later = (metrics(i) for i in ids)
    assert x == again and all(a[s] == later[s] for s in (0, 1, 2) if s in a) and later[4]["loss"]["flow"] != a[4]["loss"]["flow"], (a, x, again, later)
    kept = [k for k in ("fast", "reason", "vit", "value", "text") if any(k in v.get("loss", {}) for v in a.values())]
    assert {"fast", "vit", "value"} <= set(kept), a
    for s in range(1, 5):
        assert a[s]["loss"]["flow"] != x[s]["loss"]["flow"]
        for k in kept:
            assert a[s]["loss"].get(k) == x[s]["loss"].get(k) == later[s]["loss"].get(k), (s, k, a[s], x[s])
    ck = lambda i: OUT / i / "ckpt" / "sharded"
    assert CC.compare(ck(ids[1]), ck(ids[2]), 2)["same"]
    return dict({k: {n: v[n] for n in ("rows", "sorted", "dealt", "weights")} for k, v in r.items()}, same_losses=kept, step4=[z[4]["loss"] for z in (a, x)])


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


def value_rows(lo, hi):
    """Rows lo to hi - 1 of a made-up step of 8 for v2.value_loss: (batch, V's, Q's and the slow copy's logits, weights, negatives). Rows 0, 2
    and 4 have their partner next to them, so their target is the slow copy's; the others' is their return, and row 5 has no value data. Rows 1
    and 6 bring a negative."""
    import v2 as W
    g = torch.Generator().manual_seed(0)
    v, q, ev, qn = (torch.randn(8, W.N_BINS, generator=g) for _ in range(4))
    nxt, neg = torch.tensor([1, -1, 3, -1, 5, -1, -1, -1]), [i for i in (1, 6) if lo <= i < hi]
    b = dict(v_has=torch.tensor([1, 1, 1, 1, 1, 0, 1, 1], dtype=torch.bool), v_return=-torch.linspace(0.1, 0.8, 8), v_next=torch.where(nxt < 0, nxt, nxt - lo),
             v_reward=torch.full((8,), -0.016), v_fail_return=torch.full((8,), -1.0))
    return ({k: x[lo:hi] for k, x in b.items()}, v[lo:hi], q[lo:hi], ev[lo:hi], torch.tensor([0.5, 2.0, 1.0, 1.0, 1.5, 1.0, 0.25, 3.0])[lo:hi],
            dict(idx=torch.tensor(neg) - lo, q=qn[neg]))


def worker_value_parts():
    """Run under torch.distributed.run with 2 processes (test_value_parts starts it)."""
    import multigpu as MG
    import train as T
    import v2 as W
    dist = MG.Dist().start("cpu", 3)
    keys = ("value_sum", "value_n", *T.VALUE_PARTS)
    def sums(lo, hi):
        o = W.value_loss(*value_rows(lo, hi))
        return [float(o[k]) for k in keys]
    mine = sums(4 * dist.rank, 4 * dist.rank + 4)
    got, every = dist.sum(mine), dist.gather(mine)
    if dist.main:
        print(json.dumps(dict(got=dict(zip(keys, got)), want=dict(zip(keys, sums(0, 8))), each=every)), flush=True)
    dist.close()


def test_value_parts():
    """value_direct_sum, value_direct_n, value_boot_sum and value_boot_n, added up over 2 processes with other shares of each kind, are those of
    all rows on 1, and so is the log's line. train.py on 1 and 2 processes logs the same three numbers at every step."""
    import train as T
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "value_parts"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    r = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    got, want = r["got"], r["want"]
    for k in ("value_direct_n", "value_boot_n"):
        assert got[k] == want[k] > 0, (k, r)
    assert r["each"][0][2:] != r["each"][1][2:] and got["value_direct_n"] + got["value_boot_n"] == got["value_n"], r
    for k in ("value_direct_sum", "value_boot_sum", "value_sum"):
        assert abs(got[k] - want[k]) < 1e-4 * want[k] and want[k] > 0, (k, r)
    a, b = T.value_parts(got), T.value_parts(want)
    assert a.keys() == b.keys() == {"value_direct", "value_bootstrapped", "value_bootstrapped_share"}, (a, b)
    assert all(abs(a[k] - b[k]) <= 2e-4 for k in a), (a, b)
    ids = ("mg-parts-one", "mg-parts-two")
    fresh(*ids)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "3", "--quality-start", "2", "--val-every", "0", "--batch", "16"]
    logged = []
    for rid, more in zip(ids, ([], ["--gpus", "2"])):
        run(base + ["--run-id", rid, *more])
        logged.append([{k: x.get(k) for k in a} for x in map(json.loads, open(PAGE / "runs" / rid / "metrics.jsonl")) if "value_direct" in x])
    one, two = logged
    assert len(one) == len(two) == 3 and None not in one[0].values(), logged
    assert all(abs(x[k] - y[k]) <= 2e-4 for x, y in zip(one, two) for k in a) and one[0] != one[2], logged          # and they move
    return dict(sums=got, one=one, two=two)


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


# ---------- a process whose samples lack whole losses ----------
def worker_lopsided():
    """Run under torch.distributed.run with 2 processes (test_lopsided_fsdp starts it). Process 0 has only failures of a value-only
    source (no flow, FAST or text target); process 1 only demonstrations without value data."""
    import multigpu as MG
    import test_v2 as T
    import v2 as W
    dist = MG.Dist().start("cpu", 3)             # a process that waits for ever fails the test in 3 minutes
    S = dict(T.S5, value_fail_share=0.0, value_sim_fail_share=0.0)
    p, src = T.prompter(), T.source(fps=5)
    r = [src.get(i) for i in (61, 90, 8, 40)]
    raws = [dict(x, codes=None, value=dict(x["value"], success=False, bc=False, value_only=True)) for x in r[:2]] + \
           [dict(x, value=None) for x in r[2:]]
    b = lambda k: W.collate([W.v2_example(p, x, S, None, mode="full") for x in raws[2 * k:2 * k + 2]])
    has = lambda k: dict(flow=int(b(k)["action_mask"].sum()), fast=int((b(k)["fast_tgt"] >= 0).sum()), text=int((b(k)["reason_tgt"] >= 0).sum()),
                         value=int(b(k)["v_has"].sum()))
    out = {}
    for start in (100, 0):                       # the quality token off, as at launch, and on
        def loss(tr, k):
            o = tr.robot_loss(b(k), torch.Generator().manual_seed(7 + k), step=5)
            return sum(v for n, v in o.items() if n.endswith("_sum") and torch.is_tensor(v) and v.requires_grad)
        ref = T.wake(V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S)).train()
        ref.lm.word_table.requires_grad_(False)
        one = W.Trainer(ref, S, quality_start=start)
        (loss(one, 0) + loss(one, 1)).backward()
        sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=S)
        tr = W.Trainer(sk, S, quality_start=start, gather=dist.gather)
        sh = MG.Shards(sk, None, tr.ema, dist, "fp32", True)
        sh.load_full(sk, ref.state_dict() if dist.main else None)
        MG.copy_module(tr.ema.value, sk.v2.value)
        sk.train()
        sk.lm.word_table.requires_grad_(False)
        loss(tr, dist.rank).backward()
        opt = MG.optimizer({"all": [q for q in sk.parameters() if q.requires_grad]})
        for grp in opt.param_groups:
            grp["lr"] = 1.0
        sh.finish_grads(opt)
        got = sh.full({k: q.grad for k, q in sk.named_parameters() if q.grad is not None})
        if dist.main:
            want = {k: q.grad for k, q in ref.named_parameters() if q.grad is not None}
            keys = [k for k in want if not k.endswith("k_proj.bias")]          # their true gradient is 0 (worker_wrist)
            worst = max((float((got[k] - want[k]).abs().max() / (want[k].abs().max() + 1e-12)), k) for k in keys)
            out[f"quality from {start}"] = dict(worst=worst, same_keys=set(want) <= set(got),
                                                  finite=all(bool(torch.isfinite(got[k]).all()) for k in want),
                                                  value=sum("value" in k and bool(g.any()) for k, g in want.items()),
                                                  expert=sum(k.startswith("expert") and bool(g.any()) for k, g in want.items()))
    if dist.main:
        print(json.dumps(dict(out, targets=[has(0), has(1)])), flush=True)
    dist.close()


def test_lopsided_fsdp():
    """A sharded step in which one process drew only value-only failures and the other only samples without value data ends, with
    the one-process gradients: every process makes the same calls whatever its samples hold."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "lopsided"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:] + p.stdout[-300:]
    r = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    a, b = r["targets"]
    assert a["flow"] == a["fast"] == a["text"] == b["value"] == 0 and a["value"] and b["flow"] and b["fast"] and b["text"], r
    assert all(x["same_keys"] and x["finite"] and x["worst"][0] < 1e-4 and x["value"] and x["expert"] for k, x in r.items() if k != "targets"), r
    return r


# ---------- the wrist camera on two processes (V2.md, section 5e) ----------
WRIST_ROWS = ((1, 1, 0, 0), (2, 2, 1, 1), (2, 1, 0, 0), (0, 0, 2, 0))      # wrist views of the four rows: rows 0 and 1 go to process 0


def worker_wrist():
    """Run under torch.distributed.run with 2 processes (test_wrist_fsdp starts it). Process 0 takes rows 0 and 1, process 1
    rows 2 and 3; WRIST_ROWS gives their wrist views, so the processes' vision calls differ in how many pictures they hold."""
    import torch.nn.functional as F
    import multigpu as MG
    import test_v2 as T
    import v2 as W
    dist = MG.Dist().start("cpu", 3)             # a process that waits for ever fails the test in 3 minutes
    S = T.S_WRIST
    p = T.prompter()
    src = T.source(fps=5)
    idx = (3, 40, 61, 90)
    g = torch.Generator().manual_seed(5)
    noise, tau = torch.randn(4, V.CHUNK, W.D_MAX, generator=g), torch.rand(4, generator=g)
    out = []
    for case, views in enumerate(WRIST_ROWS):
        exs = [W.v2_example(p, T.with_wrist(src.get(i), i, n), S, None) for i, n in zip(idx, views)]
        full = W.collate(exs)
        n_fast, n_flow = float((full["fast_tgt"] >= 0).sum()), float(full["action_mask"].float().sum())

        def loss(m, rows):
            b = W.collate([exs[i] for i in rows])
            feats, img = W.image_tokens(m, b, True)
            h, kv = m.lm(W.lm_inputs(m, b, img, torch.zeros(len(rows))), b["attn"], b["pos"], capture=True)
            sel = b["fast_tgt"] >= 0
            x = F.cross_entropy(m.fast_head(h[sel]).float(), b["fast_tgt"][sel], reduction="sum") / n_fast
            ctx = m.expert.context(kv, b["pos"], b["read_mask"], m.lm.rope)
            x = x + m.flow_terms(ctx, b, None, tau=tau[rows], noise=noise[rows])["flow_sum"] / n_flow
            return x + m.vit_terms(feats, b, None) / 4, int(b["wrist_count"].sum())

        ref = V.build(LM, "2b", weights="random", tiny=True, seed=0, v2=S).train()
        ref.lm.word_table.requires_grad_(False)
        loss(ref, [0, 1, 2, 3])[0].backward()
        sk = V.build(LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=S)
        # with --reshard-after-forward every vision call gathers the weights again, so the calls must match in number
        sh = MG.Shards(sk, None, None, dist, "fp32", case == 2)
        sh.load_full(sk, ref.state_dict() if dist.main else None)
        sk.train()
        sk.lm.word_table.requires_grad_(False)
        t0 = time.time()
        lo, n_wrist = loss(sk, [2 * dist.rank, 2 * dist.rank + 1])
        lo.backward()
        opt = MG.optimizer({"all": [q for q in sk.parameters() if q.requires_grad]})
        for grp in opt.param_groups:
            grp["lr"] = 1.0                      # finish_grads drops the gradients of a group at rate 0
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
            out.append(dict(same_keys=set(got) == set(want), worst=worst, key_bias=key_bias, wrist_views=wrists,
                            parts=sorted({k.split(".")[0] for k in want}), step_seconds=round(time.time() - t0, 1),
                            vision_sharded=sum(MG.is_sharded(q) for n_, q in sk.named_parameters() if n_.startswith("vision"))))
    if dist.main:
        print(json.dumps(out), flush=True)
    dist.close()


def test_wrist_fsdp():
    """Gate 1c: a 2-process FSDP step passes, with the one-process gradients of the whole batch, when only one process has
    wrist rows, when one holds two-arm samples (a left and a right view each) and the other one-arm ones, when one is mixed
    and the other has none (under --reshard-after-forward), and when the two-arm rows are on the second process."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(Path(__file__)),
           "--worker", "wrist"]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:] + p.stdout[-300:]      # the error first: the report keeps 1,500 characters
    rs = json.loads([line for line in p.stdout.splitlines() if line.startswith("[")][-1])
    assert len(rs) == len(WRIST_ROWS)
    for r, v in zip(rs, WRIST_ROWS):
        assert r["same_keys"] and r["worst"][0] < 1e-5 and r["key_bias"] < 1e-8, r
        assert r["wrist_views"] == [v[0] + v[1], v[2] + v[3]] and r["vision_sharded"] > 0, r
        assert {"vision", "projector", "lm", "expert", "fast_head"} <= set(r["parts"]), r
    return {str(r["wrist_views"]): r["worst"][0] for r in rs}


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


def test_two_wrist_run():
    """The same with two-arm stores in the mix (a left and a right wrist view, some rows with one or none) beside one-arm
    ones, with --pack and --balance-ranks: 2 processes against 1."""
    import test_v2 as T
    (out1, one), (out2, two) = T.two_arm_run(("mg-two-one", "mg-two-two"), (1, 2))
    assert "with a left and a right one)" in out2 and "OLD STITCHED" in out2
    for k in (1, 2, 3, 4):
        for t in ("fast", "vit", "value"):
            assert abs(one[k]["loss"][t] - two[k]["loss"][t]) <= 2e-4, (k, t, one[k]["loss"], two[k]["loss"])
    return dict(step4_one=one[4]["loss"], step4_two=two[4]["loss"])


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


def test_stop_with_device_prefetch():
    """test_stop_from_outside with the feed's thread (--device-prefetch) and --prefetch-fsdp: the same stop, save and resume, and no
    process or thread is left waiting."""
    return test_stop_from_outside(("mg-term-feed", "mg-term-feed-straight"), ["--device-prefetch", "1", "--prefetch-fsdp", "1"])


def test_stop_by_interrupt():
    """The same with SIGINT, which Ctrl-C and Modal's preemption send: a save and a resume, and no KeyboardInterrupt anywhere."""
    return test_stop_from_outside(("mg-int", "mg-int-straight"), sig=2)


def test_stop_from_outside(ids=("mg-term", "mg-term-straight"), more=(), sig=15):
    """A SIGTERM to the launcher, with data workers running, as from a machine that is taken away: torch passes it to every
    process of the job, the workers too; the run ends its step, saves and says so, and a resume gives the steps of a
    run without the stop."""
    import signal
    fresh(*ids)
    base = ["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--steps", "40", "--val-every", "0", "--gpus", "2",
            "--workers", "2", "--log-every", "1", *more]
    cmd = [sys.executable, "-u", str(HERE / "train.py")] + base + ["--run-id", ids[0]]
    p = subprocess.Popen(cmd, cwd=V.REPO, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    for line in p.stdout:
        out.append(line)
        if line.startswith("step      5 |"):
            p.send_signal(signal.Signals(sig))     # relaunch replaced the process: this is torch's launcher
    p.wait()
    out = "".join(out)
    at = torch.load(OUT / ids[0] / "ckpt" / "sharded" / "meta.pt", weights_only=False)["step"]
    assert 5 <= at < 40 and f"stopping at step {at} (signal {sig})" in out and "killed by signal" not in out, out[-4000:]
    assert "KeyboardInterrupt" not in out, out[-4000:]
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
        assert sorted(p.name for p in ck.iterdir()) == ["sharded", "sharded-step0000002", "step.json"], list(ck.iterdir())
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
    run(base + ["--run-id", ids[2], "--gpus", "2", "--steps", "7", "--allow-more-steps"])
    r = CC.compare(ck(ids[1]), ck(ids[2]), 2)
    assert not r["same"] and r["parts"]["model"]["different"] and r["parts"]["opt"]["different"], r
    fresh(ids[2])
    run(base + ["--run-id", ids[2], "--gpus", "2", "--ckpt-at", "3", "--stop-at", "4", "--keep-ckpts", "2"])      # --ckpt-at
    assert sorted(p.name for p in (OUT / ids[2] / "ckpt").iterdir()) == ["sharded", "sharded-step0000003", "step.json"]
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
    def raw(c): del c["ema"][big]
    with tempfile.TemporaryDirectory() as tmp:
        for what, needs in ((nan, "not finite"), (swap, "not what the GPUs held"), (lose, "only in the shards"), (raw, "missing, though it trains")):
            c = dict(ck, model={k: v.clone() for k, v in ck["model"].items()}, ema={k: v.clone() for k, v in ck["ema"].items()})
            what(c)
            torch.save(c, Path(tmp) / "bad.pt")
            r = C.check(Path(tmp) / "bad.pt", run / "ckpt" / "sharded", against=good, build=what is raw)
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


TESTS = [test_rank_slice, test_rank_balance, test_sort_buckets, test_sorted_gradients, test_fused_adamw, test_prefetch, test_all_speed_flags, test_flow_draws,
         test_stop_with_device_prefetch, test_balanced_run, test_uniform_video, test_gradients, test_value_clip, test_value_parts, test_outcome_balance, test_wrist_fsdp, test_lopsided_fsdp, test_launcher_waits_for_the_save, test_stop_from_outside, test_bf16_validation,
         test_bad_gradient_and_older_checkpoints, test_run_and_resume, test_speed_paths, test_video_all,
         test_wrist_run, test_two_wrist_run, test_latent_fsdp, test_past_fsdp, test_c1_gradients, test_two_backward_run, test_parallel_val, test_val_at_start, test_background_save, test_async_save_run,
         test_overfit]

TESTS += [test_stop_by_interrupt]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-k", default=None, help="only tests whose name contains this")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker in ("c1", "save"):      # speed patch C1's
        return worker_save() if args.worker == "save" else worker_sorted(c1=True)
    if args.worker:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        return {"gradients": worker_gradients, "value_clip": worker_value_clip, "balance": worker_balance, "wrist": worker_wrist,
                "latent": worker_latent, "past": worker_past, "sorted": worker_sorted, "fused": worker_fused, "prefetch": worker_prefetch,
                "lopsided": worker_lopsided, "value_parts": worker_value_parts}[args.worker]()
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
