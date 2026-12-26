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
"""What the options of V2.md, section 6c, save, on one 80 GB GPU with the real 4B shapes (random weights, made-up samples of
the launch's lengths). modal/V2_SPEED_G.md says what to look for. No run data is read or written: only the tokenizer, and the
Wan VAE's weights under --data-root.

  uv run stages/02-base-vla/speed_bench.py --data-root $OPI_DATA             # every part, about 15 minutes
  uv run stages/02-base-vla/speed_bench.py --part balance                    # no GPU: how even the shares of a step are
  uv run stages/02-base-vla/speed_bench.py --part steps --tiny --dev cpu     # a check of this script on a laptop

Parts:
  balance    a simulation of the launch's draws: the slowest of 8 GPUs with consecutive slices, with --balance-ranks and with
             --sort-buckets, and how much of the GPUs' padded tables holds tokens
  encoder    the Wan encoder: P8's path and --fuse-encoder in chunks of 8 and 32: ms, working memory, latent differences
  steps      encoder, forward and backward pass of one micro-batch of 32, each option on top of the last: ms, peak
             memory, and how far losses and gradients are from the first arm's (whose own second run is the yardstick)
  c1         the same for the flags of section 6e, on top of the launch's: --two-backward, --sparse-last-lm, --varlen-lm,
             --lm-checkpoint-skip auto for this card, --no-expert-checkpointing, --wan-prefetch
  experts    --fast-experts alone: the action expert's and the value expert's attention at the launch's shapes, forward and
             backward, with the boolean mask and without a mask tensor: ms a layer, and how far they are apart
  attention  the LM's attention alone, padded (as it is) and as one packed list (FlashAttention's variable-length form,
             not built into the model): whether that is worth building
Not in it: FSDP, the optimiser, the loader, and so --balance-ranks and the pinned batches. Those need the 8-GPU run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def say(part, **x):
    print("BENCH", json.dumps(dict(part=part, **x)), flush=True)


class Clock:
    def __init__(self, dev):
        self.cuda = dev == "cuda"

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def ms(self, f, rounds):
        out = []
        for _ in range(rounds):
            self.sync()
            t = time.perf_counter()
            f()
            self.sync()
            out.append(1000 * (time.perf_counter() - t))
        return round(float(np.median(out)), 1)

    def reset(self):
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def peak(self, base=0):
        return round((torch.cuda.max_memory_allocated() - base) / 2**30, 2) if self.cuda else None


# ---------- the shares of a step (no GPU) ----------
def launch_draws(rng, steps, batch=256, lengths=False):
    """Made-up draw costs [steps, batch], in LM tokens, with the shares V2_PREFLIGHT.md and v2_frames.py give for the launch:
    wrist views on 57% of the draws before 15% dropout (two of them on 27%: the two-arm stores), reasoning on 25% (half full text, a quarter the subtask), the
    encoder on 90%. A pair (a row and the one 0.8 s later) shares its source; the dropouts are each row's own. lengths: (the
    costs, each draw's LM tokens)."""
    import v2 as W
    C = W.DrawCosts
    pair = lambda p: np.repeat(rng.random((steps, batch // 2)) < p, 2, 1)
    own = lambda p: rng.random((steps, batch)) < p
    x = np.full((steps, batch), 256.0 + 40 + C.FAST)
    u = np.repeat(rng.random((steps, batch // 2)), 2, 1)
    wrist = ((u < 0.57).astype(int) + (u < 0.27)) * own(0.85)
    past = np.minimum(np.repeat(rng.integers(0, 12, (steps, batch // 2)), 2, 1), 5) * C.PAST_KEPT
    n = x + wrist * 256 + past * 16
    x += wrist * (256 + C.PICTURE)
    x += past * (16 + C.PAST)
    x += pair(0.9) * 3 * C.ENCODED
    mode = rng.random((steps, batch))
    text = pair(0.25) * np.where(mode < 0.5, rng.normal(380, 70, (steps, batch)).clip(120, 560), np.where(mode < 0.75, 14, 0))
    return (x + text, n + text) if lengths else x + text


def balance(a):
    import v2 as W
    from batches import SortBuckets, even_shares
    rng = np.random.default_rng(0)
    c = launch_draws(rng, 400)
    noise = rng.normal(0, 25, c.shape)              # what the estimate does not know: the prompt's and the codes' lengths
    real = c + noise
    before, mean = real.reshape(400, 8, 32).sum(2).max(1), real.sum(1) / 8
    after = np.array([max(x[p].sum() for p in even_shares(est, 8, 2)) for est, x in zip(c, real)])
    say("balance", slowest_over_mean=[round(float((x / mean).mean()), 3) for x in (before, after)], tokens_per_gpu=round(float(mean.mean())),
        saved_ms=round(0.06 * float((before - after).mean())), note="0.06 ms an LM token, forward and backward, on an H100")
    # --sort-buckets, on the same draws: real costs and lengths, cut by what the estimate knows
    c, n = launch_draws(np.random.default_rng(0), 400, lengths=True)
    known = {}
    cost = type("Known", (), dict(both=lambda self, draws: (known["c"], known["n"])))()
    s = SortBuckets(iter(()), 256, 0, 8, cost, balance=True)
    rows, took, out = [], 0.0, {k: [] for k in ("slices", "balance-ranks", "sort-buckets")}
    for k in range(len(c)):
        known.update(c=c[k], n=n[k])
        t = time.perf_counter()
        cut, *_ = s.shares([(j, j) for j in range(256)])
        took += time.perf_counter() - t
        rows += [len(p) for p in cut]
        for name, parts in (("slices", np.arange(256).reshape(8, 32)), ("balance-ranks", even_shares(c[k], 8, 2)), ("sort-buckets", cut)):
            out[name].append([s.load(p, real[k], n[k] + noise[k]) for p in parts])
    for name, x in out.items():
        x = np.array(x)                          # [steps, GPUs, (cost, slots, tokens)]
        say("balance", shares=name, tokens_fill=round(float(x[:, :, 2].sum() / x[:, :, 1].sum()), 3), slowest_over_mean=round(float((x[:, :, 0].max(1) / x[:, :, 0].mean(1)).mean()), 3),
            slowest_cost_ms=round(0.06 * float(x[:, :, 0].max(1).mean())), rows=[min(rows), max(rows)] if name == "sort-buckets" else 32)
    say("balance", cut_ms_of_cpu=round(1000 * took / len(c), 1))


# ---------- the encoder ----------
def encoder(a):
    import video_encoder as VE
    from common import Paths
    clock, frames = Clock(a.dev), torch.randint(0, 256, (96, 256, 256, 3), dtype=torch.uint8)
    frames = torch.nn.functional.interpolate(frames[:, ::16, ::16].permute(0, 3, 1, 2).float(), 256, mode="bicubic").clamp(0, 255)
    frames = frames.permute(0, 2, 3, 1).to(torch.uint8)[: 4 if a.tiny else 96].to(a.dev)
    ref = None
    for fuse in (False, True):
        for chunk in (8, 32):
            enc = VE.VideoEncoder("wan", a.dev, paths=Paths(a.data_root), chunk=chunk, fuse=fuse)
            t = time.time()
            z = enc(frames)
            clock.sync()
            first = time.time() - t
            enc(frames)
            clock.reset()
            base = torch.cuda.memory_allocated() if clock.cuda else 0
            ms = clock.ms(lambda: enc(frames), a.rounds)
            ref = z if ref is None else ref
            say("encoder", fuse=fuse, chunk=chunk, frames=len(frames), ms=ms, first_call_s=round(first, 1), work_gib=clock.peak(base),
                max_diff=float((z.float() - ref.float()).abs().max()), rms_diff=float((z.float() - ref.float()).pow(2).mean().sqrt()),
                latent_std=round(float(ref.float().std()), 3), fallbacks=enc.fallbacks)
            del enc


# ---------- the step on one GPU ----------
def micro_batch(tiny, n):
    """n samples of the smoke data at the launch's lengths: up to five past frames, a wrist view on half (two of them
    on a quarter), the reasoning
    text on a quarter, video targets on all."""
    import smoke_data
    import test_v2 as T2
    import train as T
    import v2 as W
    import vla as V
    from batches import Prompter
    from common import REVISIONS, Paths
    from latents import LatentCache
    from transformers import AutoTokenizer
    if not T2.DATA.exists():               # never over a folder that is there
        smoke_data.make_root(T2.DATA)
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--wrist", "1", "--fail-policy", "none"])
    a.tiny = tiny
    s = T.v2_settings(a)
    repo = V.LMS["qwen3-4b"]["tokenizer"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), "qwen3-4b")
    src = T2.source(outcomes={}, fps=5)
    src.latents = LatentCache(paths=Paths(T2.DATA))
    has = np.flatnonzero(np.isin(src.f.ep, src.latents.episodes("train")) & (src.f.row_len - 1 - src.f.frame >= 10))
    ex = []
    for k in range(n):
        i = int(has[(k * 7) % len(has)])
        e = W.v2_example(p, T2.with_wrist(src.get(i), i, [2, 0, 1, 0][k % 4]), s, None, mode="full" if k % 4 == 0 else "none")
        e.update(neg_pick=k % 4 == 1, neg_seed=k)
        ex.append(e)
    b = W.collate(ex)
    b.pop("video_frames", None)
    frames = torch.from_numpy(np.stack([x["image"] for x in ex for _ in range(3)]))
    return a, s, b, frames


def steps(a, c1=False):
    import fast_lm as FL
    import train as T
    import v2 as W
    import video_encoder as VE
    import vla as V
    from common import Paths
    clock, n = Clock(a.dev), 6 if a.tiny else 32
    if clock.cuda:                         # as train.py
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    args, s, b0, frames = micro_batch(a.tiny, n)
    m = V.build_from_args(args, weights="random").to(a.dev).train()
    m.lm.word_table.requires_grad_(False)
    m.uniform_video = True
    with torch.no_grad():                 # the parts that start at zero get small weights, so that a difference would show
        for q in m.parameters():
            if q.numel() and not bool(q.any()):
                q.normal_(0, 0.02)
    teacher = V.EmaTeacher(m).to(a.dev)
    raw = frames
    b, frames = T.to_device(dict(b0, **V.host_parts(b0)), a.dev), frames.to(a.dev)
    say("batch", rows=n, tokens=int(b0["attn"].sum()), padded=b0["ids"].numel(), frames=len(frames))
    kind = "tiny" if a.tiny else "wan"
    encs = {f: VE.VideoEncoder(kind, a.dev, paths=Paths(a.data_root) if a.data_root else None, chunk=c, fuse=f) for f, c in ((False, 8), (True, 32))}
    tr = W.Trainer(m, s, quality_start=750_001).to(a.dev)
    if clock.cuda:
        FL.turn_on_compile()
    vis = FL.attach_vision(m.vision)
    kept = {}
    # (name, advantages read later, fused encoder, fused SigLIP, expert recomputed, LM layers kept, section 6e's flags)
    arms = [("before: the advantages read in the step", 0, 0, 0, 1, 0), ("today", 1, 0, 0, 1, 0), ("+ --fuse-encoder 1, chunk 32", 1, 1, 0, 1, 0),
            ("+ --fuse-vision 1", 1, 1, 1, 1, 0), ("+ --no-expert-checkpointing", 1, 1, 1, 0, 0)]
    arms += [(f"+ --lm-checkpoint-skip {k}", 1, 1, 1, 0, k) for k in ((1,) if a.tiny else (4, 8, 10))]
    arms = [(*x, ()) for x in arms]
    part, words = "c1" if c1 else "steps", ("fast_sum", "reason_sum", "vit_sum")
    if c1:
        layers = len(m.lm.hf.model.layers)
        gib = torch.cuda.get_device_properties(0).total_memory / 2**30 if clock.cuda else 0
        auto = {two: T.auto_lm_skip(gib, layers, two) if clock.cuda else 2 for two in (False, True)}
        less = T.to_device(dict(b0, **V.host_parts(b0, True)), a.dev)
        ok, why = FL.turn_on_varlen(a.dev, compiled=clock.cuda)
        FL.VARLEN.clear()
        say(part, card_gib=round(gib, 1), varlen_works=ok, varlen=why, last_layer_reads=f"{len(less['reads_in']) / sum(less['lengths']):.1%} of the tokens")
        from batches import DeviceFeed
        feed = DeviceFeed(a.dev)
        feed.line("video", lambda: [dict(frames=raw)], finish=lambda x: dict(z=encs[True].encode(x["frames"], [])))
        first, two, three = min(4, layers), ("two",), ("two", "sparse")
        full = three + (("varlen",) if ok else ())
        arms = [(f"the launch, --lm-checkpoint-skip {first}", 1, 1, 0, 1, first, ()), (f"skip auto: {auto[False]}", 1, 1, 0, 1, auto[False], ()),
                (f"skip {first}, --two-backward 1", 1, 1, 0, 1, first, two), (f"+ skip auto: {auto[True]}", 1, 1, 0, 1, auto[True], two),
                ("+ --sparse-last-lm 1", 1, 1, 0, 1, auto[True], three)] + ([("+ --varlen-lm 1", 1, 1, 0, 1, auto[True], full)] if ok else []) + [
                ("+ --wan-prefetch 1", 1, 1, 0, 1, auto[True], full + ("ahead",)), ("+ --no-expert-checkpointing", 1, 1, 0, 0, auto[True], full + ("ahead",))]

    def step(arm):
        _, later, enc, eyes, again, skip, on = arm
        FL.VARLEN[:] = ["flash"] if "varlen" in on else []
        tr.last_step = 750_000 if later else 750_002          # past quality_start: ranks_needed, so the step waits for them
        FL.COMPILED.pop(FL.vision_layer, None)
        if eyes and vis and clock.cuda:
            FL.COMPILED[FL.vision_layer] = kept
        V.enable_checkpointing(m, skip)
        m.expert.checkpoint = bool(again)
        m.zero_grad(set_to_none=True)
        torch.manual_seed(0)
        if "ahead" in on:
            feed.next("video")
        else:
            encs[bool(enc)](frames)
        more = dict(lm_back=lambda o: (sum(o[k] for k in words) / n).backward()) if "two" in on else {}
        with torch.autocast(a.dev, torch.bfloat16):
            o = tr.robot_loss(dict(less if "sparse" in on else b), torch.Generator().manual_seed(1), 5, video_gen=torch.Generator().manual_seed(2), teacher=teacher, **more)
            loss = sum(o[k] for k in ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum") if k in o) / n
        loss.backward()
        if "ahead" in on:
            feed.idle()                        # the next step's latents belong to this step's time
        return V.numbers(o)

    alive, ref, grads = [], None, None
    for arm in [arms[0], *arms]:           # the first one twice: how far two runs of the same code are apart
        try:
            for _ in range(3):
                o = step(arm)              # the first two compile
            if ref is None:
                ref, grads = o, {k: q.grad.detach().float().to("cpu", copy=True) for k, q in m.named_parameters() if q.grad is not None}
                continue
            off = {}
            for k, q in m.named_parameters():
                if q.grad is not None:
                    x = off.setdefault(k.split(".")[0], [0.0, 0.0])
                    g = grads[k].to(a.dev)
                    x[0] += float((q.grad.float() - g).pow(2).sum())
                    x[1] += float(g.pow(2).sum())
            say(part + ", equality" if c1 else "equality", arm=arm[0], losses={k: float(f"{abs(o[k] - x) / max(abs(x), 1e-3):.2g}") for k, x in ref.items() if k.endswith("_sum") and np.isscalar(x)},
                gradient_relative_l2={k: float(f"{(x / max(y, 1e-30)) ** 0.5:.2g}") for k, (x, y) in off.items()})
            alive.append(arm)
        except torch.cuda.OutOfMemoryError:
            m.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            say(part, arm=arm[0], out_of_memory=True)
    times = {arm: [] for arm in alive}
    for r in range(a.rounds):              # the arms take turns, forwards and backwards
        for arm in alive if r % 2 == 0 else alive[::-1]:
            times[arm].append(clock.ms(lambda: step(arm), 1))
    for arm in alive:
        clock.reset()
        step(arm)
        say(part, arm=arm[0], ms=round(float(np.median(times[arm])), 1), low=min(times[arm]), high=max(times[arm]), peak_gib=clock.peak())
    if c1:
        feed.close()
    FL.VARLEN.clear()


# ---------- attention: padded against packed ----------
def attention(a):
    if a.dev != "cuda":
        return say("attention", skipped="FlashAttention needs a GPU")
    rng, clock = np.random.default_rng(0), Clock(a.dev)
    n = np.where(rng.random(32) < 0.15, 1000, np.where(rng.random(32) < 0.5, 650, 380)) + rng.integers(0, 40, 32)
    B, L, T = len(n), int(n.max()), int(n.sum())
    at = torch.from_numpy(np.concatenate([i * L + np.arange(k) for i, k in enumerate(n)])).to(a.dev)
    make = lambda h: torch.randn(T, h, 128, device=a.dev, dtype=torch.bfloat16)
    q, k, v = make(32), make(8), make(8)
    cum = torch.from_numpy(np.r_[0, np.cumsum(n)]).to(a.dev, torch.int32)
    w = make(32)

    def padded(q, k, v):
        import fast_lm as FL
        grid = lambda t: FL.Put.apply(t, at, B * L).unflatten(0, (B, L)).transpose(1, 2)
        x = torch.nn.functional.scaled_dot_product_attention(grid(q), grid(k), grid(v), is_causal=True, enable_gqa=True)
        return FL.Take.apply(x.transpose(1, 2).flatten(0, 1), at)

    def packed(q, k, v):
        return torch.ops.aten._flash_attention_forward(q, k, v, cum, cum, L, L, 0.0, True, False)[0]
    got = {}
    for name, f in (("padded", padded), ("packed", packed)):
        def go():
            xs = [t.detach().requires_grad_() for t in (q, k, v)]
            y = f(*xs)
            (y * w).sum().backward()
            got[name] = [y.detach().float(), *(t.grad.float() for t in xs)]
        try:
            go()
            say("attention", what=name, ms_a_layer=clock.ms(go, 30), tokens=T, padded_tokens=B * L)
        except Exception as e:             # an internal call of torch: its form can change between versions
            say("attention", what=name, failed=str(e)[:300])
    if len(got) == 2:
        say("attention", relative_difference=[float((x - y).norm() / y.norm()) for x, y in zip(got["packed"], got["padded"])])


# ---------- the experts' attention: with and without a mask tensor ----------
def experts(a):
    import fast_lm as FL
    far, flash = FL.check_unmask(a.dev)
    say("experts", check=dict(difference=far, flash_attention_takes_it=flash))
    clock, dt, g = Clock(a.dev), torch.bfloat16 if a.dev == "cuda" else torch.float32, torch.Generator().manual_seed(0)
    B, L = (4, 200) if a.tiny else (32, 933)
    for name, groups, heads, kv in (("action expert, video rows", [8, 8, 64, 128], 16, 8), ("value expert", [1, 8, 1], 16, 8)):
        n = sum(groups)
        length = torch.randint(L // 3, L + 1, (B,), generator=g)
        allowed = torch.cat([(torch.arange(L)[None] < length[:, None])[:, None].expand(B, len(groups), L), torch.ones(B, len(groups), n, dtype=torch.bool)], -1).clone()
        allowed[:, 0, L + groups[0]:] = False                       # the first rows read themselves only
        mask = torch.repeat_interleave(allowed, torch.tensor(groups), 1)[:, None].to(a.dev)
        xs = [torch.randn(B, h, t, 128, generator=g).to(a.dev, dt) for h, t in ((heads, n), (kv, L + n), (kv, L + n))]
        w, got = torch.randn(B, heads, n, 128, generator=g).to(a.dev, dt), {}
        for how, rule in (("boolean mask", mask), ("no mask tensor", FL.unmask(mask, groups))):
            def go():
                q = [x.detach().requires_grad_() for x in xs]
                y = FL.attend(*q, rule, True)
                (y * w).sum().backward()
                got[how] = [y.detach().float(), *(x.grad.float() for x in q)]
            go()
            say("experts", what=name, how=how, ms_a_layer=clock.ms(go, 30))
        say("experts", what=name, relative_difference=[float((x - y).norm() / y.norm()) for x, y in zip(*list(got.values())[::-1])])


PARTS = dict(balance=balance, encoder=encoder, steps=steps, c1=lambda a: steps(a, c1=True), experts=experts, attention=attention)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", default=None, choices=list(PARTS), help="default: all of them")
    ap.add_argument("--dev", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--data-root", default=None, help="the data root that holds the Wan VAE's weights (p8_latents.py --fetch)")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--tiny", action="store_true", help="the small random model (a check of this script)")
    args = ap.parse_args()
    for name in [args.part] if args.part else PARTS:
        PARTS[name](args)
    print("BENCH DONE", flush=True)
