"""The training step before and after the speed-ups of 25 December, on one H100 with the real 4B shapes (random weights,
made-up samples of the real lengths; no run data is read, only the Wan VAE's weights and the tokenizer):

  MODAL_ENVIRONMENT=tarun modal run --detach stages/02-base-vla/modal/v2_step_bench.py

One process holds one model. Each arm switches one more change on, and the arms take turns on the same micro-batch of 32,
so the numbers differ by the change alone. Timed: the Wan encoder, the forward and the backward pass of a step without
image-text. Not in it: FSDP, the optimiser, the loader. V2_PREFLIGHT.md has the results.
Locally, on the CPU with the tiny model: python stages/02-base-vla/modal/v2_step_bench.py --tiny --dev cpu   (or mps)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "/root/open-pi"


# ---------------------------------------------------------------- the measurement (runs in the training environment)
def bench(tiny: bool, rounds: int, wan_root: str | None, dev: str):
    import contextlib

    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    import torch
    import torch.nn.functional as F
    import fast_lm as FL
    import smoke_data
    import test_v2 as T2
    import train as T
    import v2 as W
    import video_encoder as VE
    import vla as V
    from batches import Prompter
    from common import Paths, REVISIONS
    from latents import LatentCache
    from transformers import AutoTokenizer
    cuda = dev == "cuda"
    if cuda:                               # as train.py
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    say = lambda k, **x: print("BENCH", json.dumps(dict(part=k, **x)), flush=True)
    sync = torch.cuda.synchronize if cuda else torch.mps.synchronize if dev == "mps" else (lambda: None)
    smoke_data.make_root(T2.DATA)
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--wrist", "1", "--fail-policy", "none"])
    a.tiny = tiny
    s = T.v2_settings(a)
    t0 = time.time()
    m = V.build_from_args(a, weights="random").to(dev).train()
    m.lm.word_table.requires_grad_(False)
    m.uniform_video = True
    V.enable_checkpointing(m)
    m.expert.checkpoint = True
    with torch.no_grad():                 # the parts that start at zero get small weights, so that a difference would show
        for k, q in m.named_parameters():
            if q.numel() and not bool(q.any()):
                q.normal_(0, 0.02)
    teacher = V.EmaTeacher(m).to(dev)
    say("model", seconds=round(time.time() - t0), billions=round(sum(p.numel() for p in m.parameters()) / 1e9, 2))

    # 32 samples: five past frames, a wrist view on 57% (two on 27%), the whole reasoning on 25%, video on all, three frames each to encode
    repo = V.LMS["qwen3-4b"]["tokenizer"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), "qwen3-4b")
    src = T2.source(outcomes={}, fps=5)
    src.latents = LatentCache(paths=Paths(T2.DATA))
    has = np.flatnonzero(np.isin(src.f.ep, src.latents.episodes("train")) & (src.f.row_len - 1 - src.f.frame >= 10))
    ex = []
    n = 6 if tiny else 32
    for k in range(n):
        i = int(has[(k * 7) % len(has)])
        r = T2.with_wrist(src.get(i), i, [2, 1, 2, 1, 0, 0, 0][k % 7])
        e = W.v2_example(p, r, s, None, mode="full" if k % 4 == 0 else "none")
        e.update(neg_pick=k % 4 == 1, neg_seed=k)
        ex.append(e)
    b0 = W.collate(ex)
    b0 = {k: v for k, v in b0.items() if k != "video_frames"}
    b = dict(b0, **V.host_parts(b0))
    b = T.to_device(b, dev)
    frames = torch.from_numpy(np.stack([x["image"] for x in ex for _ in range(3)])).to(dev)
    say("batch", rows=n, tokens=int(b0["attn"].sum()), value_tokens=int(b0["vlen"].sum()), padded=b0["ids"].numel(),
        reason_tokens=int((b0["reason_tgt"] >= 0).sum()), frames=len(frames))

    # the old paths, as they were at 0895bb5
    new_logits, new_share = V.LanguageModel.logits, W.Trainer.one_lm_pass

    def old_logits(lm, h):
        out = lm.hf.lm_head(h)
        out = out.index_copy(-1, lm.marker_ids, F.linear(h, lm.markers.to(h.dtype)).to(out.dtype))
        return out / lm.logits_scaling

    enc = VE.VideoEncoder("wan" if cuda else "tiny", dev, paths=Paths(wan_root) if wan_root else None)

    def old_encode(x, chunk=8):
        with torch.autocast(dev, enabled=False):
            out = torch.cat([(enc.net.encode(y) if cuda else enc.net(y)).to(torch.float16).clone() for y in x.split(chunk)])
        sync()
        return out

    def new_encode(x, chunk):
        enc.chunk = chunk
        return enc(x)

    amp = torch.autocast(dev, torch.bfloat16)
    tr = W.Trainer(m, s, quality_start=750_001).to(dev)
    ARMS = ["old", "one LM pass", "+ logits in place", "+ encoder reads once", "+ encoder chunk 32", "+ compiled SigLIP"]

    def step(arm):
        W.Trainer.one_lm_pass = new_share if arm >= 1 else (lambda *x: False)
        tr.last_step = 750_000 if arm >= 1 else None
        V.LanguageModel.logits = new_logits if arm >= 2 else old_logits
        FL.COMPILED.pop(FL.vision_layer, None) if arm < 5 else FL.COMPILED.setdefault(FL.vision_layer, kept)
        m.zero_grad(set_to_none=True)
        torch.manual_seed(0)
        with amp:
            z = old_encode(frames) if arm < 3 else new_encode(frames, 32 if arm >= 4 else 8)
            assert z.shape[0] == len(frames)
            o = tr.robot_loss(dict(b), torch.Generator().manual_seed(1), 5, video_gen=torch.Generator().manual_seed(2), teacher=teacher)
            loss = sum(o[k] for k in ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum") if k in o) / n
        loss.backward()
        return V.numbers(o)

    def part(f):
        """A part that fails is printed, and the others still run."""
        try:
            f()
        except Exception:
            import traceback
            print("BENCH FAILED", f.__name__, traceback.format_exc()[-1500:], flush=True)

    # the encoder alone
    ms = lambda f, k=5: (f(), [t for t in [_time(f, sync) for _ in range(k)]])[1]
    def encoder():
        ref = old_encode(frames)
        for name, f in [("old, 8", lambda: old_encode(frames))] + [(f"new, {c}", (lambda c: lambda: new_encode(frames, c))(c))
                                                                    for c in (8, 16, 32, 64)]:
            torch.cuda.empty_cache()
            f()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t = ms(f, 4)
            z = f()
            say("encoder", what=name, ms=round(float(np.median(t)), 1), work_gib=round((torch.cuda.max_memory_allocated() - base) / 2**30, 2),
                same=bool(torch.equal(z, ref)), max_diff=float((z.float() - ref.float()).abs().max()), spread=round(float(ref.float().std()), 3),
                fallbacks=enc.fallbacks)
        torch.cuda.empty_cache()
        enc.seconds = 0.0
        new_encode(frames, 8)
        say("encoder's own clock", ms=round(1000 * enc.seconds, 1))
    if cuda:
        part(encoder)

    # the whole step
    if cuda:
        FL.turn_on_compile()
    assert FL.attach_vision(m.vision)
    kept = {}
    def steps():
        for arm in range(len(ARMS)):
            for k in range(3):
                t0 = time.time()
                step(arm)
                sync()
                say("warm-up", arm=ARMS[arm], seconds=round(time.time() - t0, 2))
        times = {k: [] for k in range(len(ARMS))}
        for r in range(rounds):
            for arm in times if r % 2 == 0 else reversed(times):
                times[arm].append(_time(lambda: step(arm), sync))
        for arm, t in times.items():
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                step(arm)
            say("step", arm=ARMS[arm], ms=round(float(np.median(t)), 1), low=round(min(t), 1), high=round(max(t), 1),
                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else None)
    part(steps)

    # the same losses and gradients on the GPU: against the old path, whose own second run is the yardstick
    def equality():
        keep = lambda: {k: q.grad.detach().float().to("cpu", copy=True) for k, q in m.named_parameters() if q.grad is not None}
        o0 = step(0)
        g0 = keep()
        top = {}
        for k, g in g0.items():
            top[k.split(".")[0]] = max(top.get(k.split(".")[0], 0.0), float(g.abs().max()))
        for arm in (0, 1, 2, 3, 5):
            o1 = step(arm)
            num = {k: float(np.max(np.abs(np.subtract(o1[k], o0[k])) / np.maximum(np.abs(o0[k]), 1e-3))) for k in o0 if k.endswith("_sum")}
            off, cos, leak = {}, {}, 0
            for k, q in m.named_parameters():
                if (q.grad is None) != (k not in g0):
                    leak += 1
                elif q.grad is not None:
                    w = k.split(".")[0]
                    g = g0[k].to(dev)
                    d = (q.grad.float() - g)
                    x = off.setdefault(w, [0.0, 0.0])
                    x[0] += float(d.pow(2).sum())
                    x[1] += float(g.pow(2).sum())
            say("equality", arm=ARMS[arm], against="old", losses={k: float(f"{v:.2g}") for k, v in num.items()}, other_gradients=leak,
                gradient_relative_l2={k: float(f"{(x / max(y, 1e-30)) ** 0.5:.2g}") for k, (x, y) in off.items()})
    part(equality)

    # the clip's norms, on an eighth of every gradient, as one of 8 GPUs holds them
    def clip():
        gs = [q.grad.reshape(-1)[: max(1, q.grad.numel() // 8)] for q in m.parameters() if q.grad is not None]
        old = lambda: float(sum((g.float().pow(2).sum() for g in gs), torch.zeros((), device=dev)))
        new = lambda: float(torch.stack(torch._foreach_norm([g.float() for g in gs])).pow(2).sum())
        true = float(sum((g.double() if cuda else g.cpu().double()).pow(2).sum() for g in gs))
        say("clip", tensors=len(gs), old_ms=round(float(np.median(ms(old))), 2), new_ms=round(float(np.median(ms(new))), 2),
            old_off=old() / true - 1, new_off=new() / true - 1)
    part(clip)

    # word_ce on one full piece of 2,048 positions (an image-text micro-batch has about that many)
    def words():
        h = torch.randn(64 if tiny else 2048, m.lm.width, device=dev)
        tgt = torch.randint(0, 150_000, (len(h),), device=dev)

        def ce():
            x = h.clone().requires_grad_()
            with amp:
                V.word_ce(m.lm, x, tgt)[0].backward()
        for name, f in (("old", old_logits), ("new", new_logits), ("old", old_logits), ("new", new_logits)):
            V.LanguageModel.logits = f
            ce()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            t = ms(ce, 10)
            say("word_ce", what=name, ms=round(float(np.median(t)), 2), work_gib=round((torch.cuda.max_memory_allocated() - base) / 2**30, 2) if cuda else None)
    part(words)

    print("BENCH DONE", flush=True)


def _time(f, sync):
    sync()
    t0 = time.perf_counter()
    f()
    sync()
    return 1000 * (time.perf_counter() - t0)


# ---------------------------------------------------------------- Modal
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiny", action="store_true", help="the small random model on the CPU (a check of this script)")
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--wan-root", default=None, help="the data root that holds raw/weights/<the Wan VAE>")
    x = ap.parse_args()
    bench(x.tiny, x.rounds, x.wan_root, x.dev)
else:
    import modal

    sys.path[:0] = [str(HERE), f"{REPO}/stages/02-base-vla/modal"]
    import v2_gates as Gt  # noqa: E402  (the image)

    app = modal.App("open-pi-v2-step-bench")

    @app.function(image=Gt.image, gpu="H100!", cpu=8.0, memory=65536, timeout=17 * 60, single_use_containers=True, max_containers=1,
                  volumes={Gt.DATA: modal.Volume.from_name("opi-data", create_if_missing=False, version=2).read_only()})
    def one(rounds: int):
        import os
        import subprocess
        e = dict(os.environ, HF_HOME=f"{Gt.DATA}/hf-home", HF_HUB_OFFLINE="1", PYTHONWARNINGS="ignore",
                 PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        subprocess.run(["timeout", "--signal=KILL", "960", Gt.VENV, f"{REPO}/stages/02-base-vla/modal/v2_step_bench.py", "--rounds", str(rounds),
                        "--wan-root", Gt.BASE], cwd=REPO, env=e, check=True)

    @app.local_entrypoint()
    def main(rounds: int = 8):
        one.remote(rounds)
