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
"""train.py --fp8-lm 1 against bf16 on one GPU, before any training run uses it (the speed audit, item 2.4).

The v2 step (v2.Trainer.robot_loss, as speed_bench.py runs it: packed LM, compiled layers, recomputation on) on 3
micro-batches of the launch's lengths, each twice: bf16, then with the LM's seven products in FP8. It reports, per
micro-batch: each loss term's relative difference; per LM layer, the cosine of the FP8 gradient against bf16's (all
the layer's weights, and its worst single matrix); the same for the other parts (vision, projector, experts). Then the
step time (ms, median over --rounds, the arms taking turns) and the peak memory (GiB) of each arm. A second bf16 pass
of micro-batch 0 gives the yardstick: how far two bf16 runs of the same code are apart.

Weights: the pretrained Qwen3 and SigLIP 2 from the Hub (default), or a stage-2a final.pt (--init), as train.py starts
2b from it; the new parts (action expert, video, value) random, as at the start of 2b. Samples: speed_bench.py's: the
real tokenizer and prompt layout at the launch's lengths (past frames, a wrist view on half, the reasoning text on a
quarter, video targets on all), made-up pictures and actions. They are written into a fresh folder of their own
(--scratch; never a real data root). Real data is the job of the 2,000-step A/B (the report has its commands).

  uv run stages/02-base-vla/fp8_check.py                                  # one Hopper GPU, pretrained 4B, ~10 minutes
  uv run stages/02-base-vla/fp8_check.py --init outputs/stage2/s2a-qwen3-4b-1/final.pt --out fp8_check.json
  OPI_TEST_FP8_CPU=1 uv run stages/02-base-vla/fp8_check.py --tiny --dev cpu  # a check of this script on a laptop

Pass: every LM layer's gradient cosine >= --min-cos (0.999, the audit's bar) and every loss term within 1%.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TERMS = ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum")


def say(part, **x):
    print("FP8CHECK", json.dumps(dict(part=part, **x), default=float), flush=True)


def micro_batches(a, root, count):
    """count micro-batches of a.rows samples, as speed_bench.micro_batch builds one, each from other episodes."""
    import smoke_data
    import test_v2 as T2
    import train as T
    import v2 as W
    import vla as V
    from latents import LatentCache
    from common import Paths
    T2.DATA = root
    smoke_data.make_root(root)              # a fresh folder (main() made it): made-up frames, actions and latents
    args = T.parse_args(["--stage", "2b", "--recipe", "v2", "--lm", a.lm, "--wrist", "1", "--fail-policy", "none",
                         "--init", a.init or "none", "--seed", str(a.seed)])
    args.tiny = a.tiny
    s = T.v2_settings(args)
    p = T.make_prompter(args.lm, V.PROJECTOR_TOKENS[args.projector])
    src = T2.source(outcomes={}, fps=5)
    src.latents = LatentCache(paths=Paths(root))
    has = np.flatnonzero(np.isin(src.f.ep, src.latents.episodes("train")) & (src.f.row_len - 1 - src.f.frame >= 10))
    out = []
    for j in range(count):
        ex = []
        for k in range(a.rows):
            i = int(has[(k * 7 + j * 131) % len(has)])
            e = W.v2_example(p, T2.with_wrist(src.get(i), i, k % 2 == 0), s, None, mode="full" if k % 4 == 0 else "none")
            e.update(neg_pick=k % 4 == 1, neg_seed=k + 1000 * j)
            ex.append(e)
        b = W.collate(ex)
        b.pop("video_frames", None)
        out.append(b)
    return args, s, out


def build(a, args, dev):
    import train as T
    import vla as V
    if a.tiny:
        m = V.build_from_args(args, weights="random")
    elif a.init:
        m, what = T.build_model(args, dev)
        say("weights", what=what)
    else:
        m = V.build_from_args(args, weights="hub")
        say("weights", what=f"the pretrained {args.lm} and SigLIP 2 (Hub); new parts random")
    m = m.to(dev).train()
    m.lm.word_table.requires_grad_(False)
    m.uniform_video = True
    with torch.no_grad():                   # the parts that start at zero get small weights, so that their gradients show
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        for q in m.parameters():
            if q.numel() and not bool(q.any()):
                q.copy_(torch.randn(q.shape, generator=g).to(q) * 0.02)
    return m


def groups(m):
    """name -> group: LM layer i as "lm.i", everything else by its first part ("vision", "expert", ...)."""
    out = {}
    for k, q in m.named_parameters():
        if q.requires_grad:
            out[k] = f"lm.{int(k.split('.')[4]):02d}" if k.startswith("lm.hf.model.layers.") else k.split(".")[0]
    return out


def compare(m, ref, grp):
    """Per group: the cosine of the current gradient against ref's, and the worst single tensor's (LM: its matrices)."""
    acc, worst = {}, {}
    for k, q in m.named_parameters():
        if q.grad is None or k not in ref:
            continue
        g1, g0 = q.grad.detach().float().flatten(), ref[k].to(q.device, non_blocking=True).float().flatten()
        d, n1, n0 = float(g1 @ g0), float(g1 @ g1), float(g0 @ g0)
        x = acc.setdefault(grp[k], [0.0, 0.0, 0.0])
        x[0], x[1], x[2] = x[0] + d, x[1] + n1, x[2] + n0
        if n0 > 0 and q.dim() == 2:
            c = d / max((n1 * n0) ** 0.5, 1e-30)
            if grp[k] not in worst or c < worst[grp[k]][0]:
                worst[grp[k]] = (c, k.split(".")[-2])
    cos = {g: x[0] / max((x[1] * x[2]) ** 0.5, 1e-30) for g, x in acc.items() if x[2] > 0}
    return cos, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lm", default="qwen3-4b")
    ap.add_argument("--init", default=None, help="a stage-2a final.pt of this --lm (default: the Hub's pretrained weights)")
    ap.add_argument("--rows", type=int, default=32, help="samples per micro-batch (the launch: 32 per GPU)")
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=8, help="timed steps per arm")
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tiny", action="store_true", help="the small random model (a check of this script)")
    ap.add_argument("--no-compile", action="store_true", help="the layers as plain functions (FP8 is then slow)")
    ap.add_argument("--scratch", default=None, help="a new folder for the made-up samples (default: a temporary one, removed)")
    ap.add_argument("--out", default=None, help="also write the report here as JSON")
    a = ap.parse_args()
    if a.tiny:
        a.rows = min(a.rows, 6)
    import fast_lm as FL
    import v2 as W
    import vla as V
    import train as T
    why = FL.fp8_refusal(a.dev)
    if why:
        raise SystemExit(f"fp8_check: {why}")
    if a.dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        say("gpu", name=torch.cuda.get_device_name(), capability=".".join(map(str, torch.cuda.get_device_capability())),
            torch=torch.__version__)
    tmp = Path(a.scratch) if a.scratch else Path(tempfile.mkdtemp(prefix="opi-fp8check-"))
    root = tmp / "data"
    if root.exists():
        raise SystemExit(f"fp8_check: {root} exists; give --scratch a new folder (the made-up samples are written there)")
    try:
        args, s, batches = micro_batches(a, root, a.batches)
        say("batches", rows=a.rows, tokens=[int(b["attn"].sum()) for b in batches], padded=[int(b["ids"].numel()) for b in batches])
        m = build(a, args, a.dev)
        teacher = V.EmaTeacher(m).to(a.dev)
        tr = W.Trainer(m, s, quality_start=750_001).to(a.dev)
        V.enable_checkpointing(m)               # as the launch: the LM and SigLIP recompute, the action expert too
        m.expert.checkpoint = True
        if a.dev == "cuda" and not a.no_compile:
            FL.turn_on_compile()
        grp = groups(m)
        dev_batches = [T.to_device(dict(b, **V.host_parts(b)), a.dev) for b in batches]
        n = a.rows

        def step(j, fp8):
            FL.turn_on_fp8(fp8)
            try:
                m.zero_grad(set_to_none=True)
                torch.manual_seed(a.seed)
                tr.last_step = 750_000
                with torch.autocast(a.dev, torch.bfloat16):
                    o = tr.robot_loss(dict(dev_batches[j]), torch.Generator().manual_seed(1), 5,
                                      video_gen=torch.Generator().manual_seed(2), teacher=teacher)
                    loss = sum(o[k] for k in TERMS if k in o) / n
                loss.backward()
                return {k: v for k, v in V.numbers(o).items() if k in TERMS}
            finally:
                FL.turn_on_fp8(False)

        def grads():
            return {k: q.grad.detach().to("cpu", copy=True) for k, q in m.named_parameters() if q.grad is not None}

        report = dict(gpu=torch.cuda.get_device_name() if a.dev == "cuda" else "cpu", lm=a.lm, init=a.init or "hub",
                      rows=a.rows, min_cos=a.min_cos, batches=[])
        t0 = time.time()
        for fp8 in (False, True):               # compile both versions first (two calls: with and without the cache)
            for _ in range(2):
                step(0, fp8)
        say("warm-up", seconds=round(time.time() - t0, 1), compiled=a.dev == "cuda" and not a.no_compile)
        for j in range(a.batches):
            o0 = step(j, False)
            ref = grads()
            if j == 0:                          # the yardstick: bf16 against bf16
                oy = step(j, False)
                cy, _ = compare(m, ref, grp)
                report["bf16_twice"] = dict(worst_loss=max(abs(oy[k] - o0[k]) / max(abs(o0[k]), 1e-3) for k in o0),
                                            worst_lm_cos=min(v for g, v in cy.items() if g.startswith("lm.")),
                                            worst_other_cos=min((v for g, v in cy.items() if not g.startswith("lm.")), default=1.0))
                say("yardstick", **report["bf16_twice"])
            o1 = step(j, True)
            cos, worst = compare(m, ref, grp)
            rel = {k: abs(o1[k] - o0[k]) / max(abs(o0[k]), 1e-3) for k in o0}
            lm = {g: v for g, v in cos.items() if g.startswith("lm.")}
            row = dict(batch=j, losses_bf16=o0, losses_fp8=o1, loss_rel_diff=rel, lm_layer_cos=lm,
                       lm_worst_matrix={g: dict(cos=c, name=nm) for g, (c, nm) in worst.items() if g.startswith("lm.")},
                       other_cos={g: v for g, v in cos.items() if not g.startswith("lm.")})
            report["batches"].append(row)
            say("batch", batch=j, worst_loss=max(rel.values()), worst_lm_layer=min(lm, key=lm.get), worst_lm_cos=min(lm.values()),
                mean_lm_cos=float(np.mean(list(lm.values()))), other_cos=row["other_cos"])
            del ref
        times = {False: [], True: []}
        cuda = a.dev == "cuda"
        for r in range(a.rounds):               # the arms take turns, forwards and backwards
            for fp8 in ((False, True) if r % 2 == 0 else (True, False)):
                if cuda:
                    torch.cuda.synchronize()
                t = time.perf_counter()
                step(r % a.batches, fp8)
                if cuda:
                    torch.cuda.synchronize()
                times[fp8].append((time.perf_counter() - t) * 1000)
        peak = {}
        for fp8 in (False, True):
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            step(0, fp8)
            peak[fp8] = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None
        arms = {name: dict(ms=float(np.median(times[f])), low=float(min(times[f])), high=float(max(times[f])), peak_gib=peak[f])
                for name, f in (("bf16", False), ("fp8", True))}
        arms["speedup"] = arms["bf16"]["ms"] / arms["fp8"]["ms"]
        report["time"] = arms
        say("time", **arms)
        worst_cos = min(min(b["lm_layer_cos"].values()) for b in report["batches"])
        worst_loss = max(max(b["loss_rel_diff"].values()) for b in report["batches"])
        report["verdict"] = dict(worst_lm_layer_cos=worst_cos, worst_loss_rel_diff=worst_loss,
                                 passed=bool(worst_cos >= a.min_cos and worst_loss <= 0.01))
        say("verdict", **report["verdict"])
        if a.out:
            Path(a.out).write_text(json.dumps(report, indent=1, default=float) + "\n")
        print("PASS" if report["verdict"]["passed"] else "FAIL", flush=True)
    finally:
        if not a.scratch:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
