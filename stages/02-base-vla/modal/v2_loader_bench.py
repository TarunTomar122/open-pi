"""How fast the v2 loader feeds the real mix, without a GPU: the start-up time and memory of one process, then robot
samples a second with train.py's own sampler, datasets and collate (v2_preflight.py::loader runs it on Modal).

  python stages/02-base-vla/modal/v2_loader_bench.py --workers 24 48 --batches 40 -- <train.py arguments>
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402

GB = 2**30


def rss() -> float:
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / GB


def bench(name, loader, batches, size):
    """Batches a second after the first `workers` ones (which include the workers' start)."""
    t0 = time.time()
    it = iter(loader)
    next(it)
    first = time.time() - t0
    skip = max(loader.num_workers, 1)
    for _ in range(skip):
        next(it)
    t1 = time.time()
    for _ in range(batches):
        next(it)
    dt = time.time() - t1
    r = dict(what=name, workers=loader.num_workers, first_batch_s=round(first, 1), samples_per_s=round(batches * size / dt, 1),
             per_worker=round(batches * size / dt / max(loader.num_workers, 1), 2))
    print("BENCH " + json.dumps(r), flush=True)
    return r


def lengths(robot, text, batches, out):
    """The token counts of the run's own micro-batches, for the padding share: one row a sample in out (.npz)."""
    rows, trows = [], []
    for k, b in enumerate(robot):
        if k == batches:
            break
        n, L = b["attn"].sum(1), b["ids"].shape[1]
        for i in range(len(n)):
            rows.append((k, L, int(n[i]), int(b["vlen"][i]), int(b["prefix_len"][i]), int(b["past_count"][i]), int(b["wrist_count"][i])
                         if "wrist_count" in b else 0, {"none": 0, "subtask": 1, "full": 2}[b["reason_mode"][i]]))
    for k, b in enumerate(text):
        if k == batches // 4:
            break
        n = b["attn"].sum(1)
        trows += [(k, b["ids"].shape[1], int(x)) for x in n]
    r, t = np.array(rows), np.array(trows)
    np.savez(out, robot=r, text=t)
    share = lambda x: float(x[:, 2].sum() / x[:, 1].sum())
    print("BENCH " + json.dumps(dict(what="tokens", micro_batches=batches, robot_mean=round(float(r[:, 2].mean()), 1),
                                     robot_padded_to=round(float(r[:, 1].mean()), 1), robot_real_share=round(share(r), 4),
                                     value_prefix_real_share=round(float(r[:, 3].sum() / sum(r[r[:, 0] == k, 3].max() * (r[:, 0] == k).sum()
                                                                                              for k in range(batches))), 4),
                                     text_mean=round(float(t[:, 2].mean()), 1), text_real_share=round(share(t), 4))), flush=True)


def main():
    cut = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[24])
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--from-start", action="store_true", help="the run's own first draws (v2_stage_reads.py holds only those)")
    ap.add_argument("--build-only", action="store_true", help="stop once both mixes are built (and in OPI_V2_MIX_CACHE)")
    ap.add_argument("--lengths", default="", help="also write the token counts of the first --batches x 8 micro-batches here (.npz)")
    b = ap.parse_args(sys.argv[1:cut])
    a = T.parse_args(sys.argv[cut + 1:])
    torch.manual_seed(a.seed)
    t0 = time.time()
    import fast_refit
    from latents import LatentCache
    paths = T.Paths(a.data_root)
    fast = fast_refit.MultiFast(a.fast_dir)
    prompter = T.make_prompter(a.lm, T.V.PROJECTOR_TOKENS[a.projector])
    recs = T.text_records(a, paths.root)
    print(f"BENCH image-text records after {time.time() - t0:.0f} s, {rss():.1f} GB", flush=True)
    aug = T.ImageAug(seed=a.seed, scale=a.crop_scale, ratio=a.crop_ratio)
    cache = LatentCache(paths=paths)
    src = W.make_source(a, "train", T.BridgeFrames, fast, None, aug, cache)
    print(f"BENCH the training mix after {time.time() - t0:.0f} s, {rss():.1f} GB", flush=True)
    W.make_source(a, "val", T.BridgeFrames, fast, None, None, cache)
    print(f"BENCH the validation mix after {time.time() - t0:.0f} s, {rss():.1f} GB", flush=True)
    if b.build_only:
        return
    pool = range(len(src))
    settings = T.v2_settings(a)
    print(f"BENCH start {time.time() - t0:.0f} s, {rss():.1f} GB, highest {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB; "
          f"{len(src):,} draws in the pool", flush=True)
    kw = dict(drop_last=True, prefetch_factor=2)
    if b.lengths:
        w = max(b.workers)
        text = T.TextSamples(recs, prompter, a.text_max_len, seed=a.seed, shuffle_turns=True)
        lengths(torch.utils.data.DataLoader(W.V2Samples(src, prompter, settings, seed=a.seed), batch_size=a.micro_batch,
                                            sampler=W.PairedNumbered(pool, a.seed, src.partner, 0), collate_fn=W.collate, num_workers=w, **kw),
                torch.utils.data.DataLoader(text, batch_size=a.micro_batch, sampler=T.Numbered(
                    T.ResumableWeighted(T.mix_weights(recs, T.DQ.text_mix(a)), a.seed, 0), 0), collate_fn=T.collate, num_workers=w, **kw),
                b.batches * 8, b.lengths)
    at = 0 if b.from_start else 10**7
    for w in b.workers:
        at += 0 if b.from_start else 10**6        # draws no other measurement has read
        bench("robot", torch.utils.data.DataLoader(W.V2Samples(src, prompter, settings, seed=a.seed), batch_size=a.micro_batch,
                                                   sampler=W.PairedNumbered(pool, a.seed, src.partner, at), collate_fn=W.collate,
                                                   num_workers=w, **kw), b.batches, a.micro_batch)
        text = T.TextSamples(recs, prompter, a.text_max_len, seed=a.seed, shuffle_turns=True)
        order = T.Numbered(T.ResumableWeighted(T.mix_weights(recs, T.DQ.text_mix(a)), a.seed, at), at)
        bench("image-text", torch.utils.data.DataLoader(text, batch_size=a.micro_batch, sampler=order, collate_fn=T.collate,
                                                        num_workers=w, **kw), b.batches, a.micro_batch)


if __name__ == "__main__":
    main()
