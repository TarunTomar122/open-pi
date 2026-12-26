"""Seconds per action chunk of a run-v2 checkpoint on one GPU, as the policy server computes it (sim_server.Policy), with
CogACT's adaptive ensemble on top (ensemble.py: one call every control step, up to 7 chunks blended). Every setting gets
the same made-up pictures: a scene view, five past frames, and none, one or two wrist views (`wrist`).

  python stages/02-base-vla/modal/v2_serve_bench.py --ckpt <final.pt> --data-root <root> --out latency.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ensemble as E  # noqa: E402
import sim_server as SS  # noqa: E402
import vla as V  # noqa: E402


def server_args(ckpt, root):
    return argparse.Namespace(ckpt=ckpt, random=None, tiny=False, ema=False, data_root=root, stats=None, device="auto",
                              precision="auto", flow_steps=10, center_crop=1.0)


def run(p, n, wrist):
    """n control steps of one episode: a chunk from the policy, then the blended action. Milliseconds of each."""
    rng = np.random.default_rng(0)
    pic = lambda *k: rng.integers(0, 256, (*k, V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
    img, past = pic(), pic(5)
    wr = {k: pic() for k in ((), ("wrist_image",), ("wrist_left_image", "wrist_right_image"))[wrist]}
    state = np.array([0.30, 0.02, 0.07, 0.05, -0.10, 0.20, 1.0], np.float32)
    ens = E.Ensembler("adaptive", chunk=V.CHUNK, **{k: v for k, v in E.DEFAULTS["adaptive"].items()})
    model, blend, text = [], [], ""
    for k in range(n + 3):
        t0 = time.perf_counter()
        out = p.act_v2(img, state, "Put the carrot on the plate.", rng.standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32),
                       past, np.ones(5, bool), "bench", k, **wr)
        t1 = time.perf_counter()
        ens.add(k, out["chunk_raw"])
        ens.act(k)
        t2 = time.perf_counter()
        text = str(out["text"])
        if k >= 3:                     # the first calls warm the card up
            model.append(1000 * (t1 - t0))
            blend.append(1000 * (t2 - t1))
    r = lambda x: round(float(x), 2)
    return dict(chunk_ms=r(np.median(model)), chunk_ms_p95=r(np.percentile(model, 95)), ensemble_ms=r(np.median(blend)), calls=n), text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    p = SS.Policy(server_args(a.ckpt, a.data_root))
    print(f"SERVE loaded {p.info['ckpt']} step {p.info['step']} in {p.info['load_seconds']} s; {p.info['params'] / 1e9:.2f}B, "
          f"{p.info['device']}, {p.info['precision']}; {json.dumps(p.info['v2'], default=str)}", flush=True)
    value, res = p.v2.value, []

    def setting(name, wrist=1, value_on=True, latent=True, best_of=1, reasoning="off", calls=a.calls):
        p.v2.value = value if value_on else None
        p.vla.skip_clean_latent, p.latent = not latent, latent
        p.best_of, p.reasoning = best_of, reasoning
        torch.cuda.reset_peak_memory_stats()
        r, text = run(p, calls, wrist)
        r = dict(setting=name, wrist=wrist, value=value_on, clean_latent=latent, best_of=best_of, reasoning=reasoning, **r,
                 peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        if reasoning != "off":
            r["text_tokens"] = len(p.p.tok.encode(text))
        res.append(r)
        print("SERVE " + json.dumps(r), flush=True)
        Path(a.out).write_text(json.dumps(dict(info=p.info, rows=res), indent=1, default=str))

    both = [("as the server runs it", True, True), ("no value expert", False, True), ("no clean video latent", True, False),
            ("neither", False, False)]
    for wrist in (2, 1, 0):
        for name, v, lat in both:
            setting(name, wrist, v, lat)
    setting("best of 8 by the value expert", best_of=8)
    setting("the model writes the subtask first", reasoning="subtask", calls=4)
    # the server keeps float32 weights and casts them in every call: the same calls with the sharded parts in bfloat16
    for m in (p.vla.vision, p.vla.lm, p.vla.expert, value):
        m.to(torch.bfloat16)
    try:
        for name, v, lat in both[:1] + both[3:]:
            setting(name + ", bfloat16 weights", 1, v, lat)
    except RuntimeError as e:
        print(f"SERVE bfloat16 weights: {e}", flush=True)


if __name__ == "__main__":
    main()
