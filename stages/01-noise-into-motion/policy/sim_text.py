# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "transformers==4.57.6",
#   "sentencepiece",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
# ]
#
# # The same environment as stage 0's p7_text.py, so the embeddings match its cache.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""SigLIP 2 text embeddings of the simulator's instructions, for sim_eval.py.

The simulator client runs in the pipeline-check environment, whose transformers (4.47) predates
SigLIP 2. So this script, in stage 0's environment, embeds the instructions once, the same way
P7 (stages/00-set-the-table/data/p7_text.py) built the cache the policy trained with: the
normalised instruction in lower case, padded to 64 tokens, the model's projected text features,
not normalised to length 1. It writes datasets/bridge_jpeg/meta/text_siglip2_base_sim.npz.

An instruction that already has a row in P7's cache keeps that row, and the script checks that
recomputing it gives the same vector. Instructions that never occur in Bridge get a new one.

Run from the repo root:  uv run stages/01-noise-into-motion/policy/sim_text.py [--extra "another instruction"]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "00-set-the-table" / "data"))
from common import Paths, normalise_instruction  # noqa: E402
from p7_text import SIGLIP, local_or_hub  # noqa: E402

# The registered instructions of the four standard tasks (kept in step with sim_eval.INSTRUCTIONS;
# sim_eval.py needs the simulator's packages, such as cv2 and transforms3d, so they are repeated here).
SIM_INSTRUCTIONS = ["put carrot on plate", "put eggplant into yellow basket",
                    "put the spoon on the towel", "stack the green block on the yellow block"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extra", nargs="*", default=[], help="more instructions to embed")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    paths = Paths(args.data_root)
    texts = list(dict.fromkeys(normalise_instruction(t) for t in SIM_INSTRUCTIONS + args.extra))

    cache = {}
    npy, pqf = paths.store_meta / "text_siglip2_base.npy", paths.store_meta / "text_siglip2_base.parquet"
    if npy.exists() and pqf.exists():
        emb = np.load(npy)
        t = pq.read_table(pqf)
        cache = {s: emb[r] for s, r in zip(t["instruction"].to_pylist(), t["row"].to_pylist())}
    else:
        print("warning: P7's text cache is missing; every instruction is computed here", flush=True)

    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = local_or_hub(paths, SIGLIP)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModel.from_pretrained(src, dtype=torch.float32).to(device).eval()
    with torch.inference_mode():   # the exact call of p7_text.py
        batch = tok([t.lower() for t in texts], padding="max_length", max_length=64, truncation=True,
                    return_tensors="pt").to(device)
        fresh = model.get_text_features(**batch).float().cpu().numpy()

    out, source = [], []
    for text, vec in zip(texts, fresh):
        if text in cache:
            c = cache[text]
            cos = float(c @ vec / (np.linalg.norm(c) * np.linalg.norm(vec)))
            print(f"'{text}': in the Bridge cache; recomputed max |diff| {np.abs(c - vec).max():.1e}, cosine {cos:.6f}")
            if cos < 0.999:
                sys.exit("the recomputed embedding does not match the cache: the model or the text processing differs")
            out.append(c)
            source.append("bridge cache (P7)")
        else:
            near = ""
            if cache:
                keys = list(cache)
                m = np.stack([cache[k] for k in keys])
                sims = m @ vec / (np.linalg.norm(m, axis=1) * np.linalg.norm(vec))
                j = int(np.argmax(sims))
                near = f"; nearest Bridge instruction '{keys[j]}' (cosine {sims[j]:.3f})"
            print(f"'{text}': not in Bridge, computed on {device}{near}")
            out.append(vec)
            source.append("computed")
    dest = paths.store_meta / "text_siglip2_base_sim.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, instruction=np.array(texts), emb=np.stack(out).astype(np.float32), source=np.array(source))
    os.replace(tmp, dest)
    print(f"wrote {len(texts)} embeddings to {dest}")


if __name__ == "__main__":
    main()
