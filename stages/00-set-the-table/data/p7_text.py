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
# # Same torch as pilot.py: on Linux from the PyTorch CUDA 12.6 index, on a Mac the plain CPU wheel.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""P7, second half: the stage-1 text embeddings (D3) and the subtask token counts.

  1. One SigLIP 2 text embedding (google/siglip2-base-patch16-256, 768 numbers) per distinct
     normalised instruction in the episode table. Written to
       datasets/bridge_jpeg/meta/text_siglip2_base.npy       float32, one row per instruction
       datasets/bridge_jpeg/meta/text_siglip2_base.parquet   instruction -> row
     The text goes in lower case and padded to 64 tokens, the way SigLIP 2 was trained. The
     embeddings are the model's projected text features, not normalised to length 1.
  2. The length of the subtask field in Qwen3 tokens (docs/data.md, P7 check 3; the old counts
     were made with another tokenizer): the subtask alone and the whole "Subtask: ...\\n" line.

Runs on an 11 GB card in 32-bit precision (that card has no bfloat16), or on the CPU if there is
no card; about 20,000 short sentences take a minute or two either way.

Run from the repo root:  uv run stages/00-set-the-table/data/p7_text.py
"""
import argparse
import collections
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from common import N_CHUNKS, Checks, Paths, atomic_write_bytes, banner, write_parquet

SIGLIP = "google/siglip2-base-patch16-256"
QWEN = "Qwen/Qwen3-1.7B-Base"


def local_or_hub(paths, repo):
    """The copy that P1 downloaded, or the Hub id if it is not there (handy on a laptop)."""
    p = paths.weights(repo)
    return str(p) if (p / "config.json").exists() else repo


def encode_texts(texts, src, device, batch=256):
    """float32 [len(texts), 768]: SigLIP 2 base's projected text features of these sentences, in lower case and
    padded (or cut) to 64 tokens. src: the weights' folder or Hub id. The v2 stores' embeddings
    (stages/06-v2-data/text_embed.py) come from this function too, so every robot's are made alike."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModel.from_pretrained(src, dtype=torch.float32).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            b = tok([t.lower() for t in texts[i:i + batch]], padding="max_length", max_length=64,
                    truncation=True, return_tensors="pt").to(device)
            out.append(model.get_text_features(**b).float().cpu().numpy())
    return (np.concatenate(out) if out else np.zeros((0, 768))).astype(np.float32)


def write_table(meta, texts, emb):
    """text_siglip2_base.npy (one row per sentence) and .parquet (sentence -> row) in a store's meta folder."""
    import io
    buf = io.BytesIO()
    np.save(buf, emb.astype(np.float32))
    atomic_write_bytes(meta / "text_siglip2_base.npy", buf.getvalue())
    write_parquet(pa.table({"row": pa.array(range(len(texts)), pa.int32()), "instruction": pa.array(texts, pa.string())}),
                  meta / "text_siglip2_base.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    paths = Paths()
    banner("P7 text embeddings and token counts", paths)
    checks = Checks("p7_text", paths)
    from transformers import AutoTokenizer

    et = pq.read_table(paths.store_meta / "episode_table.parquet", columns=["instruction", "has_instruction"])
    texts = sorted({t for t, h in zip(et["instruction"].to_pylist(), et["has_instruction"].to_pylist()) if h})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(texts)} distinct instructions, on {device}", flush=True)

    t0 = time.time()
    emb = encode_texts(texts, local_or_hub(paths, SIGLIP), device, args.batch)
    secs = time.time() - t0
    write_table(paths.store_meta, texts, emb)
    checks.check("one finite embedding per distinct instruction", emb.shape == (len(texts), 768) and np.isfinite(emb).all(),
                 dict(shape=list(emb.shape), seconds=round(secs, 1), device=device))
    if len(texts) > 1:   # different sentences should not collapse to one vector
        n = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        sims = n[:200] @ n[:200].T
        checks.info("cosine similarity between different instructions (first 200)",
                    dict(mean=round(float(sims[~np.eye(len(sims), dtype=bool)].mean()), 3)))

    # Token counts of the subtask field, weighted by how many frames carry each subtask.
    qtok = AutoTokenizer.from_pretrained(local_or_hub(paths, QWEN))
    freq = collections.Counter()
    for c in range(N_CHUNKS):
        p = paths.chunk_labels(c)
        if p.exists():
            t = pq.read_table(p, columns=["subtask"])
            freq.update(s for s in t["subtask"].to_pylist() if s)
    if freq:
        strings = list(freq)
        alone = np.array([len(qtok(s)["input_ids"]) for s in strings])
        line = np.array([len(qtok(f"Subtask: {s}\n")["input_ids"]) for s in strings])
        w = np.array([freq[s] for s in strings])
        def wstats(x):
            order = np.argsort(x)
            cum = np.cumsum(w[order]) / w.sum()
            return dict(mean=round(float((x * w).sum() / w.sum()), 2), p95=int(x[order][np.searchsorted(cum, 0.95)]),
                        max=int(x.max()))
        checks.info("3. subtask tokens per frame, Qwen3 tokenizer (data.md, old tokenizer: mean about 9, p95 about 14)",
                    dict(subtask_only=wstats(alone), whole_line=wstats(line), frames=int(w.sum()), distinct=len(strings)))
    else:
        checks.info("3. no subtask labels found (run p7_labels.py first)", None)
    checks.finish()


if __name__ == "__main__":
    main()
