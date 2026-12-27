# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "transformers==4.57.6",
#   "sentencepiece",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""The ViT head's instruction embeddings of the packed v2 stores: what p7_text.py makes for Bridge, with the same
encoder, settings and files.

For every store under $OPI_DATA/datasets/v2 that has instructions it writes
  <store>/meta/text_siglip2_base.npy       float32 [rows, 768], one row per text
  <store>/meta/text_siglip2_base.parquet   row, instruction
The texts are every one the loader can show (v2_frames.shown_texts): all phrasings of all episodes, of every split,
before any filter, the Google robots' paraphrases, and the step texts of tracked human hands. A store whose episodes have no instruction gets no file.
train.py (--vit-head-text) stops when a store with instructions lacks the files or a row, so run this again after an
instruction changes (relabel_so100.py, a new packing, new paraphrases).

If Bridge's own table is there, 256 of its texts are encoded again first and must come out the same. Then (source name "bridge") it
gets a row more for every text v2 shows without the scene's name (episode_faults.scene_text: "put knife in pot" for "put knife in pot
cardboard fence"), 22 in all. They go at the end: the rows that are there, which v1 reads, keep their numbers and their values.

  uv run stages/06-v2-data/text_embed.py [--sources bridge,droid,fractal] [--weights <folder or Hub id>] [--report out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "00-set-the-table" / "data")]
import episode_faults  # noqa: E402
import v2_frames as F  # noqa: E402


def store_texts(store: Path) -> list[str]:
    """Every text the loader can show for this store, the ones it puts right (episode_fixes.py) both as stored and as shown."""
    import episode_fixes
    t = pq.read_table(store / "meta" / "episodes.parquet")
    fixed = episode_fixes.apply(store.name, t)[0]
    return F.shown_texts(t["instructions"].to_pylist() + fixed["instructions"].to_pylist(), F.load_paraphrases(store.name),
                         t["subtasks"].to_pylist() if "subtasks" in t.column_names else ())


def check_bridge(meta: Path, encode, n: int = 256) -> dict:
    """The largest difference between Bridge's stored rows and the same texts encoded now, relative to the row's length."""
    table, t = np.load(meta / f"{F.TEXT_TABLE}.npy"), pq.read_table(meta / f"{F.TEXT_TABLE}.parquet")
    at = np.sort(np.random.default_rng(0).choice(len(t), min(n, len(t)), replace=False))
    texts, rows = t["instruction"].to_pylist(), t["row"].to_pylist()
    was, now = table[[rows[i] for i in at]], encode([texts[i] for i in at])
    worst = float((np.linalg.norm(now - was, axis=1) / np.linalg.norm(was, axis=1)).max())
    if not worst < 1e-2:
        raise SystemExit(f"these embeddings are not Bridge's: relative difference up to {worst:.3g}. Nothing was written")
    return dict(texts=len(at), worst_relative_difference=worst)


def extend_bridge(meta: Path, encode, write) -> dict:
    """Bridge's table with the texts v2 shows that it lacks, after its own rows."""
    table, t = np.load(meta / f"{F.TEXT_TABLE}.npy"), pq.read_table(meta / f"{F.TEXT_TABLE}.parquet")
    text = dict(zip(t["row"].to_pylist(), t["instruction"].to_pylist()))
    have = [text[k] for k in range(len(table))]
    shown = {x for split in ("train", "val") for x in episode_faults.bridge(meta / "episode_table.parquet", split)[1].values()}
    new = sorted(shown - set(have))
    if new:
        emb = encode(new)
        if emb.shape != (len(new), 768) or not np.isfinite(emb).all():
            raise SystemExit(f"bad embeddings: {emb.shape} for {len(new)} texts of Bridge")
        write(meta, have + new, np.concatenate([table, emb]))
    return dict(rows=len(have) + len(new), new=len(new))


def build(root: Path, sources, encode, write) -> dict:
    """The tables of these stores (None: every store there). encode: texts -> [n, 768]; write: (meta, texts, emb)."""
    v2 = root / "datasets" / "v2"
    names = [n for n in sources if n != "bridge"] if sources else sorted(p.name for p in v2.iterdir() if (p / "meta" / "episodes.parquet").exists())
    texts = {n: store_texts(v2 / n) for n in names}
    out = {}
    bridge = root / "datasets" / "bridge_jpeg" / "meta"
    if (bridge / f"{F.TEXT_TABLE}.npy").exists():
        out["bridge check"] = check_bridge(bridge, encode)
        if (not sources or "bridge" in sources) and (bridge / "episode_table.parquet").exists():
            out["bridge"] = extend_bridge(bridge, encode, write)
        print(json.dumps(out), flush=True)
    every = sorted({t for ts in texts.values() for t in ts})       # a text of several stores is encoded once
    t0 = time.time()
    emb = encode(every) if every else np.zeros((0, 768), np.float32)
    if emb.shape != (len(every), 768) or not np.isfinite(emb).all():
        raise SystemExit(f"bad embeddings: {emb.shape} for {len(every)} texts")
    at = {t: k for k, t in enumerate(every)}
    out["encoded"] = dict(texts=len(every), seconds=round(time.time() - t0, 1))
    for n, ts in texts.items():
        if ts:
            write(v2 / n / "meta", ts, emb[[at[t] for t in ts]])
        out[n] = dict(rows=len(ts))
        print(n, json.dumps(out[n]), "" if ts else "no instruction: no file, the head's null vector", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", default=None, help="default $OPI_DATA")
    ap.add_argument("--sources", default=None, help="comma list (default: Bridge and every packed store)")
    ap.add_argument("--weights", default=None, help="SigLIP 2 base: a folder or Hub id (default: stage 0's copy, else the Hub)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    import torch
    from common import Paths
    from p7_text import SIGLIP, encode_texts, local_or_hub, write_table
    root = F.store_root(a).parents[1]
    src = a.weights or local_or_hub(Paths(root), SIGLIP)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = build(root, a.sources.split(",") if a.sources else None, lambda t: encode_texts(t, src, device, a.batch), write_table)
    if a.report:
        Path(a.report).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
