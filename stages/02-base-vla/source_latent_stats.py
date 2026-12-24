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
# # On Linux, take torch and torchvision from the PyTorch CUDA 12.6 index. The plain PyPI wheels
# # of this torch version are built for CUDA 13, which needs a newer NVIDIA driver than many
# # shared machines have. On a Mac the plain PyPI wheels are used. scipy is for the FAST tokenizer.
# # diffusers is for run v2's video encoder (video_encoder.py, the Wan 2.1 VAE as P8 runs it): P8
# # pins 0.43.0, whose huggingface_hub cannot sit beside transformers 4.57; 0.39.0 can, and gives
# # the same latents bit for bit (test_video_encoder.py; V2.md, section 5c). It adds packages only.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Each v2 source's own Wan latent statistics (V2.md, section 5c; train.py --latent-stats per_source).

The 2 x H100 smoke (modal/V2_SMOKE.md) found that one set of statistics, the Bridge cache's, fits
no other robot: per channel, std / Bridge std 0.53 to 1.44 and mean shifts up to 1.2 Bridge std,
against Bridge's own sampling noise of 0.99 to 1.02 and 0.04 at 512 frames. So every source that
brings its video targets as frames gets its own per-channel mean and standard deviation. This
script encodes --n current frames (default 512) of each source's training split, drawn at
random, with the run's frozen encoder, and writes <store>/<source>/meta/latent_stats.json:
  mean, std   [16] each, over the frames and their 32 x 32 positions
  frames, seed, split, encoder ("wan@<the VAE's pinned revision>" or "tiny"), seconds, version
train.py reads the file of every frame-borne source (v2_frames.V2Source) and refuses to start when
one is missing or was made by another encoder (with --smoke: a warning and the training
statistics). Bridge is not touched: its targets come from the latent cache and keep the cache's
statistics, exactly as in stage 3.

Cost: 512 frames per source, about 1 s on an H100 (560 frames a second in the smoke) plus the
JPEG reads; on a CPU the Wan VAE takes a few minutes per source. With --compare the Bridge
cache's statistics (4,096 frames, as train.py makes them) are printed beside each source's.

Run from the repo root (stages/06-v2-data is put on the path):
  uv run stages/02-base-vla/source_latent_stats.py                       # every packed source, Wan, 512 frames
  uv run stages/02-base-vla/source_latent_stats.py --sources droid,bc_z --n 1024 --compare
  uv run stages/02-base-vla/source_latent_stats.py --encoder tiny --root <smoke store>   # laptop tests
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
sys.path.insert(0, str(HERE.parent / "06-v2-data"))
import vla as V  # noqa: E402,F401  (puts the stage-0 data folder on the path)
import video_encoder as VE  # noqa: E402


def write_source(name, root, encoder, n=512, seed=0, force=False):
    """The statistics of one packed source, written into its meta folder. Returns (path, stats) or
    (path, None) when the file exists and force is off."""
    from load_options import LoadOptions
    from v2_frames import LATENT_STATS_FILE, V2Frames
    path = Path(root) / name / "meta" / LATENT_STATS_FILE
    if path.exists() and not force:
        return path, None
    fr = V2Frames(name, "train", root=root, labels="off", options=LoadOptions.from_env())
    d = VE.source_stats(encoder, fr, n=n, seed=seed)
    d["source"] = name
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(path)
    return path, d


def main(argv=None):
    from sources import SOURCES
    from v2_frames import store_root
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", default="all", help="comma-separated packed sources, or all (Bridge is never one)")
    ap.add_argument("--root", default=None, help="the v2 store root (default $OPI_DATA/datasets/v2)")
    ap.add_argument("--n", type=int, default=512, help="frames per source")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", default="wan", choices=list(VE.KINDS), help="the run's encoder (tiny: laptop tests)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"],
                    help="as train.py --video-encoder-dtype (auto: float16 on a GPU, as the run encodes)")
    ap.add_argument("--chunk", type=int, default=8, help="frames per encoder call")
    ap.add_argument("--force", action="store_true", help="write over existing files")
    ap.add_argument("--compare", action="store_true", help="also print each source against the Bridge cache's statistics")
    a = ap.parse_args(argv)
    from common import Paths
    root = Path(a.root) if a.root else store_root()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    enc = VE.VideoEncoder(a.encoder, dev, paths=Paths(), dtype=a.dtype, chunk=a.chunk)
    names = [n for n, s in SOURCES.items() if s.kind != "bridge"] if a.sources == "all" else a.sources.split(",")
    ref = None
    if a.compare:
        sys.path.insert(0, str(HERE))              # stage 1 has a train.py too, and its folder is on the path by now
        import train as TR
        from latents import LatentCache
        ref = TR.latent_stats(LatentCache(paths=Paths()), 4096, a.seed)
    done = {}
    for name in names:
        if not (root / name / "meta" / "stats.json").exists():
            print(f"{name}: not packed under {root}; skipped", flush=True)
            continue
        t0 = time.time()
        path, d = write_source(name, root, enc, a.n, a.seed, a.force)
        if d is None:
            print(f"{name}: {path} exists (--force to remake it)", flush=True)
            continue
        m, s = np.asarray(d["mean"]), np.asarray(d["std"])
        line = f"{name}: {d['frames']} frames in {time.time() - t0:.1f} s, std {s.min():.3f}-{s.max():.3f}, mean {m.min():.3f}-{m.max():.3f}"
        if ref is not None:
            r, sh = s / ref[1], (m - ref[0]) / ref[1]
            line += f"; against Bridge's: std ratio {r.min():.2f}-{r.max():.2f}, mean shift up to {np.abs(sh).max():.2f} std"
        print(line + f" -> {path}", flush=True)
        done[name] = d
    print(json.dumps(dict(encoder=VE.encoder_id(enc), device=dev, sources={k: dict(frames=v["frames"], seconds=v["seconds"])
                                                                          for k, v in done.items()})), flush=True)
    return done


if __name__ == "__main__":
    main()
