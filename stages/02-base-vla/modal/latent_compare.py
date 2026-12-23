"""Per-source Wan latent statistics against Bridge's, with Bridge's own baseline (v2_smoke.py runs it
on one GPU; V2.md, section 5c).

train.py's start-up check (video_encoder.latent_check) logs each frame-borne source's channel
standard deviations and means in units of the training statistics (4,096 frames of the Bridge
latent cache) and warns outside 0.67-1.5 times the std or beyond 0.5 std of mean shift. To tell a
real difference between robots from sampling noise and from the online encoder, this adds:
  bridge-cache    n other frames of the Bridge cache itself: the noise floor of the check at n
  bridge-online   the same Bridge frames' JPEGs encoded online here, against their cached latents
                  (the online encoder must give the cache's numbers) and as a source of its own
  <source>        n current frames of each v2 source, encoded online
Prints one JSON object: per source, per channel std ratio and mean shift (in training std), and a
summary. Run from the repository root with OPI_DATA set and stages/06-v2-data on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train as TR  # noqa: E402  (latent_stats, and the paths of stage 0)
import video_encoder as VE  # noqa: E402
from common import Paths  # noqa: E402
from latents import LatentCache  # noqa: E402
from loader import BridgeFrames  # noqa: E402

SOURCES = ["droid", "fractal", "bc_z", "taco_play", "so100_v1", "so100_v2"]


def summary(z, m0, s0):
    mean, std = VE.channel_stats(z)
    r, d = std / s0, (mean - m0) / s0
    return dict(std_ratio=[round(float(x), 3) for x in r], mean_shift=[round(float(x), 3) for x in d],
                std_ratio_range=[round(float(r.min()), 2), round(float(r.max()), 2)],
                max_abs_mean_shift=round(float(np.abs(d).max()), 2),
                rms_log_std_ratio=round(float(np.sqrt(np.mean(np.log(r) ** 2))), 3),
                rms_mean_shift=round(float(np.sqrt(np.mean(d ** 2))), 3),
                warns=bool(r.min() < 0.67 or r.max() > 1.5 or np.abs(d).max() > 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = Paths()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = VE.VideoEncoder("wan", dev, paths=paths)
    cache = LatentCache(paths=paths)
    m0, s0 = TR.latent_stats(cache, 4096, a.seed)            # the training statistics, as train.py makes them
    out = dict(encoder=enc.describe(), n=a.n, device=torch.cuda.get_device_name() if dev == "cuda" else "cpu")

    # Bridge: other frames of the cache (noise floor), and the same frames encoded online
    rng = np.random.default_rng((a.seed, 77))
    bf = BridgeFrames("train", normalise=False)
    eps_u, first = np.unique(bf.ep, return_index=True)
    row0 = dict(zip(eps_u.tolist(), first.tolist()))
    picks = []
    cached = [int(e) for e in cache.episodes("train") if int(e) in row0]
    while len(picks) < a.n:
        e = cached[int(rng.integers(len(cached)))]
        f = int(rng.integers(cache.length(e)))
        if f < bf.row_len[row0[e]]:
            picks.append((e, f))
    zc = np.stack([cache.frames(e, [f])[0] for e, f in picks]).astype(np.float32)
    imgs = np.stack([bf[row0[e] + f]["image"] for e, f in picks])
    zo = enc(torch.from_numpy(imgs)).float().cpu().numpy()
    diff = np.abs(zo - zc)
    out["bridge_online_vs_cache"] = dict(max_abs=round(float(diff.max()), 4), mean_abs=round(float(diff.mean()), 5),
                                         latent_std=round(float(zc.std()), 3))
    res = {"bridge-cache": summary(zc, m0, s0), "bridge-online": summary(zo, m0, s0)}

    sys.path.insert(0, str(HERE.parents[1] / "06-v2-data"))
    from v2_frames import V2Frames, store_root
    for name in SOURCES:
        fr = V2Frames(name, "train", root=store_root())
        rows = np.random.default_rng((a.seed, 404, len(name))).integers(0, len(fr), a.n)
        z = enc(torch.from_numpy(np.stack([fr.image(int(i)) for i in rows]))).float().cpu().numpy()
        res[name] = summary(z, m0, s0)
    out["sources"] = res
    out["training_std"] = [round(float(x), 3) for x in s0]
    out["fallbacks"] = enc.fallbacks
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
