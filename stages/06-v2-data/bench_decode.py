# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Measure the two ways of feeding v2 frames to training, on the local sample (sample_fetch.py).

A v2 robot sample needs 6 pictures at 256 x 256: the current frame and 5 past frames, 1 s apart.
  on the fly   seek in the source MP4 (AV1) for each of the 6 frames, decode, resize to 256
  window       one seek at the oldest frame, decode forward to the current one, keep 6
  JPEG store   read 6 JPEGs of 256 x 256 (as BridgeFrames does) and decode them
  packing      the one-off cost of building the JPEG store: decode a whole episode, keep the frames
               on the 5 Hz grid, resize, encode as JPEG (quality 90, 4:4:4, as Bridge)
Single-process numbers, then the same with --workers processes for the multi-core rate.

Run from the repo root:  uv run stages/06-v2-data/bench_decode.py --sample <folder> [--workers 8]
"""
import argparse
import io
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lerobot_io import LeRobotSet, decode_at, decode_range  # noqa: E402
from sources import IMAGE_SIZE, PAST_SECONDS, SOURCES, set_camera, source_step  # noqa: E402

JPEG_Q, JPEG_SUB = 90, 0


def sets_of(sample: Path):
    """(source name, LeRobotSet, usable episode ids) for every downloaded source folder."""
    out = []
    for name, src in SOURCES.items():
        if src.kind == "bridge":
            continue
        base = sample / name
        roots = [base] if src.kind != "community" else sorted(p.parent for p in base.glob("*/*/meta"))
        for r in roots:
            if not (r / "meta" / "info.json").exists():
                continue
            cam = cam_of(name, r)
            ds = LeRobotSet(r, cameras=(cam,))
            eps = [e["episode_index"] for e in ds.episodes if ds.available(e["episode_index"], cam)]
            if eps:
                out.append((name, str(r), eps))
    return out


def cam_of(name, root) -> str:
    """The camera we use for a source folder (a community set: its manifest main_camera)."""
    return set_camera(SOURCES[name], "/".join(Path(root).parts[-2:]))


def one_sample_jobs(name, root, eps, n, seed):
    rng = random.Random(seed)
    src = SOURCES[name]
    cam = cam_of(name, root)
    ds = LeRobotSet(root, cameras=(cam,))
    step = source_step(src, ds.fps)
    jobs = []
    for _ in range(n):
        ep = rng.choice(eps)
        L = ds.episode(ep)["length"]
        f = rng.randrange(0, L, step)
        past = [max(0, f - int(round(s * ds.fps))) // step * step for s in PAST_SECONDS]
        jobs.append((root, cam, ep, past + [f]))
    return jobs


def run_fly(job):
    root, cam, ep, frames = job
    ds = LeRobotSet(root, cameras=(cam,))
    path, t0 = ds.video(ep, cam)
    t = time.perf_counter()
    imgs = decode_at(path, t0, frames, ds.fps, IMAGE_SIZE)
    assert len(imgs) == 6 and imgs[0].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    return time.perf_counter() - t


def run_window(job):
    root, cam, ep, frames = job
    ds = LeRobotSet(root, cameras=(cam,))
    path, t0 = ds.video(ep, cam)
    lo = min(frames)
    t = time.perf_counter()
    imgs = decode_range(path, t0 + lo / ds.fps, max(frames) - lo + 1, ds.fps, IMAGE_SIZE, keep=sorted({k - lo for k in frames}))
    assert imgs[0].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    return time.perf_counter() - t


def run_pack(args):
    root, cam, ep, step = args
    ds = LeRobotSet(root, cameras=(cam,))
    path, t0 = ds.video(ep, cam)
    L = ds.episode(ep)["length"]
    t = time.perf_counter()
    imgs = decode_range(path, t0, L, ds.fps, IMAGE_SIZE, keep=range(0, L, step))
    sizes = []
    for im in imgs:
        b = io.BytesIO()
        Image.fromarray(im).save(b, format="JPEG", quality=JPEG_Q, subsampling=JPEG_SUB)
        sizes.append(len(b.getvalue()))
    return time.perf_counter() - t, L, len(imgs), sizes


def jpeg_bytes(job):
    root, cam, ep, frames = job
    ds = LeRobotSet(root, cameras=(cam,))
    path, t0 = ds.video(ep, cam)
    out = []
    for im in decode_at(path, t0, frames, ds.fps, IMAGE_SIZE):
        b = io.BytesIO()
        Image.fromarray(im).save(b, format="JPEG", quality=JPEG_Q, subsampling=JPEG_SUB)
        out.append(b.getvalue())
    return out


def run_jpeg(blobs):
    t = time.perf_counter()
    for b in blobs:
        a = np.array(Image.open(io.BytesIO(b)).convert("RGB"))
        assert a.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    return time.perf_counter() - t


def rate(fn, jobs, workers):
    t = time.perf_counter()
    if workers <= 1:
        list(map(fn, jobs))
    else:
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(fn, jobs, chunksize=4))
    return len(jobs) / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", default=os.environ.get("OPI_V2_SAMPLE"))
    ap.add_argument("--n", type=int, default=60, help="samples per source")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", help="write the numbers as JSON here")
    args = ap.parse_args()
    sample = Path(args.sample).expanduser()
    groups = {}
    for name, root, eps in sets_of(sample):
        groups.setdefault(name, []).append((root, eps))
    report = dict(cpu=os.cpu_count(), workers=args.workers, sources={})
    all_fly = []
    for name, sets in groups.items():
        jobs = []
        for k, (root, eps) in enumerate(sets):
            jobs += one_sample_jobs(name, root, eps, max(1, args.n // len(sets)), seed=k)
        fly = [run_fly(j) for j in jobs]
        win = [run_window(j) for j in jobs]
        blobs = [jpeg_bytes(j) for j in jobs[:20]]
        jp = [run_jpeg(b) for b in blobs]
        src = SOURCES[name]
        packs = []
        for root, eps in sets:
            ds = LeRobotSet(root, cameras=(cam_of(name, root),))
            packs += [run_pack((root, cam_of(name, root), ep, source_step(src, ds.fps))) for ep in eps[:3]]
        secs, nat, kept = sum(p[0] for p in packs), sum(p[1] for p in packs), sum(p[2] for p in packs)
        kb = float(np.mean([s for p in packs for s in p[3]])) / 1000
        cam0 = cam_of(name, sets[0][0])
        ds0 = LeRobotSet(sets[0][0], cameras=(cam0,))
        shape = ds0.features[cam0]["shape"]
        r = dict(native=f"{shape[1]}x{shape[0]} @ {ds0.fps:g} fps",
                 fly_ms=round(1000 * float(np.median(fly)), 1), window_ms=round(1000 * float(np.median(win)), 1),
                 jpeg_ms=round(1000 * float(np.median(jp)), 2),
                 pack_native_fps=round(nat / secs, 1), pack_stored_fps=round(kept / secs, 1), jpeg_kb=round(kb, 1))
        report["sources"][name] = r
        all_fly += jobs
        print(name, r, flush=True)
    # Multi-process rates over a mix of all sources.
    random.Random(0).shuffle(all_fly)
    report["fly_samples_per_s_1"] = round(rate(run_fly, all_fly, 1), 1)
    report[f"fly_samples_per_s_{args.workers}"] = round(rate(run_fly, all_fly, args.workers), 1)
    blobs = [jpeg_bytes(j) for j in all_fly[:120]]
    report["jpeg_samples_per_s_1"] = round(rate(run_jpeg, blobs, 1), 1)
    report[f"jpeg_samples_per_s_{args.workers}"] = round(rate(run_jpeg, blobs, args.workers), 1)
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
