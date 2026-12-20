# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""P4: decode the image_0 camera once and store every frame as a JPEG (docs/data.md, step P4).

One run handles one or more of the 54 chunks of 1,000 episodes. For each chunk it writes:
  datasets/bridge_jpeg/frames/chunk-XXX.tar      the JPEG bytes, one tar member per frame
  datasets/bridge_jpeg/data/chunk-XXX.parquet    one row per frame: the IPEC columns, where the
                                                 frame's bytes sit in the tar, and two measurements
  datasets/bridge_jpeg/reports/chunk-XXX.json    counts, sizes and times for the checks (P4 check)

Why a tar file and not one file per frame: the shared filesystem is slow with millions of small
files. A tar is one big file that any tool can list or unpack, and the Parquet table stores each
frame's byte offset and size inside it, so the loader reads a frame with one seek and one read.

Frames stay at their own 256 x 256 pixels (no resizing). JPEG quality 90, with full colour
resolution (4:4:4) by default; see the README for why. Each frame also gets:
  pixel_std   the standard deviation of its pixel values (the blank-view check), and
  jpeg_psnr   how close the JPEG is to the decoded video frame, in dB (the quality check).

Work happens in a temporary folder on local disk ($OPI_SCRATCH); the finished files are copied
to the data root under a temporary name and then renamed, the report last. A chunk whose report
exists is skipped, so the job can simply be run again after a failure.

Run from the repo root:
  uv run stages/00-set-the-table/data/p4_frames.py --chunks 0          # one chunk
  uv run stages/00-set-the-table/data/p4_frames.py --chunks 0-53       # all of them, one after another
In a Slurm array job, --chunks defaults to $SLURM_ARRAY_TASK_ID.
"""
import argparse
import io
import json
import os
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from common import (CHUNK_SIZE, JPEG_QUALITY, JPEG_SUBSAMPLING, N_CHUNKS, Paths, atomic_copy, atomic_write_json,
                    banner, n_cpus, read_ipec_episodes, scratch_dir, write_parquet)

IPEC_COLUMNS = ["observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"]


def member_name(ep: int, frame: int) -> str:
    return f"{ep:06d}/{frame:03d}.jpg"


def encode_episode(job):
    """Runs in a worker process: read one episode's table, decode its video, encode the JPEGs."""
    root, ep, quality, subsampling = job
    paths = Paths(root)
    table = pq.read_table(paths.ipec_parquet(ep), columns=IPEC_COLUMNS)
    with av.open(str(paths.ipec_video(ep))) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1      # one process per core already; no extra decoder threads
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    jpegs, std, psnr = [], [], []
    for frame in frames:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
        data = buf.getvalue()
        back = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float32)
        mse = float(np.mean((back - frame.astype(np.float32)) ** 2))
        jpegs.append(data)
        std.append(float(frame.std()))
        psnr.append(10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0)
    return dict(ep=ep, table=table, jpegs=jpegs, pixel_std=std, jpeg_psnr=psnr,
                n_decoded=len(frames), shape=list(frames[0].shape) if frames else None)


def process_chunk(paths: Paths, c: int, episodes: list[dict], workers: int, only_present: bool, force: bool):
    report_path = paths.chunk_report(c)
    if report_path.exists() and not force:
        r = json.load(open(report_path))
        if paths.chunk_tar(c).exists() and paths.chunk_tar(c).stat().st_size == r["tar_bytes"] and paths.chunk_table(c).exists():
            print(f"chunk {c:03d}: already done, skipping", flush=True)
            return r
    t0 = time.time()
    eps = [e["ep"] for e in episodes if e["ep"] // CHUNK_SIZE == c]
    missing = [ep for ep in eps if not (paths.ipec_video(ep).exists() and paths.ipec_parquet(ep).exists())]
    if missing and not only_present:
        raise FileNotFoundError(f"chunk {c}: {len(missing)} episodes have no video or Parquet file, e.g. {missing[:5]}")
    eps = [ep for ep in eps if ep not in set(missing)]
    if not eps:
        print(f"chunk {c:03d}: no episodes on disk, nothing written", flush=True)
        return None
    tmp = scratch_dir(f"p4-chunk{c:03d}")
    tar_tmp = tmp / f"chunk-{c:03d}.tar"
    tables, bad, n_frames, jpeg_bytes = [], [], 0, 0
    offsets_names = []
    print(f"chunk {c:03d}: {len(eps)} episodes with {workers} processes", flush=True)
    jobs = [(str(paths.root), ep, JPEG_QUALITY, JPEG_SUBSAMPLING) for ep in eps]
    with ProcessPoolExecutor(workers) as pool, tarfile.open(tar_tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
        for res in pool.map(encode_episode, jobs, chunksize=4):
            ep, t = res["ep"], res["table"]
            ok = (res["n_decoded"] == len(t) and res["shape"] == [256, 256, 3]
                  and (t.column("frame_index").to_numpy() == np.arange(len(t))).all()
                  and (t.column("episode_index").to_numpy() == ep).all())
            if not ok:   # leave the episode out and record it; the P4 check then fails
                bad.append(dict(ep=ep, decoded=res["n_decoded"], parquet_rows=len(t), shape=res["shape"]))
                continue
            for j, data in enumerate(res["jpegs"]):
                info = tarfile.TarInfo(member_name(ep, j))
                info.size, info.mtime, info.mode = len(data), 0, 0o444   # fixed fields: the same input gives the same tar
                tar.addfile(info, io.BytesIO(data))
                jpeg_bytes += len(data)
            n_frames += len(t)
            tables.append(t.append_column("pixel_std", pa.array(res["pixel_std"], pa.float32()))
                           .append_column("jpeg_psnr", pa.array(res["jpeg_psnr"], pa.float32())))
    # Read the finished tar's own index to get each member's data offset, rather than trusting
    # arithmetic about header sizes.
    with tarfile.open(tar_tmp, "r") as tar:
        where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
    table = pa.concat_tables(tables) if tables else None
    if table is not None:
        names = [member_name(e, f) for e, f in zip(table.column("episode_index").to_pylist(), table.column("frame_index").to_pylist())]
        table = table.append_column("jpeg_offset", pa.array([where[n][0] for n in names], pa.int64()))
        table = table.append_column("jpeg_size", pa.array([where[n][1] for n in names], pa.int32()))
        write_parquet(table, tmp / "table.parquet")
    tar_bytes = tar_tmp.stat().st_size
    psnr = table.column("jpeg_psnr").to_numpy() if table is not None else np.array([])
    std = table.column("pixel_std").to_numpy() if table is not None else np.array([])
    report = dict(chunk=c, episodes=len(eps) - len(bad), frames=n_frames, bad_episodes=bad, missing_episodes=len(missing),
                  tar_bytes=tar_bytes, jpeg_bytes=jpeg_bytes,
                  kb_per_frame=round(jpeg_bytes / max(1, n_frames) / 1000, 2),
                  psnr_min=float(psnr.min()) if len(psnr) else None, psnr_p01=float(np.percentile(psnr, 1)) if len(psnr) else None,
                  frames_psnr_below_38=int((psnr < 38).sum()), frames_std_below_2=int((std < 2).sum()),
                  jpeg_quality=JPEG_QUALITY, jpeg_subsampling=JPEG_SUBSAMPLING, av=av.__version__,
                  seconds=round(time.time() - t0, 1), processes=workers)
    # Copy to the shared filesystem: the tar and the table first, the report last (it marks the chunk done).
    if table is not None:
        atomic_copy(tar_tmp, paths.chunk_tar(c))
        atomic_copy(tmp / "table.parquet", paths.chunk_table(c))
    report["seconds_with_copy"] = round(time.time() - t0, 1)
    atomic_write_json(report_path, report)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"chunk {c:03d}: {report['episodes']} episodes, {n_frames} frames, {report['kb_per_frame']} KB per frame, "
          f"{tar_bytes / 1e6:.0f} MB, PSNR min {report['psnr_min']}, {len(bad)} bad episodes, "
          f"{report['seconds_with_copy']} s", flush=True)
    return report


def parse_chunks(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", default=os.environ.get("SLURM_ARRAY_TASK_ID"), help="e.g. 0, 0-53 or 3,7")
    ap.add_argument("--workers", type=int, default=n_cpus())
    ap.add_argument("--only-present", action="store_true", help="for tests: skip episodes whose files are not downloaded")
    ap.add_argument("--force", action="store_true", help="redo chunks that are already done")
    args = ap.parse_args()
    if args.chunks is None:
        ap.error("give --chunks (or run as a Slurm array task)")
    paths = Paths()
    banner("P4 frames", paths)
    episodes = read_ipec_episodes(paths)
    for c in parse_chunks(args.chunks):
        assert 0 <= c < N_CHUNKS, c
        process_chunk(paths, c, episodes, args.workers, args.only_present, args.force)


if __name__ == "__main__":
    main()
