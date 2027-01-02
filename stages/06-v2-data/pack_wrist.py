# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Wrist-camera sidecars for packed v2 stores, with no repacking of the external frames (the wrist
spec, section 2). For every data shard of a store:

  datasets/v2/<source>/wrist/shard-XXXX.tar       JPEG bytes, named <episode:07d>/<row:05d>.jpg as in
                                                  frames/, 256 x 256, quality 90, 4:4:4, the same plain
                                                  bicubic resize as the external frames
  datasets/v2/<source>/wrist/shard-XXXX.parquet   one row per row of data/shard-XXXX.parquet, in the same
                                                  order: episode, row, wrist_offset (int64), wrist_size
                                                  (int32), wrist_std (float32); wrist_offset -1, size 0
                                                  and std 0 where the episode has no wrist frame there
Rows are never dropped: an episode without a wrist camera (most community sets), a missing video or a
frame that does not decode gets -1 / 0. The Parquet file is written last and marks the shard done.
wrist/ holds only those two files per shard; reports/wrist-shard-XXXX.json and meta/wrist.json sum
the coverage.

Which wrist camera (WRIST_KEY): MolmoAct wrist, FMB image_wrist_1, Hydra wrist_image, ArmnetBench wrist
(wins and failures), Taco Play rgb_gripper, RoboArena's wrist video (failures; DROID's own wrist packs
elsewhere), and for the community SO-100/101 sets only the camera so100_wrist.csv marks view "wrist"
(the checked SigLIP 2 and eye verdicts; no name rules). The raw streams come from fetch_wrist.py,
under $OPI_DATA/raw/v2/<set>/wrist/. A two-arm store has a sidecar per wrist camera: wrist_pair.py.

  uv run stages/06-v2-data/pack_wrist.py --source hydra [--workers 3]
  uv run stages/06-v2-data/pack_wrist.py --source hydra --sheet 50     # contact sheet of 50 random pairs
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from common import atomic_write_json, data_root, write_parquet  # noqa: E402
from sources import IMAGE_SIZE, SOURCES, V4_DIR, v4_rows  # noqa: E402

FORMAT = "open-pi v2 wrist sidecar 1"
WRIST_CSV = HERE / "so100_wrist.csv"
WRIST_KEY = {
    "molmoact_household": "observation.images.wrist",
    "molmoact_tabletop": "observation.images.wrist",
    "fmb": "observation.images.image_wrist_1",
    "hydra": "observation.images.wrist_image",
    "armnetbench": "observation.images.wrist",
    "armnetbench_fail": "observation.images.wrist",
    "taco_play": "observation.images.rgb_gripper",
    "roboarena_fail": "video_wrist",
    "so100_v1": "so100_wrist.csv",
    "so100_v2": "so100_wrist.csv",
    "so100_v3": "so100_wrist.csv",
    "so100_v4": "so100_v4_wrist.csv",
    "so101_sim": "observation.images.wrist",
}
BESIDE = ("so100_v4", "so101_sim")           # their wrist videos lie in the set's own folder, beside the main camera's, and not under wrist/


def so100_wrist(source: str) -> dict[str, str]:
    """{set: wrist camera feature key} of so100_wrist.csv (view "wrist") for a community source; so100_v4's list is so100_v4_pack.py's, with whole
    feature keys, each checked by its share of still pixels."""
    if source == "so100_v4":
        rows = v4_rows("wrist")
        if not rows:
            raise SystemExit(f"so100_v4: no wrist cameras: ${V4_DIR} names no folder with so100_v4_wrist.csv")
        return {r["set"]: r["camera"] for r in rows if r["view"] == "wrist"}
    with open(WRIST_CSV, newline="") as f:
        return {r["set"]: f"observation.images.{r['camera']}" for r in csv.DictReader(f)
                if r["source"] == source and r["view"] == "wrist"}


def episode_jobs(source: str, store: Path, raw: Path) -> dict[int, dict]:
    """{episode: what the worker needs to find its wrist video} for every packed episode."""
    src = SOURCES[source]
    et = pq.read_table(store / "meta" / "episodes.parquet").to_pylist()
    base = raw / (src.raw_from or src.name)
    cams = so100_wrist(source) if src.kind == "community" else {}
    ra = {}
    if src.kind == "roboarena":
        for r in (json.loads(x) for x in open(base / "index.jsonl") if x.strip()):
            ra[(r["session"], r["label"])] = r.get("video_wrist")
    out = {}
    for e in et:
        j = dict(source=source, src_episode=int(e["src_episode"]), length=int(e["length"]), fps=float(e["fps"]))
        if src.kind == "community":
            cam = cams.get(e["set"])
            j.update(meta=str(base / e["set"]), wrist=str(base / e["set"] if source in BESIDE else base / "wrist" / e["set"]), camera=cam)
        elif src.kind == "roboarena":
            p = ra.get((e.get("session"), e.get("policy_label")))
            j.update(video=str(base / "wrist" / p) if p else None, camera="video_wrist" if p else None)
        else:
            j.update(meta=str(base), wrist=str(base if source in BESIDE else base / "wrist"), camera=WRIST_KEY[source])
        out[int(e["episode"])] = j
    return out


def _decode_some(path: Path, t0: float, fps: float, want: list[int]) -> dict[int, np.ndarray]:
    """The frames of `want` (native numbers from t0) that decode, resized; others are absent."""
    import av
    from lerobot_io import _resize
    got: dict[int, np.ndarray] = {}
    need = set(want)
    half = 0.5 / fps
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        if t0 > half:
            c.seek(int(max(0.0, t0 - half) / s.time_base), stream=s, backward=True, any_frame=False)
        top = max(need)
        for fr in c.decode(s):
            k = int(round((fr.time - t0) * fps))
            if k in need and k not in got:
                got[k] = _resize(fr.to_ndarray(format="rgb24"), IMAGE_SIZE)
            if k >= top:
                break
    return got


def wrist_frames(job: dict, frames: list[int]) -> tuple[dict[int, np.ndarray], str]:
    """{native frame: image} for the episode's rows, and why some or all are missing ("" if none)."""
    if not job.get("camera"):
        return {}, "no wrist camera"
    try:
        if "unit" in job:                            # a unit of paired.py's plan names its own files
            import paired
            return paired.wrist_frames(job["unit"], frames)
        if job["source"] == "roboarena_fail":
            import roboarena
            p = Path(job["video"])
            if not p.exists():
                return {}, "video not downloaded"
            imgs = roboarena.decode_index(p, job["length"], frames)
            return dict(zip(frames, imgs)), ""
        from lerobot_io import LeRobotSet
        meta = Path(job["meta"])
        v3 = json.load(open(meta / "meta" / "info.json"))["codebase_version"] == "v3.0"
        ds = LeRobotSet(meta, cameras=(job["camera"],) if v3 else ())
        path, t0 = ds.video(job["src_episode"], job["camera"])
        path = Path(job["wrist"]) / path.relative_to(meta)
        if not path.exists():
            return {}, "video not downloaded"
        got = _decode_some(path, t0, ds.fps, frames)
        return got, "" if len(got) == len(set(frames)) else "frames missing"
    except Exception as e:
        return {}, f"{type(e).__name__}: {str(e)[:120]}"


def episode_work(args):
    ep, job, rows, frames = args
    got, why = wrist_frames(job, frames)
    from pack_v2 import encode_frames
    keys = [f for f in frames if f in got]
    jpegs, std = encode_frames([got[f] for f in keys]) if keys else ([], [])
    by = {f: (j, s) for f, j, s in zip(keys, jpegs, std)}
    return ep, [(r, *by[f]) if f in by else (r, None, 0.0) for r, f in zip(rows, frames)], why


def pack_shard(source: str, store: Path, k: int, jobs: dict[int, dict], workers: int) -> dict:
    out = store / "wrist"
    tar_path, pq_path = out / f"shard-{k:04d}.tar", out / f"shard-{k:04d}.parquet"
    if pq_path.exists() and tar_path.exists():
        return json.loads((store / "reports" / f"wrist-shard-{k:04d}.json").read_text())
    t0 = time.time()
    d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "frame"])
    ep, row, frame = (d[c].to_numpy() for c in ("episode", "row", "frame"))
    order = {}
    for i, e in enumerate(ep.tolist()):
        order.setdefault(e, []).append(i)
    work = [(e, jobs[e], row[idx].tolist(), frame[idx].tolist()) for e, idx in order.items()]
    out.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(tar_path.name + f".tmp{os.getpid()}")
    found: dict[tuple[int, int], tuple[str, float]] = {}
    why_count: dict[str, int] = {}
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    results = pool.map(episode_work, work, chunksize=2) if pool else map(episode_work, work)
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
        for e, items, why in results:
            if why:
                why_count[why.split(":")[0]] = why_count.get(why.split(":")[0], 0) + 1
            for r, data, std in items:
                if data is None:
                    continue
                info = tarfile.TarInfo(f"{e:07d}/{r:05d}.jpg")
                info.size, info.mtime, info.mode = len(data), 0, 0o444
                tar.addfile(info, io.BytesIO(data))
                found[(e, r)] = (info.name, std)
    if pool:
        pool.shutdown()
    with tarfile.open(tmp, "r") as tar:
        where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
    off = np.full(len(d), -1, np.int64)
    size = np.zeros(len(d), np.int32)
    std = np.zeros(len(d), np.float32)
    for i, (e, r) in enumerate(zip(ep.tolist(), row.tolist())):
        f = found.get((e, r))
        if f:
            off[i], size[i] = where[f[0]]
            std[i] = f[1]
    os.replace(tmp, tar_path)
    table = pa.table({"episode": pa.array(ep, pa.int32()), "row": pa.array(row, pa.int32()),
                      "wrist_offset": pa.array(off, pa.int64()), "wrist_size": pa.array(size, pa.int32()),
                      "wrist_std": pa.array(std, pa.float32())})
    rep = dict(shard=k, rows=len(d), with_wrist=int((off >= 0).sum()), episodes=len(order),
               episodes_with_wrist=len({e for e, _ in found}), missing_why=why_count,
               tar_bytes=tar_path.stat().st_size, seconds=round(time.time() - t0, 1))
    atomic_write_json(store / "reports" / f"wrist-shard-{k:04d}.json", rep)
    write_parquet(table, pq_path)                    # last: marks the shard done
    print(f"{source} wrist shard {k:04d}: {rep['with_wrist']}/{rep['rows']} rows, {rep['episodes_with_wrist']}/"
          f"{rep['episodes']} episodes, {rep['tar_bytes'] / 1e9:.2f} GB, {rep['seconds']} s, missing {why_count}", flush=True)
    return rep


def check(store: Path, shards: list[int]) -> None:
    """Every data shard has a sidecar with the same rows in the same order, offsets inside the tar."""
    for k in shards:
        d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row"])
        w = pq.read_table(store / "wrist" / f"shard-{k:04d}.parquet")
        assert w.column_names == ["episode", "row", "wrist_offset", "wrist_size", "wrist_std"], w.column_names
        assert len(w) == len(d) and w["episode"].equals(d["episode"].cast(pa.int32())) \
            and w["row"].equals(d["row"].cast(pa.int32())), f"shard {k}: rows differ from data/"
        off, size = w["wrist_offset"].to_numpy(), w["wrist_size"].to_numpy()
        n = (store / "wrist" / f"shard-{k:04d}.tar").stat().st_size
        assert ((off == -1) == (size == 0)).all() and (off[off >= 0] + size[off >= 0] <= n).all(), f"shard {k}: bad offsets"


def sheet(store: Path, n: int, out: Path, seed: int = 0):
    """n random (external, wrist) pairs among rows with a wrist frame, as one contact sheet."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    shards = sorted(int(p.stem[-4:]) for p in (store / "wrist").glob("shard-*.parquet"))
    cand = []
    for k in shards:
        w = pq.read_table(store / "wrist" / f"shard-{k:04d}.parquet")
        d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["jpeg_offset", "jpeg_size"])
        ok = np.flatnonzero(w["wrist_offset"].to_numpy() >= 0)
        for i in ok:
            cand.append((k, int(d["jpeg_offset"][int(i)].as_py()), int(d["jpeg_size"][int(i)].as_py()),
                         int(w["wrist_offset"][int(i)].as_py()), int(w["wrist_size"][int(i)].as_py()),
                         int(w["episode"][int(i)].as_py())))
    if not cand:
        raise SystemExit("no row has a wrist frame")
    pick = [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]
    t = 128
    cols = 5
    W = Image.new("RGB", (cols * 2 * t + (cols - 1) * 8, -(-len(pick) // cols) * t), "white")
    for j, (k, eo, es, wo, ws, e) in enumerate(pick):
        with open(store / "frames" / f"shard-{k:04d}.tar", "rb") as f:
            f.seek(eo)
            ext = Image.open(io.BytesIO(f.read(es))).convert("RGB").resize((t, t))
        with open(store / "wrist" / f"shard-{k:04d}.tar", "rb") as f:
            f.seek(wo)
            wr = Image.open(io.BytesIO(f.read(ws))).convert("RGB").resize((t, t))
        x, y = (j % cols) * (2 * t + 8), (j // cols) * t
        W.paste(ext, (x, y))
        W.paste(wr, (x + t, y))
    W.save(out, quality=85)
    print(f"sheet of {len(pick)} pairs (external | wrist) from {len({p[5] for p in pick})} episodes: {out}", flush=True)


def summarise(source: str, store: Path) -> dict:
    """Check every sidecar against its data shard and write meta/wrist.json, the coverage of the whole store."""
    shards = sorted(int(p.stem[-4:]) for p in (store / "data").glob("shard-*.parquet"))
    reps = [json.loads((store / "reports" / f"wrist-shard-{k:04d}.json").read_text()) for k in shards]
    check(store, shards)
    rows, withw = sum(r["rows"] for r in reps), sum(r["with_wrist"] for r in reps)
    why: dict[str, int] = {}
    for r in reps:
        for k, v in r["missing_why"].items():
            why[k] = why.get(k, 0) + v
    info = dict(format=FORMAT, source=source, camera=WRIST_KEY[source], image_size=IMAGE_SIZE, jpeg_quality=90,
                jpeg_subsampling="4:4:4", shards=len(shards), rows=rows, rows_with_wrist=withw,
                coverage=round(withw / max(rows, 1), 4), episodes=sum(r["episodes"] for r in reps),
                episodes_with_wrist=sum(r["episodes_with_wrist"] for r in reps), episodes_missing_why=why,
                gb=round(sum(r["tar_bytes"] for r in reps) / 1e9, 2))
    if SOURCES[source].kind == "community":
        info["sets_with_wrist"] = len(so100_wrist(source))
    atomic_write_json(store / "meta" / "wrist.json", info)
    print(f"{source} wrist: {withw:,}/{rows:,} rows ({100 * info['coverage']:.1f}%), {info['episodes_with_wrist']:,}/"
          f"{info['episodes']:,} episodes, {info['gb']} GB; missing {why}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=sorted(WRIST_KEY))
    ap.add_argument("--data", help="default $OPI_DATA/datasets/v2")
    ap.add_argument("--raw", help="default $OPI_DATA/raw/v2")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sheet", type=int, default=0, help="only write a contact sheet of this many random pairs")
    ap.add_argument("--sheet-out", default=None)
    a = ap.parse_args()
    try:
        os.nice(max(0, 19 - os.nice(0)))
    except OSError:
        pass
    store = (Path(a.data).expanduser() if a.data else data_root() / "datasets" / "v2") / a.source
    raw = Path(a.raw).expanduser() if a.raw else data_root() / "raw" / "v2"
    if a.sheet:
        sheet(store, a.sheet, Path(a.sheet_out or store / "reports" / "wrist-sheet.jpg").expanduser())
        return
    jobs = episode_jobs(a.source, store, raw)
    shards = sorted(int(p.stem[-4:]) for p in (store / "data").glob("shard-*.parquet"))
    for k in shards:
        pack_shard(a.source, store, k, jobs, a.workers)
    summarise(a.source, store)


if __name__ == "__main__":
    main()
