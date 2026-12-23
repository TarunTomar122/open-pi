# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Instructions for DROID's failures (docs/pilots/2026-12-21-real-failures.md, section 3).

In lerobot/droid_1.0.1 almost no failed episode has an instruction: DROID's crowdsourced language
covers the successes only (about 55 of 16,794 failures carry any). DROID's raw release keeps, per
episode, the task the operator typed or picked in the collection GUI (`current_task` in
droid_raw/1.0.1/<lab>/failure/<date>/<folder>/metadata_*.json, about 1.8 KB each, 15,156 failure files,
27 MB). The LeRobot copy has no file path, but its first-frame columns match the raw metadata: the
collector id (= the raw user id), the three camera extrinsics (to 1e-5) and the length (the raw
trajectory_length is one longer).

`current_task` is a GUI category ("Move object into or out of container (ex: drawer, ...)") for
about 77% of failures and free text ("put pen in cup") for the rest. Only free text that passes the
instruction rules of sources.label_problem becomes an instruction here; the rest is written out with
kind "category" or "unusable" for a VLM labeller to name later (the category as a hint), so a
category string never reaches the model as if it were an instruction (V would learn "category text =
failure").

  uv run stages/06-v2-data/droid_task_map.py fetch --out <folder> --threads 16   # the failure metadata, 27 MB
  uv run stages/06-v2-data/droid_task_map.py build --droid <raw>/droid --meta <folder> --out droid_tasks.csv
then  pack_v2.py --source droid_fail --task-map droid_tasks.csv  (or DROID_TASK_MAP=... fetch_v2.sh).
The CSV holds episode_index, task and kind only (no collector or lab ids).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sources import label_problem  # noqa: E402

BUCKET, PREFIX = "gresearch", "robotics/droid_raw/1.0.1/"
CAMS = (("ext1_cam_extrinsics", "camera_extrinsics.exterior_1_left"),
        ("ext2_cam_extrinsics", "camera_extrinsics.exterior_2_left"),
        ("wrist_cam_extrinsics", "camera_extrinsics.wrist_left"))
TOL = 1e-5


def fetch(out: Path, pause: float = 0.02, threads: int = 1) -> int:
    """Every failure episode's metadata JSON, through the public GCS JSON API (resumable). threads:
    downloads at once (each still pausing `pause` seconds between its files)."""
    from concurrent.futures import ThreadPoolExecutor
    out.mkdir(parents=True, exist_ok=True)
    api = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"

    def get(name: str) -> int:
        dest = out / name.split("/")[-1]
        if dest.exists():
            return 0
        url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(name)}"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
        time.sleep(pause)
        return 1

    token, n = None, 0
    with ThreadPoolExecutor(threads) as pool:
        while True:
            q = dict(prefix=PREFIX, matchGlob="**/failure/**/metadata_*.json", fields="items(name),nextPageToken",
                     maxResults="1000", **({"pageToken": token} if token else {}))
            with urllib.request.urlopen(f"{api}?{urllib.parse.urlencode(q)}", timeout=120) as r:
                page = json.load(r)
            n += sum(pool.map(get, [it["name"] for it in page.get("items", [])]))
            token = page.get("nextPageToken")
            if not token:
                return n


def kind_of(task: str) -> str:
    t = (task or "").strip()
    if not t:
        return "none"
    if "(ex" in t.lower() or "e.g." in t.lower():
        return "category"
    return "unusable" if label_problem(t) else "free"


def lerobot_failures(root: Path) -> list[dict]:
    """First-frame rows of the failed episodes in a LeRobot v3.0 DROID folder: episode, collector,
    extrinsics, length. Only each episode's own first row is read: the one at its meta's
    dataset_from_index in its meta's data file. lerobot/droid_1.0.1 (at sources.py's revision) also
    holds 70 data files no episode's meta points to (file-086 ... file-155 of chunk-000), whose rows
    reuse the episode numbers of other episodes, with other lengths, instructions and success flags."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    meta = {}
    for p in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        t = pq.read_table(p, columns=["episode_index", "length", "data/chunk_index", "data/file_index", "dataset_from_index"])
        for r in t.to_pylist():
            meta[r["episode_index"]] = r
    files = {}
    for r in meta.values():
        files.setdefault((r["data/chunk_index"], r["data/file_index"]), []).append(r)
    rows = []
    cols = ["episode_index", "frame_index", "index", "is_episode_successful", "collector_id"] + [c for _, c in CAMS]
    for (c, f), eps in sorted(files.items()):
        p = root / "data" / f"chunk-{c:03d}" / f"file-{f:03d}.parquet"
        t = pq.read_table(p, columns=cols)
        t = t.filter(pc.is_in(t["index"], pa.array([r["dataset_from_index"] for r in eps], pa.int64())))
        for r in t.to_pylist():
            m = meta.get(r["episode_index"])
            if m is None or r["index"] != m["dataset_from_index"] or r["frame_index"] != 0:
                continue
            if r["is_episode_successful"] is False:
                r["length"] = m["length"]
                rows.append(r)
    return rows


def build(droid: Path, meta: Path, out: Path) -> Counter:
    raw = {}
    for p in meta.glob("metadata_*.json"):
        m = json.load(open(p))
        if m.get("success"):
            continue
        raw.setdefault((str(m.get("user_id", "")), int(m.get("trajectory_length", -1))), []).append(m)
    stats = Counter()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "task", "kind"])
        for r in lerobot_failures(droid):
            cands = raw.get((str(r["collector_id"]), int(r["length"] or -2) + 1), [])
            hit = [m for m in cands if all(np.allclose(np.asarray(m[a], float), np.asarray(r[b], float), atol=TOL)
                                           for a, b in CAMS)]
            if len(hit) != 1:
                stats["no match" if not hit else "ambiguous"] += 1
                continue
            task = " ".join(str(hit[0].get("current_task") or "").split())
            k = kind_of(task)
            stats[k] += 1
            w.writerow([r["episode_index"], task, k])
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("--threads", type=int, default=1, help="downloads at once")
    b = sub.add_parser("build")
    b.add_argument("--droid", required=True, help="the lerobot/droid_1.0.1 folder (meta/ and data/ are enough)")
    b.add_argument("--meta", required=True, help="the folder of failure metadata JSONs (fetch)")
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "fetch":
        print(f"fetched {fetch(Path(a.out).expanduser(), threads=a.threads)} metadata files", flush=True)
    else:
        st = build(Path(a.droid).expanduser(), Path(a.meta).expanduser(), Path(a.out).expanduser())
        print(json.dumps(dict(st)), flush=True)


if __name__ == "__main__":
    main()
