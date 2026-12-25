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

  uv run stages/06-v2-data/droid_task_map.py fetch --out <folder>             # the failure metadata, 27 MB
  uv run stages/06-v2-data/droid_task_map.py build --droid <raw>/droid --meta <folder> --out droid_tasks.csv
  ... fetch --outcome success and build --outcome success: the same for the successes (59,740 files), for droid_text_check.py --win-tasks
then  pack_v2.py --source droid_fail --task-map droid_tasks.csv  (or DROID_TASK_MAP=... fetch_v2.sh).
The CSV holds episode_index, task and kind only (no collector or lab ids).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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


def fetch(out: Path, outcome: str = "failure", workers: int = 16) -> int:
    """Every failed (or successful) episode's metadata JSON, through the public GCS JSON API (resumable)."""
    out.mkdir(parents=True, exist_ok=True)
    api = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
    token, n = None, 0

    def one(name):
        dest = out / name.split("/")[-1]
        if dest.exists():
            return 0
        with urllib.request.urlopen(f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(name)}", timeout=60) as r:
            data = r.read()
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return 1
    while True:
        q = dict(prefix=PREFIX, matchGlob=f"**/{outcome}/**/metadata_*.json", fields="items(name),nextPageToken",
                 maxResults="1000", **({"pageToken": token} if token else {}))
        with urllib.request.urlopen(f"{api}?{urllib.parse.urlencode(q)}", timeout=120) as r:
            page = json.load(r)
        with ThreadPoolExecutor(workers) as ex:
            n += sum(ex.map(one, [it["name"] for it in page.get("items", [])]))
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


def lerobot_failures(root: Path, success: bool = False) -> list[dict]:
    """First-frame rows of the failed (or successful) episodes in a LeRobot v3.0 DROID folder: episode, collector,
    extrinsics, length. The published folder also holds data files from an older split, in which episodes come a second
    time with other contents (42,644 of them), so a row counts only in the file that meta/episodes names for it."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    lengths, home = {}, {}
    for p in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        t = pq.read_table(p, columns=["episode_index", "length", "data/chunk_index", "data/file_index"])
        lengths.update(zip(t["episode_index"].to_pylist(), t["length"].to_pylist()))
        home.update(zip(t["episode_index"].to_pylist(), zip(t["data/chunk_index"].to_pylist(), t["data/file_index"].to_pylist())))
    rows = []
    cols = ["episode_index", "frame_index", "is_episode_successful", "collector_id"] + [c for _, c in CAMS]
    for p in sorted((root / "data").glob("*/*.parquet")):
        t = pq.read_table(p, columns=cols)
        t = t.filter(pc.and_(pc.equal(t["frame_index"], 0), pc.equal(t["is_episode_successful"], success)))
        here = int(p.parent.name.split("-")[1]), int(p.stem.split("-")[1])
        for r in t.to_pylist():
            if home.get(r["episode_index"]) != here:
                continue
            r["length"] = lengths.get(r["episode_index"])
            rows.append(r)
    return rows


def build(droid: Path, meta: Path, out: Path, success: bool = False) -> Counter:
    raw = {}
    for p in meta.glob("metadata_*.json"):
        m = json.load(open(p))
        if bool(m.get("success")) != success:
            continue
        raw.setdefault((str(m.get("user_id", "")), int(m.get("trajectory_length", -1))), []).append(m)
    stats = Counter()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "task", "kind"])
        for r in lerobot_failures(droid, success):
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
    b = sub.add_parser("build")
    b.add_argument("--droid", required=True, help="the lerobot/droid_1.0.1 folder (meta/ and data/ are enough)")
    b.add_argument("--meta", required=True, help="the folder of failure metadata JSONs (fetch)")
    b.add_argument("--out", required=True)
    for p in (f, b):
        p.add_argument("--outcome", choices=("failure", "success"), default="failure")
    a = ap.parse_args()
    if a.cmd == "fetch":
        print(f"fetched {fetch(Path(a.out).expanduser(), a.outcome)} metadata files", flush=True)
    else:
        st = build(Path(a.droid).expanduser(), Path(a.meta).expanduser(), Path(a.out).expanduser(), a.outcome == "success")
        print(json.dumps(dict(st)), flush=True)


if __name__ == "__main__":
    main()
