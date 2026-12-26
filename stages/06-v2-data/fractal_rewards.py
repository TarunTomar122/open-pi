# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Which Fractal episodes never got a reward. The original release (RT-1, fractal20220817_data) has a reward per step, 1 when
the task is done; the LeRobot copy our store was packed from dropped it, so every episode trained as a success. This script
reads the reward back and writes fractal_failures.csv, which the loader (episode_faults.py) leaves out: not for the policy, and
not as a failure for the value expert either, because over half of them look finished.

  uv run stages/06-v2-data/fractal_rewards.py --store <datasets/v2/fractal> [--workers 6]

It streams the 1,024 public files (111 GB in all, one per worker in memory, nothing on disk; about 7.5 minutes with 8 workers on a fast line),
keeps the reward, the text and the pose, and finds each episode in the store by its text, its length and its first and last
position. Run it where the network is fast (the A100, Modal), never on a laptop. The list names an episode by its number, and
carries its text and length, so a store packed in another order is noticed.
"""
from __future__ import annotations

import argparse
import csv
import http.client
import os
import re
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tfrecord_io import parse_example  # noqa: E402

HOST, FOLDER, FILES = "storage.googleapis.com", "/gresearch/robotics/fractal20220817_data/0.1.0", 1024
REWARD, TEXT, POSE = "steps/reward", "steps/observation/natural_language_instruction", "steps/observation/base_pose_tool_reached"
OUT = HERE / "fractal_failures.csv"
COLUMNS = ("source", "episode", "split", "fault", "n_rows", "text", "detail")


def norm(text) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).split())


def position_key(xyz) -> tuple:
    """The first and last position of an episode in millimetres."""
    x = np.asarray(xyz, np.float64)
    return tuple(int(v) for v in np.round(1000 * np.r_[x[0], x[-1]]))


def summary(record: bytes) -> dict:
    """One source episode: its rows, text, reward and end positions."""
    e = parse_example(record, (REWARD, TEXT, POSE))
    r = np.asarray(e[REWARD], np.float64)
    p = np.asarray(e[POSE], np.float64).reshape(len(r), 7)
    return dict(n=len(r), text=e[TEXT][0].decode(), reward=float(r.max()), last=float(r[-1]), first_xyz=p[0, :3].tolist(), last_xyz=p[-1, :3].tolist())


def read_file(k: int, tries: int = 5) -> list[dict]:
    """The episodes of source file k, streamed record by record."""
    name = f"fractal20220817_data-train.tfrecord-{k:05d}-of-{FILES:05d}"
    for left in range(tries - 1, -1, -1):
        try:
            c = http.client.HTTPSConnection(HOST, timeout=60)
            c.request("GET", f"{FOLDER}/{name}")
            r = c.getresponse()
            if r.status != 200:
                raise OSError(f"{name}: HTTP {r.status}")
            size, seen, out = int(r.headers["Content-Length"]), 0, []

            def take(n):
                data = r.read(n)
                if len(data) != n:
                    raise OSError(f"{name}: cut short")
                return data
            while seen < size:
                n = struct.unpack("<Q", take(12)[:8])[0]
                out.append(dict(summary(take(n)), file=k, record=len(out)))
                take(4)
                seen += n + 16
            c.close()
            return out
        except (OSError, http.client.HTTPException):
            if not left:
                raise
            time.sleep(2 ** (tries - left))


def match(source: list[dict], store: list[dict]) -> tuple[dict, dict]:
    """({store episode: its source episodes}, counts). store: dicts of episode, n, text, first_xyz, last_xyz. An episode is found
    by text, length and end positions, one millimetre of rounding allowed; copies share their source episodes."""
    by: dict[tuple, list] = {}
    for s in source:
        by.setdefault((s["n"], norm(s["text"])), []).append(s)
    ends = {k: np.array([s["first_xyz"] + s["last_xyz"] for s in v]) for k, v in by.items()}
    out, count = {}, Counter()
    for e in store:
        k = (e["n"], norm(e["text"]))
        hit = []
        if k in by:
            d = np.abs(ends[k] - np.r_[e["first_xyz"], e["last_xyz"]]).max(1)
            hit = [by[k][i] for i in np.flatnonzero(d < 1e-3)]
        count["found" if hit else "not found"] += 1
        if hit:
            out[e["episode"]] = hit
    return out, dict(count)


def failures(found: dict) -> tuple[list[int], list[int]]:
    """(the store episodes whose every source episode has no reward, the ones whose source episodes disagree)."""
    none = {e: [s["reward"] <= 0 for s in v] for e, v in found.items()}
    return sorted(e for e, v in none.items() if all(v)), sorted(e for e, v in none.items() if any(v) and not all(v))


def read_store(store: Path) -> list[dict]:
    import pyarrow.parquet as pq
    meta = {r["episode"]: r for r in pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "n_rows", "instruction", "split"]).to_pylist()}
    out = []
    for f in sorted((store / "data").glob("shard-*.parquet")):
        t = pq.read_table(f, columns=["episode", "row", "state"]).sort_by([("episode", "ascending"), ("row", "ascending")])
        ep, S = t["episode"].to_numpy(), t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        a = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        for i, j in zip(a, np.r_[a[1:], len(ep)]):
            m = meta[int(ep[i])]
            out.append(dict(episode=int(ep[i]), n=int(j - i), text=m["instruction"], split=m["split"],
                            first_xyz=S[i, :3].tolist(), last_xyz=S[j - 1, :3].tolist()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", required=True, help="the packed store, datasets/v2/fractal")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--files", type=int, default=FILES, help="read only the first files (a trial: it writes no list)")
    a = ap.parse_args()
    os.nice(10)
    store, t0, source = read_store(Path(a.store).expanduser()), time.time(), []
    with ProcessPoolExecutor(a.workers) as pool:
        for k, part in enumerate(pool.map(read_file, range(a.files))):
            source += part
            if (k + 1) % 64 == 0:
                print(f"{k + 1} of {a.files} files, {len(source):,} episodes, {time.time() - t0:.0f} s", flush=True)
    found, count = match(source, store)
    bad, mixed = failures(found)
    print(f"{len(source):,} source episodes, {sum(s['reward'] <= 0 for s in source):,} without a reward; store: {len(store):,} episodes, "
          f"{count}; {len(bad):,} without a reward, {len(mixed):,} with copies that disagree (kept)", flush=True)
    if a.files != FILES:
        print("a trial over part of the files: no list written")
        return
    by = {e["episode"]: e for e in store}
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        for e in bad:
            s = found[e][0]
            w.writerow(dict(source="fractal", episode=e, split=by[e]["split"], fault="no_reward", n_rows=by[e]["n"], text=by[e]["text"],
                            detail=f"source file {s['file']} record {s['record']}"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
