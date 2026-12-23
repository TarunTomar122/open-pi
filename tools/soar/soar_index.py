# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Index SOAR's NumPy release: one row per episode, plus its poses and actions.

The release is one zip (27,181,294,108 bytes, successes and failures together). Every episode is a folder

  soar-dataset-local/<robot>/<scene>/<policy>/<date>/<success|failure>/traj<N>/
      trajectory.mp4  the 256 x 256 camera, one frame per step   eef_poses.npy  [T, 7] state
      language_task.txt  the instruction                         actions.npy    [T, 7] commanded action
      success.txt  the VLM judge's answer                        goals.mp4, combined.mp4  (never read)

so the path alone gives the robot, the scene, the policy and the outcome. The zip stays whole on disk and is
read in place.

  soar_index.py --zip <raw>/soar/soar.zip --out <raw>/soar
writes index.parquet (one row per episode, sorted by path) and motion.npz (state, action: float32 [rows, 7],
start: the first row of each episode).
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = "soar-dataset-local/"


def parse_path(folder: str) -> dict | None:
    """The fields in an episode folder's path, or None if it is not one."""
    p = folder[len(ROOT):].strip("/").split("/")
    out = [i for i, x in enumerate(p) if x in ("success", "failure")]
    if len(p) < 5 or len(out) != 1 or not p[-1].startswith("traj"):
        return None
    k = out[0]
    return dict(robot_dir=p[0], scene=p[1], policy=p[2], date="/".join(p[3:k]), folder_success=p[k] == "success", traj=p[-1])


def build(zip_path: Path):
    z = zipfile.ZipFile(zip_path)
    eps: dict[str, dict] = {}
    for i in z.infolist():
        d, _, f = i.filename.rpartition("/")
        if f:
            eps.setdefault(d, {})[f] = i
    rows, S, A, bad = [], [], [], {}
    # The release holds some episodes twice (a folder nested in another). Keep one copy; if the copies carry
    # different outcomes, keep none.
    key_of = lambda fs: (fs["trajectory.mp4"].CRC, fs["trajectory.mp4"].file_size, fs["actions.npy"].CRC)
    whole = lambda fs: {"trajectory.mp4", "actions.npy", "eef_poses.npy", "language_task.txt", "success.txt"} <= set(fs)
    outcomes: dict[tuple, set] = {}
    for d, fs in eps.items():
        if whole(fs) and parse_path(d):
            outcomes.setdefault(key_of(fs), set()).add(parse_path(d)["folder_success"])
    seen: set[tuple] = set()
    for d in sorted(eps):
        fs = eps[d]
        meta = parse_path(d)
        text = lambda n: z.read(fs[n]).decode("utf-8", "replace").strip() if n in fs else ""
        why = None
        if meta is None:
            why = "not an episode folder"
        elif not whole(fs):
            why = "a file is missing"
        elif len(outcomes[key := key_of(fs)]) > 1:
            why = "copies with different outcomes"
        elif key in seen:
            why = "a copy of another episode"
        if why is None:
            s = np.load(io.BytesIO(z.read(fs["eef_poses.npy"])), allow_pickle=False)
            a = np.load(io.BytesIO(z.read(fs["actions.npy"])), allow_pickle=False)
            if s.ndim != 2 or s.shape != a.shape or s.shape[1] != 7 or len(s) < 2:
                why = "poses and actions do not line up"
            elif not (np.isfinite(s).all() and np.isfinite(a).all()):
                why = "a number is not finite"
        if why:
            bad[why] = bad.get(why, 0) + 1
            continue
        seen.add(key)
        v = fs["trajectory.mp4"]
        said = text("language_task.txt")
        said = "" if "@" in said else said            # one holds a typed e-mail address: never written to disk
        rows.append(dict(folder=d, **meta, success_txt=text("success.txt"), instruction=said,
                         objects=text("object_list.txt"), time=text("time.txt"), steps=len(s),
                         video=v.filename, video_bytes=v.file_size, header_offset=v.header_offset,
                         compress_size=v.compress_size, compress_type=v.compress_type))
        S.append(s.astype(np.float32))
        A.append(a.astype(np.float32))
        if len(rows) % 5000 == 0:
            print(f"{len(rows)} episodes", flush=True)
    return rows, S, A, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    rows, S, A, bad = build(Path(a.zip).expanduser())
    start = np.r_[0, np.cumsum([len(s) for s in S])].astype(np.int64)
    pq.write_table(pa.Table.from_pylist(rows), out / "index.parquet", compression="zstd")
    np.savez_compressed(out / "motion.npz", state=np.concatenate(S), action=np.concatenate(A), start=start)
    n = sum(r["folder_success"] for r in rows)
    print(f"{len(rows)} episodes ({n} success, {len(rows) - n} failure), {start[-1]} steps; left out: {bad}", flush=True)


if __name__ == "__main__":
    main()
