"""Shared reading code for the P13 reasoning pipeline: the folders, frames from the frame store, and the
labels (ECoT features and reasoning, steering subtasks) for a set of episodes.

Needs numpy, pyarrow, orjson and Pillow; each P13 script lists them in its own header.
"""
from __future__ import annotations

import collections
import io
import time
from pathlib import Path

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import CHUNK_SIZE, ECOT_FILE, Paths, ecot_key, ecot_rel_path


def reason_dir(paths: Paths) -> Path:
    return paths.root / "derived" / "reason"


def episode_table(paths: Paths) -> list[dict]:
    return pq.read_table(paths.store_meta / "episode_table.parquet").to_pylist()


class FrameStore:
    """Frame rows and JPEG bytes of the frame store (D1), one chunk table read at a time."""

    COLS = ["episode_index", "frame_index", "jpeg_offset", "jpeg_size", "observation.state", "action"]

    def __init__(self, paths: Paths):
        self.paths, self._chunks = paths, {}

    def _chunk(self, c: int):
        if c not in self._chunks:
            t = pq.read_table(self.paths.chunk_table(c), columns=self.COLS)
            by = collections.defaultdict(dict)
            eps = t["episode_index"].to_numpy()
            fr = t["frame_index"].to_numpy()
            off = t["jpeg_offset"].to_numpy()
            size = t["jpeg_size"].to_numpy()
            st = t["observation.state"].combine_chunks()
            st = st.values.to_numpy(zero_copy_only=False).reshape(len(t), -1)
            ac = t["action"].combine_chunks()
            ac = ac.values.to_numpy(zero_copy_only=False).reshape(len(t), -1)
            for i in range(len(t)):
                by[int(eps[i])][int(fr[i])] = (int(off[i]), int(size[i]), st[i], ac[i])
            self._chunks = {c: by}           # keep one chunk: the scripts walk episodes in chunk order
        return self._chunks[c]

    def rows(self, ep: int) -> dict:
        return self._chunk(ep // CHUNK_SIZE)[ep]

    def tar(self, ep: int) -> str:
        return f"datasets/bridge_jpeg/frames/chunk-{ep // CHUNK_SIZE:03d}.tar"

    def jpeg(self, ep: int, frame: int) -> bytes:
        off, size, _, _ = self.rows(ep)[frame]
        with open(self.paths.chunk_tar(ep // CHUNK_SIZE), "rb") as f:
            f.seek(off)
            return f.read(size)

    def image(self, ep: int, frame: int) -> np.ndarray:
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(self.jpeg(ep, frame))).convert("RGB"))


def load_labels(paths: Paths, keys: set, traj: dict):
    """ECoT features and reasoning for the given ECoT keys, the word counts that the P12 name rule
    needs (over every label in the file), and the steering subtasks by traj_idx.
    Returns ({key: dict(bboxes, gripper, prims, reasoning, n_steps)}, word counts, {traj_idx: {step: text}})."""
    import p12_bridge as base
    t0 = time.time()
    raw = orjson.loads((paths.raw_ecot / ECOT_FILE).read_bytes())
    out, counts, cache = {}, collections.Counter(), {}
    for abs_path, eps in raw.items():
        rel = ecot_rel_path(abs_path)
        for ep_id, e in eps.items():
            f = e["features"]
            for step in f.get("bboxes") or []:
                for _, label, _ in step:
                    if label not in cache:
                        cache[label] = base.clean_label(label)
                    if cache[label]:
                        counts.update(cache[label].split())
            k = ecot_key(rel, int(ep_id))
            if k in keys:
                out[k] = dict(bboxes=f.get("bboxes"), gripper=f.get("gripper_position"), prims=f.get("move_primitive"),
                              reasoning=e.get("reasoning") or {}, n_steps=e["metadata"]["n_steps"])
    del raw
    base.WORD_COUNTS.clear()
    base.WORD_COUNTS.update(counts)
    steer = {}
    sfile = paths.raw_steering / "step_to_subtask_dict.json"
    if sfile.exists():
        want = {int(t) for t in traj.values() if t is not None and t >= 0}
        steer = {int(t): v for t, v in orjson.loads(sfile.read_bytes()).items() if int(t) in want}
    print(f"   labels: {len(out)} of {len(keys)} episodes, {len(steer)} with steering subtasks, "
          f"{time.time() - t0:.0f} s", flush=True)
    return out, counts, steer


def write_table(rows: list[dict], path: Path, schema: pa.Schema | None = None):
    from common import write_parquet
    write_parquet(pa.Table.from_pylist(rows, schema=schema), path)


def read_rows(path: Path, filt: dict | None = None) -> list[dict]:
    t = pq.read_table(path)
    for k, v in (filt or {}).items():
        t = t.filter(pc.equal(t[k], v))
    return t.to_pylist()
