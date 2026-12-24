"""Reading LeRobot datasets, format v2.0, v2.1 and v3.0, without the lerobot package.

What differs between the versions (meta/info.json, "codebase_version"):
  v2.0, v2.1  one Parquet file and one MP4 per camera for every episode:
                data/chunk-XXX/episode_XXXXXX.parquet
                videos/chunk-XXX/<camera>/episode_XXXXXX.mp4
              meta/episodes.jsonl gives each episode's tasks and length; meta/tasks.jsonl the task
              strings. (v2.1 adds meta/episodes_stats.jsonl, which we do not need.)
  v3.0        many episodes per file:
                data/chunk-XXX/file-XXX.parquet
                videos/<camera>/chunk-XXX/file-XXX.mp4
              meta/episodes/chunk-XXX/file-XXX.parquet gives, per episode, its tasks and length, the
              data file and its rows (dataset_from_index ... dataset_to_index), and for each camera
              the video file and the episode's span inside it (from_timestamp ... to_timestamp).
              meta/tasks.parquet holds the task strings.
So one episode's frame i is at time from_timestamp + i / fps in its video file (0 + i / fps in v2).

Every LeRobot video we read is AV1 with a keyframe every 2 frames (LeRobot's default), so a seek
costs at most one extra frame. Needs numpy, pyarrow, Pillow and PyAV.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

V3_EPISODE_COLS = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
                   "dataset_from_index", "dataset_to_index"]


class LeRobotSet:
    """One LeRobot dataset folder (the folder holding meta/, data/ and videos/)."""

    def __init__(self, root, cameras: tuple[str, ...] = ()):
        self.root = Path(root)
        self.info = json.load(open(self.root / "meta" / "info.json"))
        self.version = self.info["codebase_version"]
        if self.version not in ("v2.0", "v2.1", "v3.0"):
            raise ValueError(f"{self.root}: LeRobot format {self.version} is not supported")
        self.fps = float(self.info["fps"])
        self.features = self.info["features"]
        self.chunks_size = int(self.info.get("chunks_size") or 1000)
        self.cameras = tuple(cameras)
        self.episodes = self._read_episodes()          # list of dicts, sorted by episode_index

    @property
    def v3(self) -> bool:
        return self.version == "v3.0"

    # ---------- metadata ----------
    def _read_episodes(self) -> list[dict]:
        if not self.v3:
            rows = [json.loads(line) for line in open(self.root / "meta" / "episodes.jsonl") if line.strip()]
            out = [dict(episode_index=int(r["episode_index"]), tasks=list(r.get("tasks") or []), length=int(r["length"]))
                   for r in rows]
            return sorted(out, key=lambda r: r["episode_index"])
        files = sorted((self.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        if not files:
            raise FileNotFoundError(f"{self.root}/meta/episodes has no Parquet files")
        cols = list(V3_EPISODE_COLS)
        for cam in self.cameras:
            cols += [f"videos/{cam}/chunk_index", f"videos/{cam}/file_index",
                     f"videos/{cam}/from_timestamp", f"videos/{cam}/to_timestamp"]
        t = pa.concat_tables([pq.read_table(f, columns=cols) for f in files]).sort_by("episode_index")
        out = []
        for r in t.to_pylist():
            e = dict(episode_index=int(r["episode_index"]), tasks=list(r["tasks"] or []), length=int(r["length"]),
                     data_file=(int(r["data/chunk_index"]), int(r["data/file_index"])),
                     rows=(int(r["dataset_from_index"]), int(r["dataset_to_index"])), video={})
            for cam in self.cameras:
                e["video"][cam] = dict(file=(int(r[f"videos/{cam}/chunk_index"]), int(r[f"videos/{cam}/file_index"])),
                                       t0=float(r[f"videos/{cam}/from_timestamp"]), t1=float(r[f"videos/{cam}/to_timestamp"]))
            out.append(e)
        return out

    def episode(self, ep: int) -> dict:
        lo, hi = 0, len(self.episodes)
        while lo < hi:                                # episodes are sorted by index; most sets are 0..N-1
            mid = (lo + hi) // 2
            if self.episodes[mid]["episode_index"] < ep:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(self.episodes) or self.episodes[lo]["episode_index"] != ep:
            raise KeyError(f"{self.root}: no episode {ep}")
        return self.episodes[lo]

    # ---------- files ----------
    def data_path(self, ep: int) -> Path:
        if self.v3:
            c, f = self.episode(ep)["data_file"]
            return self.root / self.info["data_path"].format(chunk_index=c, file_index=f)
        return self.root / self.info["data_path"].format(episode_chunk=ep // self.chunks_size, episode_index=ep)

    def video(self, ep: int, camera: str) -> tuple[Path, float]:
        """The MP4 that holds this episode's camera stream, and the time of its first frame in it."""
        if self.v3:
            v = self.episode(ep)["video"][camera]
            c, f = v["file"]
            return self.root / self.info["video_path"].format(video_key=camera, chunk_index=c, file_index=f), v["t0"]
        return self.root / self.info["video_path"].format(episode_chunk=ep // self.chunks_size, video_key=camera,
                                                          episode_index=ep), 0.0

    def table(self, ep: int, columns: list[str]) -> pa.Table:
        """The episode's rows, in frame order. For v3 the shared file is read once and cached."""
        path = self.data_path(ep)
        if not self.v3:
            t = pq.read_table(path, columns=columns + ["frame_index"])
        else:
            t = _read_cached(str(path), tuple(sorted(set(columns) | {"episode_index", "frame_index"})))
            t = t.filter(pc.equal(t["episode_index"], ep))
        t = t.sort_by("frame_index")
        n = self.episode(ep)["length"]
        if len(t) != n:
            raise ValueError(f"{self.root} episode {ep}: {len(t)} rows, meta says {n}")
        return t

    def available(self, ep: int, camera: str) -> bool:
        try:
            return self.data_path(ep).exists() and self.video(ep, camera)[0].exists()
        except KeyError:
            return False


@lru_cache(maxsize=2)
def _read_cached(path: str, columns: tuple[str, ...]) -> pa.Table:
    return pq.read_table(path, columns=list(columns))


def column(t: pa.Table, name: str) -> np.ndarray:
    """A fixed-size list column as a 2-D array, a scalar column as 1-D."""
    col = t[name].combine_chunks()
    if pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type) or pa.types.is_large_list(col.type):
        return np.asarray(col.flatten().to_numpy(zero_copy_only=False)).reshape(len(col), -1)
    return col.to_numpy(zero_copy_only=False)


# ---------- video ----------
def _resize(frame: np.ndarray, size) -> np.ndarray:
    """size: None, the side of a square, or (width, height)."""
    if isinstance(size, tuple):
        from PIL import Image
        return np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.BICUBIC))
    if size is None or frame.shape[:2] == (size, size):
        return frame
    from PIL import Image
    return np.asarray(Image.fromarray(frame).resize((size, size), Image.Resampling.BICUBIC))


def decode_range(path, t0: float, n: int, fps: float, size: int | None = None, keep=None) -> list[np.ndarray]:
    """Decode n frames in order starting at time t0 (one seek, then forward). keep: the frame numbers
    (0 ... n-1) to return, all if None; the others are decoded but not converted or resized."""
    import av
    want = set(range(n)) if keep is None else set(int(k) for k in keep)
    out: dict[int, np.ndarray] = {}
    half = 0.5 / fps
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        if t0 > half:
            c.seek(int(max(0.0, t0 - half) / s.time_base), stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            k = int(round((fr.time - t0) * fps))
            if k < 0:
                continue
            if k >= n:
                break
            if k in want:
                out[k] = _resize(fr.to_ndarray(format="rgb24"), size)
    missing = want - set(out)
    if missing:
        raise ValueError(f"{path}: {len(missing)} of {len(want)} frames not decoded from t={t0:.3f}, e.g. {sorted(missing)[:5]}")
    return [out[k] for k in sorted(want)]


def decode_at(path, t0: float, frames, fps: float, size: int | None = None, container=None) -> list[np.ndarray]:
    """Random access: one seek per requested frame (frame numbers relative to t0). This is what an
    on-the-fly loader does for the current frame and the past frames of one sample."""
    import av
    own = container is None
    c = av.open(str(path)) if own else container
    try:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        half = 0.5 / fps
        out = []
        for k in frames:
            t = t0 + k / fps
            c.seek(int(max(0.0, t - half) / s.time_base), stream=s, backward=True, any_frame=False)
            got = None
            for fr in c.decode(s):
                if fr.time >= t - half:
                    got = fr
                    break
            if got is None:
                raise ValueError(f"{path}: no frame at t={t:.3f}")
            out.append(_resize(got.to_ndarray(format="rgb24"), size))
        return out
    finally:
        if own:
            c.close()
