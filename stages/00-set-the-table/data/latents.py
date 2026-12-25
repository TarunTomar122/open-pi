"""Reads the Wan 2.1 latent cache that P8 writes (docs/data.md, step P8; docs/architecture.md, 7.2).

No PyTorch in here, like loader.py: it needs only numpy and pyarrow. The cache lives in
datasets/bridge_latents/:
  shards/shard-XXX.npy    [rows, 16, 32, 32] float16, the normalised latent of one frame per row
  index.parquet           one row per cached frame: episode_index, frame_index, split, shard, row
Every cached episode is complete: its frames 0 ... L-1 sit in one shard, in order, on consecutive
rows. So one episode is one (shard, first row, length) triple, and a frame is one array lookup.

Stage 3 predicts the latents of frames j + 5 and j + 10 for the sample at frame j, clamped to the
episode's last frame (architecture.md 7.3). future() returns exactly those, as [2, 16, 32, 32].
"""
from __future__ import annotations

import os

import numpy as np
import pyarrow.parquet as pq

from common import Paths
from fd_lru import MAX_FDS

FUTURE = (5, 10)
LATENT_SHAPE = (16, 32, 32)


def latents_dir(paths: Paths):
    return paths.root / "datasets" / "bridge_latents"


def shard_npy(paths: Paths, k: int):
    return latents_dir(paths) / "shards" / f"shard-{k:03d}.npy"


def future_indices(j: int, length: int, offsets=FUTURE) -> np.ndarray:
    """Frames j + 5 and j + 10, clamped to the last frame of an episode of this length."""
    return np.minimum(np.asarray([j + k for k in offsets], np.int64), length - 1)


class LatentCache:
    """The cached latents, looked up by (episode, frame). Shard files are opened as read-only
    memory maps, lazily and per process, so the object is safe in DataLoader workers."""

    def __init__(self, root=None, paths: Paths | None = None):
        self.paths = paths or Paths(root)
        t = pq.read_table(latents_dir(self.paths) / "index.parquet",
                          columns=["episode_index", "frame_index", "split", "shard", "row"])
        t = t.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
        ep = t["episode_index"].to_numpy()
        frame = t["frame_index"].to_numpy()
        shard = t["shard"].to_numpy()
        row = t["row"].to_numpy()
        starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        lengths = np.diff(np.r_[starts, len(ep)])
        # Each episode must be frames 0 ... L-1 on consecutive rows of one shard.
        first = np.repeat(starts, lengths)
        if not (frame == np.arange(len(ep)) - first).all():
            raise ValueError("latent index: an episode's frames are not 0 ... L-1")
        if not ((shard == np.repeat(shard[starts], lengths)).all()
                and (row == np.repeat(row[starts], lengths) + frame).all()):
            raise ValueError("latent index: an episode's frames are not consecutive rows of one shard")
        self.episode = ep[starts].astype(np.int64)
        self.ep_shard = shard[starts].astype(np.int32)
        self.ep_row = row[starts].astype(np.int64)
        self.ep_len = lengths.astype(np.int32)
        self.ep_split = np.asarray(t["split"].to_pylist(), dtype=object)[starts]
        self._pos = {int(e): i for i, e in enumerate(self.episode)}
        self._maps, self._pid = {}, None

    def __contains__(self, ep) -> bool:
        return int(ep) in self._pos

    def episodes(self, split: str | None = None) -> np.ndarray:
        return self.episode if split is None else self.episode[self.ep_split == split]

    def length(self, ep: int) -> int:
        return int(self.ep_len[self._pos[int(ep)]])

    def _shard(self, k: int) -> np.ndarray:
        if self._pid != os.getpid():          # a fresh process (a forked worker): do not share maps
            self._maps, self._pid = {}, os.getpid()
        m = self._maps.pop(k, None)           # the least recently used first: a memory map keeps its file open
        if m is None:
            while len(self._maps) >= MAX_FDS:
                del self._maps[next(iter(self._maps))]          # frames() copies, so nothing else holds it
            m = np.load(shard_npy(self.paths, k), mmap_mode="r")
        self._maps[k] = m
        return m

    def frames(self, ep: int, frames) -> np.ndarray:
        """Latents of these frames of one episode: [n, 16, 32, 32] float16 (a copy, not a view)."""
        i = self._pos[int(ep)]
        f = np.asarray(frames, np.int64)
        if f.size and (f.min() < 0 or f.max() >= self.ep_len[i]):
            raise IndexError(f"episode {ep} has {self.ep_len[i]} frames, asked for {f.tolist()}")
        return np.array(self._shard(int(self.ep_shard[i]))[self.ep_row[i] + f])

    def future(self, ep: int, j: int, offsets=FUTURE) -> np.ndarray:
        """The stage-3 targets of the sample at frame j: [len(offsets), 16, 32, 32] float16."""
        return self.frames(ep, future_indices(j, self.length(ep), offsets))
