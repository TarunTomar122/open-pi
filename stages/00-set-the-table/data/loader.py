"""The Bridge training loader: frames from the JPEG store, actions, state and labels.

This module has no PyTorch in it. BridgeFrames has __len__ and __getitem__, so it plugs straight
into torch.utils.data.DataLoader, and it works the same way without PyTorch. It needs numpy,
pyarrow and Pillow.

What one sample is (docs/data.md, P9 and section 5): for frame j of an episode of length L,
  image        the camera frame j, uint8, 256 x 256 x 3
  state        the 7 state numbers at frame j (the padding number is dropped)
  actions      the 8-action chunk action[j : j + 8]. Past the episode's end the arm stands still (its
               movement deltas are 0), the gripper keeps its last command, and action_mask is False
  instruction  the normalised task sentence, and text_row, its row in the stage-1 text
               embedding cache (-1 if the cache is not built)
  subtask      the label of P7 at this frame ("" if none) and its source: steer, ecot or none
  future_frames  frames j + 5 and j + 10, clamped to the last frame.
  future_latents with latents=True only: the Wan 2.1 latents of future_frames from the P8 cache
               (latents.LatentCache), float16, 2 x 16 x 32 x 32. latents=True also limits the
               samples to the episodes in the cache, the stage-3 subset.
With normalise=True the first 6 numbers of the state and of each action are mapped from their
1st-99th percentile range to -1 ... 1 and clipped (docs/data.md, P6); the gripper numbers are
left as they are. state_clip widens the state's clip: run v2 clips at 5 (train.py --state-clip), so a
pose beyond the percentiles is still seen, and action_clip the actions' (2 in v2, --action-clip); v1, and every checkpoint without the setting, clips at 1.
action_scale="symmetric" (run v2, $OPI_V2_ACTION_SCALE) scales the arm's movement by +-m instead, so that no movement is 0.
"""
from __future__ import annotations

import io
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from common import CHUNK_SIZE, STATE_KEEP, Paths
from fd_lru import lru_open
from latents import LatentCache

CHUNK_LEN = 8
FUTURE = (5, 10)
SUBTASK_SOURCES = ["none", "steer", "ecot"]


class FrameStore:
    """Reads JPEG bytes out of the chunk tar files: one seek and one read per frame. File handles
    are opened lazily and per process, so the object is safe to use in DataLoader workers."""

    def __init__(self, paths: Paths):
        self.paths = paths
        self._fds, self._pid = {}, None

    def read(self, chunk: int, offset: int, size: int) -> bytes:
        if self._pid != os.getpid():          # a fresh process (a forked worker): do not share handles
            self._fds, self._pid = {}, os.getpid()
        data = os.pread(lru_open(self._fds, chunk, self.paths.chunk_tar(chunk)), size, offset)
        if len(data) != size:
            raise IOError(f"short read in chunk {chunk} at {offset}: {len(data)} of {size} bytes")
        return data

    def image(self, chunk: int, offset: int, size: int) -> np.ndarray:
        return np.array(Image.open(io.BytesIO(self.read(chunk, offset, size))).convert("RGB"))


def load_stats(paths: Paths) -> dict:
    return json.load(open(paths.store_meta / "stats.json"))


def centred(lo, hi):
    """The range -m ... m around 0 that holds both ends of lo ... hi (p01 and p99), number by number: scaled to -1 ... 1,
    a movement of 0 is 0. A number that never moves gets m = 1, so that its 0 is 0 too."""
    m = np.maximum(np.abs(lo), np.abs(hi))
    m = np.where(m > 1e-8, m, 1).astype(m.dtype)
    return -m, m


class Normaliser:
    """Maps actions and states to -1 ... 1 (first 6 numbers only), from stats.json. A class rather
    than closures so that it can be sent to DataLoader worker processes. The state is clipped at
    +-state_clip and the actions at +-action_clip after the same scaling (run v2: 5 and 2, v1: 1 and 1); a
    policy must be served with the values it was trained with. action_scale: "range", the actions' own p01 ... p99 (v1), or
    "symmetric", centred() around no movement (run v2); the state always has its p01 ... p99."""

    def __init__(self, stats: dict, state_clip: float = 1.0, action_clip: float = 1.0, action_scale: str = "range"):
        if action_scale not in ("range", "symmetric"):
            raise ValueError(f"action_scale={action_scale!r}: range or symmetric")
        self.state_clip, self.action_clip, self.action_scale = float(state_clip), float(action_clip), action_scale
        self.a_lo = np.array(stats["action"]["p01"][:6], np.float32)
        self.a_hi = np.array(stats["action"]["p99"][:6], np.float32)
        if action_scale == "symmetric":
            self.a_lo, self.a_hi = centred(self.a_lo, self.a_hi)
        self.s_lo = np.array(stats["state"]["p01"][:6], np.float32)
        self.s_hi = np.array(stats["state"]["p99"][:6], np.float32)

    def action(self, a):
        a = np.array(a, np.float32, copy=True)
        a[..., :6] = np.clip(2 * (a[..., :6] - self.a_lo) / (self.a_hi - self.a_lo) - 1,
                             -self.action_clip, self.action_clip)
        return a

    def state7(self, s7):   # s7: the 7-number state (padding already dropped)
        s7 = np.array(s7, np.float32, copy=True)
        s7[..., :6] = np.clip(2 * (s7[..., :6] - self.s_lo) / (self.s_hi - self.s_lo) - 1,
                              -self.state_clip, self.state_clip)
        return s7

    def action_inverse(self, a):
        """From the model's -1 ... 1 back to the dataset's units (metres and radians), the way a
        policy's output goes to the robot. The first 6 numbers are clipped to +-action_clip first and the
        gripper to 0 ... 1, because training never showed the model a value outside those ranges."""
        a = np.array(a, np.float32, copy=True)
        a[..., :6] = (np.clip(a[..., :6], -self.action_clip, self.action_clip) + 1) / 2 * (self.a_hi - self.a_lo) + self.a_lo
        a[..., 6] = np.clip(a[..., 6], 0, 1)
        return a


def fixed_list_to_numpy(col: pa.ChunkedArray, width: int) -> np.ndarray:
    arr = col.combine_chunks()
    return arr.values.to_numpy(zero_copy_only=False).reshape(-1, width)


def delta_chunk(action, start: int, length: int, j: int, steps: int) -> np.ndarray:
    """Rows j ... j + steps - 1 of an episode (`length` rows from `start`) whose first 6 action numbers are
    movement deltas, in the dataset's units. Past the end the arm deltas are 0 (no motion) and the gripper
    keeps its last command. Repeating the last delta would go on moving the arm, and the FAST codes, which
    have no step mask, would teach that motion."""
    idx = np.arange(j, j + steps)
    a = action[start + np.minimum(idx, length - 1)]          # a copy (fancy indexing)
    a[idx >= length, :6] = 0
    return a


class BridgeFrames:
    """Every frame of the chosen episodes, as one flat list of samples.

    split:    "train", "val" or "test_env" (from meta/episode_table.parquet, built by P5)
    episodes: "instruction" (the stage 1-4 set: teleoperated, with an instruction), or "all"
    latents:  True for stage 3: only the episodes of the P8 latent cache, and each sample carries
              future_latents
    without:  episodes to leave out; left_out has how many of the split they were, and their frames
    wrap_turns: rotation deltas beyond +-pi are brought back by 2 pi (103 rows whose yaw passed +-pi). Off for v1, whose runs
              trained on the rows as they are; the v2 mix sets it
    texts:    {instruction in the table: the one to show}; empty for v1
    """

    def __init__(self, split: str = "train", episodes: str = "instruction", root=None,
                 normalise: bool = True, chunk_len: int = CHUNK_LEN, future=FUTURE, latents: bool = False,
                 state_clip: float = 1.0, action_clip: float = 1.0, without=(), wrap_turns: bool = False,
                 texts: dict[str, str] | None = None, action_scale: str = "range"):
        self.paths = paths = Paths(root)
        self.chunk_len, self.future, self.normalise = chunk_len, tuple(future), normalise
        et = pq.read_table(paths.store_meta / "episode_table.parquet")
        mask = pc.equal(et["split"], split)
        if episodes == "instruction":
            mask = pc.and_(mask, pc.and_(pc.equal(et["src"], "bridge_teleop"), et["has_instruction"]))
        self.latents = LatentCache(paths=paths) if latents else None
        if self.latents is not None:
            mask = pc.and_(mask, pc.is_in(et["episode_index"], pa.array(self.latents.episodes(split))))
        self.left_out = (0, 0)
        if without:
            gone = pc.is_in(et["episode_index"], pa.array(sorted(without), et.schema.field("episode_index").type))
            cut = et.filter(pc.and_(mask, gone))
            self.left_out = (len(cut), sum(cut["length"].to_pylist()))
            mask = pc.and_(mask, pc.invert(gone))
        et = et.filter(mask).sort_by("episode_index")
        eps = et["episode_index"].to_numpy()
        self.episode_instruction = dict(zip(eps.tolist(), et["instruction"].to_pylist()))
        if texts:
            self.episode_instruction = {e: texts.get(t, t) for e, t in self.episode_instruction.items()}

        # The frame table rows of these episodes, chunk by chunk.
        parts, label_parts = [], []
        cols = ["episode_index", "frame_index", "observation.state", "action", "jpeg_offset", "jpeg_size"]
        wanted = pa.array(eps)
        for c in sorted(set((eps // CHUNK_SIZE).tolist())):
            t = pq.read_table(paths.chunk_table(c), columns=cols)
            t = t.filter(pc.is_in(t["episode_index"], wanted))
            parts.append(t.append_column("chunk", pa.array(np.full(len(t), c, np.int16))))
            lp = paths.chunk_labels(c)
            if lp.exists():
                lt = pq.read_table(lp, columns=["episode_index", "frame_index", "subtask", "subtask_src"])
                label_parts.append(lt.filter(pc.is_in(lt["episode_index"], wanted)))
        t = pa.concat_tables(parts).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
        self.ep = t["episode_index"].to_numpy().astype(np.int32)
        self.frame = t["frame_index"].to_numpy().astype(np.int32)
        self.state = fixed_list_to_numpy(t["observation.state"], 8).astype(np.float32)
        self.action = fixed_list_to_numpy(t["action"], 7).astype(np.float32)
        self.turns_wrapped = 0
        if wrap_turns:
            over = np.abs(self.action[:, 3:6]) > np.pi
            self.turns_wrapped = int(over.any(1).sum())
            if self.turns_wrapped:
                self.action = self.action.copy()
                turn = self.action[:, 3:6].astype(np.float64)
                self.action[:, 3:6] = np.where(over, (turn + np.pi) % (2 * np.pi) - np.pi, turn)
        self.chunk = t["chunk"].to_numpy()
        self.offset = t["jpeg_offset"].to_numpy()
        self.size = t["jpeg_size"].to_numpy()
        missing = set(eps.tolist()) - set(np.unique(self.ep).tolist())
        if missing:
            raise ValueError(f"{len(missing)} episodes of the split have no frames in the store, e.g. {sorted(missing)[:5]}")

        # Where each row's episode starts and how long it is, so a chunk of actions is one slice.
        starts = np.flatnonzero(np.r_[True, self.ep[1:] != self.ep[:-1]])
        lengths = np.diff(np.r_[starts, len(self.ep)])
        self.row_start = np.repeat(starts, lengths).astype(np.int64)
        self.row_len = np.repeat(lengths, lengths).astype(np.int32)
        assert (self.frame == np.arange(len(self.ep)) - self.row_start).all(), "frames are not 0..L-1 in order"

        # Subtask labels, stored as codes into a list of distinct strings to keep memory small.
        self.subtask_text, self.subtask_code = [""], np.zeros(len(self.ep), np.int32)
        self.subtask_src = np.zeros(len(self.ep), np.int8)
        if label_parts:
            lt = pa.concat_tables(label_parts).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
            assert (lt["episode_index"].to_numpy() == self.ep).all() and (lt["frame_index"].to_numpy() == self.frame).all(), \
                "label rows do not line up with frame rows"
            enc = pc.dictionary_encode(lt["subtask"].combine_chunks())
            self.subtask_text = enc.dictionary.to_pylist()
            self.subtask_code = enc.indices.to_numpy().astype(np.int32)
            src = lt["subtask_src"].to_pylist()
            self.subtask_src = np.array([SUBTASK_SOURCES.index(s) for s in src], np.int8)

        # The stage-1 text embedding cache (P7), if it is built.
        self.text_row = {}
        tp = paths.store_meta / "text_siglip2_base.parquet"
        if tp.exists():
            tt = pq.read_table(tp)
            self.text_row = dict(zip(tt["instruction"].to_pylist(), tt["row"].to_pylist()))

        self.store = FrameStore(paths)
        self.norm = Normaliser(load_stats(paths), state_clip, action_clip, action_scale) if normalise else None

    def __len__(self):
        return len(self.ep)

    def __getitem__(self, i: int) -> dict:
        s, L, j = int(self.row_start[i]), int(self.row_len[i]), int(self.frame[i])
        idx = np.arange(j, j + self.chunk_len)
        mask = idx < L
        actions = delta_chunk(self.action, s, L, j, self.chunk_len)
        state7 = self.state[i, STATE_KEEP]
        if self.normalise:
            actions, state7 = self.norm.action(actions), self.norm.state7(state7)
        ep = int(self.ep[i])
        instruction = self.episode_instruction[ep]
        future = np.minimum(np.array([j + k for k in self.future]), L - 1)
        extra = {} if self.latents is None else dict(future_latents=self.latents.frames(ep, future))
        return dict(
            image=self.store.image(int(self.chunk[i]), int(self.offset[i]), int(self.size[i])),
            state=state7.astype(np.float32),
            actions=actions.astype(np.float32),
            action_mask=mask,
            instruction=instruction,
            text_row=self.text_row.get(instruction, -1),
            subtask=self.subtask_text[self.subtask_code[i]],
            subtask_src=SUBTASK_SOURCES[self.subtask_src[i]],
            future_frames=future,
            episode=ep,
            frame=j,
            **extra,
        )
