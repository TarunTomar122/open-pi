"""The v2 robot loader: packed sources (pack_v2.py), the v2 sample format, and the robot mix.

Three layers, no PyTorch needed here:
  V2Frames   one packed source as a flat list of grid rows, like v1's BridgeFrames (__len__ and
             __getitem__; RobotSamples in stages/02-base-vla/batches.py can read it, since every
             sample also has image, state, actions, action_mask and instruction)
  V2Source   the same rows in the sample format of stages/02-base-vla/V2.md, section 2: __len__,
             get(i, draw) and partner(i)
  V2Mix      several sources, Bridge included (through the model side's BridgeV2Source), as one
             weighted pool for v2.PairedNumbered
and source() / source_finish(), the functions train.py calls with --v2-data v2_frames:source.

One V2Source sample, for grid row r of an episode with n rows (a grid row is one model step:
0.2 s, or 0.333 s for Fractal; convert.py):
  image             uint8 [256, 256, 3]     main camera at row r
  past_images       uint8 [5, 256, 256, 3]  the same camera 5, 4, 3, 2, 1 s earlier in real time,
                                            oldest first; a copy of the first frame where invalid
  past_valid        bool [5]                False before the episode start (or before the start of a
                                            chained predecessor, if `prev` links one)
  past_seconds      float32 [5]             5, 4, 3, 2, 1
  instruction       str                     DROID has up to 3 phrasings; the draw number picks one
  embodiment        str                     widowx, google_robot, franka, so100, so101
  state             float32 [7]             normalised with this source's own statistics (per set
                                            for the community data)
  state_dim_mask    bool [7]                which slots the robot uses (SO-100: not slot 5)
  actions           float32 [8, 7]          rows r ... r + 7, normalised; past the episode's end or
                                            the source's horizon (Fractal: 5) the last valid action
  action_mask       bool [8]
  action_dim_mask   bool [7]
  codes             None                    FAST codes come later from a tokenizer refit on the mix
  prev_action       float32 [7]             row r - 1's action, normalised (row 0: its own)
  reason            None                    on a plain source; set only by a ReasonView of the source's
                                            labelled rows (reason_v2.py), drawn by REASON_MIX
  value             dict                    episode, frame (= r), ep_len (= n), success (True for
                                            demonstrations, False for droid_fail and soar_fail), bc
                                            (False for value-only sources), key ("<tag>/<family>":
                                            droid_fail ranks with droid), domain ("real"), task (the
                                            instruction), t_ref (typical successful length in seconds
                                            of the same source and task), fps, time
  fps               float                   the grid rate the rows and actions are spaced at: 5.0, or
                                            3.0 for Fractal (V2.md's value expert works in seconds)
  time              float                   r / fps, seconds since the episode start
  latents, has_video                        only when a latent cache is passed: zeros and False here
                                            (latents exist for Bridge only)
  source, episode, frame, index             bookkeeping
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from convert import GRIPPER_ACTION, GRIPPER_STATE, wrap  # noqa: E402
from sources import (CHUNK, EMBODIMENTS, PAST_SECONDS, SOURCES, gripper_low_open, label_dropped,  # noqa: E402
                     label_mode, manifest_rows, set_camera)

VALUE_N = 4                      # the TD partner: 4 model steps later (stages/02-base-vla/v2.py)
FUTURE_SECONDS = (1, 2)
LATENT_SHAPE = (3, 16, 32, 32)
# The recommended robot mix (shares of robot samples; docs/pilots/2026-12-21-v2-data.md, section 5),
# and the Bridge-heavy finish (decisions.md, section 14). A missing source's share is spread over the rest.
DEFAULT_MIX = {"bridge": 0.30, "droid": 0.22, "fractal": 0.16, "bc_z": 0.08, "taco_play": 0.04,
               "so100_v1": 0.06, "so100_v2": 0.06, "so100_v3": 0.08}
FINISH_MIX = {"bridge": 0.80, "droid": 0.06, "fractal": 0.05, "bc_z": 0.02, "taco_play": 0.01,
              "so100_v1": 0.02, "so100_v2": 0.02, "so100_v3": 0.02}
# Real failures for stage 5 (docs/pilots/2026-12-21-real-failures.md): their share of all robot draws,
# taken from the other sources in proportion. They train V, Q and the low-q policy only; the value
# loss weights them up to about 40% of the real value weight (v2.OutcomeBalance). Off with
# $OPI_V2_FAILURES=off, or a share of 0 in $OPI_V2_MIX.
FAILURE_MIX = {"droid_fail": 0.06, "soar_fail": 0.06}
FAILURE_MIX_FINISH = {"droid_fail": 0.02, "soar_fail": 0.02}
# Reasoning draws by robot (the user's decision, 23 December 2026): of the robot samples that carry
# reasoning text, 35% WidowX (Bridge), 35% Franka (25% DROID; 10% for the long-horizon slice of
# Stanford Hydra, FMB and MolmoAct Household and Tabletop, split by their chain counts, 570, 1,000, 310
# and 120; the keys are the store's source names), 20% Google robot
# (Fractal) and 10% SO-100/101 (ArmnetBench). These draws come from views of each
# source's labelled rows ("<source>+reason" in V2Mix); every other draw carries no reasoning, so the
# robot shares hold however many episodes each source has labelled. A source without labels gives
# its share to the other sources of its robot, and a robot with none to the other robots in
# proportion (reason_weights). REASON_SHARE is the share of all robot draws that carry reasoning
# ($OPI_V2_REASON_SHARE overrides it); it is taken from the demonstration sources only, so the
# failure sources keep their shares.
REASON_MIX = {"bridge": 0.35, "droid": 0.25, "hydra": 0.0285, "fmb": 0.05, "molmoact_household": 0.0155,
              "molmoact_tabletop": 0.006, "fractal": 0.20, "armnetbench": 0.10}
REASON_ROBOT = {"bridge": "widowx", "droid": "franka", "hydra": "franka", "fmb": "franka", "molmoact_household": "franka",
                "molmoact_tabletop": "franka", "fractal": "google_robot", "armnetbench": "so100/so101"}
REASON_SHARE = 0.25
REASON_SUFFIX = "+reason"
T_REF_MIN_EPISODES = 5
MAX_POOL = 64_000_000


def _task(text) -> str:
    return " ".join(str(text or "").split()).lower().rstrip(".").strip()


def reference_times(seconds: dict, task: dict, success: dict, min_eps: int = T_REF_MIN_EPISODES) -> dict:
    """{episode: t_ref}: the median length (seconds) of the successful episodes of the same task when
    there are at least min_eps of them, else of every successful episode, else of every episode
    (the same rule as stages/02-base-vla/v2.reference_times, kept here so this file needs no torch)."""
    ok = [e for e in seconds if success.get(e, True)]
    base = float(np.median([seconds[e] for e in (ok or list(seconds))])) if seconds else 1.0
    by: dict = {}
    for e in ok:
        by.setdefault(task.get(e, ""), []).append(seconds[e])
    med = {t: float(np.median(v)) for t, v in by.items() if len(v) >= min_eps}
    return {e: max(med.get(task.get(e, ""), base), 0.2) for e in seconds}


def _decode_jpeg(data: bytes) -> np.ndarray:
    import io
    from PIL import Image
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


class ShardStore:
    """Reads JPEG bytes out of the shard tar files with one pread each; handles are opened lazily
    and per process, so the object is safe in DataLoader workers."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._fds, self._pid = {}, None

    def read(self, shard: int, offset: int, size: int) -> bytes:
        if self._pid != os.getpid():
            self._fds, self._pid = {}, os.getpid()
        fd = self._fds.get(shard)
        if fd is None:
            fd = self._fds[shard] = os.open(self.folder / f"shard-{shard:04d}.tar", os.O_RDONLY)
        data = os.pread(fd, size, offset)
        if len(data) != size:
            raise IOError(f"short read in shard {shard} at {offset}: {len(data)} of {size} bytes")
        return data

    def image(self, shard: int, offset: int, size: int) -> np.ndarray:
        return _decode_jpeg(self.read(shard, offset, size))


class Normaliser:
    """One statistics entry of stats.json (stats_v2.py). A class, not closures, so it can be sent to
    DataLoader workers. A community set whose gripper value falls as the jaws open
    (sources.gripper_low_open) has its scaled gripper turned over, so 1 = open on every set."""

    def __init__(self, stats: dict, key: str):
        e = stats["keys"][stats.get("fallback", {}).get(key, key)]
        f = lambda d, q: np.array(e[d][q], np.float32)
        self.a_lo, self.a_hi = f("action", "p01"), f("action", "p99")
        self.s_lo, self.s_hi = f("state", "p01"), f("state", "p99")
        self.center = np.array(e["state_center"], np.float32)
        self.angles = list(stats["state_angles"])
        self.grip_a, self.grip_s = stats["gripper_action"], stats["gripper_state"]
        self.flip = gripper_low_open(key)

    @staticmethod
    def _scale(x, lo, hi):
        span = np.where(hi - lo > 1e-8, hi - lo, 1.0)
        return np.clip(2 * (x - lo) / span - 1, -1, 1)

    @staticmethod
    def _unit(x, lo, hi):
        span = hi - lo if hi - lo > 1e-8 else 1.0
        return np.clip((x - lo) / span, 0, 1)

    def state(self, s):
        s = np.array(s, np.float32, copy=True)
        for k in self.angles:
            s[..., k] = wrap(s[..., k] - self.center[k])
        s[..., :6] = self._scale(s[..., :6], self.s_lo[:6], self.s_hi[:6])
        if self.grip_s == "minmax":
            s[..., 6] = self._unit(s[..., 6], self.s_lo[6], self.s_hi[6])
            if self.flip:
                s[..., 6] = 1 - s[..., 6]
        return s

    def action(self, a):
        a = np.array(a, np.float32, copy=True)
        a[..., :6] = self._scale(a[..., :6], self.a_lo[:6], self.a_hi[:6])
        if self.grip_a == "minmax":
            a[..., 6] = self._unit(a[..., 6], self.a_lo[6], self.a_hi[6])
            if self.flip:
                a[..., 6] = 1 - a[..., 6]
        return a

    def action_inverse(self, a):
        """From the model's range back to the units of convert.py, as a policy output goes to the
        robot."""
        a = np.array(a, np.float32, copy=True)
        a[..., :6] = (np.clip(a[..., :6], -1, 1) + 1) / 2 * (self.a_hi[:6] - self.a_lo[:6]) + self.a_lo[:6]
        g = np.clip(a[..., 6], 0, 1)
        if self.grip_a == "minmax" and self.flip:
            g = 1 - g
        a[..., 6] = g * (self.a_hi[6] - self.a_lo[6]) + self.a_lo[6] if self.grip_a == "minmax" else g
        return a


def store_root(args=None) -> Path:
    """$OPI_DATA/datasets/v2, or under --data-root when train.py has one."""
    root = getattr(args, "data_root", None) if args is not None else None
    if not root:
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        from common import data_root
        root = data_root()
    return Path(root) / "datasets" / "v2"


class V2Frames:
    """Every grid row of one packed source's episodes in a split, as one flat list of samples.

    source:  a name in sources.SOURCES (not "bridge": Bridge stays v1's BridgeFrames)
    split:   "train" or "val"
    root:    the store root (default $OPI_DATA/datasets/v2)
    prev:    optional {episode: previous episode} for chains: past frames that fall before an
             episode's start come from the end of its predecessor
    labels:  community sets only: "off", "drop" or "strict" (sources.label_mode; default
             $OPI_V2_LABELS, else "drop"): episodes whose instruction is unusable are left out
    """

    def __init__(self, source: str, split: str = "train", root=None, normalise: bool = True,
                 chunk_len: int = CHUNK, past_seconds=PAST_SECONDS, future_seconds=FUTURE_SECONDS,
                 prev: dict[int, int] | None = None, labels: str | None = None):
        self.dir = Path(root if root is not None else store_root()) / source
        self.info = json.load(open(self.dir / "meta" / "info.json"))
        emb = self.info["embodiment"]
        if (self.info.get("gripper_state"), self.info.get("gripper_action")) != (GRIPPER_STATE[emb], GRIPPER_ACTION[emb]):
            # A store packed before a change of the gripper conversion (Taco Play's state gripper,
            # 21 December): its numbers mean something else; pack it again (and run stats_v2.py).
            raise RuntimeError(f"{self.dir} was packed with gripper {self.info.get('gripper_state')}/"
                               f"{self.info.get('gripper_action')}, the code now gives {GRIPPER_STATE[emb]}/"
                               f"{GRIPPER_ACTION[emb]}: pack {source} again")
        self.source, self.chunk_len, self.normalise = source, chunk_len, normalise
        self.embodiment_id = EMBODIMENTS[self.info["embodiment"]]
        self.horizon = int(self.info["horizon"])
        self.dim_mask = np.array(self.info["dim_mask"], bool)
        et = pq.read_table(self.dir / "meta" / "episodes.parquet")
        if SOURCES[source].kind == "community":
            # A store packed before the camera check (21 December) holds the wrist view of some sets and
            # sets the manifest now leaves out: pack it again. (Sets the manifest does not list pass.)
            src = SOURCES[source]
            keep = {r["set"]: r["keep"] for r in manifest_rows(source, keep_only=False)}
            cams = et["camera"].to_pylist() if "camera" in et.column_names else [src.camera] * len(et)
            stale = sorted({st for st, c in zip(et["set"].to_pylist(), cams)
                            if st in keep and (keep[st] != "yes" or c != set_camera(src, st))})
            if stale:
                raise RuntimeError(f"{self.dir}: {len(stale)} sets (first: {stale[0]}) were packed from a camera or a "
                                   f"set the manifest no longer uses: pack {source} again")
        self.role = self.info.get("role", SOURCES[source].role)
        self.family = self.info.get("family", SOURCES[source].key_family)
        all_eps = et
        et = et.filter(pc.equal(et["split"], split)).sort_by("episode")
        self.label_drops: dict[str, int] = {}
        if SOURCES[source].kind == "community" and label_mode(labels) != "off" and len(et):
            why = [label_dropped(t, st, labels) for t, st in zip(et["instruction"].to_pylist(), et["set"].to_pylist())]
            for w in why:
                if w:
                    self.label_drops[w] = self.label_drops.get(w, 0) + 1
            et = et.filter(pa.array([w is None for w in why]))
            if self.label_drops:
                print(f"{source} ({split}): {sum(self.label_drops.values())} episodes left out for their instruction "
                      f"({', '.join(f'{k} {v}' for k, v in sorted(self.label_drops.items()))})", flush=True)
        if len(et) == 0:
            raise ValueError(f"{self.dir}: no {split} episodes")
        eps = et["episode"].to_numpy().tolist()
        col = lambda name: dict(zip(eps, et[name].to_pylist()))
        self.instructions, stats_key, self.tag = col("instructions"), col("stats_key"), col("tag")
        fps, step = col("fps"), col("step")
        # Stores packed before 21 December have no success column: every episode was a success then.
        self.success = col("success") if "success" in et.column_names else {e: True for e in eps}

        parts = []
        for shard in sorted(set(et["shard"].to_pylist())):
            t = pq.read_table(self.dir / "data" / f"shard-{shard:04d}.parquet",
                              columns=["episode", "row", "state", "action", "jpeg_offset", "jpeg_size"])
            t = t.filter(pc.is_in(t["episode"], pa.array(eps)))
            parts.append(t.append_column("shard", pa.array(np.full(len(t), shard, np.int16))))
        t = pa.concat_tables(parts).sort_by([("episode", "ascending"), ("row", "ascending")])
        vec = lambda name: t[name].combine_chunks().flatten().to_numpy().reshape(len(t), -1).astype(np.float32)
        self.ep = t["episode"].to_numpy().astype(np.int32)
        self.frame = t["row"].to_numpy().astype(np.int32)
        self.state, self.action = vec("state"), vec("action")
        self.shard = t["shard"].to_numpy()
        self.offset = t["jpeg_offset"].to_numpy()
        self.size = t["jpeg_size"].to_numpy()
        starts = np.flatnonzero(np.r_[True, self.ep[1:] != self.ep[:-1]])
        lengths = np.diff(np.r_[starts, len(self.ep)])
        self.row_start = np.repeat(starts, lengths).astype(np.int64)
        self.row_len = np.repeat(lengths, lengths).astype(np.int32)
        if not (self.frame == np.arange(len(self.ep)) - self.row_start).all():
            raise ValueError(f"{self.dir}: rows are not 0..n-1 in order")
        if set(np.unique(self.ep).tolist()) != set(eps):
            raise ValueError(f"{self.dir}: some {split} episodes have no rows")
        self.ep_start = dict(zip(self.ep[starts].tolist(), starts.tolist()))
        self.ep_len = dict(zip(self.ep[starts].tolist(), lengths.tolist()))

        # The grid rate of each episode (rows per second): 5, or 3 for Fractal. Past frames are whole
        # seconds back in real time, so 5 rows per second back at 5 Hz and 3 at 3 Hz.
        self.fps = {e: float(fps[e]) / int(step[e]) for e in eps}
        self.past_seconds = np.array(sorted(past_seconds, reverse=True), np.float32)        # 5, 4, 3, 2, 1
        self.past_rows = {e: np.round(self.past_seconds * v).astype(np.int64) for e, v in self.fps.items()}
        self.future_rows = {e: np.round(np.array(future_seconds) * v).astype(np.int64) for e, v in self.fps.items()}
        self.prev = prev or {}
        self.store = ShardStore(self.dir / "frames")
        self.task = {e: _task(t[0] if t else "") for e, t in self.instructions.items()}
        self.t_ref = self._reference_times(all_eps)
        self._texts = None
        self.norm_of = {}
        if normalise:
            stats = json.load(open(self.dir / "meta" / "stats.json"))
            if SOURCES[source].stats_from and stats.get("stats_from") != SOURCES[source].stats_from:
                print(f"{source}: WARNING statistics are its own, not {SOURCES[source].stats_from}'s; the value "
                      "expert may tell its failures by their scaling. Run stats_v2.py again.", flush=True)
            norms = {k: Normaliser(stats, k) for k in set(stats_key.values())}
            self.norm_of = {e: norms[k] for e, k in stats_key.items()}

    def _reference_times(self, all_eps) -> dict:
        """{episode: t_ref}, the typical length in seconds of a successful episode of the same task in
        this source's family (from every split, so train and val agree); a value-only store takes its
        family's successful episodes when that store is here (droid_fail from droid)."""
        def lengths(t):
            sec = {}
            for r in t.select([c for c in ("episode", "n_rows", "fps", "step", "instruction", "success")
                               if c in t.column_names]).to_pylist():
                sec[r["episode"]] = ((r["n_rows"] - 1) / (float(r["fps"]) / int(r["step"])), _task(r["instruction"]),
                                     bool(r.get("success", True)))
            return sec
        own = lengths(all_eps)
        ref = {}
        fam = self.dir.parent / self.family / "meta" / "episodes.parquet"
        if self.family != self.source and fam.exists():
            ref = {("ref", e): v for e, v in lengths(pq.read_table(fam)).items()}
        both = {**{("own", e): v for e, v in own.items()}, **ref}
        t = reference_times({k: v[0] for k, v in both.items()}, {k: v[1] for k, v in both.items()},
                            {k: v[2] for k, v in both.items()}, T_REF_MIN_EPISODES)
        return {e: t[("own", e)] for e in own}

    def other_instruction(self, i: int, draw: int = 0):
        """Another instruction of this source, for a wrong-instruction negative (v2.V2Samples), or None."""
        if self._texts is None:
            self._texts = sorted({t for t in self.task.values() if t})
        if len(self._texts) < 2:
            return None
        here = self.task.get(int(self.ep[i]), "")
        g = np.random.default_rng((int(draw), 4242))
        for _ in range(8):
            t = self._texts[int(g.integers(len(self._texts)))]
            if t != here:
                return t
        return None

    def __len__(self):
        return len(self.ep)

    def image(self, i: int) -> np.ndarray:
        return self.store.image(int(self.shard[i]), int(self.offset[i]), int(self.size[i]))

    def past(self, i: int):
        """The rows of the 5 past frames of sample i, oldest first, and whether each is valid."""
        ep, r = int(self.ep[i]), int(self.frame[i])
        k = self.past_rows[ep]
        back = r - k
        ok = back >= 0
        rows = self.row_start[i] + np.maximum(back, 0)
        p = self.prev.get(ep)
        if p is not None and p in self.ep_start:
            for j in np.flatnonzero(~ok):
                b = back[j] + self.ep_len[p]          # the same time, counted from the predecessor's end
                if b >= 0:
                    rows[j], ok[j] = self.ep_start[p] + b, True
        return rows, ok

    def norm_action(self, i: int, a):
        n = self.norm_of.get(int(self.ep[i]))
        return n.action(a) if n is not None else np.asarray(a, np.float32)

    def chunk(self, i: int):
        """The action chunk of sample i (normalised if the frames are) and its step mask."""
        s, L, r = int(self.row_start[i]), int(self.row_len[i]), int(self.frame[i])
        idx = np.arange(r, r + self.chunk_len)
        mask = (idx < L) & (np.arange(self.chunk_len) < self.horizon)
        actions = self.action[s + np.minimum(idx, min(L - 1, r + self.horizon - 1))]
        return np.asarray(self.norm_action(i, actions), np.float32), mask

    def __getitem__(self, key) -> dict:
        i, draw = (int(key[0]), int(key[1])) if isinstance(key, tuple) else (int(key), None)
        L, r, ep = int(self.row_len[i]), int(self.frame[i]), int(self.ep[i])
        actions, mask = self.chunk(i)
        state = self.state[i]
        norm = self.norm_of.get(ep)
        if norm is not None:
            state = norm.state(state)
        rows, ok = self.past(i)
        texts = self.instructions[ep]
        return dict(
            image=self.image(i),
            past_images=np.stack([self.image(int(j)) for j in rows]),
            past_valid=ok,
            past_seconds=self.past_seconds.copy(),
            state=np.asarray(state, np.float32),
            state_dim_mask=self.dim_mask.copy(),
            actions=np.asarray(actions, np.float32),
            action_mask=mask,
            action_dim_mask=self.dim_mask.copy(),
            instruction=texts[0] if draw is None else texts[draw % len(texts)],
            embodiment=self.tag[ep],
            embodiment_id=self.embodiment_id,
            source=self.source,
            fps=self.fps[ep],
            time=r / self.fps[ep],
            episode=ep,
            frame=r,
            future_frames=np.minimum(r + self.future_rows[ep], L - 1),
        )


def is_multi(fast) -> bool:
    """True for the refit tokenizer of stages/02-base-vla/fast_refit.py (MultiFast: encode(chunk,
    robot)); False for v1's Bridge tokenizer (encode(chunk)) and None."""
    return fast is not None and hasattr(fast, "manifest")


def fast_codes(fast, chunk: np.ndarray, robot: str, dim_mask: np.ndarray):
    """FAST codes of one chunk from the refit tokenizer, at the robot's own width (its used slots),
    as fast_refit.py fits them; None if there is no refit tokenizer or it does not know the robot."""
    if not is_multi(fast) or robot not in fast.manifest.get("robots", {}):
        return None
    return fast.encode(np.asarray(chunk)[:, dim_mask], robot)


class RobotFast:
    """The refit tokenizer seen as v1's one-robot interface (encode(chunk)), for Bridge's
    BridgeV2Source. Module-level, so DataLoader workers can pickle it."""

    def __init__(self, fast, robot: str):
        self.fast, self.robot = fast, robot

    def encode(self, chunk):
        return self.fast.encode(np.asarray(chunk), self.robot)


class V2Source:
    """A V2Frames in the sample format of V2.md, section 2. augment: a batches.ImageAug or None (one
    draw for the current and the past frames; draw=None means no augmentation). latents: pass the
    run's latent cache when the run has video, so that every sample carries latents (zeros here).
    fast: the refit tokenizer (fast_refit.MultiFast) once it exists; codes are None without it."""

    def __init__(self, frames: V2Frames, augment=None, latents=None, fast=None):
        self.f, self.augment, self.latents = frames, augment, latents
        self.fast = fast if is_multi(fast) else None

    def __len__(self):
        return len(self.f)

    def other_instruction(self, i: int, draw: int = 0):
        return self.f.other_instruction(i, draw)

    def partner(self, i: int) -> int:
        f = self.f
        return i + VALUE_N if int(f.frame[i]) + VALUE_N < int(f.row_len[i]) else -1

    def get(self, i: int, draw=None) -> dict:
        f = self.f
        s = f[(i, draw) if draw is not None else i]
        if self.augment is not None and draw is not None:
            stack = self.augment(np.concatenate([s["past_images"], s["image"][None]]), draw)
            s["past_images"], s["image"] = stack[:-1], stack[-1]
        r, L = s["frame"], int(f.row_len[i])
        prev = f.action[i - 1] if r > 0 else f.action[i]
        codes = fast_codes(self.fast, s["actions"], s["embodiment"], s["action_dim_mask"]) if self.fast else None
        ep = int(s["episode"])
        s.update(codes=codes, prev_action=f.norm_action(i, prev[None])[0].astype(np.float32), reason=None, index=i,
                 value=dict(episode=f"{f.source}/{ep}", frame=r, ep_len=L, success=bool(f.success[ep]),
                            bc=f.role == "bc", key=f"{s['embodiment']}/{f.family}", domain="real",
                            task=f.task[ep], t_ref=f.t_ref[ep], fps=s["fps"], time=s["time"]))
        if self.latents is not None:
            s["latents"] = np.zeros(LATENT_SHAPE, np.float16)
            s["has_video"] = False
        return s


def _share(weights: dict[str, float], names) -> dict[str, float]:
    w = {n: float(weights.get(n, 0.0)) for n in names}
    tot = sum(w.values())
    if tot <= 0:
        raise ValueError(f"no weight on any of {list(names)}")
    return {n: v / tot for n, v in w.items()}


class V2Mix:
    """Several sources as one pool of indices for v2.PairedNumbered, which permutes range(len(mix))
    and pairs each draw with partner(). Source k gets n_k = share_k * N slots, and slot j of it is
    row j * L_k // n_k: when n_k >= L_k every row has at least one slot (a source with a larger share
    than its size repeats rows), so the partner of a slot is the first slot of row + 4. N is the
    smallest pool that gives every source at least one slot per row, up to MAX_POOL; a source that
    would still need more is subsampled at a fixed stride (and its partners fall back to -1)."""

    def __init__(self, sources: dict, weights: dict[str, float], max_pool: int = MAX_POOL):
        self.names = [n for n in sources if weights.get(n, 0) > 0]
        self.sets = [sources[n] for n in self.names]
        share = _share(weights, self.names)
        self.L = np.array([len(s) for s in self.sets], np.int64)
        p = np.array([share[n] for n in self.names])
        N = int(min(max_pool, np.ceil((self.L / p).max())))
        self.n = np.maximum(1, np.round(p * N)).astype(np.int64)
        self.offsets = np.r_[0, np.cumsum(self.n)]
        self.share = dict(zip(self.names, (self.n / self.n.sum()).tolist()))
        self.subsampled = [n for n, a, b in zip(self.names, self.n, self.L) if a < b]

    def __len__(self):
        return int(self.offsets[-1])

    def locate(self, i: int) -> tuple[int, int]:
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        j = i - int(self.offsets[k])
        return k, int(j * int(self.L[k]) // int(self.n[k]))

    def get(self, i: int, draw=None) -> dict:
        k, row = self.locate(int(i))
        s = self.sets[k].get(row, draw)
        if "fps" not in s:                            # Bridge through the model side's BridgeV2Source
            s["fps"] = 5.0
            s["time"] = s["value"]["frame"] / 5.0 if s.get("value") else None
            if s.get("value") is not None:
                s["value"].update(fps=5.0, time=s["time"])
        s["source"], s["index"] = self.names[k], int(i)
        return s

    def other_instruction(self, i: int, draw: int = 0):
        k, row = self.locate(int(i))
        fn = getattr(self.sets[k], "other_instruction", None)
        return fn(row, draw) if fn is not None else None

    def partner(self, i: int) -> int:
        k, row = self.locate(int(i))
        if self.n[k] < self.L[k]:
            return -1
        p = self.sets[k].partner(row)
        if p < 0:
            return -1
        slot = -(-p * int(self.n[k]) // int(self.L[k]))          # the first slot of row p
        return int(self.offsets[k]) + slot


def mix_weights(samples: dict[str, float], alpha: float = 0.43, floor: dict[str, float] | None = None,
                cap: dict[str, float] | None = None) -> dict[str, float]:
    """π0's rule: weight each source by n^alpha (n = its samples); then guaranteed shares (floor)
    and ceilings (cap), as fractions of 1, with the rest shared out in proportion to n^alpha."""
    floor, cap = dict(floor or {}), dict(cap or {})
    w = {k: float(n) ** alpha for k, n in samples.items() if n > 0}
    fixed: dict[str, float] = {}
    share: dict[str, float] = {}
    for _ in range(len(w) + 1):
        free = {k: v for k, v in w.items() if k not in fixed}
        room = 1.0 - sum(fixed.values())
        tot = sum(free.values())
        share = {k: room * v / tot for k, v in free.items()} if tot else {}
        changed = False
        for k, s in share.items():
            if k in floor and s < floor[k]:
                fixed[k], changed = floor[k], True
            elif k in cap and s > cap[k]:
                fixed[k], changed = cap[k], True
        if not changed:
            break
    return {**fixed, **share}


def with_failures(weights: dict[str, float], failures: dict[str, float] | None = None) -> dict[str, float]:
    """The mix with the real-failure sources added at their shares of all draws (FAILURE_MIX), the
    others scaled down to make room; unchanged with $OPI_V2_FAILURES=off or when it names them already.
    A failure store that is not packed drops out of V2Mix, and the rest is renormalised."""
    failures = FAILURE_MIX if failures is None else failures
    if os.environ.get("OPI_V2_FAILURES", "on").strip().lower() in ("off", "0", "no") or \
            any(k in weights for k in failures):
        return dict(weights)
    tot = sum(weights.values())
    room = 1.0 - sum(failures.values())
    return {**{k: v / tot * room for k, v in weights.items()}, **failures}


def reason_weights(available, mix: dict[str, float] | None = None, robot: dict[str, str] | None = None) -> dict[str, float]:
    """Shares of the reasoning draws for the sources in `available` that have labels: REASON_MIX, with
    a missing source's share given to the present sources of the same robot (in proportion to their
    own shares), and a robot with no labelled source dropped and the rest scaled up. Sums to 1 (empty
    when no source in REASON_MIX is available)."""
    mix, robot = dict(REASON_MIX if mix is None else mix), dict(REASON_ROBOT if robot is None else robot)
    have = [s for s in mix if s in set(available) and mix[s] > 0]
    by_robot: dict[str, float] = {}
    for s, w in mix.items():
        by_robot[robot.get(s, s)] = by_robot.get(robot.get(s, s), 0.0) + w
    live = {r for r in (robot.get(s, s) for s in have)}
    total = sum(by_robot[r] for r in live)
    out = {}
    for s in have:
        r = robot.get(s, s)
        inside = sum(mix[x] for x in have if robot.get(x, x) == r)
        out[s] = by_robot[r] / total * mix[s] / inside
    return out


def reason_share() -> float:
    v = os.environ.get("OPI_V2_REASON_SHARE")
    return float(v) if v else REASON_SHARE


def with_reasoning(weights: dict[str, float], labelled, share: float | None = None,
                   mix: dict[str, float] | None = None) -> dict[str, float]:
    """The mix with "<source>+reason" views for the labelled sources at `share` of all draws, split by
    reason_weights; the demonstration sources make room in proportion, the value-only failure
    sources keep their shares. Unchanged when no labelled source is in the reasoning mix."""
    share = reason_share() if share is None else share
    rw = reason_weights(labelled, mix)
    if not rw or share <= 0:
        return dict(weights)
    tot = sum(weights.values())
    w = {k: v / tot for k, v in weights.items()}
    fail = {k: v for k, v in w.items() if k in SOURCES and SOURCES[k].role != "bc"}
    bc = {k: v for k, v in w.items() if k not in fail}
    room = 1.0 - sum(fail.values())
    if share >= room:
        raise ValueError(f"reasoning share {share} leaves no room for the demonstrations")
    scale = (room - share) / max(sum(bc.values()), 1e-12)
    return {**{k: v * scale for k, v in bc.items()}, **fail, **{s + REASON_SUFFIX: share * v for s, v in rw.items()}}


def reason_index(rows) -> dict[int, list]:
    """Reasoning rows (reasoning.parquet as dicts) -> {episode: [(frame, row)] sorted by frame}."""
    by: dict[int, list] = {}
    for r in rows:
        by.setdefault(int(r["episode_index"]), []).append((int(r["frame"]), r))
    return {e: sorted(v, key=lambda x: x[0]) for e, v in by.items()}


def reason_at(rows, j):
    """The reasoning dict of frame (grid row) j, as stages/02-base-vla/v2.reason_at builds it: the
    keyframe's own text at a keyframe (role "task" or "motion"), else the latest keyframe's as
    context; the input memory at a motion or context frame is the latest task step's output."""
    if not rows:
        return None
    last_task, here = None, None
    for fr, r in rows:
        if fr > j:
            break
        if r["is_task"]:
            last_task = r
        here = (fr, r)
    if here is None:
        return None
    fr, r = here
    role = ("task" if r["is_task"] else "motion") if fr == j else "context"
    if role == "task":
        return dict(role=role, memory_in=r["memory_in"], effort=r["effort"], think=r["think"], subtask=r["subtask"],
                    memory_out=r["memory_out"], motion=r["motion"], latest_subtask=r["subtask"])
    mem = last_task["memory_out"] if last_task is not None else None
    sub = r.get("latest_subtask") or (last_task["subtask"] if last_task is not None else "")
    return dict(role=role, memory_in=mem, motion=r["motion"], latest_subtask=sub)


REASON_COLUMNS = ["episode_index", "frame", "is_task", "memory_in", "effort", "think", "subtask", "memory_out", "motion",
                  "latest_subtask"]


def load_reasoning(path) -> list[dict]:
    return pq.read_table(path, columns=REASON_COLUMNS).to_pylist()


class ReasonView:
    """The rows of a source (V2Source, or the model side's BridgeV2Source) that have reasoning labels,
    as a source of their own for V2Mix: get() is the base sample with `reason` set from the labels,
    partner() maps the base partner into the view (-1 if that row has no labels). Rows count from an
    episode's first keyframe; frame = the grid row, as reason_v2.py and P13 write it."""

    def __init__(self, base, reasoning):
        self.base = base
        self.index = reason_index(reasoning)
        f = base.f
        ep, fr = np.asarray(f.ep), np.asarray(f.frame)
        first = {e: rs[0][0] for e, rs in self.index.items()}
        start = np.array([first.get(int(e), 1 << 30) for e in ep])
        self.rows = np.flatnonzero(fr >= start).astype(np.int64)

    def __len__(self):
        return len(self.rows)

    def other_instruction(self, i: int, draw: int = 0):
        fn = getattr(self.base, "other_instruction", None)
        return fn(int(self.rows[i]), draw) if fn is not None else None

    def partner(self, i: int) -> int:
        p = self.base.partner(int(self.rows[i]))
        if p < 0:
            return -1
        k = int(np.searchsorted(self.rows, p))
        return k if k < len(self.rows) and self.rows[k] == p else -1

    def get(self, i: int, draw=None) -> dict:
        row = int(self.rows[i])
        s = self.base.get(row, draw)
        f = self.base.f
        s["reason"] = reason_at(self.index.get(int(f.ep[row])), int(f.frame[row]))
        return s


def reason_dir(args=None) -> Path:
    """Where reason_v2.py writes the v2 sets' labels: $OPI_V2_REASON_DIR, else
    <data root>/derived/reason-v2 (each source's labels in <source>/label-off/reasoning.parquet)."""
    d = os.environ.get("OPI_V2_REASON_DIR")
    if d:
        return Path(d)
    return store_root(args).parent.parent / "derived" / "reason-v2"


def parse_mix(text: str | None) -> dict[str, float] | None:
    """"bridge=0.3,droid=0.2" -> {"bridge": 0.3, "droid": 0.2}."""
    if not text:
        return None
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


def build_mix(split, args=None, fast=None, augment=None, latents=None, weights=None, root=None,
              bridge=True) -> V2Mix:
    """Every packed source found under the store (those with meta/stats.json), plus Bridge through
    the model side's BridgeV2Source (its frames, reasoning and latents, as with --v2-data bridge).
    fast: v1's Bridge tokenizer gives codes on Bridge only; the refit tokenizer (fast_refit.MultiFast,
    fitted on chunks() below) gives codes on every robot it knows. $OPI_V2_MIX overrides the weights,
    $OPI_V2_SOURCES limits the sources.

    Reasoning (with --reasoning): Bridge's labels from --reasoning-parquet, every other source's from
    reason_dir()/<source>/label-off/reasoning.parquet when it exists. The labelled rows of each source
    become a view "<source>+reason" (ReasonView) and take REASON_SHARE of the draws, split by robot
    as REASON_MIX says (with_reasoning); the plain sources then carry no reasoning. An $OPI_V2_MIX
    that names a "+reason" view is used as given."""
    root = Path(root) if root is not None else store_root(args)
    only = os.environ.get("OPI_V2_SOURCES")
    only = set(only.split(",")) if only else None
    use_reason = bool(getattr(args, "reasoning", 0))
    sources, labels = {}, {}
    if bridge and (only is None or "bridge" in only):
        import v2 as W                                # stages/02-base-vla, on the path inside train.py
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        from loader import BridgeFrames
        frames = BridgeFrames(split, root=getattr(args, "data_root", None))
        bfast = RobotFast(fast, "widowx") if is_multi(fast) and "widowx" in fast.manifest.get("robots", {}) else (
            None if is_multi(fast) else fast)
        sources["bridge"] = W.BridgeV2Source(frames, bfast, augment=augment if split == "train" else None,
                                             reasoning=None, latents=latents)
        if use_reason and getattr(args, "reasoning_parquet", None):
            labels["bridge"] = load_reasoning(args.reasoning_parquet)
    rdir = reason_dir(args)
    for name, src in SOURCES.items():
        if src.kind == "bridge" or (only is not None and name not in only):
            continue
        if (root / name / "meta" / "stats.json").exists():
            try:
                fr = V2Frames(name, split, root=root)
            except ValueError:                        # no episodes in this split (small test stores)
                continue
            sources[name] = V2Source(fr, augment=augment if split == "train" else None, latents=latents, fast=fast)
            lab = rdir / name / "label-off" / "reasoning.parquet"
            if use_reason and lab.exists():
                labels[name] = load_reasoning(lab)
    for name, rows in labels.items():
        view = ReasonView(sources[name], rows)
        if len(view):
            sources[name + REASON_SUFFIX] = view
    w = parse_mix(os.environ.get("OPI_V2_MIX")) or with_failures(weights or DEFAULT_MIX)
    if not any(k.endswith(REASON_SUFFIX) for k in w):
        w = with_reasoning(w, [n[:-len(REASON_SUFFIX)] for n in sources if n.endswith(REASON_SUFFIX)])
    mix = V2Mix(sources, w)
    print(f"v2 robot mix ({split}): " + ", ".join(f"{n} {100 * mix.share[n]:.1f}% of draws, {len(sources[n]):,} rows"
                                                    for n in mix.names) + f"; pool {len(mix):,}", flush=True)
    return mix


def source(split, args=None, fast=None, augment=None, latents=None):
    """train.py --v2-data v2_frames:source (with stages/06-v2-data on PYTHONPATH): the main mix."""
    return build_mix(split, args, fast, augment, latents, weights=DEFAULT_MIX)


def source_finish(split, args=None, fast=None, augment=None, latents=None):
    """train.py --v2-data v2_frames:source_finish: the Bridge-heavy finish (about 80% Bridge)."""
    return build_mix(split, args, fast, augment, latents, weights=with_failures(FINISH_MIX, FAILURE_MIX_FINISH))


def chunks(split="train", n=20_000, seed=0, root=None, data_root=None, weights=None):
    """For stages/02-base-vla/fast_refit.py --chunks v2_frames:chunks: {robot tag: float32 [N, 8, D]}
    normalised action chunks of split, D the robot's own width (its used slots: 7, or 6 for SO-100
    and SO-101). Within a tag the sources are drawn by their mix share; Bridge (widowx) comes from
    v1's BridgeFrames when its store exists. Steps past an episode's end repeat the last action, as
    in training."""
    rng = np.random.default_rng((seed, 31, 0 if split == "train" else 1))
    root = Path(root) if root is not None else store_root(None if data_root is None else
                                                          type("A", (), {"data_root": data_root})())
    w = weights or DEFAULT_MIX
    pools: dict[str, list] = {}                       # tag -> [(weight, chunk function, rows, width mask)]
    for name, src in SOURCES.items():
        if src.kind == "bridge" or src.role != "bc" or not (root / name / "meta" / "stats.json").exists():
            continue                                  # failures do not shape the tokenizer
        try:
            fr = V2Frames(name, split, root=root)
        except ValueError:
            continue
        tags = np.array([fr.tag[int(e)] for e in fr.ep])
        for tag in np.unique(tags):
            rows = np.flatnonzero(tags == tag)
            pools.setdefault(str(tag), []).append((w.get(name, 0.0) or 1e-6, fr.chunk, rows, fr.dim_mask))
    try:
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        from loader import BridgeFrames
        bf = BridgeFrames(split, root=data_root)

        def bridge_chunk(i, bf=bf):
            s, L, j = int(bf.row_start[i]), int(bf.row_len[i]), int(bf.frame[i])
            idx = np.arange(j, j + bf.chunk_len)
            a = bf.action[s + np.minimum(idx, L - 1)]
            return (bf.norm.action(a) if bf.norm is not None else a).astype(np.float32), idx < L
        pools["widowx"] = [(1.0, bridge_chunk, np.arange(len(bf)), np.ones(7, bool))]
    except Exception as e:                            # no Bridge store here (a laptop test)
        print(f"chunks: Bridge left out ({type(e).__name__})", flush=True)
    out = {}
    for tag, parts in pools.items():
        p = np.array([x[0] for x in parts], np.float64)
        which = rng.choice(len(parts), n, p=p / p.sum())
        got = []
        for k, cnt in zip(*np.unique(which, return_counts=True)):
            _, fn, rows, dm = parts[k]
            for i in rows[rng.integers(0, len(rows), cnt)]:
                got.append(fn(int(i))[0][:, dm])
        out[tag] = np.stack(got).astype(np.float32)
    return out
