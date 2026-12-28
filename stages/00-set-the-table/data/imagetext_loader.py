"""The stage-2 image-text loader: records of derived/imagetext/index.parquet with their images.

Like loader.py, there is no PyTorch in here: ImageTextRecords has __len__ and __getitem__, so it
plugs into torch.utils.data.DataLoader. It needs numpy, pyarrow and Pillow.

One sample:
  image    uint8, 256 x 256 x 3 (every source was resized to this size by P12; Bridge frames come
           straight from the frame store)
  turns    list of (question, answer) pairs about the image; the text loss falls on the answers
  source, group, task, id, split   as in imagetext.py

The mixes of stages 2a and 2b are the config table MIXES below (decisions.md, section 8). A mix
gives each bucket (a set of records picked by group and, if needed, by source) a share of the
draws. mix_weights() gives one weight per record so that a weighted sampler draws each bucket with
its share and every record within a bucket equally often, however many files the records come
from. Buckets a mix leaves out get weight 0.

Bridge grounding (D7) can come in any number of Parquet shards in the record format: every file
matching d7_glob (default records/d7/*.parquet under derived/imagetext) is added to the index's
rows. A record id that is already there is skipped, so a shard may repeat the first 250,000.

A bucket with "pool" also draws on sets of the packed grounding pool, which lie beside derived/imagetext in the
same record format (derived/grounding/records/<set>-*.parquet, or POOL_HOME's folder for the set). pool_sets(mix) names the sets a mix needs and
ImageTextRecords(pool=...) loads them; a set that is not there is an error, never a smaller bucket.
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

from common import Paths
from fd_lru import lru_open

# ---------- The image-text mixes (decisions.md, section 8) ----------
# A bucket picks records by group (imagetext.py: A Bridge grounding, B Visual Genome, C spatial,
# D VQA, E captions, F and G robot scenes) and, if given, by source. Within one mix no record may sit in two buckets.
BUCKETS = {
    "bridge_grounding": dict(groups=("A",)),                          # D7: objects, boxes, gripper points, traces
    "visual_genome": dict(groups=("B",)),                             # R15: boxes and points on photos
    "spatial_small": dict(groups=("C",), sources=("vsr", "clevr")),   # R17: VSR and CLEVR
    "spatial_sat": dict(groups=("C",), sources=("sat",)),             # R16: SAT, generic spatial QA on synthetic rooms
    "spatial": dict(groups=("C",)),                                   # all of C (the old mixes)
    # VSR, CLEVR and RefSpatial's 2D part (points, relations and depth order on 457,694 photos), for long runs
    "spatial_large": dict(groups=("C",), sources=("vsr", "clevr", "refspatial2d"), pool=("refspatial2d",)),
    "vqa": dict(groups=("D",)),                                       # R13 VQAv2, R17 A-OKVQA and Visual7W
    "captions": dict(groups=("E",)),                                  # R14 Localized Narratives
    "robot_grounding": dict(groups=("F",)),                           # varied robot and simulated scenes (RoboPoint, RefSpatial, LIBERO)
    # EO-Data1.5M's boxes and points on pictures of real robots other than Bridge's (eo_grounding.py), in "2b-v2" since 28 December.
    # In a run of 48 million draws, a share over about 0.041 passes over its records more than 22 times. Private only
    "eo_grounding": dict(groups=("G",), sources=("eo",), pool=("eo",)),
}
# Shares of the draws. "2a" and "2b" are the defaults; the "-old" rows are the schedule of
# 20 December 2026 (2a-old: every training record equally often, all groups).
MIXES = {
    # 2a: one-word VQA answers carry little gradient per forward pass, so captions take most of
    # their share (21 Dec research round; it was vqa 0.30, captions 0.30).
    "2a": dict(bridge_grounding=0.40, vqa=0.12, captions=0.48),
    "2b": dict(bridge_grounding=0.40, robot_grounding=0.20, spatial_small=0.15, vqa=0.13, captions=0.12),
    # Run v2's 2b: the 2b shares with the large spatial bucket. VSR and CLEVR alone (28,397 records) would be seen
    # hundreds of times in a 14-day run. 25 Dec: some of VQA's and the varied robot grounding's draws went to Bridge grounding
    # and the spatial bucket, whose records are seen far less often in 750,000 steps (V2.md, section 2, has the passes).
    # 28 Dec: a batch on every 4th step (48 million draws) and EO-Data's grounding. No bucket may come round more than 22 times, which holds
    # robot grounding under 0.090, VQA under 0.0515, captions under 0.0916 and eo under 0.0419; what they gave up went to Bridge grounding.
    "2b-v2": dict(bridge_grounding=0.555, robot_grounding=0.085, eo_grounding=0.04, spatial_large=0.18, vqa=0.05, captions=0.09),
    "2a-old": "records",
    "2b-old": dict(bridge_grounding=0.40, visual_genome=0.20, spatial=0.10, vqa=0.15, captions=0.15),
}
STAGE_2B_MIX = dict(A=0.40, B=0.20, C=0.10, D=0.15, E=0.15)   # the old 2b shares by group, for group_weights()
D7_GLOB = "records/d7/*.parquet"
POOL_RECORDS = "derived/grounding/records"      # under the data root; the image tars are in derived/grounding/images
POOL_GROUPS = dict(refspatial2d="C", eo="G")    # the pool's sets that a bucket uses, and their group
POOL_HOME = dict(eo="derived/grounding/eo")     # a set in a folder of its own, with its own records/ and images/: "eo" may never be published
COLUMNS = ["id", "source", "group", "task", "split", "turns", "image_tar", "image_offset", "image_size"]


def bucket_mask(rec, bucket: str) -> np.ndarray:
    b = BUCKETS[bucket]
    m = np.isin(rec.group, b["groups"])
    if "sources" in b:
        m &= np.isin(rec.source, b["sources"])
    return m


def pool_sets(mix) -> tuple[str, ...]:
    """The sets of the grounding pool that a mix (a name in MIXES or a dict) draws on."""
    mix = MIXES[mix] if isinstance(mix, str) else mix
    return () if mix == "records" else tuple(sorted({s for b in mix for s in BUCKETS[b].get("pool", ())}))


def pool_records(root, name: str):
    """The folder with the record files of one of the pool's sets."""
    return root / POOL_HOME[name] / "records" if name in POOL_HOME else root / POOL_RECORDS


def pool_files(root, sets) -> dict:
    """{record file: its set} for these sets of the grounding pool; FileNotFoundError if one is not there."""
    out, missing = {}, []
    for s in sets:
        files = sorted(pool_records(root, s).glob(f"{s}-*.parquet"))
        missing += [] if files else [s]
        out.update({f: s for f in files})
    if missing:
        raise FileNotFoundError(f"the image-text mix needs {', '.join(missing)} of the grounding pool, and "
                                f"{' and '.join(dict.fromkeys(str(pool_records(root, s)) for s in missing))} "
                                "has no such record files. Copy derived/grounding (images and records) there "
                                "(stages/02-base-vla/modal/v2_imagetext_pool.py; eo: v2_eo_grounding.py), or pick a mix without it (--mix 2b)")
    for s in sets:
        if s in POOL_HOME:   # a set in a folder of its own is whole only with its manifest (written last) and all its records
            m = root / POOL_HOME[s] / "manifest.json"
            if not m.exists():
                raise FileNotFoundError(f"{m} is missing, so the set {s!r} is not whole (a copy that stopped partway). "
                                        "Copy it again (stages/02-base-vla/modal/v2_eo_grounding.py), or pick a mix without it")
            want = json.loads(m.read_text())["records"]
            have = sum(pq.ParquetFile(f).metadata.num_rows for f, t in out.items() if t == s)
            if have != want:
                raise ValueError(f"the set {s!r} has {have:,} records in {pool_records(root, s)}, and its manifest says {want:,}: "
                                 "a partial or mixed copy. Copy it again")
    return out


def mix_weights(rec, mix) -> np.ndarray:
    """One sampling weight per record of rec (an ImageTextRecords). mix: a name in MIXES or a dict
    {bucket: share}. A bucket's share is spread evenly over its records; buckets with no records
    are left out and the other shares scaled up; the weights sum to 1. The string "records" gives
    every record the same weight."""
    mix = MIXES[mix] if isinstance(mix, str) else mix
    if mix == "records":
        return np.full(len(rec), 1.0 / len(rec))
    w = np.zeros(len(rec), np.float64)
    seen = np.zeros(len(rec), bool)
    masks = {}
    for name in mix:
        m = masks[name] = bucket_mask(rec, name)
        if (m & seen).any():
            raise ValueError(f"bucket {name} overlaps another bucket of the mix")
        seen |= m
    total = sum(mix[n] for n, m in masks.items() if m.any())
    if total <= 0:
        raise ValueError(f"no training records in any bucket of the mix {mix}")
    for n, m in masks.items():
        if m.any():
            w[m] = mix[n] / total / m.sum()
    return w


def mix_counts(rec, mix) -> dict:
    """Records per bucket and the share each bucket really gets (after empty buckets drop out)."""
    mix = MIXES[mix] if isinstance(mix, str) else mix
    if mix == "records":
        return {"all records": dict(records=len(rec), share=1.0)}
    w = mix_weights(rec, mix)
    return {n: dict(records=int(bucket_mask(rec, n).sum()), share=round(float(w[bucket_mask(rec, n)].sum()), 4))
            for n in mix}


class TarReader:
    """Reads byte ranges out of tar files by path: one seek and one read. Handles are opened
    lazily and per process, so the object is safe in DataLoader workers."""

    def __init__(self, root):
        self.root = root
        self._fds, self._pid = {}, None

    def read(self, rel_path: str, offset: int, size: int) -> bytes:
        if self._pid != os.getpid():
            self._fds, self._pid = {}, os.getpid()
        data = os.pread(lru_open(self._fds, rel_path, self.root / rel_path), size, offset)
        if len(data) != size:
            raise IOError(f"short read in {rel_path} at {offset}: {len(data)} of {size} bytes")
        return data


class ImageTextRecords:
    """split: "train" or "heldout". sources / groups / tasks: keep only these (None = all).

    If p12_verify.py has written records/bridge_verified.parquet, its rows replace the Bridge rows
    of the index (the second detector dropped the box records it could not confirm). The Bridge
    rows of the index differ from bridge.parquet in nothing else, so p12_check.py need not rerun.
    verified_bridge=False reads the index as it is. pool: sets of the grounding pool to add (pool_sets(mix)).

    frozen_grip=True (run v2: train.py passes it under --recipe v2) leaves the Bridge records out of the training split whose gripper point sat
    still on something else while the robot moved (grip_frozen.py, grip_frozen.csv); n_frozen says how many. Off by default, so that v1's runs
    keep their records and their draws. The held-out records stay as they are, so that scores compare.

    fixes=True (run v2 too) leaves out or rewrites more faulty training records (record_fixes.py); n_fixed says how many of each kind."""

    def __init__(self, split: str = "train", root=None, sources=None, groups=None, tasks=None, index=None,
                 verified_bridge: bool = True, d7_glob: str | None = D7_GLOB, pool=(), frozen_grip: bool = False, fixes: bool = False):
        self.paths = paths = Paths(root)
        t = pq.read_table(index or paths.imagetext / "index.parquet")
        verified = paths.imagetext / "records" / "bridge_verified.parquet"
        self.bridge_verified = bool(index is None and verified_bridge and verified.exists())
        if self.bridge_verified:
            v = pq.read_table(verified).select(t.schema.names).cast(t.schema)
            t = pa.concat_tables([t.filter(pc.not_equal(t["source"], "bridge")), v])
        # Extra Bridge grounding shards (D7): any number of files, added row by row; ids already
        # present are skipped, so the first copy of a record wins.
        self.d7_files = sorted(paths.imagetext.glob(d7_glob)) if d7_glob and index is None else []
        self.pool_files = pool_files(paths.root, pool)
        if self.d7_files or self.pool_files:
            t = t.select(COLUMNS)          # a shard needs only the columns the loader reads
            seen = set(t["id"].to_pylist())
            parts = [t]
            for f in [*self.d7_files, *self.pool_files]:
                x = pq.read_table(f, columns=t.schema.names).select(t.schema.names).cast(t.schema)
                s = self.pool_files.get(f)
                if s is None and set(x["group"].unique().to_pylist()) - {"A"}:
                    raise ValueError(f"{f.name}: a D7 shard may hold only group A (Bridge grounding) records")
                if s is not None and (set(x["group"].unique().to_pylist()) - {POOL_GROUPS[s]} or set(x["source"].unique().to_pylist()) - {s}):
                    raise ValueError(f"{f.name}: expected only {s} records of group {POOL_GROUPS[s]}")
                keep = np.array([i not in seen for i in x["id"].to_pylist()], bool)
                x = x.filter(pa.array(keep))
                seen.update(x["id"].to_pylist())
                parts.append(x)
            t = pa.concat_tables(parts)
        mask = pc.equal(t["split"], split)
        for col, keep in (("source", sources), ("group", groups), ("task", tasks)):
            if keep is not None:
                mask = pc.and_(mask, pc.is_in(t[col], value_set=pa.array(list(keep))))
        t = t.filter(mask)
        self.n_frozen = 0
        if split == "train" and frozen_grip and index is None:
            import grip_frozen
            at = np.flatnonzero(pc.and_(pc.equal(t["source"], "bridge"), pc.is_in(t["task"], value_set=pa.array(list(grip_frozen.AT)))).to_numpy())
            sub = t.select(["id", "task"]).take(pa.array(at))
            bad = at[grip_frozen.touched(sub["task"].to_pylist(), sub["id"].to_pylist(), grip_frozen.read_list())]
            self.n_frozen = len(bad)
            if len(bad):
                stay = np.ones(len(t), bool)
                stay[bad] = False
                t = t.filter(pa.array(stay))
                print(f"image-text records: {len(bad):,} Bridge questions left out, their gripper point sat still on something else (grip_frozen.csv)", flush=True)
        self.n_fixed = {}
        if split == "train" and fixes and index is None:
            import record_fixes
            t, self.n_fixed = record_fixes.repair(t)
            if self.n_fixed:
                print("image-text records: " + ", ".join(f"{k} {v:,}" for k, v in self.n_fixed.items()) + " (record_fixes.py)", flush=True)
        self.ids = t["id"]
        self.turns = t["turns"].combine_chunks()
        enc = pc.dictionary_encode(t["image_tar"].combine_chunks())
        self.tar_names = enc.dictionary.to_pylist()
        self.tar_code = enc.indices.to_numpy().astype(np.int32)
        self.offset = t["image_offset"].to_numpy()
        self.size = t["image_size"].to_numpy()
        self.source = t["source"].to_numpy(zero_copy_only=False)
        self.group = t["group"].to_numpy(zero_copy_only=False)
        self.task = t["task"].to_numpy(zero_copy_only=False)
        self.split = split
        self.reader = TarReader(paths.root)
        self.n_turn_fixes = {}
        if split == "train" and frozen_grip and index is None:      # run v2 again: single questions and answers put right (turn_fixes.py), last of all rules
            import turn_fixes
            keep, self.turns, self.n_turn_fixes = turn_fixes.repair(self.ids, self.source, self.task, self.turns)
            if not keep.all():
                self.ids = self.ids.filter(pa.array(keep))
                for name in ("tar_code", "offset", "size", "source", "group", "task"):
                    setattr(self, name, getattr(self, name)[keep])
            if self.n_turn_fixes:
                print("image-text turns put right: " + ", ".join(f"{k} {v:,}" for k, v in self.n_turn_fixes.items()) + " (turn_fixes.py)", flush=True)

    def __len__(self):
        return len(self.offset)

    def image(self, i: int) -> np.ndarray:
        data = self.reader.read(self.tar_names[self.tar_code[i]], int(self.offset[i]), int(self.size[i]))
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if im.size != (256, 256):
            raise ValueError(f"record {self.ids[i]} has an image of {im.size}, not 256 x 256")
        return np.asarray(im)

    def __getitem__(self, i: int) -> dict:
        return dict(
            image=self.image(i),
            turns=[(d["q"], d["a"]) for d in self.turns[i].as_py()],
            source=self.source[i], group=self.group[i], task=self.task[i], id=self.ids[i].as_py(), split=self.split,
        )

    def group_weights(self, mix: dict = STAGE_2B_MIX) -> np.ndarray:
        """One sampling weight per record: group g gets share mix[g], spread evenly over its records.
        Groups missing from mix get weight 0; the weights sum to 1."""
        w = np.zeros(len(self), np.float64)
        present = {g: (self.group == g) for g in mix}
        total = sum(mix[g] for g, m in present.items() if m.any())
        for g, m in present.items():
            if m.any():
                w[m] = mix[g] / total / m.sum()
        return w
