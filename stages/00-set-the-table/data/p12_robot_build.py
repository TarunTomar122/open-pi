# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""P12 robot extra, build: grounding on varied robot and simulated scenes, group F (docs/data.md, P12).

Three sources, downloaded by p12_robot_download.py, become records in the format of imagetext.py:
  robopoint   RoboPoint's synthetic indoor scenes (kitchens, cabinets, drawers, shelves from many
              camera angles). object_ref: points on the object in some relation to a marked one;
              region_ref: points in the free space in some relation to a marked object or area.
              The questions about one image share a record.
  refspatial  RefSpatial's simulated tabletop scenes (Blender, about 3,000 object models): points
              on objects named by order, size or position, and points in free space between or
              around them. A fixed random 10 of the about 40 questions per image are kept, 5 per
              record, so most images give 2 records.
  libero      LIBERO-90 frames of a simulated Franka arm in about 20 kitchen, living-room and study
              scenes. The simulator's own segmentation masks give exact boxes, so no detector is
              involved: object boxes, the gripper as a point, five-point gripper traces and object
              lists, the same four kinds of question as the Bridge set (D7).

The text format (imagetext.py). Points are written on the 0-1000 grid: RoboPoint and RefSpatial
give coordinates as fractions of the image (0-1), so x_grid = round(1000 * x). Their own format
sentence ("Your answer should be formatted as a list of tuples ...") is cut and replaced by
"Answer with a point." or "Answer with points."; at most 8 points are kept per answer. LIBERO uses
our fixed templates (imagetext.Q_BOX and the others).

Work units. The image archives are read as gzip streams, never unpacked to disk: RoboPoint's part
00 is the first third of one gzip stream, and a cut stream simply ends early. Every 10,000 images
form one shard (rpobj-000, rpreg-000, rssim-000, ...); LIBERO has one shard per 16 TFRecord files
(libero-000 ... libero-015). Each shard writes, under derived/imagetext/:
  images/<shard>.tar  records/<shard>.parquet  reports/<shard>.json (written last: the shard is done)
A rerun skips finished shards, so a job that hits its time limit can be resubmitted. The two big
JSON files are first turned into small tables under derived/imagetext/prep/ (robopoint_qa.parquet,
refspatial_qa.parquet). At the end, reports/robot_extra.json lists every shard with the counts,
and p12_check.py adds those shards to the index.

Near-duplicate images (imagetext.dhash). Within one source, an image whose 64-bit hash is within
DEDUP_BITS of an image already kept is dropped. RoboPoint renders one scene and camera several
times with a different object marked, and those differ only in a thin red box, so for RoboPoint a
hash may repeat up to ROBOPOINT_PER_HASH times. LIBERO frames are 1 second apart, and still frames
of a waiting robot are dropped by the same rule.

Run from the repo root:
  uv run stages/00-set-the-table/data/p12_robot_build.py                 # everything
  uv run stages/00-set-the-table/data/p12_robot_build.py --items libero  # one source
  uv run stages/00-set-the-table/data/p12_robot_build.py --sheet         # only the picture sheet
The picture sheet, derived/checks/p12_robot_sheet.png, shows 30 random records (10 per source)
with every answer drawn on the image, for a person to look at.
"""
import argparse
import collections
import io
import json
import os
import re
import shutil
import struct
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import Checks, Paths, atomic_copy, atomic_write_json, banner, contact_sheet, n_cpus, scratch_dir, write_parquet
from imagetext import (A_POINT, A_POINTS, LIBERO_DIR, Q_BOX, Q_GRIPPER, Q_OBJECTS, Q_POINT, Q_TRACE, REFSPATIAL_FILES,
                       ROBOPOINT_JSON, ROBOPOINT_PARTS, SOURCES, TarWriter, box_iou, fmt_box, fmt_point, fmt_trace,
                       parse_box, parse_points, record_schema, stable_unit, to_256)

SHARD = 10_000              # images per shard of a streamed archive
LIBERO_FILES_PER_SHARD = 16
MAX_POINTS = 8              # points kept per answer
REFSPATIAL_TURNS = 5        # questions per RefSpatial record
REFSPATIAL_PER_IMAGE = 10   # questions kept per RefSpatial image (it has about 40, many repeating)
DEDUP_BITS = 2              # near-duplicate: hashes this close (in bits) count as the same image
ROBOPOINT_PER_HASH = 4      # RoboPoint images allowed per near-identical hash (see the docstring)

# LIBERO: 20 control steps per second. One frame per second of each episode, from a fixed random
# start; the trace is the gripper at +0.4, 0.8, 1.2, 1.6 and 2.0 s, as in the Bridge set.
LIBERO_STEP = 20
LIBERO_TRACE = (8, 16, 24, 32, 40)
# Object labels are lower_snake_case with an index ("black_book_1"); the robot's parts are
# CamelCase ("MountedPanda0", "OnTheGroundPanda0", "PandaGripper0") and the background is "none".
LIBERO_OBJECT_LABEL = re.compile(r"^[a-z0-9_]+_\d+$")
LIBERO_MIN_PX = 40          # an object needs this many visible pixels (of 224 x 224) for a box
LIBERO_MAX_AREA = 0.5       # and a box under half the frame
LIBERO_GRIP_MIN_PX = 30
LIBERO_MOVE_PX = 5          # a trace must move at least this far (pixels of 224)
LIBERO_OBJECTS_SHARE = 0.25  # share of frames that also get an object list
# Asset names that read badly as text (LIBERO's object folders), written as plain names.
LIBERO_RENAME = {
    "akita black bowl": "black bowl", "chefmate 8 frypan": "frying pan", "glazed rim porcelain ramekin": "ramekin",
    "new salad dressing": "salad dressing", "white yellow mug": "white and yellow mug", "flat stove": "stove",
    "wooden two layer shelf": "wooden shelf", "dining set group": "dining set",
}


# ---------- Answers on the 0-1000 grid ----------
_UNIT_PT = re.compile(r"\(\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*\)")
_FORMAT = re.compile(r"\s*Your answer should be formatted.*$", re.S)


def unit_points(text: str):
    """Points given as fractions of the image, "[(0.461, 0.527), ...]", written on our grid,
    duplicates (after rounding) dropped, at most MAX_POINTS. None if any point is off the image."""
    pts = [(float(a), float(b)) for a, b in _UNIT_PT.findall(text)]
    if not pts or any(not (-0.01 <= v <= 1.01) for p in pts for v in p):
        return None
    out, seen = [], set()
    for x, y in pts:
        s = fmt_point(x, y, 1, 1)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:MAX_POINTS]


def point_question(q: str, n_points: int):
    """A RoboPoint or RefSpatial question with its own format sentence replaced by ours."""
    q = q.replace("<image>", " ")
    if "Your answer should be formatted" not in q:
        return None
    q = " ".join(_FORMAT.sub("", q).split())
    q = re.sub(r"\b(a|the) the\b", "the", q)           # RefSpatial: "there is a the second tallest clock"
    q = q.replace("_", " ")                             # RefSpatial asset names: "phonograph_record"
    return f"{q} {A_POINT if n_points == 1 else A_POINTS}"


def point_turn(q_raw: str, a_raw: str):
    pts = unit_points(a_raw)
    if not pts:
        return None
    q = point_question(q_raw, len(pts))
    return (q, ", ".join(pts)) if q else None


# ---------- Preparing the question tables from the big JSON files ----------
def prep_robopoint(paths: Paths, stats: dict):
    """robopoint_1432k.json (1.43 million conversations) -> one row per object_ref / region_ref
    image with its questions. The rest (LVIS, LLaVA, VQA) is skipped: it is not robot scenes."""
    import orjson
    out = paths.imagetext / "prep" / "robopoint_qa.parquet"
    if out.exists():
        return pq.read_table(out)
    t0 = time.time()
    data = orjson.loads((paths.raw_imagetext / "robot_extra" / "robopoint" / ROBOPOINT_JSON).read_bytes())
    stats["robopoint_json_rows"] = len(data)
    by_image = {}
    c = collections.Counter()
    for d in data:
        kind = d["id"].split("/", 1)[0]
        if kind not in ROBOPOINT_PARTS:
            continue
        conv = d.get("conversations") or []
        turn = point_turn(conv[0]["value"], conv[1]["value"]) if len(conv) == 2 else None
        if turn is None:
            c[f"{kind}_skipped"] += 1
            continue
        c[f"{kind}_questions"] += 1
        by_image.setdefault(d["image"], []).append(turn)
    del data
    stats.update(c)
    t = pa.table(dict(image=list(by_image),
                      turns=[[dict(q=q, a=a) for q, a in v] for v in by_image.values()]))
    write_parquet(t, out)
    print(f"   RoboPoint questions: {dict(c)}, {len(by_image)} images, {time.time() - t0:.0f} s", flush=True)
    return t


def prep_refspatial(paths: Paths, stats: dict):
    """Simulator/metadata.json -> one row per image with its records (up to REFSPATIAL_TURNS
    point questions each). The step-by-step "think" text is not used."""
    import orjson
    out = paths.imagetext / "prep" / "refspatial_qa.parquet"
    if out.exists():
        return pq.read_table(out)
    t0 = time.time()
    data = orjson.loads((paths.raw_imagetext / "robot_extra" / "refspatial" / REFSPATIAL_FILES[0]).read_bytes())
    stats["refspatial_json_rows"] = len(data)
    by_image, c = {}, collections.Counter()
    for d in data:
        ims = d.get("image") or []
        if len(ims) != 1:
            c["skipped_not_one_image"] += 1
            continue
        c["entries"] += 1
        turns = by_image.setdefault(os.path.basename(ims[0]), {})    # one image has several entries
        conv = d.get("conversations") or []
        for h, g in zip(conv[0::2], conv[1::2]):
            turn = point_turn(h["value"], g["value"]) if h["from"] == "human" and g["from"] == "gpt" else None
            if turn is None:
                c["questions_skipped"] += 1
            else:
                turns.setdefault(turn[0], turn[1])
    del data
    for name, turns in by_image.items():
        qs = sorted(turns, key=lambda q: stable_unit(f"refspatial/{name}/{q}"))[:REFSPATIAL_PER_IMAGE]   # a fixed random choice
        c["questions_unique"] += len(turns)
        c["questions_kept"] += len(qs)
        by_image[name] = [[(q, turns[q]) for q in qs[i:i + REFSPATIAL_TURNS]] for i in range(0, len(qs), REFSPATIAL_TURNS)]
    by_image = {k: v for k, v in by_image.items() if v}
    stats.update({f"refspatial_{k}": v for k, v in c.items()})
    t = pa.table(dict(image=list(by_image),
                      records=[[[dict(q=q, a=a) for q, a in r] for r in v] for v in by_image.values()]))
    write_parquet(t, out)
    print(f"   RefSpatial: {dict(c)}, {len(by_image)} images, {time.time() - t0:.0f} s", flush=True)
    return t


# ---------- Near-duplicate images ----------
class Dedup:
    """Hashes kept so far in one source. Two 63-bit hashes within 2 bits of each other agree
    exactly on at least one of 3 bands of 21 bits, so only hashes sharing a band are compared."""
    BANDS = (0, 21, 42)

    def __init__(self, bits: int, per_hash: int = 1):
        self.bits, self.per_hash = bits, per_hash
        self.index = [collections.defaultdict(list) for _ in self.BANDS]
        self.count = collections.Counter()

    def _near(self, h):
        out = set()
        for band, shift in zip(self.index, self.BANDS):
            for g in band.get((h >> shift) & 0x1FFFFF, ()):
                if bin(g ^ h).count("1") <= self.bits:
                    out.add(g)
        return out

    def add(self, h: int) -> bool:
        """True if h is new enough to keep (and remembers it)."""
        near = self._near(h)
        if sum(self.count[g] for g in near) >= self.per_hash:
            return False
        if h not in self.count:
            for band, shift in zip(self.index, self.BANDS):
                band[(h >> shift) & 0x1FFFFF].append(h)
        self.count[h] += 1
        return True


def dedup_from_done(paths: Paths, prefixes, bits, per_hash, done: list[str]) -> Dedup:
    """A Dedup filled with the images of this source's finished shards, in shard order, so a
    resumed run keeps exactly what an uninterrupted one would."""
    dd = Dedup(bits, per_hash)
    for name in done:
        if name.startswith(prefixes):
            t = pq.read_table(paths.imagetext / "records" / f"{name}.parquet", columns=["image_offset", "dhash"])
            seen = {}
            for off, h in zip(t["image_offset"].to_pylist(), t["dhash"].to_pylist()):
                seen.setdefault(off, h)          # several records can share one stored image
            for h in seen.values():
                dd.add(int(h))
    return dd


# ---------- Writing one shard (as p12_build.run_task) ----------
def shard_paths(paths: Paths, name: str):
    o = paths.imagetext
    return o / "images" / f"{name}.tar", o / "records" / f"{name}.parquet", o / "reports" / f"{name}.json"


def shard_done(paths: Paths, name: str) -> bool:
    tar_path, rec_path, rep_path = shard_paths(paths, name)
    if not rep_path.exists():
        return False
    r = json.load(open(rep_path))
    return tar_path.exists() and tar_path.stat().st_size == r["tar_bytes"] and rec_path.exists()


def write_shard(paths: Paths, name: str, source: str, items, dedup: Dedup, t0: float, stats: dict, workers: int):
    """items: [(image_key, jpeg_256, width, height, dhash, [(task, turns)])] in a fixed order."""
    tar_path, rec_path, rep_path = shard_paths(paths, name)
    tmp = scratch_dir(f"p12x-{name}")
    tw = TarWriter(tmp / "images.tar")
    group, _, licence, _, _ = SOURCES[source]
    recs, row = [], 0
    for key, jpeg, w, h, dh, new in items:
        if not dedup.add(dh):
            stats["dropped_near_duplicate"] += 1
            continue
        member = f"{len(tw.names):06d}.jpg"
        tw.add(member, jpeg)
        for task, turns in new:
            recs.append(dict(id=f"{name}/{row:06d}", source=source, group=group, task=task, split="train", licence=licence,
                             turns=[dict(q=q, a=a) for q, a in turns], image_member=member, width=w, height=h,
                             image_key=key, dhash=dh))
            row += 1
            stats[f"records_{task}"] += 1
    where = tw.close()
    rel_tar = str(tar_path.relative_to(paths.root))
    for r in recs:
        r["image_tar"] = rel_tar
        r["image_offset"], r["image_size"] = where[r.pop("image_member")]
    write_parquet(pa.Table.from_pylist(recs, schema=record_schema()), tmp / "records.parquet")
    n_img = len(where)
    report = dict(task=name, source=source, records=len(recs), turns=int(sum(len(r["turns"]) for r in recs)),
                  images=n_img, tar_bytes=(tmp / "images.tar").stat().st_size,
                  kb_per_image=round(sum(s for _, s in where.values()) / max(1, n_img) / 1000, 2),
                  heldout=0, **dict(stats), seconds=round(time.time() - t0, 1), processes=workers)
    atomic_copy(tmp / "images.tar", tar_path)
    atomic_copy(tmp / "records.parquet", rec_path)
    report["seconds_with_copy"] = round(time.time() - t0, 1)
    atomic_write_json(rep_path, report)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{name}: {report['records']} records, {report['turns']} turns, {n_img} images, "
          f"{report['kb_per_image']} KB per image, {report['seconds_with_copy']} s", flush=True)
    return report


def _resize(data):
    try:
        return to_256(data)
    except Exception as e:      # a broken image is counted and skipped, never fatal
        return repr(e)


# ---------- Streamed archives (RoboPoint, RefSpatial) ----------
class Chain(io.RawIOBase):
    """Several files read as one: the parts of a split archive."""

    def __init__(self, files):
        self.files, self.f = list(files), None

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self.f is None:
                if not self.files:
                    return 0
                self.f = open(self.files.pop(0), "rb")
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.f = None


def stream_members(files, wanted, info: dict):
    """(member key, bytes) of every file in a gzip tar stream whose key is in wanted, in archive
    order. A stream that is cut short (one part of a split archive, or a test head) ends at the
    last complete member."""
    stream = io.BufferedReader(Chain(files), buffer_size=1 << 22)
    try:
        with tarfile.open(fileobj=stream, mode="r|gz") as t:
            for m in t:
                if not m.isfile():
                    continue
                info["members"] += 1
                key = wanted(m.name)
                if key is None:
                    info["members_without_questions"] += 1
                    continue
                data = t.extractfile(m).read()     # inside the try: the last member may be cut
                yield key, data
    except (EOFError, tarfile.ReadError, zlib.error, OSError) as e:
        info["stream_ended"] = f"cut short ({type(e).__name__}) after {info['members']} members"
        return
    info["stream_ended"] = "complete"


def build_stream(paths, source, prefix, files, wanted, make, pool, workers, dedup_args, summary):
    """Cut a stream into shards of SHARD images; finished shards are read past, not rebuilt."""
    info = collections.Counter()
    done = []
    shard, items = 0, []
    t0 = time.time()

    def flush(shard, items):
        name = f"{prefix}-{shard:03d}"
        dd = dedup_from_done(paths, (prefix,), *dedup_args, done)
        stats = collections.defaultdict(int)
        built = []
        for (key, _), out in zip(items, pool.map(_resize, [data for _, data in items], chunksize=8)):
            if isinstance(out, str):
                stats["skipped_bad_image"] += 1
                continue
            jpeg, w, h, dh = out
            built.append((key, jpeg, w, h, dh, make(key)))
        rep = write_shard(paths, name, source, built, dd, t0, stats, workers)
        done.append(name)
        summary["shards"].append(name)
        return rep

    for key, data in stream_members(files, wanted, info):
        name = f"{prefix}-{shard:03d}"
        if shard_done(paths, name):
            info["images_in_finished_shards"] += 1
            if info["images_in_finished_shards"] % SHARD == 0:
                if name not in done:
                    done.append(name)
                    summary["shards"].append(name)
                shard += 1
            continue
        items.append((key, data))
        if len(items) == SHARD:
            flush(shard, items)
            shard, items, t0 = shard + 1, [], time.time()
    if items:
        flush(shard, items)
    elif info["images_in_finished_shards"] % SHARD:      # the last, short shard was already done
        name = f"{prefix}-{shard:03d}"
        if name not in done:
            summary["shards"].append(name)
    summary["streams"][prefix] = dict(info)
    print(f"   {prefix}: stream {info.get('stream_ended')}; {info['members']} members", flush=True)


def build_robopoint(paths, pool, workers, summary, stats):
    qa = prep_robopoint(paths, stats)
    turns = dict(zip(qa["image"].to_pylist(), qa["turns"].to_pylist()))
    d = paths.raw_imagetext / "robot_extra" / "robopoint" / "images"
    for kind, n_parts in ROBOPOINT_PARTS.items():
        files = []
        for i in range(n_parts):          # only consecutive parts from 00 continue the stream
            p = d / f"{kind}.tar.gz.part_{i:02d}"
            if not p.exists():
                break
            files.append(p)
        if not files:
            print(f"   robopoint {kind}: no archive parts downloaded; skipped", flush=True)
            continue
        make = lambda key: [("point", [(t["q"], t["a"]) for t in turns[key]])]
        build_stream(paths, "robopoint", {"object_ref": "rpobj", "region_ref": "rpreg"}[kind], files,
                     lambda name: name if name in turns else None, make, pool, workers,
                     (DEDUP_BITS, ROBOPOINT_PER_HASH), summary)


def build_refspatial(paths, pool, workers, summary, stats):
    qa = prep_refspatial(paths, stats)
    recs = dict(zip(qa["image"].to_pylist(), qa["records"].to_pylist()))
    tar = paths.raw_imagetext / "robot_extra" / "refspatial" / REFSPATIAL_FILES[1]
    make = lambda key: [("point", [(t["q"], t["a"]) for t in r]) for r in recs[key]]
    build_stream(paths, "refspatial", "rssim", [tar], lambda name: (os.path.basename(name) if os.path.basename(name) in recs
                                                                     else None), make, pool, workers, (DEDUP_BITS, 1), summary)


# ---------- LIBERO: TFRecord files of tf.train.Example, read without TensorFlow ----------
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    """The (field number, wire type, value) triples of one protobuf message."""
    i, n = 0, len(b)
    while i < n:
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            ln, i = _varint(b, i)
            v, i = b[i:i + ln], i + ln
        elif w == 5:
            v, i = b[i:i + 4], i + 4
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        else:
            raise ValueError(f"protobuf wire type {w}")
        yield f, w, v


def parse_example(b: bytes, keys) -> dict:
    """The named features of one tf.train.Example: bytes lists as lists of bytes, float and int64
    lists as lists of numbers. Features -> map<string, Feature>; Feature is one of BytesList (1),
    FloatList (2) or Int64List (3)."""
    out = {}
    mv = memoryview(b)
    for _, _, feats in _fields(mv):
        for _, _, entry in _fields(feats):
            key = val = None
            for f, _, v in _fields(entry):
                if f == 1:
                    key = bytes(v).decode()
                else:
                    val = v
            if key not in keys or val is None:
                continue
            kind, _, data = next(_fields(val))
            if kind == 1:
                out[key] = [bytes(v) for _, _, v in _fields(data)]
            elif kind == 2:
                vals = []
                for _, w, v in _fields(data):
                    vals += struct.unpack(f"<{len(v) // 4}f", v) if w == 2 else struct.unpack("<f", v)
                out[key] = vals
            else:
                vals = []
                for _, w, v in _fields(data):
                    if w == 2:
                        j = 0
                        while j < len(v):
                            x, j = _varint(v, j)
                            vals.append(x)
                    else:
                        vals.append(v)
                out[key] = vals
    return out


def tfrecords(path):
    """The records of one TFRecord file: 8-byte length, 4-byte CRC, data, 4-byte CRC."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            n = struct.unpack("<Q", head[:8])[0]
            data = f.read(n)
            if len(data) < n:
                raise IOError(f"{path}: record cut short")
            f.read(4)
            yield data


LIBERO_KEYS = {"steps/observation/image", "steps/observation/seg", "episode_metadata/seg_labels",
               "episode_metadata/file_path", "episode_metadata/demo_id"}


def libero_name(label: str) -> str:
    n = re.sub(r"_\d+$", "", label).replace("_", " ").strip().lower()
    return LIBERO_RENAME.get(n, n)


def libero_frame(seg: np.ndarray, labels):
    """Objects (name, box in pixels, visible pixels) and the gripper centre, from one mask."""
    objs, grip = [], None
    for k in np.unique(seg):
        if k >= len(labels):
            continue
        m = seg == k
        n = int(m.sum())
        if labels[k].startswith("PandaGripper"):
            if n >= LIBERO_GRIP_MIN_PX:
                ys, xs = np.nonzero(m)
                grip = (float(xs.mean()) + 0.5, float(ys.mean()) + 0.5)
            continue
        if not LIBERO_OBJECT_LABEL.match(labels[k]) or n < LIBERO_MIN_PX:
            continue
        ys, xs = np.nonzero(m)
        objs.append((libero_name(labels[k]), (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), n))
    return objs, grip


def libero_file(path: str):
    """All records of one TFRecord file (about 15 episodes): [(key, jpeg_256, w, h, dhash, [(task, turns)])]."""
    from PIL import Image
    out, c = [], collections.Counter()
    for raw in tfrecords(path):
        e = parse_example(raw, LIBERO_KEYS)
        labels = e["episode_metadata/seg_labels"][0].decode().split("|")
        ep = f"{e['episode_metadata/file_path'][0].decode()}#{e['episode_metadata/demo_id'][0]}"
        frames, segs = e["steps/observation/image"], e["steps/observation/seg"]
        T = len(frames)
        c["episodes"] += 1
        cache = {}

        def frame(j):
            if j not in cache:
                s = np.asarray(Image.open(io.BytesIO(segs[j])))
                cache[j] = libero_frame(s[..., 0] if s.ndim == 3 else s, labels)
            return cache[j]

        start = int(stable_unit(f"libero/{ep}") * LIBERO_STEP)
        for j in range(start, T, LIBERO_STEP):
            objs, grip = frame(j)
            W, H = Image.open(io.BytesIO(frames[j])).size
            new = []
            names = collections.Counter(n for n, _, _ in objs)
            cands = [(n, b) for n, b, _ in objs if names[n] == 1 and (b[2] - b[0]) * (b[3] - b[1]) < LIBERO_MAX_AREA * W * H]
            cands.sort(key=lambda x: stable_unit(f"libero-box/{ep}/{j}/{x[0]}"))
            chosen = []
            for n, b in cands:
                if all(box_iou(b, cb) < 0.5 for _, cb in chosen):
                    chosen.append((n, b))
                if len(chosen) == 3:
                    break
            if chosen:
                new.append(("box", [(Q_BOX.format(f"the {n}"), fmt_box(*b, W, H)) for n, b in chosen]))
            if grip is not None:
                trace = [frame(j + d)[1] if j + d < T else None for d in LIBERO_TRACE]
                ok = all(p is not None for p in trace) and max(np.hypot(p[0] - grip[0], p[1] - grip[1]) for p in trace) >= LIBERO_MOVE_PX
                if ok and stable_unit(f"libero-kind/{ep}/{j}") < 0.5:
                    new.append(("trace", [(Q_TRACE, fmt_trace(trace, W, H))]))
                else:
                    new.append(("point", [(Q_GRIPPER, fmt_point(*grip, W, H))]))
            if objs and stable_unit(f"libero-objects/{ep}/{j}") < LIBERO_OBJECTS_SHARE:
                left_to_right = [n for n, b, _ in sorted(objs, key=lambda o: (o[1][0] + o[1][2]) / 2)]
                new.append(("objects", [(Q_OBJECTS, ", ".join(left_to_right))]))
            if not new:
                c["frames_without_records"] += 1
                continue
            r = _resize(frames[j])
            if isinstance(r, str):
                c["skipped_bad_image"] += 1
                continue
            jpeg, w, h, dh = r
            out.append((f"{ep}/{j}", jpeg, w, h, dh, new))
            for n, _, _ in objs:
                c[f"name/{n}"] += 1
    return out, dict(c)


def build_libero(paths, pool, workers, summary, stats):
    d = paths.raw_imagetext / "robot_extra" / "libero" / LIBERO_DIR
    files = sorted(d.glob("*.tfrecord-*"))
    if not files:
        print("   libero: no TFRecord files downloaded; skipped", flush=True)
        return
    names = collections.Counter()
    done = []
    for s in range(0, len(files), LIBERO_FILES_PER_SHARD):
        name = f"libero-{s // LIBERO_FILES_PER_SHARD:03d}"
        summary["shards"].append(name)
        if shard_done(paths, name):
            done.append(name)
            continue
        t0 = time.time()
        dd = dedup_from_done(paths, ("libero",), DEDUP_BITS, 1, done)
        st = collections.defaultdict(int)
        items = []
        for out, c in pool.map(libero_file, [str(f) for f in files[s:s + LIBERO_FILES_PER_SHARD]]):
            items += out
            for k, v in c.items():
                if k.startswith("name/"):
                    names[k[5:]] += v
                else:
                    st[k] += v
        write_shard(paths, name, "libero", items, dd, t0, st, workers)
        done.append(name)
    if names:
        summary["libero_object_names_seen"] = dict(names.most_common())


# ---------- The picture sheet ----------
COLOURS = [(255, 40, 40), (40, 220, 40), (60, 120, 255)]


def draw(rec, image, size=384):
    """Every turn's answer on the image: boxes as rectangles, points as rings, traces as lines,
    one colour per turn (red, green, blue)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(image).resize((size, size), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(im)
    g = lambda v: v / 1000 * size
    for k, (q, a) in enumerate(rec["turns"][:3]):
        col = COLOURS[k % 3]
        if rec["task"] == "box" and parse_box(a):
            b = parse_box(a)
            d.rectangle([g(b[0]), g(b[1]), g(b[2]), g(b[3])], outline=col, width=3)
        elif rec["task"] in ("point", "trace"):
            pts = [(g(x), g(y)) for x, y in parse_points(a)]
            if rec["task"] == "trace" and len(pts) > 1:
                d.line(pts, fill=(255, 255, 0), width=3)
            for x, y in pts:
                d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=3)
    return np.asarray(im)


def sheet(paths: Paths, per_source: int = 10, seed: int = 0):
    from imagetext_loader import TarReader
    from PIL import Image
    recs = [pq.read_table(f) for f in sorted((paths.imagetext / "records").glob("*.parquet"))
            if f.name.startswith(("rpobj", "rpreg", "rssim", "libero"))]
    if not recs:
        print("no group-F records to draw", flush=True)
        return None
    t = pa.concat_tables(recs)
    rng = np.random.default_rng(seed)
    src = np.array(t["source"].to_pylist())
    reader = TarReader(paths.root)
    imgs, caps = [], []
    for s in ("robopoint", "refspatial", "libero"):
        idx = np.flatnonzero(src == s)
        for i in rng.choice(idx, min(per_source, len(idx)), replace=False) if len(idx) else []:
            r = {k: t[k][int(i)].as_py() for k in ("task", "turns", "image_tar", "image_offset", "image_size", "id")}
            r["turns"] = [(x["q"], x["a"]) for x in r["turns"]]
            im = np.asarray(Image.open(io.BytesIO(reader.read(r["image_tar"], r["image_offset"], r["image_size"]))).convert("RGB"))
            imgs.append(draw(r, im))
            q, a = r["turns"][0]
            more = f" (+{len(r['turns']) - 1})" if len(r["turns"]) > 1 else ""
            caps.append(f"{s} {r['task']}{more}: {q[:70]}\n{a[:70]}")
    out = paths.checks / "p12_robot_sheet.png"
    contact_sheet(imgs, caps, cols=5, out=out)
    print(f"sheet: {len(imgs)} records -> {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", default="robopoint,refspatial,libero", help="any of robopoint, refspatial, libero")
    ap.add_argument("--workers", type=int, default=n_cpus())
    ap.add_argument("--sheet", action="store_true", help="only draw the picture sheet from finished shards")
    args = ap.parse_args()
    paths = Paths()
    banner("P12 robot extra build", paths)
    if args.sheet:
        sheet(paths)
        return
    checks = Checks("p12_robot_build", paths)
    items = args.items.split(",")
    sum_path = paths.imagetext / "reports" / "robot_extra.json"
    old = json.load(open(sum_path)) if sum_path.exists() else {}
    summary = dict(shards=[], streams={}, prep={})
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for source, fn in (("robopoint", build_robopoint), ("refspatial", build_refspatial), ("libero", build_libero)):
            if source in items:
                fn(paths, pool, args.workers, summary, summary["prep"])
            else:   # keep what an earlier run of the other sources recorded
                summary["shards"] += [s for s in old.get("shards", []) if s.startswith(
                    {"robopoint": ("rpobj", "rpreg"), "refspatial": ("rssim",), "libero": ("libero",)}[source])]
    for k in ("streams", "prep"):
        summary[k] = {**old.get(k, {}), **summary[k]}
    if "libero_object_names_seen" not in summary and "libero_object_names_seen" in old:
        summary["libero_object_names_seen"] = old["libero_object_names_seen"]

    reports = {n: json.load(open(paths.imagetext / "reports" / f"{n}.json")) for n in summary["shards"]
               if (paths.imagetext / "reports" / f"{n}.json").exists()}
    missing = [n for n in summary["shards"] if n not in reports]
    checks.check("every shard has finished", not missing, f"{len(reports)} of {len(summary['shards'])}; missing {missing[:5]}")
    by = collections.defaultdict(collections.Counter)
    for r in reports.values():
        for k in ("records", "turns", "images", "tar_bytes", "dropped_near_duplicate"):
            by[r["source"]][k] += r.get(k, 0)
        for k, v in r.items():
            if k.startswith("records_"):
                by[r["source"]][k] += v
    summary["by_source"] = {s: dict(c) for s, c in by.items()}
    summary["seconds"] = round(time.time() - t0, 1)
    atomic_write_json(sum_path, summary)
    for s, c in sorted(by.items()):
        checks.info(f"{s}: records / questions / images / GB", (c["records"], c["turns"], c["images"], round(c["tar_bytes"] / 1e9, 2)))
        checks.info(f"{s}: near-duplicate images dropped", c["dropped_near_duplicate"])

    # Every answer is on the grid and has the shape its task says.
    bad = []
    for n in reports:
        t = pq.read_table(paths.imagetext / "records" / f"{n}.parquet", columns=["id", "task", "turns"])
        for rid, task, turns in zip(t["id"].to_pylist(), t["task"].to_pylist(), t["turns"].to_pylist()):
            for x in turns:
                a = x["a"]
                if task == "box":
                    b = parse_box(a)
                    ok = b and all(0 <= v <= 1000 for v in b) and b[0] <= b[2] and b[1] <= b[3]
                elif task in ("point", "trace"):
                    p = parse_points(a)
                    ok = p and all(0 <= v <= 1000 for q in p for v in q) and (task == "point" or len(p) == 5)
                    ok = ok and len(p) <= MAX_POINTS
                else:
                    ok = bool(a.strip())
                if not ok or not x["q"].strip():
                    bad.append(f"{rid}: {a[:60]}")
    checks.check("every answer is on the 0-1000 grid with the right number of numbers", not bad, dict(bad=len(bad), examples=bad[:5]))
    out = sheet(paths)
    if out:
        checks.look("p12_robot_sheet.png", "30 random group-F records with their answers drawn: points should sit on the "
                    "named object or free space, boxes on the named object, traces along the gripper's path")
    checks.finish(dict(summary=summary["by_source"]))


if __name__ == "__main__":
    main()
