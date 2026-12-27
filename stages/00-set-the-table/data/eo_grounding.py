# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "huggingface_hub==2.8.0"]
# ///
"""Boxes and points on real robot pictures from EO-Data1.5M, as the set "eo" (group G) of the grounding pool.

PRIVATE ONLY. More than a quarter of the records show AgiBot World frames (CC BY-NC-SA 4.0). The packed set lives on the private data volume, in a folder
of its own (<root>/derived/grounding/eo: images/, records/, manifest.json, PRIVATE.txt), and never goes to Hugging Face or any other public
place. No other set of the pool has files in there, and this packer writes nowhere else.

  python eo_grounding.py heldout --root <root> --to heldout.json                    the hashes of the held-out Bridge box pictures
  python eo_grounding.py pack --out <root> --heldout heldout.json [--src <folder>]  the set (without --src the files are downloaded)

Neither reads OPI_DATA: every folder is an argument. On Modal: stages/02-base-vla/modal/v2_eo_grounding.py does both, on CPUs.

What is taken, from two parts of the set at a pinned commit. The coordinates are pixels of the stored picture; they are written on our 0-1000
grid with the questions of imagetext.py, and the pictures are resized to 256 x 256 (imagetext.to_256).
  boxes   (qa-object_referring_qa) at most MAX_TURNS questions "Where is the <label>? Answer with a box." about a picture. Only from the robots
          of which at most MAX_BOX_ERROR of the boxes looked at were wrong after these filters (BOX_SCORES). A robot nobody looked at is out.
  points  (qa-points_qa) the set's own question without its "in JSON format", and our "Answer with a point." or "Answer with points."

Left out: Bridge, and with it any overlap with the held-out Bridge box questions of the stage-2a gate; simulators; boxes on the robot itself;
labels that fit two boxes of a picture; boxes outside the picture, tiny or huge; pictures from the validation episodes of run v2's robot stores
(eo_val_overlap.csv). Kuka and Language Table are held to CAPPED of the records.

The held-out Bridge box pictures (794) are guarded twice: by the name of the source, and by the picture itself, whatever its source is called.
A record that comes close to one of them stops the pack (HeldoutLeak); nothing is written then.
"""
from __future__ import annotations

import argparse
import collections
import csv
import functools
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from imagetext import A_POINT, A_POINTS, Q_BOX, TarWriter, dhash, fmt_box, fmt_trace, record_schema, stable_unit, to_256  # noqa: E402
from imagetext_loader import POOL_GROUPS, POOL_HOME  # noqa: E402

REPO, REVISION = "IPEC-COMMUNITY/EO-Data1.5M", "c841b20dd2a14b7ff971e03c375e276791f5d211"
PARTS = {"qa-object_referring_qa": "box", "qa-points_qa": "point"}
SET = "eo"
HOME, GROUP = POOL_HOME[SET], POOL_GROUPS[SET]
PRIVATE = ("PRIVATE ONLY. This folder holds AgiBot World frames (CC BY-NC-SA 4.0). It stays on the private data volume: never push it to a public "
           "Hugging Face repository or any other public place.")
LICENCE = "Apache-2.0 (EO-Data1.5M)"
LICENCE_AGIBOT = "Apache-2.0 (EO-Data1.5M); frames CC BY-NC-SA 4.0 (AgiBot World), private only"

# The real robots of the two parts, by the first folder of the row's source. A source that is not here (simulators, new names) is left out.
ROBOTS = {
    "AgiBotWorld-Beta-Franka-LeRobot": "agibot", "FastUMI": "fastumi", "IPEC-Franka": "ipec_franka", "RoboMIND-Train-LeRobot": "robomind",
    "austin_sailor_dataset_converted_externally_to_rlds_0.1.0_lerobot": "austin_sailor", "bc_z_0.1.0_lerobot": "bc_z",
    "berkeley_autolab_ur5_0.1.0_lerobot": "berkeley_autolab_ur5", "berkeley_cable_routing_0.1.0_lerobot": "berkeley_cable_routing",
    "berkeley_fanuc_manipulation_0.1.0_lerobot": "berkeley_fanuc", "berkeley_mvp_converted_externally_to_rlds_0.1.0_lerobot": "berkeley_mvp",
    "berkeley_rpt_converted_externally_to_rlds_0.1.0_lerobot": "berkeley_rpt", "bridge_orig_1.0.0_lerobot": "bridge",
    "cmu_play_fusion_0.1.0_lerobot": "cmu_play_fusion", "dlr_edan_shared_control_converted_externally_to_rlds_0.1.0_lerobot": "dlr_edan",
    "dobbe_0.0.1_lerobot": "dobbe", "droid_1.0.0_lerobot": "droid", "fmb_dataset_1.0.0_lerobot": "fmb",
    "fractal20220817_data_0.1.0_lerobot": "fractal", "furniture_bench_dataset_converted_externally_to_rlds_0.1.0_lerobot": "furniture_bench",
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds_0.1.0_lerobot": "iamlab_cmu_pickup_insert", "jaco_play_0.1.0_lerobot": "jaco_play",
    "kuka_0.1.0_lerobot": "kuka", "language_table_0.1.0_lerobot": "language_table",
    "nyu_door_opening_surprising_effectiveness_0.1.0_lerobot": "nyu_door_opening", "roboturk_0.1.0_lerobot": "roboturk",
    "stanford_hydra_dataset_converted_externally_to_rlds_0.1.0_lerobot": "stanford_hydra", "taco_play_0.1.0_lerobot": "taco_play",
    "toto_0.1.0_lerobot": "toto", "utaustin_mutex_0.1.0_lerobot": "utaustin_mutex",
}
# (wrong, looked at) boxes per robot, by eye on 27 December 2026, of those that keep_boxes keeps: 49 pictures of a first look, and 54 fresh ones
# drawn once the filters were fixed (Language Table: 12 fresh ones alone). A robot without a row here gives no boxes.
BOX_SCORES = {
    "agibot": (2, 62), "language_table": (1, 34), "fmb": (1, 19), "bc_z": (4, 34), "kuka": (13, 89),
    "robomind": (1, 5), "fractal": (4, 18), "bridge": (2, 8), "droid": (8, 26), "furniture_bench": (6, 19),       # over the limit
}
MAX_BOX_ERROR = 0.15
BOX_ROBOTS = frozenset(r for r, (wrong, n) in BOX_SCORES.items() if wrong <= MAX_BOX_ERROR * n) - {"bridge"}
# 10 of 33 AgiBot points were wrong. Without these three robots, 1 of 18 (Fractal, DROID, RoboMIND and three small ones; the others: not looked at).
NO_POINTS = frozenset({"agibot", "bridge", "language_table"})
CAPPED = {"kuka": 0.10, "language_table": 0.10}      # the most of the packed records that may come from them
MAX_TURNS, MAX_POINTS, MAX_LABEL = 5, 8, 80
OVERFLOW, TINY, HUGE = 1.02, 0.02, 0.8               # a box past OVERFLOW x the picture's side: the row's boxes are in another size's pixels
SMALL = 0.01                                         # of the picture's area. Kuka and AgiBot, smaller: 7 of 29 wrong, larger: 4 of 41. Not for
                                                     # Language Table, whose blocks are small and were right
IMAGES_PER_TAR = 10_000

# The rows of the two parts, at REVISION, whose picture comes from a validation episode of run v2's stores: record id, store, episode there. EO-Data
# names no episodes, so the pictures were compared (27 December 2026) with every frame of these stores, validation and training, at 32 x 32: a row is
# here if the nearest frame is a validation one, and near. It holds rows that the filters leave out as well. Make it again for another REVISION, or
# when a store gets other validation episodes.
VAL_OVERLAP = Path(__file__).with_name("eo_val_overlap.csv")

HELDOUT_IMAGES = 794                                 # the pictures of the gate's held-out Bridge box questions
NEAR = 4                                             # hash bits (of 63) within which two pictures count as the same one, as in p12_check.py


class HeldoutLeak(RuntimeError):
    """A record shows a picture of the held-out Bridge box questions, or comes from Bridge."""


# ---------- The three answer formats: ```json, ```xml and ```plaintext ----------
_N = r"-?\d+(?:\.\d+)?"
_FENCE = re.compile(r"^```(json|xml|plaintext)\n(.*?)\n?```$", re.S)
_TAG = re.compile(r"<(\w+)\b([^>]*?)(?:/>|>(.*?)</\1>)", re.S)
_ATTRIBUTE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_LINE_BOX = re.compile(rf"^\s*[\[(]*({_N}),\s*({_N}),\s*({_N}),\s*({_N})[\])]*[\s,:]*(.*)$")
_LINE_POINT = re.compile(rf"^\s*[\[(]*({_N}),\s*({_N})[\])]*[\s,:]*(.*)$")


def _body(answer: str) -> tuple[str, str]:
    if not (m := _FENCE.match(answer.strip())):
        raise ValueError("no fenced answer")
    return m[1], m[2]


def _numbers(v, n: int) -> tuple[float, ...]:
    if len(v) != n:
        raise ValueError(f"{len(v)} numbers, not {n}")
    return tuple(map(float, v))


def parse_boxes(answer: str) -> list[tuple[str, float, float, float, float]]:
    """[(label, x1, y1, x2, y2)] in pixels; ValueError if the answer does not read as boxes (or holds none)."""
    kind, text = _body(answer)
    out = []
    try:
        if kind == "json":
            out = [(str(d.get("label", "")).strip(), *_numbers(d["bbox_2d"], 4)) for d in json.loads(text)]
        elif kind == "xml":
            for m in _TAG.finditer(text):
                at = dict(_ATTRIBUTE.findall(m[2]))
                v = re.findall(_N, at["bbox_2d"]) if "bbox_2d" in at else [at[k] for k in ("x1", "y1", "x2", "y2")]
                out.append((at.get("label", (m[3] or "").strip()), *_numbers(v, 4)))
        else:
            for line in filter(str.strip, text.splitlines()):
                if not (m := _LINE_BOX.match(line)):
                    raise ValueError(f"no box: {line[:60]}")
                out.append((m[5].strip(), *_numbers(m.groups()[:4], 4)))
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"no box: {e!r}") from e
    if not out:
        raise ValueError("no boxes")
    return out


def parse_answer_points(answer: str) -> list[tuple[float, float]]:
    """[(x, y)] in pixels; ValueError if the answer does not read as points (or holds none)."""
    kind, text = _body(answer)
    out = []
    try:
        if kind == "json":
            out = [_numbers(d["point_2d"], 2) for d in json.loads(text)]
        elif kind == "xml":
            for m in _TAG.finditer(text):                        # one tag may hold x1, y1, x2, y2, ...
                at = {k: v for k, v in _ATTRIBUTE.findall(m[2]) if re.fullmatch(r"[xy]\d*", k)}
                out += [_numbers((at["x" + i], at["y" + i]), 2) for i in sorted({k[1:] for k in at}, key=lambda s: int(s or 0))]
        else:
            for line in filter(str.strip, text.splitlines()):
                if not (m := _LINE_POINT.match(line)):
                    raise ValueError(f"no point: {line[:60]}")
                out.append(_numbers(m.groups()[:2], 2))
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"no point: {e!r}") from e
    if not out:
        raise ValueError("no points")
    return out


# ---------- The filters ----------
_ITSELF = re.compile(r"grip|robot|\barms?\b|end.?effector|manipulator|claw|finger", re.I)
_HEDGE = re.compile(r"\s*\((?:possibly|probably|maybe|likely|partially|partly)[^)]*\)|\b(?:possibly|probably|maybe)\b\s*", re.I)
_KUKA_CABLE = re.compile(r"\b(?:cables?|wires?|wiring|cords?|hoses?)\b")          # most of them are the arm's own
_VAGUE = re.compile(r"^(?:another|other|various|several|some|multiple|unidentified|unknown)\b")
_GENERIC = frozenset({"object", "item", "thing", "the", "a", "an", "of", "with", "and"})
# Language Table: its labels often name a wrong shape. These eight blocks were right, and each is there once.
LT_NAMES = frozenset({"red star", "green star", "red circle", "green circle", "blue cube", "blue triangle", "yellow heart", "yellow hexagon"})
_LT_FILLER = re.compile(r"\b(?:small|block|shaped|toy|plastic|wooden|the|a)\b|-")
_FORMAT = re.compile(r"\s*[^.?!\"]*\b(?:json|xml|plain ?text)\b[^.?!\"]*[.?!]?\s*$", re.I)


def robot(source: str) -> str | None:
    """The short name of a row's real robot, from its source or a record's image_key ("<source>#<id>"); None for simulators and unlisted names."""
    return ROBOTS.get(source.split("#")[0].split("/")[0])


def clean_label(label: str) -> str:
    x = re.sub(r"\s+", " ", _HEDGE.sub(" ", label)).strip(" .,").lower()
    return re.sub(r"^(?:the|an?) ", "", x)


def _words(label: str) -> frozenset:
    return frozenset(re.findall(r"\w+", label)) - _GENERIC


def keep_boxes(who: str, boxes, w: int, h: int, why: collections.Counter) -> list[tuple[str, tuple]]:
    """[(label, box)] of one picture's boxes that make a good question; `why` counts the others by reason."""
    if any(b[3] > w * OVERFLOW or b[4] > h * OVERFLOW for b in boxes):
        why["box: a box of the row is far outside the picture"] += len(boxes)
        return []
    labels = [clean_label(b[0]) for b in boxes]
    if who == "language_table":
        labels = [" ".join(_LT_FILLER.sub(" ", x).split()) for x in labels]
    n, words, out = collections.Counter(labels), [_words(x) for x in labels], []
    for i, (label, (_, x1, y1, x2, y2)) in enumerate(zip(labels, boxes)):
        bad = ("no label" if not label else
               "the robot itself" if _ITSELF.search(label) else
               "Kuka's cables" if who == "kuka" and _KUKA_CABLE.search(label) else
               "label twice in the picture" if n[label] > 1 else
               "outside the picture" if x1 < 0 or y1 < 0 or x2 > w or y2 > h else
               "corners the wrong way round" if x2 <= x1 or y2 <= y1 else
               "tiny" if x2 - x1 < TINY * w or y2 - y1 < TINY * h else
               "small" if who != "language_table" and (x2 - x1) * (y2 - y1) < SMALL * w * h else
               "huge" if (x2 - x1) * (y2 - y1) > HUGE * w * h else
               "long label" if len(label) > MAX_LABEL else
               "not one of the eight blocks" if who == "language_table" and label not in LT_NAMES else
               "vague label" if _VAGUE.search(label) or not words[i] else
               # "cup" beside "blue cup": the question has two answers
               "label fits another box too" if any(j != i and words[i] <= words[j] for j in range(len(boxes))) else None)
        if bad:
            why["box: " + bad] += 1
        else:
            out.append((label, (x1, y1, x2, y2)))
    return out


def box_turns(source: str, key: str, answer: str, w: int, h: int, why=None) -> list[tuple[str, str]]:
    """The questions and answers of one row of the box part ([] = the row is left out)."""
    why = collections.Counter() if why is None else why
    who = robot(source)
    if who not in BOX_ROBOTS:
        why[f"box row: robot left out ({who or 'not listed'})"] += 1
        return []
    try:
        boxes = parse_boxes(answer)
    except ValueError:
        why["box row: answer does not read"] += 1
        return []
    kept = keep_boxes(who, boxes, w, h, why)
    if len(kept) > MAX_TURNS:
        at = sorted(random.Random(key).sample(range(len(kept)), MAX_TURNS))
        why["box: over the most a picture gives"] += len(kept) - MAX_TURNS
        kept = [kept[i] for i in at]
    if not kept:
        why["box row: no box left"] += 1
    return [(Q_BOX.format("the " + label), fmt_box(*b, w, h)) for label, b in kept]


def asks_for_one(q: str) -> bool:
    """The question speaks of one point, once ("Which point is on the lid?")."""
    many = (r"\bpoints\b|\b(?:each|every|another) point\b"           # "points", "each point"
            r"|\bpoint (?:to|on|for|at) (?:each|every|all|both)\b"       # "Point to all the objects", "a point on each block"
            r"|\bpoint(?:\s+\S+){0,8}?\s+(?:of|on|in) (?:each|every)\b")  # "a point on the floor of every open box"
    return len(re.findall(r"\bpoint\b", q, re.I)) == 1 and not re.search(many, q, re.I)


def plain_question(q: str) -> str:
    """The set's question without its picture mark and its closing sentence about JSON, XML or plain text."""
    q = " ".join(q.replace("<image>", " ").split())
    while (x := _FORMAT.sub("", q).strip()) != q:
        q = x
    return q


def point_turns(source: str, question: str, answer: str, w: int, h: int, why=None) -> list[tuple[str, str]]:
    """The question and answer of one row of the point part ([] = the row is left out)."""
    why = collections.Counter() if why is None else why
    who, bad = robot(source), None
    if who is None or who in NO_POINTS:
        why[f"point row: robot left out ({who or 'not listed'})"] += 1
        return []
    try:
        p = parse_answer_points(answer)
    except ValueError:
        why["point row: answer does not read"] += 1
        return []
    q = plain_question(question)
    bad = ("no question left" if not q else
           "format named inside the question" if re.search(r"\b(?:json|xml|plain ?text)\b", q, re.I) else
           "too many points" if len(p) > MAX_POINTS else
           "a point outside the picture" if any(not (0 <= x <= w and 0 <= y <= h) for x, y in p) else
           "a point twice" if len(set(p)) < len(p) else
           "several points for a question about one" if len(p) > 1 and asks_for_one(q) else None)
    if bad:
        why["point row: " + bad] += 1
        return []
    return [(f"{q} {A_POINT if len(p) == 1 else A_POINTS}", fmt_trace(p, w, h))]


def capped(rows) -> set:
    """rows: [(id, robot)] -> the ids that stay, so that each robot in CAPPED is at most its share of them. The choice is fixed by the ids."""
    ids = collections.defaultdict(list)
    for i, r in rows:
        ids[r if r in CAPPED else None].append(i)
    free = len(ids.pop(None, ()))
    n = {r: len(v) for r, v in ids.items()}
    while over := [r for r in n if n[r] > CAPPED[r] * (free + sum(n.values())) + 1e-9]:
        for r in over:                                # the others as they are now; fewer of one makes less room for the next, so go round
            n[r] = min(n[r] - 1, int(CAPPED[r] * (free + sum(n.values()) - n[r]) / (1 - CAPPED[r])))
    return {i for i, r in rows if r not in CAPPED} | {i for r, v in ids.items() for i in sorted(v, key=stable_unit)[:n[r]]}


@functools.cache
def val_overlap(path: Path | None = None) -> frozenset:
    """The ids of the rows that show a validation episode of run v2's stores."""
    with open(path or VAL_OVERLAP, newline="") as f:
        return frozenset(r["record"] for r in csv.DictReader(f))


# ---------- The held-out Bridge box pictures ----------
def heldout_from_root(root: Path) -> dict:
    """{"<episode>/<frame>": hash} of the pictures of the gate's held-out Bridge box questions, from the records gate.py reads and the frame
    store. The records' own dhash column is 0 for Bridge, so the hashes are made from the pictures."""
    from PIL import Image

    from imagetext_loader import TarReader
    rec = Path(root) / "derived" / "imagetext"
    f = rec / "records" / "bridge_verified.parquet"
    t = pq.read_table(f if f.exists() else rec / "index.parquet", columns=["source", "task", "split", "image_key", "image_tar", "image_offset", "image_size"],
                      filters=[("source", "=", "bridge"), ("split", "=", "heldout"), ("task", "=", "box")])
    read = TarReader(Path(root)).read
    return {x["image_key"]: dhash(Image.open(io.BytesIO(read(x["image_tar"], x["image_offset"], x["image_size"])))) for x in t.to_pylist()}


def write_heldout(hashes: dict, to: Path):
    Path(to).write_text(json.dumps(dict(what="held-out Bridge box pictures: imagetext.dhash by <episode>/<frame>", images=len(hashes), dhash=hashes), indent=1))


def read_heldout(path: Path, expect: int | None = HELDOUT_IMAGES) -> np.ndarray:
    """The hashes of a file of write_heldout. Refused if there are not `expect` of them, or some are 0 (a record's column, not a picture's hash)."""
    v = list(json.loads(Path(path).read_text())["dhash"].values())
    if not v or (expect is not None and len(v) != expect):
        raise ValueError(f"{path}: {len(v)} held-out Bridge box pictures, not {expect}")
    if not all(v):
        raise ValueError(f"{path}: a hash of 0. Bridge records hold no hash; make the file with `eo_grounding.py heldout`")
    return np.array(v, np.uint64)


def nearest(hashes, held: np.ndarray) -> np.ndarray:
    """For each hash, the fewest bits in which it differs from a held-out one."""
    h = np.asarray(hashes, np.uint64).reshape(-1)
    return np.array([np.bitwise_count(held ^ x).min() for x in h], np.int64)


def guard(sources, hashes, held: np.ndarray) -> int:
    """HeldoutLeak if one of these pictures comes from Bridge or is within NEAR bits of a held-out Bridge box picture; else the closest distance."""
    named = [s for s in sources if "bridge" in s.lower()]
    if named:
        raise HeldoutLeak(f"{len(named)} records come from Bridge, e.g. {named[0]}: its held-out box questions are the stage-2a gate")
    if not len(held):
        raise ValueError("no held-out pictures to compare with")
    d = nearest(hashes, held)
    if len(d) and d.min() <= NEAR:
        at = np.flatnonzero(d <= NEAR)
        raise HeldoutLeak(f"{len(at)} records show a picture of the held-out Bridge box questions (within {NEAR} bits), e.g. from {sources[at[0]]}")
    return int(d.min()) if len(d) else 64


# ---------- Packing ----------
def list_files(src: Path | None) -> list[str]:
    """The Parquet files of the two parts, as "<part>/<file>": of a local copy, or of the pinned commit."""
    if src is not None:
        names = [f"{p}/{f.name}" for p in PARTS for f in sorted((Path(src) / p).glob("*.parquet"))]
    else:
        from huggingface_hub import HfApi
        names = sorted(s.rfilename for s in HfApi().dataset_info(REPO, revision=REVISION).siblings
                       if s.rfilename.split("/")[0] in PARTS and s.rfilename.endswith(".parquet"))
    if missing := [p for p in PARTS if not any(n.startswith(p + "/") for n in names)]:
        raise FileNotFoundError(f"no Parquet files of {', '.join(missing)} in {src or REPO}")
    return names


def read_file(name: str, src: Path | None, work: Path, held: np.ndarray) -> tuple[list[dict], dict]:
    """One file's candidate records, their pictures in work/<name>.jpegs, and the count of what was left out."""
    from PIL import Image
    part, kind = name.split("/")[0], PARTS[name.split("/")[0]]
    if src is None:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=work / "download"))
    else:
        path = Path(src) / name
    out, why, at = [], collections.Counter(), 0
    jpegs = work / (name.replace("/", "-") + ".jpegs")
    f = pq.ParquetFile(path)
    with open(jpegs, "wb") as g:
        for rg in range(f.metadata.num_row_groups):
            for ri, x in enumerate(f.read_row_group(rg, columns=["source", "conversation", "image"]).to_pylist()):
                why[f"rows of {part}"] += 1
                pictures = x["image"] if isinstance(x["image"], list) else [x["image"]]
                if len(pictures) != 1 or len(x["conversation"]) != 2:
                    why[f"{kind} row: not one picture with one question"] += 1
                    continue
                q, a = (c["value"] for c in x["conversation"])
                data, key = pictures[0]["bytes"], f"{Path(name).stem}/{rg}/{ri}"
                w, h = Image.open(io.BytesIO(data)).size
                turns = box_turns(x["source"], key, a, w, h, why) if kind == "box" else point_turns(x["source"], q, a, w, h, why)
                if not turns:
                    continue
                if f"{SET}/{kind}/{key}" in val_overlap():
                    why[f"{kind} row: from a validation episode of run v2"] += 1
                    continue
                jpeg, w, h, dh = to_256(data)
                guard([x["source"]], [dh], held)
                g.write(jpeg)
                out.append(dict(id=f"{SET}/{kind}/{key}", robot=robot(x["source"]), source=x["source"], task=kind, turns=turns, width=w, height=h, dhash=dh,
                                jpegs=str(jpegs), at=at, size=len(jpeg)))
                at += len(jpeg)
    if src is None:
        path.unlink()
    return out, why


def no_repeats(rows: list[dict]) -> tuple[list[dict], int]:
    """The rows without those that ask the same questions about the same picture as an earlier one."""
    seen, out = set(), []
    for r in rows:
        k = (r["dhash"], r["robot"], tuple(r["turns"]))
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out, len(rows) - len(out)


def write_set(rows: list[dict], out: Path, held: np.ndarray, why: dict) -> dict:
    """Write <out>/derived/grounding/eo and return its manifest, which is written last: a folder without one is not whole."""
    closest = guard([r["source"] for r in rows], [r["dhash"] for r in rows], held)
    home = Path(out) / HOME
    if (home / "manifest.json").exists():
        raise FileExistsError(f"{home} holds a packed set already. Remove that folder first to pack it again")
    shutil.rmtree(home, ignore_errors=True)
    for d in ("images", "records"):
        (home / d).mkdir(parents=True)
    (home / "PRIVATE.txt").write_text(PRIVATE + "\n")
    rows = sorted(rows, key=lambda r: stable_unit(r["id"]))            # any one shard is a fair sample
    for k in range(0, len(rows), IMAGES_PER_TAR):
        part, name = rows[k:k + IMAGES_PER_TAR], f"{SET}-{k // IMAGES_PER_TAR:03d}"
        tar = TarWriter(home / "images" / f"{name}.tar")
        for j, r in enumerate(part):
            with open(r["jpegs"], "rb") as f:
                f.seek(r["at"])
                tar.add(f"{j:05d}.jpg", f.read(r["size"]))
        where = tar.close()
        recs = [dict(id=r["id"], source=SET, group=GROUP, task=r["task"], split="train", licence=LICENCE_AGIBOT if r["robot"] == "agibot" else LICENCE,
                     turns=[dict(q=q, a=a) for q, a in r["turns"]], image_tar=f"{HOME}/images/{name}.tar", image_offset=where[f"{j:05d}.jpg"][0],
                     image_size=where[f"{j:05d}.jpg"][1], width=r["width"], height=r["height"], image_key=f"{r['source']}#{r['id']}", dhash=r["dhash"])
                for j, r in enumerate(part)]
        pq.write_table(pa.Table.from_pylist(recs, schema=record_schema()), home / "records" / f"{name}.parquet")
    by = collections.defaultdict(lambda: dict(box=0, point=0, box_turns=0))
    for r in rows:
        by[r["robot"]][r["task"]] += 1
        by[r["robot"]]["box_turns"] += len(r["turns"]) * (r["task"] == "box")
    manifest = dict(
        set=SET, group=GROUP, private=True, notice=PRIVATE, repo=REPO, revision=REVISION, records=len(rows), turns=sum(len(r["turns"]) for r in rows),
        robots={r: dict(v, share=round((v["box"] + v["point"]) / len(rows), 4)) for r, v in sorted(by.items(), key=lambda x: -x[1]["box"] - x[1]["point"])},
        box_error={r: dict(wrong=BOX_SCORES[r][0], looked_at=BOX_SCORES[r][1]) for r in sorted(BOX_ROBOTS)},
        heldout_bridge_box=dict(images=len(held), refused_within_bits=NEAR, closest_bits=closest), left_out=dict(sorted(why.items())))
    (home / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def pack(out: Path, held: np.ndarray, src: Path | None = None, work: Path | None = None, workers: int = 8, names=None) -> dict:
    """The whole job: read, filter, cap, write <out>/derived/grounding/eo, check it. held: read_heldout(...). Returns the manifest."""
    if (Path(out) / HOME / "manifest.json").exists():
        raise FileExistsError(f"{Path(out) / HOME} holds a packed set already. Remove that folder first to pack it again")
    names = list_files(src) if names is None else names
    tmp = Path(tempfile.mkdtemp(prefix="opi-eo-", dir=work))
    try:
        jobs = [(n, src, tmp, held) for n in names]
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                got = list(ex.map(read_file, *zip(*jobs)))
        else:
            got = [read_file(*j) for j in jobs]
        why = collections.Counter()
        for _, x in got:
            why.update(x)
        rows, why["record: the same questions about the same picture"] = no_repeats([r for x, _ in got for r in x])
        stay = capped([(r["id"], r["robot"]) for r in rows])
        why["record: over the cap of its robot"] = len(rows) - len(stay)
        rows = [r for r in rows if r["id"] in stay]
        if not rows:
            raise ValueError("no record is left")
        m = write_set(rows, out, held, why)
        check(out)
        return m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check(root: Path, pictures: int = 500) -> int:
    """Read the packed set back through the training loader: every record's text, and `pictures` random pictures. Returns the records."""
    from imagetext_loader import ImageTextRecords
    form = {"box": re.compile(r"\[(\d+), (\d+), (\d+), (\d+)\]"), "point": re.compile(r"\(\d+, \d+\)(, \(\d+, \d+\))*")}
    ids, robots, rng = set(), collections.Counter(), np.random.default_rng(0)
    for f in sorted((Path(root) / HOME / "records").glob(f"{SET}-*.parquet")):
        t = pq.read_table(f)
        if t.schema != record_schema():
            raise ValueError(f"{f.name}: not the record format of imagetext.py")
        robots.update(robot(k) for k in t["image_key"].to_pylist())
        ids.update(t["id"].to_pylist())
        r = ImageTextRecords("train", root=root, index=f)
        if len(r) != len(t) or set(r.source) != {SET} or set(r.group) != {GROUP}:
            raise ValueError(f"{f.name}: records of another set, group or split")
        for task, turns in zip(r.task, r.turns.to_pylist()):
            for x in turns:
                if not form[task].fullmatch(x["a"]) or any(int(v) > 1000 for v in re.findall(r"\d+", x["a"])):
                    raise ValueError(f"{f.name}: not on the 0-1000 grid: {x['a']}")
        for i in rng.choice(len(r), min(len(r), max(1, pictures * len(r) // 100_000)), replace=False):
            if r[int(i)]["image"].shape != (256, 256, 3):
                raise ValueError(f"{f.name}: a picture that is not 256 x 256")
    n = sum(robots.values())
    if len(ids) != n or robots["bridge"] or robots[None]:
        raise ValueError("an id twice, a Bridge record, or a robot that is not listed")
    if ids & val_overlap():
        raise ValueError("a record from a validation episode of run v2")
    if over := [k for k, s in CAPPED.items() if robots[k] > s * n + 1e-9]:
        raise ValueError(f"over the cap: {over}")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("heldout", help="write the hashes of the held-out Bridge box pictures")
    p.add_argument("--root", type=Path, required=True, help="a data root with derived/imagetext and datasets/bridge_jpeg")
    p.add_argument("--to", type=Path, required=True)
    p = sub.add_parser("pack", help="pack the set (private only)")
    p.add_argument("--out", type=Path, required=True, help=f"the data root to write to; only {HOME} in it is touched")
    p.add_argument("--heldout", type=Path, required=True, help="the file that `heldout` writes")
    p.add_argument("--src", type=Path, default=None, help="a local copy of the two parts (default: download the pinned commit)")
    p.add_argument("--work", type=Path, default=None, help="where the unfinished files go (default: the system's temporary folder)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    if a.do == "heldout":
        got = heldout_from_root(a.root)
        write_heldout(got, a.to)
        read_heldout(a.to)
        print(f"{len(got)} held-out Bridge box pictures -> {a.to}")
        return
    m = pack(a.out, read_heldout(a.heldout), a.src, a.work, a.workers)
    print(json.dumps({k: m[k] for k in ("records", "turns", "robots", "heldout_bridge_box", "left_out")}, indent=1))
    print(PRIVATE)


if __name__ == "__main__":
    main()
