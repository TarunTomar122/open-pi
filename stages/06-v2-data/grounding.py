# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""The v2 stage-2a grounding pool: one record format for six image-text sets (GROUNDING.md).

This module holds everything that is not Modal: the sources and their licences, the text format of
points, boxes and traces, the image transform, one converter per source, the shard writer, the
leak scan and the loader. modal_grounding.py runs the converters on Modal and pushes the shards to
Hugging Face; test_grounding.py tests the converters and the loader.

The record format is v1's image-text record (stages/00-set-the-table/data/imagetext.py), so the
v1 loader's ideas carry over unchanged, plus one column:
  id, source, group, task, split, licence, turns [{q, a}], image_tar, image_offset, image_size,
  width, height, image_key, dhash      as in v1
  image_sha1    the first 63 bits of the stored JPEG's SHA-1, as an integer, for exact duplicates
                across shards (an integer, not hex text: about 3 in 100,000 hex digests match one of
                the private leak patterns by chance, and string columns are leak-scanned)

Images. Every image is resized to 256 x 256 (plain resize, bicubic, no crop, no padding) and stored
as JPEG at quality 90 with full colour resolution, as v1 does. 256 x 256 is SigLIP 2's input size in
vla.py (google/siglip2-large-patch16-256): a 16 x 16 grid of 256 patches per frame. Open Images
photos are first turned upright by the Rotation column of their metadata, because the narratives'
mouse traces refer to the upright image.

Text format (v1's). Coordinates are integers on a 0-1000 grid over the image, (0, 0) top-left,
x to the right, y down: a point "(x, y)", a box "[x1, y1, x2, y2]", a trace "(x, y), (x, y), ...".
Sources that give fractions of the image (RoboPoint, RefSpatial) are multiplied by 1000; MolmoAct
writes its traces on a 0-256 grid of the resized frame (checked by eye: the first point sits on the
gripper), so x_grid = round(1000 * x / 256); GQA boxes are pixels of the image size its scene graph
lists.

Shards. One unit of work writes one or more shards; a shard is
  derived/grounding/images/<shard>.tar        the JPEGs
  derived/grounding/records/<shard>.parquet   the records
  derived/grounding/attribution/<shard>.parquet   per-image licence and author (Open Images only)
  derived/grounding/reports/<shard>.json      counts; written last, so it marks the shard done
paths relative to the data root, like v1's derived/imagetext/.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import io
import json
import os
import re
import tarfile
from pathlib import Path

BASE = "derived/grounding"


def _hf_user() -> str:
    """The Hugging Face account that holds the pool: $OPI_HF_USER, else the account the HF token
    belongs to ($HF_TOKEN, or ~/.config/open-pi/hf_token as hf_backup.py reads it). The name is not
    written in the code, as no user names go into the repository."""
    user = os.environ.get("OPI_HF_USER", "").strip()
    if user:
        return user
    try:
        from huggingface_hub import HfApi
        token = os.environ.get("HF_TOKEN") or Path("~/.config/open-pi/hf_token").expanduser().read_text().strip()
        return HfApi(token=token).whoami()["name"]
    except Exception:                    # no token or no network: only the offline tests run then
        return "OPI_HF_USER-unset"


HF_USER = _hf_user()
REPO_PUBLIC = f"{HF_USER}/open-pi-grounding"           # sources whose images may be redistributed openly
REPO_WEB = f"{HF_USER}/open-pi-grounding-web"          # web photos: private, as v1's imagetext-web

# Pinned inputs (read from the Hub API and the hosts on 23 December 2026).
ROBOPOINT = ("wentao-yuan/robopoint-data", "7b06a4831afe7d5d46f19db0f0042ab4f58388e8")
REFSPATIAL = ("JingkunAn/RefSpatial", "519a6fd43aee2d0ed1366776e50f9456d212f94f")
ROBO2VLM = ("keplerccc/Robo2VLM-1", "ff6a1d556da21d94c149b1a231875df4c387e6f0")
MOLMOACT = ("allenai/MolmoAct-Pretraining-Mixture", "38194bd4338baeebe1e7470de5a96d69f98e31b9")
GQA_QUESTIONS = ("lmms-lab/GQA", "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8")   # the official balanced questions as Parquet
GQA_SCENES = "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip"
LN_OI = "https://storage.googleapis.com/localized-narratives/annotations/open_images_train_v6_localized_narratives-{:05d}-of-00010.jsonl"
OI_META = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
OI_IMAGE = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"

# source -> group (v1's meaning: C spatial, D VQA, E captions, F robot and simulated scenes),
# repository, annotation licence, image licence, where it was read
SOURCES = {
    "robopoint": dict(group="F", repo=REPO_PUBLIC, licence="Apache-2.0",
                      images="synthetic renders of procedural indoor scenes (Apache-2.0)",
                      where="huggingface.co/datasets/wentao-yuan/robopoint-data (card)"),
    "molmoact": dict(group="F", repo=REPO_PUBLIC, licence="CC BY 4.0",
                     images="Open X-Embodiment frames: RT-1, Bridge, BC-Z (CC BY 4.0)",
                     where="huggingface.co/datasets/allenai/MolmoAct-Pretraining-Mixture (card)"),
    "robo2vlm": dict(group="F", repo=REPO_PUBLIC, licence="Apache-2.0",
                     images="Open X-Embodiment frames (CC BY 4.0 umbrella), released by Robo2VLM under Apache-2.0",
                     where="huggingface.co/datasets/keplerccc/Robo2VLM-1 (card)"),
    "gqa": dict(group="D", repo=REPO_WEB, licence="CC BY 4.0",
                images="Visual Genome photos from Flickr (CC BY 4.0 per Visual Genome)",
                where="cs.stanford.edu/people/dorarad/gqa/download.html"),
    "refspatial2d": dict(group="C", repo=REPO_WEB, licence="Apache-2.0",
                         images="Open Images photos from Flickr (CC BY 2.0 per image, as listed)",
                         where="huggingface.co/datasets/JingkunAn/RefSpatial (card)"),
    "ln_oi": dict(group="E", repo=REPO_WEB, licence="CC BY 4.0",
                  images="Open Images photos from Flickr (CC BY 2.0 per image, as listed)",
                  where="google.github.io/localized-narratives; storage.googleapis.com/openimages/web/factsfigures.html"),
}

SIZE = 256
JPEG_QUALITY, JPEG_SUBSAMPLING = 90, 0     # v1's frame store settings (common.py)
MIN_SIDE = 32                              # smaller originals are dropped as broken
MIN_STD = 2.0                              # a blank or single-colour image is dropped
MAX_POINTS = 8
MAX_TURNS = 6                              # question-answer turns per record at most
HELDOUT = 0.005                            # share of images held out (by a hash of the image key)

# ---------------------------------------------------------------- text format


def _grid(v: float, size: float) -> int:
    return int(min(1000, max(0, round(1000 * v / size))))


def fmt_point(x, y, w=1.0, h=1.0) -> str:
    return f"({_grid(x, w)}, {_grid(y, h)})"


def fmt_box(x1, y1, x2, y2, w=1.0, h=1.0) -> str:
    return f"[{_grid(x1, w)}, {_grid(y1, h)}, {_grid(x2, w)}, {_grid(y2, h)}]"


def fmt_points(points, w=1.0, h=1.0) -> str:
    return ", ".join(fmt_point(x, y, w, h) for x, y in points)


_INT = re.compile(r"-?\d+")


def parse_points(text: str):
    v = [int(s) for s in _INT.findall(text)]
    return [(v[i], v[i + 1]) for i in range(0, len(v) - 1, 2)]


def parse_box(text: str):
    v = [int(s) for s in _INT.findall(text)[:4]]
    return tuple(v) if len(v) == 4 else None


def stable_unit(key: str) -> float:
    """A fixed pseudo-random number in [0, 1) for a key, the same on every machine and run."""
    return int(hashlib.sha1(key.encode()).hexdigest()[:12], 16) / float(1 << 48)


def split_of(source: str, key: str) -> str:
    return "heldout" if stable_unit(f"{source}/{key}") < HELDOUT else "train"


# ---------------------------------------------------------------- the image transform


def to_256(data: bytes, rotate: float = 0.0):
    """Decode, turn upright (rotate: degrees counter-clockwise, Open Images' Rotation column),
    resize to 256 x 256 and encode as JPEG. Returns (jpeg, width, height, dhash, sha1) with the
    upright original size, or a string saying why the image was dropped."""
    import numpy as np
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        w, h = im.size
        if min(w, h) < MIN_SIDE:
            return "too_small"
        if im.format == "JPEG":
            im.draft("RGB", (SIZE, SIZE))      # decode at a reduced scale where the JPEG allows (never below 256)
        im = im.convert("RGB")
        if rotate % 360:
            im = im.rotate(rotate, expand=True)
            if round(rotate) % 180:
                w, h = h, w
        if im.size != (SIZE, SIZE):
            im = im.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        a = np.asarray(im)
        if float(a.std()) < MIN_STD:
            return "blank"
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)
        jpeg = buf.getvalue()
        return jpeg, w, h, dhash(im), sha63(jpeg)
    except Exception as e:                     # a broken image is counted and skipped, never fatal
        return f"broken:{type(e).__name__}"


def sha63(data: bytes) -> int:
    return int.from_bytes(hashlib.sha1(data).digest()[:8], "big") & ((1 << 63) - 1)


def dhash(im) -> int:
    """64-bit difference hash (v1's): 9 x 8 grey thumbnail, one bit per horizontal neighbour pair."""
    import numpy as np
    from PIL import Image
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0]) & ((1 << 63) - 1)


def process_item(item):
    """For a process pool: (key, bytes, rotate) -> (key, to_256 result)."""
    key, data, rotate = item
    return key, to_256(data, rotate)


# ---------------------------------------------------------------- near duplicates


class Dedup:
    """v1's banded near-duplicate index (p12_robot_build.py): two 63-bit hashes within 2 bits agree
    exactly on at least one of 3 bands of 21 bits, so only hashes sharing a band are compared.
    find(h) gives the first kept hash near h, or None (and keeps h)."""
    BANDS = (0, 21, 42)

    def __init__(self, bits: int = 2):
        self.bits = bits
        self.index = [collections.defaultdict(list) for _ in self.BANDS]

    def find(self, h: int):
        for band, shift in zip(self.index, self.BANDS):
            for g in band.get((h >> shift) & 0x1FFFFF, ()):
                if bin(g ^ h).count("1") <= self.bits:
                    return g
        for band, shift in zip(self.index, self.BANDS):
            band[(h >> shift) & 0x1FFFFF].append(h)
        return None


# How duplicates are found per source in the final pass (finalize). "sha1": identical JPEGs only;
# a repeat's records are re-pointed to the first copy, which is always right. "dhash": also
# near-identical photos (hashes within 2 bits); a near repeat may be a slightly different crop, so
# its records are dropped, never re-pointed. The robot sets use "sha1": frames from a fixed camera
# look alike on a 9 x 8 thumbnail across episodes (MolmoAct's first full pass matched 41% of its
# frames that way), and RoboPoint and Robo2VLM draw marks on otherwise identical images.
DEDUP_MODE = {"robopoint": "sha1", "robo2vlm": "sha1", "molmoact": "sha1", "gqa": "dhash",
              "refspatial2d": "dhash", "ln_oi": "dhash"}


# ---------------------------------------------------------------- converters, one per source
# Each returns, for one image, a list of (task, [(q, a), ...]) records, or [] to skip it.

_FORMAT = re.compile(r"\s*Your answer should be formatted.*$", re.S)
_UNIT_PT = re.compile(r"\(\s*(-?\d*\.\d+|-?[01])\s*,\s*(-?\d*\.\d+|-?[01])\s*\)")


def unit_points(text: str):
    """Points given as fractions of the image, "[(0.461, 0.527), ...]", on our grid, duplicates
    dropped, at most MAX_POINTS; None if there are none or any is off the image (v1's rule)."""
    pts = [(float(a), float(b)) for a, b in _UNIT_PT.findall(text)]
    if not pts or any(not (-0.01 <= v <= 1.01) for p in pts for v in p):
        return None
    out = []
    for x, y in pts:
        s = fmt_point(x, y)
        if s not in out:
            out.append(s)
    return out[:MAX_POINTS]


def point_question(q: str, n_points: int):
    """A RoboPoint or RefSpatial question with its own format sentence replaced by ours (v1's)."""
    q = q.replace("<image>", " ")
    if "Your answer should be formatted" not in q:
        return None
    q = " ".join(_FORMAT.sub("", q).split())
    q = re.sub(r"\b(a|the) the\b", "the", q)
    q = q.replace("_", " ")
    return f"{q} {'Answer with a point.' if n_points == 1 else 'Answer with points.'}"


def point_turn(q_raw: str, a_raw: str):
    pts = unit_points(a_raw)
    if not pts:
        return None
    q = point_question(q_raw, len(pts))
    return (q, ", ".join(pts)) if q else None


# RoboPoint: object_ref and region_ref (synthetic scenes); the questions about one image share a record.
ROBOPOINT_KINDS = ("object_ref", "region_ref")


def robopoint_prep(rows) -> dict:
    """robopoint_1432k.json rows -> {image path in the archive: [(q, a), ...]}."""
    by_image = {}
    for d in rows:
        kind = d["id"].split("/", 1)[0]
        if kind not in ROBOPOINT_KINDS:
            continue
        conv = d.get("conversations") or []
        turn = point_turn(conv[0]["value"], conv[1]["value"]) if len(conv) == 2 else None
        if turn is not None:
            by_image.setdefault(d["image"], []).append(turn)
    return by_image


def chunk_turns(task, turns, n=MAX_TURNS):
    return [(task, turns[i:i + n]) for i in range(0, len(turns), n)]


# MolmoAct: the auxiliary trace set, "The task is X. What is the trajectory that the end effector
# should take?" -> "The trajectory of the end effector is [[x, y], ...]" on a 0-256 grid.
MOLMO_Q = re.compile(r"^The task is (.*)\. What is the trajectory that the end effector should take\?$", re.S)
MOLMO_A = re.compile(r"\[\s*\[.*\]\s*\]", re.S)
MOLMO_GRID = 256
Q_TRACE_TASK = "The task is {}. Where should the end effector go? Answer with {} points in order."


def molmoact_turn(q: str, a: str):
    m = MOLMO_Q.match(q.strip())
    t = MOLMO_A.search(a)
    if not m or not t:
        return None
    task = " ".join(m.group(1).split())
    if len(task) < 3:                       # "The task is ." carries no instruction
        return None
    try:
        pts = json.loads(t.group(0))
    except ValueError:
        return None
    if len(pts) < 2 or any(len(p) != 2 or not (0 <= p[0] <= MOLMO_GRID and 0 <= p[1] <= MOLMO_GRID) for p in pts):
        return None
    pts = pts[:MAX_POINTS]
    return Q_TRACE_TASK.format(task, len(pts)), fmt_points(pts, MOLMO_GRID, MOLMO_GRID)


# Robo2VLM: multiple choice, written with letters, as RefSpatial's own choice questions are.
LETTERS = "ABCDEFGH"


def robo2vlm_turn(question: str, choices: str, correct: int):
    try:
        opts = ast.literal_eval(choices)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(opts, (list, tuple)) or not 2 <= len(opts) <= len(LETTERS) or not 0 <= int(correct) < len(opts):
        return None
    opts = [" ".join(str(o).split()) for o in opts]
    listed = " ".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(opts))
    q = f"{' '.join(question.split())}\nOptions: {listed}\nAnswer with one of the options."
    return q, f"({LETTERS[int(correct)]}) {opts[int(correct)]}"


# RefSpatial, the 2D part (Open Images photos): choice_qa.json and reasoning_template_qa.json.
# Coordinates in the text are fractions; we write them on the grid. Questions about metric
# distance or depth (estimated by a monocular depth model) are dropped. Each image keeps a fixed
# random REFSPATIAL2D_TURNS turns: one point question, then other kinds (relations, choices), never
# two turns with the same answer.
REFSPATIAL2D_TURNS = 2
_METRIC = re.compile(r"\b(centimet|met(er|re)s?\b|depth value|inches|feet)", re.I)
_PAIR = re.compile(r"\[?\(\s*(\d*\.\d+|[01])\s*,\s*(\d*\.\d+|[01])\s*\)\]?")


def _grid_pairs(text: str) -> str | None:
    bad = []

    def sub(m):
        x, y = float(m.group(1)), float(m.group(2))
        if not (0 <= x <= 1.0 and 0 <= y <= 1.0):
            bad.append(1)
        return fmt_point(x, y)
    out = _PAIR.sub(sub, text)
    return None if bad else out


def refspatial2d_turn(q: str, a: str):
    q, a = q.replace("<image>", " ").strip(), a.strip()
    if _METRIC.search(q) or _METRIC.search(a):
        return None
    if "Your answer should be formatted" in q:
        return point_turn(q, a)
    q, a = _grid_pairs(" ".join(q.split())), _grid_pairs(" ".join(a.split()))
    if not q or not a:
        return None
    if _POINTS_ONLY.fullmatch(a) and not q.endswith(("Answer with a point.", "Answer with points.")):
        q += " Answer with a point." if a.count("(") == 1 else " Answer with points."
    return q, a


_POINTS_ONLY = re.compile(r"\(\d+, \d+\)(, \(\d+, \d+\))*")


def refspatial2d_prep(rows_list) -> dict:
    """The two QA files' rows -> {image file name: [(q, a), ...]} (kept turns only)."""
    by_image = {}
    for rows in rows_list:
        for d in rows:
            ims = d.get("image") or []
            if len(ims) != 1:
                continue
            turns = by_image.setdefault(os.path.basename(ims[0]), {})
            conv = d.get("conversations") or []
            for h, g in zip(conv[0::2], conv[1::2]):
                if h.get("from") != "human" or g.get("from") != "gpt":
                    continue
                t = refspatial2d_turn(h["value"], g["value"])
                if t:
                    turns.setdefault(t[0], t[1])
    out = {}
    for name, turns in by_image.items():
        items = [(q, turns[q]) for q in sorted(turns, key=lambda q: stable_unit(f"refspatial2d/{name}/{q}"))]
        pts = [t for t in items if _POINTS_ONLY.fullmatch(t[1])]
        rest = [t for t in items if not _POINTS_ONLY.fullmatch(t[1])]
        chosen = pts[:1]                         # one point question, then other kinds first
        for t in rest + pts[1:]:
            if len(chosen) >= REFSPATIAL2D_TURNS:
                break
            if t[1] not in {a for _, a in chosen}:
                chosen.append(t)
        if chosen:
            out[name] = chosen
    return out


# GQA: balanced questions with short answers, plus box questions for the objects the questions
# name, from the scene graphs (only objects whose name is unique in the image, covering 0.25% to
# 80% of it).
Q_BOX = "Where is the {}? Answer with a box."
Q_VQA_SUFFIX = " Answer with a word or a short phrase."
GQA_BOXES_PER_IMAGE = 4
GQA_BOXES_PER_RECORD = 2


def gqa_records(image_id: str, questions: list, scene: dict | None, real_size=None):
    """questions: [(question, answer, [object ids the question names])]; scene: the image's scene
    graph or None. real_size: the image's real (w, h), to check the scene graph's size against."""
    qa = [(" ".join(q.split()) + Q_VQA_SUFFIX, a.strip()) for q, a, _ in questions if q and a]
    boxes = []
    if scene:
        W, H = scene["width"], scene["height"]
        ok = real_size is None or abs(real_size[0] / real_size[1] - W / H) <= 0.02 * (W / H)
        objs = scene.get("objects", {})
        names = collections.Counter(o["name"] for o in objs.values())
        seen = set()
        for _, _, ids in questions:
            for oid in ids:
                o = objs.get(oid)
                if not ok or o is None or oid in seen or names[o["name"]] != 1:
                    continue
                area = o["w"] * o["h"] / (W * H)
                if not 0.0025 <= area <= 0.8 or min(o["w"], o["h"]) < 4:
                    continue
                seen.add(oid)
                boxes.append((Q_BOX.format(o["name"]), fmt_box(o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"], W, H)))
        boxes = boxes[:GQA_BOXES_PER_IMAGE]
    per = MAX_TURNS - GQA_BOXES_PER_RECORD
    qchunks = [qa[i:i + per] for i in range(0, len(qa), per)]
    bchunks = [boxes[i:i + GQA_BOXES_PER_RECORD] for i in range(0, len(boxes), GQA_BOXES_PER_RECORD)]
    recs = []
    for k in range(max(len(qchunks), len(bchunks))):
        q = qchunks[k] if k < len(qchunks) else []
        b = bchunks[k] if k < len(bchunks) else []
        recs.append(("vqa+box" if q and b else "vqa" if q else "box", q + b))
    return recs


def gqa_prep(rows, scenes: dict) -> dict:
    """Balanced question rows (lmms-lab/GQA's *_balanced_instructions: imageId, question, answer,
    annotations {'question': [{'objectId': token, 'value': object id}], ...}, a struct or its literal)
    and the scene graphs -> {image id: (questions, scene graph)}. The scene graph's size is checked
    against the real image later (gqa_records' real_size)."""
    by_image = collections.defaultdict(list)
    for q in rows:
        ann = q.get("annotations") or {}
        if isinstance(ann, str):                 # a Python literal in some copies, a struct in the Parquet
            try:
                ann = ast.literal_eval(ann)
            except (ValueError, SyntaxError):
                ann = {}
        ids = [a["value"] for part in ("question", "answer") for a in (ann.get(part) or []) if isinstance(a, dict)]
        by_image[q["imageId"]].append((q["question"], q["answer"], list(dict.fromkeys(ids))))
    return {k: (v, scenes.get(k)) for k, v in by_image.items()}


# Localized Narratives on Open Images: the narrative as a caption, and up to 3 points: for a
# content word, the median of the mouse trace while it was spoken, kept only when the trace stays
# within a small area then (the annotator was hovering on something).
Q_CAPTION = "Describe the image in detail."
Q_POINT = "Point to the {}. Answer with a point."
LN_POINTS = 3
LN_PAD_S = 0.2           # the word's time window, widened by this on each side
LN_MIN_TRACE = 3         # trace samples needed in the window
LN_MAX_SPREAD = 0.08     # standard deviation of x and of y in the window, as a fraction of the image
LN_STOP = set("""
a an the this that these those there here it its they them their he she his her him we us our you your i me my
is are was were be been being am do does did have has had can could will would should may might must shall
and or but nor so yet of in on at to from by with without for about above below under over into onto upon off
out up down near beside besides behind between among around through across along against toward towards inside
outside within beyond after before during while also just very too some any many much more most few several all
both each every other another such same than then which who whom whose what where when why how not no yes one
two three four five six seven eight nine ten image images picture pictures photo photos photograph view scene
left right top bottom side sides middle center centre corner front back background foreground part parts area
see seen look looks looking visible appear appears appearing like little big small large tall short long wide
white black red blue green yellow brown orange pink purple grey gray violet golden silver dark light colorful
something thing things kind type lot lots bit full partially truncated edge object objects person people
""".split())


def _content_word(utterance: str):
    words = re.findall(r"[A-Za-z]+", utterance)
    if not words:
        return None
    w = words[-1].lower()
    if len(w) < 3 or w in LN_STOP or w.endswith(("ing", "ly", "ed")):
        return None
    return w


def ln_points(narrative: dict):
    """[(word, x, y)] (fractions of the image) for up to LN_POINTS content words of one narrative."""
    import numpy as np
    pts = [(p["t"], p["x"], p["y"]) for tr in (narrative.get("traces") or []) for p in tr]
    if not pts:
        return []
    arr = np.array(pts, dtype=np.float64)
    words = [(_content_word(s["utterance"]), s["start_time"], s["end_time"]) for s in narrative.get("timed_caption") or []]
    counts = collections.Counter(w for w, _, _ in words if w)
    out, used = [], set()
    for w, t0, t1 in words:
        if not w or counts[w] > 1 or w in used:
            continue
        m = (arr[:, 0] >= t0 - LN_PAD_S) & (arr[:, 0] <= t1 + LN_PAD_S)
        if m.sum() < LN_MIN_TRACE:
            continue
        xy = arr[m, 1:]
        if xy.std(axis=0).max() > LN_MAX_SPREAD:
            continue
        x, y = np.median(xy, axis=0)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            continue
        used.add(w)
        out.append((w, float(x), float(y)))
        if len(out) == LN_POINTS:
            break
    return out


def ln_records(narrative: dict):
    cap = " ".join((narrative.get("caption") or "").split())
    recs = []
    if len(cap) >= 20:
        recs.append(("caption", [(Q_CAPTION, cap)]))
    pts = ln_points(narrative)
    if pts:
        recs.append(("point", [(Q_POINT.format(w), fmt_point(x, y)) for w, x, y in pts]))
    return recs


# ---------------------------------------------------------------- leak scan


def load_leak_patterns(public_file: str | Path, private_text: str = ""):
    """Compiled patterns: the repository's generic file plus the private patterns (never printed)."""
    pats = []
    lines = Path(public_file).read_text().splitlines() + private_text.splitlines()
    for line in lines:
        line = line.strip("\r")
        if line.strip() and not line.startswith("#"):
            pats.append(re.compile(line, re.I))
    return pats


def leak_hit(text: str, pats) -> bool:
    return any(p.search(text) for p in pats)


# ---------------------------------------------------------------- the shard writer


def record_schema():
    import pyarrow as pa
    return pa.schema([
        ("id", pa.string()), ("source", pa.string()), ("group", pa.string()), ("task", pa.string()),
        ("split", pa.string()), ("licence", pa.string()),
        ("turns", pa.list_(pa.struct([("q", pa.string()), ("a", pa.string())]))),
        ("image_tar", pa.string()), ("image_offset", pa.int64()), ("image_size", pa.int32()),
        ("width", pa.int32()), ("height", pa.int32()), ("image_key", pa.string()), ("dhash", pa.int64()),
        ("image_sha1", pa.int64()),
    ])


ATTRIBUTION_COLUMNS = ["image_key", "license", "landing_url", "author_profile", "author"]


class ShardWriter:
    """Collects one shard: JPEGs into a tar (offsets read back from the finished tar, as v1's
    TarWriter does), records into a table. Identical JPEGs within the shard are stored once."""

    def __init__(self, workdir: Path, name: str, source: str, pats=()):
        self.dir, self.name, self.source, self.pats = Path(workdir), name, source, pats
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tar_path = self.dir / f"{name}.tar"
        self.tar = tarfile.open(self.tar_path, "w", format=tarfile.USTAR_FORMAT)
        self.members, self.by_sha = {}, {}
        self.recs, self.attrib = [], []
        self.stats = collections.Counter()

    def add(self, key: str, result, records, attribution: dict | None = None, split: str | None = None):
        """result: to_256's output for the image; records: [(task, [(q, a)])]; split: None picks
        train or heldout by a hash of the key."""
        if isinstance(result, str):
            self.stats[f"dropped_image_{result.split(':')[0]}"] += 1
            return
        if not records:
            self.stats["dropped_no_records"] += 1
            return
        jpeg, w, h, dh, sha = result
        texts = [key] + [s for _, turns in records for qa in turns for s in qa]
        if attribution:
            texts += [str(v) for v in attribution.values()]
        if self.pats and any(leak_hit(t, self.pats) for t in texts):
            self.stats["dropped_leak_pattern"] += 1
            return
        member = self.by_sha.get(sha)
        if member is None:
            member = self.by_sha[sha] = f"{len(self.members):07d}.jpg"
            info = tarfile.TarInfo(member)
            info.size, info.mtime, info.mode = len(jpeg), 0, 0o444
            self.tar.addfile(info, io.BytesIO(jpeg))
            self.members[member] = None
            self.stats["images"] += 1
            if attribution:
                self.attrib.append(dict(image_key=key, **{k: attribution.get(k, "") for k in ATTRIBUTION_COLUMNS[1:]}))
        else:
            self.stats["merged_identical_images"] += 1
        group, licence = SOURCES[self.source]["group"], SOURCES[self.source]["licence"]
        split = split or split_of(self.source, key)
        for task, turns in records:
            if not turns:
                continue
            self.recs.append(dict(id=f"{self.name}/{len(self.recs):07d}", source=self.source, group=group, task=task,
                                  split=split, licence=licence, turns=[dict(q=q, a=a) for q, a in turns],
                                  member=member, width=w, height=h, image_key=key, dhash=dh, image_sha1=sha))
            self.stats["records"] += 1
            self.stats["turns"] += len(turns)
            self.stats[f"turns_{task}"] += len(turns)

    def __len__(self):
        return len(self.members)

    def close(self, extra: dict | None = None) -> dict:
        """Write the tar, records, attribution and report files. Returns {path in repo: local path}."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.tar.close()
        with tarfile.open(self.tar_path, "r") as t:
            where = {m.name: (m.offset_data, m.size) for m in t.getmembers()}
        rel_tar = f"{BASE}/images/{self.name}.tar"
        for r in self.recs:
            r["image_tar"] = rel_tar
            r["image_offset"], r["image_size"] = where[r.pop("member")]
        files = {rel_tar: self.tar_path}
        rec_path = self.dir / f"{self.name}.parquet"
        pq.write_table(pa.Table.from_pylist(self.recs, schema=record_schema()), rec_path, compression="zstd")
        files[f"{BASE}/records/{self.name}.parquet"] = rec_path
        if self.attrib:
            att_path = self.dir / f"{self.name}.attribution.parquet"
            pq.write_table(pa.Table.from_pylist(self.attrib), att_path, compression="zstd")
            files[f"{BASE}/attribution/{self.name}.parquet"] = att_path
        n = len(where)
        report = dict(shard=self.name, source=self.source, records=len(self.recs),
                      turns=int(sum(len(r["turns"]) for r in self.recs)), images=n,
                      tar_bytes=self.tar_path.stat().st_size,
                      kb_per_image=round(sum(s for _, s in where.values()) / max(1, n) / 1000, 2),
                      heldout_records=sum(r["split"] == "heldout" for r in self.recs),
                      **{k: v for k, v in sorted(self.stats.items()) if k not in ("records", "turns", "images")},
                      **(extra or {}))
        rep_path = self.dir / f"{self.name}.json"
        rep_path.write_text(json.dumps(report, indent=1))
        files[f"{BASE}/reports/{self.name}.json"] = rep_path      # last: marks the shard done
        self.report = report
        return files


def scan_files(files: dict, pats) -> list[str]:
    """Leak scan of the text in a shard's files before upload: JSON whole, every string column of
    the Parquet files, and the repo paths. Returns the repo paths with a hit (never the text)."""
    import pyarrow.parquet as pq
    hits = []
    for rel, p in files.items():
        texts = [rel]
        if str(p).endswith(".json"):
            texts.append(Path(p).read_text())
        elif str(p).endswith(".parquet"):
            t = pq.read_table(p)
            for c in t.column_names:
                v = t.column(c)
                if c == "turns":
                    texts += [s for row in v.to_pylist() for qa in row for s in (qa["q"], qa["a"])]
                elif str(v.type) == "string":
                    texts += [s for s in v.to_pylist() if s]
        if any(leak_hit(s, pats) for s in texts):
            hits.append(rel)
    return hits


def dedup_records(files, mode: str):
    """Duplicates across one source's record files (given in shard order), by DEDUP_MODE. "sha1": a
    record whose JPEG is identical to an earlier one is re-pointed to that first copy (and takes
    its split, so no image sits in both splits). "dhash": a record whose image is near-identical to
    an earlier, different image is dropped. Then a turn whose question was already asked about the
    same image is dropped, and a record left without turns with it. Returns ({file: rewritten
    table} for the files that changed, counts after the pass)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    dd = Dedup(2)
    first = {}             # hash or sha1 -> canonical image fields
    seen_q = set()
    c = collections.Counter()
    changed = {}
    for f in files:
        t = pq.read_table(f)
        rows = t.to_pylist()
        out, dirty = [], False
        if t.schema.field("image_sha1").type == pa.string():      # shards written before the integer hash
            dirty = True
            for r in rows:
                r["image_sha1"] = int(r["image_sha1"][:16], 16) & ((1 << 63) - 1)
        for r in rows:
            ident = (r["image_tar"], r["image_offset"])
            if mode == "sha1":
                h = r["image_sha1"]
            else:
                hit = dd.find(r["dhash"]) if r["dhash"] not in first else r["dhash"]
                h = r["dhash"] if hit is None else hit
            canon = first.setdefault(h, dict(image_tar=r["image_tar"], image_offset=r["image_offset"],
                                             image_size=r["image_size"], width=r["width"], height=r["height"],
                                             dhash=r["dhash"], image_sha1=r["image_sha1"], split=r["split"]))
            if (canon["image_tar"], canon["image_offset"]) != ident:
                dirty = True
                if mode != "sha1":
                    c["records_dropped_near_duplicate"] += 1
                    continue
                r.update(canon)
                c["records_repointed"] += 1
            turns = []
            for qa in r["turns"]:
                k = (canon["image_tar"], canon["image_offset"], qa["q"])
                if k in seen_q:
                    c["turns_dropped_repeat"] += 1
                    dirty = True
                    continue
                seen_q.add(k)
                turns.append(qa)
            if not turns:
                c["records_dropped_repeat"] += 1
                dirty = True
                continue
            r["turns"] = turns
            out.append(r)
        if dirty:
            changed[f] = pa.Table.from_pylist(out, schema=record_schema())
            t = changed[f]
        c["records"] += t.num_rows
        tl = t.column("turns").to_pylist()
        c["turns"] += sum(len(x) for x in tl)
        for task, x in zip(t.column("task").to_pylist(), tl):
            c[f"turns_{task}"] += len(x)
        sp = t.column("split").to_pylist()
        c["heldout_records"] += sum(s == "heldout" for s in sp)
        c["images"] += len(set(zip(t.column("image_tar").to_pylist(), t.column("image_offset").to_pylist())))
    c["unique_images"] = len(first)
    return changed, c


# ---------------------------------------------------------------- the loader


class GroundingRecords:
    """The pool as v1's ImageTextRecords serves image-text records: __len__ and __getitem__, with
    image uint8 [256, 256, 3], turns [(q, a)], source, group, task, id, split. root: the data root
    (one or both repositories downloaded into it). No PyTorch here; it plugs into a DataLoader."""

    def __init__(self, root, split: str = "train", sources=None):
        import numpy as np
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        self.root = Path(root)
        files = sorted((self.root / BASE / "records").glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no record files under {BASE}/records in the data root")
        cols = ["id", "source", "group", "task", "split", "turns", "image_tar", "image_offset", "image_size"]
        t = pa.concat_tables([pq.read_table(f, columns=cols) for f in files])
        mask = pc.equal(t["split"], split)
        if sources is not None:
            mask = pc.and_(mask, pc.is_in(t["source"], value_set=pa.array(list(sources))))
        t = t.filter(mask)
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
        self._fds, self._pid = {}, None

    def __len__(self):
        return len(self.offset)

    def _read(self, rel: str, offset: int, size: int) -> bytes:
        if self._pid != os.getpid():            # file handles per process (DataLoader workers)
            self._fds, self._pid = {}, os.getpid()
        fd = self._fds.get(rel)
        if fd is None:
            fd = self._fds[rel] = os.open(self.root / rel, os.O_RDONLY)
        data = os.pread(fd, size, offset)
        if len(data) != size:
            raise IOError(f"short read in {rel} at {offset}")
        return data

    def image(self, i: int):
        import numpy as np
        from PIL import Image
        im = Image.open(io.BytesIO(self._read(self.tar_names[self.tar_code[i]], int(self.offset[i]), int(self.size[i]))))
        im = im.convert("RGB")
        if im.size != (SIZE, SIZE):
            raise ValueError(f"record {self.ids[i]} has an image of {im.size}")
        return np.asarray(im)

    def __getitem__(self, i: int) -> dict:
        return dict(image=self.image(i), turns=[(d["q"], d["a"]) for d in self.turns[i].as_py()],
                    source=self.source[i], group=self.group[i], task=self.task[i], id=self.ids[i].as_py(),
                    split=self.split)

    def weights(self, shares: dict):
        """One sampling weight per record: source s gets shares[s] (manifest.json's
        suggested_weights), spread evenly over its records; sources missing from shares get 0."""
        import numpy as np
        w = np.zeros(len(self), np.float64)
        present = {s: self.source == s for s in shares}
        total = sum(shares[s] for s, m in present.items() if m.any())
        for s, m in present.items():
            if m.any():
                w[m] = shares[s] / total / m.sum()
        return w


# ---------------------------------------------------------------- pictures for a person to check


def render(sample: dict, scale: int = 2):
    """The image with every answer's points, boxes or traces drawn on it, and the text below."""
    import textwrap
    from PIL import Image, ImageDraw
    im = Image.fromarray(sample["image"]).resize((SIZE * scale, SIZE * scale))
    d = ImageDraw.Draw(im)
    s = SIZE * scale / 1000
    colours = [(255, 40, 40), (40, 220, 40), (60, 140, 255), (255, 200, 0), (255, 0, 255), (0, 230, 230)]
    lines = [f"{sample['source']} / {sample['task']} / {sample['id']}"]
    for k, (q, a) in enumerate(sample["turns"]):
        c = colours[k % len(colours)]
        lines += textwrap.wrap(f"Q{k + 1}: {q}", 78) + textwrap.wrap(f"A{k + 1}: {a}", 78)
        if "Answer with a box" in q:
            b = parse_box(a)
            if b:
                d.rectangle([b[0] * s, b[1] * s, b[2] * s, b[3] * s], outline=c, width=3)
                d.text((b[0] * s + 3, b[1] * s + 2), str(k + 1), fill=c)
        elif re.search(r"Answer with (a point|points|\d+ points)", q) or re.fullmatch(r"(\(\d+, \d+\)(, )?)+", a):
            pts = parse_points(a)
            for j, (x, y) in enumerate(pts):
                d.ellipse([x * s - 5, y * s - 5, x * s + 5, y * s + 5], outline=c, width=3)
                if "in order" in q:
                    d.text((x * s + 6, y * s - 6), str(j), fill=c)
            if "in order" in q and len(pts) > 1:
                d.line([(x * s, y * s) for x, y in pts], fill=c, width=2)
    text_h = 14 * len(lines) + 8
    out = Image.new("RGB", (im.size[0], im.size[1] + text_h), (20, 20, 20))
    out.paste(im, (0, 0))
    dt = ImageDraw.Draw(out)
    for j, line in enumerate(lines):
        dt.text((4, im.size[1] + 4 + 14 * j), line, fill=(235, 235, 235))
    return out


def sheet(images, cols: int = 2):
    from PIL import Image
    w = max(i.size[0] for i in images)
    rows = [images[i:i + cols] for i in range(0, len(images), cols)]
    hs = [max(i.size[1] for i in r) for r in rows]
    out = Image.new("RGB", (w * cols, sum(hs)), (0, 0, 0))
    y = 0
    for r, h in zip(rows, hs):
        for j, im in enumerate(r):
            out.paste(im, (j * w, y))
        y += h
    return out
