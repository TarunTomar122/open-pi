"""Shared pieces of P12, the stage-2 image-text data: sources, licences, the record format, the
image transform and the text format of boxes and points (docs/data.md, step P12).

Like common.py, this module needs only the standard library at import time; numpy, Pillow and
pyarrow are imported inside the functions that use them.

The record format. Every source is turned into the same table, one row per record:
  id            unique string, "<task>/<row>" (for example "vqav2-007/000123")
  source        vqav2, aokvqa, visual7w, vsr, clevr, sat, localized_narratives, vg, bridge,
                robopoint, refspatial, libero; eo (eo_grounding.py)
  group         A (Bridge grounding), B (Visual Genome), C (spatial), D (VQA), E (captions),
                F (grounding on varied robot and simulated scenes, p12_robot_build.py): the
                groups whose stage-2b sampling weights decisions.md sets. G (grounding on real
                robots other than Bridge's, eo_grounding.py) is in run v2's mix alone and never public
  task          objects, box, point, trace (grounding); vqa, spatial, caption. The larger Bridge set
                (p12_bridge_big.py) adds point_1s, trace_path, left_right, closer and move
  split         train, heldout (the stage-2a gate), or excluded (left out, see p12_check.py)
  licence       short licence string of the annotations; the full statement is in manifest.json
  turns         list of {q, a}: one or more question-answer turns about the same image
  image_tar     the tar file holding the image's JPEG bytes, relative to the data root
  image_offset, image_size   where the bytes sit in that tar: one seek and one read
  width, height the original image size in pixels, before the transform
  image_key     the image's identifier in its source (a file name, an image id, or
                "<episode>/<frame>" for Bridge)
  dhash         a 64-bit difference hash of the 256 x 256 image, used to keep held-out images
                out of training across sources (0 for Bridge frames)

The image transform. Every image is resized to 256 x 256 pixels with a plain resize (no crop, no
padding), bicubic with Pillow's antialiasing, and stored as a JPEG at the frame store's quality and
colour settings (common.JPEG_QUALITY, common.JPEG_SUBSAMPLING). Padding would add bars that robot
frames never have, and a centre crop would cut objects (and their boxes) off the edge. A plain
resize changes the aspect ratio of most photos, as happens to the simulator's 640 x 480 renders if
P2 finds that Bridge frames were squashed rather than cropped. Because box and
point coordinates are written as fractions of the image's width and height (below), the resize
leaves them unchanged: no coordinate needs converting. Bridge frames are already 256 x 256 and are
read from the frame store (D1) as they are.

The text format of boxes and points. Coordinates are integers on a 0-1000 grid over the image:
x = round(1000 * px / width), y = round(1000 * py / height), clipped to 0 ... 1000, with (0, 0) at
the top-left corner, x to the right and y down.
  box     [x1, y1, x2, y2]               top-left and bottom-right corners
  point   (x, y)
  trace   (x, y), (x, y), (x, y), (x, y), (x, y)   five points in time order
  several objects: one name per item, separated by ", "
  relation  "left" or "right"; or the name of one of two objects
  move      one ECoT move primitive, as in "move down, close gripper" or "stop"
No new tokens are needed: these are ordinary text, so the word table can stay frozen.
"""
from __future__ import annotations

import hashlib
import io
import re

# ---------- Sources ----------
CAULDRON = "HuggingFaceM4/the_cauldron"
SAT = "array/SAT"
# Commits read from the Hub API on 20 December 2026.
REVISIONS = {
    CAULDRON: "847a98a779b1652d65111daf20c972dfcd333605",
    SAT: "bda5dde942d7f7b41bff7935f086ed9a9e348ae3",
}
# The Cauldron configs taken, with the shards taken (None = all). CLEVR: 9 of 24 shards, about
# 26,000 of 70,000 rows.
CAULDRON_CONFIGS = {
    "vqav2": None,
    "localized_narratives": None,
    "aokvqa": None,
    "visual7w": None,
    "vsr": None,
    "clevr": range(9),
}
SAT_FILE = "SAT_static.parquet"   # the single-image split, 127k questions
SAT_KEEP = 100 / 127              # keep about 100,000 of them

VG_BASE_IMG = "https://cs.stanford.edu/people/rak248/VG_100K_2/"
VG_BASE_JSON = "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/"
VG_FILES = {
    "images.zip": VG_BASE_IMG + "images.zip",
    "images2.zip": VG_BASE_IMG + "images2.zip",
    "image_data.json.zip": VG_BASE_JSON + "image_data.json.zip",
    "region_descriptions.json.zip": VG_BASE_JSON + "region_descriptions.json.zip",
    "objects.json.zip": VG_BASE_JSON + "objects.json.zip",
}

# source -> (group, task, annotation licence, image licence, where the licence was read)
SOURCES = {
    "vqav2": ("D", "vqa", "CC BY 4.0", "COCO images, Flickr terms", "visualqa.org/terms.html"),
    "aokvqa": ("D", "vqa", "Apache-2.0", "COCO images, Flickr terms", "github.com/allenai/aokvqa (repository licence)"),
    "visual7w": ("D", "vqa", "MIT", "COCO and Visual Genome images", "github.com/yukezhu/visual7w-toolkit (repository licence; the data page states none)"),
    "vsr": ("C", "spatial", "Apache-2.0", "COCO images, Flickr terms", "github.com/cambridgeltl/visual-spatial-reasoning (README and repository licence)"),
    "clevr": ("C", "spatial", "CC BY 4.0", "synthetic renders, CC BY 4.0", "cs.stanford.edu/people/jcjohns/clevr"),
    "sat": ("C", "spatial", "MIT", "synthetic renders (ProcTHOR), MIT", "huggingface.co/datasets/array/SAT (card)"),
    "localized_narratives": ("E", "caption", "CC BY 4.0", "COCO, Flickr30k, ADE20K, Open Images; each keeps its own terms", "google.github.io/localized-narratives"),
    "vg": ("B", None, "CC BY 4.0", "Visual Genome images (Flickr), CC BY 4.0", "homes.cs.washington.edu/~ranjay/visualgenome/about.html"),
    "bridge": ("A", None, "MIT (ECoT labels)", "BridgeData V2 frames, CC BY 4.0", "huggingface.co/datasets/Embodied-CoT/embodied_features_bridge (card)"),
    "robopoint": ("F", "point", "Apache-2.0", "synthetic renders of procedural indoor scenes, Apache-2.0", "huggingface.co/datasets/wentao-yuan/robopoint-data (card)"),
    "refspatial": ("F", "point", "Apache-2.0", "synthetic Blender renders of tabletop scenes, Apache-2.0", "huggingface.co/datasets/JingkunAn/RefSpatial (card)"),
    "libero": ("F", None, "MIT", "LIBERO-90 simulator renders (LIBERO code MIT)", "huggingface.co/datasets/Embodied-CoT/embodied_features_and_demos_libero (card); github.com/Lifelong-Robot-Learning/LIBERO (licence)"),
}

# ---------- Varied robot scenes (group F, docs/data.md R18-R20) ----------
# Their commits are pinned in common.REVISIONS.
ROBOPOINT = "wentao-yuan/robopoint-data"
REFSPATIAL = "JingkunAn/RefSpatial"
LIBERO_ECOT = "Embodied-CoT/embodied_features_and_demos_libero"
ROBOPOINT_JSON = "robopoint_1432k.json"
# Parts taken of the three per kind (37.4 GB each). Each part continues the previous part's gzip
# stream, so the parts taken must be the first ones; part 00 alone holds about a third of the images.
ROBOPOINT_PARTS = {"object_ref": 1, "region_ref": 1}
REFSPATIAL_FILES = ["Simulator/metadata.json", "Simulator/image/image.tar.gz"]
LIBERO_DIR = "libero_lm_90/1.0.0"
CAULDRON_NOTE = ("The Cauldron's prompts are CC BY 4.0; its card has no per-subset licence column and says each "
                 "subset keeps its source licence, so each source licence above was read upstream.")

# ---------- Prompts (fixed templates, our choice) ----------
Q_BOX = "Where is {}? Answer with a box."
Q_POINT = "Point to {}."
Q_OBJECTS = "What objects are in the scene?"
Q_GRIPPER = "Where is the gripper? Answer with a point."
Q_TRACE = "Where will the gripper go next? Answer with five points."
A_POINT = "Answer with a point."      # appended to a group-F pointing question with one point
A_POINTS = "Answer with points."      # ... and with several
# The larger Bridge grounding set (p12_bridge_big.py). Bridge runs at 5 frames a second, so 1 s is 5 frames.
Q_GRIPPER_1S = "Where will the gripper be in 1 second? Answer with a point."
Q_TRACE_PATH = ("Where was the gripper 0.8 seconds ago, and where will it be 0.8 seconds from now? "
                "Answer with five points, 0.4 seconds apart.")
Q_LEFT_RIGHT = "In the image, is the {} to the left or to the right of the {}? Answer with left or right."
Q_CLOSER = "In the image, which is closer to the gripper, the {} or the {}? Answer with its name."
Q_MOVE = "How will the robot move in the next 0.6 seconds? Answer with a move."


# ---------- Boxes and points as text ----------
def _grid(v: float, size: float) -> int:
    return int(min(1000, max(0, round(1000 * v / size))))


def fmt_point(x: float, y: float, w: float, h: float) -> str:
    return f"({_grid(x, w)}, {_grid(y, h)})"


def fmt_box(x1: float, y1: float, x2: float, y2: float, w: float, h: float) -> str:
    return f"[{_grid(x1, w)}, {_grid(y1, h)}, {_grid(x2, w)}, {_grid(y2, h)}]"


def fmt_trace(points, w: float, h: float) -> str:
    return ", ".join(fmt_point(x, y, w, h) for x, y in points)


_INT = re.compile(r"-?\d+")


def parse_box(text: str):
    """The first four integers in a text, as (x1, y1, x2, y2) on the 0-1000 grid, or None."""
    v = [int(s) for s in _INT.findall(text)[:4]]
    return tuple(v) if len(v) == 4 else None


def parse_points(text: str):
    v = [int(s) for s in _INT.findall(text)]
    return [(v[i], v[i + 1]) for i in range(0, len(v) - 1, 2)]


def box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def normalise_answer(text: str) -> str:
    """For short-answer scoring (the VQAv2 gate): lower case, no punctuation, no articles."""
    t = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(w for w in t.split() if w not in ("a", "an", "the"))


# ---------- The image transform ----------
SIZE = 256


def to_256(data: bytes):
    """Decode an image, resize it to 256 x 256 (plain resize, bicubic, antialiased) and encode it
    as JPEG. Returns (jpeg_bytes, width, height, dhash) with the original width and height."""
    from PIL import Image

    from common import JPEG_QUALITY, JPEG_SUBSAMPLING
    im = Image.open(io.BytesIO(data))
    w, h = im.size
    if im.format == "JPEG":
        im.draft("RGB", (SIZE, SIZE))      # decode at a reduced scale when the JPEG allows it (never below 256)
    im = im.convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)
    return buf.getvalue(), w, h, dhash(im)


def dhash(im) -> int:
    """64-bit difference hash: 9 x 8 grey thumbnail, one bit per horizontal neighbour pair."""
    import numpy as np
    from PIL import Image
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0]) & ((1 << 63) - 1)   # 63 bits, so it fits int64


def stable_unit(key: str) -> float:
    """A fixed pseudo-random number in [0, 1) for a key, the same on every machine and run."""
    return int(hashlib.sha1(key.encode()).hexdigest()[:12], 16) / float(1 << 48)


# ---------- Writing one build task's output ----------
def record_schema():
    import pyarrow as pa
    return pa.schema([
        ("id", pa.string()), ("source", pa.string()), ("group", pa.string()), ("task", pa.string()),
        ("split", pa.string()), ("licence", pa.string()),
        ("turns", pa.list_(pa.struct([("q", pa.string()), ("a", pa.string())]))),
        ("image_tar", pa.string()), ("image_offset", pa.int64()), ("image_size", pa.int32()),
        ("width", pa.int32()), ("height", pa.int32()), ("image_key", pa.string()), ("dhash", pa.int64()),
    ])


class TarWriter:
    """Appends JPEGs to one tar file and remembers where each member's bytes start, read back from
    the finished tar's own index (as in P4), so the offsets never depend on header arithmetic."""

    def __init__(self, path):
        import tarfile
        self.path = path
        self.tar = tarfile.open(path, "w", format=tarfile.USTAR_FORMAT)
        self.names = []

    def add(self, name: str, data: bytes):
        import tarfile
        info = tarfile.TarInfo(name)
        info.size, info.mtime, info.mode = len(data), 0, 0o444   # fixed fields: same input, same tar
        self.tar.addfile(info, io.BytesIO(data))
        self.names.append(name)

    def close(self) -> dict:
        import tarfile
        self.tar.close()
        with tarfile.open(self.path, "r") as t:
            return {m.name: (m.offset_data, m.size) for m in t.getmembers()}
