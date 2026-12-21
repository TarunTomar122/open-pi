# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""P12 Bridge grounding, large: about 2 million questions about our own Bridge frames, answered from the ECoT labels (docs/data.md, D7).

This grows the Bridge grounding set of p12_bridge.py from 250,000 to about 2.3 million records
before the box check (about 2 million after it), because robot-scene grounding helped only at
scale in ST4VLA (WidowX: 0.5M 55.6, 1M 55.8, 2M 67.3, 3M 73.2). Every record holds one question
about one frame of the frame store (D1), read in place, in the record format of imagetext.py.

The kinds, with the label they come from (ECoT labels are read at raw step j + 1 for frame j):
  box         "Where is the <object>? Answer with a box."           ECoT box (per frame)       750,000
  point       "Where is the gripper? Answer with a point."          ECoT gripper (per frame)   200,000
  point_1s    "Where will the gripper be in 1 second? ..."          gripper at frame j + 5     250,000
  trace       "Where will the gripper go next? ... five points."    gripper at j+2 ... j+10    250,000
  trace_path  "Where was the gripper 0.8 seconds ago, and ..."      gripper at j-4 ... j+4     150,000
  objects     "What objects are in the scene?"                      ECoT box names             100,000
  left_right  "In the image, is the <a> to the left or to the right of the <b>? ..."
              two boxes with a clear gap between them (8 pixels or more) -> left / right   180,000
  closer      "In the image, which is closer to the gripper, the <a> or the <b>? ..."
              the gripper point and two boxes; the nearer box is at most half as far, and
              at least 25 pixels nearer -> its name                                         180,000
  move        "How will the robot move in the next 0.6 seconds? Answer with a move."
              the ECoT move primitive, made by a fixed rule from the robot states at frames
              j and j + 3 (P3 checks it against our own states), for j <= L - 4            200,000
The object names, the box rules (a name once in the frame, a box under half the frame) and the
gripper rules (inside the frame, not (-1, -1); a trace moves at least 5 pixels) are those of
p12_bridge.py. Three rules are new here, added after looking at the first sheet:
  - we drop a name made only of colours ("yellow"), or holding a counting word ("several towels",
    "including blue");
  - we drop a box over 10% of the frame that holds the current gripper point and reaches the top
    edge of the frame: such a box is most often the robot arm, which enters from the top, under an
    object's name ("device", "toys", "black camera"), which would make "closer to the gripper"
    wrong. Large boxes holding the gripper point lower down are mostly real things under the
    gripper (stove, tray, cloth) and stay;
  - we skip a gripper window (point_1s, trace, trace_path) with a jump over 50 pixels in one raw
    step (0.2 s; 0.4% of steps), since such jumps are mostly tracking glitches.
"stop" is 21% of the move primitives, so we take it at half the rate of the other moves.

Frames. Bridge runs at 5 frames a second, so neighbouring frames are near copies. Every kind
uses only the frames of one fixed grid: every second frame of an episode, from a fixed random
start (0 or 1) per episode. Each kind then takes a fixed share of its candidates on the grid
(a fixed hash of episode, frame and kind decides), chosen so that the counts above are met; a
frame gives at most 2 box questions and at most 1 question of every other kind. The report
gives the number of distinct frames used.

Splits. Training records come only from `train` episodes. A held-out set for the stage-2a gate
comes from `val` episodes: 2,000 box questions and 500 of each other kind (6,000 in all).
`test_env` is never read.

How it runs. The ECoT file is read once (about 8 GB of memory). A first pass counts every kind's
candidates on the grid over all training episodes and fixes the shares. Then each chunk of the
frame store (1,000 episodes) becomes one shard, and the held-out set one more:
  derived/imagetext/records/bridge_big/shard-XXX.parquet        the records (not yet read by any loader)
  derived/imagetext/records/bridge_big/shard-XXX.boxes.parquet  every box a record relies on, for P12 verify
  derived/imagetext/reports/bridge_big/shard-XXX.json           counts; written last, it marks the shard done
  derived/imagetext/records/bridge_big/index.json               the shard list, the shares and the counts
  derived/imagetext/reports/bridge_big.json                     the counts per kind and split
  derived/checks/p12_bridge_big_sheet.png                       about 40 records with the answers drawn
A rerun skips finished shards, so the job resumes after a time limit. p12_verify.py
--set big then checks the boxes and writes the checked shards to records/d7/, which the
image-text loader reads.

Run from the repo root:
  uv run stages/00-set-the-table/data/p12_bridge_big.py
  uv run stages/00-set-the-table/data/p12_bridge_big.py --partial   # a test on a few episodes: the
                                                                      # targets shrink with the frame count
"""
import argparse
import collections
import hashlib
import io
import json
import re
import textwrap
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import p12_bridge as base
from common import CHUNK_SIZE, Checks, Paths, atomic_write_json, banner, write_parquet
from imagetext import (Q_BOX, Q_CLOSER, Q_GRIPPER, Q_GRIPPER_1S, Q_LEFT_RIGHT, Q_MOVE, Q_OBJECTS, Q_TRACE,
                       Q_TRACE_PATH, SOURCES, _grid, fmt_box, fmt_point, fmt_trace, parse_box, parse_points,
                       record_schema, stable_unit)

KINDS = ("box", "point", "point_1s", "trace", "trace_path", "objects", "left_right", "closer", "move")
TRAIN_TARGETS = dict(box=750_000, point=200_000, point_1s=250_000, trace=250_000, trace_path=150_000,
                     objects=100_000, left_right=180_000, closer=180_000, move=200_000)
HELDOUT_TARGETS = dict(box=2_000, **{k: 500 for k in KINDS if k != "box"})
FULL_TRAIN_FRAMES = 1_740_000   # frames of the train split [est: 1,813,351 outside test_env, less 4% val]
STRIDE = 2                      # every second frame (0.4 s apart)
BOXES_PER_FRAME = 2
AHEAD_1S = 5                    # frames: 1 s at 5 frames a second
TRACE_STEPS = base.TRACE_STEPS  # (2, 4, 6, 8, 10)
PATH_STEPS = (-4, -2, 0, 2, 4)
MOVE_HORIZON = 3                # the primitive compares the states at j and j + 3
LR_GAP = 8                      # pixels between the two boxes
NEAR_RATIO = 0.5                # the nearer box is at most half as far from the gripper ...
NEAR_MARGIN = 25                # ... and at least this many pixels nearer
MAX_STEP = 50                   # pixels: a larger gripper jump in one raw step (0.2 s) is taken as a
                                # tracking glitch (0.4% of steps); a window holding one is not used
ARM_AREA = 0.10                 # a box over 10% of the frame that holds the gripper point and reaches
ARM_TOP = 4                     # the top edge (y1 < 4 pixels) is most often the arm, which enters from the top
STOP_WEIGHT = 0.5               # "stop" is 21% of all primitives; it is taken at half the rate of the others
# Extra name rules on top of p12_bridge.clean_label, from looking at the relation questions: a name
# that is only colours ("yellow"), or that holds one of these words ("including blue", "several towels").
COLOURS = {"red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white", "gray", "grey",
           "brown", "silver", "gold", "golden", "light", "dark", "beige", "tan", "metal", "metallic", "wooden"}
EXTRA_BAD = {"including", "such", "like", "as", "both", "all", "each", "several", "many", "few", "different",
             "two", "three", "four", "five", "multiple", "pair", "set", "group", "pile", "bunch", "lot", "lots"}
FRAME = base.FRAME
SEED = 0
VERSION = 3


def on_grid(ep: int, j: int) -> bool:
    return (j + int(stable_unit(f"grid/{ep}") * STRIDE)) % STRIDE == 0


def box_dist(p, b) -> float:
    """Distance from a point to a box, 0 inside it, in pixels."""
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return (dx * dx + dy * dy) ** 0.5


def name_ok(name: str) -> bool:
    w = name.split()
    return not (all(x in COLOURS for x in w) or any(x in EXTRA_BAD for x in w))


def smooth(gp, s0: int, s1: int) -> bool:
    """No jump over MAX_STEP pixels between neighbouring raw steps s0 ... s1 (pairs with a missing
    point are skipped)."""
    V = base.valid_point
    for s in range(s0, s1):
        a, b = gp[s], gp[s + 1]
        if V(a) and V(b) and ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 > MAX_STEP:
            return False
    return True


def weight(kind: str, payload) -> float:
    return STOP_WEIGHT if kind == "move" and payload == "stop" else 1.0


def moved(pts) -> bool:
    a = np.asarray(pts, float)
    return np.abs(a - a[0]).max() >= base.TRACE_MIN_MOVE


def episode_candidates(ep: int, L: int, lab: dict, grid: bool = True, drops: collections.Counter | None = None):
    """Every candidate of every kind in one episode: kind -> list of (j, unit, payload). `unit` is the
    hash key that decides whether the candidate is taken. Payloads:
      box (name, box); point, point_1s (x, y); trace, trace_path [5 points]; objects [names];
      left_right (a, b, flip) with a left of b; closer (near, far, flip); move primitive.
    a, b, near, far are (name, box) pairs; boxes in pixels of the 256 x 256 frame. `drops` counts
    what the extra rules of this file remove."""
    out = {k: [] for k in KINDS}
    drops = collections.Counter() if drops is None else drops
    bb, gp, pr = lab["bboxes"], lab["gripper"], lab.get("prims")
    V = base.valid_point
    for j in range(L):
        if grid and not on_grid(ep, j):
            continue
        s = j + 1
        key = f"{ep}/{j}"
        if gp is not None:
            if V(gp[s]):
                out["point"].append((j, f"point/{key}", tuple(gp[s])))
            if j + AHEAD_1S <= L - 1 and V(gp[s + AHEAD_1S]):
                if smooth(gp, s, s + AHEAD_1S):
                    out["point_1s"].append((j, f"point_1s/{key}", tuple(gp[s + AHEAD_1S])))
                else:
                    drops["point_1s: gripper jump in the window"] += 1
            if j + TRACE_STEPS[-1] <= L - 1:
                pts = [gp[s + k] for k in TRACE_STEPS]
                if all(V(p) for p in pts) and moved(pts):
                    if smooth(gp, s, s + TRACE_STEPS[-1]):
                        out["trace"].append((j, f"trace/{key}", [tuple(p) for p in pts]))
                    else:
                        drops["trace: gripper jump in the window"] += 1
            if j + PATH_STEPS[0] >= 0 and j + PATH_STEPS[-1] <= L - 1:
                pts = [gp[s + k] for k in PATH_STEPS]
                if all(V(p) for p in pts) and moved(pts):
                    if smooth(gp, s + PATH_STEPS[0], s + PATH_STEPS[-1]):
                        out["trace_path"].append((j, f"trace_path/{key}", [tuple(p) for p in pts]))
                    else:
                        drops["trace_path: gripper jump in the window"] += 1
        if pr is not None and j <= L - 1 - MOVE_HORIZON:
            out["move"].append((j, f"move/{key}", pr[s]))
        if bb is None:
            continue
        objs = base.frame_objects(bb[s])
        n0 = len(objs)
        objs = [(n, b) for n, b in objs if name_ok(n)]
        drops["boxes: name only colours or with a counting word"] += n0 - len(objs)
        if gp is not None and V(gp[s]):
            g, n0 = gp[s], len(objs)
            objs = [(n, b) for n, b in objs if not (b[0] <= g[0] <= b[2] and b[1] <= g[1] <= b[3] and b[1] < ARM_TOP
                                                    and (b[2] - b[0]) * (b[3] - b[1]) > ARM_AREA * FRAME * FRAME)]
            drops["boxes: over 10% of the frame, holding the gripper point, reaching the top edge (the arm)"] += n0 - len(objs)
        if not objs:
            continue
        names = []
        for n, b in sorted(objs, key=lambda o: (o[1][0], o[1][1])):
            if n not in names:
                names.append(n)
        out["objects"].append((j, f"objects/{key}", names[:base.MAX_OBJECTS]))
        count = collections.Counter(n for n, _ in objs)
        ok = [(n, b) for n, b in objs
              if count[n] == 1 and (b[2] - b[0]) * (b[3] - b[1]) <= base.BOX_MAX_AREA * FRAME * FRAME]
        if not ok:
            continue
        for n, b in sorted(ok, key=lambda o: stable_unit(f"boxpick/{key}/{o[0]}"))[:BOXES_PER_FRAME]:
            out["box"].append((j, f"box/{key}/{n}", (n, b)))
        pairs = [(a, c) for a in ok for c in ok if a[0] != c[0] and a[1][2] + LR_GAP <= c[1][0]]
        if pairs:
            a, c = min(pairs, key=lambda p: stable_unit(f"lrpick/{key}/{p[0][0]}/{p[1][0]}"))
            out["left_right"].append((j, f"left_right/{key}", (a, c, stable_unit(f"lrflip/{key}") < 0.5)))
        if gp is not None and V(gp[s]) and len(ok) >= 2:
            g = gp[s]
            dist = {n: box_dist(g, b) for n, b in ok}
            near = [(a, c) for a in ok for c in ok if a[0] != c[0]
                    and dist[a[0]] <= NEAR_RATIO * dist[c[0]] and dist[c[0]] - dist[a[0]] >= NEAR_MARGIN]
            if near:
                a, c = min(near, key=lambda p: stable_unit(f"nearpick/{key}/{p[0][0]}/{p[1][0]}"))
                out["closer"].append((j, f"closer/{key}", (a, c, stable_unit(f"nearflip/{key}") < 0.5)))
    return out


def make_turn(kind, payload):
    """(question, answer, boxes the answer relies on as [(name, box in pixels)])."""
    if kind == "box":
        n, b = payload
        return Q_BOX.format(f"the {n}"), fmt_box(*b, FRAME, FRAME), [payload]
    if kind == "point":
        return Q_GRIPPER, fmt_point(*payload, FRAME, FRAME), []
    if kind == "point_1s":
        return Q_GRIPPER_1S, fmt_point(*payload, FRAME, FRAME), []
    if kind == "trace":
        return Q_TRACE, fmt_trace(payload, FRAME, FRAME), []
    if kind == "trace_path":
        return Q_TRACE_PATH, fmt_trace(payload, FRAME, FRAME), []
    if kind == "objects":
        return Q_OBJECTS, ", ".join(payload), []
    if kind == "left_right":
        a, c, flip = payload               # a is left of c
        if flip:
            return Q_LEFT_RIGHT.format(c[0], a[0]), "right", [a, c]
        return Q_LEFT_RIGHT.format(a[0], c[0]), "left", [a, c]
    if kind == "closer":
        near, far, flip = payload
        x, y = (far, near) if flip else (near, far)
        return Q_CLOSER.format(x[0], y[0]), near[0], [near, far]
    if kind == "move":
        return Q_MOVE, payload, []
    raise ValueError(kind)


def boxes_schema():
    return pa.schema([("id", pa.string()), ("episode", pa.int32()), ("frame", pa.int16()),
                      ("image_tar", pa.string()), ("image_offset", pa.int64()), ("image_size", pa.int32()),
                      ("phrase", pa.string()), ("ecot_box", pa.list_(pa.int32()))])


def grid_box(b):
    return [_grid(b[0], FRAME), _grid(b[1], FRAME), _grid(b[2], FRAME), _grid(b[3], FRAME)]


def build(paths: Paths, chosen, split_name, shard_name, stats):
    """Records and box rows for the chosen candidates [(kind, ep, j, payload)], with frame locations."""
    where = base.frame_locations(paths, {(ep, j) for _, ep, j, _ in chosen})
    recs, boxes, missing = [], [], 0
    for kind, ep, j, payload in chosen:
        loc = where.get((ep, j))
        if loc is None:
            missing += 1
            continue
        c, o, s = loc
        q, a, used = make_turn(kind, payload)
        rid = f"bridge-big-{split_name}/{kind}/{ep:06d}-{j:03d}" + (f"-{payload[0].replace(' ', '_')}" if kind == "box" else "")
        tar = f"datasets/bridge_jpeg/frames/chunk-{c:03d}.tar"
        recs.append(dict(id=rid, source="bridge", group="A", task=kind, split=split_name,
                         licence=SOURCES["bridge"][2], turns=[dict(q=q, a=a)], image_tar=tar, image_offset=o,
                         image_size=s, width=FRAME, height=FRAME, image_key=f"{ep}/{j}", dhash=0))
        for n, b in used:
            boxes.append(dict(id=rid, episode=ep, frame=j, image_tar=tar, image_offset=o, image_size=s,
                              phrase=n, ecot_box=grid_box(b)))
    stats[f"{shard_name}: chosen frames missing from the frame store"] += missing
    return recs, boxes


def shard_paths(paths: Paths, name: str):
    d = paths.imagetext / "records" / "bridge_big"
    return d / f"{name}.parquet", d / f"{name}.boxes.parquet", paths.imagetext / "reports" / "bridge_big" / f"{name}.json"


def config_hash(cfg) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def write_shard(paths, name, recs, boxes, cfg_hash, extra):
    rp, bp, jp = shard_paths(paths, name)
    write_parquet(pa.Table.from_pylist(recs, schema=record_schema()), rp)
    write_parquet(pa.Table.from_pylist(boxes, schema=boxes_schema()), bp)
    rep = dict(shard=name, config=cfg_hash, records=len(recs), box_rows=len(boxes),
               frames=len({r["image_key"] for r in recs}),
               by_task=dict(collections.Counter(r["task"] for r in recs)), **extra)
    atomic_write_json(jp, rep)
    return rep


def draw_sheet(paths: Paths, n_per_kind: int, out_path, seed=SEED):
    """n_per_kind random training records of every kind with their answers drawn on the frame at
    2x: boxes red, the gripper point and trace points yellow with the first in red, relation
    boxes green (the first object named in the question) and blue (the second)."""
    from PIL import Image, ImageDraw, ImageFont

    from common import contact_sheet
    from imagetext_loader import TarReader
    font = ImageFont.load_default(size=17)
    d = paths.imagetext / "records" / "bridge_big"
    files = sorted(f for f in d.glob("shard-*.parquet") if not f.name.endswith(".boxes.parquet"))
    if not files:
        return 0
    rng = np.random.default_rng(seed)
    files = [files[i] for i in sorted(rng.choice(len(files), min(4, len(files)), replace=False))]
    t = pa.concat_tables([pq.read_table(f) for f in files])
    bx = pa.concat_tables([pq.read_table(str(f).replace(".parquet", ".boxes.parquet")) for f in files]).to_pylist()
    boxes_of = collections.defaultdict(list)
    for b in bx:
        boxes_of[b["id"]].append(b)
    task = np.array(t["task"].to_pylist())
    reader = TarReader(paths.root)
    imgs, caps = [], []
    g = lambda v: v / 1000 * 512
    for kind in KINDS:
        idx = np.flatnonzero(task == kind)
        for i in sorted(rng.choice(idx, min(n_per_kind, len(idx)), replace=False).tolist()) if len(idx) else []:
            r = t.slice(int(i), 1).to_pylist()[0]
            im = Image.open(io.BytesIO(reader.read(r["image_tar"], r["image_offset"], r["image_size"])))
            im = im.convert("RGB").resize((512, 512), Image.Resampling.NEAREST)
            dr = ImageDraw.Draw(im)
            q, a = r["turns"][0]["q"], r["turns"][0]["a"]
            if kind == "box":
                b = parse_box(a)
                dr.rectangle([g(b[0]), g(b[1]), g(b[2]), g(b[3])], outline=(255, 0, 0), width=3)
            elif kind in ("point", "point_1s", "trace", "trace_path"):
                pts = [(g(x), g(y)) for x, y in parse_points(a)]
                if len(pts) > 1:
                    dr.line(pts, fill=(255, 255, 0), width=3)
                for k, (x, y) in enumerate(pts):
                    col = (255, 0, 0) if k == 0 else (255, 255, 0)
                    if kind == "trace_path" and k == 2:
                        col = (0, 255, 255)        # the present
                    dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline=col, width=3)
            elif kind in ("left_right", "closer"):
                rows = boxes_of[r["id"]]
                m = re.match(r"In the image, (?:is|which is closer to the gripper,) the (.+?)(?: to the left| or the )", q)
                first = m.group(1) if m else None
                for b in rows:
                    col = (0, 220, 0) if b["phrase"] == first else (40, 120, 255)
                    dr.rectangle([g(v) for v in b["ecot_box"]], outline=col, width=3)
                    dr.text((g(b["ecot_box"][0]) + 4, g(b["ecot_box"][1]) + 2), b["phrase"], fill=col)
            short = (q.replace(" Answer with a box.", "").replace(" Answer with a point.", "")
                     .replace(" Answer with left or right.", "").replace(" Answer with its name.", "")
                     .replace(" Answer with a move.", "").replace(" Answer with five points, 0.4 seconds apart.", "")
                     .replace(" Answer with five points.", ""))
            lines = textwrap.wrap(f"Q: {short}", 46) + textwrap.wrap(f"A: {a}", 46)
            top = 512 - 20 * len(lines) - 6
            dr.rectangle([0, top, 512, 512], fill=(0, 0, 0))
            for k, line in enumerate(lines):
                dr.text((6, top + 3 + 20 * k), line, fill=(255, 255, 255), font=font)
            imgs.append(np.asarray(im))
            caps.append(f"{r['image_key']} {kind}")
    if imgs:
        contact_sheet(imgs, caps, cols=5, out=out_path)
    return len(imgs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--partial", action="store_true",
                    help="for tests: the store holds only some episodes; the targets shrink with the frame count")
    ap.add_argument("--shards", default=None, help="for tests: build only these chunk numbers, e.g. 0,5")
    ap.add_argument("--sheet-per-kind", type=int, default=5)
    args = ap.parse_args()
    paths = Paths()
    banner("P12 Bridge grounding, large", paths)
    checks = Checks("p12_bridge_big", paths)
    t0 = time.time()
    stats = collections.Counter()

    et = pq.read_table(paths.store_meta / "episode_table.parquet").to_pylist()
    by_split = {s: [e for e in et if e["split"] == s] for s in ("train", "val")}
    ecot = base.load_ecot(paths, {e["ecot_key"] for e in by_split["train"] + by_split["val"]})

    def usable(e):
        lab = ecot.get(e["ecot_key"])
        if lab is None:
            stats["episodes without ECoT labels"] += 1
            return None
        if lab["n_steps"] != e["length"] + 2:
            stats["episodes whose ECoT length differs"] += 1
            return None
        return lab

    # Pass 1: candidates on the grid over every training episode, and the share of each kind to take.
    n_cand, w_cand, drops = collections.Counter(), collections.Counter(), collections.Counter()
    train_frames = grid_frames = 0
    for e in by_split["train"]:
        lab = usable(e)
        if lab is None:
            continue
        train_frames += e["length"]
        grid_frames += sum(on_grid(e["episode_index"], j) for j in range(e["length"]))
        for k, v in episode_candidates(e["episode_index"], e["length"], lab, drops=drops).items():
            n_cand[k] += len(v)
            w_cand[k] += sum(weight(k, p) for _, _, p in v)
    scale = min(1.0, train_frames / FULL_TRAIN_FRAMES) if args.partial else 1.0
    targets = {k: round(v * scale) for k, v in TRAIN_TARGETS.items()}
    share = {k: min(1.0, targets[k] / w_cand[k]) if w_cand[k] else 0.0 for k in KINDS}
    cfg = dict(version=VERSION, stride=STRIDE, targets=targets, share={k: round(v, 6) for k, v in share.items()},
               heldout=HELDOUT_TARGETS)
    cfg_hash = config_hash(cfg)
    checks.info("training frames, and frames on the grid (every second frame)", dict(frames=train_frames, grid=grid_frames))
    checks.info("labels removed by the extra rules of this step (grid frames, train)", dict(drops))
    checks.info("candidates on the grid per kind, target, share taken",
                {k: dict(candidates=n_cand[k], target=targets[k], share=round(share[k], 4)) for k in KINDS})
    for k in KINDS:
        if not args.partial:
            checks.check(f"{k}: enough candidates on the grid for {targets[k]:,}", n_cand[k] >= targets[k], n_cand[k])

    # Pass 2: one shard per chunk of the frame store.
    chunks = collections.defaultdict(list)
    for e in by_split["train"]:
        chunks[e["episode_index"] // CHUNK_SIZE].append(e)
    todo = sorted(chunks) if args.shards is None else [int(c) for c in args.shards.split(",")]
    reports = {}
    for c in todo:
        name = f"shard-{c:03d}"
        jp = shard_paths(paths, name)[2]
        if jp.exists() and json.loads(jp.read_text()).get("config") == cfg_hash:
            reports[name] = json.loads(jp.read_text())
            continue
        ts = time.time()
        chosen = []
        for e in chunks[c]:
            lab = usable(e)
            if lab is None:
                continue
            for kind, cands in episode_candidates(e["episode_index"], e["length"], lab).items():
                for j, unit, payload in cands:
                    if stable_unit(f"take/{unit}") < share[kind] * weight(kind, payload):
                        chosen.append((kind, e["episode_index"], j, payload))
        recs, boxes = build(paths, chosen, "train", name, stats)
        reports[name] = write_shard(paths, name, recs, boxes, cfg_hash, dict(episodes=len(chunks[c]),
                                                                           seconds=round(time.time() - ts, 1)))
        print(f"   {name}: {len(recs):,} records on {reports[name]['frames']:,} frames in {time.time() - ts:.0f} s", flush=True)

    # The held-out shard: fixed counts from `val` episodes, on the same grid.
    name = "heldout"
    jp = shard_paths(paths, name)[2]
    if jp.exists() and json.loads(jp.read_text()).get("config") == cfg_hash:
        reports[name] = json.loads(jp.read_text())
    else:
        cand = collections.defaultdict(list)
        for e in by_split["val"]:
            lab = usable(e)
            if lab is None:
                continue
            for kind, cs in episode_candidates(e["episode_index"], e["length"], lab).items():
                cand[kind] += [(kind, e["episode_index"], j, p) for j, _, p in cs]
        rng = np.random.default_rng(SEED + 1)
        chosen = []
        for kind in KINDS:
            pool = cand[kind]
            n = min(HELDOUT_TARGETS[kind], len(pool))
            checks.info(f"heldout {kind}: candidates / taken", dict(candidates=len(pool), taken=n))
            if not args.partial:
                checks.check(f"heldout {kind}: the target of {HELDOUT_TARGETS[kind]:,} is reached", n == HELDOUT_TARGETS[kind], n)
            chosen += [pool[i] for i in sorted(rng.choice(len(pool), n, replace=False).tolist())]
        recs, boxes = build(paths, chosen, "heldout", name, stats)
        reports[name] = write_shard(paths, name, recs, boxes, cfg_hash, dict(episodes=len(by_split["val"])))
    base.coordinate_check(paths, checks, ecot, by_split["train"])
    ecot.clear()

    # Checks on what was written.
    train_eps = {e["episode_index"] for e in by_split["train"]}
    val_eps = {e["episode_index"] for e in by_split["val"]}
    total = collections.Counter()
    frames = {"train": set(), "heldout": set()}
    bad_split, bad_coord, ids = 0, 0, set()
    dup = 0
    for name in sorted(reports):
        t = pq.read_table(shard_paths(paths, name)[0], columns=["id", "task", "split", "image_key", "turns"])
        for rid, task, split, key, turns in zip(*(t[c].to_pylist() for c in ("id", "task", "split", "image_key", "turns"))):
            ep = int(key.split("/")[0])
            bad_split += (ep not in train_eps) if split == "train" else (ep not in val_eps)
            frames[split].add(key)
            total[(split, task)] += 1
            dup += rid in ids
            ids.add(rid)
            a = turns[0]["a"]
            if task == "box":
                b = parse_box(a)
                bad_coord += not (b and all(0 <= v <= 1000 for v in b) and b[0] <= b[2] and b[1] <= b[3])
            elif task in ("point", "point_1s", "trace", "trace_path"):
                pts = parse_points(a)
                bad_coord += not (pts and len(pts) == (1 if task.startswith("point") else 5)
                                  and all(0 <= v <= 1000 for p in pts for v in p))
    checks.check("training records come only from train episodes, held-out ones only from val", bad_split == 0, bad_split)
    checks.check("record ids are unique", dup == 0, dup)
    checks.check("every box and point is on the 0-1000 grid, with x1 <= x2 and y1 <= y2, and the right count", bad_coord == 0, bad_coord)
    n_train = sum(v for (s, _), v in total.items() if s == "train")
    if not args.partial and args.shards is None:
        for k in KINDS:
            n = total[("train", k)]
            checks.check(f"train {k}: within 5% of {targets[k]:,}", abs(n - targets[k]) <= 0.05 * targets[k], n)
    checks.info("frames dropped or labels skipped", dict(stats))
    checks.info("records per split and kind", {f"{s}/{k}": v for (s, k), v in sorted(total.items())})
    checks.info("distinct frames used", dict(train=len(frames["train"]), heldout=len(frames["heldout"]),
                                             train_records_per_frame=round(n_train / max(1, len(frames["train"])), 2)))

    n = draw_sheet(paths, args.sheet_per_kind, paths.checks / "p12_bridge_big_sheet.png")
    checks.look("p12_bridge_big_sheet.png", f"{n} training records, {args.sheet_per_kind} of each kind, with their "
                "answers drawn (red box; points yellow with the first red and the present cyan; relation boxes "
                "green for the first object named, blue for the second); check that boxes sit on the named objects, "
                "points on the gripper, and that left/right and closer answers are right")

    shard_list = [dict(name=k, records=f"records/bridge_big/{k}.parquet", boxes=f"records/bridge_big/{k}.boxes.parquet",
                       n_records=v["records"], n_box_rows=v["box_rows"], frames=v["frames"], by_task=v["by_task"])
                  for k, v in sorted(reports.items())]
    index = dict(group="A", source="bridge", config=cfg, config_hash=cfg_hash, shards=shard_list,
                 note="Unchecked shards. p12_verify.py --set big writes the checked shards to records/d7/, "
                      "which imagetext_loader reads; nothing reads these files directly.")
    atomic_write_json(paths.imagetext / "records" / "bridge_big" / "index.json", index)
    report = dict(task="bridge_big", source="bridge", records=sum(total.values()),
                  by_split_and_kind={f"{s}/{k}": v for (s, k), v in sorted(total.items())},
                  candidates_on_grid=dict(n_cand), removed_by_extra_rules=dict(drops), targets=targets, share=cfg["share"],
                  frames=dict(train_frames=train_frames, grid_frames=grid_frames,
                              distinct_train_frames_used=len(frames["train"]),
                              distinct_heldout_frames_used=len(frames["heldout"])),
                  shards=len(reports), seconds=round(time.time() - t0, 1))
    atomic_write_json(paths.imagetext / "reports" / "bridge_big.json", report)
    print(json.dumps(report["by_split_and_kind"]))
    checks.finish()


if __name__ == "__main__":
    main()
