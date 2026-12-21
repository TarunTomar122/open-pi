# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""P12 Bridge grounding: questions about our own Bridge frames, answered from the ECoT labels (docs/data.md, D7).

Four kinds of record, one question each, all on frames of the frame store (D1), which are read in
place (the records point into the chunk tar files; no JPEG is copied):
  objects  "What objects are in the scene?" -> the object names, left to right      50,000
  box      "Where is the <object>? Answer with a box." -> [x1, y1, x2, y2]           100,000
  point    "Where is the gripper? Answer with a point." -> (x, y)                     50,000
  trace    "Where will the gripper go next? Answer with five points."
           -> the gripper at frames j+2, j+4, j+6, j+8, j+10 (0.4 s apart)            50,000
The training records come only from `train` episodes (all of them: teleoperated and scripted,
with or without an instruction, since only the image is used). A held-out set for the stage-2a
gate comes from `val` episodes: 1,000 box questions and 500 of each other kind. `test_env` is
never read.

Labels, read at raw step j + 1 for frame j (docs/data.md, 4.6):
  - ECoT `bboxes`: [score, label, [x1, y1, x2, y2]] in pixels of the 256 x 256 frame. The label
    text is cleaned: lower case, a repeated phrase or word written once ("a can a can" -> "can"),
    leading articles dropped. These labels are dropped: those that name the scene, the robot, a
    wall, a table or a counter; vague ones ("various ...", "green object"); pieces of sentences
    (any of "and", "is", "there", "on" and similar words); labels with an article inside (two
    labels run together, as in "stove the plate"); labels of more than 3 words or with a word
    twice; and labels with a word seen fewer than 100 times in the whole file (most likely a
    broken token, as in "ula cloth"). About 59% of all ECoT boxes are dropped this way. A box
    question needs a label that appears once in the frame and a box under half the frame.
  - ECoT `gripper_position`: [x, y] in pixels of the 256 x 256 frame; (-1, -1) and values outside
    the frame are dropped. A trace needs all five future points and must move at least 5 pixels.
Frames are drawn at random with a fixed seed, without repeats within a kind.

The coordinate check. ECoT computed its labels on the 256 x 256 "numpy_256" release of Bridge,
the same frames the IPEC copy stores (the ECoT paths name that folder). This step measures how
many coordinates fall inside 0 ... 256, correlates the gripper's pixel position with the robot's
state, and draws a sheet of 24 records with their answers parsed back from the text and drawn on
the frame (derived/checks/p12_bridge_grounding.png), for a person to check.

Output: derived/imagetext/records/bridge.parquet and reports/bridge.json.

Run from the repo root (reading the ECoT file takes about 8 GB of memory):
  uv run stages/00-set-the-table/data/p12_bridge.py
  uv run stages/00-set-the-table/data/p12_bridge.py --partial    # a test on a few episodes
"""
import argparse
import collections
import json
import re
import time

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import (CHUNK_SIZE, ECOT_FILE, STATE_KEEP, Checks, Paths, atomic_write_json, banner, ecot_key,
                    ecot_rel_path, write_parquet)
from imagetext import (Q_BOX, Q_GRIPPER, Q_OBJECTS, Q_TRACE, SOURCES, fmt_box, fmt_point, fmt_trace, parse_box,
                       parse_points, record_schema, stable_unit)

TRAIN_TARGETS = dict(objects=50_000, box=100_000, point=50_000, trace=50_000)
HELDOUT_TARGETS = dict(objects=500, box=1_000, point=500, trace=500)
TRACE_STEPS = (2, 4, 6, 8, 10)
TRACE_MIN_MOVE = 5          # pixels
BOX_MAX_AREA = 0.5
MAX_OBJECTS = 8
SEED = 0
FRAME = 256
BAD_WORDS = {"scene", "robot", "task", "wall", "walls", "background", "floor", "table", "tabletop", "counter",
             "countertop", "kitchen", "arm", "gripper", "image", "room", "photo", "picture"}
# Words that show a label is a piece of a sentence rather than an object name, as in "there are also
# red green" or "blue towel and the blue towel is on".
SENTENCE_WORDS = {"and", "or", "is", "are", "there", "also", "with", "which", "that", "this", "it", "on", "in",
                  "of", "to", "from", "at", "near", "next", "by", "for", "some", "other", "its"}
VAGUE_WORDS = {"object", "objects", "item", "items", "thing", "things", "stuff", "something", "various"}
MAX_LABEL_WORDS = 3


ARTICLES = ("a", "an", "the")
RARE_WORD = 100       # a word seen in fewer label occurrences than this is most likely a broken token
WORD_COUNTS: dict = {}   # filled by load_ecot


def clean_label(label: str, word_counts: dict | None = None):
    """The object name in an ECoT box label, or None if the label is not a clean object name."""
    words = re.sub(r"[^a-z0-9\- ]", " ", label.lower()).split()
    while words and words[0] in ARTICLES:
        words = words[1:]
    n = len(words)
    if n >= 2 and n % 2 == 0 and words[: n // 2] == words[n // 2:]:
        words = words[: n // 2]                     # "can can" -> "can", "toy carrot toy carrot" -> "toy carrot"
    words = [w for i, w in enumerate(words) if i == 0 or w != words[i - 1]]   # "wooden cup cup" -> "wooden cup"
    if (not words or len(words) > MAX_LABEL_WORDS or len(set(words)) < len(words)
            or any(w in ARTICLES or w in BAD_WORDS or w in SENTENCE_WORDS or w in VAGUE_WORDS for w in words)):
        return None                                 # an article inside means two labels run together
    if word_counts is not None and any(word_counts.get(w, 0) < RARE_WORD for w in words):
        return None
    return " ".join(words)


def valid_point(p):
    return p is not None and len(p) == 2 and 0 <= p[0] < FRAME and 0 <= p[1] < FRAME


def frame_objects(step_boxes):
    """Cleaned (label, box) pairs of one raw step, boxes clipped to the frame."""
    out = []
    for _score, label, b in step_boxes or []:
        name = clean_label(label, WORD_COUNTS)
        if name is None:
            continue
        x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(FRAME, b[2]), min(FRAME, b[3])
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        out.append((name, (x1, y1, x2, y2)))
    return out


def load_ecot(paths: Paths, keys: set):
    t0 = time.time()
    raw = orjson.loads((paths.raw_ecot / ECOT_FILE).read_bytes())
    out = {}
    for abs_path, eps in raw.items():
        rel = ecot_rel_path(abs_path)
        for ep_id, e in eps.items():
            k = ecot_key(rel, int(ep_id))
            if k in keys:
                f = e["features"]
                out[k] = dict(bboxes=f.get("bboxes"), gripper=f.get("gripper_position"), prims=f.get("move_primitive"),
                              n_steps=e["metadata"]["n_steps"])
    # Word counts over every label in the file, for the rare-word rule of clean_label.
    counts, cache = collections.Counter(), {}
    for eps in raw.values():
        for e in eps.values():
            for step in e["features"].get("bboxes") or []:
                for _, label, _ in step:
                    if label not in cache:
                        cache[label] = clean_label(label)
                    if cache[label]:
                        counts.update(cache[label].split())
    del raw
    WORD_COUNTS.clear()
    WORD_COUNTS.update(counts)
    print(f"   ECoT: {len(out)} of {len(keys)} episodes read in {time.time() - t0:.0f} s", flush=True)
    return out


def candidates(episodes, ecot, stats):
    """For each kind, the list of (episode, frame, payload) that could make a record."""
    cand = {k: [] for k in TRAIN_TARGETS}
    for e in episodes:
        lab = ecot.get(e["ecot_key"])
        if lab is None:
            stats["episodes_without_ecot"] += 1
            continue
        L, bb, gp = e["length"], lab["bboxes"], lab["gripper"]
        if lab["n_steps"] != L + 2:
            stats["episodes_length_mismatch"] += 1
            continue
        for j in range(L):
            s = j + 1
            if bb is not None:
                objs = frame_objects(bb[s])
                if objs:
                    names = []
                    for n, b in sorted(objs, key=lambda o: (o[1][0], o[1][1])):
                        if n not in names:
                            names.append(n)
                    cand["objects"].append((e["episode_index"], j, names[:MAX_OBJECTS]))
                    count = collections.Counter(n for n, _ in objs)
                    ok = [(n, b) for n, b in objs if count[n] == 1
                          and (b[2] - b[0]) * (b[3] - b[1]) <= BOX_MAX_AREA * FRAME * FRAME]
                    if ok:
                        cand["box"].append((e["episode_index"], j, ok))
            if gp is not None:
                if valid_point(gp[s]):
                    cand["point"].append((e["episode_index"], j, tuple(gp[s])))
                if j + TRACE_STEPS[-1] <= L - 1:
                    pts = [gp[s + k] for k in TRACE_STEPS]
                    if all(valid_point(p) for p in pts):
                        a = np.array(pts, float)
                        if np.abs(a - a[0]).max() >= TRACE_MIN_MOVE:
                            cand["trace"].append((e["episode_index"], j, [tuple(p) for p in pts]))
                        else:
                            stats["traces_too_still"] += 1
    return cand


def make_turn(kind, payload, ep, j):
    if kind == "objects":
        return Q_OBJECTS, ", ".join(payload)
    if kind == "box":
        name, b = sorted(payload)[int(stable_unit(f"bridgebox/{ep}/{j}") * len(payload))]
        return Q_BOX.format(f"the {name}"), fmt_box(*b, FRAME, FRAME)
    if kind == "point":
        return Q_GRIPPER, fmt_point(*payload, FRAME, FRAME)
    return Q_TRACE, fmt_trace(payload, FRAME, FRAME)


def frame_locations(paths: Paths, wanted: set):
    """(episode, frame) -> (chunk, offset, size) in the frame store."""
    out = {}
    eps = sorted({e for e, _ in wanted})
    for c in sorted({e // CHUNK_SIZE for e in eps}):
        t = pq.read_table(paths.chunk_table(c), columns=["episode_index", "frame_index", "jpeg_offset", "jpeg_size"])
        t = t.filter(pc.is_in(t["episode_index"], pa.array(eps)))
        for e, f, o, s in zip(*(t[k].to_pylist() for k in ("episode_index", "frame_index", "jpeg_offset", "jpeg_size"))):
            if (e, f) in wanted:
                out[(e, f)] = (c, o, s)
    return out


def draw_sheet(paths: Paths, recs, out_path, per_kind=6):
    """Records with their answers parsed back from the text and drawn on the frame, at 2x."""
    from PIL import Image, ImageDraw

    from common import contact_sheet
    from loader import FrameStore
    store = FrameStore(paths)
    rng = np.random.default_rng(SEED)
    imgs, caps = [], []
    for kind in ("objects", "box", "point", "trace"):
        pool = [r for r in recs if r["task"] == kind and r["split"] == "train"]
        for i in rng.choice(len(pool), min(per_kind, len(pool)), replace=False) if pool else []:
            r = pool[int(i)]
            c = int(r["image_tar"].split("chunk-")[1][:3])
            im = Image.fromarray(store.image(c, r["image_offset"], r["image_size"])).resize((512, 512), Image.Resampling.NEAREST)
            d = ImageDraw.Draw(im)
            q, a = r["turns"][0]["q"], r["turns"][0]["a"]
            g = lambda v: v / 1000 * 512
            if kind == "box":
                b = parse_box(a)
                d.rectangle([g(b[0]), g(b[1]), g(b[2]), g(b[3])], outline=(255, 0, 0), width=3)
            elif kind in ("point", "trace"):
                pts = [(g(x), g(y)) for x, y in parse_points(a)]
                if len(pts) > 1:
                    d.line(pts, fill=(255, 255, 0), width=3)
                for k, (x, y) in enumerate(pts):
                    col = (255, 0, 0) if k == 0 else (255, 255, 0)
                    d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=col, width=3)
            imgs.append(np.asarray(im))
            short = q.replace("Answer with a box.", "").replace("Answer with a point.", "").replace("Answer with five points.", "")
            caps.append(f"{r['image_key']} {kind}: {short.strip()[:60]}\n{a[:80]}")
    if imgs:
        contact_sheet(imgs, caps, cols=4, out=out_path)
    return len(imgs)


def coordinate_check(paths: Paths, checks: Checks, ecot: dict, episodes: list):
    """Raw ECoT coordinates against the 256 x 256 frame, and the gripper's pixel position against
    the robot state, on the first 2,000 training episodes."""
    inside = total = 0
    gx, gy, st = [], [], []
    state_rows = {}
    for e in episodes[:2000]:
        lab = ecot.get(e["ecot_key"])
        if not lab or lab["bboxes"] is None or lab["gripper"] is None or lab["n_steps"] != e["length"] + 2:
            continue
        for step in lab["bboxes"]:
            for _, _, b in step:
                total += 1
                inside += 0 <= b[0] < b[2] <= FRAME and 0 <= b[1] < b[3] <= FRAME
        state_rows[e["episode_index"]] = [(j, lab["gripper"][j + 1]) for j in range(e["length"])]
    for c in sorted({ep // CHUNK_SIZE for ep in state_rows}):
        t = pq.read_table(paths.chunk_table(c), columns=["episode_index", "frame_index", "observation.state"])
        t = t.filter(pc.is_in(t["episode_index"], pa.array(sorted(state_rows))))
        s = t["observation.state"].combine_chunks().values.to_numpy(zero_copy_only=False).reshape(len(t), -1)
        idx = {(e, f): i for i, (e, f) in enumerate(zip(t["episode_index"].to_pylist(), t["frame_index"].to_pylist()))}
        for ep in state_rows:
            if ep // CHUNK_SIZE != c:
                continue
            for j, p in state_rows[ep]:
                if valid_point(p) and (ep, j) in idx:
                    gx.append(p[0]); gy.append(p[1]); st.append(s[idx[(ep, j)], STATE_KEEP[:3]])
    checks.info("ECoT boxes inside the 256 x 256 frame (first 2,000 train episodes)",
                dict(boxes=total, inside=inside, share=round(inside / max(1, total), 4)))
    if len(gx) > 100:
        st = np.array(st)
        corr = {f"pixel_{a}_vs_state_{n}": round(float(np.corrcoef(v, st[:, k])[0, 1]), 3)
                for a, v in (("x", gx), ("y", gy)) for k, n in enumerate("xyz")}
        checks.info("gripper pixel position against robot state: correlation (a strong value on each pixel "
                    "axis means the labels follow the arm)", corr)
        checks.check("the gripper's pixel x and y each correlate with some state axis (|r| >= 0.3)",
                     max(abs(v) for k, v in corr.items() if "pixel_x" in k) >= 0.3
                     and max(abs(v) for k, v in corr.items() if "pixel_y" in k) >= 0.3, len(gx))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--partial", action="store_true", help="for tests: the store holds only some episodes")
    args = ap.parse_args()
    paths = Paths()
    banner("P12 Bridge grounding", paths)
    checks = Checks("p12_bridge", paths)
    t0 = time.time()
    stats = collections.Counter()

    et = pq.read_table(paths.store_meta / "episode_table.parquet").to_pylist()
    by_split = {s: [e for e in et if e["split"] == s] for s in ("train", "val")}
    ecot = load_ecot(paths, {e["ecot_key"] for e in by_split["train"] + by_split["val"]})

    recs, chosen_all = [], {}
    for split, targets, out_split in (("train", TRAIN_TARGETS, "train"), ("val", HELDOUT_TARGETS, "heldout")):
        cand = candidates(by_split[split], ecot, stats)
        rng = np.random.default_rng(SEED + (split == "val"))
        for kind, target in targets.items():
            pool = cand[kind]
            n = min(target, len(pool))
            checks.info(f"{split} {kind}: candidate frames / taken", dict(candidates=len(pool), taken=n, target=target))
            if not args.partial:
                checks.check(f"{split} {kind}: the target of {target:,} is reached", n == target, n)
            for i in sorted(rng.choice(len(pool), n, replace=False).tolist()):
                ep, j, payload = pool[i]
                q, a = make_turn(kind, payload, ep, j)
                chosen_all.setdefault((ep, j), []).append(len(recs))
                recs.append(dict(id=f"bridge-{out_split}/{kind}/{ep:06d}-{j:03d}", source="bridge", group="A",
                                 task=kind, split=out_split, licence=SOURCES["bridge"][2], turns=[dict(q=q, a=a)],
                                 width=FRAME, height=FRAME, image_key=f"{ep}/{j}", dhash=0))
    coordinate_check(paths, checks, ecot, by_split["train"])
    del ecot

    where = frame_locations(paths, set(chosen_all))
    missing = [k for k in chosen_all if k not in where]
    checks.check("every chosen frame is in the frame store", not missing, f"{len(missing)} missing, e.g. {missing[:3]}")
    for k, idx in chosen_all.items():
        if k in where:
            c, o, s = where[k]
            for i in idx:
                recs[i].update(image_tar=f"datasets/bridge_jpeg/frames/chunk-{c:03d}.tar", image_offset=o, image_size=s)
    recs = [r for r in recs if "image_tar" in r]
    table = pa.Table.from_pylist(recs, schema=record_schema())
    write_parquet(table, paths.imagetext / "records" / "bridge.parquet")

    # Checks.
    train_eps = {e["episode_index"] for e in by_split["train"]}
    val_eps = {e["episode_index"] for e in by_split["val"]}
    rec_ep = [(r["split"], int(r["image_key"].split("/")[0])) for r in recs]
    checks.check("training records come only from train episodes", all(e in train_eps for s, e in rec_ep if s == "train"))
    checks.check("held-out records come only from val episodes", all(e in val_eps for s, e in rec_ep if s == "heldout"))
    nums = [v for r in recs for v in (parse_box(r["turns"][0]["a"]) or []) if r["task"] == "box"]
    nums += [v for r in recs if r["task"] in ("point", "trace") for p in parse_points(r["turns"][0]["a"]) for v in p]
    checks.check("every coordinate in the answers is on the 0-1000 grid", all(0 <= v <= 1000 for v in nums), len(nums))
    checks.info("frames dropped or labels skipped", dict(stats))

    n = draw_sheet(paths, recs, paths.checks / "p12_bridge_grounding.png")
    checks.look("p12_bridge_grounding.png", f"{n} training records with their answers drawn on the frame "
                "(red box; red ring = the gripper point, or the first point of a trace, yellow = the rest of the trace); check that boxes sit on the named "
                "objects and the ring on the gripper")

    counts = collections.Counter((r["split"], r["task"]) for r in recs)
    report = dict(task="bridge", source="bridge", records=len(recs), turns=len(recs), images=len(chosen_all),
                  tar_bytes=0, by_split_and_kind={f"{s}/{k}": v for (s, k), v in sorted(counts.items())},
                  heldout=sum(v for (s, _), v in counts.items() if s == "heldout"), seconds=round(time.time() - t0, 1))
    atomic_write_json(paths.imagetext / "reports" / "bridge.json", report)
    print(json.dumps(report["by_split_and_kind"]))
    checks.finish()


if __name__ == "__main__":
    main()
