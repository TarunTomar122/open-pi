# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Run v2's repairs of the training image-text records, on top of grip_frozen.py. imagetext_loader.ImageTextRecords(fixes=True) calls `repair`.

Left out, all Bridge grounding:
  camera    questions whose gripper point disagrees with the other episodes of the same scene (grip_camera.py, grip_camera.csv)
  stop      "How will the robot move in the next 0.6 seconds?" -> "stop" where the arm moves STILL_CM or more, or turns STILL_RAD or more, in
            these 0.6 seconds. The answers follow ECoT's moves, which count from 3 cm. bridge_rest.csv lists the frames where "stop" is true.
  objects   "What objects are in the scene?" with one name only (no scene holds one thing), or with a name that no box question of the
            episode holds. The box questions passed the second detector (p12_verify.py), the lists did not.
  repeat    the same question about the same frame, in the first 250,000 records and again in the large set. The later copy stays: its rules
            are stricter.
Rewritten (counted in turns):
  story     RefSpatial's 2D photos: the turns that put the reader in a scene ("You are a hiker ...") or speak of axes, an origin or percentages,
            and hold a point or a decimal number, are taken out of their record. A language model wrote them from points given as (y, x) with y
            counted upwards; the points were then turned into ours, its conclusions were not ("(632, 622) ... move 62.2 percent to the right").
            Those without such a number stay: their left, right, above and below are as often right as in the other turns. The turns that say
            "point coordinates" go too ("The tree is located at point coordinates, so you should ..."; 203 turns that the rule above leaves).
  prefix    Visual7W's questions begin with "Question: ", and its answers and half of A-OKVQA's with "Answer: ", which batches.Prompter adds
            itself. A-OKVQA's questions ask for "Answer: <answer>", and the Prompter's own word gives that.

The records on disk, the held-out records and v1's runs stay as they are.

  python record_fixes.py [--root <root>]          makes bridge_rest.csv again from the records and the frame store's states
"""
from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grip_frozen  # noqa: E402

CAMERA = Path(__file__).with_name("grip_camera.csv")
REST = Path(__file__).with_name("bridge_rest.csv")
STILL_CM, STILL_RAD, AHEAD = 0.8, 0.05, 3          # AHEAD: frames, as p12_bridge_big.MOVE_HORIZON
PREFIXED = ("visual7w", "aokvqa")
STORIES = ("refspatial2d",)
STORY = r"\bYou\b|\b[Yy]our\b|\byou (are|were)\b|\bax[ie]s\b|\borigin\b|\bpercent\b|(^|[^\d.])[01]?\.\d"          # in RE2, for pyarrow
NUMBER = r"\(\d+, ?\d+\)|\.\d"         # a STORY turn goes only with one of these in its question or answer
BLANK = r"(?i)\bpoint coordinates\b"       # the model's own template words, most of them with the point left out: goes with or without a number

_ID = re.compile(r"/(\d+)-(\d+)")                  # ".../<episode>-<frame>", a box of the large set has "-<name>" after it
_BOX = re.compile(r"Where is the (.+)\? Answer with a box\.")
_PAIR = re.compile(r"In the image, (?:is the (.+?) to the left or to the right of the (.+?)\?|which is closer to the gripper, the (.+?) or the (.+?)\?)")


def named(task: str, q: str) -> list[str]:
    """The objects that a question with checked boxes names."""
    m = _BOX.match(q) if task == "box" else _PAIR.match(q)
    return [x for x in m.groups() if x] if m else []


def read_rest(path=REST) -> set[tuple[int, int]]:
    with open(path, newline="") as f:
        return {(int(r["episode"]), int(r["frame"])) for r in csv.DictReader(f)}


def faulty(ids, tasks, qs, answers, camera, rest) -> np.ndarray:
    """What is wrong with each Bridge record: "camera", "stop", "objects" or "". One whose id names no frame (made-up data) is not judged."""
    out = np.full(len(ids), "", dtype=object)
    at = [tuple(map(int, m.groups())) if (m := _ID.search(i)) else None for i in ids]
    boxed = collections.defaultdict(set)
    for x, t, q in zip(at, tasks, qs):
        if x and t in ("box", "left_right", "closer"):
            boxed[x[0]].update(named(t, q))
    out[grip_frozen.touched(tasks, ids, camera)] = "camera"
    for i, (t, a) in enumerate(zip(tasks, answers)):
        if at[i] is None:
            continue
        if t == "move" and a == "stop" and at[i] not in rest:
            out[i] = "stop"
        elif t == "objects" and (len(names := a.split(", ")) < 2 or not boxed[at[i][0]].issuperset(names)):
            out[i] = "objects"
    return out


def repeats(frames, qs) -> np.ndarray:
    """Which records ask a question that a later record asks about the same frame."""
    last = {k: i for i, k in enumerate(zip(frames, qs))}
    return np.array([last[k] != i for i, k in enumerate(zip(frames, qs))], bool)


def no_prefix(turns: pa.ListArray, which: np.ndarray) -> tuple[pa.ListArray, int]:
    """The turns with "Question: " and "Answer: " taken off the front in the records of `which`, and how many turns that changed."""
    off = turns.offsets.to_numpy()
    here = pa.array(np.repeat(which, np.diff(off)))
    flat = turns.flatten()
    new, hits = [], []
    for name, head in (("q", "^Question: "), ("a", "^Answer: ")):
        x = flat.field(name)
        hit = pc.and_(here, pc.match_substring_regex(x, head))
        hits.append(hit)
        new.append(pc.if_else(hit, pc.replace_substring_regex(x, head, ""), x))
    return pa.ListArray.from_arrays(pa.array(off - off[0], pa.int32()), pa.StructArray.from_arrays(new, ["q", "a"])).cast(turns.type), pc.sum(pc.or_(*hits)).as_py() or 0


def no_stories(turns: pa.ListArray, which: np.ndarray) -> tuple[pa.ListArray, int]:
    """The turns without the STORY ones that hold a NUMBER and without the BLANK ones, in the records of `which` (a record may be left with
    none), and how many that were."""
    off = turns.offsets.to_numpy()
    flat = turns.flatten()
    story, number, blank = (pc.or_(*(pc.match_substring_regex(flat.field(k), r) for k in "qa")).to_numpy(zero_copy_only=False) for r in (STORY, NUMBER, BLANK))
    stay = ~((story & number | blank) & np.repeat(which, np.diff(off)))
    new = np.r_[0, np.cumsum(stay)][off - off[0]]
    return pa.ListArray.from_arrays(pa.array(new, pa.int32()), flat.filter(pa.array(stay))).cast(turns.type), int((~stay).sum())


def repair(t: pa.Table) -> tuple[pa.Table, dict[str, int]]:
    """The training records without the faulty ones, in the same order, and {fault: records} ("story", "prefix": turns)."""
    n = collections.Counter()
    at = np.flatnonzero(pc.equal(t["source"], "bridge").to_numpy())
    if len(at):
        b = t.select(["id", "task", "turns", "image_tar", "image_offset"]).take(pa.array(at))
        turns = b["turns"].combine_chunks()
        if len(turns.flatten()) != len(b):
            raise ValueError("a Bridge grounding record holds one question")
        ids, tasks = b["id"].to_pylist(), b["task"].to_pylist()
        qs, answers = (turns.flatten().field(k).to_pylist() for k in "qa")
        why = faulty(ids, tasks, qs, answers, grip_frozen.read_list(CAMERA), read_rest())
        ok = np.flatnonzero(why == "")
        tars, offs = b["image_tar"].to_pylist(), b["image_offset"].to_pylist()
        why[ok[repeats([(tars[i], offs[i]) for i in ok], [qs[i] for i in ok])]] = "repeat"
        n.update(w for w in why.tolist() if w)
        stay = np.ones(len(t), bool)
        stay[at[why != ""]] = False
        t = t.filter(pa.array(stay))
    for fault, sources, fix in (("story", STORIES, no_stories), ("prefix", PREFIXED, no_prefix)):
        which = pc.is_in(t["source"], value_set=pa.array(sources)).to_numpy()
        if which.any():
            turns, n[fault] = fix(t["turns"].combine_chunks(), which)
            t = t.set_column(t.schema.get_field_index("turns"), "turns", turns)
    empty = np.diff(t["turns"].combine_chunks().offsets.to_numpy()) == 0
    if empty.any():
        n["no turn left"] = int(empty.sum())
        t = t.filter(pa.array(~empty))
    return t, {k: v for k, v in n.items() if v}


# ---------------------------------------------------------------- bridge_rest.csv

def rests(S: np.ndarray, j: int) -> bool:
    """The arm neither moves nor turns in frames j ... j + AHEAD. S: x, y, z (metres), roll, pitch, yaw per frame."""
    d = S[j:j + AHEAD + 1, :6] - S[j, :6]
    turn = np.abs(np.angle(np.exp(1j * d[:, 3:])))
    return bool(np.linalg.norm(d[:, :3], axis=1).max() * 100 < STILL_CM and turn.max() < STILL_RAD)


def main():
    import pyarrow.parquet as pq
    from common import Paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REST)
    a = ap.parse_args()
    paths = Paths(a.root)
    rec = paths.imagetext / "records"
    ask = collections.defaultdict(set)
    for f in [rec / "bridge_verified.parquet", *sorted((rec / "d7").glob("*.parquet"))]:
        t = pq.read_table(f, columns=["id", "task", "turns"])
        for i, task, turns in zip(*(t[c].to_pylist() for c in t.column_names)):
            if task == "move" and turns[0]["a"] == "stop":
                e, j = map(int, _ID.search(i).groups())
                ask[e].add(j)
    S = grip_frozen.positions(paths.store, ask, 6)
    rows = [(e, j) for e in sorted(ask) for j in sorted(ask[e]) if rests(S[e], j)]
    with open(a.out, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("episode", "frame"), *rows])
    print(f'{sum(map(len, ask.values())):,} "stop" answers, {len(rows):,} of them true -> {a.out}')


if __name__ == "__main__":
    main()
