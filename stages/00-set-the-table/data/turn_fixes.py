# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Run v2's repairs of single questions and answers in the training image-text records. imagetext_loader.ImageTextRecords calls `repair` where it is
told to leave out the frozen gripper points (frozen_grip=True, as train.py does for run v2 only), after every rule that drops whole records. The
records on disk, the held-out records and v1's runs stay as they are.

Taken out (a record left without a turn goes too):
  box     LIBERO boxes with a side more than STRETCH times the median for the same object in the same scene: 12 of 12 looked at lay over other
          objects, most likely from one stray pixel in the object's mask. libero_boxes.csv lists them with their answers, so a box that is built
          again, and comes out different, is not on the list any more.
  side    RefSpatial's 2D photos whose text puts the thing on one side of the picture ("... at upper left", its own wording) and whose point is on the other
          side: 5 of 9 looked at were on the wrong thing.
  pair    Bridge comparisons in which one name holds the other: "is the green cube to the left or to the right of the cube?" has no one answer.
Rewritten:
  plural  RefSpatial's simulated scenes ask for "several points" and give one: the question now asks for one.
  glued   RefSpatial's 2D photos hold two prompts in one question ("Point to the cup.Point to the cup in the image."): the second one stays.
  list    Bridge's "What objects are in the scene?": the lists hold only the names a detector confirmed and miss clear objects (8 of 8 looked at).
          The question now asks for some of the objects, which is what the answer gives.

Counts on the real records, 26 December 2026: stages/00-set-the-table/data/README.md.

  python turn_fixes.py [--root <root>]          makes libero_boxes.csv again from the LIBERO records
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

BOXES = Path(__file__).with_name("libero_boxes.csv")
STRETCH, LEAST = 1.5, 5                 # LEAST: boxes of an object in a scene before their median says anything
Q_ALL, Q_SOME = "What objects are in the scene?", "Name some objects visible in the scene."

_BOX = re.compile(r"Where is the (.+)\? Answer with a box\.")
_FOUR = re.compile(r"\[(\d+), (\d+), (\d+), (\d+)\]")
_PAIR = re.compile(r"In the image, (?:is the (.+?) to the left or to the right of the (.+?)\?|which is closer to the gripper, the (.+?) or the (.+?)\?)")
_MANY = re.compile(r"\b(?:several|some|a few|multiple|a couple of) (point|location|spot|place|position|area)(?:s|a)\b")      # "some placea": a slip of the set
_AN = re.compile(r"\ba (?=area\b)")
_ONE_POINT = re.compile(r"\(\d+, \d+\)")
_POINT = re.compile(r"\((\d+), (\d+)\)")
_SIDE = re.compile(r" at (?:(upper|lower) ?)?(left|right|center)?\b")
_GLUE = re.compile(r"^[^?.]*[?.](?: Please provide its 2D coordinates\.)?(?=(?:Point|Locate|Find|Identify|Select|Choose|Pinpoint|Mark|Where|Can|What)\b)")
# what makes a rule look at a turn at all, in RE2 (no look-ahead), so that Python reads few of the millions
MAY_BE_MANY = r"\b(several|some|a few|multiple|a couple of) (point|location|spot|place|position|area)(s|a)\b"
MAY_BE_GLUED = r"[?.](Point|Locate|Find|Identify|Select|Choose|Pinpoint|Mark|Where|Can|What)\b"
MAY_HAVE_SIDE = r" at (upper|lower|left|right)"


def one_point(q: str, a: str) -> str:
    """The question about one point where the answer is one."""
    return _AN.sub("an ", _MANY.sub(r"a \1", q)) if _ONE_POINT.fullmatch(a.strip()) else q


def unglue(q: str) -> str:
    """The second of two prompts that stand in one question without a space between them."""
    return _GLUE.sub("", q)


def wrong_side(q: str, a: str) -> bool:
    """The question names one side of the picture and the answer is one point well on the other. A question with points of its own is not judged."""
    p = _POINT.findall(a)
    if len(p) != 1 or _POINT.search(q) or not (m := _SIDE.search(q)):
        return False
    x, y = map(int, p[0])
    return bool((m[2] == "left" and x > 667) or (m[2] == "right" and x < 333) or (m[1] == "upper" and y > 650) or (m[1] == "lower" and y < 400))


def one_in_the_other(q: str) -> bool:
    """A comparison of two names, all words of one of which are in the other."""
    m = _PAIR.match(q)
    a, b = (set(x.split()) for x in m.groups() if x) if m else (set(), set())
    return a < b or b < a


def stretched(scenes, qs, answers, limit: float = STRETCH, least: int = LEAST) -> np.ndarray:
    """Which box answers have a side over `limit` times the median side of the same object in the same scene."""
    at, size = collections.defaultdict(list), {}
    for i, (s, q, a) in enumerate(zip(scenes, qs, answers)):
        if (m := _BOX.match(q)) and (b := _FOUR.fullmatch(a)):
            x1, y1, x2, y2 = map(int, b.groups())
            at[s, m[1]].append(i)
            size[i] = (x2 - x1, y2 - y1)
    out = np.zeros(len(qs), bool)
    for v in at.values():
        if len(v) >= least:
            wh = np.array([size[i] for i in v], float)
            out[v] = (wh / np.maximum(np.median(wh, 0), 1)).max(1) > limit
    return out


def read_boxes(path=BOXES) -> set[tuple[str, str, str]]:
    """{(record, object, answer)} of the stretched LIBERO boxes."""
    with open(path, newline="") as f:
        return {(r["record"], r["object"], r["answer"]) for r in csv.DictReader(f)}


def repair(ids, source: np.ndarray, task: np.ndarray, turns: pa.ListArray) -> tuple[np.ndarray, pa.ListArray, dict[str, int]]:
    """The training records' ids, sources, tasks and turns -> (bool per record: it still has a turn, the turns of those records,
    {rule: turns it took out or rewrote}). The records that stay keep their order."""
    off = turns.offsets.to_numpy()
    flat, off = turns.flatten(), off - off[0]
    q, a = flat.field("q"), flat.field("a")
    rec = np.repeat(np.arange(len(turns)), np.diff(off))
    stay, n = np.ones(len(flat), bool), collections.Counter()
    new_q: dict[int, str] = {}

    def of(name, column=None, pattern=None, tasks=None) -> np.ndarray:
        """The turns of a source (and of these tasks) whose text matches the pattern."""
        which = source == name
        if tasks is not None:
            which = which & np.isin(task, tasks)
        at = np.flatnonzero(which[rec])
        if pattern is None or not len(at):
            return at
        return at[pc.match_substring_regex(column.take(pa.array(at)), pattern).to_numpy(zero_copy_only=False)]

    def texts(at):
        return zip(at.tolist(), q.take(pa.array(at)).to_pylist(), a.take(pa.array(at)).to_pylist())

    def out(i, why):
        if stay[i]:
            stay[i] = False
            n[why] += 1

    def ask(i, old, new, why):
        if new != old:
            new_q[i] = new
            n[why] += 1

    at = of("libero", q, r"Answer with a box\.$")
    if len(at):
        bad = read_boxes()
        names = ids.take(pa.array(rec[at])).to_pylist()
        for (i, x, y), r in zip(texts(at), names):
            if (m := _BOX.match(x)) and (r, m[1], y) in bad:
                out(i, "box")
    for i, x, y in texts(of("refspatial2d", q, MAY_HAVE_SIDE)):
        if wrong_side(x, y):
            out(i, "side")
    for i, x, _ in texts(of("refspatial2d", q, MAY_BE_GLUED)):
        if stay[i]:
            ask(i, x, unglue(x), "glued")
    for i, x, y in texts(of("refspatial", q, MAY_BE_MANY)):
        ask(i, x, one_point(x, y), "plural")
    for i, x, _ in texts(of("bridge", tasks=("left_right", "closer"))):
        if one_in_the_other(x):
            out(i, "pair")
    for i, x, _ in texts(of("bridge", tasks=("objects",))):
        ask(i, x, Q_SOME if x == Q_ALL else x, "list")
    if new_q:
        at = np.array(sorted(new_q))
        mask = np.zeros(len(flat), bool)
        mask[at] = True
        q = pc.replace_with_mask(q, pa.array(mask), pa.array([new_q[i] for i in at.tolist()], q.type))
    if not n:
        return np.ones(len(turns), bool), turns, {}
    left = np.r_[0, np.cumsum(stay)][off]
    keep = np.diff(left) > 0
    if (~keep).any():
        n["records left without a turn"] = int((~keep).sum())
    both = pa.StructArray.from_arrays([q, a], ["q", "a"]).filter(pa.array(stay))
    return keep, pa.ListArray.from_arrays(pa.array(np.r_[0, left[1:][keep]], pa.int32()), both).cast(turns.type), dict(n)


# ---------------------------------------------------------------- libero_boxes.csv

def find_boxes(files) -> list[tuple[str, str, str]]:
    """The stretched boxes of the LIBERO record files. A scene is a demonstration file: image_key "<file>.hdf5#<demo>/<frame>"."""
    import pyarrow.parquet as pq
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["id", "task", "split", "turns", "image_key"])
        for i, task, split, turns, key in zip(*(t[c].to_pylist() for c in t.column_names)):
            if split == "train":
                rows += [(i, key.split("#")[0], x["q"], x["a"]) for x in turns]
    bad = stretched([r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows])
    return [(rows[k][0], _BOX.match(rows[k][2])[1], rows[k][3]) for k in np.flatnonzero(bad)]


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import Paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=BOXES)
    a = ap.parse_args()
    rows = find_boxes(sorted((Paths(a.root).imagetext / "records").glob("libero-*.parquet")))
    with open(a.out, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("record", "object", "answer"), *rows])
    print(f"{len(rows):,} stretched boxes in {len({r[0] for r in rows}):,} records -> {a.out}")


if __name__ == "__main__":
    main()
