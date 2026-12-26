"""Faults of single episodes in the two-arm sets, the YAM value pairs and Human-1M, found by checking every episode of them on 26 December 2026.
The loader (v2_frames.V2Frames) puts them right as it reads a store; nothing on disk changes.

episode_fixes.csv names an episode by its number in the source dataset (src_episode; agibot's numbers start again in every source_task), so the list
holds after a new packing, and gives its instruction: an episode with another one is not the one that was looked at, and is left alone. fix is

  drop    the episode leaves, in every split. Why:
            drift         the main video slides away from the arm, 0.6 to 3 s by the end (fineart, 52)
            twice         the same recording under another number (fineart, 70). The copy in validation stays, else the first one; where the
                          copies have different tasks none does. This also ends three recordings that sat in both training and validation
            wrong task    the task names another job than the one in the video (fineart 1, yam_abc 1, yam_molmoact 12)
            wrong arm     the text names one arm, the other one works, and the text is not of the plain kind that "arm" can repair (agibot, 30)
            false win     marked a success, but nothing happens (robocolosseum_yam, 2); its partner in the pair goes with it (2 more)
  arm     "left arm" becomes "right arm" in the instruction: the left arm is still (under 1.3 cm in the clip), the right one does the work
          (agibot's task 508, 477)
  skip    rows first ... last - 1 (5 Hz) are not drawn: the commands point more than 45 degrees away from the arm for 1.6 s or more, which is an
          arm that is off, blocked or held (yam_abc, 227 stretches in 198 episodes)

By rule, not by list:
  - yam_abc's subtask "trim" is the annotators' word for "cut this out" (people reach in): its rows are skipped as a "mistake" is (29 episodes).
    yam.segments does the same for the next packing.
  - agibot's texts that lost their object or were never filled in (`agibot_text`): 754 "grasp the left arm with ..." and 35 with "var:...".
  - Human-1M: an episode none of whose step texts shares a word with its task is served with the task alone (`steps_off_task`): of 14 looked at 3
    named clearly the wrong object ("pick out the oranges": "pick up lemon"), and a step is trained both as an instruction and as an answer.

fineart's cameras: in FINEART_SWAPPED_WRISTS the source has the left arm's wrist camera under the right one's name and the reverse. The packers keep
the source's order (wrist_pair.py holds new wrist pictures against the old ones, and would refuse a shard that was turned), and the loader alone turns
the views, of the old pictures and of the new ones alike.
"""
from __future__ import annotations

import collections
import csv
import re
from functools import lru_cache
from pathlib import Path

import pyarrow as pa

FILE = Path(__file__).with_name("episode_fixes.csv")
TRIM = "trim"
# Source episodes. The motion in each half of the wrist picture was held against each arm's: every one of 4 to 8 windows says swapped (26 December).
FINEART_SWAPPED_WRISTS = frozenset((
    31968, 32004, 32087, 32090, 32105, 32145, 32296, 32301, 32474, 32476, 32488, 32496, 32519, 32528, 32543, 32548, 32617, 32624,
    34222, 34250, 34256, 34261, 34263, 34277, 34293, 34300, 34317, 34355, 34376, 34380, 34396, 34412, 34417, 34467, 34474, 34479,
))

_GRASP = re.compile(r"^grasp the (left|right) arm with (?:the )?(.+)$")
_HAND = re.compile(r"^(?:left|right|other) (?:hand|arm|gripper)$")
_UNFILLED = re.compile(r"\bvar(?:iable)?:\s*\S", re.I)

# Words that say nothing about which thing a step or a task is about.
_EMPTY = set("the a an of to in on onto into and with by one each it them then from at for up down out off left right hand hands both one while so that all is are "
             "place pick put hold take using use until over its their other another between top side table".split())


def plain(text) -> str:
    return " ".join((text or "").lower().split()).rstrip(". ")


def _stem(w: str) -> str:
    """"plates", "plate" -> "plat"; "berries" -> "berry"; "shoes", "shoe" -> "sho"; "glasses", "glass" -> "glas"."""
    w = re.sub(r"ies$", "y", w) if w.endswith("ies") else re.sub(r"(es|s|ing|ed)$", "", w)
    return re.sub(r"(.)\1$", r"\1", w.rstrip("e") if len(w) > 3 else w)


def words(text: str) -> set[str]:
    """The words of a text that name something, without their endings."""
    return {_stem(w) for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in _EMPTY and len(w) > 2}


def steps_off_task(task: str, steps) -> bool:
    """No step text shares a word with the task."""
    return bool(steps) and not words(task) & set().union(*map(words, steps))


def agibot_text(text: str) -> str | None:
    """An agibot instruction put right, or None if it cannot be: "grasp the left arm with red canvas tote bag" -> "grasp the red canvas tote bag with
    the left arm" (the named arm is the one that moves); "grasp the left arm with the left hand" names no object, and "pick up a var:g1qv..." neither."""
    if _UNFILLED.search(text):
        return None
    m = _GRASP.match(plain(text))
    if not m:
        return text
    return None if _HAND.match(m[2]) else f"grasp the {m[2]} with the {m[1]} arm"


@lru_cache(maxsize=None)
def listed(path=FILE) -> dict[str, dict]:
    """{source: {(source_task, src_episode): [row of the list]}}"""
    out: dict[str, dict] = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["source"]][r["source_task"], int(r["src_episode"])].append(r)
    return {s: dict(v) for s, v in out.items()}


def trimmed(rows, texts, n: int) -> list[int]:
    """[first, last, ...] of the segments labelled "trim". rows: the row each label starts at, to the nearest one, so a row more is taken on either side."""
    out = []
    for k, t in enumerate(texts or ()):
        if plain(t) == TRIM:
            out += [max(0, rows[k] - 1), min(n, (rows[k + 1] if k + 1 < len(rows) else n) + 1)]
    return out


def apply(source: str, et: pa.Table) -> tuple[pa.Table, dict[str, set], int]:
    """episodes.parquet's table (every split) of a source, put right -> (the table, {what was done: episodes}, listed episodes not found in it).
    Skipped rows go to skip_rows, where v2_frames looks for them."""
    fixes = listed().get(source, {})
    if not (fixes or source in ("agibot", "yam_abc")) or not len(et) or "src_episode" not in et.column_names:
        return et, {}, 0
    eps, texts = et["episode"].to_pylist(), et["instructions"].to_pylist()
    src = et["src_episode"].to_pylist()
    tasks = et["source_task"].to_pylist() if "source_task" in et.column_names else [""] * len(et)
    skip = et["skip_rows"].to_pylist() if "skip_rows" in et.column_names else [None] * len(et)
    done, new, gone, found = collections.defaultdict(set), {}, set(), 0
    for i, e in enumerate(eps):
        rows = [r for r in fixes.get((str(tasks[i] or ""), src[i]), ()) if plain(r["instruction"]) in {plain(t) for t in texts[i] or ()}]
        found += bool(rows)
        for r in rows:
            if r["fix"] == "drop":
                gone.add(i)
                done[r["why"]].add(e)
            elif r["fix"] == "arm":
                new[i] = [t.replace("left arm", "right arm") for t in texts[i]]
                done["arm put right"].add(e)
            elif r["fix"] == "skip":
                skip[i] = [*(skip[i] or ()), int(r["first"]), int(r["last"])]
                done["arm does not follow (rows skipped)"].add(e)
            else:
                raise ValueError(f"{FILE.name}: no such fix: {r['fix']}")
        if source == "agibot":
            was = texts[i] or []
            fit = [x for x in map(agibot_text, was) if x is not None]
            if was and not fit:
                gone.add(i)
                done["broken text"].add(e)
            elif fit != was:
                new[i] = fit
                done["text put right"].add(e)
    if source == "yam_abc" and "subtasks" in et.column_names:
        for i, (r, t, n) in enumerate(zip(*(et[c].to_pylist() for c in ("subtask_rows", "subtasks", "n_rows")))):
            cut = trimmed(r, t, n)
            if cut:
                skip[i] = [*(skip[i] or ()), *cut]
                done['"trim" (rows skipped)'].add(eps[i])
    if new:
        first = et["instruction"].to_pylist()
        for i, ts in new.items():
            texts[i], first[i] = ts, ts[0]
        for c, v in (("instructions", texts), ("instruction", first)):
            et = et.set_column(et.column_names.index(c), et.schema.field(c), pa.array(v, et.schema.field(c).type))
    if any("skipped" in k for k in done):
        kind = et.schema.field("skip_rows").type if "skip_rows" in et.column_names else pa.list_(pa.int64())
        v = pa.array(skip, kind)
        et = et.set_column(et.column_names.index("skip_rows"), "skip_rows", v) if "skip_rows" in et.column_names else et.append_column("skip_rows", v)
    if gone:
        et = et.filter(pa.array([i not in gone for i in range(len(eps))], pa.bool_()))
    return et, dict(done), len(fixes) - found


def swapped_wrists(source: str, et: pa.Table) -> frozenset:
    """The episodes of a store whose left and right wrist views the loader has to turn round."""
    if source != "fineart":
        return frozenset()
    return frozenset(e for e, s in zip(et["episode"].to_pylist(), et["src_episode"].to_pylist()) if s in FINEART_SWAPPED_WRISTS)
