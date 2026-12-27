"""yam_abc's "mistake" segments beside clean stretches of the same task, for the value expert only: the rows of the source yam_abc_mistake
(v2_frames.MistakeView). It has no store of its own: it reads the packed yam_abc store, and changes nothing about yam_abc's own draws.

The annotators of ABC-130k marked the time in which something goes wrong (a drop, a missed grasp). yam.py packs those rows as skip_rows, and
yam_abc never draws them. Here they are the failures, and as many clean rows are the wins:

  episodes  only labelled ones (has_subtasks true): in the others nobody marked the mistakes, so nothing in them is known to be clean.
            None with a "trim" label (29: people reach into the scene). episode_fixes.py joins their trims to skip_rows, so the mistakes
            are read from the table as packed, and the whole episode stays out
  tasks     only those with at least MIN_EPISODES episodes with a mistake and as many without one, in the whole store (train and val hold
            the same tasks): 124 of 176. $OPI_V2_MISTAKE_MIN_EPS sets another number, for a small store; train.py --smoke takes 1
  balance   hard tasks hold far more mistakes than easy ones: over all rows the task alone tells a mistake with an AUROC of 0.73. So every
            mistake is matched with clean rows of the same task, from the same episode if it has room (then the scene says nothing either),
            else from another one. A mistake that finds no match is left out

What is matched are chains, not rows. A chain is a run of samples each one TD step (0.8 s) after the one before, inside one segment: training draws a
sample and then its TD partner, so a row with a partner brings a second draw of the same outcome. A clean chain of the same length has as many
rows and as many partners, and the draws of a task, not only its rows, are half mistakes. No TD pair crosses from a mistake to a clean row: its
target would be the value of the other outcome.
"""
from __future__ import annotations

import collections
import os

import numpy as np
import pyarrow as pa

import episode_fixes as EF

MIN_EPISODES = 5
MIN_ENV = "OPI_V2_MISTAKE_MIN_EPS"
SEED = 20261227
# A store with this many labelled episodes and no "trim" label at all was packed by a yam.segments that joins trims to the mistakes (26 December
# 2026), where nothing tells the two apart: refused. The store of today has 13,634, 29 of them with a trim.
TRIMS_EXPECTED = 5000


def min_episodes(smoke: bool = False) -> int:
    text = (os.environ.get(MIN_ENV) or "").strip()
    n = int(text) if text else 1 if smoke else MIN_EPISODES
    if n < 1:
        raise ValueError(f"{MIN_ENV}={text}: use a whole number of at least 1")
    return n


def pairs(runs) -> list[tuple[int, int]]:
    return list(zip(runs[::2], runs[1::2]))


def marks(et: pa.Table) -> dict[int, dict]:
    """{episode: dict(mistakes=[(first, last + 1)], avoid=the same for rows no chunk may touch, task)} of the labelled episodes without a "trim", in
    every split, from episodes.parquet as packed. {} for a store without the labels."""
    if not {"has_subtasks", "skip_rows", "subtasks", "src_episode"} <= set(et.column_names):
        return {}
    get = lambda t, *cols: zip(*(t[c].to_pylist() for c in cols))
    packed, trims, labelled = {}, 0, 0
    for e, has, skip, names in get(et, "episode", "has_subtasks", "skip_rows", "subtasks"):
        if has is not True:
            continue
        labelled += 1
        if any(EF.plain(t) == EF.TRIM for t in names or ()):
            trims += 1
            continue
        packed[e] = list(skip or ())
    if labelled >= TRIMS_EXPECTED and not trims:
        raise RuntimeError(f"yam_abc: {labelled:,} labelled episodes and not one \"trim\" label: this store was packed with the trims among its "
                           "skip_rows, so they cannot be told from mistakes (yam_mistakes.TRIMS_EXPECTED)")
    out = {}
    for e, skip, texts in get(EF.apply("yam_abc", et)[0], "episode", "skip_rows", "instructions"):
        if e in packed:                               # apply() puts its own rows behind the packed ones
            n = len(packed[e])
            out[e] = dict(mistakes=pairs(packed[e]), avoid=pairs(list(skip or ())[n:]), task=EF.plain((texts or [""])[0]))
    return out


def both_kinds(marked: dict[int, dict], least: int) -> set[str]:
    """The tasks with at least `least` episodes with a mistake and `least` without."""
    n = collections.defaultdict(lambda: [0, 0])
    for m in marked.values():
        n[m["task"]][bool(m["mistakes"])] += 1
    return {t for t, c in n.items() if min(c) >= least}


def chains(rows, segment, step: int) -> np.ndarray:
    """[chains, 2]: the first row and the length of every chain in `rows` (sorted): row, row + step, row + 2 step ..., all of them in rows and
    in the same segment (one number per row)."""
    rows, segment = np.asarray(rows, np.int64), np.asarray(segment, np.int64)
    if not len(rows):
        return np.zeros((0, 2), np.int64)
    k = np.lexsort((rows, rows % step, segment))
    r, s = rows[k], segment[k]
    first = np.flatnonzero(np.r_[True, (np.diff(r) != step) | (np.diff(s) != 0)])
    return np.c_[r[first], np.diff(np.r_[first, len(r)])]


def _place(free: list, length: int, step: int, g):
    """The first row of a random stretch of `length` out of the free chains ([first row, length] each), every place equally likely; what is
    left of its chain on either side stays free. None if it fits nowhere."""
    room = np.maximum(np.array([n for _, n in free], np.int64) - length + 1, 0)
    if not room.sum():
        return None
    at = int(g.integers(int(room.sum())))
    j = int(np.searchsorted(np.cumsum(room), at, side="right"))
    off = at - int(room[:j].sum())
    first, n = free.pop(j)
    free += [x for x in ([first, off], [first + step * (off + length), n - off - length]) if x[1] > 0]
    return first + step * off


def match(bad, bad_ep, good, good_ep, task: dict, step: int, seed: int = SEED) -> tuple[np.ndarray, dict]:
    """([matches, 3]: the first row of a mistake chain, that of its clean chain, their length; what was done). bad, good: chains();
    bad_ep, good_ep: the episode of each; task: {episode: task}."""
    g = np.random.default_rng(seed)
    free = collections.defaultdict(list)
    for (r, n), e in zip(np.asarray(good).tolist(), np.asarray(good_ep).tolist()):
        free[e].append([r, n])
    out, left = [], collections.defaultdict(list)
    order = np.lexsort((g.random(len(bad)), -np.asarray(bad)[:, 1])) if len(bad) else []        # the long ones first: they fit in fewer places
    for i in order:
        (r, n), e = bad[i].tolist(), int(bad_ep[i])
        at = _place(free[e], n, step, g)
        if at is None:
            left[task[e]].append((r, n))
        else:
            out.append((r, at, n))
    own, lost = len(out), 0
    by = collections.defaultdict(list)
    for e, f in free.items():
        if task[e] in left:
            by[task[e]] += f
    for t, some in sorted(left.items()):
        for r, n in some:
            at = _place(by[t], n, step, g)
            if at is None:
                lost += n
            else:
                out.append((r, at, n))
    out = np.array(out, np.int64).reshape(-1, 3)
    return out, dict(rows=int(out[:, 2].sum()), same_episode=int(out[:own, 2].sum()), lost=lost)


def samples(matches: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, sorted; whether each is a mistake; whether its chain goes on `step` rows later) of the matched chains."""
    n = np.repeat(matches[:, 2], 2)
    first = matches[:, :2].reshape(-1)
    at = np.arange(int(n.sum())) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n) if len(n) else np.zeros(0, np.int64)
    rows = np.repeat(first, n) + step * at
    bad = np.repeat(np.tile([True, False], len(matches)), n)
    k = np.argsort(rows, kind="stable")
    if len(rows) and (np.diff(rows[k]) == 0).any():
        raise AssertionError("a row was matched twice")
    return rows[k], bad[k], (at + 1 < np.repeat(n, n))[k]
