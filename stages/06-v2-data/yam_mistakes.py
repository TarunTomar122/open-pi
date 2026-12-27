"""yam_abc's "mistake" segments beside clean stretches of the same task, for the value expert only: the rows of the source yam_abc_mistake
(v2_frames.MistakeView). It has no store of its own: it reads the packed yam_abc store, and changes nothing about yam_abc's own draws.

The annotators of ABC-130k marked the time in which something goes wrong (a drop, a missed grasp). yam.py packs those rows as skip_rows, and
yam_abc never draws them. Here they are the failures, and as many clean rows are the wins:

  episodes  only labelled ones (has_subtasks true): in the others nobody marked the mistakes, so nothing in them is known to be clean.
            None with a "trim" label (29: people reach into the scene). episode_fixes.py joins their trims to skip_rows, so the mistakes
            are read from the table as packed, and the whole episode stays out
  tasks     only those with at least MIN_EPISODES episodes with a mistake and as many without one, in the whole store (train and val hold
            the same tasks): 124 of 176. $OPI_V2_MISTAKE_MIN_EPS sets another number, for a small store; train.py --smoke takes 1
  balance   hard tasks hold far more mistakes than easy ones: over all rows the task alone tells a mistake with an AUROC of 0.73. Mistakes are also
            many in the first second and rare in the last ones. So every mistake is matched with clean rows of the same task from the same
            tenth of an episode, as near its own place as can be, and the episodes are kept even too (match). A mistake without a match is left out
  clean     not within PAST_ROWS after a mistake: the pictures of the last 5 s would show it

What is matched are chains, not rows. A chain is a run of samples each one TD step (0.8 s) after the one before, inside one segment and one tenth of
the episode: training draws a sample and then its TD partner, so a row with a partner brings a second draw of the same outcome. A clean chain of the same length has as many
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
TENTHS = 10                      # parts of an episode; a mistake and its match lie in the same one
NEAR = 0.01                      # of an episode: how far apart their middles may be before nearness goes before even episodes
# A store with this many labelled episodes and no "trim" label at all was packed by a yam.segments that joins trims to the mistakes (26 December
# 2026), where nothing tells the two apart: refused. The store of today has 13,634, 29 of them with a trim.
TRIMS_EXPECTED = 5000
# The src_episode of those 29. One of them that is labelled and has no "trim" was packed again that way, if only in some shards: refused as well.
TRIMMED = frozenset((
    2401, 12396, 24516, 28703, 38627, 44078, 46198, 46936, 52008, 60135, 63244, 66055, 74113, 75887, 75947, 76994, 81532, 86860, 87521, 89075,
    93539, 94337, 103588, 104754, 108188, 110553, 112570, 125936, 126727))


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
    packed, trims, labelled, merged = {}, 0, 0, []
    for e, src, has, skip, names in get(et, "episode", "src_episode", "has_subtasks", "skip_rows", "subtasks"):
        if has is not True:
            continue
        labelled += 1
        if any(EF.plain(t) == EF.TRIM for t in names or ()):
            trims += 1
            continue
        if src in TRIMMED:
            merged.append(src)
        packed[e] = list(skip or ())
    if merged:
        raise RuntimeError(f"yam_abc: source episodes {merged[:5]} have a \"trim\" in the annotators' labels and none in this store ({len(merged)} of "
                           f"{len(TRIMMED)}): at least a part of it was packed with the trims among its skip_rows, so they cannot be told from "
                           "mistakes (yam_mistakes.TRIMMED)")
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


def tenths(n: int) -> np.ndarray:
    """The tenth of its episode, 0 to 9, that each of n rows lies in."""
    return np.arange(n) * TENTHS // max(n, 1)


def match(bad, bad_ep, good, good_ep, start: dict, length: dict, task: dict, step: int, seed: int = SEED) -> tuple[np.ndarray, dict]:
    """([matches, 3]: the first row of a mistake chain, that of its clean chain, their length; what was done). bad, good: chains(), each within one
    tenth of its episode; bad_ep, good_ep: the episode of each; start, length, task: {episode: first row, rows, task}.

    A clean chain comes from the same task and the same tenth. Of the places there whose middle is at most NEAR of an episode away from the mistake's,
    the one whose episode is owed most: an episode is owed the clean rows that match its own mistakes, less those taken from it. So episodes come out
    even as well, though a mistake and its match are seldom of one episode (at the same place in the same episode there is the mistake itself). With
    no place that near, the nearest in the tenth."""
    g = np.random.default_rng(seed)
    bad, good = np.asarray(bad, np.int64).reshape(-1, 2), np.asarray(good, np.int64).reshape(-1, 2)
    bad_ep, good_ep = np.asarray(bad_ep, np.int64), np.asarray(good_ep, np.int64)
    eps = np.unique(np.r_[bad_ep, good_ep])
    first, rows = (np.array([d[e] for e in eps.tolist()], np.int64) for d in (start, length))
    number = {t: k for k, t in enumerate(sorted({task[e] for e in eps.tolist()}))}
    job = np.array([number[task[e]] for e in eps.tolist()], np.int64)
    bad_ep, good_ep = np.searchsorted(eps, bad_ep), np.searchsorted(eps, good_ep)          # from here on, places in eps
    cell = lambda c, ep: job[ep] * TENTHS + (c[:, 0] - first[ep]) * TENTHS // rows[ep]
    of = cell(good, good_ep)
    order = np.argsort(of, kind="stable")
    keys, at = np.unique(of[order], return_index=True)
    free = {int(k): (good[o, 0], good[o, 1], good_ep[o]) for k, o in zip(keys, np.split(order, at[1:]))}
    owed = np.bincount(bad_ep, bad[:, 1], len(eps))
    where, out, same, lost = cell(bad, bad_ep), [], 0, 0
    for i in np.lexsort((g.random(len(bad)), -bad[:, 1])).tolist():                # the long ones first: they fit in fewer places
        (r, n), e, half = bad[i].tolist(), int(bad_ep[i]), step * (int(bad[i, 1]) - 1) / 2
        f, long, ep = free.get(int(where[i]), (np.zeros(0, np.int64),) * 3)
        fits = np.flatnonzero(long >= n)
        if not len(fits):
            lost += n
            continue
        f_, ep_ = f[fits], ep[fits]
        mid = (r + half - first[e]) / rows[e]
        k = np.clip(np.round((mid * rows[ep_] + first[ep_] - half - f_) / step), 0, long[fits] - n).astype(np.int64)
        away = np.abs((f_ + step * k + half - first[ep_]) / rows[ep_] - mid)
        near = np.flatnonzero(away <= NEAR)
        x = int(near[np.argmax(owed[ep_[near]] + g.random(len(near)))]) if len(near) else int(np.argmin(away))
        j, k, e2 = int(fits[x]), int(k[x]), int(ep_[x])
        place, rest = int(f[j]) + step * k, int(long[j]) - k - n
        out.append((r, place, n))
        owed[e2] -= n
        same += n * (e2 == e)
        long[j] = k                                   # what is left of the chain on either side stays free
        if rest:
            free[int(where[i])] = np.append(f, place + step * n), np.append(long, rest), np.append(ep, e2)
    out = np.array(out, np.int64).reshape(-1, 3)
    return out, dict(rows=int(out[:, 2].sum()), same_episode=same, lost=lost)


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
