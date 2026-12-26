# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Bridge grounding records whose gripper point sits still on something else while the robot moves.

ECoT's gripper detector sometimes follows another thing: most often the blue and yellow power tool in the lower left corner of the toy
kitchens, also a bottle, a toy or a part of the stand. Such a track stays on one spot for the whole episode, or for a long run of it, and
the questions made from it (where is the gripper, where will it be, its path, what is closer to it) have wrong answers. p12_bridge_big.py
only takes out jumps, and a point that never moves has none. So the robot's own motion decides (reason_ends.FROZEN is the same idea):

  whole   the episode's points all lie within FROZEN and the robot travels WHOLE_CM, or CORNER_CM if they lie in the corner: every frame
  run     at least RUN_POINTS points in a row in the corner that move less than SLOW units per cm of the robot's travel, over RUN_CM or
          more. A real gripper's point moves 19 units per cm (median; 99% of tracks move more than 4). All corner points of that episode go.

A gripper that really visits the corner moves there, or the robot rests: both stay. A point that is in the corner only once or twice stays
too, right or wrong. Checked by eye on 26 December 2026: the numbers are in stages/00-set-the-table/data/README.md.

  python grip_frozen.py [--root <root>] [--out grip_frozen.csv]     finds them again from the records and the frame store's states

imagetext_loader.ImageTextRecords(frozen_grip=True), as run v2 calls it, reads grip_frozen.csv (episode, first frame, last frame, rule) and leaves out the training records that
touch those frames (`touched`). Episode numbers are the dataset's own, so no rebuild can shift them.
"""
from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

LIST = Path(__file__).with_name("grip_frozen.csv")
FROZEN = 25                     # on the 0-1000 grid, as reason_ends.FROZEN
CORNER = (200, 800)             # x below, y above: the lower left corner
WHOLE_POINTS, WHOLE_FRAMES, WHOLE_CM, CORNER_CM = 4, 10, 8.0, 1.5
RUN_POINTS, RUN_CM, SLOW = 3, 5.0, 5.0
# the frames, from the record's own, at which a question uses the gripper's point (p12_bridge_big.py)
AT = {"point": (0,), "point_1s": (5,), "trace": (2, 4, 6, 8, 10), "trace_path": (-4, -2, 0, 2, 4), "closer": (0,)}


def travel(xyz: np.ndarray) -> float:
    """The size in cm of the box around these positions (metres)."""
    return float(np.linalg.norm(np.ptp(xyz, axis=0))) * 100


def frozen(track: dict[int, tuple], xyz: np.ndarray) -> list[tuple[int, int, str]]:
    """[(first frame, last frame, rule)] of one episode: track is {frame: (x, y)} on the 0-1000 grid, xyz the robot's position per frame."""
    j = np.array(sorted(track))
    if len(j) < RUN_POINTS:
        return []
    p = np.array([track[k] for k in j], float)
    q = np.asarray(xyz, float)[np.minimum(j, len(xyz) - 1)]
    corner = (p[:, 0] < CORNER[0]) & (p[:, 1] > CORNER[1])
    if len(j) >= WHOLE_POINTS and j[-1] - j[0] >= WHOLE_FRAMES and np.ptp(p, axis=0).max() < FROZEN:
        return [(0, len(xyz) - 1, "whole")] if travel(q) >= (CORNER_CM if corner.all() else WHOLE_CM) else []
    for a in np.flatnonzero(corner):
        for b in range(a + 1, len(j)):
            if not corner[b]:
                break
            if b - a + 1 >= RUN_POINTS and (cm := travel(q[a:b + 1])) >= RUN_CM and np.ptp(p[a:b + 1], axis=0).max() < SLOW * cm:
                return _spans(j, corner)
    return []


def _spans(j, corner) -> list[tuple[int, int, str]]:
    out = []
    for i in np.flatnonzero(corner):
        if out and corner[i - 1]:
            out[-1] = (out[-1][0], int(j[i]), "run")
        else:
            out.append((int(j[i]), int(j[i]), "run"))
    return out


def read_list(path=LIST) -> dict[int, list[tuple[int, int]]]:
    """{episode: [(first frame, last frame)]}."""
    out = collections.defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["episode"])].append((int(r["first"]), int(r["last"])))
    return dict(out)


_ID = re.compile(r"/(\d+)-(\d+)$")


def touched(tasks, ids, bad: dict[int, list[tuple[int, int]]]) -> np.ndarray:
    """Which records take the gripper's point from a frame of the list, by their tasks and ids (".../<episode>-<frame>")."""
    out = np.zeros(len(tasks), bool)
    for i, (t, k) in enumerate(zip(tasks, ids)):
        if t in AT:
            m = _ID.search(k)
            if m and (spans := bad.get(int(m[1]))):
                f = int(m[2])
                out[i] = any(a <= f + o <= b for o in AT[t] for a, b in spans)
    return out


# ---------------------------------------------------------------- making the list

_POINT = re.compile(r"\((\d+), ?(\d+)\)")


def tracks(files) -> dict[int, dict[int, tuple]]:
    """{episode: {frame: (x, y)}} from the answers of the records."""
    import pyarrow.parquet as pq
    out = collections.defaultdict(dict)
    for f in files:
        t = pq.read_table(f, columns=["task", "turns", "image_key"])
        for task, turns, key in zip(*(t[c].to_pylist() for c in t.column_names)):
            if task in AT and task != "closer":
                e, j = map(int, key.split("/"))
                p = [(int(x), int(y)) for x, y in _POINT.findall(turns[0]["a"])]
                if len(p) != len(AT[task]):
                    raise ValueError(f"{f}: {task} {key} has {len(p)} points")
                out[e].update({j + o: x for o, x in zip(AT[task], p)})
    return out


def positions(store: Path, episodes, n: int = 3) -> dict[int, np.ndarray]:
    """{episode: the gripper's x, y, z per frame (n=6: roll, pitch, yaw too)} from the frame store (data/ only, no pictures)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    out, by = {}, collections.defaultdict(set)
    for e in episodes:
        by[e // 1000].add(e)
    for c, want in sorted(by.items()):
        t = pq.read_table(store / "data" / f"chunk-{c:03d}.parquet", columns=["episode_index", "frame_index", "observation.state"])
        t = t.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
        ep = t["episode_index"].to_numpy()
        S = pc.list_flatten(t["observation.state"].combine_chunks()).to_numpy(zero_copy_only=False).reshape(len(ep), -1)[:, :n]
        first = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        out.update({int(ep[a]): S[a:b] for a, b in zip(first, np.r_[first[1:], len(ep)]) if int(ep[a]) in want})
    return out


def main():
    from common import Paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=LIST)
    a = ap.parse_args()
    paths = Paths(a.root)
    rec = paths.imagetext / "records"
    tr = tracks([rec / "bridge_verified.parquet", *sorted((rec / "d7").glob("*.parquet"))])
    xyz = positions(paths.store, tr)
    if set(tr) - set(xyz):
        raise SystemExit(f"{len(set(tr) - set(xyz)):,} episodes of the records are not in {paths.store}")
    rows = [(e, *s) for e in sorted(tr) for s in frozen(tr[e], xyz[e])]
    with open(a.out, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("episode", "first", "last", "rule"), *rows])
    n = collections.Counter(r for _, r in {(e, r) for e, _, _, r in rows})
    print(f"{len(tr):,} episodes with a gripper track; frozen: {n['whole']:,} for the whole episode, {n['run']:,} for a run in the corner -> {a.out}")


if __name__ == "__main__":
    main()
