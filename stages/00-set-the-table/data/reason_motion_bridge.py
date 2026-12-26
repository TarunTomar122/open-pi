# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "requests==2.34.2"]
# ///
"""Bridge's "Stop." only where the robot stops: reason_motion.py's repair, on the Bridge labels.

34,691 of Bridge's 235,580 motion texts are only "Stop.". On an episode's last frame that is right (15,198). Of the other 19,493, the arm or
the jaws move within the 1.6 s action chunk in 16,184 (83%): the labels follow ECoT's moves, which count from 3 cm, so a careful approach was a stop.
Of the keyframes a v2 run trains on, 64% of the "Stop." texts were wrong, 95% without the last frames: the loader's idle filter
(ThinnedBridge) drops the frames where the robot does rest, and none of these.

The Bridge table holds no motion hints, so they are measured here, from the frame store's states and actions, by the rule of the v2 labels
(reason_v2.move_hints, the thresholds of a Franka). A text whose last clause rests while its hint moves gets the hint as its clause, and
"Goal: stop." becomes the subtask. No request is needed. Unchanged: every other text, the keyframe on an episode's last frame, motion_raw, and every
other column. In 22% of the episodes the last keyframe is one or two frames before the end; there the text is judged like any other.

  python reason_motion_bridge.py [--root <root>] [--file <reasoning.parquet>] [--run-page <folder>]... [--dry-run]

The file is <root>/derived/reason/label-off/reasoning.parquet unless named; its first version stays beside it as reasoning-before-motion.parquet.
It stops, and writes nothing, if an episode is not in the store, a keyframe lies outside its episode, or more than 1% of the episodes have another
instruction in the store (meta/episode_table.parquet); up to 1% are left as they are. A second run changes nothing and leaves the file alone,
its time too, which the mix cache's name holds.

Not while anything makes or reads these labels: it refuses if a label run (p13_label.py) or a training run is going (at_work). --run-page
<folder> names the --page-out of runs that report somewhere else than this repo's outputs/run-page. A run that waits between two jobs is not seen after 45
minutes, and it could not go on: train.py refuses a resume with other labels. So put the labels right before a run starts, or after it ends.

Run it on the raw table, before reason_public.py (reason_ends.clean_ends reads from the motion text whether the arm moves). On Modal:
reason_modal.py::motion_bridge.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason_motion as M  # noqa: E402

RATE = 5.0
STATE = (0, 1, 2, 3, 4, 5, 7)          # of the store's eight: x, y, z, roll, pitch, yaw, gripper (1 = open)
MARK, RULE = b"open-pi bridge motion", "measured-1"
BEFORE = "reasoning-before-motion.parquet"
# Bridge's other ways to say that the whole robot rests
_STOPS = re.compile(r"\W*(?:(?:stop|cease|halt|end|pause)s?\s+(?:all\s+)?(?:motion|moving|movement)|(?:halt|pause|wait|idle|stopped)|"
                    r"no\s+(?:further\s+|more\s+)?(?:motion|movement)s?(?:\s+(?:is\s+)?(?:needed|required|necessary))?)\W*", re.I)

_JAWS = re.compile(r"\b(open|close)\s+(?:the\s+)?(?:gripper|jaws|fingers)\b", re.I)


def repair(motion: str | None, moves, subtask: str | None = None, later=()) -> str | None:
    """reason_motion.repair for a Bridge text: only a rest that the hint contradicts is changed. later: the jaw words of the second 0.8 s, which
    the hint leaves out. Where the old clause names them too ("Stop, then close gripper."), they stay."""
    if not motion or not M.real(moves):
        return motion
    state, goal, move = M._split(motion)
    if _STOPS.fullmatch(move):
        motion = " ".join(x for x in (state, f"Goal: {goal}" if goal is not None else "", "Stop.") if x)
    elif not M.against(move, list(moves)):
        return motion
    new = M.repair(motion, moves, subtask)
    said = {m.lower() for m in _JAWS.findall(move)}
    if (keep := [w for w in later if w.split()[0] in said]) and "gripper" not in M._split(new)[2]:
        new = f"{new.rstrip('.')}, then {keep[0]}."
    return new


def rests(motion: str | None) -> bool:
    """The text's last clause says only that the robot rests."""
    move = M._split(motion)[2] if motion else ""
    return bool(move) and bool(M._ONLY_REST.fullmatch(move) or _STOPS.fullmatch(move))


def hints(store: Path, want: dict[int, set]) -> dict[int, dict[int, tuple]]:
    """{episode: {frame: (motion hint, the jaw words of the 0.8 s after it)}} of the wanted frames, from the frame store (data/ only, no pictures)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import reason_v2 as V
    prof, out, by = V.profile_for("widowx"), {}, collections.defaultdict(list)
    half = round(V.AHEAD_S * RATE)
    for e in want:
        by[e // 1000].append(e)
    for c, eps in sorted(by.items()):
        t = pq.read_table(Path(store) / "data" / f"chunk-{c:03d}.parquet", columns=["episode_index", "frame_index", "observation.state", "action"])
        t = t.filter(pc.is_in(t["episode_index"], pa.array(eps, t["episode_index"].type))).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
        ep, fr = t["episode_index"].to_numpy(), t["frame_index"].to_numpy()
        S, A = (t[k].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(len(t), -1).astype(np.float64) for k in ("observation.state", "action"))
        first = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]) if len(ep) else []
        for a, b in zip(first, np.r_[first[1:], len(ep)] if len(ep) else []):
            e, n = int(ep[a]), int(b - a)
            if (fr[a:b] != np.arange(n)).any() or max(want[e]) >= n:
                raise SystemExit(f"episode {e}: keyframe {max(want[e])} of {n} frames: these labels are not of this store")
            s, x = S[a:b][:, STATE], A[a:b]
            jaws = lambda f: V.jaw_words(s[:, 6], x[:, 6], f + half, min(f + 2 * half, n - 1), RATE, prof["still"]) if f + half < n - 1 else []
            out[e] = {f: (h, jaws(f)) for f, h in V.move_hints(s, x, sorted(want[e]), RATE, prof).items()}
    if set(want) - set(out):
        raise SystemExit(f"{len(set(want) - set(out)):,} labelled episodes are not in {store}")
    return out


def repair_rows(rows: list[dict], moves: dict[int, dict[int, tuple]], count: collections.Counter) -> list[str | None]:
    """The motion text of every row; rows without a hint keep theirs. On an episode's last frame the hint is "end", so that text stays: there alone
    the robot is always right to stop. (A last keyframe that is not on the last frame is judged by the motion that is left.)"""
    out = []
    for r in rows:
        e, f, old = r["episode_index"], r["frame"], r["motion"]
        hint, later = moves.get(e, {}).get(f, ((), ()))
        new = repair(old, hint, r.get("latest_subtask"), later)
        out.append(new)
        count["rows"] += 1
        count["texts changed"] += new != old
        for when, x in (("before", old), ("after", new)):
            if rests(x):
                count[f"\"Stop.\" {when}"] += 1
                count[f"\"Stop.\" {when}, while the robot moves"] += M.real(hint)
    return out


def strangers(rows: list[dict], store: Path) -> set[int]:
    """The episodes whose instruction is another one in the store's episode table, or that it does not have: their numbers mean other videos.
    Refuses above M.MISMATCH (1%)."""
    import pyarrow.parquet as pq
    import reason_v2 as V
    t = pq.read_table(Path(store) / "meta" / "episode_table.parquet", columns=["episode_index", "instruction"])
    known = dict(zip(t["episode_index"].to_pylist(), map(V.norm_instr, t["instruction"].to_pylist())))
    every = {r["episode_index"] for r in rows}
    bad = {r["episode_index"] for r in rows if known.get(r["episode_index"]) != V.norm_instr(r["instruction"])}
    if len(bad) > M.MISMATCH * len(every):
        raise SystemExit(f"nothing written: {len(bad):,} of {len(every):,} episodes have another instruction in {store} (episodes {sorted(bad)[:5]} ...): "
                         "these labels are not of this store")
    return bad


def at_work(root: Path, path: Path, pages=()) -> list[str]:
    """What makes or reads these labels now: label runs and training runs by their status files (a young one that is not final), and any process
    of this machine that labels Bridge or was given this file as --reasoning-parquet (training, its benches, v2_stage_reads.py)."""
    out, path = [], Path(path)
    tops = {path.parent.parent.resolve(), (Path(root) / "derived" / "reason").resolve()}
    found = [("label run", p) for top in sorted(tops) for p in sorted(top.glob("label-*/status.json"))]
    found += [("training run", p) for top in pages for p in sorted(Path(top).glob("runs/*/status.json"))]
    for what, p in found:
        if time.time() - p.stat().st_mtime < M.LIVE_S:
            st = json.loads(p.read_text())
            if not st.get("final") if what == "label run" else st.get("status") in ("training", "evaluating"):
                out.append(f"{what} {p}")
    for d in Path("/proc").glob("[0-9]*"):
        try:
            args = [os.fsdecode(x) for x in (d / "cmdline").read_bytes().split(b"\0")]
            cwd = os.readlink(d / "cwd")
        except OSError:                                    # it has ended, or it is another user's
            continue
        if int(d.name) != os.getpid() and reads(args, cwd, path):
            out.append(f"process {d.name} ({' '.join(args[:3])} ...)")
    return out


def reads(args: list[str], cwd: str, path: Path) -> bool:
    """Is this the command line of a Bridge label run, or of one that reads this file?"""
    if any(Path(a).name == "p13_label.py" for a in args[:4]) and "status" not in args:
        return True
    named = [b for a, b in zip(args, args[1:]) if a == "--reasoning-parquet"] + [a.split("=", 1)[1] for a in args if a.startswith("--reasoning-parquet=")]
    return any(os.path.realpath(os.path.join(cwd, x)) == os.path.realpath(path) for x in named)


def repair_table(path: Path, store: Path, dry: bool = False) -> collections.Counter:
    """Put the motion texts of a Bridge reasoning.parquet right, in place. A table that is right already is not written again."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from common import write_parquet
    path, count = Path(path), collections.Counter()
    t = pq.read_table(path)
    rows = t.select([c for c in ("episode_index", "frame", "motion", "latest_subtask", "instruction") if c in t.column_names]).to_pylist()
    bad, want = strangers(rows, store), collections.defaultdict(set)
    count["episodes with another instruction in the store (left as they are)"] = len(bad)
    for r in rows:
        if r["episode_index"] not in bad:
            want[r["episode_index"]].add(r["frame"])
    new = repair_rows(rows, hints(store, want), count)
    if not dry and (count["texts changed"] or not marked(path)):
        if not path.with_name(BEFORE).exists() and not marked(path):
            shutil.copyfile(path, path.with_name(BEFORE + ".tmp"))
            path.with_name(BEFORE + ".tmp").replace(path.with_name(BEFORE))
        i = t.column_names.index("motion")
        t = t.set_column(i, t.schema.field(i), pa.array(new, t.schema.field(i).type))
        write_parquet(t.replace_schema_metadata({**(t.schema.metadata or {}), MARK: RULE.encode()}), path)
    return count


def marked(path) -> bool:
    """The table's motion texts were put right by this file's rule."""
    import pyarrow.parquet as pq
    return (pq.read_schema(path).metadata or {}).get(MARK) == RULE.encode()


def main():
    from common import Paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--file", type=Path, default=None)
    ap.add_argument("--run-page", type=Path, action="append", default=[], help="the --page-out of training runs that report elsewhere")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    paths = Paths(a.root)
    path = a.file or paths.root / "derived" / "reason" / "label-off" / "reasoning.parquet"
    pages = [Path(__file__).resolve().parents[3] / "outputs" / "run-page", *a.run_page]
    if not a.dry_run and (live := at_work(paths.root, path, pages)):
        raise SystemExit(f"nothing written: {', '.join(live)}. Wait until it has ended ({M.LIVE_S // 60} minutes after the last word of a run that was cut off)")
    print(json.dumps(dict(file=str(path), dry_run=a.dry_run, **repair_table(path, paths.store, a.dry_run))), flush=True)


if __name__ == "__main__":
    main()
