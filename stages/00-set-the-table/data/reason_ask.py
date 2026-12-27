"""What a label request adds to the main camera's keyframes and their hints (reason_v2.py label --ask sensors; reason_v2.ASKS says what each robot
gets). All of it comes from the packed store: the numbers of data/, and the places of the pictures in frames/ and wrist/.

  jaws         what the drop list's reader (reason_sensors) is sure the jaws do at the keyframe. It is not in the request: a reply that says otherwise
               goes back once (reason_v2.jaw_errors)
  gripper      SO-100: the gripper hint from the whole episode's readings (reason_sensors.Jaws). The command alone said "open (nothing held in this
               frame)" of jaws that stand still on a thick object (so100_v3 24386, 6640; the audit of 26 December).
               DROID: "closing" as long as the jaws are on their way shut (reason_sensors.Jaws.closes). The command said "closed", or "stopped part-way
               (probably holding something)", of jaws that were still open or moved (33870, 17598 and 58912, the read of 27 December).
               Fractal: that too, "opening" until its jaws are open again (the command said "open" of jaws at 0.64 with the thing still between them), and
               IN_PART where they shut only part of the way for a moment (2550 and 85486, the read of the pilot d27-fr24).
  timeline     one line for the header: at which keyframes the jaws are shut and whether something stopped them; for one arm also when they
               begin to close and to open
  not_lifted   the jaws closed on something within the last JUST_S seconds (Fractal's do not say on what), and the gripper has not risen by
               reason_sensors.RISE since
  wrist        the wrist camera's picture at the task keyframes, where the episode has one. Two arms: from wrist_left/ and wrist_right/ (right: the
               right arm's), or from the old wrist/ with both views in one picture where a shard has no pair
  unheld       SO-100: why shut jaws hold nothing here: they have been shut since the start (never(); so100_v1 8541 pushes a card and was told as a hold),
               or they shut on nothing, perhaps for the last time (over). The request says it, and check() refuses a reply that says something is held or lifted there
  home         no arm has moved, turned or used its jaws yet (reason_sensors.not_begun). It is not in the request: check() refuses a memory that has something done there
  mid          the main picture halfway to the next keyframe
  at_start     SO-100 and YAM: the arms that are still at their starting pose, with what they take first well away from it (reason_sensors.at_start). The request
               says it: SO-100 and YAM labels said "reached" or "above" at 1.6 s of an arm that had not moved (the pilots of 27 December)
  back         SO-100: jaws that shut after the last release on the way back to the starting pose, and stay shut there (way_back). Not in the request: "wait" is a
               valid subtask from there on (reason_repair.freed; 4 of 7 failed chains)
  took, lifted one arm: the last row at which its jaws were shut on something (or may have been), and the row since which that is off its place. Not in the request: a pick-up
               step that is ticked too early or too late goes back once (reason_v2.pickup_spots)

The file also holds a fingerprint of the keyframes and the store it was made from: a restart, or a build, on others is refused.
`add` puts these into the keyframe rows of a run and keeps them in the run's folder (asks.parquet), so that a restart asks the same and
reason_v2.build_rows gives each row the hint its reply was asked with. keyframes.parquet is left alone: other runs read it.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import reason_sensors as R
from common import write_parquet

RULE = "sensors-16"            # one more whenever what is added can change, or how a repair turn is judged (9 put back the wrong end steps)
BUILDS = ("sensors-15", "sensors-14", "sensors-12", "sensors-10", "sensors-6")         # older rules whose replies this code can still build: the rows need only the gripper hints, which the run's FILE keeps
MENDS = ("sensors-6",)          # of these, the ones whose repairs could undo an end step: build puts it back (reason_repair.restore)
ASKED_BY = dict(sensors6="sensors-6", sensors9="sensors-10", sensors15="sensors-15")          # runs over whole sources, by the rule that all their requests go by. sensors-16 changed Fractal's requests alone, so so100_v1's labels of sensors15 are as good as new ones
FILE = "asks.parquet"
JUST_S = 2.5
BRIEF_S = 1.5                  # jaws told to close for no longer than this
SWING = 0.15                   # YAM jaws that move by less than this do not close or open
FIELDS = dict(gripper=None, jaws=None, timeline=None, not_lifted=False, unheld=None, at_start=None, home=False, back=False, base=False, took=None, lifted=None, wrist_offset=-1, wrist_size=0, right_offset=-1, right_size=-1, mid_row=-1, mid_offset=-1, mid_size=0)
NOT_SURE = "not sure"
MOVING_OPEN = "opening (the jaws are moving open in this frame)"
IN_PART = "partly closed (the jaws shut only part of the way here, for a moment, and open again)"
SCHEMA = pa.schema([("episode_index", pa.int64()), ("frame", pa.int64()), ("gripper", pa.string()), ("jaws", pa.string()), ("timeline", pa.string()), ("not_lifted", pa.bool_()), ("unheld", pa.string()), ("at_start", pa.string()), ("home", pa.bool_()), ("back", pa.bool_()), ("base", pa.bool_()), ("took", pa.int64()), ("lifted", pa.int64()),
                    ("wrist_offset", pa.int64()), ("wrist_size", pa.int64()), ("right_offset", pa.int64()), ("right_size", pa.int64()), ("mid_row", pa.int64()), ("mid_offset", pa.int64()), ("mid_size", pa.int64())])


def jaw_hint(V, j: R.Jaws, cmd: np.ndarray, r: int) -> str:
    """The gripper field of a SO-100 row. "open", which the request calls empty and check() enforces, only where the readings are sure of it."""
    o, told_open = j.o, cmd[r] >= 0.5
    if j.fixed or not j.known:
        return V.PARTLY if told_open else "closed"
    if j.closing[r] and j.at(r) is None and j.at(r, beside=False) is None:
        return V.SHUTTING
    words = {"held": "closed" + V.PART_WAY, "open": "open", "empty": "closed", "shut": "closed"}
    if (got := j.at(r)) is not None:
        return words[got]
    ahead = o[min(r + 1, len(o) - 1)] - o[r]
    now = j.at(r, beside=False)          # this row alone; the one before or after says something else
    if now == "open":
        return V.CLOSING if ahead <= -R.GAP else V.PARTLY
    if now is not None:
        return words[now]
    back = o[r] - o[max(r - 1, 0)]
    if max(ahead, back) >= R.GAP and min(ahead, back) > -R.GAP:
        return MOVING_OPEN
    if min(ahead, back) <= -R.GAP and max(ahead, back) < R.GAP:
        return V.SHUTTING
    return V.PARTLY if told_open else "closed"


START, NOTHING, OVER = "start", "nothing", "over"


def unheld(j: R.Jaws, cmd: np.ndarray, r: int, over: int | None = None) -> str | None:
    """Why the shut jaws of a SO-100 row hold nothing: START, they have not moved since the episode began, so they have picked nothing up (a tool may sit in
    them from the start); NOTHING, they shut on nothing; OVER, they do so for the last time, from row `over` on (reason_sensors.done_holding); None: they may hold something, or are open."""
    if not j.known or j.fixed:
        return None
    if cmd[0] < 0.5 and j.o[0] < R.EMPTY and np.ptp(j.o[:r + 1]) < R.GAP:
        return START
    return NOTHING if j.at(r) == "empty" else OVER if over is not None and r >= over and j.at(r) != "open" else None


def way_back(j: R.Jaws, S: np.ndarray) -> int | None:
    """The row from which a SO-100 arm is back at its starting pose for good, its jaws shut again: their last closing comes after they let go of something, they get less than half as
    wide as that was, and they stay shut to the end. Whether they shut on nothing or on a thin thing, their readings do not say, so the way there does not count:
    the arm may be carrying a pen home."""
    if not j.known or j.fixed or len(j.cs) < 2 or j.cs[-1]["z"] < len(S) or j.cs[-1]["held"]:
        return None
    took = [c for c in j.cs[:-1] if c["held"]]
    a = j.cs[-1]["a"]
    if not took or R.far(S[-1], S[0], j.kind) > R.AT[j.kind] or np.median(j.c[-3:]) >= took[-1]["width"] / 2:
        return None
    away = [r for r in range(a, len(S)) if R.far(S[r], S[0], j.kind) > R.AT[j.kind]]
    return away[-1] + 1 if away else a


def _before(ids, r: int) -> str:
    """The last keyframe before row r, in words."""
    got = [s for f, s in ids if f < r]
    return f"after {got[-1]}" if got else "at the start"


def _shut(ids, a: int, z: int) -> str:
    """The keyframes at which jaws are shut that are so in the rows a ... z - 1, in words."""
    got, after = [s for f, s in ids if a <= f < z], [s for f, s in ids if f >= z]
    if got:
        return f"at {got[0]}" if len(got) == 1 else f"from {got[0]} to {got[-1]}"
    return f"only between {_before(ids, a).removeprefix('after ')} and {after[0] if after else 'the end'}"


def one_arm_line(j: R.Jaws, widths: bool, ids, rate: float) -> str | None:
    """The closings and openings of a one-arm episode; None where one of them cannot be read. ids: (frame, step id) of its keyframes, in order."""
    o, out, n = j.o, [], len(j.o)
    for c in j.cs:
        base = o[max(c["a"] - 1, 0)]
        if c["a"] > 0 and base - o[c["a"]:c["z"]].min() < 2 * R.EMPTY:
            if not c["held"]:
                return None                                           # told to close, and hardly moved: on a wide thing, or not at all
        go = next((r for r in range(c["a"], c["z"]) if base - o[r] >= R.STEADY), c["a"])
        opens = next((r for r in range(c["z"], n) if o[r] - o[c["z"] - 1] >= R.STEADY), n)
        wide = next((r for r in range(opens, n) if o[r] >= j.wide), n)
        text = "" if c["a"] == 0 else f"begin to close {_before(ids, go)}, "
        text += "shut " + _shut(ids, min(c["settle"], c["z"] - 1), opens)
        if c["settle"] >= c["z"] and o[c["a"]:c["z"]].min() >= R.EMPTY:
            brief = c["z"] < n and c["z"] - c["a"] <= max(1, BRIEF_S * rate)                    # opened again before they stood still
            text += " (only part of the way" + (", for a moment)" if brief else ")")
        else:
            text += "" if not widths else " (stopped on something, probably holding it)" if c["held"] else " (fully: empty, or on something thin)"
        if opens < n:
            again = [s for f, s in ids if f >= wide]
            text += f", begin to open {_before(ids, opens)}" + (f", open from {again[0]} on" if again else "")
        out.append(text)
    return "the jaws " + "; then ".join(out) + "." if out else "the jaws never close in this episode."


def swings(o: np.ndarray, least: float = SWING) -> list[tuple[int, int, int]]:
    """[(the last row before the jaws move, the row they arrive in, -1 closing or 1 opening)] of the moves of `least` or more."""
    turns, way, best = [0], 0, 0
    for r in range(1, len(o)):
        if way == 0:
            lo, hi = int(np.argmin(o[:r + 1])), int(np.argmax(o[:r + 1]))
            if o[hi] - o[lo] >= least:
                way, best = (1, hi) if hi > lo else (-1, lo)
                turns = [min(lo, hi)]
        elif (o[r] - o[best]) * way >= 0:
            best = r
        elif (o[best] - o[r]) * way >= least:
            turns.append(best)
            way, best = -way, r
    if way:
        turns.append(best)
    out = []
    for a, b in zip(turns, turns[1:]):
        go = max((r for r in range(a, b) if abs(o[r] - o[a]) < R.STEADY), default=a)
        out.append((go, next(r for r in range(go, b + 1) if abs(o[r] - o[b]) < R.GAP), 1 if o[b] > o[a] else -1))
    return out


def arm_line(arm: R.ArmJaws, ids) -> str:
    """When one YAM arm's jaws are shut (between two swings()), and on what; they are open or opening at the other keyframes."""
    moves, out = swings(arm.o), []
    if moves and moves[0][2] > 0:                       # shut at the start
        moves = [(0, 0, -1), *moves]
    for k, (_, b, way) in enumerate(moves):
        if way > 0:
            continue
        z = moves[k + 1][0] + 1 if k + 1 < len(moves) else len(arm.o)
        rest = [w for w in arm.rows[b:z] if w]
        held, shut = rest.count("held"), rest.count("shut")
        out.append(("on something " if held and held >= shut else "fully (empty or on something thin) " if shut else "part-way (perhaps on something) ") + _shut(ids, b, z))
    if out:
        for long in (" (empty or on something thin)", " (perhaps on something)"):       # explained once
            first = next((i for i, x in enumerate(out) if long in x), len(out))
            out = [x if i <= first else x.replace(long, "") for i, x in enumerate(out)]
        return "closes " + "; ".join(out) + "; not closed at any other keyframe"
    return "stays closed" if arm.rows.count("shut") + arm.rows.count("held") > len(arm.rows) / 2 else "never closes"


def need_name(run: str) -> None:
    """Refuse to label under the name of a run that goes by another rule, also for a source that it has not begun: publish would take both as one."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run or ""):                # "sensors9/" is the folder of sensors9
        raise SystemExit(f"{run!r} is no run name: letters, digits, - and _ alone")
    if (by := ASKED_BY.get(run.lower(), RULE)) != RULE:               # one folder with "Sensors9" on a Mac
        raise SystemExit(f"the run {run} goes by the rule {by}, not {RULE}: go on with it from the checkout it was started from, or take a new run name")


def _pictures(path: Path, episode, keep, off: str, size: str) -> dict[tuple[int, int], tuple[int, int]]:
    t = pq.read_table(path, columns=["episode", "row", off, size])
    t = t.filter(pc.is_in(t["episode"], pa.array(sorted(episode), t["episode"].type)))
    return {(e, r): (a, b) for e, r, a, b in zip(*(t[c].to_pylist() for c in ("episode", "row", off, size))) if b > 0 and (e, r) in keep}


def facts(V, source: str, root, by_episode: dict[int, list[dict]], ask: dict) -> list[dict]:
    """The FIELDS of every keyframe of some episodes ({episode: its rows of keyframes.parquet, in order})."""
    src, out = V.store(source, root), []
    robot = json.load(open(src / "meta" / "info.json"))["embodiment"]
    shards = collections.defaultdict(list)
    for e, krs in by_episode.items():
        shards[krs[0]["shard"]].append(e)
    sets = collections.defaultdict(lambda: [0, 0, 0])
    view = V.Frames(src / "frames") if ask.get("drives") else None
    for shard, eps in sorted(shards.items()):
        want = {(e, r["frame"]) for e in eps for r in by_episode[e] if r["is_task"]}
        at = {k: src / k / f"shard-{shard:04d}.parquet" for k in ("wrist", "wrist_left", "wrist_right")}
        pair = all(at[k].exists() and at[k].with_suffix(".tar").exists() for k in ("wrist_left", "wrist_right"))
        seen = {k: _pictures(at[k], eps, want, "wrist_offset", "wrist_size") if ask.get("wrist") and at[k].exists() else {}
                for k in (("wrist_left", "wrist_right") if pair else ("wrist",))}
        for e, m, rate, S, A, wide, pics in R.loaded(V, source, root, {e: 0 for e in eps}, [shard], ("jpeg_offset", "jpeg_size")):
            krs, cmd = by_episode[e], R.in_force(A)
            if krs[-1]["frame"] >= len(S) or krs[0]["length"] != len(S):
                raise SystemExit(f"{source}: episode {e} has {len(S)} rows, its keyframes were made for {krs[0]['length']}: another packing of the store")
            ids, two = [(r["frame"], r["step_id"]) for r in krs], bool(V.arm_grippers(krs[0]["gripper"]))
            j = None if two else R.Jaws(V, S, S[:, 6] / wide, cmd, wide, robot)
            arms = {side: R.ArmJaws(V, S[:, k:k + 7], A[:, k:k + 7]) for side, k in zip(V.SIDES, (0, 7))} if two else {}
            if j is not None and j.kind == "joint":
                for k, n in enumerate((*j.gaps(), len(S))):
                    sets[m.get("stats_key") or source][k] += n
            closes = {side: R.first_close(arm) for side, arm in arms.items()} if two else {"arm": R.first_close(j)}
            parts = {side: S[:, k:k + 7] for side, k in zip(V.SIDES, (0, 7))} if two else {"arm": S}
            full = {side: R.full_until(arm) for side, arm in arms.items()} if two else {"arm": R.full_until(j)}
            back = way_back(j, S) if ask.get("push") and not two else None
            over = R.done_holding(j, S, back) if ask.get("push") and not two else None
            line = None
            if ask.get("timeline"):
                line = " ".join(f"{side} gripper {arm_line(arm, ids)}." for side, arm in arms.items()) if two else (
                    one_arm_line(j, robot not in R.ONLY_OPEN_OR_SHUT, ids, rate) if j.known else None)
            for k, r in enumerate(krs):
                f, x = r["frame"], dict(FIELDS, episode_index=e, frame=r["frame"], gripper=r["gripper"], timeline=line if k == 0 else None,
                                       jaws=" | ".join(f"{side}: {arm.at(r['frame']) or NOT_SURE}" for side, arm in arms.items()) if two else j.at(r["frame"]))
                if ask.get("grip") and not two:
                    x["gripper"] = jaw_hint(V, j, cmd, f)
                if not two and (way := j.closes(f, rate)):
                    x["jaws"], x["gripper"] = way, V.CLOSING if way == R.STILL_OPEN else V.SHUTTING
                if not two and j.partly(f, rate):
                    x["gripper"] = IN_PART
                elif not two and x["gripper"] == "open" and j.opens(f):
                    x["gripper"] = MOVING_OPEN
                x["home"] = R.not_begun(list(parts.values()), f, "joint" if two else j.kind, 1.0 if two else wide)
                if ask.get("push") and not two:
                    x["unheld"] = unheld(j, cmd, f, over)
                if ask.get("start"):
                    x["at_start"] = ",".join(side for side, X in parts.items() if R.at_start(X, "joint" if two else j.kind, closes[side], f, full=full[side]) in ("far", "aside")) or None
                x["back"] = back is not None and f >= back
                if not two and j.known and not j.fixed:
                    x["took"], x["lifted"] = R.last_hold(j, f), R.lifted_since(j, S, f)
                if ask.get("lift_note") and not two and (c := j.now(f)) and (c["held"] or robot in R.ONLY_OPEN_OR_SHUT) and (up := R.risen(S, c, f)) is not None:
                    x["not_lifted"] = bool(up < R.RISE and (f - c["a"]) / rate <= JUST_S and not V.holds_nothing(x["gripper"]))
                if (e, f) in seen.get("wrist", {}):
                    x["wrist_offset"], x["wrist_size"] = seen["wrist"][e, f]
                elif pair and any((e, f) in t for t in seen.values()):
                    (x["wrist_offset"], x["wrist_size"]), (x["right_offset"], x["right_size"]) = (t.get((e, f), (-1, 0)) for t in seen.values())
                nxt = krs[k + 1]["frame"] if k + 1 < len(krs) else f
                if view and nxt > f and R.arm_still(S, j.o, f, nxt):
                    x["base"] = R.view_change(*(view.jpeg(shard, int(pics["jpeg_offset"][i]), int(pics["jpeg_size"][i])) for i in (f, nxt))) > R.VIEW
                if ask.get("between") and nxt - f >= 2:
                    m = (f + nxt) // 2
                    x.update(mid_row=m, mid_offset=int(pics["jpeg_offset"][m]), mid_size=int(pics["jpeg_size"][m]))
                out.append(x)
    for key, x in sorted(sets.items()):
        if R.upside_down(key, *x):
            print(f"{key}: the jaws stop narrower than their command in {x[0]} of {x[2]} rows. Are shut and open the wrong way round? Look at its frames", flush=True)
    return out


def fingerprint(V, source: str, root, keyframes: str | None = None) -> str:
    """Of what the FIELDS are made from: the keyframes (or the sha1 of an earlier file of them), and the packed store (its meta files, and the name, size and end of every table and tar;
    a Parquet file ends in its statistics)."""
    h, src = hashlib.sha1(), V.store(source, root)
    for p in (V.out_root(root) / source / "keyframes.parquet", *(src / "meta" / n for n in ("info.json", "stats.json", "episodes.parquet"))):
        sha = keyframes if keyframes and p.name == "keyframes.parquet" else hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else None
        h.update(f"{p.name} {sha}\n".encode())
    for d in ("data", "frames", "wrist", "wrist_left", "wrist_right"):
        for p in sorted((src / d).glob("shard-*")):
            if p.suffix in (".parquet", ".tar"):
                n = p.stat().st_size
                with open(p, "rb") as f:
                    f.seek(max(0, n - 4096))
                    h.update(f"{d}/{p.name} {n} ".encode() + f.read())
    return h.hexdigest()


def read(V, source: str, root, run_dir: Path, older: tuple = ()) -> list[dict]:
    """The run's FIELDS, [] where it has none yet. Another rule, other keyframes or another store: refused, since its replies were asked with these."""
    p = Path(run_dir) / FILE
    if not p.exists():
        return []
    m = pq.read_schema(p).metadata or {}
    if (got := m.get(b"open-pi ask", b"").decode()) not in (RULE, *older):
        raise SystemExit(f"{p} was made by the rule {got or 'unknown'}, not {RULE}: take a new run name")
    info = V.out_root(root) / source / "chains.json"                 # chains were added since (reason_v2.py chains): the ones before are as they were
    grown = json.loads(info.read_text()).get("grown_from", []) if info.exists() else []
    if m.get(b"open-pi made from", b"").decode() not in (fingerprint(V, source, root, x) for x in (None, *grown)):
        raise SystemExit(f"{p} was made from other keyframes or another packing of {source}: take a new run name")
    return pq.read_table(p).to_pylist()


def add(V, source: str, root, run_dir: Path, by_chain: dict[str, list[dict]], ask: dict) -> None:
    """Put the FIELDS into the keyframe rows of the chains to label (in place); made once, then read from the run's folder."""
    have = {(x["episode_index"], x["frame"]): x for x in read(V, source, root, run_dir)}
    by_episode = {krs[0]["episode_index"]: sorted(krs, key=lambda r: r["frame"]) for krs in by_chain.values()}
    todo = {e: krs for e, krs in by_episode.items() if any((e, r["frame"]) not in have for r in krs)}
    if todo:
        got = facts(V, source, root, todo, ask)
        have.update({(x["episode_index"], x["frame"]): x for x in got})
        if missing := set(todo) - {x["episode_index"] for x in got}:
            raise SystemExit(f"{source}: no rows in the store for the episodes {sorted(missing)[:5]}")
        t = pa.Table.from_pylist([have[k] for k in sorted(have)], schema=SCHEMA)
        write_parquet(t.replace_schema_metadata({b"open-pi ask": RULE.encode(), b"open-pi made from": fingerprint(V, source, root).encode()}), Path(run_dir) / FILE)
    for e, krs in by_episode.items():
        for r in krs:
            r.update({k: have[e, r["frame"]][k] for k in FIELDS})


def wrist_share(source: str, by_chain: dict[str, list[dict]], ask: dict) -> str | None:
    """How many task keyframes have a wrist picture. None at all, where the request promises them: refused."""
    if not ask.get("wrist"):
        return None
    tasks = [r for krs in by_chain.values() for r in krs if r["is_task"]]
    got = sum(r["wrist_size"] > 0 or r["right_size"] > 0 for r in tasks)
    if tasks and not got:
        raise SystemExit(f"{source}: no task keyframe has a wrist picture (no wrist/, wrist_left/ or wrist_right/ in the store?)")
    pairs = sum(r["right_size"] >= 0 for r in tasks)
    return f"{source}: {got:,} of {len(tasks):,} task keyframes ({got / max(1, len(tasks)):.0%}) have a wrist picture" + (f", {pairs:,} from the pair" if pairs else "")


def asked(V, source: str, root, run_dir: Path) -> dict[tuple[int, int], dict]:
    """{(episode, frame): the FIELDS} the replies of a run were asked with, also of an older rule in BUILDS."""
    got = {(x["episode_index"], x["frame"]): x for x in read(V, source, root, run_dir, BUILDS)}
    if not got:
        raise SystemExit(f"{run_dir}: replies to requests with the sensors' additions, but no {FILE}")
    return got
