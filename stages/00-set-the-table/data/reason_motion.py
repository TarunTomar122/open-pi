# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "requests==2.34.2"]
# ///
"""A motion text says "hold still" only where the robot does.

Until 26 December a third of the v2 motion texts were "Hold still.", and most of those rows move. The hint said "stop" where the arm
went less than 1.5 cm in 0.4 s (precise approaches, small wrist turns) and where the fingers were on their way but the command had
changed earlier; now and then the labeller also wrote "hold still" for "stop / then down". reason_v2.moves_ahead now measures these
(PROFILES[...]["still"]), and the text can follow the hint without a model, because its last clause is only the hint in words:

  repair   one motion text and its hint -> the text with that clause put right, and a goal that fits it. A text that agrees is untouched.
           Put right are a rest where the hint moves, a turn of the gripper the hint does not have (the old rule read turns from roll and yaw,
           which swing near a vertical pitch), jaws that move and are not named, and a text that names an arm twice.
  clause   a hint as that clause: ["stop", "down slightly"] -> "Hold still, then move down slightly."

reason_v2.build_rows calls repair on new replies. Old labels and keyframes are put right in place, from the packed stores (their
data/ shards; no pictures, no requests):

  python reason_motion.py rehint [--root <root>] --sources a,b     derived/reason-v2/<source>/keyframes.parquet: `moves` by today's rule
  python reason_motion.py repair [--root <root>] --sources a,b     derived/reason-v2/<source>/label-off/reasoning.parquet: `moves` and `motion`
                                 [--dry-run]                       only count

Both first work out every hint by the old rule too: an episode whose stored hints are neither the old ones nor today's was labelled from
another packing of the store. repair leaves up to 1% of such episodes as they are and refuses above that; rehint takes none. Neither writes
while a label run is going; each keeps a copy of the file it changes (reasoning-before-motion.parquet, before-motion-keyframes.parquet),
leaves the labeller's own words (motion_raw) alone, and can be run again, which changes nothing. A failure ends with a code that is not 0. Run
repair on the raw tables, before reason_more.py export (reason_ends.clean_ends reads from the motion text whether the arm moves);
reason_more.py publish does so itself.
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
import reason_ends as ends  # noqa: E402

RULE = "measured-4"                # chains.json's and a repaired table's mark for hints by today's rule: one more whenever a hint can change,
                                   # by the code here or by sources.py's gripper lists (4: psg777's grippers, 26 Dec)
STILL = ("stop", "end")
SIDES = ("left", "right")
MISMATCH = 0.01                    # more episodes than this from another packing: the store is the wrong one, and nothing is written
LIVE_S = 45 * 60                   # a status file younger than this that is not final is a label run at work (it pauses for up to 15 minutes)
# ?+ and (?>: a rest is matched with its whole tail ("for a moment") or not at all
_REST = (r"(?:(?:hold|remain|stay|keep)(?:s|ing)?\s+(?:still|stationary|motionless|position|steady)|stops?|no\s+(?:motion|movement))\b"
         r"(?:\s+(?:briefly|here|for\s+(?:a\s+(?:brief\s+|short\s+)?moment|now))\b)?+")
_RESTS = re.compile(rf"\b{_REST}", re.I)
_GRIP = r"(?:keep|hold|maintain)(?:s|ing)?\s+(?:(?:the|its|a)\s+)?(?:gripper|jaws|fingers|grip|grasp)(?:\s+(?:closed|open|shut|steady|firm|still))?\b"      # says nothing of the arm
_ONLY_REST = re.compile(rf"\W*(?:{_GRIP}\W+(?:and\s+|then\s+)*)?(?:move\s+)?{_REST}(?:\W+(?:then\s+|and\s+)?{_REST})*\W*", re.I)
_FIRST_REST, _LAST_REST = re.compile(rf"\W*{_REST}", re.I), re.compile(rf"\b{_REST}\W*$", re.I)
# a goal that is only to rest ("hold position", "stay ready"), not one about an object ("hold the cup", "maintain grip", "stay clear")
_REST_GOAL = re.compile(r"\W*(?:(?:hold|remain|stay|keep|maintain|maintaining|be)(?:\s+(?:still|stationary|idle|ready|steady|motionless|in\s+place|(?:the\s+|this\s+|current\s+)*(?:position|pose|posture|stillness)))*"
                        r"|wait|pause|idle|rest|stop|steady|stabili[sz]e(?:\s+position)?|none|no\s+(?:motion|movement|action))(?:\s+(?:briefly|here|now|for\s+(?:a\s+moment|now)|before\s+\w+ing(?:\s+\w+)?))*\W*", re.I)
# a goal that is an act the robot is about to do ("close fingers", "begin approach"), not a noun or something over ("grasp secured", "lift complete")
_ACT_GOAL = re.compile(r"(?!.*\b(?:secured|complete[ds]?|completion|confirmed|maintained|achieved|established|done|finished|ready|stable|successful|is|are)\b)"
                       r"(close|open|lift|raise|lower|release|grasp|grab|grip|pick|move|let\s+go|reach|approach|pull|push|insert|rotate|turn|tilt|carry|place|put|"
                       r"drop|pour|bring|initiate|begin|start|clear|retract|retreat|withdraw|descend|ascend|slide|fold|press|get|transport|return|back)\b(?!\s*,|\s+(?:of|phase|position|point|pose)\b)", re.I)
# and what a state says when that act is going on or over ("the gripper is closing on the cup"): such a goal is left as it is
_SHUTS = r"clos(?:ed|es|ing)|grasp(?:ed|s|ing)|gripp(?:ed|ing)|grips|grabb(?:ed|ing)|holds|holding|held|secured"
_OPENS = r"open|open(?:ed|s|ing)|releas(?:ed|es|ing)|let(?:s|ting)\s+go|dropp(?:ed|ing)"
_GOING = dict(close=_SHUTS, grasp=_SHUTS, grab=_SHUTS, grip=_SHUTS, open=_OPENS, release=_OPENS, drop=_OPENS) | {"let go": _OPENS}
_TURNS = {"rotate clockwise": r"(?<!counter)(?<!counter-)clockwise", "rotate counterclockwise": r"counter-?clockwise", "tilt": r"tilt\w*", "rotate": r"rotat\w*|twist\w*"}
_JAWS = re.compile(r"\b(?:clos(?:e|es|ing)|open(?:s|ing)?|releas\w+|grasp\w*|grab\w*|grip|grips|gripping|squeez\w+|pinch\w*|let(?:s|ting)?\s+go|jaws?|fingers?)\b", re.I)
# an arm that does something ("Left arm: ...", "...; the right arm holds"), not one that something is done to ("toward the right gripper")
_ARM = re.compile(r"(?:^|[.;,:!?]|\b(?:and|while|as|but|then|also)\b)\s*(?:the\s+)?\b(left|right)\s+(?:arm|gripper|hand)\b", re.I)
_OPEN_END = re.compile(r"\b(?:toward|towards|to|the|a|an|of|at|from|with|and|on|in|into|onto|over|near|for|by|its)\W*$", re.I)      # nothing can be added after it
_LAST = re.compile(r"(.*?[.;!?])?\s*([^.;!?]*[.;!?]?)\s*", re.S)


def phrase(hint: str) -> str:
    """One part of a hint in words: "right, down slightly, close gripper" -> "move right, down slightly, close gripper"."""
    if hint in STILL:
        return "hold still"
    return hint if re.match(r"(?:rotate|tilt|close|open)\b", hint) else f"move {hint}"


def _halves(hint: str) -> tuple[str, str]:
    """(the arm's words, the gripper's) of one part of a hint."""
    words = hint.split(", ")
    return ", ".join(w for w in words if not w.endswith(" gripper")), ", ".join(w for w in words if w.endswith(" gripper"))


def clause(parts: list[str]) -> str:
    """The parts of a hint as a clause without its capital and full stop. What goes on from one part to the next is said once
    ("down, close gripper", "down slightly" -> "move down, close gripper")."""
    said, arm, grip = [], "", ""
    for p in parts:
        a, g = ("stop", "") if p in STILL else _halves(p)
        new = ", ".join(x for x, was in ((a, arm), (g, grip)) if x and x.removesuffix(" slightly") != was)
        if new and p != "end":
            moved = arm not in ("", "stop") and said and said[-1].startswith("move ")
            said.append(phrase(new).removeprefix("move " if moved else ""))
        arm, grip = a.removesuffix(" slightly"), g
    return ", then ".join(said) or "hold still"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


def arm_parts(moves) -> dict[str, list[str]]:
    """{"left": its parts, "right": ...} of a two-arm hint, {} of a one-arm hint."""
    out = collections.defaultdict(list)
    for m in moves:
        for x in m.split("; "):
            side, colon, words = x.partition(" arm: ")
            if colon and side in SIDES:
                out[side].append(words)
    return dict(out)


def real(parts) -> bool:
    return any(p not in STILL for p in parts)


def moving(moves) -> bool:
    """Does a hint, of one arm or two, name any motion?"""
    return real([p for ps in arm_parts(moves).values() for p in ps] or moves)


def _named(said: str) -> set[str]:
    """The turns of the gripper a clause names; "rotate" alone when it does not say which way."""
    got = {word for word, pat in _TURNS.items() if re.search(rf"\b(?:{pat})\b", said, re.I)}
    return got - {"rotate"} if got & {"rotate clockwise", "rotate counterclockwise"} else got


def against(said: str, parts: list[str], turns: list[set] | None = None) -> bool:
    """Does the clause of one arm say what its hint does not have: a rest (alone, first, last or at all) where the hint moves there, or a
    turn of the gripper that is neither in the hint nor in `turns`? turns: the true turns of each half (reason_v2.true_turns), since a hint
    names a turn beside a fast move only from 0.2 rad; None: turns are not judged. Which way it moves is not compared."""
    if real(parts) and _RESTS.search(said) and (_ONLY_REST.fullmatch(said) or "stop" not in parts or (_FIRST_REST.match(said) and parts[0] != "stop")
                                                or (_LAST_REST.search(said) and parts[-1] != "stop")):
        return True
    return turns is not None and any(word not in ", ".join(parts) and not any(w.startswith(word) for half in turns for w in half) for word in _named(said))


def _again(said: str, parts: list[str], turns: list[set] | None) -> str:
    """The hint's words for a clause, with the true turns the clause named and the hint does not."""
    out, named = list(parts), _named(said)
    for i, half in enumerate(turns or ()):
        if i < len(parts) and parts[i] not in STILL:
            arm, grip = _halves(parts[i])
            more = [w for w in sorted(half) if w not in parts[i] and any(w.startswith(n) for n in named)]
            out[i] = ", ".join(x for x in (arm, *more, grip) if x)
    return clause(out)


def fit(said: str, parts: list[str], turns: list[set] | None = None) -> str:
    """The clause of one arm (no capital, no full stop) as its hint has it: the hint's own words where the clause is `against` it, and else
    the clause, with "close gripper" / "open gripper" added where the hint has them and the clause says nothing of the jaws."""
    if against(said, parts, turns):
        return _again(said, parts, turns)
    jaws = [_halves(p) for p in parts if p not in STILL]
    words = list(dict.fromkeys(g for _, g in jaws if g))
    if not words or _JAWS.search(said) or not re.search(r"\w", said):
        return said
    if _RESTS.search(said) or re.search(r"\bthen\b", said, re.I) or _OPEN_END.search(said):       # where among its parts? the hint knows
        return _again(said, parts, turns)
    if not _halves(parts[0])[0] and parts[0] not in STILL:
        return f"{words[0]}, then {said[:1].lower()}{said[1:]}" + "".join(f", then {w}" for w in words[1:])
    return said + (", " if _halves(parts[0])[1] else ", then ") + ", then ".join(words)


def _split(motion: str, two: bool = False) -> tuple[str, str | None, str]:
    """(the state, the goal or None, the clause of the gripper's motion; two: of both arms, a sentence each)."""
    state, goal, move = ends._GOAL.fullmatch(motion).groups()
    if goal is None:
        a = re.search(r"(?:^|(?<=[.;!?]\s))(?:the\s+)?(?:(?:left|right)\s+(?:arm|gripper|hand)|both\s+arms)\b", state, re.I) if two else None
        a, b = (state[:a.start()], state[a.start():]) if a else _LAST.fullmatch(state).groups()
        return (a or "").strip(), None, b.strip()
    return state.strip(), goal.strip(), (move or "").strip()


def _two_arms(move: str, arms: dict[str, list[str]], turns: dict | None = None) -> str:
    """`fit` for the clause of each arm; the hint's own words for both when an arm is named twice (once for each half of the hint), or both are
    said to rest and one does not."""
    whole = ". ".join(_sentence(f"{s} arm: {_again(move, p, turns and turns.get(s))}")[:-1] for s, p in arms.items())
    said = list(_ARM.finditer(move))
    if len({m[1].lower() for m in said}) < len(said):
        return whole + "."
    if re.search(rf"\b(?:both|the)\s+(?:arms|grippers|hands)\b\W*(?:both\s+)?{_REST}", move, re.I):
        return whole + "." if any(real(p) for p in arms.values()) else move
    out, at = "", 0
    for m, end in zip(said, [m.start(1) for m in said[1:]] + [len(move)]):
        lead, body, tail = re.fullmatch(r"(\W*(?:(?:is|also|both|then)\s+)?)(.*?)((?:\W+(?:and|while|as|but|then|also|the))*\W*)", move[m.end():end], re.S | re.I).groups()
        side = m[1].lower()
        new = fit(body, arms.get(side) or ["stop"], turns and turns.get(side))
        out += move[at:m.end()] + (lead + body if new == body else lead + new if new.startswith(body) else ": " + new) + tail
        at = end
    return out + move[at:]


def _ahead(goal: str, state: str) -> bool:
    """Is a goal an act that has not begun, as far as the state says?"""
    m = _ACT_GOAL.match(goal)
    if not m:
        return False
    verb = re.sub(r"\s+", " ", m[1].lower())
    return not re.search(rf"\b(?:{_GOING.get(verb) or verb.rstrip('e') + '(?:t|p)?ing'})\b", state, re.I)


def repair(motion: str | None, moves, subtask: str | None = None, turns: dict | None = None) -> str | None:
    """The motion text of a keyframe with its last clause as its hint (`moves`) has it, where the two disagree (fit). A goal that is only to
    rest then becomes the subtask, if the hint moves. Where the whole hint is a stop, a goal that is an act ("close fingers") becomes one still
    ahead ("prepare to close fingers"). turns: the row's true turns, {"": [those of each half]} or by arm; without them no turn is taken for
    wrong. Everything else is left as it is; repair(repair(x)) == repair(x)."""
    moves = list(moves or [])
    if not motion or not moves or moves == ["end"]:
        return motion
    arms = arm_parts(moves)
    state, goal, move = _split(motion, bool(arms))
    if arms:
        new = _two_arms(move, arms, turns)
    else:
        body = move.rstrip(" .;!?")
        new = move if (to := fit(body, moves, turns and turns.get(""))) == body else _sentence(to)
    sub, was = (subtask or "").strip().rstrip("."), goal
    if moving(moves):
        if new != move and goal is not None and _REST_GOAL.fullmatch(goal) and sub and sub != ends.DONE:
            goal = sub + "."
    elif goal and _ONLY_REST.fullmatch(new) and "end" not in " ".join(moves).split() and _ahead(goal, state):
        goal = "prepare to " + goal[0].lower() + goal[1:]
    if new == move and goal == was:
        return motion
    return " ".join(x for x in (state, f"Goal: {goal}" if goal is not None else "", new) if x)


def repair_rows(rows: list[dict], count: collections.Counter | None = None, turns: dict | None = None) -> list[dict]:
    """The rows of a reasoning table (whole episodes, any order) with repair on `motion`, whose `moves` are by today's rule. An episode's last
    keyframe keeps its text: it alone may say that the robot stops. `motion_raw`, the labeller's own words, is left alone. turns: {(episode, row): its true turns}."""
    count, last = collections.Counter() if count is None else count, {}
    for r in rows:
        last[r["episode_index"]] = max(last.get(r["episode_index"], 0), r["frame"])
    out = []
    for r in rows:
        new = r
        if r["frame"] < last[r["episode_index"]] and r.get("motion"):
            new = dict(r, motion=repair(r["motion"], r["moves"], r.get("latest_subtask"), (turns or {}).get((r["episode_index"], r["frame"]))))
        count["rows"] += 1
        count["texts changed"] += new.get("motion") != r.get("motion")
        out.append(new)
    return out


# ---------------------------------------------------------------- files

def _sources():
    p = str(Path(__file__).resolve().parents[2] / "06-v2-data")
    if p not in sys.path:
        sys.path.append(p)
    import sources
    return sources


def gripper_low_open(key: str) -> bool:
    """stages/06-v2-data/sources.py's list of the sets whose gripper value falls as the jaws open. What a store's statistics or a
    label plan say of them may be from an older list."""
    return _sources().gripper_low_open(key)


def new_hints(V, source: str, root, want: dict[int, set], shards) -> dict[int, dict]:
    """{episode: old: [{row: hint by the old rule}], new: {row: hint by today's}, wrong: the same two with open and shut the wrong way round,
    turns: {row: its true turns}, texts: its instructions} of the wanted rows, from the packed store. wrong is empty but for the sets whose
    gripper value falls as the jaws open (sources.gripper_low_open: labelled before reason_v2 knew of them), and those that were taken for such sets
    until 26 December and are not: psg777's (sources.reason_gripper_wrong, or still in the store's statistics)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    src = V.store(source, root)
    prof = V.profile_for(json.load(open(src / "meta" / "info.json"))["embodiment"])
    listed = set(json.load(open(src / "meta" / "stats.json")).get("gripper_low_open") or ()) if (src / "meta" / "stats.json").exists() else set()
    meta = {e["episode"]: e for e in pq.read_table(src / "meta" / "episodes.parquet").to_pylist() if e["episode"] in want}
    scales, out = V.gripper_scales(src), {}
    for shard in sorted(shards):
        t = pq.read_table(src / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "row", "state", "action"])
        t = t.filter(pc.is_in(t["episode"], pa.array(sorted(want), t["episode"].type))).sort_by([("episode", "ascending"), ("row", "ascending")])
        ep = t["episode"].to_numpy()
        S, A = (t[k].combine_chunks().flatten().to_numpy().reshape(len(t), -1).astype(np.float64) for k in ("state", "action"))
        for e in np.unique(ep).tolist():
            i, m = np.flatnonzero(ep == e), meta[e]
            key = m.get("stats_key") or ""
            flip, rows, rate = gripper_low_open(key), sorted(r for r in want[e] if r < len(i)), m["fps"] / m["step"]
            s, a = V.scaled(S[i], A[i], prof, scales.get(m.get("stats_key") or source), flip)
            old = [V.move_hints(s, a, rows, rate, prof, old=True)]
            wrong = []
            if flip or key in listed or _sources().reason_gripper_wrong(key):
                x = V.scaled(S[i], A[i], prof, scales.get(key or source), not flip)
                wrong = [V.move_hints(*x, rows, rate, prof, old=o) for o in (True, False)]
            out[e] = dict(old=old, wrong=wrong, new=V.move_hints(s, a, rows, rate, prof), turns=V.true_turns(s, rows, rate, prof),
                          texts={V.norm_instr(x) for x in (m["instruction"], *(m.get("instructions") or []))})
    return out


def settle(V, source: str, rows: list[dict], hints: dict, count: collections.Counter) -> tuple[list[dict], set]:
    """(the rows with `moves` by today's rule, the episodes left as they are: their stored hints are neither the old rule's nor today's).
    An episode whose hints never move could be any other that rests: its instruction must be the store's too. Refuses above MISMATCH."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["episode_index"]].append(r)
    good = set()
    for e, rs in by.items():
        h = hints.get(e) or dict(old=[], new={}, texts=set())
        right, wrong = (any(all(list(r["moves"]) == x.get(r["frame"]) for r in rs) for x in xs) for xs in ((h["new"], *h["old"]), h.get("wrong", ())))
        if (right or wrong) and (any(moving(r["moves"]) for r in rs) or V.norm_instr(rs[0].get("instruction")) in h["texts"]):
            good.add(e)
            count["episodes with open and shut the wrong way round"] += wrong and not right
    bad = set(by) - good
    count["episodes"] += len(by)
    count["episodes of another packing (left as they are)"] += len(bad)
    if len(bad) > MISMATCH * len(by):
        raise SystemExit(f"{source}: nothing written: the stored hints of {len(bad):,} of {len(by):,} episodes are not from this store (episodes {sorted(bad)[:5]} ...)")
    out = []
    for r in rows:
        m = hints[r["episode_index"]]["new"][r["frame"]] if r["episode_index"] in good else r["moves"]
        count["hints changed"] += list(m) != list(r["moves"])
        out.append(dict(r, moves=m))
    return out, bad


def _hints_for(V, source: str, root, rows, shard: str):
    want = collections.defaultdict(set)
    for r in rows:
        want[r["episode_index"]].add(r["frame"])
    return new_hints(V, source, root, want, {r[shard] for r in rows})


def _rests(rows) -> int:
    return sum(bool(re.search(r"\bhold still\W*$", r["motion"] or "", re.I)) and bool(_ONLY_REST.fullmatch(_split(r["motion"])[2])) for r in rows)


def at_work(V, root) -> list[str]:
    """The label runs that are going, in this data root or in the second round's inside it, by their status files."""
    tops = (V.out_root(root), Path(root) / "derived" / "reason-v2-more" / "derived" / "reason-v2")
    return [str(p) for top in tops for p in sorted(top.glob("status-*.json")) if time.time() - p.stat().st_mtime < LIVE_S
            for st in [json.loads(p.read_text())] if not st.get("final") or st.get("stopped") == V.TIME_UP]       # a run out of time starts again


def before(path: Path, name: str) -> None:
    """A copy of a file beside it, the first time it is about to be changed."""
    keep = path.with_name(name)
    if not keep.exists():
        tmp = keep.with_name(keep.name + ".tmp")
        shutil.copyfile(path, tmp)
        os.replace(tmp, keep)


def _cleaned(rows) -> dict:
    """The rows as the loaders read them (reason_ends.load_clean)."""
    return {(r["episode_index"], r["frame"]): r for r in ends.clean_ends(ends.own_episodes(ends.matching(rows)))}


def by_rule(path: Path) -> bool:
    import pyarrow.parquet as pq
    return (pq.read_schema(path).metadata or {}).get(b"open-pi motion hints") == RULE.encode()


def repair_table(V, path: Path, source: str, root, dry: bool = False, keep: bool = True) -> collections.Counter:
    """Put `moves` and `motion` of one reasoning.parquet right, in place; its other columns, order and metadata stay. keep: a copy of the
    table as it was, reasoning-before-motion.parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from common import write_parquet
    t, count = pq.read_table(path), collections.Counter()
    rows = t.select([c for c in t.column_names if c not in ("raw_reply", "think_raw", "motion_raw")]).to_pylist()
    count["\"Hold still.\" before"] = _rests(rows)
    hints = _hints_for(V, source, root, rows, "image_shard")
    fixed, bad = settle(V, source, rows, hints, count)
    turns = {(e, r): x for e, h in hints.items() for r, x in h["turns"].items()}
    new = iter(repair_rows([f for f in fixed if f["episode_index"] not in bad], count, turns))
    fixed = [f if f["episode_index"] in bad else next(new) for f in fixed]
    count["\"Hold still.\" after"] = _rests(fixed)
    if "memory_out" in t.column_names:                # what the loaders' cleaning reads from the motion text changes with it
        a, b = _cleaned(rows), _cleaned(fixed)
        for c in ("think", "memory_out"):
            count[f"cleaned {c} changed"] = sum(a[k].get(c) != b[k].get(c) for k in a)
    if not dry and (count["hints changed"] or count["texts changed"] or not by_rule(path)):
        if keep and not by_rule(path):
            before(path, "reasoning-before-motion.parquet")
        for c in ("moves", "motion"):
            t = t.set_column(t.column_names.index(c), t.schema.field(c), pa.array([r[c] for r in fixed], t.schema.field(c).type))
        write_parquet(t.replace_schema_metadata({**(t.schema.metadata or {}), b"open-pi motion hints": RULE.encode()}), path)
    return count


def rehint(V, source: str, root, dry: bool = False) -> collections.Counter:
    """keyframes.parquet of a source with `moves` by today's rule, so that chains not labelled yet are asked with them. The file as it was
    stays as before-motion-keyframes.parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from common import atomic_write_json, write_parquet
    d, count = V.out_root(root) / source, collections.Counter()
    t = pq.read_table(d / "keyframes.parquet")
    rows = t.select(["episode_index", "frame", "shard", "moves", "instruction"]).to_pylist()
    fixed, bad = settle(V, source, rows, _hints_for(V, source, root, rows, "shard"), count)
    if bad:                                          # a chain is asked with its hints: here not even one may be wrong
        raise SystemExit(f"{source}: {dict(count)}: keyframes.parquet is not from this store; make it again with reason_v2.py chains")
    count["\"stop\" alone before"], count["\"stop\" alone after"] = (sum(not real(r["moves"]) and "stop" in r["moves"] for r in x) for x in (rows, fixed))
    info = json.load(open(d / "chains.json")) if (d / "chains.json").exists() else {}
    if not dry and (count["hints changed"] or info.get("move_rule") != RULE):
        before(d / "keyframes.parquet", "before-motion-keyframes.parquet")
        write_parquet(t.set_column(t.column_names.index("moves"), t.schema.field("moves"), pa.array([r["moves"] for r in fixed], t.schema.field("moves").type)),
                      d / "keyframes.parquet")
        atomic_write_json(d / "chains.json", dict({k: x for k, x in info.items() if k != "grown_from"}, move_rule=RULE))      # no earlier file has these hints
    return count


def need_rule(V, root, source: str) -> None:
    """Stop unless the keyframes of a source have hints by today's rule."""
    p = V.out_root(root) / source / "chains.json"
    if not p.exists() or json.load(open(p)).get("move_rule") != RULE:
        raise SystemExit(f"{source}: keyframes.parquet has hints of an old rule, which say \"stop\" while the arm moves slowly or the jaws are on "
                         f"their way, or open for shut (psg777). First: reason_motion.py rehint --root {root} --sources {source}")


def main():
    import reason_v2 as V
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("rehint", "repair"))
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--run", default="off")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root, failed = Path(a.root or V.data_root()), []
    if not a.dry_run and (live := at_work(V, root)):
        raise SystemExit(f"nothing written: a label run is going ({', '.join(live)}). Stop it, or wait until {LIVE_S // 60} minutes after its last word")
    for s in a.sources.split(","):
        d = V.out_root(root) / s
        path = d / "keyframes.parquet" if a.command == "rehint" else d / f"label-{a.run}" / "reasoning.parquet"
        try:
            if not path.exists():
                raise SystemExit(f"{s}: no files: {path} is not there")
            count = rehint(V, s, root, a.dry_run) if a.command == "rehint" else repair_table(V, path, s, root, a.dry_run)
            print(json.dumps(dict(source=s, dry_run=a.dry_run, **count)), flush=True)
        except (Exception, SystemExit) as e:           # the other sources still get their turn
            failed.append(s)
            print(f"FAILED {s}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")


if __name__ == "__main__":
    main()
