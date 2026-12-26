"""What a repair turn may not do to a reply (reason_v2.cmd_label; the audit of the pilot d26-repair4, 26 December: of 12 keyframes it changed, 5 got right, 3
stayed wrong and 4 got wrong).

  freed      the task steps after the last release. There an end step ("move clear of the bin", "wait") always counts as a subtask (reason_format.END), and
             where a repair makes one an earlier step again, keep_ends puts it back: so100_v3 21539 was told to "grasp the red cube" with the cube in the bin
  flips      the texts sent back for their word about the jaws in which only that word changed: "The open gripper is near the cube" became "The closed gripper
             is near the cube", and the cube was at the other end of the table. They go back once more; where that changes nothing either, the reply names them
             (left_out), `build` writes their steps beside the table (FLIPPED), and the drop list takes them (reason_sensors.check)
"""
from __future__ import annotations

import re

import reason_format as rf

FLIPPED = "flipped.json"         # beside a reasoning.parquet: {episode: {frame of a task step: its think}}
SAME = "only its word about the jaws has changed"
_JAWS = re.compile(r"\b(?:open(?:ed|ing|s)?|clos(?:e|es|ed|ing)|shut(?:s|ting)?|empty|partly|partially|fully|half|part-way|slightly|still|now|already|wide)\b", re.I)
_LETS_GO = re.compile(r"\s*(?:release|let go|drop|open)\b", re.I)


def freed(krs: list[dict], arms) -> list[str]:
    """The task steps from the last release on: from the first keyframe with every pair of jaws open that was shut, and after the last one that holds something.
    All of them where no jaws ever change (a push); none where they shut and never open. krs: in order; arms: a gripper hint -> {side: hint}."""
    from reason_v2 import PART_WAY
    hints = [arms(r["gripper"]) or {"": r["gripper"]} for r in krs]
    shut = {side: [h[side].startswith("closed") for h in hints] for side in hints[0]}
    if all(len(set(x)) == 1 for x in shut.values()):
        return [] if any(PART_WAY in g for h in hints for g in h.values()) else [r["step_id"] for r in krs if r["is_task"]]
    opens = [k for x in shut.values() for k in range(1, len(x)) if x[k - 1] and not x[k]]
    if not opens:
        return []
    start = max(opens + [k + 1 for k, h in enumerate(hints) if any(PART_WAY in g for g in h.values())])
    return [r["step_id"] for r in krs[start:] if r["is_task"]]


def keep_ends(reply: dict, before: dict | None, ids) -> list[str]:
    """Give the steps `ids` (freed) back the end step that they had in the reply before, where the repair names an earlier step of the plan (in place)."""
    said = {s.get("id"): s.get("subtask") for s in (before or {}).get("task_steps") or []}
    fixes = []
    for s in reply.get("task_steps") or []:
        old, new = said.get(s.get("id")), s.get("subtask")
        if s.get("id") not in ids or not isinstance(old, str) or not isinstance(new, str) or not rf.END.match(old.strip()):
            continue
        done = (s.get("memory") or {}).get("done")
        if rf.END.match(new.strip()) or _LETS_GO.match(new) or rf.norm_step(new) == rf.DONE_SUBTASK or not isinstance(done, list) or all(done):
            continue
        s["subtask"] = old
        fixes.append(f"{s['id']} subtask: {new!r} -> {old!r}, as before the repair: the last release is behind it")
    return fixes


def bare(text: str) -> list[str]:
    return re.findall(r"[a-z]+", _JAWS.sub(" ", text.lower()))


def texts(reply: dict) -> list[tuple[str, str, str]]:
    """(step, field, text) of all that a reply says of the jaws and of what they hold."""
    out = [(s.get("id"), "motion", s.get("motion")) for s in reply.get("motion_steps") or []]
    for s in reply.get("task_steps") or []:
        mem = s.get("memory") or {}
        out += [(s.get("id"), k, x) for k, x in (("think", s.get("think")), ("subtask", s.get("subtask")), ("memory event", mem.get("event")))]
        out += [(s.get("id"), "memory objects", f"{o.get('name')}: {o.get('state')}") for o in mem.get("objects") or [] if isinstance(o, dict)]
    return [x for x in out if isinstance(x[2], str)]


def flips(reply: dict, spots: list[tuple[str, str, str]], wrong=()) -> list[tuple[str, str, str]]:
    """The sentences sent back (step, field, sentence) that are the same in `reply` but for their word about the jaws, as they stand now. Not those that
    still go against the jaws (`wrong`): the drop list finds them."""
    import reason_sensors as sensors
    now, out = texts(reply), []
    for i, col, was in spots:
        same = next((x for j, c, text in now if (j, c) == (i, col) for x in sensors.sentences(text) if bare(x) == bare(was)), None)
        if same is not None and (i, col, same) not in wrong:
            out.append((i, col, same))
    return out


def flip_errors(found) -> list[str]:
    return [f"{i} {col}: {x[:120]!r}: {SAME}, and the rest of the sentence was written for the other state of the jaws. Look at this picture again: how far is the gripper from the object, and what lies "
            f"between its fingers? Write the whole text of this step anew, as the picture shows it" for i, col, x in found]


def left_out(found, task_ids: list[str], motion_ids: list[str]) -> list[str]:
    """The task steps that go with such sentences: a motion text goes with the task step before it."""
    at, order = {}, list(motion_ids)
    now = None
    for i in order:
        now = i if i in set(task_ids) else now
        at[i] = now
    return sorted({at[i] for i, _, _ in found if at.get(i)}, key=order.index)
