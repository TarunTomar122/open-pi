"""What a repair turn may not do to a reply (reason_v2.cmd_label; the audit of the pilot d26-repair4, 26 December: of 12 keyframes it changed, 5 got right, 3
stayed wrong and 4 got wrong).

  freed      the task steps after the last release. There an end step ("move clear of the bin", "wait") always counts as a subtask (reason_format.END), and
             where a repair makes one an earlier step again, keep_ends puts the whole step back: so100_v3 21539 was told to "grasp the red cube" with the cube in the bin
  flips      the texts sent back for their word about the jaws in which only that word changed: "The open gripper is near the cube" became "The closed gripper
             is near the cube", and the cube was at the other end of the table. They go back once more; where that changes nothing either, the reply names them
             (left_out; with them the steps whose texts still hold something in empty jaws), `build` writes their steps beside the table (FLIPPED), and the drop list takes them (reason_sensors.check)
"""
from __future__ import annotations

import copy
import re

import reason_format as rf

FLIPPED = "flipped.json"         # beside a reasoning.parquet: {episode: {frame of a task step: its think, as the labeller wrote it}}
SAME = "only its word about the jaws has changed"
_JAWS = re.compile(r"\b(?:open(?:ed|ing|s)?|clos(?:e|es|ed|ing)|shut(?:s|ting)?|empty|partly|partially|fully|half|part-way|slightly|still|now|already|wide|not|no|longer)\b", re.I)
_LETS_GO = re.compile(r"\s*(?:release|let go|drop|open)\b", re.I)


def grasps(hints: list[str], empty: list[bool | None]) -> list[tuple[int, int]]:
    """(first keyframe, the one after the last) of the stretches in which one pair of jaws is shut on something, as far as its hints tell: shut after it was
    open, or stopped part-way. Not where the last sure reading of the stretch says that they hold nothing (empty; None: not sure), nor where they are shut from the start."""
    from reason_v2 import PART_WAY
    out, k = [], 0
    while k < len(hints):
        z = k
        while z < len(hints) and hints[z].startswith(("closed", "closing")):
            z += 1
        if z > k and (any(PART_WAY in h for h in hints[k:z]) or k > 0 and next((x for x in reversed(empty[k:z]) if x is not None), None) is not True):
            out.append((k, z))
        k = max(z, k + 1)
    return out


def freed(krs: list[dict], arms) -> list[str]:
    """The task steps from the last release on: from the first keyframe at which every pair of jaws that took something is open again for good. None without such a
    release: a push, jaws that never shut, and an object that is still held at the end. A bare "closed" after "open" counts as a grasp, since Fractal's hints
    and thin objects say no more; only jaws that are surely empty (so100_v3 21539 shuts them on the way home) do not. Jaws that are partly open after it may be
    around something again: nothing is freed up to there. Where the release fell between two keyframes, the first keyframe at which they surely hold nothing counts (so100_v1 4207).
    Jaws that shut again, perhaps on something thin, free the steps only from where the arm is back (`back`): before that it may be taking and carrying that. krs: in order; arms: a hint -> {side: hint}."""
    from reason_v2 import OPENING, PARTLY
    hints = [arms(r["gripper"]) or {"": r["gripper"]} for r in krs]
    sure, start = [True if r.get("jaws") == "empty" or r.get("unheld") else False if r.get("jaws") in ("held", "shut") else None for r in krs], []
    empty = [True if r.get("back") else x for r, x in zip(krs, sure)]
    for side in hints[0]:
        mine = [h[side] for h in hints]
        if took := grasps(mine, sure):
            again = max((k + 1 for k, h in enumerate(mine) if h == PARTLY), default=0)
            shut = max((k for k in range(*took[-1]) if empty[k] is not True), default=took[-1][0] - 1) + 1               # the release may fall between two keyframes with shut jaws
            go = next((k for k in range(max(shut, again), len(mine)) if mine[k].startswith("open") or mine[k] == OPENING or empty[k] is True), None)
            if go is None:
                return []
            start.append(go)
    return [r["step_id"] for r in krs[max(start):] if r["is_task"]] if start else []


def named(errors) -> set[str]:
    """The steps that some errors name, but for a subtask that shares no word with the plan."""
    return {i for e in errors if "shares no object or verb" not in e for i in re.findall(r"\be\d+f\d+\b", e)}


def keep_ends(reply: dict, before: dict | None, ids, wrong=(), errors=lambda y: []) -> tuple[list[str], list[str]]:
    """Give the steps `ids` (freed) back the end step that they had in the reply before, where the repair names a step of the plan again (in place). The whole step comes
    back, its think, memory and motion texts too, since the repair wrote those for the other subtask. Where the step had another fault before (`wrong`: named()),
    or the whole step does not fit the new reply (errors: a reply -> its problems), only the subtask does, and the step is left out of training.
    Returns the fixes and the steps to leave out."""
    old, fixes, left = {s.get("id"): s for s in (before or {}).get("task_steps") or []}, [], []
    texts_, order = {m.get("id"): m for m in (before or {}).get("motion_steps") or []}, [m.get("id") for m in reply.get("motion_steps") or []]
    steps = reply.get("task_steps") or []
    for k, s in enumerate(steps):
        i, was, new = s.get("id"), (old.get(s.get("id")) or {}).get("subtask"), s.get("subtask")
        if i not in ids or not isinstance(was, str) or not isinstance(new, str) or not rf.END.match(rf.norm_step(was)):
            continue
        done = (s.get("memory") or {}).get("done")
        if rf.END.match(rf.norm_step(new)) or _LETS_GO.match(new) or rf.norm_step(new) == rf.DONE_SUBTASK or not isinstance(done, list) or all(done):
            continue
        if not any(rf.content_words(new) & rf.content_words(t) for t in reply.get("plan") or [] if isinstance(t, str)):
            continue
        nxt = steps[k + 1].get("id") if k + 1 < len(steps) else None
        mine = order[order.index(i):order.index(nxt) if nxt in order else None] if i in order else [i]
        s["subtask"] = was
        whole = copy.deepcopy(reply)
        whole["task_steps"][k] = copy.deepcopy(old[i])
        whole["motion_steps"] = [copy.deepcopy(texts_[m["id"]]) if m.get("id") in mine and m.get("id") in texts_ else m for m in whole.get("motion_steps") or []]
        fits = not {i, *mine} & set(wrong) and not set(errors(copy.deepcopy(whole))) - set(errors(copy.deepcopy(reply)))
        if fits:
            steps[k] = whole["task_steps"][k]
            reply["motion_steps"] = whole["motion_steps"]
        else:
            left.append(i)
        fixes.append(f"{i} subtask: {new!r} -> {was!r}, as before the repair: the last release is behind it" + ("" if fits else "; its other texts do not fit, so the step is left out"))
    return fixes, left


def restore(rep: dict, tried: list[dict], ids, errors) -> list[str]:
    """keep_ends for a saved reply (a line of replies.jsonl; changed in place) of a run whose code did not have it: along its chain's attempts, in order."""
    before, wrong, odd, first = None, set(), {}, 0
    for a in tried:
        if a["type"] != "reply":
            continue
        y = copy.deepcopy(a.get("reply"))
        size = (a.get("usage") or {}).get("prompt_tokens") or 0
        if a["try"] == 0 or 0 < size <= first:               # a fresh start, also of a chain that a stop cut off (its number goes on): nothing was repaired. A repair turn asks more than the first request
            before, wrong, odd, first = None, set(), {}, size
        if not y:
            continue
        fixes, left = keep_ends(y, before, ids, wrong, errors)
        thinks = {s.get("id"): s.get("think") for s in y.get("task_steps") or []}
        odd = {i: t for i, t in {**odd, **{i: thinks[i] for i in left}}.items() if thinks.get(i) == t}
        before, wrong = y, named([*(a.get("errors") or []), *(a.get("fixes") or [])])
        if a.get("raw") == rep.get("raw"):
            if fixes or odd:
                rep.update(reply=y, fixes=[*(rep.get("fixes") or []), *fixes], left_out=sorted({*(rep.get("left_out") or []), *odd}))
            return fixes
    return []


def bare(text: str) -> list[str]:
    return [w.removesuffix("s") for w in re.findall(r"[a-z]+", _JAWS.sub(" ", text.lower()))]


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
