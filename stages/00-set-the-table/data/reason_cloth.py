"""Cloth tasks of the two-arm robot (reason_v2.py label --ask sensors): shirts onto hangers, shorts folded.

The audit of 26 December found 27% of yam_abc's steps wrong, 44 of 45 of them in cloth tasks, and mostly ahead of the pictures: "placement complete"
while the shirt is still being worked onto the hanger (23915), "folded twice" while the shorts are being straightened (6474). So every task step
of such a chain first gives the cloth's state in its picture, and whether the goal of the plan step at work is visible there. errors() holds the
plan to these two fields: a step is done only where they show it. The texts have a small guard only (_BLATANT), since in-progress words are many.
The fields stay in the raw reply; no table, loader or export has them.
"""
from __future__ import annotations

import re

STATES = {
    "crumpled": "bunched up or in a heap, on the table or in the grippers",
    "straightening": "being spread, pulled, shaken or smoothed, or held up by the grippers with nothing folded yet",
    "flat": "spread out with no fold in the body of the cloth; sleeves or edges tucked in still count as flat",
    "folding": "a fold is being made and is not laid down yet",
    "folded_once": "exactly one fold is laid down, as in half",
    "folded_done": "folded as far as this task needs: every fold is laid down",
    "mounting_hanger": "partly on a hanger, or being put on, straightened on or taken off it",
    "on_hanger": "fully on a hanger, both shoulders or the whole waistband, with no gripper still working it on",
    "on_line": "on a hanger that hangs on the clothesline or rack by itself",
}
FIELDS = ("cloth_state", "goal_visible")
HELD = "no_cloth.json"                # beside a label file or in a run's folder: its cloth tasks give no reasoning, also in later passes. Delete it to undo that
MARK = "the cloth fields"             # in every line of errors()

_NAMES = (r"(?:(?:t-?\s?|under|sweat)?shirts?|tees?|polos?|shorts|trousers|pants|jeans|leggings|skirts?|dress(?:es)?|tank[ -]tops?|tops?|blouses?|sweaters?|hoodies?|jackets?|coats?|"
          r"(?<!paper )towels?|(?:table)?cloths?|clothes|clothing|garments?|laundry|pillow ?cases?|blankets?|bed ?sheets?|napkins?|handkerchiefs?|scar(?:f|ves)|socks?|underwear|bras?|fabric)")
_TASK = re.compile(rf"\b(?!tops?\b){_NAMES}\b(?!\s+bag)|\b(?:un)?fold(?:s|ed|ing)?\b(?!.*\b(?:box|boxes|carton|cardboard|paper|glasses)\b)|\bhangers?\b|\bclothes ?line\b", re.I)
_CLOTH = re.compile(rf"\b{_NAMES}\b", re.I)
_SEVERAL = re.compile(r"\b(?:stack|all|both|each|every|several|pairs|clothes|laundry|garments|(?:t-?\s?|under|sweat)?shirts|tees|polos|skirts|dresses|tops|blouses|sweaters|hoodies|jackets|coats|towels|cloths|"
                      r"socks|bras|napkins|scarves|blankets|sheets)\b", re.I)


def task(instruction: str | None) -> bool:
    """Is this instruction about cloth?"""
    return bool(_TASK.search(instruction or ""))


def one(instruction: str) -> bool:
    """Is it about one piece of cloth, so that what is done stays done?"""
    return not _SEVERAL.search(instruction)


RULE = ("This is a cloth task. Every task step has two more fields, right after its \"id\" and before you write anything else of it. \"cloth_state\" is the state of the cloth being worked "
        "on as that step's picture shows it, one of: " + "; ".join(f"\"{k}\" ({v})" for k, v in STATES.items()) + ". \"goal_visible\" is true only if that picture already shows the goal of "
        "the plan step that the robot is working on reached, else false. Judge both from the picture, not from the instruction, the plan or the time that has passed: these tasks are slow, "
        "and the same state often lasts for many steps. Then write the step so that it agrees with them. A plan step gets true in \"done\" only when \"goal_visible\" is true and the state fits it: "
        "\"folded_done\" for a fold, \"on_hanger\" for cloth put on a hanger, \"on_line\" for a hanger hung up. Until then keep that plan step false and keep working on it: the robot is still "
        "straightening, folding or working the cloth onto the hanger. If the last picture does not show the goal reached, keep the last plan step false there too and set \"task_done_at_end\" to "
        "false. Tell apart which gripper holds the hanger and which one holds the cloth. Never write the names of these two fields or of the states in a text.")


def schema(step: dict) -> dict:
    """The schema of a task step with the two fields after its id."""
    p = step["properties"]
    return dict(step, properties={"id": p["id"], "cloth_state": {"type": "string", "enum": list(STATES)}, "goal_visible": {"type": "boolean"}, **p},
                required=["id", *FIELDS, *(x for x in step["required"] if x != "id")])


_HUNG = {"on_hanger", "on_line"}
_LATER = {"flat": {"flat", "folding", "folded_once", "folded_done", "mounting_hanger", *_HUNG}, "folded once": {"folded_once", "folded_done"}, "folded": {"folded_done"},
          "on the hanger": _HUNG, "on the line": {"on_line"}, "off the hanger": set(STATES) - _HUNG - {"mounting_hanger"}}
_AFTER = {"folded once": {"folded_once", "folding", "folded_done", "mounting_hanger", *_HUNG}, "folded": {"folded_done", "mounting_hanger", *_HUNG}, "on the hanger": _HUNG, "on the line": {"on_line"}}
_PART = re.compile(r"\b(?:sleeves?|collar|edges?|corners?|hem|legs?|sides?|shoulders?|waist\w*|straps?|flaps?|end|ends)\b", re.I)
_LINE = r"(?:the\s+|a\s+)?(?:clothes ?line|line|rod|rail|rack|clothes rack|clothing rack)"


def goal(step: str, hangs: bool = False) -> str | None:
    """The state (a key of _LATER) that a plan step ends in, None where the fields' states say nothing about it. hangs: an earlier step puts cloth on a
    hanger, so a hanger that goes to the line carries it."""
    x, cloth = step.strip().lower(), bool(_CLOTH.search(step))
    if re.match(r"(?:grasp|grab|reach|hold|pick|take hold|align|adjust|regrasp|release|let go|open|move|rotate|turn)\b", x) or _PART.search(x):
        return None
    if re.match(r"(?:take|remove|pull|unhook|unclip|slide|get)\b.*\b(?:from|off|out of)\b", x):
        return "off the hanger" if cloth and re.search(r"\bhanger", x) else None
    if re.search(rf"\b(?:on|onto|to|at|over)\s+{_LINE}\b", x):
        return "on the line" if hangs or cloth else None
    if cloth and (re.search(r"\b(?:on|onto|over|to)\s+(?:(?:the|a|an|its)\s+)?(?:\w+\s+)?hangers?\b", x) or re.search(r"\bhangers?\s+(?:into|inside|in|through)\b", x) or re.match(r"hang\b", x)):
        return "on the hanger"
    if re.search(r"\bfold\b", x):
        return "folded once" if re.search(r"\bin half\b|\bonce\b|\bfirst\b|\bat the cent", x) and not re.search(r"\b(?:again|twice|second)\b", x) else "folded"
    return "flat" if cloth and re.match(r"(?:flatten|spread|smooth|straighten|lay\b.*\bflat|unfold)", x) else None


_FOLDED = re.compile(r"\b(?:fully|neatly|completely|compactly) folded\b|(?<!for )(?<!to )\bfold(?:ing)? (?:is|looks) (?:now )?(?:complete|done|finished)\b", re.I)
_PLACED = re.compile(r"\bplacement (?:is |looks )?(?:now )?(?:complete|done|finished)\b|\b(?:fully|completely|securely) on (?:the |its )?hanger\b", re.I)
_BLATANT = {"crumpled": (_FOLDED, _PLACED), "straightening": (_FOLDED, _PLACED), "mounting_hanger": (_PLACED,)}          # trousers may well hang folded
_UNDERWAY = re.compile(r"\b(?:not|never|yet|until|before|once|when|if|will|to|must|should|being|nearly|almost|still|partly|half|try\w*|tries|pull\w*|work\w*|mov\w*|slid\w*|keep\w*|continu\w*|start\w*|begin\w*|"
                       r"stack|pile|other|another|next)\b|n't", re.I)
_OWN_WORDS = re.compile(r"\b(?:cloth[_ ](?:state|fields?)|goal[_ ]visible|mounting_hanger|folded_(?:once|done)|on_(?:hanger|line))\b", re.I)


def _overlap(a: str, b: str) -> int:
    import reason_format as rf
    return len(rf.content_words(a) & rf.content_words(b))


def errors(reply: dict, expect: dict) -> list[str]:
    """What is wrong with the two fields, and where the plan is ahead of them: a step turns true only where goal_visible is true and the state fits it, at
    this keyframe or the one before (two are 1.6 s apart); of one piece of cloth it also stays so; and no subtask goes on to a later goal before
    that. Then the _BLATANT texts."""
    if not expect.get("cloth"):
        return []
    err, goals, plan, single = [], [], [str(x) for x in reply.get("plan") or []], expect["cloth"].get("one")
    for step in plan:
        goals.append(goal(step, "on the hanger" in goals))
    was, state0, seen0 = [False] * len(plan), None, None
    for s in reply.get("task_steps") or []:
        i, state, seen, mem = s.get("id"), s.get("cloth_state"), s.get("goal_visible"), s.get("memory") or {}
        if state not in STATES or not isinstance(seen, bool):
            err.append(f"{i}: {MARK} are missing or wrong: cloth_state is one of {', '.join(STATES)}, goal_visible is true or false")
            continue
        done = [d is True for d in mem.get("done") or []][:len(plan)]
        done += [False] * (len(plan) - len(done))
        for k, (step, g) in enumerate(zip(plan, goals)):
            why = None
            if done[k] and not was[k]:
                if not (seen or seen0):
                    why = "goal_visible is false"
                elif g and not {state, state0} & _LATER[g]:
                    why = f"cloth_state is {state!r}"
            if not why and done[k] and single and g in _AFTER and state not in _AFTER[g] and not any(x == "off the hanger" for x in goals[k + 1:]):
                why = f"cloth_state is {state!r}"
            if why:
                err.append(f"{i} memory done: the plan step {step!r} is true, but by {MARK} {why}. Look at this picture again. If the goal is not reached there, keep that plan step false and "
                           "go on with it, also at the last task step (then task_done_at_end is false)")
        at = next((k for k, g in enumerate(goals) if not done[k] and g in ("folded once", "folded", "on the hanger", "on the line")), None)
        sub = str(s.get("subtask") or "")
        if at is not None and not expect.get("notes"):              # the annotated steps say themselves when the next one begins (note_errors)
            here, ahead = (max((_overlap(sub, x) for x in xs), default=0) for xs in (plan[:at + 1], plan[at + 1:]))
            if ahead > here:
                err.append(f"{i} subtask: {sub!r} belongs to a later plan step, but by {MARK} the plan step {plan[at]!r} is not reached yet: go on with that one")
        for col, text in (("think", s.get("think")), ("subtask", sub), ("memory event", mem.get("event"))):
            text = re.sub(r"[{}]", "", text) if isinstance(text, str) else ""
            if _OWN_WORDS.search(text):
                err.append(f"{i} {col}: {MARK} and their states are not to be named in a text; say in plain words what the cloth looks like")
            if col == "memory event":
                continue
            for x in re.split(r"(?<=[.;!?])\s+|,\s+", text):
                if any(p.search(x) for p in _BLATANT.get(state, ())) and not _UNDERWAY.search(x):
                    err.append(f"{i} {col}: {x[:100]!r}, but by {MARK} cloth_state is {state!r}: say what the robot is still doing")
                    break
        was, state0, seen0 = [a or b for a, b in zip(was, done)], state, seen
    return err


def only(errs: list[str]) -> bool:
    """Do all of a reply's errors come from here?"""
    return bool(errs) and all(MARK in e for e in errs)
