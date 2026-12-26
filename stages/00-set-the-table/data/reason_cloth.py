"""Cloth tasks of the two-arm robot (reason_v2.py label --ask sensors): shirts onto hangers, shorts folded.

The audit of 26 December found 27% of yam_abc's steps wrong, 44 of 45 of them in cloth tasks, and mostly ahead of the pictures: "placement complete"
while the shirt is still being worked onto the hanger (23915), "folded twice" while the shorts are being straightened (6474). So every task step
of such a chain first says which of SHAPES the cloth has in its picture, and errors() sends a text back that is ahead of these.
"""
from __future__ import annotations

import re

SHAPES = ("crumpled", "held up", "flat", "half folded", "folded once", "folded twice", "partly on the hanger", "on the hanger", "on the line", "not visible")
_NAMES = (r"(?:(?:t-?\s?|under|sweat)?shirts?|tees?|shorts|trousers|pants|jeans|leggings|skirts?|dress(?:es)?|tank[ -]tops?|tops?|blouses?|sweaters?|hoodies?|jackets?|coats?|"
          r"(?<!paper )towels?|cloths?|clothes|clothing|garments?|laundry|pillow ?cases?|blankets?|napkins?|handkerchiefs?|scar(?:f|ves)|socks?|underwear|bras?|fabric)")
_TASK = re.compile(rf"\b(?!tops?\b){_NAMES}\b(?!\s+bag)|\b(?:un)?fold(?:s|ed|ing)?\b(?!.*\b(?:box|boxes|carton|cardboard|paper)\b)|\bhang(?:s|er|ers|ing)?\b|\bclothes ?line\b", re.I)
_CLOTH = re.compile(rf"\b{_NAMES}\b", re.I)


def task(instruction: str | None) -> bool:
    """Is this instruction about cloth?"""
    return bool(_TASK.search(instruction or ""))


RULE = ("This is a cloth task. Every task step has one more field, \"cloth\", right after its \"id\": the shape of the cloth being worked on as that step's picture shows it, "
        "one of " + ", ".join(f"\"{x}\"" for x in SHAPES) + ". Write what is visible, not what the instruction or the plan leads you to expect: cloth that the arms "
        "spread or pull at is \"crumpled\" or \"flat\", not folded; one fold laid down is \"folded once\"; a shirt with one shoulder off the hanger is \"partly on the hanger\"; \"on the "
        "line\" is on a hanger that hangs on the clothesline by itself. Then write the step so that it agrees with this field. \"Think\", the memory and its done plan steps never say "
        "that the cloth is folded, on the hanger or on the line before this field says so: until then the robot is still straightening it, still folding it, or still working it onto the "
        "hanger. These tasks are slow: the same shape can last for many steps, and it is right to say so. Tell apart which gripper holds the hanger and which one holds the cloth.")

SHOWS = {"folded twice": ("folded twice",), "folded": ("folded once", "folded twice"), "on the hanger": ("on the hanger", "on the line"), "on the line": ("on the line",)}
STILL = {"folded twice": "still folding it", "folded": "still straightening it, or still folding it", "on the hanger": "still working it onto the hanger", "on the line": "still bringing it to the line"}

_PARTS = re.compile(r"(?<=[.;!?])\s+|;\s*|,\s+(?:and|but|so|while|as)\s+|\s+(?:while|so that|but)\s+|\n")
_NOT_YET = re.compile(r"\b(?:not|never|no longer|yet|still|partly|partially|half|halfway|almost|nearly|mostly|being|be|toward|towards|near|until|before|(?<!folded )once|when|if|to|will|must|should|need\w*|ready|"
                      r"next|keep|continue|continu\w+|start\w*|begin\w*|began|underway|progress|try\w*|prepar\w+|removed?|removing|off|from)\b|n't", re.I)
_ORDER = re.compile(r"^\W*(?:now\s+|then\s+)?(?:place|put|hang|slide|thread|work|move|bring|carry|lift|lower|pull|fold|lay|set|hook|adjust|position|secure|insert|fit|finish|complete|let|release|grasp|reach|smooth|"
                    r"straighten|flatten|press|align|hold|open|close|regrasp|check|ensure|make)\b", re.I)
_HANGER = r"(?:the|its|a|their)\s+(?:[\w-]+\s+){0,2}?hangers?"
_LINE = r"(?:the|a)\s+(?:clothes ?line|line|rod|rail|clothes rack)"
_ON_HANGER = re.compile(rf"\bon(?:to)?\s+{_HANGER}\b|\bhangers?\s+(?:now\s+)?(?:holds?|carries)\b|\bhangers?\s+with\b", re.I)
_ON_LINE = re.compile(rf"\bon(?:to)?\s+{_LINE}\b", re.I)
_ITS_HANGER = re.compile(rf"(?<!\bon\s)(?<!\bonto\s)\b{_HANGER}\s+(?:(?:is|hangs|hanging|hung|now)\s+)*on\s+{_LINE}\b", re.I)          # an empty hanger may hang there
_FOLDED = re.compile(r"\bfolded\b|\bfold(?:ing)?\s+(?:is\s+)?(?:now\s+)?(?:done|complete|completed|finished)\b", re.I)
_TWICE = re.compile(r"\bfolded\s+(?:[\w-]+\s+){0,3}?(?:twice|again|further|more)\b|\btwice[- ]folded\b|\bsecond\s+fold\s+(?:is\s+)?(?:now\s+)?(?:done|made|complete|finished|laid)\b", re.I)
_PLACED = re.compile(r"\bplacement\s+(?:is\s+)?(?:now\s+)?(?:done|complete|completed|finished)\b", re.I)


def said(text: str | None, about: str = "", hanging: bool = False) -> list[tuple[str, str]]:
    """[(a key of SHOWS, the words)]: what a text says the cloth has reached already. about: the object whose state this is. hanging: the plan puts
    cloth on a hanger, so "placement is complete" speaks of that."""
    out = []
    for x in _PARTS.split(text or ""):
        if not x or _NOT_YET.search(x) or _ORDER.match(x):
            continue
        full = f"{about} {x}" if about else x
        if hanging and _PLACED.search(x):
            out.append(("on the hanger", x))
        if _TWICE.search(x):
            out.append(("folded twice", x))
        elif _FOLDED.search(x):
            out.append(("folded", x))
        if not _CLOTH.search(full):
            continue
        rest = _ITS_HANGER.sub(" ", x)
        if _ON_LINE.search(rest):
            out.append(("on the line", x))
        elif _ON_HANGER.search(rest):
            out.append(("on the hanger", x))
    return out


def _goal(step: str, hangs: bool) -> str | None:
    """What a done plan step says the cloth has reached. hangs: an earlier step puts cloth on a hanger, so a hanger that goes to the line carries it."""
    if re.match(r"\W*(?:take|remove|pull|unhook|unfold|return)\b", step, re.I):
        return None
    if re.search(rf"\b(?:on|onto|to|at|over)\s+{_LINE}\b", step, re.I) and (hangs or _CLOTH.search(step)):
        return "on the line"
    if _CLOTH.search(step) and re.search(rf"\b(?:on|onto|over)\s+{_HANGER}\b", step, re.I):
        return "on the hanger"
    return "folded" if re.match(r"\W*fold\b", step, re.I) else None


def errors(reply: dict, expect: dict) -> list[str]:
    """What is wrong with the "cloth" fields, and the texts that say the cloth is folded, on the hanger or on the line before a field says so. An earlier
    step may have shown it: of several skirts the first is folded while the next one lies there."""
    if not expect.get("cloth"):
        return []
    err, seen, goals = [], set(), []
    for step in reply.get("plan") or []:
        goals.append(_goal(str(step), "on the hanger" in goals))
    for s in reply.get("task_steps") or []:
        i, shape, mem = s.get("id"), s.get("cloth"), s.get("memory") or {}
        if shape not in SHAPES:
            err.append(f"{i} cloth: need the visible shape of the cloth, one of {', '.join(SHAPES)}")
            continue
        seen.add(shape)
        texts = [("think", s.get("think"), ""), ("subtask", s.get("subtask"), ""), ("memory event", mem.get("event"), "")]
        texts += [("memory objects", o.get("state"), str(o.get("name"))) for o in mem.get("objects") or [] if isinstance(o, dict)]
        got = [(col, *x) for col, text, about in texts if isinstance(text, str) for x in said(re.sub(r"[{}]", "", text), about, "on the hanger" in goals)]
        got += [("memory done", g, str(step)) for step, g, d in zip(reply.get("plan") or [], goals, mem.get("done") or []) if g and d is True]
        told = set()
        for col, what, x in got:
            if (col, what) not in told and not seen & set(SHOWS[what]):
                told.add((col, what))
                err.append(f"{i} {col}: {x[:100]!r} says the cloth is {what}, but the cloth field is {shape!r} here and no field before it shows that. Look at this picture again: "
                           f"if the field is right, say that the robot is {STILL[what]}")
    return err
