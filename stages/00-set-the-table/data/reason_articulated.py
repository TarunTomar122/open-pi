"""DROID tasks that open, close, press or turn something: lids, doors, drawers, taps, buttons, switches. With OPI_V2_DROID_REASONING=pick
(reason_ends.pick_only) they give no reasoning; their actions and video stay. In the independent read of 27 December 34 of 75 steps of such chains
were wrong, and 6 of 144 of the pick-and-place ones: whether a tap runs or a lid is shut is hard to see in a few small pictures.
A word is enough, so "take the cup out of the open drawer" goes too: a pick-and-place task lost costs less than a wrong label.
"""
from __future__ import annotations

import re

_THING = (r"lids?|doors?|drawers?|cabinets?|cupboards?|fridges?|refrigerators?|freezers?|microwaves?|ovens?(?!\s+(?:mitts?|mittens?|gloves?))|dish ?washers?|"
          r"washing machines?|wardrobes?|closets?|lockers?|knobs?|dials?|levers?|latch(?:es)?|hinges?|valves?|faucets?|spigots?|taps?|tapped|tapping|buttons?|"
          r"zip(?:per)?s?|curtains?|blinds|water(?!\s*-?(?:bottles?|melons?|guns?|jugs?)\b)")
_ACT = (r"open(?:s|ed|ing)?|re-?open|clos(?:es|ed|ing)|shut(?:s|ting)?|press(?:es|ed|ing)?|toggl(?:e|es|ed|ing)|switch(?:es|ed|ing)?|(?:un)?plug(?:s|ged|ging)?|"
        r"(?:un)?lock(?:s|ed|ing)?|(?:un)?twist(?:s|ed|ing)?|(?:un)?screw(?:s|ed|ing)?|(?:un)?zip(?:s|ped|ping)?")
_WORD = re.compile(rf"\b(?:{_THING}|{_ACT}|close(?!\s+(?:to|by|together|enough)\b)|"
                   r"turn(?:s|ed|ing)?\s+(?:\w+\s+){0,6}?(?:on|off)\b(?!\s+(?:its|the|top)\b(?!\s+\w*\s*(?:light|lamp|power|switch)))|"
                   r"turn(?:s|ed|ing)?\s+(?:on|off)|(?:push|pull|turn|flip|lift|rotat)\w*\s+(?:\w+\s+){0,3}?handles?)\b", re.I)
_JAWS = re.compile(r"\b(?:open|close|shut)(?:s|ed|ing)?\s+(?:the\s+)?\{?(?:gripper|jaws|fingers)\}?|\b(?:open|closed)\s+\{?(?:gripper|jaws|fingers)\}?", re.I)


def word(text: str | None) -> str | None:
    """What makes this text one of an articulated task, or None. What the jaws do does not count."""
    m = _WORD.search(_JAWS.sub(" ", text or ""))
    return m and m[0].lower()


def task(*texts) -> bool:
    """Is one of these texts (or lists of texts: the plan, the objects) about such a task?"""
    return any(word(t) if isinstance(t, str) or t is None else task(*t) for t in texts)
