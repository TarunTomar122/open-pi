"""Cloth tasks of the two-arm robot: shirts onto hangers, shorts folded. With --no-cloth (reason_v2.py label, reason_sensors.py --drops) they give no
reasoning; their actions and video stay. Three pilots of 26 December had 27 to 50% of their steps wrong against the frames, mostly ahead of the
pictures ("placement complete" while the shirt is still being worked onto the hanger), also when each step had to name the cloth's state first.
"""
from __future__ import annotations

import re

HELD = "no_cloth.json"                # in a run's folder: its cloth tasks give no reasoning, also in later passes. Delete it to undo that

_NAMES = (r"(?:(?:t-?\s?|under|sweat)?shirts?|tees?|polos?|shorts|trousers|pants|jeans|leggings|skirts?|dress(?:es)?|tank[ -]tops?|tops?|blouses?|sweaters?|hoodies?|jackets?|coats?|"
          r"(?<!paper )towels?|(?:table)?cloths?|clothes|clothing|garments?|laundry|pillow ?cases?|blankets?|bed ?sheets?|napkins?|handkerchiefs?|scar(?:f|ves)|socks?|underwear|bras?|fabric)")
_TASK = re.compile(rf"\b(?!tops?\b){_NAMES}\b(?!\s+bag)|\b(?:un)?fold(?:s|ed|ing)?\b(?!.*\b(?:box|boxes|carton|cardboard|paper|glasses)\b)|\bhangers?\b|\bclothes ?line\b", re.I)


def task(instruction: str | None) -> bool:
    """Is this instruction about cloth?"""
    return bool(_TASK.search(instruction or ""))
