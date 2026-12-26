# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pyarrow==26.0.1"]
# ///
"""Instructions of Bridge and DROID that are not a task: the annotator's page showed no video ("none of the images loaded in this task"),
nothing happens in it ("no action"), or the text is a keyboard mash, a link or a piece of a sentence. (The community sets have their own
rules: sources.label_problem.)

  junk(text) -> "no pictures" | "nothing happens" | "mash" | "not a task" | None

junk_text.csv lists every such text of the two sets: on 26 December 2026 word lists went over all their 138,893 different instructions, and
we read what stood out; six more are from Bridge's held-out kitchens (split test_env, which no run trains on). A text is junk if it is on the list, or if the whole of it is one of a few plain forms of the same two complaints (_FORMS), so
that a later packing with a new variant is covered. Hard cases stay: misspelt tasks ("ut the blue figure ..."),
other languages, goal states ("lever vertical to front") and vague tasks ("move something") are tasks.

RoboArena's "do not move" is a real test there, so nothing outside SOURCES is touched.

  python junk_text.py <episodes.parquet or episode_table.parquet> ...     what would leave
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

FILE = Path(__file__).with_name("junk_text.csv")
SOURCES = ("bridge", "droid", "droid_fail")

_SHOWN = r"(?:images?|pictures?|photos?|videos?|(?:video )?frames?|video format)"
_WHO = r"(?:(?:the |this )?(?:robot(?:ic)?(?: arm)?|arm|gripper) |it |you )"
_FORMS = [(re.compile(p), why) for p, why in (
    (rf"(?:n/?a\W+)?(?:the |these |this )?{_SHOWN} (?:(?:is|are|was|were|did|does|do) ?)?(?:not|n't) (?:load(?:ed|ing)?|show(?:n|ing|ed)?|appear(?:ing)?|work(?:ing)?|visible|available)"
     r"(?: (?:in|on|for) (?:this|the) (?:task|hit|page))?", "no pictures"),
    (rf"(?:n/?a\W+)?(?:no|none of the) {_SHOWN}(?: (?:is|are|was|were))?(?: (?:load(?:ed)?|show(?:n|ing)?|appear|given|available|visible))?(?: here)?(?: (?:in|on|for) (?:this|the) (?:task|hit|page))?", "no pictures"),
    (r"no (?:action|motion|movement|change)s?(?: (?:is|was|at all|done|taken|made|seen|performed|happening))*(?: in the (?:image|video)s?)?", "nothing happens"),
    (rf"{_WHO}?(?:did|does|do|is|was)(?: not|n't) (?:move|do|moving|doing)(?: anything)?", "nothing happens"),
    (rf"{_WHO}?(?:did|does|do|doing|is doing|moved) nothing", "nothing happens"),
    (r"nothing(?: (?:happens|happened|moves|moved|is moving|moving|changes|changed))?|not (?:doing|moving) anything|there is no (?:action|motion|movement|change)", "nothing happens"),
    (r"n/?a|none|null|nan|unknown|unsure|unclear(?: action)?|no (?:instruction|description|task|text)", "not a task"),
    (r"https?://\S+", "not a task"),
    (r"[\W\d_]+|\w", "mash"))]


def _norm(text) -> str:
    return " ".join(str(text or "").replace("’", "'").lower().split())


@lru_cache(1)
def listed() -> dict[str, str]:
    """{text: why}, the list."""
    with open(FILE, newline="", encoding="utf-8") as f:
        return {r["text"]: r["why"] for r in csv.DictReader(f)}


def junk(text) -> str | None:
    """Why this instruction is not a task, or None. An empty text is not judged here."""
    t = _norm(text)
    if not t:
        return None
    if t in listed():
        return listed()[t]
    t = t.strip(" .!()\"")
    return listed().get(t) or next((why for p, why in _FORMS if p.fullmatch(t)), "mash" if not t else None)


def split_texts(texts) -> tuple[list, list]:
    """(the tasks, the junk) among one episode's instructions, in order."""
    good = [t for t in texts or [] if not junk(t)]
    return good, [t for t in texts or [] if junk(t)]


def bridge_junk(path, split: str) -> dict[int, str]:
    """{episode: why} of the episodes with an instruction in one split of Bridge's episode table."""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["episode_index", "src", "split", "has_instruction", "instruction"],
                      filters=[("split", "=", split), ("src", "=", "bridge_teleop"), ("has_instruction", "=", True)])
    return {e: why for e, x in zip(t["episode_index"].to_pylist(), t["instruction"].to_pylist()) if (why := junk(x))}


def main():
    import collections
    import sys
    import pyarrow.parquet as pq
    for p in sys.argv[1:]:
        t = pq.read_table(p)
        n, eps = collections.Counter(), 0
        for r in t.select([c for c in ("instruction", "instructions", "split") if c in t.column_names]).to_pylist():
            good, bad = split_texts(r["instructions"] if r.get("instructions") else [r["instruction"]])
            n.update((junk(x), x) for x in bad)
            eps += bool(bad and not good)
        print(f"{p}: {eps:,} of {len(t):,} episodes have no task left; {sum(n.values()):,} junk texts")
        for (why, x), k in n.most_common():
            print(f"  {k:5d}  {why:<16} {x}")


if __name__ == "__main__":
    main()
