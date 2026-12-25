"""No reasoning text says that the task is over before it is.

In a test on 25 December the model wrote "Task complete" too early in 92 of 96 episodes, and the arm stopped. The labels taught it:
once the object is in place they say "done" on every keyframe while the arm moves away. Here only the last task step
of a successful episode may say so. On every other step (`clean_ends`, which both loaders call on every label file):

- the episode's last plan step stays open ([ ]) in the memory (Bridge's chains of several episodes: the episode's own step),
  and in the memory the next step reads;
- the subtask is that plan step instead of "done";
- a sentence, or part of one, that says the task, the plan or every step is done is taken out of "think" and of the memory's event,
  and so is any other "done" from the step on that first called the task done; a text with nothing left names the open step;
- "stop" becomes "hold still": the arm may rest for a moment, and nothing says that it is over.

The label files stay as they are. `claims` finds what is left; after clean_ends it finds nothing.
"""
from __future__ import annotations

import collections
import re

DONE = "done"
_D = (r"(?:done|completed?|completes|completing|completion|finish(?:ed|es|ing)?|finali[sz]ed|concluded?|concludes|fulfill?ed|fulfills|accomplished|"
      r"achieved|executed|satisfied|ended|ends|successful|success)")
_N = (r"(?:(?<!first )(?<!second )(?<!third )(?<!previous )(?<!fourth )(?<!earlier )(?<!next )(?:task|job)|instructions?|objective|episode|sequence|demonstration|"
      r"everything|(?:whole |full |entire )?plan(?! step)|(?:every|each|all|both|last|final)(?: of)?(?: the)?(?: \w+)?(?: plan)? (?:steps?|tasks?|actions?|goals?|parts?)|"
      r"overall goal|the goal|work)")
# said of the task as a whole: never before the last step
_TASK = re.compile(rf"\b{_N}\b(?:[\s,:]+[\w'-]+){{0,4}}?[\s,:-]+{_D}\b|\b{_D}\b(?:\s+[\w'-]+){{0,2}}?\s+{_N}\b|\b(?:post|end)[- ](?:of[- ])?task\b|"
                   rf"\b(?:{_N}|goal|step)(?:\s+(?:goal|is|was|now|has|been|fully)){{0,3}}\s+(?:reached|met)\b|"
                   r"\bno\s+(?:further|more|pending|remaining|additional)\s+(?:\w+\s+)?(?:actions?|steps?|tasks?|motions?|movements?|work|moves?|manipulation)\b|"
                   r"\bnothing\s+(?:else|more|left|further|remains)\b|\bno\s+(?:steps?|tasks?|actions?)\s+(?:remain\w*|left|needed|required)\b|"
                   r"\b(?:task|episode|job)\s+(?:is\s+)?(?:now\s+)?over\b|^\W*over\W*$|\btask\s+of\s+[^.;]*?\bis\s+(?:now\s+)?(?:done|complete|completed|finished)\b|^\W*(?:all\s+)?(?:done|complete|completed|finished)\W*$|\bis\s+all\s+done\b|\btask\s+state\b", re.I)
# "the task is not done yet", "to finish the task": no claim
_OPEN = re.compile(r"\b(?:not|never|isn't|hasn't|cannot|incomplete|unfinished|yet|until|unless|almost|nearly|before|will|once|when|if|to\s+(?:\w+\s+)?(?:complete|finish|"
                   r"accomplish|achieve|fulfill?|conclude|be\s+\w+)|needs?|remains?\s+to|must|continue|continuing|still\s+(?:open|to|in\s+progress|ongoing|needs?))\b", re.I)
# from the step on that first called the task done, any of these is the same claim
_LATE = re.compile(rf"\b{_D}\b|\b(?:final|end)\s+(?:state|frame|configuration|positions?|scene|pose|result|outcome)\b|"
                   r"\bno\s+(?:new|actions?|activity|motions?|movements?|tasks?|changes?|updates?|further|more|remaining)\b|\bnothing\b|\bconcluded?\b", re.I)
_REST = re.compile(r"\b(?:idle|end|ends|finish\w*|done|complet\w*|stop\w*|no\s+\w+|none|wait\w*|nothing|task|rest)\b", re.I)
_STOPS = re.compile(r"\b(?:stop|stops|stopping)\b", re.I)
_ANY = re.compile(rf"\b(?:{_D}|reached|met|post|end|no|nothing|final|over)\b", re.I)       # every claim has one of these
_WELL = re.compile(r"\s*,?\s*\b(?:successfully)\b", re.I)
_BOX = re.compile(r"^\[([x ])\] (.*)$", re.M)


def claims(text: str | None, late: bool = False) -> bool:
    """Does a text say that the task is over? late: on a step after the task was first called done, any "done" counts."""
    return bool(text) and _ANY.search(text) is not None and any((_TASK.search(p) or late and _LATE.search(p)) and not _OPEN.search(p) for _, p in _parts(text or ""))


def _parts(text: str) -> list[tuple[str, str]]:
    """[(what joins it to the part before, a part of a sentence)]."""
    got, join = [], ""
    for x in re.split(r"((?<=[.!?])\s+|\s*;\s*|,?\s+(?:so|and|as|with|which means|meaning)\s+(?=(?:the\s+|this\s+|that\s+|now\s+)?(?:whole\s+|entire\s+)?"
                      r"(?:task|job|plan|instruction|goal|every|all|everything|no|nothing|final|it\s+is|is|episode|sequence)\b)|,\s+|:\s+|\s+(?=after\b|following\b))", text):
        if x is None:
            continue
        if re.fullmatch(r"\s*|\s*;\s*|,?\s+(?:so|and|as|with|which means|meaning)\s+|,\s+|:\s+", x):
            join = x
        else:
            got.append((join, x))
            join = ""
    return got


def cut(text: str, late: bool) -> str:
    """The text without the parts that say the task is over; "" when nothing of use is left."""
    out = ""
    text = _WELL.sub("", text).strip()
    for join, p in _parts(text):
        if (_TASK.search(p) or late and _LATE.search(p)) and not _OPEN.search(p):
            if out and p.rstrip()[-1:] in ".!?" and out.rstrip()[-1:] not in ".!?":
                out = out.rstrip(" ,;:") + "."
            continue
        if out and out.rstrip()[-1:] in ".!?":
            out = out.rstrip() + " " + p[:1].upper() + p[1:]
        else:
            out += (join if out else "") + p
    out = re.sub(r"\s+", " ", out).strip(" ,;:")
    if len(re.findall(r"[A-Za-z]+", out)) < 3:
        return ""
    return out[0].upper() + out[1:] + ("" if out[-1] in ".!?" else ".")


def still(text: str) -> str:
    """"stop" (the arm rests now) as "hold still"."""
    def one(m):
        w = {"stop": "hold still", "stops": "holds still", "stopping": "holding still"}[m[0].lower()]
        return w[0].upper() + w[1:] if m[0][0].isupper() else w
    text = re.sub(r"\b(to|at)\s+a\s+(?:full\s+|complete\s+)?stop\b", r"\1 rest", text)
    text = re.sub(r"\b(stops?|stopping)\s+(?:moving|motion|all motion|movement|still|there|briefly|here)\b", r"\1", text, flags=re.I)
    text = _STOPS.sub(one, text)
    return re.sub(r"\b(holds? still)(?:(?:,? then|,? and|,)\s+holds? still)+\b", r"\1", text, flags=re.I)


def _event(memory: str) -> tuple[str, str, str]:
    """A rendered memory (reason_format.render_memory) as (its start, the event line, the rest)."""
    head, rest = "<memory>\n", memory.removeprefix("<memory>\n")
    k = rest.find("<plan>")
    return (head, rest[:k].strip("\n"), rest[k:]) if memory.startswith(head) and k >= 0 else (memory, "", "")


def clean_memory(memory: str | None, own: int, late: bool) -> str | None:
    if not memory:
        return memory
    head, event, rest = _event(memory)
    if not rest:
        return memory
    steps, k = [x[1] for x in _BOX.findall(rest)], iter(range(10_000))
    rest = _BOX.sub(lambda m: f"[ ] {m[2]}" if next(k) >= own else m[0], rest)
    plan, end, objects = rest.partition("</plan>")
    lines = []
    for line in objects.split("\n"):                        # "cup: task complete"
        name, colon, state = line.partition(": ")
        if colon and claims(state, False):
            state = cut(state, False).rstrip(".").lower()
            if not state:
                continue
        lines.append(name + colon + (still(state) if colon else ""))
    if claims(event, late):
        event = cut(event, late)
        if not event or claims(event, late):
            event = f"Still working on this step: {steps[own]}." if own < len(steps) else ""
    return head + (still(event) + "\n" if event else "") + plan + end + "\n".join(lines)


def clean_think(text: str | None, step: str, late: bool) -> str | None:
    if not text:
        return text
    if claims(text, late):
        text = cut(text, late)
        if claims(text, late):
            text = ""
        text = (text + " " if text else "") + f"Keep going: {step}."
    return still(text)


def clean_motion(text: str | None, late: bool) -> str | None:
    if not text:
        return text
    state, goal, move = re.fullmatch(r"(.*?)(?:\bGoal:\s*(.*?[.;]|.*$)(.*))?", text, re.S).groups()
    if goal is not None:
        if claims(goal, late) or (late and _REST.search(goal)) or re.fullmatch(r"(?:remain\s+|stay\s+|be\s+|to\s+)*(?:(?:prepare\s+to\s+)?(?:stop|end|terminate)|idle|done|finish|none|nothing|no\s+(?:further\s+)?(?:action|motion|movement)(?:\s+needed)?)\W*", goal.strip(), re.I):
            goal = "hold position."
        goal = f"Goal: {goal}"
    if claims(state, late):
        state = cut(state, late)
        state = "" if claims(state, late) else state + " "
    move = move or ""
    if claims(move, late):
        move = " " + cut(move, late)
    move = re.sub(r"(^\s*|[.;,]\s*(?:then\s+)?|\bthen\s+)(end)(?:\s+(?:motion|episode|task|of\s+\w+))?(?=\s*[.;,]|\s*$)",
                  lambda m: m[1] + ("Hold still" if m[2] == "End" else "hold still"), move, flags=re.I)
    return still(re.sub(r"\s+", " ", state + (goal or "") + move).strip())


def _overlap(a: str, b: str) -> bool:
    words = lambda t: {w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2 and w not in ("the", "and", "into", "onto", "from", "with")}
    return bool(words(a) & words(b))


def clean_ends(rows: list[dict], count: collections.Counter | None = None) -> list[dict]:
    """The rows of a reasoning.parquet (dicts; any order, kept) with no claim that the task is over except on the last task
    step of an episode that ends with its task done (`task_done_at_end`; without that column every episode counts as one).
    The rows given are not changed. count: gets the numbers of rows and episodes changed, by field."""
    out, by = list(rows), collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[int(r["episode_index"])].append(i)
    after = {}                              # a chain's episodes in order: the memory of the last one, as it was -> as it is now
    count = collections.Counter() if count is None else count
    for r in rows[:1]:
        assert "task_done_at_end" in r or "chain_id" not in r, "read task_done_at_end too"
    for e, idx in sorted(by.items(), key=lambda x: (str(rows[x[1][0]].get("chain_id")), rows[x[1][0]].get("position") or 0, x[0])):
        idx.sort(key=lambda i: int(rows[i]["frame"]))
        tasks = [i for i in idx if rows[i]["is_task"]]
        if not tasks:
            continue
        ok = rows[tasks[-1]].get("task_done_at_end")
        last = int(rows[tasks[-1]]["frame"]) if ok is None or ok else 1 << 60
        steps = [x[1].strip() for x in _BOX.findall(rows[tasks[0]].get("memory_out") or "")]
        many = (rows[tasks[0]].get("chain_len") or 1) > 1
        own = min(int(rows[tasks[0]].get("position") or 0), len(steps) - 1) if many else len(steps) - 1
        step = steps[own].lower().rstrip(".") if steps else (rows[tasks[0]].get("instruction") or "the task").lower().rstrip(".")
        chain, late, changed = rows[idx[0]].get("chain_id"), False, False
        prev = after.get(chain)             # (the memory the episode before ended with, the same after cleaning)
        for i in idx:
            r = rows[i]
            new = dict(r)
            if r["is_task"] and prev and r.get("memory_in") == prev[0]:
                new["memory_in"] = prev[1]
            if int(r["frame"]) < last:
                if r["is_task"]:
                    ticks = _BOX.findall(r.get("memory_out") or "")
                    late = late or (r.get("subtask") or "").strip().lower() == DONE or (0 <= own < len(ticks) and ticks[own][0] == "x")
                    new["memory_out"] = clean_memory(r.get("memory_out"), max(own, 0), late)
                    new["think"] = clean_think(r.get("think"), step, late)
                    sub = (r.get("subtask") or "").strip().lower()
                    if sub == DONE or claims(sub, False) or (late and many and not _overlap(sub, step)):
                        sub = step
                    new["subtask"] = still(sub) if sub != step else sub
                    latest = new["subtask"]
                elif r.get("latest_subtask"):
                    latest = latest if any(int(rows[t]["frame"]) < int(r["frame"]) for t in tasks) else r["latest_subtask"]
                if r.get("latest_subtask"):
                    new["latest_subtask"] = latest
                new["motion"] = clean_motion(r.get("motion"), late)
            if r["is_task"]:
                prev = (r.get("memory_out"), new.get("memory_out"))
            diff = [k for k in ("memory_in", "think", "subtask", "memory_out", "motion", "latest_subtask") if new.get(k) != r.get(k)]
            if diff:
                out[i], changed = new, True
                count["rows changed"] += 1
                count.update(f"{k} changed" for k in diff)
            count["rows with an early end"] += int(r["frame"]) < last and bool(
                late or claims(r.get("think")) or claims(r.get("motion")) or claims(_event(r.get("memory_out") or "")[1]))
            count["rows"] += 1
        after[chain] = prev if chain is not None else None
        count["episodes"] += 1
        count["episodes changed"] += changed
        count["episodes with an early end"] += late
    return out


NEEDS = ("chain_id", "chain_len", "position", "task_done_at_end")       # what clean_ends reads beside the texts


def load_clean(path, columns, optional=(), count: collections.Counter | None = None) -> list[dict]:
    """The columns of a reasoning.parquet (the optional ones if it has them) after clean_ends."""
    import pyarrow.parquet as pq
    have, count = pq.read_schema(path).names, collections.Counter() if count is None else count
    keep = [*columns, *(c for c in optional if c in have)]
    rows = clean_ends(pq.read_table(path, columns=[*keep, *(c for c in NEEDS if c in have and c not in keep)]).to_pylist(), count)
    if count["rows with an early end"]:
        print(f"reasoning labels: {path}: the task was called over too early in {count['episodes with an early end']:,} of {count['episodes']:,} "
              f"episodes ({count['rows with an early end']:,} of {count['rows']:,} rows): rewritten", flush=True)
    return [{k: r[k] for k in keep} for r in rows]


def main():
    """python reason_ends.py <reasoning.parquet> ...: what clean_ends changes in each file (nothing is written)."""
    import json
    import sys
    total = collections.Counter()
    for p in sys.argv[1:]:
        c = collections.Counter()
        load_clean(p, ["episode_index", "frame", "is_task", "think", "subtask", "memory_in", "memory_out", "motion", "latest_subtask"], count=c)
        print(json.dumps({"file": p, **c}))
        total += c
    print(json.dumps({"file": "all", **total}))


if __name__ == "__main__":
    main()
