"""No reasoning text says that the task is over before it is.

In a test on 25 December the model wrote "Task complete" too early in 92 of 96 episodes, and the arm stopped. The labels taught it:
once the object is in place they say "done" on every keyframe while the arm moves away. Here only the last task step
of a successful episode may say so. On every other step (`clean_ends`, which both loaders call on every label file):

- the episode's last plan step stays open ([ ]) in the memory (Bridge's chains of several episodes: the episode's own step),
  and in the memory the next step reads;
- the subtask is that plan step instead of "done";
- once the task was first called done, "think", the memory's event and the motion's goal say what the arm still does: "let go and move
  clear of the <object>" when the row's motion moves it ("keep hold of the <object>" where the step is only to pick it up; where
  the gripper is shut and stays shut, "keep hold of the <object>" if it still holds it, else "move clear of the <object>", as also where the jaws
  are open in the frame: they have let go), "hold position" only when it is still;
- a sentence, or part of one, that says the task, the plan or every step is done is taken out of "think" and of the memory's event,
  and so is any other "done" from the step on that first called the task done; a text with nothing left names the open step;
- "stop" becomes "hold still": the arm may rest for a moment, and nothing says that it is over.

Before that, load_clean leaves out the episodes whose instruction the labeller did not see in the video (`matching`), and makes each
episode of a Bridge chain an episode of its own (`own_episodes`): the plan is its own step only, its first memory is empty, and nothing
speaks of other episodes ("A new episode starts", "Next: ...").

After it, `clear_points` takes out the (x, y) points that the text itself contradicts (an object "held in the gripper" far from the
gripper): the name stays, the number goes.

The label files stay as they are. `claims` finds what is left; after clean_ends it finds nothing.
"""
from __future__ import annotations

import collections
import json
import os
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
                      r"(?:task|job|plan|instruction|goal|every|all|everything|no|nothing|final|it\s+is|is|episode|sequence)\b)|,\s+(?!\d+\))|:\s+|\s+(?=after\b|following\b))", text):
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


_GOAL = re.compile(r"(.*?)(?:\bGoal:\s*(.*?[.;]|.*$)(.*))?", re.S)
_ARMS = re.compile(r"\b(?:left|right)\s+(?:arm|gripper|hand|wrist)s?\b|\b(?:no|without|not|stops?|stopped)\s+(?:\w+\s+)?(?:motion|movement|moving)\b", re.I)
_MOVE = re.compile(r"\b(?:mov(?:e|es|ing)|lift(?:s|ing)?|rais(?:e|es|ing)|lower(?:s|ing)?|ris(?:e|es|ing)|retract\w*|retreat\w*|withdraw\w*|return(?:s|ing)?|rotat(?:e|es|ing)|"
                   r"tilt(?:s|ing)?|turn(?:s|ing)?|twist\w*|swing\w*|slid(?:e|es|ing)|push\w*|pull\w*|flex|roll|pan|elbow|shoulder|descend\w*|ascend\w*|back|backwards?|"
                   r"forwards?|left|right|up|upwards?|down|downwards?|away|plus|minus|clockwise|counterclockwise|release|open(?:s|ing)?\s+(?:the\s+)?(?:gripper|fingers|jaws))\b", re.I)
_MOVING = re.compile(r"\b(?:mov(?:es|ing)|lift(?:s|ing)|ris(?:es|ing)|retract(?:s|ing)|retreat(?:s|ing)|withdraw(?:s|ing)|back(?:s|ing)\s+(?:away|off|up)|clearing|tilting|rotating)\b", re.I)
_STAY = re.compile(r"(?:hold|remain|stay|maintain|keep)\s+(?:\w+\s+){0,2}(?:position|pose|still|steady|stationary|in\s+place)\W*", re.I)      # a goal that says the arm rests
_NOUN = re.compile(r"^\s*(?:then\s+)?\w+(?:\s+(?:up|down|out|over|off|on|away|back|open))?\s+(?:(?:for|to|at|with|of)\s+)?(?:(?:the|a|an|all|both|one)\s+)*(.+?)(?=\s+(?:"
                   r"in|into|inside|on|onto|to|towards?|from|under|over|at|by|near|next|behind|beside|between|above|below|across|against|around|through|out|off|with|and|then|up|"
                   r"down|away|back|forwards?|backwards?)\b|\s*[,.;]|\s*$)", re.I)
_PICK = re.compile(r"^\W*(?:pick|lift|grab|grasp|hold|raise|get)\b(?!.*\b(?:and|then|put|place|drop|set|move|insert|pour|give|release|stack|into|onto|to)\b)", re.I)


_OPENED = re.compile(r"\b(?:open(?:s|ed|ing)?|releas\w+|dropped|let(?:s|ting)?\s+go)\b", re.I)


# said of a shut gripper (its name in braces or not): it has something, or it has nothing
_IN_GRIP = re.compile(r"(?<!position )(?<!pose )(?<!state )\b(?:held|gripped|grasped|clamped|pinched)\b(?!\s+(?:still|steady|position))|\b(?:in|between|inside)\s+(?:the\s+|its\s+)?(?:(?:closed|shut|robot'?s?)\s+)*\{?(?:gripper|fingers|jaws)\b|"
                      r"\b(?:gripper|fingers|jaws|arm)\}?\s+(?:(?:is|are|now|still|firmly|securely|remains?|stays?|closed|and)\s+)*(?:hold|grip|carr|clutch|grasp|clamp)(?:s|ing|y|ies|ying|ping|ped)?\b"
                      r"(?!\s+(?:(?:its|the|this|a|steady|still)\s+)*(?:still|position|pose|steady|stationary|nothing|no|briefly|here|in\s+place)\b|\s*[.,;]|\s*$)|"
                      r"\bclosed\s+(?:around|on|over|onto)\b(?!\s+(?:air|nothing|itself))", re.I)
_NO_GRIP = re.compile(r"\b(?:empty|nothing|no\s+longer|not|never|released|releas(?:es|ing)|let\s+go|lets\s+go|dropped|clear\s+of|(?:is|stays?|remains?|now|gripper\}?)\s+clear|away\s+from|on\s+air|without|"
                      r"no\s+contact|withdr\w+|retreat\w*|retract\w*|was|after|before|until|once)\b", re.I)


_EMPTY = re.compile(r"\b(?:gripper|fingers|jaws)\b[^.;]*?\b(?:empty|nothing|no\s+longer|releas(?:ed|es|ing)|on\s+air)\b|\bno\s+(?:object|item|\w+)\s+(?:is\s+)?(?:held|in\s+the\s+(?:gripper|fingers|jaws))\b|"
                    r"\b(?:empty|released?\s+by\s+the)\s+(?:closed\s+)?(?:gripper|fingers|jaws)\b", re.I)


def shut(gripper) -> bool:
    """The gripper field of a v2 row (words; Bridge has a point there) says that the jaws, of both arms if there are two, are closed."""
    return isinstance(gripper, str) and all(g.startswith("closed") for g in re.sub(r"\b(?:left|right): ", "", gripper).split(" | "))


def in_grip(gripper: str, step: str, names, *texts) -> str | None:
    """What a shut gripper holds, or None. The row's own texts say it (one that calls the gripper empty outweighs the others), and else
    whether the jaws stopped on something. It is the object of the step, or another of `names` if the text
    says that one is held; "object" when it names neither."""
    whole = [p for t in texts for p in re.split(r"(?<=[.;!?])\s+", t or "")]
    if any(_EMPTY.search(p) for p in whole):
        return None
    own = thing(step, names)
    others = [n for n in names if n and not re.search(r"\b(?:gripper|arm)\b", n)]
    split = [(x, p) for p in whole for x in re.split(r",\s+|\s+(?:and|while|but|so)\s+", p)]
    for part, sentence in split:
        if _IN_GRIP.search(part) and not _NO_GRIP.search(part):
            for p in (part, sentence):
                if own.lower().split()[-1] in p.lower():
                    return own
                if other := [(m.start(), n) for n in others if (m := re.search(rf"\b{re.escape(n)}\b", p, re.I))]:
                    return min(other)[1]
            return own if re.search(r"\b(?:it|its|them|that)\b", sentence, re.I) else "object"
    return own if "stopped part-way" in gripper and not any(_NO_GRIP.search(x) for x, _ in split) else None


def moves(motion: str | None) -> bool:
    """Does a motion text move the arm? Its last part says so ("Move back, then stop."), or without one its state."""
    state, _, move = _GOAL.fullmatch(motion or "").groups()
    if re.search("[a-z]", move or "", re.I):
        return _MOVE.search(_ARMS.sub("", move)) is not None
    return _MOVING.search(_ARMS.sub("", state)) is not None


def thing(step: str, names=()) -> str:
    """The object a plan step is about: the first one it names, of `names` (the memory's) or by its place after the verb."""
    got = [(m.start(), -len(n), m[0]) for n in names if n and (m := re.search(rf"\b{re.escape(n)}\b", step, re.I))]
    m = _NOUN.match(step)
    noun = re.sub(r"(?:\s+(?:upright|open|shut|closed|flat|fully|completely|slightly))+$", "", m[1], flags=re.I) if m else ""
    if noun and len(noun.split()) <= 5 and noun.lower() not in ("it", "them"):
        got.append((m.start(1), -len(noun), noun))
    return min(got)[2] if got else "object"


def wide(gripper) -> bool:
    """The gripper field of a v2 row says that the jaws, of both arms if there are two, are open."""
    return isinstance(gripper, str) and all(g == "open" for g in re.sub(r"\b(?:left|right): ", "", gripper).split(" | "))


def has_let_go(r: dict) -> bool:
    """The jaws are open in this row's frame, so nothing is left to let go of (until 26 December this waited for 0.8 s of open jaws, counted
    from a keyframe that can come 0.8 s after they opened: DROID 23273@56, Fractal 30695@32). False without the gripper's words and the rate
    (Bridge: run v1's labels)."""
    return wide(r.get("gripper")) and bool(r.get("rate"))


def act(motion: str | None, step: str, names=(), think: str | None = None, gripper=None, gone: bool = False) -> str:
    """What the arm does on a step after the task was called done and before the episode's end. gripper: the row's gripper field; jaws that
    are shut, and that the motion does not open, have nothing to let go of: they hold it still, or are clear of it. gone: the jaws are
    open (has_let_go), so they let go before, unless a text says that they hold something (SO-100 jaws count as open from 15%
    on, also around a wide object) or the motion opens them now."""
    if not moves(motion):
        return "hold position"
    state, goal, move = _GOAL.fullmatch(motion).groups()
    if gone and isinstance(gripper, str) and gripper.startswith(("closing", "opening")):      # so100: they move with nothing between them, after they let go
        return f"move clear of the {thing(step, names)}"
    if shut(gripper) and not _OPENED.search(move or ("" if goal else state)):
        has = in_grip(gripper, step, names, think, state)
        return f"keep hold of the {has}" if has else f"move clear of the {thing(step, names)}"
    held = _PICK.search(step) and not _OPENED.search(f"{motion} {think or ''}")
    if held:
        return f"keep hold of the {thing(step, names)}"
    clear = gone and not _OPENED.search(move or ("" if goal else state)) and not in_grip(gripper, step, names, think, state)
    return f"{'' if clear else 'let go and '}move clear of the {thing(step, names)}"


def _names(memory: str | None) -> list[str]:
    return [x.partition(": ")[0] for x in (memory or "").partition("</plan>")[2].split("\n") if ": " in x]


def _say(x: str) -> str:
    return x[:1].upper() + x[1:] + "."


def _event(memory: str) -> tuple[str, str, str]:
    """A rendered memory (reason_format.render_memory) as (its start, the event line, the rest)."""
    head, rest = "<memory>\n", memory.removeprefix("<memory>\n")
    k = rest.find("<plan>")
    return (head, rest[:k].strip("\n"), rest[k:]) if memory.startswith(head) and k >= 0 else (memory, "", "")


_LEAVE = re.compile(r"^\W*(?:let\s+go|release|move\s+(?:the\s+|both\s+|\w+\s+)?(?:(?:gripper|grippers|arm|arms)\s+)?(?:clear|away|back)|retreat|retract|withdraw|back\s+away|return(?=\s*[.;,]|\s*$|\s+(?:to|home|up|back)\b|\s+(?:the\s+|both\s+)?(?:\w+\s+)?(?:gripper|arm|hand)s?\b|\s+(?:the\s+)?robot(?=\s*[.;,]|\s*$|\s+(?:to|home|back)\b))|hold\s+(?:still|position)|stay|wait|"
                    r"(?:check|confirm|verify)\b.*\b(?:stays?|rests?|stable|placement))\b", re.I)
_WHERE = re.compile(r".*\b(?:in|into|inside|on|onto|to|near|under|behind|beside|over|with|at)\s+(?:the\s+)?([a-z][a-z' -]*)$", re.I)


def in_place(step: str, subtask: str | None, memory: str | None) -> bool:
    """Is the work of a plan step over but for leaving? The subtask only lets go or moves away, or the memory has the step's object where the step
    wants it ("red packet: in container"; "drawer: closed")."""
    if _LEAVE.search(subtask or ""):
        return True
    states = dict(x.split(": ", 1) for x in (memory or "").partition("</plan>")[2].split("\n") if ": " in x)
    name = thing(step, states).lower()
    state = next((s for n, s in states.items() if n.lower() == name or name.endswith(" " + n.lower()) or n.lower().endswith(" " + name)), "").lower()
    if not state or re.search(r"\b(?:held|not|partly|half|almost|above|toward|towards|between)\b", state):
        return False
    verb = re.match(r"\W*(open|close|shut)\b", step, re.I)
    if verb:
        return re.search(r"\bopen(?:ed)?\b" if verb[1].lower() == "open" else r"\b(?:closed|shut)\b", state) is not None
    to = _WHERE.match(step.rstrip(" ."))
    return bool(to) and re.search(rf"\b(?:in|inside|on|near|under|behind|beside|next\s+to|at|over|with)\b.*\b{re.escape(to[1].split()[-1].lower())}\b", state) is not None


def clean_memory(memory: str | None, own: int, late: bool, now: str = "hold position", there: bool = False) -> str | None:
    """now: what the arm does (act), for an event that only said the task is over. there: the object is in its place already (in_place), so
    the step is not called open work."""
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
            event = _say(now) if late or there else f"Still working on this step: {steps[own]}." if own < len(steps) else ""
    return head + (still(event) + "\n" if event else "") + plan + end + "\n".join(lines)


def clean_think(text: str | None, step: str, late: bool, now: str = "hold position") -> str | None:
    """step: the subtask the row goes on with; now: as in clean_memory."""
    if not text:
        return text
    if claims(text, late):
        text = cut(text, late)
        if claims(text, late):
            text = ""
        if late:
            text = (text + " " if text else "") + _say(now)
        text = text or f"Next: {step}."
    return still(text)


def clean_motion(text: str | None, late: bool, step: str = "", now: str = "hold position") -> str | None:
    """step, now: as in clean_think. A goal that calls the task over, or a late one that says the arm rests while it moves, is replaced."""
    if not text:
        return text
    state, goal, move = _GOAL.fullmatch(text).groups()
    if goal is not None:
        if claims(goal, late) or (late and _REST.search(goal)) or re.fullmatch(r"(?:remain\s+|stay\s+|be\s+|to\s+)*(?:(?:prepare\s+to\s+)?(?:stop|end|terminate)|idle|done|finish|none|nothing|no\s+(?:further\s+)?(?:action|motion|movement)(?:\s+needed)?)\W*", goal.strip(), re.I):
            goal = (now if late or not (step and moves(text)) else step) + "."
        elif late and moves(text) and _STAY.fullmatch(goal.strip()):
            goal = now + "."
        goal = f"Goal: {goal}"
    if claims(state, late):
        state = cut(state, late)
        state = "" if claims(state, late) else state + " "
    move = move or ""
    if claims(move, late):
        move = " " + cut(move, late)
    move = re.sub(r"(^\s*|[.;,]\s*(?:then\s+)?|\bthen\s+)(end)(?:\s+(?:motion|episode|task|of\s+\w+))?(?=\s*[.;,]|\s*$)",
                  lambda m: m[1] + ("Hold still" if m[2] == "End" else "hold still"), move, flags=re.I)
    return still(re.sub(r"\s+", " ", state + (goal or "") + move).strip()) or f"Goal: {now}."


_NOTHING = re.compile(r"\b(hold(?:s|ing)?\s+)nothing\b", re.I)          # said of the gripper, it does not say that the task is over


def _masked(text: str | None) -> str | None:
    return _NOTHING.sub(r"\1n0thing", text) if text else text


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
        chain, late, changed, names = rows[idx[0]].get("chain_id"), False, False, []
        so100, let = str(rows[idx[0]].get("source") or "").startswith("so100"), False        # let: the jaws have been open, or shut on nothing
        prev = after.get(chain)             # (the memory the episode before ended with, the same after cleaning)
        for i in idx:
            r = rows[i]
            new = dict(r)
            clear = has_let_go(r) and not in_grip(r["gripper"], step, names, r.get("think"))
            if so100:                       # an arm that rests or leaves after its work: the text it is cleaned from says "done", and "holds nothing" stays
                r = {**r, **{k: _masked(r[k]) for k in ("think", "motion", "memory_out") if r.get(k)}}
                let = let or has_let_go(r) or late and shut(r.get("gripper")) and not in_grip(r["gripper"], step, names, r.get("think"))
                clear = clear or let and str(r.get("gripper") or "").startswith(("closing", "opening"))
            if r["is_task"] and prev and r.get("memory_in") == prev[0]:
                new["memory_in"] = prev[1]
            if int(r["frame"]) < last:
                if r["is_task"]:
                    ticks = _BOX.findall(r.get("memory_out") or "")
                    late = late or (r.get("subtask") or "").strip().lower() == DONE or (0 <= own < len(ticks) and ticks[own][0] == "x")
                    sub = (r.get("subtask") or "").strip().lower()
                    if sub == DONE or claims(sub, False) or (late and many and not _overlap(sub, step)):
                        sub = step
                        if so100 and late and isinstance(r.get("gripper"), str):       # the step's work is over: not "place the duck" once more (so100_v2 3574)
                            sub = act(r.get("motion"), step, _names(r.get("memory_out")), r.get("think"), r["gripper"], clear).replace("hold position", "hold still")
                    new["subtask"] = still(sub) if sub != step else sub
                    latest = new["subtask"]
                    names = _names(r.get("memory_out"))
                    now = act(r.get("motion"), step, names, r.get("think"), r.get("gripper"), clear)
                    there = isinstance(r.get("gripper"), str) and in_place(step, sub if sub != step else None, r.get("memory_out"))       # not for run v1's Bridge
                    new["memory_out"] = clean_memory(r.get("memory_out"), max(own, 0), late, now, there)
                    new["think"] = clean_think(r.get("think"), latest, late, now)
                elif r.get("latest_subtask"):
                    latest = latest if any(int(rows[t]["frame"]) < int(r["frame"]) for t in tasks) else r["latest_subtask"]
                if r.get("latest_subtask"):
                    new["latest_subtask"] = latest
                new["motion"] = clean_motion(r.get("motion"), late, step, act(r.get("motion"), step, names, r.get("think") if shut(r.get("gripper")) else None, r.get("gripper"), clear))
            if so100:
                r, new = rows[i], {k: x.replace("n0thing", "nothing") if isinstance(x, str) else x for k, x in new.items()}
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


# ---------- Points and the random crop ----------
_SPOT = re.compile(r"\s*\((\d{1,4}(?:, ?\d{1,4}){3}|\d{1,4}, ?\d{1,4})\)")
CROPPED = ("think", "motion", "memory_in", "memory_out")


def crop_text(text: str | None, box, W: int, H: int, count: collections.Counter | None = None) -> str | None:
    """A text with its points (x, y) and boxes (x0, y0, x1, y1), on the 0-1000 grid of the whole W x H frame, moved to
    the grid of the crop `box` (left, top, right, bottom in pixels). What falls outside the crop is dropped and its name
    stays; a box is cut at the crop's edges, and dropped when its middle is outside."""
    if not text:
        return text
    x0, y0, x1, y1 = box

    def move(m):
        v = [int(x) for x in m[1].split(",")]
        new = [(1000 * (a * (H if k % 2 else W) / 1000 - (y0 if k % 2 else x0)) / ((y1 - y0) if k % 2 else (x1 - x0))) for k, a in enumerate(v)]
        inside = all(0 <= (new[k] + new[k - 2]) / 2 <= 1000 for k in (len(v) - 2, len(v) - 1))
        if count is not None:
            count["points"] += 1
            count["points dropped"] += not inside
        return f"{m[0][:m[0].index('(')]}({', '.join(str(min(1000, max(0, round(a)))) for a in new)})" if inside else ""
    return _SPOT.sub(move, text)


def crop_reason(reason: dict | None, augment, draw, H: int, W: int) -> dict | None:
    """The reasoning of a sample whose picture augment (a batches.ImageAug) crops with this draw: the same crop for its points.
    OPI_TEST_POINTS_STAY=1 leaves them (only for the tests that compare a run with the code from before this)."""
    if reason is None or augment is None or draw is None or not hasattr(augment, "params") or os.environ.get("OPI_TEST_POINTS_STAY") == "1":
        return reason
    box = augment.params(draw, H, W)["box"]
    return dict(reason, **{k: crop_text(reason[k], box, W, H) for k in CROPPED if reason.get(k)})


# ---------- Points that their own text contradicts ----------
# The detector knows a name, not which of two spoons the task is about, so some points lie on another object of the same name:
# "The spoon (578, 586) is held above the tray" with the gripper at (570, 105). In 100 random points about 6 were like that
# (docs/reasoning.md, section 5), most often the object the robot moves. No box can tell: the boxes come from the same detector.
FAR = 250                # on the 0-1000 grid; three quarters of the held objects lie within 210 of the gripper's point
SAME = 60                # a point that moved less than this between keyframes is still on the same thing
FROZEN = 25              # a gripper track that spans less than this over a whole episode follows something else
# held at an edge or a handle, far from the middle of the box
_WIDE = re.compile(r"\b(?:cloth|towel|rag|napkin|blanket|shirt|sheet|clothes|laundry|door|drawer|lid|cover|bag|microwave|oven|fridge|refrigerator|machine|faucet|tap|lever|"
                   r"handle|rope|cable|table|stove|sink|box|rack|drainer)s?$", re.I)
_VESSEL = re.compile(r"\b(?:pot|saucepan|pan|bowl|basket|cup|mug|colander|strainer|tray)$", re.I)
_UNSURE = re.compile(r"\b(?:not|no|never|yet|before|until|once|if|when|will|should|must|needs?|ready|about|to|released?|releases|releasing|was|were|then|next|nor|without|attempt\w*|"
                     r"fail\w*|empty|slipp\w*|dropp\w*)\b", re.I)
_XY = r" \((\d{1,4}), (\d{1,4})\)"
_END = r"(?= (?:is|are|was|has|stays|remains|now|still|just|and|in|on|at|above|over|near|by|to|toward|towards|with|from|clear|high)\b|\s*[.,;:]|\s*$)"      # "held pot", not "held pot lid"


def _clauses(text: str | None):
    """The parts of a text that state how things are: of a motion, what stands before its goal."""
    return re.split(r"(?<=[.;!?])\s+", re.split(r"\bgoal\s*:", text or "", flags=re.I)[0])


def _held_names(text: str | None, names) -> set:
    """The names (of `names`) that a text says are in the gripper now."""
    out = set()
    for part in _clauses(text):
        if not re.search(r"\b(?:held|hold|holds|holding|gripped|grips|gripping|grasped|clamped|closed|carries|carrying)\b", part, re.I):
            continue
        for n in names:
            at = rf"{re.escape(n)}(?:{_XY}|{_END})"
            m = re.search(rf"\b{at} (?:(?:is|are|stays|remains|now|still|firmly|securely) )*(?:held|gripped|grasped|clamped)\b|\bheld {at}|"
                          rf"\b(?:holds|holding|grips|gripping|carries|carrying|closed (?:around|on|over)) (?:the |a )?{at}", part, re.I)
            if m and not _UNSURE.search(part[:m.end()]):
                out.add(n)
    return out


def _apart(a, b, by: int) -> bool:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 > by ** 2


def bridge_grip() -> dict[int, list[tuple[int, int]]]:
    """{Bridge episode: [(first frame, last frame)]} where ECoT's gripper point lies on something else (grip_frozen.py, grip_camera.py)."""
    import grip_camera
    import grip_frozen
    out = collections.defaultdict(list)
    for part in (grip_frozen.read_list(), grip_frozen.read_list(grip_camera.LIST)):
        for e, spans in part.items():
            out[e] += spans
    return dict(out)


def listed_grip(columns) -> dict[int, list[tuple[int, int]]] | None:
    """bridge_grip() for Bridge's own labels, None for the v2 sets', whose episode numbers are their own: those have a `source` column."""
    return None if "source" in columns else bridge_grip()


def wrong_points(rows: list[dict], count: collections.Counter | None = None, grip_off: dict | None = None) -> dict[int, set]:
    """{index of a row: names whose points its own text contradicts}. Needs the columns `points` and `gripper`; {} without them.
      held     the text says the object is in the gripper, and its point is more than FAR from the gripper's. One of the two is on
               something else, most often the object's, so both go. Not for cloths, doors and other wide things;
      stayed   the same object's point on the keyframes around a held one, as long as it does not move, when the gripper's point
               moves there: what stays in place while the object is carried is another object, and was from the first frame on.
               Not for pots and bowls, which are held at the rim;
      inside   the text says it is in a pot, bowl, basket ... whose point is more than FAR away: the object's point goes;
      frozen   the gripper's points of an episode that never move: they are on something else;
      listed   the gripper's points on the frames of grip_off (bridge_grip). Such a point says nothing about the object's either."""
    by, bad, count = collections.defaultdict(list), collections.defaultdict(set), collections.Counter() if count is None else count
    filled = {}
    for i, r in enumerate(rows):
        got = json.loads(r.get("points") or "[]")
        if isinstance(got, dict):               # "[]" in the v2 sets: no text of theirs has a point
            filled[i] = {n: tuple(p) for x in got.values() for n, p in x or () if p}
            by[int(r["episode_index"])].append(i)

    def drop(i, name, why):
        if name in pts[i] and name not in bad[i]:
            bad[i].add(name)
            count[f"points taken out: {why}"] += 1
    for idx in by.values():
        idx.sort(key=lambda i: int(rows[i]["frame"]))
        pts = {i: filled[i] for i in idx}
        grip = {i: tuple(rows[i]["gripper"]) for i in idx if rows[i].get("gripper")}
        frozen = len(grip) >= 4 and all(max(p[k] for p in grip.values()) - min(p[k] for p in grip.values()) < FROZEN for k in (0, 1))
        off = {i for i in idx if any(a <= int(rows[i]["frame"]) <= b for a, b in (grip_off or {}).get(int(rows[i]["episode_index"]), ()))}
        grip = {i: p for i, p in grip.items() if i not in off}
        for at, i in enumerate(idx):
            names = [n for n in pts[i] if n != "gripper"]
            if frozen or i in off:
                drop(i, "gripper", "frozen" if frozen else "listed")
            any_of = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
            inside = re.compile(rf"\b({any_of}){_XY}(?: [a-z]+){{1,5}}? (?:in|inside|within) (?:the )?({any_of}){_XY}", re.I) if any(map(_VESSEL.search, names)) else None
            for text in (rows[i].get("think"), rows[i].get("motion")):
                for part in _clauses(text) if inside else ():
                    for m in inside.finditer(part):
                        a, b = m[1].lower(), m[4].lower()
                        if a in pts[i] and _VESSEL.search(b) and not _UNSURE.search(part[:m.end()]) and _apart((int(m[2]), int(m[3])), (int(m[5]), int(m[6])), FAR):
                            drop(i, a, "inside")
                if frozen or i not in grip:       # nothing to compare with
                    continue
                for n in _held_names(text, [n for n in names if not _WIDE.search(n)]):
                    if not _apart(pts[i][n], grip[i], FAR):
                        continue
                    drop(i, n, "held")
                    drop(i, "gripper", "held")
                    # the keyframe before and after: did the gripper move while the point did not?
                    near = [k for k in idx[max(0, at - 1):at + 2] if k != i and k in grip and n in pts[k]]
                    if _VESSEL.search(n) or not any(_apart(grip[k], grip[i], SAME) and not _apart(pts[k][n], pts[i][n], SAME) for k in near):
                        continue
                    for side in (reversed(idx[:at]), idx[at + 1:]):
                        for k in side:
                            if n in pts[k] and _apart(pts[k][n], pts[i][n], SAME):
                                break
                            drop(k, n, "stayed")
    return {i: names for i, names in bad.items() if names}


def clear_points(rows: list[dict], count: collections.Counter | None = None, grip_off: dict | None = None) -> list[dict]:
    """The rows with the points of wrong_points taken out of think and motion: "spoon (578, 586)" -> "spoon", as where the detector
    found nothing (their entries in `points` become null too). No other word changes. The rows given are not changed."""
    count, out = collections.Counter() if count is None else count, list(rows)
    for i, names in wrong_points(rows, count, grip_off).items():
        spot = re.compile(rf"\b({'|'.join(map(re.escape, sorted(names, key=len, reverse=True)))}) \(\d{{1,4}}, \d{{1,4}}\)", re.I)
        new = {k: spot.sub(r"\1", rows[i][k]) for k in ("think", "motion") if rows[i].get(k)}
        if any(new[k] != rows[i][k] for k in new):
            left = {k: [[n, None if n in names else p] for n, p in x or ()] for k, x in json.loads(rows[i]["points"]).items()}
            out[i] = dict(rows[i], **new, points=json.dumps(left))
            count["rows with a point taken out"] += 1
    return out


# ---------- "Empty" ----------
# The labeller called full boxes and counters "empty", and the memory repeated it on nearly every step (the audit of 27 December: 3 of 32 chains, a quarter of the wrong
# steps). The word is taken out of what a text says of an object. It stays where it is said of the gripper, where it is an act ("empty the cup"), and in the episodes whose
# instruction empties, pours or scoops something: there it tells how far the task is.
_EMPT = re.compile(r"\bempty\b", re.I)
_POURS = re.compile(r"\b(?:empt\w*|pour\w*|dump\w*|drain\w*|fill\w*|refill\w*|scoop\w*)\b", re.I)
_GRIP = re.compile(r"\b(?:gripper|fingers|jaws|hand|arm)s?\b", re.I)
_HOLLOW = (r"(?:box|bowl|plate|dish|basket|bin|container|tray|cup|mug|glass|jar|pot|pan|saucepan|sink|drawer|shelf|counter|countertop|table|desk|cupboard|cabinet|fridge|microwave|oven|toaster|"
           r"bag|bucket|case|crate|caddy|rack|holder|stand|chair|sofa|couch|bed|bench|stove|burner|surface|carton|pouch|lunchbox|toolbox|organizer|colander|strainer|can|trash)")
_AT = r"(?=(?:on|in|at|to|near|nearby|above|below|under|beside|behind|inside|ahead|over|by|next|front|left|right|between|upright|open|held|within)\b)"
_WHILE = r"(?:(?:now|still|also|currently|completely|mostly|already)\s+)*"
_IS = r"(?:is|are|stands?|sits?|remains?|stays?|lies|lie)"
# What may follow "The bowl is" once "empty and" is gone: a place, or an adjective ("aligned with it", "ready for the cup", "visible")
_LIKE_IT = rf"(?:{_AT}|(?=(?:(?:not|fully|well|directly|correctly|just|far|close|now|still|also)\s+)*(?:\w+(?:ed|ible|able)\b|(?!(?:no|any|some|every)thing\b)\w+ing(?=\s+(?:on|in|at|to|near|above|around|under|beside|next|there|here|with|from)\b|\s*(?:[.;,]|$))|on|in|at|to|near|above|around|about|within|ready|clear|clean|dry|free|flat|stable|steady|away|apart|far|close|shut|wide|round|white|black|red|green|blue|yellow|orange|brown|grey|gray|pink|purple|silver)\b))"
# or a verb of the same subject: "is empty and sits on the table" -> "sits on the table"
_ITS_VERB = r"(?=(?:now\s+|still\s+|also\s+)?(?:is|are|has|have|had|was|were|can|could|will|must|should|may|does|do|sits?|stands?|lies|lie|rests?|remains?|stays?|waits?|needs?|holds?|contains?|looks?|appears?|moves?|leans?|hangs?|faces?|fits?|shows?|takes?|comes?|goes|go|serves?)\b)"
_SHUT_OUT = re.compile(r"\b(?:not|no\s+longer|never|isn't|aren't)\s+(?:\w+\s+)?empty\b", re.I)       # "no longer empty": taken out, it would say the opposite


def _is_empty_and(p: str) -> str:
    """A part of a sentence without its "is empty and" (or "but"): the sentence that is left is a whole one, or the part is as it was."""
    m = re.search(rf"\s+(?P<is>{_IS})\s+(?P<while>{_WHILE})empty,?\s+(?:and|but)\s+", p, re.I)
    if not m:
        return p
    head, rest = p[:m.start()], p[m.end():]
    if re.match(_ITS_VERB, rest, re.I):                               # before the adjectives: "needs", "sits"
        return f"{head} {rest}"
    if re.match(_LIKE_IT, rest, re.I):
        return f"{head} {m['is']} {rest}"
    if x := re.match(r"it\s+(?=\w)", rest, re.I):                     # "is empty and it sits on the table"
        return f"{head} {rest[x.end():]}"
    who = re.fullmatch(r"\W*((?:the|an?|its)\s+(?:[\w{}-]+\s*){1,5})", head, re.I)
    if who and re.match(r"(?:the|an?)\s+\{?\w", rest, re.I) and re.search(rf"\b{_IS}\b|\b\w+s\b", rest, re.I):      # "and the gripper is above it": that is the sentence, and "it" the bowl
        name = re.sub(r"^an?\b", "the", who[1].strip()[:1].lower() + who[1].strip()[1:])
        return re.sub(r"\bit\b", lambda _: name, rest, count=1, flags=re.I)
    return p


def _no_empty_state(state: str) -> str:
    """An object's state in the memory without "empty": "upright, empty" -> "upright", "empty, on the table" -> "on the table", "empty" -> "". What says that a place was
    just left ("empty where the can was", "now empty of grapes") or how far a pouring is ("nearly empty") stays."""
    out = []
    for x in state.split(", "):
        if not _EMPT.search(x) or _GRIP.search(x) or _SHUT_OUT.search(x) or re.search(r"\bempty\s+(?:of|where)\b|\bempty\s+\w+\s+where\b|\b(?:partly|partially|nearly|almost|half)\s+empty\b", x, re.I):
            out.append(x)
            continue
        y = re.sub(rf"\s*\b(?:and|but)\s+{_WHILE}empty$|^{_WHILE}empty\s+(?:and|but)\s+", "", x, flags=re.I)
        y = re.sub(rf"\b{_WHILE}empty\s+{_AT}", "", y, flags=re.I)                                           # "empty on the counter"
        y = re.sub(r"\bempty\s+((?:\w+\s+){0,2}\w+\s+(?:visible|available)|(?:top\s+)?(?:surface|space|area)\s+(?!visible|available)\w)", r"\1", y, flags=re.I)       # "empty surface above"
        if not _EMPT.search(y) and y.strip():
            out.append(y.strip())
    return ", ".join(out)


def _article(a: str, word: str) -> str:
    """ "a" or "an" (as `a` is written) before a word."""
    an = bool(re.match(r"(?!uni(?!n)|us|eu|one\b|once\b)[aeiou]|hour|honest", word, re.I))
    return (a[0] + "n") if an else a[0]


def _no_empty_text(text: str | None) -> str | None:
    """The same for a think, a motion or an event: "the bowl is empty and within reach" -> "the bowl is within reach", "the empty box" -> "the box". A sentence that said nothing
    else goes. A part of a sentence is left alone once it speaks of the gripper before the word."""
    if not text or not _EMPT.search(text):
        return text
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        parts = re.split(r"(;\s+)", s)
        for k, p in enumerate(parts):
            m = _EMPT.search(p)
            if not m or _GRIP.search(p[:m.start()]) or _SHUT_OUT.search(p) or re.match(rf"empty\s+(?:\w+\s+)?{_GRIP.pattern}", p[m.start():], re.I) or not re.search(rf"\b{_HOLLOW}(?:e?s)?\b", p, re.I):
                continue
            y = re.sub(rf"\b(the|an?|its|their)\s+empty\s+(?=(?:[\w{{}}-]+\s+){{0,2}}\{{?(?:[\w-]+\s+)*{_HOLLOW}(?:e?s)?\b)", lambda m: m[1] + " ", p, flags=re.I)
            y = re.sub(r"\b(a|an) (?=\{?(\w+))", lambda a: _article(a[1], a[2]) + " ", y, flags=re.I) if y != p else y
            y = _is_empty_and(y)
            y = re.sub(rf"(\b{_IS}\b[^.;]*?),?\s+(?:and|but)\s+{_WHILE}empty\b(?=\s*(?:[.,;]|$))", r"\1", y, flags=re.I)          # not "tilt the cup and empty"
            y = re.sub(rf"\b({_IS})\s+({_WHILE})empty\s+{_AT}", r"\1 \2", y, flags=re.I)
            y = re.sub(rf",\s+{_WHILE}empty\b(?=\s*(?:[.,;]|$))", "", y, flags=re.I)
            if re.fullmatch(rf"\W*(?:the\s+|a\s+)?[\w{{}} -]*?\b{_HOLLOW}(?:e?s)?\}}?\s+(?:is|are|stands?|sits?|remains?|stays?|looks?)\s+{_WHILE}empty\W*", y, re.I):
                y = ""
            parts[k] = re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s{2,}", " ", y))
        kept = [p for p in parts[::2] if re.search("[A-Za-z]", p)]
        if kept:
            x = "; ".join(p.rstrip("; ") for p in kept)
            out.append(x if x[-1] in ".!?" or s[-1] not in ".!?" else x + s[-1])
    return " ".join(x[:1].upper() + x[1:] for x in out)


def clear_empty(rows: list[dict], count: collections.Counter | None = None) -> list[dict]:
    """The rows (the ones given are not changed) without "empty" in what they say of objects: the memories' object lines, think, motion and event. A line of the memory that
    said nothing else goes, a text that would have nothing left stays. Doing it twice changes nothing."""
    count, out = collections.Counter() if count is None else count, list(rows)

    def memory(text):
        if not text or not _EMPT.search(text):
            return text
        body, end, states = text.partition("</plan>")
        head, event, rest = _event(body)
        lines = []
        for x in states.split("\n"):
            name, colon, state = x.partition(": ")
            if colon and _EMPT.search(state) and not re.fullmatch(rf"\W*(?:(?:the|left|right|robot|open|closed)\s+)*{_GRIP.pattern}\W*", name, re.I):                 # "left gripper: empty" is what it holds
                last = "</memory>" if state.endswith("</memory>") else ""
                state = _no_empty_state(state.removesuffix("</memory>"))
                if not state:
                    if last:
                        lines.append(last)
                    continue
                state += last
            lines.append(name + colon + state)
        event = (_no_empty_text(event) or event) if rest else event
        return (head + (event + "\n" if event else "") + rest if rest else body) + end + "\n".join(lines)
    for i, r in enumerate(rows):
        if _POURS.search(r.get("instruction") or ""):
            continue
        new = {k: (memory(r[k]) if k.startswith("memory") else _no_empty_text(r[k]) or r[k]) for k in ("think", "motion", "memory_in", "memory_out") if r.get(k)}
        if diff := [k for k, x in new.items() if x != r[k]]:
            out[i] = dict(r, **new)
            count["rows with an empty taken out"] += 1
            count.update(f"{k} without empty" for k in diff)
    return out


# "The open gripper is clear of the can.", "the gripper is open and clear": what a step says of the gripper itself, not the order "move the gripper clear of the can"
_NEXT = r"(?=\s*(?:[.,;:]|$)|\s+(?:and|while|as|but)\s+(?:(?:the|it|its|this)\s+)?(?:[\w-]+\s+){0,4}(?:is|are|was|has|stands?|lies|rests?|stays?|remains?|sits?)\b|\s+(?:and|while|as|but)\s+it\s+\w+s\b)"
_CLEAR = re.compile(rf"\b(?P<who>(?P<open>open(?:ing)?\s+)?(?:gripper|fingers|jaws))\s+(?P<is>is|are|stays?|remains?)\s+(?:(?:now|still|already|fully|completely|well|high)\s+)*(?:(?:open|high|up|above|empty)\s*(?:,|\s+and)\s+)?"
                    rf"(?:(?:now|fully|completely|well)\s+)*clear(?:\s+and\s+(?:(?P<too>still|stationary|steady|open|idle|at\s+rest|motionless|resting)|holds?\s+nothing)\b|\s+above(?=\s*(?:[.,;:]|$))|"
                    rf"(?:\s+(?:of|from|above|over)\s+(?P<of>[^.,;:]*?))?{_NEXT})(?P<which>,\s+(?:which|now)\b)?", re.I)
_FURNITURE = re.compile(r"^(?:the\s+)?(?:[\w-]+\s+){0,2}(?:drawers?|counter|table|shelf|fridge|door|cabinet|surface|edge|handle)\b", re.I)
_STAY_CLEAR = re.compile(r"\bGoal:\s*(?:stay|remain|keep|be)\s+clear\b[^.;]*", re.I)
_AND_CLEAR = re.compile(r",?\s+and\s+(?:then\s+)?(?:moved\s+)?(?:(?:the\s+)?gripper\s+)?clear\b(?:\s+(?:of|from)\s+(?P<of>[^.,;:]*?))?" + _NEXT, re.I)
_MOVED_CLEAR = re.compile(r"\b(?P<m>m)oved\s+(?:(?:the\s+)?(?:open\s+)?gripper\s+)?clear\b(?:\s+(?:of|from)\s+(?P<of>[^.,;:]*?))?" + _NEXT, re.I)
_BARE_CLEAR = re.compile(r"(?<![\w] )\b(?P<who>gripper)\s+clear(?=\s*(?:[.;,]|$))", re.I)                    # "Released the can; gripper clear."


_PRONOUN = re.compile(r"(?:it|both|them|all|everything|anything)\b", re.I)
_NOT_ITS = re.compile(r"\b(?:of|around|near|beside|above|below|under|between|from|behind)\s+(?:the\s+|its\s+)?(?:robot(?:'s)?\s+)?$", re.I)       # "the path of the gripper is clear"
_IT = re.compile(r"\bit\b(?!\s+(?:(?:now|then|also)\s+)*(?:mov|retreat|retract|withdr|lift|ris|leav|goes|holds?\b|has\b|can\b|will\b|opens?\b))", re.I)      # these are the gripper's own


def _name_it(rest: str, thing: str) -> str:
    """What follows a sentence that no longer names `thing`: its "it" and its bare "inside" get the name, else they would point at the gripper ("the chip bag rests inside it", fractal
    65868@40). Also "in it" of the sentence after. What comes after "Goal:" is of what the arm does next."""
    state, goal, move = re.match(r"(.*?)(\bGoal:|$)(.*)", rest, re.S | re.I).groups()
    k = next((m.end() for m in re.finditer(r"[.!?](?=\s|$)", state)), len(state))
    here, after = state[:k], state[k:]
    inside = lambda x: re.sub(r"\binside(?=\s*(?:[.,;]|$))", f"inside {thing}", x, flags=re.I)
    here = inside(_IT.sub(lambda m: thing, here))
    k = next((m.end() for m in re.finditer(r"[.!?](?=\s|$)", after)), len(after))
    after = inside(re.sub(r"\b(in|inside|into|on|onto|beside|near)\s+it\b", rf"\1 {thing}", after[:k], flags=re.I)) + after[k:]
    return here + after + goal + move


_RELEASED = re.compile(r"(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bbeing )(?<!\bbe )\b(?P<r>[Rr])eleased\s+(?=(?:the|an?|it|both|them)\b)")


def not_clear(text: str | None, event: bool = False, held=()) -> str | None:
    """A text of a step after the last release without "the gripper is clear": the fingers may still be around the object there. That the open gripper holds nothing is true of it anyway.
    "Released the can" is "let go of the can" for the same reason. The rest of the text says what it said: what "it" stood for gets its name. event: the text is a memory's event, "Moved the gripper clear of the can."; held: the names of what the
    gripper held, since only those were let go of (it may be clear of the bowl)."""
    def said(m):
        """The words for "the gripper is clear ...", None where they stay."""
        of = m["of"]
        if of and _FURNITURE.match(of) or _NOT_ITS.search(m.string[:m.start()]) or m["which"] and "which" in m["which"].lower() and not of:
            return None
        s = "" if m["is"].lower() in ("are", "stay", "remain") else "s"
        x = f"{m['who']} " + ("" if m["open"] else f"{m['is']} open and ") + f"hold{s} nothing"
        if m["which"]:                                                  # "clear of the can, which lies ..." -> "holds nothing, and the can lies ..."
            return x + (f", and {of}" if "which" in m["which"].lower() else f", with {of} now" if of else m["which"])
        return x + (f" and is {m['too']}" if m["too"] and s and m["too"].lower() != "open" else "")

    def moved(m):
        of = m["of"]
        if of and _FURNITURE.match(of):
            return m[0]
        name = re.sub(r"^(?:the|an?)\s+", "", of.lower()) if of and not _PRONOUN.match(of) else None
        mine = name and any(name == n or name.endswith(" " + n) or n.endswith(" " + name) for n in held)
        x = f"let go of {of}" if mine else "opened the gripper"
        return x.capitalize() if m["m"] == "M" else x
    if not text:
        return text
    text = re.sub(r"\bno longer touch(es)?\b", lambda m: "no longer hold" + "s" * bool(m[1]), _RELEASED.sub(lambda m: ("Let" if m["r"] == "R" else "let") + " go of ", text))
    if event:
        text = re.sub(r"^(\W*)Released\s+(?=[a-z])(?!(?:in|into|on|onto|at|near|and|by|from|to|next|beside|inside|successfully|fully)\b)", r"\1Let go of ", text)
    if not re.search(r"\bclear\b", text, re.I):
        return text
    out, rest = "", text
    while m := _CLEAR.search(rest):
        x = said(m)
        out += rest[:m.start()] + (m[0] if x is None else x)
        rest = rest[m.end():]
        if x is not None and m["of"] and not _PRONOUN.match(m["of"]):
            rest = _name_it(rest, m["of"][:1].lower() + m["of"][1:])
    out = _STAY_CLEAR.sub("Goal: keep the gripper open", out + rest)
    if event:
        out = _AND_CLEAR.sub(lambda m: m[0] if m["of"] and _FURNITURE.match(m["of"]) else "", out)
        out = _BARE_CLEAR.sub(lambda m: f"{m['who']} open", _MOVED_CLEAR.sub(moved, out))
    return out


_WAS_HELD = re.compile(r"\b(?:held|gripped|grasped|carried|lifted|in\s+(?:the\s+)?(?:\w+\s+)?(?:gripper|fingers|jaws))\b", re.I)


def clear_clear(rows: list[dict], count: collections.Counter | None = None) -> list[dict]:
    """Fractal's rows (the ones given are not changed) after not_clear, from the row where the jaws are open for good. A memory read by a later step changes with the one that wrote it.
    Doing it twice changes nothing."""
    count, out, last, held = collections.Counter() if count is None else count, list(rows), {}, collections.defaultdict(set)
    for r in rows:
        if r["source"] == "fractal":
            k = r["chain_id"], r["episode_index"]
            if not (r["gripper"] or "").startswith("open"):
                last[k] = max(r["frame"], last.get(k, -1))
            for m in (r.get("memory_in"), r.get("memory_out")):
                held[k] |= {n.lower() for n, x in (y.split(": ", 1) for y in (m or "").partition("</plan>")[2].split("\n") if ": " in y) if _WAS_HELD.search(x) and not re.search(r"\b(?:not|never|no\s+longer)\b", x, re.I)}
    for i, r in enumerate(rows):
        if r["source"] != "fractal" or r["frame"] <= last.get(k := (r["chain_id"], r["episode_index"]), -1):
            continue
        new = {c: not_clear(r[c]) for c in ("think", "motion") if r.get(c)}
        for c in ("memory_in", "memory_out"):
            if r.get(c):                                              # the plan's steps are orders, and stay
                event, plan, rest = r[c].partition("<plan>")
                new[c] = not_clear(event, True, held[k]) + plan + rest
        if any(x != r[c] for c, x in new.items()):
            out[i] = dict(r, **new)
            count["rows with a clear taken out"] += 1
    return out


NEEDS = ("chain_id", "chain_len", "position", "task_done_at_end", "instruction_matches_video", "points", "gripper", "rate", "instruction")       # what the cleaning reads beside the texts


# ---------- Episodes that stand for themselves ----------
_NTH = r"(?:first|second|third|fourth|last|final|one|two|three|four)"
# "A new episode starts in the same scene:", "Next episode begins.", "Starting episode two;"
_NEW = re.compile(rf"(?:^|(?<=[.!?;:]\s))\W*(?:(?:the\s+|a\s+)?(?:new|next|{_NTH})\s+episode|episode\s+{_NTH})(?:\s+(?:now\s+)?(?:starts?|started|begins?|starting|beginning))?"
                  rf"(?:\s+(?:in|with|from)\s+the\s+same\s+scene)?\s*(?:[.:;,]+\s*|$)|"
                  rf"(?:^|(?<=[.!?;:]\s))\W*(?:start(?:ing|ed)?|begin(?:ning)?|began)\s+(?:of\s+)?(?:the\s+|a\s+)?(?:(?:new|next|{_NTH})\s+episode|episode\s+{_NTH})\s*(?:[.:;,]+\s*|$)", re.I)
_OTHER = re.compile(rf"\b(?:next|new|following|another|later|previous|prior|earlier)\s+episodes?\b|\b(?:next|new|following|another)\s+(?:task|instruction|command)s?\b|^\W*next\s*[:,]|"
                    rf"\b(?:ready|prepar\w+|wait\w*|await\w*|proceed\w*|transition\w*|move|moving|start\w*|begin\w*)\s+(?:on\s+)?(?:for|to|until)?\s*(?:the\s+)?(?:{_NTH}\s+episode|episode\s+{_NTH})\b", re.I)
_AFTER = re.compile(r"\bnext\s+(?:plan\s+|task\s+)?step\b", re.I)         # of what comes after the own step, once that is done
_BEFORE = re.compile(rf",?\s*\b(?:(?:so|and)\s+)?(?:its|that|the|this)?\s*(?:{_NTH}\s+)?(?:plan\s+)?steps?\s+(?:{_NTH}\s+)?(?:stays?|remains?|is\s+still|is\s+already)\s+(?:done|complete\w*|finished)\b|"
                     r"^\W*(?:previous|prior|earlier)\s+(?:plan\s+)?(?:step|task)s?\s+(?:(?:is|are|was|were|stays?|remains?)\s+)?(?:done|complete\w*|finished)\b", re.I)
_EPISODE_N = re.compile(rf"\b(?P<the>the\s+)?(?:{_NTH}\s+(?P<a>episode|task|step)(?!\s+{_NTH}\b)|(?P<b>episode|task|step)\s+(?:one|two|three|four))\b", re.I)
_ALL = re.compile(r"\b(all|both|every)\s+(?:of\s+the\s+)?(?:(?:\w+)\s+)?(?:episodes?|tasks?|steps?)\b(?:\s+(?:for|in)\s+this\s+episode)?(\s+are\b|\s+were\b)?", re.I)
_SPLIT = re.compile(r"(?<=[.!?;])\s+")
_WORDS = re.compile(r"[a-z]+")


def _speaks_of(part: str, things: list[str], step: str) -> bool:
    """Does a sentence name the object of another step, and not the own step's? things: those objects."""
    words, own = set(_WORDS.findall(part.lower())), set(_WORDS.findall(step.lower()))
    if words & set(_WORDS.findall(thing(step).lower())):
        return False
    return any(w and w[-1] in words and (w[-1] not in own or set(w) <= words and not set(w) <= own) for w in (_WORDS.findall(x.lower()) for x in things))


def own_text(text: str | None, step: str, others: list[str], done: bool) -> str:
    """A text of a chain without what it says about its other episodes. others: the objects of the later steps; done: the
    own step is ticked, so a sentence that names only one of those is about what comes next."""
    out = []
    for part in _SPLIT.split(_NEW.sub("", (text or "").strip())):
        part = _BEFORE.sub("", part) if not done else part
        if _WORDS.search(part.lower()) and not _OTHER.search(part) and not (done and (_AFTER.search(part) or _speaks_of(part, others, step))):
            if out and out[-1][-1:] == ";" and part[0].isupper():
                out[-1] = out[-1][:-1] + "."
            out.append(part)
    text = " ".join(out)

    def one(m):
        x = ("the " if m["the"] else "") + (m["a"] or m["b"]).lower()
        return x[0].upper() + x[1:] if m[0][0].isupper() else x

    def whole(m):
        x = "the task" + (" is" if m[2] else "")
        return x[0].upper() + x[1:] if m[0][0].isupper() else x
    text = _ALL.sub(whole, text)
    text = _EPISODE_N.sub(one, text).strip()
    text = text[:-1] + "." if text.endswith((";", ":", ",")) else text
    return text[:1].upper() + text[1:]


def matching(rows: list[dict], count: collections.Counter | None = None) -> list[dict]:
    """The rows without the episodes of which the labeller said that the instruction does not match the video."""
    bad = {int(r["episode_index"]) for r in rows if r.get("instruction_matches_video") is False}
    out = [r for r in rows if int(r["episode_index"]) not in bad] if bad else rows
    if count is not None:
        count["episodes dropped"] += len(bad)
        count["rows dropped"] += len(rows) - len(out)
    return out


MISMATCHED = "mismatched.json"       # beside a cleaned reasoning.parquet: {episode: instruction} of the episodes it has no rows of


def mismatched(path) -> dict[int, str]:
    """{episode: its instruction} of the episodes `matching` leaves out, for the loaders: their plain action, video and value
    samples go too (v2_frames.build_mix). A cleaned table (reason_more.py export) has no rows of them, so they are also read
    from the MISMATCHED file beside it; an episode that has rows in the table goes by its rows, unless the table gives no
    reasoning (old_request): then what a later run found counts. Those of reason_look.FOUND always leave; the loader
    asks only for a source that has a label table on the disk."""
    import json
    from pathlib import Path
    import pyarrow.parquet as pq
    t, beside = pq.ParquetFile(path), Path(path).with_name(MISMATCHED)
    flag = [c for c in ("instruction_matches_video",) if c in t.schema_arrow.names]
    rows = t.read(columns=["episode_index", "instruction", *flag]).to_pylist() if flag or beside.exists() else []
    out = {int(r["episode_index"]): r["instruction"] or "" for r in rows if flag and r[flag[0]] is False}
    if beside.exists():
        have = set() if old_request(Path(path).absolute().parents[1].name, path) else {int(r["episode_index"]) for r in rows}
        out.update({int(e): text or "" for e, text in json.loads(beside.read_text()).items() if int(e) not in have})
    from reason_look import FOUND                      # what a person found, whatever the table and the file say
    source = Path(path).absolute().parents[1].name
    return out | {int(c.rsplit("-", 1)[1]): text for c, text in FOUND.items() if c.rsplit("-", 1)[0] == source}


NEW_ONLY = ("droid", "fractal", "so100_v1", "so100_v2", "so100_v3", "yam_abc", "yam_molmoact")      # sources that train on labels made with the sensors' readings alone (the audit of 26 December: 17 to 19% wrong steps in the older ones)
ASKED = b"open-pi request"           # a table's metadata: the rules its labels were asked by, written by reason_more.py publish


# 1: this source gives reasoning again, everywhere at once (plan, publish, export, the loader and its shares); unset or 0: none; droid also takes "pick"
SWITCHES = {"droid": "OPI_V2_DROID_REASONING", "yam_abc": "OPI_V2_YAM_REASONING", "so100_v3": "OPI_V2_SO100_V3_REASONING", "fractal": "OPI_V2_FRACTAL_REASONING"}


# The value "pick" of these: the source gives reasoning on its pick-and-place tasks alone, from labels that were all asked by PICK_ASKED
PICKS, PICK_ASKED = ("droid",), "sensors-16"


def _switch(source: str, env=None) -> str:
    name, words = SWITCHES[source], ("0", "1", "off", "on") + ("pick",) * (source in PICKS)
    x = ((os.environ if env is None else env).get(name) or "0").strip().lower()
    if x not in words:
        raise ValueError(f"{name}={x!r}: use 1{', pick' * (source in PICKS)} or 0")
    return x


def switched_on(source: str, env=None) -> bool:
    return _switch(source, env) not in ("0", "off")


def pick_only(source: str, env=None) -> bool:
    """Do only this source's pick-and-place tasks give reasoning? The others keep their actions and video (reason_articulated.py)."""
    return source in PICKS and _switch(source, env) == "pick"


# Sources whose reasoning is left out by decision; their actions, video and value data stay. hydra and fmb since the final audit, 20261228-0354, which
# passed the five sources that are left: bridge, so100_v1, armnetbench, molmoact_household and molmoact_tabletop (9 to 18% wrong steps, the bar is 20%)
NO_REASONING = {"droid": "reasoning that is left out: 25% of its steps were wrong in the independent read of 27 December (60 of 237), most of them ahead of the video or about another object",
                "yam_molmoact": "reasoning that is left out: about half its steps were wrong in the pilots of 26 and 27 December, most of them about another plate",
                "so100_v2": "reasoning that is left out: 25% of its steps were wrong in two independent reads of 27 December, after every drop rule, two fifths of them in one long chain of many objects each time",
                "so100_v3": "reasoning that is left out: 27% of its steps were wrong in the independent read of 27 December",
                "yam_abc": "reasoning that is left out: 37% of its steps were wrong in the pilot of 27 December (59 of 159), most of them about another object, or with a memory that never catches up",
                "fractal": "reasoning that is left out: 34% of its steps were wrong in the pilot of 27 December on drawers and fridge doors, and none of its labels are by requests that passed (ASKS)",
                "hydra": "reasoning that is left out: 56% of its steps were wrong in the final audit of 28 December (20261228-0354): on its long tasks the label loses its place and does not recover",
                "fmb": "reasoning that is left out: 33% of its steps were wrong in the final audit of 28 December (20261228-0354): it calls the stand where a piece is regripped the final insertion"}
for _s in SWITCHES:
    if switched_on(_s):
        del NO_REASONING[_s]


# Of the NEW_ONLY sources, the rules whose labels count: publish takes the runs that asked by them (reason_more.runs_of), and the loader and the export refuse a table with any other. The sources
# that failed have none, also with their switch on, until a pilot and its relabel pass and the rule is written here. A source that is not named here takes the newest rule alone
ASKS = {"droid": (), "fractal": (), "so100_v1": ("sensors-15",), "so100_v2": (), "so100_v3": (), "yam_abc": (), "yam_molmoact": ()}


def asks_of(source: str) -> tuple[str, ...]:
    """The rules whose labels count for a source of NEW_ONLY."""
    asks = ASKS.get(source, (PICK_ASKED,))
    return tuple(x for x in asks if x == PICK_ASKED) if pick_only(source) else asks


def old_request(source: str, path) -> str | None:
    """Why a source's table gives no reasoning: NO_REASONING, or labels of an older request, where only new ones count. Its `mismatched` episodes still leave the mix."""
    import pyarrow.parquet as pq
    if source in NO_REASONING:
        return NO_REASONING[source]
    asked = (pq.read_schema(path).metadata or {}).get(ASKED)
    if pick_only(source) and asked != PICK_ASKED.encode():
        return f"labels that were not all asked by {PICK_ASKED}, and with {SWITCHES[source]}=pick only those count"
    if source not in NEW_ONLY:
        return None
    if not asked:
        return "labels of an older request, or not written by reason_more.py publish"
    if other := sorted(set(asked.decode().split(",")) - set(asks_of(source))):
        return f"labels of an older request ({', '.join(other)}), and {'only those by ' + ' or '.join(asks_of(source)) if asks_of(source) else 'none'} count for this source"
    return None


DROPPED = "dropped_steps.json"       # beside a reasoning.parquet: {"rules": DROP_RULES, "labels": the table's file_hash, episode: {frame: {"kind", "says"}}} of the task steps whose reasoning the sensors contradict
# One more whenever the steps that reason_sensors.py lists can change, or the texts that load_clean makes (a step goes only while its text has the listed sentence): a list by
# other rules is refused, and has to be written anew. test_reason_audit6.test_drop_rules_are_counted fails when the code of either changes.
DROP_RULES = "drops-8"


def refused(path) -> str | None:
    """Why the DROPPED file beside a label file holds no list: too much of the source goes against the sensors, so none of its reasoning is used."""
    from pathlib import Path
    beside = Path(path).with_name(DROPPED)
    return json.loads(beside.read_text()).get("refused") if beside.exists() else None


def dropped(path) -> dict[int, dict[int, dict]]:
    """The steps of the DROPPED file beside a label file (reason_sensors.py writes it), {} without one. ValueError for a list by other rules than this code's."""
    from pathlib import Path
    if why := refused(path):
        raise ValueError(f"{path}: no list of steps to drop: {why}")
    beside = Path(path).with_name(DROPPED)
    if not beside.exists():
        return {}
    listed = json.loads(beside.read_text())
    if (by := listed.pop("rules", None)) != DROP_RULES:
        raise ValueError(f"{beside} was written by {by or 'older code'}, and this code goes by {DROP_RULES}: {ANEW}")
    if listed.pop("labels", None) != file_hash(path):
        raise ValueError(f"{beside} was written for other labels than {Path(path).name} has now: {ANEW}")
    return {int(e): {int(f): x for f, x in fs.items()} for e, fs in listed.items()}


ANEW = "write it anew (reason_sensors.py --drops), then rebuild the mix cache"


def all_found(count: collections.Counter, path) -> None:
    """ValueError where drop_steps kept steps of a list, since their texts are others now: they would train although the sensors contradict them."""
    if n := count["listed steps with other labels now, kept"]:
        raise ValueError(f"{path}: {n:,} steps of {DROPPED} have other texts now: {ANEW}")


def drop_steps(rows: list[dict], drops: dict[int, dict[int, dict]], count: collections.Counter | None = None) -> list[dict]:
    """The rows (cleaned; any order, kept; the ones given are not changed) without the reasoning of the steps in `drops`. A step is
    its task row and the motion rows up to the next task row, which read its memory and subtask. The task row after it reads the memory
    that the dropped one read, so no text of a dropped step is left. The row before gets `until`, the frame where the gap begins: from there
    to the next row the samples have no reasoning (v2_frames.ReasonView), and their plain draws stay.
    A step goes only while one of its own texts still has the sentence `says`: labels made anew keep theirs. A cleaned table has no rows of the
    steps, and the list beside it has no `says`: there only `until` is set."""
    count, out, gone, by = collections.Counter() if count is None else count, list(rows), set(), collections.defaultdict(list)
    for i, r in enumerate(rows):
        if int(r["episode_index"]) in drops:
            by[int(r["episode_index"])].append(i)
    for e, idx in by.items():
        idx.sort(key=lambda i: int(rows[i]["frame"]))
        want, have = drops[e], {int(rows[i]["frame"]) for i in idx if rows[i]["is_task"]}
        gaps = {f for f, x in want.items() if f not in have and "says" not in x}
        off, memory, before = False, None, None                 # in a dropped step; what the step after it reads; the last row kept
        count["steps without reasoning"] += len(gaps)
        count["listed steps with other labels now, kept"] += sum(f not in have and "says" in x for f, x in want.items())
        for i in idx:
            r, f = rows[i], int(rows[i]["frame"])
            for g in sorted(g for g in gaps if g < f):
                gaps.remove(g)
                if before is not None:
                    out[before] = dict(out[before], until=min(g, out[before].get("until", g)))
            if r["is_task"]:
                was, off = off, f in want and ("says" not in want[f] or any(want[f]["says"] in (r.get(k) or "") for k in ("think", "subtask", "memory_out", "motion")))
                count["listed steps with other labels now, kept"] += f in want and not off
                count["steps without reasoning"] += off
                if off:
                    memory = memory if was else r.get("memory_in")
                    if before is not None and not was:
                        out[before] = dict(out[before], until=f)
                elif was and memory is not None:
                    out[i] = dict(r, memory_in=memory)
            if off:
                gone.add(i)
                count["motion texts that go with them"] += not r["is_task"]
            else:
                before = i
        if gaps and before is not None:
            out[before] = dict(out[before], until=min(gaps))
    return [r for i, r in enumerate(out) if i not in gone]


def unfinished(path) -> set[int]:
    """The episodes of a label file whose last keyframe the labeller saw without the instruction's goal reached (`task_done_at_end`
    false), for the loaders: a demonstration still, but no success for the value expert (v2_frames.build_mix)."""
    import pyarrow.parquet as pq
    t = pq.ParquetFile(path)
    if "task_done_at_end" not in t.schema_arrow.names:
        return set()
    t = t.read(columns=["episode_index", "task_done_at_end"]).to_pydict()
    return {int(e) for e, ok in zip(t["episode_index"], t["task_done_at_end"]) if ok is False}


def own_episodes(rows: list[dict], count: collections.Counter | None = None) -> list[dict]:
    """The rows (any order, kept; the ones given are not changed) with every chain of several episodes cut into its episodes: each
    reads as a chain of one, its plan is its own step, "done" once that is ticked. clean_ends comes after."""
    out, by = list(rows), collections.defaultdict(list)
    for i, r in enumerate(rows):
        if (r.get("chain_len") or 1) > 1:
            by[int(r["episode_index"])].append(i)
    count = collections.Counter() if count is None else count
    for idx in by.values():
        idx.sort(key=lambda i: int(rows[i]["frame"]))
        task = next((rows[i] for i in idx if rows[i]["is_task"]), None)
        steps = [x[1].strip() for x in _BOX.findall((task or {}).get("memory_out") or "")]
        if not steps:
            continue
        own = min(int(rows[idx[0]].get("position") or 0), len(steps) - 1)
        step, first, sub, done = steps[own], True, None, False
        others = [thing(x) for x in steps[own + 1:]]

        def memory(text):
            head, event, rest = _event(text)
            k = iter(range(10_000))
            rest = re.sub(r"^\[[x ]\] .*\n", lambda m: m[0] if next(k) == own else "", rest, flags=re.M)
            ticked = re.search(r"^\[x\] ", rest, re.M) is not None
            event = own_text(event, step, others, ticked) or ("The step is done." if event and ticked else "")
            return head + (event + "\n" if event else "") + rest
        for i in idx:
            r = rows[i]
            new = dict(r, chain_len=1, position=0)
            if r["is_task"]:
                ticks = _BOX.findall(r.get("memory_out") or "")
                done = own < len(ticks) and ticks[own][0] == "x"
                new["memory_in"] = "<memory>\n</memory>" if first else memory(r["memory_in"]) if r.get("memory_in") else r.get("memory_in")
                if r.get("memory_out"):
                    new["memory_out"] = memory(r["memory_out"])
                new["think"] = own_text(r.get("think"), step, others, done) or own_text(r.get("think"), step, [], done) or ("The step is done." if done else f"Next: {step.lower().rstrip('.')}.")
                sub = DONE if done else step.lower().rstrip(".") if _speaks_of(r.get("subtask") or "", others, step) else r.get("subtask")
                new["subtask"], first = sub, False
            if r.get("latest_subtask") and sub:
                new["latest_subtask"] = sub
            if r.get("motion"):
                state, goal, move = _GOAL.fullmatch(r["motion"]).groups()
                if goal is None:
                    new["motion"] = own_text(r["motion"], step, others, done)
                else:
                    state, goal = own_text(state, step, others, done) or own_text(state, step, [], done), own_text(goal, step, others, done)
                    if not _WORDS.search(goal.lower()):
                        goal = (act(r["motion"], step, _names(r.get("memory_out")), r.get("think")) if done else step.lower().rstrip(".")) + "."
                    new["motion"] = f"{state} Goal: {goal[0].lower() + goal[1:]}{move or ''}".strip()
            out[i] = new
            diff = [k for k in ("memory_in", "think", "subtask", "memory_out", "motion", "latest_subtask") if new.get(k) != r.get(k)]
            count["rows cut to their own episode"] += bool(diff)
            count.update(f"{k} cut" for k in diff)
        count["episodes cut from a chain"] += 1
    return out


_LONG_ACT = re.compile(r"(?:^\W*|[,;:]\s*|\b(?:and|then|to|by|start|begin|continue|finish|keep|robot|arm|gripper|\w+ly)\s+)"          # the act itself, not "put the paint brush in the cup" or "place the marker on the drawing"
                       r"(?:(?:draws?|pours?)\b(?!\s+(?:is|was)\b)|(?:drawing|write|writes|writing|sketch\w*|paint(?:s|ing)?|colou?r\s+in|scribbl\w*|trac(?:e|es|ing)|doodl\w*|pouring)\b(?!\s+(?:board|pad|paper|tablet|tool|pen|brush\w*|bottles?|cans?|tubes?|jugs?|pots?|cups?|box|book|set|roller|marker|is|was)\b))", re.I)


def one_long_step(instruction: str | None, plan) -> bool:
    """A drawing or a pouring told as one step of the plan: nothing in the memory says how far it is, and the texts ran ahead of the video (so100_v3 3508, 26 of 32 steps wrong; so100_v2
    5697, with a grasp before the pouring and a place after it)."""
    acts = sum(_LONG_ACT.search(x) is not None for x in plan or ())
    return acts == 1 or len(plan or ()) == 1 and _LONG_ACT.search(instruction or "") is not None


# SO-100 tasks that give no reasoning (audit #6 of 27 December: 44% wrong steps of them in so100_v1 and 71% in so100_v2, against 23% and 14% of the others): to push, sweep or pull a thing over the table,
# to rotate, turn, flip or align one, to work with a tool, and all cloth (reason_cloth: also folding, socks and rags). What the jaws read says next to nothing there. Not "roll of tape", "the flipped cup",
# "with rotation offset", nor a screwdriver or a brush that is only put somewhere. A button, a switch and a drawer stay whatever the verb
# ("push the red button" as "press the button"), and so does what the arm does with itself ("align the gripper with the cube")
_SO100_LEFT = re.compile(r"\b(?:push(?:es|ing)?(?![^.,;|]*\b(?:drawer|door)\b)|sweep(?:s|ing)?|slid(?:e|es|ing)|nudg(?:e|es|ing)|drag(?:s|ging)?|pull(?:s|ing)?(?![^.,;|]*\b(?:drawer|door|open|handle)\b)|rotat(?:e|es|ing)|flip(?:s|ping)?|align(?:s|ing)?|"
                         r"turn(?:s|ing)?(?!\s+(?:\w+\s+){0,3}(?:on|off)\b)|solder(?:s|ing)?|unscrew|wip(?:e|ing)|scrub|stir(?:s|ring)?|scoop(?:s|ing)?|hammering|sawing|(?:by|with|using)\s+(?:the\s+|a\s+)?tool|"
                         r"insert\s+(?:the\s+|a\s+)?screwdriver)\b(?!\s+(?:\w+\s+){0,3}?(?:buttons?|switch(?:es)?|pin|gripper|arm|hand|wrist|jaws|fingers)\b)", re.I)


def so100_left(instruction: str | None, plan) -> bool:
    """Is this SO-100 task, by its instruction or a step of its plan, one that gives no reasoning?"""
    import reason_cloth as cloth
    return any(_SO100_LEFT.search(x or "") or cloth.task(x or "") for x in (instruction, *(plan or ())))


def pick_rows(rows: list[dict], count: collections.Counter | None = None) -> list[dict]:
    """The rows without the episodes of articulated tasks, for a source that is `pick_only`, and for SO-100 without those of one_long_step and so100_left; other rows as they are. An episode goes by
    its instruction, plan or objects."""
    import reason_articulated as art
    if rows and str(rows[0].get("source") or "").startswith("so100"):
        long = {r["episode_index"] for r in rows if one_long_step(r["instruction"], r["plan"])}
        gone = long | {r["episode_index"] for r in rows if so100_left(r["instruction"], r["plan"])}
        if count is not None:
            count["episodes of one long step"] += len(long)
            count["episodes that push, turn, use a tool or handle cloth"] += len(gone - long)
        return [r for r in rows if r["episode_index"] not in gone] if gone else rows
    if not rows or not pick_only(rows[0].get("source")):                         # a table is of one source
        return rows
    gone = {r["episode_index"] for r in rows if art.task(r["instruction"], r["plan"], r["objects"])}
    if count is not None:
        count["episodes of articulated tasks"] += len(gone)
    return [r for r in rows if r["episode_index"] not in gone]


def file_hash(path) -> str:
    """The first 16 hex digits of a label file's SHA-256: a run's checkpoints keep it, and a resume compares (train.settle_labels)."""
    import hashlib
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def load_clean(path, columns, optional=(), count: collections.Counter | None = None, drops: bool = False, grip: bool = False) -> list[dict]:
    """The columns of a reasoning.parquet (the optional ones if it has them) after matching, own_episodes, clean_ends and
    clear_points. drops: also without the steps of the DROPPED file beside it (drop_steps). grip: also without the gripper points of
    listed_grip. Run v2's loader asks for both; v1's reads its labels as before."""
    import pyarrow.parquet as pq
    if drops and (why := refused(path)):
        print(f"reasoning labels: {path}: WARNING none used, the sensors contradict too many ({why}): look at them, then reason_sensors.py --drops --allow-many", flush=True)
        return []
    have, count = pq.read_schema(path).names, collections.Counter() if count is None else count
    keep = [*columns, *(c for c in optional if c in have)]
    needs = (*NEEDS, "source", "episode_index", "frame", *(("source", "plan", "objects") if drops and "source" in have else ()))
    rows = pq.read_table(path, columns=[*keep, *(c for c in needs if c in have and c not in keep)]).to_pylist()
    rows = pick_rows(rows, count) if drops else rows
    if n := count["episodes of articulated tasks"]:
        print(f"reasoning labels: {path}: {n:,} episodes that open, close, press or turn something give no reasoning; their actions and video stay", flush=True)
    if n := count["episodes of one long step"]:
        print(f"reasoning labels: {path}: {n:,} episodes that draw or pour in one step of their plan give no reasoning; their actions and video stay", flush=True)
    if n := count["episodes that push, turn, use a tool or handle cloth"]:
        print(f"reasoning labels: {path}: {n:,} episodes that push, turn, use a tool or handle cloth give no reasoning; their actions and video stay", flush=True)
    rows = clear_points(clean_ends(own_episodes(matching(rows, count), count), count), count, listed_grip(have) if grip else None)
    rows = clear_empty(rows, count) if "source" in have else rows                # not Bridge's own labels
    rows = clear_clear(rows, count) if {"source", "gripper", "episode_index", "frame"} <= set(have) else rows
    if count["episodes dropped"] or count["episodes cut from a chain"]:
        print(f"reasoning labels: {path}: {count['episodes dropped']:,} episodes left out, their instruction does not match their video; "
              f"{count['episodes cut from a chain']:,} episodes of longer chains cut to their own plan step", flush=True)
    if count["rows with an early end"]:
        print(f"reasoning labels: {path}: the task was called over too early in {count['episodes with an early end']:,} of {count['episodes']:,} "
              f"episodes ({count['rows with an early end']:,} of {count['rows']:,} rows): rewritten", flush=True)
    if count["rows with an empty taken out"]:
        print(f"reasoning labels: {path}: \"empty\" taken out of what {count['rows with an empty taken out']:,} rows say of an object", flush=True)
    if count["rows with a clear taken out"]:
        print(f"reasoning labels: {path}: \"the gripper is clear\" put as \"holds nothing\" in {count['rows with a clear taken out']:,} rows after the last release", flush=True)
    if count["rows with a point taken out"]:
        print(f"reasoning labels: {path}: points that their own text contradicts, or of a gripper track that follows something else, taken out of "
              f"{count['rows with a point taken out']:,} rows", flush=True)
    from pathlib import Path
    if drops and "source" in have and not Path(path).with_name(DROPPED).exists():
        print(f"reasoning labels: {path}: WARNING no {DROPPED} beside it, so no step was checked against the sensors: reason_sensors.py --drops", flush=True)
    if drops and (listed := dropped(path)):
        rows = drop_steps(rows, listed, count)
        rows = clear_clear(rows, count) if {"source", "gripper", "episode_index", "frame"} <= set(have) else rows              # the last hold may have left with them: as a second cleaning of the exported copy
        print(f"reasoning labels: {path}: {count['steps without reasoning']:,} steps whose text the sensors contradict give no reasoning "
              f"({count['motion texts that go with them']:,} motion texts go with them); their actions and video stay", flush=True)
        all_found(count, path)
    return [{k: r[k] for k in (*keep, *(("until",) if "until" in r else ()))} for r in rows]


def main():
    """python reason_ends.py <reasoning.parquet> ...: what load_clean changes in each file (nothing is written)."""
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
