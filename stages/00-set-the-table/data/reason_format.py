"""The open-π1 reasoning format (docs/reasoning.md): the text fields, their limits, the reply schema, the
coordinate fill, the validator and the rendering into training text.

The fields follow π1, section 3.5 (memory, task-level reasoning, motion-level reasoning, the effort token):
  <memory>   input: the previous task step's memory; output: the updated memory. It holds one short
             line on what just happened, the plan (open and done steps) and one state line per
             task-relevant object. No coordinates.
  <effort>   low or high: high at the start, at a subtask change and after something unexpected.
  <think>    task-level reasoning: the scene with object points, whether the last subtask worked
             (citing what the image shows), the preconditions, and the choice of the next subtask.
  <subtask>  a short command, no coordinates.
  <motion>   motion-level reasoning: the manipulated object's state and contacts, the goal for the
             next 1-2 seconds, and the gripper's motion in the robot's own frame.

Coordinates. The labelling model never writes numbers. It writes object names in braces, such as
"{spoon}", and "{gripper}" for the robot's gripper. fill() replaces the first mention of each name
in a field with "spoon (512, 300)": the centre of that object's box at that frame on the 0-1000
grid (the format of every grounding question in the project), or the gripper's tracked point.
Later mentions, and names with no trusted box at that frame, become the bare name.

Everything here uses only the Python standard library.
"""
from __future__ import annotations

import re

# ---------- Cadence (docs/reasoning.md, "Cadence") ----------
FPS = 5
TASK_EVERY = 8          # frames between task-level steps: 1.6 s, inside π1's 1-2 s
MOTION_EVERY = 4        # frames between motion-level steps: 0.8 s, our action re-plan interval
LAST_MIN_GAP = 3        # the episode's last frame is a task step if it is at least this far from the previous one
FUTURE = (2, 4, 6, 8, 10)   # gripper path hints: 0.4 ... 2.0 s ahead

# ---------- Limits, in words (a word is about 1.3 Qwen3 tokens; a point adds about 7) ----------
LIMITS = dict(
    think_high=70, think_low=20, subtask=12, motion=45, event=20,
    plan_step=15, objects=6, object_name=4, object_state=10, chain_task=60,
)
TWO_ARM_THINK_LOW = 32  # a low-effort "think" that has two arms to speak of (the words allowed, tolerance included)
TOLERANCE = 1.25        # a field fails only beyond its limit x 1.25; the lengths report counts every overshoot
EFFORTS = ("low", "high")
DONE_SUBTASK = "done"   # the subtask once every plan step is done

# ---------- The reply schema (structured output) ----------
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "chain_task": {"type": "string"},
        "plan": {"type": "array", "items": {"type": "string"}},
        "objects": {"type": "array", "items": {"type": "string"}},
        "episodes": {"type": "array", "items": {
            "type": "object",
            "properties": {"episode": {"type": "integer"}, "instruction_matches_video": {"type": "boolean"},
                           "task_done_at_end": {"type": "boolean"}},
            "required": ["episode", "instruction_matches_video", "task_done_at_end"],
            "additionalProperties": False}},
        "task_steps": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "effort": {"type": "string", "enum": list(EFFORTS)},
                "think": {"type": "string"},
                "subtask": {"type": "string"},
                "memory": {"type": "object", "properties": {
                    "event": {"type": "string"},
                    "done": {"type": "array", "items": {"type": "boolean"}},
                    "objects": {"type": "array", "items": {
                        "type": "object", "properties": {"name": {"type": "string"}, "state": {"type": "string"}},
                        "required": ["name", "state"], "additionalProperties": False}}},
                    "required": ["event", "done", "objects"], "additionalProperties": False}},
            "required": ["id", "effort", "think", "subtask", "memory"], "additionalProperties": False}},
        "motion_steps": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}, "motion": {"type": "string"}},
            "required": ["id", "motion"], "additionalProperties": False}},
    },
    "required": ["chain_task", "plan", "objects", "episodes", "task_steps", "motion_steps"],
    "additionalProperties": False,
}


def step_id(k: int, frame: int) -> str:
    """Keyframe id inside a chain: episode k (1-based) and frame, as in "e2f08"."""
    return f"e{k}f{frame:02d}"


def parse_id(sid: str):
    m = re.fullmatch(r"e(\d+)f(\d+)", sid)
    return (int(m.group(1)), int(m.group(2))) if m else None


def keyframes(L: int):
    """(task frames, motion frames) of an episode of L frames."""
    task = list(range(0, L, TASK_EVERY))
    if L - 1 - task[-1] >= LAST_MIN_GAP:
        task.append(L - 1)
    motion = sorted(set(range(0, L, MOTION_EVERY)) | set(task))
    return task, motion


# ---------- Words and names ----------
_BRACE = re.compile(r"\{([^{}]*)\}")
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def over(n: int, key: str) -> bool:
    return n > int(LIMITS[key] * TOLERANCE + 0.999)


def words(text: str) -> int:
    return len(_WORD.findall(_BRACE.sub(lambda m: m.group(1), text or "")))


def norm_name(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\- ]", " ", name.lower()).split())


def norm_step(text: str) -> str:
    return " ".join(re.sub(r"[^a-z ]", " ", text.lower()).split())


STOP = set("a an the to of in on into onto from with and then it its at by for up down left right side "
           "top bottom front back over under near next".split())


# What the robot does once nothing is left to take: no step of the plan has these words. Allowed as a subtask after the last release (expect["freed"]).
# Only the gripper or the arm goes clear, away or back, or nothing is named: "move the cup back to the shelf" and "lift the clear cup" are work. So is a way back to anything
# but the start, and an end with more work after it ("move away and pick up the cup").
_ARM = r"(?:\s+(?:the|both|its|your))?(?:\s+(?:left|right|open|closed|empty|robot))*\s+(?:grippers?|arms?|hands?|fingers|jaws)"
_REST = r"(?:home|start\w*|rest\w*|neutral|initial|original|ready|safe|idle|default|park\w*|cent(?:er|re)|middle|upright)"
_WORK = r"(?:grasp|grab|pick|take|get|hold(?!\s+(?:still|steady|position))|lift|carry|bring|place|put|drop|push|pull|press|open|close|turn|fold|wipe|pour|reach|move\s+to)"
END = re.compile(rf"(?!.*\bback\s+to\s+(?!(?:(?:the|its|a)\s+)*{_REST}\b))(?!.*\b(?:and|then|to)\s+(?:then\s+)?{_WORK}\b)(?:(?:now|then)\s+)?(?:(?:wait|idle|hold\s+(?:still|steady|position)|stay\s+(?:still|put))\b.*|"
                 rf"(?:stop|pause|rest|retreat|retract|withdraw|return)(?:{_ARM})?(?:\s+(?:from|away|above|upwards?|up|home|briefly)\b.*|\s+(?:back\s+)?to\s+(?:the\s+|its\s+|a\s+)?{_REST}\b.*)?|"
                 rf"(?:move|back|pull|lift|raise|get|go|stay|keep|swing|step)(?:{_ARM})?(?:\s+(?:up|further|slightly|well|and))*\s+(?:clear|away|back|home)(?:\s+(?:of|from|to|and|above|over|up)\b.*)?)\s*$", re.I)


def content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in STOP and len(w) > 2}


# ---------- Validation ----------
ONLY_LONG = "its only fault is too many words"


def digit(text: str, own=()) -> bool:
    """Does a text hold a digit, beside `own`: words ("d4"), and numbers with the word after them ("4 blocks", never right after "frame")?"""
    for n, w in (x.split() for x in own if " " in x):
        text = re.sub(rf"(\bframes?\s+|\bkey ?frames?\s+|[\w.\-])?\b{re.escape(n)}\s+{re.escape(w.removesuffix('s'))}s?\b", lambda m: m[0] if m[1] else " ", text, flags=re.I)
    return any(re.search(r"\d", w) and w.lower() not in own for w in re.findall(r"\w+", text))


def validate(reply: dict, expect: dict) -> list[str]:
    """Every problem with a parsed reply, as short sentences the model can act on (empty = valid).
    expect: {"task_ids": [...], "motion_ids": [...], "episodes": n, "names": [hint names]}, and optionally
    "grippers": the names a text may use for the grippers (default: "gripper"),
    "digits": what a text may use of the instruction's words with a digit ("d4", "4 blocks"; default: none),
    "plan_range": (lo, hi) for a plan of lo..hi steps instead of one per episode, and "ordered": True when
    the steps must be done in plan order (run v2's one-episode chains)."""
    err = []
    own = expect.get("digits") or []

    def only_long(text):
        """Said where a text has no other fault than its length (requests with the sensors' additions: reason_v2.tries_for)."""
        return f"; {ONLY_LONG}: {words(text)}" if "digits" in expect and text.strip() and "{" not in text and not digit(text, own) else ""
    names = [norm_name(n) for n in reply.get("objects", [])]
    grippers = set(expect.get("grippers") or ["gripper"])      # a two-arm robot: "left gripper" and "right gripper"
    known = set(names) | grippers
    for n in names:
        if not n or over(words(n), "object_name") or digit(n, own):
            err.append(f"object name {n!r}: 1-{LIMITS['object_name']} words, no digits{only_long(n)}")
    if len(set(names)) != len(names):
        err.append("the objects list has a name twice")
    if over(words(reply.get("chain_task", "")), "chain_task") or not reply.get("chain_task", "").strip():
        err.append(f"chain_task: 1-{LIMITS['chain_task']} words{only_long(reply.get('chain_task', ''))}")
    plan = reply.get("plan", [])
    if expect.get("plan_range"):
        lo, hi = expect["plan_range"]
        if not lo <= len(plan) <= hi:
            err.append(f"plan: need {lo} to {hi} steps" + ("; merge the smallest neighbouring steps into one"
                                                           if len(plan) > hi else ""))
    elif len(plan) != expect["episodes"]:
        err.append(f"plan: need exactly one step per episode, {expect['episodes']} in all")
    for t in plan:
        if not t.strip() or "{" in t or digit(t, own) or over(words(t), "plan_step"):
            err.append(f"plan step {t!r}: 1-{LIMITS['plan_step']} words, no braces, no digits{only_long(t)}")
    eps = sorted(e.get("episode") for e in reply.get("episodes", []))
    if eps != list(range(1, expect["episodes"] + 1)):
        err.append(f"episodes: need one entry for each of episodes 1..{expect['episodes']}")
    got_t = [s.get("id") for s in reply.get("task_steps", [])]
    got_m = [s.get("id") for s in reply.get("motion_steps", [])]
    if got_t != expect["task_ids"]:
        err.append(f"task_steps: need exactly these ids in this order: {', '.join(expect['task_ids'])}")
    if got_m != expect["motion_ids"]:
        err.append(f"motion_steps: need exactly these ids in this order: {', '.join(expect['motion_ids'])}")

    def check_text(where, text, key):
        limit = LIMITS[key]
        if not text or not text.strip():
            err.append(f"{where}: empty")
            return
        if digit(_BRACE.sub(lambda m: "" if digit(m[1]) else m[1], text), own):               # "4 {blocks}"
            err.append(f"{where}: contains a digit; never write numbers or coordinates")
        if words(text) > TWO_ARM_THINK_LOW if key == "think_low" and expect.get("grippers") else over(words(text), key):
            err.append(f"{where}: {words(text)} words, the limit is {limit}")
        for m in _BRACE.findall(text):
            if norm_name(m) not in known:
                err.append(f"{where}: {{{m}}} is not in the objects list")

    prev_done, older_done, first, out_of_order = None, None, True, []
    for s in reply.get("task_steps", []):
        sid = s.get("id")
        eff = s.get("effort")
        if first and eff != "high":
            err.append(f"{sid}: the first task step needs effort high")
        first = False
        check_text(f"{sid} think", s.get("think", ""), "think_high" if eff == "high" else "think_low")
        sub = s.get("subtask", "")
        # A subtask copied from the plan (normalise does this) may be as long as a plan step.
        longest = "plan_step" if norm_step(sub) in [norm_step(t) for t in plan] else "subtask"
        if "{" in sub or digit(sub, own) or not sub.strip() or over(words(sub), longest):
            err.append(f"{sid} subtask: 1-{LIMITS['subtask']} words, no braces, no digits{only_long(sub)}")
        mem = s.get("memory", {})
        ev = mem.get("event", "")
        if "{" in ev or digit(ev, own) or over(words(ev), "event"):
            err.append(f"{sid} memory event: at most {LIMITS['event']} words, no braces, no digits{only_long(ev)}")
        done = mem.get("done", [])
        if len(done) != len(plan) or not all(isinstance(d, bool) for d in done):
            err.append(f"{sid} memory done: need one true or false for each of the {len(plan)} plan steps")
            done = (list(done) + [False] * len(plan))[:len(plan)]
        elif expect.get("ordered") and any(d and not all(done[:i]) for i, d in enumerate(done)):
            out_of_order.append(sid)
        objs = mem.get("objects", [])
        if len(objs) > LIMITS["objects"]:
            err.append(f"{sid} memory objects: at most {LIMITS['objects']} lines")
        for o in objs:
            if norm_name(o.get("name", "")) not in known - grippers:
                err.append(f"{sid} memory object {o.get('name')!r} is not in the objects list")
            st = o.get("state", "")
            if not st.strip() or "{" in st or digit(st, own) or over(words(st), "object_state"):
                err.append(f"{sid} memory state of {o.get('name')!r}: 1-{LIMITS['object_state']} words, no braces, no digits{only_long(st)}")
        # Done steps stay done.
        # A step finished at this or the previous task step may still get its last move (release, back away),
        # and the arm may retract or stop at the end of an episode.
        just_done = [t for i, t in enumerate(plan) if done[i] and (older_done is None or not older_done[i])]
        if prev_done is not None:
            for i, (was, now) in enumerate(zip(prev_done, done)):
                if was and not now:
                    err.append(f"{sid}: plan step {i + 1} was done and is open again")
        older_done, prev_done = prev_done, done
        # The subtask belongs to an open plan step, or is "done" when every step is done.
        open_steps = [t for t, d in zip(plan, done) if not d] + just_done
        s_norm = norm_step(sub)
        if any(not d for d in done):
            freed = sid in (expect.get("freed") or ())
            if s_norm == DONE_SUBTASK or not (freed and END.match(s_norm) or any(content_words(sub) & content_words(t) for t in open_steps)
                                              or s_norm.split()[:1] in (["release"], ["retreat"], ["return"], ["retract"], ["withdraw"], ["stop"])
                                              or s_norm.startswith(("move away", "back away", "open the gripper"))):
                err.append(f"{sid}: the subtask {sub!r} shares no object or verb with any open plan step" + (
                    "; the last release is behind this step, so say what the gripper does now (\"move clear of the bin\", \"wait\") and never name an earlier step again" if freed else ""))
        elif s_norm != DONE_SUBTASK:
            err.append(f"{sid}: every plan step is done, so the subtask must be {DONE_SUBTASK!r}")
    if out_of_order:
        err.append(f"memory done at {', '.join(out_of_order[:3])}" + (f" and {len(out_of_order) - 3} more task steps"
                   if len(out_of_order) > 3 else "") + ": the plan steps must be done in plan order (a step is true "
                   "only when every earlier step is true). If the video does a later step first, reorder the plan "
                   "so its steps follow the order the video shows, and tick them off in that order")
    for s in reply.get("motion_steps", []):
        check_text(f"{s.get('id')} motion", s.get("motion", ""), "motion")
    return err


def other_number(name: str, listed: set) -> str | None:
    """The listed object that differs from `name` only by a plural s ("fake fruit" of "fake fruits")."""
    return next((x for x in (name + "s", name + "es", name.removesuffix("s"), name.removesuffix("es")) if x != name and x in listed), None)


def fix_number(reply: dict) -> list[str]:
    """One of several listed objects ("{fake fruit}" with "fake fruits" in the list) is no unknown object: a text
    keeps the words without the braces, a memory line gets the listed name."""
    listed, fixes = {norm_name(n) for n in reply.get("objects") or []}, []

    def plain_word(m):
        n = norm_name(m.group(1))
        if n in listed or not other_number(n, listed):
            return m.group(0)
        fixes.append(f"{m.group(0)} -> no braces")
        return m.group(1)

    for steps, key in (("task_steps", "think"), ("motion_steps", "motion")):
        for s in reply.get(steps) or []:
            if isinstance(s.get(key), str):
                s[key] = _BRACE.sub(plain_word, s[key])
    for s in reply.get("task_steps") or []:
        for o in (s.get("memory") or {}).get("objects") or []:
            n = norm_name(str(o.get("name", "")))
            if n not in listed and (to := other_number(n, listed)):
                fixes.append(f"{s.get('id')}: memory object {n!r} -> {to!r}")
                o["name"] = to
    return fixes


def normalise(reply: dict, later_episodes: bool = True) -> list[str]:
    """Fix, in place, the slips that have one right answer, and return what changed: a "done" list
    that stops before the plan steps of later episodes gets false for each of them (the plan has one
    step per episode, so they have not begun); "done" while a plan step is still open becomes the
    first open step; any other subtask once every step is done becomes "done". later_episodes=False
    (run v2, one episode with a plan of several steps) skips the first fix. Names first: fix_number."""
    fixes = fix_number(reply)
    plan = reply.get("plan") or []
    for s in reply.get("task_steps", []):
        done = (s.get("memory") or {}).get("done")
        episode = re.match(r"e(\d+)f", str(s.get("id")))
        if later_episodes and isinstance(done, list) and episode and int(episode[1]) <= len(done) < len(plan):
            done.extend([False] * (len(plan) - len(done)))
            fixes.append(f"{s.get('id')}: later episodes' plan steps -> not done")
        if not isinstance(done, list) or len(done) != len(plan) or not plan:
            continue
        sub = norm_step(s.get("subtask", ""))
        open_steps = [t for t, d in zip(plan, done) if not d]
        if sub == DONE_SUBTASK and open_steps:
            s["subtask"] = open_steps[0].strip().lower()
            fixes.append(f"{s.get('id')}: 'done' with open steps -> the next open step")
        elif not open_steps and sub != DONE_SUBTASK:
            s["subtask"] = DONE_SUBTASK
            fixes.append(f"{s.get('id')}: every step done -> 'done'")
    return fixes


# ---------- Coordinates ----------
def point_text(p) -> str:
    return f"({int(p[0])}, {int(p[1])})"


def fill(text: str, points: dict, stats: dict | None = None):
    """Replace {name} with "name (x, y)" at its first mention, using points[name] (0-1000 grid) and
    points["gripper"]; later mentions and unknown points become the bare name. Returns (text,
    [(name, point or None)]) and counts each mention's source in stats if given (points values are
    (x, y, source))."""
    seen, used = set(), []

    def sub(m):
        name = norm_name(m.group(1))
        shown = "gripper" if name == "gripper" else name
        if name in seen:
            return shown
        seen.add(name)
        p = points.get(name)
        if stats is not None:
            stats[p[2] if p else "dropped"] = stats.get(p[2] if p else "dropped", 0) + 1
        used.append((name, (p[0], p[1]) if p else None))
        if not p:
            return shown
        return f"{shown} {point_text(p)}"

    return _BRACE.sub(sub, text), used


def plain(text: str) -> str:
    """The text with braces removed and no coordinates (for the memory and the subtask)."""
    return _BRACE.sub(lambda m: norm_name(m.group(1)), text)


# ---------- Rendering into training text ----------
def expand_memory(reply: dict, mem: dict | None) -> dict | None:
    """A step's memory with the chain's plan written out: {event, plan: [{step, done}], objects}."""
    if mem is None:
        return None
    done = (list(mem.get("done", [])) + [False] * len(reply["plan"]))[:len(reply["plan"])]
    return dict(event=mem.get("event", ""), plan=[dict(step=t, done=bool(d)) for t, d in zip(reply["plan"], done)],
                objects=mem.get("objects", []))


def render_memory(mem: dict | None) -> str:
    """<memory> ... </memory>; an empty memory at the start of a chain."""
    if not mem:
        return "<memory>\n</memory>"
    lines = [mem["event"].strip()] if mem.get("event", "").strip() else []
    lines.append("<plan>")
    lines += [f"[{'x' if p['done'] else ' '}] {p['step'].strip()}" for p in mem["plan"]]
    lines.append("</plan>")
    lines += [f"{norm_name(o['name'])}: {o['state'].strip()}" for o in mem["objects"]]
    return "<memory>\n" + "\n".join(lines) + "\n</memory>"


def render_task_step(effort: str, think: str, subtask: str, memory_out: dict) -> str:
    return (f"<effort>{effort}</effort>\n<think>{think}</think>\n<subtask>{subtask.strip().lower()}</subtask>\n"
            + render_memory(memory_out))


def render_motion(motion: str) -> str:
    return f"<motion>{motion}</motion>"
