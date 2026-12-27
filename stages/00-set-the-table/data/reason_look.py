"""Short questions about a chain that the labeller answers before the labels (reason_v2.py label --ask sensors), each from a few pictures alone.

  end    SO-100: does the instruction fit what the video shows? Some recordings carry another task's (the audit of 26 December: 2 of 6 chains of
         so100_v2). SEEN: what was moved and where it ended, by the pictures and without the instruction; with it in the request the labeller "saw" the
         block on the paper that lies in the cup (so100_v2 3901). FITS: by that text alone, does something else in view fit the instruction better, or
         did a person take the object? WHICH: if so, the pictures again, with both answers to choose from. All of it twice, about the same object in
         the same place (agree), and the chain gets no labels; `build` lists it in mismatched.json, which the loaders read: its actions, video and value samples go too
         (reason_ends.mismatched). So a doubt keeps the episode.
         Chess is left out before any question (unread): asked which piece went from where to where, the labeller was sure of 16 answers on 8 episodes, gave
         other squares when it was not told the instruction, and passed so100_v3 947, a rook moved along the first row for "white pawn to d4". These episodes get no
         labels; their actions and video stay, but for those that a person found to be another task's (FOUND).
  alike  yam_molmoact: the objects of the first picture that are there more than once, counted and named one by one. The request gives the names,
         and check() lets no text call one of them by the bare kind ("the plate" of three plates).

The answers are kept in attempts.jsonl (type "look"), so a restart asks nothing again.
"""
from __future__ import annotations

import re

TRIES = 3                  # for an answer that is no answer
MOST = 6                   # so many of a kind get a name each
# Episodes that a person found to be no showing of their instruction, by the frames, with that instruction (the audits of 26 and 27 December): their reasoning, actions, video and value samples stay out
# of the mix, whatever is published (reason_ends.mismatched). so100_v3 7512: the cube is put in; droid 7371: its other instruction is "remove the glass lid", and the lid comes off;
# fractal: 30995's bottle falls beside the counter; 46961 ends with the bag in the gripper above the table; 75948 and 84412 let go on the table again; 81825 ends on its way with the jaws shut.
# None of the four has anything in the bottom drawer at the end.
FOUND = {"so100_v3-947": "move white pawn to d4", "so100_v3-7512": "move the robotic arm towards the blue cube, grasp it securely, and lift it out of the box",
         "droid-7371": "put the lid on the pot", "droid-29396": "pick the cup on the right, place it inside the one in the middle then place them both in the cup on the left", "droid-71947": "hang the shirt",
         "fractal-30995": "place blue plastic bottle into bottom drawer", "fractal-46961": "place blue chip bag into bottom drawer", "fractal-75948": "place water bottle into bottom drawer",
         "fractal-81825": "place rxbar blueberry into bottom drawer", "fractal-84412": "place pepsi can into bottom drawer"}
_CHESS = re.compile(r"\b(?:chess\w*|pawns?|rooks?|knights?|bishops?|queens?|kings?)\b", re.I)
LAST_WRIST = 3             # the last keyframes, which show where the object ends, also from the gripper's camera

SEEN = """You see pictures of one robot episode in time order, from the first to the last. The robot is a small arm with a two-finger gripper. Nobody tells you what it was asked to do: say only what the pictures show. The robot's own arm, fingers and cables, whatever their colour, are not objects. Look closely at the last pictures: what is the object in, on or beside there?
Reply with one JSON object only: {"moved": [{"object": "<an object that the robot moved, with its colour>", "how": "<grasped and carried | pushed | turned>", "end": "<where that object is in the last picture: what it is in, on or beside, or that a person holds it>"}], "in_view": ["<every other object, container, sheet or mark on the table>"]}
"moved" has one entry for every object that was moved, in order, and is empty if nothing moved."""
SHUT = "The gripper stayed shut from the first picture to the last, so it picked nothing up: it pushed or turned an object, used a tool that sat in it from the start, or moved nothing."
FITS = """Someone watched a robot episode without knowing its instruction, and wrote down what they saw. Some recordings carry the instruction of another episode. Compare the two.
The watcher often uses another word for the same thing: a cloth for a sock, a ball for a toy peach, a basket, tray, bowl or plate for a bin, box or container, a sheet for paper, an outline for a silhouette, on for in. How the object was moved does not matter, only which one and where it ended.
Reply with one JSON object only: {"better_object": "<a thing that the watcher saw and that was not moved, if it really is the object that the instruction wants moved, and nothing that was moved can be it; else none>", "better_place": "<a thing that the watcher saw, if it really is the place that the instruction names, and no moved object ended there or in anything that can be it; else none>", "person": <true if a person ended up with the object and the instruction does not ask for that, else false>, "reached": <true if the instruction's goal seems reached, else false>}
A strawberry is not a peach, and a cube is not a ball: such a thing is no better object. If several objects were moved, one of them that fits is enough."""
WHICH = """You see pictures of one robot episode in time order. The robot is a small arm with a two-finger gripper. Look closely at them, above all at the last ones, and answer the question at the end.
Reply with one JSON object only: {"look": "<at most 20 words on what the pictures show about it>", "answer": "<A | B | unclear>"}"""
_AFTER = "in|into|on|onto|to|from|off|of|at|by|with|and|or|is|are|was|has|over|under|above|near|next|beside|behind|inside|between|toward|towards|aside|away|up|down|back|again|then|while|so|which|that|now|still|using|against|across|along|left|right|clear|upright"
ALIKE = """You see the first picture of a robot episode, looking down on a table with two robot arms, and its instruction. Which things on the table are there more than once? Look only at things that the task may be about, and count each kind one by one.
Reply with one JSON object only: {"kinds": [{"kind": "<singular noun>", "count": <n>, "names": ["<a name for each one>"]}]}
Only kinds with two or more separate objects; an empty list if there are none. A cable with two ends or a coiled cable is one object. Never list the robot, its arms, grippers, cameras or cables. Every name has two to four words, no digits, ends in the kind's noun, and fits one object only: the colour where that is enough ("yellow plate"), the colour and the place in this picture where the colour is not ("left blue plate", "right blue plate"). For a kind with more than six, give an empty list of names."""


SHARE, FEW = 0.05, 100     # more of a source's episodes than this with another task's instruction, once so many were looked at: a person looks first
_COLOURS = frozenset("red orange yellow green blue purple pink brown beige black white gray grey silver gold teal cyan dark light small large big little".split())
_BLOCKS = frozenset("block cube square brick rectangle box".split())       # one thing in the labeller's words (so100_v2 3901: "blue square", then "blue block")
_PERSON = re.compile(r"\b(?:person|hand|human|someone)", re.I)


def reason(seen: dict, y: dict, instruction: str = "") -> str | None:
    """Why the instruction is about something else, by an answer to FITS: "person", "place" or "object"; None: it is not. A better thing that is the moved
    object, or the place where one ended, is none, and nothing is said of an end that was not seen, nor where the goal seems reached. Of a task with several
    parts perhaps only the first was done: there "object" and "place" count only where no moved object is one that the instruction names."""
    from reason_format import content_words
    named = lambda x: bare(x) not in ("", "none", "nothing", "no", "null", "unknown")
    moved = [m for m in seen["moved"] if named(m["object"])]
    used = lambda x, k: any(content_words(x) <= content_words(m[k]) for m in moved)
    if not moved or y["reached"]:
        return None
    if y["person"] and any(_PERSON.search(m["end"]) for m in moved):
        return "person"
    if several(instruction) and any((content_words(m["object"]) - _COLOURS) & content_words(instruction) for m in moved):
        return None
    if named(y["better_place"]) and all(named(m["end"]) for m in moved) and not used(y["better_place"], "end"):
        return "place"
    return "object" if named(y["better_object"]) and not used(y["better_object"], "object") else None


_SAME = frozenset("it them this that these those in into on onto to from at by with under over above near next beside inside through against toward towards closer back away off out up down again".split())


def several(instruction: str) -> bool:
    """Does the instruction name work on more than one object ("put the block in the cup, then put the marker on the paper")? "Grasp the block and put it in the box" is
    work on one."""
    from reason_format import content_words
    parts = [x.split() for x in re.split(r"[,;.]|\b(?:and|then|after that|next|finally|repeat)\b", (instruction or "").lower()) if x.strip()]
    if re.search(r"\brepeat\b|\b(?:all|each|every|both|two|three|four|five|six)\b", instruction or "", re.I):
        return True
    first = content_words(" ".join(parts[0])) if parts else set()
    own = lambda p: next((k for k, w in enumerate(p[1:], 1) if w not in ("up", "down", "over")), None)
    return any((k := own(p)) is not None and p[k] not in _SAME and not content_words(" ".join(p[k:k + 4])) & first for p in parts[1:])


def agree(one: tuple, two: tuple) -> bool:
    """Do two looks (seen, y, why) say the same: the same reason, the same object, which ended in the same place, and the same better one?"""
    from reason_format import content_words
    (sa, a, wa), (sb, b, wb) = one, two
    ma, mb = sa["moved"][-1], sb["moved"][-1]
    kind = lambda x: content_words(x) - _COLOURS or content_words(x)
    thing = lambda x: kind(x) | ({"block"} if kind(x) & _BLOCKS else set())
    if wa != wb or not thing(ma["object"]) & thing(mb["object"]):
        return False
    if not (kind(ma["end"]) & kind(mb["end"]) or _PERSON.search(ma["end"]) and _PERSON.search(mb["end"])):
        return False
    return wa == "person" or bool(kind(a[f"better_{wa}"]) & kind(b[f"better_{wa}"]))


def question(seen: dict, y: dict, why: str) -> str:
    """WHICH's question: A is what the watcher saw, B what the instruction wants."""
    m = seen["moved"][-1]
    if why == "object":
        return f"Which object did the robot move? A: the {m['object']}, and not the {y['better_object']}. B: the {y['better_object']}."
    place = y["better_place"] if bare(y["better_place"]) not in ("", "none") else "the table"
    return f"Where is the {m['object']} at the end? A: {m['end']}. B: in, on or touching this: {place}."


def _text(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def valid(step: str, y) -> bool:
    if not isinstance(y, dict):
        return False
    if step == "seen":
        return isinstance(y.get("in_view"), list) and isinstance(y.get("moved"), list) and all(isinstance(m, dict) and all(_text(m.get(k)) for k in ("object", "how", "end")) for m in y["moved"])
    if step == "fits":
        return all(isinstance(y.get(k), str) for k in ("better_object", "better_place")) and all(isinstance(y.get(k), bool) for k in ("person", "reached"))
    if step == "which":
        return y.get("answer") in ("A", "B", "unclear")
    return isinstance(y.get("kinds"), list) and all(isinstance(k, dict) and _text(k.get("kind")) and isinstance(k.get("names"), list) for k in y["kinds"])


def pictures(V, krs: list[dict], frames, wrist: dict, first_only: bool) -> list[dict]:
    """The main camera at the task keyframes; at the last ones the wrist view too."""
    tasks = [r for r in sorted(krs, key=lambda r: r["frame"]) if r["is_task"]]
    if first_only:
        return [V.picture(frames, tasks[0]["shard"], tasks[0]["image_offset"], tasks[0]["image_size"])]
    out = []
    for k, r in enumerate(tasks, 1):
        out += [{"type": "text", "text": f"picture {k} of {len(tasks)}" + (", the last one" if k == len(tasks) else "")}, V.picture(frames, r["shard"], r["image_offset"], r["image_size"])]
        if k > len(tasks) - LAST_WRIST and r.get("wrist_size", 0) > 0:
            out += [{"type": "text", "text": "the same moment from the camera on the gripper"}, V.picture(wrist["wrist"], r["shard"], r["wrist_offset"], r["wrist_size"])]
    return out


def ask(V, look: str, krs: list[dict], frames, wrist: dict, kept: list[dict], send, note) -> dict | None:
    """The chain's answer: {"verdict": ...} or {"kinds": [...]}, {} where the labeller gives none; None: no reply at all. kept: its look records so far.
    send(messages, temperature) -> the reply's text, or None. note(record) keeps one."""
    told = f"The instruction: \"{krs[0]['instruction']}\""

    def one(step, system, content, k):
        got = next((a["reply"] for a in kept if a["step"] == step and a["k"] == k and a["reply"] is not None), None)
        for _ in range(TRIES - sum(a["step"] == step and a["k"] == k for a in kept) if got is None else 0):
            text = send([{"role": "system", "content": system}, {"role": "user", "content": content}], 0.2 if k == 0 else 0.7)
            if text is None:
                return None
            try:
                y = V.parse_reply(text)
            except ValueError:
                y = None
            got = y if valid(step, y) else None
            note(dict(step=step, k=k, raw=text, reply=got))
            if got is not None:
                break
        return got or {}
    if look == "alike":
        return one("alike", ALIKE, [{"type": "text", "text": told}, *pictures(V, krs, frames, wrist, True)], 0)
    if done := next((a["reply"] for a in kept if a["step"] == "verdict"), None):
        return done
    shut, all_, why = [{"type": "text", "text": SHUT}] if krs[-1].get("unheld") == "start" else [], pictures(V, krs, frames, wrist, False), []

    def end(verdict, **more):
        note(dict(step="verdict", k=0, raw="", reply=dict(verdict=verdict, **more)))
        return dict(verdict=verdict)
    for k in (0, 1):                             # another task: only if a second look says so too, for the same reason
        seen = one("seen", SEEN, all_ + shut, k)
        if not seen:
            return seen
        saw = "; ".join(f"{m['object']} ({m['how']}), at the end: {m['end']}" for m in seen["moved"]) or "nothing"
        y = one("fits", FITS, f"{told}\nWhat the watcher saw: moved: {saw}. Also in view: {', '.join(map(str, seen['in_view'])) or 'nothing else'}.", k)
        if not y:
            return y
        if (now := reason(seen, y, krs[0]["instruction"])) is None:
            return end("same" if y["reached"] else "unfinished")
        got = one("which", WHICH, all_ + [{"type": "text", "text": question(seen, y, now)}], k)
        if not got:
            return got
        if got["answer"] != "A":
            return end("doubt")
        why.append((seen, y, now))
    return end("other", why=now) if agree(*why) else end("doubt")


def unread(instruction: str) -> bool:
    """Does the task need the labeller to tell chess pieces apart?"""
    return bool(_CHESS.search(instruction or ""))


def looked(attempts: list[dict]) -> set[str]:
    """The chains whose instruction was compared with their video."""
    return {a["chain_id"] for a in attempts if a["type"] == "look" and a["step"] == "verdict"}


def too_many(gone, seen) -> str | None:
    """Why the list of such episodes, which takes their actions and video too, is not to be used unasked."""
    return f"{len(gone)} of {len(seen)} episodes looked at carry another task's instruction, more than {SHARE:.0%}: look at their frames, then add --allow-many" if len(seen) >= FEW and len(gone) > SHARE * len(seen) else None


def mismatched(attempts: list[dict], source: str = "") -> set[str]:
    """The chains whose instruction is another task's; with a source, also those of it that a person found."""
    return {c for c in FOUND if c.rsplit("-", 1)[0] == source} | {a["chain_id"] for a in attempts if a["type"] == "look" and a["step"] == "verdict" and a["reply"]["verdict"] == "other"}


def bare(kind: str) -> str:
    return re.sub(r"[^a-z ]", " ", kind.lower()).strip()


def alike_line(kinds: list[dict]) -> str | None:
    """The request's line about them, for its header."""
    out = []
    for k in kinds:
        names, kind = [bare(x) for x in k["names"] if _text(x)], bare(k["kind"])
        n = k.get("count") if isinstance(k.get("count"), int) else len(names)
        if n < 2 or not kind:
            continue
        out.append(f"{kind}: " + (", ".join(f"\"{x}\"" for x in names) if len(set(names)) == n <= MOST else "many; give each one that the robot touches a name of its own, by its colour, its letter or its place "
                                                                                                     "in the first picture"))
    return out and ("At the first keyframe a first look found these objects more than once. " + "; ".join(out) + ". Check this in the picture. Every one of them that the robot touches needs a name of its own in "
                    "\"objects\", and keeps that name in every field and at every step, also after it has moved. Never write only the kind (\"the plate\"). Follow each one on its own: which gripper takes it, and where "
                    "it ends. Say how many are done only by naming them.") or None


def alike_errors(reply: dict, kinds: list[dict]) -> list[str]:
    """Where a reply calls one of several like objects by the bare kind."""
    err = []
    for kind in {bare(k["kind"]) for k in kinds if (k.get("count") if isinstance(k.get("count"), int) else len(k["names"])) >= 2} - {""}:
        why = f"there are several like it at the first keyframe, so \"{kind}\" alone does not say which one: use its own name (colour, place at the start, letter)"
        if kind in {bare(str(n)) for n in reply.get("objects") or []}:
            err.append(f"objects: {kind!r}: {why}")
        # "the plate rack" is another thing: after the kind comes the end, a mark or a small word
        one = re.compile(rf"\b(?:the|a|an|this|that|another|one)\s+{re.escape(kind)}\b(?=\s*(?:$|[^\w\s]|(?:{_AFTER})\b))", re.I)
        for where, text in [("plan step", x) for x in reply.get("plan") or []] + [(f"{s.get('id')} subtask", s.get("subtask")) for s in reply.get("task_steps") or []]:
            if isinstance(text, str) and one.search(text):
                err.append(f"{where} {text!r}: {why}")
    return err
