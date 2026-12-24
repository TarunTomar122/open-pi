# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx==0.28.1"]
# ///
"""Paraphrases of the Google robot instructions (Fractal / RT-1 and BC-Z) for v2's loader.

    uv run paraphrase.py gen      ask the model for candidates, until every instruction has enough valid ones
    uv run paraphrase.py judge    a second pass: the model flags candidates that change the task
    uv run paraphrase.py build    google_paraphrases.json from the valid, unflagged candidates
    uv run paraphrase.py vocab    words the rules reject, by kind of task (to tune the word lists)
    uv run paraphrase.py sample   30 random originals with their paraphrases, for a check by hand

instructions.json holds the distinct strings of both v2 stores ({source: {string: episodes}}), byte for
byte. Every reply is appended to work/candidates.jsonl or work/judge.jsonl, so a stopped run resumes
where it left off. The endpoint and key are read at run time (OPI_LLM_BASE_URL and OPI_LLM_KEY, or the
elm_base_url and elm_key files of the open-pi config folder) and are never printed.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
OUT = HERE / "google_paraphrases.json"
CFG = Path.home() / ".config" / "open-pi"
MODEL = "Qwen/Qwen3.5-397B-A17B-FP8"
WANT = 10           # paraphrases kept per instruction
ASK = 14            # candidates asked for per instruction and call
BATCH = 4           # instructions per call
MAX_ROUNDS = 4

# ---------- What an instruction says ----------
# Every object of the 682 instructions, with the other names a paraphrase may use for it.
BRANDS = {"coke": "coke", "pepsi": "pepsi", "7up": "7up", "redbull": "red ?bull"}
OBJECTS = {f"{b} can": rf"{r} can|can of {r}" for b, r in BRANDS.items()}
OBJECTS |= {f"{c} chip bag": rf"{c} chips? bag|{c} bag of chips" for c in ("blue", "brown")}
OBJECTS |= {
    "green jalapeno chip bag": r"green jalapeno chips? bag|green bag of jalapeno chips",
    "green rice chip bag": r"green rice chips? bag|green bag of rice chips",
    "rxbar blueberry": r"rxbar blueberry|blueberry rxbar",
    "rxbar chocolate": r"rxbar chocolate|chocolate rxbar",
    "blue plastic bottle": r"blue plastic bottle",
    "blue water bottle": r"blue water bottle",
    "water bottle": r"water bottle|bottle of water",
    "table surface": r"table surface|surface of the table|tabletop|table top|table",
    "counter": r"counter ?top|counter",
}
for _p in ("top", "middle", "bottom"):
    _w = {"top": "top|topmost|uppermost", "middle": "middle|center|central", "bottom": "bottom|bottommost|lowest"}[_p]
    OBJECTS[f"{_p} drawer"] = rf"(?:{_w}) drawer|drawer (?:at|on) the {_p}"
    OBJECTS[f"{_p} shelf of fridge"] = (rf"(?:{_w}) shelf (?:of|in|inside) (?:the )?(?:fridge|refrigerator)|"
                                       rf"(?:fridge|refrigerator)(?:'s)? (?:{_w}) shelf|(?:{_w}) (?:fridge|refrigerator) shelf")
for _p in ("left", "right"):
    OBJECTS[f"{_p} fridge door"] = (rf"{_p}(?:-hand)? (?:fridge|refrigerator) door|{_p}(?:-hand)? door (?:of|on) (?:the )?(?:fridge|refrigerator)|"
                                   rf"(?:fridge|refrigerator)(?:'s)? {_p}(?:-hand)? door")
for _o in ("green can", "orange can", "paper bowl", "white bowl", "purple bowl", "red bowl", "ceramic bowl", "ceramic cup",
           "metal cup", "paper cup", "plastic cup", "white sponge", "apple", "orange", "banana", "sponge", "bottle", "eraser",
           "pepper", "brush", "fork", "grapes", "towel", "tray", "bowls", "cups", "arm"):
    OBJECTS[_o] = _o
OBJECTS["arm"] = r"robot arm|robotic arm|arm"
_ORDER = sorted(OBJECTS, key=lambda o: -len(o))
_ALL = re.compile(r"\b(?:" + "|".join(f"(?P<o{i}>{OBJECTS[o]})" for i, o in enumerate(_ORDER)) + r")\b")


def mask(text: str) -> tuple[str, list[str]]:
    """The text with every object replaced by @0, @1, ..., and the objects in order."""
    found = []

    def sub(m):
        found.append(_ORDER[int(m.lastgroup[1:])])
        return f"@{len(found) - 1}"
    return _ALL.sub(sub, text), found


def clean(text: str) -> str:
    """As the stores' normalise_instruction: lower case, single spaces, no full stop."""
    text = text.replace("’", "'").replace("jalapeño", "jalapeno").replace("jalapeño", "jalapeno")
    return " ".join(text.split()).lower().rstrip(".!").strip()


def parse(original: str) -> dict:
    """The kind of task, the objects and which of them is the goal, tool or start place."""
    t = original.rstrip("'").replace("can can", "can")      # two slips in the stored text
    m, objs = mask(t)
    m = re.sub(r"\bthe ", "", m)
    for pat, kind, roles in KINDS:
        if re.fullmatch(pat, m):
            return dict(kind=kind, objects=objs, roles=dict(zip(roles, objs)), text=t)
    raise SystemExit(f"no rule for: {original!r} ({m})")


KINDS = [
    (r"open @0", "open", ["x"]), (r"close @0", "close", ["x"]),
    (r"knock @0 over", "knock", ["x"]), (r"move @0 near @1", "near", ["x", "near"]),
    (r"pick @0 from @1 and place on @2", "pick_place", ["x", "from", "on"]),
    (r"pick @0 from @1", "pick_from", ["x", "from"]), (r"pick (?:up )?@0", "pick", ["x"]),
    (r"(?:place|stand) @0 upright", "upright", ["x"]),
    (r"place @0 into @1", "into", ["x", "in"]),
    (r"place @0 in @1", "into", ["x", "in"]), (r"place @0 on @1", "onto", ["x", "on"]),
    (r"place @0 over @1", "over", ["x", "over"]),
    (r"drag @0 in a circle", "circle", ["x"]), (r"move @0 in a circular motion", "circle", ["x"]),
    (r"(?:drag|push) @0 across table", "across", ["x", "across"]),
    (r"(?:drag|push) @0 across @1", "across", ["x", "across"]),
    (r"stack @0 into @1", "stack_in", ["x", "in"]), (r"stack @0 on top of each other", "stack", ["x"]),
    (r"wipe @0 with @1", "wipe", ["x", "with"]), (r"wipe @0 on @1", "rub", ["x", "on"]),
]

# ---------- The rules ----------
# Prepositions that must stand right before the object in each role (and before no other object).
ON = "on|onto|on top of|atop|upon"
PREP = {
    "near": "near|nearby|next to|beside|close to|closer to|by|alongside|adjacent to|to the side of",
    "from": "from|out of|off|off of|inside|in|on",
    "in": "in|into|inside|inside of|within|on|onto",
    "on": ON + "|to", "over": "over|above|on top of|onto|over the top of",
    "with": "with|using|use|by using|take|grab|run|pass|rub|swipe|wipe",
    "across": "across|along|over|on",
}
PREP_IN = "in|into|inside|inside of|within"
GOALS = {"near", "from", "on", "in", "over", "across"}
COMMON = "the a an and then it to of on in at up now".split()
_PUT = "place put set position lay rest deposit".split()
_TAKE = "pick grab take lift grasp get remove retrieve collect".split()
# Every other word a paraphrase may use, by kind of task. Verbs that name a motion the video may not show
# (drag, nudge, push, drop, ...) are left out unless the instruction itself is about one. Anything else is a rejection, so no new object
# and no new goal can slip in.
WORDS = {k: set(COMMON) | set(v.split()) for k, v in {
    "open": "open pull slide swing out wide draw grab",
    "close": "close shut push slide swing closed in",
    "knock": "knock tip topple push over down its side onto so falls fall make tips overturn bump hit shove until nudge strike cause flip",
    "near": "move bring place put set position shift relocate take pick near next beside close closer by alongside adjacent transfer carry side is so be grab get lift transport down spot over right",
    "pick_place": " ".join(_PUT + _TAKE) + " from out off onto down inside transfer move relocate shift top atop upon lift out carry them ",
    "pick_from": " ".join(_TAKE) + " from out off inside pull ",
    "pick": "pick grab take lift grasp get collect seize ",
    "upright": "place put set stand position upright vertical vertically so stands is base right way straight orient upward turn make sits its end rest arrange",
    "into": " ".join(_PUT) + " into inside move transfer within down onto upon atop take grab pick get lift lower ",
    "onto": " ".join(_PUT) + " onto top atop upon down move transfer pick take grab get lift",
    "over": " ".join(_PUT) + " over above top onto down move",
    "circle": "drag move pull slide circle circular motion path round around swing trace make rotate sweep loop with along guide push draw using turn",
    "across": "drag push pull slide move across along over shove",
    "stack_in": "stack put place pile set arrange inside into onto one other each top them take gather",
    "stack": "stack put place pile set arrange one other another each top onto into atop build form create stack with of them take gather together",
    "wipe": "wipe clean use using with down rub off over surface take grab swab across by",
    "rub": "wipe rub slide across over move drag sweep use along onto",
}.items()}
MUST = {        # an idea the paraphrase must keep
    "open": r"\bopen\b|\bpull .*\bout\b|\bslide .*\bout\b", "close": r"\b(?:close|shut|closed)\b|\b(?:push|slide) .*\bin\b",
    "knock": r"\bover\b|\btopple\b|\bknock\b.*\bdown\b|\bon(?:to)? its side\b|\boverturn\b", "near": None, "pick_place": None,
    "upright": r"\bupright\b|\bvertical|\bstand\b|\bon its base\b|\bon end\b|\bright way up\b|\bstraight up\b",
    "circle": r"\bcirc|\bround\b|\baround\b|\bloop\b", "stack": r"\b(?:stack|pile)\b|\bone\b.*\b(?:other|another)\b|\beach other\b",
    "stack_in": r"\b(?:stack|pile)\b", "wipe": r"\b(?:wipe|clean|rub|scrub|swab|swipe|polish|mop|buff|run|pass)\b", "rub": r"\b(?:wipe|rub|sweep)\b",
}
NOT_START = {"it", "and", "then", "so", "is", "a", "an", "its", "the", "to", "of", "now"}


def problem(original: str, para: str) -> str | None:
    """Why a (cleaned) paraphrase is rejected, or None."""
    p = parse(original)
    kind, roles = p["kind"], p["roles"]
    if not para or re.search(r"[^a-z0-9 ,'\-]", para):
        return "characters"
    if len(para.split()) > 22:
        return "too long"
    m, objs = mask(para)
    if kind == "pick" and "surface" in m:
        return "new place"
    if collections.Counter(objs) != collections.Counter(p["objects"]):
        return "objects"
    if kind == "rub" and re.search(r"\bwith\b", m):
        return "roles"
    if re.search(r"(?<!\bthe )(?<!\bof )@", m):
        return "no article"
    if "fridge door" in p["text"] and re.search(r"\bslid", m):
        return "wrong motion"           # a fridge door swings
    if kind in ("across", "circle"):    # BC-Z's push and drag are two skills
        verb = p["text"].split()[0]
        if (verb == "push" and re.search(r"\b(?:drag|pull)\b", m)) or (verb == "drag" and re.search(r"\b(?:push|shove)\b", m)):
            return "wrong motion"
    left = re.findall(r"@\d+|[a-z0-9']+", m.replace("-", " "))
    bad = [w for w in left if w[0] != "@" and w not in WORDS[kind]]
    if bad:
        return "word: " + " ".join(bad)
    if left[0][0] == "@" or left[0] in NOT_START:
        return "not an imperative"
    if left[0] in ("upright", "vertically", "up", "down", "straight"):
        return "not an imperative"
    if MUST.get(kind) and not re.search(MUST[kind], m):
        return "goal"
    if kind == "near" and left[0] in ("near", "next", "beside", "close", "closer", "alongside", "adjacent", "by") and \
            not re.search(r"\b(?:place|put|set|position)\b", m):
        return "ambiguous order"        # "near the apple, move the can" can mean a move that starts there
    for role, o in roles.items():
        i = objs.index(o)
        if role == "x":
            for other in GOALS & set(roles):
                if other in ("on", "from"):
                    continue
                if re.search(rf"\b(?:{PREP[other]})(?: of)? (?:the |a |an )?@{i}\b", m):
                    return "roles"
            if kind in ("onto", "pick_place", "rub") and re.search(rf"\b(?:{ON}|from|out of|off) (?:the |a |an )?@{i}\b", m):
                return "roles"
            continue
        prep = PREP[role]
        if role == "in" and roles["in"] not in ("table surface", "tray"):
            prep = PREP_IN
        elif role == "in":
            prep += "|to"
        if not re.search(rf"\b(?:{prep}) (?:the |a |an )?@{i}\b", m):
            return "roles"
    return None


# ---------- The endpoint ----------
class Endpoint:
    """A small client for an OpenAI-compatible chat endpoint; error texts are scrubbed of key and URL."""

    def __init__(self):
        import httpx
        self._key = (os.environ.get("OPI_LLM_KEY") or (CFG / "elm_key").read_text()).strip()
        self._base = (os.environ.get("OPI_LLM_BASE_URL") or (CFG / "elm_base_url").read_text()).strip().rstrip("/")
        self._http = httpx.Client(headers={"Authorization": f"Bearer {self._key}"}, timeout=240)
        self.stop = threading.Event()
        self._free = 0.0            # no call before this time: a rate limit holds every worker back

    def ask(self, system: str, user: str, temperature: float) -> dict | None:
        """The reply's JSON object, or None. Sets stop when the API refuses for good."""
        body = dict(model=MODEL, max_tokens=6000, temperature=temperature, top_p=0.95,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    chat_template_kwargs={"enable_thinking": False})
        for wait in (20, 40, 80, 160, 300, 300, 300):
            while time.time() < self._free and not self.stop.is_set():
                time.sleep(1 + random.random())
            if self.stop.is_set():
                return None
            after = None
            try:
                r = self._http.post(self._base + "/chat/completions", json=body)
                status, text, after = r.status_code, r.text, r.headers.get("retry-after")
            except Exception as e:
                status, text = 0, f"{type(e).__name__}: {e}"
            if status == 200:
                try:
                    c = r.json()["choices"][0]["message"]["content"]
                    return json.loads(c[c.index("{"):c.rindex("}") + 1])
                except (ValueError, KeyError, TypeError):
                    status = "200, no JSON"
            text = text.replace(self._key, "<key>").replace(self._base, "<endpoint>")[:200]
            print(f"  http {status}, retry-after {after}: {text[:90]}", flush=True)
            if status in (400, 401, 402, 404) or (status in (403, 429) and re.search(r"quota|credit|budget|billing", text, re.I)):
                self.stop.set()
                return None
            self._free = max(self._free, time.time() + (int(after) if (after or "").isdigit() else wait))
        return None


GEN = """You rewrite short instructions for a robot arm so that a robot learns to understand many phrasings. For each numbered instruction write {n} different paraphrases.

Rules:
1. Same task, same objects, same roles. Keep every object, with its colour, material, brand and flavour. Never swap which object moves and which one stays. Keep left, right, top, middle, bottom, upright, over, near and the like.
2. Name the objects as the instruction names them. Allowed changes: always write "the" before an object, "can of coke" for "coke can", "blue bag of chips" for "blue chip bag", "green bag of jalapeno chips", "blueberry rxbar", "red bull", "refrigerator" for "fridge", "countertop" for "counter", "fridge's top shelf". Do not call an object anything vaguer or different (no "soda", "drink", "fruit", "snack", "container", "item").
3. "orange can" and "green can" are cans of that colour, not drinks: never "can of orange". "orange" alone is the fruit; keep it as "the orange".
4. Plain imperative English, natural and short: a command that starts with a verb or with a place ("from the top drawer, take ..."). No politeness, no "please", no "you", no "can you", no "carefully", no "try", no reasons.
5. Add nothing: no new object, place, surface, person or step. Do not mention the robot's gripper or hand.
6. Use plain verbs. Do not name a special motion such as drag, nudge, push, slide or drop unless the instruction does.
7. Vary the verb and the word order across the {n}: different verbs, one or two that start with the place, one or two in two short parts ("take the apple and put it in the tray").
8. Some instructions are stored in clumsy English ("place apple in table surface" means put the apple on the table; "pick apple" means pick up the apple). Write the paraphrases in correct English.

Reply with one JSON object only: {{"1": ["...", ...], "2": [...]}}"""

JUDGE = """You check paraphrases of robot instructions. For each numbered instruction you get lettered paraphrases. Flag a paraphrase only for one of these faults:
- objects: an object, colour, material, brand, flavour or position word (left, top, upright, ...) is lost, changed or added;
- roles: the wrong object moves, or it ends up in, on or near the wrong thing;
- goal: the end state after the task would be different, or a needed step is missing;
- grammar: the sentence is broken or no English speaker would say it.

These are always fine, never flag them: another everyday verb with the same end state (put, set, place, lay, rest, position, move, shift, bring, take, grab, lift, transfer, rub, clean, tip, topple, ...); "take X and put it ..." for one step; "next to", "beside", "close to", "by", "alongside" or "adjacent to" for "near"; "in", "inside" or "into"; "can of coke", "blue bag of chips", "blueberry rxbar", "red bull", "refrigerator", "countertop", "table"; a place at the start of the sentence. "pick X" means pick up X; "place X in table surface" means put X on the table; "rxbar chocolate" is a chocolate rxbar; "orange can" is an orange-coloured can.

Reply with one JSON object only. Give a verdict for every letter of every instruction: "ok", or the fault and a short reason: {"1": {"a": "ok", "b": "ok", "c": "roles: moves the wrong object"}, "2": {"a": "ok"}}"""


# ---------- The steps ----------
def originals() -> list[str]:
    d = json.loads((HERE / "instructions.json").read_text())
    return sorted({t for v in d.values() for t in v})


def read(name: str) -> list[dict]:
    f = WORK / name
    return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []


def candidates() -> dict[str, dict[str, str | None]]:
    """{original: {cleaned candidate: rejection or None}}, in the order they came."""
    out = collections.defaultdict(dict)
    for r in read("candidates.jsonl"):
        for c in r["candidates"]:
            c = clean(c)
            if c != r["original"]:
                out[r["original"]].setdefault(c, problem(r["original"], c))
    return out


def flags() -> dict[tuple[str, str], str]:
    """{(original, paraphrase): the judge's reason, or '' when it passed}."""
    return {(r["original"], r["paraphrase"]): r["flag"] for r in read("judge.jsonl")}


def append(name: str, rows: list[dict], lock=threading.Lock()):
    WORK.mkdir(exist_ok=True)
    with lock, open(WORK / name, "a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def run(jobs, fn, workers):
    with ThreadPoolExecutor(workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(fn, j) for j in jobs])):
            f.result()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(jobs)} calls", flush=True)


def cmd_gen(args):
    ep = Endpoint()
    for rnd in range(MAX_ROUNDS):
        cand, fl = candidates(), flags()
        todo = [t for t in originals()
                if sum(e is None and not fl.get((t, c)) for c, e in cand[t].items()) < WANT]
        if args.limit:
            todo = todo[:args.limit] if rnd == 0 else []
        print(f"round {rnd + 1}: {len(todo)} instructions need more", flush=True)
        if not todo or ep.stop.is_set():
            break
        random.Random(rnd).shuffle(todo)

        def one(batch):
            lines = []
            for i, t in enumerate(batch):
                line = f"{i + 1}. {parse(t)['text']}"
                had = [c for c, e in cand[t].items() if e is None][:14]
                if had:
                    line += "\n   Already written, give others: " + "; ".join(had)
                lines.append(line)
            r = ep.ask(GEN.format(n=ASK), "\n".join(lines), 0.9)
            if r:
                append("candidates.jsonl", [dict(original=t, candidates=[c for c in r.get(str(i + 1), []) if isinstance(c, str)])
                                            for i, t in enumerate(batch) if isinstance(r.get(str(i + 1)), list)])
        run([todo[i:i + BATCH] for i in range(0, len(todo), BATCH)], one, args.workers)


def cmd_judge(args):
    ep = Endpoint()
    for _ in range(MAX_ROUNDS):
        cand, fl, todo = candidates(), flags(), []
        for t in originals():
            ok = [c for c, e in cand[t].items() if e is None]
            missing = WANT - sum(fl.get((t, c)) == "" for c in ok)
            c = [c for c in ok if (t, c) not in fl]
            if c and missing > 0:
                todo.append((t, pick(c, t, missing + 2)))
        random.Random(len(fl)).shuffle(todo)
        print(f"{sum(len(c) for _, c in todo)} paraphrases of {len(todo)} instructions to judge", flush=True)
        if not todo or ep.stop.is_set():
            break

        def one(batch):
            user = "\n".join(f"{i + 1}. {parse(t)['text']}\n" + "\n".join(f"   {chr(97 + j)}) {c}" for j, c in enumerate(cs))
                             for i, (t, cs) in enumerate(batch))
            r = ep.ask(JUDGE, user, 0.1)
            rows = []
            for i, (t, cs) in enumerate(batch):
                v = (r or {}).get(str(i + 1))
                for j, c in enumerate(cs):           # a letter without a verdict stays unjudged
                    x = v.get(chr(97 + j)) if isinstance(v, dict) else None
                    if isinstance(x, str) and x.strip():
                        rows.append(dict(original=t, paraphrase=c, flag="" if x.strip().lower() == "ok" else x))
            append("judge.jsonl", rows)
        run([todo[i:i + BATCH] for i in range(0, len(todo), BATCH)], one, args.workers)


def pick(cands: list[str], original: str, n: int = WANT) -> list[str]:
    """n candidates, chosen one by one to share as few words and word pairs as possible with those taken."""
    def grams(t):
        w = t.replace(",", "").split()
        return set(w) | set(zip(w, w[1:])) | {("start", w[0])}
    left, taken, seen = list(cands), [], collections.Counter()
    random.Random(original).shuffle(left)
    while left and len(taken) < n:
        best = min(left, key=lambda c: sum(seen[g] for g in grams(c)) / len(grams(c)))
        left.remove(best)
        taken.append(best)
        seen.update(grams(best))
    return taken


def cmd_build(args):
    cand, fl, out = candidates(), flags(), {}
    why = collections.Counter()
    for t in originals():
        why.update((e or "").split(":")[0] for e in cand[t].values() if e)
        ok = [c for c, e in cand[t].items() if e is None]
        why["flagged by the judge"] += sum(bool(fl.get((t, c))) for c in ok)
        why["not judged"] += sum((t, c) not in fl for c in ok)
        out[t] = pick([c for c in ok if fl.get((t, c)) == ""], t)
    short = {t: len(v) for t, v in out.items() if len(v) < WANT}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(out)} originals, {sum(map(len, out.values()))} paraphrases, "
          f"{sum(map(len, cand.values()))} distinct candidates, rejected: {dict(why)}")
    print(f"{len(short)} originals with fewer than {WANT}: {short}")


def cmd_vocab(args):
    by = collections.defaultdict(collections.Counter)
    ex = {}
    for t, cs in candidates().items():
        for c, e in cs.items():
            if e:
                k = (parse(t)["kind"], e)
                by[k[0]][e] += 1
                ex.setdefault(k, f"{t} -> {c}")
    for k, c in by.items():
        print("==", k)
        for e, n in c.most_common(args.top):
            print(f"   {n:4d} {e:28s} {ex[k, e]}")


def cmd_sample(args):
    d = json.loads(OUT.read_text())
    for t in random.Random(args.seed).sample(sorted(d), 30):
        print(f"\n{t}\n   " + "\n   ".join(d[t]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["gen", "judge", "build", "vocab", "sample"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, help="gen: only the first N instructions, one round (a trial)")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    globals()["cmd_" + a.step](a)
