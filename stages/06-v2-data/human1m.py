"""NVIDIA's Human-1M open slice (nvidia/PhysicalAI-Human-1M-100K, CC BY 4.0) as two v2 sources of the role human_pose:

human1m_real    real workplaces and homes: one head camera, both hands tracked, about five minutes an episode
human1m_studio  a studio's workbenches: a head camera and one camera on each wrist, 20 to 100 s an episode

This file holds what needs no network: the instruction texts, the choice of windows, the plan and the packing worker.
human1m_modal.py reads the bucket and runs them. Poses: hand_pose.py. The rules (each came from looking at the data):

- One window of 60 to 90 s an episode (a shorter episode whole), where the hands are seen best, and caps on the hours
  of one collector, one scene and one task, so the hours come from many people and places.
- Video is found by frame number over 30. The studio's `timestamp` column drifts by up to 0.2 s in 100 s.
- The mask says "seen" on 3 to 14% of the real sets' frames whose hand is all zeros: hand_pose.plausible.
- The real sets' video is stored stretched to 1280 x 720 from a 4:3 picture: it is made 960 wide first.
- The step texts (T2) count only when an episode has at least two steps whose text is not the task's own (T1). The
  data's annotation_tier says T1_T2 on episodes whose only step is the task repeated.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from common import normalise_instruction  # noqa: E402
from sources import IMAGE_SIZE, STATE_DIM, ACT_DIM  # noqa: E402

FPS, STEP = 30, 6
REAL, STUDIO = "human1m_real", "human1m_studio"
VENDOR = {REAL: "vendor_ee4c2f1e8a8c7b31e5903881ac5a000d", STUDIO: "vendor_d0d4ed553c3357ed4c5a25627fec32df"}
MAIN = {REAL: "main_left", STUDIO: "main"}
WRISTS = {REAL: (), STUDIO: ("wrist_left", "wrist_right")}
WIDTH_4_3 = 960                                  # the real sets' picture is 4:3, stored 1280 x 720
WINDOW_S, SHORTEST_S = (60, 90), 20
MIN_ANY, MIN_BOTH = 0.75, 0.35                   # of a window's frames: a hand is seen, both are
MIN_TRAVEL_M_S = 0.02                            # the median speed of the busier wrist: below it nobody works


# ---------- texts ----------
_WHO = r"(?:the|an?|one)\s+(?:\w+\s+)?(?:person|worker|operator|man|woman|individual|user|employee|technician|staff member|participant|wearer|subject|cook|chef|cleaner|craftsman|artisan)"
_LEAD = re.compile(rf"^(?:{_WHO}|he|she|they)\s+(?:(?:is|are|then|repeatedly|carefully|continuously|manually|continues to|first)\s+)*", re.I)
_CUT = re.compile(r"(,\s*(?:and\s+then\s+|then\s+|and\s+|while\s+)?|\s+(?:and\s+then|then|and|while|before|after|or)\s+|;\s*)", re.I)
_ADV = {"repeatedly", "carefully", "then", "also", "finally", "continuously", "manually", "neatly", "gently", "subsequently", "again", "next", "simultaneously", "alternately", "firmly", "slowly", "quickly", "periodically", "occasionally"}
_FOLLOW = {"the", "a", "an", "it", "them", "each", "one", "two", "three", "both", "another", "all", "any", "some", "more", "its", "their", "his", "her", "this", "these", "that",
           "up", "down", "out", "off", "in", "into", "on", "onto", "over", "through", "with", "to", "from", "back", "away", "together", "open", "for", "along", "around", "between", "at", "by", "under", "inside", "several", "multiple", "excess", "small", "large", "new", "and", "or"}
# Verbs that are as often things: after a comma these count as verbs only with an object word behind them or another sign.
_THINGS = {"bags", "binds", "brushes", "buttons", "caps", "clamps", "clips", "coils", "colors", "covers", "drills", "files", "glues", "knots", "labels", "lights",
           "lines", "links", "marks", "packages", "packs", "plants", "plugs", "pumps", "rolls", "sands", "screws", "seals", "shapes", "stacks", "steps", "sticks", "strings",
           "strips", "tapes", "threads", "ties", "tins", "waters", "sprays", "bundles", "sets", "bends", "stores", "slides", "tests", "cuts", "heats", "splits", "tears", "clears"}
_NOT_VERBS = {"is", "has", "was", "does", "this", "its", "his", "as", "us", "plus", "across", "always", "towards", "besides"}


def base_form(verb: str) -> str:
    """A verb in the third person ("places", "carries", "pushes") to its base."""
    v = verb.lower()
    if v in ("has", "does", "goes", "is"):
        return {"has": "have", "does": "do", "goes": "go", "is": "be"}[v]
    if v.endswith("ies") and len(v) > 4:
        return v[:-3] + "y"
    if re.search(r"(ss|sh|ch|x|zz)es$", v):
        return v[:-2]
    return v[:-1] if v.endswith("s") and not v.endswith("ss") else v


def verbs_in(texts) -> set[str]:
    """The third-person verbs of these task texts: the word after the subject, where it ends in s. The list tells
    command() which later words are verbs too ("... and closes the lid")."""
    n = Counter()
    for t in texts:
        rest = _LEAD.sub("", " ".join(t.split()))
        w = re.match(r"[A-Za-z-]+", rest)
        if rest != " ".join(t.split()) and w and w[0].endswith("s") and not w[0].endswith("ss") and w[0].lower() not in _NOT_VERBS:
            n[w[0].lower()] += 1
    return {v for v, c in n.items()}


def _from_gerund(word: str, bases: set[str]) -> str | None:
    """"placing" to "place", if the result is a verb the texts use."""
    s = word.lower()[:-3]
    for c in (s, s + "e", s[:-1] if len(s) > 2 and s[-1] == s[-2] else s, s[:-1] + "ie" if s.endswith("y") else s):
        if c in bases:
            return c
    return None


def command(text: str, verbs: set[str]) -> str:
    """The task text as an order: "The worker picks up a cup and places it on the shelf." to "pick up a cup and place
    it on the shelf". "" when the first word cannot be made an order: the episode is then left out."""
    text = " ".join(str(text).split()).rstrip(".")
    text = re.split(r"\.\s+(?=[A-Z])", text)[0]       # the first sentence
    bases = {base_form(v) for v in verbs}
    rest = _LEAD.sub("", text)
    out, lead_verb, alone = [], "", False
    parts = _CUT.split(rest)
    for k, part in enumerate(parts):
        if k % 2:                                     # the joint itself
            out.append(part)
            continue
        words = part.split(" ")
        i = 0
        while i < len(words) - 1 and words[i].lower() in _ADV:
            i += 1
        low, nxt = words[i].lower(), words[i + 1].lower() if i + 1 < len(words) else ""
        new = None
        if k == 0:
            if low.endswith("ing"):
                new, lead_verb = _from_gerund(low, bases), "ing"
            elif low in verbs:
                new, lead_verb = base_form(low), "s"
            elif low in bases:                        # an order already
                new, lead_verb = low, "base"
            if not new:
                return ""
        elif lead_verb == "ing" and low.endswith("ing") and "while" not in parts[k - 1]:
            new = _from_gerund(low, bases)
        elif low in verbs and ("then" in parts[k - 1] or nxt in _FOLLOW or i or alone or (nxt and "and" in parts[k - 1]) or low not in _THINGS):
            new = base_form(low)
        elif alone and low.endswith("s") and not low.endswith("ss"):
            new = base_form(low)                      # "glues, bonds and cuts"
        alone = bool(new) and not nxt                 # a lone verb: the next clause goes on with verbs
        if new:
            words[i] = new
        out.append(" ".join(words))
    s = "".join(out)
    s = re.sub(r"\b(?:his|her|their|the person's|the worker's)\s+(?=(?:left|right|both|bare|gloved|own)?\s*(?:hands?|fingers?|thumbs?|palms?)\b)", "the ", s, flags=re.I)
    s = re.sub(r"\bthe (both|own) ", lambda m: "both " if m[1] == "both" else "the ", s)
    return normalise_instruction(s)


_EMPTY = re.compile(r"^(no action|idle|none|n/?a|unknown|other|transition|no hands?.*|nothing.*|.*\b(?:not visible|out of (?:view|frame)|unclear)\b.*)$", re.I)


def step_text(text) -> str:
    """A step's text as the model reads it; "" for one that says nothing. A step told in the third person ("the
    person picks ...") is made an order by the caller (command)."""
    t = normalise_instruction(str(text or ""))
    return "" if not t or _EMPTY.match(t) or not re.search(r"[a-z]{3}", t) or re.search(r"[^\x00-\x7f‘’“”–—°×é]", t) else t


def steps(texts_by_frame, task: str) -> tuple[list[int], list[str], bool]:
    """(first frame, text, real) of the steps of an episode. texts_by_frame: the T2 text of every frame. real: at
    least two steps differ from the task's own text; else the steps teach nothing and are all dropped."""
    t = np.asarray(texts_by_frame, object)
    if not len(t):
        return [], [], False
    at = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
    own = normalise_instruction(task)
    rows, names = [], []
    for a in at.tolist():
        s = step_text(t[a])
        rows.append(a)
        names.append("" if s == own else s)
    real = len({n for n in names if n}) >= 2
    return (rows, names, True) if real else ([], [], False)


# ---------- which windows ----------
def window(seen, wrist_speed, key: str, short_s: int = SHORTEST_S) -> tuple[int, int, dict] | str:
    """The window of an episode: (first frame, frames, facts), or why no window is good enough. seen: bool
    [N, 2], the frames where each hand is really there; wrist_speed: [N, 2] in metres a second. Its length is 60 to 90 s
    by a hash of the episode's name; of the starts on a one-second grid it takes the one where the hands are seen most."""
    N = len(seen)
    want = (WINDOW_S[0] + zlib.crc32(key.encode()) % (WINDOW_S[1] - WINDOW_S[0] + 1)) * FPS
    n = min(want, N) // STEP * STEP
    if n < short_s * FPS:
        return "short"
    c = np.concatenate([[0], np.cumsum(seen.sum(1))])
    starts = np.arange(0, N - n + 1, FPS)
    score = c[starts + n] - c[starts]
    a = int(starts[np.flatnonzero(score >= score.max() - 0.02 * 2 * n)][zlib.crc32(("w/" + key).encode()) % int((score >= score.max() - 0.02 * 2 * n).sum())])
    s = seen[a: a + n]
    facts = dict(any=float(s.any(1).mean()), both=float(s.all(1).mean()), left=float(s[:, 0].mean()), right=float(s[:, 1].mean()),
                 speed=max(float(np.median(wrist_speed[a: a + n, h][s[:, h]])) if s[:, h].any() else 0.0 for h in (0, 1)))
    if facts["any"] < MIN_ANY or facts["both"] < MIN_BOTH:
        return "hands_not_seen"
    return "nobody_moves" if facts["speed"] < MIN_TRAVEL_M_S else (a, n, facts)


def pick(cands: list[dict], hours: float, caps: dict[str, float], steps_share: float) -> list[dict]:
    """About `hours` of windows in a random order fixed by the episode's name, none past the caps ({"collector": h,
    "scene": h, "task": h}). Episodes with real step texts come first until they hold steps_share of the hours."""
    order = sorted(cands, key=lambda c: zlib.crc32(("pick/" + c["id"]).encode()))
    used: dict[tuple, float] = {}
    out, total, with_steps = [], 0.0, 0.0
    taken = set()

    def take(c) -> bool:
        nonlocal total
        h = c["n"] / FPS / 3600
        ks = [(k, c[k]) for k in caps]
        if c["id"] in taken or any(used.get(k, 0.0) + h > caps[k[0]] + 1e-9 for k in ks):
            return False
        for k in ks:
            used[k] = used.get(k, 0.0) + h
        taken.add(c["id"])
        out.append(c)
        total += h
        return True
    for c in order:
        if c["real_steps"] and with_steps < steps_share * hours and total < hours and take(c):
            with_steps += c["n"] / FPS / 3600
    for c in order:
        if total >= hours:
            break
        take(c)
    return sorted(out, key=lambda c: zlib.crc32(("order/" + c["id"]).encode()))


def make_plan(source: str, picked: list[dict], shard_rows: int) -> list[list[dict]]:
    """pack_v2's units in shards. A row is every 6th frame of the window."""
    from pack_v2 import split_of
    shards, cur, n = [], [], 0
    for i, c in enumerate(picked):
        rows = c["n"] // STEP
        firsts, names = c["steps"]
        u = dict(episode=i, set=c["batch"], robot="human_hand", camera=MAIN[source], src_episode=c["id"], length=c["n"], fps=float(FPS),
                 step=STEP, n_rows=rows, split=split_of(f"{source}/{c['collector']}/{c['scene']}"), stats_key=source, success=True,
                 instructions=[c["command"]], a=c["a"], videos=c["videos"], poses=c["poses"], src_index=c["episode_index"],
                 extra=dict(subtask_rows=firsts, subtasks=names, window_start=c["a"], collector=c["collector"], scene=c["scene"],
                            place=c.get("place", "")))
        cur.append(u)
        n += rows
        if n >= shard_rows:
            shards.append(cur)
            cur, n = [], 0
    return shards + ([cur] if cur else [])


def window_steps(firsts, names, a: int, n: int) -> tuple[list[int], list[str]]:
    """An episode's steps cut to its window, in 5 Hz rows: a step holds from its row to the next one's. A step with no
    usable text keeps its place as ""."""
    if not firsts:
        return [], []
    rows, out = [], []
    f = np.asarray(firsts)
    k0 = max(0, int(np.searchsorted(f, a, side="right")) - 1)
    for k in range(k0, len(f)):
        if f[k] >= a + n:
            break
        r = max(0, int(np.ceil((f[k] - a) / STEP)))
        if r >= n // STEP:
            break
        if rows and rows[-1] == r:                    # a step shorter than a row
            out[-1] = names[k]
        elif not out or names[k] != out[-1]:
            rows.append(r)
            out.append(names[k])
    return rows, out


# ---------- packing: one window ----------
class Remote:
    """A file on a server as a seekable file for PyAV, read by ranged requests of BLOCK bytes. ffmpeg's own HTTP reader
    fails on one of the two hosts the Hub sends us to."""
    BLOCK = 4 << 20

    def __init__(self, url: str, size: int):
        import requests
        self.url, self.size, self.at, self.http, self.blocks = url, size, 0, requests.Session(), {}

    def _block(self, k: int) -> bytes:
        if k not in self.blocks:
            a, b = k * self.BLOCK, min(self.size, (k + 1) * self.BLOCK)
            for j in range(5):
                r = self.http.get(self.url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=90)
                if r.status_code == 206 and len(r.content) == b - a:
                    break
                time.sleep(1 + 2 * j)
            else:
                raise OSError(f"status {r.status_code}, {len(r.content)} of {b - a} bytes")
            if len(self.blocks) > 8:
                self.blocks.pop(next(iter(self.blocks)))
            self.blocks[k] = r.content
        return self.blocks[k]

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.at if n < 0 else min(n, self.size - self.at)
        if n <= 0:
            return b""
        k, o = divmod(self.at, self.BLOCK)
        out = self._block(k)[o: o + n]
        self.at += len(out)
        return out

    def seek(self, to: int, whence: int = 0) -> int:
        self.at = to if whence == 0 else self.at + to if whence == 1 else self.size + to
        return self.at

    def tell(self) -> int:
        return self.at


def cut(source, t0: float, t1: float, out: Path):
    """Copy the packets of [t0, t1] seconds of a video (a path or a Remote), from the key frame before t0, without decoding them. The
    times stay the source file's own (matroska keeps them to the millisecond)."""
    import av
    tmp = out.with_name(out.name + ".tmp")
    with av.open(source) as c, \
            av.open(str(tmp), "w", format="matroska") as o:
        s = c.streams.video[0]
        to = o.add_stream_from_template(s)
        if t0 > 0.02:
            c.seek(int(max(0.0, t0 - 0.02) / s.time_base), stream=s, backward=True, any_frame=False)
        for p in c.demux(s):
            if p.dts is None:
                continue
            if float(p.dts * s.time_base) > t1 + 0.2:
                break
            p.stream = to
            o.mux(p)
    os.replace(tmp, out)


def frames_at(path, t0: float, n: int, step: int, size, width: int | None = None) -> list[np.ndarray]:
    """The pictures 0, step, 2 x step ... < n of a cut, counted at 30 a second from t0. width: first resize to this
    width (the real sets' 4:3 picture). size: _resize's. Raises when one is missing."""
    import av
    from lerobot_io import _resize
    want, got = set(range(0, n, step)), {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        for fr in c.decode(s):
            k = round((float(fr.pts * s.time_base) - t0) * FPS)
            if k in want and k not in got:
                im = fr.to_ndarray(format="rgb24")
                if width and im.shape[1] != width:
                    im = _resize(im, (width, im.shape[0]))
                got[k] = _resize(im, size)
            if k >= n:
                break
    if len(got) != len(want):
        raise ValueError(f"{len(want) - len(got)} of {len(want)} pictures missing")
    return [got[k] for k in sorted(got)]


def pack_episode(job):
    """pack_v2.pack_shard's worker: the window's files are in $OPI_HUMAN1M_RAW/<episode id>/<camera>.mkv."""
    import pack_v2
    source, u = job
    try:
        v = u["videos"][MAIN[source]]
        imgs = frames_at(Path(os.environ["OPI_HUMAN1M_RAW"], u["src_episode"], f"{MAIN[source]}.mkv"), v["t0"] + u["a"] / FPS,
                         u["length"], STEP, IMAGE_SIZE, WIDTH_4_3 if source == REAL else None)
    except Exception as e:                            # noqa: BLE001  (one bad window never stops a shard)
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = pack_v2.encode_frames(imgs)
    R = len(imgs)
    return dict(episode=u["episode"], frames=np.arange(R) * STEP, state=np.zeros((R, STATE_DIM), np.float32),
                action=np.zeros((R, ACT_DIM), np.float32), jpegs=jpegs, std=std, short=0)


def wrist_episode(job):
    """yam.pack_wrist_shard's worker: the left wrist's view in the left half, the right one's in the right half."""
    import pack_v2
    source, u, rows, frames = job
    try:
        half = (IMAGE_SIZE // 2, IMAGE_SIZE)
        views = [frames_at(Path(os.environ["OPI_HUMAN1M_RAW"], u["src_episode"], f"{w}.mkv"), u["videos"][w]["t0"] + u["a"] / FPS,
                           u["length"], STEP, half) for w in WRISTS[source]]
        jpegs, std = pack_v2.encode_frames([np.concatenate(p, 1) for p in zip(*views)])
    except Exception as e:                            # noqa: BLE001
        return u["episode"], [], [0, 0], f"{type(e).__name__}: {str(e)[:120]}"
    return u["episode"], [(r, jpegs[r], std[r]) for r in rows], [0, 0], ""


def poses_of(t, u: dict) -> dict:
    """The pose sidecar's rows of a unit. t: the raw 30 Hz rows of its window, as human1m_modal.index kept them."""
    import hand_pose as H
    arr = lambda c, *s: t[c].combine_chunks().flatten().to_numpy().reshape(len(t), *s)
    if len(t) != u["length"]:
        raise ValueError(f"{len(t)} pose rows for {u['length']} frames")
    return H.to_store([arr("left", 21, 3), arr("right", 21, 3)], [t["left_mask"].to_numpy(), t["right_mask"].to_numpy()],
                      arr("cam_pos", 3), H.quat_to_matrix(arr("cam_quat", 4)), np.arange(u["n_rows"]) * STEP, FPS)
