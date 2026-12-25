"""Stage 4 on a v1 run (docs/reasoning.md; docs/architecture.md, sections 8 and 9): reasoning text in
the robot sequences, and a value expert beside the policy. train.py turns them on with --reasoning and
--value, usually together with --branch-from (a new run that starts from another run's full
checkpoint). Without those flags nothing here is imported or built. The parts are the ones of run v2
(v2.py on the v2 branch), cut down to one robot and v1's sequence.

Reasoning. A robot sequence becomes
    [start] [64 image tokens] [end] Task: <instruction>\\n [STATE] <written text> [FAST codes]
where the text of a labelled frame is, in P13's format:
    task keyframe     <memory> in, then written: <effort> <think> <subtask> <memory> <motion>
    motion keyframe   <memory> and <subtask> as context, then written: <motion>
    between them      <memory>, <subtask> and <motion> as context, nothing written
The labels are cut down to one episode first (CleanRow). They go to --reason-share of the robot draws;
half of those get the full text, a quarter the subtask alone and a quarter no text, so the policy also
works without it, which is how we run it by default. The language model learns the written tokens; the
action expert reads whatever text is there. The order of the robot frames does not change.

Value expert (pi-1, section 3.4). A half-width expert reads the language model's keys and values behind
a stop-gradient and predicts V(s) and Q(s, a) as distributions over 201 return bins, with a
loss against the return to go, in units of the typical length of a success of that task. It has its own
batch: Bridge frames and, on top, 15% SOAR frames, half from successes and half from failures of the
same scene and objects. Only SOAR is drawn in pairs one re-plan apart, whose first frame takes a
distributional TD target from a slow copy; Bridge takes the plain return. The vision encoder and the language model run without a graph
for it, it has its own optimiser group and its own gradient clip, and its draws have their own random
streams. So SOAR reaches the value expert's weights and no others (test_stage4.py checks that the other
weights are the same with and without it).

SOAR is used with approval and may not be passed on. A run with --value writes a file named PRIVATE
into its output folder; box/hf_runs.py then refuses to push to a public repository. The value numbers go
to the log and to value-metrics.jsonl in the output folder, not to the run page.

At run time best_of() draws N chunks and returns the one with the highest E[Q] (sim_server.py --best-of).
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

import batches as B
import vla as V
import reason_format as RF   # noqa: E402  (vla puts the stage-0 data folder on the path)

N_BINS = 201                 # return bins on [-1, 0]
TD_STEP = 4                  # frames: 0.8 s at 5 Hz, one re-plan
FPS = 5.0
ALPHA, FAIL = 0.4, 0.4       # a typical success starts at -0.4; a failure ends at -0.4
VALUE_HEADS = 16
NEG_STD, NEG_MIN, NEG_OTHER = 0.5, 0.25, 0.2
# Token caps per written field, a little above P13's word limits.
CAPS = dict(memory=240, effort=12, think=160, subtask=24, motion=100)
REASON_SPLIT = (0.5, 0.25, 0.25)      # full, subtask only, none
CORRUPT_MEMORY = 0.15
PRIVATE_NOTE = ("This run trained its value expert on SOAR, which may not be redistributed. Its weights and files "
                "stay in private storage; hf_runs.py refuses to push this folder to a public repository.\n")


# ---------- Reasoning ----------
def corrupt_memory(text, rng):
    """A wrong input memory with the correct target: flip one plan flag, or drop one object line."""
    lines = text.split("\n")
    flags = [i for i, l in enumerate(lines) if l.startswith(("[x] ", "[ ] "))]
    objs = [i for i, l in enumerate(lines) if ": " in l and not l.startswith(("<", "["))]
    if not flags and not objs:
        return text
    if flags and (not objs or rng.random() < 0.5):
        i = flags[int(rng.integers(len(flags)))]
        lines[i] = ("[ ] " if lines[i].startswith("[x] ") else "[x] ") + lines[i][4:]
    else:
        del lines[objs[int(rng.integers(len(objs)))]]
    return "\n".join(lines)


SENTENCE = re.compile(r"(?<=[.;!?])\s+")
ABOUT_CHAIN = re.compile(r"\b(episode|chain|(first|second|third|fourth|final|last|next|other|remaining|previous|all) "
                         r"(plan )?(steps?|tasks?|goals?)|new (step|task)|tasks? (is|are) (all )?(done|complete))\b", re.I)
REDACTED = "[redacted]"
_word = lambda s: re.compile(r"\b" + re.escape(s.lower()) + r"\b")


def split_memory(text):
    """A rendered memory -> (the event line, [plan lines], [object lines])."""
    lines = [l for l in (text or "").split("\n") if l and l not in ("<memory>", "</memory>", "<plan>", "</plan>")]
    plan = [l for l in lines if l.startswith(("[x] ", "[ ] "))]
    rest = [l for l in lines if l not in plan]
    head = text.split("<plan>")[0] if text and "<plan>" in text else ""
    event = next((l for l in head.split("\n") if l and l != "<memory>"), "")
    return event, plan, [l for l in rest if l != event]


def foreign_words(r):
    """Does the subtask name an object that only the chain's other steps use? (as CleanRow)"""
    own = " ".join([r["instruction"] or "", r["own_step"]]).lower()
    others = " ".join(r["other_steps"]).lower()
    return any(w.search(others) and not w.search(own) and w.search((r["subtask"] or "").lower()) for w in map(_word, r["objects"] or []))


class CleanRow:
    """Cuts a label row down to its own episode. The labels were written for chains of up to four
    recordings: the plan has one step per recording, and the memory runs through all of them. A robot
    that starts one task cannot know the others (39% of the empty-memory starts name some), so:
      the plan keeps the step of this episode only;
      the memory is empty at the episode's first keyframe;
      sentences and object lines that name an object only the other steps use go, and so do sentences
      about the chain itself ("the next step", "a new episode");
      the subtask is "done" from the keyframe where this episode's step is done, and the keyframes
      after that one are dropped, since the arm may already be off to the next task.
    clean() returns the row, or the reason why it is dropped: a [redacted] field, a plan without a step
    for this episode, or a field that is empty after the cuts."""

    FIELDS = ("memory_in", "think", "subtask", "memory_out", "motion", "latest_subtask")

    def text(self, s, foreign, multi):
        if not s or not multi:
            return s
        keep = [x for x in SENTENCE.split(s) if not ABOUT_CHAIN.search(x) and not any(w.search(x.lower()) for w in foreign)]
        return " ".join(keep)

    def memory(self, s, pos, foreign, multi):
        event, plan, objects = split_memory(s)
        if not plan:
            return None
        if multi:
            event = self.text(event, foreign, True)
            objects = [l for l in objects if not any(w.search(l.split(":")[0].lower()) for w in foreign)]
        if pos >= len(plan) or not event:
            return None
        return "\n".join(["<memory>", event, "<plan>", plan[pos], "</plan>", *objects, "</memory>"])

    def clean(self, r, first, was_done):
        """r: a row; first: is it the episode's first keyframe; was_done: was the step done before it."""
        if any(REDACTED in (r[k] or "") for k in self.FIELDS):
            return "redacted"
        multi, pos = r["chain_len"] > 1, int(r["position"])
        if multi and was_done:
            return "after the task"
        out, foreign = dict(r), []
        if multi and r["is_task"]:
            plan = split_memory(r["memory_out"])[1]
            if len(plan) != r["chain_len"]:
                return "plan"
        if multi:
            own = " ".join([r["instruction"] or "", r["own_step"]]).lower()
            others = " ".join(r["other_steps"]).lower()
            foreign = [w for w in map(_word, r["objects"] or []) if w.search(others) and not w.search(own)]
        out["motion"] = self.text(r["motion"], foreign, multi)
        if not out["motion"] or (multi and "Goal:" in (r["motion"] or "") and "Goal:" not in out["motion"]):
            return "motion"
        if not r["is_task"]:
            return out
        out["think"] = self.text(r["think"], foreign, multi)
        out["memory_out"] = self.memory(r["memory_out"], pos, foreign, multi)
        out["memory_in"] = RF.render_memory(None) if first else self.memory(r["memory_in"], pos, foreign, multi)
        if not out["think"] or out["memory_out"] is None or out["memory_in"] is None:
            return "text"
        if multi:
            if step_done(out["memory_out"]):
                out["subtask"] = "done"
            elif not r["subtask"] or any(w.search(r["subtask"].lower()) for w in foreign):
                return "text"
        return out


# ---- Claims that the task is over (--reason-done-last)
_THING = (r"(?:tasks?|goal(?!:| position| area| spot| location| pose)|instructions?|job|objective|episode|mission|operation|"
          r"plan|work|steps?|placement|everything)")
_OVER = r"(?:completed?|completion|done|finished|achieved|accomplished|fulfilled|satisfied|reached|met|over)"
_NOT_YET = re.compile(r"\b(?:not|never|nearly|almost|until|before|once|when|if|yet|incomplete|partially|half|will|"
                      r"to (?:be )?(?:complete|finish|achieve|accomplish)\w*)\b|n't\b", re.I)
_CLAIM = re.compile(rf"\b{_THING}\b[^.;!?]{{0,60}}?\b{_OVER}\b|\b(?:completed|finished|accomplished|achieved) (?:the |this |every |all )?{_THING}\b|"
                    r"\b(?:no|nothing|without)\b[^.;!?]{0,20}\b(?:further|more|additional|else|left|remaining|other)\b[^.;!?]{0,30}"
                    r"\b(?:actions?|movements?|motions?|moves?|steps?|needed|required|do|manipulation|adjustments?)\b|"
                    r"\bno (?:actions?|movements?|motions?)\b", re.I)
_OVER_WORD = re.compile(rf"\b{_OVER}\b", re.I)
_STOP = re.compile(r"(?:goal: ?)?(?:then )?(?:come to a |fully |now )?(?:stop|halt|hold|remain|stay|keep|rest|wait|idle|pause|maintain|cease)(?:ping|ing|s)?"
                   r"(?: (?:all|any|the|and|in|at|a|current|this|its|motion|moving|movement|action|position|pose|still|steady|"
                   r"stationary|place|here|there|idle|hold|stop|wait|rest|remain|briefly|completely))*[.;!]?", re.I)
_SPLIT = re.compile(r",\s+(?!\d)(?:(?:and|so|thus|meaning|indicating|confirming)\s+)?|\s+(?:and|so|meaning|indicating|confirming)\s+(?=(?:that )?(?:the |this |every |each |all |no |"
                    rf"my )?(?:[a-z]+ )?(?:{_THING}|further|action)\b)", re.I)
_OVER_SUBTASK = re.compile(r"(?:done|stop|finish|complete|idle|wait|hold|remain|stay|rest|none|no |end\b|task\b).*", re.I)


def claims_over(s, seen_done=False):
    """Does this sentence or clause say that the task is over, or that the arm stops for good? "Stop, then
    close the gripper" and "the grasp is complete" do not. seen_done: the label already ticks the step off,
    so every "complete" in it is about the task."""
    s = s.strip()
    if _STOP.fullmatch(s):
        return True
    return not _NOT_YET.search(s) and bool(_CLAIM.search(s) or (seen_done and _OVER_WORD.search(s)))


def strip_claims(text, seen_done=False):
    """The text without its claims_over sentences; of a sentence with one, the other clauses stay."""
    keep = []
    for s in SENTENCE.split(text or ""):
        if claims_over(s, seen_done):
            parts = [c for c in _SPLIT.split(s) if c]
            s = ", ".join(c.rstrip(" .;!") for c in parts if not claims_over(c, seen_done)) if len(parts) > 1 else ""
            if len(s.split()) < 3 or claims_over(s, seen_done):
                continue
            s = s[0].upper() + s[1:] + "."
        keep.append(s)
    return " ".join(keep)


def open_step(memory, last_event):
    """A memory with this episode's step not done, and its event line without a claim (an event that was
    nothing else becomes last_event). None if no event is left."""
    event, plan, objects = split_memory(memory)
    event = strip_claims(event, any(l.startswith("[x] ") for l in plan)) or last_event
    if not event:
        return None
    return "\n".join(["<memory>", event, "<plan>", *["[ ] " + l[4:] for l in plan], "</plan>",
                      *[l for l in objects if not claims_over(l)], "</memory>"])


def step_done(memory):
    return any(l.startswith("[x] ") for l in (memory or "").split("\n"))


class Reasoning:
    """The labels of one split of the public Bridge reasoning set (its data/ folder of parquet files, or
    one parquet file in the same layout), by episode, cut down to one episode each (CleanRow). A dropped
    keyframe ends the text: the frames from there to the next good task keyframe get none.

    share: the part of the robot draws that carry labels. set_share() measures the part of the frames
    that have some and passes that many of their draws; the order of the frames stays as it is."""

    COLS = ["episode_index", "frame", "is_task", "memory_in", "effort", "think", "subtask", "memory_out", "motion",
            "latest_subtask", "split", "chain_id", "chain_len", "position", "instruction", "objects"]

    def __init__(self, path, split="train", seed=0, done_last=False):
        """done_last: only an episode's last task keyframe may say that the task is over. The labels tick the
        step off as soon as the object is in place, a keyframe or more before the end in 58% of the episodes,
        and a policy that reads "done" that early stops too soon. So every earlier label loses its claims
        (strip_claims): its step is open again, a subtask "done" becomes the last real one, and the memory
        read in never says done. The last keyframe keeps its label as it is. Without done_last nothing changes."""
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        path = Path(path)
        files = [path] if path.is_file() else sorted(path.rglob("*.parquet"))
        if not files:
            raise SystemExit(f"--reasoning: no parquet files under {path.name}")
        want = {"train": "train", "val": "validation"}[split]
        self.seed, self.gate, self.stats = seed, 1.0, Counter()
        raw, steps = {}, {}
        for f in files:
            t = pq.read_table(f, columns=self.COLS)
            for r in t.filter(pc.equal(t["split"], want)).drop_columns(["split"]).to_pylist():
                raw.setdefault(int(r["episode_index"]), []).append(r)
                if r["is_task"] and r["chain_id"] not in steps:
                    steps[r["chain_id"]] = [l[4:] for l in split_memory(r["memory_out"])[1]]
        cleaner, self.by, self.done_last = CleanRow(), {}, done_last
        for ep, rows in raw.items():
            rows.sort(key=lambda r: r["frame"])
            out, was_done, seen_task = [], False, False
            end = max((i for i, r in enumerate(rows) if r["is_task"]), default=-1)      # the last task keyframe
            subtask = event = None            # the latest ones that do not claim the end
            for i, r in enumerate(rows):
                plan, pos = steps.get(r["chain_id"], []), int(r["position"])
                r["own_step"] = plan[pos] if pos < len(plan) else ""
                r["other_steps"] = plan[:pos] + plan[pos + 1:]
                got = cleaner.clean(r, r["is_task"] and not seen_task, was_done and not done_last)
                if done_last and isinstance(got, dict):
                    if r["is_task"] and got["subtask"] == "done" and i < end and not _OVER_SUBTASK.fullmatch(r["subtask"] or "done"):
                        got["subtask"] = r["subtask"] if not foreign_words(r) else "done"
                    got = self.early(got, i == end, i < end, subtask, event)
                    if isinstance(got, dict) and got["is_task"] and i < end:
                        subtask, event = got["subtask"], split_memory(got["memory_out"])[0]
                if isinstance(got, dict) and not got["is_task"] and not (out and out[-1][1] is not None):
                    got = "after a dropped one"          # its memory and subtask are gone
                if r["is_task"]:
                    lines = split_memory(r["memory_out"])[1]
                    was_done = was_done or (pos < len(lines) and lines[pos].startswith("[x] "))
                    seen_task = True
                self.stats["rows"] += 1
                if isinstance(got, dict):
                    self.stats["kept"] += 1
                    self.stats["trimmed"] += any(got[k] != r[k] for k in ("memory_in", "think", "memory_out", "motion", "subtask"))
                    out.append((int(r["frame"]), {k: got[k] for k in ("is_task", "memory_in", "effort", "think", "subtask",
                                                                    "memory_out", "motion")}))
                else:
                    self.stats[got] += 1
                    out.append((int(r["frame"]), None))
            if any(r is not None for _, r in out):
                self.by[ep] = out
        if not self.by:
            raise SystemExit(f"--reasoning: no {want} rows under {path.name}")

    def early(self, r, last, before, subtask, event):
        """A cleaned row for done_last. last: the episode's last task keyframe; before: one before it."""
        r = dict(r)
        if r["is_task"] and split_memory(r["memory_in"])[1]:      # what it reads was written earlier
            was = r["memory_in"]
            r["memory_in"] = open_step(was, event)
            if r["memory_in"] is None:
                return "only a claim"
            self.stats["claims: memory read in"] += r["memory_in"] != was
        if not before:
            self.stats["last keyframes that say done"] += last and r["subtask"] == "done"
            return r
        over = r["is_task"] and (step_done(r["memory_out"]) or r["subtask"] == "done")
        old, r["motion"] = r["motion"], strip_claims(r["motion"], over)
        self.stats["claims: motion"] += r["motion"] != old
        if not r["motion"] or ("Goal:" in old and "Goal:" not in r["motion"]):
            return "only a claim"
        if not r["is_task"]:
            return r
        self.stats["early done keyframes"] += over
        for k, new in (("think", strip_claims(r["think"], over)), ("memory_out", open_step(r["memory_out"], event)),
                       ("subtask", subtask if _OVER_SUBTASK.fullmatch(r["subtask"] or "done") else r["subtask"])):
            if not new:
                return "only a claim"
            self.stats[f"claims: {k}"] += new != r[k]
            r[k] = new
        return r

    def __contains__(self, ep):
        return int(ep) in self.by

    def labelled(self, frames):
        """Per row of a BridgeFrames: 0 no text, 1 context only, 2 a keyframe (it writes text)."""
        out = np.zeros(len(frames.ep), np.int8)
        starts = np.flatnonzero(np.r_[True, frames.ep[1:] != frames.ep[:-1]])
        for s in starts:
            rows = self.by.get(int(frames.ep[s]))
            if rows is None:
                continue
            L, first = int(frames.row_len[s]), int(frames.frame[s])
            for (fr, r), nxt in zip(rows, [f for f, _ in rows[1:]] + [first + L]):
                if r is not None:
                    out[s + max(fr - first, 0):s + min(nxt - first, L)] = 1
                    if 0 <= fr - first < L:
                        out[s + fr - first] = 2
        return out

    def keyframes(self, frames):
        """The rows of a BridgeFrames that are keyframes (they write text)."""
        return np.flatnonzero(self.labelled(frames) == 2)

    def set_share(self, frames, share, weights=None):
        """Let labels through on so many of the labelled draws that `share` of all robot draws carry them.
        weights: how often each row is drawn, if not all alike. Returns (the part of the drawn frames with labels, the part with written text, the gate)."""
        lab = self.labelled(frames)
        have = float(np.average(lab > 0, weights=weights))
        self.gate = min(1.0, share / have) if have else 1.0
        return have, float(np.average(lab == 2, weights=weights)), self.gate

    def at(self, ep, j):
        """The labels at frame j: its own keyframe ("task" or "motion"), else the latest one as "context"."""
        last_task, here = None, None
        for fr, r in self.by.get(int(ep), ()):
            if fr > j:
                break
            here = (fr, r)
            last_task = None if r is None else r if r["is_task"] else last_task
        if here is None or here[1] is None or last_task is None:
            return None
        fr, r = here
        role = ("task" if r["is_task"] else "motion") if fr == j else "context"
        if role == "task":
            return dict(r, role=role)
        return dict(role=role, memory_in=last_task["memory_out"], subtask=last_task["subtask"], motion=r["motion"])

    def pieces(self, r, mode, rng=None):
        """[(text, written?, cap)] for the labels r and a mode (full, subtask or none)."""
        if r is None or mode == "none":
            return []
        write = r["role"] in ("task", "motion")
        sub = (f"<subtask>{(r['subtask'] or '').strip().lower()}</subtask>\n", CAPS["subtask"])
        if mode == "subtask":
            return [(sub[0], write, sub[1])]
        mem = r["memory_in"]
        motion = RF.render_motion(r["motion"]) + "\n"
        if r["role"] != "task":
            return [(mem + "\n", False, CAPS["memory"]), (sub[0], False, sub[1]), (motion, write, CAPS["motion"])]
        if rng is not None and rng.random() < CORRUPT_MEMORY:
            mem = corrupt_memory(mem, rng)
        return [(mem + "\n", False, CAPS["memory"]),
                (f"<effort>{r['effort'] or 'low'}</effort>\n", True, CAPS["effort"]),
                (f"<think>{r['think']}</think>\n", True, CAPS["think"]), (sub[0], True, sub[1]),
                (r["memory_out"] + "\n", True, CAPS["memory"]), (motion, True, CAPS["motion"])]

    def draw(self, p, ep, j, draw=None):
        """[(token ids, written?)] for frame j. draw: the draw number, which seeds the share, the mode and
        the wrong memory, so a resumed run sees the same text; None (validation): the full text."""
        r = self.at(ep, j)
        if r is None:
            return []
        rng, mode = None, "full"
        if draw is not None:
            rng = np.random.default_rng((self.seed, 9, int(draw)))
            if rng.random() >= self.gate:
                return []
            u = rng.random()
            mode = "full" if u < REASON_SPLIT[0] else "subtask" if u < REASON_SPLIT[0] + REASON_SPLIT[1] else "none"
        return [(p.ids(text)[:cap], written) for text, written, cap in self.pieces(r, mode, rng)]


LONG = 64          # tokens above the median length: such a sample goes with the long ones


def regroup_robot(bs, micro, pad_id):
    """The robot micro-batches of one step, sorted by length and cut again, with one cut more where the
    long texts begin: about one sample in ten has 400 tokens or more on top of 110, and they would
    otherwise pad a whole micro-batch to their length. len(bs) + 1 micro-batches come out, the odd one empty (None)
    when the step has no long text. Every loss is a sum over the whole batch, so the step is the
    same up to which sample gets which noise."""
    L = max(b["ids"].shape[1] for b in bs)
    fills = dict(ids=pad_id, kind=V.KIND_PAD, attn=0, fast_tgt=-100, fast_code=-1, reason_tgt=-100, read_mask=False)
    cat = {k: torch.cat([F.pad(b[k], (0, L - b[k].shape[1]), value=fills[k]) if k in fills else b[k] for b in bs])
           for k in bs[0] if k != "pos"}
    n = cat["attn"].sum(1)
    order = torch.sort(n, stable=True).indices
    first_long = int((n <= n.median() + LONG).sum())
    cuts = sorted({*range(0, len(order), micro), first_long, len(order)})
    out = []
    for s, e in zip(cuts, cuts[1:]):
        sel = order[s:e]
        m = int(n[sel].max())
        b = {k: (v[sel, :m] if k in fills else v[sel]) for k, v in cat.items()}
        b["pos"] = torch.arange(m).expand(len(sel), m).contiguous()
        out.append(b)
    return out + [None] * (len(bs) + 1 - len(out))


@torch.no_grad()
def validate_reasoning(vla, bs, device, amp):
    """The reasoning text loss and token accuracy on held-out keyframes, with the full text."""
    vla.eval()
    s = n = c = 0
    for i, b in enumerate(bs):
        b = B.to_device(b, device)
        with amp:
            o = vla.robot_loss(b, torch.Generator().manual_seed(30_000 + i), vit=False)
        s, n, c = s + o["reason_sum"].item(), n + o["reason_n"], c + o["reason_correct"]
    vla.train()
    return dict(reason=s / max(n, 1), reason_acc=c / max(n, 1))


# ---------- The value expert ----------
class ValueExpert(nn.Module):
    """pi-1's value expert (section 3.4) in the action expert's layout: one layer per LM layer, each
    reading that layer's keys and values (gradient stopped) beside its own. Its tokens: a learned V
    token, the action chunk and a learned Q token. V sees the prefix and itself; the actions see the
    prefix and each other; Q sees the prefix, the actions and itself."""

    def __init__(self, n_layers, width, heads, kv_heads, head_dim, mlp, bins=N_BINS):
        super().__init__()
        self.v_tok = nn.Parameter(torch.randn(width) * 0.02)
        self.q_tok = nn.Parameter(torch.randn(width) * 0.02)
        self.action_in = nn.Linear(V.ACT_DIM, width)
        self.layers = nn.ModuleList(V.ExpertLayer(width, heads, kv_heads, head_dim, mlp) for _ in range(n_layers))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.v_head, self.q_head = nn.Linear(width, bins), nn.Linear(width, bins)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in (self.v_head, self.q_head):     # a flat distribution at the start
            nn.init.zeros_(m.weight)

    def context(self, kv, positions, read_mask, rope):
        return V.ActionExpert.context(self, kv, positions, read_mask, rope, insulate=True)

    def forward(self, ctx, actions, plen, rope):
        """V and Q logits [B, bins]. actions [B, chunk, 7], normalised; plen [B], the prefix lengths."""
        n, C = actions.shape[:2]
        x = torch.cat([self.v_tok.expand(n, 1, -1), self.action_in(actions.to(self.v_tok.dtype)),
                       self.q_tok.expand(n, 1, -1)], 1)
        T = C + 2
        cos, sin = rope(x, plen[:, None].to(x.device) + torch.arange(T, device=x.device)[None])
        own = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        own[0, 0] = True
        own[1:C + 1, 1:C + 1] = True
        own[C + 1, 1:] = True
        rm = ctx["read_mask"]
        mask = torch.cat([rm[:, None, None, :].expand(n, 1, T, rm.shape[1]), own.expand(n, 1, T, T)], dim=-1)
        for layer, (k, v) in zip(self.layers, ctx["kv"]):
            x = layer(x, k, v, cos, sin, mask)
        h = self.norm(x)
        return self.v_head(h[:, 0]).float(), self.q_head(h[:, C + 1]).float()


def build_value(lm, s):
    """The value expert of vla.build(value=...): 16 query heads, width 512 (small models: 16)."""
    tiny = lm.width < 256
    return ValueExpert(lm.n_layers, 16 if tiny else s["width"], lm.heads if tiny else VALUE_HEADS, lm.kv_heads,
                       lm.head_dim, 32 if tiny else s["mlp"])


def two_hot(x, n=N_BINS):
    """Values in [-1, 0] -> [..., n] two-hot distributions on the bins."""
    pos = (x.float().clamp(-1, 0) + 1) * (n - 1)
    lo = pos.floor().clamp(0, n - 1)
    hi, w = (lo + 1).clamp(max=n - 1), pos - lo
    out = torch.zeros(*x.shape, n, device=x.device)
    out.scatter_add_(-1, lo.long()[..., None], (1 - w)[..., None])
    out.scatter_add_(-1, hi.long()[..., None], w[..., None])
    return out


def atoms(device, n=N_BINS):
    return torch.linspace(-1.0, 0.0, n, device=device)


def project(probs, shift):
    """The distribution of shift + Z (Z ~ probs over the bins), clipped and put back onto the bins."""
    z = atoms(probs.device)[None] + shift[:, None].float()
    with torch.autocast(probs.device.type, enabled=False):
        return torch.einsum("bi,bij->bj", probs.float(), two_hot(z))


def expectation(logits):
    return (logits.float().softmax(-1) * atoms(logits.device)).sum(-1)


def scaled_return(frame, ep_len, success, t_ref):
    """The time to go in units of t_ref, the typical length in seconds of a success of that task, times
    ALPHA, minus FAIL at a failed end, clipped to [-1, 0]."""
    g = -ALPHA * (ep_len - 1 - frame) / FPS / t_ref - (0.0 if success else FAIL)
    return float(np.clip(g, -1.0, 0.0))


def task_text(text):
    return " ".join(str(text or "").split()).lower().rstrip(".").strip()


def reference_times(seconds, task, success, min_eps=5):
    """{episode: the median seconds of the successes of its task}, or of every success of the source
    when the task has fewer than min_eps."""
    by, ok = {}, [e for e in seconds if success[e]]
    for e in ok:
        by.setdefault(task[e], []).append(seconds[e])
    base = float(np.median([seconds[e] for e in ok]))
    med = {t: float(np.median(v)) for t, v in by.items() if len(v) >= min_eps}
    return {e: max(med.get(task[e], base), 0.2) for e in seconds}


# ---------- The value expert's data ----------
class SoarFrames:
    """The packed SOAR store (tools/soar/soar_pack.py) as a flat list of frames, in v1's units: its
    statistics are Bridge's, which the constructor checks against the normaliser of the run."""

    def __init__(self, folder, split, norm, source="soar"):      # sim_practice, for value_gates.py, has the same layout
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        self.dir, self.norm = Path(folder), norm
        info = json.loads((self.dir / "meta" / "info.json").read_text())
        if info.get("source") != source or (source == "soar" and not info.get("value_only")):
            raise SystemExit(f"--value-soar is not the packed {source} store")
        st = json.loads((self.dir / "meta" / "stats.json").read_text())["keys"][source]
        for part, lo, hi in (("action", norm.a_lo, norm.a_hi), ("state", norm.s_lo, norm.s_hi)):
            if not (np.allclose(st[part]["p01"][:6], lo, atol=1e-6) and np.allclose(st[part]["p99"][:6], hi, atol=1e-6)):
                raise SystemExit(f"--value-soar: the store's {part} statistics are not this run's Bridge statistics")
        et = pq.read_table(self.dir / "meta" / "episodes.parquet")
        et = et.filter(pc.equal(et["split"], split)).sort_by("episode")
        eps = et["episode"].to_pylist()
        self.episode_instruction = dict(zip(eps, et["instruction"].to_pylist()))
        self.success = dict(zip(eps, et["success"].to_pylist()))
        self.group = dict(zip(eps, et["match_group"].to_pylist()))
        parts = []
        for shard in sorted(set(et["shard"].to_pylist())):
            t = pq.read_table(self.dir / "data" / f"shard-{shard:04d}.parquet",
                              columns=["episode", "row", "state", "action", "jpeg_offset", "jpeg_size"])
            t = t.filter(pc.is_in(t["episode"], pa.array(eps)))
            parts.append(t.append_column("shard", pa.array(np.full(len(t), shard, np.int16))))
        t = pa.concat_tables(parts).sort_by([("episode", "ascending"), ("row", "ascending")])
        vec = lambda k: t[k].combine_chunks().flatten().to_numpy().reshape(len(t), -1).astype(np.float32)
        self.ep, self.frame = t["episode"].to_numpy().astype(np.int32), t["row"].to_numpy().astype(np.int32)
        self.state, self.action = vec("state"), vec("action")
        self.shard, self.offset, self.size = (t[k].to_numpy() for k in ("shard", "jpeg_offset", "jpeg_size"))
        starts = np.flatnonzero(np.r_[True, self.ep[1:] != self.ep[:-1]])
        lengths = np.diff(np.r_[starts, len(self.ep)])
        self.row_start = np.repeat(starts, lengths).astype(np.int64)
        self.row_len = np.repeat(lengths, lengths).astype(np.int32)
        if not (self.frame == np.arange(len(self.ep)) - self.row_start).all():
            raise SystemExit("--value-soar: rows are not 0..n-1 in order")
        self._fds, self._pid = {}, None

    def __len__(self):
        return len(self.ep)

    def image(self, i):
        import io
        from PIL import Image
        if self._pid != os.getpid():          # a forked worker opens its own files
            self._fds, self._pid = {}, os.getpid()
        k = int(self.shard[i])
        if k not in self._fds:
            self._fds[k] = os.open(self.dir / "frames" / f"shard-{k:04d}.tar", os.O_RDONLY)
        data = os.pread(self._fds[k], int(self.size[i]), int(self.offset[i]))
        return np.array(Image.open(io.BytesIO(data)).convert("RGB"))

    def __getitem__(self, i):
        s, L, j, ep = int(self.row_start[i]), int(self.row_len[i]), int(self.frame[i]), int(self.ep[i])
        idx = np.arange(j, j + V.CHUNK)
        return dict(image=self.image(i), state=self.norm.state7(self.state[i, :7]),
                    actions=self.norm.action(self.action[s + np.minimum(idx, L - 1), :7]), action_mask=idx < L,
                    instruction=self.episode_instruction[ep], episode=ep, frame=j)


def _order(pool, seed, start):
    """A fresh random order of the pool on every pass, from any position."""
    n, pos = len(pool), int(start)
    while True:
        epoch, k = divmod(pos, n)
        for i in pool[np.random.default_rng((*seed, epoch)).permutation(n)[k:]]:
            yield int(i)
        pos = (epoch + 1) * n


class ValueOrder(Sampler):
    """(source, row, draw number), step by step: n_bridge Bridge frames, then n_soar SOAR frames in fours:
    a frame of a success and the frame TD_STEP later, then the same from a failure of the same match group
    (the same robot, scene and objects). Any step can be the first. With several GPUs (ranks.py) each
    takes every world-th Bridge frame and every world-th four."""

    def __init__(self, bridge, soar, seed, n_bridge, n_soar, step=0, rank=0, world=1):
        if n_soar % (4 * world) or n_bridge % world:
            raise ValueError("the SOAR frames of a value batch come in fours, and both parts split evenly over the GPUs")
        self.rank, self.world = rank, world
        self.nb, self.ns, self.seed, self.step, self.n_bridge = n_bridge, n_soar, seed, int(step), len(bridge)
        ok = np.fromiter((soar.success[int(e)] for e in soar.ep), bool, len(soar.ep))
        pair = soar.frame + TD_STEP < soar.row_len           # the partner is in the same episode
        self.wins, self.fails = np.flatnonzero(ok & pair), np.flatnonzero(~ok & pair)
        groups = np.array([soar.group[int(e)] for e in soar.ep[self.fails]])
        self.by_group = {g: self.fails[groups == g] for g in np.unique(groups)}
        self.group_of = lambda i: soar.group[int(soar.ep[i])]

    def __iter__(self):
        k, u = self.step, self.ns // 4
        demos = _order(np.arange(self.n_bridge), (self.seed, 101), k * self.nb)
        wins = _order(self.wins, (self.seed, 102), k * u)
        while True:
            n = k * (self.nb + self.ns)
            for q in range(self.nb):
                i = next(demos)
                if q % self.world == self.rank:
                    yield "bridge", i, n
                n += 1
            for q in range(u):
                i = next(wins)
                pool = self.by_group.get(self.group_of(i), self.fails)
                j = int(pool[np.random.default_rng((self.seed, 103, k * u + q)).integers(len(pool))])
                for row in (i, i + TD_STEP, j, j + TD_STEP):
                    if q % self.world == self.rank:
                        yield "soar", row, n
                    n += 1
            k += 1


class ValueSamples(Dataset):
    """The value expert's samples: a v1 robot prefix (image, instruction, state; no FAST, no reasoning)
    with the data's action chunk and the return to go. Two kinds of made-up failures are drawn from the
    draw number: with probability `wrong` the frame gets another instruction of its source and the
    failure return, so V and Q must read the instruction; with probability `negatives` Q also sees a
    perturbed copy of the chunk (perturb), trained to the failure return, so it must read the actions."""

    def __init__(self, bridge, soar, prompter, augment=None, wrong=0.15, negatives=0.25, seed=0):
        self.src, self.p, self.augment = dict(bridge=bridge, soar=soar), prompter, augment
        self.wrong, self.negatives, self.seed = wrong, negatives, seed
        self.t_ref, self.texts = {}, {}
        for name, f in self.src.items():
            st = np.flatnonzero(np.r_[True, f.ep[1:] != f.ep[:-1]])
            eps = [int(e) for e in f.ep[st]]
            task = {e: task_text(f.episode_instruction[e]) for e in eps}
            sec = {e: (int(L) - 1) / FPS for e, L in zip(eps, f.row_len[st])}
            self.t_ref[name] = reference_times(sec, task, {e: self.success(name, e) for e in eps})
            self.texts[name] = sorted(set(task.values()) - {""})

    def success(self, name, ep):
        return True if name == "bridge" else bool(self.src["soar"].success[ep])      # Bridge: demonstrations

    def __len__(self):
        return sum(len(f) for f in self.src.values())

    def __getitem__(self, key):
        name, i, draw = key
        f = self.src[name]
        s = f[i]
        ep, j, L = int(s["episode"]), int(s["frame"]), int(f.row_len[i])
        rng = np.random.default_rng((self.seed, 61, int(draw)))
        text, ok, wrong = s["instruction"], self.success(name, ep), ""
        if rng.random() < self.wrong:
            other = self.texts[name][int(rng.integers(len(self.texts[name])))]
            if other != task_text(text):
                text, ok, wrong = other, False, other
        image = s["image"] if self.augment is None else self.augment(s["image"], draw)
        t_ref = self.t_ref[name][ep]
        ex = B.robot_example(self.p, text, None)
        ex.update(image=image, state=s["state"].astype(np.float32), actions=s["actions"].astype(np.float32),
                  action_mask=s["action_mask"], index=int(i), pad_id=self.p.pad_id, v_frame=j,
                  v_ep=zlib.crc32(f"{name}/{ep}/{wrong}".encode()), v_ok=ok, v_wrong=bool(wrong), v_soar=name == "soar",
                  v_return=scaled_return(j, L, ok, t_ref), v_fail=scaled_return(j, L, False, t_ref),
                  v_reward=-ALPHA * TD_STEP / FPS / t_ref,
                  v_neg=bool(not wrong and rng.random() < self.negatives), v_seed=int(rng.integers(1 << 62)))
        return ex


def value_collate(samples):
    out = B.collate(samples)
    for k in ("v_return", "v_fail", "v_reward"):
        out[k] = torch.tensor([s[k] for s in samples], dtype=torch.float32)
    for k in ("v_ok", "v_wrong", "v_soar"):
        out[k] = torch.tensor([s[k] for s in samples])
    nxt = [-1] * len(samples)          # the TD partner (SOAR only): the next sample, if it is the same episode one step on
    for i, (a, b) in enumerate(zip(samples, samples[1:])):
        if a["v_soar"] and a["v_ep"] == b["v_ep"] and b["v_frame"] == a["v_frame"] + TD_STEP:
            nxt[i] = i + 1
    out["v_next"] = torch.tensor(nxt)
    idx = [i for i, s in enumerate(samples) if s["v_neg"]]
    out["neg_idx"] = torch.tensor(idx, dtype=torch.long)
    out["neg_actions"] = (torch.stack([perturb(out["actions"], out["action_mask"], i, samples) for i in idx]) if idx
                          else out["actions"][:0])
    return out


def perturb(actions, mask, r, samples):
    """A perturbed copy of row r's chunk (run v2's edits, after ACWM-RM, arXiv 2610.32222): with
    probability NEG_OTHER the chunk of another episode; else, in the whole chunk or in 1 to 3 windows of
    it, some of: noise, a wrong scale, a wrong gripper, steps out of order. It always moves by at least
    NEG_MIN per valid step (root mean square)."""
    g = np.random.default_rng((samples[r]["v_seed"], 73))
    a = actions[r].numpy()
    x, C = a.copy(), len(a)
    valid = max(int(mask[r].sum()), 1)
    others = [i for i, s in enumerate(samples) if s["v_ep"] != samples[r]["v_ep"]]
    if others and g.random() < NEG_OTHER:
        x = actions[int(g.choice(others))].numpy().copy()
    else:
        win = np.zeros(C, bool)
        if g.random() < 0.3:
            win[:valid] = True
        else:
            for _ in range(int(g.integers(1, 4))):
                n = min(int(g.integers(1, C)), valid)
                at = int(g.integers(0, valid - n + 1))
                win[at:at + n] = True
        w, ops = np.flatnonzero(win), g.random(4) < 0.5
        if not ops.any():
            ops[g.integers(4)] = True
        either = lambda p, q: g.uniform(*(p if g.random() < 0.5 else q))
        if ops[0]:
            x[w, :6] += g.uniform(0.25, 2.5) * NEG_STD * g.standard_normal((len(w), 6))
        if ops[1]:
            x[w, :6] *= either((0.4, 0.8), (1.2, 1.6))
        if ops[2]:
            x[w, 6] = 1 - x[w, 6] if g.random() < 0.25 else np.clip(x[w, 6] * either((0.3, 0.7), (1.3, 2.0)), 0, 1)
        if ops[3] and len(w) > 1:
            k = int(g.integers(3))
            x[w] = x[w[::-1] if k == 0 else g.permutation(w) if k == 1 else np.roll(w, int(g.integers(1, len(w))))]
    rms = lambda d: float(np.sqrt((d[:valid] ** 2).mean()))
    d = x - a
    if rms(d) < NEG_MIN:
        if rms(d) < 1e-6:
            d = g.standard_normal(a.shape)
        x = a + d * (NEG_MIN / rms(d))
    return torch.from_numpy(x.astype(np.float32))


# ---------- The value step ----------
class SlowValue(nn.Module):
    """The slow copy of the value expert, for the TD targets. Never trained by the optimiser."""

    def __init__(self, value):
        super().__init__()
        self.value = copy.deepcopy(value)
        for p in self.value.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, value, decay):
        torch._foreach_lerp_(list(self.value.parameters()), list(value.parameters()), 1.0 - decay)


def _more(ctx, idx):
    """The context with the rows idx once more at the end."""
    add = lambda t: torch.cat([t, t[idx]])
    return dict(kv=[(add(k), add(v)) for k, v in ctx["kv"]], read_mask=add(ctx["read_mask"]))


def value_loss(vla, b, slow=None):
    """The value terms of a micro-batch: the summed cross-entropy of V and Q against the TD target (the
    slow copy's V one step on, shifted by the reward) or, without a partner in the batch, the return to
    go; and of Q(s, perturbed chunk) against the failure return. The backbone runs without a graph."""
    with torch.no_grad():
        _, kv = vla.lm(vla.lm_inputs(b, train_vision=False), b["attn"], b["pos"], capture=True)
    ctx = vla.value.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
    n, idx, plen = len(b["ids"]), b["neg_idx"], b["prefix_len"]
    acts = torch.cat([b["actions"], b["neg_actions"]])
    vl, ql = vla.value(_more(ctx, idx), acts, torch.cat([plen, plen[idx]]), vla.lm.rope)
    vl, ql, qneg = vl[:n], ql[:n], ql[n:]
    tgt = two_hot(b["v_return"])
    i = (b["v_next"] >= 0).nonzero().squeeze(1)
    if slow is not None and len(i):
        with torch.no_grad():
            ev, _ = slow.value(slow.value.context(kv, b["pos"], b["read_mask"], vla.lm.rope), b["actions"], plen, vla.lm.rope)
        tgt[i] = project(ev[b["v_next"][i]].softmax(-1), b["v_reward"][i])
    ce = lambda t, lg: -(t * lg.log_softmax(-1)).sum()
    total = ce(tgt, vl) + ce(tgt, ql) + ce(two_hot(b["v_fail"][idx]), qneg)
    gap = (expectation(ql.detach()[idx]) - expectation(qneg.detach())).sum()
    return dict(value_sum=total, value_n=n, td_n=len(i), neg_n=len(idx), neg_gap=float(gap), v=expectation(vl.detach()),
                q=expectation(ql.detach()))


def auroc(score, ok):
    """The chance that a random success scores above a random failure."""
    a, b = score[ok], score[~ok]
    if not len(a) or not len(b):
        return float("nan")
    return float(((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean()))


@torch.no_grad()
def validate_value(vla, loader, device, amp):
    """On held-out frames: the loss against the return to go, how well V and Q tell SOAR's successes from its
    failures (AUROC; 0.5 is chance), and by how much Q prefers the recorded chunk to a perturbed copy."""
    vla.eval()
    s = n = gap = m = 0
    v, q, ok = [], [], []
    for b in loader:
        b = B.to_device(b, device)
        with amp:
            o = value_loss(vla, b)
        s, n, gap, m = s + float(o["value_sum"]), n + o["value_n"], gap + o["neg_gap"], m + o["neg_n"]
        pick = b["v_soar"] & ~b["v_wrong"]
        v.append(o["v"][pick].float().cpu().numpy())
        q.append(o["q"][pick].float().cpu().numpy())
        ok.append(b["v_ok"][pick].cpu().numpy())
    vla.train()
    ok = np.concatenate(ok)
    return dict(value=s / max(n, 1), v_auroc=auroc(np.concatenate(v), ok), q_auroc=auroc(np.concatenate(q), ok),
                q_gap=gap / max(m, 1))


# ---------- Run time ----------
@torch.no_grad()
def best_of(vla, b, noise, steps=10):
    """N chunks for one sample from N noises [N, chunk, 7], in one batched flow after one LM pass, and
    the one with the highest E[Q(s, a)] (V-GPS's greedy choice, arXiv 2410.13816). Q scores what the robot
    would be sent: the chunk clipped to the training range. Returns (chunk [1, chunk, 7], scores [N], index)."""
    N = len(noise)
    _, kv = vla.lm(vla.lm_inputs(b, train_vision=False), b["attn"], b["pos"], capture=True)
    wide = lambda c: dict(kv=[(k.expand(N, -1, -1, -1), v.expand(N, -1, -1, -1)) for k, v in c["kv"]],
                          read_mask=c["read_mask"].expand(N, -1))
    bn = {k: b[k].expand(N, *b[k].shape[1:]) for k in ("state", "act_pos")}
    x = vla.sample_actions(bn, noise, steps=steps, ctx=wide(vla.expert.context(kv, b["pos"], b["read_mask"], vla.lm.rope)))
    sent = torch.cat([x[..., :6].clamp(-1, 1), x[..., 6:].clamp(0, 1)], -1)
    ctx = wide(vla.value.context(kv, b["pos"], b["read_mask"], vla.lm.rope))
    q = expectation(vla.value(ctx, sent, b["prefix_len"].expand(N), vla.lm.rope)[1])
    k = int(torch.nan_to_num(q, nan=-math.inf).argmax())
    return x[k:k + 1], q, k


def extra_noise(first, n):
    """The other n - 1 noises of a best-of-N call, drawn from a seed made of the client's own noise, so an
    eval gives the same chunks when it runs again. The client's noise stays the first."""
    g = torch.Generator().manual_seed(zlib.crc32(first.detach().cpu().numpy().tobytes()))
    return torch.cat([first.cpu(), torch.randn(n - 1, *first.shape[1:], generator=g)])
