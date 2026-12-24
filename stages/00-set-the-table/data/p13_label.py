# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["httpx==0.28.1", "numpy==2.5.5", "pyarrow==26.0.1", "orjson==3.13.0", "pillow==13.0.0"]
# ///
"""P13 label: write the reasoning text with an open-weights model through an OpenAI-compatible API (docs/reasoning.md).

The labeller is Qwen 3.5 397B (Qwen/Qwen3.5-397B-A17B, Apache-2.0), served behind an
OpenAI-compatible chat-completions endpoint. We do not label with Claude: Anthropic's terms forbid
training a model on its outputs without prior authorization (docs/reasoning.md, "Labeller").

One request per chain (a chain of one for a lone episode). The request holds a fixed system prompt
(the format, the rules, a worked example and the reply's JSON schema), then for every keyframe of
the chain its id, its hints and its 256 x 256 frame as a JPEG data URL. The reply is a JSON object:
the chain's task, its object names, per-episode flags, one task step per task keyframe and one
motion text per motion keyframe. The model never writes coordinates; it names objects in braces and
p13_check.py fills the points from p13_detect.py.

Two thinking modes, each in its own folder derived/reason/label-<mode>/:
  off      the chat template's thinking switched off (chat_template_kwargs.enable_thinking = false)
  medium   thinking on, capped at --think-budget tokens (default 2,048; the server rejects
           reasoning_effort for this model, so the budget is the effort control)

  run      label every chain that has no valid reply yet (safe to stop and rerun), in
           reason_io.chain_order: chains of 2+ episodes first, then single episodes. A chain waits
           until the detector has finished its hints (sharded detector runs report the chains they
           finished); the run sleeps while it waits. At most
           --workers requests at once (default 4, at most 64). --max-episodes takes only the first
           whole chains holding that many episodes (a first batch); --max-minutes stops sending new
           chains after that time (a concurrency test). A request that fails with a rate limit, a server
           error or a timeout waits and tries again (exponential backoff, at most 5 tries). A reply
           that fails reason_format.validate goes back once with its list of problems. After 8
           chains in a row fail, the run pauses 15 minutes; after 4 such pauses with no success it
           stops. It also stops when more than a third of all chains tried (60 or more) failed, or
           when the input or output tokens of all jobs together pass --max-input-tokens or
           --max-output-tokens. A file STOP in the mode's folder stops it before it starts.
  status   print the counts and tokens so far.

Outputs in the mode's folder: status.json (chains done, failed and left, tokens in and out against
the caps, fail rate, chains per hour in this job and the ETA; rewritten every 25 chains), attempts.jsonl (every attempt: chain, try, seconds, usage, finish
reason, the reply text, its problems), replies.jsonl (the best reply per chain, read by
p13_check.py --run <mode>), expect.json (the ids each chain must answer).

The key and the endpoint are read at run time from ~/.config/open-pi/elm_key and
~/.config/open-pi/elm_base_url (or $OPI_LLM_KEY and $OPI_LLM_BASE_URL). Neither is ever printed,
logged or written: error texts are scrubbed of both before they are shown or stored.

Run from the repo root:
  uv run stages/00-set-the-table/data/p13_label.py run --mode off --max-chains 30
  uv run stages/00-set-the-table/data/p13_label.py run --mode medium --max-chains 30
"""
import argparse
import base64
import collections
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

import reason_format as rf
from common import Paths, atomic_write_json, banner, clean_subtask
from reason_io import FrameStore, chain_order, hint_files, hints_ready, reason_dir, take_episodes

MODEL = "Qwen/Qwen3.5-397B-A17B-FP8"
MAX_TOKENS = 12000          # the visible reply; a 13-keyframe chain needs about 3,000
THINK_BUDGET = 2048
WORKERS = 4                 # default requests at once
MAX_WORKERS = 64            # the most we allow (16 was clean on 2026-12-21; 32+ under test)
TRIES = 5
TIMEOUT = 900
CFG = Path("~/.config/open-pi").expanduser()

SYSTEM = """You write reasoning labels for a robot dataset that teaches a small vision-language-action model to think before it acts.

THE DATA. A WidowX arm with a two-finger gripper works on toy kitchens and tabletops (BridgeData V2), filmed by one fixed camera at 5 frames a second. You get the keyframes of one chain: one episode, or several episodes recorded back to back in the same scene, each with its own crowd-written instruction. Each keyframe comes with hints made by other models and trackers. Hints can be wrong. Trust the images first, then the hints.

THE FORMAT copies pi-1 (Physical Intelligence, 2026), section 3.5, "Multi-level embodied reasoning". In its words:
- Memory: "a plan section, in which the model keeps track of open and completed subtasks", and "a textual object memory, which lists task-relevant objects and summaries of their task-relevant state (e.g., fridge: both doors closed)". The model is conditioned "on the last inference's memory outputs" and trained "to predict an updated memory and plan, discarding any information that is no longer task relevant".
- Task-level reasoning: "It first describes the scene in terms of the task: where each relevant object is, what state it is in, and what each gripper holds. It then checks whether the most recent subtask was carried out and whether the active plan step is complete, citing visual evidence for each judgment. It also corrects the memory and plan wherever they disagree with the observation. Finally, it picks the next subtask after checking its preconditions, such as whether the target object is within reach and a gripper is free, and commits to it as a short language command."
- Motion-level reasoning: "it first describes the task-relevant state of the manipulated objects and their spatial and contact relations to the robot. It then states the goal for the next few seconds as a desired change in that state. Finally, it describes the motion of each hand" that achieves this goal.
- Effort: the model "predicts a reasoning-effort token that switches between fast, low-reasoning steps and slower, high-reasoning steps".
Our robot has one arm and one gripper, no base and no torso.

RULES FOR ALL TEXT
1. Never write a number or a coordinate anywhere, not even "two" as a digit. Refer to an object only as {name}, with braces, using a name from your "objects" list, and to the gripper as {gripper}. Our code adds the object's point after its first mention in each field. Use braces in "think" and "motion" for every object you mention. Never use braces in "subtask", "memory" or "chain_task".
2. "objects": the task-relevant objects of the whole chain, lower case, 1 to 4 words each, each name once. Prefer the names under "Known objects" when they fit what you see. You may add an object the hints miss, with a short plain name a detector can find ("red spoon", "silver pot"). Never list the robot, the arm, the gripper, the table, the counter or a wall.
3. Write each step as the robot at that moment: use what the images up to that keyframe show and that keyframe's hints. Never mention what happens later, except that a motion step's goal and gripper motion describe the next one to two seconds, which the hints give you.
4. Places: in "think", say where things are in the image (left, right, top, bottom, near the camera) or relative to other objects. Motion directions: in "motion", describe the gripper's motion with the words of the "move" hints, which are exact and computed from the robot's joint readings in the robot's own frame: forward, backward, left, right, up, down, tilt, rotate clockwise or counterclockwise, close gripper, open gripper. The camera may show these mirrored; copy the hint's direction words, not what the image seems to show.
5. Plain words, short sentences, present tense, no filler. Write every field in English, even when an instruction is in another language.

TASK STEPS (one per task-step id)
- "effort": "high" at the chain's first step, at the first step of each new episode, when the subtask changes, and after anything unexpected (a missed grasp, a slip, an object knocked over). Otherwise "low".
- "think": with high effort, two to four sentences, at most 70 words: (a) where the task-relevant objects are and what the gripper holds; (b) whether the last subtask worked, citing what the image shows ("the {spoon} sits between the fingers, clear of the {basket}"); (c) the preconditions of the next subtask (within reach, gripper free or holding the right object); (d) the choice. With low effort, one sentence of at most 20 words that confirms the ongoing subtask goes on ("{gripper} still carries the {spoon} toward the {tray}; keep going.").
- "subtask": a short command, lower case, at most 12 words, in the style of the steering hint ("grasp the spoon in the basket"). It carries out an open plan step: the step itself or a finer piece of it (reach, grasp, lift, carry, place, release, push, pull, open, close, fold). It must share an object or verb with an open plan step. Write exactly "done" only when every plan step of the whole chain is done. When an earlier episode's task is finished but later steps are open, the subtask starts the next open step instead.
- "memory": the memory after this step's check. The subtask is the command the robot carries out next, so it must belong to a plan step that is still open in this memory: when this keyframe shows a step finished, mark it done and pick the subtask from the next open step.
  - "event": one sentence of at most 20 words on what happened since the previous task step ("Picked up the spoon from the basket."). At the chain's first step, say what the scene shows at the start.
  - "done": one true or false for each step of the top-level "plan", in order. Mark a step true only when the image shows its goal reached, and never set a true step back to false. If an episode's task visibly fails, leave its step false and go on.
  - "objects": at most 6 lines, one per task-relevant object, each state at most 10 words: where it is, held or not, open or closed, folded or flat. Use only names from the "objects" list, never the gripper. Drop an object once it no longer matters.
- At the first step of a new episode, the scene continues from the previous episode: say in "think" whether the previous episode's step was reached, then start the new episode's step.

MOTION STEPS (one per motion-step id)
- "motion": three short parts, at most 45 words in all: (a) the state of the manipulated object and its contact with the gripper ("the {spoon} lies in the {basket}; the open {gripper} is just above it, no contact yet"); (b) the goal for the next one to two seconds as a change in that state ("get the fingers around the handle"); (c) the gripper's motion, from the move hints and the gripper path ("move down and slightly left, then close gripper").

PER EPISODE
- "instruction_matches_video": false if the instruction plainly describes something the video does not show (another object, another place, or a question rather than a task).
- "task_done_at_end": true if the episode's last keyframe shows the instruction's goal reached.

PLAN AND CHAIN TASK
- "plan": exactly one step per episode, in episode order: that episode's instruction as a clean command, at most 15 words, plain and correctly spelled, in English, no numbers. If the instruction does not match the video, describe what the robot does instead.
- "chain_task": one instruction for the whole chain, at most 60 words: the plan steps in order joined with "then".

EXAMPLE (a chain of two short episodes; the shape only, not its content)
{"chain_task":"put the spoon on the tray then move the cup into the basket","plan":["put the spoon on the tray","move the cup into the basket"],"objects":["spoon","tray","cup","basket"],"episodes":[{"episode":1,"instruction_matches_video":true,"task_done_at_end":true},{"episode":2,"instruction_matches_video":true,"task_done_at_end":true}],"task_steps":[{"id":"e1f00","effort":"high","think":"The {spoon} lies at the left and the {tray} is empty at the right. The open {gripper} is above the table, so it is free. The {spoon} is within reach: reach for it first.","subtask":"reach for the spoon","memory":{"event":"The spoon is on the table, the tray is empty, the cup stands by the basket.","done":[false,false],"objects":[{"name":"spoon","state":"on the table, left"},{"name":"tray","state":"empty, right"},{"name":"cup","state":"beside the basket"}]}},{"id":"e1f08","effort":"high","think":"The {spoon} is between the closed fingers and lifted clear of the table, so the grasp worked. The {tray} is still empty and within reach. Carry the {spoon} over it next.","subtask":"carry the spoon to the tray","memory":{"event":"Picked up the spoon.","done":[false,false],"objects":[{"name":"spoon","state":"held above the table"},{"name":"tray","state":"empty"},{"name":"cup","state":"beside the basket"}]}},{"id":"e1f15","effort":"high","think":"The {spoon} rests on the {tray} and the open {gripper} is above it, so the first step is reached. The {cup} stands beside the {basket}, and the gripper is free.","subtask":"reach for the cup","memory":{"event":"Put the spoon on the tray.","done":[true,false],"objects":[{"name":"spoon","state":"on the tray"},{"name":"cup","state":"beside the basket"},{"name":"basket","state":"empty"}]}},{"id":"e2f00","effort":"high","think":"A new episode starts in the same scene: the {spoon} is still on the {tray}, so its step stays done. The {cup} is within reach and the {gripper} is open. Grasp the {cup}.","subtask":"grasp the cup","memory":{"event":"The spoon stays on the tray; the cup is next.","done":[true,false],"objects":[{"name":"cup","state":"beside the basket"},{"name":"basket","state":"empty"}]}},{"id":"e2f08","effort":"high","think":"The {cup} sits inside the {basket} and the {gripper} is open above it, so the cup is placed. Every step is done.","subtask":"done","memory":{"event":"Moved the cup into the basket.","done":[true,true],"objects":[{"name":"cup","state":"in the basket"},{"name":"spoon","state":"on the tray"}]}}],"motion_steps":[{"id":"e1f00","motion":"The {spoon} lies on the table; the open {gripper} is high above it, no contact. Goal: bring the fingers to the handle. Move forward and down."},{"id":"e1f04","motion":"The open {gripper} is just above the {spoon}, no contact yet. Goal: hold the handle. Move down, then close gripper."},{"id":"e1f08","motion":"The {spoon} is held in the closed {gripper}. Goal: bring it over the {tray}. Move up and right."},{"id":"e1f12","motion":"The held {spoon} is above the {tray}. Goal: set it down. Move down, then open gripper."},{"id":"e1f15","motion":"The {spoon} rests on the {tray}; the open {gripper} no longer touches it. Goal: go to the {cup}. Move up and left."},{"id":"e2f00","motion":"The open {gripper} is beside the {cup}, no contact. Goal: fingers around the cup. Move down, then close gripper."},{"id":"e2f04","motion":"The {cup} is held in the closed {gripper}. Goal: bring it over the {basket} and let go. Move right, then open gripper."},{"id":"e2f08","motion":"The {cup} sits in the {basket}; the open {gripper} no longer touches it. Goal: clear the scene. Move up."}]}

THE REPLY is the JSON object only (no code fence, no text before or after it), written compactly on one line without indentation, with exactly the task-step ids and motion-step ids listed at the end of the request, in that order. It follows this JSON schema:
""" + json.dumps(rf.REPLY_SCHEMA, separators=(",", ":"))


# ---------- Building the requests ----------
def pt(p):
    return f"({p[0]}, {p[1]})"


def hints_text(r, points, first_of_episode):
    lines = []
    if first_of_episode and r["ecot_plan"]:
        plan = re.sub(r"(^|\s)\d+\s*[.)]\s*", " ", r["ecot_plan"])
        lines.append(f"- ECoT plan for this episode: {' '.join(plan.split())}")
    g = r["gripper"]
    gs = "open" if r["gripper_open"] else "closed"
    path = ", ".join(pt(p) for p in r["gripper_path"])
    lines.append(f"- gripper: {pt(g) + ', ' if g else ''}{gs}" + (f"; path over the next seconds, every 0.4 s: {path}" if path else ""))
    ahead = []
    for m in r["ecot_primitives_ahead"]:
        if m and (not ahead or ahead[-1] != m):
            ahead.append(m)
    if ahead:
        lines.append(f"- move (robot frame), now and over the next 0.6 s: {' / '.join(ahead)}")
    if r["steer_subtask"]:
        lines.append(f"- steering subtask: {r['steer_subtask']}")
    if r["ecot_subtask"]:
        lines.append(f"- ECoT subtask: {clean_subtask(r['ecot_subtask'])}")
    objs = []
    for n in r["episode_names"]:
        p = points.get((r["episode_index"], r["frame"], n))
        if p is None:
            continue
        src, xy = p
        if src == "ecot_verified":
            objs.append(f"{n} {pt(xy)} checked")
        elif src == "owlv2":
            objs.append(f"{n} {pt(xy)} detector only")
        else:
            objs.append(f"{n} not found")
    if objs:
        lines.append("- objects: " + "; ".join(objs))
    return "\n".join(lines)


def load_points(out: Path):
    pts = {}
    for f in hint_files(out):
        for r in pq.read_table(f, columns=["episode_index", "frame", "name", "source", "point"]).to_pylist():
            pts[(r["episode_index"], r["frame"], r["name"])] = (r["source"], r["point"])
    return pts


# ---------- The endpoint ----------
class Endpoint:
    """A small client for an OpenAI-compatible /chat/completions endpoint. The key and the base URL
    stay inside this object; every error text is scrubbed of both."""

    def __init__(self):
        import httpx
        key = os.environ.get("OPI_LLM_KEY") or (CFG / "elm_key").read_text()
        base = os.environ.get("OPI_LLM_BASE_URL") or (CFG / "elm_base_url").read_text()
        self._key, self._base = key.strip(), base.strip().rstrip("/")
        if not self._key or not self._base:
            raise SystemExit("no endpoint: write the key and base URL to ~/.config/open-pi/elm_key and elm_base_url")
        proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
        self._http = httpx.Client(headers={"Authorization": f"Bearer {self._key}"}, timeout=TIMEOUT, proxy=proxy)

    def scrub(self, text) -> str:
        return str(text).replace(self._key, "<key>").replace(self._base, "<endpoint>")

    def chat(self, body: dict):
        """Returns (status, json or scrubbed error text, seconds)."""
        t0 = time.time()
        try:
            r = self._http.post(self._base + "/chat/completions", json=body)
        except Exception as e:
            return 0, self.scrub(f"{type(e).__name__}: {e}")[:300], time.time() - t0
        if r.status_code != 200:
            return r.status_code, self.scrub(r.text)[:300], time.time() - t0
        return 200, r.json(), time.time() - t0


def expect_for(kf_rows) -> dict:
    """The ids and counts a chain's reply must match (no images needed)."""
    ordered = sorted(kf_rows, key=lambda r: (r["position"], r["frame"]))
    names = []
    for r in ordered:
        for n in r["episode_names"]:
            if n not in names:
                names.append(n)
    return dict(task_ids=[r["step_id"] for r in ordered if r["is_task"]], motion_ids=[r["step_id"] for r in ordered],
                episodes=len({r["position"] for r in ordered}), names=names)


def build_messages(chain, kf_rows, points, fs: FrameStore):
    eps = sorted({(r["position"], r["episode_index"], r["instruction"], r["length"]) for r in kf_rows})
    names = []
    for r in kf_rows:
        for n in r["episode_names"]:
            if n not in names:
                names.append(n)
    head = [f"Chain {chain}: {len(eps)} episode(s), recorded back to back in one scene."]
    for pos, ep, instr, L in eps:
        head.append(f"Episode {pos + 1}: instruction \"{instr}\", {L} frames ({L / rf.FPS:.1f} s).")
    head.append("Known objects (from the hints): " + (", ".join(names) if names else "none"))
    head.append("Points are (x, y) on a 0-1000 grid: x to the right, y down. They are for your understanding only; "
                "never write them.")
    content = [{"type": "text", "text": "\n".join(head)}]
    seen_ep = set()
    ordered = sorted(kf_rows, key=lambda r: (r["position"], r["frame"]))
    for r in ordered:
        kind = "task and motion step" if r["is_task"] else "motion step"
        first = r["episode_index"] not in seen_ep
        seen_ep.add(r["episode_index"])
        content.append({"type": "text", "text": f"{r['step_id']} | episode {r['position'] + 1}, frame {r['frame']}, "
                                                f"{r['frame'] / rf.FPS:.1f} s | {kind}\n" + hints_text(r, points, first)})
        data = base64.standard_b64encode(fs.jpeg(r["episode_index"], r["frame"])).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    task_ids = [r["step_id"] for r in ordered if r["is_task"]]
    motion_ids = [r["step_id"] for r in ordered]
    content.append({"type": "text", "text": "Task-step ids, in order: " + ", ".join(task_ids)
                    + "\nMotion-step ids, in order: " + ", ".join(motion_ids) + "\nWrite the JSON reply."})
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    return messages, dict(task_ids=task_ids, motion_ids=motion_ids, episodes=len(eps), names=names)


def body_for(messages, mode: str, think_budget: int) -> dict:
    b = dict(model=MODEL, messages=messages, max_tokens=MAX_TOKENS, temperature=0.7, top_p=0.8)
    if mode == "off":
        b["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        b["chat_template_kwargs"] = {"enable_thinking": True}
        b["thinking_token_budget"] = think_budget
        b["max_tokens"] = MAX_TOKENS + think_budget
        b["temperature"], b["top_p"] = 0.6, 0.95
    return b


def parse_reply(text: str):
    """The JSON object in the reply: the text from the first { to the last }, code fences ignored."""
    if not text:
        raise ValueError("empty reply")
    a, z = text.find("{"), text.rfind("}")
    if a < 0 or z < a:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[a:z + 1])


def run_dir(paths: Paths, mode: str) -> Path:
    return reason_dir(paths) / f"label-{mode}"


def read_jsonl(p: Path) -> list[dict]:
    """Every whole line; a line cut off by a killed job is skipped."""
    out = []
    if p.exists():
        for line in open(p):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def best_replies(attempts: list[dict]) -> dict:
    """Per chain: the latest valid attempt, else the latest attempt."""
    best = {}
    for a in attempts:
        old = best.get(a["chain_id"])
        if old is None or not (old["errors"] == [] and a["errors"]):
            best[a["chain_id"]] = a
    return best


def write_replies(d: Path, attempts: list[dict]):
    best = best_replies(attempts)
    with open(d / "replies.jsonl.tmp", "w") as f:
        for cid in sorted(best):
            a = best[cid]
            f.write(json.dumps(dict(chain_id=cid, round=a["try"], type=a["type"], raw=a["raw"], reply=a["reply"],
                                    errors=a["errors"], model=MODEL, mode=a["mode"])) + "\n")
    os.replace(d / "replies.jsonl.tmp", d / "replies.jsonl")
    return best


def usage_of(a) -> tuple[int, int]:
    u = a.get("usage") or {}
    return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


def run(paths: Paths, args):
    out = reason_dir(paths)
    d = run_dir(paths, args.mode)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "STOP").exists():
        print(f"{d / 'STOP'} exists: not labelling. Remove it to go on.")
        return
    kf = pq.read_table(out / "keyframes.parquet").to_pylist()
    by_chain = collections.defaultdict(list)
    for r in kf:
        by_chain[r["chain_id"]].append(r)
    del kf
    chains = chain_order([r for rs in by_chain.values() for r in rs[:1]])
    if args.max_chains:
        chains = chains[:args.max_chains]
    if args.only == "chained":
        chains = [c for c in chains if by_chain[c][0]["chain_len"] > 1]
    chains = take_episodes(chains, {c: by_chain[c][0]["chain_len"] for c in chains}, args.max_episodes)
    n_chained = sum(1 for c in chains if by_chain[c][0]["chain_len"] > 1)
    attempts = read_jsonl(d / "attempts.jsonl")
    best = best_replies(attempts)
    done = {cid for cid, a in best.items() if not a["errors"]}
    tried = collections.Counter(a["chain_id"] for a in attempts if a["type"] == "reply")
    failed = {c for c in tried if c not in done and tried[c] >= 2}
    expects = json.load(open(d / "expect.json")) if (d / "expect.json").exists() else {}
    for c in chains:
        if c not in expects:
            expects[c] = expect_for(by_chain[c])
    atomic_write_json(d / "expect.json", expects)
    # Check stored replies again under the current rules (they may have eased since), then recount.
    for a in attempts:
        if a["type"] == "reply" and a.get("reply") and a["chain_id"] in expects:
            a["fixes"] = (a.get("fixes") or []) + rf.normalise(a["reply"])
            errs = rf.validate(a["reply"], expects[a["chain_id"]])
            if a.get("finish_reason") not in ("stop", None):
                errs = [f"finish reason {a.get('finish_reason')}"] + errs
            a["errors"] = errs
    best = best_replies(attempts)
    done = {cid for cid, a in best.items() if not a["errors"]}
    failed = {c for c in tried if c not in done and tried[c] >= 2}
    tok_in = sum(usage_of(a)[0] for a in attempts)
    tok_out = sum(usage_of(a)[1] for a in attempts)
    t_job = time.time()
    state = dict(tok_in=tok_in, tok_out=tok_out, stop=None, in_a_row=0, pauses=0,
                 job_done=0, job_failed=0, done=len(done), failed=len(failed))
    lock = threading.Lock()

    def write_status(final=False, waiting=None):
        hours = (time.time() - t_job) / 3600
        rate = state["job_done"] / hours if hours > 0.05 else None
        left = len(chains) - state["done"] - state["failed"]
        tried_n = state["done"] + state["failed"]
        atomic_write_json(d / "status.json", dict(
            updated=time.strftime("%Y-%m-%d %H:%M:%S"), job=os.environ.get("SLURM_JOB_ID"), mode=args.mode,
            chains_total=len(chains), chains_chained=n_chained, chains_done=state["done"], chains_failed=state["failed"],
            chains_left=left, fail_rate=round(state["failed"] / max(1, tried_n), 4),
            tokens_in=state["tok_in"], tokens_out=state["tok_out"], cap_in=args.max_input_tokens, cap_out=args.max_output_tokens,
            job_chains_done=state["job_done"], job_hours=round(hours, 2),
            chains_per_hour=round(rate, 1) if rate else None,
            eta_hours=round(left / rate, 1) if rate else None,
            waiting_for_hints=waiting, stopped=state["stop"], final=final))

    def caps_hit():
        if state["tok_in"] >= args.max_input_tokens:
            return f"input token cap {args.max_input_tokens:,} reached"
        if state["tok_out"] >= args.max_output_tokens:
            return f"output token cap {args.max_output_tokens:,} reached"
        tried_n = state["done"] + state["failed"]
        if tried_n >= 60 and state["failed"] > tried_n / 3:
            return f"{state['failed']} of {tried_n} chains failed"
        return None

    state["stop"] = caps_hit()
    write_status()
    print(f"{args.mode}: {len(chains):,} chains ({n_chained:,} with 2+ episodes), {len(done):,} done, {len(failed):,} failed; "
          f"tokens so far {tok_in:,} in, {tok_out:,} out" + (f"; STOPPED: {state['stop']}" if state["stop"] else ""), flush=True)
    if state["stop"]:
        return

    fs = FrameStore(paths)
    fs_lock = threading.Lock()
    ep = Endpoint()
    f_att = open(d / "attempts.jsonl", "a")

    def log(rec):
        rec.update(t=round(time.time(), 1), workers=args.workers, job=os.environ.get("SLURM_JOB_ID"))
        with lock:
            attempts.append(rec)
            f_att.write(json.dumps(rec) + "\n")
            f_att.flush()
            tin, tout = usage_of(rec)
            state["tok_in"] += tin
            state["tok_out"] += tout

    def one(cid, messages, tr):
        delay = 5.0
        for k in range(TRIES):
            if state["stop"]:
                return None
            status, res, secs = ep.chat(body_for(messages, args.mode, args.think_budget))
            if status == 200:
                return res, secs
            log({"chain_id": cid, "mode": args.mode, "try": tr, "type": "http_error", "status": status, "error": res,
                 "seconds": round(secs, 1), "raw": None, "reply": None, "errors": [f"http {status}"]})
            if status in (400, 401, 403, 404):
                return None
            time.sleep(delay + random.random() * delay)
            delay = min(delay * 2, 300)
        return None

    def label(cid, points):
        with fs_lock:                     # the frame reads; the request itself runs in parallel
            messages, _ = build_messages(cid, by_chain[cid], points, fs)
        expect = expects[cid]
        for tr in range(tried[cid], 2):
            got = one(cid, messages, tr)
            if got is None:
                return None              # no reply: the chain stays open for the next job
            res, secs = got
            ch = res["choices"][0]
            text = ch["message"].get("content") or ""
            reply, errors, fixes = None, [], []
            try:
                reply = parse_reply(text)
                fixes = rf.normalise(reply)
                errors = rf.validate(reply, expect)
            except (ValueError, json.JSONDecodeError) as e:
                errors = [f"not valid JSON: {e}"]
            if ch.get("finish_reason") not in ("stop", None):
                errors = [f"finish reason {ch.get('finish_reason')}"] + errors
            log({"chain_id": cid, "mode": args.mode, "try": tr, "type": "reply", "seconds": round(secs, 1),
                 "usage": res.get("usage") or {}, "finish_reason": ch.get("finish_reason"), "raw": text, "reply": reply,
                 "errors": errors, "fixes": fixes,
                 "reasoning_chars": len(ch["message"].get("reasoning") or ch["message"].get("reasoning_content") or ""),
                 "keyframes": len(expect["motion_ids"]), "task_steps": len(expect["task_ids"])})
            if not errors:
                return True
            if tr == 0:
                messages = messages + [{"role": "assistant", "content": text},
                                       {"role": "user", "content": "Your reply has these problems:\n"
                                        + "\n".join(f"- {e}" for e in errors[:40])
                                        + "\nWrite the whole JSON reply again with every problem fixed."}]
        return False

    def time_up():
        return args.max_minutes is not None and time.time() - t_job > args.max_minutes * 60

    since_write = 0
    no_reply = collections.Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        while not state["stop"] and not time_up():
            ready, all_hints = hints_ready(out)
            todo = [c for c in chains if c not in done and c not in failed and no_reply[c] < 3
                    and (ready is None or c in ready)]
            if not todo:
                if all_hints or any(no_reply.values()):
                    break
                write_status(waiting=True)
                print("   waiting for detector hints ...", flush=True)
                time.sleep(600)
                continue
            points = load_points(out)
            todo = todo[:2000]           # reload the hints every 2,000 chains
            futs, it = {}, iter(todo)

            def feed():
                while len(futs) < args.workers and not state["stop"] and not time_up():
                    c = next(it, None)
                    if c is None:
                        return
                    futs[pool.submit(label, c, points)] = c

            feed()
            while futs:
                fut = next(as_completed(futs))
                cid = futs.pop(fut)
                ok = fut.result()
                with lock:
                    if ok:
                        done.add(cid)
                        state["done"] += 1
                        state["job_done"] += 1
                        state["in_a_row"] = 0
                        state["pauses"] = 0
                    elif ok is False:
                        failed.add(cid)
                        state["failed"] += 1
                        state["job_failed"] += 1
                        state["in_a_row"] += 1
                    else:
                        state["in_a_row"] += 1    # no reply at all (network or server)
                        no_reply[cid] += 1        # after 3 in one job, left for the next job
                    state["stop"] = state["stop"] or caps_hit()
                    pause = state["in_a_row"] >= 8
                since_write += 1
                if since_write >= 25:
                    write_status()
                if since_write >= 200:
                    write_replies(d, attempts)
                    since_write = 0
                if pause:
                    # Many failures in a row: likely the endpoint. Let the requests in flight end,
                    # wait, then go on; give up after 4 pauses with no success in between.
                    state["pauses"] += 1
                    state["in_a_row"] = 0
                    if state["pauses"] > 4:
                        state["stop"] = "8 chains in a row failed after 4 pauses of 15 minutes"
                    else:
                        print(f"   8 chains in a row failed: pausing 15 minutes (pause {state['pauses']})", flush=True)
                        while futs:
                            f2 = next(as_completed(futs))
                            futs.pop(f2)
                        time.sleep(900)
                        break
                if state["job_done"] % 50 == 0 and ok:
                    tin, tout = state["tok_in"], state["tok_out"]
                    print(f"   {state['done']:,}/{len(chains):,} done, {state['failed']:,} failed | {tin:,} in, {tout:,} out | "
                          f"{(time.time() - t_job) / 3600:.1f} h", flush=True)
                feed()
    f_att.close()
    write_replies(d, attempts)
    write_status(final=True)
    print(f"{args.mode}: {state['done']:,} of {len(chains):,} chains valid, {state['failed']:,} failed; "
          f"{state['tok_in']:,} in, {state['tok_out']:,} out" + (f"; STOPPED: {state['stop']}" if state["stop"] else ""))


def status(paths: Paths, args):
    d = run_dir(paths, args.mode)
    attempts = read_jsonl(d / "attempts.jsonl")
    best = write_replies(d, attempts) if attempts else {}
    tin = sum(usage_of(a)[0] for a in attempts)
    tout = sum(usage_of(a)[1] for a in attempts)
    print(f"{args.mode}: {len(attempts)} attempts, {len(best)} chains, "
          f"{sum(1 for a in best.values() if not a['errors'])} valid; tokens {tin:,} in, {tout:,} out")
    if (d / "status.json").exists():
        print((d / "status.json").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("run", "status"))
    ap.add_argument("--mode", default="off", choices=("off", "medium"))
    ap.add_argument("--think-budget", type=int, default=THINK_BUDGET)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--max-chains", type=int, default=None, help="only the first N chains (by chain id)")
    ap.add_argument("--max-input-tokens", type=int, default=5_000_000, help="stop once this many input tokens are used (all jobs)")
    ap.add_argument("--max-output-tokens", type=int, default=1_500_000, help="stop once this many output tokens are used (all jobs)")
    ap.add_argument("--only", choices=("all", "chained"), default="all", help="chained: only chains of 2+ episodes")
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="a first batch: only the first whole chains (in labelling order) holding this many episodes")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop sending new chains after this many minutes (requests in flight finish); for tests")
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, MAX_WORKERS))
    paths = Paths()
    banner(f"P13 label {args.command} ({args.mode})", paths)
    run(paths, args) if args.command == "run" else status(paths, args)


if __name__ == "__main__":
    main()
