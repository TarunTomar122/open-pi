# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0", "tokenizers==0.22.2"]
# ///
"""P13 check: fill the coordinates, write the reasoning dataset, and measure its quality and cost (docs/reasoning.md).

Reads the keyframes, the detector points (detect_hints and detect_fill), and one labelling run's
replies and attempts (derived/reason/label-<run>/, from p13_label.py), and writes in that folder:
  reasoning.parquet     one row per keyframe of every chain with a valid reply (the columns are in
                        docs/reasoning.md, "Output"); the chain's raw reply sits on its first row
  quality.json          the checks below, the costs, and the extrapolation to the full run
  quality_sheet_1.png, quality_sheet_2.png
                        20 task keyframes with the reasoning text and every filled point drawn on
                        the frame, for a person to read

The checks:
  - schema: chains with a valid reply after the first round and after the retry, and the problems;
  - coordinates: every {name} mention in think and motion, by source (ECoT box confirmed by OWLv2,
    OWLv2 alone, the gripper track, or dropped), and that every point is on the 0-1000 grid;
  - agreement: the subtask against the steering and ECoT subtasks at the same frame (the phase
    verb, and any shared object word), and the motion text's direction words against ECoT's move
    primitives over the next 0.6 s;
  - memory: done plan steps stay done and no step disappears, across every task step of a chain,
    including the step from one episode to the next;
  - lengths of every field, in words and in Qwen3 tokens;
  - tokens, request time and cost per keyframe and per episode from the API's usage fields, and the
    same projected to the full run.

Run from the repo root:
  uv run stages/00-set-the-table/data/p13_check.py --run off
  uv run stages/00-set-the-table/data/p13_check.py --run medium
"""
import argparse
import collections
import io
import json
import random
import re
import textwrap

import numpy as np
import pyarrow.parquet as pq

import reason_format as rf
from common import REVISIONS, Checks, Paths, atomic_write_json, banner
from pathlib import Path

from reason_io import FrameStore, reason_dir, write_table

# The endpoint returns token counts, not money. These defaults are an assumption for planning, in US
# dollars per million tokens, near public hosted prices for open models of this size; pass the real
# rate with --price-in and --price-out.
PRICE = dict(input=0.60, output=3.60)
FULL_RUNS = {"stage 1-4 instruction set (train + val)": 36_100, "every Bridge episode": 53_192}
PHASES = [("done", {"done"}), ("reach", {"reach", "approach", "go", "move", "position", "align", "lower"}),
          ("grasp", {"grasp", "grab", "pick", "hold", "close", "grip", "take"}),
          ("lift", {"lift", "raise"}), ("carry", {"carry", "bring", "transport", "move", "slide", "drag", "sweep"}),
          ("place", {"place", "put", "drop", "release", "set", "lower", "insert"}),
          ("push", {"push"}), ("open", {"open", "pull"}), ("fold", {"fold", "unfold", "flip"}),
          ("retreat", {"retreat", "return", "withdraw", "away", "back"})]
DIRS = ["forward", "backward", "left", "right", "up", "down", "close", "open", "rotate", "tilt"]
SEED = 0


def phase(text: str) -> str | None:
    w = re.findall(r"[a-z]+", (text or "").lower())
    for v in w[:3]:                       # the verb comes first in a command
        for name, verbs in PHASES:
            if v in verbs:
                return name
    return None


def tokenizer(paths: Paths):
    try:
        from tokenizers import Tokenizer
        local = paths.weights("Qwen/Qwen3-1.7B-Base") / "tokenizer.json"
        if local.exists():
            return Tokenizer.from_file(str(local))
        from huggingface_hub import hf_hub_download
        return Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-1.7B-Base", "tokenizer.json",
                                                   revision=REVISIONS["Qwen/Qwen3-1.7B-Base"]))
    except Exception as e:      # the counts are a report, not a gate
        print(f"   no Qwen3 tokenizer ({e}); token counts skipped")
        return None


def build(paths: Paths, run: Path):
    out = reason_dir(paths)
    kf = pq.read_table(out / "keyframes.parquet").to_pylist()
    pts = {}
    for f in ("detect_hints.parquet", "detect_fill.parquet"):
        if (out / f).exists():
            for r in pq.read_table(out / f).to_pylist():
                pts[(r["episode_index"], r["frame"], rf.norm_name(r["name"]))] = r
    replies = {}
    for line in open(run / "replies.jsonl"):
        x = json.loads(line)
        replies[x["chain_id"]] = x
    by_chain = collections.defaultdict(list)
    for r in kf:
        by_chain[r["chain_id"]].append(r)
    rows, mentions = [], collections.Counter()
    for cid, krs in sorted(by_chain.items()):
        rep = replies.get(cid)
        if rep is None or rep["errors"] or rep["reply"] is None:
            continue
        y = rep["reply"]
        task = {s["id"]: s for s in y["task_steps"]}
        motion = {s["id"]: s["motion"] for s in y["motion_steps"]}
        eps = {e["episode"]: e for e in y["episodes"]}
        mem_prev, sub_prev, first = None, None, True
        for r in sorted(krs, key=lambda r: (r["position"], r["frame"])):
            sid = r["step_id"]
            here = {}
            for n in y["objects"]:
                p = pts.get((r["episode_index"], r["frame"], rf.norm_name(n)))
                if p and p["point"] is not None:
                    here[rf.norm_name(n)] = (p["point"][0], p["point"][1], p["source"])
            if r["gripper"]:
                here["gripper"] = (r["gripper"][0], r["gripper"][1], "gripper_track")
            row = dict(chain_id=cid, chain_len=r["chain_len"], position=r["position"], episode_index=r["episode_index"],
                       frame=r["frame"], step_id=sid, is_task=r["is_task"], instruction=r["instruction"],
                       chain_task=y["chain_task"], objects=y["objects"],
                       instruction_matches_video=eps[r["position"] + 1]["instruction_matches_video"],
                       task_done_at_end=eps[r["position"] + 1]["task_done_at_end"],
                       steer_subtask=r["steer_subtask"], ecot_subtask=r["ecot_subtask"],
                       ecot_primitives_ahead=r["ecot_primitives_ahead"], gripper=r["gripper"],
                       image_tar=r["image_tar"], image_offset=r["image_offset"], image_size=r["image_size"],
                       model=rep.get("model"), mode=rep.get("mode"), round=rep["round"],
                       raw_reply=rep["raw"] if first else None)
            first = False
            stats = collections.Counter()
            if r["is_task"]:
                s = task[sid]
                think, used_t = rf.fill(s["think"], here, stats)
                mem = rf.expand_memory(y, s["memory"])
                row.update(memory_in=rf.render_memory(mem_prev), effort=s["effort"], think=think,
                           think_raw=s["think"], subtask=s["subtask"].strip().lower(),
                           memory_out=rf.render_memory(mem), memory_json=json.dumps(mem))
                mem_prev, sub_prev = mem, s["subtask"].strip().lower()
            else:
                used_t = []
                row.update(memory_in=None, effort=None, think=None, think_raw=None, subtask=None,
                           memory_out=None, memory_json=None)
            mtext, used_m = rf.fill(motion[sid], here, stats)
            row.update(latest_subtask=sub_prev, motion=mtext, motion_raw=motion[sid],
                       points=json.dumps({"think": used_t, "motion": used_m}))
            mentions.update(stats)
            rows.append(row)
    return rows, replies, mentions


def agreement(rows):
    task = [r for r in rows if r["is_task"]]
    a = collections.Counter()
    for r in task:
        ours = phase(r["subtask"])
        st = phase(r["steer_subtask"])
        if st:
            a["steer: frames"] += 1
            a["steer: same phase"] += ours == st
            a["steer: shares an object word"] += bool(rf.content_words(r["subtask"]) & rf.content_words(r["steer_subtask"]))
        if r["ecot_subtask"]:
            a["ecot: frames"] += 1
            a["ecot: same phase"] += ours == phase(r["ecot_subtask"])
            a["ecot: shares an object word"] += bool(rf.content_words(r["subtask"]) & rf.content_words(r["ecot_subtask"]))
    for r in rows:
        want = {d for m in r["ecot_primitives_ahead"] for d in DIRS if d in m.split()}
        if not want:
            continue
        got = {d for d in DIRS if re.search(rf"\b{d}", r["motion"].lower())}
        a["motion: frames with an ECoT direction"] += 1
        a["motion: names one of ECoT's directions"] += bool(want & got)
        g_want = {"close", "open"} & want
        if g_want:
            a["motion: frames where ECoT closes or opens the gripper"] += 1
            a["motion: says so"] += bool(g_want & got)
    out = dict(a)
    for k, n in (("steer", "steer: frames"), ("ecot", "ecot: frames")):
        if a[n]:
            out[f"{k}: same phase share"] = round(a[f"{k}: same phase"] / a[n], 3)
            out[f"{k}: object word share"] = round(a[f"{k}: shares an object word"] / a[n], 3)
    if a["motion: frames with an ECoT direction"]:
        out["motion: direction share"] = round(a["motion: names one of ECoT's directions"] / a["motion: frames with an ECoT direction"], 3)
    if a["motion: frames where ECoT closes or opens the gripper"]:
        out["motion: gripper share"] = round(a["motion: says so"] / a["motion: frames where ECoT closes or opens the gripper"], 3)
    return out


def memory_check(rows):
    bad, steps, n_plan = collections.Counter(), 0, []
    by_chain = collections.defaultdict(list)
    for r in rows:
        if r["is_task"]:
            by_chain[r["chain_id"]].append(r)
    for cid, rs in by_chain.items():
        prev = None
        for r in sorted(rs, key=lambda r: (r["position"], r["frame"])):
            m = json.loads(r["memory_json"])
            cur = {rf.norm_step(p["step"]): p["done"] for p in m["plan"]}
            n_plan.append(len(cur))
            if prev is not None:
                steps += 1
                for t, d in prev.items():
                    if t not in cur:
                        bad["a step disappeared"] += 1
                    elif d and not cur[t]:
                        bad["a done step reopened"] += 1
            prev = cur
    return dict(transitions=steps, violations=dict(bad), plan_steps_mean=round(float(np.mean(n_plan)), 2) if n_plan else 0)


def lengths(rows, tok):
    fields = dict(think=[r["think"] for r in rows if r["is_task"]], subtask=[r["subtask"] for r in rows if r["is_task"]],
                  memory=[r["memory_out"] for r in rows if r["is_task"]], motion=[r["motion"] for r in rows])
    out = {}
    for k, v in fields.items():
        w = [rf.words(t) for t in v]
        d = dict(words_mean=round(float(np.mean(w)), 1), words_p95=float(np.percentile(w, 95)))
        if tok:
            t = [len(tok.encode(x).ids) for x in v]
            d.update(tokens_mean=round(float(np.mean(t)), 1), tokens_p95=float(np.percentile(t, 95)), tokens_max=max(t))
        out[k] = d
    eff = collections.Counter(r["effort"] for r in rows if r["is_task"])
    out["effort"] = dict(eff)
    return out


def cost(run: Path, rows, price: dict):
    """Tokens, time and cost from the API's usage fields, over every attempt (repairs and failures
    included), divided by what came out valid. The endpoint reports tokens, not money, so the cost
    uses --price-in and --price-out."""
    att = [json.loads(line) for line in open(run / "attempts.jsonl")]
    rep = [a for a in att if a["type"] == "reply"]
    tot = collections.Counter()
    for a in rep:
        u = a.get("usage") or {}
        tot["prompt_tokens"] += u.get("prompt_tokens") or 0
        tot["completion_tokens"] += u.get("completion_tokens") or 0
        tot["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    secs = sum(a.get("seconds") or 0 for a in att)
    dollars = (tot["prompt_tokens"] * price["input"] + tot["completion_tokens"] * price["output"]) / 1e6
    kf = len(rows)
    eps = len({r["episode_index"] for r in rows})
    first = [a for a in rep if a["try"] == 0]
    out = dict(attempts=len(att), replies=len(rep), first_try_replies=len(first),
               http_errors=sum(a["type"] == "http_error" for a in att), tokens=dict(tot),
               request_seconds=round(secs), seconds_per_reply=dict(
                   median=round(float(np.median([a["seconds"] for a in rep])), 1) if rep else None,
                   max=round(max((a["seconds"] for a in rep), default=0), 1)),
               output_tokens_per_second=round(tot["completion_tokens"] / max(1, sum(a["seconds"] for a in rep)), 1),
               dollars=round(dollars, 4), prices_per_million=price, valid_keyframes=kf, valid_episodes=eps,
               per_keyframe=dict(input=round(tot["prompt_tokens"] / max(1, kf), 1),
                                 output=round(tot["completion_tokens"] / max(1, kf), 1),
                                 dollars=round(dollars / max(1, kf), 6)),
               per_episode=dict(input=round(tot["prompt_tokens"] / max(1, eps)), output=round(tot["completion_tokens"] / max(1, eps)),
                                request_seconds=round(secs / max(1, eps), 1), dollars=round(dollars / max(1, eps), 5)))
    out["full_run"] = {k: dict(episodes=n, input_tokens=n * out["per_episode"]["input"],
                               output_tokens=n * out["per_episode"]["output"],
                               dollars=round(n * out["per_episode"]["dollars"]),
                               request_hours=round(n * out["per_episode"]["request_seconds"] / 3600),
                               wall_hours_at_4_parallel=round(n * out["per_episode"]["request_seconds"] / 3600 / 4))
                       for k, n in FULL_RUNS.items()}
    return out


def draw(paths: Paths, run: Path, rows, n=20, seed=SEED):
    from PIL import Image, ImageDraw, ImageFont
    rng = random.Random(seed)
    task = [r for r in rows if r["is_task"]]
    pick = rng.sample(task, min(n, len(task)))
    fs = FrameStore(paths)
    font = ImageFont.load_default()
    W, T = 512, 560
    per = 10
    files = []
    for s in range(0, len(pick), per):
        part = pick[s:s + per]
        sheet = Image.new("RGB", (W + T, len(part) * (W + 8)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(part):
            Y = i * (W + 8)
            im = Image.fromarray(fs.image(r["episode_index"], r["frame"])).resize((W, W))
            di = ImageDraw.Draw(im)
            used = json.loads(r["points"])
            seen = {}
            for name, p in used["think"] + used["motion"]:
                if p is not None:
                    seen[name] = p
            for name, p in seen.items():
                x, y = p[0] * W / 1000, p[1] * W / 1000
                col = "yellow" if name == "gripper" else "red"
                di.ellipse((x - 6, y - 6, x + 6, y + 6), outline=col, width=3)
                di.text((x + 8, y - 6), f"{name} ({p[0]}, {p[1]})", fill=col)
            sheet.paste(im, (0, Y))
            text = (f"{r['chain_id']} {r['step_id']} ep {r['episode_index']} | task: {r['chain_task']}\n"
                    f"steer: {r['steer_subtask']}\n\nIN {r['memory_in']}\n\n<effort>{r['effort']}</effort>\n"
                    f"<think>{r['think']}</think>\n<subtask>{r['subtask']}</subtask>\nOUT {r['memory_out']}\n"
                    f"<motion>{r['motion']}</motion>")
            lines = []
            for para in text.split("\n"):
                lines += textwrap.wrap(para, 92) or [""]
            d.multiline_text((W + 6, Y + 4), "\n".join(lines[:44]), fill="black", font=font, spacing=1)
        f = run / f"quality_sheet_{s // per + 1}.png"
        sheet.save(f)
        files.append(f.name)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="off", help="the labelling run: derived/reason/label-<run>/")
    ap.add_argument("--sheet-seed", type=int, default=SEED)
    ap.add_argument("--price-in", type=float, default=PRICE["input"], help="US dollars per million input tokens")
    ap.add_argument("--price-out", type=float, default=PRICE["output"], help="US dollars per million output tokens")
    args = ap.parse_args()
    paths = Paths()
    banner(f"P13 check ({args.run})", paths)
    checks = Checks(f"p13_check_{args.run}", paths)
    run = reason_dir(paths) / f"label-{args.run}"
    rows, replies, mentions = build(paths, run)
    write_table(rows, run / "reasoning.parquet")
    expects = json.load(open(run / "expect.json"))
    tries = collections.defaultdict(lambda: [0, 0])
    errs = collections.Counter()
    for line in open(run / "attempts.jsonl"):
        x = json.loads(line)
        if x["type"] != "reply":
            errs[f"http {x.get('status')}"] += 1
            continue
        for m in x["errors"]:
            errs[re.sub(r"e\d+f\d+", "<id>", re.sub(r"'[^']*'|\"[^\"]*\"|\d+ words", "…", m))[:90]] += 1
        tries[x["try"]][0] += 1
        tries[x["try"]][1] += not x["errors"]
    chains = len(expects)
    valid = sum(1 for r in replies.values() if not r["errors"])
    schema = dict(chains=chains, valid_after_repair=valid, dropped=chains - valid,
                  by_try={str(k): dict(replies=v[0], valid=v[1]) for k, v in sorted(tries.items())},
                  problems_most_common=errs.most_common(15))
    total = sum(mentions.values())
    coords = dict(mentions=total, **{k: v for k, v in mentions.items()},
                  share_from_detector=round((mentions["ecot_verified"] + mentions["owlv2"]) / max(1, total), 3),
                  share_gripper_track=round(mentions["gripper_track"] / max(1, total), 3),
                  share_dropped=round(mentions["dropped"] / max(1, total), 3))
    on_grid = all(0 <= v <= 1000 for r in rows for f in ("think", "motion")
                  for _, p in json.loads(r["points"])[f] if p for v in p)
    report = dict(run=args.run, schema=schema, coordinates=coords, agreement=agreement(rows), memory=memory_check(rows),
                  lengths=lengths(rows, tokenizer(paths)),
                  cost=cost(run, rows, dict(input=args.price_in, output=args.price_out)),
                  episodes=dict(instruction_matches_video=round(float(np.mean([r["instruction_matches_video"] for r in rows if r["frame"] == 0])), 3),
                                task_done_at_end=round(float(np.mean([r["task_done_at_end"] for r in rows if r["frame"] == 0])), 3)))
    report["sheets"] = draw(paths, run, rows, seed=args.sheet_seed)
    atomic_write_json(run / "quality.json", report)
    checks.check("every point is on the 0-1000 grid", on_grid)
    checks.check("no plan step reopened or lost", not report["memory"]["violations"], report["memory"])
    checks.check("at least 90% of chains have a valid reply", valid >= 0.9 * chains, schema)
    checks.info("quality", {k: report[k] for k in ("coordinates", "agreement", "episodes")})
    checks.info("cost", report["cost"])
    checks.look("sheets", report["sheets"])
    checks.finish(report, exit_on_fail=False)


if __name__ == "__main__":
    main()
