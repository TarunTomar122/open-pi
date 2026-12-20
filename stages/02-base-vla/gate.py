# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""The stage-2a gate (docs/architecture.md, section 6.6, check 6; docs/evaluation.md, stage 2).

It reads a checkpoint (stage 2a or 2b), writes greedy answers to held-out questions, and scores:
  1. VQAv2: exact match on the held-out VQAv2 slice after lower-casing and removing punctuation
     and the articles a, an, the. Pass: at least 60%.
  2. Bridge boxes: on the held-out Bridge box questions, the share of predicted boxes with IoU >=
     0.5 against the label. An answer that does not parse as four numbers counts as a miss.
     Pass: at least half.
  3. Shuffled images: both scores again with each question's image swapped for another record's
     (a fixed permutation in which no record keeps its own image). Pass: both scores fall.
The model sees each question alone, in the training layout: the image, then
"Question: <q>\\nAnswer:", and it writes until a newline or at most --max-new tokens.

Run from the repo root:
  uv run stages/02-base-vla/gate.py --ckpt outputs/stage2/s2a-qwen3-1/final.pt
  uv run stages/02-base-vla/gate.py --ckpt outputs/smoke/s2a-qwen3-smoke/final.pt --data-root outputs/smoke/data --no-fail-exit
The exit code is 0 if all three pass and 1 if not, so a chained stage-2b job starts only after a
pass. The scores go to <ckpt folder>/gate-<step>.json and, with --run-id, to that run's page.
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402  (also puts the stage-0 data folder on the path)
from batches import Prompter, to_device  # noqa: E402
from imagetext_loader import ImageTextRecords  # noqa: E402

VQA_PASS, BOX_PASS = 0.60, 0.50
_ARTICLES = {"a", "an", "the"}
_PUNCT = str.maketrans({c: " " for c in string.punctuation})
_BOX = re.compile(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]")


def norm_answer(s: str) -> str:
    words = s.lower().translate(_PUNCT).split()
    return " ".join(w for w in words if w not in _ARTICLES)


def parse_box(s: str):
    m = _BOX.search(s)
    return tuple(int(x) for x in m.groups()) if m else None


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if ax2 <= ax1 or ay2 <= ay1:
        return 0.0
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


# ---------- Writing answers ----------
@torch.no_grad()
def generate(vla, p: Prompter, images, questions: list[str], device, amp, max_new=24, batch=32) -> list[str]:
    """Greedy answers, one per (image, question). Each step runs the LM over the whole sequence so
    far (no key-value cache), which is the training code path exactly. Sequences are right-padded;
    the LM is causal, so padding after a sequence's last token never changes its next word."""
    was_training = vla.training
    vla.eval()
    out = []
    for s in range(0, len(questions), batch):
        qs, ims = questions[s:s + batch], images[s:s + batch]
        heads = [p.image_head()[0] + p.question(q) for q in qs]
        n = np.array([len(h) for h in heads])
        W = int(n.max()) + max_new
        ids = torch.full((len(qs), W), p.pad_id, dtype=torch.long)
        for i, h in enumerate(heads):
            ids[i, :len(h)] = torch.tensor(h)
        b = to_device(dict(ids=ids, kind=torch.zeros_like(ids), image=torch.from_numpy(np.stack(ims))), device)
        with amp:
            img = vla.image_tokens(b["image"])
        cur = torch.tensor(n, device=device)
        done = torch.zeros(len(qs), dtype=torch.bool, device=device)
        gen = [[] for _ in qs]
        for _ in range(max_new):
            w = int(cur.max())
            sub = dict(ids=b["ids"][:, :w], kind=b["kind"][:, :w])
            pos = torch.arange(w, device=device).expand(len(qs), w)
            with amp:
                emb = vla.lm_inputs(sub, img=img)
                h, _ = vla.lm(emb, torch.ones_like(sub["ids"]), pos)
                logits = vla.lm.logits(h[torch.arange(len(qs), device=device), cur - 1]).float()
            nxt = logits.argmax(-1)
            for i in range(len(qs)):
                if done[i]:
                    continue
                t = int(nxt[i])
                gen[i].append(t)
                b["ids"][i, cur[i]] = t
                if t == p.eos_id or "\n" in p.tok.decode(gen[i]):
                    done[i] = True
            cur = torch.where(done, cur, cur + 1)
            if bool(done.all()):
                break
        out += [p.tok.decode(g).split("\n")[0].strip() for g in gen]
    vla.train(was_training)
    return out


# ---------- The held-out questions ----------
_HELDOUT = {}


def heldout_questions(root, sources, tasks=None, limit=0, seed=0):
    """Every turn of the held-out records of these sources, as (record row, question, answer).
    limit > 0 keeps a fixed random subset of the questions. Kept in memory after the first call,
    because training runs the short gate at every validation."""
    key = (str(root), tuple(sources), tuple(tasks or ()), limit, seed)
    if key not in _HELDOUT:
        _HELDOUT[key] = _heldout_questions(root, sources, tasks, limit, seed)
    return _HELDOUT[key]


def _heldout_questions(root, sources, tasks, limit, seed):
    recs = ImageTextRecords("heldout", root=root, sources=sources, tasks=tasks)
    qs = []
    for i in range(len(recs)):
        for d in recs.turns[i].as_py():
            qs.append((i, d["q"], d["a"]))
    if limit and limit < len(qs):
        keep = np.sort(np.random.default_rng(seed).choice(len(qs), limit, replace=False))
        qs = [qs[k] for k in keep]
    return recs, qs


def shuffled_rows(rows, seed=0):
    """A fixed swap of records: every record is mapped to a different one (a shuffled cycle)."""
    uniq = sorted(set(rows))
    if len(uniq) < 2:
        return list(rows)
    order = np.random.default_rng(seed + 99).permutation(uniq)
    mapping = {int(a): int(b) for a, b in zip(order, np.roll(order, 1))}
    return [mapping[r] for r in rows]


def score(vla, p, recs, qs, kind, device, amp, shuffle=False, max_new=24, batch=32, seed=0, keep=0):
    rows = [r for r, _, _ in qs]
    if shuffle:
        rows = shuffled_rows(rows, seed)
    cache = {}
    for r in rows:
        if r not in cache:
            cache[r] = recs.image(r)
    images = [cache[r] for r in rows]          # one array per distinct image; generate() stacks a batch at a time
    preds = generate(vla, p, images, [q for _, q, _ in qs], device, amp, max_new=max_new, batch=batch)
    if kind == "vqa":
        hits = [norm_answer(pr) == norm_answer(a) for pr, (_, _, a) in zip(preds, qs)]
        val = float(np.mean(hits)) if hits else float("nan")
    else:
        ious = [iou(parse_box(pr), parse_box(a)) for pr, (_, _, a) in zip(preds, qs)]
        hits = [x >= 0.5 for x in ious]
        val = float(np.mean(hits)) if hits else float("nan")
    examples = [dict(q=q, label=a, pred=pr) for (_, q, a), pr in list(zip(qs, preds))[:keep]]
    return val, examples


def run_gate(vla, p, root, device, amp, max_vqa=0, max_box=0, shuffled=True, batch=32, max_new=24, seed=0):
    """The gate's numbers. With shuffled=False only the two plain scores (used during training)."""
    t0 = time.time()
    res = {}
    vrecs, vq = heldout_questions(root, ["vqav2"], limit=max_vqa, seed=seed)
    brecs, bq = heldout_questions(root, ["bridge"], tasks=["box"], limit=max_box, seed=seed)
    res["vqa"], res["vqa_examples"] = score(vla, p, vrecs, vq, "vqa", device, amp, batch=batch, max_new=max_new, keep=8)
    res["box_iou50"], res["box_examples"] = score(vla, p, brecs, bq, "box", device, amp, batch=batch, max_new=max_new, keep=8)
    res.update(vqa_questions=len(vq), box_questions=len(bq))
    if shuffled:
        res["vqa_shuffled"], _ = score(vla, p, vrecs, vq, "vqa", device, amp, shuffle=True, batch=batch, max_new=max_new, seed=seed)
        res["box_iou50_shuffled"], _ = score(vla, p, brecs, bq, "box", device, amp, shuffle=True, batch=batch,
                                             max_new=max_new, seed=seed)
        res["pass_vqa"] = bool(res["vqa"] >= VQA_PASS)
        res["pass_box"] = bool(res["box_iou50"] >= BOX_PASS)
        res["pass_shuffled"] = bool(res["vqa_shuffled"] < res["vqa"] and res["box_iou50_shuffled"] < res["box_iou50"])
        res["pass"] = res["pass_vqa"] and res["pass_box"] and res["pass_shuffled"]
    res["seconds"] = round(time.time() - t0, 1)
    return res


def gate_metrics(res):
    """The numbers that go into metrics.jsonl (field "gate"), in percent."""
    keys = ["vqa", "box_iou50", "vqa_shuffled", "box_iou50_shuffled"]
    return {k: round(100 * res[k], 2) for k in keys if k in res and res[k] == res[k]}


def load_checkpoint_model(path, device, tiny=None):
    """Build the model a checkpoint was trained with and load its weights."""
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    a = ck["args"]
    vla = V.build(a["lm"], a["stage"], weights="random", tiny=a["tiny"] if tiny is None else tiny)
    vla.load_state_dict(ck["model"], strict=True)
    return vla.to(device), ck


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="a final.pt or ckpt/latest.pt of stage 2a or 2b")
    ap.add_argument("--data-root", default=None, help="the folder holding derived/imagetext (default $OPI_DATA)")
    ap.add_argument("--max-vqa", type=int, default=0, help="questions to score (0 = all, about 5,300)")
    ap.add_argument("--max-box", type=int, default=0, help="box questions to score (0 = all, about 1,000)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--run-id", default=None, help="also log the scores to this run's page")
    ap.add_argument("--page-out", default=None)
    ap.add_argument("--no-fail-exit", action="store_true", help="exit 0 even if the gate fails")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    from common import REVISIONS, Paths

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    bf16 = args.precision == "bf16" or (args.precision == "auto" and device == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16)
    vla, ck = load_checkpoint_model(args.ckpt, device)
    a = ck["args"]
    repo = V.LMS[a["lm"]]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), a["lm"])
    root = Paths(args.data_root).root
    print(f"== gate | {a['lm']} | stage {a['stage']} step {ck['step']} | {device} {'bf16' if bf16 else 'fp32'}", flush=True)
    res = run_gate(vla, p, root, device, amp, args.max_vqa, args.max_box, shuffled=True, batch=args.batch,
                   max_new=args.max_new)
    res.update(ckpt_step=int(ck["step"]), lm=a["lm"], stage=a["stage"])
    out = Path(args.ckpt).resolve().parent / f"gate-{int(ck['step']):06d}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"VQAv2 {100 * res['vqa']:.1f}% (shuffled {100 * res['vqa_shuffled']:.1f}%) on {res['vqa_questions']} questions | "
          f"Bridge box IoU>=0.5 {100 * res['box_iou50']:.1f}% (shuffled {100 * res['box_iou50_shuffled']:.1f}%) on "
          f"{res['box_questions']} | pass: vqa {res['pass_vqa']}, box {res['pass_box']}, shuffled {res['pass_shuffled']} "
          f"-> {'PASS' if res['pass'] else 'FAIL'} | {res['seconds']} s", flush=True)
    print(f"wrote {out}")
    if args.run_id:
        sys.path.insert(0, str(V.REPO / "tools"))
        from run_logger import RunLogger
        page = Path(args.page_out or V.REPO / "outputs" / "run-page")
        run_json = page / "runs" / args.run_id / "run.json"
        if run_json.exists():
            info = json.loads(run_json.read_text())
            log = RunLogger(page, args.run_id, info.get("total_steps", ck["step"]), info, publish=False)
            log.log(int(ck["step"]), gate=gate_metrics(res), gate_pass=res["pass"])
            log.status(int(ck["step"]), "done" if info.get("total_steps", 0) <= ck["step"] else "training",
                       message=f"gate {'passed' if res['pass'] else 'failed'} at step {ck['step']}")
    if not res["pass"] and not args.no_fail_exit:
        sys.exit(1)


if __name__ == "__main__":
    main()
