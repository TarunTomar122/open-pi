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
"""The stage-2a gate (docs/architecture.md, section 6.6, check 6; docs/evaluation.md, stage 2;
docs/decisions.md, section 8).

It reads a checkpoint (stage 2a or 2b), writes greedy answers to held-out questions, and measures:
  VQAv2       exact match on the held-out VQAv2 slice after lower-casing and removing punctuation
              and the articles a, an, the
  Bridge box  on the held-out Bridge box questions, the share of predicted boxes with IoU >= 0.5
              against the label (an answer that does not parse as four numbers is a miss), and
              the mean IoU
  shuffled    both again with each question's image swapped for another record's (a fixed
              permutation in which no record keeps its own image)
It compares them with the baseline: the same scores on the projector-only model, which train.py
writes as gate-baseline.json at the step the LM starts training in stage 2a. The gate passes if
  1. the model uses the image: for VQAv2 and for boxes, the real-image score beats the shuffled
     one by at least max(2 points, 3 standard errors of the difference), and
  2. the LM's training added something: VQAv2 and the box score each rise over the baseline by
     at least max(5 points, 3 standard errors of the difference).
A standard error here is sqrt(p1 (1 - p1) / n1 + p2 (1 - p2) / n2) for two shares p1, p2 on n1,
n2 questions. The absolute numbers are still reported, and so are the old bars (VQAv2 >= 60%,
half of the boxes), which --absolute makes the rule again.
The model sees each question alone, in the training layout: the image, then
"Question: <q>\\nAnswer:", and it writes until a newline or at most --max-new tokens.

Run from the repo root:
  uv run stages/02-base-vla/gate.py --ckpt outputs/stage2/s2a-qwen3-1/final.pt
  uv run stages/02-base-vla/gate.py --ckpt outputs/stage2/s2a-qwen3-1/baseline.pt --as-baseline   # remake the baseline
  uv run stages/02-base-vla/gate.py --ckpt <run>/ckpt/latest.pt --ema                              # the evaluation EMA
  uv run stages/02-base-vla/gate.py --ckpt outputs/smoke/s2a-qwen3-smoke/final.pt --data-root outputs/smoke/data --no-fail-exit
The baseline is read from gate-baseline.json in the checkpoint's folder or the one above it
(--baseline names another). The exit code is 0 on a pass and 1 if not, so a chained stage-2b job
starts only after a pass. The scores go to <ckpt folder>/gate-<step>.json and, with --run-id, to
that run's page.

Which weights: the raw ones, as in every gate that train.py runs itself, or with --ema the evaluation
EMA (train.py --eval-ema; vla.ema_weights refuses a checkpoint without one). The result says which in
its header line, in "weights" ("raw" or "eval_ema") and in its name: gate-<step>-ema.json for the EMA,
so neither writes over the other. The baseline and the run page are always the raw weights'.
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
from batches import Prompter, Share, make_prompter, to_device  # noqa: E402
from imagetext_loader import ImageTextRecords  # noqa: E402

VQA_PASS, BOX_PASS = 0.60, 0.50          # the old absolute bars (--absolute); still reported
RISE_MIN, SHUFFLE_DROP_MIN, Z = 0.05, 0.02, 3.0
WEIGHTS = {"raw": "raw weights", "eval_ema": "evaluation EMA"}       # run_gate's `weights`, in words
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
def generate(vla, p: Prompter, images, questions: list[str], device, amp, max_new=24, batch=32, cache=True,
             return_ids=False, share=None) -> list[str]:
    """Greedy answers, one per (image, question).

    cache=True (the default): one LM pass over the prompts, then one pass per new word over that
    word alone, reading the keys and values of every earlier token from a cache. Prompts are
    right-padded to the longest of the batch, so in the cache a short prompt is followed by padding
    slots; the attention mask hides those slots from the new words, and each new word takes the
    position its sequence has reached (prompt length + words so far), as without the cache.
    cache=False runs the LM over the whole sequence so far for every new word (the training code
    path, no cache); it is kept as the reference the cached path is tested against.
    return_ids=True also returns the generated token ids.
    share (batches.Share): with a group each GPU answers its own batches of questions, and all get every answer."""
    was_training = vla.training
    vla.eval()
    out, out_ids = [], []
    step_fn = _generate_cached if cache else _generate_full
    try:
        # A compiled model (train.py --compile) decodes without compiling: the one-word passes
        # would only add graphs.
        stance = torch.compiler.set_stance("force_eager")
    except (AttributeError, TypeError):
        import contextlib
        stance = contextlib.nullcontext()
    share = share or Share()

    def answer(_, s):
        qs, ims = questions[s:s + batch], images[s:s + batch]
        heads = [p.image_head()[0] + p.question(q) for q in qs]
        return step_fn(vla, p, heads, ims, device, amp, max_new)
    with stance:
        for gen in share.map(answer, share.mine(range(0, len(questions), batch))):
            out_ids += gen
            out += [p.tok.decode(g).split("\n")[0].strip() for g in gen]
    vla.train(was_training)
    return (out, out_ids) if return_ids else out


def _finished(p, t, g):
    return t == p.eos_id or "\n" in p.tok.decode(g)


def _generate_full(vla, p, heads, ims, device, amp, max_new):
    B = len(heads)
    n = np.array([len(h) for h in heads])
    W = int(n.max()) + max_new
    ids = torch.full((B, W), p.pad_id, dtype=torch.long)
    for i, h in enumerate(heads):
        ids[i, :len(h)] = torch.tensor(h)
    b = to_device(dict(ids=ids, kind=torch.zeros_like(ids), image=torch.from_numpy(np.stack(ims))), device)
    with amp:
        img = vla.image_tokens(b["image"])
    cur = torch.tensor(n, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    gen = [[] for _ in range(B)]
    for _ in range(max_new):
        w = int(cur.max())
        sub = dict(ids=b["ids"][:, :w], kind=b["kind"][:, :w])
        pos = torch.arange(w, device=device).expand(B, w)
        with amp:
            emb = vla.lm_inputs(sub, img=img)
            h, _ = vla.lm(emb, torch.ones_like(sub["ids"]), pos)
            logits = vla.lm.logits(h[torch.arange(B, device=device), cur - 1]).float()
        nxt = logits.argmax(-1)
        for i in range(B):
            if done[i]:
                continue
            t = int(nxt[i])
            gen[i].append(t)
            b["ids"][i, cur[i]] = t
            if _finished(p, t, gen[i]):
                done[i] = True
        cur = torch.where(done, cur, cur + 1)
        if bool(done.all()):
            break
    return gen


def _generate_cached(vla, p, heads, ims, device, amp, max_new):
    B = len(heads)
    n = torch.tensor([len(h) for h in heads], device=device)
    W0 = int(n.max())
    ids = torch.full((B, W0), p.pad_id, dtype=torch.long)
    for i, h in enumerate(heads):
        ids[i, :len(h)] = torch.tensor(h)
    b = to_device(dict(ids=ids, kind=torch.zeros_like(ids), image=torch.from_numpy(np.stack(ims))), device)
    rows = torch.arange(B, device=device)
    cache = vla.lm.new_cache(B, device)
    # The prompt pass: the same inputs, mask and positions as the first step without the cache.
    attn = torch.ones(B, W0, dtype=torch.long, device=device)
    with amp:
        emb = vla.lm_inputs(b, img=vla.image_tokens(b["image"]))
        h = vla.lm.step(emb, attn, torch.arange(W0, device=device).expand(B, W0), cache)
        logits = vla.lm.logits(h[rows, n - 1]).float()
    # From now on the padding slots after a short prompt are hidden.
    attn = (torch.arange(W0, device=device)[None] < n[:, None]).long()
    done = torch.zeros(B, dtype=torch.bool, device=device)
    gen = [[] for _ in range(B)]
    for k in range(max_new):
        nxt = logits.argmax(-1)
        for i in range(B):
            if done[i]:
                continue
            t = int(nxt[i])
            gen[i].append(t)
            if _finished(p, t, gen[i]):
                done[i] = True
        if bool(done.all()) or k == max_new - 1:
            break
        # Rows that are done keep feeding their last word; their outputs are never read.
        attn = torch.cat([attn, torch.ones(B, 1, dtype=torch.long, device=device)], 1)
        with amp:
            emb = vla.lm.embed(nxt[:, None])
            h = vla.lm.step(emb, attn, (n + k)[:, None], cache)
            logits = vla.lm.logits(h[:, -1]).float()
    return gen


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
    # The index's own held-out rows only: extra D7 shards never change the questions, so a baseline
    # and a later gate always score the same set.
    recs = ImageTextRecords("heldout", root=root, sources=sources, tasks=tasks, d7_glob=None)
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


def score(vla, p, recs, qs, kind, device, amp, shuffle=False, max_new=24, batch=32, seed=0, keep=0, share=None):
    rows = [r for r, _, _ in qs]
    if shuffle:
        rows = shuffled_rows(rows, seed)
    cache, share = {}, share or Share()
    own = {k for s in share.mine(range(0, len(rows), batch)) for k in range(s, s + batch)}      # the questions this GPU answers
    for k, r in enumerate(rows):
        if r not in cache and k in own:
            cache[r] = recs.image(r)
    images = [cache.get(r) for r in rows]          # one array per distinct image; generate() stacks a batch at a time
    preds = generate(vla, p, images, [q for _, q, _ in qs], device, amp, max_new=max_new, batch=batch, share=share)
    if kind == "vqa":
        hits = [norm_answer(pr) == norm_answer(a) for pr, (_, _, a) in zip(preds, qs)]
        val, miou = (float(np.mean(hits)) if hits else float("nan")), None
    else:
        ious = [iou(parse_box(pr), parse_box(a)) for pr, (_, _, a) in zip(preds, qs)]
        hits = [x >= 0.5 for x in ious]
        val = float(np.mean(hits)) if hits else float("nan")
        miou = float(np.mean(ious)) if ious else float("nan")
    examples = [dict(q=q, label=a, pred=pr) for (_, q, a), pr in list(zip(qs, preds))[:keep]]
    return val, examples, miou


def run_gate(vla, p, root, device, amp, max_vqa=0, max_box=0, shuffled=True, batch=32, max_new=24, seed=0, share=None, weights="raw"):
    """The gate's numbers. With shuffled=False only the two plain scores (used during training). share: as in generate().
    weights: what the caller loaded into the model, "raw" or "eval_ema"; it is only written down."""
    t0 = time.time()
    res = dict(weights=weights)
    vrecs, vq = heldout_questions(root, ["vqav2"], limit=max_vqa, seed=seed)
    brecs, bq = heldout_questions(root, ["bridge"], tasks=["box"], limit=max_box, seed=seed)
    res["vqa"], res["vqa_examples"], _ = score(vla, p, vrecs, vq, "vqa", device, amp, batch=batch, max_new=max_new, keep=8, share=share)
    res["box_iou50"], res["box_examples"], res["box_miou"] = score(vla, p, brecs, bq, "box", device, amp, batch=batch,
                                                                   max_new=max_new, keep=8, share=share)
    res.update(vqa_questions=len(vq), box_questions=len(bq))
    if shuffled:
        res["vqa_shuffled"], _, _ = score(vla, p, vrecs, vq, "vqa", device, amp, shuffle=True, batch=batch, max_new=max_new, seed=seed)
        res["box_iou50_shuffled"], _, res["box_miou_shuffled"] = score(vla, p, brecs, bq, "box", device, amp, shuffle=True,
                                                                       batch=batch, max_new=max_new, seed=seed)
        res["vqa_at_least_60"] = bool(res["vqa"] >= VQA_PASS)       # the old bars, for the record
        res["box_at_least_50"] = bool(res["box_iou50"] >= BOX_PASS)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def se_diff(p1, n1, p2, n2) -> float:
    """Standard error of the difference of two shares p1 (on n1 questions) and p2 (on n2)."""
    v = lambda p, n: p * (1 - p) / max(n, 1)
    return float(np.sqrt(v(p1, n1) + v(p2, n2)))


def verdict(res, base=None, absolute=False) -> dict:
    """The pass rule (module docstring). res: run_gate(..., shuffled=True); base: the baseline's
    run_gate result, or None. Returns the margins, thresholds and pass flags; "why" says what
    failed."""
    nv, nb = res["vqa_questions"], res["box_questions"]
    out, why = {}, []
    for k, n in (("vqa", nv), ("box_iou50", nb)):
        drop, need = res[k] - res[k + "_shuffled"], max(SHUFFLE_DROP_MIN, Z * se_diff(res[k], n, res[k + "_shuffled"], n))
        out[f"shuffle_drop_{k}"], out[f"shuffle_drop_{k}_needed"] = round(drop, 4), round(need, 4)
        out[f"pass_shuffled_{k}"] = bool(drop >= need)
        if not out[f"pass_shuffled_{k}"]:
            why.append(f"{k}: shuffled images score {100 * drop:.1f} points lower, {100 * need:.1f} needed")
    out["pass_shuffled"] = out["pass_shuffled_vqa"] and out["pass_shuffled_box_iou50"]
    if absolute:
        out["rule"] = "absolute: VQAv2 >= 60%, box hits >= 50%, shuffled images lower"
        out["pass_vqa"], out["pass_box"] = res["vqa_at_least_60"], res["box_at_least_50"]
        why += [] if out["pass_vqa"] else ["VQAv2 under 60%"]
        why += [] if out["pass_box"] else ["box hits under 50%"]
    elif base is None:
        out["rule"] = "rise over the projector-only baseline"
        out["pass_vqa"] = out["pass_box"] = False
        why.append("no baseline (gate-baseline.json) to compare with")
    else:
        out["rule"] = "rise over the projector-only baseline"
        out["baseline"] = {k: base[k] for k in ("vqa", "box_iou50", "box_miou", "vqa_shuffled", "box_iou50_shuffled",
                                                "vqa_questions", "box_questions", "ckpt_step") if k in base}
        out["baseline"]["weights"] = base.get("weights", "raw")       # a baseline from before 26 Dec does not say: raw
        if (base["vqa_questions"], base["box_questions"]) != (nv, nb):
            why.append(f"the baseline was scored on {base['vqa_questions']} VQAv2 and {base['box_questions']} box "
                       f"questions, not {nv} and {nb}")
        for k, n, flag in (("vqa", nv, "pass_vqa"), ("box_iou50", nb, "pass_box")):
            rise = res[k] - base[k]
            need = max(RISE_MIN, Z * se_diff(res[k], n, base[k], base[f"{'vqa' if k == 'vqa' else 'box'}_questions"]))
            out[f"rise_{k}"], out[f"rise_{k}_needed"] = round(rise, 4), round(need, 4)
            out[flag] = bool(rise >= need)
            if rise < need:
                why.append(f"{k}: rose {100 * rise:.1f} points over the baseline, {100 * need:.1f} needed")
        if any(w.startswith("the baseline was scored") for w in why):
            out["pass_vqa"] = out["pass_box"] = False
    out["pass"] = bool(out["pass_shuffled"] and out["pass_vqa"] and out["pass_box"])
    out["why"] = why
    return out


def summary(res) -> str:
    s = (f"{WEIGHTS[res.get('weights', 'raw')]}: VQAv2 {100 * res['vqa']:.1f}% on {res['vqa_questions']} questions | Bridge box IoU>=0.5 "
         f"{100 * res['box_iou50']:.1f}% (mean IoU {res['box_miou']:.3f}) on {res['box_questions']}")
    if "vqa_shuffled" in res:
        s += (f" | shuffled images: VQAv2 {100 * res['vqa_shuffled']:.1f}%, boxes {100 * res['box_iou50_shuffled']:.1f}%")
    return s


def gate_metrics(res):
    """The numbers that go into metrics.jsonl (field "gate"), in percent (mean IoU as it is)."""
    keys = ["vqa", "box_iou50", "vqa_shuffled", "box_iou50_shuffled"]
    out = {k: round(100 * res[k], 2) for k in keys if k in res and res[k] == res[k]}
    if res.get("box_miou") == res.get("box_miou"):
        out["box_miou"] = round(res["box_miou"], 4)
    return out


def find_baseline(ckpt, given=None):
    """gate-baseline.json: the given path, else next to the checkpoint or one folder up
    (for ckpt/latest.pt)."""
    if given:
        return Path(given) if Path(given).exists() else None
    here = Path(ckpt).resolve().parent
    for d in (here, here.parent):
        if (d / "gate-baseline.json").exists():
            return d / "gate-baseline.json"
    return None


def load_checkpoint_model(path, device, tiny=None, ema=False):
    """Build the model a checkpoint was trained with and load its weights: the raw ones, or with ema=True its evaluation
    EMA (vla.ema_weights: a checkpoint without one is refused, also when it holds a self-flow teacher)."""
    ck = V.read_checkpoint(path)
    shadow = V.ema_weights(ck, path)[0] if ema else None
    # The LM, the projector, and the video (stage 3) and v2 parts the run was trained with.
    vla = V.build_from_args(ck["args"], tiny=tiny)
    filled = V.load_weights(vla, ck["model"])       # an older 2b checkpoint lacks the ViT head's instruction parts
    if ema:
        V.apply_ema(vla, shadow, filled)
    return vla.to(device), ck


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="a final.pt or ckpt/latest.pt of stage 2a or 2b")
    ap.add_argument("--ema", action="store_true", help="score the evaluation EMA (train.py --eval-ema), not the raw weights")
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
    ap.add_argument("--baseline", default=None, help="the projector-only scores (default: gate-baseline.json next to "
                    "the checkpoint or one folder up)")
    ap.add_argument("--as-baseline", action="store_true",
                    help="score this checkpoint and write it as gate-baseline.json in its folder; no verdict")
    ap.add_argument("--absolute", action="store_true", help="the old rule: VQAv2 >= 60%% and half of the boxes")
    args = ap.parse_args()
    if args.ema and args.as_baseline:
        ap.error("--as-baseline scores the projector-only model, whose raw weights every later gate compares with: leave out --ema")
    from common import Paths

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    bf16 = args.precision == "bf16" or (args.precision == "auto" and device == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16)
    vla, ck = load_checkpoint_model(args.ckpt, device, ema=args.ema)
    a, weights = ck["args"], "eval_ema" if args.ema else "raw"
    kept = V.ema_weights(ck, args.ckpt)[1] if args.ema else None
    p = make_prompter(a["lm"], vla.n_image)
    root = Paths(args.data_root).root
    print(f"== gate | {a['lm']} | stage {a['stage']} step {ck['step']} | {WEIGHTS[weights]}"
          + (f" (decay {kept.get('decay', '?')})" if kept else "") + f" | {device} {'bf16' if bf16 else 'fp32'}", flush=True)
    if not args.ema and V.has_eval_ema(ck):
        print("the checkpoint also holds an evaluation EMA; scoring the raw weights (--ema scores the EMA)", flush=True)
    res = run_gate(vla, p, root, device, amp, args.max_vqa, args.max_box, shuffled=True, batch=args.batch,
                   max_new=args.max_new, weights=weights)
    res.update(ckpt=Path(args.ckpt).name, ckpt_step=int(ck["step"]), lm=a["lm"], stage=a["stage"], ema=kept)
    if args.as_baseline:
        out = Path(args.ckpt).resolve().parent / "gate-baseline.json"
        res["what"] = "projector-only baseline"
        out.write_text(json.dumps(res, indent=1) + "\n")
        print(f"baseline: {summary(res)} | {res['seconds']} s\nwrote {out}", flush=True)
        return
    bpath = find_baseline(args.ckpt, args.baseline)
    base = json.loads(bpath.read_text()) if bpath else None
    res.update(verdict(res, base, absolute=args.absolute))
    res["baseline_file"] = bpath.name if bpath else None
    out = Path(args.ckpt).resolve().parent / f"gate-{int(ck['step']):06d}{'-ema' if args.ema else ''}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    b = res.get("baseline")
    print(summary(res) + (f" | baseline (step {b.get('ckpt_step')}, {WEIGHTS[b['weights']]}): VQAv2 {100 * b['vqa']:.1f}%, boxes "
                          f"{100 * b['box_iou50']:.1f}%" if b else " | no baseline"), flush=True)
    print(f"pass: shuffled {res['pass_shuffled']}, VQAv2 {res['pass_vqa']}, box {res['pass_box']} ({res['rule']}) -> "
          f"{'PASS' if res['pass'] else 'FAIL'}" + (f" | {'; '.join(res['why'])}" if res["why"] else "")
          + f" | {res['seconds']} s", flush=True)
    print(f"wrote {out}")
    if args.run_id and args.ema:
        print("not on the run page: its gate scores are the raw weights'", flush=True)
    elif args.run_id:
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
