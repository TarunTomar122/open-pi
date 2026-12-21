# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
# ]
#
# # Same torch as p7_text.py: on Linux from the PyTorch CUDA 12.6 index, on a Mac the plain wheel.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""P12 verify: check every Bridge box question against a second detector, and drop the boxes it does not confirm.

The ECoT boxes come from an automatic detector, and P12 Bridge's name cleaning cannot see a box
that sits on the wrong object or misses its object badly. This step asks a second, independent
open-vocabulary detector, OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0), to find the
named object on the same frame. ECoT made its boxes with Grounding DINO, so a different detector
family gives a second opinion rather than the same mistake twice.

The rule. A box question "Where is the <name>? Answer with a box." keeps its box only if OWLv2,
asked for "a photo of a <name>", returns some box with score >= --min-score whose overlap (IoU)
with the ECoT box is >= --iou (default 0.5). Every box record holds exactly one box, so a record
whose box fails is dropped. Object lists, gripper points and traces are separate records and stay
as they are. Both splits are checked: the held-out box questions of the stage-2a gate are scored
by IoU against these same boxes, so a wrong box there would mark a right answer wrong.

How it runs. The box records (about 101,000) are put in a fixed random order and cut into shards
of --shard-size. Each shard runs on the GPU in bfloat16 (float32 on a CPU or a Mac) and writes
derived/imagetext/records/bridge_verify/shard-XXX.parquet. For each record it keeps the
detector's top box and every box that overlaps the ECoT box better than all boxes with a higher
score (score >= 0.02), with their scores and IoUs. That short list answers "is there a box with
score >= s and IoU >= u?" exactly for any s and u, so the thresholds apply only in the last part,
which reruns in seconds with --merge-only --iou X --min-score Y. A finished shard is skipped on a
rerun, so the job resumes after a time limit.

When every shard is done, it writes:
  derived/imagetext/records/bridge_verified.parquet   bridge.parquet without the dropped box records
  derived/imagetext/reports/bridge_verify.json        kept and dropped per object name and split,
                                                      IoU and score histograms, the thresholds
  derived/checks/p12_verify_sheet.png                 48 random kept and 48 random dropped boxes
                                                      on their frames, for a person to look at
imagetext_loader.ImageTextRecords reads bridge_verified.parquet in place of the Bridge rows of
the index when the file exists, so p12_check.py does not need to run again.

The large Bridge set (p12_bridge_big.py, --set big). Its box questions and its left/right and
closer questions rely on boxes; every (frame, object name) pair they use is one check, and all
checks of a frame go through the detector in one pass of the image encoder. Frame mode runs every
such frame; track mode runs 3 frames per (episode, object) and carries the verdict to that
object's other boxes when they overlap a passed box (see big_checks and track_verdict). A record
is dropped if any box it relies on is dropped. The work is cut into parts of 4,000 frames, and a
Slurm array splits the parts (--array-task, --array-size); a separate --merge-only run writes the
checked training shards to derived/imagetext/records/d7/ (read by imagetext_loader) and the
held-out shard to records/d7_heldout/, plus reports/bridge_big_verify.json and
derived/checks/p12_verify_big_sheet.png. --simulate-track (frame mode) reports what track mode
would have kept from the same detections.

Run from the repo root:
  uv run stages/00-set-the-table/data/p12_verify.py --fetch          # once, with network: the weights
  uv run stages/00-set-the-table/data/p12_verify.py                  # all shards, then the merge
  uv run stages/00-set-the-table/data/p12_verify.py --merge-only --iou 0.5 --min-score 0.1
  uv run stages/00-set-the-table/data/p12_verify.py --max-records 48 --partial    # a laptop test
  uv run stages/00-set-the-table/data/p12_verify.py --set big --plan-only        # frames to run, both modes
  uv run stages/00-set-the-table/data/p12_verify.py --set big --array-task 0 --array-size 24
  uv run stages/00-set-the-table/data/p12_verify.py --set big --merge-only --simulate-track
"""
import argparse
import collections
import io
import json
import os
import re
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import REVISIONS, Checks, Paths, atomic_write_json, banner, n_cpus, write_parquet
from imagetext import box_iou, parse_box, stable_unit

DETECTOR = "google/owlv2-base-patch16-ensemble"
PROMPT = "a photo of a {}"
IOU = 0.5
MIN_SCORE = 0.1
KEEP_FLOOR = 0.02         # detections below this score are never stored
SHARD_SIZE = 5000
SEED = 0
_Q = re.compile(r"^Where is the (.+)\? Answer with a box\.$")


def phrase_of(question: str) -> str:
    m = _Q.match(question)
    if not m:
        raise ValueError(f"not a box question: {question!r}")
    return m.group(1)


def local_or_hub(paths: Paths, repo: str) -> str:
    p = paths.weights(repo)
    return str(p) if (p / "config.json").exists() else repo


def fetch(paths: Paths):
    """Download the detector at its pinned commit into raw/weights/, as P1 does for the others."""
    from huggingface_hub import snapshot_download
    dst = paths.weights(DETECTOR)
    snapshot_download(DETECTOR, revision=REVISIONS[DETECTOR], local_dir=dst,
                      allow_patterns=["*.json", "*.txt", "model.safetensors"])
    print(f"{DETECTOR} at {REVISIONS[DETECTOR][:12]} in {dst}")


# ---------- The plan: which box records go in which shard ----------
def box_records(paths: Paths) -> pa.Table:
    t = pq.read_table(paths.imagetext / "records" / "bridge.parquet")
    return t.filter(pc.equal(t["task"], "box"))


def plan(boxes: pa.Table, max_records: int | None, shard_size: int):
    ids = boxes["id"].to_pylist()
    order = sorted(range(len(ids)), key=lambda i: stable_unit(f"verify/{ids[i]}"))
    if max_records:
        order = order[:max_records]
    return [order[k:k + shard_size] for k in range(0, len(order), shard_size)]


def shard_path(paths: Paths, k: int):
    return paths.imagetext / "records" / "bridge_verify" / f"shard-{k:03d}.parquet"


def shard_done(paths: Paths, k: int, ids: list) -> bool:
    p = shard_path(paths, k)
    return p.exists() and pq.read_table(p, columns=["id"])["id"].to_pylist() == ids


# ---------- The detector ----------
class Frames:
    """The frames of a list of box records as uint8 arrays, for a DataLoader with workers."""

    def __init__(self, root, tars, offsets, sizes):
        from imagetext_loader import TarReader
        self.reader, self.tars, self.offsets, self.sizes = TarReader(root), tars, offsets, sizes

    def __len__(self):
        return len(self.tars)

    def __getitem__(self, i):
        from PIL import Image
        data = self.reader.read(self.tars[i], int(self.offsets[i]), int(self.sizes[i]))
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


class Detector:
    """OWLv2 with the image preparation done on the GPU: a 256 x 256 frame needs no padding, and
    the processor's resize to 960 x 960 is a plain bilinear upscale (its smoothing applies only
    when shrinking), so the frames go to the card as uint8 and are resized there."""

    def __init__(self, paths: Paths, device: str):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        src = local_or_hub(paths, DETECTOR)
        kw = {} if os.path.isdir(src) else dict(revision=REVISIONS[DETECTOR])
        self.proc = Owlv2Processor.from_pretrained(src, **kw)
        self.dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32   # 11 GB cards have no bf16
        self.model = Owlv2ForObjectDetection.from_pretrained(src, dtype=self.dtype, **kw).to(device).eval()
        ip = self.proc.image_processor
        self.size = ip.size["height"]
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)
        self.device = device

    def pixels(self, frames):
        import torch
        import torch.nn.functional as F
        x = torch.as_tensor(np.stack(frames), device=self.device).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return ((x - self.mean) / self.std).to(self.dtype)

    def __call__(self, frames, phrases, ecot_boxes):
        """For each frame, its own phrase and ECoT box (0-1000 grid). Returns per frame, highest
        score first, the top box and each box whose IoU with the ECoT box beats every box scored
        above it: boxes on the grid, scores and IoUs."""
        return [r[0] for r in self.multi(frames, [[p] for p in phrases], [[b] for b in ecot_boxes])]

    def multi(self, frames, phrases, ecot_boxes):
        """Several phrases per frame in one pass of the image encoder, which costs nearly all the
        time: phrases[k] and ecot_boxes[k] are the lists for frames[k]. Returns one list per frame,
        one summary per phrase, as __call__ does."""
        import torch
        B, Q = len(frames), max(len(p) for p in phrases)
        texts = [PROMPT.format(p[q]) if q < len(p) else "" for p in phrases for q in range(Q)]
        boxes = np.zeros((B, Q, 4), np.float32)
        for k, bl in enumerate(ecot_boxes):
            boxes[k, :len(bl)] = bl
        text = self.proc.tokenizer(texts, padding="max_length", max_length=16, truncation=True,
                                   return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(pixel_values=self.pixels(frames), input_ids=text["input_ids"],
                             attention_mask=text["attention_mask"])
            score = out.logits.float().sigmoid().permute(0, 2, 1).reshape(B * Q, -1)     # (B*Q, patches)
            cx, cy, w, h = out.pred_boxes.float().unbind(-1)
            det = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1) * 1000
            det = det[:, None].expand(-1, Q, -1, -1).reshape(B * Q, -1, 4)
            e = torch.as_tensor(boxes.reshape(B * Q, 4), device=self.device)[:, None, :]
            ix = (torch.minimum(det[..., 2], e[..., 2]) - torch.maximum(det[..., 0], e[..., 0])).clamp(min=0)
            iy = (torch.minimum(det[..., 3], e[..., 3]) - torch.maximum(det[..., 1], e[..., 1])).clamp(min=0)
            inter = ix * iy
            union = ((det[..., 2] - det[..., 0]) * (det[..., 3] - det[..., 1])
                     + (e[..., 2] - e[..., 0]) * (e[..., 3] - e[..., 1]) - inter)
            iou = inter / union.clamp(min=1e-6)
            score, order = score.sort(dim=1, descending=True)
            iou = iou.gather(1, order)
            det = det.gather(1, order[..., None].expand(-1, -1, 4))
            best_any = iou.max(1).values                                        # best overlap at any score
            # A box is worth keeping if no box with a higher score overlaps the ECoT box as well.
            front = iou > torch.cat([torch.full_like(iou[:, :1], -1), iou.cummax(1).values[:, :-1]], 1)
            front &= score >= KEEP_FLOOR
            front[:, 0] = True                                                  # always keep the top box
        score, iou, det, front, best_any = (v.cpu().numpy() for v in (score, iou, det, front, best_any))
        res = [dict(det_scores=score[k][front[k]].round(4).tolist(), det_ious=iou[k][front[k]].round(4).tolist(),
                    det_boxes=det[k][front[k]].round().astype(int).tolist(), best_iou_any=round(float(best_any[k]), 4))
               for k in range(B * Q)]
        return [[res[k * Q + q] for q in range(len(phrases[k]))] for k in range(B)]


def shard_schema():
    return pa.schema([("id", pa.string()), ("phrase", pa.string()), ("ecot_box", pa.list_(pa.int32())),
                      ("det_boxes", pa.list_(pa.list_(pa.int32()))), ("det_scores", pa.list_(pa.float32())),
                      ("det_ious", pa.list_(pa.float32())), ("best_iou_any", pa.float32())])


def run_shard(paths: Paths, det: Detector, boxes: pa.Table, rows: list, k: int, batch: int, workers: int):
    import torch
    t = boxes.take(pa.array(rows))
    ids = t["id"].to_pylist()
    phrases = [phrase_of(tr[0]["q"]) for tr in t["turns"].to_pylist()]
    ecot = [list(parse_box(tr[0]["a"])) for tr in t["turns"].to_pylist()]
    frames = Frames(paths.root, t["image_tar"].to_pylist(), t["image_offset"].to_numpy(), t["image_size"].to_numpy())
    dl = torch.utils.data.DataLoader(frames, batch_size=batch, num_workers=workers, collate_fn=list,
                                     persistent_workers=False, prefetch_factor=4 if workers else None)
    out, i = [], 0
    for imgs in dl:
        out += det(imgs, phrases[i:i + len(imgs)], ecot[i:i + len(imgs)])
        i += len(imgs)
    cols = dict(id=ids, phrase=phrases, ecot_box=ecot, **{c: [r[c] for r in out] for c in
                                                           ("det_boxes", "det_scores", "det_ious", "best_iou_any")})
    write_parquet(pa.Table.from_pydict(cols, schema=shard_schema()), shard_path(paths, k))


# ---------- Thresholds, outputs, report and sheet ----------
def decide(v: pa.Table, iou: float, min_score: float) -> np.ndarray:
    """keep[i]: some detection with score >= min_score overlaps the ECoT box by IoU >= iou."""
    s, u = v["det_scores"].to_pylist(), v["det_ious"].to_pylist()
    return np.array([any(a >= min_score and b >= iou for a, b in zip(si, ui)) for si, ui in zip(s, u)])


def best_iou(v: pa.Table, min_score: float) -> np.ndarray:
    """Per record: the best IoU among detections with score >= min_score (0 if there are none)."""
    s, u = v["det_scores"].to_pylist(), v["det_ious"].to_pylist()
    return np.array([max([b for a, b in zip(si, ui) if a >= min_score], default=0.0) for si, ui in zip(s, u)])


def hist(values, edges):
    c, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
    return {f"{lo:.2f}-{hi:.2f}": int(n) for lo, hi, n in zip(edges[:-1], edges[1:], c)}


def draw_sheet(paths: Paths, boxes: pa.Table, v: pa.Table, keep: np.ndarray, min_score: float, out_path,
               n_each=48, seed=SEED):
    """n_each random kept and n_each random dropped records: the ECoT box in green (kept) or red
    (dropped), and the detector's best-matching box above min_score in blue (dotted outline if none
    passes the score, then its top box). Kept come first, then dropped."""
    from PIL import Image, ImageDraw

    from common import contact_sheet
    from imagetext_loader import TarReader
    reader = TarReader(paths.root)
    by_id = {r: i for i, r in enumerate(boxes["id"].to_pylist())}
    vr = v.to_pylist()
    rng = np.random.default_rng(seed)
    imgs, caps = [], []
    for want, col in ((True, (0, 200, 0)), (False, (230, 0, 0))):
        pool = np.flatnonzero(keep == want)
        for i in sorted(rng.choice(pool, min(n_each, len(pool)), replace=False).tolist(), key=lambda i: vr[i]["id"]):
            r = vr[i]
            b = boxes.slice(by_id[r["id"]], 1).to_pylist()[0]
            im = Image.open(io.BytesIO(reader.read(b["image_tar"], b["image_offset"], b["image_size"]))).convert("RGB")
            im = im.resize((384, 384), Image.Resampling.BICUBIC)
            d = ImageDraw.Draw(im)
            g = lambda c: [x / 1000 * 384 for x in c]
            ok = [k for k, s in enumerate(r["det_scores"]) if s >= min_score]
            if ok:
                k = max(ok, key=lambda k: r["det_ious"][k])
                d.rectangle(g(r["det_boxes"][k]), outline=(40, 120, 255), width=2)
                det_txt = f"det iou {r['det_ious'][k]:.2f} s {r['det_scores'][k]:.2f}"
            else:
                bb = g(r["det_boxes"][0])
                for x in range(int(bb[0]), int(bb[2]), 8):
                    d.line([x, bb[1], x + 4, bb[1]], fill=(40, 120, 255), width=2)
                    d.line([x, bb[3], x + 4, bb[3]], fill=(40, 120, 255), width=2)
                for y in range(int(bb[1]), int(bb[3]), 8):
                    d.line([bb[0], y, bb[0], y + 4], fill=(40, 120, 255), width=2)
                    d.line([bb[2], y, bb[2], y + 4], fill=(40, 120, 255), width=2)
                det_txt = f"none >= {min_score}; top s {r['det_scores'][0]:.2f}"
            d.rectangle(g(r["ecot_box"]), outline=col, width=3)
            imgs.append(np.asarray(im))
            caps.append(f"{'KEEP' if want else 'DROP'} {r['phrase'][:30]}\n{det_txt}")
    if imgs:
        contact_sheet(imgs, caps, cols=8, out=out_path)
    return len(imgs)


def merge(paths: Paths, checks: Checks, boxes: pa.Table, shards: list, args, seconds: float):
    v = pa.concat_tables([pq.read_table(shard_path(paths, k)) for k in range(len(shards))])
    keep = decide(v, args.iou, args.min_score)
    split_of = dict(zip(boxes["id"].to_pylist(), boxes["split"].to_pylist()))
    vid, phr = v["id"].to_pylist(), v["phrase"].to_pylist()

    allrec = pq.read_table(paths.imagetext / "records" / "bridge.parquet")
    verified = set(vid)
    dropped = {i for i, k in zip(vid, keep) if not k}
    unverified = [i for i in boxes["id"].to_pylist() if i not in verified]
    if not args.partial:
        checks.check("every Bridge box record was checked by the detector", not unverified, len(unverified))
    # A box record that the detector did not see (only in a test with --max-records) is left out too,
    # so the output never holds an unchecked box.
    out_mask = [not (t == "box" and (i in dropped or i not in verified))
                for i, t in zip(allrec["id"].to_pylist(), allrec["task"].to_pylist())]
    out = allrec.filter(pa.array(out_mask))
    write_parquet(out, paths.imagetext / "records" / "bridge_verified.parquet")

    per_phrase = collections.defaultdict(lambda: dict(kept=0, dropped=0))
    per_split = collections.defaultdict(lambda: dict(kept=0, dropped=0))
    for i, p, k in zip(vid, phr, keep):
        per_phrase[p]["kept" if k else "dropped"] += 1
        per_split[split_of[i]]["kept" if k else "dropped"] += 1
    for d in list(per_phrase.values()) + list(per_split.values()):
        d["kept_share"] = round(d["kept"] / max(1, d["kept"] + d["dropped"]), 3)
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    bi = best_iou(v, args.min_score)
    top_score = np.array([s[0] for s in v["det_scores"].to_pylist()])
    report = dict(
        detector=DETECTOR, revision=REVISIONS[DETECTOR], prompt=PROMPT, iou=args.iou, min_score=args.min_score,
        checked=len(v), kept=int(keep.sum()), dropped=int((~keep).sum()), kept_share=round(float(keep.mean()), 4),
        by_split=dict(per_split),
        records_before=allrec.num_rows, records_after=out.num_rows,
        by_task_after=dict(collections.Counter(f"{s}/{t}" for s, t in zip(out["split"].to_pylist(), out["task"].to_pylist()))),
        iou_histogram=dict(note=f"best IoU with the ECoT box among detections with score >= {args.min_score}",
                           counts=hist(bi, edges)),
        iou_any_score_histogram=dict(note="best IoU with the ECoT box among all detections, at any score",
                                     counts=hist(v["best_iou_any"].to_numpy(), edges)),
        top_score_histogram=dict(note="score of the detector's top box for the phrase", counts=hist(top_score, edges)),
        detector_seconds=round(seconds, 1),
        by_phrase=dict(sorted(per_phrase.items(), key=lambda kv: -(kv[1]["kept"] + kv[1]["dropped"]))),
    )
    atomic_write_json(paths.imagetext / "reports" / "bridge_verify.json", report)
    checks.info("box records kept / dropped", dict(checked=len(v), kept=report["kept"], dropped=report["dropped"],
                                                   kept_share=report["kept_share"], by_split=report["by_split"]))
    common_names = list(report["by_phrase"].items())[:15]
    checks.info("most common object names: kept share", {p: d["kept_share"] for p, d in common_names})
    checks.info("best IoU histogram (score >= min)", report["iou_histogram"]["counts"])
    if not args.partial:
        n_train = sum(1 for s, t in zip(out["split"].to_pylist(), out["task"].to_pylist()) if s == "train" and t == "box")
        checks.check("at least half the training box records are kept", n_train >= 50_000, n_train)
    n = draw_sheet(paths, boxes, v, keep, args.min_score, paths.checks / "p12_verify_sheet.png", seed=args.sheet_seed)
    checks.look("p12_verify_sheet.png", f"{n} boxes, kept first (green ECoT box), then dropped (red ECoT box); blue = "
                "the detector's best-matching box with score >= min (dotted: none passed, its top box). A kept box "
                "should sit on the named object; a dropped one should be wrong or badly off")
    return report


# ---------- The large Bridge set (p12_bridge_big.py): --set big ----------
# The records live in shards; every box a record relies on (one for a box question, two for a
# left/right or closer question) is a row of the shard's .boxes.parquet. A "check" is one (frame,
# object name) pair: names are unique within a frame, so its box is fixed. All checks of one frame
# go through OWLv2 together, so the cost is one image pass per frame.
#   frame mode  every frame that holds a check is run.
#   track mode  for each (episode, object name), only TRACK_FRAMES of its frames are run (first,
#               middle, last); the object passes if most of them pass. Its other boxes keep that
#               verdict only if they overlap (IoU >= PROP_IOU) the box of the nearest checked frame
#               that passed, so a box on an object that has moved, or a box that jumped to another
#               object, is dropped. In frame mode, --simulate-track computes what track mode would
#               have kept from the same detections, which measures the rule.
BIG_DIR = "bridge_big"
TRACK_FRAMES = 3
PROP_IOU = 0.5
BIG_PART = 4000         # frames per part file


def big_index(paths: Paths) -> dict:
    return json.loads((paths.imagetext / "records" / BIG_DIR / "index.json").read_text())


def big_checks(paths: Paths, index: dict, max_episodes: int | None):
    """The box rows of every shard and the unique checks they need."""
    parts = []
    for sh in index["shards"]:
        t = pq.read_table(paths.imagetext / sh["boxes"])
        parts.append(t.append_column("shard", pa.array([sh["name"]] * t.num_rows, pa.string())))
    rows = pa.concat_tables(parts)
    if max_episodes:
        eps = sorted(set(rows["episode"].to_pylist()), key=lambda e: stable_unit(f"verify-ep/{e}"))[:max_episodes]
        rows = rows.filter(pc.is_in(rows["episode"], pa.array(eps, pa.int32())))
    tar, off, phr = (rows[c].to_pylist() for c in ("image_tar", "image_offset", "phrase"))
    row_check, ck = [], {}
    for i, k in enumerate(zip(tar, off, phr)):
        if k not in ck:
            ck[k] = len(ck)
        row_check.append(ck[k])
    first = np.zeros(len(ck), np.int64)
    first[np.array(row_check)[::-1]] = np.arange(len(row_check))[::-1]     # first row of every check
    c = rows.take(pa.array(first)).select(["episode", "frame", "image_tar", "image_offset", "image_size", "phrase", "ecot_box"])
    c = c.append_column("id", pa.array([f"{t}#{o}#{p}" for t, o, p in ck], pa.string()))
    return rows, np.array(row_check, np.int64), c


def track_choice(c: pa.Table) -> np.ndarray:
    """Track mode: which checks are run (bool per check)."""
    tracks = collections.defaultdict(list)
    for i, (e, f, p) in enumerate(zip(c["episode"].to_pylist(), c["frame"].to_pylist(), c["phrase"].to_pylist())):
        tracks[(e, p)].append((f, i))
    run = np.zeros(c.num_rows, bool)
    for items in tracks.values():
        items.sort()
        for k in sorted({0, len(items) // 2, len(items) - 1})[:TRACK_FRAMES]:
            run[items[k][1]] = True
    return run


def frame_groups(c: pa.Table, run: np.ndarray):
    """The frames to run: frame key -> check indices (all checks of a frame that holds a run check)."""
    key = [f"{t}#{o}" for t, o in zip(c["image_tar"].to_pylist(), c["image_offset"].to_pylist())]
    need = {key[i] for i in np.flatnonzero(run)}
    groups = collections.defaultdict(list)
    for i, k in enumerate(key):
        if k in need:
            groups[k].append(i)
    order = sorted(groups, key=lambda k: stable_unit(f"verify/{k}"))
    return [(k, groups[k]) for k in order]


def big_part_path(paths: Paths, mode: str, k: int):
    return paths.imagetext / "records" / "bridge_big_verify" / f"{mode}-part-{k:04d}.parquet"


def big_part_done(paths, mode, k, want_ids) -> bool:
    p = big_part_path(paths, mode, k)
    return p.exists() and pq.read_table(p, columns=["id"])["id"].to_pylist() == want_ids


def run_big_part(paths: Paths, det: Detector, c: pa.Table, groups, path, batch: int, workers: int):
    import torch
    ids, phrase, ecot = c["id"].to_pylist(), c["phrase"].to_pylist(), c["ecot_box"].to_pylist()
    tar, off, size = c["image_tar"].to_pylist(), c["image_offset"].to_numpy(), c["image_size"].to_numpy()
    first = [g[0] for _, g in groups]
    frames = Frames(paths.root, [tar[i] for i in first], off[first], size[first])
    dl = torch.utils.data.DataLoader(frames, batch_size=batch, num_workers=workers, collate_fn=list,
                                     persistent_workers=False, prefetch_factor=4 if workers else None)
    out_rows, k = [], 0
    for imgs in dl:
        gs = [g for _, g in groups[k:k + len(imgs)]]
        res = det.multi(imgs, [[phrase[i] for i in g] for g in gs], [[ecot[i] for i in g] for g in gs])
        for g, r in zip(gs, res):
            for i, d in zip(g, r):
                out_rows.append(dict(id=ids[i], phrase=phrase[i], ecot_box=ecot[i], **d))
        k += len(imgs)
    write_parquet(pa.Table.from_pylist(out_rows, schema=shard_schema()), path)


def track_verdict(c: pa.Table, checked: dict, run: np.ndarray):
    """Track mode: keep per check (True / False), from the verdicts of the run checks.
    checked: check index -> keep, for run checks."""
    tracks = collections.defaultdict(list)
    for i, (e, f, p) in enumerate(zip(c["episode"].to_pylist(), c["frame"].to_pylist(), c["phrase"].to_pylist())):
        tracks[(e, p)].append((f, i))
    box = c["ecot_box"].to_pylist()
    keep = np.zeros(c.num_rows, bool)
    for items in tracks.values():
        ran = [(f, i) for f, i in items if run[i] and i in checked]
        passed = [(f, i) for f, i in ran if checked[i]]
        track_ok = bool(ran) and 2 * len(passed) > len(ran)
        for f, i in items:
            if run[i] and i in checked:
                keep[i] = checked[i]
            elif track_ok:
                _, ref = min(passed, key=lambda x: abs(x[0] - f))
                keep[i] = box_iou(box[i], box[ref]) >= PROP_IOU
    return keep


def big_main(paths: Paths, checks: Checks, args):
    index = big_index(paths)
    rows, row_check, c = big_checks(paths, index, args.max_episodes)
    run_frame = np.ones(c.num_rows, bool)
    run_track = track_choice(c)
    g_frame, g_track = frame_groups(c, run_frame), frame_groups(c, run_track)
    checks.info("big set: box rows, checks (frame, name), and frames to run in each mode",
                dict(box_rows=rows.num_rows, checks=c.num_rows, frames_frame_mode=len(g_frame),
                     frames_track_mode=len(g_track), checks_per_frame=round(c.num_rows / max(1, len(g_frame)), 2)))
    groups = g_frame if args.mode == "frame" else g_track
    parts = [groups[k:k + args.shard_size] for k in range(0, len(groups), args.shard_size)]
    ids = c["id"].to_pylist()
    part_ids = [[ids[i] for _, g in p for i in g] for p in parts]
    mine = [k for k in range(len(parts)) if k % args.array_size == args.array_task]
    todo = [k for k in mine if not big_part_done(paths, args.mode, k, part_ids[k])]
    print(f"{len(groups)} frames in {len(parts)} parts ({args.mode} mode); this task: {len(mine)} parts, {len(todo)} to run",
          flush=True)
    if args.plan_only:
        checks.finish()
        return
    t0 = time.time()
    if todo and not args.merge_only:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        det = Detector(paths, device)
        workers = args.workers if args.workers is not None else max(0, n_cpus() - 1)
        print(f"detector on {device} ({det.dtype}), batch {args.batch}, {workers} reading workers", flush=True)
        n = 0
        for k in todo:
            ts = time.time()
            run_big_part(paths, det, c, parts[k], big_part_path(paths, args.mode, k), args.batch, workers)
            n += len(parts[k])
            print(f"   part {k:04d}: {len(parts[k])} frames in {time.time() - ts:.0f} s "
                  f"({len(parts[k]) / (time.time() - ts):.2f} frames per second)", flush=True)
        checks.info("detector speed: frames a second (all names of a frame in one pass)",
                    dict(frames=n, seconds=round(time.time() - t0, 1), per_second=round(n / (time.time() - t0), 2),
                         device=device, batch=args.batch))
    if args.array_size > 1 and not args.merge_only:
        print("array task done; run --merge-only once every part is finished", flush=True)
        checks.finish()
        return
    missing = [k for k in range(len(parts)) if not big_part_done(paths, args.mode, k, part_ids[k])]
    if not checks.check("every part is finished", not missing, f"{len(parts) - len(missing)} of {len(parts)}"):
        checks.finish()
        return
    big_merge(paths, checks, index, rows, row_check, c, parts, run_track, args)
    checks.finish()


def big_merge(paths, checks, index, rows, row_check, c, parts, run_track, args):
    v = pa.concat_tables([pq.read_table(big_part_path(paths, args.mode, k)) for k in range(len(parts))])
    pos = {i: k for k, i in enumerate(c["id"].to_pylist())}
    vk = np.array([pos[i] for i in v["id"].to_pylist()])
    ok = decide(v, args.iou, args.min_score)
    checked = dict(zip(vk.tolist(), ok.tolist()))
    if args.mode == "frame":
        keep = np.zeros(c.num_rows, bool)
        keep[vk] = ok
        seen = np.zeros(c.num_rows, bool)
        seen[vk] = True
    else:
        keep = track_verdict(c, checked, run_track)
        seen = np.ones(c.num_rows, bool)
    if not args.partial and args.mode == "frame":
        checks.check("every check was run", seen.all(), int((~seen).sum()))
    keep &= seen                         # an unchecked box (only in tests) is never kept

    sim = None
    if args.mode == "frame" and args.simulate_track:
        sub = {i: k for i, k in checked.items() if run_track[i]}
        tk = track_verdict(c, sub, run_track)
        other = ~run_track
        conf = dict(both_keep=int((tk & keep & other).sum()), track_only=int((tk & ~keep & other).sum()),
                    frame_only=int((~tk & keep & other).sum()), both_drop=int((~tk & ~keep & other).sum()))
        nk = conf["both_keep"] + conf["track_only"]
        sim = dict(checks_not_run_in_track_mode=int(other.sum()), **conf,
                   agreement=round((conf["both_keep"] + conf["both_drop"]) / max(1, int(other.sum())), 4),
                   track_keep_share=round(float(tk[other].mean()), 4) if other.any() else None,
                   frame_keep_share=round(float(keep[other].mean()), 4) if other.any() else None,
                   track_kept_also_kept_by_frame=round(conf["both_keep"] / max(1, nk), 4),
                   frame_kept_also_kept_by_track=round(conf["both_keep"] / max(1, conf["both_keep"] + conf["frame_only"]), 4),
                   frames_track_mode=len(frame_groups(c, run_track)), frames_frame_mode=len(frame_groups(c, np.ones(c.num_rows, bool))))
        checks.info("track mode simulated on the frame-mode detections (checks track mode does not run)", sim)

    # Record verdicts: a record is dropped if any box it relies on is dropped.
    row_ok = keep[row_check]
    row_ids = np.array(rows["id"].to_pylist(), dtype=object)
    bad = set(row_ids[~row_ok].tolist())
    rec_pass = collections.defaultdict(lambda: [0, 0])          # kind -> [kept, checked], records whose boxes were all run
    for rid in set(row_ids[seen[row_check]].tolist()) - set(row_ids[~seen[row_check]].tolist()):
        rec_pass[rid.split("/")[1]][1] += 1
        rec_pass[rid.split("/")[1]][0] += rid not in bad
    rec_pass = {k: dict(kept=a, checked=n, share=round(a / n, 4)) for k, (a, n) in sorted(rec_pass.items())}
    checks.info("records that rely on boxes: kept share, per kind", rec_pass)
    tested = set(rows["id"].to_pylist())
    files, by_task = [], collections.Counter()
    before = collections.Counter()
    for sh in index["shards"]:
        t = pq.read_table(paths.imagetext / sh["records"])
        tid, task, split = t["id"].to_pylist(), t["task"].to_pylist(), t["split"].to_pylist()
        before.update(f"{s}/{k}" for s, k in zip(split, task))
        m = np.array([i not in bad for i in tid], bool)
        if args.max_episodes:          # a test: keep only records whose boxes were all checked
            m &= np.array([(k not in ("box", "left_right", "closer")) or i in tested for i, k in zip(tid, task)], bool)
        out = t.filter(pa.array(m))
        # Training shards go to records/d7/, which imagetext_loader reads. The held-out shard goes
        # beside it, out of that glob: the stage-2a gate reads only the index's held-out rows, so a
        # baseline and a later gate score the same questions; a new gate can read this file on purpose.
        sub = "d7_heldout" if sh["name"] == "heldout" else "d7"
        name = "bridge-big-" + ("heldout" if sh["name"] == "heldout" else f"train-{sh['name'].split('-')[1]}")
        write_parquet(out, paths.imagetext / "records" / sub / f"{name}.parquet")
        files.append(f"records/{sub}/{name}.parquet")
        by_task.update(f"{s}/{k}" for s, k in zip(out["split"].to_pylist(), out["task"].to_pylist()))
    index["verified"] = dict(mode=args.mode, iou=args.iou, min_score=args.min_score, detector=DETECTOR,
                             revision=REVISIONS[DETECTOR], files=files, by_split_and_kind=dict(sorted(by_task.items())))
    atomic_write_json(paths.imagetext / "records" / BIG_DIR / "index.json", index)

    phr = c["phrase"].to_pylist()
    per_phrase = collections.defaultdict(lambda: dict(kept=0, dropped=0))
    for i in np.flatnonzero(seen):
        per_phrase[phr[i]]["kept" if keep[i] else "dropped"] += 1
    for d in per_phrase.values():
        d["kept_share"] = round(d["kept"] / max(1, d["kept"] + d["dropped"]), 3)
    report = dict(detector=DETECTOR, revision=REVISIONS[DETECTOR], prompt=PROMPT, mode=args.mode, iou=args.iou,
                  min_score=args.min_score, checks=c.num_rows, checks_run=len(v), kept=int(keep.sum()),
                  kept_share=round(float(keep[seen].mean()), 4) if seen.any() else None,
                  track_simulation=sim, record_pass=rec_pass, records_before=dict(sorted(before.items())),
                  records_after=dict(sorted(by_task.items())), files=files,
                  by_phrase=dict(sorted(per_phrase.items(), key=lambda kv: -(kv[1]["kept"] + kv[1]["dropped"]))[:300]))
    atomic_write_json(paths.imagetext / "reports" / "bridge_big_verify.json", report)
    checks.info("checks kept", dict(checks=c.num_rows, run=len(v), kept=report["kept"], kept_share=report["kept_share"]))
    checks.info("records before / after, per split and kind",
                {k: [before[k], by_task.get(k, 0)] for k in sorted(before)})
    boxes = c.select(["id", "image_tar", "image_offset", "image_size"])
    vv = v.take(pa.array(np.argsort(vk)))
    n = draw_sheet(paths, boxes, vv, ok[np.argsort(vk)], args.min_score, paths.checks / "p12_verify_big_sheet.png",
                   seed=args.sheet_seed)
    checks.look("p12_verify_big_sheet.png", f"{n} checked boxes of the large set, kept first (green), then dropped (red); "
                "blue = the detector's best-matching box")
    print(json.dumps({k: report[k] for k in ("checks", "checks_run", "kept", "kept_share")}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true", help="download the detector weights and stop (needs network)")
    ap.add_argument("--iou", type=float, default=IOU, help="IoU with a detector box needed to keep an ECoT box")
    ap.add_argument("--min-score", type=float, default=MIN_SCORE, help="detector score a matching box needs")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=None, help="frame-reading processes (default: cores - 1)")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    ap.add_argument("--max-records", type=int, default=None, help="for tests: check only this many box records")
    ap.add_argument("--merge-only", action="store_true", help="skip the detector; apply thresholds to finished shards")
    ap.add_argument("--sheet-seed", type=int, default=SEED, help="which random records the sheet shows")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best available)")
    ap.add_argument("--partial", action="store_true", help="for tests: skip the count checks")
    ap.add_argument("--set", choices=("d7", "big"), default="d7",
                    help="d7: records/bridge.parquet (p12_bridge.py); big: the shards of p12_bridge_big.py")
    ap.add_argument("--mode", choices=("frame", "track"), default="frame",
                    help="big only: run every frame, or a few frames per (episode, object)")
    ap.add_argument("--simulate-track", action="store_true", help="big, frame mode: also report what track mode keeps")
    ap.add_argument("--max-episodes", type=int, default=None, help="big, for tests: check only this many episodes")
    ap.add_argument("--plan-only", action="store_true", help="big: count checks and frames, run nothing")
    ap.add_argument("--array-task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)),
                    help="big: run the parts k with k mod array-size = array-task")
    ap.add_argument("--array-size", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    args = ap.parse_args()
    paths = Paths()
    if args.fetch:
        fetch(paths)
        return
    banner("P12 verify Bridge boxes", paths)
    if args.set == "big":
        if args.shard_size == SHARD_SIZE:
            args.shard_size = BIG_PART
        tag = "" if args.array_size == 1 else f"_{args.array_task:02d}"
        return big_main(paths, Checks("p12_verify_big", paths, out_name=f"p12_verify_big{tag}"), args)
    checks = Checks("p12_verify", paths)
    boxes = box_records(paths)
    shards = plan(boxes, args.max_records, args.shard_size)
    ids = boxes["id"].to_pylist()
    todo = [k for k, rows in enumerate(shards) if not shard_done(paths, k, [ids[i] for i in rows])]
    print(f"{len(ids)} box records, {len(shards)} shards, {len(todo)} to run", flush=True)

    t0 = time.time()
    if todo and not args.merge_only:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        det = Detector(paths, device)
        workers = args.workers if args.workers is not None else max(0, n_cpus() - 1)
        print(f"detector on {device} ({det.dtype}), batch {args.batch}, {workers} reading workers", flush=True)
        done = 0
        for k in todo:
            ts = time.time()
            run_shard(paths, det, boxes, shards[k], k, args.batch, workers)
            done += len(shards[k])
            print(f"   shard {k:03d}: {len(shards[k])} records in {time.time() - ts:.0f} s "
                  f"({len(shards[k]) / (time.time() - ts):.1f} per second)", flush=True)
        checks.info("detector speed: records a second", dict(records=done, seconds=round(time.time() - t0, 1),
                                                            per_second=round(done / (time.time() - t0), 2), device=device))
    missing = [k for k, rows in enumerate(shards) if not shard_done(paths, k, [ids[i] for i in rows])]
    if not checks.check("every shard is finished", not missing, f"{len(shards) - len(missing)} of {len(shards)}"):
        checks.finish()
        return
    report = merge(paths, checks, boxes, shards, args, time.time() - t0)
    print(json.dumps({k: report[k] for k in ("checked", "kept", "dropped", "kept_share", "by_split")}))
    checks.finish()


if __name__ == "__main__":
    main()
