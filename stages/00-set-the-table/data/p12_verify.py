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

Run from the repo root:
  uv run stages/00-set-the-table/data/p12_verify.py --fetch          # once, with network: the weights
  uv run stages/00-set-the-table/data/p12_verify.py                  # all shards, then the merge
  uv run stages/00-set-the-table/data/p12_verify.py --merge-only --iou 0.5 --min-score 0.1
  uv run stages/00-set-the-table/data/p12_verify.py --max-records 48 --partial    # a laptop test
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
from imagetext import parse_box, stable_unit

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
        import torch
        text = self.proc.tokenizer([PROMPT.format(p) for p in phrases], padding="max_length", max_length=16,
                                   truncation=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(pixel_values=self.pixels(frames), input_ids=text["input_ids"],
                             attention_mask=text["attention_mask"])
            score = out.logits[..., 0].float().sigmoid()                      # (B, patches): one query per frame
            cx, cy, w, h = out.pred_boxes.float().unbind(-1)
            det = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1) * 1000
            e = torch.as_tensor(np.asarray(ecot_boxes, np.float32), device=self.device)[:, None, :]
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
        return [dict(det_scores=score[k][front[k]].round(4).tolist(), det_ious=iou[k][front[k]].round(4).tolist(),
                     det_boxes=det[k][front[k]].round().astype(int).tolist(), best_iou_any=round(float(best_any[k]), 4))
                for k in range(len(frames))]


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
    args = ap.parse_args()
    paths = Paths()
    if args.fetch:
        fetch(paths)
        return
    banner("P12 verify Bridge boxes", paths)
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
