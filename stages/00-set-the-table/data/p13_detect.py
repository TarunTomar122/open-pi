# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "orjson==3.13.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""P13 detect: the trusted object points of every keyframe, from OWLv2 (docs/reasoning.md, "Coordinates").

The labelling model never writes coordinates; our code puts them in, so they must come from boxes
we trust. For each keyframe and each object name, this step runs OWLv2 (the P12 verify detector,
google/owlv2-base-patch16-ensemble, through p12_verify.Detector: one pass of the image encoder for
all names of a frame, 16-bit floats on a GPU) and decides the name's point:
  ecot_verified  ECoT has a box for the name at this frame, and OWLv2 confirms it with the P12 rule
                 (a detection with score >= 0.1 and IoU >= 0.5): the ECoT box's centre;
  owlv2          otherwise, OWLv2's best box for the name if its score is at least 0.3: its centre;
  none           otherwise: the text keeps the bare name.

Two passes:
  --pass hints   (before labelling) every keyframe, with the episode's ECoT names (at most 8). The
                 hints the model sees list these points.
  --pass fill    (after p13_label.py collect) the names the model added that are not among the
                 episode's ECoT names, on every keyframe of the chain where the reply uses them.

Outputs: derived/reason/detect_hints.parquet or detect_fill.parquet, one row per (keyframe, name):
chain_id, episode_index, frame, name, ecot_box, top_box, top_score, verified, source, point.
A finished output is skipped on a rerun unless --force.

Run from the repo root:
  uv run stages/00-set-the-table/data/p13_detect.py --pass hints
  uv run stages/00-set-the-table/data/p13_detect.py --pass fill
"""
import argparse
import collections
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import reason_format as rf
from common import Paths, atomic_write_json, banner
from p12_verify import IOU, MIN_SCORE, Detector
from reason_io import FrameStore, reason_dir, write_table

ALONE = 0.3          # score OWLv2 needs when no ECoT box confirms the name


def schema():
    return pa.schema([("chain_id", pa.string()), ("episode_index", pa.int64()), ("frame", pa.int16()),
                      ("name", pa.string()), ("ecot_box", pa.list_(pa.int32())), ("top_box", pa.list_(pa.int32())),
                      ("top_score", pa.float32()), ("verified", pa.bool_()), ("source", pa.string()),
                      ("point", pa.list_(pa.int32()))])


def centre(b):
    return [int(round((b[0] + b[2]) / 2)), int(round((b[1] + b[3]) / 2))]


def decide(name, ecot_box, res):
    scores, ious, boxes = res["det_scores"], res["det_ious"], res["det_boxes"]
    verified = ecot_box is not None and any(s >= MIN_SCORE and i >= IOU for s, i in zip(scores, ious))
    top_box, top_score = (boxes[0], scores[0]) if boxes else (None, 0.0)
    if verified:
        src, pt = "ecot_verified", centre(ecot_box)
    elif top_box is not None and top_score >= ALONE:
        src, pt = "owlv2", centre(top_box)
    else:
        src, pt = "none", None
    return dict(name=name, ecot_box=ecot_box, top_box=top_box, top_score=float(top_score), verified=verified,
                source=src, point=pt)


def jobs_hints(out):
    kf = pq.read_table(out / "keyframes.parquet").to_pylist()
    jobs = []
    for r in kf:
        boxes = dict((n, b) for n, b in json.loads(r["ecot_boxes"]))
        jobs.append((r, [(n, boxes.get(n)) for n in r["episode_names"]]))
    return jobs


def jobs_fill(out):
    """Names in the replies of every labelling run (label-*/replies.jsonl) that the hints pass did not
    run, on the keyframes of their chain."""
    kf = pq.read_table(out / "keyframes.parquet").to_pylist()
    done = collections.defaultdict(set)
    for r in kf:
        done[r["chain_id"]].update(r["episode_names"])
    new = collections.defaultdict(set)
    lines = [line for f in sorted(out.glob("label-*/replies.jsonl")) for line in open(f)]
    for line in lines:
        x = json.loads(line)
        if x.get("reply"):
            for n in x["reply"].get("objects", []):
                n = rf.norm_name(n)
                if n not in done[x["chain_id"]]:
                    new[x["chain_id"]].add(n)
    return [(r, [(n, None) for n in sorted(new[r["chain_id"]])]) for r in kf if new.get(r["chain_id"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pass", dest="which", choices=("hints", "fill"), required=True)
    ap.add_argument("--batch", type=int, default=2, help="frames per pass; 2 fits an 11 GB card in 16-bit")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best available)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    import torch
    paths = Paths()
    banner(f"P13 detect ({args.which})", paths)
    out = reason_dir(paths)
    dst = out / f"detect_{args.which}.parquet"
    if dst.exists() and not args.force:
        print(f"{dst.name} exists; use --force to redo")
        return
    jobs = jobs_hints(out) if args.which == "hints" else jobs_fill(out)
    jobs = [(r, names) for r, names in jobs if names]
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    rows = []
    if jobs:
        det = Detector(paths, device)
        fs = FrameStore(paths)
        jobs.sort(key=lambda x: (x[0]["episode_index"], x[0]["frame"]))
        for i in range(0, len(jobs), args.batch):
            part = jobs[i:i + args.batch]
            frames = [fs.image(r["episode_index"], r["frame"]) for r, _ in part]
            res = det.multi(frames, [[n for n, _ in names] for _, names in part],
                            [[b if b is not None else [0, 0, 0, 0] for _, b in names] for _, names in part])
            for (r, names), per in zip(part, res):
                for (n, b), x in zip(names, per):
                    rows.append(dict(chain_id=r["chain_id"], episode_index=r["episode_index"], frame=r["frame"],
                                     **decide(n, b, x)))
            if (i // args.batch) % 25 == 0:
                print(f"   {i + len(part)} of {len(jobs)} keyframes, {time.time() - t0:.0f} s", flush=True)
    write_table(rows, dst, schema())
    src = collections.Counter(r["source"] for r in rows)
    with_box = [r for r in rows if r["ecot_box"] is not None]
    report = dict(which=args.which, keyframes=len(jobs), checks=len(rows), sources=dict(src),
                  ecot_boxes=len(with_box), ecot_verified_share=round(sum(r["verified"] for r in with_box) / max(1, len(with_box)), 4),
                  frames_per_second=round(len(jobs) / max(1e-9, time.time() - t0), 2), device=device,
                  seconds=round(time.time() - t0))
    atomic_write_json(out / f"detect_{args.which}.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
