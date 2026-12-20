# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""P12 build: turn each downloaded web image-text source into the common record format (docs/data.md, P12).

The work is cut into tasks so a Slurm array can run them side by side:
  one task per Cauldron shard   vqav2 (22), localized_narratives (43), aokvqa (2), visual7w (9),
                                vsr (1), clevr (9)
  SAT                           one task, streamed (the file is a single row group); about 100,000
                                of its 127,405 questions are kept (a fixed hash of the row number
                                picks them)
  Visual Genome                 one task per 10,000 images
Each task writes, under derived/imagetext/:
  images/<task>.tar        the images, resized to 256 x 256 (imagetext.to_256), one member each
  records/<task>.parquet   one row per record, in the format of imagetext.py
  reports/<task>.json      counts and times; it is written last and marks the task as done
The Bridge grounding set is built by p12_bridge.py, and p12_check.py joins everything into one
index and runs the checks.

What each source becomes (the record format and the box text are described in imagetext.py):
  Cauldron   its own question-answer turns, unchanged; rows with more than one image are skipped.
             VQAv2 rows whose image falls in a fixed 1-in-83 hash slice (about 1,000 images and
             5,300 questions) are marked heldout: they are the VQAv2 check of the stage-2a gate.
  SAT        "<question>\nOptions: <a>, <b>.\nAnswer with one of the options." with the options in
             a fixed random order (the dataset card asks for the order to be randomised).
             Consecutive questions about the same image (up to 8) share one record and one stored
             image.
  VG boxes   up to 3 region descriptions per record, "Where is the <phrase>? Answer with a box."
             -> [x1, y1, x2, y2]. Regions are kept if they cover 0.5% to 80% of the image, are at
             least 8 pixels wide and high, and have 1 to 12 words and no verb such as "is" or "are" (a
             sentence, not a name); the 3 are picked at random with
             overlap (IoU) below 0.5. Every image gives one record, and a fixed 39% a second one
             with other regions, for about 150,000.
  VG points  for a fixed 52% of images (about 50,000), up to 3 objects whose name is unique in the
             image and that cover 0.25% to 80% of it: "Point to the <name>." -> (x, y), the box
             centre.
Visual Genome coordinates are in the image size that image_data.json lists; an image whose real
aspect ratio differs from that by more than 2% gets no box or point records.

Run from the repo root:
  uv run stages/00-set-the-table/data/p12_build.py --list           # the task list
  uv run stages/00-set-the-table/data/p12_build.py --tasks 0-3      # some tasks
  uv run stages/00-set-the-table/data/p12_build.py --all            # every task, one after another
In a Slurm array job, --tasks defaults to $SLURM_ARRAY_TASK_ID. Finished tasks are skipped.
"""
import argparse
import json
import os
import random
import shutil
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import Paths, atomic_copy, atomic_write_json, banner, n_cpus, scratch_dir, write_parquet
from imagetext import (CAULDRON_CONFIGS, Q_BOX, Q_POINT, SAT_FILE, SAT_KEEP, SOURCES, TarWriter, box_iou, fmt_box,
                       fmt_point, record_schema, stable_unit, to_256)

SHORT = {"localized_narratives": "ln"}
VG_PER_TASK = 10_000
VQAV2_HELDOUT = 1 / 83
VG_SECOND_BOX = 0.39
VG_POINT_SHARE = 0.52


# ---------- The task list ----------
def list_tasks(paths: Paths) -> list[dict]:
    raw, tasks = paths.raw_imagetext, []
    for config in CAULDRON_CONFIGS:
        for i, f in enumerate(sorted((raw / "cauldron" / config).glob("*.parquet"))):
            tasks.append(dict(name=f"{SHORT.get(config, config)}-{i:03d}", kind="cauldron", source=config, file=str(f)))
    sat = raw / "sat" / SAT_FILE
    if sat.exists():
        tasks.append(dict(name="sat-000", kind="sat", source="sat", file=str(sat)))
    vg = paths.imagetext / "prep" / "vg_images.parquet"
    if vg.exists():
        ids = np.sort(pq.read_table(vg, columns=["image_id"])["image_id"].to_numpy())
        for i, s in enumerate(range(0, len(ids), VG_PER_TASK)):
            tasks.append(dict(name=f"vg-{i:03d}", kind="vg", source="vg",
                              image_ids=[int(ids[s]), int(ids[min(len(ids), s + VG_PER_TASK) - 1])]))
    return tasks


def record(task, row, source, task_type, split, turns, img, key):
    group, _, licence, _, _ = SOURCES[source]
    return dict(id=f"{task['name']}/{row:06d}", source=source, group=group, task=task_type, split=split,
                licence=licence, turns=[dict(q=q, a=a) for q, a in turns], image_member=img, image_key=key)


def _resize(data):
    try:
        return to_256(data)
    except Exception as e:      # a broken image is counted and skipped, never fatal
        return repr(e)


# ---------- Cauldron ----------
def build_cauldron(task, pool, tw, stats):
    source = task["source"]
    _, task_type, _, _, _ = SOURCES[source]
    pf = pq.ParquetFile(task["file"])
    fname = os.path.basename(task["file"])
    recs, row = [], 0
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g)
        images, texts = t["images"].to_pylist(), t["texts"].to_pylist()
        todo = []
        for ims, tx in zip(images, texts):
            r, row = row, row + 1
            if not ims or len(ims) != 1 or not ims[0].get("bytes"):
                stats["skipped_not_one_image"] += 1
                continue
            turns = [(x["user"].strip(), x["assistant"].strip()) for x in tx if x["user"] and x["assistant"]]
            if not turns:
                stats["skipped_no_text"] += 1
                continue
            key = ims[0].get("path") or f"{fname}#{r}"
            split = "heldout" if source == "vqav2" and stable_unit(f"vqav2/{key}") < VQAV2_HELDOUT else "train"
            todo.append((r, turns, key, split, ims[0]["bytes"]))
        for (r, turns, key, split, _), out in zip(todo, pool.map(_resize, [x[4] for x in todo], chunksize=4)):
            if isinstance(out, str):
                stats["skipped_bad_image"] += 1
                continue
            jpeg, w, h, dh = out
            name = f"{r:06d}.jpg"
            tw.add(name, jpeg)
            rec = record(task, r, source, task_type, split, turns, name, key)
            recs.append(dict(rec, width=w, height=h, dhash=dh))
    stats["rows"] = row
    return recs


# ---------- SAT ----------
def sat_image_bytes(v):
    return v.get("bytes") if isinstance(v, dict) else v


def build_sat(task, pool, tw, stats):
    """SAT_static.parquet is one row group of 127,405 rows (3.2 GB unpacked), so it is streamed in
    batches. Consecutive questions about the same image become one record with several turns."""
    import hashlib
    pf = pq.ParquetFile(task["file"], buffer_size=1 << 22, pre_buffer=False)
    groups, row = [], 0          # [first_row, image_bytes, [(q, a)], question types]
    for batch in pf.iter_batches(batch_size=1024):
        for d in batch.to_pylist():
            r, row = row, row + 1
            if stable_unit(f"sat/{r}") >= SAT_KEEP:
                continue
            ims = d["image_bytes"] or []
            if len(ims) != 1 or not sat_image_bytes(ims[0]):
                stats["skipped_not_one_image"] += 1
                continue
            opts = [str(o).strip() for o in (d["answers"] or [])]
            ans = str(d["correct_answer"]).strip()
            if ans not in opts:
                stats["skipped_answer_not_in_options"] += 1
                continue
            random.Random(r).shuffle(opts)
            q = f"{d['question'].strip()}\nOptions: {', '.join(opts)}.\nAnswer with one of the options."
            data = sat_image_bytes(ims[0])
            h = hashlib.sha1(data).digest()
            if groups and groups[-1][1] == h and len(groups[-1][3]) < 8:
                groups[-1][3].append((q, ans))
                groups[-1][4].add(d.get("question_type") or "")
            else:
                groups.append([r, h, data, [(q, ans)], {d.get("question_type") or ""}])
    stats["rows"] = row
    recs = []
    for s0 in range(0, len(groups), 512):
        part = groups[s0:s0 + 512]
        for (r, _, _, turns, qtypes), out in zip(part, pool.map(_resize, [g[2] for g in part], chunksize=4)):
            if isinstance(out, str):
                stats["skipped_bad_image"] += 1
                continue
            jpeg, w, h, dh = out
            name = f"{r:06d}.jpg"
            tw.add(name, jpeg)
            recs.append(dict(record(task, r, "sat", "spatial", "train", turns, name,
                                    f"{SAT_FILE}#{r}|{','.join(sorted(qtypes))}"), width=w, height=h, dhash=dh))
    stats["questions_kept"] = sum(len(g[3]) for g in groups)
    return recs


# ---------- Visual Genome ----------
def clean_phrase(p: str) -> str:
    t = " ".join(p.replace("\n", " ").split()).strip().rstrip(".").strip().lower()
    for art in ("a ", "an ", "the "):
        if t.startswith(art):
            t = t[len(art):]
    return t


def pick_spread(cands, k, seed_key):
    """Up to k candidates in a fixed random order, each overlapping the chosen ones by IoU < 0.5 and
    with a different text. cands: list of (text, (x1, y1, x2, y2))."""
    order = sorted(range(len(cands)), key=lambda i: stable_unit(f"{seed_key}/{i}"))
    chosen, used = [], set()
    for i in order:
        text, b = cands[i]
        if text in used or any(box_iou(b, c[1]) >= 0.5 for c in chosen):
            continue
        chosen.append(cands[i])
        used.add(text)
        if len(chosen) == k:
            break
    return chosen


# A region description with one of these words is a sentence ("the building is stone"), not a name.
VG_SENTENCE_WORDS = {"is", "are", "was", "were", "be", "being", "appears", "seems", "there", "this", "these", "it",
                     "its", "has", "have", "can"}


def vg_region_cands(rows, W, H):
    out = []
    for p, x, y, w, h in rows:
        x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        bw, bh = x2 - x1, y2 - y1
        text = clean_phrase(p)
        if (bw < 8 or bh < 8 or not (0.005 <= bw * bh / (W * H) <= 0.8) or not (1 <= len(text.split()) <= 12)
                or VG_SENTENCE_WORDS & set(text.split())):
            continue
        out.append((text, (x1, y1, x2, y2)))
    return out


def vg_object_cands(rows, W, H):
    names = [clean_phrase(n) for n, *_ in rows]
    count = {n: names.count(n) for n in set(names)}
    out = []
    for n, (_, x, y, w, h) in zip(names, rows):
        x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if not n or count[n] != 1 or (x2 - x1) < 4 or (y2 - y1) < 4 or not (0.0025 <= (x2 - x1) * (y2 - y1) / (W * H) <= 0.8):
            continue
        out.append((n, (x1, y1, x2, y2)))
    return out


def build_vg(task, pool, tw, stats, paths: Paths):
    prep = paths.imagetext / "prep"
    lo, hi = task["image_ids"]
    imgs = pq.read_table(prep / "vg_images.parquet")
    imgs = imgs.filter(pc.and_(pc.greater_equal(imgs["image_id"], lo), pc.less_equal(imgs["image_id"], hi)))
    flt = [("image_id", ">=", lo), ("image_id", "<=", hi)]
    regions, objects = {}, {}
    for d in pq.read_table(prep / "vg_regions.parquet", filters=flt).to_pylist():
        regions.setdefault(d["image_id"], []).append((d["phrase"], d["x"], d["y"], d["w"], d["h"]))
    for d in pq.read_table(prep / "vg_objects.parquet", filters=flt).to_pylist():
        objects.setdefault(d["image_id"], []).append((d["name"], d["x"], d["y"], d["w"], d["h"]))
    zips = {n: zipfile.ZipFile(paths.raw_imagetext / "vg" / n) for n in ("images.zip", "images2.zip")
            if (paths.raw_imagetext / "vg" / n).exists()}
    meta = imgs.sort_by("image_id").to_pylist()
    recs, row = [], 0
    for s in range(0, len(meta), 256):
        part = meta[s:s + 256]
        datas = [zips[m["zip"]].read(m["member"]) for m in part]
        for m, out in zip(part, pool.map(_resize, datas, chunksize=4)):
            if isinstance(out, str):
                stats["skipped_bad_image"] += 1
                continue
            jpeg, w, h, dh = out
            W, H, iid = m["width"], m["height"], m["image_id"]
            if abs(w / h - W / H) > 0.02 * (W / H):
                stats["skipped_aspect_mismatch"] += 1
                continue
            new = []
            box = vg_region_cands(regions.get(iid, []), W, H)
            first = pick_spread(box, 3, f"vgbox/{iid}")
            if first:
                new.append(("box", [(Q_BOX.format(f"the {t}"), fmt_box(*b, W, H)) for t, b in first]))
            if stable_unit(f"vgbox2/{iid}") < VG_SECOND_BOX:
                rest = [c for c in box if c not in first]
                second = pick_spread(rest, 3, f"vgbox2/{iid}")
                if second:
                    new.append(("box", [(Q_BOX.format(f"the {t}"), fmt_box(*b, W, H)) for t, b in second]))
            if stable_unit(f"vgpoint/{iid}") < VG_POINT_SHARE:
                pts = pick_spread(vg_object_cands(objects.get(iid, []), W, H), 3, f"vgpoint/{iid}")
                if pts:
                    new.append(("point", [(Q_POINT.format(f"the {t}"), fmt_point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, W, H))
                                          for t, b in pts]))
            if not new:
                stats["images_without_records"] += 1
                continue
            name = f"{iid}.jpg"
            tw.add(name, jpeg)
            for kind, turns in new:
                recs.append(dict(record(task, row, "vg", kind, "train", turns, name, f"vg/{iid}"), width=W, height=H, dhash=dh))
                row += 1
                stats[f"records_{kind}"] += 1
    stats["images_listed"] = len(meta)
    return recs


# ---------- One task ----------
def run_task(paths: Paths, task: dict, workers: int, force: bool):
    out = paths.imagetext
    tar_path, rec_path, rep_path = (out / "images" / f"{task['name']}.tar", out / "records" / f"{task['name']}.parquet",
                                    out / "reports" / f"{task['name']}.json")
    if rep_path.exists() and not force:
        r = json.load(open(rep_path))
        if tar_path.exists() and tar_path.stat().st_size == r["tar_bytes"] and rec_path.exists():
            print(f"{task['name']}: already done, skipping", flush=True)
            return r
    t0 = time.time()
    tmp = scratch_dir(f"p12-{task['name']}")
    tw = TarWriter(tmp / "images.tar")
    stats = {k: 0 for k in ("skipped_not_one_image", "skipped_no_text", "skipped_bad_image")}
    from collections import defaultdict
    stats = defaultdict(int, stats)
    with ProcessPoolExecutor(workers) as pool:
        if task["kind"] == "cauldron":
            recs = build_cauldron(task, pool, tw, stats)
        elif task["kind"] == "sat":
            recs = build_sat(task, pool, tw, stats)
        else:
            recs = build_vg(task, pool, tw, stats, paths)
    where = tw.close()
    rel_tar = str(tar_path.relative_to(paths.root))
    for r in recs:
        r["image_tar"] = rel_tar
        r["image_offset"], r["image_size"] = where[r.pop("image_member")]
    table = pa.Table.from_pylist(recs, schema=record_schema())
    write_parquet(table, tmp / "records.parquet")
    tar_bytes = (tmp / "images.tar").stat().st_size
    n_img = len(where)
    report = dict(task=task["name"], source=task["source"], records=len(recs),
                  turns=int(sum(len(r["turns"]) for r in recs)), images=n_img, tar_bytes=tar_bytes,
                  kb_per_image=round(sum(s for _, s in where.values()) / max(1, n_img) / 1000, 2),
                  heldout=sum(1 for r in recs if r["split"] == "heldout"), **dict(stats),
                  seconds=round(time.time() - t0, 1), processes=workers)
    atomic_copy(tmp / "images.tar", tar_path)
    atomic_copy(tmp / "records.parquet", rec_path)
    report["seconds_with_copy"] = round(time.time() - t0, 1)
    atomic_write_json(rep_path, report)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{task['name']}: {report['records']} records, {report['turns']} turns, {n_img} images, "
          f"{report['kb_per_image']} KB per image, {report['seconds_with_copy']} s", flush=True)
    return report


def parse_ids(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="print the task list and exit")
    ap.add_argument("--count", action="store_true", help="print the number of tasks and exit")
    ap.add_argument("--tasks", default=os.environ.get("SLURM_ARRAY_TASK_ID"), help="task numbers, e.g. 0, 0-9 or 3,7")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=n_cpus())
    ap.add_argument("--force", action="store_true", help="redo tasks that are already done")
    args = ap.parse_args()
    paths = Paths()
    tasks = list_tasks(paths)
    if args.count:
        print(len(tasks))
        return
    if args.list:
        for i, t in enumerate(tasks):
            print(i, t["name"], t["kind"], os.path.basename(t.get("file", "")), t.get("row_groups", t.get("image_ids", "")))
        return
    banner("P12 build", paths)
    if args.all:
        todo = list(range(len(tasks)))
    elif args.tasks is not None:
        todo = parse_ids(args.tasks)
    else:
        ap.error("give --tasks, --all, or run as a Slurm array task")
    for i in todo:
        if i >= len(tasks):
            if os.environ.get("SLURM_ARRAY_TASK_ID") == args.tasks:
                # The array is submitted with the expected 98 tasks before the download has run.
                # A spare array task has nothing to do; p12_check.py still checks that every
                # real task finished.
                print(f"task {i}: there are only {len(tasks)} tasks; nothing to do", flush=True)
                continue
            raise SystemExit(f"task {i} does not exist; there are {len(tasks)} (see --list)")
        run_task(paths, tasks[i], args.workers, args.force)


if __name__ == "__main__":
    main()
