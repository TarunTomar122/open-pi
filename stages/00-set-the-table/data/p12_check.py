# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""P12 check: join every build task into one index, keep held-out images out of training, and test the loader (docs/data.md, P12).

  1. Every task of p12_build.py --list and the Bridge build (p12_bridge.py) has finished.
  2. All record tables are joined into derived/imagetext/index.parquet.
  3. Held-out images stay out of training. The VQAv2 held-out images are COCO photos, and the same
     photos also appear in A-OKVQA, Visual7W, VSR, Localized Narratives and Visual Genome, stored
     there as other files. A training record from those sources whose image hash (imagetext.dhash)
     is within 4 bits of a held-out image's is marked split = "excluded".
  4. Counts per source, task and split, against the targets of docs/data.md.
  5. Loader smoke test: 2,000 random records through imagetext_loader.ImageTextRecords; every
     image is 256 x 256, every record has a non-empty answer, every box and point is on the 0-1000
     grid with x1 <= x2 and y1 <= y2. Reports records per second.
  6. A picture sheet per group, 20 random training records with boxes and points drawn
     (derived/checks/p12_sheet_<group>.png), for a person to look at.
  7. derived/imagetext/manifest.json: the download manifest with the licences, plus the counts.

Run from the repo root:  uv run stages/00-set-the-table/data/p12_check.py   (--partial for tests)
"""
import argparse
import collections
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import Checks, Paths, atomic_write_json, banner, contact_sheet, write_parquet
from imagetext import parse_box, parse_points

# The P12 targets (docs/data.md, P12), in records, except SAT, which is counted in questions
# (turns), because several questions about one image share a record.
TARGETS = {
    ("bridge", "train"): 250_000, ("bridge", "heldout"): 2_500,
    ("vg", "train"): 200_000,
    ("sat", "train"): 100_000, ("vsr", "train"): 2_157, ("clevr", "train"): 26_250,
    ("vqav2", "train"): 81_775, ("vqav2", "heldout"): 997,
    ("aokvqa", "train"): 16_539, ("visual7w", "train"): 14_366,
    ("localized_narratives", "train"): 199_998,
}
# Group F, varied robot scenes (p12_robot_build.py), when it was built: at least this many
# training records per source [est from the laptop test and the archive sizes].
TARGETS_F = {"robopoint": 150_000, "refspatial": 90_000, "libero": 35_000}
COCO_SOURCES = ("aokvqa", "visual7w", "vsr", "localized_narratives", "vg", "vqav2")
MAX_BITS = 4


def popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.ascontiguousarray(x, np.int64).view(np.uint8).reshape(-1, 8), axis=1).sum(1)


BANDS = [(0, 13), (13, 13), (26, 13), (39, 12), (51, 12)]   # 5 bands over the 63 hash bits


def exclude_near_heldout(t: pa.Table, checks: Checks) -> pa.Table:
    """Two hashes within 4 bits of each other agree exactly on at least one of 5 bands, so only
    the pairs that share a band are compared bit by bit."""
    split = np.array(t["split"].to_pylist(), dtype=object)
    src = t["source"].to_numpy(zero_copy_only=False)
    dh = t["dhash"].to_numpy().astype(np.int64)
    held = dh[(split == "heldout") & (src == "vqav2")]
    cand = np.flatnonzero((split == "train") & np.isin(src, COCO_SOURCES))
    maybe = np.zeros(len(cand), bool)
    for shift, width in BANDS:
        band = lambda v: (v >> shift) & ((1 << width) - 1)
        maybe |= np.isin(band(dh[cand]), band(held))
    hit = np.zeros(len(cand), bool)
    for k in np.flatnonzero(maybe):
        hit[k] = (popcount64(held ^ dh[cand[k]]) <= MAX_BITS).any()
    split[cand[hit]] = "excluded"
    checks.info("training records whose image matches a held-out VQAv2 image, now 'excluded'",
                dict(collections.Counter(src[cand[hit]].tolist())))
    return t.set_column(t.schema.get_field_index("split"), "split", pa.array(split.tolist(), pa.string()))


def draw(rec, image, size=384):
    from PIL import Image, ImageDraw
    im = Image.fromarray(image).resize((size, size), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(im)
    g = lambda v: v / 1000 * size
    for q, a in rec["turns"]:
        if rec["task"] == "box" and parse_box(a):
            b = parse_box(a)
            d.rectangle([g(b[0]), g(b[1]), g(b[2]), g(b[3])], outline=(255, 0, 0), width=3)
        elif rec["task"] in ("point", "trace"):
            pts = [(g(x), g(y)) for x, y in parse_points(a)]
            if len(pts) > 1:
                d.line(pts, fill=(255, 255, 0), width=3)
            for x, y in pts:
                d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 0, 0), width=3)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--partial", action="store_true", help="for tests: small samples, so counts are not checked")
    args = ap.parse_args()
    paths = Paths()
    banner("P12 check", paths)
    checks = Checks("p12_check", paths)
    out = paths.imagetext

    from p12_build import list_tasks
    names = [t["name"] for t in list_tasks(paths)] + ["bridge"]
    robot_extra = out / "reports" / "robot_extra.json"     # group F, built by p12_robot_build.py
    group_f = robot_extra.exists()
    if group_f:
        names += json.load(open(robot_extra))["shards"]
    missing = [n for n in names if not (out / "reports" / f"{n}.json").exists()]
    checks.check("every build task has finished", not missing, f"{len(names) - len(missing)} of {len(names)}; missing {missing[:10]}")
    reports = {n: json.load(open(out / "reports" / f"{n}.json")) for n in names if n not in missing}

    tables = [pq.read_table(out / "records" / f"{n}.parquet") for n in names if n not in missing]
    t = pa.concat_tables(tables)
    ids = t["id"].to_pylist()
    checks.check("record ids are unique", len(ids) == len(set(ids)), len(ids))
    t = exclude_near_heldout(t, checks)
    write_parquet(t, out / "index.parquet")

    # Counts.
    src, split, task = (t[c].to_pylist() for c in ("source", "split", "task"))
    nturns = pc.list_value_length(t["turns"]).to_numpy()
    counts = collections.defaultdict(lambda: dict(records=0, turns=0))
    for s, sp, tk, n in zip(src, split, task, nturns):
        for key in (f"{s}/{sp}", f"{s}/{sp}/{tk}"):
            counts[key]["records"] += 1
            counts[key]["turns"] += int(n)
    checks.info("records and turns by source, split and task", dict(sorted(counts.items())))
    by_group = collections.Counter(g for g, sp in zip(t["group"].to_pylist(), split) if sp == "train")
    checks.info("training records by group", dict(sorted(by_group.items())))
    total = sum(1 for sp in split if sp == "train")
    checks.info("training records / turns in all", dict(records=total, turns=int(nturns[np.array(split) == "train"].sum())))
    if not args.partial:
        for (s, sp), target in TARGETS.items():
            unit = "turns" if s == "sat" else "records"
            n = counts[f"{s}/{sp}"][unit]
            checks.check(f"{s} {sp}: about {target:,} {unit} (within 10%)", abs(n - target) <= 0.1 * target, n)
        for s, floor in (TARGETS_F.items() if group_f else ()):
            n = counts[f"{s}/train"]["records"]
            checks.check(f"{s} train: at least {floor:,} records", n >= floor, n)
    images_bytes = sum(r.get("tar_bytes", 0) for r in reports.values())
    checks.info("image store size (GB)", round(images_bytes / 1e9, 2))
    checks.info("build time, sum over tasks (CPU-job hours)", round(sum(r.get("seconds_with_copy", r.get("seconds", 0))
                                                                     for r in reports.values()) / 3600, 2))

    # Loader smoke test.
    from imagetext_loader import ImageTextRecords
    bad, t0, n_done = [], time.time(), 0
    for sp in ("train", "heldout"):
        ds = ImageTextRecords(sp, root=paths.root)
        rng = np.random.default_rng(0)
        for i in rng.choice(len(ds), min(1000, len(ds)), replace=False):
            try:
                r = ds[int(i)]
                assert r["image"].shape == (256, 256, 3) and r["image"].dtype == np.uint8
                assert r["turns"] and all(q and a for q, a in r["turns"])
                for _, a in r["turns"]:
                    if r["task"] == "box":
                        b = parse_box(a)
                        assert b and all(0 <= v <= 1000 for v in b) and b[0] <= b[2] and b[1] <= b[3], a
                    elif r["task"] in ("point", "trace"):
                        pts = parse_points(a)
                        assert pts and all(0 <= v <= 1000 for p in pts for v in p), a
                        assert r["task"] == "point" or len(pts) == 5, a
                n_done += 1
            except Exception as e:
                bad.append(f"{ds.ids[int(i)]}: {type(e).__name__} {str(e)[:80]}")
    dt = time.time() - t0
    checks.check("loader: every sampled record reads, with a 256 x 256 image and valid answers", not bad,
                 dict(read=n_done, failed=len(bad), examples=bad[:5]))
    checks.info("loader: records a second, one process", round(n_done / max(dt, 1e-9)))
    w = ImageTextRecords("train", root=paths.root).group_weights()
    checks.check("stage-2b group weights sum to 1", abs(w.sum() - 1) < 1e-6, round(float(w.sum()), 8))

    # Picture sheets.
    ds = ImageTextRecords("train", root=paths.root)
    rng = np.random.default_rng(1)
    for g in sorted(set(ds.group.tolist())):
        idx = np.flatnonzero(ds.group == g)
        imgs, caps = [], []
        for i in rng.choice(idx, min(20, len(idx)), replace=False):
            r = ds[int(i)]
            imgs.append(draw(r, r["image"]))
            q, a = r["turns"][0]
            caps.append(f"{r['source']} {r['task']}: {q.splitlines()[0][:55]}\n{a.replace(chr(10), ' ')[:60]}")
        name = f"p12_sheet_{g}.png"
        contact_sheet(imgs, caps, cols=5, out=paths.checks / name)
        checks.look(name, f"{len(imgs)} random training records of group {g}, with boxes and points drawn")
    ds = ImageTextRecords("heldout", root=paths.root)
    held = collections.Counter(f"{a}/{b}" for a, b in zip(ds.source.tolist(), ds.task.tolist()))
    checks.info("held-out records by source and task", dict(held.most_common()))

    # Manifest with licences and counts.
    man = json.load(open(paths.raw_imagetext / "manifest.json")) if (paths.raw_imagetext / "manifest.json").exists() else {}
    man["counts"] = dict(sorted(counts.items()))
    man["image_store_bytes"] = images_bytes
    atomic_write_json(out / "manifest.json", man)
    checks.finish()


if __name__ == "__main__":
    main()
