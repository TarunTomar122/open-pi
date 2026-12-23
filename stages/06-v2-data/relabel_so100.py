# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "huggingface_hub==2.8.0"]
# ///
"""Ai2's relabels of the community SO-100/101 sets (allenai/MolmoAct2-SO100_101-Dataset, Apache-2.0):
one annotated instruction per episode of 1,220 LeRobot repositories, which include most of the sets
our community stores keep. They replace the instructions that sources.label_problem rejects (above
all the recording tool's default, "grasp a lego block and put it in the bin", label_template), so
re-run filter_v2.py on the relabelled stores afterwards.

  uv run stages/06-v2-data/relabel_so100.py fetch [--sources so100_v1,so100_v2]
      the annotation files of the kept sets, into $OPI_DATA/raw/v2/molmoact2_so100/ (a few MB)
  uv run stages/06-v2-data/relabel_so100.py check [--sources ...] [--sets 12]
      spot check that the annotation's episode numbers are the community copy's: the lengths in the
      original repository's episode list against the copy's, for a sample of sets
  uv run stages/06-v2-data/relabel_so100.py apply [--sources ...] [--out <report.json>]
      rewrites meta/episodes.parquet of each store (the first run keeps the original as
      meta/episodes.orig.parquet, and every run starts from it, so running again changes nothing)

Per episode, after apply:
  instruction        the relabel when it is usable (sources.label_problem gives nothing, the template
                     included), else the original
  instructions       [relabel, original] when both are usable and differ; else the one that is
  label_source       "molmoact2" or "original"
  instruction_orig   the instruction before relabelling
A set whose annotation does not list exactly the copy's episodes (another count, other numbers) is
not relabelled. The stores' frames and tables do not change; the loader reads the new columns as
before (V2Frames: instruction, instructions).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from common import atomic_write_json, data_root, normalise_instruction, write_parquet  # noqa: E402
from sources import (MOLMOACT2_SO100_REPO, MOLMOACT2_SO100_REVISION, SOURCES, label_problem,  # noqa: E402
                     manifest_rows, read_token)

RAW_NAME = "molmoact2_so100"


def annotation_path(raw: Path, set_name: str) -> Path:
    return raw / RAW_NAME / "language_annotations" / set_name / "tasks_annotated.parquet"


def fetch(raw: Path, sources: list[str]):
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(token=read_token())
    listed = json.loads(open(api.hf_hub_download(MOLMOACT2_SO100_REPO, "repo_list.json", repo_type="dataset",
                                                 revision=MOLMOACT2_SO100_REVISION, local_dir=raw / RAW_NAME)).read())
    have = {x.split(":", 1)[-1] for x in listed}
    sets = sorted({r["set"] for s in sources for r in manifest_rows(s)})
    want = [s for s in sets if s in have]
    print(f"relabels: {len(sets)} kept sets in {', '.join(sources)}, {len(want)} of them in Ai2's list", flush=True)
    for attempt in range(6):
        try:
            snapshot_download(MOLMOACT2_SO100_REPO, repo_type="dataset", revision=MOLMOACT2_SO100_REVISION,
                              local_dir=raw / RAW_NAME, token=api.token, max_workers=3,
                              allow_patterns=[f"language_annotations/{s}/tasks_annotated.parquet" for s in want])
            break
        except Exception as e:
            if attempt == 5:
                raise
            print(f"relabels: download stopped ({type(e).__name__}); retrying", flush=True)
            time.sleep(30 * (attempt + 1))
    got = sum(annotation_path(raw, s).exists() for s in want)
    print(f"relabels: {got} of {len(want)} annotation files here", flush=True)


def read_annotation(raw: Path, set_name: str) -> dict[int, str] | None:
    p = annotation_path(raw, set_name)
    if not p.exists():
        return None
    t = pq.read_table(p)
    return {int(e): str(x or "") for e, x in zip(t["episode_index"].to_pylist(), t["task"].to_pylist())}


def usable(text: str, set_name: str) -> bool:
    return bool(text) and label_problem(text, set_name) is None


def relabel_rows(rows: list[dict], notes: dict[str, dict[int, str] | None], counts: dict[str, int]) -> tuple[list[dict], dict]:
    """The episode rows with the relabels in (columns above), and the report. notes: {set: {episode:
    text}} (None: no annotation file); counts: {set: episodes in the copy} for the alignment check."""
    rep = dict(episodes=len(rows), relabelled=0, original=0, template_replaced=0, dropped_label_replaced=0,
               sets=len(counts), sets_relabelled=0, why_original={})
    ok_sets = {}
    for s, n in counts.items():
        a = notes.get(s)
        if a is None:
            ok_sets[s] = "no annotation"
        elif set(a) != set(range(n)):
            ok_sets[s] = "episode count differs"
        else:
            ok_sets[s] = ""
    rep["sets_relabelled"] = sum(1 for v in ok_sets.values() if not v)
    out = []
    for r in rows:
        r = dict(r)
        orig = r.get("instruction_orig") or r["instruction"]
        st = r["set"]
        new = ""
        why = ok_sets.get(st, "no annotation")
        if not why:
            raw_new = notes[st].get(int(r["src_episode"]), "")
            new = normalise_instruction(raw_new)
            if not new:
                why = "episode not annotated"
            elif not usable(new, st):
                why, new = f"relabel {label_problem(new, st)}", ""
        orig_ok = usable(orig, st)
        if new:
            r["instruction"], r["instructions"], r["label_source"] = new, [new] + ([orig] if orig_ok and orig != new else []), "molmoact2"
            rep["relabelled"] += 1
            p = label_problem(orig, st)
            if p == "template":
                rep["template_replaced"] += 1
            elif p:
                rep["dropped_label_replaced"] += 1
        else:
            r["instruction"], r["instructions"], r["label_source"] = orig, [orig], "original"
            rep["original"] += 1
            rep["why_original"][why] = rep["why_original"].get(why, 0) + 1
        r["instruction_orig"] = orig
        out.append(r)
    return out, rep


def apply(store: Path, raw: Path) -> dict:
    meta = store / "meta"
    orig = meta / "episodes.orig.parquet"
    if not orig.exists():
        shutil.copy2(meta / "episodes.parquet", orig)
    rows = pq.read_table(orig).to_pylist()
    counts = {}
    for r in manifest_rows(store.name, keep_only=False):
        if (r.get("episodes") or "").strip().isdigit():
            counts[r["set"]] = int(r["episodes"])
    sets = sorted({r["set"] for r in rows})
    counts = {s: counts.get(s, 0) for s in sets}
    notes = {s: read_annotation(raw, s) for s in sets}
    new, rep = relabel_rows(rows, notes, counts)
    write_parquet(pa.Table.from_pylist(new), meta / "episodes.parquet")
    rep.update(source=store.name, annotations=MOLMOACT2_SO100_REPO, revision=MOLMOACT2_SO100_REVISION)
    atomic_write_json(meta / "relabel.json", rep)
    return rep


def check(raw: Path, sources: list[str], n_sets: int, seed: int = 0) -> dict:
    """Lengths of the original repository's episodes against the copy's, for a sample of sets."""
    import random
    from huggingface_hub import HfApi
    api = HfApi(token=read_token())
    out = {}
    for s in sources:
        rows = [r for r in manifest_rows(s) if annotation_path(raw, r["set"]).exists()]
        random.Random(seed).shuffle(rows)
        res = []
        for r in rows[:n_sets]:
            copy = raw / s / r["set"] / "meta" / "episodes.jsonl"
            if not copy.exists():
                continue
            mine = {json.loads(x)["episode_index"]: json.loads(x)["length"] for x in open(copy) if x.strip()}
            try:
                p = api.hf_hub_download(r["set"], "meta/episodes.jsonl", repo_type="dataset", local_dir=raw / RAW_NAME / "check" / r["set"])
                theirs = {json.loads(x)["episode_index"]: json.loads(x)["length"] for x in open(p) if x.strip()}
            except Exception as e:
                res.append(dict(set=r["set"], result=f"original not readable ({type(e).__name__})"))
                continue
            same = sum(1 for e, n in mine.items() if theirs.get(e) == n)
            res.append(dict(set=r["set"], copy=len(mine), original=len(theirs), same_length=same,
                            annotated=len(read_annotation(raw, r["set"]) or {})))
        out[s] = res
        for x in res:
            print(f"{s} {x}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["fetch", "check", "apply"])
    ap.add_argument("--sources", default="so100_v1,so100_v2")
    ap.add_argument("--raw", help="default $OPI_DATA/raw/v2")
    ap.add_argument("--data", help="default $OPI_DATA/datasets/v2")
    ap.add_argument("--sets", type=int, default=12)
    ap.add_argument("--out", help="apply: also write the reports here")
    a = ap.parse_args()
    try:
        os.nice(max(0, 19 - os.nice(0)))
    except OSError:
        pass
    raw = Path(a.raw).expanduser() if a.raw else data_root() / "raw" / "v2"
    data = Path(a.data).expanduser() if a.data else data_root() / "datasets" / "v2"
    sources = [s for s in a.sources.split(",") if s]
    for s in sources:
        if SOURCES.get(s) is None or SOURCES[s].kind != "community":
            raise SystemExit(f"{s}: not a community source")
    if a.command == "fetch":
        fetch(raw, sources)
    elif a.command == "check":
        check(raw, sources, a.sets)
    else:
        reps = {}
        for s in sources:
            if not (data / s / "meta" / "episodes.parquet").exists():
                print(f"{s}: not packed here, skipped", flush=True)
                continue
            reps[s] = apply(data / s, raw)
            print(f"{s}: {json.dumps(reps[s])}", flush=True)
        if a.out:
            atomic_write_json(Path(a.out).expanduser(), reps)


if __name__ == "__main__":
    main()
