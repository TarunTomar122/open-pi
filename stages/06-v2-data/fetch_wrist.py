# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0"]
# ///
"""Raw wrist-camera streams of the v2 sets, for sidecar wrist shards (spec to come). Download only:
nothing here packs, and nothing here or in fetch_v2.sh ever deletes a wrist stream.

  uv run stages/06-v2-data/fetch_wrist.py fetch [SET ...]      default: every set of WRIST
      into $OPI_DATA/raw/v2/<set>/wrist/, the Hub's own paths below it, resumable; a finished set
      gets wrist/.fetched (files, bytes, revision)
  uv run stages/06-v2-data/fetch_wrist.py list [--out <json>]
      what wrist data exists, and how big, for sets not fetched: DROID (lerobot/droid_1.0.1), Taco
      Play (IPEC, rgb_gripper) and the kept community SO-100/101 sets (every camera that is not the
      main one, with the original repository's camera names, to tell wrist views from others)

RoboArena: the wrist video of every failure in raw/v2/roboarena_fail/index.jsonl (roboarena.py fetch
builds it), so it runs after that fetch.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sources import SOURCES, manifest_rows, read_token, set_camera  # noqa: E402

# set -> the Hub patterns of its wrist streams (the source's repository and revision)
WRIST = {
    "molmoact_household": ["videos/observation.images.wrist/*"],
    "molmoact_tabletop": ["videos/observation.images.wrist/*"],
    "hydra": ["videos/*/observation.images.wrist_image/*"],
    "fmb": ["videos/*/observation.images.image_wrist_1/*", "videos/*/observation.images.image_wrist_2/*"],
    "armnetbench": ["videos/observation.images.wrist/*"],
    "roboarena_fail": None,                    # from the failure index (roboarena.py)
    "taco_play": ["videos/*/observation.images.rgb_gripper/*"],
    "so100_v1": None,                          # each set's wrist camera of so100_wrist.csv
    "so100_v2": None,
    "so100_v3": None,
}
WRIST_WORDS = ("wrist", "gripper", "hand", "attached_arm")       # camera names that mean a wrist view


def data_root() -> Path:
    return Path(os.environ.get("OPI_DATA", "~/open-pi-data")).expanduser()


def api():
    from huggingface_hub import HfApi
    return HfApi(token=read_token())


def hub_tree(repo: str, revision: str, path: str | None = None) -> dict[str, int]:
    for attempt in range(6):
        try:
            kw = dict(path_in_repo=path) if path else {}
            return {f.path: f.size for f in api().list_repo_tree(repo, repo_type="dataset", revision=revision,
                                                                 recursive=True, **kw)
                    if getattr(f, "size", None) is not None}
        except Exception:
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))


def wanted(name: str) -> dict[str, int]:
    src = SOURCES[name]
    if name == "roboarena_fail":
        idx = data_root() / "raw" / "v2" / name / "index.jsonl"
        if not idx.exists():
            raise SystemExit("roboarena_fail: no index.jsonl yet; run roboarena.py fetch first")
        rows = [json.loads(x) for x in open(idx) if x.strip()]
        return {r["video_wrist"]: int(r["video_wrist_bytes"]) for r in rows
                if r.get("binary_success") in (0, False) and r.get("video_wrist")}
    if src.kind == "community":
        import csv
        with open(HERE / "so100_wrist.csv", newline="") as f:
            pats = [f"{r['set']}/videos/*/observation.images.{r['camera']}/*" for r in csv.DictReader(f)
                    if r["source"] == name and r["view"] == "wrist"]
        tree = hub_tree(src.repo, src.revision)
        return {p: n for p, n in tree.items() if "/videos/" in p and any(fnmatch.fnmatch(p, g) for g in pats)}
    tree = hub_tree(src.repo, src.revision, "videos")
    return {p: n for p, n in tree.items() if any(fnmatch.fnmatch(p, g) for g in WRIST[name])}


def fetch(name: str, workers: int = 2):
    from huggingface_hub import hf_hub_download
    src = SOURCES[name]
    dest = data_root() / "raw" / "v2" / name / "wrist"
    if (dest / ".fetched").exists():
        print(f"{name}: wrist streams already here", flush=True)
        return
    want = wanted(name)
    todo = [p for p, n in want.items() if not ((dest / p).exists() and (dest / p).stat().st_size == n)]
    print(f"{name}: {len(want)} wrist files, {sum(want.values()) / 1e9:.2f} GB; {len(todo)} to fetch -> {dest}", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def get(p):
        for attempt in range(6):
            try:
                hf_hub_download(src.repo, p, repo_type="dataset", revision=src.revision, local_dir=dest, token=read_token())
                return 0
            except Exception:
                if attempt == 5:
                    return 1
                time.sleep(15 * (attempt + 1))

    with ThreadPoolExecutor(workers) as pool:
        bad = sum(pool.map(get, todo))
    missing = [p for p, n in want.items() if not ((dest / p).exists() and (dest / p).stat().st_size == n)]
    if bad or missing:
        raise SystemExit(f"{name}: {len(missing)} wrist files missing or of the wrong size; run again to resume")
    (dest / ".fetched").write_text(json.dumps(dict(repo=src.repo, revision=src.revision, files=len(want),
                                                   bytes=sum(want.values()),
                                                   finished=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(f"{name}: wrist streams complete, {sum(want.values()) / 1e9:.2f} GB", flush=True)


def original_cameras(repo: str) -> list[str] | None:
    from huggingface_hub import hf_hub_download
    try:
        p = hf_hub_download(repo, "meta/info.json", repo_type="dataset", token=read_token(),
                            local_dir=data_root() / "raw" / "v2" / "wrist_list" / repo)
        return [k.split(".")[-1] for k, v in json.load(open(p))["features"].items() if v.get("dtype") == "video"]
    except Exception:
        return None


def listing() -> dict:
    out = {}
    d = SOURCES["droid"]
    t = hub_tree(d.repo, d.revision, "videos")
    by = {}
    for p, n in t.items():
        cam = p.split("/")[1]
        by[cam] = by.get(cam, 0) + n
    out["droid"] = dict(repo=d.repo, revision=d.revision, gb_per_camera={k: round(v / 1e9, 1) for k, v in by.items()},
                        wrist="observation.images.wrist_left", note="the RLDS copy holds every camera inside its "
                        "TFRecords, so its wrist view cannot be fetched on its own")
    tp = SOURCES["taco_play"]
    t = hub_tree(tp.repo, tp.revision, "videos")
    by = {}
    for p, n in t.items():
        cam = p.split("/")[2]
        by[cam] = by.get(cam, 0) + n
    out["taco_play"] = dict(repo=tp.repo, revision=tp.revision, gb_per_camera={k: round(v / 1e9, 2) for k, v in by.items()},
                            wrist="observation.images.rgb_gripper")
    for name in ("so100_v1", "so100_v2", "so100_v3"):
        src = SOURCES[name]
        t = hub_tree(src.repo, src.revision)
        sets = []
        for r in manifest_rows(name):
            main = set_camera(src, r["set"]).split(".")[-1]
            cams = r["cameras"].split()
            others = [c for c in cams if c != main]
            if not others:
                continue
            gb = {c: round(sum(n for p, n in t.items() if p.startswith(r["set"] + "/videos/") and f"observation.images.{c}/" in p) / 1e9, 3)
                  for c in others}
            orig = original_cameras(r["set"])
            wristy = [c for c in (orig or []) if any(w in c.lower() for w in WRIST_WORDS)]
            sets.append(dict(set=r["set"], main=main, others=others, gb=gb, original_cameras=orig, wrist_like=wristy))
        out[name] = dict(repo=src.repo, revision=src.revision, kept_sets=len(manifest_rows(name)),
                         sets_with_other_cameras=len(sets), gb_other_cameras=round(sum(sum(s["gb"].values()) for s in sets), 1),
                         sets_with_wrist_named_camera=sum(1 for s in sets if s["wrist_like"]),
                         gb_in_sets_with_wrist_named_camera=round(sum(sum(s["gb"].values()) for s in sets if s["wrist_like"]), 1),
                         sets=sets)
        print(f"{name}: {len(sets)} kept sets with another camera, {out[name]['gb_other_cameras']} GB; "
              f"{out[name]['sets_with_wrist_named_camera']} name one like a wrist camera", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["fetch", "list"])
    ap.add_argument("sets", nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        os.nice(max(0, 19 - os.nice(0)))
    except OSError:
        pass
    if a.command == "fetch":
        for name in a.sets or list(WRIST):
            if name not in WRIST:
                raise SystemExit(f"{name}: no wrist patterns; known: {', '.join(WRIST)}")
            fetch(name, a.workers)
    else:
        res = listing()
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "sets"} for k, v in res.items()}, indent=1))
        if a.out:
            Path(a.out).expanduser().write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
