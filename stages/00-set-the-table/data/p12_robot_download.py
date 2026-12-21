# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0"]
# ///
"""P12 robot extra, download: grounding on varied robot and simulated scenes, group F (docs/data.md, R18-R20).

  robopoint   wentao-yuan/robopoint-data: robopoint_1432k.json (1.72 GB) and part 00 of the
              object_ref and region_ref image archives (37.4 GB each), pinned to a commit
  refspatial  JingkunAn/RefSpatial: Simulator/metadata.json (2.29 GB) and
              Simulator/image/image.tar.gz (3.94 GB)
  libero      Embodied-CoT/embodied_features_and_demos_libero: libero_lm_90/1.0.0, 256 TFRecord
              files (17.7 GB) with the camera frames and the simulator's segmentation masks
                                                                     about 100.5 GB in all

Everything goes under raw/image_text/robot_extra/<source>/. raw/image_text/robot_extra/manifest.json
records each repository, the pinned commit, every file with its size, and the licences. The build
(p12_robot_build.py) reads the image archives as streams and never unpacks them to disk.

This step only downloads, so it can run on a machine with internet but no spare CPUs. Run from the
repo root:
  uv run stages/00-set-the-table/data/p12_robot_download.py                       # everything
  uv run stages/00-set-the-table/data/p12_robot_download.py --items libero        # one source
  uv run stages/00-set-the-table/data/p12_robot_download.py --sample 500          # a test
The test option takes the full JSON files (they cannot be cut), the first 500 MB of each image
archive, and the first 8 LIBERO files, in the same layout, so the build runs unchanged on them.
Resumable: a rerun skips files that already have the size the Hub lists.
"""
import argparse
import json
import os
import sys
import time
from datetime import date

os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
if not sys.stdout.isatty():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import HfApi, HfFileSystem, snapshot_download  # noqa: E402

from common import REVISIONS, Checks, Paths, atomic_write_json, banner  # noqa: E402
from imagetext import (LIBERO_DIR, LIBERO_ECOT, REFSPATIAL, REFSPATIAL_FILES, ROBOPOINT, ROBOPOINT_JSON,  # noqa: E402
                       ROBOPOINT_PARTS, SOURCES)

ATTEMPTS = 20
REPOS = {"robopoint": ROBOPOINT, "refspatial": REFSPATIAL, "libero": LIBERO_ECOT}
SAMPLE_LIBERO_FILES = 8


def wanted(api: HfApi, source: str) -> list[tuple[str, int]]:
    """[(path, size)] of the files a source needs, from the Hub listing at the pinned commit."""
    repo = REPOS[source]
    info = api.dataset_info(repo, revision=REVISIONS[repo], files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    if source == "robopoint":
        names = [ROBOPOINT_JSON] + [f"images/{kind}.tar.gz.part_{i:02d}" for kind, n in ROBOPOINT_PARTS.items()
                                    for i in range(n)]
    elif source == "refspatial":
        names = list(REFSPATIAL_FILES)
    else:
        names = sorted(f for f in sizes if f.startswith(LIBERO_DIR + "/"))
    missing = [n for n in names if n not in sizes]
    if missing:
        raise SystemExit(f"{repo}: not in the listing at the pinned commit: {missing}")
    return [(n, sizes[n]) for n in names]


def hf_fetch(repo, patterns, local_dir, workers):
    t0 = time.time()
    print(f"-> {repo} ({len(patterns)} files) into {local_dir}", flush=True)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            snapshot_download(repo_id=repo, repo_type="dataset", revision=REVISIONS[repo], local_dir=local_dir,
                              allow_patterns=patterns, max_workers=workers)
            break
        except Exception as e:
            if attempt == ATTEMPTS:
                raise
            wait = min(600, 30 * attempt)
            print(f"   attempt {attempt} failed ({type(e).__name__}: {str(e)[:200]}); retrying in {wait} s", flush=True)
            time.sleep(wait)
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


def hf_head(repo, path, dest, n_bytes):
    """The first n_bytes of one remote file (for tests). A gzip archive cut this way still streams
    up to the cut, which is how the build reads it anyway."""
    if dest.exists() and dest.stat().st_size == n_bytes:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    tmp = dest.with_name(dest.name + ".part")
    with fs.open(f"datasets/{repo}@{REVISIONS[repo]}/{path}", "rb", block_size=1 << 24) as f, open(tmp, "wb") as out:
        left = n_bytes
        while left > 0:
            b = f.read(min(left, 1 << 24))
            if not b:
                break
            out.write(b)
            left -= len(b)
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", default="robopoint,refspatial,libero", help="any of robopoint, refspatial, libero")
    ap.add_argument("--sample", type=int, default=None, help="for tests: MB taken from the start of each image archive")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    paths = Paths()
    banner("P12 robot extra download" + (f" (sample of {args.sample} MB)" if args.sample else ""), paths)
    checks = Checks("p12_robot_download", paths, out_name="p12_robot_download" + ("_sample" if args.sample else ""))
    raw = paths.raw_imagetext / "robot_extra"
    raw.mkdir(parents=True, exist_ok=True)
    man_path = raw / "manifest.json"
    manifest = json.load(open(man_path)) if man_path.exists() else {}
    manifest.update(date=str(date.today()), sample=args.sample)
    manifest.setdefault("sources", {})
    api = HfApi()

    for source in [s for s in ("robopoint", "refspatial", "libero") if s in args.items.split(",")]:
        repo, d = REPOS[source], raw / source
        files = wanted(api, source)
        if args.sample:
            cut = args.sample * 1_000_000
            for name, size in files:
                if name.endswith(".json"):
                    hf_fetch(repo, [name], d, args.workers)
                elif source == "libero":
                    if files.index((name, size)) < SAMPLE_LIBERO_FILES + 2:   # the two metadata files sort first
                        hf_fetch(repo, [name], d, args.workers)
                else:
                    hf_head(repo, name, d / name, min(cut, size))
            checks.info(f"{source}: sample files", sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()
                                                          and ".cache" not in p.parts)[:12])
        else:
            for name, size in files:      # a test head left under the real name would pass for a partial file
                p = d / name
                if p.exists() and p.stat().st_size != size:
                    print(f"   {name}: {p.stat().st_size} bytes on disk, {size} on the Hub; fetching again", flush=True)
                    p.unlink()
            hf_fetch(repo, [n for n, _ in files], d, args.workers)
            got = {n: (d / n).stat().st_size for n, _ in files if (d / n).exists()}
            bad = [n for n, s in files if got.get(n) != s]
            checks.check(f"{source}: {len(files)} files, each the size the Hub lists", not bad,
                         dict(files=len(got), gb=round(sum(got.values()) / 1e9, 2), wrong=bad[:5]))
        group, _, ann, img, where = SOURCES[source]
        manifest["sources"][source] = dict(repo=repo, revision=REVISIONS[repo], files=[dict(path=n, bytes=s) for n, s in files],
                                           group=group, annotation_licence=ann, image_licence=img, licence_read_at=where)
    atomic_write_json(man_path, manifest)
    total = sum(f.stat().st_size for f in raw.rglob("*") if f.is_file() and ".cache" not in f.parts)
    checks.info("raw/image_text/robot_extra size on disk (GB)", round(total / 1e9, 2))
    checks.finish()


if __name__ == "__main__":
    main()
