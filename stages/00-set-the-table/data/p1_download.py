# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["huggingface_hub==2.8.0"]
# ///
"""P1: download the Bridge data, the two label sets and the model weights (docs/data.md, R1-R3, R5, R6).

Run from the repo root, on the login machine or inside a CPU job (both work):
  uv run stages/00-set-the-table/data/p1_download.py                  # everything
  uv run stages/00-set-the-table/data/p1_download.py --items labels   # only R2 and R3
  uv run stages/00-set-the-table/data/p1_download.py --items ipec --episodes 0-2 --no-videos   # a test

Every download is resumable: run the same command again after an interruption and files that are
already complete are skipped. Each repository is pinned to the commit in common.REVISIONS.

The IPEC copy is about 106,000 small files (one Parquet file and one video per episode). The Hub
limits how many files one client may fetch per few minutes; huggingface_hub waits and retries when
it hits that limit, so a slow stretch in the log is expected. Being logged in (`hf auth login`)
gives a higher limit.

Speed: huggingface_hub 2.x downloads through the Xet backend, and the old HF_HUB_ENABLE_HF_TRANSFER
switch no longer does anything. If it is set, this script turns on HF_XET_HIGH_PERFORMANCE instead,
which is the switch that replaced it. The Xet chunk cache is turned off (size 0) unless set, so the
download does not keep a second copy of the data in the home folder.

R4 (the Wan 2.1 VAE, for P8) and R7-R14 are not downloaded here yet.
"""
import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "").lower() in ("1", "true", "yes"):
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER")
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
if not sys.stdout.isatty():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # no progress bars in job logs

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

from common import (CAMERA, ECOT_BYTES, ECOT_FILE, ECOT_SHA256, N_EPISODES, N_FRAMES, REVISIONS,  # noqa: E402
                    STEERING_FILES, Checks, Paths, atomic_write_json, banner, join_sample, sha256_file)

IPEC = "IPEC-COMMUNITY/bridge_orig_lerobot"
ECOT = "Embodied-CoT/embodied_features_bridge"
STEER = "Embodied-CoT/steering_features_bridge"
WEIGHTS = ["Qwen/Qwen3-1.7B-Base", "google/siglip2-large-patch16-256", "physical-intelligence/fast",  # R5
           "google/siglip2-base-patch16-256"]                                                          # R6
# R6 also needs torchvision's ImageNet ResNet-18 weights. torchvision names the file after the
# first 8 hex digits of its SHA-256, so the name doubles as a checksum.
RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def parse_episodes(spec: str) -> list[int]:
    if spec == "join-sample":
        return join_sample()
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


ATTEMPTS = 20


def fetch(repo, repo_type, local_dir, allow_patterns=None, workers=8):
    """snapshot_download, started again after a failure. One network error on one of 100,000 files
    stops snapshot_download as a whole (seen in testing), and each new start skips the files that
    are already complete, so retrying the whole call is cheap."""
    t0 = time.time()
    print(f"-> {repo} into {local_dir}", flush=True)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            snapshot_download(repo_id=repo, repo_type=repo_type, revision=REVISIONS[repo], local_dir=local_dir,
                              allow_patterns=allow_patterns, max_workers=workers)
            break
        except Exception as e:
            if attempt == ATTEMPTS:
                raise
            wait = min(600, 30 * attempt)
            print(f"   attempt {attempt} failed ({type(e).__name__}: {str(e)[:200]}); retrying in {wait} s", flush=True)
            time.sleep(wait)
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


def fetch_files(repo, files, local_dir, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    print(f"-> {len(files)} files of {repo} into {local_dir}", flush=True)
    get = lambda f: hf_hub_download(repo, f, repo_type="dataset", revision=REVISIONS[repo], local_dir=local_dir)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(get, files))
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


def download_resnet18(dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_file(dest).startswith("f37072fd"):
        print(f"-> {dest.name} already present")
        return
    tmp = dest.with_name(dest.name + ".part")
    print(f"-> {RESNET18_URL}", flush=True)
    urllib.request.urlretrieve(RESNET18_URL, tmp)
    assert sha256_file(tmp).startswith("f37072fd"), "ResNet-18 checksum does not match its file name"
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", default="ipec,labels,weights", help="any of ipec, labels, weights")
    ap.add_argument("--episodes", default=None,
                    help="IPEC only: download just these episodes, e.g. 0-2,138, or 'join-sample' for P3's 4%% sample")
    ap.add_argument("--no-videos", action="store_true", help="IPEC only: skip the videos")
    ap.add_argument("--workers", type=int, default=8, help="parallel file downloads")
    args = ap.parse_args()
    items = set(args.items.split(","))
    paths = Paths()
    banner("P1 download", paths)
    checks = Checks("p1_download", paths, out_name="p1_download" + ("_partial" if args.episodes else ""))

    if "ipec" in items:
        if args.episodes:
            # A named subset is fetched file by file: matching thousands of patterns against the
            # 100,000-file listing would be slower than the download itself.
            eps = parse_episodes(args.episodes)
            files = ["meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl", "meta/stats.json"]
            files += [f"data/chunk-{e // 1000:03d}/episode_{e:06d}.parquet" for e in eps]
            if not args.no_videos:
                files += [f"videos/chunk-{e // 1000:03d}/{CAMERA}/episode_{e:06d}.mp4" for e in eps]
            fetch_files(IPEC, files, paths.raw_ipec, args.workers)
        else:
            pats = ["meta/*", "data/*"] + ([] if args.no_videos else [f"videos/*/{CAMERA}/*"])
            fetch(IPEC, "dataset", paths.raw_ipec, pats, args.workers)

        import json
        info = json.load(open(paths.raw_ipec / "meta" / "info.json"))
        checks.check("meta/info.json: 1,893,026 frames, 53,192 episodes, format v2.0",
                     info["total_frames"] == N_FRAMES and info["total_episodes"] == N_EPISODES
                     and info["codebase_version"] == "v2.0",
                     dict(frames=info["total_frames"], episodes=info["total_episodes"], version=info["codebase_version"]))
        n_data = sum(1 for _ in (paths.raw_ipec / "data").glob("chunk-*/episode_*.parquet"))
        n_vid = sum(1 for _ in (paths.raw_ipec / "videos").glob(f"chunk-*/{CAMERA}/episode_*.mp4"))
        if args.episodes:
            checks.info("files (partial download)", dict(parquet=n_data, videos=n_vid))
        else:
            checks.check("53,192 Parquet files under data/", n_data == N_EPISODES, n_data)
            if not args.no_videos:
                checks.check(f"53,192 videos under videos/*/{CAMERA}/", n_vid == N_EPISODES, n_vid)

    if "labels" in items:
        fetch(ECOT, "dataset", paths.raw_ecot, [ECOT_FILE], args.workers)
        fetch(STEER, "dataset", paths.raw_steering, STEERING_FILES, args.workers)
        sums = {}
        for f in [paths.raw_ecot / ECOT_FILE] + [paths.raw_steering / s for s in STEERING_FILES]:
            sums[f.name] = dict(bytes=f.stat().st_size, sha256=sha256_file(f))
        listed = next(iter(HfApi().get_paths_info(ECOT, [ECOT_FILE], repo_type="dataset", revision=REVISIONS[ECOT]))).size
        got = sums[ECOT_FILE]
        checks.check("ECoT JSON size equals the Hub listing", got["bytes"] == listed,
                     dict(downloaded=got["bytes"], hub_listing=listed, research_download=ECOT_BYTES))
        checks.check("ECoT JSON SHA-256 equals the one recorded on 20 December 2026", got["sha256"] == ECOT_SHA256)
        atomic_write_json(paths.root / "raw" / "labels" / "checksums.json", sums)
        checks.info("label checksums", "written to raw/labels/checksums.json")

    if "weights" in items:
        for repo in WEIGHTS:
            fetch(repo, "model", paths.weights(repo), None, args.workers)
        download_resnet18(paths.raw_weights / "torchvision" / "resnet18-f37072fd.pth")
        checks.check("weights present", all((paths.weights(r) / "config.json").exists() or r.endswith("fast")
                                            for r in WEIGHTS))

    checks.finish()


if __name__ == "__main__":
    main()
