# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0", "numpy==2.5.5"]
# ///
"""Download a small real sample of every v2 source, for the tests and the decode benchmark.

A few episodes per source, about 1.5 GB in all, into the folder given by --out (or $OPI_V2_SAMPLE).
The layout under it is the layout the box uses under $OPI_DATA/raw/v2/, so the same packing code
runs on both. DROID is stored in LeRobot v3.0, many episodes per file, so its sample is one data
file and one video file of the main camera (about 0.6 GB).

Run from the repo root:  uv run stages/06-v2-data/sample_fetch.py --out <folder>
"""
import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import SOURCES, read_token, set_camera  # noqa: E402

# Community SO-100/101 sets for the sample: two from each aggregation version, all apache-2.0 at
# their original repository, 30 fps, two 480 x 640 cameras.
SO_SAMPLE = {
    "so100_v1": ["roboticshack/team13-two-balls-stacking", "Jiangeng/so100_413"],
    "so100_v2": ["aergogo/so100_pick_place", "FeiYjf/Makalu_push"],
    "so100_v3": ["psg777/redtape2", "meetrais/ball_in_the_box"],
}
N_EPISODES = 4


def get(repo, rev, path, out, tok):
    return hf_hub_download(repo, path, repo_type="dataset", revision=rev, local_dir=out, token=tok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.environ.get("OPI_V2_SAMPLE"))
    ap.add_argument("--episodes", type=int, default=N_EPISODES)
    args = ap.parse_args()
    if not args.out:
        ap.error("give --out or set OPI_V2_SAMPLE")
    tok = read_token()
    for name, src in SOURCES.items():
        if src.kind == "bridge" or src.raw_from:      # droid_fail reads droid's sample
            continue
        if src.kind == "soar_rlds":
            import soar
            soar.fetch_sample(Path(args.out).expanduser() / src.name, n_files=1)
            continue
        out = Path(args.out).expanduser() / src.name
        print(f"{name}: {src.repo}", flush=True)
        if src.kind == "lerobot_v2":
            for f in ("meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl"):
                get(src.repo, src.revision, f, out, tok)
            for ep in range(args.episodes):
                get(src.repo, src.revision, f"data/chunk-000/episode_{ep:06d}.parquet", out, tok)
                get(src.repo, src.revision, f"videos/chunk-000/{src.camera}/episode_{ep:06d}.mp4", out, tok)
        elif src.kind == "lerobot_v3":
            for f in ("meta/info.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet",
                      "data/chunk-000/file-000.parquet", f"videos/{src.camera}/chunk-000/file-000.mp4"):
                get(src.repo, src.revision, f, out, tok)
        elif src.kind == "community":
            for folder in SO_SAMPLE[name]:
                for f in ("meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl"):
                    get(src.repo, src.revision, f"{folder}/{f}", out, tok)
                for ep in range(args.episodes):
                    get(src.repo, src.revision, f"{folder}/data/chunk-000/episode_{ep:06d}.parquet", out, tok)
                    cam = set_camera(src, folder)
                    get(src.repo, src.revision, f"{folder}/videos/chunk-000/{cam}/episode_{ep:06d}.mp4", out, tok)
    print("done", flush=True)


if __name__ == "__main__":
    main()
