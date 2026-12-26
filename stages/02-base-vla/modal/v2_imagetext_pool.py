"""Puts the grounding pool's sets that run v2's image-text mix draws on (imagetext_loader.pool_sets) into the data
volume, and counts how often each bucket of the mix would be seen in a long run. CPU only.

  modal run --detach stages/02-base-vla/modal/v2_imagetext_pool.py::pull      # open-pi-data/derived/grounding/{images,records,attribution}
  modal run stages/02-base-vla/modal/v2_imagetext_pool.py::passes             # the table of passes, read-only
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1] / "00-set-the-table" / "data" if modal.is_local() else HERE
CODE = "/root/data"
BASE = "/data/open-pi-data"
REPO = "open-pi-grounding-web"               # private, under the token's own account: the sets made of web photos
app = modal.App("open-pi-v2-imagetext-pool")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
FILES = ("imagetext_loader.py", "common.py", "fd_lru.py", "grip_frozen.py", "grip_frozen.csv", "record_fixes.py", "grip_camera.csv",
         "bridge_rest.csv")      # what the loader imports and reads
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("huggingface_hub==2.8.0", "numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}))
FILES += ("turn_fixes.py", "libero_boxes.csv")
for f in FILES:
    image = image.add_local_file(LOCAL / f, f"{CODE}/{f}")


@app.function(image=image, volumes={"/data": vol}, secrets=[modal.Secret.from_name("opi-hf")], cpu=4.0, memory=16384,
              timeout=30 * 60, ephemeral_disk=512 * 1024, single_use_containers=True, max_containers=1)
def pull_remote(mix: str) -> str:
    sys.path.insert(0, CODE)
    from huggingface_hub import HfApi, snapshot_download
    from imagetext_loader import pool_sets
    t0, tmp = time.time(), Path("/tmp/pool")
    repo = f"{HfApi().whoami()['name']}/{REPO}"
    info = HfApi().dataset_info(repo, files_metadata=True)
    want = {s.rfilename: s.size for s in info.siblings if any(
        s.rfilename.startswith(f"derived/grounding/{d}/{n}-") for d in ("images", "records", "attribution") for n in pool_sets(mix))}
    if not want:
        raise RuntimeError(f"{REPO} has no shards of {pool_sets(mix)}")
    snapshot_download(repo, repo_type="dataset", revision=info.sha, local_dir=tmp, allow_patterns=list(want), max_workers=8)
    for rel, size in sorted(want.items()):
        assert (tmp / rel).stat().st_size == size, rel
        dst = Path(BASE) / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tmp / rel, dst)
        assert dst.stat().st_size == size, rel
    vol.commit()
    return f"{len(want)} files, {sum(want.values()) / 1e9:.1f} GB at revision {info.sha[:10]} in {time.time() - t0:.0f} s"


@app.function(image=image, volumes={"/data": vol.read_only()}, cpu=2.0, memory=32768, timeout=20 * 60, single_use_containers=True)
def passes_remote(steps: int, batch: int) -> str:
    sys.path.insert(0, CODE)
    from imagetext_loader import ImageTextRecords, mix_counts, pool_sets
    import numpy as np
    out = {}
    for mix, every in (("2b", 1), ("2b", 4), ("2b-v2", 4)):
        rec = ImageTextRecords("train", root=BASE, pool=pool_sets(mix), frozen_grip=(mix == "2b-v2"), fixes=(mix == "2b-v2"))      # as train.py has it
        draws = steps // every * batch
        out[f"{mix}, every {every}"] = {k: dict(v, passes=round(draws * v["share"] / v["records"], 2)) for k, v in mix_counts(rec, mix).items()}
        for s in pool_sets(mix):                     # read some of the pool's pictures through the loader
            at = np.flatnonzero(rec.source == s)
            for i in np.random.default_rng(0).choice(at, 200, replace=False):
                x = rec[int(i)]
                assert x["image"].shape == (256, 256, 3) and x["turns"]
            out[f"{s} sample"] = dict(records=len(at), turns=x["turns"])
    return json.dumps(out, indent=1)


@app.local_entrypoint()
def pull(mix: str = "2b-v2"):
    print(pull_remote.remote(mix))


@app.local_entrypoint()
def passes(steps: int = 161_000, batch: int = 256):
    print(passes_remote.remote(steps, batch))
