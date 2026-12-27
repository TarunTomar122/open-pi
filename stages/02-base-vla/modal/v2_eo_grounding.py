"""Packs EO-Data1.5M's boxes and points (stages/00-set-the-table/data/eo_grounding.py) into the data volume as the grounding pool's set "eo".
CPU only.

  modal run stages/02-base-vla/modal/v2_eo_grounding.py::count              # the whole job on the container's own disk, the volume read-only
  modal run --detach stages/02-base-vla/modal/v2_eo_grounding.py::pack      # open-pi-data/derived/grounding/eo

PRIVATE ONLY. More than a quarter of the records show AgiBot World frames (CC BY-NC-SA 4.0): the set stays on the private volume and never goes to a public
Hugging Face repository. The container gets no Hugging Face token (the source is public), so it could not push if it tried, and it writes to no
folder of the volume but the set's own. The pack stops if a picture comes close to one of the 794 held-out Bridge box pictures, whose hashes it
makes from the volume's own records and frames.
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
app = modal.App("open-pi-v2-eo-grounding")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("huggingface_hub==2.8.0", "numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}))
for f in ("eo_grounding.py", "eo_val_overlap.csv", "imagetext.py", "imagetext_loader.py", "common.py", "fd_lru.py"):
    image = image.add_local_file(LOCAL / f, f"{CODE}/{f}")
CPUS = 16
JOB = dict(image=image, cpu=float(CPUS), memory=32768, timeout=60 * 60, single_use_containers=True, max_containers=1)


def install(packed: Path, base: Path) -> int:
    """Copy <packed>/derived/grounding/eo to <base>, check the copy, and only then add the manifest, which makes it a whole set. Returns the bytes.
    Refused where a whole set is already."""
    sys.path.insert(0, CODE)
    from eo_grounding import HOME, check
    src, dst = Path(packed) / HOME, Path(base) / HOME
    if (dst / "manifest.json").exists():
        raise FileExistsError(f"{dst} holds a packed set already. Remove that folder first to pack it again")
    shutil.rmtree(dst, ignore_errors=True)              # what a stopped copy left
    files = sorted((p for p in src.rglob("*") if p.is_file()), key=lambda p: (p.name == "manifest.json", p.parent.name == "records", str(p)))
    for p in files:
        if p.name == "manifest.json":
            want = json.loads(p.read_text())["records"]
            if (have := check(base)) != want:
                raise ValueError(f"the copy in {dst} reads back {have:,} records and the manifest says {want:,}: not whole")
        to = dst / p.relative_to(src)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, to)
        if to.stat().st_size != p.stat().st_size:
            raise IOError(f"{to}: not whole")
    return sum(p.stat().st_size for p in files)


def run(base: Path | None) -> str:
    """Pack on the container's own disk; with `base`, copy the finished set there. Returns the manifest."""
    sys.path.insert(0, CODE)
    import eo_grounding as G
    t0, tmp = time.time(), Path("/tmp/eo")
    if base is not None and (Path(base) / G.HOME / "manifest.json").exists():
        raise FileExistsError(f"{Path(base) / G.HOME} holds a packed set already. Remove that folder first to pack it again")
    tmp.mkdir(parents=True)
    G.write_heldout(G.heldout_from_root(Path(BASE)), tmp / "heldout.json")
    held = G.read_heldout(tmp / "heldout.json")         # 794 of them, or it stops here
    print(f"{len(held)} held-out Bridge box pictures, {time.time() - t0:.0f} s", flush=True)
    m = G.pack(tmp / "root", held, workers=CPUS)
    if base is not None:
        print(f"{install(tmp / 'root', base) / 1e9:.2f} GB copied to {Path(base) / G.HOME}", flush=True)
        vol.commit()
    return json.dumps(dict(m, seconds=round(time.time() - t0)), indent=1)


@app.function(volumes={"/data": vol.read_only()}, **JOB)
def count_remote() -> str:
    return run(None)


@app.function(volumes={"/data": vol}, **JOB)
def pack_remote() -> str:
    return run(Path(BASE))


@app.local_entrypoint()
def count():
    print(count_remote.remote())


@app.local_entrypoint()
def pack():
    print(pack_remote.remote())
