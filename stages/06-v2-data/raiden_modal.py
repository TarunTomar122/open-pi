"""Pack TRI Raiden (raiden.py) on Modal CPU containers, onto the private volume only.

Run from the repo root with MODAL_ENVIRONMENT set. First the pilots, two data files each, into a folder of their own:
  modal run stages/06-v2-data/raiden_modal.py::pilot --source raiden_teleop --out <folder>     # plan, pack, finish; sheets and stats.json here
  modal run stages/06-v2-data/raiden_modal.py::pilot --source raiden_paired --out <folder>     # after that one: it takes its statistics
Look at the sheets (is the last picture of a rollout still at work, are the wrists upright) and the numbers. Then:
  modal run --detach stages/06-v2-data/raiden_modal.py::pack --source raiden_teleop           # refused until its pilot is finished
  modal run --detach stages/06-v2-data/raiden_modal.py::pack --source raiden_paired           # after raiden_teleop
  modal run stages/06-v2-data/raiden_modal.py::sheets --source raiden_paired --out <folder>
A whole shard is skipped, so a run that failed is started again as it was. Start a detached run with nohup and a log file.
--out must be outside every git repository: hands and the lab are in the pictures.

Private: CC BY-NC 4.0. Nothing here uploads, and sources.py marks both stores redistribute=False.

The Hub: `fetch` is the only function that has the token, and at most HF_WORKERS containers of it exist in a run, each one reading one file at a
time. Two runs do not share that limit: never start two, and none beside another packer that reads from the Hub.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = "/data"
WORK = f"{DATA}/open-pi-data/derived/raiden"     # full/stage/datasets/v2/<source>, and pilot/stage/...: both stores side by side
RAW = "/tmp/raw"
CODE = "/opt/opi/stages/06-v2-data"
CPU, WORKERS = 4.0, 8
# finish looks at the store through the loader (v2_frames.py), which reads these from the other folders. No torch among them
OTHERS = [f"00-set-the-table/data/{f}.py" for f in ("common", "fd_lru", "latents", "loader")] + [f"02-base-vla/{f}.py" for f in ("fast_record", "wrong_text")]
HF_WORKERS = 2                                   # downloads at once
if not 1 <= HF_WORKERS <= 2:
    raise ValueError(f"HF_WORKERS={HF_WORKERS}: at most 2 downloads at once")

app = modal.App("open-pi-raiden")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("opi-hf")]
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0", "requests==2.32.5")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}))
if modal.is_local():
    image = image.add_local_dir(HERE, CODE, ignore=_skip)
    for _f in OTHERS:
        image = image.add_local_file(HERE.parent / _f, f"/opt/opi/stages/{_f}")


def _code():
    """First in every function: the volume as it is now, not as it was at a warm container's last job, and the code's folder."""
    vol.reload()
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def _store(source: str, pilot: bool) -> Path:
    return Path(WORK) / ("pilot" if pilot else "full") / "stage" / "datasets" / "v2" / source


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=16384, timeout=6 * 3600, retries=1, max_containers=HF_WORKERS)
def fetch(job: str, source: str, pilot: bool, k: int = 0) -> dict:
    """job "plan": the episode tables, and for the rollouts of the pairs their joints. job "pack": what shard k needs, then that shard. An episode
    that does not pack is returned, not raised: Modal's retry would download everything again at once."""
    _code()
    import raiden as R
    from bimanual_modal import _save
    from huggingface_hub import HfApi
    from sources import SOURCES
    src, store, root, t0, got = SOURCES[source], _store(source, pilot), f"{RAW}/{source}-{job}-{k}", time.time(), []

    def download(name: str) -> Path:             # one after the other: this container is one download
        if name not in got:
            _save(source, name, root)
            got.append(name)
        return Path(root) / name
    try:
        if job == "plan":
            if (store / "meta" / "plan.json").exists():          # todo reads it, and stops when raiden_pairs.csv is not the list it was made from
                return dict(source=source, planned=True, todo=R.todo(store))
            tables = [e.path for e in HfApi().list_repo_tree(src.repo, path_in_repo="meta/episodes", recursive=True, repo_type="dataset",
                                                             revision=src.revision) if hasattr(e, "size") and e.path.endswith(".parquet")]
            rows, pairs = R.read_episodes([download(n) for n in sorted(tables)], source), R.pairs() if source == R.PAIRED else []
            if pilot:
                rows, pairs = R.pilot_part(source, rows, pairs)
            rep = R.write_plan(store, R.make_plan(source, rows, R.tails_of(rows, pairs, download), pairs, pilot, whole=not pilot))
            vol.commit()
            return dict(source=source, todo=R.todo(store), **rep)
        for n in R.files(R.read_plan(store), k):
            download(n)
        gb, dl = round(sum(os.path.getsize(f"{root}/{n}") for n in got) / 1e9, 2), round(time.time() - t0)
        try:
            out = R.pack(store, Path(root), k, WORKERS)
        except ValueError as e:                  # nothing of the shard packs
            out = dict(shard=k, error=str(e)[:500])
        vol.commit()
        return dict(out, download_gb=gb, download_s=dl)
    finally:
        shutil.rmtree(root, ignore_errors=True)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=32768, timeout=3600)
def finish_remote(source: str, pilot: bool) -> dict:
    _code()
    import raiden as R
    rep = R.finish(_store(source, pilot))
    vol.commit()
    return rep


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=2048, timeout=600)
def ready_remote(source: str, pilot: bool) -> str:
    """Why this store cannot be packed yet, or "": the pilot of a source comes before all of it, and raiden_teleop before raiden_paired."""
    _code()
    import raiden as R
    import store_manifest
    need = [] if pilot else [_store(source, True)]
    if source == R.PAIRED:
        need.append(_store(R.TELEOP, pilot))
    for store in need:
        try:
            store_manifest.check(store)
        except RuntimeError as e:
            return str(e)
    return ""


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=600)
def sheet_remote(source: str, k: int, pilot: bool) -> tuple[bytes, list[str]]:
    _code()
    import raiden as R
    return R.sheet(_store(source, pilot), k)


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=2048, timeout=600)
def shards_remote(source: str, pilot: bool) -> list[int]:
    _code()
    import raiden as R
    store = _store(source, pilot)
    return [k for k in range(len(R.read_plan(store)["shards"])) if R.packed(store, k)]


def _run(source: str, pilot: bool) -> dict:
    if why := ready_remote.remote(source, pilot):
        raise SystemExit(f"not yet: {why}")
    plan, bad = fetch.remote("plan", source, pilot), 0
    print(json.dumps(plan, indent=1), flush=True)
    for r in fetch.starmap([("pack", source, pilot, k) for k in plan["todo"]], return_exceptions=True, order_outputs=False):
        bad += isinstance(r, Exception) or "error" in r or bool(r["lost"])
        print(f"a shard failed: {type(r).__name__} {str(r)[:300]}" if isinstance(r, Exception) else json.dumps(r), flush=True)
    if bad:
        raise SystemExit(f"{bad} shards are not whole: run it again, it packs only those")
    rep = finish_remote.remote(source, pilot)
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def _outside_repo(out: str) -> Path:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from private_out import outside_repo
    return outside_repo(out)


def _sheets(source: str, out: str, pilot: bool):
    d = _outside_repo(out)
    d.mkdir(parents=True, exist_ok=True)
    for k in shards_remote.remote(source, pilot):
        png, notes = sheet_remote.remote(source, k, pilot)
        (d / f"{source}-{k:04d}.png").write_bytes(png)
        (d / f"{source}-{k:04d}.txt").write_text("\n".join(notes) + "\n")
    print(f"sheets in {d}", flush=True)


@app.local_entrypoint()
def pilot(source: str, out: str):
    d = _outside_repo(out)                       # before anything is spent
    rep = _run(source, True)
    _sheets(source, out, True)
    (d / f"{source}-stats.json").write_text(json.dumps(rep, indent=1))


@app.local_entrypoint()
def pack(source: str):
    _run(source, False)


@app.local_entrypoint()
def sheets(source: str, out: str, pilot: bool = False):
    _sheets(source, out, pilot)
