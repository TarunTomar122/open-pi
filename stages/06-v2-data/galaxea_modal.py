"""Pack Galaxea Open-World's arms-only sets (galaxea.py) on Modal CPU containers, onto the private volume only.

Run from the repo root with MODAL_ENVIRONMENT set. First the pilot, two sets into a store of its own:
  modal run stages/06-v2-data/galaxea_modal.py::pilot --out <folder>             # plan, pack, finish; sheets and stats.json here
Look at the sheets and the numbers. Then every set:
  modal run stages/06-v2-data/galaxea_modal.py::plan                             # 7,013 episodes and 2,327,108 rows, or it stops
  modal run --detach stages/06-v2-data/galaxea_modal.py::shards                  # --sets a,b for some; a done shard is skipped
  modal run stages/06-v2-data/galaxea_modal.py::finish                           # episodes, info, statistics, wrist
  modal run stages/06-v2-data/galaxea_modal.py::sheets --out <folder> --sets a,b # more sheets
--pilot on any of them means the pilot's store, --sets some sets (a name, or the beginning of one). A plan of some sets is always
a pilot, so the real store never holds a part that looks like the whole. Start a detached run with nohup and a log file.
The plan prints 221 left out of 7,234 episodes. The audit's 330 of 7,343 count Bedside_Console too: its 109 are all left out, so it is
never planned.

plan stops when a video file does not fit its episodes in meta/episodes, and names the file; --allow-odd-videos plans all the same.
An episode or a wrist view that does not decode makes its set a failed one: run `shards` again and its shard is packed again. `finish`
stops while one is missing. After a person has looked, --accept-missing <set>/<episode>,... on shards and finish goes without it.
--out must be outside every git repository: the sheets show faces.

Private: CC BY-NC-SA 4.0, and people's faces are in view. Nothing here uploads, and sources.py marks it redistribute=False.

The Hub: `fetch` is the only function that has the token, and at most HF_WORKERS containers of it exist in a run, each one reading one
file at a time. Two runs do not share that limit: never start two, and none beside another packer that reads from the Hub.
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
WORK = f"{DATA}/open-pi-data/derived/bimanual"   # galaxea/stage/datasets/v2/galaxea, and galaxea-pilot/stage/...
RAW = "/tmp/raw"
CODE = "/opt/opi/stages/06-v2-data"
CPU, WORKERS = 4.0, 8
HF_WORKERS = 4                                   # downloads at once, over all sets: more and the Hub slows the account down
if not 1 <= HF_WORKERS <= 4:
    raise ValueError(f"HF_WORKERS={HF_WORKERS}: at most 4 downloads at once")

app = modal.App("open-pi-galaxea")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("opi-hf")]
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0",
                      "requests==2.32.5")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}))
if modal.is_local():
    image = (image.add_local_dir(HERE, CODE, ignore=_skip)
             .add_local_file(HERE.parent / "00-set-the-table" / "data" / "common.py",
                             "/opt/opi/stages/00-set-the-table/data/common.py"))
    for f in ("02-base-vla/fast_record.py", "02-base-vla/wrong_text.py", "00-set-the-table/data/fd_lru.py",   # what v2_frames
              "00-set-the-table/data/loader.py", "00-set-the-table/data/latents.py"):                    # imports, for finish
        image = image.add_local_file(HERE.parent / f, f"/opt/opi/stages/{f}")


def _code():
    """On every call: a warm container keeps the volume as it was at its last job, so read what other containers committed."""
    vol.reload()
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def _root(pilot: bool) -> Path:
    return Path(WORK) / ("galaxea-pilot" if pilot else "galaxea") / "stage" / "datasets" / "v2"


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=16384, timeout=3 * 3600, retries=1,
              max_containers=HF_WORKERS)
def fetch(job: str, name: str, pilot: bool, accept: str = "") -> dict:
    """One set. job "plan": its tables, read by the rules. job "pack": the files its undone shards need, then those shards. What does not
    decode is returned, not raised: Modal's retry would download the whole set again at once."""
    _code()
    import galaxea as G
    from bimanual_modal import _save
    from huggingface_hub import HfApi
    from sources import SOURCES
    vol.reload()                                 # a warm container has the volume as it was at its last job
    src, store, root, t0 = SOURCES[G.NAME], _root(pilot) / G.NAME, f"{RAW}/{name}", time.time()

    def download(names) -> float:                # one after the other: this container is one download
        for n in names:
            _save(G.NAME, n, root)
        return round(sum(os.path.getsize(f"{root}/{n}") for n in names) / 1e9, 2)
    try:
        if job == "plan":
            listing = [e.path for e in HfApi().list_repo_tree(src.repo, path_in_repo=f"subsets/{name}", recursive=True, repo_type="dataset",
                                                              revision=src.revision) if hasattr(e, "size")]
            gb = download(G.table_files(listing))
            return dict(set=name, episodes=G.plan_episodes(Path(root), name), download_gb=gb, seconds=round(time.time() - t0))
        ks, plan = G.todo(store, [name], accept).get(name, []), G.read_plan(store)
        if not ks:
            return dict(set=name, skipped=True)
        gb, dl, out = download(G.files(plan, ks)), round(time.time() - t0), []
        for k in ks:
            try:
                out.append(G.pack(store, Path(root), k, WORKERS))
            except ValueError as e:                  # no picture of the shard, or of one camera in it, decodes
                out.append(dict(shard=k, set=name, error=str(e)[:500]))
            vol.commit()
            print(json.dumps(out[-1]), flush=True)
        return dict(set=name, shards=out, download_gb=gb, download_s=dl, seconds=round(time.time() - t0))
    finally:
        shutil.rmtree(root, ignore_errors=True)


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=600)
def names_remote(sets: str, pilot: bool, undone: bool, accept: str = "") -> list[str]:
    """The sets of --sets and --pilot; undone: of those, the ones in the store's plan with shards to pack, largest first."""
    _code()
    import galaxea as G
    if not undone:
        return G.pick_sets(sets, pilot)
    store = _root(pilot) / G.NAME
    return list(G.todo(store, G.pick_sets(sets, known={G.set_of(s) for s in G.read_plan(store)["shards"]}), accept))


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=1800)
def plan_remote(eps: dict, pilot: bool, allow_odd_videos: bool) -> dict:
    _code()
    import galaxea as G
    G.check_plan(eps, whole=not pilot)
    rep = G.write_plan(_root(pilot) / G.NAME, G.make_plan(eps, allow_odd_videos))
    vol.commit()
    return rep


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=32768, timeout=3600)
def finish_remote(pilot: bool, accept: str) -> dict:
    _code()
    import galaxea as G
    rep = G.finish(_root(pilot), whole=not pilot, accept=accept)
    vol.commit()
    return rep


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=600, max_containers=8)
def sheet_remote(k: int, pilot: bool) -> tuple[bytes, list[str], dict]:
    _code()
    import galaxea as G
    store = _root(pilot) / G.NAME
    return *G.sheet(store, k), json.loads(G.review_path(store, k).read_text())


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=600)
def shards_remote(sets: str, pilot: bool) -> list[tuple[int, str]]:
    """(shard, its set) of every packed shard of the sets."""
    _code()
    import galaxea as G
    store = _root(pilot) / G.NAME
    all_ = [(k, G.set_of(s)) for k, s in enumerate(G.read_plan(store)["shards"])]
    names = G.pick_sets(sets, known={s for _, s in all_})
    return [(k, s) for k, s in all_ if s in names and G.packed(store, k)]


def _plan(sets: str, pilot: bool, allow_odd_videos: bool) -> dict:
    if sets and not pilot:
        raise SystemExit("a plan of some sets is a pilot: add --pilot")
    names, eps = names_remote.remote(sets, pilot, False), {}
    for r in fetch.starmap([("plan", n, pilot) for n in names], order_outputs=False):          # a set that fails stops the plan
        eps[r["set"]] = r["episodes"]
        print(f"{r['set']}: {len(r['episodes'])} episodes, {sum(bool(e['left_out']) for e in r['episodes'])} left out, {r['download_gb']} GB", flush=True)
    return plan_remote.remote(eps, pilot, allow_odd_videos)


def _shards(sets: str, pilot: bool, accept: str) -> int:
    """How many sets failed: an error, or an episode or a wrist view that did not decode and that accept does not name."""
    names, bad, ok = names_remote.remote(sets, pilot, True, accept), 0, {x.strip() for x in accept.split(",")}
    print(f"{len(names)} sets to pack, at most {HF_WORKERS} at once", flush=True)
    for r in fetch.starmap([("pack", n, pilot, accept) for n in names], return_exceptions=True, order_outputs=False):
        lost = [] if isinstance(r, Exception) else [x for s in r.get("shards", ()) for x in s.get("lost", ()) if x not in ok]
        bad += isinstance(r, Exception) or bool(lost) or any("error" in s for s in r.get("shards", ()))
        print(f"a set failed: {type(r).__name__} {str(r)[:300]}" if isinstance(r, Exception) else json.dumps(r), flush=True)
        if lost:
            print(f"{r['set']} is not whole, {len(lost)} episodes or their wrist views did not decode: {','.join(lost)}", flush=True)
    print(f"{len(names) - bad} of {len(names)} sets packed", flush=True)
    return bad


def _outside_repo(out: str) -> Path:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from private_out import outside_repo
    return outside_repo(out)


def _sheets(out: str, sets: str, pilot: bool):
    d = _outside_repo(out)                       # the sheets show faces
    d.mkdir(parents=True, exist_ok=True)
    ks = shards_remote.remote(sets, pilot)
    for (k, s), (png, notes, rev) in zip(ks, sheet_remote.starmap([(k, pilot) for k, _ in ks])):
        (d / f"{k:04d}-{s}.png").write_bytes(png)
        (d / f"{k:04d}-{s}.txt").write_text("\n".join(notes) + "\n")
        (d / f"{k:04d}-{s}.json").write_text(json.dumps(rev, indent=1))
    print(f"{len(ks)} sheets in {d}", flush=True)


@app.local_entrypoint()
def plan(sets: str = "", pilot: bool = False, allow_odd_videos: bool = False):
    print(json.dumps(_plan(sets, pilot, allow_odd_videos), indent=1))


@app.local_entrypoint()
def shards(sets: str = "", pilot: bool = False, accept_missing: str = ""):
    if _shards(sets, pilot, accept_missing):
        raise SystemExit("some sets failed: run it again, it packs only what is not whole")


@app.local_entrypoint()
def finish(pilot: bool = False, accept_missing: str = ""):
    print(json.dumps(finish_remote.remote(pilot, accept_missing), indent=1))


@app.local_entrypoint()
def sheets(out: str, sets: str = "", pilot: bool = False):
    _sheets(out, sets, pilot)


@app.local_entrypoint()
def pilot(out: str, sets: str = "", allow_odd_videos: bool = False):
    """Everything on the two pilot sets (or --sets), for a person to look at before the other sets are packed."""
    d = _outside_repo(out)                       # before anything is spent
    print(json.dumps(_plan(sets, True, allow_odd_videos), indent=1), flush=True)
    if _shards("", True, ""):
        raise SystemExit("some sets failed: run `shards --pilot` again, then `finish --pilot` and `sheets --pilot`")
    stats = finish_remote.remote(True, "")
    _sheets(out, "", True)
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
