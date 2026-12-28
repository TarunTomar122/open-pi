"""Pack HABIT (habit.py) on Modal CPU containers, onto the private volume only.

Run from the repo root with MODAL_ENVIRONMENT set. First the pilot, two small scenarios into a store of its own:
  modal run stages/06-v2-data/habit_modal.py::pilot --out <folder>             # plan, pack, finish; sheets and stats.json here
Look at the sheets and the numbers. Then every scenario:
  modal run stages/06-v2-data/habit_modal.py::plan                             # 8,240 episodes and 2,238,408 rows, or it stops
  modal run --detach stages/06-v2-data/habit_modal.py::shards                  # --sets S5780,S6754 for some; a done shard is skipped
  modal run stages/06-v2-data/habit_modal.py::finish                           # episodes, statistics, wrist, and info.json last
  modal run stages/06-v2-data/habit_modal.py::sheets --out <folder>            # one sheet for each of the 49 scenarios, and index.csv
  modal run stages/06-v2-data/habit_modal.py::screen --out <folder>            # dry run of filter_v2.py with the steps the person did
--pilot on any of them means the pilot's store. A plan of some scenarios is always a pilot, so the real store never holds a part that
looks like the whole. Start a detached run with nohup and a log file.

LOOK AT ALL 49 SHEETS before HABIT gets a share of any mix: we wrote every task text, and only 11 were held against video. To repair one, change
TASKS or STEPS in habit.py and run `finish` again; nothing is packed again. Then set the scenario's `checked` in habit_scenarios.csv to 1.

An episode or a wrist view that does not decode makes its shard a failed one: run `shards` again and it is packed again. `finish` stops
while one is missing. After a person has looked, --accept-missing <scenario>/<episode>,... on shards and finish goes without it.
--out must be outside every git repository: the sheets show faces.

Private, although the licence is CC BY 4.0: some faces in the wrist views are not blurred. Nothing here uploads, and sources.py marks it
redistribute=False.

The Hub: 119 GB in about 33,000 small files, so the number of requests is the limit. `fetch` is the only function that has the token, and at most
HF_WORKERS containers of it exist in a run, each one reading one file at a time. OPI_HABIT_DOWNLOADS=1, 2 or 3 makes it fewer. A busy Hub (429) is waited
out. Two runs do not share that limit: NEVER start two, and none beside another packer that downloads from the Hub.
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
WORK = f"{DATA}/open-pi-data/derived/bimanual"   # habit/stage/datasets/v2/habit, and habit-pilot/stage/...
RAW = "/tmp/raw"
CODE = "/opt/opi/stages/06-v2-data"
CPU, WORKERS = 4.0, 8
HF_WORKERS = int(os.environ.get("OPI_HABIT_DOWNLOADS", "4"))      # downloads at once: more and the Hub slows the account down
if not 1 <= HF_WORKERS <= 4:
    raise ValueError(f"OPI_HABIT_DOWNLOADS={HF_WORKERS}: at least 1 and at most 4 downloads at once")

app = modal.App("open-pi-habit")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("opi-hf")]
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "requests==2.32.5")
         .env({"PYTHONUNBUFFERED": "1"}))
if modal.is_local():
    image = (image.add_local_dir(HERE, CODE, ignore=_skip)
             .add_local_file(HERE.parent / "00-set-the-table" / "data" / "common.py",
                             "/opt/opi/stages/00-set-the-table/data/common.py"))
    for f in ("02-base-vla/fast_record.py", "02-base-vla/wrong_text.py", "00-set-the-table/data/fd_lru.py",   # what v2_frames
              "00-set-the-table/data/loader.py", "00-set-the-table/data/latents.py"):                    # imports, for finish
        image = image.add_local_file(HERE.parent / f, f"/opt/opi/stages/{f}")


def _code():
    """On every call: a warm container keeps the volume as it was at its last job, so read what other containers committed. Modal reloads a volume
    only where it is mounted and none of its files is open, so every function here mounts it."""
    vol.reload()
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def _root(pilot: bool) -> Path:
    return Path(WORK) / ("habit-pilot" if pilot else "habit") / "stage" / "datasets" / "v2"


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=16384, timeout=3 * 3600, retries=1,
              max_containers=HF_WORKERS)
def fetch(job: str, k: int, pilot: bool, sets: str = "", accept: str = "") -> dict:
    """job "plan": the source's lists (three files), read by the rules into the store's plan. job "pack": shard k: its tables, their check, the
    videos of the episodes that stay, then the packing. What does not decode is returned, not raised: Modal's retry would download the
    whole shard again at once."""
    _code()
    import habit as H
    from bimanual_modal import _save
    store, root, t0, size = _root(pilot) / H.NAME, f"{RAW}/{job}-{k}", time.time(), 0

    def download(names) -> int:                  # one after the other: this container is one download
        for n in names:
            _save(H.NAME, n, root)
        return sum(os.path.getsize(f"{root}/{n}") for n in names)
    try:
        if job == "plan":
            download(H.META)
            rep = H.plan(store, Path(root), H.pick_sets(sets, pilot), whole=not pilot)
            vol.commit()
            return rep
        plan = H.G.read_plan(store)
        if k not in H.todo(store, None, accept):
            return dict(shard=k, skipped=True)
        size += download(H.files(plan, k, "table"))
        H.check(store, Path(root), k)
        size += download(H.files(plan, k, "video", store))
        dl = round(time.time() - t0)
        try:
            out = H.pack(store, Path(root), k, WORKERS)
        except ValueError as e:                  # no picture of the shard, or of one camera in it, decodes
            out = dict(shard=k, scenario=H.G.set_of(plan["shards"][k]), error=str(e)[:500])
        vol.commit()
        return dict(out, download_gb=round(size / 1e9, 2), download_s=dl)
    finally:
        shutil.rmtree(root, ignore_errors=True)


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=600)
def names_remote(what: str, sets: str, pilot: bool, accept: str = "") -> list:
    """what "shards": the shards of --sets that are not done, largest first. "sheets": the scenarios to draw; it stops when one has nothing packed."""
    _code()
    import habit as H
    store, names = _root(pilot) / H.NAME, H.pick_sets(sets)
    return H.todo(store, names, accept) if what == "shards" else H.shown(store, names)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=32768, timeout=3600)
def finish_remote(pilot: bool, accept: str) -> dict:
    _code()
    import habit as H
    rep = H.finish(_root(pilot), whole=not pilot, accept=accept)
    vol.commit()
    return rep


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=900, max_containers=8)
def sheet_remote(scenario: str, pilot: bool) -> tuple[bytes, list[str]]:
    _code()
    import habit as H
    return H.sheet(_root(pilot) / H.NAME, scenario)


@app.function(image=image, volumes={DATA: vol}, cpu=8.0, memory=32768, timeout=3600)
def screen_remote(pilot: bool) -> dict:
    """filter_v2.py on the store, its list made in this container's own /tmp: the volume is only read. {file name: text}"""
    _code()
    import csv
    import io
    import filter_v2 as F
    import human_steps as P
    rows = F.run_source(_root(pilot) / "habit", WORKERS)
    F.write_lists(Path("/tmp/lists"), "habit", rows)
    table, _ = F.summarise({"habit": rows})
    lines, text = P.table(rows), io.StringIO()
    w = csv.DictWriter(text, list(lines[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(lines)
    every, gone = sum(x["rows"] for x in lines), sum(x["rows_dropped"] for x in lines)
    hours = lambda n: round(n / 5 / 3600, 2)
    person = dict(steps=sum(x["steps"] for x in lines), human_steps=sum(x["human_steps"] for x in lines), open_moved=sum(x["open_moved"] for x in lines),
                  episodes_dropped=sum(x["episodes_dropped"] for x in lines), hours=hours(every), hours_dropped=hours(gone), hours_left=hours(every - gone))
    return {"habit.csv": Path("/tmp/lists/habit.csv").read_text(), "scenarios.csv": text.getvalue(), "summary.txt": table + "\n" + json.dumps(person) + "\n"}


def _plan(sets: str, pilot: bool) -> dict:
    if sets and not pilot:
        raise SystemExit("a plan of some scenarios is a pilot: add --pilot")
    return fetch.remote("plan", 0, pilot, sets)


def _shards(sets: str, pilot: bool, accept: str) -> int:
    """How many shards failed: an error, or an episode or a wrist view that did not decode and that accept does not name."""
    ks, bad, ok = names_remote.remote("shards", sets, pilot, accept), 0, {x.strip() for x in accept.split(",")}
    print(f"{len(ks)} shards to pack, at most {HF_WORKERS} at once", flush=True)
    for r in fetch.starmap([("pack", k, pilot, "", accept) for k in ks], return_exceptions=True, order_outputs=False):
        lost = [] if isinstance(r, Exception) else [x for x in r.get("lost", ()) if x not in ok]
        bad += isinstance(r, Exception) or bool(lost) or "error" in r
        print(f"a shard failed: {type(r).__name__} {str(r)[:300]}" if isinstance(r, Exception) else json.dumps(r), flush=True)
        if lost:
            print(f"shard {r['shard']} is not whole, {len(lost)} episodes or their wrist views did not decode: {','.join(lost)}", flush=True)
    print(f"{len(ks) - bad} of {len(ks)} shards packed", flush=True)
    return bad


def _outside_repo(out: str) -> Path:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from private_out import outside_repo
    return outside_repo(out)


def _sheets(out: str, sets: str, pilot: bool):
    d = _outside_repo(out)                       # the sheets show faces
    names = names_remote.remote("sheets", sets, pilot)
    d.mkdir(parents=True, exist_ok=True)
    for s, (jpeg, notes) in zip(names, sheet_remote.starmap([(s, pilot) for s in names])):
        (d / f"{s}.jpg").write_bytes(jpeg)
        (d / f"{s}.txt").write_text("\n".join(notes) + "\n")
    (d / "index.csv").write_text(index_remote.remote(names))
    print(f"{len(names)} sheets in {d}; index.csv has a line for each, with a column to fill in", flush=True)


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=2048, timeout=300)
def index_remote(names: list[str]) -> str:
    _code()                                      # here and not on the machine that starts the job: that one has no numpy
    import habit as H
    return H.sheet_index(names)


@app.local_entrypoint()
def plan(sets: str = "", pilot: bool = False):
    print(json.dumps(_plan(sets, pilot), indent=1))


@app.local_entrypoint()
def shards(sets: str = "", pilot: bool = False, accept_missing: str = ""):
    if _shards(sets, pilot, accept_missing):
        raise SystemExit("some shards failed: run it again, it packs only what is not whole")


@app.local_entrypoint()
def finish(pilot: bool = False, accept_missing: str = ""):
    print(json.dumps(finish_remote.remote(pilot, accept_missing), indent=1))


@app.local_entrypoint()
def sheets(out: str, sets: str = "", pilot: bool = False):
    _sheets(out, sets, pilot)


@app.local_entrypoint()
def screen(out: str, pilot: bool = False):
    """A dry run: habit.csv (the filter list as filter_v2.py would write it), scenarios.csv and summary.txt, in --out only."""
    d = _outside_repo(out)
    d.mkdir(parents=True, exist_ok=True)
    for name, text in screen_remote.remote(pilot).items():
        (d / name).write_text(text)
    print((d / "summary.txt").read_text(), flush=True)


@app.local_entrypoint()
def pilot(out: str, sets: str = ""):
    """Everything on the two pilot scenarios (or --sets), for a person to look at before the others are packed."""
    d = _outside_repo(out)                       # before anything is spent
    print(json.dumps(_plan(sets, True), indent=1), flush=True)
    if _shards("", True, ""):
        raise SystemExit("some shards failed: run `shards --pilot` again, then `finish --pilot` and `sheets --pilot`")
    stats = finish_remote.remote(True, "")
    _sheets(out, "", True)
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
