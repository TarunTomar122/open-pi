"""Pack the two bimanual YAM stores (yam.py) on Modal CPU containers and send them to the Hub.

Run from the repo root with MODAL_ENVIRONMENT set, one source at a time:
  modal run stages/06-v2-data/yam_modal.py::index                               # yam_abc: which episodes have labels
  modal run stages/06-v2-data/yam_modal.py::plan --source yam_abc --hours 55
  modal run stages/06-v2-data/yam_modal.py::extend --cap 5                      # yam_abc: up to 5 h of every task
  modal run stages/06-v2-data/yam_modal.py::shards --source yam_abc --last 0    # a pilot: shard 0 only
  modal run --detach stages/06-v2-data/yam_modal.py::shards --source yam_abc    # the rest (a done shard is skipped)
  modal run stages/06-v2-data/yam_modal.py::finish --source yam_abc             # episodes, info, statistics, idle share
  modal run --detach stages/06-v2-data/yam_modal.py::wrists --source yam_abc    # wrist_left/ and wrist_right/ (also --last 0)
  modal run --detach stages/06-v2-data/yam_modal.py::upload --source yam_abc --readme <card>
Start a detached run with nohup and a log file, never inside a timeout: killing the local client can cancel it.

CPU containers only, each with a timeout; they stop when their work is done. Only the files a shard needs are
downloaded (the top camera and the tables), and each container deletes them after its shard.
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
WORK = f"{DATA}/open-pi-data/derived/yam"        # <source>/stage is repo-shaped: datasets/v2/<source>/...
RAW = "/tmp/raw"
CODE = "/opt/opi/stages/06-v2-data"
CPU, WORKERS = 4.0, 8

app = modal.App("open-pi-yam")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("opi-hf")]
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}))
if modal.is_local():
    image = (image.add_local_dir(HERE, CODE, ignore=_skip)
             .add_local_file(HERE.parent / "00-set-the-table" / "data" / "common.py",
                             "/opt/opi/stages/00-set-the-table/data/common.py"))
CAM = "observation.images.top"


def _code():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def _store(source: str) -> Path:
    return Path(WORK) / source / "stage" / "datasets" / "v2" / source


def _fetch(source: str, names: list[str], threads: int = 8) -> str:
    """Download files of the source's pinned revision under RAW/<source>; returns that folder."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download
    _code()
    from sources import SOURCES
    src, root = SOURCES[source], f"{RAW}/{source}"

    def one(name):
        for attempt in range(6):
            try:
                return hf_hub_download(src.repo, name, repo_type="dataset", revision=src.revision, local_dir=root)
            except Exception as e:                # noqa: BLE001
                print(f"download {name}: {type(e).__name__}, retry {attempt + 1}", flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"could not download {name}")
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, names))
    return root


def _episodes(source: str, wrist: bool = False) -> list[dict]:
    """The LeRobot episode list: episode_index, task, length, data and video file, the video's start time; with
    wrist, also wrist: [(left video, start), (right video, start)]."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    _code()
    from sources import SOURCES
    src = SOURCES[source]
    root = snapshot_download(src.repo, repo_type="dataset", revision=src.revision, local_dir=f"{RAW}/{source}",
                             allow_patterns=["meta/*"])
    c = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index", f"videos/{CAM}/chunk_index",
         f"videos/{CAM}/file_index", f"videos/{CAM}/from_timestamp"]
    if wrist:
        import yam
        cols = [[f"videos/{k}/{x}" for x in ("chunk_index", "file_index", "from_timestamp")] for k in yam.WRIST_KEYS[source]]
        t = pa.concat_tables([pq.read_table(f, columns=c[:1] + sum(cols, [])) for f in sorted(Path(root).glob("meta/episodes/*/*.parquet"))])
        return [dict(episode_index=int(r[c[0]]), wrist=[(f"videos/{k}/chunk-{r[a]:03d}/file-{r[b]:03d}.mp4", float(r[z]))
                                                        for k, (a, b, z) in zip(yam.WRIST_KEYS[source], cols)])
                for r in t.to_pylist()]
    t = pa.concat_tables([pq.read_table(f, columns=c) for f in sorted(Path(root).glob("meta/episodes/*/*.parquet"))])
    return [dict(episode_index=int(r[c[0]]), task=r[c[1]][0] if r[c[1]] else "", length=int(r[c[2]]),
                 data=f"data/chunk-{r[c[3]]:03d}/file-{r[c[4]]:03d}.parquet",
                 video=f"videos/{CAM}/chunk-{r[c[5]]:03d}/file-{r[c[6]]:03d}.mp4", t0=float(r[c[7]]))
            for r in t.sort_by("episode_index").to_pylist()]


@app.function(image=image, secrets=secrets, cpu=2.0, memory=4096, timeout=1200, retries=1, max_containers=12)
def label_files(names: list[str]) -> list[dict]:
    """The subtask labels of ABC-130k's episodes in these data files (language_persistent, the same on every
    row of an episode): episode_index, starts (seconds) and texts, for the episodes that have any."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = []
    for name in names:
        root = _fetch("yam_abc", [name], 1)
        t = pq.read_table(f"{root}/{name}", columns=["episode_index", "language_persistent"])
        ep = t["episode_index"].to_numpy()
        first = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        for e, lab in zip(ep[first].tolist(), t["language_persistent"].take(pa.array(first)).to_pylist()):
            lab = [x for x in lab or [] if x["style"] == "subtask" and x["content"]]
            if lab:
                out.append(dict(episode_index=int(e), starts=[float(x["timestamp"]) for x in lab],
                                texts=[x["content"] for x in lab]))
        os.remove(f"{root}/{name}")
    return out


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=1.0, memory=4096, timeout=2400)
def index_remote() -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    files = sorted({e["data"] for e in _episodes("yam_abc")})
    rows = [r for part in label_files.map([files[i::60] for i in range(60)]) for r in part]
    rows.sort(key=lambda r: r["episode_index"])
    Path(WORK, "yam_abc").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), f"{WORK}/yam_abc/labels.parquet", compression="zstd")
    vol.commit()
    return dict(files=len(files), labelled=len(rows))


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=1.0, memory=8192, timeout=1200)
def plan_remote(source: str, hours: float) -> dict:
    """Pick the episodes (yam.py) and write meta/plan.json, in pack_v2's form."""
    import pyarrow.parquet as pq
    _code()
    import pack_v2
    import yam
    from common import atomic_write_json
    from sources import SOURCES
    src, eps = SOURCES[source], _episodes(source)
    total = len(eps)
    if source == "yam_abc":
        lab = {r["episode_index"]: r for r in pq.read_table(f"{WORK}/yam_abc/labels.parquet").to_pylist()}
        eps = [e for e in eps if e["episode_index"] in lab]
        for e in eps:
            r = lab[e["episode_index"]]
            rows, names, skip = yam.segments(r["starts"], r["texts"], e["length"])
            e.update(instructions=yam.instructions(source, e["task"]), task=yam.task_text(source, e["task"]), skip_rows=skip,
                     extra=dict(subtask_rows=rows, subtasks=names, skip_rows=skip))
        picked = yam.pick_abc(eps, hours)
    else:
        a = pq.read_table(f"{RAW}/{source}/meta/tasks_annotated.parquet", columns=["episode_index", "task"]).to_pylist()
        ann = {int(r["episode_index"]): r["task"] for r in a}
        for e in eps:
            e["instructions"] = yam.instructions(source, e["task"], ann.get(e["episode_index"]))
        picked = yam.pick_files(eps, hours)
    units = yam.make_units(src, picked, f"{RAW}/{source}")
    shards = _cut(units)
    rep = dict(source_episodes=total, candidates=len(eps), episodes=len(units), rows=sum(u["n_rows"] for u in units),
               hours=round(sum(u["length"] for u in units) / yam.FPS / 3600, 2), tasks=len({u["instructions"][0] for u in units}),
               phrasings=len({t for u in units for t in u["instructions"]}),
               videos=len({u["video"] for u in units}), shards=len(shards))
    if source == "yam_abc":
        rep["mistake_rows"] = sum(b - a for u in units for a, b in zip(u["extra"]["skip_rows"][::2], u["extra"]["skip_rows"][1::2]))
    out = _store(source)
    if list((out / "reports").glob("shard-*.json")):
        raise SystemExit(f"{source} has packed shards: remove its stage to plan again")
    atomic_write_json(out / "meta" / "plan.json", dict(format=pack_v2.FORMAT, source=source, repo=src.repo, revision=src.revision,
                                                       max_episodes=None, episodes=len(units), report=rep, shards=shards))
    vol.commit()
    return rep


def _cut(units: list[dict]) -> list[list[dict]]:
    """Shards of about pack_v2.SHARD_FRAMES rows, in order."""
    import pack_v2
    shards, cur, n = [], [], 0
    for u in units:
        cur.append(u)
        n += u["n_rows"]
        if n >= pack_v2.SHARD_FRAMES:
            shards.append(cur)
            cur, n = [], 0
    return shards + [cur] if cur else shards


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=1.0, memory=16384, timeout=1800)
def extend_remote(cap: float) -> dict:
    """yam_abc: grow the plan to `cap` hours per task (yam.pick_cap). The packed shards and their episode numbers
    stay; new episodes go into new shards."""
    import collections

    import pyarrow.parquet as pq
    _code()
    import yam
    from common import atomic_write_json
    from sources import SOURCES
    source = "yam_abc"
    src, path = SOURCES[source], _store(source) / "meta" / "plan.json"
    plan = json.load(open(path))
    if plan["report"].get("cap_hours"):
        raise SystemExit("the plan was extended before")
    old = [u for s in plan["shards"] for u in s]
    for u in old:
        u["extra"]["has_subtasks"] = True
    eps = _episodes(source)
    task = {e["episode_index"]: yam.task_text(source, e["task"]) for e in eps}
    hours = lambda n: n / yam.FPS / 3600
    have = collections.Counter()
    for u in old:
        if u["instructions"][0] != task[u["src_episode"]]:
            raise SystemExit(f"packed episode {u['episode']}: its task text changed")
        have[task[u["src_episode"]]] += hours(u["length"])
    over = {t: round(h, 2) for t, h in have.items() if h > cap}
    if over:
        raise SystemExit(f"tasks already over the cap: {over}")
    lab = {r["episode_index"]: r for r in pq.read_table(f"{WORK}/yam_abc/labels.parquet").to_pylist()}
    done, rest = {u["src_episode"] for u in old}, []
    for e in eps:
        if e["episode_index"] in done:
            continue
        r = lab.get(e["episode_index"])
        rows, names, skip = yam.segments(r["starts"], r["texts"], e["length"]) if r else ([], [], [])
        rest.append(dict(e, task=task[e["episode_index"]], instructions=yam.instructions(source, e["task"]), labelled=bool(r),
                         skip_rows=skip, extra=dict(subtask_rows=rows, subtasks=names, skip_rows=skip, has_subtasks=bool(r))))
    new = yam.make_units(src, yam.pick_cap(rest, have, cap), f"{RAW}/{source}")
    for i, u in enumerate(new):
        u["episode"] = len(old) + i
    plan["shards"] += _cut(new)
    units = old + new
    per = collections.Counter()
    for u in units:
        per[u["instructions"][0]] += hours(u["length"])
    lb = [u for u in units if u["extra"]["has_subtasks"]]
    cut = lambda u: sum(b - a for a, b in zip(u["extra"]["skip_rows"][::2], u["extra"]["skip_rows"][1::2]))
    rep = dict(cap_hours=cap, source_episodes=len(eps), episodes=len(units), rows=sum(u["n_rows"] for u in units),
               hours=round(sum(per.values()), 1), labelled_episodes=len(lb), labelled_hours=round(hours(sum(u["length"] for u in lb)), 1),
               mistake_rows=sum(map(cut, units)), tasks=len(per), tasks_at_cap=sum(h > cap - 0.2 for h in per.values()),
               max_task_hours=round(max(per.values()), 2), kept_shards=len(plan["shards"]) - len(_cut(new)),
               shards=len(plan["shards"]), new_videos=len({u["video"] for u in new}))
    plan.update(episodes=len(units), report=rep)
    atomic_write_json(path, plan)
    vol.commit()
    return rep


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=12288, timeout=3000, retries=1,
              max_containers=8)          # more run into the Hub's request limit
def shard(source: str, k: int) -> dict:
    _code()
    import pack_v2
    import yam
    from sources import SOURCES
    t0, out = time.time(), _store(source)
    units = json.load(open(out / "meta" / "plan.json"))["shards"][k]
    if pack_v2.shard_paths(out, k)[2].exists():
        return dict(shard=k, skipped=True)
    names = sorted({u["data"] for u in units} | {u["video"] for u in units})
    root = _fetch(source, names)
    t_dl = time.time() - t0
    gb = sum(os.path.getsize(f"{root}/{n}") for n in names) / 1e9
    rep = pack_v2.pack_shard(SOURCES[source], out, k, units, WORKERS, packer=yam.pack_episode)
    vol.commit()
    shutil.rmtree(root, ignore_errors=True)
    r = dict(shard=k, episodes=rep["episodes"], frames=rep["frames"], kb=rep["kb_per_frame"], bad=len(rep["bad_episodes"]),
             errors=rep["bad_episodes"][:3], short=rep["short_videos"], download_gb=round(gb, 1), download_s=round(t_dl),
             seconds=round(time.time() - t0))
    print(json.dumps(r), flush=True)
    return r


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=1.0, memory=8192, timeout=1200)
def wrist_plan_remote(source: str) -> int:
    """The two wrist videos of every packed episode, in <source>/wrist_plan.json (beside the stage, not uploaded)."""
    _code()
    import yam                                    # puts common.py on the path
    from common import atomic_write_json
    by = {e["episode_index"]: e["wrist"] for e in _episodes(source, wrist=True)}
    units = [u for s in json.load(open(_store(source) / "meta" / "plan.json"))["shards"] for u in s]
    atomic_write_json(Path(WORK) / source / "wrist_plan.json", {str(u["episode"]): by[u["src_episode"]] for u in units})
    vol.commit()
    return len(units)


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=16384, timeout=3600, retries=1,
              max_containers=5)          # more run into the Hub's request limit
def wrist_shard(source: str, k: int) -> dict:
    _code()
    import wrist_pair
    import yam
    t0, out = time.time(), _store(source)
    if wrist_pair.done(out, k):                      # the old stitched wrist/ (reports/wrist-shard-*.json) does not count
        return dict(shard=k, skipped=True)
    plan = json.load(open(Path(WORK) / source / "wrist_plan.json"))
    units = [dict(u, wrist=plan[str(u["episode"])]) for u in json.load(open(out / "meta" / "plan.json"))["shards"][k]]
    names = sorted({v for u in units for v, _ in u["wrist"]})
    root = _fetch(source, names)
    t_dl = time.time() - t0
    rep = yam.pack_wrist_shard(source, out, k, units, WORKERS)
    vol.commit()
    shutil.rmtree(root, ignore_errors=True)
    r = {**rep, "download_s": round(t_dl), "seconds": round(time.time() - t0)}
    print(json.dumps(r), flush=True)
    return r


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=3600)
def wrist_finish_remote(source: str) -> dict:
    _code()
    import yam
    info = yam.wrist_info(source, _store(source))
    vol.commit()
    return info


@app.function(image=image, volumes={DATA: vol}, timeout=300)
def n_shards(source: str) -> int:
    return len(json.load(open(_store(source) / "meta" / "plan.json"))["shards"])


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=65536, timeout=3600)
def finish_remote(source: str) -> dict:
    """episodes.parquet and info.json (pack_v2.finalize), stats.json, and what the loader would leave out."""
    _code()
    import pack_v2
    import stats_v2
    from load_options import LoadOptions
    from sources import SOURCES
    from v2_frames import V2Frames
    out = _store(source)
    plan = json.load(open(out / "meta" / "plan.json"))
    info = pack_v2.finalize(SOURCES[source], out, plan)
    info.update(plan_report=plan["report"], units="joints in degrees, grippers 0 ... 100 (100 = open); left arm 0-6, right arm 7-13")
    pack_v2.atomic_write_json(out / "meta" / "info.json", info)
    st = stats_v2.build(out)
    fr = V2Frames(source, "train", root=out.parent, options=LoadOptions())
    import collections

    import filter_v2
    lists = filter_v2.run_source(out, 4)              # what the quality filter would drop, by reason
    quality = collections.Counter(r for x in lists for r in x["reasons"])
    quality["any"] = sum(bool(x["reasons"]) for x in lists)
    still, cut = fr.still_chunks(), fr.sample_rows is not None and len(fr.sample_rows) or len(fr)
    vol.commit()
    return dict(episodes=info["episodes"], rows=info["frames"], jpeg_gb=info["jpeg_gb"], bad=info["bad_episodes"],
                blank=info["frames_std_below_2"], short=info["short_videos"], train_rows=len(fr), idle=round(float(still.mean()), 4),
                rows_outside_mistakes=round(cut / len(fr), 4),
                quality_filter=dict(quality), inside=st["inside_share"])


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=2.0, memory=4096, timeout=8 * 3600)
def upload_remote(source: str, repo: str, readme: str, batch_gb: float = 10.0) -> dict:
    """The store to a public dataset repository, in commits of about batch_gb; a rerun sends what is missing."""
    from huggingface_hub import HfApi, create_repo
    api = HfApi()
    repo = f"{api.whoami()['name']}/{repo}"
    stage = Path(WORK) / source / "stage"
    (stage / "README.md").write_text(readme)
    size = {p.relative_to(stage).as_posix(): p.stat().st_size for p in stage.rglob("*")
            if p.is_file() and ".tmp" not in p.name and p.name != "plan.json"}
    create_repo(repo, repo_type="dataset", private=False, exist_ok=True)

    def missing():
        have = {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True) if hasattr(e, "size")}
        return [f for f in sorted(size) if have.get(f) != size[f]]
    todo = missing()
    todo += [f for f in size if f not in todo and (f == "README.md" or "/meta/" in f)]      # may change at the same size
    batches, cur, n = [], [], 0
    for f in todo:
        cur.append(f)
        n += size[f]
        if n >= batch_gb * 1e9:
            batches.append(cur)
            cur, n = [], 0
    if cur:
        batches.append(cur)
    for i, b in enumerate(batches):
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=stage, allow_patterns=b,
                          commit_message=f"Sync {len(b)} files ({i + 1}/{len(batches)})")
        print(f"batch {i + 1} of {len(batches)}: {len(b)} files", flush=True)
    left = missing()
    return dict(repo=repo, files=len(size), sent=len(todo), missing=left[:5], n_missing=len(left),
                gb=round(sum(size.values()) / 1e9, 2), private=api.repo_info(repo, repo_type="dataset").private)


@app.local_entrypoint()
def index():
    print(json.dumps(index_remote.remote(), indent=1))


@app.local_entrypoint()
def plan(source: str, hours: float = 55.0):
    print(json.dumps(plan_remote.remote(source, hours), indent=1))


@app.local_entrypoint()
def extend(cap: float = 5.0):
    print(json.dumps(extend_remote.remote(cap), indent=1))


@app.local_entrypoint()
def shards(source: str, first: int = 0, last: int = -1):
    n = n_shards.remote(source)
    ks = list(range(first, n if last < 0 else last + 1))
    bad = 0
    for r in shard.starmap([(source, k) for k in ks], return_exceptions=True):
        if isinstance(r, Exception):
            bad += 1
            print("shard failed:", type(r).__name__, str(r)[:300], flush=True)
        else:
            print(json.dumps(r), flush=True)
    print(f"{source}: {len(ks) - bad} of {len(ks)} shards done", flush=True)


@app.local_entrypoint()
def wrists(source: str, first: int = 0, last: int = -1):
    if first == 0:
        print("episodes with wrist videos:", wrist_plan_remote.remote(source), flush=True)
    n = n_shards.remote(source)
    ks = list(range(first, n if last < 0 else last + 1))
    bad = 0
    for r in wrist_shard.starmap([(source, k) for k in ks], return_exceptions=True):
        if isinstance(r, Exception):
            bad += 1
            print("wrist shard failed:", type(r).__name__, str(r)[:300], flush=True)
        else:
            print(json.dumps(r), flush=True)
    print(f"{source}: {len(ks) - bad} of {len(ks)} wrist shards done", flush=True)
    if last < 0 and not bad:
        print(json.dumps(wrist_finish_remote.remote(source), indent=1))


@app.local_entrypoint()
def finish(source: str):
    print(json.dumps(finish_remote.remote(source), indent=1))


@app.local_entrypoint()
def upload(source: str, readme: str):
    print(json.dumps(upload_remote.remote(source, "open-pi-v2-" + source.replace("_", "-"), open(readme).read()), indent=1))
