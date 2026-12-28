"""Pack the FineART and AgiBot World stores (bimanual.py) on Modal CPU containers and send them to the Hub.

Run from the repo root with MODAL_ENVIRONMENT set:
  modal run stages/06-v2-data/bimanual_modal.py::index                            # agibot: every task's tables, measured
  modal run stages/06-v2-data/bimanual_modal.py::labels                           # fineart: subtasks, tables checked
  modal run stages/06-v2-data/bimanual_modal.py::plan --source fineart
  modal run stages/06-v2-data/bimanual_modal.py::shards --source fineart --only 0 # a pilot
  modal run stages/06-v2-data/bimanual_modal.py::sheet --source fineart --k 0 --out sheet.png
  modal run --detach stages/06-v2-data/bimanual_modal.py::shards --source fineart # the rest (a done shard is skipped)
  modal run stages/06-v2-data/bimanual_modal.py::finish --source fineart          # episodes, info, statistics, wrist
  modal run --detach stages/06-v2-data/bimanual_modal.py::wrists --source fineart # a packed store's wrist_left/ and wrist_right/ alone
  modal run --detach stages/06-v2-data/bimanual_modal.py::upload --source fineart --readme <card>
Start a detached run with nohup and a log file, never inside a timeout.

CPU containers only, each with a timeout. A fineart shard downloads its episodes' own files; an agibot job reads a
task's whole archive as a stream (it cannot be read from the middle) and keeps only the videos it needs. Main
frames and wrist sidecar are packed in one go, so nothing is downloaded twice.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = "/data"
WORK = f"{DATA}/open-pi-data/derived/bimanual"   # <source>/stage is repo-shaped: datasets/v2/<source>/...
RAW = "/tmp/raw"
CODE = "/opt/opi/stages/06-v2-data"
CPU, WORKERS = 4.0, 8

app = modal.App("open-pi-bimanual")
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


def _code():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def _store(source: str) -> Path:
    return Path(WORK) / source / "stage" / "datasets" / "v2" / source


def _get(repo: str, revision: str, name: str, start: int = 0):
    """One streaming GET of a dataset file from byte `start`. The account's request quota is shared with other
    jobs: a 429 waits until the quota's window ends, and so does a window that is nearly used up."""
    import requests
    from urllib.parse import urljoin, urlparse
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
    for attempt in range(40):
        try:
            r = requests.get(url, headers={"Authorization": f"Bearer {tok}"}, allow_redirects=False, timeout=60)
            quota = dict(x.split("=") for x in r.headers.get("ratelimit", "").split(";")[1:] if "=" in x)
            if r.status_code == 429:
                time.sleep(int(quota.get("t", 60)) + 5 + os.getpid() % 20)
                continue
            r.raise_for_status()
            if int(quota.get("r", 5000)) < 500:
                time.sleep(min(300, int(quota.get("t", 0))) / 4)
            if r.is_redirect:
                h = {"Range": f"bytes={start}-"} if start else {}
                loc = urljoin(url, r.headers["location"])      # small files redirect to a path on the Hub itself
                if urlparse(loc).netloc == urlparse(url).netloc:
                    h["Authorization"] = f"Bearer {tok}"
                r = requests.get(loc, headers=h, stream=True, timeout=120)
                r.raise_for_status()
                if start and r.status_code != 206:
                    raise OSError("no byte ranges")
            elif start:
                raise OSError("no byte ranges")
            return r
        except (requests.RequestException, OSError) as e:
            print(f"GET {name}: {type(e).__name__}, retry {attempt + 1}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"could not download {name}")


class Parts(io.RawIOBase):
    """The bytes of files read one after the other; a broken connection resumes where it stopped."""

    def __init__(self, repo, revision, parts):
        self.repo, self.revision, self.parts = repo, revision, list(parts)      # [(name, size)]
        self.k = self.pos = self.total = 0
        self.it, self.buf = None, b""

    def readable(self):
        return True

    def readinto(self, b):
        fails = 0
        while not self.buf:
            if self.k >= len(self.parts):
                return 0
            name, size = self.parts[self.k]
            if self.pos >= size:
                self.k, self.pos, self.it = self.k + 1, 0, None
                continue
            try:
                if self.it is None:
                    self.it = _get(self.repo, self.revision, name, self.pos).iter_content(1 << 22)
                self.buf = next(self.it)
            except Exception as e:                    # noqa: BLE001
                fails += 1
                self.it = None
                if fails > 20:
                    raise
                print(f"{name} at {self.pos}: {type(e).__name__}, resuming", flush=True)
                time.sleep(5)
                continue
            self.pos += len(self.buf)
            self.total += len(self.buf)
        n = min(len(b), len(self.buf))
        b[:n] = self.buf[:n]
        self.buf = self.buf[n:]
        return n


def _members(streams: list, task: str):
    """(tar, member, its path under the task's folder) of a task's archives, in order. A large task comes in parts,
    each a whole tar.gz of its own, so each is opened by itself."""
    for s in streams:
        with tarfile.open(fileobj=io.BufferedReader(s, 1 << 22), mode="r|gz", bufsize=1 << 22) as tar:
            for m in tar:
                if m.isfile():
                    yield tar, m, m.name.split(f"/{task}/", 1)[-1]


def _archives() -> dict[str, list]:
    """{task id: [(file, size), ...]} of the AgiBot copy, one tar.gz per task, the large ones in parts."""
    from huggingface_hub import HfApi
    _code()
    from bimanual import AGIBOT_REPO, AGIBOT_REVISION
    out: dict[str, list] = {}
    for e in HfApi().list_repo_tree(AGIBOT_REPO, repo_type="dataset", revision=AGIBOT_REVISION):
        if e.path.endswith(".tar.gz"):
            out.setdefault(e.path.split(".")[0], []).append((e.path, e.size))
    return {t: sorted(v) for t, v in sorted(out.items())}


# ---------- agibot: measure every task's tables ----------
@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=1.0, memory=8192, timeout=1800, retries=1,
              max_containers=24)
def index_task(task: str, parts: list) -> dict:
    """Read a task's archive up to its first video (tables and meta come first) and measure every episode."""
    _code()
    import bimanual
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = Path(WORK) / "agibot" / "index" / f"{task}.parquet"
    if out.exists():
        return dict(task=task, skipped=True)
    t0, stream = time.time(), Parts(bimanual.AGIBOT_REPO, bimanual.AGIBOT_REVISION, parts[:1])
    tables, meta = [], {}
    for tar, m, name in _members([stream], task):
        if name.startswith("videos/"):
            break
        data = tar.extractfile(m).read()
        if name.startswith("data/"):
            tables.append(pq.read_table(io.BytesIO(data), columns=bimanual.AGIBOT_INDEX_COLUMNS))
        else:
            meta[name] = data
    rows, summary = bimanual.agibot_index(task, tables, meta)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out, compression="zstd")
    vol.commit()
    return dict(summary, read_gb=round(stream.total / 1e9, 2), seconds=round(time.time() - t0))


@app.local_entrypoint()
def index(only: str = ""):
    arch = archives_remote.remote()
    todo = [(t, p) for t, p in arch.items() if not only or t in only.split(",")]
    res = []
    for r in index_task.starmap(todo, return_exceptions=True):
        print(json.dumps(r) if isinstance(r, dict) else f"failed: {type(r).__name__} {str(r)[:300]}", flush=True)
        res.append(r)
    print(f"{sum(isinstance(r, dict) for r in res)} of {len(todo)} tasks indexed", flush=True)


@app.function(image=image, secrets=secrets, cpu=0.5, memory=1024, timeout=300)
def archives_remote() -> dict:
    return _archives()


# ---------- fineart: labels, and a check of every table ----------
FINEART_CAMS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")


def _save(source: str, name: str, root: str) -> str:
    path = Path(root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    from sources import SOURCES
    src = SOURCES[source]
    for attempt in range(5):
        r = _get(src.repo, src.revision, name)
        want, n = int(r.headers.get("content-length", -1)), 0
        try:
            with open(path, "wb") as f:
                for b in r.iter_content(1 << 20):
                    n += f.write(b)
            if want < 0 or n == want:
                return str(path)
        except Exception as e:                        # noqa: BLE001
            print(f"{name}: {type(e).__name__}, again", flush=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {name}")


@app.function(image=image, secrets=secrets, cpu=1.0, memory=8192, timeout=900, retries=1, max_containers=15)
def label_file(name: str) -> list[dict]:
    """Per episode of one data file: its subtask labels, and what its numbers look like."""
    _code()
    import numpy as np
    import pyarrow.parquet as pq
    from lerobot_io import column
    t = pq.read_table(_save("fineart", name, RAW), columns=["episode_index", "frame_index", "observation.state", "action", "language_persistent"])
    ep, S, A = t["episode_index"].to_numpy(), column(t, "observation.state").astype(float), column(t, "action").astype(float)
    cuts, out = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1, len(ep)], []
    for a, b in zip(cuts[:-1].tolist(), cuts[1:].tolist()):
        lab = [x for x in t["language_persistent"][a].as_py() or [] if x["style"] == "subtask" and x["content"]]
        s, x = S[a:b], A[a:b]
        arm = s[:, np.arange(14) % 7 < 6]
        speed = np.abs(np.diff(arm[::6], axis=0)).sum(1)          # radians, all joints, in 6 rows
        out.append(dict(episode_index=int(ep[a]), rows=b - a, end_gap=float(np.abs(arm[-1] - arm[0]).max()),
                        end_motion=float(np.abs(arm[-60:] - arm[-1]).max()), speed=float(speed.mean()) if len(speed) else 0.0, starts=[float(v["timestamp"]) for v in lab], texts=[v["content"] for v in lab],
                        next_state=float(np.abs(x[:-1] - s[1:]).max()) if b - a > 1 else 0.0, finite=bool(np.isfinite(s).all() and np.isfinite(x).all()),
                        low=s.min(0).tolist(), high=s.max(0).tolist(), step=np.abs(np.diff(s, axis=0)).max(0).tolist() if b - a > 1 else [0.0] * 14))
    os.remove(f"{RAW}/{name}")
    return out


def _fineart_episodes() -> list[dict]:
    import pyarrow.parquet as pq
    cols = [f"videos/{c}/{x}" for c in FINEART_CAMS for x in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    t = pq.read_table(_save("fineart", "meta/episodes/chunk-000/file-000.parquet", RAW),
                      columns=["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"] + cols)
    import bimanual as B
    out = []
    for r in t.to_pylist():
        v = [(f"videos/{c}/chunk-{r[f'videos/{c}/chunk_index']:03d}/file-{r[f'videos/{c}/file_index']:03d}.mp4",
              float(r[f"videos/{c}/from_timestamp"])) for c in FINEART_CAMS]
        cam = f"videos/{FINEART_CAMS[0]}/"
        fps = r["length"] / (r[cam + "to_timestamp"] - r[cam + "from_timestamp"])
        out.append(dict(episode_index=int(r["episode_index"]), fps=B.fineart_fps(fps), task=r["tasks"][0] if r["tasks"] else "", length=int(r["length"]),
                        data=f"data/chunk-{r['data/chunk_index']:03d}/file-{r['data/file_index']:03d}.parquet",
                        video=v[0][0], t0=v[0][1], wrist=v[1:]))
    return out


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=1.0, memory=8192, timeout=3000)
def labels_remote() -> dict:
    _code()
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    eps = {e["episode_index"]: e for e in _fineart_episodes()}
    rows = [r for part in label_file.map(sorted({e["data"] for e in eps.values()})) for r in part]
    rows.sort(key=lambda r: r["episode_index"])
    (Path(WORK) / "fineart").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), f"{WORK}/fineart/labels.parquet", compression="zstd")
    vol.commit()
    low, high = np.array([r["low"] for r in rows]), np.array([r["high"] for r in rows])
    return dict(episodes=len(rows), of=len(eps), with_labels=sum(bool(r["texts"]) for r in rows), labels=sum(len(r["texts"]) for r in rows),
                other_length=sum(r["rows"] != eps[r["episode_index"]]["length"] for r in rows), not_finite=sum(not r["finite"] for r in rows),
                action_is_next_state=float(max(r["next_state"] for r in rows)), low=low.min(0).round(4).tolist(), high=high.max(0).round(4).tolist())


# ---------- the plan ----------
@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=2.0, memory=24576, timeout=1800)
def plan_remote(source: str, hours: float) -> dict:
    """Pick the episodes (bimanual.py) and write meta/plan.json, in pack_v2's form."""
    _code()
    import bimanual as B
    import pack_v2
    import pyarrow.parquet as pq
    import yam
    from common import atomic_write_json, normalise_instruction
    from sources import SOURCES
    src, out, why = SOURCES[source], _store(source), {}
    if list((out / "reports").glob("shard-*.json")):
        raise SystemExit(f"{source} has packed shards: remove its stage to plan again")
    if source == "fineart":
        eps = _fineart_episodes()
        total = len(eps)
        lab = {r["episode_index"]: r for r in pq.read_table(f"{WORK}/fineart/labels.parquet").to_pylist()}
        good = []
        for e in eps:
            r = lab[e["episode_index"]]
            bad = B.fineart_problem(r, e["length"], e["fps"])
            if bad:
                why[bad] = why.get(bad, 0) + 1
                continue
            rows, names, _ = yam.segments(r["starts"], r["texts"], e["length"], e["fps"], round(e["fps"] / 5))
            good.append(dict(e, src_episode=e["episode_index"], subtasks=names, instructions=[B.task_text(e["task"])],
                             extra=dict(subtask_rows=rows, subtasks=names)))
        picked = B.pick_fineart(good, hours or B.HOURS_PER_TASK)
        names = {e["task"] for e in picked}
    else:
        total, good = 0, []
        for f in sorted((Path(WORK) / "agibot" / "index").glob("*.parquet")):
            cols = [c for c in pq.read_schema(f).names if c != "rpy_hist"]
            for r in pq.read_table(f, columns=cols).to_pylist():
                total += 1
                bad = B.agibot_problem(r)
                if bad:
                    c = why.setdefault(bad, dict(clips=0, hours=0.0, tasks=[]))
                    c["clips"], c["hours"] = c["clips"] + 1, c["hours"] + r["length"] / B.AGIBOT_FPS / 3600
                    if r["task"] not in c["tasks"]:
                        c["tasks"].append(r["task"])
                    continue
                v = [(f"videos/{c}/chunk-{a:03d}/file-{b:03d}.mp4", t0) for c, (a, b), t0 in zip(B.AGIBOT_CAMS, r["videos"], r["t0"])]
                good.append(dict(task=r["task"], episode_index=r["episode_index"], src_episode=r["episode_index"], length=r["length"],
                                 instructions=[normalise_instruction(r["text"])], data=f"tables/{r['task']}.parquet", video=v[0][0], t0=v[0][1],
                                 wrist=v[1:], extra=dict(source_task=r["task"])))
        for c in why.values():
            c["hours"] = round(c["hours"], 1)
            c["tasks"] = c["tasks"] if len(c["tasks"]) <= 30 else len(c["tasks"])
        picked = B.pick_agibot(good, hours or B.AGIBOT_HOURS)
        names = {e["task"] for e in picked}
    units = B.make_units(source, picked)
    shards = B.make_shards(units, pack_v2.SHARD_FRAMES)
    rep = dict(source_episodes=total, usable=len(good), left_out=why, episodes=len(units), rows=sum(u["n_rows"] for u in units),
               hours=round(sum(u["length"] / u["fps"] for u in units) / 3600, 2), tasks=len(names),
               instructions=len({u["instructions"][0] for u in units}), shards=len(shards))
    atomic_write_json(out / "meta" / "plan.json", dict(format=pack_v2.FORMAT, source=source, repo=src.repo, revision=src.revision,
                                                       max_episodes=None, episodes=len(units), report=rep, shards=shards))
    vol.commit()
    return rep


# ---------- packing ----------
def _pack(source: str, k: int, units: list[dict], root: str) -> dict:
    import bimanual as B
    import pack_v2
    import yam
    from sources import SOURCES
    out, t0 = _store(source), time.time()
    units = [dict(u, root=root) for u in units]
    # a shard whose main frames are packed keeps them as they are (their files were not even downloaded: _files)
    rep = json.load(open(pack_v2.shard_paths(out, k)[2])) if _main_done(source, k) else pack_v2.pack_shard(
        SOURCES[source], out, k, units, WORKERS, packer=B.pack_episode)
    w = yam.pack_wrist_shard(source, out, k, units, WORKERS, worker=B.wrist_episode)
    vol.commit()
    r = dict(shard=k, episodes=rep["episodes"], frames=rep["frames"], kb=rep["kb_per_frame"], bad=len(rep["bad_episodes"]),
             errors=rep["bad_episodes"][:3], short=rep["short_videos"], wrist=w["with_wrist"], wrist_gb=round(w["tar_bytes"] / 1e9, 2),
             wrist_missing=len(w["missing_why"]), against_stitched=w["against_stitched"], pack_s=round(time.time() - t0))
    print(json.dumps(r), flush=True)
    return r


def _main_done(source: str, k: int) -> bool:
    import pack_v2
    tar, table, report = pack_v2.shard_paths(_store(source), k)
    return report.exists() and table.exists() and tar.exists() and tar.stat().st_size == json.load(open(report))["tar_bytes"]


def _done(source: str, k: int) -> bool:
    """The main frames and both wrist cameras' own pictures; the old stitched wrist/ does not count, so `shards` on a
    packed store packs the wrist pairs only."""
    import wrist_pair
    return _main_done(source, k) and wrist_pair.done(_store(source), k)


def _files(source: str, k: int, units: list[dict]) -> set[str]:
    """The videos shard k still needs: its wrist cameras', and the main one's unless it is packed."""
    return {v for u in units for v, _ in u["wrist"]} | (set() if _main_done(source, k) else {u["video"] for u in units})


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=16384, timeout=5400, retries=1, max_containers=6)          # a modest rate at the Hub
def fineart_shard(k: int) -> list[dict]:
    _code()
    from concurrent.futures import ThreadPoolExecutor
    if _done("fineart", k):
        return [dict(shard=k, skipped=True)]
    units = json.load(open(_store("fineart") / "meta" / "plan.json"))["shards"][k]
    names = sorted(_files("fineart", k, units) | (set() if _main_done("fineart", k) else {u["data"] for u in units}))
    t0, root = time.time(), f"{RAW}/fineart-{k}"
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda n: _save("fineart", n, root), names))
    dl, gb = round(time.time() - t0), sum(os.path.getsize(f"{root}/{n}") for n in names) / 1e9
    r = _pack("fineart", k, units, root)
    shutil.rmtree(root, ignore_errors=True)
    return [dict(r, download_gb=round(gb, 1), download_s=dl)]


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=16384, timeout=4 * 3600, retries=1, max_containers=6)          # a modest rate at the Hub
def agibot_task(task: str, parts: list, ks: list[int]) -> list[dict]:
    """Every shard of one task, from one pass over its archive."""
    _code()
    import bimanual as B
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    ks = [k for k in ks if not _done("agibot", k)]
    if not ks:
        return []
    plan = json.load(open(_store("agibot") / "meta" / "plan.json"))["shards"]
    units = [u for k in ks for u in plan[k]]
    want = {v for k in ks for v in _files("agibot", k, plan[k])}
    numbers = not all(_main_done("agibot", k) for k in ks)          # the data files are for the main frames' shards only
    t0, root = time.time(), f"{RAW}/agibot-{task}"
    streams, tables, left = [Parts(B.AGIBOT_REPO, B.AGIBOT_REVISION, [p]) for p in parts], [], set(want)
    eps = pa.array(sorted({u["src_episode"] for u in units}))
    for tar, m, name in _members(streams, task):
        if name.startswith("data/"):
            if not numbers:
                continue
            t = pq.read_table(io.BytesIO(tar.extractfile(m).read()), columns=["episode_index", "frame_index", *B.COLUMNS["agibot"]])
            tables.append(t.filter(pc.is_in(t["episode_index"], eps)))
        elif name in left:
            Path(root, name).parent.mkdir(parents=True, exist_ok=True)
            with open(Path(root, name), "wb") as f:
                shutil.copyfileobj(tar.extractfile(m), f, 1 << 22)
            left.discard(name)
        if not left:
            break
    read = sum(x.total for x in streams)
    if left or (numbers and not tables):                            # never pack a task with holes
        raise RuntimeError(f"task {task}: {len(left)} of {len(want)} videos not in the archive, e.g. {sorted(left)[:2]}")
    if numbers:
        Path(root, "tables").mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(tables), f"{root}/tables/{task}.parquet")
    dl = round(time.time() - t0)
    print(f"task {task}: {read / 1e9:.1f} GB read in {dl} s, {len(want)} videos kept", flush=True)
    out = [dict(_pack("agibot", k, plan[k], root), task=task) for k in ks]
    shutil.rmtree(root, ignore_errors=True)
    out[0].update(download_gb=round(read / 1e9, 1), download_s=dl)
    return out


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=1.0, memory=8192, timeout=300)
def jobs_remote(source: str) -> list:
    """What to run: fineart [(shard,)], agibot [(task, its archive's parts, its shards)], longest first."""
    _code()
    plan = json.load(open(_store(source) / "meta" / "plan.json"))
    if source == "fineart":
        return [(k,) for k in range(len(plan["shards"])) if not _done(source, k)]
    arch, by = _archives(), {}
    for k, s in enumerate(plan["shards"]):
        if not _done(source, k):
            by.setdefault(s[0]["extra"]["source_task"], []).append(k)
    return sorted(((t, arch[t], ks) for t, ks in by.items()), key=lambda j: -sum(s for _, s in j[1]))


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=600)
def sheet_remote(source: str, k: int, episodes: int = 8) -> tuple[bytes, list]:
    """Evenly spaced episodes of a packed shard, five rows each: main view above the left and the right wrist's, as PNG, and each
    picture's instruction, subtask and grippers."""
    _code()
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    out = _store(source)
    units = {u["episode"]: u for u in json.load(open(out / "meta" / "plan.json"))["shards"][k]}
    d, wl, wr = (pq.read_table(out / x / f"shard-{k:04d}.parquet") for x in ("data", "wrist_left", "wrist_right"))
    ep, S = d["episode"].to_numpy(), np.array(d["state"].to_pylist())
    es = np.unique(ep)
    es = es[np.linspace(0, len(es) - 1, min(episodes, len(es))).astype(int)]
    page, notes = Image.new("RGB", (5 * 200, len(es) * 310), "white"), []
    with (open(out / "frames" / f"shard-{k:04d}.tar", "rb") as f, open(out / "wrist_left" / f"shard-{k:04d}.tar", "rb") as gl,
          open(out / "wrist_right" / f"shard-{k:04d}.tar", "rb") as gr):
        for i, e in enumerate(es.tolist()):
            rows = np.flatnonzero(ep == e)
            u = units[e]
            for j, r in enumerate(rows[np.linspace(0, len(rows) - 1, 5).astype(int)].tolist()):
                for h, off, size, x0, y, side in ((f, d["jpeg_offset"][r].as_py(), d["jpeg_size"][r].as_py(), 0, 0, 200),
                                                  (gl, wl["wrist_offset"][r].as_py(), wl["wrist_size"][r].as_py(), 0, 200, 100),
                                                  (gr, wr["wrist_offset"][r].as_py(), wr["wrist_size"][r].as_py(), 100, 200, 100)):
                    if off >= 0:
                        h.seek(off)
                        page.paste(Image.open(io.BytesIO(h.read(size))).resize((side, side)), (j * 200 + x0, i * 310 + y))
                row = r - int(rows[0])
                x = u["extra"]
                sub = [t for a, t in zip(x.get("subtask_rows", []), x.get("subtasks", [])) if a <= row][-1:]
                notes.append((i, j, u["instructions"][0], sub, S[r, [6, 13]].round(0).tolist()))
    b = io.BytesIO()
    page.save(b, "PNG")
    return b.getvalue(), notes


# ---------- the finished store ----------
@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=49152, timeout=3600)
def finish_remote(source: str) -> dict:
    """episodes.parquet and info.json (pack_v2.finalize), stats.json, wrist_pair.json, and what the loader would leave out."""
    _code()
    import bimanual  # noqa: F401  (adds its cameras to yam.WRIST_KEYS)
    import pack_v2
    import stats_v2
    import yam
    from load_options import LoadOptions
    from sources import SOURCES
    from v2_frames import V2Frames
    out = _store(source)
    plan = json.load(open(out / "meta" / "plan.json"))
    info = pack_v2.finalize(SOURCES[source], out, plan)
    units = ("joints in degrees" if source == "fineart" else "hand x, y, z in centimetres and roll, pitch, yaw in degrees, in the robot's base frame")
    info.update(plan_report=plan["report"], units=units + ", grippers 0 ... 100 (100 = open); left arm 0-6, right arm 7-13")
    pack_v2.atomic_write_json(out / "meta" / "info.json", info)
    st = stats_v2.build(out)
    wrist = yam.wrist_info(source, out)
    fr = V2Frames(source, "train", root=out.parent, options=LoadOptions())
    still = fr.still_chunks()
    vol.commit()
    eps = json.load(open(out / "meta" / "info.json"))
    return dict(episodes=info["episodes"], rows=eps["frames"], hours=round(eps["frames"] / 5 / 3600, 1), jpeg_gb=info["jpeg_gb"], bad=info["bad_episodes"],
                blank=info["frames_std_below_2"], short=info["short_videos"], train_rows=len(fr), idle=round(float(still.mean()), 4), inside=st["inside_share"],
                wrist={k: wrist[k] for k in ("coverage", "both", "near_blank_rows", "gb", "episodes_missing_why")},
                state={p: st["keys"][source]["state"][p] for p in ("p01", "p99")}, relative=st["relative"]["keys"][source])


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=2.0, memory=8192, timeout=6 * 3600)
def upload_remote(source: str, repo: str, readme: str, batch_gb: float = 20.0) -> dict:
    """A store whose licence allows it to a public dataset repository, in commits of about batch_gb; a rerun sends
    what is missing. Never agibot: non-commercial, share alike, and larger than the private quota."""
    _code()
    from huggingface_hub import HfApi, create_repo
    from sources import SOURCES
    if not SOURCES[source].redistribute:
        raise SystemExit(f"{source} is never redistributed; it stays on the volume")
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
    batches, cur, n = [], ["README.md"], 0
    for f in missing():
        if f == "README.md":
            continue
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
    return dict(repo=repo, files=len(size), missing=left[:5], n_missing=len(left), gb=round(sum(size.values()) / 1e9, 2),
                private=api.repo_info(repo, repo_type="dataset").private)


@app.local_entrypoint()
def upload(source: str, readme: str):
    print(json.dumps(upload_remote.remote(source, "open-pi-v2-" + source, open(readme).read()), indent=1))


@app.local_entrypoint()
def labels():
    print(json.dumps(labels_remote.remote(), indent=1))


@app.local_entrypoint()
def plan(source: str, hours: float = 0.0):
    print(json.dumps(plan_remote.remote(source, hours), indent=1))


@app.local_entrypoint()
def shards(source: str, only: str = ""):
    """only: shard numbers (fineart) or task ids (agibot), comma separated."""
    _shards(source, only)


def _shards(source: str, only: str) -> int:
    """Run what is not packed yet; returns how many jobs failed."""
    jobs = [j for j in jobs_remote.remote(source) if not only or str(j[0]) in only.split(",")]
    print(f"{source}: {len(jobs)} jobs", flush=True)
    bad = 0
    for r in (fineart_shard if source == "fineart" else agibot_task).starmap([tuple(j) for j in jobs], return_exceptions=True):
        if isinstance(r, Exception):
            bad += 1
            print("job failed:", type(r).__name__, str(r)[:300], flush=True)
        else:
            for x in r:
                print(json.dumps(x), flush=True)
    print(f"{source}: {len(jobs) - bad} of {len(jobs)} jobs done", flush=True)
    return bad


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=3600)
def wrist_finish_remote(source: str) -> dict:
    """Every shard's pair checked, and meta/wrist_pair.json; nothing else of the store is written."""
    _code()
    import bimanual  # noqa: F401  (adds its cameras to yam.WRIST_KEYS)
    import yam
    w = yam.wrist_info(source, _store(source))
    vol.commit()
    return w


@app.local_entrypoint()
def wrists(source: str, only: str = ""):
    """wrist_left/ and wrist_right/ of a packed store: `shards` keeps its main frames, and its statistics stay as they are."""
    if _shards(source, only):
        raise SystemExit("some jobs failed: run it again")
    if not only:
        print(json.dumps(wrist_finish_remote.remote(source), indent=1), flush=True)


@app.local_entrypoint()
def sheet(source: str, k: int, out: str, episodes: int = 8):
    png, notes = sheet_remote.remote(source, k, episodes)
    Path(out).write_bytes(png)
    for n in notes:
        print(n)


@app.local_entrypoint()
def finish(source: str):
    print(json.dumps(finish_remote.remote(source), indent=1))
