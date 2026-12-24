"""Pack a community SO-100/101 source (so100_v3) on Modal CPU containers: the frame store of pack_v2.py, the
wrist sidecar of pack_wrist.py, Ai2's relabels, statistics, the calibration check and the filter lists.

Run from the repo root with MODAL_ENVIRONMENT set, in this order:
  modal run stages/06-v2-data/so100_modal.py::cams                    # sample frames of every camera (which is a wrist view?)
  modal run stages/06-v2-data/so100_modal.py::tables                  # file list, licences, every set's meta/ and data/
  modal run stages/06-v2-data/so100_modal.py::plan [--pilot 1]        # --pilot N: a separate store, N episodes of every 20th set
  modal run stages/06-v2-data/so100_modal.py::shards [--pilot 1] [--wrist 1]
  modal run stages/06-v2-data/so100_modal.py::finish [--pilot 1]      # episodes, relabels, statistics, calibration, filters
  modal run stages/06-v2-data/so100_modal.py::audit [--pilot 1]       # frames for the text check (so100_audit.py)
  modal run stages/06-v2-data/so100_modal.py::card --out <README.md>  # after the check: the dataset card, set by set
  modal run stages/06-v2-data/so100_modal.py::upload --readme <README.md>    # moves the store to datasets/v2, then sends it
Start a long run with nohup and `modal run --detach`, never inside a timeout.

The Hub counts every file request of the account (5,000 in 5 minutes, shared with every other job), and this
source is about 80,000 small files, so get() makes one request per file and waits when the window is nearly used up.
Only the camera a shard needs is downloaded, and each container deletes its videos after its shard.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SOURCE = "so100_v3"
DATA = "/data/open-pi-data"
WORK = f"{DATA}/derived/{SOURCE}"
RAW = "/tmp/raw"
CODE = "/opt/opi/stages/06-v2-data"
CPU, WORKERS, THREADS = 4.0, 6, 12
SPARE = 300                       # requests of the Hub's window left to the other jobs

app = modal.App("open-pi-so100v3")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
VOL = {"/data": vol}
secrets = [modal.Secret.from_name("opi-hf")]
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0", "requests")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}))
if modal.is_local():
    image = (image.add_local_dir(HERE, CODE, ignore=_skip)
             .add_local_file(HERE.parent / "00-set-the-table" / "data" / "common.py",
                             "/opt/opi/stages/00-set-the-table/data/common.py"))


def _code():
    if CODE not in sys.path:
        sys.path[:0] = [CODE, "/opt/opi/stages/00-set-the-table/data"]


def _root(pilot: int) -> Path:
    """The folder that holds <source>/ while it is built; finish moves the full store to datasets/v2."""
    return Path(WORK) / ("pilot" if pilot else "stage")


_local = threading.local()


def get(path: str, repo: str = "", revision: str = "") -> bytes | None:
    """One file of a pinned dataset repository, one request; None if it is not there."""
    import requests
    _code()
    from sources import SOURCES, read_token
    src = SOURCES[SOURCE]
    s = getattr(_local, "s", None)
    if s is None:
        s = _local.s = requests.Session()
        s.headers["Authorization"] = f"Bearer {read_token()}"
    url = f"https://huggingface.co/datasets/{repo or src.repo}/resolve/{revision or src.revision}/{path}"
    for attempt in range(12):
        try:
            r = s.get(url, timeout=120)
            first = r.history[0] if r.history else r            # the Hub's own answer, before the storage server's
            m = re.search(r"r=(\d+);t=(\d+)", first.headers.get("RateLimit", ""))
            if r.status_code == 404:
                return None
            if first.status_code == 429 or r.status_code == 429:
                time.sleep(int(m.group(2)) + 2 if m else 60)
                continue
            r.raise_for_status()
            if m and int(m.group(1)) < SPARE:
                time.sleep(int(m.group(2)) + 1)
            return r.content
        except requests.RequestException as e:
            print(f"get {path}: {type(e).__name__}, retry {attempt + 1}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"could not download {path}")


def fetch(files: dict[str, Path], threads: int = THREADS) -> int:
    """{path in the repository: where to write it}; returns the bytes written."""
    from concurrent.futures import ThreadPoolExecutor

    def one(kv):
        p, dest = kv
        b = get(p)
        if b is None:
            return 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b)
        return len(b)
    with ThreadPoolExecutor(threads) as ex:
        return sum(ex.map(one, files.items()))


# ---------- which cameras are wrist views ----------
def _sample(job):
    """24 evenly spaced frames of a set's first episode from one camera, small, as the wrist probe reads them."""
    import av
    import numpy as np
    from PIL import Image
    name, cam = job
    key = f"observation.images.{cam}"
    b = None
    for ep in (0, 1, 2):
        b = get(f"{name}/videos/chunk-000/{key}/episode_{ep:06d}.mp4")
        if b:
            break
    if not b:
        return dict(set=name, cam=cam, error="no video")
    try:
        frames = []
        with av.open(io.BytesIO(b)) as c:
            s = c.streams.video[0]
            n = s.frames or 600
            want = set(np.linspace(n * .05, n * .95, 24).astype(int).tolist())
            for i, f in enumerate(c.decode(s)):
                if i in want:
                    frames.append(np.asarray(Image.fromarray(f.to_ndarray(format="rgb24")).resize((256, 256), Image.Resampling.BICUBIC)))
        fr = np.stack(frames)
        kb = []
        for f in fr[::4]:
            o = io.BytesIO()
            Image.fromarray(f).save(o, "JPEG", quality=90, subsampling=0)
            kb.append(len(o.getvalue()) / 1e3)
        pick = fr[[0, len(fr) // 3, 2 * len(fr) // 3, -1]]
        return dict(set=name, cam=cam, n=n, mb=len(b) / 1e6, kb=float(np.mean(kb)), big=pick,
                    sm=np.stack([np.asarray(Image.fromarray(f).resize((64, 64), Image.Resampling.BOX)) for f in fr]),
                    th=np.stack([np.asarray(Image.fromarray(f).resize((128, 128))) for f in pick]))
    except Exception as e:                        # noqa: BLE001
        return dict(set=name, cam=cam, error=f"{type(e).__name__}: {str(e)[:80]}")


@app.function(image=image, volumes=VOL, secrets=secrets, cpu=4.0, memory=6144, timeout=1800, retries=1, max_containers=6)
def cams_part(jobs: list, k: int) -> list:
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(_sample, jobs))
    d = Path(WORK) / "cams"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"part-{k:03d}.pkl").write_bytes(pickle.dumps(out))
    vol.commit()
    return [(r["set"], r["cam"], r["error"]) for r in out if "error" in r]


@app.local_entrypoint()
def cams():
    _code_local()
    from sources import manifest_rows
    jobs = [(r["set"], c) for r in manifest_rows(SOURCE) for c in r["cameras"].split()]
    parts = [jobs[i:i + 45] for i in range(0, len(jobs), 45)]
    bad = [b for x in cams_part.starmap([(p, i) for i, p in enumerate(parts)]) for b in x]
    print(len(jobs), "cameras;", len(bad), "without frames:", bad[:20])


def _code_local():
    sys.path[:0] = [str(HERE), str(HERE.parent / "00-set-the-table" / "data")]


# ---------- tables ----------
@app.function(image=image, volumes=VOL, secrets=secrets, cpu=1.0, memory=6144, timeout=3 * 3600)
def tables_remote() -> dict:
    """files.json (every file of the kept sets and its size), licences.json (each original repository's licence
    today), and raw.tar: meta/ and data/ of the kept sets and Ai2's annotation files."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfApi
    _code()
    import relabel_so100 as R
    from sources import SOURCES, manifest_rows, read_token
    src, api = SOURCES[SOURCE], HfApi(token=read_token())
    sets = [r["set"] for r in manifest_rows(SOURCE)]
    work = Path(WORK)
    work.mkdir(parents=True, exist_ok=True)

    def listing(s):
        for attempt in range(8):
            try:
                return {f.path: f.size for f in api.list_repo_tree(src.repo, s, repo_type="dataset", revision=src.revision, recursive=True)
                        if getattr(f, "size", None) is not None}
            except Exception as e:                # noqa: BLE001
                print("list", s, type(e).__name__, flush=True)
                time.sleep(20 * (attempt + 1))
        raise RuntimeError(f"could not list {s}")

    def licence(s):
        for attempt in range(6):
            try:
                i = api.dataset_info(s)
                lic = (i.card_data or {}).get("license") if i.card_data else None
                tags = [t[8:] for t in i.tags or [] if t.startswith("license:")]
                return s, dict(licence=lic if isinstance(lic, str) else ",".join(lic) if lic else ",".join(tags), sha=i.sha)
            except Exception as e:                # noqa: BLE001
                if type(e).__name__ in ("RepositoryNotFoundError", "GatedRepoError", "DisabledRepoError"):
                    return s, dict(licence=None, error=type(e).__name__)
                time.sleep(15 * (attempt + 1))
        return s, dict(licence=None, error="not read")
    with ThreadPoolExecutor(6) as ex:
        files = {p: n for d in ex.map(listing, sets) for p, n in d.items()}
        lic = dict(ex.map(licence, sets))
    (work / "files.json").write_text(json.dumps(files))
    (work / "licences.json").write_text(json.dumps(lic, indent=1))
    vol.commit()
    want = [p for p in files if "/videos/" not in p and ("/meta/" in p or "/data/" in p)]
    print(f"{len(files)} files, {len(want)} tables; licences {sorted({str(v['licence']) for v in lic.values()})}", flush=True)
    t0 = time.time()
    n = fetch({p: Path(RAW) / SOURCE / p for p in want}, 16)
    print(f"tables {n / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
    R.fetch(Path(RAW), ["so100_v1", "so100_v2", SOURCE])
    with tarfile.open("/tmp/raw.tar", "w") as t:
        t.add(RAW, ".", filter=lambda i: None if ".cache" in i.name else i)
    shutil.copyfile("/tmp/raw.tar", work / "raw.tar")
    vol.commit()
    missing = [p for p in want if not (Path(RAW) / SOURCE / p).exists()]
    return dict(files=len(files), tables=len(want), missing=missing[:5], gb=round(n / 1e9, 2), changed_licence={
        s: v for s, v in lic.items() if v["licence"] != "apache-2.0"})


def _tables():
    """raw.tar unpacked under RAW, and the videos the Hub has as LeRobotSet.available sees them."""
    _code()
    if not (Path(RAW) / SOURCE).exists():
        with tarfile.open(f"{WORK}/raw.tar") as t:
            t.extractall(RAW, filter="data")
    import lerobot_io
    files = json.loads(Path(f"{WORK}/files.json").read_text())
    base = Path(RAW) / SOURCE

    def available(self, ep, camera):
        try:
            return self.data_path(ep).exists() and self.video(ep, camera)[0].relative_to(base).as_posix() in files
        except KeyError:
            return False
    lerobot_io.LeRobotSet.available = available
    return files


@app.function(image=image, volumes=VOL, cpu=2.0, memory=8192, timeout=3600)
def plan_remote(pilot: int) -> dict:
    _code()
    import pack_v2
    import sources
    _tables()
    out = _root(pilot) / SOURCE
    lic = json.loads(Path(f"{WORK}/licences.json").read_text())
    open_sets = {s for s, v in lic.items() if v["licence"] == "apache-2.0"}
    rows = [r for r in sources.manifest_rows(SOURCE) if r["set"] in open_sets]
    if pilot:
        rows = rows[::20]
    pack_v2.manifest_rows = lambda *a, **k: rows
    p = pack_v2.make_plan(sources.SOURCES[SOURCE], Path(RAW), out, pilot or None)
    vol.commit()
    u = [x for s in p["shards"] for x in s]
    return dict(episodes=len(u), sets=len({x["set"] for x in u}), shards=len(p["shards"]), rows=sum(x["n_rows"] for x in u),
                hours=round(sum(x["length"] / x["fps"] for x in u) / 3600, 2))


@app.function(image=image, volumes=VOL, secrets=secrets, cpu=CPU, memory=10240, ephemeral_disk=524288, timeout=2 * 3600,
              retries=1, max_containers=5)
def shard(pilot: int, k: int, wrist: int) -> dict:
    _code()
    import pack_v2
    import pack_wrist
    from lerobot_io import LeRobotSet
    from sources import SOURCES
    _tables()
    t0, out = time.time(), _root(pilot) / SOURCE
    units = json.loads((out / "meta" / "plan.json").read_text())["shards"][k]
    base, vids = Path(RAW) / SOURCE, Path(RAW) / SOURCE / "wrist"
    done = out / "reports" / (f"wrist-shard-{k:04d}.json" if wrist else f"shard-{k:04d}.json")
    if done.exists():
        return dict(shard=k, wrist=wrist, skipped=True)
    cams = pack_wrist.so100_wrist(SOURCE)
    want, ds, jobs = {}, {}, {}
    for u in units:
        cam = cams.get(u["set"]) if wrist else u["camera"]
        root = Path(u["root"])
        if wrist:
            jobs[u["episode"]] = dict(source=SOURCE, src_episode=u["src_episode"], length=u["length"], fps=u["fps"],
                                      meta=str(root), wrist=str(vids / u["set"]), camera=cam)
        if cam:
            ds.setdefault(root, LeRobotSet(root))
            rel = ds[root].video(u["src_episode"], cam)[0].relative_to(base).as_posix()
            want[rel] = (vids if wrist else base) / rel
    gb = fetch(want) / 1e9
    t_dl = time.time() - t0
    if wrist:
        rep = pack_wrist.pack_shard(SOURCE, out, k, jobs, WORKERS)
        r = dict(rep, wrist=1)
    else:
        rep = pack_v2.pack_shard(SOURCES[SOURCE], out, k, units, WORKERS)
        r = dict(shard=k, episodes=rep["episodes"], frames=rep["frames"], kb=rep["kb_per_frame"], bad=len(rep["bad_episodes"]),
                 errors=rep["bad_episodes"][:3], short=rep["short_videos"])
    vol.commit()
    for p in want.values():
        p.unlink(missing_ok=True)
    r.update(download_gb=round(gb, 2), download_s=round(t_dl), seconds=round(time.time() - t0))
    print(json.dumps(r), flush=True)
    return r


def _other(source: str) -> Path:
    """Our packed so100_v1 or _v2 store as published on the Hub, under derived/so100_v3/others (the volume's own
    copies are small samples): the calibration check and the duplicate check compare v3 with them."""
    from huggingface_hub import snapshot_download
    from sources import read_token
    root = Path(WORK) / "others" / source
    if not (root / ".done").exists():
        snapshot_download(f"tarat122/open-pi-v2-{source.replace('_', '-')}", repo_type="dataset", local_dir=root, token=read_token(),
                          max_workers=4)
        (root / ".done").write_text("")
        vol.commit()
    return next(p.parent.parent for p in root.rglob("meta/episodes.parquet"))


@app.function(image=image, volumes=VOL, secrets=secrets, cpu=4.0, memory=32768, timeout=2 * 3600)
def finish_remote(pilot: int) -> dict:
    """episodes.parquet and info.json, the relabels, statistics, the wrist summary; then, over the three community
    stores, the calibration check and the filter lists (in derived/so100_v3/quality)."""
    _code()
    import contextlib

    import filter_v2
    import pack_v2
    import pack_wrist
    import relabel_so100 as R
    import so100_calib as C
    import stats_v2
    from common import atomic_write_json
    from sources import SOURCES
    _tables()
    out = _root(pilot) / SOURCE
    plan = json.loads((out / "meta" / "plan.json").read_text())
    info = pack_v2.finalize(SOURCES[SOURCE], out, plan)
    (out / "meta" / "episodes.orig.parquet").unlink(missing_ok=True)
    rep = R.apply(out, Path(RAW))
    stats_v2.build(out)
    n = len(plan["shards"])
    res = dict(info={k: info[k] for k in ("episodes", "frames", "jpeg_gb", "bad_episodes", "frames_std_below_2", "short_videos")},
               relabel=rep)
    if all((out / "reports" / f"wrist-shard-{k:04d}.json").exists() for k in range(n)):
        res["wrist"] = pack_wrist.summarise(SOURCE, out)
    q = Path(WORK) / ("quality-pilot" if pilot else "quality")
    q.mkdir(parents=True, exist_ok=True)
    stores = {s: _other(s) for s in ("so100_v1", "so100_v2")}
    for store in stores.values():
        R.apply(store, Path(RAW))                 # with the texts the training stores have
    stores[SOURCE] = out
    m = {}
    for store in stores.values():
        m.update(C.measure(C.set_rows(store)))
    ref, sets = C.decide(m)
    atomic_write_json(q / "so100_calib.json", dict(format=C.FORMAT, reference_sign=ref, min_corr=C.MIN_CORR, slots=list(C.SLOTS),
                                                   rule="flip = |corr(shoulder_lift, elbow_flex)| >= min_corr with the "
                                                        "sign opposite the reference", sets=sets))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(C.summary(ref, sets, C.MIN_CORR))
        rows = {s: filter_v2.run_source(store, 4) for s, store in stores.items()}
        filter_v2.mark_duplicates([x for r in rows.values() for x in r])
        for s, r in rows.items():
            filter_v2.write_lists(q / "filter", s, r)
        table, summ = filter_v2.summarise(rows)
        print(table)
    (q / "summary.json").write_text(json.dumps(summ, indent=1))
    (q / "report.txt").write_text(buf.getvalue())
    vol.commit()
    res["report"] = buf.getvalue()
    return res


@app.function(image=image, volumes=VOL, secrets=secrets, cpu=2.0, memory=8192, timeout=3600)
def audit_remote(pilot: int, picks: list | None, per_set: int = 5, frames: int = 8) -> dict:
    """The frames so100_audit.py shows its model, in derived/so100_v3/audit: per_set random episodes of at least 2 s
    of every set, frames evenly spaced JPEGs each (picks: these rows instead, of any community store)."""
    _code()
    import numpy as np
    import pyarrow.parquet as pq
    name = "check" if picks else "audit-pilot" if pilot else "audit"
    out = Path(WORK) / name
    out.mkdir(parents=True, exist_ok=True)
    store = lambda s: _root(pilot) / s if s == SOURCE else _other(s)
    if not picks:
        et = pq.read_table(store(SOURCE) / "meta" / "episodes.parquet").to_pylist()
        rng, by, picks = np.random.default_rng(3), {}, []
        for r in et:
            by.setdefault(r["set"], []).append(r)
        for s, rows in sorted(by.items()):
            ok = [r for r in rows if r["length"] / r["fps"] >= 2] or rows
            for i in rng.permutation(len(ok))[:per_set]:
                r = ok[int(i)]
                picks.append(dict(source=SOURCE, set=s, episode=r["episode"], text=r["instruction"],
                                  label_source=r.get("label_source", "original"), episodes_in_set=len(rows)))
    where = {}
    for s in {p["source"] for p in picks}:
        e = pq.read_table(store(s) / "meta" / "episodes.parquet", columns=["episode", "shard"])
        where[s] = dict(zip(e["episode"].to_pylist(), e["shard"].to_pylist()))
    by = {}
    for p in picks:
        by.setdefault((p["source"], where[p["source"]][p["episode"]]), []).append(p["episode"])
    with tarfile.open("/tmp/frames.tar", "w") as tar:
        for (s, k), eps in sorted(by.items()):
            t = pq.read_table(store(s) / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "jpeg_offset", "jpeg_size"],
                              filters=[("episode", "in", eps)]).to_pylist()
            rows = {}
            for r in t:
                rows.setdefault(r["episode"], []).append(r)
            with open(store(s) / "frames" / f"shard-{k:04d}.tar", "rb") as f:
                for e, rs in rows.items():
                    rs.sort(key=lambda r: r["row"])
                    for j, i in enumerate(np.linspace(0, len(rs) - 1, min(frames, len(rs))).round().astype(int)):
                        f.seek(rs[i]["jpeg_offset"])
                        m = tarfile.TarInfo(f"{s}-{e}-{j}.jpg")
                        m.size = rs[i]["jpeg_size"]
                        tar.addfile(m, io.BytesIO(f.read(m.size)))
    shutil.copyfile("/tmp/frames.tar", out / "frames.tar")
    (out / "picks.jsonl").write_text("".join(json.dumps(p) + "\n" for p in picks))
    vol.commit()
    return dict(folder=str(out), sets=len({(p["source"], p["set"]) for p in picks}), episodes=len(picks))


@app.function(image=image, volumes=VOL, cpu=1.0, memory=4096, timeout=600)
def card_rows() -> list[dict]:
    """One row per packed set, for the card."""
    import pyarrow.parquet as pq
    out = _final() if _final().exists() else _root(0) / SOURCE
    lic, by = json.loads(Path(f"{WORK}/licences.json").read_text()), {}
    for r in pq.read_table(out / "meta" / "episodes.parquet").to_pylist():
        d = by.setdefault(r["set"], dict(set=r["set"], robot=r["tag"], episodes=0, seconds=0.0, licence=lic[r["set"]]["licence"]))
        d["episodes"] += 1
        d["seconds"] += r["length"] / r["fps"]
    return [by[s] for s in sorted(by, key=str.lower)]


def _final() -> Path:
    return Path(DATA) / "datasets" / "v2" / SOURCE


@app.function(image=image, volumes=VOL, secrets=secrets, cpu=2.0, memory=4096, timeout=3 * 3600)
def upload_remote(readme: str) -> dict:
    """The store, its filter list and the calibration verdicts to a public dataset repository, at their paths under
    the data root, in commits of about 8 GB; a rerun sends what is missing."""
    from huggingface_hub import CommitOperationAdd, HfApi, create_repo
    _code()
    from sources import read_token
    if not _final().exists():
        os.rename(_root(0) / SOURCE, _final())
        vol.commit()
    api = HfApi(token=read_token())
    repo = f"{api.whoami()['name']}/open-pi-v2-{SOURCE.replace('_', '-')}"
    here = {p.relative_to(DATA).as_posix(): p for p in _final().rglob("*")
            if p.is_file() and ".tmp" not in p.name and p.name != "plan.json"}
    q = Path(WORK) / "quality"
    here |= {f"derived/v2-quality/filter/{SOURCE}.csv": q / "filter" / f"{SOURCE}.csv",
             "derived/v2-quality/so100_calib.json": q / "so100_calib.json"}
    size = {k: p.stat().st_size for k, p in here.items()}
    create_repo(repo, repo_type="dataset", private=False, exist_ok=True, token=read_token())

    def missing():
        have = {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True) if hasattr(e, "size")}
        return [f for f in sorted(size) if have.get(f) != size[f]]
    small = [f for f in size if size[f] < 50e6]              # always sent: a changed table can keep its size
    todo, batches, cur, n = sorted(set(missing()) | set(small)), [], [], 0
    for f in todo:
        cur.append(f)
        n += size[f]
        if n >= 8e9:
            batches.append(cur)
            cur, n = [], 0
    for i, b in enumerate([x for x in batches + [cur] if x]):
        ops = [CommitOperationAdd(f, str(here[f])) for f in b]
        if i == 0:
            ops.append(CommitOperationAdd("README.md", readme.encode()))
        api.create_commit(repo, ops, repo_type="dataset", commit_message=f"Sync {len(b)} files ({i + 1})")
        print(f"batch {i + 1}: {len(b)} files", flush=True)
    left = missing()
    return dict(repo=repo, files=len(size), n_missing=len(left), missing=left[:5], gb=round(sum(size.values()) / 1e9, 2),
                private=api.repo_info(repo, repo_type="dataset").private)


@app.function(image=image, volumes=VOL, timeout=300)
def n_shards(pilot: int) -> int:
    return len(json.loads((_root(pilot) / SOURCE / "meta" / "plan.json").read_text())["shards"])


@app.local_entrypoint()
def tables():
    print(json.dumps(tables_remote.remote(), indent=1))


@app.local_entrypoint()
def plan(pilot: int = 0):
    print(json.dumps(plan_remote.remote(pilot), indent=1))


@app.local_entrypoint()
def shards(pilot: int = 0, wrist: int = 0, first: int = 0, last: int = -1):
    n = n_shards.remote(pilot)
    ks, bad = list(range(first, n if last < 0 else min(n, last + 1))), 0
    for r in shard.starmap([(pilot, k, wrist) for k in ks], return_exceptions=True):
        bad += isinstance(r, Exception)
        print(f"shard failed: {type(r).__name__} {str(r)[:300]}" if isinstance(r, Exception) else json.dumps(r), flush=True)
    print(f"{len(ks) - bad} of {len(ks)} {'wrist ' if wrist else ''}shards done", flush=True)


@app.local_entrypoint()
def finish(pilot: int = 0):
    r = finish_remote.remote(pilot)
    print(r.pop("report"))
    print(json.dumps(r, indent=1))


@app.local_entrypoint()
def audit(pilot: int = 0, picks: str = ""):
    rows = [json.loads(x) for x in open(picks)] if picks else None
    print(json.dumps(audit_remote.remote(pilot, rows), indent=1))


@app.local_entrypoint()
def card(out: str):
    """The dataset card: what is in the store, and every set with its licence and the text check's verdict."""
    import csv
    _code_local()
    from sources import SOURCES
    rows, src = card_rows.remote(), SOURCES[SOURCE]
    with open(HERE / "so100_ivy_sets.csv", newline="") as f:
        verdict = {r["set"]: r["verdict"].removeprefix("label_") for r in csv.DictReader(f) if r["source"] == SOURCE}
    with open(HERE / "so100_wrist.csv", newline="") as f:
        wrist = {r["set"] for r in csv.DictReader(f) if r["source"] == SOURCE and r["view"] == "wrist"}
    text = CARD.format(sets=len(rows), episodes=f"{sum(r['episodes'] for r in rows):,}", hours=round(sum(r["seconds"] for r in rows) / 3600),
                       wrist=len(wrist & {r["set"] for r in rows}), repo=src.repo, revision=src.revision)
    text += "\n".join(f"| [{r['set']}](https://huggingface.co/datasets/{r['set']}) | {r['robot']} | {r['episodes']} | {r['seconds'] / 60:.0f} | "
                      f"{'yes' if r['set'] in wrist else ''} | {verdict.get(r['set'], '')} | {r['licence']} |" for r in rows) + "\n"
    Path(out).write_text(text)
    print(f"{len(rows)} sets, licences {sorted({r['licence'] for r in rows})}, {sum(r['set'] not in verdict for r in rows)} without a verdict: {out}")


@app.local_entrypoint()
def upload(readme: str):
    print(json.dumps(upload_remote.remote(Path(readme).read_text()), indent=1))


CARD = """---
license: apache-2.0
pretty_name: "open-π1: v2 robot store, SO-100/101 community sets, aggregation v3"
tags:
- robotics
- open-pi
---

# open-π1: v2 robot store, SO-100/101 community sets, aggregation v3

Part of the data of [open-π1](https://github.com/TarunTomar122/open-pi), our attempt to build a small version of π1 in the open.

## What it is

{sets} community SO-100/101 sets of [`{repo}`](https://huggingface.co/datasets/{repo}) (revision `{revision}`): {episodes} episodes, {hours} hours. The sets were recorded by many people, each in their own room. We kept a set only if it has one SO-100 or SO-101 arm, a camera that films the scene, and a permissive licence at its original repository. Every set and its licence is in the table below.

- `datasets/v2/so100_v3/frames/`: one scene camera per set, 256 × 256 JPEG at quality 90 on the 5 Hz grid.
- `datasets/v2/so100_v3/data/`: state and action in the shared 7 slots, the JPEG offsets and the pixel spread.
- `datasets/v2/so100_v3/wrist/`: the wrist camera of the {wrist} sets that have one, one row per data row (`wrist_offset` -1 where there is none).
- `datasets/v2/so100_v3/meta/`: the episode table, layout and normalisation statistics (one entry per set).
- `derived/v2-quality/`: the episodes our filters leave out, with the reason, and the shoulder calibration verdict of every SO-100 set.

The store holds every episode that could be decoded. The filters and the text check act when the loader reads it, so you can choose your own.

**Instructions.** `instruction` in `meta/episodes.parquet` is Ai2's per-episode relabel where it covers a set, and the uploader's own text otherwise (`label_source`; the first text stays in `instruction_orig`). We then asked a vision model (Qwen 3.5 397B) about up to 5 episodes of every set: does the text fit what the arm does? The column "Text" has its answer: `ok`, `loose` (wrong object or place, or too vague), `wrong`, or `unclear`. These are machine answers; we looked at every set it called wrong and corrected 15 of those 31. `unclear` marks three sets whose scene camera turned out to sit on the gripper.

## How we built it

[`so100_modal.py`](https://github.com/TarunTomar122/open-pi/blob/main/stages/06-v2-data/so100_modal.py) with [`pack_v2.py`](https://github.com/TarunTomar122/open-pi/blob/main/stages/06-v2-data/pack_v2.py), [`pack_wrist.py`](https://github.com/TarunTomar122/open-pi/blob/main/stages/06-v2-data/pack_wrist.py) and [`so100_audit.py`](https://github.com/TarunTomar122/open-pi/blob/main/stages/06-v2-data/so100_audit.py). These are processed frames and tables, not the original recordings.

## Restore

```bash
hf download tarat122/open-pi-v2-so100-v3 --repo-type dataset --local-dir "$OPI_DATA" --exclude README.md .gitattributes
```

## Licence and credits

Each set belongs to its uploader and is used under the licence that the uploader states at the original repository, read again on 24 December 2026. They were collected in `{repo}` by the LeRobot community. The relabels come from [`allenai/MolmoAct2-SO100_101-Dataset`](https://huggingface.co/datasets/allenai/MolmoAct2-SO100_101-Dataset) (Apache-2.0).

| Set | Robot | Episodes | Minutes | Wrist | Text | Licence |
|---|---|---|---|---|---|---|
"""
