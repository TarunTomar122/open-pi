"""DROID's wrist camera as a sidecar of a packed store, on Modal CPUs (the wrist spec, section 2).

The packed DROID stores (droid, droid_fail) hold one external camera (exterior_1_left). This adds the
wrist camera (observation.images.wrist_left of lerobot/droid_1.0.1) beside them without repacking:

  datasets/v2/<source>/wrist/shard-XXXX.tar       JPEG bytes, members <episode:07d>/<row:05d>.jpg
  datasets/v2/<source>/wrist/shard-XXXX.parquet   one row per row of data/shard-XXXX.parquet, same order:
                                                  episode, row, wrist_offset, wrist_size, wrist_std
                                                  (offset -1, size 0, std 0 where the wrist frame is missing)

Every frame is the same moment as the external frame of its row: the same episode, the same native
frame (row * step on DROID's 15 Hz clock), decoded from the wrist video at that episode's own start
time in it (DROID's meta/episodes), with the external store's settings: a plain bicubic resize to
256 x 256 and JPEG quality 90, 4:4:4 (pack_v2.py). Rows are never dropped.

Steps (the box never decodes or stores DROID video; the store's tables are small):
  1. On the box, at nice 19, the store's row index:
       uv run --no-project --with pyarrow==26.0.1 python stages/06-v2-data/droid_wrist.py index \\
           --store $OPI_DATA/datasets/v2/droid --droid-meta $OPI_DATA/raw/v2/droid/meta --out <folder>
     then `modal volume put opi-data <folder> open-pi-data/derived/wrist/droid/index` (from anywhere).
  2. MODAL_ENVIRONMENT=tarun modal run stages/06-v2-data/droid_wrist.py::pilot          # shard 0 only
     MODAL_ENVIRONMENT=tarun modal run --detach stages/06-v2-data/droid_wrist.py::run   # every shard
  3. MODAL_ENVIRONMENT=tarun modal run --detach stages/06-v2-data/droid_wrist.py::upload   # to the Hub
     The Hub repository is <user>/open-pi-v2-droid-wrist (hf_backup.py's set v2-droid-wrist), paths
     datasets/v2/droid/wrist/..., so `hf download ... --local-dir $OPI_DATA` puts it beside the store.

droid_fail is not on the box (DROID's raw videos were deleted after droid was packed), so it is packed
here from the Hub, external frames by pack_v2.py's own code and settings, with its wrist sidecar:
  4. uv run stages/06-v2-data/droid_task_map.py fetch --out <meta> --threads 16   (DROID's raw failure
     metadata, 27 MB), tar it to <meta>.tar, then `modal volume put opi-data <meta>.tar
     open-pi-data/derived/wrist/droid_fail/task_meta.tar`, and droid's meta/stats.json to
     open-pi-data/derived/wrist/droid_fail/sibling/droid/meta/stats.json (its statistics are borrowed).
  5. modal run stages/06-v2-data/droid_wrist.py::fail --step plan      # tables, task map, plan.json
     modal run --detach stages/06-v2-data/droid_wrist.py::fail --step shards
     modal run stages/06-v2-data/droid_wrist.py::fail --step finish    # episodes, info, borrowed stats
  6. modal run --detach stages/06-v2-data/droid_wrist.py::fail_upload --store-readme <card> --wrist-readme <card>
     to <user>/open-pi-v2-droid-fail and <user>/open-pi-v2-droid-fail-wrist (hf_backup.py's cards;
     run hf_backup.py's leak scan on the store's text files first).
The success flag is DROID's own (is_episode_successful); an instruction is DROID's language or, for a
failure without one, the free text the operator typed, matched one to one (droid_task_map.py).

CPU containers only, each with a timeout; the shards go out with .map and stop when done.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ID = "lerobot/droid_1.0.1"
REVISION = "71da9dcba338f53889907ac5762a2ebc6c2e55ff"      # sources.py's pin
CAMERA = "observation.images.wrist_left"
EXTERNAL = "observation.images.exterior_1_left"
IMAGE_SIZE = 256
JPEG_QUALITY, JPEG_SUBSAMPLING = 90, 0                       # common.py's, as every store
FPS = 15.0
HUB_REPO = "open-pi-v2-droid-wrist"           # under the account of the HF token (hf_backup.py's v2-droid-wrist)


# ---------------------------------------------------------------- 1. the index (on the box)

def build_index(store: Path, droid_meta: Path, out: Path):
    """The store's rows (shard, episode, row, frame) and episodes, and DROID's per-episode video spans."""
    import glob

    import pyarrow as pa
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    ep = pq.read_table(store / "meta" / "episodes.parquet",
                       columns=["episode", "src_episode", "length", "fps", "step", "n_rows", "shard"])
    pq.write_table(ep, out / "episodes.parquet")
    parts = []
    for f in sorted(glob.glob(str(store / "data" / "shard-*.parquet"))):
        k = int(Path(f).stem.split("-")[1])
        t = pq.read_table(f, columns=["episode", "row", "frame", "jpeg_offset", "jpeg_size"])
        parts.append(t.append_column("shard", pa.array([k] * len(t), pa.int32())))
    pq.write_table(pa.concat_tables(parts), out / "rows.parquet")
    cols = ["episode_index", "length"] + [f"videos/{c}/{x}" for c in (CAMERA, EXTERNAL)
                                          for x in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    files = sorted(glob.glob(str(droid_meta / "episodes" / "chunk-*" / "file-*.parquet")))
    pq.write_table(pa.concat_tables([pq.read_table(f, columns=cols) for f in files]), out / "droid_meta.parquet")
    print(f"index: {len(ep)} episodes, {sum(len(p) for p in parts)} rows, {len(parts)} shards -> {out}")


# ---------------------------------------------------------------- 2. one shard (in a container)

def decode_tolerant(path, t0: float, n: int, fps: float, keep) -> dict[int, "np.ndarray"]:
    """lerobot_io.decode_range's decode (one seek, then forward, the same frame timing), but a frame
    that is not there is left out instead of failing the episode."""
    import av
    import numpy as np
    from PIL import Image
    want = set(int(k) for k in keep)
    out = {}
    half = 0.5 / fps
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        if t0 > half:
            c.seek(int(max(0.0, t0 - half) / s.time_base), stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            k = int(round((fr.time - t0) * fps))
            if k < 0:
                continue
            if k >= n:
                break
            if k in want:
                im = fr.to_ndarray(format="rgb24")
                if im.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
                    im = np.asarray(Image.fromarray(im).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
                out[k] = im
    return out


def wrist_episode(job):
    """In a worker process: (episode, video path, t0, length, frames) -> JPEGs and spreads by row."""
    from PIL import Image
    ep, path, t0, length, frames = job
    try:
        imgs = decode_tolerant(path, t0, length, FPS, frames)
        err = ""
    except Exception as e:                       # a broken video: every row of the episode is missing
        imgs, err = {}, f"{type(e).__name__}: {str(e)[:200]}"
    rows = {}
    for r, f in enumerate(frames):
        im = imgs.get(int(f))
        if im is None:
            continue
        b = io.BytesIO()
        Image.fromarray(im).save(b, format="JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)
        rows[r] = (b.getvalue(), float(im.std()))
    return ep, rows, err


def index_shard(index: Path, k: int):
    """Shard k's rows (data-shard order), its episodes and DROID's video spans, from step 1's index."""
    import pyarrow.parquet as pq
    rows = pq.read_table(index / "rows.parquet", columns=["shard", "episode", "row", "frame"],
                         filters=[("shard", "=", k)])
    eps = pq.read_table(index / "episodes.parquet", filters=[("shard", "=", k)]).to_pylist()
    return rows, eps, pq.read_table(index / "droid_meta.parquet")


def pack_wrist_shard(k: int, rows, eps: list[dict], meta, out_dir: Path, workers: int, fetch) -> dict:
    """Write wrist/shard-k.tar and .parquet for data shard k. rows: the data shard's episode, row and
    frame columns in its order; eps: its episodes (episode, src_episode, length); meta: DROID's
    per-episode video spans; fetch(filename) -> local path of a DROID file."""
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t_start = time.time()
    mi = {int(e): i for i, e in enumerate(meta["episode_index"].to_pylist())}
    col = lambda name: meta[f"videos/{CAMERA}/{name}"].to_pylist()
    chunk, fidx, t0s = col("chunk_index"), col("file_index"), col("from_timestamp")
    rep_ep, rep_row, rep_frame = (rows[c].to_numpy() for c in ("episode", "row", "frame"))
    by_ep: dict[int, np.ndarray] = {}
    order = np.lexsort((rep_row, rep_ep))
    for e in np.unique(rep_ep):
        sel = order[rep_ep[order] == e]
        if not np.array_equal(rep_row[sel], np.arange(len(sel))):
            raise SystemExit(f"shard {k} episode {e}: rows are not 0 ... n-1")
        by_ep[int(e)] = rep_frame[sel]
    jobs, missing_video = [], []
    t_dl = time.time()
    for u in eps:
        e, se = int(u["episode"]), int(u["src_episode"])
        if e not in by_ep:                      # a bad episode of the store has no rows: nothing to add
            continue
        i = mi.get(se)
        if i is None or t0s[i] is None:
            missing_video.append(e)
            continue
        if int(meta["length"][i].as_py()) != int(u["length"]):
            raise SystemExit(f"shard {k} episode {e}: DROID length {meta['length'][i]} != store {u['length']}")
        name = f"videos/{CAMERA}/chunk-{chunk[i]:03d}/file-{fidx[i]:03d}.mp4"
        jobs.append((e, str(fetch(name)), float(t0s[i]), int(u["length"]), by_ep[e].tolist()))
    t_dl = time.time() - t_dl
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path, table_path = out_dir / f"shard-{k:04d}.tar", out_dir / f"shard-{k:04d}.parquet"
    tmp = tar_path.with_name(tar_path.name + f".tmp{os.getpid()}")
    got: dict[tuple[int, int], tuple[str, float]] = {}
    errors, n_bytes = [], 0
    with ProcessPoolExecutor(workers) as pool, tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
        for ep, res, err in pool.map(wrist_episode, jobs, chunksize=2):
            if err:
                errors.append(dict(episode=ep, error=err))
            for r in sorted(res):
                data, std = res[r]
                info = tarfile.TarInfo(f"{ep:07d}/{r:05d}.jpg")
                info.size, info.mtime, info.mode = len(data), 0, 0o444
                tar.addfile(info, io.BytesIO(data))
                got[(ep, r)] = (info.name, std)
                n_bytes += len(data)
    with tarfile.open(tmp, "r") as tar:
        where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
    # One row per row of the data shard, in its order.
    off, size, std = [], [], []
    for e, r in zip(rep_ep.tolist(), rep_row.tolist()):
        g = got.get((e, r))
        if g is None:
            off.append(-1), size.append(0), std.append(0.0)
        else:
            o, s = where[g[0]]
            off.append(o), size.append(s), std.append(g[1])
    table = pa.table({"episode": pa.array(rep_ep, pa.int32()), "row": pa.array(rep_row, pa.int32()),
                      "wrist_offset": pa.array(off, pa.int64()), "wrist_size": pa.array(size, pa.int32()),
                      "wrist_std": pa.array(std, pa.float32())})
    pq.write_table(table, str(table_path) + ".tmp", compression="zstd")
    os.replace(str(table_path) + ".tmp", table_path)
    os.replace(tmp, tar_path)
    have = int(pc.sum(pc.greater_equal(table["wrist_offset"], 0)).as_py() or 0)
    return dict(shard=k, rows=len(table), with_wrist=have, coverage=round(have / max(1, len(table)), 6),
                episodes=len(by_ep), missing_video=missing_video, decode_errors=errors,
                tar_bytes=tar_path.stat().st_size, jpeg_bytes=n_bytes,
                kb_per_frame=round(n_bytes / max(1, have) / 1000, 2),
                std_below_2=int((np.asarray(std)[np.asarray(off) >= 0] < 2).sum()),
                seconds=round(time.time() - t_start, 1), download_seconds=round(t_dl, 1), workers=workers)


# ---------------------------------------------------------------- Modal

try:
    import modal
except ImportError:                              # the index step runs on the box without modal
    modal = None

if modal is not None:
    DATA = "/data"
    OPI = f"{DATA}/open-pi-data"
    SOURCE = os.environ.get("OPI_WRIST_SOURCE", "droid")
    INDEX = f"{OPI}/derived/wrist/{SOURCE}/index"
    STAGE = f"{OPI}/derived/wrist/{SOURCE}/stage"                 # repo-shaped: datasets/v2/<source>/wrist/
    REPORTS = f"{OPI}/derived/wrist/{SOURCE}/reports"
    CPU, WORKERS = 4.0, 8

    app = modal.App("open-pi-droid-wrist")
    vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
    secrets = [modal.Secret.from_name("opi-hf")]
    # droid_fail: the store packed here from the Hub (pack_v2.py's own code), with its wrist sidecar
    FAIL = f"{OPI}/derived/wrist/droid_fail"
    FAIL_ROOT = f"{FAIL}/stage"                                   # repo-shaped: datasets/v2/droid_fail/
    FAIL_STORE = f"{FAIL_ROOT}/datasets/v2/droid_fail"
    RAW = "/tmp/raw/v2"                                           # a container's DROID folder: RAW/droid
    CODE = "/opt/opi/stages/06-v2-data"
    LOCAL = HERE if modal.is_local() else Path("/root")

    app = modal.App("open-pi-droid-wrist")
    vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
    secrets = [modal.Secret.from_name("opi-hf")]
    _skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0")
             .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1", "OPI_WRIST_SOURCE": SOURCE})
             .add_local_python_source("droid_wrist")
             .add_local_dir(LOCAL, CODE, ignore=_skip)
             .add_local_file(LOCAL.parent / "00-set-the-table" / "data" / "common.py",
                             "/opt/opi/stages/00-set-the-table/data/common.py"))

    def _fetch(name: str) -> Path:
        from huggingface_hub import hf_hub_download
        for attempt in range(5):
            try:
                return Path(hf_hub_download(REPO_ID, name, repo_type="dataset", revision=REVISION,
                                            local_dir=f"{RAW}/droid"))
            except Exception as e:                # noqa: BLE001
                print(f"download {name}: {type(e).__name__}, retry {attempt + 1}", flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"could not download {name}")

    @app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=6144,
                  timeout=1800, retries=1, max_containers=40)
    def shard(k: int) -> dict:
        out = Path(STAGE) / "datasets" / "v2" / SOURCE / "wrist"
        rp = Path(REPORTS) / f"shard-{k:04d}.json"
        if rp.exists() and (out / f"shard-{k:04d}.tar").exists():
            return json.loads(rp.read_text()) | {"skipped": True}
        rep = pack_wrist_shard(k, *index_shard(Path(INDEX), k), out, WORKERS, _fetch)
        rep["cpus_seen"] = len(os.sched_getaffinity(0))
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep, indent=1))
        vol.commit()
        print(json.dumps({x: rep[x] for x in ("shard", "rows", "coverage", "seconds", "download_seconds", "kb_per_frame")}))
        return rep

    @app.function(image=image, volumes={DATA: vol}, timeout=300)
    def n_fail_shards() -> int:
        return len(json.load(open(Path(FAIL_STORE) / "meta" / "plan.json"))["shards"])

    @app.function(image=image, volumes={DATA: vol}, timeout=300)
    def n_shards() -> int:
        import pyarrow.parquet as pq
        return int(max(pq.read_table(f"{INDEX}/episodes.parquet", columns=["shard"])["shard"].to_pylist())) + 1

    @app.function(image=image, volumes={DATA: vol}, timeout=600)
    def samples(picks: list) -> list:
        """picks: [shard, episode, row]; the wrist JPEG bytes (or None) of each."""
        import pyarrow.parquet as pq
        out, cache = [], {}
        base = Path(STAGE) / "datasets" / "v2" / SOURCE / "wrist"
        for k, e, r in picks:
            if k not in cache:
                t = pq.read_table(base / f"shard-{k:04d}.parquet").to_pydict()
                cache[k] = {(a, b): (o, s) for a, b, o, s in zip(t["episode"], t["row"], t["wrist_offset"], t["wrist_size"])}
            o, s = cache[k][(e, r)]
            if o < 0:
                out.append(None)
                continue
            with open(base / f"shard-{k:04d}.tar", "rb") as f:
                f.seek(o)
                out.append(f.read(s))
        return out

    @app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=2.0, memory=4096, timeout=3 * 3600)
    def upload_remote(batch_gb: float = 10.0, repo: str = HUB_REPO, stage: str = "", include: list | None = None,
                      exclude: list | None = None, readme: str = "") -> dict:
        """Send the files of a repo-shaped stage folder (include/exclude: fnmatch patterns on their
        paths) to a public Hub repository in commits of about batch_gb, one after the other; a rerun
        sends only what is missing. readme: the card text (hf_backup.py's), if given."""
        import fnmatch

        from huggingface_hub import HfApi, create_repo
        api = HfApi()
        if "/" not in repo:                       # the token's own account
            repo = f"{api.whoami()['name']}/{repo}"
        stage = Path(stage or STAGE)
        if readme:
            (stage / "README.md").write_text(readme)
        files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file() and ".tmp" not in p.name)
        ok = lambda f: (f == "README.md" or not include or any(fnmatch.fnmatch(f, g) for g in include)) and \
            not any(fnmatch.fnmatch(f, g) for g in (exclude or []))
        files = [f for f in files if ok(f)]
        create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
        if api.repo_info(repo, repo_type="dataset").private:
            print(f"note: {repo} is private", flush=True)
        have = {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True)
                if e.__class__.__name__ == "RepoFile"}
        todo = [f for f in files if have.get(f) != (stage / f).stat().st_size]
        batches, cur, cb = [], [], 0
        for f in todo:
            cur.append(f)
            cb += (stage / f).stat().st_size
            if cb >= batch_gb * 1e9:
                batches.append(cur)
                cur, cb = [], 0
        if cur:
            batches.append(cur)
        t0 = time.time()
        for i, b in enumerate(batches):
            print(f"batch {i + 1} of {len(batches)}: {len(b)} files", flush=True)
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=stage, allow_patterns=b,
                              commit_message=f"Sync {len(b)} files ({i + 1}/{len(batches)})")
        have = {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True)
                if e.__class__.__name__ == "RepoFile"}
        bad = [f for f in files if have.get(f) != (stage / f).stat().st_size]
        return dict(repo=repo, files=len(files), sent=len(todo), mismatched=len(bad),
                    bytes=sum((stage / f).stat().st_size for f in files), minutes=round((time.time() - t0) / 60, 1))

    # ---------------- droid_fail: plan, shards (external + wrist), finish

    def _code():
        if CODE not in sys.path:
            sys.path.insert(0, CODE)

    def _droid_tables(patterns: list[str]):
        from huggingface_hub import snapshot_download
        snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, local_dir=f"{RAW}/droid",
                          allow_patterns=patterns, max_workers=8)

    @app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=4.0, memory=16384, timeout=3600)
    def fail_plan() -> dict:
        """DROID's tables (meta/ and data/, about 15 GB, no video), the task map from DROID's raw failure
        metadata (FAIL/task_meta.tar, droid_task_map.py fetch), then pack_v2.make_plan for droid_fail.
        Every DROID episode has both cameras' video on the Hub (checked in the index), so the plan counts
        an episode as available when its table is here."""
        import tarfile as tf
        _code()
        import droid_task_map
        import lerobot_io
        import pack_v2
        from sources import SOURCES
        t0 = time.time()
        _droid_tables(["meta/*", "data/*"])
        t_dl = time.time() - t0
        meta_dir = Path("/tmp/task_meta")
        with tf.open(f"{FAIL}/task_meta.tar") as t:
            t.extractall(meta_dir, filter="data")
        files = list(meta_dir.rglob("metadata_*.json"))
        jdir = files[0].parent if files else meta_dir
        csv_path = Path(FAIL) / "droid_tasks.csv"
        counts = droid_task_map.build(Path(RAW) / "droid", jdir, csv_path)

        def available(self, ep, camera):
            try:
                return self.data_path(ep).exists() and camera in self.episode(ep)["video"]
            except KeyError:
                return False
        lerobot_io.LeRobotSet.available = available
        src = SOURCES["droid_fail"]
        plan = pack_v2.make_plan(src, Path(RAW), Path(FAIL_STORE), None, pack_v2.load_task_map(str(csv_path)))
        # Every planned episode must be a failure by its own first row (droid_task_map.lerobot_failures).
        failed = {int(r["episode_index"]) for r in droid_task_map.lerobot_failures(Path(RAW) / "droid")}
        planned = [u["src_episode"] for s in plan["shards"] for u in s]
        wrong = [e for e in planned if e not in failed]
        if wrong:
            raise SystemExit(f"{len(wrong)} planned episodes are not failures by their own first row, e.g. {wrong[:5]}")
        vol.commit()
        return dict(metadata_files=len(files), task_map=dict(counts), failures=len(failed), episodes=plan["episodes"],
                    shards=len(plan["shards"]), rows=sum(u["n_rows"] for s in plan["shards"] for u in s),
                    download_seconds=round(t_dl), seconds=round(time.time() - t0))

    @app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=12288,
                  timeout=2400, retries=1, max_containers=20)
    def fail_shard(k: int) -> dict:
        """pack_v2.pack_shard for droid_fail shard k (external frames, as droid was packed), then its wrist."""
        _code()
        import lerobot_io
        import pack_v2
        import pyarrow.parquet as pq
        from sources import SOURCES
        src, store = SOURCES["droid_fail"], Path(FAIL_STORE)
        wrp = Path(FAIL) / "reports" / f"shard-{k:04d}.json"
        if wrp.exists():
            return json.loads(wrp.read_text()) | {"skipped": True}
        units = json.load(open(store / "meta" / "plan.json"))["shards"][k]
        t0 = time.time()
        _droid_tables(["meta/*"])
        root = Path(RAW) / "droid"
        ds = lerobot_io.LeRobotSet(root, cameras=(EXTERNAL,))
        names = set()
        for u in units:
            names.add(ds.data_path(u["src_episode"]).relative_to(root).as_posix())
            names.add(ds.video(u["src_episode"], EXTERNAL)[0].relative_to(root).as_posix())
        for n in sorted(names):
            _fetch(n)
        t_dl = time.time() - t0
        rep = pack_v2.pack_shard(src, store, k, units, WORKERS)
        rows = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "frame"])
        eps = [dict(episode=u["episode"], src_episode=u["src_episode"], length=u["length"]) for u in units]
        meta = pq.read_table(f"{OPI}/derived/wrist/droid/index/droid_meta.parquet")
        w = pack_wrist_shard(k, rows, eps, meta, store / "wrist", WORKERS, _fetch)
        w.update(external=rep, external_download_seconds=round(t_dl, 1), total_seconds=round(time.time() - t0, 1))
        wrp.parent.mkdir(parents=True, exist_ok=True)
        wrp.write_text(json.dumps(w, indent=1))
        vol.commit()
        print(json.dumps(dict(shard=k, rows=w["rows"], coverage=w["coverage"], external_frames=rep["frames"],
                              bad=len(rep["bad_episodes"]), seconds=w["total_seconds"])), flush=True)
        return w

    @app.function(image=image, volumes={DATA: vol}, timeout=1800, cpu=2.0, memory=8192)
    def fail_finish() -> dict:
        """pack_v2.finalize (episodes.parquet, info.json), then droid's statistics borrowed (stats_v2.py),
        with droid's stats.json at FAIL/sibling/droid/meta/stats.json."""
        _code()
        import pack_v2
        import stats_v2
        from common import atomic_write_json
        from sources import SOURCES
        store = Path(FAIL_STORE)
        plan = json.load(open(store / "meta" / "plan.json"))
        info = pack_v2.finalize(SOURCES["droid_fail"], store, plan)
        b = stats_v2.borrowed(store, Path(FAIL) / "sibling")
        if b is None:
            raise SystemExit("droid's stats.json is not at FAIL/sibling/droid/meta/stats.json")
        atomic_write_json(store / "meta" / "stats.json", b)
        reps = [json.loads(p.read_text()) for p in sorted((Path(FAIL) / "reports").glob("shard-*.json"))]
        rows, have = sum(r["rows"] for r in reps), sum(r["with_wrist"] for r in reps)
        vol.commit()
        return dict(info={k: info[k] for k in ("episodes", "frames", "bad_episodes", "shards", "jpeg_gb", "failures")},
                    inside_share=b.get("inside_share"), wrist_rows=rows, with_wrist=have,
                    wrist_coverage=round(have / max(1, rows), 6),
                    wrist_gb=round(sum(r["tar_bytes"] for r in reps) / 1e9, 2),
                    wrist_decode_errors=sum(len(r["decode_errors"]) for r in reps))

    @app.function(image=image, secrets=secrets, cpu=2.0, memory=4096, timeout=900)
    def repack_check(units: list) -> list:
        """The external JPEGs pack_v2.pack_episode makes here for some of droid's own episodes (units:
        episode, src_episode, length, step), as SHA-1s, to compare with the box's store byte for byte."""
        import hashlib
        _code()
        import lerobot_io
        import pack_v2
        _droid_tables(["meta/*"])
        root = Path(RAW) / "droid"
        ds = lerobot_io.LeRobotSet(root, cameras=(EXTERNAL,))
        out = []
        for u in units:
            _fetch(ds.data_path(u["src_episode"]).relative_to(root).as_posix())
            _fetch(ds.video(u["src_episode"], EXTERNAL)[0].relative_to(root).as_posix())
            r = pack_v2.pack_episode(("droid", dict(u, root=str(root), camera=EXTERNAL, fps=FPS)))
            out.append([hashlib.sha1(j).hexdigest() for j in r["jpegs"]] if "jpegs" in r else r)
        return out

    @app.function(image=image, volumes={DATA: vol}, timeout=600)
    def fail_samples(picks: list) -> list:
        """picks: [shard, episode, row]; (external, wrist) JPEG bytes of each from the droid_fail store."""
        import pyarrow.parquet as pq
        store, out, cache = Path(FAIL_STORE), [], {}
        for k, e, r in picks:
            if k not in cache:
                d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "jpeg_offset", "jpeg_size"]).to_pydict()
                w = pq.read_table(store / "wrist" / f"shard-{k:04d}.parquet").to_pydict()
                cache[k] = ({(a, b): (o, s) for a, b, o, s in zip(d["episode"], d["row"], d["jpeg_offset"], d["jpeg_size"])},
                            {(a, b): (o, s) for a, b, o, s in zip(w["episode"], w["row"], w["wrist_offset"], w["wrist_size"])})
            pair = []
            for table, tar in zip(cache[k], (store / "frames", store / "wrist")):
                o, s = table[(e, r)]
                if o < 0:
                    pair.append(None)
                    continue
                with open(tar / f"shard-{k:04d}.tar", "rb") as f:
                    f.seek(o)
                    pair.append(f.read(s))
            out.append(pair)
        return out

    @app.function(image=image, volumes={DATA: vol}, timeout=600)
    def summary() -> dict:
        reps = [json.loads(p.read_text()) for p in sorted(Path(REPORTS).glob("shard-*.json"))]
        rows = sum(r["rows"] for r in reps)
        have = sum(r["with_wrist"] for r in reps)
        return dict(shards=len(reps), rows=rows, with_wrist=have, coverage=round(have / max(1, rows), 6),
                    tar_gb=round(sum(r["tar_bytes"] for r in reps) / 1e9, 2),
                    missing_video_episodes=sum(len(r["missing_video"]) for r in reps),
                    decode_errors=sum(len(r["decode_errors"]) for r in reps),
                    std_below_2=sum(r["std_below_2"] for r in reps),
                    container_seconds=round(sum(r["seconds"] for r in reps)))

    @app.local_entrypoint()
    def pilot(k: int = 0):
        print(json.dumps(shard.remote(k), indent=1))

    @app.local_entrypoint()
    def run(first: int = 0, last: int = -1):
        n = n_shards.remote()
        ks = list(range(first, n if last < 0 else last + 1))
        print(f"{SOURCE}: shards {ks[0]} ... {ks[-1]} of {n}")
        for rep in shard.map(ks, return_exceptions=True):
            if isinstance(rep, Exception):
                print("shard failed:", type(rep).__name__, str(rep)[:300])
        print(json.dumps(summary.remote(), indent=1))

    @app.local_entrypoint()
    def upload(batch_gb: float = 10.0):
        print(json.dumps(upload_remote.remote(batch_gb, HUB_REPO, STAGE, ["datasets/v2/droid/wrist/*"]), indent=1))

    @app.local_entrypoint()
    def fail(step: str = "plan", first: int = 0, last: int = -1):
        """droid_fail: --step plan, then shards (--first/--last), then finish."""
        if step == "plan":
            print(json.dumps(fail_plan.remote(), indent=1))
        elif step == "shards":
            n = n_fail_shards.remote()
            ks = list(range(first, n if last < 0 else last + 1))
            print(f"droid_fail: shards {ks[0]} ... {ks[-1]} of {n}", flush=True)
            for rep in fail_shard.map(ks, return_exceptions=True):
                if isinstance(rep, Exception):
                    print("shard failed:", type(rep).__name__, str(rep)[:300], flush=True)
        elif step == "finish":
            print(json.dumps(fail_finish.remote(), indent=1))
        else:
            raise SystemExit("--step plan | shards | finish")

    @app.local_entrypoint()
    def fail_upload(store_readme: str, wrist_readme: str, batch_gb: float = 10.0):
        """The droid_fail store and its wrist sidecar, to their two public repositories (cards from files)."""
        print(json.dumps(upload_remote.remote(batch_gb, "open-pi-v2-droid-fail", FAIL_ROOT,
                                              ["datasets/v2/droid_fail/*"],
                                              ["datasets/v2/droid_fail/meta/plan.json", "datasets/v2/droid_fail/wrist/*"],
                                              open(store_readme).read()), indent=1))
        print(json.dumps(upload_remote.remote(batch_gb, "open-pi-v2-droid-fail-wrist", FAIL_ROOT,
                                              ["datasets/v2/droid_fail/wrist/*"], [], open(wrist_readme).read()), indent=1))

    @app.local_entrypoint()
    def repack(units: str, out: str):
        json.dump(repack_check.remote(json.load(open(units))), open(out, "w"))

    @app.local_entrypoint()
    def fail_eye(picks: str, out: str):
        import base64
        ps = json.load(open(picks))
        got = fail_samples.remote([p[:3] for p in ps])
        enc = lambda g: base64.b64encode(g).decode() if g else None
        json.dump({f"{p[0]}/{p[1]}/{p[2]}": [enc(a), enc(b)] for p, (a, b) in zip(ps, got)}, open(out, "w"))

    @app.local_entrypoint()
    def eye(picks: str, out: str):
        """For the check by eye: the wrist JPEGs of picks (a JSON list of [shard, episode, row, ...])."""
        import base64
        ps = json.load(open(picks))
        got = samples.remote([p[:3] for p in ps])
        json.dump({f"{p[0]}/{p[1]}/{p[2]}": (base64.b64encode(g).decode() if g else None) for p, g in zip(ps, got)},
                  open(out, "w"))

    @app.local_entrypoint()
    def report():
        print(json.dumps(summary.remote(), indent=1))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index", help="on the box: the store's row index and DROID's video spans")
    a.add_argument("--store", required=True)
    a.add_argument("--droid-meta", required=True, help="DROID's meta/ folder (meta/episodes/chunk-*/file-*.parquet)")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass
    build_index(Path(args.store).expanduser(), Path(args.droid_meta).expanduser(), Path(args.out).expanduser())


if __name__ == "__main__":
    main()
