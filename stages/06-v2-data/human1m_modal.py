"""Pack the Human-1M slice (human1m.py) on Modal CPU containers, onto the volume.

The bucket is still being changed, so nothing is read from it twice: `index` reads the tables of a random part of every
batch and keeps the 30 Hz hand and head poses of each episode's best window; `shards` copies the chosen windows'
video, cut at key frames and never re-encoded, into raw/v2/human1m/copies (one tar a shard, with the SHA-256 of
every copy and the size, date and content hash the bucket gave for the file it came from), and packs from the copies.
A shard that is packed again reads its copy.

Run from the repo root with MODAL_ENVIRONMENT set:
  modal run stages/06-v2-data/human1m_modal.py::index --only 2 --files 1          # a pilot: two batches of each source
  modal run --detach stages/06-v2-data/human1m_modal.py::index                    # every batch (a done one is skipped)
  modal run stages/06-v2-data/human1m_modal.py::plan --source human1m_real --hours 350
  modal run --detach stages/06-v2-data/human1m_modal.py::shards --source human1m_real
  modal run --detach stages/06-v2-data/human1m_modal.py::wrists --source human1m_studio     # its wrist pair alone
  modal run stages/06-v2-data/human1m_modal.py::finish --source human1m_real
  modal run stages/06-v2-data/human1m_modal.py::overlays --source human1m_real --out overlay.png
  modal run --detach stages/06-v2-data/human1m_modal.py::egodex_poses             # the pose sidecar of the EgoDex store
  modal run stages/06-v2-data/human1m_modal.py::finish --source egodex
  modal run stages/06-v2-data/human1m_modal.py::stats                             # one normalisation for the three
`<source>_pilot` is a pilot store of a source. Start a detached run with nohup and a log file. CPU containers only,
each with a timeout; they stop when their work is done.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = "/data"
BASE = f"{DATA}/open-pi-data"
STORES = f"{BASE}/v2-gates/datasets/v2"               # beside the other v2 stores
RAW = f"{BASE}/raw/v2/human1m"
CODE = "/opt/opi/stages/06-v2-data"
BUCKET = "nvidia/human-1m-100k-oss"
TREE = "release-staging/oss_100k_v1/vendors"
WORKERS = 8
SOURCES_1M = ("human1m_real", "human1m_studio")

app = modal.App("open-pi-human1m")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("opi-hf")]
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "h5py==3.16.0", "requests==2.33.1")
         .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}))
if modal.is_local():
    image = (image.add_local_dir(HERE, CODE, ignore=_skip)
             .add_local_file(HERE.parent / "00-set-the-table" / "data" / "common.py",
                             "/opt/opi/stages/00-set-the-table/data/common.py"))


def _code():
    for p in (CODE, "/opt/opi/stages/00-set-the-table/data"):
        if p not in sys.path:
            sys.path.insert(0, p)


def source_of(store: str) -> str:
    return store.removesuffix("_pilot")


# ---------- the bucket ----------
def _request(url: str, **kw):
    """A request to the Hub that waits out its quota. The token goes to the Hub only, never to a redirect's host."""
    import requests
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    for k in range(30):
        try:
            r = requests.get(url, headers={"Authorization": f"Bearer {tok}"} if tok else {}, allow_redirects=False, timeout=60, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                r.close()
                time.sleep(min(120, int(r.headers.get("retry-after") or 10 * (k + 1))) + zlib.crc32(url.encode()) % 7)
                continue
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(min(60, 3 * (k + 1)))
    raise RuntimeError(f"no answer for {url.rsplit('/', 1)[-1]}")


def listing(path: str, recursive: bool = False) -> list[dict]:
    from urllib.parse import quote
    url, out = f"https://huggingface.co/api/buckets/{BUCKET}/tree/{quote(path)}?recursive={str(recursive).lower()}&limit=1000", []
    while url:
        r = _request(url)
        out += r.json()
        url = r.links.get("next", {}).get("url")
    return out


def address(path: str) -> str:
    """Where a file's bytes really are: the signed address the Hub answers with."""
    url = f"https://huggingface.co/buckets/{BUCKET}/resolve/{path}"
    r = _request(url, stream=True)
    r.close()
    return r.headers["location"] if r.is_redirect else url


def whole(path: str) -> bytes:
    import requests
    for k in range(6):
        try:
            r = requests.get(address(path), timeout=300)
            r.raise_for_status()
            if len(r.content) == int(r.headers.get("content-length", len(r.content))):
                return r.content
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError, requests.exceptions.ChunkedEncodingError) as e:
            print(f"{path.rsplit('/', 1)[-1]}: {type(e).__name__}, again", flush=True)
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"could not read {path}")


@app.function(image=image, secrets=secrets, cpu=0.5, memory=1024, timeout=600)
def batches(source: str) -> list[str]:
    _code()
    import human1m as M
    return sorted(x["path"] for x in listing(f"{TREE}/{M.VENDOR[source]}") if x["type"] == "directory")


# ---------- candidates ----------
def _rank(*x) -> int:
    return zlib.crc32("/".join(map(str, x)).encode())


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=2.0, memory=12288, timeout=3600, retries=2, max_containers=24)
def index_batch(source: str, path: str, files: int, n_shards: int) -> dict:
    """The candidates of one batch: `files` of its data tables over at most n_shards of its shards, half of them the
    ones with the most real step texts, the rest at random."""
    _code()
    import hand_pose as H
    import human1m as M
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    batch, main = path.rsplit("/", 1)[1], M.MAIN[source]
    out, poses = Path(RAW) / "index" / source / f"{batch}.json", Path(RAW) / "poses" / source / f"{batch}.parquet"
    if out.exists() and (n := json.loads(out.read_text()))["files_asked"] >= files:
        return n["report"]
    t0 = time.time()
    shards = sorted((x["path"] for x in listing(f"{path}/v0") if x["type"] == "directory"), key=lambda p: _rank("shard", p))
    table = lambda p: pq.read_table(io.BytesIO(whole(p)))
    chosen = []
    rep = dict(batch=batch, shards=len(shards), episodes=0, short=0, poor=0, hands_not_seen=0, nobody_moves=0, kept=0, real_steps=0, hours=0.0, zero_hand={}, note="")
    for sp in shards:
        if len(chosen) >= n_shards:
            break
        info = json.loads(whole(f"{sp}/meta/info.json"))
        cams = [k for k in info["features"] if k.startswith("observation.images.")]
        if any(f"observation.images.{c}" not in cams for c in (main, *M.WRISTS[source])) or f"observation.images.main_right" not in cams:
            rep["note"] = "cameras: " + ", ".join(sorted(c.rsplit(".", 1)[1] for c in cams))
            return rep                                # a mono or wristless batch of the studio
        chosen.append(sp)
    rows, tables, seen_masks = [], [], {"left": [0, 0], "right": [0, 0]}
    for k, sp in enumerate(chosen):
        meta = [x["path"] for x in listing(f"{sp}/meta", True) if x["type"] == "file"]
        ep = pa.concat_tables([table(p) for p in meta if "/episodes/" in p], promote_options="permissive")
        ep = ep.select([c for c in ep.column_names if not c.startswith("stats/")]).to_pylist()
        text = {}
        for kind in ("tasks", "subtasks", "scenes", "environments"):
            t = pa.concat_tables([table(p) for p in meta if p.endswith(f"/{kind}.parquet")], promote_options="permissive")
            key = kind[:-1]
            text[kind] = dict(zip(t[f"{key}_index"].to_pylist(), t[key].to_pylist()))
            if kind == "subtasks":
                by: dict[int, set] = {}
                for e, s in zip(t["episode_index"].to_pylist(), t["subtask"].to_pylist()):
                    by.setdefault(e, set()).add(s)
        ntext = {e: len(v - set(text["tasks"].values())) for e, v in by.items()}
        per: dict[tuple, list] = {}
        for e in ep:
            per.setdefault((e["data/chunk_index"], e["data/file_index"]), []).append(e)
        want = files // len(chosen) + (k < files % len(chosen))
        rich = sorted(per, key=lambda f: (-np.mean([ntext.get(e["episode_index"], 0) >= 2 for e in per[f]]).round(1), _rank(sp, f)))
        take = [f for f in rich if any(ntext.get(e["episode_index"], 0) >= 2 for e in per[f])][: (want + 1) // 2]
        take += sorted((f for f in per if f not in take), key=lambda f: _rank("any", sp, f))[: want - len(take)]
        vids = {x["path"]: x for c in (main, *M.WRISTS[source]) for x in listing(f"{sp}/videos/observation.images.{c}", True) if x["type"] == "file"}
        for f in take:
            t = pq.read_table(io.BytesIO(whole(f"{sp}/data/chunk-{f[0]:03d}/file-{f[1]:03d}.parquet")), columns=[
                "episode_index", "frame_index", "task_index", "subtask_index", "scene_index", "environment_index", "scene_id", "collector_id",
                "observation.state.hand_left_cam", "observation.state.hand_right_cam", "observation.state.camera_position",
                "observation.state.camera_rotation", "left_hand_mask", "right_hand_mask"])
            eps = t["episode_index"].to_numpy()
            arr = lambda x, c, *s: x[c].combine_chunks().flatten().to_numpy().reshape(len(x), *s)
            for e in per[f]:
                at = np.flatnonzero(eps == e["episode_index"])
                rep["episodes"] += 1
                if len(at) != e["length"] or at[-1] - at[0] + 1 != len(at) or e["length"] < M.SHORTEST_S * M.FPS:
                    rep["short"] += 1
                    continue
                x = t.slice(int(at[0]), len(at))
                if not np.array_equal(x["frame_index"].to_numpy(), np.arange(len(x))):
                    rep["short"] += 1
                    continue
                q = arr(x, "observation.state.camera_rotation", 4).astype(np.float64)
                if not np.isfinite(q).all() or (np.linalg.norm(q, axis=1) < 0.5).any():
                    rep["poor"] += 1
                    continue
                Rc, C = H.quat_to_matrix(q), arr(x, "observation.state.camera_position", 3).astype(np.float64)
                ok, speed = np.zeros((len(x), 2), bool), np.zeros((len(x), 2))
                for h, side in enumerate(("left", "right")):
                    K = arr(x, f"observation.state.hand_{side}_cam", 21, 3)
                    m = x[f"{side}_hand_mask"].to_numpy() == 1
                    seen_masks[side][0] += int(m.sum())
                    seen_masks[side][1] += int((np.abs(K[m]).sum((1, 2)) == 0).sum())
                    ok[:, h] = H.plausible(K, m)
                    w = np.einsum("nij,nj->ni", Rc, np.nan_to_num(K[:, 0])) + C
                    speed[3:, h] = np.linalg.norm(w[3:] - w[:-3], axis=1) * M.FPS / 3
                got = M.window(ok, speed, e["episode_id"])
                if isinstance(got, str):
                    rep["short" if got == "short" else got] += 1
                    continue
                a, n, facts = got
                one = lambda c: x[c][a].as_py()
                sub, task = x["subtask_index"].to_numpy(), text["tasks"].get(one("task_index"), "")
                firsts, names, real = M.steps([text["subtasks"].get(int(s), "") for s in sub], task)
                r, s = M.window_steps(firsts, names, a, n)
                v = {}
                for c in (main, *M.WRISTS[source]):
                    b = f"videos/observation.images.{c}"
                    p = f"{sp}/{b}/chunk-{e[f'{b}/chunk_index']:03d}/file-{e[f'{b}/file_index']:03d}.mp4"
                    if p in vids:
                        y = vids[p]
                        v[c] = dict(path=p, t0=float(e[f"{b}/from_timestamp"]), size=y["size"], xet=y.get("xetHash"), date=y.get("mtime"))
                if len(v) < 1 + len(M.WRISTS[source]):
                    rep["poor"] += 1
                    continue
                K = e.get(f"camera_intrinsics/{main}")
                rows.append(dict(id=e["episode_id"], batch=batch, shard=sp.rsplit("/", 1)[1], episode_index=e["episode_index"], length=e["length"],
                                 a=a, n=n, facts=facts, collector=str(one("collector_id")), scene=str(one("scene_id")),
                                 place=str(text["scenes"].get(one("scene_index"), "")), environment=str(text["environments"].get(one("environment_index"), "")),
                                 text=task, steps=[r, s], real_steps=real, videos=v, camera=[float(z) for z in K] if K is not None else None))
                y = x.slice(a, n)
                tables.append(pa.table({"id": pa.array([e["episode_id"]] * n), "frame": y["frame_index"].cast(pa.int32()),
                                        "left": y["observation.state.hand_left_cam"], "right": y["observation.state.hand_right_cam"],
                                        "left_mask": y["left_hand_mask"].cast(pa.int8()), "right_mask": y["right_hand_mask"].cast(pa.int8()),
                                        "cam_pos": y["observation.state.camera_position"], "cam_quat": y["observation.state.camera_rotation"]}).combine_chunks())
    for r in rows:
        r["poses"] = f"poses/{source}/{batch}.parquet"
    rep.update(kept=len(rows), real_steps=sum(r["real_steps"] for r in rows), hours=round(sum(r["n"] for r in rows) / M.FPS / 3600, 2),
               zero_hand={k: round(z / max(n, 1), 4) for k, (n, z) in seen_masks.items()}, seconds=round(time.time() - t0))
    out.parent.mkdir(parents=True, exist_ok=True)
    poses.parent.mkdir(parents=True, exist_ok=True)
    if tables:
        tmp = Path("/tmp/poses.parquet")
        with pq.ParquetWriter(tmp, tables[0].schema, compression="zstd") as w:
            for t in tables:                          # one row group a window, so a shard reads only its own
                w.write_table(t, row_group_size=len(t))
        shutil.copyfile(tmp, poses)
    out.write_text(json.dumps(dict(files_asked=files, report=rep, rows=rows)))
    vol.commit()
    print(json.dumps(rep), flush=True)
    return rep


@app.local_entrypoint()
def index(only: int = 0, files: int = 0, source: str = ""):
    for s in [source] if source else SOURCES_1M:
        ps = batches.remote(s)
        ps = ps[:: max(1, len(ps) // only)][:only] if only else ps
        n, m = files or (8 if s == "human1m_real" else 36), 3 if s == "human1m_real" else 12
        tot, bad = dict(episodes=0, short=0, poor=0, hands_not_seen=0, nobody_moves=0, kept=0, real_steps=0, hours=0.0), 0
        for r in index_batch.starmap([(s, p, n, m) for p in ps], return_exceptions=True):
            if isinstance(r, Exception):
                bad += 1
                print(f"batch failed: {type(r).__name__} {str(r)[:300]}", flush=True)
                continue
            for k in tot:
                tot[k] += r[k]
        print(f"{s}: {len(ps) - bad} of {len(ps)} batches; {json.dumps(tot)}", flush=True)


# ---------- the plan ----------
@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=16384, timeout=1800)
def plan_remote(store: str, hours: float, caps: dict, steps_share: float, write: bool) -> dict:
    _code()
    import human1m as M
    import numpy as np
    import pack_v2
    source, out = source_of(store), Path(STORES) / store
    if write and list((out / "reports").glob("shard-*.json")):
        raise SystemExit(f"{store} has packed shards: remove it to plan again")
    got = [json.loads(p.read_text()) for p in sorted((Path(RAW) / "index" / source).glob("*.json"))]
    rows, seen = [], set()
    for g in got:
        for r in g["rows"]:
            if r["id"] not in seen:                   # an episode can sit in two shards of a batch
                seen.add(r["id"])
                rows.append(r)
    verbs = M.verbs_in([r["text"] for r in rows])
    no_order, texts = 0, []
    for r in rows:
        r["command"] = M.command(r["text"], verbs)
        r["steps"][1] = [M.command(t, verbs) if M._LEAD.match(t) else t for t in r["steps"][1]]
        r["task"] = r["command"]
        no_order += not r["command"]
    rows = [r for r in rows if r["command"]]
    picked = M.pick(rows, hours, caps, steps_share)
    h = lambda x: sum(r["n"] for r in x) / M.FPS / 3600
    def top(key):
        c: dict[str, float] = {}
        for r in picked:
            c[r[key]] = c.get(r[key], 0) + r["n"] / M.FPS / 3600
        v = sorted(c.values(), reverse=True)
        return dict(count=len(c), most_hours=round(v[0], 2), median_hours=round(float(np.median(v)), 3)) if v else {}
    shards = M.make_plan(source, picked, pack_v2.SHARD_FRAMES)
    reports = [g["report"] for g in got]
    zero = {k: round(float(np.mean([r["zero_hand"][k] for r in reports if r["zero_hand"]])), 4) for k in ("left", "right")}
    rep = dict(batches=sum(bool(g["rows"]) for g in got), episodes_read=sum(r["episodes"] for r in reports), too_short=sum(r["short"] for r in reports),
               broken=sum(r["poor"] for r in reports), hands_not_seen=sum(r["hands_not_seen"] for r in reports),
               nobody_moves=sum(r["nobody_moves"] for r in reports), candidates=len(rows), candidate_hours=round(h(rows), 1), no_command=no_order,
               zero_hands_where_mask_says_seen=zero, picked=len(picked), hours=round(h(picked), 2), collectors=top("collector"), scenes=top("scene"),
               tasks=top("task"), picked_batches=top("batch"), places=len({r["place"] for r in picked}),
               real_step_episodes=round(float(np.mean([r["real_steps"] for r in picked])), 4),
               steps_in_real=round(float(np.mean([len(r["steps"][0]) for r in picked if r["real_steps"]] or [0])), 1),
               both_hands=round(float(np.mean([r["facts"]["both"] for r in picked])), 4), any_hand=round(float(np.mean([r["facts"]["any"] for r in picked])), 4),
               caps=caps, shards=len(shards))
    if write:
        from sources import SOURCES
        src = SOURCES[source]
        pack_v2.atomic_write_json(out / "meta" / "plan.json", dict(format=pack_v2.FORMAT, source=source, repo=src.repo, revision=src.revision,
                                                                   episodes=len(picked), report=rep, shards=shards))
        pack_v2.atomic_write_json(out / "meta" / "cameras.json", {r["id"]: r["camera"] for r in picked if r["camera"]})
        vol.commit()
    g = np.random.default_rng(0)
    for i in g.permutation(len(picked))[:25]:
        r = picked[i]
        texts.append([r["text"], r["command"], r["steps"][1][:5]])
    return dict(report=rep, texts=texts, verbs=len(verbs))


@app.local_entrypoint()
def plan(source: str, hours: float, collector_cap: float = 2.0, scene_cap: float = 2.0, task_cap: float = 0.5, steps_share: float = 0.5, write: int = 1):
    print(json.dumps(plan_remote.remote(source, hours, dict(collector=collector_cap, scene=scene_cap, task=task_cap), steps_share, bool(write)),
                     indent=1, ensure_ascii=False))


# ---------- copying and packing ----------
def _fetch(source: str, units: list[dict], k: int, store: str) -> tuple[Path, dict]:
    """The shard's windows in a local folder: from the copy on the volume, or cut out of the bucket's files and
    copied there."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    import human1m as M
    local, tar = Path("/tmp/human1m") / f"{store}-{k}", Path(RAW) / "copies" / store / f"shard-{k:04d}.tar"
    man = tar.with_suffix(".json")
    shutil.rmtree(local, ignore_errors=True)
    local.mkdir(parents=True)
    if man.exists() and tar.exists():
        with tarfile.open(tar) as t:
            t.extractall(local, filter="data")
        return local, json.loads(man.read_text())

    def one(job):
        u, c = job
        v, out = u["videos"][c], local / u["src_episode"] / f"{c}.mkv"
        out.parent.mkdir(exist_ok=True)
        t0 = v["t0"] + u["a"] / M.FPS
        for j in range(5):
            try:
                M.cut(M.Remote(address(v["path"]), v["size"]), t0, t0 + u["length"] / M.FPS, out)
                b = out.read_bytes()
                return dict(episode=u["src_episode"], camera=c, from_file=v["path"], file_bytes=v["size"], file_xet_hash=v["xet"], file_date=v["date"],
                            seconds=[round(t0, 4), round(t0 + u["length"] / M.FPS, 4)], bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
            except Exception as e:                    # noqa: BLE001
                err = f"{type(e).__name__}: {str(e).split(chr(39))[0][:160]}"
                time.sleep(2 * (j + 1))
        return dict(episode=u["src_episode"], camera=c, from_file=v["path"], error=err)
    with ThreadPoolExecutor(24) as ex:
        rows = list(ex.map(one, [(u, c) for u in units for c in u["videos"]]))
    lost = [r["error"] for r in rows if "error" in r]
    if len(lost) > 0.02 * len(rows):                  # nothing is kept of a shard with holes: the next try starts again
        raise RuntimeError(f"{len(lost)} of {len(rows)} windows could not be copied, e.g. {lost[0]}")
    tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"/tmp/{store}-{k}.tar")
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as t:
        for r in rows:
            if "error" not in r:
                p = local / r["episode"] / f"{r['camera']}.mkv"
                info = tarfile.TarInfo(f"{r['episode']}/{r['camera']}.mkv")
                info.size, info.mtime, info.mode = p.stat().st_size, 0, 0o444
                with open(p, "rb") as f:
                    t.addfile(info, f)
    shutil.copyfile(tmp, tar)
    tmp.unlink()
    m = dict(bucket=BUCKET, files=rows, bytes=sum(r.get("bytes", 0) for r in rows), failed=sum("error" in r for r in rows))
    man.write_text(json.dumps(m))
    vol.commit()
    return local, m


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=8.0, memory=16384, timeout=5400, retries=1, max_containers=16,
              ephemeral_disk=524288)
def shard(store: str, k: int) -> dict:
    _code()
    import human1m as M
    import pack_v2
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yam
    from sources import SOURCES
    source, out, t0 = source_of(store), Path(STORES) / store, time.time()
    done = out / "reports" / f"copied-shard-{k:04d}.json"
    if done.exists():
        return dict(json.loads(done.read_text()), skipped=True)
    units = json.loads((out / "meta" / "plan.json").read_text())["shards"][k]
    raw30 = Path(RAW) / "poses30" / store / f"shard-{k:04d}.parquet"
    if not raw30.exists():                            # the shard's own 30 Hz poses, out of the candidates'
        parts, want = [], {}
        for u in units:
            want.setdefault(u["poses"], set()).add(u["src_episode"])
        for f, ids in want.items():
            pf = pq.ParquetFile(Path(RAW) / f)
            i = pf.schema_arrow.get_field_index("id")
            for g in range(pf.num_row_groups):
                if pf.metadata.row_group(g).column(i).statistics.min in ids:
                    parts.append(pf.read_row_group(g))
        raw30.parent.mkdir(parents=True, exist_ok=True)
        pack_v2.write_parquet(pa.concat_tables(parts), raw30)
    local, man = _fetch(source, units, k, store)
    t1 = time.time()
    os.environ["OPI_HUMAN1M_RAW"] = str(local)
    rep = pack_v2.pack_shard(SOURCES[source], out, k, units, WORKERS, packer=M.pack_episode)
    r = dict(shard=k, episodes=rep["episodes"], frames=rep["frames"], kb=rep["kb_per_frame"], bad=rep["bad_episodes"][:5], n_bad=len(rep["bad_episodes"]),
             copy_gb=round(man["bytes"] / 1e9, 2), copy_failed=man["failed"], fetch_s=round(t1 - t0))
    if M.WRISTS[source]:
        w = yam.pack_wrist_shard(source, out, k, units, WORKERS, worker=M.wrist_episode)     # wrist_left/ and wrist_right/
        r.update(wrist=w["with_wrist"], wrist_gb=round(w["tar_bytes"] / 1e9, 2), wrist_missing=list(w["missing_why"].values())[:3])
    r["poses"] = _poses(store, k, units)
    r["seconds"] = round(time.time() - t0)
    shutil.rmtree(local, ignore_errors=True)
    done.write_text(json.dumps(r))
    vol.commit()
    print(json.dumps(r), flush=True)
    return r


def _poses(store: str, k: int, units: list[dict]) -> dict:
    """pose/shard-XXXX.parquet of a packed shard, from its 30 Hz poses."""
    import hand_pose as H
    import human1m as M
    import numpy as np
    import pyarrow.parquet as pq
    out = Path(STORES) / store
    d = pq.read_table(out / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row"])
    ep, row = d["episode"].to_numpy(), d["row"].to_numpy()
    raw = pq.read_table(Path(RAW) / "poses30" / store / f"shard-{k:04d}.parquet").combine_chunks()
    ids = np.asarray(raw["id"].to_pylist(), object)
    cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    where = {ids[a]: (int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])}
    wrist, head, ok = np.zeros((len(d), 14), np.float32), np.zeros((len(d), 6), np.float32), np.zeros((len(d), 2), bool)
    by = {u["episode"]: u for u in units}
    for e in np.unique(ep):
        u, at = by[int(e)], np.flatnonzero(ep == e)
        a, b = where[u["src_episode"]]
        p = M.poses_of(raw.slice(a, b - a), u)
        wrist[at], head[at], ok[at] = p["wrist"][row[at]], p["head"][row[at]], p["hand_ok"][row[at]]
    H.write_sidecar(out / H.POSE_DIR / f"shard-{k:04d}.parquet", ep, row, wrist, head, ok)
    return dict(left=round(float(ok[:, 0].mean()), 3), right=round(float(ok[:, 1].mean()), 3), both=round(float(ok.all(1).mean()), 3))


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=8192, timeout=1800, max_containers=24)
def poses_shard(store: str, k: int) -> dict:
    _code()
    r = _poses(store, k, json.loads((Path(STORES) / store / "meta" / "plan.json").read_text())["shards"][k])
    vol.commit()
    return r


@app.function(image=image, volumes={DATA: vol}, timeout=300)
def n_shards(path: str) -> int:
    return len(json.loads((Path(path) / "meta" / "plan.json").read_text())["shards"])


def _map(fn, jobs, what: str):
    bad = 0
    for r in fn.starmap(jobs, return_exceptions=True):
        bad += isinstance(r, Exception)
        print(f"failed: {type(r).__name__} {str(r)[:300]}" if isinstance(r, Exception) else json.dumps(r), flush=True)
    print(f"{what}: {len(jobs) - bad} of {len(jobs)} shards done", flush=True)


@app.local_entrypoint()
def shards(source: str, first: int = 0, last: int = -1):
    n = n_shards.remote(f"{STORES}/{source}")
    _map(shard, [(source, k) for k in range(first, n if last < 0 else last + 1)], source)


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=8.0, memory=16384, timeout=5400, retries=1, max_containers=16,
              ephemeral_disk=524288)
def wrist_shard(store: str, k: int) -> dict:
    """The wrist pair of a packed shard, from the clips' copies on the volume; nothing else of the store changes."""
    _code()
    import human1m as M
    import wrist_pair
    source, out, t0 = source_of(store), Path(STORES) / store, time.time()
    if wrist_pair.done(out, k):
        return dict(shard=k, skipped=True)
    units = json.loads((out / "meta" / "plan.json").read_text())["shards"][k]
    local, _ = _fetch(source, units, k, store)
    os.environ["OPI_HUMAN1M_RAW"] = str(local)
    w = wrist_pair.pack_shard(source, out, k, units, WORKERS, M.wrist_episode)
    vol.commit()
    shutil.rmtree(local, ignore_errors=True)
    r = dict(shard=k, rows=w["rows"], with_both=w["with_both"], gb=round(w["tar_bytes"] / 1e9, 2),
             missing=list(w["missing_why"].items())[:3], against_stitched=w["against_stitched"], seconds=round(time.time() - t0))
    print(json.dumps(r), flush=True)
    return r


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=1800)
def wrist_finish_remote(store: str) -> dict:
    _code()
    import human1m as M
    import wrist_pair
    w = wrist_pair.info(source_of(store), Path(STORES) / store, [f"observation.images.{x}" for x in M.WRISTS[source_of(store)]])
    vol.commit()
    return w


@app.local_entrypoint()
def wrists(source: str = "human1m_studio", first: int = 0, last: int = -1):
    n = n_shards.remote(f"{STORES}/{source}")
    _map(wrist_shard, [(source, k) for k in range(first, n if last < 0 else last + 1)], source)
    if last < 0 and first == 0:
        print(json.dumps(wrist_finish_remote.remote(source), indent=1))


@app.local_entrypoint()
def poses(source: str):
    """The pose sidecars again (after a change to hand_pose.py): no download, no pictures."""
    _map(poses_shard, [(source, k) for k in range(n_shards.remote(f"{STORES}/{source}"))], source)


# ---------- EgoDex's poses ----------
EGODEX = f"{BASE}/datasets/v2/egodex"


@app.function(image=image, volumes={DATA: vol}, cpu=4.0, memory=8192, timeout=3 * 3600, retries=2, max_containers=12)
def egodex_shard(k: int, again: bool = False) -> dict:
    """The pose sidecar of one EgoDex shard, from the transforms of its clips' annotation files, read again from the
    archives by the entries the plan names. The pictures stay as they are packed."""
    _code()
    from concurrent.futures import ProcessPoolExecutor

    import hand_pose as H
    import numpy as np
    import pyarrow.parquet as pq
    p = Path(EGODEX) / H.POSE_DIR / f"shard-{k:04d}.parquet"
    d = pq.read_table(Path(EGODEX) / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "frame"])
    if again or not p.exists():
        by = {u["episode"]: u for u in json.loads((Path(EGODEX) / "meta" / "plan.json").read_text())["shards"][k]}
        ep, row, frame = (d[c].to_numpy() for c in ("episode", "row", "frame"))
        wrist, head, ok = np.zeros((len(d), 14), np.float32), np.zeros((len(d), 6), np.float32), np.zeros((len(d), 2), bool)
        failed = []
        jobs = [(by[int(e)], frame[ep == e]) for e in np.unique(ep)]
        with ProcessPoolExecutor(WORKERS) as ex:
            for e, got in ex.map(_egodex_clip, jobs, chunksize=4):
                at = np.flatnonzero(ep == e)
                if isinstance(got, str):
                    failed.append(f"{e}: {got}")
                    continue
                wrist[at], head[at], ok[at] = got["wrist"], got["head"], got["hand_ok"]
        if len(failed) > 0.02 * len(jobs):
            raise RuntimeError(f"{len(failed)} of {len(jobs)} clips failed, e.g. {failed[:3]}")
        H.write_sidecar(p, ep, row, wrist, head, ok)
        vol.commit()
        if failed:
            print(failed[:5], flush=True)
    t = pq.read_table(p, columns=["hand_ok"])["hand_ok"].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, 2)
    return dict(shard=k, rows=len(d), left=round(float(t[:, 0].mean()), 3), right=round(float(t[:, 1].mean()), 3), both=round(float(t.all(1).mean()), 3))


def _egodex_clip(job):
    import h5py
    import hand_pose as H
    import human_video as V
    import numpy as np
    u, frames = job
    try:
        with h5py.File(io.BytesIO(V.read_member(f"{V.SOURCES['egodex'].repo}/{u['archive']}.zip", u["notes"]))) as f:
            hands, masks, C, R = H.egodex_hands(f)
        return u["episode"], H.to_store(hands, masks, C, R, np.minimum(frames, len(C) - 1), 30)
    except Exception as e:                            # noqa: BLE001
        return u["episode"], f"{type(e).__name__}: {str(e)[:150]}"


@app.local_entrypoint()
def egodex_poses(first: int = 0, last: int = -1, again: int = 0):
    """--again 1 after a change to hand_pose.py."""
    n = n_shards.remote(EGODEX)
    _map(egodex_shard, [(k, bool(again)) for k in range(first, n if last < 0 else last + 1)], "egodex")


# ---------- finishing the stores ----------
def _view(pilot: bool = False) -> Path:
    """One folder with every tracked-hands store (or the pilots, under the sources' names), for the statistics and the loader."""
    root = Path(f"/tmp/view{'-pilot' * pilot}/datasets/v2")
    root.mkdir(parents=True, exist_ok=True)
    for name, at in (("egodex", EGODEX), *((s, f"{STORES}/{s}{'_pilot' * pilot}") for s in SOURCES_1M)):
        if (Path(at) / "meta" / "info.json").exists() and not (root / name).exists():
            (root / name).symlink_to(at)
    return root


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=1800)
def finish_remote(store: str) -> dict:
    """meta/episodes.parquet, info.json and wrist.json of a Human-1M store, or pose/info.json of the EgoDex store (its
    meta/ stays as it is: hand_pose.meta_file) once every shard has its poses; then what the store holds."""
    _code()
    import convert
    import hand_pose as H
    import human1m as M
    import numpy as np
    import pack_v2
    import pyarrow.parquet as pq
    import yam
    from sources import EMBODIMENTS, SOURCES
    source = source_of(store)
    src, out = SOURCES[source], Path(EGODEX) if source == "egodex" else Path(STORES) / store
    if source == "egodex":
        info = json.loads((out / "meta" / "info.json").read_text())
    else:
        info = pack_v2.finalize(src, out, json.loads((out / "meta" / "plan.json").read_text()))
        if M.WRISTS[source]:
            yam.WRIST_KEYS[source] = tuple(f"observation.images.{w}" for w in M.WRISTS[source])
            w = yam.wrist_info(source, out)
    n, seen, good = 0, np.zeros(3), 0
    for k in range(info["shards"]):
        d = pq.read_table(out / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row"])
        p = H.read_sidecar(out, k)
        if p is None or not (p["episode"].equals(d["episode"]) and p["row"].equals(d["row"])):
            raise SystemExit(f"{store}: the pose sidecar of shard {k} is missing or does not fit data/")
        o = p["hand_ok"].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, 2)
        ep = d["episode"].to_numpy()
        start = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1]
        length = np.diff(np.r_[start, len(ep)])
        first = np.repeat(start, length)
        good += int(H.full_rows(o, first, first + np.repeat(length, length) - 1, 8).any(1).sum())
        n, seen = n + len(o), seen + [o[:, 0].sum(), o[:, 1].sum(), o.all(1).sum()]
    e = "human_hands"
    info.update(role=src.role, embodiment=e, embodiment_id=EMBODIMENTS[e], action=src.action, dim_mask=convert.DIM_MASK[e],
                state_angles=convert.STATE_ANGLES[e], poses=dict(sidecar="pose/shard-XXXX.parquet (hand_pose.py)", rows=n, left=round(seen[0] / n, 4),
                right=round(seen[1] / n, 4), both=round(seen[2] / n, 4), chunks_with_a_hand=round(good / n, 4)))
    pack_v2.atomic_write_json(out / (H.POSE_DIR if source == "egodex" else "meta") / "info.json", info)
    vol.commit()
    et = pq.read_table(out / "meta" / "episodes.parquet").to_pylist()
    rep = dict(episodes=len(et), hours=info["hours_grid"], bad=info["bad_episodes"], jpeg_gb=info["jpeg_gb"], poses=info["poses"], val=sum(r["split"] == "val" for r in et))
    if source != "egodex":
        rep.update(real_step_episodes=round(float(np.mean([bool(r["subtasks"]) for r in et])), 4), collectors=len({r["collector"] for r in et}),
                   scenes=len({r["scene"] for r in et}), places=len({r["place"] for r in et}), instructions=len({r["instruction"] for r in et}),
                   batches=len({r["set"] for r in et}), steps=len({t for r in et for t in r["subtasks"]}))
        if M.WRISTS[source]:
            rep.update(wrist_coverage=w["coverage"], wrist_gb=w["gb"])
    return json.loads(json.dumps(rep, default=float))     # plain numbers: the caller has no numpy


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=32768, timeout=1800)
def stats_remote(pilot: bool = False) -> dict:
    _code()
    import stats_v2
    r = stats_v2.human_pose_stats(_view(pilot))
    vol.commit()
    return json.loads(json.dumps(r, default=float))


_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
          (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


@app.function(image=image, volumes={DATA: vol}, cpu=4.0, memory=32768, timeout=1800)
def overlay_remote(source: str, n: int, seed: int, pilot: bool = False) -> bytes:
    """n training samples as the loader serves them: the picture at the chunk's first row, both wrists' target paths (the
    normalised actions turned back to centimetres in the head frame, then to the world, then into the picture's
    camera) and the palm axes (x red, y green, z blue) at the first row; beside it the picture 1.6 s later with the
    same path, which the hands should have reached."""
    _code()
    import hand_pose as H
    import numpy as np
    from load_options import LoadOptions
    from PIL import Image, ImageDraw
    from v2_frames import V2Frames
    root = _view(pilot)
    f = V2Frames(source, "train", root=root, options=LoadOptions(idle=1.0, video_seconds=(0.8, 1.6)))
    cams, g = {}, np.random.default_rng(seed)
    p = root / source / "meta" / "cameras.json"
    cams = json.loads(p.read_text()) if p.exists() else {}
    import pyarrow.parquet as pq
    et = pq.read_table(root / source / "meta" / "episodes.parquet", columns=["episode", "src_episode"])
    ids = dict(zip(et["episode"].to_pylist(), et["src_episode"].to_pylist()))
    # intrinsics as shares of the picture's width and height: the real sets' own, the studio's guessed, EgoDex's published
    guess = {"egodex": (736.6339 / 1920, 736.6339 / 1080, 0.5, 0.5)}.get(source, (522.73 / 1280, 522.73 / 720, 640.3 / 1280, 350.6 / 720))
    S, cols = 384, 3
    sheet = Image.new("RGB", (cols * (2 * S + 12), ((n + cols - 1) // cols) * (S + 34)), "white")
    for c, i in enumerate(g.choice(f.sample_rows, n, replace=False)):
        i = int(i)
        K = cams.get(ids[int(f.ep[i])])
        fx, fy, cx, cy = (K[0] / 1280, K[1] / 720, K[2] / 1280, K[3] / 720) if K else guess
        a, _ = f.chunk(i)
        state, _, hands = H.serve(f.wrist_pose, f.head, f.hand_ok, i, i + np.arange(1, 9))
        back = f.norm_of[int(f.ep[i])].action_inverse(a, state)
        yaw = np.radians(H.facing(f.head[i]))
        level = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        def to_px(P, j):                              # head-frame centimetres at row i to the picture of row j
            W = P @ level.T + f.head[i][:3]
            X = (W - f.head[j][:3]) @ H.rpy_to_matrix(np.radians(f.head[j][3:]))
            z = np.maximum(X[..., 2], 1.0)
            return np.stack([S * (fx * X[..., 0] / z + cx), S * (fy * X[..., 1] / z + cy)], -1)
        for side, j in enumerate((i, i + 8)):
            im = Image.fromarray(f.image(j)).resize((S, S), Image.Resampling.BICUBIC)
            dr = ImageDraw.Draw(im)
            for h, col in ((0, (0, 230, 90)), (1, (255, 90, 0))):
                if not hands[h]:
                    continue
                path = np.concatenate([state[None, 7 * h: 7 * h + 3], back[:, 7 * h: 7 * h + 3]])
                px = to_px(path, j)
                dr.line([tuple(q) for q in px], fill=col, width=3)
                for q, r in zip(px, [5] + [2] * 7 + [5]):
                    dr.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], outline="white", fill=col)
                R = H.rpy_to_matrix(np.radians((state if side == 0 else back[-1])[7 * h + 3: 7 * h + 6]))
                o = path[0 if side == 0 else -1]
                for k, ax in enumerate(((255, 0, 0), (0, 200, 0), (60, 90, 255))):
                    q = to_px(np.stack([o, o + 7 * R[:, k]]), j)
                    dr.line([tuple(q[0]), tuple(q[1])], fill=ax, width=3)
            sheet.paste(im, ((c % cols) * (2 * S + 12) + side * S, (c // cols) * (S + 34)))
        text, reason = f.human_text(i, None)
        d = ImageDraw.Draw(sheet)
        d.text(((c % cols) * (2 * S + 12) + 2, (c // cols) * (S + 34) + S + 2), f"task: {text[:118]}", fill="black")
        d.text(((c % cols) * (2 * S + 12) + 2, (c // cols) * (S + 34) + S + 16), f"step: {reason['subtask'][:118] if reason else '-'}", fill="black")
    b = io.BytesIO()
    sheet.save(b, format="PNG")
    return b.getvalue()


@app.local_entrypoint()
def finish(source: str):
    print(json.dumps(finish_remote.remote(source), indent=1))


@app.local_entrypoint()
def stats(pilot: int = 0):
    print(json.dumps(stats_remote.remote(bool(pilot)), indent=1))


@app.local_entrypoint()
def overlays(source: str, out: str, n: int = 12, seed: int = 0, pilot: int = 0):
    Path(out).write_bytes(overlay_remote.remote(source, n, seed, bool(pilot)))
