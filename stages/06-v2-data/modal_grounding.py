"""The v2 stage-2a grounding pool on Modal, CPU only (GROUNDING.md).

  MODAL_ENVIRONMENT=tarun modal run stages/06-v2-data/modal_grounding.py --sources molmoact --pilot
  MODAL_ENVIRONMENT=tarun modal run stages/06-v2-data/modal_grounding.py --sources gqa --dev 300
  MODAL_ENVIRONMENT=tarun modal run --detach stages/06-v2-data/modal_grounding.py --sources all

An orchestrator function runs in the cloud (so a detached run does not need the laptop), lists the
shards already on the Hub, and hands out units of work:
  unit    4 cores, 8 GiB: a few Parquet files of MolmoAct or Robo2VLM; one narrative file of LN-OI
          (prep); 20,000 Open Images photos of LN-OI, fetched from the open bucket
  stream  8 cores, 32 GiB: one gzip tar archive read as a stream, never unpacked to disk (RoboPoint
          object_ref and region_ref, parts 01 and 02; RefSpatial's 2D images; GQA's images)
Each finished shard is leak-scanned and pushed at once, one commit per shard, so a crash loses at
most the shard in hand; a rerun skips the shards already on the Hub. At the end `finalize` removes
duplicate images across shards (re-pointing their records to the first copy and dropping repeated
questions), and writes manifest.json and the dataset card to both repositories.

No GPU is ever requested. Every function has a hard timeout and at most 32 containers run at once
(unit 24, stream 4, orchestrator 1, finalize 1). --dev N builds N images per source without pushing
and returns them for a look; --pilot builds the first unit of each source and pushes it.

Secrets (made from the laptop for stages/02-base-vla/modal/app.py, never printed): opi-hf holds
HF_TOKEN; opi-private holds the private leak patterns (OPI_PRIVATE_PATTERNS_TEXT). Without the
private patterns nothing is pushed.
"""
from __future__ import annotations

import collections
import io
import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL_REPO = HERE.parents[1] if modal.is_local() else None    # in the container this file sits alone
OPI = "/opt/opi"
WORK = Path("/work")

app = modal.App("open-pi-grounding")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0",
                 "huggingface_hub==2.8.0", "requests==2.32.3").env(
    {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONPATH": OPI})
if modal.is_local():
    image = (image.add_local_file(HERE / "grounding.py", f"{OPI}/grounding.py")
             .add_local_file(LOCAL_REPO / "tools" / "leak_patterns.txt", f"{OPI}/leak_patterns.txt"))
secrets = [modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")]

UNIT = dict(cpu=4.0, memory=8192)
STREAM = dict(cpu=8.0, memory=32768)
STREAM_COST = dict(STREAM, x=NONPREEMPTIBLE_X)
# Modal's list prices (per physical core and per GiB, per second; `modal billing rates`), for the
# cost estimate. Non-preemptible functions are billed at 3 times the list rate.
PRICE_CORE_S, PRICE_GIB_S = 0.0473 / 3600, 0.008 / 3600
NONPREEMPTIBLE_X = 3.0

MOLMO_FIRST_UNIT = 3              # the pilot's unit u000: 3 files, about 27,000 samples
MOLMO_FILES_PER_UNIT = 6          # the rest: about 54,000 samples (fewer, larger commits)
ROBO2VLM_FILES_PER_UNIT = 16      # about 42,000 questions
LN_IMAGES_PER_UNIT = 20_000
STREAM_SHARD = 50_000             # wanted archive members per shard
BATCH = 2_000                     # images handed to the process pool at once


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cost(wall_s: float, res: dict) -> float:
    return wall_s * (res["cpu"] * PRICE_CORE_S + res["memory"] / 1024 * PRICE_GIB_S) * res.get("x", 1.0)


# ---------------------------------------------------------------- in the container


def patterns():
    import grounding as g
    private = os.environ.get("OPI_PRIVATE_PATTERNS_TEXT", "")
    if not private.strip():
        raise RuntimeError("no private leak patterns in the opi-private secret; refusing to push")
    return g.load_leak_patterns(f"{OPI}/leak_patterns.txt", private)


def hf_api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def push(files: dict, repo: str, message: str, pats) -> None:
    """Leak-scan a shard's files and push them in one commit, retrying on Hub errors."""
    import grounding as g
    from huggingface_hub import CommitOperationAdd
    hits = g.scan_files(files, pats)
    if hits:
        raise RuntimeError(f"leak scan hit in {hits}; not pushed")
    api = hf_api()
    ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for rel, p in files.items()]
    for attempt in range(8):
        try:
            api.create_commit(repo_id=repo, repo_type="dataset", operations=ops, commit_message=message)
            return
        except Exception as e:                      # rate limits and conflicts: back off and retry
            if attempt == 7:
                raise
            say(f"push retry {attempt + 1} for {message}: {type(e).__name__}")
            time.sleep(min(600, 30 * 2 ** attempt))


def pool_workers(cores: float) -> int:
    return max(1, int(cores * 2) - 1)               # Modal's cores are physical: 2 threads each


class Collector:
    """Keeps a few built images and records for --dev (nothing is pushed then)."""

    def __init__(self, n):
        self.n, self.items = n, []

    def add(self, key, result, records):
        if len(self.items) < self.n and not isinstance(result, str) and records:
            self.items.append(dict(key=key, jpeg=result[0], records=records))


def finish(writer, repo, pats, dev, extra):
    files = writer.close(extra)
    if not dev:
        push(files, repo, f"grounding: {writer.name}", pats)
    for p in files.values():
        Path(p).unlink(missing_ok=True)
    return writer.report


# -- Parquet sources: MolmoAct, Robo2VLM

def _parquet_rows(source, row):
    """One Parquet row -> (key-less records, image bytes)."""
    import grounding as g
    if source == "molmoact":
        conv = row["conversations"]
        t = g.molmoact_turn(conv["value"][0], conv["value"][1]) if len(conv["value"]) >= 2 else None
        return ([("trace", [t])] if t else []), row["image"]["bytes"]
    t = g.robo2vlm_turn(row["question"], row["choices"], row["correct_answer"])
    return ([("vqa", [t])] if t else []), row["image"]["bytes"]


def parquet_unit(spec, pats, dev):
    import pyarrow.parquet as pq
    from concurrent.futures import ProcessPoolExecutor
    from huggingface_hub import hf_hub_download
    import grounding as g
    source, name = spec["source"], spec["name"]
    repo_id, rev = g.MOLMOACT if source == "molmoact" else g.ROBO2VLM
    w = g.ShardWriter(WORK / name, name, source, pats)
    col = Collector(dev or 0)
    stats = collections.Counter()
    t_dl = 0.0
    with ProcessPoolExecutor(pool_workers(UNIT["cpu"])) as pool:
        pool.submit(int, 0).result()        # fork every worker now, before download threads exist
        for f in spec["files"]:
            t = time.time()
            local = hf_hub_download(repo_id, f, repo_type="dataset", revision=rev, local_dir=WORK / "dl")
            t_dl += time.time() - t
            pf = pq.ParquetFile(local)
            base = Path(f).stem
            for rg in range(pf.num_row_groups):
                rows = pf.read_row_group(rg).to_pylist()
                items, recs = [], {}
                for i, row in enumerate(rows):
                    stats["rows"] += 1
                    records, data = _parquet_rows(source, row)
                    if not records:
                        stats["dropped_question"] += 1
                        continue
                    key = row["id"] if source == "robo2vlm" else f"{base}/{rg}/{i}"
                    items.append((key, data, 0.0))
                    recs[key] = records
                for key, res in pool.map(g.process_item, items, chunksize=16):
                    w.add(key, res, recs[key], split=spec.get("split"))
                    col.add(key, res, recs[key])
                if dev and len(w) >= dev:
                    break
            Path(local).unlink(missing_ok=True)
            if dev and len(w) >= dev:
                break
    rep = finish(w, spec["repo"], pats, dev, dict(stats, download_s=round(t_dl, 1)))
    return rep, col.items


# -- Gzip tar archives read as streams: RoboPoint, RefSpatial 2D, GQA

class RangeStream(io.RawIOBase):
    """Several URLs read as one byte stream, fetched in ranges by threads that keep ahead."""

    def __init__(self, parts, chunk=32 << 20, ahead=12):
        from concurrent.futures import ThreadPoolExecutor
        import requests
        self.session = requests.Session()
        self.jobs = [(u, a, min(a + chunk, n) - 1) for u, n in parts for a in range(0, n, chunk)]
        self.pool = ThreadPoolExecutor(ahead)
        self.futs = collections.deque()
        self.ahead, self.buf, self.off, self.pos = ahead, b"", 0, 0
        self._fill()

    def _get(self, url, a, b):
        for attempt in range(6):
            try:
                r = self.session.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=300)
                r.raise_for_status()
                if len(r.content) == b - a + 1:
                    return r.content
                raise IOError(f"short range {len(r.content)} of {b - a + 1}")
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))

    def _fill(self):
        while self.jobs and len(self.futs) < self.ahead:
            self.futs.append(self.pool.submit(self._get, *self.jobs.pop(0)))

    def readable(self):
        return True

    def readinto(self, b):
        if self.off >= len(self.buf):
            if not self.futs:
                return 0
            self.buf, self.off = self.futs.popleft().result(), 0
            self._fill()
        n = min(len(b), len(self.buf) - self.off)
        b[:n] = self.buf[self.off:self.off + n]
        self.off += n
        self.pos += n
        return n


class GunzipStream(io.RawIOBase):
    """Inflates a gzip stream (several members allowed); .comp counts compressed bytes read."""

    def __init__(self, raw):
        import zlib
        self.raw, self.zlib = raw, zlib
        self.d = zlib.decompressobj(31)
        self.buf, self.off, self.comp = b"", 0, 0

    def readable(self):
        return True

    def readinto(self, b):
        while self.off >= len(self.buf):
            c = self.raw.read(1 << 20)
            if not c:
                return 0
            self.comp += len(c)
            out = self.d.decompress(c)
            while self.d.eof and self.d.unused_data:
                rest = self.d.unused_data
                self.d = self.zlib.decompressobj(31)
                out += self.d.decompress(rest)
            self.buf, self.off = out, 0
        n = min(len(b), len(self.buf) - self.off)
        b[:n] = self.buf[self.off:self.off + n]
        self.off += n
        return n


def hf_parts(repo, rev, paths):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    info = {f.path: f.size for f in api.get_paths_info(repo, paths, repo_type="dataset", revision=rev)}
    return [(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{p}", info[p]) for p in paths]


def oi_meta(ids=None) -> dict:
    """Open Images' rotation and attribution per image id (the boxable training set's table)."""
    import csv
    import requests
    out = {}
    with requests.get(__import__("grounding").OI_META, stream=True, timeout=600) as r:
        r.raise_for_status()
        rows = csv.reader(line.decode("utf-8", "replace") for line in r.iter_lines())
        head = next(rows)
        ix = {k: head.index(k) for k in ("ImageID", "License", "OriginalLandingURL", "AuthorProfileURL", "Author", "Rotation")}
        for row in rows:
            if len(row) < len(head):
                continue
            iid = row[ix["ImageID"]]
            if ids is not None and iid not in ids:
                continue
            out[iid] = dict(rotation=float(row[ix["Rotation"]] or 0), license=row[ix["License"]],
                            landing_url=row[ix["OriginalLandingURL"]], author_profile=row[ix["AuthorProfileURL"]],
                            author=row[ix["Author"]])
    return out


def range_fetch(url, start, end, chunk=4 << 20, threads=6) -> bytes:
    """Bytes start..end-1 of a URL, fetched as parallel ranges with retries (the GQA host serves
    ranges but drops long single downloads)."""
    from concurrent.futures import ThreadPoolExecutor
    import requests
    session = requests.Session()

    def get(a):
        b = min(a + chunk, end) - 1
        for attempt in range(8):
            try:
                r = session.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=300)
                r.raise_for_status()
                if len(r.content) == b - a + 1:
                    return r.content
            except Exception:
                pass
            time.sleep(5 * (attempt + 1))
        raise IOError(f"range {a}-{b} failed")
    with ThreadPoolExecutor(threads) as pool:
        return b"".join(pool.map(get, range(start, end, chunk)))


class RemoteFile(io.RawIOBase):
    """A seekable read-only view of a URL by range requests, enough for zipfile's directory."""

    def __init__(self, url):
        import requests
        self.url, self.pos = url, 0
        self.size = int(requests.head(url, timeout=60, allow_redirects=True).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        d = range_fetch(self.url, self.pos, self.pos + n, chunk=max(n, 1))
        b[:n] = d
        self.pos += n
        return n


def zip_members(url, wanted) -> dict:
    """{name: bytes} for the members of a remote zip whose name ends with one in wanted, fetching
    only their byte ranges."""
    import struct
    import zipfile
    import zlib
    out = {}
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=1 << 16)) as z:
        infos = [i for i in z.infolist() if i.filename.endswith(tuple(wanted))]
    for i in infos:
        head = range_fetch(url, i.header_offset, i.header_offset + 30)
        nlen, xlen = struct.unpack("<HH", head[26:30])
        a = i.header_offset + 30 + nlen + xlen
        data = range_fetch(url, a, a + i.compress_size)
        out[i.filename] = zlib.decompressobj(-15).decompress(data) if i.compress_type == 8 else data
        if len(out[i.filename]) != i.file_size:
            raise IOError(f"{i.filename}: {len(out[i.filename])} of {i.file_size} bytes")
    return out


def stream_prep(spec):
    """-> (archive parts, skip_bytes, wanted(name) -> key or None, make(key, result) -> records,
    split(key), attribution(key) or None, info)."""
    import orjson
    from huggingface_hub import hf_hub_download
    import grounding as g
    src, kind = spec["source"], spec.get("archive")
    info = {}
    WORK.mkdir(parents=True, exist_ok=True)
    if src == "robopoint":
        repo, rev = g.ROBOPOINT
        p = hf_hub_download(repo, "robopoint_1432k.json", repo_type="dataset", revision=rev, local_dir=WORK / "dl")
        qa = g.robopoint_prep(orjson.loads(Path(p).read_bytes()))
        Path(p).unlink()
        qa = {k: v for k, v in qa.items() if k.startswith(kind + "/")}
        info["images_with_questions"] = len(qa)
        parts = hf_parts(repo, rev, [f"images/{kind}.tar.gz.part_{i:02d}" for i in range(3)])
        skip = parts[0][1] if spec.get("skip_part0", True) else 0      # v1 already holds part 00
        return (parts, skip, lambda n: n if n in qa else None,
                lambda k, res: g.chunk_turns("point", qa[k]), lambda k: None, lambda k: None, info)
    if src == "refspatial2d":
        repo, rev = g.REFSPATIAL
        rows = []
        for f in ("2D/choice_qa.json", "2D/reasoning_template_qa.json"):
            p = hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=WORK / "dl")
            rows.append(orjson.loads(Path(p).read_bytes()))
            Path(p).unlink()
        qa = g.refspatial2d_prep(rows)
        del rows
        meta = oi_meta({Path(k).stem for k in qa})
        info.update(images_with_questions=len(qa), with_attribution=len(meta))
        parts = hf_parts(repo, rev, ["2D/image/image.tar.gz.part_a", "2D/image/image.tar.gz.part_b"])

        def att(k):
            m = meta.get(Path(k).stem)
            return {c: m[c] for c in g.ATTRIBUTION_COLUMNS[1:]} if m else {c: "" for c in g.ATTRIBUTION_COLUMNS[1:]}
        return (parts, 0, lambda n: os.path.basename(n) if os.path.basename(n) in qa else None,
                lambda k, res: [("spatial", qa[k])], lambda k: None, att, info)
    if src == "gqa":
        import pyarrow.parquet as pq
        from huggingface_hub import list_repo_files
        prepared, split = {}, {}
        qrepo, qrev = g.GQA_QUESTIONS
        qfiles = list_repo_files(qrepo, repo_type="dataset", revision=qrev)
        for part, sp in (("train", "train"), ("val", "heldout")):
            rows = []
            for f in sorted(f for f in qfiles if f.startswith(f"{part}_balanced_instructions/") and f.endswith(".parquet")):
                p = hf_hub_download(qrepo, f, repo_type="dataset", revision=qrev, local_dir=WORK / "dl")
                rows += pq.read_table(p, columns=["imageId", "question", "answer", "annotations"]).to_pylist()
                Path(p).unlink()
            (sn, sb), = zip_members(g.GQA_SCENES, [f"{part}_sceneGraphs.json"]).items()
            d = g.gqa_prep(rows, orjson.loads(sb))
            del rows, sb
            for k in d:
                split[k] = sp
            prepared.update(d)
        info["images_with_questions"] = len(prepared)
        repo, rev = g.ROBOPOINT                      # the GQA images, as RoboPoint's copy holds them
        parts = hf_parts(repo, rev, ["images/gqa.tar.gz"])

        def wanted(n):
            k = Path(n).stem
            return k if k in prepared else None

        def make(k, res):
            qs, scene = prepared[k]
            return g.gqa_records(k, qs, scene, real_size=(res[1], res[2]))
        return parts, 0, wanted, make, lambda k: split[k], lambda k: None, info
    raise ValueError(src)


def stream_unit(spec, pats, dev):
    import tarfile
    from concurrent.futures import ProcessPoolExecutor
    import grounding as g
    t0 = time.time()
    parts, skip, wanted, make, split_of, att, info = stream_prep(spec)
    prefix = spec["name"]
    done = set(spec.get("done", []))
    t_prep = time.time() - t0
    reports, col = [], Collector(dev or 0)
    count = collections.Counter()
    k, batch, writer = 0, [], None

    def flush(pool, batch, writer):
        for key, res in pool.map(g.process_item, batch, chunksize=8):
            recs = make(key, res) if not isinstance(res, str) else []
            writer.add(key, res, recs, att(key), split_of(key))
            col.add(key, res, recs)

    with ProcessPoolExecutor(pool_workers(STREAM["cpu"])) as pool:
        pool.submit(int, 0).result()        # fork every worker now, before the download threads start
        gz = GunzipStream(RangeStream(parts))
        stream = io.BufferedReader(gz, buffer_size=1 << 22)
        with tarfile.open(fileobj=stream, mode="r|") as t:
            for m in t:
                if not m.isfile():
                    continue
                count["members"] += 1
                if gz.comp < skip:
                    count["members_skipped_part0"] += 1
                    continue
                key = wanted(m.name)
                if key is None:
                    count["members_without_questions"] += 1
                    continue
                name = f"{prefix}-{k:03d}"
                count["wanted"] += 1
                if name in done:
                    if count["wanted"] % STREAM_SHARD == 0:
                        k += 1
                    continue
                if writer is None:
                    writer = g.ShardWriter(WORK / name, name, spec["source"], pats)
                batch.append((key, t.extractfile(m).read(), 0.0))
                if len(batch) >= BATCH:
                    flush(pool, batch, writer)
                    batch = []
                if count["wanted"] % STREAM_SHARD == 0 or (dev and count["wanted"] >= dev):
                    if batch:
                        flush(pool, batch, writer)
                        batch = []
                    reports.append(finish(writer, spec["repo"], pats, dev, dict(stream_compressed_gb=round(gz.comp / 1e9, 2))))
                    say(f"{name}: {writer.report['records']} records, {writer.report['images']} images, "
                        f"{gz.comp / 1e9:.1f} GB read, {time.time() - t0:.0f} s")
                    writer, k = None, k + 1
                    if dev:
                        break
            if writer is not None:
                if batch:
                    flush(pool, batch, writer)
                reports.append(finish(writer, spec["repo"], pats, dev, dict(stream_compressed_gb=round(gz.comp / 1e9, 2))))
    summary = dict(info, **count, prep_s=round(t_prep, 1), compressed_gb=round(gz.comp / 1e9, 2))
    return reports, summary, col.items


# -- Localized Narratives on Open Images

def ln_prep(spec):
    """One narrative file -> [[image id, records]] (the first narrative of each image)."""
    import orjson
    import requests
    import grounding as g
    out, seen, c = [], set(), collections.Counter()
    with requests.get(g.LN_OI.format(spec["file"]), stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1 << 20):
            if not line:
                continue
            d = orjson.loads(line)
            c["narratives"] += 1
            if d["image_id"] in seen:
                c["second_narrative_skipped"] += 1
                continue
            seen.add(d["image_id"])
            recs = g.ln_records(d)
            if recs:
                out.append([d["image_id"], recs])
                c["images"] += 1
                c["point_turns"] += sum(len(t) for task, t in recs if task == "point")
            if spec.get("limit") and c["images"] >= spec["limit"]:
                break
    return out, dict(c)


def ln_images(spec, pats, dev):
    import requests
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    import grounding as g
    name, items = spec["name"], spec["items"]
    meta = oi_meta({i for i, _ in items})
    w = g.ShardWriter(WORK / name, name, "ln_oi", pats)
    col = Collector(dev or 0)
    stats = collections.Counter()
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64)
    session.mount("https://", adapter)

    def fetch(iid):
        for attempt in range(4):
            try:
                r = session.get(g.OI_IMAGE.format(iid), timeout=120)
                if r.status_code == 404:
                    return iid, None
                r.raise_for_status()
                return iid, r.content
            except Exception:
                if attempt == 3:
                    return iid, None
                time.sleep(2 * (attempt + 1))

    recs = dict((i, [(t, [tuple(x) for x in turns]) for t, turns in r]) for i, r in items)
    t_fetch = 0.0
    with ProcessPoolExecutor(pool_workers(UNIT["cpu"])) as pool, ThreadPoolExecutor(64) as threads:
        pool.submit(int, 0).result()        # fork every worker before the fetch threads start
        ids = [i for i, _ in items]
        for a in range(0, len(ids), 1000):
            t = time.time()
            got = list(threads.map(fetch, ids[a:a + 1000]))
            t_fetch += time.time() - t
            batch = []
            for iid, data in got:
                if data is None:
                    stats["dropped_image_missing"] += 1
                    continue
                m = meta.get(iid)
                if m is None:
                    stats["no_metadata"] += 1
                batch.append((iid, data, m["rotation"] if m else 0.0))
                stats["fetched_mb"] += len(data) / 1e6
            for iid, res in pool.map(g.process_item, batch, chunksize=8):
                m = meta.get(iid)
                attr = {c: m[c] for c in g.ATTRIBUTION_COLUMNS[1:]} if m else {c: "" for c in g.ATTRIBUTION_COLUMNS[1:]}
                w.add(iid, res, recs[iid], attr)
                col.add(iid, res, recs[iid])
            if dev and len(w) >= dev:
                break
    stats["fetched_mb"] = round(stats["fetched_mb"], 1)
    rep = finish(w, spec["repo"], pats, dev, dict(stats, fetch_s=round(t_fetch, 1)))
    return rep, col.items


@app.function(image=image, secrets=secrets, timeout=3600, max_containers=24, scaledown_window=2, **UNIT)
def unit(spec: dict, dev: int = 0):
    t0 = time.time()
    pats = patterns()
    if spec["kind"] == "ln_prep":
        out, stats = ln_prep(spec)
        return dict(spec=dict(kind="ln_prep", file=spec["file"]), stats=stats, wall_s=time.time() - t0, res=UNIT, out=out)
    if spec["kind"] == "parquet":
        rep, items = parquet_unit(spec, pats, dev)
    else:
        rep, items = ln_images(spec, pats, dev)
    say(f"{spec['name']}: {rep['records']} records, {rep['images']} images, {time.time() - t0:.0f} s")
    return dict(spec=dict(kind=spec["kind"], name=spec["name"]), reports=[rep], wall_s=time.time() - t0, res=UNIT, items=items)


# Streams run for up to an hour or two and restart from their first unfinished shard when
# preempted, so they and the orchestrator run on non-preemptible capacity.
@app.function(image=image, secrets=secrets, timeout=4 * 3600, max_containers=4, scaledown_window=2, nonpreemptible=True, **STREAM)
def stream(spec: dict, dev: int = 0):
    t0 = time.time()
    pats = patterns()
    reports, summary, items = stream_unit(spec, pats, dev)
    return dict(spec=dict(kind="stream", name=spec["name"]), reports=reports, summary=summary,
                wall_s=time.time() - t0, res=STREAM_COST, items=items)


# ---------------------------------------------------------------- the final pass


# Suggested shares within the pool: n^0.43 over each source's turns (pi0's rule, as the robot mix
# uses), times a factor: robot and simulated scenes up (they are what the robot sees), GQA's
# one-word answers down (little gradient per pass, as the 2a mix found for VQA).
WEIGHT_FACTOR = {"robopoint": 1.5, "molmoact": 1.5, "robo2vlm": 1.2, "refspatial2d": 1.0, "ln_oi": 1.0, "gqa": 0.7}


def card(repo: str, manifest: dict) -> str:
    import grounding as g
    mine = [s for s, d in g.SOURCES.items() if d["repo"] == repo]
    rows = "\n".join(f"| {s} | {g.SOURCES[s]['licence']} | {g.SOURCES[s]['images']} | "
                     f"{manifest['sources'].get(s, {}).get('records', 0):,} | {manifest['sources'].get(s, {}).get('turns', 0):,} |"
                     for s in mine)
    lic = "other" if repo == g.REPO_WEB else "cc-by-4.0"
    return f"""---
license: {lic}
pretty_name: open-pi v2 grounding pool ({'web photos' if repo == g.REPO_WEB else 'robot and simulated scenes'})
---
# open-pi v2 stage-2a grounding pool

Image-text records for the stage-2a grounding and spatial mix of open-pi v2. Every image is
256 x 256 JPEG; points, boxes and traces are written as text on a 0-1000 grid over the image
((0, 0) top-left). The format and the code are in the open-pi repository, `stages/06-v2-data/`
(`grounding.py`, `modal_grounding.py`, `GROUNDING.md`).

| Source | Annotation licence | Images | Records | Question-answer turns |
|---|---|---|---|---|
{rows}

Each source keeps its own licence; cite the original authors. {'These are web photos from Flickr; each keeps the licence its author gave it (attribution/*.parquet lists it per Open Images photo). This repository is private.' if repo == g.REPO_WEB else 'Robo2VLM and MolmoAct frames come from Open X-Embodiment (CC BY 4.0); RoboPoint images are synthetic renders.'}

Layout: `derived/grounding/images/<shard>.tar` (JPEGs), `records/<shard>.parquet` (one row per
record: turns, the image's byte range in its tar, source, task, split), `reports/<shard>.json`,
and `manifest.json` (counts and suggested sampling shares for the whole pool, both repositories).
"""


@app.function(image=image, secrets=secrets, timeout=2 * 3600, max_containers=1, scaledown_window=2, cpu=2.0, memory=16384)
def finalize(compute: dict | None = None):
    import grounding as g
    from huggingface_hub import CommitOperationAdd, hf_hub_download, snapshot_download
    t0 = time.time()
    pats = patterns()
    api = hf_api()
    sources, counts, ops_by_repo = {}, {}, collections.defaultdict(list)
    for repo in (g.REPO_PUBLIC, g.REPO_WEB):
        local = WORK / repo.replace("/", "__")
        try:
            snapshot_download(repo, repo_type="dataset", local_dir=local, token=os.environ["HF_TOKEN"],
                              allow_patterns=[f"{g.BASE}/reports/*.json"])
        except Exception as e:
            say(f"{repo}: nothing to read ({type(e).__name__})")
            continue
        # Each shard's records as its own commit wrote them, so a rerun starts from the originals,
        # never from an earlier final pass.
        pushed = {}
        for cm in reversed(list(api.list_repo_commits(repo, repo_type="dataset"))):    # oldest first
            if cm.title.startswith("grounding: ") and " " not in cm.title[len("grounding: "):]:
                pushed[cm.title[len("grounding: "):]] = cm.commit_id
        for shard, rev in pushed.items():
            hf_hub_download(repo, f"{g.BASE}/records/{shard}.parquet", repo_type="dataset", revision=rev,
                            local_dir=local, token=os.environ["HF_TOKEN"])
        reps = [json.loads(p.read_text()) for p in sorted((local / g.BASE / "reports").glob("*.json"))] \
            if (local / g.BASE / "reports").exists() else []
        by_src = collections.defaultdict(list)
        for r in reps:
            by_src[r["source"]].append(r)
        for src, rs in by_src.items():
            files = [local / g.BASE / "records" / f"{r['shard']}.parquet" for r in sorted(rs, key=lambda r: r["shard"])]
            changed, c = g.dedup_records(files, g.DEDUP_MODE[src])
            for f, t in changed.items():
                import pyarrow.parquet as pq
                pq.write_table(t, f, compression="zstd")
                ops_by_repo[repo].append((f"{g.BASE}/records/{f.name}", f))
            drops = collections.Counter()
            for r in rs:
                for k, v in r.items():
                    if k.startswith(("dropped_", "merged_")) and isinstance(v, int):
                        drops[k] += v
            counts[src] = dict(c, shards=len(rs), tar_gb=round(sum(r["tar_bytes"] for r in rs) / 1e9, 2),
                               build_drops=dict(drops), repo=repo.split("/")[1])
            sources[src] = g.SOURCES[src]
    raw = {s: (c["turns"] ** 0.43) * WEIGHT_FACTOR.get(s, 1.0) for s, c in counts.items() if c["turns"]}
    tot = sum(raw.values()) or 1
    manifest = dict(
        made=time.strftime("%Y-%m-%d"), base=g.BASE, image_size=g.SIZE, coordinates="integers on a 0-1000 grid, (0, 0) top-left",
        # short names only: the account name is kept out of uploaded text (the leak patterns hold it)
        repositories=dict(public=g.REPO_PUBLIC.split("/")[1], web_private=g.REPO_WEB.split("/")[1]),
        sources={s: dict(counts[s], group=g.SOURCES[s]["group"], licence=g.SOURCES[s]["licence"],
                         images_licence=g.SOURCES[s]["images"], licence_read_at=g.SOURCES[s]["where"]) for s in counts},
        totals=dict(records=sum(c["records"] for c in counts.values()), turns=sum(c["turns"] for c in counts.values()),
                    unique_images=sum(c["unique_images"] for c in counts.values())),
        suggested_weights={s: round(v / tot, 4) for s, v in sorted(raw.items())},
        weight_rule="share = turns^0.43 x factor, normalised; factors: " + json.dumps(WEIGHT_FACTOR),
        compute=compute or {},
    )
    mpath = WORK / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=1))
    for repo in (g.REPO_PUBLIC, g.REPO_WEB):
        if repo.split("/")[1] not in {c["repo"] for c in counts.values()}:
            continue
        cpath = WORK / f"README-{repo.split('/')[1]}.md"
        cpath.write_text(card(repo, manifest))
        files = {rel: p for rel, p in ops_by_repo[repo]}
        files["manifest.json"] = mpath
        files["README.md"] = cpath
        hits = g.scan_files(files, pats)
        if hits:
            raise RuntimeError(f"leak scan hit in {hits}; finalize pushed nothing to {repo}")
        api.create_commit(repo_id=repo, repo_type="dataset", commit_message="grounding: dedup across shards, manifest, card",
                          operations=[CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(p)) for r, p in files.items()])
    manifest["finalize_s"] = round(time.time() - t0, 1)
    return manifest


# ---------------------------------------------------------------- the orchestrator


def plan(sources, pilot, done, api, dev=0):
    import grounding as g
    specs = []
    if "molmoact" in sources:
        files = sorted(f.path for f in api.list_repo_tree(g.MOLMOACT[0], "auxiliary_trace", repo_type="dataset", revision=g.MOLMOACT[1])
                       if f.path.endswith(".parquet"))
        cuts = [0] + list(range(MOLMO_FIRST_UNIT, len(files), MOLMO_FILES_PER_UNIT)) + [len(files)]
        for u, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            specs.append(dict(kind="parquet", source="molmoact", name=f"molmoact-u{u:03d}", files=files[a:b], repo=g.REPO_PUBLIC))
    if "robo2vlm" in sources:
        files = sorted(f.path for f in api.list_repo_tree(g.ROBO2VLM[0], "data", repo_type="dataset", revision=g.ROBO2VLM[1])
                       if f.path.endswith(".parquet"))
        for sp, prefix in (("train", "train-"), ("heldout", "test-")):
            fs = [f for f in files if Path(f).name.startswith(prefix)]
            for i in range(0, len(fs), ROBO2VLM_FILES_PER_UNIT):
                specs.append(dict(kind="parquet", source="robo2vlm", split=sp,
                                  name=f"robo2vlm-{'u' if sp == 'train' else 'test'}{i // ROBO2VLM_FILES_PER_UNIT:03d}",
                                  files=fs[i:i + ROBO2VLM_FILES_PER_UNIT], repo=g.REPO_PUBLIC))
    for kind in g.ROBOPOINT_KINDS:
        if "robopoint" in sources:
            specs.append(dict(kind="stream", source="robopoint", archive=kind, name=f"robopoint-{kind.split('_')[0]}12",
                              repo=g.REPO_PUBLIC))
    if "refspatial2d" in sources:
        specs.append(dict(kind="stream", source="refspatial2d", name="refspatial2d", repo=g.REPO_WEB))
    if "gqa" in sources:
        specs.append(dict(kind="stream", source="gqa", name="gqa", repo=g.REPO_WEB))
    if pilot:                       # the first unit of each source
        firsts = {}
        for s in specs:
            firsts.setdefault(s["source"], s)
        specs = list(firsts.values())
    todo = [s for s in specs if s["kind"] == "stream" or s["name"] not in done]
    for s in todo:
        s["done"] = sorted(d for d in done if d.startswith(s["name"]))
        if dev and s["source"] == "robopoint":
            s["skip_part0"] = False          # a format check need not inflate part 00 first
    return todo


@app.function(image=image, secrets=secrets, timeout=8 * 3600, max_containers=1, scaledown_window=2, nonpreemptible=True,
              cpu=1.0, memory=4096)
def orchestrate(sources: list, pilot: bool = False, dev: int = 0, do_finalize: bool = True):
    import threading
    import grounding as g
    t0 = time.time()
    api = hf_api()
    if not dev:
        api.create_repo(g.REPO_PUBLIC, repo_type="dataset", private=False, exist_ok=True)
        api.create_repo(g.REPO_WEB, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(g.REPO_WEB, repo_type="dataset").private:
            raise RuntimeError(f"{g.REPO_WEB} is not private; refusing to push web photos there")
    done = set()
    for repo in (g.REPO_PUBLIC, g.REPO_WEB):
        try:
            done |= {Path(f).stem for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(f"{g.BASE}/reports/")}
        except Exception:
            pass
    specs = plan(sources, pilot or bool(dev), done, api, dev)
    say(f"{len(done)} shards already on the Hub; {len(specs)} units to run")
    results, errors, lock = [], [], threading.Lock()

    def run_map(fn, items):
        for r in fn.map(items, kwargs=dict(dev=dev), return_exceptions=True, order_outputs=False):
            with lock:
                if isinstance(r, Exception):
                    errors.append(repr(r)[:500])
                    say(f"unit failed: {repr(r)[:300]}")
                else:
                    results.append(r)

    def run_ln():
        prep = list(unit.map([dict(kind="ln_prep", file=i, limit=(dev or (LN_IMAGES_PER_UNIT // 10 if pilot else 0)))
                              for i in range(10 if not (dev or pilot) else 1)], kwargs=dict(dev=dev), return_exceptions=True))
        items, seen = [], set()
        for r in prep:
            if isinstance(r, Exception):
                with lock:
                    errors.append(repr(r)[:500])
                continue
            with lock:
                results.append({k: v for k, v in r.items() if k != "out"})
            for iid, recs in r["out"]:
                if iid not in seen:
                    seen.add(iid)
                    items.append([iid, recs])
        units = [dict(kind="ln_images", source="ln_oi", name=f"ln_oi-u{i // LN_IMAGES_PER_UNIT:03d}",
                      items=items[i:i + LN_IMAGES_PER_UNIT], repo=g.REPO_WEB)
                 for i in range(0, len(items), LN_IMAGES_PER_UNIT)]
        if pilot or dev:
            units = units[:1]
        run_map(unit, [u for u in units if u["name"] not in done])

    threads = [threading.Thread(target=run_map, args=(unit, [s for s in specs if s["kind"] == "parquet"])),
               threading.Thread(target=run_map, args=(stream, [s for s in specs if s["kind"] == "stream"]))]
    if "ln_oi" in sources:
        threads.append(threading.Thread(target=run_ln))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    core_h = sum(r["wall_s"] * r["res"]["cpu"] for r in results) / 3600
    usd = sum(cost(r["wall_s"], r["res"]) for r in results) + cost(wall, dict(cpu=1.0, memory=4096, x=NONPREEMPTIBLE_X))
    compute = dict(units=len(results), errors=len(errors), wall_s=round(wall), core_hours=round(core_h, 2),
                   usd_estimate=round(usd, 2), per_unit=[dict(name=r["spec"].get("name", r["spec"].get("file")),
                                                             wall_s=round(r["wall_s"]), cores=r["res"]["cpu"]) for r in results])
    out = dict(compute=compute, errors=errors,
               reports=[rep for r in results for rep in r.get("reports", [])],
               summaries=[r.get("summary") or r.get("stats") for r in results if r.get("summary") or r.get("stats")],
               items=[it for r in results for it in r.get("items", [])][:200] if dev else [])
    if do_finalize and not dev and not errors:
        m = finalize.remote(compute)
        out["manifest"] = m
        compute["usd_estimate"] = round(usd + cost(m.get("finalize_s", 0), dict(cpu=2.0, memory=16384)), 2)
    return out


@app.local_entrypoint()
def main(sources: str = "molmoact", pilot: bool = False, dev: int = 0, out: str = "", no_finalize: bool = False,
         finalize_only: bool = False):
    import grounding as g
    if finalize_only:
        m = finalize.remote()
        print(json.dumps(m, indent=1)[:6000])
        if out:
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "manifest.json").write_text(json.dumps(m, indent=1))
        return
    srcs = list(g.SOURCES) if sources == "all" else sources.split(",")
    unknown = set(srcs) - set(g.SOURCES)
    if unknown:
        sys.exit(f"unknown sources: {sorted(unknown)}")
    res = orchestrate.remote(srcs, pilot, dev, not no_finalize)
    items = res.pop("items", [])
    text = json.dumps(res, indent=1)
    print(text[:6000])
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "result.json").write_text(text)
        for k, it in enumerate(items):
            (Path(out) / f"item-{k:03d}.jpg").write_bytes(it["jpeg"])
            (Path(out) / f"item-{k:03d}.json").write_text(json.dumps(dict(key=it["key"], records=it["records"])))
