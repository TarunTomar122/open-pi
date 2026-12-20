# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0", "httpx==0.28.1", "pyarrow==26.0.1", "orjson==3.13.0"]
# ///
"""P12 download: the web image-text sets of the stage-2 mix (docs/data.md, R13-R17).

  cauldron  HuggingFaceM4/the_cauldron, configs vqav2, localized_narratives, aokvqa, visual7w, vsr
            (all shards) and clevr (shards 0-8), pinned to a commit           about 46 GB
  sat       array/SAT, the single file SAT_static.parquet, pinned to a commit about 2.6 GB
  vg        Visual Genome 1.2 over HTTP: images.zip, images2.zip, image_data.json.zip,
            region_descriptions.json.zip, objects.json.zip                    about 15.4 GB

The Bridge grounding set (D7) needs no download: it is built from the ECoT file (R2) that P1
already fetched and from the frame store (D1).

After the Visual Genome download this step also turns its three JSON files into small Parquet
tables under derived/imagetext/prep/ (vg_images, vg_regions, vg_objects), so that each build task
reads only its own images' rows instead of loading 0.7 GB of JSON.

Everything goes under raw/image_text/. raw/image_text/manifest.json records, for every source,
the repository or URL, the pinned commit, every file with its size (and the SHA-256 of the Visual
Genome files, which have no commit to pin), and the licences of the annotations and the images.

Run from the repo root:
  uv run stages/00-set-the-table/data/p12_download.py                    # everything
  uv run stages/00-set-the-table/data/p12_download.py --items vg         # one source
  uv run stages/00-set-the-table/data/p12_download.py --sample 300       # a test: about 300 rows per source
The test option reads only the first rows of the first shard of each source over the network
(Parquet row groups, and single members of the Visual Genome zips by HTTP range requests), and
writes them in the same layout as the full download, so the build steps run unchanged on them.

Resumable: a rerun skips files that are complete and continues a partial Visual Genome file.
"""
import argparse
import io
import json
import os
import sys
import time
import zipfile
from datetime import date

os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
if not sys.stdout.isatty():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import httpx  # noqa: E402
import orjson  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import HfApi, HfFileSystem, snapshot_download  # noqa: E402

from common import Checks, Paths, atomic_write_json, banner, sha256_file, write_parquet  # noqa: E402
from imagetext import (CAULDRON, CAULDRON_CONFIGS, CAULDRON_NOTE, REVISIONS, SAT, SAT_FILE, SOURCES,  # noqa: E402
                       VG_FILES)

ATTEMPTS = 20
UA = {"User-Agent": "open-pi-data/0.1"}


def cauldron_files(api: HfApi) -> dict[str, list]:
    """config -> [(path, size)] of the shards taken, from the Hub listing at the pinned commit."""
    info = api.dataset_info(CAULDRON, revision=REVISIONS[CAULDRON], files_metadata=True)
    out = {c: [] for c in CAULDRON_CONFIGS}
    for s in info.siblings:
        c = s.rfilename.split("/")[0]
        if c in out and s.rfilename.endswith(".parquet"):
            out[c].append((s.rfilename, s.size))
    for c, keep in CAULDRON_CONFIGS.items():
        out[c].sort()
        if keep is not None:
            out[c] = [out[c][i] for i in keep]
    return out


def hf_fetch(repo, patterns, local_dir, workers):
    t0 = time.time()
    print(f"-> {repo} ({len(patterns)} patterns) into {local_dir}", flush=True)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            snapshot_download(repo_id=repo, repo_type="dataset", revision=REVISIONS[repo], local_dir=local_dir,
                              allow_patterns=patterns, max_workers=workers)
            break
        except Exception as e:
            if attempt == ATTEMPTS:
                raise
            wait = min(600, 30 * attempt)
            print(f"   attempt {attempt} failed ({type(e).__name__}: {str(e)[:200]}); retrying in {wait} s", flush=True)
            time.sleep(wait)
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


def hf_sample(repo, path, dest, n_rows):
    """The first n_rows rows of one remote Parquet file, written locally. The file is streamed in
    small batches, so only the first few megabytes are fetched even when it is one big row group."""
    if dest.exists():
        return pq.ParquetFile(dest).metadata.num_rows
    fs = HfFileSystem()
    with fs.open(f"datasets/{repo}@{REVISIONS[repo]}/{path}", "rb", block_size=1 << 20) as f:
        pf = pq.ParquetFile(f, buffer_size=1 << 20, pre_buffer=False)
        batch = next(pf.iter_batches(batch_size=n_rows))
    t = pa.Table.from_batches([batch])
    write_parquet(t, dest)
    return len(t)


# ---------- Plain HTTP (Visual Genome) ----------
def http_size(client, url) -> tuple[int, str]:
    r = client.head(url)
    r.raise_for_status()
    return int(r.headers["Content-Length"]), r.headers.get("Last-Modified", "")


SEGMENT = 1 << 29     # 512 MiB


def _fetch_segment(client, url, part, start, end):
    """Bytes start ... end (inclusive) into their own file, continuing a partial one."""
    want = end - start + 1
    for attempt in range(1, ATTEMPTS + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == want:
            return
        try:
            with client.stream("GET", url, headers={"Range": f"bytes={start + have}-{end}"}) as r:
                if r.status_code != 206:
                    raise IOError(f"expected 206 Partial Content, got {r.status_code}")
                with open(part, "ab") as f:
                    for chunk in r.iter_bytes(1 << 22):
                        f.write(chunk)
        except Exception as e:
            if attempt == ATTEMPTS:
                raise
            wait = min(300, 15 * attempt)
            print(f"   {part.name}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:150]}); retrying in {wait} s",
                  flush=True)
            time.sleep(wait)
    if part.stat().st_size != want:
        raise IOError(f"{part.name}: {part.stat().st_size} bytes, expected {want}")


def http_fetch(client, url, dest, workers=8):
    """Download in 512 MiB segments over several connections (the Visual Genome image server gave
    about 3 MB/s per connection in a test), each segment resumable, then join them."""
    from concurrent.futures import ThreadPoolExecutor
    size, modified = http_size(client, url)
    if dest.exists() and dest.stat().st_size == size:
        print(f"-> {dest.name} already complete", flush=True)
        return size, modified
    t0 = time.time()
    print(f"-> {url} ({size / 1e9:.2f} GB, {workers} connections)", flush=True)
    segs = [(s, min(size, s + SEGMENT) - 1) for s in range(0, size, SEGMENT)]
    parts = [dest.with_name(f"{dest.name}.part{i:03d}") for i in range(len(segs))]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda a: _fetch_segment(client, url, *a), [(p, s, e) for p, (s, e) in zip(parts, segs)]))
    tmp = dest.with_name(dest.name + ".joining")
    with open(tmp, "wb") as out:     # each segment is deleted once copied, so the peak is one file plus one segment
        for p in parts:
            with open(p, "rb") as f:
                while b := f.read(1 << 24):
                    out.write(b)
            p.unlink()
    if tmp.stat().st_size != size:
        tmp.unlink()
        raise IOError(f"{dest.name}: joined {tmp.stat().st_size} bytes, expected {size}; rerun to fetch again")
    os.replace(tmp, dest)
    dt = max(1, time.time() - t0)
    print(f"   done in {dt:.0f} s ({size / 1e6 / dt:.1f} MB/s)", flush=True)
    return size, modified


class HTTPRangeFile(io.RawIOBase):
    """A remote file that zipfile can seek in: each read is one HTTP Range request. Used only by
    the test option, to take single images out of the 9.7 GB Visual Genome zip."""

    def __init__(self, client, url):
        self.client, self.url, self.pos = client, url, 0
        self.size, _ = http_size(client, url)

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
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        r = self.client.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        r.raise_for_status()
        data = r.content
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def read_json_zip(path):
    with zipfile.ZipFile(path) as z:
        return orjson.loads(z.read(z.namelist()[0]))


def vg_sample_images(client, vg_dir, image_ids):
    """Copy the chosen images out of the remote zips into small local zips with the same names."""
    for name in ("images.zip", "images2.zip"):
        dest = vg_dir / name
        if dest.exists():
            continue
        remote = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(client, VG_FILES[name]), buffer_size=1 << 20))
        members = {int(os.path.basename(n)[:-4]): n for n in remote.namelist() if n.endswith(".jpg")}
        tmp = dest.with_name(dest.name + ".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as out:
            for i in image_ids:
                if i in members:
                    out.writestr(members[i], remote.read(members[i]))
        os.replace(tmp, dest)


def vg_prepare(paths: Paths, checks: Checks):
    """image_data, region_descriptions and objects JSON -> three Parquet tables. Each image is
    mapped to the zip that holds it (the URL in image_data does not always name the right one)."""
    vg_dir, prep = paths.raw_imagetext / "vg", paths.imagetext / "prep"
    outs = [prep / f"vg_{n}.parquet" for n in ("images", "regions", "objects")]
    if all(o.exists() for o in outs):
        print("-> Visual Genome tables already prepared", flush=True)
        return
    t0 = time.time()
    where = {}
    for name in ("images.zip", "images2.zip"):
        with zipfile.ZipFile(vg_dir / name) as z:
            for n in z.namelist():
                if n.endswith(".jpg"):
                    where[int(os.path.basename(n)[:-4])] = (name, n)
    meta = read_json_zip(vg_dir / "image_data.json.zip")
    rows = [dict(image_id=m["image_id"], width=m["width"], height=m["height"], coco_id=m.get("coco_id"),
                 zip=where[m["image_id"]][0], member=where[m["image_id"]][1]) for m in meta if m["image_id"] in where]
    checks.info("Visual Genome images listed / found in the zips", dict(listed=len(meta), in_zips=len(where), kept=len(rows)))
    keep = {r["image_id"] for r in rows}
    write_parquet(pa.Table.from_pylist(rows, schema=pa.schema([
        ("image_id", pa.int64()), ("width", pa.int32()), ("height", pa.int32()), ("coco_id", pa.int64()),
        ("zip", pa.string()), ("member", pa.string())])), outs[0])
    del meta

    cols = {k: [] for k in ("image_id", "phrase", "x", "y", "w", "h")}
    for img in read_json_zip(vg_dir / "region_descriptions.json.zip"):
        for r in img["regions"]:
            if r["image_id"] in keep:
                cols["image_id"].append(r["image_id"])
                cols["phrase"].append(r["phrase"])
                for k in "xywh":
                    cols[k].append(r["width" if k == "w" else "height" if k == "h" else k])
    write_parquet(pa.table(cols), outs[1])
    checks.info("Visual Genome regions", len(cols["image_id"]))

    cols = {k: [] for k in ("image_id", "name", "x", "y", "w", "h")}
    for img in read_json_zip(vg_dir / "objects.json.zip"):
        if img["image_id"] not in keep:
            continue
        for o in img["objects"]:
            if o.get("names"):
                cols["image_id"].append(img["image_id"])
                cols["name"].append(o["names"][0])
                for k in "xywh":
                    cols[k].append(o[k])
    write_parquet(pa.table(cols), outs[2])
    checks.info("Visual Genome objects", len(cols["image_id"]))
    print(f"   Visual Genome tables in {time.time() - t0:.0f} s", flush=True)


def licence_entry(source):
    group, task, ann, img, where = SOURCES[source]
    return dict(group=group, annotation_licence=ann, image_licence=img, licence_read_at=where)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", default="cauldron,sat,vg", help="any of cauldron, sat, vg")
    ap.add_argument("--sample", type=int, default=None, help="for tests: about this many rows of each source")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    items = set(args.items.split(","))
    paths = Paths()
    banner("P12 download" + (f" (sample of {args.sample})" if args.sample else ""), paths)
    checks = Checks("p12_download", paths, out_name="p12_download" + ("_sample" if args.sample else ""))
    raw = paths.raw_imagetext
    raw.mkdir(parents=True, exist_ok=True)
    man_path = raw / "manifest.json"
    manifest = json.load(open(man_path)) if man_path.exists() else {}
    manifest.update(date=str(date.today()), sample=args.sample, note=CAULDRON_NOTE)
    manifest.setdefault("sources", {})
    api = HfApi()

    if "cauldron" in items:
        listing = cauldron_files(api)
        for config, files in listing.items():
            d = raw / "cauldron" / config
            if args.sample:
                n = hf_sample(CAULDRON, files[0][0], d / "train-00000-sample.parquet", args.sample)
                checks.info(f"cauldron/{config}: sample rows", n)
            else:
                hf_fetch(CAULDRON, [f for f, _ in files], raw / "cauldron", args.workers)
                got = {f: (raw / "cauldron" / f).stat().st_size for f, _ in files if (raw / "cauldron" / f).exists()}
                checks.check(f"cauldron/{config}: {len(files)} shards, each the size the Hub lists",
                             all(got.get(f) == s for f, s in files),
                             dict(shards=len(got), gb=round(sum(got.values()) / 1e9, 2)))
            manifest["sources"][config] = dict(
                repo=CAULDRON, config=config, revision=REVISIONS[CAULDRON],
                files=[dict(path=f, bytes=s) for f, s in files], **licence_entry(config))

    if "sat" in items:
        size = next(iter(api.get_paths_info(SAT, [SAT_FILE], repo_type="dataset", revision=REVISIONS[SAT]))).size
        if args.sample:
            n = hf_sample(SAT, SAT_FILE, raw / "sat" / SAT_FILE, args.sample)
            checks.info("sat: sample rows", n)
        else:
            hf_fetch(SAT, [SAT_FILE], raw / "sat", args.workers)
            got = (raw / "sat" / SAT_FILE).stat().st_size
            checks.check("sat: SAT_static.parquet is the size the Hub lists", got == size, dict(bytes=got, hub=size))
            checks.info("sat: rows", pq.ParquetFile(raw / "sat" / SAT_FILE).metadata.num_rows)
        manifest["sources"]["sat"] = dict(repo=SAT, revision=REVISIONS[SAT], files=[dict(path=SAT_FILE, bytes=size)],
                                          **licence_entry("sat"))

    if "vg" in items:
        vg_dir = raw / "vg"
        vg_dir.mkdir(parents=True, exist_ok=True)
        files = []
        with httpx.Client(follow_redirects=True, timeout=120, headers=UA) as client:
            json_files = [n for n in VG_FILES if n.endswith(".json.zip")]
            for name in json_files:
                size, modified = http_fetch(client, VG_FILES[name], vg_dir / name)
                files.append(dict(path=name, url=VG_FILES[name], bytes=size, last_modified=modified,
                                  sha256=sha256_file(vg_dir / name)))
            if args.sample:
                meta = read_json_zip(vg_dir / "image_data.json.zip")
                ids = sorted(m["image_id"] for m in meta)[: args.sample]
                vg_sample_images(client, vg_dir, ids)
                for name in ("images.zip", "images2.zip"):
                    size, modified = http_size(client, VG_FILES[name])
                    files.append(dict(path=name, url=VG_FILES[name], bytes=size, last_modified=modified, sample=True))
            else:
                for name in ("images.zip", "images2.zip"):
                    size, modified = http_fetch(client, VG_FILES[name], vg_dir / name)
                    sha = sha256_file(vg_dir / name)
                    files.append(dict(path=name, url=VG_FILES[name], bytes=size, last_modified=modified, sha256=sha))
                    checks.check(f"vg: {name} is the size the server lists", (vg_dir / name).stat().st_size == size, size)
        vg_prepare(paths, checks)
        manifest["sources"]["vg"] = dict(url="https://homes.cs.washington.edu/~ranjay/visualgenome/", version="1.2",
                                         files=files, **licence_entry("vg"))

    manifest["sources"]["bridge"] = dict(repo="Embodied-CoT/embodied_features_bridge", note="built from R2 and D1",
                                         **licence_entry("bridge"))
    atomic_write_json(man_path, manifest)
    total = sum(f.stat().st_size for f in raw.rglob("*") if f.is_file())
    checks.info("raw/image_text size on disk (GB)", round(total / 1e9, 2))
    checks.finish()


if __name__ == "__main__":
    main()
