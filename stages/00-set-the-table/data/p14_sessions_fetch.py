# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0"]
# ///
"""P14 sessions, part 1: read what we need from the raw BridgeData V2 zip without downloading it.

BridgeData V2 was recorded as continuous teleoperated play. The raw release keeps each recording
session in its own timestamped folder, raw/<source>/.../<YYYY-MM-DD_HH-MM-SS>/raw/traj_group0/traj<i>/,
with obs_dict.pkl (time stamps and arm states for every step), lang.txt and the camera JPEGs. The
public zip (about 441 GB) serves byte ranges, so we fetch only the small files:

  index   read the zip's central directory (about 1 GB, streamed, not stored) and write one line per
          teleoperated trajectory: its folder, number, frame count and the zip offsets of obs_dict.pkl,
          lang.txt and the first and last camera frames.
  obs     fetch obs_dict.pkl and lang.txt of every trajectory (about 11 KB each) and keep the time
          stamps, the 7-number arm state at every step and the instruction.
  images  fetch the first and last camera frame of chosen trajectories, shrunk to 160 x 120.

The server rate-limits (it answers 429 when pushed), so every request asks for many ranges at once
(multipart byte ranges over HTTP/2, through curl), at most --workers requests run in parallel, and a
429 makes the worker wait and retry. Every file is checked against the CRC-32 in its zip header.
Each mode appends to its output and skips what is already there, so it can be stopped and rerun.

Outputs, in derived/sessions/ under OPI_DATA:
  trajs.jsonl     the index
  obs.jsonl       one line per trajectory: key, t (time stamps), s (arm states), lang
  images/<key>/{first,last}.jpg

Run from the repo root:
  uv run stages/00-set-the-table/data/p14_sessions_fetch.py index
  uv run stages/00-set-the-table/data/p14_sessions_fetch.py obs
  uv run stages/00-set-the-table/data/p14_sessions_fetch.py images --keys derived/sessions/image_keys.txt
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/demos_8_17.zip"
ZIP_SIZE = 441_422_383_515
HEADER_SLACK = 400        # room for the local header's name and extra field (names are about 110 bytes)
TRAJ_RE = re.compile(r"^(raw/.*?/(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d))/raw/traj_group(\d+)/traj(\d+)/(.*)$")


def out_dir() -> Path:
    root = Path(os.environ.get("OPI_DATA", "~/open-pi-data")).expanduser()
    d = root / "derived" / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def traj_key(r: dict) -> str:
    """A trajectory's key: its session folder (without the leading raw/) and number."""
    return f"{r['dir'][4:]}/traj{r['t']}"


# ---------- HTTP ----------
def curl_ranges(ranges: list[tuple[int, int]], tries: int = 8) -> dict[int, bytes]:
    """Fetch byte ranges [a, b] in one request. Returns {start of each part: bytes}; the server may
    merge ranges, so callers look up each wanted range inside the parts."""
    # Apache answers overlapping or too many ranges with the whole 441 GB file, so merge ranges that
    # overlap or sit close together, and cap the response size so a bad answer stops at once.
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1] + 2048:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    assert len(merged) <= 150, "too many ranges for one request"
    spec = ",".join(f"{a}-{b}" for a, b in merged)
    cap = sum(b - a + 1 for a, b in merged) + 400 * len(merged) + 65536
    wait = 20
    for _ in range(tries):
        with tempfile.TemporaryDirectory() as td:
            hdr, body = Path(td) / "h", Path(td) / "b"
            p = subprocess.run(["curl", "-s", "--http2", "--max-time", "180", "--max-filesize", str(cap), "-r", spec,
                                "-D", str(hdr), "-o", str(body), "-w", "%{http_code}", URL], capture_output=True, text=True)
            code = p.stdout.strip()
            if code == "206":
                h = hdr.read_text(errors="replace")
                b = body.read_bytes()
                try:
                    return parse_parts(h, b)
                except Exception as ex:          # a truncated body: retry
                    print(f"bad body ({ex}), retrying", file=sys.stderr, flush=True)
            elif code == "429":
                print(f"429, waiting {wait} s", file=sys.stderr, flush=True)
                time.sleep(wait)
                wait = min(wait * 2, 600)
                continue
            elif code == "200":
                raise RuntimeError("the server ignored the ranges and sent the whole file")
            else:
                print(f"http {code or p.returncode}, retrying", file=sys.stderr, flush=True)
        time.sleep(5)
    raise RuntimeError("giving up on a range request")


def parse_parts(headers: str, body: bytes) -> dict[int, bytes]:
    m = re.search(r"content-type:\s*multipart/byteranges;\s*boundary=(\S+)", headers, re.I)
    if not m:                                    # a single range comes back as one plain part
        a, b = map(int, re.search(r"content-range:\s*bytes (\d+)-(\d+)/", headers, re.I).groups())
        assert len(body) == b - a + 1, "short single part"
        return {a: body}
    out, pos = {}, 0
    marker = b"--" + m.group(1).strip('"').encode()
    while True:
        i = body.find(marker, pos)
        if i < 0 or body[i + len(marker):i + len(marker) + 2] == b"--":
            break
        j = body.find(b"\r\n\r\n", i)
        cr = re.search(rb"Content-Range:\s*bytes (\d+)-(\d+)/", body[i:j], re.I)
        a, b = int(cr.group(1)), int(cr.group(2))
        data = body[j + 4:j + 4 + (b - a + 1)]
        assert len(data) == b - a + 1, "short part"
        out[a] = data
        pos = j + 4 + len(data)
    assert out, "no parts"
    return out


def entry_range(e) -> tuple[int, int]:
    off, cs, _ = e
    return off, off + 30 + HEADER_SLACK + cs


def extract(parts: dict[int, bytes], e) -> bytes:
    """One zip member's bytes from the fetched parts, checked against the CRC-32 in its local header."""
    off, cs, comp = e
    start = max(a for a in parts if a <= off)
    d = parts[start][off - start:]
    assert d[:4] == b"PK\x03\x04", "not a local header"
    flag, method, crc, fl, el = struct.unpack("<6xHH4xI8xHH", d[:30])
    raw = d[30 + fl + el:30 + fl + el + cs]
    assert len(raw) == cs, "member cut short"
    data = zlib.decompress(raw, -15) if comp == 8 else raw
    if not flag & 8:
        assert zlib.crc32(data) == crc, "CRC mismatch"
    return data


class SafeUnpickler(pickle.Unpickler):
    """obs_dict.pkl holds numpy arrays only; refuse anything else."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
          ("numpy._core.multiarray", "scalar"), ("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_pickle(b: bytes):
    return SafeUnpickler(io.BytesIO(b)).load()


# ---------- index ----------
def zip_tail():
    parts = curl_ranges([(ZIP_SIZE - 65536, ZIP_SIZE - 1)])
    tail = parts[ZIP_SIZE - 65536]
    j = tail.rfind(b"PK\x06\x06")
    assert j >= 0, "no zip64 end record"
    _, _, _, _, _, _, _, n, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", tail[j:j + 56])
    return n, cd_size, cd_off


def parse_central(buf: bytes, trajs: dict) -> int:
    """Parse whole central-directory records from buf; return the bytes used."""
    i = 0
    while i + 46 <= len(buf) and buf[i:i + 4] == b"PK\x01\x02":
        (_, _, _, _, comp, _, _, _, cs, us, fl, el, cl, _, _, _, off) = struct.unpack("<IHHHHHHIIIHHHHHII", buf[i:i + 46])
        if i + 46 + fl + el + cl > len(buf):
            break
        name = buf[i + 46:i + 46 + fl].decode("utf8", "replace")
        extra = buf[i + 46 + fl:i + 46 + fl + el]
        if 0xFFFFFFFF in (off, cs, us):
            k = 0
            while k + 4 <= len(extra):
                hid, hs = struct.unpack("<HH", extra[k:k + 4])
                d, q = extra[k + 4:k + 4 + hs], 0
                if hid == 1:
                    if us == 0xFFFFFFFF:
                        us = struct.unpack("<Q", d[q:q + 8])[0]; q += 8
                    if cs == 0xFFFFFFFF:
                        cs = struct.unpack("<Q", d[q:q + 8])[0]; q += 8
                    if off == 0xFFFFFFFF:
                        off = struct.unpack("<Q", d[q:q + 8])[0]; q += 8
                k += 4 + hs
        m = TRAJ_RE.match(name)
        if m:
            t = trajs.setdefault((m.group(1), int(m.group(3)), int(m.group(4))), {"imgs": {}})
            rest = m.group(5)
            if rest == "lang.txt":
                t["lang"] = (off, cs, comp)
            elif rest == "obs_dict.pkl":
                t["obs"] = (off, cs, comp)
            elif rest.startswith("images0/im_") and rest.endswith(".jpg"):
                t["imgs"][int(rest[len("images0/im_"):-4])] = (off, cs, comp)
        i += 46 + fl + el + cl
    return i


def cmd_index(args):
    n, cd_size, cd_off = zip_tail()
    print(f"central directory: {n:,} entries, {cd_size / 1e9:.2f} GB", flush=True)
    trajs, buf, pos, step = {}, b"", cd_off, 64 << 20
    while pos < cd_off + cd_size:
        end = min(pos + step, cd_off + cd_size) - 1
        buf += curl_ranges([(pos, end)])[pos]
        used = parse_central(buf, trajs)
        buf, pos = buf[used:], end + 1
        print(f"  {(pos - cd_off) / cd_size:.0%}  trajectories {len(trajs):,}", flush=True)
    path = out_dir() / "trajs.jsonl"
    with open(path.with_suffix(".tmp"), "w") as f:
        for (d, g, t), v in sorted(trajs.items()):
            imgs = v["imgs"]
            f.write(json.dumps(dict(dir=d, g=g, t=t, nimg=len(imgs), lang=v.get("lang"), obs=v.get("obs"),
                                    first=imgs.get(0), last=imgs[max(imgs)] if imgs else None)) + "\n")
    os.replace(path.with_suffix(".tmp"), path)
    print(f"wrote {path} ({len(trajs):,} trajectories)")


# ---------- obs ----------
def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in open(path):
        try:
            out.add(json.loads(line)["key"])
        except Exception:
            pass                                  # a half-written last line from an interrupted run
    return out


def run_batches(batches, work, workers: int, label: str):
    lock, t0, n = threading.Lock(), time.time(), [0]

    def one(b):
        r = work(b)
        with lock:
            n[0] += 1
            if n[0] % 20 == 0 or n[0] == len(batches):
                el = time.time() - t0
                print(f"{label}: {n[0]}/{len(batches)} batches, {el / 60:.1f} min, "
                      f"about {el / n[0] * (len(batches) - n[0]) / 60:.0f} min left", flush=True)
        return r

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, batches))


def cmd_obs(args):
    od = out_dir()
    rows = [json.loads(l) for l in open(od / "trajs.jsonl")]
    rows = [r for r in rows if r["obs"]]
    out = od / "obs.jsonl"
    have = done_keys(out)
    todo = sorted([r for r in rows if traj_key(r) not in have], key=lambda r: r["obs"][0])
    if args.limit:
        todo = todo[:args.limit]
    print(f"obs: {len(have):,} done, {len(todo):,} to fetch", flush=True)
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    lock = threading.Lock()
    fout = open(out, "a")

    def work(batch):
        ents = [r["obs"] for r in batch] + [r["lang"] for r in batch if r["lang"]]
        parts = curl_ranges(sorted(entry_range(e) for e in ents))
        lines = []
        for r in batch:
            try:
                o = load_pickle(extract(parts, r["obs"]))
                lang = extract(parts, r["lang"]).decode("utf8", "replace") if r["lang"] else ""
                ts = np.asarray(o["time_stamp"], np.float64)
                st = np.asarray(o["full_state"], np.float32)
                lines.append(json.dumps(dict(key=traj_key(r), t=[round(float(x), 3) for x in ts],
                                             s=np.round(st, 5).tolist(), lang=lang)))
            except Exception as ex:
                lines.append(json.dumps(dict(key=traj_key(r), error=str(ex)[:200])))
        with lock:
            fout.write("\n".join(lines) + "\n")
            fout.flush()
        time.sleep(args.pause)

    run_batches(batches, work, args.workers, "obs")
    fout.close()


# ---------- images ----------
def cmd_images(args):
    from PIL import Image
    od = out_dir()
    rows = {traj_key(r): r for r in map(json.loads, open(od / "trajs.jsonl"))}
    want = [l.split() for l in open(args.keys) if l.strip()]          # lines: "<key> first|last"
    todo = [(k, w) for k, w in want if k in rows and rows[k][w] and not (od / "images" / k / f"{w}.jpg").exists()]
    print(f"images: {len(want) - len(todo):,} present or unknown, {len(todo):,} to fetch", flush=True)
    todo.sort(key=lambda kw: rows[kw[0]][kw[1]][0])
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]

    def work(batch):
        parts = curl_ranges(sorted(entry_range(rows[k][w]) for k, w in batch))
        for k, w in batch:
            try:
                im = Image.open(io.BytesIO(extract(parts, rows[k][w]))).convert("RGB").resize((160, 120), Image.BILINEAR)
                p = od / "images" / k / f"{w}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                im.save(p.with_suffix(".tmp.jpg"), quality=90)
                os.replace(p.with_suffix(".tmp.jpg"), p)
            except Exception as ex:
                print(f"{k} {w}: {ex}", file=sys.stderr, flush=True)
        time.sleep(args.pause)

    run_batches(batches, work, args.workers, "images")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    o = sub.add_parser("obs")
    o.add_argument("--batch", type=int, default=40, help="trajectories per request")
    o.add_argument("--limit", type=int, default=0)
    i = sub.add_parser("images")
    i.add_argument("--keys", required=True)
    i.add_argument("--batch", type=int, default=24, help="frames per request (about 120 KB each)")
    for p in (o, i):
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--pause", type=float, default=0.5, help="seconds each worker waits between requests")
    args = ap.parse_args()
    dict(index=cmd_index, obs=cmd_obs, images=cmd_images)[args.cmd](args)


if __name__ == "__main__":
    main()
