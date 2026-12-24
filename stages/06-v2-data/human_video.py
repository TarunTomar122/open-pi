# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "h5py"]
# ///
"""Human video for run v2 (role video_only; README, "Human video"): which clips `egodex` and `ssv2` pack
(ssv2 is disabled since 24 Dec: its licence forbids public weights; the packer stays for the record),
their instructions, and the packing worker. The stores have the layout of every v2 store (pack_v2.py), with
zeros for state and action; the loader (v2_frames.py) trains the video loss on them and nothing else.

egodex  Apple's EgoDex, read straight out of the zip archives on Apple's server: the list of files of each
        archive (read_index), then one ranged request per file, so a slice needs no full download. Clips of
        2 to 60 s of every task folder of the training archives (test.zip stays out), in a random order fixed
        by the clip's name, up to a cap of hours per task (pick). The caps are equal, except that
        basic_pick_place, the task with the most different objects, gets PICK_PLACE_HOURS. 30 Hz, every 6th
        frame. human_modal.py runs it.
ssv2    Something-Something v2 as Qualcomm distributes it (its archive unpacked, and train.json). The licence
        has to be accepted by the person who downloads it, so nothing here fetches it:
          uv run stages/06-v2-data/human_video.py ssv2 --videos <folder of webm> --labels <train.json> --out <store root>
        The templates that pretend, fail, show something to the camera or move the camera are left out
        (ssv2_keep); the instruction is the label with the object names filled in. 12 Hz to 5 Hz by the
        nearest frame.
epic_kitchens and holoassist, clips cut out of long recordings, are in human_segments.py.
"""
from __future__ import annotations

import argparse
import http.client
import io
import json
import re
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from common import normalise_instruction  # noqa: E402
from sources import ACT_DIM, HUMAN_BAD_TEXT, IMAGE_SIZE, MODEL_HZ, SOURCES, STATE_DIM  # noqa: E402

EGODEX_ARCHIVES = ("part1", "part2", "part3", "part4", "part5", "extra")
EGODEX_FPS = 30
H5_BYTES_PER_FRAME = 4850            # an uncompressed annotation file over its frames (test split: 4,530 to 4,990)
MIN_S, MAX_S = 2.0, 60.0             # clip length kept
PICK_PLACE_HOURS = 8.0


# ---------- zip archives over HTTP ----------
def fetch(url: str, first: int, last: int, tries: int = 6) -> bytes:
    """Bytes first ... last of a URL."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"}), timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"status {r.status}, not a partial answer")
                data = r.read()
            if len(data) == last - first + 1:
                return data
            raise IOError(f"{len(data)} of {last - first + 1} bytes")
        except (OSError, http.client.HTTPException) as e:      # a URLError is an OSError
            if k == tries - 1:
                raise IOError(f"{url.rsplit('/', 1)[-1]} {first}-{last}: {type(e).__name__} {e}") from e
            time.sleep(2 ** k)


def parse_directory(data: bytes) -> list[dict]:
    """The entries of a zip central directory (zip64 too): name, method, crc, csize, size, offset."""
    out, p = [], 0
    while data[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", data[p + 10:p + 12])
        crc, cs, us, fn, ex, cm = struct.unpack("<IIIHHH", data[p + 16:p + 34])
        off, = struct.unpack("<I", data[p + 42:p + 46])
        name = data[p + 46:p + 46 + fn].decode()
        extra, q = data[p + 46 + fn:p + 46 + fn + ex], 0
        while q + 4 <= len(extra):
            tag, n = struct.unpack("<HH", extra[q:q + 4])
            if tag == 1:                              # 64-bit values, only for the fields that overflow
                big = list(struct.unpack(f"<{n // 8}Q", extra[q + 4:q + 4 + n // 8 * 8]))
                us = big.pop(0) if us == 0xFFFFFFFF else us
                cs = big.pop(0) if cs == 0xFFFFFFFF else cs
                off = big.pop(0) if off == 0xFFFFFFFF else off
            q += 4 + n
        out.append(dict(name=name, method=method, crc=crc, csize=cs, size=us, offset=off))
        p += 46 + fn + ex + cm
    return out


def read_index(url: str) -> list[dict]:
    """The file list of a zip archive on a server that answers ranged requests."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        total = int(r.headers["content-length"])
    tail = fetch(url, max(0, total - 70_000), total - 1)
    i = tail.rfind(b"PK\x06\x06")                     # the zip64 record, else the plain one
    if i >= 0:
        size, off = struct.unpack("<QQ", tail[i + 40:i + 56])
    else:
        size, off = struct.unpack("<II", tail[tail.rfind(b"PK\x05\x06"):][12:20])
    return parse_directory(fetch(url, off, off + size - 1))


def read_member(url: str, e: dict) -> bytes:
    """One file of the archive (an entry of read_index), its checksum tested."""
    data = fetch(url, e["offset"], e["offset"] + 30 + len(e["name"]) + 200 + e["csize"])
    fn, ex = struct.unpack("<HH", data[26:30])
    raw = data[30 + fn + ex:30 + fn + ex + e["csize"]]
    out = zlib.decompress(raw, -15) if e["method"] == 8 else raw
    if len(out) != e["size"] or zlib.crc32(out) != e["crc"]:
        raise IOError(f"{e['name']}: wrong checksum")
    return out


# ---------- EgoDex ----------
def egodex_clips(archive: str, entries: list[dict]) -> list[dict]:
    """The clips of one archive: a video and its annotation file, the seconds from the latter's size."""
    by = {e["name"]: e for e in entries}
    out = []
    for name, v in by.items():
        h = by.get(name[:-4] + ".hdf5") if name.endswith(".mp4") else None
        if h is not None:
            out.append(dict(clip=name[:-4], task=name.split("/")[-2], archive=archive, video=v, notes=h,
                            seconds=h["size"] / H5_BYTES_PER_FRAME / EGODEX_FPS))
    return out


def pick(clips: list[dict], hours: float, special: dict | None = None) -> tuple[list[dict], float]:
    """About `hours` of clips over every task: each task gives clips in a random order (by name, so sessions
    mix and a rerun picks the same) until its cap, the same for every task and set so that the total fits;
    special: {task: its own cap in hours}. Returns (clips, the common cap)."""
    special = {"basic_pick_place": PICK_PLACE_HOURS} if special is None else special
    by: dict[str, list] = {}
    for c in clips:
        if MIN_S <= c["seconds"] <= MAX_S:
            by.setdefault(c["task"], []).append(c)
    have = {t: sum(c["seconds"] for c in v) / 3600 for t, v in by.items()}
    fixed = sum(min(have[t], h) for t, h in special.items() if t in have)
    lo, hi = 0.0, max(have.values())
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fixed + sum(min(h, mid) for t, h in have.items() if t not in special) < hours else (lo, mid)
    out = []
    for t in sorted(by):
        left = special.get(t, hi) * 3600
        for c in sorted(by[t], key=lambda c: zlib.crc32(c["clip"].encode())):
            if left <= 0:
                break
            out.append(c)
            left -= c["seconds"]
    return sorted(out, key=lambda c: zlib.crc32(("order/" + c["clip"]).encode())), hi


SLIPS = {"stake": "stack", "unstake": "unstack"}       # the annotators' spelling of the block tasks


def egodex_text(attrs) -> str:
    """The clip's instruction from its annotation file: llm_description, or llm_description2 on a reversible
    task recorded in that direction (which_llm_description). "" when there is none, when the task is
    reversible and the file does not say which way it goes, or when it is known to be wrong (sources.HUMAN_BAD_TEXT)."""
    get = lambda k: (lambda v: "" if v in ("None", "none") else v)(str(attrs.get(k, "") or "").strip())
    one, two, which = get("llm_description"), get("llm_description2"), get("which_llm_description")
    if two and which not in ("1", "2"):
        return ""
    text = normalise_instruction(two if two and which == "2" else one)
    return "" if HUMAN_BAD_TEXT.search(text) else re.sub(r"\b(un)?stake\b", lambda m: SLIPS[m.group()], text)


def egodex_plan(clips: list[dict], shard_rows: int) -> list[list[dict]]:
    """The shards of a plan.json (pack_v2.make_plan's form); length, n_rows and the instruction are filled in
    by the worker, which writes them beside the shard."""
    from pack_v2 import split_of
    shards, cur, n = [], [], 0
    for i, c in enumerate(clips):
        cur.append(dict(episode=i, set=c["task"], robot="human_hand", camera=SOURCES["egodex"].camera, src_episode=c["clip"],
                        fps=EGODEX_FPS, step=6, split=split_of(f"egodex/{c['clip']}"), stats_key="egodex", success=True,
                        archive=c["archive"], video=c["video"], notes=c["notes"]))
        n += int(c["seconds"] * MODEL_HZ) + 1
        if n >= shard_rows:
            shards.append(cur)
            cur, n = [], 0
    return shards + ([cur] if cur else [])


# ---------- Something-Something v2 ----------
# Whole groups of templates that teach a wrong future (pretending, failing), or none (showing, camera motion).
SSV2_DROP = re.compile(r"^(pretending|failing|trying|showing|turning the camera|approaching something with your camera|"
                       r"moving away from something with your camera)\b")


def ssv2_keep(template: str) -> bool:
    return not SSV2_DROP.match(normalise_instruction(template.replace("[", "").replace("]", "")))


def ssv2_units(labels: list[dict], videos: Path) -> list[dict]:
    """The kept clips of train.json whose video is there."""
    from pack_v2 import split_of
    out = []
    for r in labels:
        path = Path(videos) / f"{r['id']}.webm"
        text = normalise_instruction(r["label"])
        if text and ssv2_keep(r["template"]) and path.exists():
            out.append(dict(episode=len(out), set=normalise_instruction(r["template"].replace("[", "").replace("]", "")),
                            robot="human_hand", camera="video", src_episode=str(r["id"]), fps=MODEL_HZ, step=1,
                            split=split_of(f"ssv2/{r['id']}"), stats_key="ssv2", success=True, instructions=[text], path=str(path)))
    return out


# ---------- packing ----------
def grid_rows(n: int, fps: float) -> np.ndarray:
    """The native frame of each 5 Hz row of a clip of n frames: the nearest one to its time."""
    rows = int((n - 1) / fps * MODEL_HZ + 1e-6) + 1
    return np.minimum(np.round(np.arange(rows) * fps / MODEL_HZ).astype(np.int64), n - 1)


def decode(video, fps: float | None = None) -> tuple[list[np.ndarray], np.ndarray]:
    """The 5 Hz frames (256 x 256, the plain bicubic resize of every store) of a clip and their native
    numbers. video: bytes or a path; fps: its rate (default: the file's own)."""
    import av

    from lerobot_io import _resize
    out = {}
    with av.open(io.BytesIO(video) if isinstance(video, bytes) else str(video)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        fps = float(fps or s.average_rate)
        want, r, n = 0, 0, 0
        for n, fr in enumerate(c.decode(s), 1):
            if n - 1 == want:
                out[n - 1] = _resize(fr.to_ndarray(format="rgb24"), IMAGE_SIZE)
                r += 1
                want = int(np.round(r * fps / MODEL_HZ))
    keep = grid_rows(n, fps) if n else np.zeros(0, np.int64)
    keep = keep[[int(k) in out for k in keep]]
    return [out[int(k)] for k in keep], keep


def pack_episode(job):
    """pack_v2.pack_shard's worker for both sources. What only the files say (length, n_rows, instruction) goes
    into $OPI_HUMAN_META/<episode>.json, which finish_units adds to the plan's units."""
    import os

    from pack_v2 import encode_frames
    name, u = job
    try:
        texts = u.get("instructions")
        if name == "egodex":
            import h5py
            url = f"{SOURCES[name].repo}/{u['archive']}.zip"
            with h5py.File(io.BytesIO(read_member(url, u["notes"]))) as f:
                text, n = egodex_text(f.attrs), int(f["transforms/camera"].shape[0])
            if not text:
                return dict(episode=u["episode"], error="no instruction")
            texts = [text]
            imgs, frames = decode(read_member(url, u["video"]), EGODEX_FPS)
            if abs(len(frames) - (-(-n // u["step"]))) > 1:
                return dict(episode=u["episode"], error=f"{len(frames)} rows of video, {n} annotated frames")
        else:
            imgs, frames = decode(u["path"])
        if len(frames) < MIN_S * MODEL_HZ:
            return dict(episode=u["episode"], error="shorter than 2 s")
    except Exception as e:                            # noqa: BLE001  (one bad clip never stops a shard)
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = encode_frames(imgs)
    R = len(frames)
    Path(os.environ["OPI_HUMAN_META"], f"{u['episode']}.json").write_text(
        json.dumps(dict(length=R * u["step"], n_rows=R, instructions=texts)))
    return dict(episode=u["episode"], frames=frames, state=np.zeros((R, STATE_DIM), np.float32),
                action=np.zeros((R, ACT_DIM), np.float32), jpegs=jpegs, std=std, short=0)


def pack_shard(source: str, out: Path, k: int, units: list[dict], workers: int, packer=pack_episode) -> dict:
    """pack_v2.pack_shard, plus meta/units/shard-XXXX.json: the facts of its clips read from the files."""
    import os
    import tempfile

    import pack_v2
    facts = Path(out) / "meta" / "units" / f"shard-{k:04d}.json"
    report = pack_v2.shard_paths(out, k)[2]
    if report.exists() and not facts.exists():
        report.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OPI_HUMAN_META"] = tmp
        done = report.exists()
        rep = pack_v2.pack_shard(SOURCES[source], out, k, units, workers, packer=packer)
        if not done:
            facts.parent.mkdir(parents=True, exist_ok=True)
            pack_v2.atomic_write_json(facts, {p.stem: json.loads(p.read_text()) for p in Path(tmp).glob("*.json")})
    return rep


def finalize(source: str, out: Path, plan: dict) -> dict:
    """The facts into the units, then pack_v2.finalize and the store's stats.json."""
    import pack_v2
    import stats_v2
    for k, units in enumerate(plan["shards"]):
        facts = json.load(open(Path(out) / "meta" / "units" / f"shard-{k:04d}.json"))
        for u in units:
            u.update(facts.get(str(u["episode"]), {}))
    info = pack_v2.finalize(SOURCES[source], out, plan)
    stats_v2.video_only_stats(out)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", choices=["ssv2"], help="egodex is packed by human_modal.py")
    ap.add_argument("--videos", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True, help="the store root (datasets/v2)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-episodes", type=int, default=None, help="a pilot: the first N clips")
    a = ap.parse_args()
    import pack_v2
    out = Path(a.out).expanduser() / a.source
    units = ssv2_units(json.load(open(a.labels)), Path(a.videos))[: a.max_episodes]
    shards, cur = [], []
    for u in units:                                   # about 20 rows a clip
        cur.append(u)
        if len(cur) >= pack_v2.SHARD_FRAMES // 20:
            shards.append(cur)
            cur = []
    shards += [cur] if cur else []
    print(f"{a.source}: {len(units):,} clips in {len(shards)} shards", flush=True)
    for k, s in enumerate(shards):
        pack_shard(a.source, out, k, s, a.workers)
    finalize(a.source, out, dict(shards=shards))


if __name__ == "__main__":
    main()
