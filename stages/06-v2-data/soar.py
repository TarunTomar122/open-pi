"""SOAR's real failures for stage 5 (docs/pilots/2026-12-21-real-failures.md): fetch, index and pack.

SOAR (rail-berkeley/soar; Zhou et al., CoRL 2024) collected about 30,000 autonomous episodes on the
WidowX 250 of BridgeData V2: 5 Hz, a 7-number action (6 end-effector deltas and the absolute
gripper, 1 = open) and a 7-number state (x, y, z, roll, pitch, yaw, gripper), the 256 x 256 JPEG
camera `observation/image_0`, reset-free. Its RLDS release splits episodes into `success` (10,018,
45.8 GB) and `failure` (20,562, 99.0 GB in 1,024 shards of about 97 MB; every step also carries a
256 x 256 goal image, about half the bytes). The success labels come from a VLM judge whose precision
on success is 0.63, so about a third of the "successes" are failures; the failures are real failures
(recall 1.0 on the authors' hand check). We pack the failure split's episodes that have an
instruction (all of them: the converter asserts it, so has_language is always True), as value-only
data, and leave the success split for a later re-judging (SUCCESS_HOOK).

Why the RLDS split and not the NumPy zip (27.2 GB, MP4 video, successes and failures mixed): the
RLDS frames are the same MP4 frames saved as JPEG, so neither is cleaner in pixels; the RLDS split
gives the outcome by file, 1,024 large resumable downloads, and ready JPEGs. The zip is smaller (the
failures' own files are about 7 GB), but reaching them means ranged reads of about 20,000 folders
inside one zip on a server that rate-limits bursts. `fetch` compacts each shard as it lands (drops the
goal images and fields we never read), so the raw folder holds about half of the 99 GB.

The data's licence is not stated (the code is MIT; the model card says license: null). We record the
attribution (sources.SOAR_ATTRIBUTION) and never redistribute the raw or packed data
(sources.Source.redistribute False; the HF backup skips it).

  soar.py fetch --out <raw>/soar_fail [--shards 0-1023]      resumable download of the failure split
  soar.py sample --out <folder>/soar_fail --files 2          the first shards, for tests and pilots
  soar.py index --raw <raw>/soar_fail                        the per-episode index (made by pack_v2 too)
pack_v2.py --source soar_fail then packs it like every other source.

The fetch needs numpy only for the compaction; the index and the packing read the TFRecord files with
tfrecord_io.py (no TensorFlow).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sources import SOAR_URL  # noqa: E402

N_FAILURE_FILES = 1024
FAILURE_FILE = "soar_dataset-failure.tfrecord-{:05d}-of-01024"
SUCCESS_FILE = "soar_dataset-success.tfrecord-{:05d}-of-00512"
META_FILES = ("dataset_info.json", "features.json")
USER_AGENT = "open-pi-data-fetch"
# A later re-judging of SOAR's "success" split (a better judge on the episodes, then the real
# successes as demonstrations and the rest as failures) plugs in here: a callable
# (episode dict) -> True / False / None (None: leave the episode out). Not set: the split is not used.
SUCCESS_HOOK = None
KEYS = ("episode_metadata/has_language", "episode_metadata/success", "episode_metadata/file_path",
        "steps/language_instruction", "steps/action", "steps/observation/state")


def _get(url: str, dest: Path, tries: int = 6) -> int:
    """Download url to dest, resuming a partial file; returns its size. Backs off on 429 and errors."""
    tmp = dest.with_name(dest.name + ".part")
    for a in range(tries):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:          # the server ignored the range: start again
                    have = 0
                with open(tmp, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
            os.replace(tmp, dest)
            return dest.stat().st_size
        except Exception as e:                        # noqa: BLE001  (rate limits, dropped connections)
            if a == tries - 1:
                raise
            wait = 30 * (a + 1) if "429" in str(e) else 10 * (a + 1)
            print(f"{dest.name}: {type(e).__name__} ({str(e)[:80]}), retrying in {wait} s", flush=True)
            time.sleep(wait)
    return 0


def _size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers.get("Content-Length") or 0) or None
    except Exception:                                 # noqa: BLE001
        return None


def parse_range(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [k for k in out if 0 <= k < n]


COMPACT_KEYS = ("episode_metadata/has_language", "episode_metadata/success", "episode_metadata/file_path",
                "episode_metadata/task_list", "steps/language_instruction", "steps/action",
                "steps/observation/state", "steps/observation/image_0", "steps/is_first", "steps/is_last")


def compact(path: Path) -> tuple[int, int]:
    """Rewrite one downloaded shard with only COMPACT_KEYS (no goal images); a marker file records it.
    Returns (bytes before, bytes after)."""
    import tfrecord_io as T
    path = Path(path)
    mark = path.with_name(path.name + ".compact")
    before = path.stat().st_size
    if mark.exists():
        return int(mark.read_text().split()[0]), before
    tmp = path.with_name(path.name + ".tmp")
    T.write_records(tmp, (T.write_example(T.parse_example(rec, COMPACT_KEYS)) for rec in T.records(path)))
    os.replace(tmp, path)
    mark.write_text(f"{before} {path.stat().st_size}\n")
    return before, path.stat().st_size


def fetch(out: Path, shards: str | None = None, pause: float = 0.5, keep_goals: bool = False) -> int:
    """The failure split (or the given shards) into out/rlds/, resumable: a shard already here (whole,
    or compacted) is skipped. Each shard is compacted as it lands unless keep_goals. Writes out/.fetched
    when every shard is here. Returns the files fetched."""
    rl = Path(out) / "rlds"
    rl.mkdir(parents=True, exist_ok=True)
    for f in META_FILES:
        if not (rl / f).exists():
            _get(f"{SOAR_URL}/{f}", rl / f)
    got = 0
    ks = parse_range(shards, N_FAILURE_FILES)
    for k in ks:
        name = FAILURE_FILE.format(k)
        dest = rl / name
        if dest.exists():
            if dest.with_name(name + ".compact").exists():
                continue
            want = _size(f"{SOAR_URL}/{name}")
            if want is None or dest.stat().st_size == want:
                if not keep_goals:
                    compact(dest)
                continue
            dest.unlink()
        _get(f"{SOAR_URL}/{name}", dest)
        if not keep_goals:
            compact(dest)
        got += 1
        if got % 50 == 0:
            print(f"soar_fail: {got} of {len(ks)} shards", flush=True)
        time.sleep(pause)                             # the RAIL server rate-limits bursts (429)
    if len(ks) == N_FAILURE_FILES and all((rl / FAILURE_FILE.format(k)).exists() for k in ks):
        (Path(out) / ".fetched").touch()
    return got


def fetch_sample(out: Path, n_files: int = 1) -> int:
    return fetch(out, f"0-{n_files - 1}")


def shard_files(raw_dir: Path) -> list[Path]:
    return sorted((Path(raw_dir) / "rlds").glob("soar_dataset-failure.tfrecord-*-of-01024"))


INDEX_VERSION = 2                 # bump when index() rows gain fields


def index(raw_dir: Path) -> list[dict]:
    """One row per episode of every failure shard on disk: file, byte offset, steps, has_language,
    success, instruction. Cached per shard in raw_dir/index/ (made once, then reused)."""
    import tfrecord_io as T
    idx_dir = Path(raw_dir) / "index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in shard_files(raw_dir):
        cache = idx_dir / (path.name + ".json")
        if cache.exists():
            c = json.load(open(cache))
            if c.get("bytes") == path.stat().st_size and c.get("version") == INDEX_VERSION:
                rows += c["episodes"]
                continue
        eps = []
        for pos, (off, rec) in enumerate(T.records_at(path)):
            ep = T.parse_example(rec, KEYS)
            g = ep.get("steps/observation/state", [])[6::7] or [0.0]
            texts = [x.decode("utf-8", "replace") for x in ep.get("steps/language_instruction", [])]
            text = next((t for t in texts if t.strip()), "")
            eps.append(dict(file=path.name, offset=off, size=len(rec), pos=pos,
                            steps=len(ep.get("steps/action", [])) // 7,
                            has_language=bool((ep.get("episode_metadata/has_language") or [0])[0]),
                            success=bool((ep.get("episode_metadata/success") or [0])[0]),
                            instruction=text, grip_min=float(min(g)), grip_max=float(max(g)),
                            file_path=(ep.get("episode_metadata/file_path") or [b""])[0].decode()))
        json.dump(dict(bytes=path.stat().st_size, version=INDEX_VERSION, episodes=eps), open(cache, "w"))
        rows += eps
    return rows


def episode_id(row: dict) -> int:
    """A stable integer id: shard number * 1000 + position in the shard."""
    return int(row["file"].split("-")[-3]) * 1000 + int(row["pos"])


def list_units(src, raw: Path, max_episodes: int | None) -> list[dict]:
    """pack_v2's units: the failure episodes with language (has_language and a non-empty instruction),
    in shard order."""
    from common import normalise_instruction
    base = Path(raw) / (src.raw_from or src.name)
    units = []
    for r in index(base):
        if r["success"] or not r["has_language"] or not r["instruction"].strip() or r["steps"] < 2:
            continue
        if not GRIP_RANGE[0] <= r["grip_min"] <= r["grip_max"] <= GRIP_RANGE[1]:
            continue                                  # a gripper reading in other units
        units.append(dict(set="", root=str(base / "rlds" / r["file"]), robot="widowx", camera=src.camera,
                          src_episode=episode_id(r), offset=r["offset"], size=r["size"], length=r["steps"],
                          fps=src.fps, step=src.step, instructions=[normalise_instruction(r["instruction"])],
                          success=False, file_path=r["file_path"]))
        if max_episodes and len(units) >= max_episodes:
            break
    return units


def read_episode(path: str, offset: int, size: int) -> dict:
    import tfrecord_io as T
    with open(path, "rb") as f:
        f.seek(offset)
        rec = f.read(size)
    return T.parse_example(rec, ("steps/observation/image_0", "steps/observation/state", "steps/action"))


def raw_arrays(ep: dict):
    """SOAR's own state and action, [T, 7] each."""
    import numpy as np
    n = len(ep["steps/action"]) // 7
    return (np.asarray(ep["steps/observation/state"], np.float32).reshape(n, 7),
            np.asarray(ep["steps/action"], np.float32).reshape(n, 7))


def convert(ep: dict):
    """State and action into the shared 7 slots as Bridge's are in v1 (convert.bridge_relabel): state
    x, y, z, roll, pitch, yaw, gripper (1 = open); action the reached end-effector change of the step
    and the absolute gripper command (1 = open). SOAR runs at Bridge's 5 Hz, so one row per step."""
    import convert as C
    s, a = raw_arrays(ep)
    return C.bridge_relabel(s, a)


GRIP_RANGE = (-0.1, 1.1)    # a state gripper outside this is in other units (one pilot episode reads 1 ... 136)


def pack_episode(src, u: dict) -> dict:
    """pack_v2's worker for one SOAR episode: JPEG frames decoded and stored again at the stores'
    quality (256 x 256 already), state and action as Bridge."""
    import io
    import numpy as np
    from PIL import Image
    import pack_v2
    try:
        ep = read_episode(u["root"], u["offset"], u["size"])
        state, action = convert(ep)
        jp = ep["steps/observation/image_0"]
        if len(jp) != len(state):
            raise ValueError(f"{len(jp)} frames for {len(state)} steps")
        imgs = []
        for b in jp:
            im = Image.open(io.BytesIO(b)).convert("RGB")
            if im.size != (256, 256):
                im = im.resize((256, 256), Image.BICUBIC)
            imgs.append(np.asarray(im))
    except Exception as e:                            # noqa: BLE001
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = pack_v2.encode_frames(imgs)
    return dict(episode=u["episode"], frames=np.arange(len(state)), state=state, action=action, jpegs=jpegs, std=std,
                short=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("--shards", help="e.g. 0-99; default all 1,024")
    f.add_argument("--keep-goals", action="store_true", help="keep each shard whole (goal images included)")
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--files", type=int, default=1)
    i = sub.add_parser("index")
    i.add_argument("--raw", required=True)
    a = ap.parse_args()
    if a.cmd == "fetch":
        n = fetch(Path(a.out).expanduser(), a.shards, keep_goals=a.keep_goals)
        print(f"soar_fail: fetched {n} shards", flush=True)
    elif a.cmd == "sample":
        fetch_sample(Path(a.out).expanduser(), a.files)
    else:
        sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
        rows = index(Path(a.raw).expanduser())
        keep = [r for r in rows if not r["success"] and r["has_language"] and r["instruction"].strip()]
        odd = [r for r in keep if not GRIP_RANGE[0] <= r["grip_min"] <= r["grip_max"] <= GRIP_RANGE[1]]
        ok = [r for r in keep if r not in odd]
        print(json.dumps(dict(episodes=len(rows), with_language=len(keep), odd_gripper=len(odd), packed=len(ok),
                              steps=sum(r["steps"] for r in ok), min_steps=min((r["steps"] for r in ok), default=0),
                              max_steps=max((r["steps"] for r in ok), default=0),
                              mean_steps=round(sum(r["steps"] for r in ok) / max(1, len(ok)), 1))), flush=True)


if __name__ == "__main__":
    main()
