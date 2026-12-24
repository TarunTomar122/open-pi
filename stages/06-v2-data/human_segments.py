"""Human video cut out of long recordings (role video_only; README, "Human video"): `epic_kitchens` and
`holoassist`. Which labelled actions become clips, their instructions, and the packing worker. The store, the
grid and the checks are human_video.py's; human_modal.py runs both sources on Modal.

A clip is one labelled action: from its start to its end, or to 2 s after its start when the action is shorter
(the video targets reach 1.2 s ahead, so a clip needs room for them). Actions under 1.2 s or over 60 s are left
out, and so are actions with no manipulation in them (EPIC_SKIP, HOLO_SKIP). The frames are the nearest ones to
start + k / 5 s by the video's own time stamps: the recordings run at 24 to 90 Hz, some at a varying rate.
All clips of a recording go to one split, since neighbours show the same scene.

epic_kitchens  EPIC-KITCHENS-100, train and validation (the test split has no labels). Videos from the
               University of Bristol's server, whole, checked against the published MD5; annotations from
               GitHub at a pinned commit. The instruction is the annotators' narration ("put down plate"), with
               "still washing pan" and "washing pan" turned into "wash pan" (epic_text).
holoassist     HoloAssist's fine-grained actions, train and validation. The videos (896 x 504) are read out of
               the project's 198 GB tar file by ranged requests. The instruction is put together from the labels
               verb, adjective, noun and hand (holo_text). human_video.pick caps the hours per verb and noun.
"""
from __future__ import annotations

import csv
import hashlib
import http.client
import io
import json
import re
import tarfile
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np

import human_video as H
from common import normalise_instruction
from sources import ACT_DIM, IMAGE_SIZE, MODEL_HZ, SOURCES, STATE_DIM

MIN_ACTION_S = 1.2
SEGMENTED = ("epic_kitchens", "holoassist")

EPIC_NOTES = "https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/ea8b40457a400c3fffa1c7f406ef3dc169cc2522"
EPIC_SCRIPTS = "https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-download-scripts/master/data"
EPIC_55 = "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d"      # the 2018 recordings (P01_01)
EPIC_100 = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m"     # the 2020 extension (P01_101)
# EPIC's verb classes with nothing to see in the hands: check, hold, eat, look, search, drink, walk, wait, smell,
# let, finish, choose.
EPIC_SKIP = {24, 34, 35, 38, 48, 60, 67, 72, 75, 79, 80, 85}

HOLO = "https://hl2data.z5.web.core.windows.net/holoassist-data-release"
HOLO_VIDEOS, HOLO_NOTES = f"{HOLO}/video_pitch_shifted.tar", f"{HOLO}/data-annotation-trainval-v1_1.json"
HOLO_SKIP = {"inspect", "stand", "point", "validate", "hold", "approach", "touch"}
HOLO_VERBS = {"withdraw": "take out", "screw": "screw in", "stack/pile": "stack", "mix/stir": "stir"}
HOLO_NOUNS = {"hex_socket_head": "hex socket screw", "hexagon_cap_nut": "cap nut", "dslr": "dslr camera", "ram": "ram stick",
              "paper_stack": "stack of paper", "joy_con_controller": "joy-con controller", "joy_con_strap": "joy-con strap",
              "joy_con_strap_lock": "joy-con strap lock", "lens_caps": "lens caps", "graphic_card": "graphics card"}
# The adjectives that read well before a noun; the rest are typing slips and placeholders ("descriptive - other").
HOLO_ADJECTIVES = set("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
                      "fifteenth sixteenth black blue red white purple magenta green yellow orange silver gray new old damaged "
                      "top middle bottom left right upper back front small little large rectangular rounded transparent".split())


# ---------- downloads ----------
def read_url(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def download(video: dict, path: Path, tries: int = 8) -> None:
    """video: url, size, offset (where the file starts, inside a tar) and md5 ("" when none is published)."""
    done, k = 0, 0
    md5 = hashlib.md5()
    with open(path, "wb") as f:
        while done < video["size"]:
            a = video["offset"] + done
            try:
                q = urllib.request.Request(video["url"], headers={"Range": f"bytes={a}-{video['offset'] + video['size'] - 1}"})
                with urllib.request.urlopen(q, timeout=120) as r:
                    if r.status != 206:
                        raise IOError(f"status {r.status}, not a partial answer")
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
                        md5.update(chunk)
                        done += len(chunk)
                        k = 0
                if done < video["size"]:
                    raise IOError("cut off")
            except (OSError, http.client.HTTPException) as e:
                k += 1
                if k >= tries:
                    raise IOError(f"{video['url'].rsplit('/', 1)[-1]}: {type(e).__name__} {e}") from e
                time.sleep(min(2 ** k, 60))
    if done != video["size"] or (video["md5"] and md5.hexdigest() != video["md5"]):
        raise IOError(f"{video['url'].rsplit('/', 1)[-1]}: wrong size or checksum")


def tar_index(url: str) -> dict[str, tuple[int, int]]:
    """{file name: (offset, size)} of an uncompressed tar on a server that answers ranged requests: one small
    request per header, so a few minutes for thousands of files."""
    host, path = url.split("/", 3)[2:]
    cls = http.client.HTTPSConnection if url.startswith("https") else http.client.HTTPConnection
    c = cls(host, timeout=60)
    c.request("HEAD", f"/{path}")
    r = c.getresponse()
    r.read()
    total = int(r.headers["content-length"])
    out, off, pax = {}, 0, {}
    while off < total:
        for k in range(6):
            try:
                c.request("GET", f"/{path}", headers={"Range": f"bytes={off}-{min(off + 4095, total - 1)}"})
                r = c.getresponse()
                b = r.read()
                if r.status != 206:
                    raise IOError(f"status {r.status}")
                break
            except (OSError, http.client.HTTPException):
                if k == 5:
                    raise
                c.close()
                time.sleep(2 ** k)
        p = 0
        while p + 512 <= len(b):
            if not b[p:p + 512].strip(b"\0"):          # the end mark
                return out
            t = tarfile.TarInfo.frombuf(b[p:p + 512], "utf-8", "surrogateescape")
            if t.type == tarfile.XHDTYPE:              # the long name or size of the next file
                if p + 512 + t.size > len(b):
                    if p == 0:
                        raise IOError(f"a {t.size}-byte header at {off}")
                    break
                s, pax = b[p + 512:p + 512 + t.size], {}
                while s:
                    n = int(s.split(b" ", 1)[0])
                    key, val = s[:n].split(b" ", 1)[1][:-1].split(b"=", 1)
                    pax[key.decode()], s = val.decode(), s[n:]
                size = t.size
            else:
                size = int(pax.get("size", t.size))
                if t.isreg():
                    out[pax.get("path", t.name)] = (off + p + 512, size)
                pax = {}
            p += 512 + (size + 511) // 512 * 512
        off += p
    return out


# ---------- instructions ----------
def epic_text(narration: str, verb: str) -> str:
    """The narration as an instruction; "" when it does not name an object."""
    words = normalise_instruction(narration).split()
    if words and words[0] in ("still", "continue", "continuing"):
        words = words[1:]
    base = verb.split("-")[0]
    if words and words[0].endswith("ing") and base and words[0] != base and words[0][0] == base[0]:
        words[0] = base
    return " ".join(words) if len(words) > 1 else ""


def label(attributes: dict, key: str) -> str:
    v = attributes.get(key)
    v = v[0] if isinstance(v, list) and v else v
    v = str(v or "").strip().lower()
    return "" if v == "none" else v


def holo_text(attributes: dict) -> str:
    """"insert the third hex socket screw with the right hand" from the labels of a fine-grained action."""
    verb, noun, adj, hand = (label(attributes, k) for k in ("Verb", "Noun", "Adjective", "adverbial"))
    if not verb or not noun:
        return ""
    noun = HOLO_NOUNS.get(noun, noun.replace("_", " "))
    words = [HOLO_VERBS.get(verb, verb.replace("_", " ")), "the", *([adj] if adj in HOLO_ADJECTIVES else []), noun]
    if hand in ("left hand", "right hand"):
        words += ["with the", hand]
    return normalise_instruction(" ".join(words))


# ---------- which clips ----------
def seconds(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def span(start: float, end: float) -> tuple[float, float] | None:
    """The clip of an action, or None when the action is too short or too long."""
    return (start, max(end, start + H.MIN_S)) if MIN_ACTION_S <= end - start <= H.MAX_S else None


def clip(video: str, k, start: float, end: float, text: str, group: str, folder: str, fps: float) -> dict | None:
    s = span(start, end)
    if s is None or not text:
        return None
    return dict(clip=f"{video}/{k}", recording=video, task=group, set=folder, start=round(s[0], 3), stop=round(s[1], 3),
                seconds=s[1] - s[0], action_seconds=end - start, text=text, fps=fps)


def epic_clips(rows: list[dict], info: dict[str, dict]) -> list[dict]:
    """rows of EPIC_100_train.csv and EPIC_100_validation.csv; info: video_id -> its row of EPIC_100_video_info.csv."""
    out = [clip(r["video_id"], r["narration_id"].rsplit("_", 1)[1], seconds(r["start_timestamp"]), seconds(r["stop_timestamp"]),
                epic_text(r["narration"], r["verb"]), f"{r['verb_class']}/{r['noun_class']}", r["participant_id"],
                float(info[r["video_id"]]["fps"]))
           for r in rows if int(r["verb_class"]) not in EPIC_SKIP]
    return [c for c in out if c]


def holo_clips(notes: list[dict]) -> list[dict]:
    """The sessions of data-annotation-trainval-v1_1.json. Actions marked "hand not visible" are left out."""
    out = []
    for s in notes:
        for e in s["events"]:
            a = e["attributes"]
            if e["label"] != "Fine grained action" or label(a, "Verb") in HOLO_SKIP or label(a, "adverbial") == "hand not visible":
                continue
            out.append(clip(s["video_name"], e["id"], float(e["start"]), float(e["end"]), holo_text(a),
                            f"{label(a, 'Verb')}/{label(a, 'Noun')}", s["taskType"], float(s["videoMetadata"]["video"]["fps"])))
    return [c for c in out if c]


def union_hours(clips: list[dict]) -> float:
    """Hours of recording the clips cover: actions overlap (two hands, two things at once)."""
    by: dict[str, list] = {}
    for c in clips:
        by.setdefault(c["recording"], []).append((c["start"], c["stop"]))
    total = 0.0
    for spans in by.values():
        end = -1.0
        for a, b in sorted(spans):
            total += max(0.0, b - max(a, end))
            end = max(end, b)
    return total / 3600


def epic_videos(names, splits: dict[str, str], md5: dict[tuple[str, str], str]) -> dict[str, dict]:
    """Where each recording is, as EPIC's own download script finds it. splits: video_id -> train or test, for the
    2018 recordings; md5: (version, path) -> checksum."""
    from concurrent.futures import ThreadPoolExecutor

    def one(v):
        who, n = v.split("_")
        version, base, path = ("100", EPIC_100, f"{who}/videos/{v}.MP4") if len(n) == 3 else \
            ("55", EPIC_55, f"videos/{splits[v]}/{who}/{v}.MP4")
        with urllib.request.urlopen(urllib.request.Request(f"{base}/{path}", method="HEAD"), timeout=120) as r:
            size = int(r.headers["content-length"])
        return v, dict(url=f"{base}/{path}", offset=0, size=size, md5=md5.get((version, path), ""))
    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, sorted(names)))


def load(source: str) -> tuple[list[dict], callable]:
    """(every usable clip, a function: names of recordings -> {name: where its video is})."""
    table = lambda url: list(csv.DictReader(io.StringIO(read_url(url).decode())))
    if source == "epic_kitchens":
        rows = table(f"{EPIC_NOTES}/EPIC_100_train.csv") + table(f"{EPIC_NOTES}/EPIC_100_validation.csv")
        info = {r["video_id"]: r for r in table(f"{EPIC_NOTES}/EPIC_100_video_info.csv")}
        splits = {r["video_id"]: r["split"] for r in table(f"{EPIC_SCRIPTS}/epic_55_splits.csv")}
        md5 = {(r["version"], r["file_remote_path"]): r["md5"] for r in table(f"{EPIC_SCRIPTS}/md5.csv")}
        return epic_clips(rows, info), lambda names: epic_videos(names, splits, md5)
    index = {n.split("/")[0]: v for n, v in tar_index(HOLO_VIDEOS).items() if n.endswith(".mp4")}
    clips = holo_clips(json.loads(read_url(HOLO_NOTES)))           # 85 labelled sessions are not in the archive
    return [c for c in clips if c["recording"] in index], lambda names: {
        n: dict(url=HOLO_VIDEOS, offset=index[n][0], size=index[n][1], md5="") for n in names}


def make_plan(source: str, clips: list[dict], where, hours: float, shard_rows: int, recordings: int = 0) -> tuple[list, dict, dict]:
    """(shards, {recording: where its video is}, a report). hours: at most this much, capped per verb and noun
    (0: every clip); recordings: a pilot, this many of them. Clips of a recording stay together, so a shard
    reads each video once; the recordings are in a random order fixed by their names."""
    from pack_v2 import split_of
    order = lambda v: zlib.crc32(f"{source}/{v}".encode())
    every = clips
    if recordings:
        few = set(sorted({c["recording"] for c in clips}, key=order)[:recordings])
        clips = [c for c in clips if c["recording"] in few]
    have = sum(c["seconds"] for c in clips) / 3600
    cap = 0.0
    if hours and hours < have:
        clips, cap = H.pick(clips, hours, special={})
    clips = sorted(clips, key=lambda c: (order(c["recording"]), c["recording"], c["start"], c["clip"]))
    videos = where({c["recording"] for c in clips})
    shards, cur, n = [], [], 0
    for i, c in enumerate(clips):
        if n >= shard_rows and c["recording"] != cur[-1]["recording"]:
            shards.append(cur)
            cur, n = [], 0
        # like ssv2: the packed clip is a 5 Hz video of its own (fps 5, step 1), `frame` keeps the native numbers
        cur.append(dict(episode=i, set=c["set"], robot="human_hand", camera=SOURCES[source].camera, src_episode=c["clip"],
                        fps=MODEL_HZ, step=1, split=split_of(f"{source}/{c['recording']}"), stats_key=source, success=True,
                        instructions=[c["text"]], recording=c["recording"], start=c["start"], stop=c["stop"], native_fps=c["fps"],
                        action_seconds=round(c["action_seconds"], 3)))
        n += int(c["seconds"] * MODEL_HZ) + 1
    shards += [cur] if cur else []
    total = lambda cs: round(sum(c["seconds"] for c in cs) / 3600, 1)
    rep = dict(clips_usable=len(every), hours_usable=total(every), picked=len(clips), hours=total(clips),
               hours_of_recording=round(union_hours(clips), 1), recordings=len(videos), sets=len({c["set"] for c in clips}),
               verb_noun_pairs=len({c["task"] for c in clips}), instructions=len({c["text"] for c in clips}),
               cap_hours_per_pair=round(cap, 3), gb_to_read=round(sum(v["size"] for v in videos.values()) / 1e9, 1), shards=len(shards),
               without_checksum=sum(not v["md5"] for v in videos.values()))
    return shards, videos, rep


# ---------- packing ----------
def decode_span(path, start: float, stop: float) -> tuple[list[np.ndarray], np.ndarray]:
    """The 5 Hz frames of [start, stop] (seconds, the video's own clock) and their times: for each grid time the
    nearest frame. Grid times past the last frame are left out."""
    import av

    from lerobot_io import _resize
    want = start + np.arange(int((stop - start) * MODEL_HZ + 1e-6) + 1) / MODEL_HZ
    imgs, times, last = [], [], None
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        tb = float(s.time_base)
        c.seek(max(0, int((start - 0.1) / tb)), stream=s)
        take = lambda fr, t: (imgs.append(_resize(fr.to_ndarray(format="rgb24"), IMAGE_SIZE)), times.append(t))
        for fr in c.decode(s):
            if fr.pts is None:
                continue
            t = fr.pts * tb
            while len(imgs) < len(want) and t >= want[len(imgs)]:
                g = want[len(imgs)]
                take(*(last if last is not None and g - last[1] < t - g else (fr, t)))
            last = (fr, t)
            if len(imgs) == len(want):
                break
        gap = 1.5 / MODEL_HZ / 2                      # the clip may end on the last frame, a little before the grid time
        if last is not None and len(imgs) < len(want) and want[len(imgs)] - last[1] < gap:
            take(*last)
    times = np.array(times)
    if len(times) and np.abs(times - want[:len(times)]).max() > gap:
        raise ValueError(f"no frame within {gap:.2f} s of a grid time")
    return imgs, times


def pack_episode(job):
    """pack_v2.pack_shard's worker; the shard's videos are in $OPI_HUMAN_VIDEOS (human_video.pack_episode's twin)."""
    import os

    from pack_v2 import encode_frames
    _, u = job
    try:
        imgs, times = decode_span(Path(os.environ["OPI_HUMAN_VIDEOS"], f"{u['recording']}.mp4"), u["start"], u["stop"])
        if len(imgs) < H.MIN_S * MODEL_HZ:
            return dict(episode=u["episode"], error="shorter than 2 s")
    except Exception as e:                            # noqa: BLE001  (one bad clip never stops a shard)
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = encode_frames(imgs)
    R = len(imgs)
    Path(os.environ["OPI_HUMAN_META"], f"{u['episode']}.json").write_text(json.dumps(dict(length=R, n_rows=R)))
    return dict(episode=u["episode"], frames=np.round(times * u["native_fps"]).astype(np.int64), state=np.zeros((R, STATE_DIM), np.float32),
                action=np.zeros((R, ACT_DIM), np.float32), jpegs=jpegs, std=std, short=0)


def pack_shard(source: str, out: Path, k: int, units: list[dict], videos: dict, workers: int, streams: int = 4) -> dict:
    """Download the shard's recordings, then human_video.pack_shard. A failed download stops the shard: run it again."""
    import os
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    import pack_v2
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OPI_HUMAN_VIDEOS"] = tmp
        t0 = time.time()
        if not pack_v2.shard_paths(out, k)[2].exists():
            names = list(dict.fromkeys(u["recording"] for u in units))
            with ThreadPoolExecutor(streams) as pool:
                list(pool.map(lambda n: download(videos[n], Path(tmp) / f"{n}.mp4"), names))
            gb = sum(videos[n]["size"] for n in names) / 1e9
            print(f"{source} shard {k}: {len(names)} videos, {gb:.1f} GB in {time.time() - t0:.0f} s", flush=True)
        return H.pack_shard(source, out, k, units, workers, packer=pack_episode)
