"""The two bimanual YAM sources: which episodes each one packs, with which instruction, and how an episode is
packed. yam_modal.py runs it on CPU containers; the store is pack_v2.py's format with 14 numbers of state
and action (convert.yam: degrees and 0 ... 100, the left arm first).

  yam_abc       lerobot/abc_130k_v3_train: up to 5 hours of each task. A task's episodes with subtask labels come
                first (about 29% of the source has them), episodes without fill the rest (pick_cap);
                episodes.parquet says which with has_subtasks. The segments labelled "mistake" go to
                skip_rows, and the loader never draws a chunk that touches one; labelled episodes that are
                mostly mistakes are left out. In the unlabelled episodes nobody marked the mistakes, so
                they stay in (about 7% of the time, by the labelled ones). The other labels are kept as
                subtask_rows and subtasks. The first 25 shards came from an earlier, smaller pick
                (pick_abc: labelled only, hours after the square root of the task's).
                The 224 x 224 videos hold a wide picture between black bars: the bars are cut and the
                picture resized to 256 x 256, as every other store's.
  yam_molmoact  allenai/MolmoAct2-BimanualYAM-Dataset: evenly spaced top-camera video files, every episode
                in them. The operator's task first, Ai2's per-episode instruction second.

Tasks that say the same thing in two ways are merged (TASKS), or a "wrong" instruction drawn for the value
expert (v2.V2Samples) could be a right one.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import convert  # noqa: E402
from common import normalise_instruction  # noqa: E402
from sources import IMAGE_SIZE  # noqa: E402

FPS, STEP = 30.0, 6
MISTAKE = "mistake"
MAX_MISTAKE = 0.5                # an episode with a larger share of its time in mistakes is left out
MAX_WORDS = 30                   # a longer per-episode instruction is not used (the prompt holds 32 tokens)
TASK_POWER = 0.5
MIN_BAR, DARK = 20, 8.0          # letterbox bars: at least this many rows (of 224) darker than this

TASKS = {
    "yam_molmoact": {
        "clothes folding": "fold the clothes",
        "folding clothes": "fold the clothes",
        "fold the cloth": "fold the clothes",
        "sort waste into correct bins and load items into the dishwasher":
            "sort waste into correct bins and load items into the dishwasher rack",
        "scoop and weigh 50g on scale": "scoop item into bowl and weigh 50g on scale",
        "pack container": "pack the container",
        "untangle cables": "untangle the cables",
    },
    "yam_abc": {
        "arrange the flowers into the vase": "place the flowers into the vase",
        "throw the plastic bottles in the bin": "put the plastic bottles in the bin",
        "fold a paper plane with a square sheet of paper (fold left side to right side)":
            "fold a paper plane with a square sheet of paper",
        "fold a paper plane with a square sheet of paper (pick it up from the middle)":
            "fold a paper plane with a square sheet of paper",
        "unlock the padlock with the key": "unlock with the key",
        "place the mixed food into the grocery bags and tie them": "place the food into the grocery bag and tie it",
    },
}


def task_text(source: str, raw: str) -> str:
    """The operator's task, normalised (lower case, no final full stop) and with duplicates merged."""
    t = normalise_instruction(raw or "")
    return TASKS[source].get(t, t)


def instructions(source: str, raw_task: str, annotation: str = "") -> list[str]:
    """The merged task first, then the episode's own instruction when it says something else and is short enough."""
    out = [task_text(source, raw_task)]
    a = normalise_instruction(annotation or "")
    if a and len(a.split()) <= MAX_WORDS and a not in out:
        out.append(a)
    return [t for t in out if t]


# ---------- the subtask labels of ABC-130k ----------
def segments(starts, texts, length: int, fps: float = FPS, step: int = STEP) -> tuple[list[int], list[str], list[int]]:
    """(subtask_rows, subtasks, skip_rows) in 5 Hz rows from the labels' start times in seconds: label k holds
    from its start to the next label's (the last to the end). A row stands for `step` native frames; a row that
    a mistake touches at all is skipped. Neighbouring mistakes are joined."""
    n = -(-length // step)
    order = np.argsort(np.asarray(starts, np.float64), kind="stable")
    t = [float(starts[i]) * fps / step for i in order] + [float(n)]
    rows, names, skip = [], [], []
    for k, i in enumerate(order):
        text = " ".join(str(texts[i]).split())
        a, b = t[k], max(t[k], t[k + 1])
        if text.lower().rstrip(".") == MISTAKE:
            lo, hi = max(0, int(np.floor(a + 1e-6))), min(n, int(np.ceil(b - 1e-6)))
            if hi > lo:
                if skip and lo <= skip[-1]:
                    skip[-1] = max(skip[-1], hi)
                else:
                    skip += [lo, hi]
        elif text:
            rows.append(min(n - 1, int(round(a))))
            names.append(text)
    return rows, names, skip


def mistake_share(skip: list[int], length: int) -> float:
    return sum(b - a for a, b in zip(skip[::2], skip[1::2])) / max(1, -(-length // STEP))


# ---------- which episodes ----------
def even(n: int, k: int) -> list[int]:
    """k of 0 ... n - 1, evenly spaced."""
    k = min(k, n)
    return [int((i + 0.5) * n / k) for i in range(k)]


def task_hours(have: dict[str, float], total: float, power: float = TASK_POWER) -> dict[str, float]:
    """total hours shared over the tasks by have ** power, no task above what it has."""
    out, free, left = {}, dict(have), float(total)
    while free:
        w = {t: h ** power for t, h in free.items()}
        s = sum(w.values())
        full = [t for t in free if left * w[t] / s >= free[t]]
        if not full:
            return {**out, **{t: left * w[t] / s for t in free}}
        for t in full:
            out[t] = free.pop(t)
            left -= out[t]
    return out


def pick_abc(eps: list[dict], hours: float) -> list[dict]:
    """eps: labelled episodes (episode_index, task merged, length, skip_rows)."""
    by: dict[str, list[dict]] = {}
    for e in eps:
        if mistake_share(e["skip_rows"], e["length"]) <= MAX_MISTAKE:
            by.setdefault(e["task"], []).append(e)
    h = lambda es: sum(e["length"] for e in es) / FPS / 3600
    want = task_hours({t: h(es) for t, es in by.items()}, hours)
    out = []
    for t, es in by.items():
        es = sorted(es, key=lambda e: e["episode_index"])
        k = max(1, int(round(len(es) * want[t] / h(es))))
        out += [es[i] for i in even(len(es), k)]
    return sorted(out, key=lambda e: e["episode_index"])


def pick_cap(eps: list[dict], have: dict[str, float], cap: float) -> list[dict]:
    """Fill every task up to `cap` hours: first with episodes that have subtask labels (not mostly mistakes), then
    with unlabelled ones, evenly spaced each time. have: hours per task already packed; eps: the other episodes
    (episode_index, task merged, length, skip_rows, labelled)."""
    by: dict[tuple, list[dict]] = {}
    for e in sorted(eps, key=lambda e: e["episode_index"]):
        if not e["labelled"] or mistake_share(e["skip_rows"], e["length"]) <= MAX_MISTAKE:
            by.setdefault((e["task"], not e["labelled"]), []).append(e)
    have, out = dict(have), []
    for (t, _), es in sorted(by.items()):                 # a task's labelled episodes come before the others
        hours = np.array([e["length"] for e in es]) / FPS / 3600
        left = cap - have.get(t, 0.0)
        if left <= 0:
            continue
        idx = np.arange(len(es))
        if hours.sum() > left:                            # the largest evenly spaced pick that fits
            lo, hi = 0, len(es)
            while lo < hi:
                k = (lo + hi + 1) // 2
                lo, hi = (k, hi) if hours[even(len(es), k)].sum() <= left else (lo, k - 1)
            idx = np.array(even(len(es), lo), int)
        out += [es[i] for i in idx]
        have[t] = have.get(t, 0.0) + float(hours[idx].sum())
    return sorted(out, key=lambda e: e["episode_index"])


def pick_files(eps: list[dict], hours: float) -> list[dict]:
    """Every episode of evenly spaced video files (eps: episode_index, length, video), about `hours` in all."""
    files = sorted({e["video"] for e in eps})
    total = sum(e["length"] for e in eps) / FPS / 3600
    keep = {files[i] for i in even(len(files), max(1, int(round(len(files) * hours / total))))}
    return sorted((e for e in eps if e["video"] in keep), key=lambda e: e["episode_index"])


# ---------- one episode ----------
def bars(imgs) -> int:
    """Rows of black above and below the picture of a letterboxed episode, 0 if there are none. The pictures
    come in several shapes (bars of 28, 42 and 49 rows of 224, a few of 22 to 27), so they are measured; the wrist
    cameras of an episode have the same bars as its top camera."""
    dark = np.max([im.mean((1, 2)) for im in imgs[:: max(1, len(imgs) // 8)]], axis=0) < DARK
    if dark.all():
        return 0
    top, bottom = int(np.argmin(dark)), int(np.argmin(dark[::-1]))
    cut = max(top, bottom) if abs(top - bottom) <= 3 else min(top, bottom)      # a dark scene next to one bar
    return cut if cut >= MIN_BAR else 0


def resize(im: np.ndarray, cut: int = 0, width: int = IMAGE_SIZE) -> np.ndarray:
    from PIL import Image
    if cut:
        im = im[cut: len(im) - cut]
    return np.asarray(Image.fromarray(im).resize((width, IMAGE_SIZE), Image.Resampling.BICUBIC))


def decode(path, t0: float, length: int, fps: float, frames: list[int], size=None) -> tuple[list[np.ndarray], int]:
    """The frames, and 1 if the video is a frame short: only the last one may be missing, and repeats the one before."""
    from lerobot_io import decode_range
    try:
        return decode_range(path, t0, length, fps, size, keep=frames), 0
    except ValueError:
        imgs = decode_range(path, t0, length, fps, size, keep=frames[:-1])
        return imgs + [imgs[-1]], 1


@lru_cache(maxsize=1)
def _table(path: str):
    return pq.read_table(path, columns=["episode_index", "frame_index", "observation.state", "action"])


def pack_episode(job):
    """pack_v2.pack_episode for a YAM unit, which names its own files under its root: data, video and the time t0
    of its first frame in the video."""
    import pack_v2
    from lerobot_io import column
    name, u = job
    try:
        t = _table(f"{u['root']}/{u['data']}")
        t = t.filter(pc.equal(t["episode_index"], u["src_episode"])).sort_by("frame_index")
        if len(t) != u["length"] or t["frame_index"].to_pylist() != list(range(len(t))):
            raise ValueError(f"{len(t)} rows, the episode list says {u['length']}")
        state, action = convert.yam(column(t, "observation.state"), column(t, "action"), u["step"])
        frames = convert.grid(u["length"], u["step"])
        imgs, short = decode(f"{u['root']}/{u['video']}", u["t0"], u["length"], u["fps"], frames,
                             None if name == "yam_abc" else IMAGE_SIZE)
        if name == "yam_abc":
            cut = bars(imgs)
            imgs = [resize(im, cut) for im in imgs]
    except Exception as e:
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = pack_v2.encode_frames(imgs)
    return dict(episode=u["episode"], frames=frames, state=state, action=action, jpegs=jpegs, std=std, short=short)


def make_units(src, eps: list[dict], root: str) -> list[dict]:
    """pack_v2's units from picked episodes (episode_index, length, instructions, data, video, t0, extra)."""
    import pack_v2
    units = [dict(set="", root=root, robot=src.embodiment, camera=src.camera, src_episode=e["episode_index"],
                  length=e["length"], fps=FPS, step=STEP, instructions=e["instructions"], data=e["data"],
                  video=e["video"], t0=e["t0"], extra=e.get("extra", {})) for e in eps]
    for i, u in enumerate(pack_v2._finish_units(src, units)):
        u["episode"] = i
    return units


# ---------- the wrist sidecar ----------
WRIST_KEYS = {"yam_abc": ("observation.images.left_wrist", "observation.images.right_wrist"),
              "yam_molmoact": ("observation.images.left", "observation.images.right")}


def wrist_pair(left: np.ndarray, right: np.ndarray, cut: int = 0) -> np.ndarray:
    """Both wrist views in one 256 x 256 image, each squeezed to 128 wide: the left arm's in the left half."""
    return np.concatenate([resize(left, cut, IMAGE_SIZE // 2), resize(right, cut, IMAGE_SIZE // 2)], 1)


def wrist_episode(job):
    """(episode, [(row, jpeg, std)], cuts, why): cuts are the bars measured on each camera (yam_abc only)."""
    import pack_v2
    name, u, rows, frames = job
    try:
        views = [decode(f"{u['root']}/{v}", t0, u["length"], u["fps"], frames)[0] for v, t0 in u["wrist"]]
        cuts, cut = [0, 0], 0
        if name == "yam_abc":              # one letterbox per episode, on both cameras; a dark view alone must not cut more
            cuts, cut = [bars(v) for v in views], bars([im for v in views for im in v[:: max(1, len(v) // 4)]])
        jpegs, std = pack_v2.encode_frames([wrist_pair(a, b, cut) for a, b in zip(*views)])
    except Exception as e:
        return u["episode"], [], [0, 0], f"{type(e).__name__}: {str(e)[:120]}"
    return u["episode"], list(zip(rows, jpegs, std)), cuts, ""


def pack_wrist_shard(name: str, store: Path, k: int, units: list[dict], workers: int, worker=wrist_episode) -> dict:
    """wrist/shard-XXXX.tar and .parquet for one data shard, in the format of the other stores' wrist sidecars
    (one row per data row in the same order; offset -1, size 0 and std 0 where there is no view). units: the
    plan's units of the shard, each with wrist: [(left video, t0), (right video, t0)]."""
    import io
    import json
    import os
    import tarfile
    import time
    from concurrent.futures import ProcessPoolExecutor

    import pyarrow as pa
    from common import atomic_write_json, write_parquet
    t0, out = time.time(), store / "wrist"
    out.mkdir(parents=True, exist_ok=True)
    tar_path, pq_path, rep_path = out / f"shard-{k:04d}.tar", out / f"shard-{k:04d}.parquet", store / "reports" / f"wrist-shard-{k:04d}.json"
    if pq_path.exists() and rep_path.exists():
        return json.loads(rep_path.read_text())
    d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "frame"])
    ep, row, frame = (d[c].to_numpy() for c in ("episode", "row", "frame"))
    by = {u["episode"]: u for u in units}
    work = [(name, by[int(e)], row[ep == e].tolist(), frame[ep == e].tolist()) for e in np.unique(ep)]
    found, why, cuts = {}, {}, {}
    tmp = tar_path.with_name(tar_path.name + f".tmp{os.getpid()}")
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
        for e, items, cut, bad in (pool.map(worker, work) if pool else map(worker, work)):
            if bad:
                why[str(e)] = bad
            c = f"{cut[0]}/{cut[1]}"
            cuts[c] = cuts.get(c, 0) + 1
            for r, data, std in items:
                info = tarfile.TarInfo(f"{e:07d}/{r:05d}.jpg")
                info.size, info.mtime, info.mode = len(data), 0, 0o444
                tar.addfile(info, io.BytesIO(data))
                found[(e, r)] = (info.name, std)
    if pool:
        pool.shutdown()
    with tarfile.open(tmp, "r") as tar:
        where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
    get = [found.get((int(e), int(r))) for e, r in zip(ep, row)]
    os.replace(tmp, tar_path)
    table = pa.table({"episode": pa.array(ep, pa.int32()), "row": pa.array(row, pa.int32()),
                      "wrist_offset": pa.array([where[g[0]][0] if g else -1 for g in get], pa.int64()),
                      "wrist_size": pa.array([where[g[0]][1] if g else 0 for g in get], pa.int32()),
                      "wrist_std": pa.array([g[1] if g else 0.0 for g in get], pa.float32())})
    rep = dict(shard=k, rows=len(d), with_wrist=len(found), episodes=len(work), episodes_with_wrist=len({e for e, _ in found}),
               missing_why=why, bars=cuts, tar_bytes=tar_path.stat().st_size, seconds=round(time.time() - t0, 1))
    write_parquet(table, pq_path)
    atomic_write_json(rep_path, rep)                 # last: marks the shard done
    return rep


def wrist_info(name: str, store: Path) -> dict:
    """Check every sidecar against its data shard and write meta/wrist.json."""
    import json

    from common import atomic_write_json
    reps, blank = [], 0
    shards = sorted(int(p.stem[-4:]) for p in (store / "data").glob("shard-*.parquet"))
    for k in shards:
        d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row"])
        w = pq.read_table(store / "wrist" / f"shard-{k:04d}.parquet")
        off, size = w["wrist_offset"].to_numpy(), w["wrist_size"].to_numpy()
        n = (store / "wrist" / f"shard-{k:04d}.tar").stat().st_size
        if not (w["episode"].equals(d["episode"]) and w["row"].equals(d["row"]) and ((off == -1) == (size == 0)).all()
                and (off + size <= n).all()):
            raise ValueError(f"wrist shard {k} does not fit data/")
        blank += int((w["wrist_std"].to_numpy()[off >= 0] < 5).sum())
        reps.append(json.loads((store / "reports" / f"wrist-shard-{k:04d}.json").read_text()))
    add = lambda key: sum(r[key] for r in reps)
    cuts = {}
    for r in reps:
        for c, n in r["bars"].items():
            cuts[c] = cuts.get(c, 0) + n
    info = dict(format="open-pi v2 wrist sidecar 1", source=name, camera=list(WRIST_KEYS[name]),
                layout="left arm's wrist view in the left half, right arm's in the right half, each squeezed to 128 x 256",
                image_size=IMAGE_SIZE, jpeg_quality=90, jpeg_subsampling="4:4:4", shards=len(shards), rows=add("rows"),
                rows_with_wrist=add("with_wrist"), coverage=round(add("with_wrist") / max(add("rows"), 1), 4),
                episodes=add("episodes"), episodes_with_wrist=add("episodes_with_wrist"), near_blank_rows=blank, bars=cuts,
                episodes_missing_why={e: w for r in reps for e, w in r["missing_why"].items()}, gb=round(add("tar_bytes") / 1e9, 2))
    atomic_write_json(store / "meta" / "wrist.json", info)
    return info
