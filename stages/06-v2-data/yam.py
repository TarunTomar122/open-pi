"""The two bimanual YAM sources: which episodes each one packs, with which instruction, and how an episode is
packed. yam_modal.py runs it on CPU containers; the store is pack_v2.py's format with 14 numbers of state
and action (convert.yam: degrees and 0 ... 100, the left arm first).

  yam_abc       lerobot/abc_130k_v3_train: only episodes with subtask labels (about 29%). Hours per task
                follow the square root of the task's labelled hours, so its 201 tasks stay varied; within a
                task the episodes are evenly spaced. The segments labelled "mistake" go to skip_rows in
                episodes.parquet, and the loader never draws a chunk that touches one; episodes that are
                mostly mistakes are left out. The other labels are kept as subtask_rows and subtasks.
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
def segments(starts, texts, length: int) -> tuple[list[int], list[str], list[int]]:
    """(subtask_rows, subtasks, skip_rows) in 5 Hz rows from the labels' start times in seconds: label k holds
    from its start to the next label's (the last to the end). A row stands for STEP native frames; a row that
    a mistake touches at all is skipped. Neighbouring mistakes are joined."""
    n = -(-length // STEP)
    order = np.argsort(np.asarray(starts, np.float64), kind="stable")
    t = [float(starts[i]) * FPS / STEP for i in order] + [float(n)]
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


def pick_files(eps: list[dict], hours: float) -> list[dict]:
    """Every episode of evenly spaced video files (eps: episode_index, length, video), about `hours` in all."""
    files = sorted({e["video"] for e in eps})
    total = sum(e["length"] for e in eps) / FPS / 3600
    keep = {files[i] for i in even(len(files), max(1, int(round(len(files) * hours / total))))}
    return sorted((e for e in eps if e["video"] in keep), key=lambda e: e["episode_index"])


# ---------- one episode ----------
def bars(imgs) -> int:
    """Rows of black above and below the picture of a letterboxed episode, 0 if there are none. The pictures
    come in several shapes (bars of 28, about 35 and 42 rows of 224 were seen), so they are measured."""
    dark = np.max([im.mean((1, 2)) for im in imgs[:: max(1, len(imgs) // 8)]], axis=0) < DARK
    if dark.all():
        return 0
    top, bottom = int(np.argmin(dark)), int(np.argmin(dark[::-1]))
    cut = max(top, bottom) if abs(top - bottom) <= 3 else min(top, bottom)      # a dark scene next to one bar
    return cut if cut >= MIN_BAR else 0


def resize(im: np.ndarray, cut: int = 0) -> np.ndarray:
    from PIL import Image
    if cut:
        im = im[cut: len(im) - cut]
    return np.asarray(Image.fromarray(im).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))


@lru_cache(maxsize=1)
def _table(path: str):
    return pq.read_table(path, columns=["episode_index", "frame_index", "observation.state", "action"])


def pack_episode(job):
    """pack_v2.pack_episode for a YAM unit, which names its own files under its root: data, video and the time t0
    of its first frame in the video."""
    import pack_v2
    from lerobot_io import column, decode_range
    name, u = job
    try:
        t = _table(f"{u['root']}/{u['data']}")
        t = t.filter(pc.equal(t["episode_index"], u["src_episode"])).sort_by("frame_index")
        if len(t) != u["length"] or t["frame_index"].to_pylist() != list(range(len(t))):
            raise ValueError(f"{len(t)} rows, the episode list says {u['length']}")
        state, action = convert.yam(column(t, "observation.state"), column(t, "action"), u["step"])
        frames, short = convert.grid(u["length"], u["step"]), 0
        path, size = f"{u['root']}/{u['video']}", None if name == "yam_abc" else IMAGE_SIZE
        try:
            imgs = decode_range(path, u["t0"], u["length"], u["fps"], size, keep=frames)
        except ValueError:                       # a video a frame short: only the last grid frame may be missing
            imgs = decode_range(path, u["t0"], u["length"], u["fps"], size, keep=frames[:-1])
            imgs, short = imgs + [imgs[-1]], 1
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
