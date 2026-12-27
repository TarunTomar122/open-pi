"""The two other two-arm sources: which episodes each one packs, with which instruction, and how an episode is
packed. bimanual_modal.py runs it on CPU containers; the store is pack_v2.py's format with 14 numbers of state and
action, the left arm first, and a sidecar per wrist camera (wrist_pair.py).

  fineart   lerobot/FineART (ALOHA, CC BY 4.0): at most HOURS_PER_TASK hours of each of its 151 tasks, evenly
            spaced over the task's episodes. The annotators' subtasks are kept as yam_abc's are (subtask_rows,
            subtasks); episodes without any are left out. Main camera: cam_high, the view from above.
            Joints in degrees, grippers in 0 ... 100 (convert.aloha: the slots named "gripper" are wrist joints).
  agibot    AgiBot World Beta (AgiBot G1, CC BY-NC-SA 4.0, private), from OpenWAM's copy, which cuts the
            demonstrations into their annotated steps: an episode here is one step with its own instruction.
            Hours per task follow the square root of what the task has, so every task stays in; within a task one
            clip is drawn from each of evenly spaced stretches (a plain stride would keep hitting the same step of
            the demonstrations). Left out: tasks with dexterous hands (no gripper), clips in which the base drives
            (the action has no base), clips with a jump of the pose, and clips under two seconds.
            Hand poses in centimetres and degrees (convert.agibot). Main camera: head.

An episode of galaxea (galaxea.py) or habit (habit.py) is packed by the same code.
"""
from __future__ import annotations

import io
import json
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
import yam  # noqa: E402
from common import normalise_instruction  # noqa: E402
from lerobot_io import column  # noqa: E402
from sources import IMAGE_SIZE, SOURCES  # noqa: E402

HOURS_PER_TASK = 4.0                      # fineart
AGIBOT_HOURS = 350.0
MAX_BASE_SPEED = 0.02                     # m/s and rad/s: a clip that ever drives faster is left out
MAX_STEP_CM, MAX_STEP_DEG = 8.0, 30.0     # between two frames (1/15 s): a larger step of the hand is a glitch
MIN_SECONDS = 2.0
WRIST_KEYS = {"fineart": ("observation.images.cam_left_wrist", "observation.images.cam_right_wrist"),
              "agibot": ("observation.images.hand_left", "observation.images.hand_right"),
              "galaxea": ("observation.images.left_wrist_rgb", "observation.images.right_wrist_rgb"),
              "habit": ("observation.images.left_wrist_view", "observation.images.right_wrist_view")}
yam.WRIST_KEYS.update(WRIST_KEYS)
COLUMNS = {"fineart": ["observation.state", "action"],
           "agibot": ["observation.state.ee_base", "action.ee_base", "observation.state.gripper"],
           "galaxea": [f"{x}.{side}_{part}" for x in ("observation.state", "action") for side in ("left", "right") for part in ("arm", "gripper")],
           "habit": ["observation.state", "robot0.action.target_gripper_position", "robot1.action.target_gripper_position"]}

# FineART's task names, repaired: typing errors, and names that say the same thing made one (or a "wrong" instruction
# drawn for the value expert could be a right one). A name of two words gets "the" (task_text): the loader drops
# instructions under three words.
FINEART_TASKS = {
    "coiling cords": "coil the cords",
    "coil cords": "coil the cords",
    "pick and placing produce into tupperware": "pick and place produce into tupperware",
    "pick and place flowers into a vace then onto a shelf": "pick and place flowers into a vase then onto a shelf",
    "place trash/remove bag and relplace": "remove the trash bag and replace it",
    "set table place": "set a place at the table",
    "shelf spices": "place the spices on the shelf",
    "screw lightbulb": "screw in the light bulb",
    "ziptie cables": "tie the cables with zip ties",
    "sort items/unsort items": "sort the items",
    "roll towel": "roll the towel into a tight cylinder",
    "roll towel into tight, uniform cylinder": "roll the towel into a tight cylinder",
    "nest bowls inside each other by size order": "nest bowls inside each other",
    "sort spring keychains into baskets": "sort spring keychains",
    "plug in charger adapters": "plug in the charger",
    "plug in charger": "plug in the charger",
    "plug in charger cables": "plug in the charger",
}


def fineart_fps(rate: float) -> float:
    """An episode's own rate, from its rows and its video's length: 597 of the 40,543 run at 90 Hz (rows and
    video), although the dataset's info says 30 for all."""
    for fps in (30.0, 90.0):
        if abs(rate - fps) < 0.5:
            return fps
    raise ValueError(f"an episode of {rate:.1f} rows per second")


def fineart_problem(label: dict, length: int, fps: float) -> str:
    """Why an episode is left out, or "" (label: its row of labels.parquet, from label_file)."""
    if not label["texts"]:
        return "no subtasks"
    if not label["finite"] or label["rows"] != length:
        return "bad numbers"
    # Some episodes pair a whole 30 fps video with only the first third of its 90 Hz rows, so states and pictures
    # drift apart. Such an episode moves a third as far per row, and its rows end away from home or still moving.
    peak = float(np.mean([x for i, x in enumerate(label["step"]) if i % 7 < 5]))
    if fps < 60 and peak < 0.04 and (label["end_gap"] >= 1.0 or label["end_motion"] > 0.1):
        return "rows cover a third of the video"
    return ""


def sync(imgs, state: np.ndarray) -> tuple[float, float]:
    """How well the picture's motion follows the joints' (correlation over the 5 Hz rows), with the rows as stored,
    and as if they were 90 Hz rows beside a 30 fps video."""
    g = np.stack([im[::4, ::4].mean(-1) for im in imgs]).astype(np.float32)
    pic = np.abs(np.diff(g, axis=0)).mean((1, 2))
    arm = np.abs(np.diff(state[:, np.arange(14) % 7 < 6], axis=0)).sum(1)
    # not the first pair: the opening frames change with the camera's exposure
    pic, arm = (np.convolve(x[1:], np.ones(5) / 5, "same") for x in (pic, arm))
    n = np.arange(len(pic))
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 0.0
    return corr(pic, arm), corr(np.interp(n / 3, n, pic), arm)


def task_text(raw: str) -> str:
    t = " ".join(normalise_instruction(raw or "").replace("&", " and ").split())
    t = FINEART_TASKS.get(t, t)
    w = t.split()
    return f"{w[0]} the {w[1]}" if len(w) == 2 else t

AGIBOT_REPO, AGIBOT_REVISION = "OpenWAM/AgiBotWorld-Beta", "35e1dd2f0f007f19da18a3a1efa97fd71703d69a"
AGIBOT_FPS, AGIBOT_STEP = 15.0, 3
AGIBOT_CAMS = ("observation.images.head", "observation.images.hand_left", "observation.images.hand_right")
AGIBOT_INDEX_COLUMNS = ["episode_index", "frame_index", "observation.state.joint", "action.joint", "observation.state.ee_base",
                        "action.ee_base", "observation.state.gripper", "action.gripper", "observation.state.dex",
                        "observation.state.robot_velocity"]


def rot6_matrix(r6: np.ndarray) -> np.ndarray:
    """The first two columns of a rotation matrix, one after the other, to the matrix. That they are columns (the
    hand's axes in the base frame) was checked on the raw files: turning only the last joint turns the hand about
    its own z axis."""
    x, y = r6[..., :3], r6[..., 3:6]
    return np.stack([x, y, np.cross(x, y)], -1)


# ---------- agibot: measures per episode ----------
def agibot_index(task: str, tables: list, meta: dict) -> tuple[list[dict], dict]:
    import pyarrow as pa
    info = json.loads(meta["meta/info.json"])
    eps = pa.concat_tables([pq.read_table(io.BytesIO(b)).select(
        ["episode_index", "length", "tasks"] + [f"videos/{c}/{x}" for c in AGIBOT_CAMS for x in ("chunk_index", "file_index", "from_timestamp")])
        for n, b in sorted(meta.items()) if n.startswith("meta/episodes/")]).to_pylist()
    of = {int(e["episode_index"]): e for e in eps}
    rows, wrong = [], 0
    for t in tables:
        ep = t["episode_index"].to_numpy()
        C = {c: column(t, c).astype(np.float64) for c in AGIBOT_INDEX_COLUMNS[2:]}
        cuts = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1, len(ep)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            e = of[int(ep[a])]
            if b - a != e["length"]:
                wrong += 1
                continue
            q = {c: v[a:b] for c, v in C.items()}
            S, g, cmd = q["observation.state.ee_base"], q["observation.state.gripper"], q["action.gripper"]
            lag = lambda x, y, k: float(np.abs(x[: len(x) - k] - y[k:]).max()) if len(x) > k else 0.0
            r = dict(task=task, episode_index=int(ep[a]), length=int(b - a), text=(e["tasks"] or [""])[0],
                     joint_next=lag(q["action.joint"], q["observation.state.joint"], 1),
                     joint_same=lag(q["action.joint"], q["observation.state.joint"], 0),
                     ee_next=lag(q["action.ee_base"], S, 1), ee_same=lag(q["action.ee_base"], S, 0),
                     dex=float(np.abs(q["observation.state.dex"]).max()), finite=bool(np.isfinite(S).all() and np.isfinite(g).all()),
                     base_speed=float(np.abs(q["observation.state.robot_velocity"]).max()),
                     grip_min=g.min(0).tolist(), grip_max=g.max(0).tolist(), cmd_min=cmd.min(0).tolist(), cmd_max=cmd.max(0).tolist(),
                     videos=[[int(e[f"videos/{c}/chunk_index"]), int(e[f"videos/{c}/file_index"])] for c in AGIBOT_CAMS],
                     t0=[float(e[f"videos/{c}/from_timestamp"]) for c in AGIBOT_CAMS])
            step_cm, step_deg, unit, hist, near = [], [], [], [], []
            for arm in (0, 1):
                P = S[:, 9 * arm: 9 * arm + 9]
                R = rot6_matrix(P[:, 3:])
                unit.append(float(max(np.abs(np.linalg.norm(P[:, 3:6], axis=1) - 1).max(), np.abs(np.linalg.norm(P[:, 6:9], axis=1) - 1).max(),
                                      np.abs((P[:, 3:6] * P[:, 6:9]).sum(1)).max())))
                step_cm.append(float(100 * np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1).max()) if b - a > 1 else 0.0)
                cos = (np.einsum("nij,nij->n", R[:-1], R[1:]) - 1) / 2
                step_deg.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1))).max()) if b - a > 1 else 0.0)
                rpy = np.degrees(convert.matrix_to_rpy(R))
                near.append(float((np.abs(rpy[:, 1]) > 75).mean()))
                hist += [np.histogram(rpy[:, k], 36, (-180, 180))[0].tolist() for k in range(3)]
                open_ = g[:, arm]
                on = cmd[:, arm] > 0.5
                r[f"grip_cmd1_{arm}"], r[f"grip_cmd0_{arm}"] = (float(open_[m].mean()) if m.any() else -1.0 for m in (on, ~on))
            r.update(step_cm=step_cm, step_deg=step_deg, not_unit=max(unit), near_vertical=near, rpy_hist=hist,
                     pos_min=S[:, [0, 1, 2, 9, 10, 11]].min(0).tolist(), pos_max=S[:, [0, 1, 2, 9, 10, 11]].max(0).tolist())
            rows.append(r)
    h = lambda f: round(sum(r["length"] for r in rows if f(r)) / AGIBOT_FPS / 3600, 2)
    return rows, dict(task=task, robot=info.get("robot_type"), fps=info["fps"], episodes=len(rows), wrong_length=wrong, missing=len(of) - len(rows) - wrong,
                      hours=h(lambda r: True), dex_hours=h(lambda r: r["dex"] > 0), texts=len({r["text"] for r in rows}),
                      joint_next=max((r["joint_next"] for r in rows), default=0), ee_next=max((r["ee_next"] for r in rows), default=0),
                      grip=[min((min(r["grip_min"]) for r in rows), default=0), max((max(r["grip_max"]) for r in rows), default=0)])


# ---------- which episodes ----------
def pick_fineart(eps: list[dict], cap: float = HOURS_PER_TASK) -> list[dict]:
    """eps: episode_index, task (as the source names it), length, fps, subtasks. At most `cap` hours of a task."""
    by: dict[str, list[dict]] = {}
    for e in eps:
        if e["subtasks"]:
            by.setdefault(e["task"], []).append(e)
    out = []
    for es in by.values():
        es = sorted(es, key=lambda e: e["episode_index"])
        hours = lambda x: sum(e["length"] / e["fps"] for e in x) / 3600
        k = min(len(es), max(1, round(len(es) * cap / hours(es))))
        while k > 1 and hours([es[i] for i in yam.even(len(es), k)]) > cap + 0.05:      # it drew long episodes
            k -= 1
        out += [es[i] for i in yam.even(len(es), k)]
    return sorted(out, key=lambda e: e["episode_index"])


def agibot_problem(r: dict) -> str:
    """Why a clip of the index is left out, or ""."""
    if r["dex"] > 0:
        return "dexterous hand"
    if not r["finite"] or r["not_unit"] > 1e-3:
        return "bad numbers"
    if r["base_speed"] > MAX_BASE_SPEED:
        return "base drives"
    if max(r["step_cm"]) > MAX_STEP_CM or max(r["step_deg"]) > MAX_STEP_DEG:
        return "pose jumps"
    if r["length"] < MIN_SECONDS * AGIBOT_FPS:
        return "short"
    if len(normalise_instruction(r["text"]).split()) < 3:
        return "no instruction"
    return ""


def pick_agibot(rows: list[dict], hours: float = AGIBOT_HOURS, seed: int = 0) -> list[dict]:
    """rows: the usable clips of every task (task, episode_index, length)."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    h = {t: sum(r["length"] for r in rs) / AGIBOT_FPS / 3600 for t, rs in by.items()}
    want = yam.task_hours(h, hours)
    out = []
    for t in sorted(by):
        rs = sorted(by[t], key=lambda r: r["episode_index"])
        k = min(len(rs), max(1, round(len(rs) * want[t] / h[t])))
        edge = np.linspace(0, len(rs), k + 1)
        rng = np.random.default_rng((seed, int(t)))
        out += [rs[min(len(rs) - 1, int(a + rng.random() * (b - a)))] for a, b in zip(edge[:-1], edge[1:])] if k < len(rs) else rs
    seen, uniq = set(), []
    for r in out:                                    # two neighbouring stretches can meet in one clip
        if (r["task"], r["episode_index"]) not in seen:
            seen.add((r["task"], r["episode_index"]))
            uniq.append(r)
    return uniq


def make_units(name: str, eps: list[dict]) -> list[dict]:
    """pack_v2's units, episodes numbered in this order. eps: src_episode, length, fps (if not the source's), instructions, data, video, t0,
    wrist [(left video, t0), (right video, t0)], extra (agibot, galaxea and habit: source_task, the task, set or scenario)."""
    import pack_v2
    src = SOURCES[name]
    units = [dict(set="", robot=src.embodiment, camera=src.camera, src_episode=e["src_episode"], length=e["length"],
                  fps=float(e.get("fps", src.fps)), step=round(e.get("fps", src.fps) / 5), instructions=e["instructions"], data=e["data"], video=e["video"],
                  t0=e["t0"], wrist=e["wrist"], extra=e.get("extra", {})) for e in eps]
    pack_v2._finish_units(src, units)
    for i, (u, e) in enumerate(zip(units, eps)):
        u["episode"] = i
        if name in ("agibot", "galaxea"):            # their episode numbers start again in every task (set)
            u["split"] = pack_v2.split_of(f"{name}/{e['extra']['source_task']}/{e['src_episode']}")
    return units


def make_shards(units: list[dict], size: int) -> list[list[dict]]:
    """Units in order, cut into shards of about `size` rows; an agibot shard never holds two tasks, since a task is
    one archive, a galaxea shard never two sets, since a set is one download, and a habit shard never two scenarios."""
    shards, cur, n = [], [], 0
    for u in units:
        if cur and (n >= size or u["extra"].get("source_task") != cur[-1]["extra"].get("source_task")):
            shards.append(cur)
            cur, n = [], 0
        cur.append(u)
        n += u["n_rows"]
    return shards + [cur] if cur else shards


# ---------- one episode ----------
@lru_cache(maxsize=1)
def _table(path: str, columns: tuple):
    return pq.read_table(path, columns=["episode_index", "frame_index", *columns])


def numbers(name: str, t, step: int):
    """(state, action) of an episode's table on the 5 Hz grid."""
    x = [column(t, c) for c in COLUMNS[name]]
    return {"fineart": convert.aloha, "agibot": convert.agibot, "galaxea": convert.r1lite, "habit": convert.fr3}[name](*x, step)


def shown(name: str, frames, fps: float = 30.0) -> list[int]:
    """The video frames to show for these grid frames. The first frame of FineART's videos is black, on nearly every
    episode and camera, so its second one (1/30 s later) stands for it; at 90 Hz up to three are, so the fifth."""
    first = 4 if fps > 60 else 1
    return [first if name == "fineart" and f == 0 else int(f) for f in frames]


def pack_episode(job):
    """pack_v2.pack_episode for a unit of these sources; its files are under its root."""
    import pack_v2
    name, u = job
    try:
        t = _table(f"{u['root']}/{u['data']}", tuple(COLUMNS[name]))
        t = t.filter(pc.equal(t["episode_index"], u["src_episode"])).sort_by("frame_index")
        if len(t) != u["length"] or t["frame_index"].to_pylist() != list(range(len(t))):
            raise ValueError(f"{len(t)} rows, the episode list says {u['length']}")
        state, action = numbers(name, t, u["step"])
        frames = convert.grid(u["length"], u["step"])
        imgs, short = yam.decode(f"{u['root']}/{u['video']}", u["t0"], u["length"], u["fps"], shown(name, frames, u["fps"]), IMAGE_SIZE)
        if name == "fineart" and len(imgs) >= 50:
            now, third = sync(imgs, state)
            if third > 0.45 and third > now + 0.3:
                raise ValueError(f"states do not follow the video ({now:.2f}, {third:.2f} as 90 Hz rows)")
    except Exception as e:
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = pack_v2.encode_frames(imgs)
    return dict(episode=u["episode"], frames=frames, state=state, action=action, jpegs=jpegs, std=std, short=short)


def wrist_episode(job):
    """yam.wrist_episode, but every frame is made 256 x 256 as it is decoded, one camera after the other: FineART's
    episodes run for minutes."""
    import wrist_pair as WP
    name, u, rows, frames = job
    items, why = WP.each_side(u, rows, lambda i: yam.decode(f"{u['root']}/{u['wrist'][i][0]}", u["wrist"][i][1], u["length"], u["fps"],
                                                            shown(name, frames, u["fps"]), IMAGE_SIZE)[0])
    return u["episode"], items, [0, 0], why
