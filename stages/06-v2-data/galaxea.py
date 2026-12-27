# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Galaxea Open-World, the 76 arms-only sets (R1 Lite, 15 fps, CC BY-NC-SA 4.0, private): which episodes are packed, which
rows are never trained on, the texts, and the packing of a set. galaxea_modal.py runs it on CPU containers; the store is
bimanual.py's (14 numbers, the left arm first, a sidecar per wrist camera), the converter convert.r1lite.

  episodes    plan_set. Left out whole: the command does not match the measured joints or runs ahead of them (312 episodes,
              the whole Bedside_Console set among them), 18 for smaller faults, and one whose steps are of another task
              (misfiled: its words against those of the rest of its set). galaxea_left_out.csv and galaxea_sets.csv
              hold the list and the counts of the pinned revision; check_plan refuses a plan that differs from them.
  rows        an episode is packed whole. Rows that the source calls "unqualified", in which the base drives or the torso
              moves (the 14 numbers hold neither), or whose label says nothing happens, are its skip_rows: they stay as past frames
              and the loader draws no chunk that touches one. Nothing is cut out, so no chunk can join the two sides of a gap.
  videos      make_plan stops when the times in meta/episodes do not fit a video file (video_times): some episode may have the
              pictures of another one. --allow-odd-videos plans all the same.
  losses      an episode or a wrist view that did not decode is a loss: its shard is not done, so the next run packs it again, and
              finish stops. --accept-missing <set>/<episode>,... accepts the named ones.
  texts       the task is a sentence per set (TASKS: the source has the folder's name). The annotators' steps are kept as
              subtask_rows and subtasks; a step that says nothing about the arms has the task's text.

On this machine, on sets that are here already (galaxea_modal.py for the real thing):
  uv run stages/06-v2-data/galaxea.py all --raw <folder with subsets/> --root <store root> --sets <set>,<set>
--raw and --root have no default and no other folder is read or written: $OPI_DATA is never looked at."""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from private_out import outside_repo  # noqa: E402

NAME = "galaxea"
FPS, STEP, HORIZON = 15, 3, 8
PILOT = ("Connect_Router_Cables_20250625_002", "Storage_Tools_20250802_012")     # most unqualified rows, most torso motion
EPISODES, ROWS, LEFT_OUT = 7012, 2_324_348, 331          # the whole plan
NEVER = ("observation.images.head_right_rgb",)           # the second head camera: never fetched
SYNC_FRAMES = 3                                          # review(): pictures and joints further apart are listed, not dropped
DIRTY = {("Pack_Medicines_Into_Medicine_Box_20250707_005", 50), ("Cooking_Food_In_An_Air_Fryer_20250801_012", 18)}   # upstream's removed_episodes.json
LAG_OK = (-1, 10)            # native frames by which the command may lead the joints
MAX_COMMAND_GAP = 0.10       # radians, rms over both arms at the best lag
MAX_JOINT_JUMP = 0.35        # radians in one native frame: an encoder glitch
WHEEL, TORSO_DEG = 0.03, 0.75      # m/s (median of the three wheels); degrees of a torso joint over 7 frames (0.47 s)
# misfiled(): an episode filed in the wrong set upstream. On the pinned revision the one real case knows none of its 28 words and every other
# episode of 3 words or more knows at least half of them; of episodes planted into the sets of other tasks, under 0.25 finds 86%.
KNOWN_SHARE = 0.25           # left out when fewer of its words than this are known in its set
KNOWN_IN = 0.02              # known: in the set's task, or in this share of the set's other episodes, and in two at least
MIN_WORDS, MIN_LABELLED = 3, 10    # an episode of fewer words, or a set of fewer episodes with step texts, is not judged
COMMON = frozenset("""a an the and or then to of in into on onto from with at by for up down out off over it its your you his her their is are be while
    use using left right hand arm both one two other pick place put take open close grab grasp hold move push pull return position pass lift lower
    release adjust table desktop desk view within initial first second third fourth top bottom side back front middle together cooperate
    coordinate simultaneously""".split())       # words that any task's steps have: they say nothing about which task it is
MIN_STEP_ROWS = 5            # a step label under a second is given the text of a longer one beside it

# The task instruction of each set (the source's own is the folder name, often with a date or a typo in it).
TASKS = {
    "adjust the air conditioner temperature": "adjust the air conditioner temperature",
    "arrange the tray": "arrange the tray", "arrange toiletries": "put the toiletries into the drawer",
    "bedside console with switch panel": "press the switches on the bedside panel",
    "clean cutting board": "clean the cutting board", "clean the cutting board": "clean the cutting board",
    "clean the mirror": "clean the mirror", "clean the sink": "clean the sink", "collect juice": "collect the juice",
    "connect router cables": "connect the router cables", "cooking food in an air fryer": "cook food in the air fryer",
    "fold clothes": "fold the clothes", "handle the wooden barrel lid": "open and close the wooden barrel lid",
    "lift the steamer lid": "lift the steamer lid", "make milk powder": "make milk from milk powder",
    "make tea": "make the tea", "open and close microwave oven": "open and close the microwave oven",
    "open and close nightstand drawer": "open and close the nightstand drawer",
    "open close lid stirring": "open the lid, stir the pot and close the lid",
    "organize dried fruit and meat shelves": "organize the dried fruit and meat shelves",
    "organize the seasoning shelf": "organize the seasoning shelf", "organize the toiletries": "put the toiletries into the storage box",
    "pack medicines into medicine box": "pack the medicines into the medicine box",
    "pen case for storing stationery": "put the stationery into the pencil case",
    "pick and place items on the bread shelf": "pick and place items on the bread shelf",
    "place the dress shirt on the hanger": "put the dress shirt on the hanger",
    "plug and unplug switch lights": "plug in and unplug the lamp and switch the light",
    "plug into a fixed socket": "plug in and unplug the mosquito repellent lamp", "pour water": "pour the water", "pourwater": "pour the water",
    "pull out the cap": "take the cap off the pen and put it back", "put a bag in the trash can": "put a new bag in the trash can",
    "put the flowers in the vase": "put the flowers in the vase",
    "put the glasses in the glasses case": "put the glasses in the glasses case",
    "put the pen into the pen holder": "put the pen into the pen holder",
    "put the phone back in place": "put the phone back in place",
    "put the shoes into the shoe box": "put the shoes into the shoe box",
    "replacefacialtissue": "replace the facial tissue", "replace the toilet paper roll": "replace the toilet paper roll",
    "replace toilet paper": "replace the toilet paper roll", "replace the toiletries": "replace the toiletries in the bag",
    "retrieving and placing items inside the tv cabinet": "take items out of the tv cabinet drawer and put them back",
    "serve soup in the rice pot": "serve soup from the rice pot", "steam rice": "steam the rice",
    "storage tools": "put the tools into the tool bag", "switch the fan on and off": "switch the fan on and off",
    "switch the rotating nightstand and place items": "open the rotating nightstand, move the items and close it",
    "switch the sign": "turn over the door sign", "tidy up bathroom toiletries": "tidy up the bathroom toiletries",
    "turn 0n the food pot": "open and close the food pot lids",
    "turn on and off central air conditioning system": "turn the central air conditioning on and off",
    "turn on and off central air conditioning system special": "turn the central air conditioning on and off",
    "turn on and off the air conditioner": "turn the air conditioner on and off",
    "turn on and turn off the air conditioner": "turn the air conditioner on and off",
    "turn on off the light": "turn the light on and off", "twist the bottle cap": "twist off the bottle cap",
    "uncap the pen": "take the cap off the pen and put it back", "use of objects": "open the food or drink on the table",
    "wipe the desktop": "wipe the table",
}
IDLE = re.compile(r"未动|无动作|静止|无任何操作|未进行|无意义|不合格|微动|本体回到")          # "did not move", "no action", ...
BODY = re.compile(r"本体(?!未|无|静)|躯干(?!未|无)|底盘")                                # the body or torso moves
BODY_EN = re.compile(r"\b(body|torso|chassis|backward|forward|rotate (left|right))\b", re.I)
LEAD = re.compile(r"^[^,;]*\b(body|torso)\b[^,;]*[,;]\s*(then\s+|and\s+)*(use the right hand to\s+)?", re.I)


def task_text(raw: str) -> str:
    return TASKS[re.sub(r"\s*2025\d{4}$", "", raw.strip().lower())]


def step_text(raw: str, task: str) -> str:
    """The English half of "Chinese@English", ASCII, or the task where the label says nothing about the arms."""
    if raw.count("@") != 1:
        return task                                                      # "null"
    zh, en = raw.split("@")
    if IDLE.search(zh):
        return task
    en = en.replace("静", "quiet").replace("扫", "clean").replace("°C", " degrees").replace("°", " degrees")
    en = " ".join(en.split()).lower().rstrip(". ")
    if BODY.search(zh):
        en = LEAD.sub("", en)
        if BODY_EN.search(en):
            return task
    return en if en.isascii() and len(en.split()) >= 2 else task


def wrong_hand(text: str, left: float, right: float) -> bool:
    """The text names one hand only, and that arm moved (radians, all joints summed) under a third of the other."""
    l, r = "left hand" in text, "right hand" in text
    if l == r or "both hands" in text:
        return False
    named, other = (left, right) if l else (right, left)
    return other > 0.5 and named < other / 3


def words(text: str) -> set[str]:
    """The words that tell one task from another; a plural is its singular."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z]+", text.lower())} - COMMON


def misfiled(task: str, steps: dict[int, list[str]]) -> set[int]:
    """The episodes of a set whose step texts are about something else than the set's task and its other episodes. steps: {episode: its
    texts}; a text that is the task itself says nothing. Several episodes of one wrong task know each other's words: two are still
    found, and in a set of over 100 episodes up to 2% of it."""
    own = {e: set().union(*(words(s) for s in x if s != task)) for e, x in steps.items()}
    own = {e: w for e, w in own.items() if w}
    if len(own) < MIN_LABELLED:
        return set()
    n, need = collections.Counter(w for x in own.values() for w in x), max(2, KNOWN_IN * (len(own) - 1))
    known = lambda x: sum(w in words(task) or n[w] - 1 >= need for w in x) / len(x)
    return {e for e, x in own.items() if len(x) >= MIN_WORDS and known(x) < KNOWN_SHARE}


def runs(x: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, np.asarray(x, np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def command_lag(A: np.ndarray, Q: np.ndarray, L: int = 450) -> tuple[int, float]:
    """(k, rms): Q[t + k] fits A[t] best; k > 0 = the command leads."""
    n = len(Q)
    L = min(L, n - 30)
    if L < 1:
        return 0, 0.0
    N = 1 << int(np.ceil(np.log2(2 * n)))
    xc = np.fft.irfft(np.conj(np.fft.rfft(A, N, axis=0)) * np.fft.rfft(Q, N, axis=0), N, axis=0).sum(1)
    ca, cq = np.r_[0, np.cumsum((A ** 2).sum(1))], np.r_[0, np.cumsum((Q ** 2).sum(1))]
    ks = np.arange(-L, L + 1)
    sa = np.where(ks >= 0, ca[np.clip(n - ks, 0, n)], ca[n] - ca[np.clip(-ks, 0, n)])
    sq = np.where(ks >= 0, cq[n] - cq[np.clip(ks, 0, n)], cq[np.clip(n + ks, 0, n)])
    r = np.sqrt(np.maximum((sa + sq - 2 * xc[ks % N]) / (n - np.abs(ks)) / A.shape[1], 0))
    j = int(np.argmin(r + 1e-6 * np.abs(ks)))
    return int(ks[j]), float(r[j])


def frozen(Q: np.ndarray, A: np.ndarray) -> bool:
    """The measured joints stand exactly still for over a second while the command travels over 0.1 rad."""
    return any(b - a > FPS and np.ptp(A[a: b + 1], 0).max() > 0.1 for a, b in runs(np.abs(np.diff(Q, axis=0)).max(1) == 0))


def moving(wheels, cmd_chassis, cmd_torso, torso) -> np.ndarray:
    """bool per native frame: the base drives or the torso moves (the 14 action numbers cannot express either)."""
    n = len(wheels)
    m = np.median(np.abs(wheels), 1) > WHEEL
    m |= (np.abs(cmd_chassis).max(1) > 1e-3) | (np.abs(cmd_torso).max(1) > 1e-3)
    k = min(7, n - 1)
    for i in np.flatnonzero(np.abs(torso[k:] - torso[:n - k]).max(1) > TORSO_DEG) if k else ():
        m[i: i + k] = True
    return m


def plan_set(name: str, d: dict, tasks: dict[int, str]) -> list[dict]:
    ep = np.asarray(d["episode_index"])
    cuts, out = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1, len(ep)].tolist(), []
    ids = lambda f: np.array([i for i, v in tasks.items() if f(v)])
    bad_ids, idle_ids = ids(lambda v: v == "unqualified"), ids(lambda v: bool(IDLE.search(v)))
    for a, b in zip(cuts[:-1], cuts[1:]):
        e, n, g = int(ep[a]), b - a, lambda c: np.asarray(d[c][a:b], np.float64)
        N = -(-n // STEP)
        Q = np.c_[g("observation.state.left_arm"), g("observation.state.right_arm")]
        A = np.c_[g("action.left_arm"), g("action.right_arm")]
        lag, gap = command_lag(A, Q)
        why = ("listed by upstream as dirty" if (name, e) in DIRTY else
               "frames not regular" if (np.asarray(d["frame_index"][a:b]) != np.arange(n)).any() else
               "not finite" if not (np.isfinite(Q).all() and np.isfinite(A).all()) else
               "commands out of time" if not LAG_OK[0] <= lag <= LAG_OK[1] else
               "commands do not match the joints" if gap > MAX_COMMAND_GAP else
               "joint jump" if np.abs(np.diff(Q, axis=0)).max() > MAX_JOINT_JUMP else
               "no motion" if np.ptp(Q, 0).max() < 0.05 else "frozen joints" if frozen(Q, A) else "")
        lab, qual = np.asarray(d["task_index"][a:b]), np.asarray(d["quality_index"][a:b])
        unq, idle = np.isin(qual, bad_ids), np.isin(lab, idle_ids)
        mv = moving(g("observation.state.chassis")[:, 3:], g("action.chassis.velocities"), g("action.torso.velocities"),
                    np.degrees(g("observation.state.torso")[:, :3]))
        pad = lambda x: np.r_[x, np.zeros(N * STEP - n, bool)].reshape(N, STEP).any(1)       # a row touched at all
        parts = dict(unqualified=pad(unq), moving=pad(mv), idle=pad(idle))
        skip = np.logical_or.reduce(list(parts.values()))
        if not why and not any(not skip[r: r + HORIZON].any() for r in range(max(1, N - HORIZON + 1))):
            why = "no trainable chunk"
        task = task_text(tasks[int(d["coarse_task_index"][a])])
        row = lab[::STEP]
        wrong = 0
        starts = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1].tolist()
        seg = [[r, step_text(tasks[int(row[r])], task)] for r in starts]
        ends = starts[1:] + [N]
        path = np.abs(np.diff(Q, axis=0, append=Q[-1:]))                 # a label that names the arm that hardly moves
        for x, r, z in zip(seg, starts, ends):
            L, R = (float(path[r * STEP: z * STEP, k: k + 6].sum()) for k in (0, 6))
            if wrong_hand(x[1], L, R):
                x[1], wrong = task, wrong + 1
        long = [i for i, (r, z) in enumerate(zip(starts, ends)) if z - r >= MIN_STEP_ROWS]
        for i in set(range(len(seg))) - set(long) if long else ():       # a label under a second: the next longer step's text, or the last one's
            seg[i][1] = seg[next((j for j in long if j > i), long[-1])][1]
        seg = [s for i, s in enumerate(seg) if i == 0 or s[1] != seg[i - 1][1]]
        out.append(dict(source_set=name, src_episode=e, length=n, n_rows=N, left_out=why, lag=lag, task=task,
                        skip_rows=[int(x) for r in runs(skip) for x in r], subtask_rows=[s[0] for s in seg],
                        subtasks=[s[1] for s in seg], wrong_hand=wrong, parts={k: int(v.sum()) for k, v in parts.items()}))
    other = misfiled(out[0]["task"], {e["src_episode"]: e["subtasks"] for e in out})
    for e in out:
        if e["src_episode"] in other and not e["left_out"]:
            e["left_out"] = "steps of another task"
    return out


# ---------- the plan ----------
def sets() -> dict[str, dict]:
    """{set: task, episodes, kept} of the pinned revision (galaxea_sets.csv)."""
    with open(HERE / "galaxea_sets.csv", newline="") as f:
        return {r["set"]: dict(task=r["task"], episodes=int(r["episodes"]), kept=int(r["kept"])) for r in csv.DictReader(f)}


def left_out() -> dict[str, dict[int, str]]:
    """{set: {episode: why}} of the pinned revision (galaxea_left_out.csv)."""
    out = collections.defaultdict(dict)
    with open(HERE / "galaxea_left_out.csv", newline="") as f:
        for r in csv.DictReader(f):
            out[r["set"]][int(r["episode"])] = r["reason"]
    return dict(out)


def pick_sets(spec: str = "", pilot: bool = False, known=None) -> list[str]:
    """--sets and --pilot as set names: a name may be shortened to a beginning that only one set has. Empty: the two PILOT sets,
    or every set with an episode to pack."""
    have = sets()
    known = list(known if known is not None else [n for n, s in have.items() if s["kept"]])
    if not spec.strip():
        return [s for s in PILOT if s in known] if pilot else known
    out = []
    for x in (x.strip() for x in spec.split(",") if x.strip()):
        fit = [x] if x in known else [n for n in known if n.startswith(x)]
        if len(fit) != 1:
            if x in have and not have[x]["kept"]:
                raise SystemExit(f"--sets {x}: every episode of this set is left out")
            raise SystemExit(f"--sets {x}: {len(fit)} sets start like this" + (f": {', '.join(fit)}" if fit else ""))
        out += [n for n in fit if n not in out]
    return out


def cameras() -> tuple[str, str, str]:
    from bimanual import WRIST_KEYS
    from sources import SOURCES
    return (SOURCES[NAME].camera, *WRIST_KEYS[NAME])


PLAN_COLUMNS = ["episode_index", "frame_index", "task_index", "quality_index", "coarse_task_index",
                "observation.state.left_arm", "observation.state.right_arm", "observation.state.chassis", "observation.state.torso",
                "action.left_arm", "action.right_arm", "action.chassis.velocities", "action.torso.velocities"]


def table_files(listing) -> list[str]:
    """Of a set's files, what its plan reads: the tables, no video."""
    return sorted(f for f in listing if "/meta/" in f or ("/data/" in f and f.endswith(".parquet")))


def plan_episodes(raw: Path, name: str) -> list[dict]:
    """plan_set on the tables of raw/subsets/<name>, every episode with the files and times that packing needs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lerobot_io import LeRobotSet, column
    base, cams = Path(raw) / "subsets" / name, cameras()
    ds = LeRobotSet(base, cameras=cams)
    if ds.fps != FPS:
        raise ValueError(f"{name}: {ds.fps} frames a second, not {FPS}")
    t = pq.read_table(base / "meta" / "tasks.parquet")
    text = next(c for c in t.column_names if c != "task_index")
    tasks = dict(zip(t["task_index"].to_pylist(), t[text].to_pylist()))
    # An episode's table file is read off the tables: meta/episodes names the wrong one for the first episode of a set's second file
    # (Storage_Tools_20250802_012, episode 54), and packing would not find its rows there.
    parts, at = [], {}
    for f in sorted((base / "data").rglob("*.parquet")):
        parts.append(pq.read_table(f, columns=PLAN_COLUMNS))
        for e in np.unique(parts[-1]["episode_index"].to_numpy()).tolist():
            if at.setdefault(e, f) != f:
                raise ValueError(f"{name}: episode {e} is in two table files")
    t = pa.concat_tables(parts).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    out = plan_set(name, {c: column(t, c) for c in PLAN_COLUMNS}, tasks)
    if [(e["src_episode"], e["length"]) for e in out] != [(e["episode_index"], e["length"]) for e in ds.episodes]:
        raise ValueError(f"{name}: the tables and meta/episodes do not hold the same episodes")
    rel = lambda p: p.relative_to(Path(raw)).as_posix()
    odd = {rel(Path(f)): why for f, why in video_times(ds, cams).items()}
    for e in out:
        v = [(rel(p), t0) for p, t0 in (ds.video(e["src_episode"], c) for c in cams)]
        e.update(data=rel(at[e["src_episode"]]), video=v[0][0], t0=v[0][1], wrist=v[1:], other_file=at[e["src_episode"]] != ds.data_path(e["src_episode"]),
                 odd_video={f: odd[f] for f, _ in v if f in odd})
    return out


def video_times(ds, cams) -> dict[str, str]:
    """{video file: what is odd} where the episodes that meta/episodes puts into a file do not fill it one after the other, in order, each
    for its own length. One of them, or one that is missing there, then has the wrong file or time and would be packed with another
    episode's pictures. Which one cannot be told from the times, so the whole file is named, with every episode in it."""
    odd = {}
    for c in cams:
        by = collections.defaultdict(list)
        for e in ds.episodes:
            v = e["video"][c]
            by[str(ds.video(e["episode_index"], c)[0])].append((v["t0"], v["t1"], e["episode_index"], e["length"]))
        for f, x in by.items():
            end, last, x = 0.0, -1, sorted(x)
            for t0, t1, e, n in x:
                why = (f"episode {e} starts at {t0:.2f} s, the one before it ends at {end:.2f} s" if abs(t0 - end) > 0.5 / FPS else
                       f"episode {e} has {t1 - t0:.2f} s of video and {n / FPS:.2f} s of rows" if abs(t1 - t0 - n / FPS) > 0.5 / FPS else
                       f"episode {e} comes after episode {last}" if e < last else "")
                if why:
                    odd[f] = f"holds episodes {', '.join(str(k[2]) for k in sorted(x, key=lambda k: k[2]))}; first misfit: {why}"
                    break
                end, last = t1, e
    return odd


def check_plan(eps: dict[str, list[dict]], whole: bool):
    """Stop when the rules leave out other episodes than the audit of the pinned revision did, or give a set another task.
    eps: {set: plan_episodes}. whole: every set with something to pack is in it, so the totals must fit too."""
    want, lists, wrong = sets(), left_out(), []
    for name, es in eps.items():
        if name not in want:
            wrong.append(f"{name} is not in galaxea_sets.csv")
            continue
        got, listed = {e["src_episode"]: e["left_out"] for e in es if e["left_out"]}, lists.get(name, {})
        if len(es) != want[name]["episodes"]:
            wrong.append(f"{name}: {len(es)} episodes, not {want[name]['episodes']}")
        if got != listed:
            wrong.append(f"{name}: episodes left out differently: {sorted(set(got.items()) ^ set(listed.items()))[:4]}")
        if {e["task"] for e in es} != {want[name]["task"]}:
            wrong.append(f"{name}: task {sorted({e['task'] for e in es})}, not {want[name]['task']!r}")
    kept = [e for es in eps.values() for e in es if not e["left_out"]]
    if whole and (len(kept), sum(e["n_rows"] for e in kept)) != (EPISODES, ROWS):
        wrong.append(f"{len(kept)} episodes and {sum(e['n_rows'] for e in kept)} rows, not {EPISODES} and {ROWS}")
    if wrong:
        raise SystemExit("the plan does not fit the audited revision:\n  " + "\n  ".join(wrong[:20]))


def make_plan(eps: dict[str, list[dict]], allow_odd_videos: bool = False) -> dict:
    """pack_v2's plan of the kept episodes. No shard holds two sets, and no split depends on which sets are planned. It stops when a
    video file does not fit its episodes (video_times), left-out ones included, unless allow_odd_videos; the report lists the files."""
    import bimanual as B
    import pack_v2
    from sources import SOURCES
    odd = {f: why for es in eps.values() for e in es for f, why in e["odd_video"].items()}
    if odd and not allow_odd_videos:
        raise SystemExit(f"{len(odd)} video files do not fit their episodes in meta/episodes. An episode of such a file, or one that should be in it, may "
                         "have another one's pictures:\n  " + "\n  ".join(f"{f} {why}" for f, why in sorted(odd.items()))
                         + "\nLook at the files. --allow-odd-videos plans all the same")
    src, units = SOURCES[NAME], []
    for name in sorted(eps):
        units += [dict(e, instructions=[e["task"]], extra=dict(source_task=name, skip_rows=e["skip_rows"], subtask_rows=e["subtask_rows"], subtasks=e["subtasks"]))
                  for e in eps[name] if not e["left_out"]]
    if not units:
        raise SystemExit("no episode to pack")
    units = B.make_units(NAME, units)
    shards = B.make_shards(units, pack_v2.SHARD_FRAMES)
    every = [e for es in eps.values() for e in es]
    skipped = lambda e: sum(b - a for a, b in zip(e["skip_rows"][::2], e["skip_rows"][1::2]))
    kept = [e for e in every if not e["left_out"]]
    rows = sum(e["n_rows"] for e in kept)
    rep = dict(sets=len({u["extra"]["source_task"] for u in units}), source_episodes=len(every), episodes=len(units), rows=rows,
               left_out=dict(collections.Counter(e["left_out"] for e in every if e["left_out"])), hours=round(rows / 5 / 3600, 2),
               rows_skipped=sum(map(skipped, kept)), rows_skipped_why={k: sum(e["parts"][k] for e in kept) for k in ("unqualified", "moving", "idle")},
               table_file_put_right=sum(e["other_file"] for e in kept),
               odd_video_times=dict(sorted(odd.items())),
               instructions=len({u["instructions"][0] for u in units}), wrong_hand_steps=sum(e["wrong_hand"] for e in kept), shards=len(shards))
    return dict(format=pack_v2.FORMAT, source=NAME, repo=src.repo, revision=src.revision, max_episodes=None, episodes=len(units), report=rep, shards=shards)


def write_plan(store: Path, plan: dict) -> dict:
    from common import atomic_write_json
    if list((store / "reports").glob("shard-*.json")):
        raise SystemExit(f"{store} has packed shards: remove it to plan again")
    (store / "meta").mkdir(parents=True, exist_ok=True)
    atomic_write_json(store / "meta" / "plan.json", plan)
    return plan["report"]


def read_plan(store: Path) -> dict:
    with open(store / "meta" / "plan.json") as f:
        return json.load(f)


def set_of(units: list[dict]) -> str:
    return units[0]["extra"]["source_task"]


# ---------- packing ----------
def packed(store: Path, k: int) -> bool:
    """Every file of shard k is there and whole; episodes may be missing from it (losses)."""
    import pack_v2
    import wrist_pair
    tar, table, report = pack_v2.shard_paths(store, k)
    if not (report.exists() and table.exists() and tar.exists()):
        return False
    with open(report) as f:
        whole = tar.stat().st_size == json.load(f)["tar_bytes"]
    return whole and wrist_pair.done(store, k) and review_path(store, k).exists()


def unit_name(u: dict) -> str:
    return f"{u['extra']['source_task']}/{u['src_episode']}"


def losses(store: Path, k: int, units: list[dict]) -> dict[str, str]:
    """{"<set>/<episode>": why} of a packed shard: the planned episodes without rows in its table, and those that lack a wrist view."""
    import pack_v2
    import pyarrow.parquet as pq
    import wrist_pair
    _, table, report = pack_v2.shard_paths(store, k)
    has = set(pq.read_table(table, columns=["episode"])["episode"].to_pylist())
    bad = {b["episode"]: b["error"] for b in json.loads(report.read_text())["bad_episodes"]}
    wrist = json.loads(wrist_pair.report_path(store, k).read_text())["missing_why"]
    out = {}
    for u in units:
        e = u["episode"]
        if e not in has:
            out[unit_name(u)] = f"not packed: {bad.get(e, 'no rows in the table')}"
        elif str(e) in wrist:
            out[unit_name(u)] = "no wrist view: " + ", ".join(f"{s} {why}" for s, why in wrist[str(e)].items())
    return out


def accepted(plan: dict, spec: str) -> set[str]:
    """--accept-missing "<set>/<episode>,...": the losses a person has looked at. A name that is not in the plan stops the job."""
    names = {x.strip() for x in spec.split(",") if x.strip()}
    if strange := names - {unit_name(u) for units in plan["shards"] for u in units}:
        raise SystemExit(f"--accept-missing: not in the plan: {', '.join(sorted(strange))}")
    return names


def done(store: Path, k: int, units: list[dict], accept: set[str] = frozenset()) -> bool:
    """Shard k is packed and has no loss that was not accepted: a later run leaves it alone."""
    return packed(store, k) and not set(losses(store, k, units)) - accept


def todo(store: Path, names: list[str] | None = None, accept: str = "") -> dict[str, list[int]]:
    """{set: its shards that are not done}, the set with the most rows first."""
    plan = read_plan(store)
    ok = accepted(plan, accept)
    out, rows = {}, collections.Counter()
    for k, units in enumerate(plan["shards"]):
        s = set_of(units)
        if (names is None or s in names) and not done(store, k, units, ok):
            out.setdefault(s, []).append(k)
            rows[s] += sum(u["n_rows"] for u in units)
    return dict(sorted(out.items(), key=lambda x: -rows[x[0]]))


def files(plan: dict, ks: list[int]) -> list[str]:
    """What packing these shards reads: their tables and the three cameras' videos."""
    out = {f for k in ks for u in plan["shards"][k] for f in (u["data"], u["video"], *(v for v, _ in u["wrist"]))}
    if any(f"/{c}/" in f for f in out for c in NEVER):
        raise ValueError("the plan names the second head camera")
    return sorted(out)


def pack(store: Path, raw: Path, k: int, workers: int) -> dict:
    """Shard k: main frames, both wrist sidecars, then review(). A shard that is packed already but has losses is packed again, all of it
    or only its wrist views; the marks that it was packed go first, so a job killed here leaves a shard that is not packed."""
    import bimanual as B
    import pack_v2
    import wrist_pair
    import yam
    from sources import SOURCES
    t0 = time.time()
    units = [dict(u, root=str(raw)) for u in read_plan(store)["shards"][k]]
    main = pack_v2.shard_paths(store, k)
    if packed(store, k) and (lost := losses(store, k, units)):
        review_path(store, k).unlink()
        wrist_pair.drop(store, k)
        if any(why.startswith("not packed") for why in lost.values()):
            main[2].unlink()
    for f in main:                                    # half-written files of a container that was killed
        for old in f.parent.glob(f.name + ".tmp*"):
            old.unlink()
    rep = pack_v2.pack_shard(SOURCES[NAME], store, k, units, workers, packer=B.pack_episode)
    if not rep["episodes"]:
        main[2].unlink()                              # so that the next run tries again
        raise ValueError(f"no episode of shard {k} decodes: {rep['bad_episodes'][0]['error']}")
    w = yam.pack_wrist_shard(NAME, store, k, units, workers, worker=B.wrist_episode)
    v = review(store, k)
    return dict(shard=k, set=set_of(units), episodes=rep["episodes"], planned=len(units), rows=rep["frames"], lost=losses(store, k, units),
                short=rep["short_videos"], both_wrists=w["with_both"], near_blank=v["near_blank"], out_of_sync=len(v["out_of_sync"]), seconds=round(time.time() - t0))


# ---------- what a person looks at ----------
def review_path(store: Path, k: int) -> Path:
    return store / "reports" / f"review-shard-{k:04d}.json"


def sync(gray: np.ndarray, state: np.ndarray, span: int = 15) -> tuple[float, float]:
    """(frames, correlation): how many native frames the picture's motion runs behind the arms' and jaws' (minus: ahead) and how
    well the two then fit. gray: [rows, h, w] at 5 Hz. Both signals are read between the rows, so a frame or two means nothing."""
    pic = np.abs(np.diff(np.asarray(gray, np.float32), axis=0)).mean((1, 2))
    step = np.abs(np.diff(np.asarray(state, np.float64), axis=0))
    jaw = np.arange(state.shape[1]) % 7 == 6
    arm = step[:, ~jaw].sum(1) + 0.5 * step[:, jaw].sum(1)
    pic, arm = (np.convolve(x[1:], np.ones(3) / 3, "same") for x in (pic, arm))      # not the first pair: exposure
    n = len(pic)
    if n < 25 or pic.std() < 1e-6 or arm.std() < 1e-6:
        return 0.0, 0.0
    at = np.arange(0, n - 1 + 1e-9, 1 / STEP)
    pic, arm = (np.interp(at, np.arange(n), x) for x in (pic, arm))
    span = min(span, len(at) // 4)
    fit = []
    for d in range(-span, span + 1):
        a, b = (arm[: len(arm) - d], pic[d:]) if d >= 0 else (arm[-d:], pic[:d])
        fit.append(float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 0.0)
    j = int(np.argmax(fit))
    return float(j - span), fit[j]


def _pictures(tar: Path, off, size, draft=None):
    from PIL import Image
    with open(tar, "rb") as f:
        for o, n in zip(off, size):
            if o < 0:
                yield None
                continue
            f.seek(int(o))
            im = Image.open(io.BytesIO(f.read(int(n))))
            if draft:
                im.draft(*draft)
            yield im


def review(store: Path, k: int) -> dict:
    """reports/review-shard-XXXX.json, a report only (nothing is dropped by it): the near-blank frames of each camera (the loader
    already counts a near-blank wrist view as none), how far each episode's pictures and joints are apart, and the state's range."""
    import pyarrow.parquet as pq

    import wrist_pair
    from common import atomic_write_json
    d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet")
    ep, S = d["episode"].to_numpy(), np.array(d["state"].to_pylist(), np.float32).reshape(len(d), 14)
    blank = {"head": int((d["pixel_std"].to_numpy() < wrist_pair.BLANK_STD).sum())}
    for s in wrist_pair.SIDES:
        w = pq.read_table(wrist_pair.paths(store, s, k)[1], columns=["wrist_offset", "wrist_std"])
        blank[s] = int(((w["wrist_offset"].to_numpy() >= 0) & (w["wrist_std"].to_numpy() < wrist_pair.BLANK_STD)).sum())
        blank[s + "_missing"] = int((w["wrist_offset"].to_numpy() < 0).sum())
    src = {u["episode"]: u["src_episode"] for u in read_plan(store)["shards"][k]}
    cut, eps = np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)].tolist() if len(ep) else [0], []
    for a, b in zip(cut[:-1], cut[1:]):
        g = [np.asarray(im.convert("L").resize((64, 64)), np.float32) for im in
             _pictures(store / "frames" / f"shard-{k:04d}.tar", d["jpeg_offset"][a:b].to_pylist(), d["jpeg_size"][a:b].to_pylist(), ("L", (64, 64)))]
        late, fit = sync(np.stack(g), S[a:b])
        eps.append(dict(episode=int(ep[a]), src_episode=src[int(ep[a])], rows=b - a, late=late, fit=round(fit, 3)))
    off = [e for e in eps if abs(e["late"]) > SYNC_FRAMES and e["fit"] > 0.3]
    q = lambda p: [round(float(x), 2) for x in np.percentile(S, p, axis=0)] if len(S) else []
    out = dict(shard=k, set=set_of(read_plan(store)["shards"][k]), rows=len(d), near_blank=blank, out_of_sync=sorted(off, key=lambda e: -abs(e["late"])),
               episodes=eps, state=dict(p01=q(1), p99=q(99)))
    atomic_write_json(review_path(store, k), out)
    return out


def sheet(store: Path, k: int, episodes: int = 8) -> tuple[bytes, list[str]]:
    """A PNG of evenly spaced episodes of a packed shard, five moments each: the head camera above the left and the right wrist's,
    in a red frame where the row is one of skip_rows; and a line of text for each picture (task, step, grippers)."""
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw

    import wrist_pair
    d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet")
    units = {u["episode"]: u for u in read_plan(store)["shards"][k]}
    w = {s: pq.read_table(wrist_pair.paths(store, s, k)[1]) for s in wrist_pair.SIDES}
    ep, S, es = d["episode"].to_numpy(), d["state"], np.unique(d["episode"].to_numpy())
    es = es[np.unique(np.linspace(0, len(es) - 1, min(episodes, len(es))).astype(int))].tolist()
    page, notes = Image.new("RGB", (5 * 200, len(es) * 310), "white"), []
    draw = ImageDraw.Draw(page)
    views = [(store / "frames" / f"shard-{k:04d}.tar", d["jpeg_offset"], d["jpeg_size"], 0, 0, 200)]
    views += [(wrist_pair.paths(store, s, k)[0], w[s]["wrist_offset"], w[s]["wrist_size"], 100 * i, 200, 100) for i, s in enumerate(wrist_pair.SIDES)]
    for i, e in enumerate(es):
        rows = np.flatnonzero(ep == e)
        x = units[e]["extra"]
        for j, r in enumerate(rows[np.linspace(0, len(rows) - 1, 5).astype(int)].tolist()):
            for tar, off, size, x0, y0, side in views:
                for im in _pictures(tar, [off[r].as_py()], [size[r].as_py()]):
                    if im is not None:
                        page.paste(im.resize((side, side)), (j * 200 + x0, i * 310 + y0))
            row = r - int(rows[0])
            skipped = any(a <= row < b for a, b in zip(x["skip_rows"][::2], x["skip_rows"][1::2]))
            if skipped:
                draw.rectangle((j * 200 + 1, i * 310 + 1, j * 200 + 197, i * 310 + 298), outline=(220, 0, 0), width=4)
            step = [t for a, t in zip(x["subtask_rows"], x["subtasks"]) if a <= row][-1:]
            notes.append(f"line {i + 1}, picture {j + 1}: {x['source_task']} episode {units[e]['src_episode']} row {row}{' SKIPPED' if skipped else ''}: "
                         f"{units[e]['instructions'][0]} | {''.join(step)} | grippers {[round(S[r].as_py()[g]) for g in (6, 13)]}")
    b = io.BytesIO()
    page.save(b, "PNG")
    return b.getvalue(), notes


# ---------- the finished store ----------
def check_packed(store: Path, plan: dict, whole: bool, accept: str = "") -> dict[str, str]:
    """The losses of the store, every one of them accepted. SystemExit when the plan is not the whole one (whole), a shard is not packed,
    or an episode or a wrist view is missing that accept does not name."""
    ok, n = accepted(plan, accept), sum(len(units) for units in plan["shards"])
    if whole and n != EPISODES:
        raise SystemExit(f"the plan holds {n} episodes, not {EPISODES}: it is not the plan of every set")
    if left := [f"{k} ({set_of(units)})" for k, units in enumerate(plan["shards"]) if not packed(store, k)]:
        raise SystemExit(f"{len(left)} of {len(plan['shards'])} shards are not packed: {', '.join(left[:10])}")
    lost = {name: why for k, units in enumerate(plan["shards"]) for name, why in losses(store, k, units).items()}
    if new := {name: why for name, why in lost.items() if name not in ok}:
        gone = sum(why.startswith("not packed") for why in lost.values())
        raise SystemExit(f"{n - gone} of {n} planned episodes are packed, and {len(lost) - gone} of them lack a wrist view:\n  "
                         + "\n  ".join(f"{name}: {why}" for name, why in new.items())
                         + f"\nPack them again (shards). If a person decided to go without them: --accept-missing {','.join(lost)}")
    return lost


def finish(root: Path, whole: bool, accept: str = "") -> dict:
    """episodes.parquet, info.json, stats.json and wrist_pair.json of a store with every shard packed, and what the loader makes of it.
    Nothing is written before check_packed is content."""
    import bimanual  # noqa: F401  (adds the cameras to yam.WRIST_KEYS)
    import pack_v2
    import stats_v2
    import yam
    from load_options import LoadOptions
    from sources import SOURCES
    from v2_frames import V2Frames
    store = Path(root) / NAME
    plan = read_plan(store)
    lost = check_packed(store, plan, whole, accept)
    info = pack_v2.finalize(SOURCES[NAME], store, plan)
    # step_texts: subtask_rows and subtasks are steps that people wrote, so the loader may show them (v2_frames.py)
    info.update(plan_report=plan["report"], accepted_missing=lost, step_texts=True,
                units="joints in degrees, grippers 0 ... 100 (100 = open); left arm 0-6, right arm 7-13")
    pack_v2.atomic_write_json(store / "meta" / "info.json", info)
    st = stats_v2.build(store)
    s = st["keys"][NAME]
    for what in ("state", "action"):                  # a converter for another robot would put these 100 times off
        lo, hi = (np.array(s[what][p])[[6, 13]] for p in ("p01", "p99"))
        if lo.min() < 0 or hi.max() > 100 or hi.max() <= 1:
            raise SystemExit(f"{what}: grippers of {lo} ... {hi}, not of 0 ... 100")
    wrist = yam.wrist_info(NAME, store)
    fr = V2Frames(NAME, "train", root=Path(root), options=LoadOptions())
    rev = [json.loads(review_path(store, k).read_text()) for k in range(len(plan["shards"]))]
    blank = {c: sum(r["near_blank"][c] for r in rev) for c in rev[0]["near_blank"]}
    late = sorted((dict(e, set=r["set"]) for r in rev for e in r["out_of_sync"]), key=lambda e: -abs(e["late"]))
    return dict(plan["report"], packed=info["episodes"], accepted_missing=lost, frames=info["frames"], jpeg_gb=info["jpeg_gb"], short=info["short_videos"],
                near_blank=blank, wrist={c: wrist[c] for c in ("coverage", "both", "gb")}, train_rows=len(fr), chunk_starts=len(fr.sample_rows) if fr.sample_rows is not None else len(fr),
                near_still=round(float(fr.still_chunks().mean()), 4), out_of_sync=len(late), out_of_sync_first=late[:20], inside=st["inside_share"],
                state={p: s["state"][p] for p in ("p01", "p99")}, relative=st["relative"]["keys"][NAME])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job", choices=["plan", "pack", "sheet", "finish", "all"])
    ap.add_argument("--raw", type=Path, help="the folder that holds subsets/<set>/ (plan, pack)")
    ap.add_argument("--root", type=Path, required=True, help="the store root; the store is <root>/galaxea. Private: never a folder that is uploaded")
    ap.add_argument("--sets", default="", help="some sets only, by name or the beginning of one")
    ap.add_argument("--pilot", action="store_true", help=f"the two pilot sets: {', '.join(PILOT)}")
    ap.add_argument("--allow-odd-videos", action="store_true", help="plan although a video file does not fit its episodes (video_times)")
    ap.add_argument("--accept-missing", default="", metavar="SET/EPISODE,...", help="pack, finish: go without these episodes or wrist views")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--made-up", action="store_true", help="for tests: sets that galaxea_sets.csv does not know, without check_plan")
    a = ap.parse_args()
    if a.raw is None and a.job in ("plan", "pack", "all"):
        ap.error("--raw is needed")
    store = outside_repo(a.root, "--root") / NAME        # sheets show faces, and so does the store
    known = sorted(p.name for p in (a.raw / "subsets").iterdir()) if a.made_up else None
    names = pick_sets(a.sets, a.pilot, known)
    whole = not a.made_up and set(names) == set(pick_sets())
    if a.job in ("plan", "all"):
        eps = {s: plan_episodes(a.raw, s) for s in names}
        if not a.made_up:
            check_plan(eps, whole=whole)
        print(json.dumps(write_plan(store, make_plan(eps, a.allow_odd_videos))), flush=True)
    if a.job in ("pack", "all"):
        lost = {}
        for ks in todo(store, names, a.accept_missing).values():
            for k in ks:
                print(json.dumps(r := pack(store, a.raw, k, a.workers)), flush=True)
                lost |= r["lost"]
        if new := sorted(set(lost) - accepted(read_plan(store), a.accept_missing)):
            raise SystemExit(f"{len(new)} episodes or their wrist views did not decode: {','.join(new)}\nRun pack again: it packs their shards again")
    if a.job in ("finish", "all"):
        print(json.dumps(finish(store.parent, whole, a.accept_missing), indent=1), flush=True)
    if a.job in ("sheet", "all"):
        for k, units in enumerate(read_plan(store)["shards"]):
            if set_of(units) in names and packed(store, k):
                png, notes = sheet(store, k)
                (store / "reports" / f"sheet-{k:04d}.png").write_bytes(png)
                print(*notes, sep="\n", flush=True)


if __name__ == "__main__":
    main()
