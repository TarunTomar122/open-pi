# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""HABIT (configinc/HABIT: two Franka FR3 arms and a person at one table, 10 fps, CC BY 4.0, kept private): which episodes are packed, the
texts, the steps, and the packing of a shard. habit_modal.py runs it on CPU containers; the store is bimanual.py's (14 numbers, the left
arm first, a sidecar per wrist camera), the converter convert.fr3.

  episodes    problem. A scenario leaves when a gesture or an instruction of the person decides the target and our text does not say it. That is
              read off its robot steps, not its task text: 17 of 66 scenarios, 2,323 of 10,563 episodes. habit_scenarios.csv is the audit
              of the pinned revision; check_plan refuses a plan that differs from it. "Recovered" episodes are finished demonstrations
              and train like all others.
  jumps       check, on every episode, when its table is here and before its videos are fetched: a hand that moves over 20 cm or turns over
              45 degrees between two frames, or a number that is missing, leaves the episode out. finish names each one, and stops when they are over 1%.
  texts       TASKS says what the ROBOT does; many of the source's texts name the person's part. STEPS are the operator's steps, reworded. A store keeps
              the steps' numbers, and finish writes the texts: after a change here, run finish again; nothing is packed again.
  losses      an episode or a wrist view that did not decode: its shard is not done, so the next run packs it again, and finish stops.
              --accept-missing <scenario>/<episode>,... accepts the named ones.
  finish      makes the store's lists and statistics beside the store, checks them, and only then puts them into meta/, info.json last.

The source's lists also hold recording folders and station names. None of it is read into a plan, a store or a log.

On this machine, on files that are here already (habit_modal.py for the real thing):
  uv run stages/06-v2-data/habit.py all --raw <folder with full/> --root <store root> --sets S9876,S6759 --pilot --out <folder>
  jobs: plan, pack, finish, sheets, all (these four, one after the other)
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import galaxea as G  # noqa: E402  (the parts of its packer that are not about Galaxea)
from convert import rpy_to_matrix  # noqa: E402
from private_out import outside_repo  # noqa: E402

NAME = "habit"
FPS, STEP = 10, 2
PILOT = ("S9876", "S6759")                       # two small ones whose texts the audit checked on video: 165 episodes, 660 files
EPISODES, ROWS, LEFT_OUT = 8240, 2_238_408, 2323         # the whole plan, before check
META = tuple(f"full/meta/{f}" for f in ("info.json", "episodes.jsonl", "subtasks.jsonl"))
NEVER = ("human_front_view", "exo_view")         # the person's head camera and the view from outside: never fetched
MAX_STEP_CM, MAX_STEP_DEG = 20.0, 45.0           # between two frames (0.1 s). The fastest normal step is about 9 cm; one late reading makes 12.5
MAX_DROPPED = 0.01                               # the audit found none in 1,554 episodes
STEP_COLUMN = "low_level_task_index"

# ---------- which episodes ----------
GESTURE = re.compile(r"\bpoint(s|ed|ing)?\b|indicated|specified|instruct|directed|designated|same type that the person held", re.I)
# Gesture steps, but the task's own text already says what to do: the donut's place in the row, or everything on the table gets done and the
# gesture only sets the order.
TEXT_SAYS_IT = {"S9875", "S9876", "S9877", "S9878", "S8059", "S6523", "S8097"}


def problem(ep: dict) -> str:
    """Why an episode of meta/episodes.jsonl is left out, or ""."""
    if ep["sid"] not in TEXT_SAYS_IT and any(GESTURE.search(s) for s in ep["low_level_tasks"]):
        return "gesture decides the target"
    return "" if ep["sid"] in TASKS else "unknown task"


# ---------- texts: what the ROBOT does ----------
TASKS = {
    "S10048": "fold the trousers together with the person",
    "S5243": "open the shopping bag for the person to fill, then move it to the left side of the table",
    "S5425": "take the papers from the person and put flat ones in the basket and crumpled ones in the trash can",
    "S5696": "hold the box flaps open while the person packs it, then hold the box shut for taping",
    "S5780": "fold the towels and stack them on the right side of the table",
    "S5970": "put the pens into the pen holder",
    "S6002": "lift the bowl and the cup while the person lays a mat on the tray, then put them back",
    "S6218": "take the duster, dust the shelf where the objects are lifted, and hand the duster back",
    "S6219": "take the duster, dust the shelf levels and put the duster on the table",
    "S6287": "put the measuring cup and the small flask on the tray",
    "S6297": "put the funnel in the flask, then put the funnel and the flask back in the baskets",
    "S6418": "hold a cup in each hand for stacking, then put both stacks in the basket",
    "S6435": "put the plastic cups into the basket and move it to the left side of the table",
    "S6525": "put the glasses case into the cardboard box and move the box to the left",
    "S6530": "hold the box flaps open, then push the flaps shut for taping",
    "S6558": "put the digital clocks into the empty storage basket",
    "S6712": "put the clock, the stapler and the plastic cup into the basket",
    "S6754": "take the circuit boards from the person and put them in the rack or the box, by the side that is gripped",
    "S6757": "move the circuit boards from the rack to the trays",
    "S6758": "put the cables into the organizing box",
    "S6759": "pull the power cable to the power strip and give it to the person",
    "S6760": "hand the circuit board to the person, take it back and put it in the tray",
    "S7025": "hold out the boxes one after the other for the person to sort the waste into",
    "S7065": "take the cans out of the dispenser and put them in the middle of the table",
    "S7235": "put the cans into the right basket",
    "S7236": "clean both sides of the table with the lint roller once the trays are gone",
    "S7238": "clean the table with the lint roller while the person lifts the dish rack",
    "S7407": "put a can on each of the two trays",
    "S7791": "put the iced coffees on the right tray",
    "S8165": "put the plastic cups on the coasters",
    "S8186": "put the items into the nearest box and close its lid",
    "S8209": "put a bowl on each of the two trays",
    "S8355": "hold out the paper boxes for the donuts and put the filled boxes on the tray",
    "S8455": "hold the paper cup while the person fills it, then put it in the cup carrier",
    "S8791": "put a bread roll into each empty container",
    "S8940": "hold out the containers for the bread, put them down and hand over the lids",
    "S8972": "put the triangle-folded towels into the left basket",
    "S8973": "put the clean shoes on the shoe stand",
    "S8975": "fold the towel together with the person and put it on the left side of the table",
    "S9241": "put the shoes into the shoe box and close the lid",
    "S9242": "take the cans from the person and load each into the dispenser line with the same cans",
    "S9348": "put the drinks into the shopping basket",
    "S9875": "move the first donut from the left to the tray",
    "S9876": "move the second donut from the left to the tray",
    "S9877": "move the third donut from the left to the tray",
    "S9878": "move the fourth donut from the left to the tray",
    "S8059": "clean both sides of the table, the left with the lint roller and the right with the towel",
    "S6523": "put the wrapped clocks in the cardboard box and the unwrapped ones in the organizing box",
    "S8097": "put all the items into the mailer box and close it",
}
# Number of a step in meta/subtasks.jsonl -> its text. {arm}: the arm that travels most in the step, for texts that leave the side open. Empty: the
# step only repeats the task.
STEPS = {
    0: "spread the side flaps of the box with both hands", 1: "lift both hands away from the flaps", 2: "press and hold the closed box",
    3: "pick up the left box and lift it", 4: "offer the box to the person", 5: "release the box", 6: "pick up the right box and lift it",
    7: "pick up a can and put it in the right basket", 10: "lift the bowl and the plastic cup off the tray",
    11: "put the bowl and the plastic cup back on the tray", 12: "put an item into the mailer box", 13: "close the mailer box",
    14: "put a bowl on a tray", 15: "pick up the lint roller with the left hand and the towel with the right hand",
    16: "clean the {arm} side of the table", 17: "clean the {arm} side of the table", 18: "put the lint roller and the towel back",
    19: "put a plastic cup on a coaster", 20: "take a plastic cup from the tray and put it on a coaster",
    21: "pick up the paper cup and hold it in the middle of the table", 22: "lift the paper cup once the lid is on",
    23: "put the cup carrier in the center of the table", 24: "put the paper cup into the cup carrier", 25: "pick up a paper box",
    26: "put the paper box on the tray and pick up another with the other hand", 27: "put the paper box on the tray",
    28: "put an item into the nearest mailer box", 29: "close the lid of the nearest mailer box", 30: "take the lint roller from the person",
    31: "clean the table with the lint roller", 32: "put the lint roller down", 33: "put a cola can on a tray",
    34: "put a cola can on the tray without one", 35: "take the duster from the person", 36: "dust the shelf level that is clear",
    37: "dust the other shelf level", 38: "hand the duster back to the person", 42: "take the duster from the person",
    43: "dust a shelf level", 44: "dust another shelf level", 45: "put the duster on the table",
    46: "clean the {arm} side of the table with the lint roller", 47: "put the lint roller back on the container",
    48: "clean the {arm} side of the table with the lint roller", 49: "open the side flaps of the box",
    50: "release the side flaps of the box", 51: "push the {arm} flap of the box shut", 52: "push the {arm} flap of the box shut",
    53: "release the side flaps once the box is taped", 59: "put the glasses case into the box",
    60: "put the glasses case from the right side into the box", 61: "move the box to the left side of the table", 62: "pick up a clock",
    63: "put the clock in the cardboard box if it is wrapped, else in the organizing box", 64: "put the clock into the basket",
    65: "put the stapler into the basket", 66: "put the plastic cup into the basket", 67: "put a triangle-folded towel into the left basket",
    68: "put another triangle-folded towel into the left basket", 69: "put a clock into the empty storage basket",
    70: "grasp the power cable when it comes through", 71: "pull the power cable to the power strip",
    72: "release the power cable when the person holds it", 73: "put a power cable into the organizing box",
    74: "put a usb cable into the organizing box", 75: "pick up a plastic cup in each hand", 76: "put the stack of cups into the basket",
    77: "pick up the circuit board and hold it out to the person", 78: "release the circuit board",
    79: "take the circuit board from the person", 80: "put the circuit board in the tray", 81: "grab the top end of the towel",
    82: "release the towel and grab the top end of the folded side", 83: "release the towel",
    84: "put the towel on the left side of the table", 85: "", 86: "move the basket to the center and put a plastic cup in it",
    87: "stack a plastic cup in the basket", 88: "move the basket back to the left side of the table", 94: "fold the towel in half twice",
    95: "put the folded towel on the right side of the table", 96: "stack the folded towel on the right side of the table",
    97: "put the funnel into the flask", 98: "put the funnel back in the right basket once the liquid is in",
    99: "put the flask in the left basket", 100: "move a circuit board from the rack to the left tray",
    101: "move the tray to the left side of the table", 102: "move a circuit board from the rack to the right tray",
    # the source names cola, sports drink, lemon soda in this order, but the person hands them over in any order
    103: "take a can from the person", 104: "put the can in the dispenser line with the same cans",
    105: "take a can from the person", 106: "put the can in the dispenser line with the same cans",
    107: "take a can from the person", 108: "put the can in the dispenser line with the same cans",
    115: "put a bread roll into an empty container", 116: "lift both containers", 117: "put the filled container in the center of the table",
    118: "hand a container lid to the person", 119: "release the lid when the person grabs it", 120: "take the circuit board from the person",
    121: "put the circuit board in the rack if its short side is gripped, else in the box", 122: "put a drink into the shopping basket",
    124: "put a shoe into the shoe box", 125: "put the other shoe into the shoe box", 126: "close the shoe box",
    127: "press down on the lid of the shoe box", 130: "put flat paper in the basket or crumpled paper in the trash can",
    131: "put an iced coffee on the right tray", 132: "put the other iced coffee on the right tray",
    133: "grab both ends of the trousers", 134: "release the ends and grab the overlapped ends", 135: "fold the trousers in half",
    136: "take a can from the dispenser and put it in the middle of the table",
    137: "take the last can of a row and put it in the middle of the table", 143: "put a large measuring cup on the tray",
    144: "put a small flask on the tray", 148: "put a pen into the pen holder", 149: "pick up a shoe and put it in the middle of the table",
    150: "put the shoe on the shoe stand", 155: "open the shopping bag in the center of the table",
    156: "move the shopping bag to the left side of the table",
}


def marks(low, state14) -> list[list[int]]:
    """[[row, step number, arm (0 left, 1 right)], ...] on the 5 Hz grid from the table's step column: a step is in force from its row to the next one's.
    The operator's pedal marks a step's END, so the new number starts on the frame where the old step is done. A step taken twice in a row
    does not change the number, so it shows as one."""
    low, S = np.asarray(low).ravel(), np.asarray(state14, np.float64)
    cut, out = [0, *(np.flatnonzero(np.diff(low)) + 1).tolist()], []
    for a, b in zip(cut, [*cut[1:], len(low)]):
        way = [np.linalg.norm(np.diff(S[a:b, o: o + 3], axis=0), axis=1).sum() for o in (0, 7)]
        r = -(-a // STEP)
        if r >= -(-len(low) // STEP):
            continue
        if out and out[-1][0] == r:                  # a step of one frame between two rows
            out.pop()
        out.append([r, int(low[a]), int(way[1] > way[0])])
    return out


def step_texts(ms) -> tuple[list[int], list[str]]:
    """(subtask_rows, subtasks) of marks(): two neighbours with one text are one step."""
    rows, texts = [], []
    for r, k, arm in ms:
        t = STEPS[k].format(arm=("left", "right")[arm])
        if not texts or texts[-1] != t:
            rows.append(r)
            texts.append(t)
    return rows, texts


def labels_match(low, listed) -> bool:
    """Whether the column has the episode's listed steps, in order. Where a pedal press was missed (episode 2036) the last number
    stays on through the next step, so such an episode gets no step texts."""
    low = np.asarray(low).ravel()
    got = [int(low[0]), *low[1:][np.diff(low) != 0].tolist()]
    return got == [w for i, w in enumerate(listed) if i == 0 or w != listed[i - 1]]


def number_problem(state14, *commands) -> str:
    """Why an episode's measured numbers cannot be used, or ""."""
    S = np.asarray(state14, np.float64)
    if not (np.isfinite(S).all() and all(np.isfinite(np.asarray(c, np.float64)).all() for c in commands)):
        return "bad numbers"
    for o in (0, 7) if len(S) > 1 else ():
        R = rpy_to_matrix(S[:, o + 3: o + 6])
        turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R[:-1], R[1:]) - 1) / 2, -1, 1)))
        if (np.linalg.norm(np.diff(S[:, o: o + 3], axis=0), axis=1) * 100).max() > MAX_STEP_CM or turn.max() > MAX_STEP_DEG:
            return "pose jumps"
    return ""


# ---------- the plan ----------
def scenarios() -> dict[str, dict]:
    """{scenario: the audit's row} of the pinned revision (habit_scenarios.csv). checked: a person has held our task text against its video."""
    with open(HERE / "habit_scenarios.csv", newline="") as f:
        return {r["scenario"]: dict(r, **{k: int(r[k]) for k in ("episodes", "rows", "recovered", "kept", "checked")},
                                    step_ids=[int(x) for x in r["step_ids"].split()]) for r in csv.DictReader(f)}


def pick_sets(spec: str = "", pilot: bool = False) -> list[str]:
    """--sets and --pilot as scenario names. Empty: the two PILOT ones, or all 49 that are kept."""
    names = [x.strip() for x in spec.split(",") if x.strip()] or (list(PILOT) if pilot else list(TASKS))
    if strange := [n for n in names if n not in TASKS]:
        raise SystemExit(f"--sets {', '.join(strange)}: not among the {len(TASKS)} scenarios that are kept")
    return sorted(set(names), key=lambda s: int(s[1:]))


def cameras() -> tuple[str, str, str]:
    from bimanual import WRIST_KEYS
    from sources import SOURCES
    return (SOURCES[NAME].camera, *WRIST_KEYS[NAME])


def read_episodes(raw: Path, names: list[str]) -> list[dict]:
    """The episodes of these scenarios, left-out ones included, with what planning needs and nothing else of the source's lists."""
    base = Path(raw) / "full"
    info = json.loads((base / "meta" / "info.json").read_text())
    if info["fps"] != FPS or info["codebase_version"] != "v2.0":
        raise ValueError(f"{info['fps']} frames a second in format {info['codebase_version']}, not {FPS} in v2.0")
    lines = lambda f: [json.loads(x) for x in (base / "meta" / f).read_text().splitlines() if x.strip()]
    number = {s["task"]: int(s["task_index"]) for s in lines("subtasks.jsonl")}
    out = []
    for e in lines("episodes.jsonl"):
        if e["sid"] not in names:
            continue
        k, n = int(e["episode_index"]), int(e["length"])
        at = dict(episode_chunk=k // int(info["chunks_size"]), episode_index=k)
        file = lambda c: "full/" + info["video_path"].format(video_key=c, **at)
        front, left, right = cameras()
        out.append(dict(src_episode=k, scenario=e["sid"], length=n, n_rows=-(-n // STEP), left_out=problem(e), recovered=e["task_status"] == "recovered",
                        source_task=e["tasks"][0], step_ids=[number[t] for t in e["low_level_tasks"]], data="full/" + info["data_path"].format(**at),
                        video=file(front), wrist=[(file(left), 0.0), (file(right), 0.0)]))
    return out


def check_plan(eps: list[dict], names: list[str], whole: bool):
    """Stop when the source's lists differ from the audit of the pinned revision. whole: every scenario is planned, so the totals must fit too."""
    want, wrong, by = scenarios(), [], collections.defaultdict(list)
    for e in eps:
        by[e["scenario"]].append(e)
    for s in names:
        w, es = want[s], by[s]
        got = dict(episodes=len(es), rows=sum(e["n_rows"] for e in es), recovered=sum(e["recovered"] for e in es), kept=int(not any(e["left_out"] for e in es)))
        wrong += [f"{s}: {v} {k}, not {w[k]}" for k, v in got.items() if v != w[k]]
        if any(e["source_task"] != w["source_task"] or e["step_ids"] != w["step_ids"] for e in es):
            wrong.append(f"{s}: another task or other steps")
    kept = [e for e in eps if not e["left_out"]]
    if whole and (len(kept), sum(e["n_rows"] for e in kept), len(eps) - len(kept)) != (EPISODES, ROWS, LEFT_OUT):
        wrong.append(f"{len(kept)} episodes and {sum(e['n_rows'] for e in kept)} rows kept, {len(eps) - len(kept)} episodes left out, not {EPISODES}, {ROWS} and {LEFT_OUT}")
    if wrong:
        raise SystemExit("the plan does not fit the audited revision:\n  " + "\n  ".join(wrong[:20]))


def make_plan(eps: list[dict]) -> dict:
    """pack_v2's plan of the kept episodes, one scenario after the other; no shard holds two."""
    import bimanual as B
    import pack_v2
    from sources import SOURCES
    src, kept = SOURCES[NAME], sorted((e for e in eps if not e["left_out"]), key=lambda e: (int(e["scenario"][1:]), e["src_episode"]))
    if not kept:
        raise SystemExit("no episode to pack")
    units = B.make_units(NAME, [dict(e, t0=0.0, instructions=[TASKS[e["scenario"]]], extra=dict(source_task=e["scenario"])) for e in kept])
    for u, e in zip(units, kept):
        u["step_ids"] = e["step_ids"]
    shards = B.make_shards(units, pack_v2.SHARD_FRAMES)
    rows, out = sum(u["n_rows"] for u in units), [e for e in eps if e["left_out"]]
    rep = dict(scenarios=len({e["scenario"] for e in kept}), source_episodes=len(eps), episodes=len(units), rows=rows, hours=round(rows / 5 / 3600, 2),
               left_out=dict(collections.Counter(e["left_out"] for e in out)), left_out_scenarios=sorted({e["scenario"] for e in out}),
               recovered_kept=sum(e["recovered"] for e in kept), instructions=len({u["instructions"][0] for u in units}), shards=len(shards), files=4 * len(units))
    return dict(format=pack_v2.FORMAT, source=NAME, repo=src.repo, revision=src.revision, max_episodes=None, episodes=len(units), report=rep, shards=shards)


def plan(store: Path, raw: Path, names: list[str], whole: bool, made_up: bool = False) -> dict:
    """meta/plan.json of these scenarios (whole: of all 49, with the 17 left-out ones counted)."""
    if whole:
        names = list(scenarios())
    eps = read_episodes(raw, names)
    if not made_up:
        check_plan(eps, names, whole)
    return G.write_plan(store, make_plan(eps))


# ---------- the check of a shard's tables ----------
def check_path(store: Path, k: int) -> Path:
    return store / "reports" / f"check-shard-{k:04d}.json"


def check(store: Path, raw: Path, k: int) -> dict:
    """reports/check-shard-XXXX.json: which of the shard's episodes leave and why, and the steps of the others. Reads tables only, so the
    videos of an episode that leaves are never fetched. unread: a table that cannot be read is a loss, not a reason to leave."""
    import bimanual as B
    import pyarrow.parquet as pq
    from common import atomic_write_json
    from lerobot_io import column
    out = dict(shard=k, dropped={}, unread={}, steps={}, no_step_labels=[])
    for u in G.read_plan(store)["shards"][k]:
        e = str(u["episode"])
        try:
            t = pq.read_table(Path(raw) / u["data"], columns=["episode_index", "frame_index", *B.COLUMNS[NAME], STEP_COLUMN])
            if t["episode_index"].to_pylist() != [u["src_episode"]] * u["length"] or t["frame_index"].to_pylist() != list(range(u["length"])):
                raise ValueError(f"{len(t)} rows that are not episode {u['src_episode']}'s {u['length']} in order")
            S, *commands = (column(t, c) for c in B.COLUMNS[NAME])
            low = column(t, STEP_COLUMN).ravel()
        except Exception as x:                       # noqa: BLE001
            out["unread"][e] = f"{type(x).__name__}: {str(x)[:200]}"
            continue
        if why := number_problem(S, *commands):
            out["dropped"][e] = why
        elif labels_match(low, u["step_ids"]):
            out["steps"][e] = marks(low, S)
        else:
            out["no_step_labels"].append(e)
    check_path(store, k).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(check_path(store, k), out)
    return out


def read_check(store: Path, k: int) -> dict:
    return json.loads(check_path(store, k).read_text())


def staying(store: Path, k: int, units: list[dict]) -> list[dict]:
    """The shard's episodes that check() did not drop."""
    gone = read_check(store, k)["dropped"]
    return [u for u in units if str(u["episode"]) not in gone]


def files(plan: dict, k: int, kind: str, store: Path | None = None) -> list[str]:
    """What shard k reads: kind "table", or "video" (of the episodes that stay and whose table could be read, so check() comes first)."""
    units = plan["shards"][k]
    if kind == "table":
        return [u["data"] for u in units]
    bad = read_check(store, k)["unread"]
    out = [f for u in staying(store, k, units) if str(u["episode"]) not in bad for f in (u["video"], *(v for v, _ in u["wrist"]))]
    if any(c in f for f in out for c in NEVER):
        raise ValueError("the plan names a camera that is never fetched")
    return out


# ---------- packing ----------
def packed(store: Path, k: int) -> bool:
    """Every file of shard k is there and whole; episodes may be missing from it (losses)."""
    return check_path(store, k).exists() and G.packed(store, k)


def losses(store: Path, k: int, units: list[dict]) -> dict[str, str]:
    """{"<scenario>/<episode>": why} of a packed shard: episodes that should be in it and are not, and those that lack a wrist view."""
    name = {str(u["episode"]): G.unit_name(u) for u in units}
    return G.losses(store, k, staying(store, k, units)) | {name[e]: f"not packed: {why}" for e, why in read_check(store, k)["unread"].items()}


def todo(store: Path, names: list[str] | None = None, accept: str = "") -> list[int]:
    """The shards that are not packed, or have a loss that was not accepted, the one with the most rows first."""
    p = G.read_plan(store)
    ok = G.accepted(p, accept)
    out = [k for k, units in enumerate(p["shards"]) if (names is None or G.set_of(units) in names)
           and not (packed(store, k) and not set(losses(store, k, units)) - ok)]
    return sorted(out, key=lambda k: -sum(u["n_rows"] for u in p["shards"][k]))


def pack_episode(job):
    """bimanual.pack_episode, but an episode whose table check() could not read is an error here too: nobody has looked at its poses."""
    import bimanual as B
    name, u = job
    return dict(episode=u["episode"], error=u["unread"]) if u.get("unread") else B.pack_episode(job)


def pack(store: Path, raw: Path, k: int, workers: int) -> dict:
    """Shard k after check(): main frames, both wrist sidecars, then galaxea.review. A shard that is packed already but has losses is packed
    again, all of it or only its wrist views; the marks that it was packed go first, so a job killed here leaves a shard that is not packed."""
    import bimanual as B
    import pack_v2
    import wrist_pair
    import yam
    from sources import SOURCES
    t0, planned, chk = time.time(), G.read_plan(store)["shards"][k], read_check(store, k)
    units = [dict(u, root=str(raw), unread=chk["unread"].get(str(u["episode"]), "")) for u in staying(store, k, planned)]
    if not units:
        raise ValueError(f"every episode of shard {k} was dropped: {collections.Counter(chk['dropped'].values())}")
    main = pack_v2.shard_paths(store, k)
    if packed(store, k) and (lost := losses(store, k, planned)):
        G.review_path(store, k).unlink()
        wrist_pair.drop(store, k)
        if any(why.startswith("not packed") for why in lost.values()):
            main[2].unlink()
    for f in main:                                    # half-written files of a container that was killed
        for old in f.parent.glob(f.name + ".tmp*"):
            old.unlink()
    rep = pack_v2.pack_shard(SOURCES[NAME], store, k, units, workers, packer=pack_episode)
    if not rep["episodes"]:
        main[2].unlink()                              # so that the next run tries again
        raise ValueError(f"no episode of shard {k} decodes: {rep['bad_episodes'][0]['error']}")
    w = yam.pack_wrist_shard(NAME, store, k, units, workers, worker=B.wrist_episode)
    v = G.review(store, k)
    return dict(shard=k, scenario=G.set_of(planned), episodes=rep["episodes"], planned=len(planned), rows=rep["frames"], dropped=len(chk["dropped"]),
                no_step_labels=len(chk["no_step_labels"]), lost=losses(store, k, planned), short=rep["short_videos"], both_wrists=w["with_both"],
                near_blank=v["near_blank"], out_of_sync=len(v["out_of_sync"]), seconds=round(time.time() - t0))


# ---------- what a person looks at ----------
def _wrap(text: str, width: int, lines: int) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, width)[:lines])


def sheet(store: Path, scenario: str, episodes: int = 6) -> tuple[bytes, list[str]]:
    """One JPEG for a scenario: our task text and the source's above evenly spaced episodes of all its shards, five moments each: the front camera above
    the left and the right wrist's, with the step in force and the grippers (100 = open) under it. And the same as lines of text."""
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw, ImageFont

    import wrist_pair
    font, bold = ImageFont.load_default(12), ImageFont.load_default(20)
    row, ks, seen = scenarios()[scenario], [], []
    for k, units in enumerate(G.read_plan(store)["shards"]):
        if G.set_of(units) == scenario and packed(store, k):
            ks.append(k)
            has = set(pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode"])["episode"].to_pylist())
            seen += [(k, u) for u in units if u["episode"] in has]
    if not seen:
        raise ValueError(f"{scenario}: nothing of it is packed")
    seen = [seen[i] for i in np.unique(np.linspace(0, len(seen) - 1, min(episodes, len(seen))).astype(int))]
    side, top, high = 240, 96, 240 + 120 + 62
    page = Image.new("RGB", (5 * side, top + len(seen) * high), "white")
    draw = ImageDraw.Draw(page)
    state = "text checked on video" if row["checked"] else "TEXT NOT CHECKED YET: does the robot do this?"
    draw.text((8, 6), f"{scenario}: {TASKS[scenario]}", "black", bold)
    draw.text((8, 38), _wrap(f"The source's text: {row['source_task']}", 170, 2), (90, 90, 90), font)
    draw.text((8, 72), state, (0, 110, 0) if row["checked"] else (200, 0, 0), font)
    notes = [f"{scenario}: {TASKS[scenario]} | source: {row['source_task']} | {state}"]
    for i, (k, u) in enumerate(seen):
        d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet")
        at = np.flatnonzero(d["episode"].to_numpy() == u["episode"])
        w = {s: pq.read_table(wrist_pair.paths(store, s, k)[1]) for s in wrist_pair.SIDES}
        views = [(store / "frames" / f"shard-{k:04d}.tar", d["jpeg_offset"], d["jpeg_size"], 0, 0, side)]
        views += [(wrist_pair.paths(store, s, k)[0], w[s]["wrist_offset"], w[s]["wrist_size"], side // 2 * j, side, side // 2) for j, s in enumerate(wrist_pair.SIDES)]
        rows, texts = step_texts(read_check(store, k)["steps"].get(str(u["episode"]), []))
        for j, r in enumerate(at[np.linspace(0, len(at) - 1, 5).astype(int)].tolist()):
            x, y = j * side, top + i * high
            for tar, off, size, x0, y0, wide in views:
                for im in G._pictures(tar, [off[r].as_py()], [size[r].as_py()]):
                    if im is not None:
                        page.paste(im.resize((wide, wide)), (x + x0, y + y0))
            n = r - int(at[0])
            step = "".join([t for a, t in zip(rows, texts) if a <= n][-1:]) or "(no step text)"
            grips = [round(d["state"][r].as_py()[g]) for g in (6, 13)]
            draw.text((x + 3, y + side + side // 2 + 2), f"ep {u['src_episode']}  {n / 5:.1f} s  grip {grips[0]} {grips[1]}\n" + _wrap(step, 38, 3), "black", font)
            notes.append(f"line {i + 1}, picture {j + 1}: episode {u['src_episode']} row {n}: {step} | grippers {grips}")
    b = io.BytesIO()
    page.save(b, "JPEG", quality=88)
    return b.getvalue(), notes


def sheet_index(names: list[str]) -> str:
    """index.csv beside the sheets: a line per scenario for the person who looks."""
    b, have = io.StringIO(), scenarios()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(["scenario", "sheet", "our_task", "source_task", "checked_before", "text_fits"])
    w.writerows([s, f"{s}.jpg", TASKS[s], have[s]["source_task"], have[s]["checked"], ""] for s in names)
    return b.getvalue()


def write_sheets(out: Path, made: dict[str, tuple[bytes, list[str]]]):
    out.mkdir(parents=True, exist_ok=True)
    for s, (jpeg, notes) in made.items():
        (out / f"{s}.jpg").write_bytes(jpeg)
        (out / f"{s}.txt").write_text("\n".join(notes) + "\n")
    (out / "index.csv").write_text(sheet_index(list(made)))


def shown(store: Path, names: list[str]) -> list[str]:
    """Of these scenarios, the ones of the store's plan; SystemExit when one of them has nothing packed yet."""
    p = G.read_plan(store)
    there = {G.set_of(units): 0 for units in p["shards"]}
    for k, units in enumerate(p["shards"]):
        there[G.set_of(units)] += packed(store, k)
    names = [s for s in names if s in there]
    if missing := [s for s in names if not there[s]]:
        raise SystemExit(f"no sheet yet, nothing is packed of: {', '.join(missing)}")
    return names


# ---------- the finished store ----------
def check_packed(store: Path, p: dict, whole: bool, accept: str = "") -> tuple[dict, dict]:
    """(losses, dropped) of the store, both {"<scenario>/<episode>": why}. SystemExit when the plan is not the whole one (whole), a shard is not
    packed, an episode or a wrist view is missing that accept does not name, or check() dropped more than MAX_DROPPED."""
    ok, n = G.accepted(p, accept), sum(len(units) for units in p["shards"])
    if whole and n != EPISODES:
        raise SystemExit(f"the plan holds {n} episodes, not {EPISODES}: it is not the plan of every scenario")
    if left := [f"{k} ({G.set_of(units)})" for k, units in enumerate(p["shards"]) if not packed(store, k)]:
        raise SystemExit(f"{len(left)} of {len(p['shards'])} shards are not packed: {', '.join(left[:10])}")
    lost, dropped = {}, {}
    for k, units in enumerate(p["shards"]):
        lost |= losses(store, k, units)
        gone = read_check(store, k)["dropped"]
        dropped |= {G.unit_name(u): gone[str(u["episode"])] for u in units if str(u["episode"]) in gone}
    if new := {name: why for name, why in lost.items() if name not in ok}:
        gone = sum(why.startswith("not packed") for why in lost.values())
        raise SystemExit(f"{n - len(dropped) - gone} of {n - len(dropped)} planned episodes are packed, and {len(lost) - gone} of them lack a wrist view:\n  "
                         + "\n  ".join(f"{name}: {why}" for name, why in new.items())
                         + f"\nPack them again (shards). If a person decided to go without them: --accept-missing {','.join(lost)}")
    if len(dropped) > max(3, MAX_DROPPED * n):
        raise SystemExit(f"{len(dropped)} of {n} episodes were dropped for their numbers, and the audit found none in 1,554: look at them before anything else\n  "
                         + "\n  ".join(f"{name}: {why}" for name, why in list(dropped.items())[:20]))
    return lost, dropped


def as_packed(store: Path, p: dict) -> tuple[dict, list[str]]:
    """(the plan without what check() dropped, with the texts of this file; the episodes without step labels)."""
    shards, bare = [], []
    for k, units in enumerate(p["shards"]):
        steps, out = read_check(store, k)["steps"], []
        for u in staying(store, k, units):
            rows, texts = step_texts(steps.get(str(u["episode"]), []))
            bare += [] if str(u["episode"]) in steps else [G.unit_name(u)]
            s = u["extra"]["source_task"]
            out.append(dict(u, instructions=[TASKS[s]], extra=dict(source_task=s, subtask_rows=rows, subtasks=texts)))
        shards.append(out)
    return dict(p, shards=shards), bare


def numbers_of(store: Path, shards: int) -> dict:
    """Over every packed row: rows, the grippers' range and how often their targets are open, and how often a hand's pitch passes 75 degrees."""
    import pyarrow.parquet as pq
    n = steep = opened = 0
    lo, hi = np.inf, -np.inf
    for k in range(shards):
        t = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["state", "action"])
        S, A = (t[c].combine_chunks().flatten().to_numpy().reshape(len(t), 14) for c in ("state", "action"))
        g = np.concatenate([S[:, [6, 13]], A[:, [6, 13]]])
        n, lo, hi = n + len(t), min(lo, float(g.min())), max(hi, float(g.max()))
        steep, opened = steep + int((np.abs(S[:, [4, 11]]) > 75).sum()), opened + int((A[:, [6, 13]] > 50).sum())
    return dict(rows=n, gripper=[round(lo, 2), round(hi, 2)], gripper_targets_open=round(opened / (2 * n), 4), pitch_over_75=round(steep / (2 * n), 6))


def finish(root: Path, whole: bool, accept: str = "") -> dict:
    """episodes.parquet, stats.json, wrist_pair.json and info.json of a store with every shard packed, and what the loader makes of it. They are
    made in a temporary folder that only links to the shards. When everything is right they go into meta/, info.json as the last
    file; a store without info.json is not finished."""
    import os

    import bimanual  # noqa: F401  (adds the cameras to yam.WRIST_KEYS)
    import pack_v2
    import stats_v2
    import yam
    from load_options import LoadOptions
    from sources import SOURCES
    from v2_frames import V2Frames
    store = (Path(root) / NAME).resolve()
    p = G.read_plan(store)
    lost, dropped = check_packed(store, p, whole, accept)
    final, bare = as_packed(store, p)
    num = numbers_of(store, len(p["shards"]))
    if num["gripper"][0] < 0 or not 1 < num["gripper"][1] <= 100:           # a converter for another robot would put these 100 times off
        raise SystemExit(f"grippers of {num['gripper']}, not of 0 ... 100")
    if num["pitch_over_75"] > 0.01:
        raise SystemExit(f"{num['pitch_over_75']:.2%} of the hands have a pitch over 75 degrees (0.01% in the audit): the tilt of the hand frame is missing")
    if whole and num["gripper_targets_open"] < 0.5:
        raise SystemExit(f"only {num['gripper_targets_open']:.0%} of the gripper targets are open (72% in the audit): open and shut are the wrong way round")
    have, tmp = scenarios(), Path(tempfile.mkdtemp(prefix="opi-habit-finish-"))
    try:
        new = tmp / NAME
        (new / "meta").mkdir(parents=True)
        for d in ("data", "frames", "reports", "wrist_left", "wrist_right"):
            (new / d).symlink_to(store / d)
        info = pack_v2.finalize(SOURCES[NAME], new, final)
        gone = sum(why.startswith("not packed") for why in lost.values())
        if info["episodes"] != p["episodes"] - len(dropped) - gone or info["frames"] != num["rows"]:
            raise SystemExit(f"{info['episodes']} episodes and {info['frames']} rows are listed, but {p['episodes']} were planned, {len(dropped)} dropped and {gone} lost, "
                             f"and the shards hold {num['rows']} rows")
        names = sorted({G.set_of(units) for units in p["shards"]}, key=lambda s: int(s[1:]))
        # step_texts: subtask_rows and subtasks are steps that people wrote, so the loader may show them (v2_frames.py)
        info.update(plan_report=p["report"], accepted_missing=lost, dropped=dropped, no_step_labels=bare, step_texts=True,
                    texts_not_checked=[s for s in names if not have[s]["checked"]],
                    units="hand poses in centimetres and degrees, each in its own arm's base frame, the hand frame tilted by 45 degrees; "
                          "grippers 0 ... 100 (100 = open); left arm 0-6, right arm 7-13")
        pack_v2.atomic_write_json(new / "meta" / "info.json", info)
        st = stats_v2.build(new)
        s = st["keys"][NAME]
        wrist = yam.wrist_info(NAME, new)
        fr = V2Frames(NAME, "train", root=tmp, options=LoadOptions())
        rev = [json.loads(G.review_path(store, k).read_text()) for k in range(len(p["shards"]))]
        late = sorted((dict(e, scenario=r["set"], late=round(e["late"] / 15, 2)) for r in rev for e in r["out_of_sync"]), key=lambda e: -abs(e["late"]))
        rep = dict(p["report"], packed=info["episodes"], frames=info["frames"], dropped=dropped, accepted_missing=lost, no_step_labels=bare,
                   texts_not_checked=info["texts_not_checked"], jpeg_gb=info["jpeg_gb"], short=info["short_videos"], **num,
                   near_blank={c.replace("head", "front"): sum(r["near_blank"][c] for r in rev) for c in rev[0]["near_blank"]},
                   wrist={c: wrist[c] for c in ("coverage", "both", "gb")}, train_rows=len(fr), chunk_starts=len(fr.sample_rows) if fr.sample_rows is not None else len(fr),
                   near_still=round(float(fr.still_chunks().mean()), 4), out_of_sync=len(late), out_of_sync_first_seconds=late[:20], inside=st["inside_share"],
                   state={q: s["state"][q] for q in ("p01", "p99")}, relative=st["relative"]["keys"][NAME])
        meta = store / "meta"
        (meta / "info.json").unlink(missing_ok=True)      # from here until it is back, the store is not finished
        for f in sorted((new / "meta").iterdir(), key=lambda f: f.name == "info.json"):
            part = meta / (f.name + ".part")
            shutil.copyfile(f, part)
            os.replace(part, meta / f.name)
        return rep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)            # links are removed, not followed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job", choices=["plan", "pack", "finish", "sheets", "all"])
    ap.add_argument("--raw", type=Path, help="the folder that holds full/ (plan, pack)")
    ap.add_argument("--root", type=Path, required=True, help="the store root; the store is <root>/habit. Private: never a folder that is uploaded")
    ap.add_argument("--out", type=Path, help="where the sheets go (sheets, all)")
    ap.add_argument("--sets", default="", help="some scenarios only, e.g. S9876,S6759")
    ap.add_argument("--pilot", action="store_true", help=f"the two pilot scenarios: {', '.join(PILOT)}, or those of --sets")
    ap.add_argument("--accept-missing", default="", metavar="SCENARIO/EPISODE,...", help="pack, finish: go without these episodes or wrist views")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--made-up", action="store_true", help="for tests: other episodes than habit_scenarios.csv says, without check_plan")
    a = ap.parse_args()
    if a.raw is None and a.job in ("plan", "pack", "all"):
        ap.error("--raw is needed")
    if a.out is None and a.job in ("sheets", "all"):
        ap.error("--out is needed")
    store = outside_repo(a.root, "--root") / NAME        # the store and the sheets show faces
    out = outside_repo(a.out) if a.out else None
    names, whole = pick_sets(a.sets, a.pilot), not (a.pilot or a.made_up)
    if a.job in ("plan", "all"):
        if whole and a.sets:
            raise SystemExit("a plan of some scenarios is a pilot: add --pilot")
        print(json.dumps(plan(store, a.raw, names, whole, a.made_up)), flush=True)
    if a.job in ("pack", "all"):
        lost = {}
        for k in todo(store, names, a.accept_missing):
            check(store, a.raw, k)
            print(json.dumps(r := pack(store, a.raw, k, a.workers)), flush=True)
            lost |= r["lost"]
        if new := sorted(set(lost) - G.accepted(G.read_plan(store), a.accept_missing)):
            raise SystemExit(f"{len(new)} episodes or their wrist views did not decode: {','.join(new)}\nRun pack again: it packs their shards again")
    if a.job in ("finish", "all"):
        print(json.dumps(finish(store.parent, whole, a.accept_missing), indent=1), flush=True)
    if a.job in ("sheets", "all"):
        write_sheets(out, {s: sheet(store, s) for s in shown(store, names)})
        print(f"sheets in {out}", flush=True)


if __name__ == "__main__":
    main()
