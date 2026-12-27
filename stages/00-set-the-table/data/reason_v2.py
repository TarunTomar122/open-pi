# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "requests==2.34.2"]
# ///
"""P13 for run v2: π1-style reasoning labels on the v2 robot sets (docs/reasoning.md, section 7).

The Bridge pipeline (p13_*.py) reads Bridge's frame store, ECoT's hints, the steering subtasks and an
OWLv2 pass. The v2 sets (stages/06-v2-data, packed by pack_v2.py) have none of those, so this script
builds everything from the packed store itself, datasets/v2/<source>/:

  meta/info.json        the embodiment (robot), the camera, the gripper conversion
  meta/episodes.parquet the robot tag, the instruction(s), the rate (fps / step), rows, shard, split
  data/shard-*.parquet  per grid row: state, action, the JPEG's place in frames/shard-*.tar

What the labeller gets per keyframe (no detector, no ECoT, no steering labels):
  - the 256 x 256 frame of the main camera;
  - the gripper in this frame: open, closing, closed or opening, from the command in force and the
    measured jaw opening (the command leads the frames by up to 1.3 s), and on robots whose measured
    opening is reliable for it (DROID), whether the jaws stopped part-way (they hold something);
  - the arm's motion over the next 0.8 s in the robot's own frame, as words (forward, left, up,
    rotate, tilt, close gripper), from the measured end-effector pose (joint robots: joint words).

Coordinates: the chains here are HINT-FREE. There is no GPU for a detector and a CPU detector does
not fit the two-core limit (about 270,000 keyframes), so the labeller's {name} mentions stay bare
names, and every row says hints = "none". The text is otherwise the same format as Bridge's.

Chains: the v2 sets have no recording-session table, so every chain is one episode (chain_len 1).
The plan has one step for a single-part task and two to five (long episodes: to ten, plan_most) for a task with several parts
("pick up the marker and put it in the cup", "open the drawer, then ..."), ticked off in order; the
memory carries the plan flags and the object states across the episode's task steps.

Cadence, in seconds as on Bridge: a motion step every round(0.8 s x rate) rows and a task step every
two motion steps, plus the last row if it is at least 0.6 s after the previous task step. DROID
(5 rows a second) gets Bridge's 4 and 8 rows; Fractal (3 a second) gets 2 and 4 (0.67 s, 1.33 s).

Commands (outputs under derived/reason-v2/<source>/ of the data root):
  chains  pick the episodes and write chains.parquet, keyframes.parquet (with the hints) and
          chains.json. --n episodes per source (default SELECT below); the order is fixed by --seed,
          so --n 50 gives the first 50 of the full list.
  label   label every chain without a valid reply yet, for several sources in one pool of --workers
          requests (default 48, at most 64), interleaved. Resumable. Run folder label-<run>/ of each
          source: attempts.jsonl, replies.jsonl, expect.json, status.json; and
          derived/reason-v2/status-<run>.json for all sources together. It stops at once on a quota
          error (HTTP 402, or a 403 / 429 whose text speaks of quota, credit, budget or billing),
          drops to --min-workers (32) when rate-limit errors pile up (20 in 10 minutes), pauses after
          8 failures in a row, and stops when a third of the chains fail (60 tried or more).
  build   reasoning.parquet (one row per keyframe, the columns stages/02-base-vla/v2.load_reasoning
          reads, plus source, robot, hints) and quality.json, from a run's replies.
  sheet   a contact sheet of --chains chains per source (their task keyframes with the text), one
          page per chain and one combined, plus chains.json with the filled text, under
          derived/reason-v2/<out>/.
  status  print every source's status.json for a run.

The request (26 December 2026, after the first audit of the labels): `--ask sensors`, the default, adds what reason_ask.py reads from the
sensors and the wrist cameras (ASKS says what each robot gets); `--ask plain` is the request until then. Each reply says which it answered.

More labels (25 December 2026): reason_more.py picks episodes through the training loader and writes a plan;
`chains --plan <json>` takes exactly those, and reason_modal.py runs it all on Modal. Two YAM arms: hints per arm,
the moves from yam_fk.py's gripper poses, "{left gripper}" and "{right gripper}" in the text (TWO_ARMS).

The key and the endpoint come from ~/.config/open-pi/elm_key and elm_base_url (or $OPI_LLM_KEY,
$OPI_LLM_BASE_URL) and are never printed, logged or written: error texts are scrubbed of both.

Needs numpy, pyarrow, Pillow and requests (the v2 training environment has all four). Run on the
box, CPU only, nice'd and pinned to two cores:
  nice -n 19 taskset -c 10,11 python reason_v2.py chains --source droid --n 5000
  nice -n 19 taskset -c 10,11 python reason_v2.py label --sources droid,fractal --run pilot --max-chains 50
"""
from __future__ import annotations

import argparse
import collections
import base64
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason_articulated as art  # noqa: E402
import reason_cloth as cloth  # noqa: E402
import reason_look as lk  # noqa: E402
import reason_ends as ends  # noqa: E402
import reason_format as rf  # noqa: E402
import reason_motion as rm  # noqa: E402
import reason_repair as rr  # noqa: E402
from common import atomic_write_json, data_root, write_parquet  # noqa: E402
from yam_fk import gripper_pose, rpy_matrix, turned  # noqa: E402

MODEL = "Qwen/Qwen3.5-397B-A17B-FP8"
MAX_TOKENS = 14000
TIMEOUT = 900
TRIES = 5
LONG_KEYFRAMES = 40              # a chain this long (or longer) gets up to three repair turns, not one:
LONG_TRIES = 4                   # on DROID, chains of 40+ keyframes failed 12 to 21% after one repair
WORKERS = 48
MIN_WORKERS = 32
MAX_WORKERS = 64
PAUSE_S, PAUSE_MAX_S = 900, 7200  # 8 failures in a row: a pause that doubles up to this
TIME_UP = "time limit"           # label --hours: stopped to be started again, not by a fault
CFG = Path("~/.config/open-pi").expanduser()
MOTION_S, LAST_GAP_S, AHEAD_S = 0.8, 0.6, 0.8
LATER_S = 1.6                    # how far a hint looks for the next motion when the arm rests over AHEAD_S (the action chunk's length)
HINTS = "none"                   # no coordinate hints on the v2 sets (module notes)

# Episodes to label per source, and the length window (seconds). DROID: a uniform draw; Fractal:
# round-robin over its instructions, since its 87k episodes repeat a few hundred templated tasks.
# The 2k Franka slice is long-horizon (the user's note, 23 December 2026): every Stanford Hydra
# episode (570, 41 to 125 s), 1,000 FMB multi-stage episodes (the pack keeps only those: 4,563 of
# them, 10 to 77 s, one per object and board) and 430 MolmoAct Household and Tabletop episodes, in
# proportion to the two sets (7,529 and 2,959 episodes). ArmnetBench: every packed episode (915, all
# successful; its failures are packed apart as armnetbench_fail). Source names are the store's.
# match (optional): a regex an episode's `set` column (or, where that is empty, its instruction) must
# contain.
SELECT = {
    "droid": dict(n=5000, min_s=4.0, max_s=40.0, by="random"),
    "fractal": dict(n=4000, min_s=3.0, max_s=40.0, by="instruction"),
    "hydra": dict(n=None, min_s=3.0, max_s=180.0, by="random"),
    "fmb": dict(n=1000, min_s=3.0, max_s=180.0, by="instruction"),
    "molmoact_household": dict(n=310, min_s=3.0, max_s=60.0, by="instruction"),
    "molmoact_tabletop": dict(n=120, min_s=3.0, max_s=60.0, by="instruction"),
    "armnetbench": dict(n=None, min_s=3.0, max_s=60.0, by="instruction"),
}
DEFAULT_SELECT = dict(n=1000, min_s=3.0, max_s=60.0, by="instruction")

# What the labeller is told about each robot (by meta/info.json's embodiment). moves: how the arm's
# motion is put into words ("eef": x, y, z, roll, pitch, yaw in the robot's base frame; "joint":
# SO-100 / SO-101 joint readings, in degrees: joint_min is the change that counts). open_at: the
# scaled gripper value from which it counts as open (SO-101 opens only as far as a task needs: 13.7 of
# 39 degrees for a ring, about 0.34; shut is about 1 degree). measured=False: the hint is the command
# alone (SO-101's jaws stop on objects at any opening, and follow the command within a row). jaws: the measured gripper opening is reliable enough to say that
# the jaws stopped part-way (DROID: 0 = shut, 1 = open; Fractal reads fully shut on a held can too).
# still: how far the arm may go over AHEAD_S and count as resting (pos in metres, rot in radians, joint in degrees), and the change
# of the measured opening over half of it that counts as moving jaws. Measured on 26 December: below these the two halves of a window go
# different ways as often as the same way (jitter), above them they agree. command: the gripper is told only open or shut, so jaws that
# move against the command are pushed, not moving by themselves.
_STILL = dict(pos=0.008, rot=0.05, jaw=0.05, command=True)
PROFILES = {
    "franka_droid": dict(
        robot="a Franka Panda arm with a two-finger gripper (the DROID dataset)",
        scene="recorded by many labs in homes, offices, kitchens and labs: tables, counters, sinks, shelves, "
              "drawers, beds, toys and household objects",
        camera="one fixed camera stands beside or in front of the robot, so the arm can enter the image from any side",
        moves="eef", jaws=True, still=_STILL),
    "google_fractal": dict(
        robot="a Google mobile manipulator, one arm with a two-finger gripper (the RT-1 Fractal dataset)",
        scene="office kitchens: counters, drawers of a cabinet, cans, bottles, fruit, chips bags, sponges, bowls",
        camera="the camera is on the robot's head and looks down at the counter from behind the arm",
        moves="eef", jaws=False, still=dict(_STILL, pos=0.005)),
    "franka_hydra": dict(
        robot="a Franka Panda arm with a two-finger gripper (the Stanford HYDRA dataset)",
        scene="a kitchen mock-up with long tasks of many steps: a Keurig coffee machine with mugs and coffee pods, "
              "a toaster oven with bread and plates, a sink area with dishes and a dish rack",
        camera="one fixed camera views the workspace", moves="eef", jaws=False, still=_STILL),
    "franka_fmb": dict(
        robot="a Franka Panda arm with a two-finger gripper (the Functional Manipulation Benchmark)",
        scene="a tabletop with a board that has shaped holes and coloured plastic pieces (round, square, star, arch, "
              "hexagon and other shapes); a piece is picked up, often put down and grasped again or turned to a "
              "new orientation, and then inserted into its hole in the board",
        camera="a fixed camera views the table from the side", moves="eef", jaws=False, still=_STILL),
    "franka_molmoact": dict(
        robot="a Franka arm with a two-finger gripper (the MolmoAct dataset)",
        scene="homes and tabletops: drawers, doors, boxes, pillows, dishwashers, towels, toys and household objects",
        camera="one fixed camera views the workspace", moves="eef", jaws=False, still=_STILL),
    "franka": dict(
        robot="a Franka Panda arm with a two-finger gripper",
        scene="tabletop manipulation",
        camera="one fixed camera views the workspace",
        moves="eef", jaws=False, still=_STILL),
    "so100": dict(
        robot="a small low-cost SO-100 or SO-101 arm with a two-finger gripper",
        scene="desks and tabletops with small objects",
        camera="one fixed camera views the desk",
        moves="joint", jaws=False, joint_min=4.0, open_at=0.15, measured=False, still=dict(joint=3.0, jaw=0.1)),
    "yam_bimanual": dict(
        robot="two YAM arms side by side, a left and a right one, each with a two-finger gripper (the ABC-130k and "
              "MolmoAct2-BimanualYAM datasets)",
        scene="a tabletop in front of both arms: clothes, boxes, bags, dishes, tools, toys and household objects",
        camera="one fixed camera above looks at the table, with the left arm on the left of the image and the right arm on the right",
        moves="two_arms", jaws=True, still=dict(pos=0.008, rot=0.08, jaw=0.1)),
}
SIDES = ("left", "right")
# What the request adds with --ask sensors (reason_ask.py makes it), by the robot's embodiment. temperature: 0.7 without it. grip: the gripper hint
# from the sensors' whole-episode reading (reason_sensors.Jaws), not from the command alone. timeline: when the jaws closed and opened, in the
# header. lift_note: a line after the jaws closed, until the arm has risen. wrist: the wrist view at task keyframes, where there is one. between: the
# main view halfway to the next keyframe. cycles: match the closings of the timeline to the objects, and no filler steps before the last one. arm_obs: the reply first says what each arm does at every task keyframe.
# drives: a line where the arm is still and the camera view changes, so that the base moves, and what goes with a robot that drives. push: a line where shut jaws hold nothing, so they can only push. start: a line where the arm is still at its starting pose. look: a short question before the labels (reason_look.py).
ASKS = {
    "so100": dict(grip=True, wrist=True, push=True, start=True, look="end"),
    "franka_droid": dict(temperature=0.25, timeline=True, lift_note=True),
    "google_fractal": dict(temperature=0.25, timeline=True, lift_note=True, drives=True),
    "yam_bimanual": dict(temperature=0.2, timeline=True, wrist=True, between=True, arm_obs=True, cycles=True, start=True),
}
SOURCE_ASKS = {"yam_molmoact": dict(look="alike")}           # its scenes have several plates, bowls or blocks


def ask_for(embodiment: str, ask: str = "sensors", source: str | None = None) -> dict | None:
    """The additions for a robot and a source, {} for one that has none of its own (the push rule only); None: the plain request."""
    if ask == "plain":
        return None
    return {**ASKS.get("so100" if embodiment.startswith("so10") else embodiment, {}), **SOURCE_ASKS.get(source, {})}


def profile_for(embodiment: str) -> dict:
    if embodiment in PROFILES:
        return PROFILES[embodiment]
    return PROFILES["so100"] if embodiment.startswith("so10") else PROFILES["franka"]


def out_root(root: Path | None = None) -> Path:
    return Path(root or data_root()) / "derived" / "reason-v2"


def store(source: str, root: Path | None = None) -> Path:
    return Path(root or data_root()) / "datasets" / "v2" / source


# ---------------------------------------------------------------- cadence and hints

def cadence(rate: float) -> tuple[int, int, int]:
    """(motion every, task every, last-frame gap) in rows for a store row rate (rows per second)."""
    m = max(1, round(MOTION_S * rate))
    return m, 2 * m, max(1, round(LAST_GAP_S * rate))


def keyframes(n: int, rate: float):
    """(task rows, motion rows) of an episode of n rows; as reason_format.keyframes on Bridge."""
    m, t, gap = cadence(rate)
    task = list(range(0, n, t))
    if n - 1 - task[-1] >= gap:
        task.append(n - 1)
    motion = sorted(set(range(0, n, m)) | set(task))
    return task, motion


def sid(row: int) -> str:
    return f"e1f{row:02d}"


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def eef_words(d: np.ndarray, grip_from: float, grip_to: float, move_min=0.015, rot_min=0.2) -> list[str]:
    """Words for an end-effector change d (dx, dy, dz in metres, droll, dpitch, dyaw in radians) in the
    robot's base frame (x forward, y left, z up), and the gripper command before and after."""
    w = []
    p = np.asarray(d[:3], float)
    big = np.abs(p).max()
    if big >= move_min:
        for k, (pos, neg) in enumerate((("forward", "backward"), ("left", "right"), ("up", "down"))):
            if abs(p[k]) >= max(move_min, 0.4 * big):
                w.append(pos if p[k] > 0 else neg)
    if abs(d[5]) >= rot_min:
        w.append("rotate counterclockwise" if d[5] > 0 else "rotate clockwise")
    if max(abs(d[3]), abs(d[4])) >= rot_min:
        w.append("tilt")
    if grip_from >= 0.5 > grip_to:
        w.append("close gripper")
    elif grip_from < 0.5 <= grip_to:
        w.append("open gripper")
    return w


JOINTS = ("shoulder pan", "shoulder lift", "elbow", "wrist flex", "wrist roll")


def joint_words(d: np.ndarray, grip_from: float, grip_to: float, min_change=0.08) -> list[str]:
    """Words for an SO-100 / SO-101 joint change (radians or the set's units, scaled by its spread)."""
    w = [f"{name} {'+' if d[k] > 0 else '-'}" for k, name in enumerate(JOINTS) if abs(d[k]) >= min_change]
    if grip_from >= 0.5 > grip_to:
        w.append("close gripper")
    elif grip_from < 0.5 <= grip_to:
        w.append("open gripper")
    return w


def jaw_words(opening: np.ndarray, cmd: np.ndarray, a: int, b: int, rate: float, still: dict | None) -> list[str]:
    """["close gripper"], ["open gripper"] or [] over the rows a ... b: the command changes there; or the measured jaws move, on their way
    after an earlier command; or that command is recent and they have not set off yet (Fractal's jaws follow by 1.3 s)."""
    g0, g1 = cmd[a - 1] if a > 0 else cmd[a], cmd[b - 1]      # the command in force at row a, and at row b
    if g0 >= 0.5 > g1:
        return ["close gripper"]
    if g0 < 0.5 <= g1:
        return ["open gripper"]
    if still is None:
        return []
    shut, change = g1 < 0.5, opening[b] - opening[a]
    if abs(change) >= still["jaw"] and (not still.get("command") or shut == (change < 0)):
        return ["close gripper" if change < 0 else "open gripper"]
    if still.get("command"):
        k = max(1, round(RECENT_S * rate))
        before, after = cmd[max(a - 1 - k, 0):a], cmd[a:a + k]
        end = a + (int(np.argmax((after < 0.5) != shut)) if ((after < 0.5) != shut).any() else len(after))
        to_go = opening[min(end, len(opening) - 1)] - opening[a]
        if ((before < 0.5) != shut).any() and abs(to_go) >= 2 * still["jaw"] and shut == (to_go < 0):
            return ["close gripper" if shut else "open gripper"]
    return []


def arm_moves(r: int, n: int, rate: float, change, say, jaws, still: dict | None) -> list[str]:
    """One arm's motion from row r of n over the next AHEAD_S seconds, in two halves, and (only when it rests over both) the first motion after
    them within LATER_S. change(a, b): its displacement; say(d, small): that in words, by the size a glance would see, or small = (the
    least position or joint change, the least rotation) that count; jaws(a, b): jaw_words. "slightly" marks a motion only the small sizes
    see. still None: the rule before 26 December, which said "stop" for all of these."""
    half = max(1, round(AHEAD_S * rate / 2))
    ends_ = [r] + [min(r + k * half, n - 1) for k in (1, 2)]
    spans = [(a, b) for a, b in zip(ends_, ends_[1:]) if b > a]
    size = lambda d: (np.abs(d[:3]).max(), np.abs(d[3:6]).max()) if "pos" in still else (np.abs(d[:5]).max(), 0.0)
    floor = None if still is None else (still["pos"], still["rot"]) if "pos" in still else (still["joint"], np.inf)

    def words(d, least=None):
        w = say(d, None)
        return w if w or still is None else [f"{', '.join(x)} slightly"] if (x := say(d, least or floor)) else []
    arm = [words(change(a, b)) for a, b in spans]
    if still is not None and spans and not all(arm):           # a half is small: does it have its share of a motion over the whole window?
        whole = size(change(spans[0][0], spans[-1][1]))
        arm = [w or words(change(a, b), [f / 2 if x >= f else np.inf for x, f in zip(whole, floor)]) for w, (a, b) in zip(arm, spans)]
    out = [", ".join(w + jaws(a, b)) or "stop" for w, (a, b) in zip(arm, spans)] + ["end"] * (len(spans) < 2)
    later = min(r + max(2 * half, round(LATER_S * rate)), n - 1)
    if still is not None and out == ["stop", "stop"] and later > ends_[2]:
        w = words(change(ends_[2], later)) + jaws(ends_[2], later)
        out += [", ".join(w)] * bool(w)
    return out


def moves_ahead(state: np.ndarray, action: np.ndarray, r: int, rate: float, kind: str,
                joint_min: float = 0.08, still: dict | None = None) -> list[str]:
    """The motion over the next AHEAD_S seconds in two halves, each a short phrase ("forward, down" /
    "down slightly, close gripper"); "stop" where nothing moves, "end" after the episode's last row (arm_moves). A turn is the rotation from
    one pose to the other about the base's axes; the rule before 26 December took the difference of roll, pitch and yaw, and near a vertical
    pitch (Fractal's is above 72 degrees in one row of ten) roll and yaw swing while the gripper hardly turns."""
    def change(a, b):
        d = state[b, :6] - state[a, :6]
        if kind == "eef":
            d[3:6] = _wrap(d[3:6]) if still is None else turned(rpy_matrix(state[a, 3:6]), rpy_matrix(state[b, 3:6]))
        return d

    def say(d, small):
        if kind == "eef":
            return eef_words(d, 0, 0, *(small or ()))
        return joint_words(d, 0, 0, small[0] if small else joint_min)
    return arm_moves(r, len(state), rate, change, say, lambda a, b: jaw_words(state[:, 6], action[:, 6], a, b, rate, still), still)


OPEN_JAWS = 0.8        # measured opening (1 = open) at or above which the jaws count as open
SHUT_JAWS = 0.6        # below this, with the command open, the jaws have not opened yet
RECENT_S = 1.5         # a close command this recent may not have reached the jaws yet
CLOSING = "closing (commanded to close; the jaws are still open in this frame)"
OPENING = "opening (commanded to open; the jaws are not open yet in this frame)"
PART_WAY = ", jaws stopped part-way (probably holding something)"


def gripper_command(action: np.ndarray, r: int) -> str:
    """The command in force at row r: "open" or "closed"."""
    return "open" if action[max(r - 1, 0), 6] >= 0.5 else "closed"


def gripper_text(state: np.ndarray, action: np.ndarray, r: int, rate: float, jaws: bool, measured: bool = True) -> str:
    """The gripper as this frame shows it, from the command in force and the measured jaw opening
    (slot 6 of the state, 1 = open, on every v2 set). The command leads the frames: after a close
    command Fractal's jaws shut about four rows (1.3 s) later and DROID's about two (0.4 s), and the
    measured opening tracks the images. So:
      "open"     commanded open and the jaws open: the gripper holds nothing;
      CLOSING    commanded closed within the last RECENT_S, the jaws still open in this frame;
      "closed"   commanded closed, the jaws closed or closing on something; on robots whose measured
                 opening is reliable for it (jaws=True, DROID) PART_WAY is added when they stopped
                 part-way (they hold something);
      OPENING    commanded open, the jaws not open yet: it is letting go.
    Nothing is said when the jaws shut fully: an empty grip and a thin or soft object (a handle, a
    chips bag, a cloth) both shut them, and the pilot's "holding nothing" note made the labeller call
    real grasps failed."""
    cmd = action[max(r - 1, 0), 6]
    if not measured:
        return "open" if cmd >= 0.5 else "closed"
    o = float(state[r, 6])
    if cmd >= 0.5:
        return OPENING if o < SHUT_JAWS else "open"
    recent = action[max(r - 1 - max(1, round(RECENT_S * rate)), 0):max(r - 1, 0), 6]
    if o >= OPEN_JAWS and (recent >= 0.5).any():
        return CLOSING
    s = "closed"
    held = r >= 2 and (action[max(r - 2, 0):r, 6] < 0.5).all()
    if jaws and held and 0.08 <= o <= 0.9:
        s += PART_WAY
    return s


def holds_nothing(gripper: str) -> bool:
    """The gripper field says the jaws are open in this frame, so nothing can be held (two arms: neither can)."""
    arms = arm_grippers(gripper)
    return all(holds_nothing(g) for g in arms.values()) if arms else gripper == "open" or gripper == CLOSING


def arm_grippers(gripper: str) -> dict:
    """{"left": ..., "right": ...} of a two-arm gripper field ("left: open | right: closed"), {} for one arm."""
    return dict(x.split(": ", 1) for x in gripper.split(" | ")) if gripper.startswith("left: ") else {}


PARTLY = "partly open (it may be around something)"
SHUTTING = "closing (the jaws are moving shut in this frame)"


def aperture_text(state: np.ndarray, action: np.ndarray, r: int) -> str:
    """gripper_text for the YAM arms, whose operators set the jaws to any opening (a third of the rows lie between
    a tenth and nine tenths), so "commanded below half" says little. Jaws that stand still wider than their
    command are stopped by an object: seen in every grasp of the pilot (measured 0.45, commanded 0)."""
    o, cmd = float(state[r, 6]), float(action[max(r - 1, 0), 6])
    steady = r > 0 and abs(o - float(state[r - 1, 6])) < 0.05
    if o <= 0.1:
        return OPENING if cmd >= 0.3 else "closed"
    if cmd <= o - 0.1:
        return "closed" + PART_WAY if steady else CLOSING if o >= OPEN_JAWS else SHUTTING
    if o >= OPEN_JAWS:
        return "open"
    return "opening (the jaws are moving open in this frame)" if cmd >= o + 0.1 else PARTLY


def two_arm_hints(state: np.ndarray, action: np.ndarray, rows, rate: float, still: dict | None = None) -> dict[int, tuple[str, str, list[str]]]:
    """{row: (gripper, gripper command, moves)} for two arms of seven slots each (joints in degrees, the gripper
    already 0 ... 1). The moves are those of each gripper in its own arm's base frame (yam_fk.py), in the same
    halves and words as moves_ahead's; a third entry names only the arms that rest over both halves and move after them."""
    n = len(state)
    arms = [(state[:, k:k + 7], action[:, k:k + 7], *gripper_pose(state[:, k:k + 6])) for k in (0, 7)]
    out = {}
    for r in rows:
        each = {}
        for side, (Z, A, p, R) in zip(SIDES, arms):
            def jaws(a, b):
                told, went = A[b - 1, 6] - A[max(a - 1, 0), 6], Z[b, 6] - Z[a, 6]
                by = told if abs(told) >= 0.3 else went if still is not None and abs(went) >= still["jaw"] else 0
                return ["close gripper" if by < 0 else "open gripper"] if by else []
            each[side] = arm_moves(r, n, rate, lambda a, b: np.r_[p[b] - p[a], turned(R[a], R[b])],
                                   lambda d, small: eef_words(d, 0, 0, *(small or ())), jaws, still)
        moves = []
        for k in range(3):
            got = {side: m[k] for side, m in each.items() if k < len(m)}
            if got:
                moves.append("end" if set(got.values()) == {"end"} else "; ".join(f"{side} arm: {w}" for side, w in got.items()))
        out[r] = (" | ".join(f"{side}: {aperture_text(S, A, r)}" for side, (S, A, _, _) in zip(SIDES, arms)),
                  " | ".join(f"{side}: {gripper_command(A, r)}" for side, (_, A, _, _) in zip(SIDES, arms)), moves)
    return out


# The instruction's parts: an action verb after "and", "then", "after that", ... or a semicolon.
VERBS = ("pick|put|place|move|take|remove|open|close|shut|push|pull|turn|rotate|pour|cover|uncover|fold|unfold|"
         "wipe|stack|unstack|insert|drop|lift|slide|flip|hang|press|set|knock|grab|bring|return|throw|toss|plug|"
         "unplug|transfer|empty|fill|clean|sweep|hand|carry|store|scoop|stir|release|position|drag|straighten|"
         "arrange|reposition|tidy|sort|stand|lay|load|unload|swap|switch|twist|spread|hold|use|go|get")
_PART = re.compile(rf"(?:,\s*|\s+)(?:and\s+then|and|then|after\s+that|next|finally)\s+(?:then\s+)?(?:{VERBS})\b|;", re.I)


def instruction_parts(text: str) -> int:
    """How many actions in sequence the instruction names (1 for "put the cup in the sink", 2 for
    "pick up the cup and put it in the sink" or "move the hanger, then cover it")."""
    return 1 + len(_PART.findall(str(text or "")))


# ---------------------------------------------------------------- picking episodes

def gripper_scales(src: Path) -> dict:
    """{stats key: ((state lo, hi) or None, (action lo, hi) or None)}: the 1st and 99th percentiles of the
    gripper slot (6) from meta/stats.json, for the slots the set marks "minmax". The packs keep the
    gripper in the robot's own units (Stanford Hydra: metres, 0 to 0.081; ArmnetBench: degrees, 0.5 to
    39), and the hints need 0 = closed and 1 = open, as DROID and Fractal already have (their percentiles
    are 0 and 1, so the scaling changes nothing there). Larger is open on every v2 set (sources.
    GRIPPER_LOW_OPEN_OWNERS is empty)."""
    p = src / "meta" / "stats.json"
    if not p.exists():
        return {}
    st = json.load(open(p))
    out = {}
    for key, v in st.get("keys", {}).items():
        pair = []
        for field, mode in (("state", st.get("gripper_state")), ("action", st.get("gripper_action"))):
            q = v.get(field) or {}
            ok = mode == "minmax" and "p01" in q and all(q["p99"][g] - q["p01"][g] > 1e-6 for g in range(6, len(q["p01"]), 7))
            two = ok and len(q["p01"]) == 14           # one (lo, hi) for one arm, two of them for two
            lo, hi = (([float(q[k][6]), float(q[k][13])] if two else float(q[k][6])) if ok else None for k in ("p01", "p99"))
            pair.append((lo, hi) if ok else None)
        out[key] = tuple(pair)
    return out


def scale_gripper(S: np.ndarray, A: np.ndarray, scales) -> None:
    """Map the gripper slot of state S and action A (in place) to 0 = closed, 1 = open."""
    for M, sc in zip((S, A), scales or (None, None)):
        if sc:
            slots = slice(6, None, 7) if isinstance(sc[0], list) else 6
            M[:, slots] = (M[:, slots] - np.asarray(sc[0])) / (np.asarray(sc[1]) - np.asarray(sc[0]))


def scaled(S: np.ndarray, A: np.ndarray, prof: dict, scales, low_open: bool) -> tuple[np.ndarray, np.ndarray]:
    """Copies of an episode's state and action with the gripper as the hints need it: 0 = shut, 0.5 = where it counts as open. low_open: a
    community set whose value falls as the jaws open."""
    S, A = S.astype(np.float64), A.astype(np.float64)
    scale_gripper(S, A, scales)
    for M in (S, A):
        if low_open:
            M[:, 6] = 1 - M[:, 6]
        if prof.get("open_at"):              # so that 0.5 means "open" on this robot too
            M[:, 6] *= 0.5 / prof["open_at"]
    return S, A


def move_hints(S: np.ndarray, A: np.ndarray, rows, rate: float, prof: dict, old: bool = False) -> dict[int, list[str]]:
    """{row: its motion hint} of a scaled episode. old: by the rule before 26 December."""
    still = None if old else prof["still"]
    if still and prof.get("open_at"):
        still = dict(still, jaw=still["jaw"] * 0.5 / prof["open_at"])
    if prof["moves"] == "two_arms":
        return {r: h[2] for r, h in two_arm_hints(S, A, rows, rate, still).items()}
    return {r: moves_ahead(S, A, r, rate, prof["moves"], prof.get("joint_min", 0.08), still) for r in rows}


def true_turns(S: np.ndarray, rows, rate: float, prof: dict) -> dict[int, dict]:
    """{row: {side ("" for one arm): [the turns of the gripper in the hint's first half, in its second]}}, as eef_words names them, of every turn
    from still["rot"] on in the half; one that only the whole window reaches counts for both. A hint itself names a turn beside a fast move only from 0.2 rad. {} for a robot whose
    hints name joints."""
    if prof["moves"] == "joint":
        return {}
    R = {side: gripper_pose(S[:, k:k + 6])[1] for side, k in zip(SIDES, (0, 7))} if prof["moves"] == "two_arms" else {"": np.array([rpy_matrix(x) for x in S[:, 3:6]])}
    half, out = max(1, round(AHEAD_S * rate / 2)), {}
    for r in rows:
        a, b, c = (min(r + k * half, len(S) - 1) for k in range(3))
        words = lambda M, i, j: set(eef_words(np.r_[0, 0, 0, turned(M[i], M[j])], 0, 0, rot_min=prof["still"]["rot"]))
        got = {side: (words(M, a, b), words(M, b, c), words(M, a, c)) for side, M in R.items()}
        out[r] = {side: [x | (both - x - y), y | (both - x - y)] for side, (x, y, both) in got.items()}
    return out


def norm_instr(t: str) -> str:
    return " ".join(str(t or "").lower().replace(".", " ").split())


def pick_episodes(et: list[dict], sel: dict, seed: int) -> list[dict]:
    """The episodes to label, in labelling order (the first k of the list are the first k chains)."""
    ok = [e for e in et if e.get("instruction") and norm_instr(e["instruction"])
          and sel["min_s"] <= (e["n_rows"] - 1) / (e["fps"] / e["step"]) <= sel["max_s"]]
    if sel.get("match"):
        m = re.compile(sel["match"], re.I)
        ok = [e for e in ok if m.search(e.get("set") or e["instruction"])]
    n = len(ok) if sel.get("n") is None else sel["n"]
    rng = random.Random(seed)
    rng.shuffle(ok)
    if sel["by"] == "random":
        return ok[:n]
    groups = collections.OrderedDict()
    for e in ok:
        groups.setdefault(norm_instr(e["instruction"]), []).append(e)
    keys = list(groups)
    out, k = [], 0
    while len(out) < n and any(groups.values()):
        g = groups[keys[k % len(keys)]]
        if g:
            out.append(g.pop())
        k += 1
    return out


def step_notes(e: dict, rows) -> dict[int, str]:
    """{row: the step an annotator of the dataset marked there} from episodes.parquet's subtask_rows (yam_abc)."""
    at, names = e.get("subtask_rows") or [], e.get("subtasks") or []
    out = {}
    for r in rows:
        k = int(np.searchsorted(at, r, side="right")) - 1
        if k >= 0 and names[k].strip():
            out[r] = names[k].strip().rstrip(".")
    return out


def cmd_chains(args):
    src = store(args.source, args.root)
    info = json.load(open(src / "meta" / "info.json"))
    scales = gripper_scales(src)
    prof = profile_for(info["embodiment"])
    et = pq.read_table(src / "meta" / "episodes.parquet").to_pylist()
    sel = dict(SELECT.get(args.source, DEFAULT_SELECT))
    if args.n:
        sel["n"] = args.n
    low_open, plan = set(), json.load(open(args.plan)) if getattr(args, "plan", None) else None
    if plan is None:
        eps = pick_episodes(et, sel, args.seed)
    else:                                    # reason_more.py's pick, with the texts the loader shows
        by = {e["episode"]: e for e in et}
        eps = [dict(by[x["episode"]], instruction=x["instructions"][0], instructions=x["instructions"]) for x in plan["episodes"]]
        sel, low_open = plan["select"], {k for k in plan.get("gripper_low_open", []) if rm.gripper_low_open(k)}   # one from before 26 Dec names psg777's
    order = {e["episode"]: k for k, e in enumerate(eps)}
    d, old, have = out_root(args.root) / args.source, None, set()
    if plan and plan.get("adds") and (d / "keyframes.parquet").exists():        # runs were asked with these keyframes: they stay as they are, before the new ones
        rm.need_rule(sys.modules[__name__], args.root, args.source)
        old = pq.read_table(d / "keyframes.parquet")
        was = {r["episode_index"]: (r["order"], r["instruction"]) for r in old.select(["episode_index", "order", "instruction"]).to_pylist()}
        if was != {e["episode"]: (k, e["instruction"]) for k, e in enumerate(eps[:len(was)])}:
            raise SystemExit(f"{args.source}: the plan does not begin with the chains that are there: nothing written")
        have = set(was)
        if len(have) == len(eps):
            print(f"{args.source}: no chain to add to the {len(have):,} there", flush=True)
            return
    by_shard = collections.defaultdict(list)
    for e in eps:
        if e["episode"] not in have:
            by_shard[e["shard"]].append(e["episode"])
    rows = []
    t0 = time.time()
    for n_done, shard in enumerate(sorted(by_shard)):
        t = pq.read_table(src / "data" / f"shard-{shard:04d}.parquet",
                          columns=["episode", "row", "state", "action", "jpeg_offset", "jpeg_size"])
        t = t.filter(pc.is_in(t["episode"], pa.array(by_shard[shard], pa.int32()))).sort_by(
            [("episode", "ascending"), ("row", "ascending")])
        ep_col = t["episode"].to_numpy()
        st = t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        ac = t["action"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        off, size = t["jpeg_offset"].to_numpy(), t["jpeg_size"].to_numpy()
        meta = {e["episode"]: e for e in eps if e["shard"] == shard}
        for ep in by_shard[shard]:
            idx = np.flatnonzero(ep_col == ep)
            e = meta[ep]
            rate = e["fps"] / e["step"]
            S, A = scaled(st[idx], ac[idx], prof, scales.get(e.get("stats_key") or args.source), e.get("stats_key") in low_open)
            task, motion = keyframes(len(idx), rate)
            tset, two = set(task), prof["moves"] == "two_arms"
            moves = move_hints(S, A, motion, rate, prof)
            hint = two_arm_hints(S, A, motion, rate) if two else {
                r: (gripper_text(S, A, r, rate, prof["jaws"], prof.get("measured", True)), gripper_command(A, r)) for r in motion}
            notes = step_notes(e, motion)
            for r in motion:
                rows.append(dict(
                    chain_id=f"{args.source}-{ep}", chain_len=1, position=0, order=order[ep], source=args.source,
                    robot=e["tag"], embodiment=info["embodiment"], episode_index=int(ep), split=e["split"],
                    frame=int(r), step_id=sid(r), is_task=r in tset, length=int(len(idx)), rate=float(rate),
                    instruction=e["instruction"], instructions=list(e.get("instructions") or [e["instruction"]]),
                    shard=int(shard), image_offset=int(off[idx[r]]), image_size=int(size[idx[r]]),
                    gripper=hint[r][0], gripper_cmd=hint[r][1], moves=moves[r], note=notes.get(r), hints=HINTS))
        if n_done % 20 == 0:
            print(f"   shard {n_done + 1}/{len(by_shard)}, {len(rows):,} keyframes, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["order"], r["frame"]))
    t, grown = pa.Table.from_pylist(rows), []
    if old is not None:
        t = pa.concat_tables([old, t], promote_options="permissive")
        grown = [*json.load(open(d / "chains.json")).get("grown_from", []), hashlib.sha1((d / "keyframes.parquet").read_bytes()).hexdigest()]
    chains = [dict(chain_id=f"{args.source}-{e['episode']}", order=k, episode_index=e["episode"],
                   instruction=e["instruction"], n_rows=e["n_rows"], split=e["split"]) for k, e in enumerate(eps)]
    write_parquet(pa.Table.from_pylist(chains), d / "chains.parquet")
    n_task = sum(t["is_task"].to_pylist())
    atomic_write_json(d / "chains.json", dict(
        source=args.source, embodiment=info["embodiment"], robot=eps[0]["tag"] if eps else None, select=sel,
        seed=args.seed, move_rule=rm.RULE, chains=len(chains), keyframes=len(t), task_steps=n_task, hints=HINTS, **({"grown_from": list(dict.fromkeys(grown))} if grown else {}),
        distinct_instructions=len({norm_instr(e["instruction"]) for e in eps}),
        mean_seconds=round(float(np.mean([(e["n_rows"] - 1) / (e["fps"] / e["step"]) for e in eps])), 2) if eps else 0,
        cadence_rows=dict(zip(("motion", "task", "last_gap"), cadence(eps[0]["fps"] / eps[0]["step"]))) if eps else None))
    write_parquet(t, d / "keyframes.parquet")            # last: the chains that are there are known by this file
    print(f"{args.source}: {len(chains):,} chains, {len(t):,} keyframes ({n_task:,} task steps) -> {d}" + (f"; {len(have):,} of them were there" if have else ""), flush=True)


# ---------------------------------------------------------------- the request

RULES = """You write reasoning labels for a robot dataset that teaches a small vision-language-action model to think before it acts.

THE DATA. {robot}, {scene}; {camera}. You get the keyframes of one episode with its instruction (some episodes have several phrasings of the same instruction, written by different people). Each keyframe comes with hints computed from the robot's own joint readings: the gripper as this frame shows it (open, closing, closed or opening){jaws}, and how the arm moves over the next second. There are no object positions in the hints. Trust the images first, then the hints. Instructions can be wrong or vague.

THE FORMAT copies pi-1 (Physical Intelligence, 2026), section 3.5, "Multi-level embodied reasoning". In its words:
- Memory: "a plan section, in which the model keeps track of open and completed subtasks", and "a textual object memory, which lists task-relevant objects and summaries of their task-relevant state (e.g., fridge: both doors closed)". The model is conditioned "on the last inference's memory outputs" and trained "to predict an updated memory and plan, discarding any information that is no longer task relevant".
- Task-level reasoning: "It first describes the scene in terms of the task: where each relevant object is, what state it is in, and what each gripper holds. It then checks whether the most recent subtask was carried out and whether the active plan step is complete, citing visual evidence for each judgment. It also corrects the memory and plan wherever they disagree with the observation. Finally, it picks the next subtask after checking its preconditions, such as whether the target object is within reach and a gripper is free, and commits to it as a short language command."
- Motion-level reasoning: "it first describes the task-relevant state of the manipulated objects and their spatial and contact relations to the robot. It then states the goal for the next few seconds as a desired change in that state. Finally, it describes the motion of each hand" that achieves this goal.
- Effort: the model "predicts a reasoning-effort token that switches between fast, low-reasoning steps and slower, high-reasoning steps".
Our robot has one arm and one gripper; ignore any base or torso.

RULES FOR ALL TEXT
1. Never write a number or a coordinate anywhere, not even as a digit. Refer to an object only as {{name}}, with braces, using a name from your "objects" list, and to the gripper as {{gripper}}. Use braces in "think" and "motion" for every object you mention. Never use braces in "subtask", "memory" or "chain_task".
2. "objects": the task-relevant objects of the episode, lower case, 1 to 4 words each, each name once: the objects the instruction acts on and the places they go, plus any object the robot touches or must avoid. Name only objects you can see in the frames, with a short plain name a person would use ("red cup", "top drawer", "blue towel"). Never invent an object the frames do not show. Never list the robot, the arm, the gripper, the table, the counter, the floor or a wall.
3. Write each step as the robot at that moment: use what the frames up to that keyframe show and that keyframe's hints. "think" describes the current frame. Never mention what happens later, except that a motion step's goal and gripper motion describe the next one to two seconds, which the move hints give you.
4. Places: in "think", say where things are in the image (left, right, top, bottom, near the camera, far from it) or relative to other objects. Motion directions: in "motion", describe the gripper's motion with the words of the "move" hints, which are exact and computed from the robot's joint readings in the robot's own frame{frame}. The camera may show these mirrored or turned; copy the hint's direction words, not what the image seems to show. Write "hold still" only for a part of the hint that says "stop": "stop / then down" is "hold still, then move down". When any part of the hint moves the arm or the gripper, "hold still" alone is wrong. "slightly" is a slow, small, careful motion, and "close gripper" or "open gripper" may mean that the fingers are still on their way: say both. When every part says "stop", the robot waits, so the goal is a wait too ("wait above the cup", "keep the cup steady"), never an act such as "close the fingers" or "lift it". Never write "stop" or "end".
5. Gripper: the gripper hint says what this frame shows. "open": the jaws are open and hold nothing. "closing": the robot was just told to close, but the jaws are still open in this frame, so they hold nothing yet. "closed": the jaws are shut or shutting on something. "opening": the robot was just told to open and is letting go. "think" must agree with the hint: on an "open" or "closing" keyframe never write that the gripper holds, grasps or carries an object, even when the move hint says "close gripper" (that close comes after this frame); say the fingers are around, above or beside it. A closed gripper holds an object only when the frame shows the object between the fingers or lifted with them. When the hint says the jaws stopped part-way, the gripper probably holds something. A closed gripper without that note may be empty, may pinch something thin or soft (a handle, a bag, a cloth, a cable) or may push with closed fingers: look at the frame. A closed, empty gripper is often used on purpose to push or press (drawers, doors, buttons, switches, lids).
6. These episodes are demonstrations that the people who recorded them marked successful, so most steps work. The operator may adjust the gripper or grasp again; call a step failed only when the frames clearly show it (the object did not move, slipped or fell), never from the gripper hint alone. Never search for or "locate" an object that is in view. Never write a question: state the most likely reading of the frames.
7. Plain words, short sentences, present tense, no filler. Write every field in English. Write a name that holds digits in words ("seven up can", not the digit).
8. Every subtask uses the first open plan step's own object or verb words ("press the switch to turn on the light", not "touch the switch", for "turn on the light").
9. The end: only the episode's LAST task step may say that the task is over, and only if its frame shows the goal reached. On every earlier step the robot still has something to do, even when the object is already in place: let go of it, move clear of it, check that it stays. There, keep the last plan step false in "done", give a subtask that belongs to that step ("let go of the cup", "move the gripper clear of the cup"), and never write in any field that the task, the plan or every step is done, complete, finished or reached, that nothing is left to do, or that the robot stops. Say what the frame shows and what the robot does next ("The {{cup}} stands on the {{shelf}}; let go and move clear of it."). A robot that reads "task complete" too early stops moving.

TASK STEPS (one per task-step id)
- "effort": "high" at the episode's first step, when the subtask changes, and after anything unexpected (a missed grasp, a slip, an object knocked over). Otherwise "low".
- "think": with high effort, two to four sentences, at most 70 words: (a) where the task-relevant objects are and what the gripper holds; (b) whether the last subtask worked, citing what the image shows ("the {{cup}} sits between the fingers, clear of the {{shelf}}"); (c) the preconditions of the next subtask (within reach, gripper free or holding the right object); (d) the choice. With low effort, one sentence of at most 20 words that confirms the ongoing subtask goes on ("{{gripper}} still carries the {{cup}} toward the {{sink}}; keep going.").
- "subtask": a short command, lower case, at most 12 words ("grasp the cup on the shelf"). It carries out the first open plan step: the step itself or a finer piece of it (reach, grasp, lift, carry, place, release, push, pull, open, close, fold, wipe, turn). It must share an object or verb with that step. Write exactly "done" only at the episode's last task step, and only when every plan step is done there (rule 9).
- "memory": the memory after this step's check. The subtask is the command the robot carries out next.
  - "event": one sentence of at most 20 words on what happened since the previous task step ("Picked up the cup from the shelf."). At the first step, say what the scene shows at the start.
  - "done": one true or false per plan step, in plan order. The steps are done in order: mark a step true only when the image shows its goal reached and every earlier step is already true, and never set a step back to false. The last plan step becomes true only at the episode's last task step (rule 9). If a step visibly fails, leave it false.
  - "objects": at most 6 lines, one per task-relevant object, each state at most 10 words: where it is, held or not, open or closed, folded or flat. Use only names from the "objects" list, never the gripper. Drop an object once it no longer matters.

MOTION STEPS (one per motion-step id)
- "motion": three short parts, at most 45 words in all: (a) the state of the manipulated object and its contact with the gripper ("the {{cup}} stands on the {{shelf}}; the open {{gripper}} is just above it, no contact yet"); (b) the goal for the next one to two seconds as a change in that state ("get the fingers around the handle"); (c) the gripper's motion, from the move hints ("move down and slightly left, then close gripper").

THE EPISODE
- "instruction_matches_video": false if the instruction plainly describes something the video does not show (another object, another place, or a question rather than a task).
- "task_done_at_end": true if the last keyframe shows the instruction's goal reached.
- "plan": the task's steps in the order the video does them (which may differ from the instruction's order), each a short clean command of at most 15 words, plain and correctly spelled, in English, no numbers, that names its object (never "it", "them" or "there"). Give one step per part of the task. Two to five steps when it has more than one part: several actions in sequence ("pick up the marker and put it in the cup" -> "pick up the marker", "put the marker in the cup"; "move the hanger to the right, then cover the hanger with the blanket" -> "move the hanger to the right", "cover the hanger with the blanket"; "open the bin and drop the can into it" -> two steps), or several objects handled one after another (two cups put in the sink one by one -> one step per cup). Exactly one step for a truly single-step task, one action on one object ("put the marker in the cup", "open the top drawer", "knock the can over", "move the orange near the sponge"): its reach, grasp, lift, carry and release are subtasks, not plan steps, so never add a "pick up" step before it. If the instruction does not match the video, plan what the robot does instead.
- "chain_task": the whole task as one command, the steps joined by "then" when there are several (at most 60 words).

EXAMPLE (the shape only, not its content) for the instruction "pick up the marker and put it in the cup", which names two actions and so gets two plan steps; "put the marker in the cup" would get the single step "put the marker in the cup"
{example}

THE REPLY is the JSON object only (no code fence, no text before or after it), written compactly on one line without indentation, with exactly the task-step ids and motion-step ids listed at the end of the request, in that order. It follows this JSON schema:
"""

EXAMPLE = {
    "chain_task": "pick up the marker, then put the marker in the cup",
    "plan": ["pick up the marker", "put the marker in the cup"], "objects": ["marker", "cup"],
    "episodes": [{"episode": 1, "instruction_matches_video": True, "task_done_at_end": True}],
    "task_steps": [
        {"id": "e1f00", "effort": "high",
         "think": "The {marker} lies on the table in front of the robot and the {cup} stands to its right. The open {gripper} holds nothing, and the {marker} is within reach. Reach for the {marker} first.",
         "subtask": "reach for the marker",
         "memory": {"event": "A marker lies on the table and a cup stands to its right.", "done": [False, False],
                    "objects": [{"name": "marker", "state": "on the table"}, {"name": "cup", "state": "upright, empty"}]}},
        {"id": "e1f08", "effort": "high",
         "think": "The open {gripper} is just above the {marker}, so the reach worked. The fingers are empty and on both sides of it. Grasp it now.",
         "subtask": "grasp the marker",
         "memory": {"event": "Reached the marker.", "done": [False, False],
                    "objects": [{"name": "marker", "state": "on the table, between the open fingers"}, {"name": "cup", "state": "upright, empty"}]}},
        {"id": "e1f16", "effort": "high",
         "think": "The {marker} is between the closed fingers and lifted off the table, so the pick-up is done. The {cup} is still upright and empty. Carry the {marker} over the {cup} and drop it in.",
         "subtask": "put the marker in the cup",
         "memory": {"event": "Picked up the marker.", "done": [True, False],
                    "objects": [{"name": "marker", "state": "held above the table"}, {"name": "cup", "state": "upright, empty"}]}},
        {"id": "e1f24", "effort": "low", "think": "The {gripper} still carries the {marker} toward the {cup}; keep going.",
         "subtask": "put the marker in the cup",
         "memory": {"event": "Carried the marker toward the cup.", "done": [True, False],
                    "objects": [{"name": "marker", "state": "held near the cup"}, {"name": "cup", "state": "upright, empty"}]}},
        {"id": "e1f30", "effort": "high",
         "think": "The {marker} stands inside the {cup} and the open {gripper} is above it, so the task is done.",
         "subtask": "done",
         "memory": {"event": "Put the marker in the cup.", "done": [True, True],
                    "objects": [{"name": "marker", "state": "in the cup"}, {"name": "cup", "state": "holds the marker"}]}}],
    "motion_steps": [
        {"id": "e1f00", "motion": "The {marker} lies on the table; the open {gripper} is high above it, no contact. Goal: bring the fingers to the marker. Move forward and down."},
        {"id": "e1f04", "motion": "The open {gripper} nears the {marker}, no contact yet. Goal: fingers on both sides of it. Move down."},
        {"id": "e1f08", "motion": "The open {gripper} surrounds the {marker}. Goal: hold it. Close gripper."},
        {"id": "e1f12", "motion": "The {marker} is held in the closed {gripper}. Goal: lift it clear of the table. Move up."},
        {"id": "e1f16", "motion": "The held {marker} is above the table. Goal: bring it over the {cup}. Move right and up."},
        {"id": "e1f20", "motion": "The held {marker} moves toward the {cup}. Goal: reach the cup's opening. Move right."},
        {"id": "e1f24", "motion": "The held {marker} is over the {cup}. Goal: let it drop in. Move down, then open gripper."},
        {"id": "e1f28", "motion": "The {marker} rests in the {cup}; the {gripper} opens. Goal: clear the cup. Move up."},
        {"id": "e1f30", "motion": "The {marker} rests in the {cup}; the open {gripper} no longer touches it. Goal: stay clear. Hold still."}],
}


# The two-arm version of RULES: (text of the one-arm rules, its replacement). Every one must be found.
TWO_ARMS = (
    ("Our robot has one arm and one gripper; ignore any base or torso.",
     "Our robot has two arms, left and right, with one gripper each; ignore any base or torso."),
    ("and to the gripper as {{gripper}}.", "and to the grippers only as {{left gripper}} and {{right gripper}}, never as {{gripper}}."),
    ("Never list the robot, the arm, the gripper,", "Never list the robot, an arm, a gripper,"),
    ("describe the gripper's motion with the words of the \"move\" hints", "describe each gripper's motion with the words of the \"move\" hints for its arm"),
    ("When every part says \"stop\", the robot waits",
     "This goes for each arm on its own. Say in a few words what each arm does; an arm whose every part is \"stop\" needs only \"the right arm holds still\". When both arms only have \"stop\", the robot waits"),
    ("5. Gripper: the gripper hint says what this frame shows.", "5. Grippers: the gripper hint says for each gripper, left and right, what this frame shows. \"partly open\": the jaws stand at an opening between shut and wide; look at the frame to see whether something is between them. Read the rest of this rule for each gripper on its own, and never mix up left and right. \"motion\" must agree with the hints too: never say a gripper holds something where its hint is \"open\"."),
    ("and what the gripper holds; (b)", "and what each gripper holds; (b)"),
    ("(within reach, gripper free or holding the right object)", "(within reach, a gripper free or holding the right object)"),
    ("\"{{gripper}} still carries the {{cup}} toward the {{sink}}; keep going.\"", "\"{{right gripper}} still carries the {{cup}} toward the {{sink}}; keep going.\""),
    ("never the gripper. Drop an object", "never a gripper. Drop an object"),
    ("the open {{gripper}} is just above it, no contact yet", "the open {{right gripper}} is just above it, no contact yet"),
    ("(c) the gripper's motion, from the move hints (\"move down and slightly left, then close gripper\").",
     "(c) each gripper's motion, from the move hints (\"right arm moves down and slightly left, then closes; left arm holds still\")."),
)
NOTE_RULE = ("\n10. Some keyframes carry the step an annotator marked there (\"annotated step\"). Use it to follow the task and to order the "
             "plan; it may begin or end a second early or late, and the image decides. The plan still has at most five steps: put repeated "
             "steps into one (\"put the chess pieces on the board\"), and leave out \"adjust\" and \"reset\" steps.")


# With the sensors' additions the plan may be longer (plan_most): (text of the rules, its replacement)
SENSOR_PLAN = (("Give one step per part of the task. Two to five steps when it has more than one part:", "Give one step per part of the task. Two steps or more (at most the number in the request) when it has more than one part:"),
               ("The plan still has at most five steps: put repeated steps into one (\"put the chess pieces on the board\"), and leave out", "The plan still has at most the number of steps in the request: leave out"))


def two_arm_example() -> dict:
    """EXAMPLE done by the right arm while the left one holds still."""
    y = json.loads(json.dumps(EXAMPLE).replace("{gripper}", "{right gripper}"))
    for m in y["motion_steps"]:
        a, b = m["motion"].rsplit(". ", 1)
        m["motion"] = f"{a}. Right arm: {b[0].lower() + b[1:].rstrip('.')}. Left arm holds still."
    return y


PUSH_RULE = (" For push, slide and press tasks nothing is grasped: say that the gripper pushes, slides or presses with closed or open fingers, never "
             "that it holds the object.")
TIMELINE_RULE = ("Where the request begins with a gripper timeline, the robot's sensors measured it over the whole episode: when the jaws close, whether something "
                 "stopped them, and when they open. It is exact. Nothing is grasped, lifted or carried before the jaws have closed on it, and nothing is "
                 "released, dropped or placed before they open again: at each keyframe say only what is true by then, and nothing of a later closing or opening.")
LIFT_RULE = "Where a keyframe says that the arm has not moved up yet, nothing is off its place there: do not say that the object is lifted, raised or carried."
UNHELD_RULE = ("Where a keyframe has a \"jaws\" line, the sensors show that the shut jaws hold nothing there: never say that an object is held, grasped, gripped, lifted or carried. If the "
               "object moves there, the closed gripper pushes, presses, slides or turns it: say that, and use such a verb in the plan and the subtask too. Only a tool that the first picture "
               "already shows in the jaws is held.")
WRIST_RULE = ("After the main picture, a task keyframe can have {two}. Use it to see what is between or under the "
              "fingers; places (left, right, near the camera) are those of the main picture.")
DRIVES_RULE = ("This robot also drives. Where a keyframe has a \"base\" line, the arm stands still and the robot itself moves: say that it drives, or that it backs away, not that the arm moves. "
               "A door that the robot pushes is closed only where the picture shows it shut in its frame: while a gap or the inside of an open door is in view, it is still open, however long the push has gone on. "
               "A held object is \"in\", \"inside\" or \"on\" its place, or touches it, only from the keyframe where it is down there; before that it is held above it, and the place holds nothing yet. "
               "The gripper is \"above\", \"around\" or \"beside\" an object, or has it between its fingers, only where the picture shows the hand right there: while it is still off to the side, it is on its way. "
               "While the gripper hint says \"opening\", the object is still being let go: say that the gripper is opening, not that it has released the object or no longer holds it. "
               "After a release, do not say that the gripper is clear while its fingers still surround the object: say that it is open and holds nothing, or has let go of the object and is still around it, not \"released\" or \"no longer touches\".")
BASE = "the arm is still and the camera view changes until the next keyframe: the robot drives"
BETWEEN_RULE = ("Between two keyframes there is a picture of the main camera halfway, with no id: use it to follow which object is taken, moved and let go, and "
                "write nothing for it.")
OBS_RULE = ("\"arm_obs\" comes first in the reply, one entry per task-step id: in at most 12 words each, what the left and the right gripper visibly do in that "
            "frame (\"open above the red cup\", \"shut on the shirt's collar\", \"open and idle\"), from the pictures and that keyframe's gripper hint, with no guess "
            "about the task. Tell objects of the same kind apart (\"the marker nearest the box\"). Then write the plan and every step so that they agree with these "
            "entries: a plan step is done only when they show its last move, and each of several like objects gets its own move.")
CYCLE_RULE = ("Before you write the task steps, go through the gripper timeline and count each arm's cycles: a cycle is one closing of its jaws up to their next "
              "opening. Match every cycle to the object it moves, from that arm's wrist view and the main picture where its jaws are shut, and to one move of the "
              "plan. A cycle can also be a missed grasp or a new hold on the same object: say so only where the pictures show it. Each cycle is worked on in the "
              "task steps at its own keyframes, in order. While a later cycle is still to come, the task goes on: never write a subtask such as \"check\", "
              "\"adjust\", \"verify\" or \"wait\" to fill a step, but the reach, grasp, move or release that the arms do next. Do not write about cycles or "
              "their number in the reply.")
WORDS_RULE = "Never write about the request itself: no \"hint\", \"keyframe\", \"sensor\", \"timeline\" or \"prompt\" in any field, no frame numbers, and no Chinese."


START_RULE = ("Do not say reached, above, around or between the fingers while the arm is still at its starting pose. Where a keyframe says that an arm is still there, it has not come nearer to "
              "anything: say that it rests at its start or is about to move, and in the memory leave each object where it lies.")
PLAN_RULE = ("The plan has one object or one container per step, up to the number of steps that the request gives for this episode. Only where an episode has more objects than that may a step name two "
             "of them, and it becomes true only when both are in their place, never when the first one is picked up or placed. The same goes for every step that puts something somewhere: it is "
             "true once the object is let go there, not while it is held. A step that only picks something up (\"pick up the cup\") becomes true at the first task step where the object is held or lifted "
             "off its place: never while the gripper still goes there or closes, and no later than that, unless it is the plan's last step (rule 9). Where the steps are many, sum up like ones in \"chain_task\" to keep to its words.")
EMPTY_RULE = ("Never call an object or a surface \"empty\": a box, bowl, plate, bin, drawer, shelf, counter or table often has other things in or on it that are hard to see. Say where it is and whether it is "
              "open or upright, and what you do see in it. \"empty\" is only for the gripper, or for what the robot itself has just emptied or poured out.")
MISHAP_RULE = ("When an object falls over, slips, is knocked away or is dropped, or when a grasp misses and is tried again, say so at the first keyframe that shows it, in \"think\" and in the memory's event, and "
               "write the object's state as it is from then on (\"on its side on the table\"). Say released, placed or dropped only at a keyframe whose gripper hint has the jaws open, or no longer on "
               "the object: while the jaws are shut on it, it is held, also where it already touches its place.")
# the example's own "empty" was copied into the labels
EXAMPLE_EMPTY = (('"state": "upright, empty"', '"state": "upright"'), ("is still upright and empty.", "is still upright."), ("The fingers are empty and on both sides of it.", "The fingers are on both sides of it."))
WHOLE_RULE = ("Watch what the robot really does, also where the instruction does not say it. Every tool and container it touches or opens (tongs, a spoon, a drawer, a bin, a lid) belongs in "
              "\"objects\" and is named where it is used (\"take the tongs\", \"open the drawer\"). Every repeat of the task is a plan step of its own: a second piece of bread or a next block "
              "after the first gets its own step (\"put the second piece of bread on the plate\"), and the task goes on until the last one is done.")


def ask_rules(ask: dict, two: bool) -> str:
    """The rules that go with a request's additions, one line each, numbered after rule 9 (two arms: rule 10)."""
    got = [TIMELINE_RULE] * bool(ask.get("timeline")) + [LIFT_RULE] * bool(ask.get("lift_note")) + [DRIVES_RULE] * bool(ask.get("drives")) + [UNHELD_RULE] * bool(ask.get("push"))
    got += [WRIST_RULE.format(two="two more, \"Left wrist\" from the camera on the left arm's wrist and \"Right wrist\" from the right arm's" if two else
                              "a second picture from the camera on the wrist")] * bool(ask.get("wrist"))
    got += [BETWEEN_RULE] * bool(ask.get("between")) + [CYCLE_RULE] * bool(ask.get("cycles")) + [OBS_RULE] * bool(ask.get("arm_obs")) + [START_RULE] * bool(ask.get("start")) + [PLAN_RULE, WHOLE_RULE, EMPTY_RULE, MISHAP_RULE, WORDS_RULE]
    return "".join(f"\n{k}. {x}" for k, x in enumerate(got, 11 if two else 10))


def reply_schema(ask: dict | None) -> dict:
    """The reply's schema: reason_format's, with arm_obs first where the request asks for it."""
    if not (ask or {}).get("arm_obs"):
        return rf.REPLY_SCHEMA
    one = {"type": "object", "properties": {k: {"type": "string"} for k in ("id", *SIDES)}, "required": ["id", *SIDES], "additionalProperties": False}
    fields = dict(rf.REPLY_SCHEMA["properties"])
    return dict(rf.REPLY_SCHEMA, properties={"arm_obs": {"type": "array", "items": one}, **fields},
                required=["arm_obs", *rf.REPLY_SCHEMA["required"]])


EXAMPLE_OBS = ("open, high above the marker", "open, fingers around the marker", "shut on the marker, off the table", "shut on the marker, near the cup",
               "open above the cup, marker inside it")


def system_prompt(embodiment: str, ask: dict | None = None) -> str:
    """ask: the additions of the request (ask_for); None: the plain request."""
    p = profile_for(embodiment)
    rules, example, two = RULES, EXAMPLE, p["moves"] == "two_arms"
    if two:
        example = two_arm_example()
        for a, b in TWO_ARMS:
            assert rules.count(a) == 1, a
            rules = rules.replace(a, b)
        rules = rules.replace("\n\nTASK STEPS", NOTE_RULE + "\n\nTASK STEPS", 1)
    if ask is not None:
        text = json.dumps(example)
        for a, b in EXAMPLE_EMPTY:
            assert a in text, a
            text = text.replace(a, b)
        example = json.loads(text)
        for a, b in SENSOR_PLAN[:2 if two else 1]:
            assert rules.count(a) == 1, a
            rules = rules.replace(a, b)
        push = "(drawers, doors, buttons, switches, lids)."
        assert rules.count(push) == 1
        rules = rules.replace(push, push + PUSH_RULE).replace("\n\nTASK STEPS", ask_rules(ask, two).replace("{", "{{").replace("}", "}}") + "\n\nTASK STEPS", 1)
        if ask.get("arm_obs"):
            example = dict(arm_obs=[dict(id=s["id"], left="open and idle", right=x) for s, x in zip(example["task_steps"], EXAMPLE_OBS)], **example)
    frame = (" (for each arm on its own: forward is away from that arm's base, left is that arm's left, up is away from the table)" if two
             else " (forward is away from the robot's base, left is the robot's left, up is away from the table)"
             if p["moves"] == "eef" else " (joint names with + or - for the direction of each joint)")
    jaws = (", and whether the jaws stopped part-way on something" if p["jaws"] else "")
    text = rules.format(robot=p["robot"][0].upper() + p["robot"][1:], scene=p["scene"], camera=p["camera"],
                        frame=frame, jaws=jaws, example=json.dumps(example, separators=(",", ":")))
    return text + json.dumps(reply_schema(ask), separators=(",", ":"))


class Frames:
    """JPEG bytes from a source's frames/shard-*.tar by offset. One file per shard, shared by every
    thread: os.pread reads at an offset without moving a file position, so the threads need no lock to
    read. (One file per shard and thread ran past the open-file limit: 32 threads x 261 shards.)"""

    def __init__(self, folder: Path):
        self.folder = folder
        self._fds = {}
        self._lock = threading.Lock()

    def jpeg(self, shard: int, offset: int, size: int) -> bytes:
        fd = self._fds.get(shard)
        if fd is None:
            with self._lock:
                fd = self._fds.get(shard)
                if fd is None:
                    fd = self._fds[shard] = os.open(self.folder / f"shard-{shard:04d}.tar", os.O_RDONLY)
        data = os.pread(fd, size, offset)
        if len(data) != size:
            raise IOError(f"short read in shard {shard}")
        return data


_TOO_LONG = re.compile(rf"\b\d+ words, the limit is \d+|{rf.ONLY_LONG}")


def tries_for(expect: dict, errors: list[str] | None = None) -> int:
    """Replies a chain may get: the first and its repairs. errors: those of its latest reply; a short chain whose only fault is a text that is too
    long gets one more."""
    if len(expect["motion_ids"]) >= LONG_KEYFRAMES or expect.get("grippers"):
        return LONG_TRIES
    errors = [e for e in errors or [] if JAWS not in e]
    return 3 if errors and all(map(_TOO_LONG.search, errors)) else 2


_UNIT = (r"(?:[cmk]?m|mms|cms|(?:centi|milli)?met(?:er|re)s?|in|inch(?:es)?|ft|foot|feet|deg|degrees?|rad(?:ian)?s?|s|secs?|seconds?|ms|mins?|minutes?|h|hours?|hz|fps|"
         r"px|pixels?|percent|k?g|grams?|kilos?|kilograms?|ml|l|lit(?:er|re)s?|n|newtons?|frames?|rows?)")


def own_digits(krs) -> list[str]:
    """What the labels may use of the digits in the instruction and its other phrasings: its words with letters and digits ("move the white pawn to
    d4"), and a bare number only with the word after it ("4 blocks"), never one before a unit ("4 cm")."""
    said, out = [t.lower() for t in [krs[0]["instruction"], *(krs[0].get("instructions") or [])] if t], set()
    for t in said:
        out |= {w for w in re.findall(r"\w+", t) if re.search(r"\d", w) and re.search(r"[a-z]", w) and not re.fullmatch(rf"\d+{_UNIT}", w)}
        out |= {f"{n} {w}" for n, w in re.findall(r"(?<![\w.\-])(\d+)\s+([a-z]+)\b", t) if not re.fullmatch(_UNIT, w)}
    return sorted(out)


def grip_changes(task) -> list[str]:
    """The task steps of a two-arm chain at which a gripper has shut or let go since the step before, or is stopped
    part-way on something: the arms are still at work there."""
    shut = [{side: g.startswith("closed") for side, g in arm_grippers(r["gripper"]).items()} for r in task]
    return [r["step_id"] for k, r in enumerate(task) if PART_WAY in r["gripper"] or (k and shut[k] != shut[k - 1])]


HIDE_NOTES = os.environ.get("OPI_HIDE_NOTES") == "1"     # a blind test: label annotated episodes without their steps, then score
NOTE_SLACK_S = 3.5              # an annotated step may begin or end this much earlier or later than the reply has it


def note_spans(krs) -> list[tuple[str, int, int]]:
    """The annotated steps of a chain in order: (step, its first frame, the frame the next one begins at)."""
    out = []
    for r in sorted(krs, key=lambda r: r["frame"]):
        if out:
            out[-1][2] = r["frame"]
        if r.get("note") and (not out or out[-1][0] != r["note"]):
            out.append([r["note"], r["frame"], r["frame"]])
    return [tuple(x) for x in out]


def note_errors(steps: list[dict], notes, slack: float) -> list[str]:
    """Task steps whose subtask an annotator marked at another time: the annotated steps with the same verb that share
    the most words with the subtask all lie more than `slack` frames away. "done" may not come before the last step ends."""
    err, words = [], [(rf.content_words(n), n.lower().split()[0], n, a, b) for n, a, b in notes]
    work = [w for w in words if w[1] not in ("reset", "adjust")]
    if work:                                    # the last step stays open until the episode ends (rule 9)
        words = [(*w[:4], max(w[4], max(x[4] for x in words))) if w is work[-1] else w for w in words]
    for st in steps:
        sub, at = rf.norm_step(st.get("subtask", "")), int(str(st.get("id")).split("f")[-1])
        if sub == rf.DONE_SUBTASK:
            if work and at < work[-1][4] - slack:
                err.append(f"{st['id']}: the subtask is 'done', but the annotated step {work[-1][2]!r} goes on until frame {work[-1][4]}")
            continue
        verb, mine = (sub.split() or [""])[0], rf.content_words(sub)
        hits = [(len((mine & w[0]) - {verb}), w) for w in words if w[1] == verb]
        best = max((n for n, _ in hits), default=0)
        near = [w for n, w in hits if n == best and best]
        if near and not any(a - slack <= at <= b + slack for *_, a, b in near):
            err.append(f"{st['id']}: the subtask is {sub!r}, but the annotator marked {near[0][2]!r} from frame {near[0][3]} to {near[0][4]}: "
                       f"follow the annotated step of this frame")
    return err


def arm_moves_of(moves, side: str) -> str:
    """What one arm's part of a two-arm move hint says beside "stop" and its gripper's own move ("" where the arm rests)."""
    said = re.findall(rf"\b{side} arm: ([^;]*)", "; ".join(moves or []))
    return " ".join(w for x in said for w in re.split(r",\s*|\s+then\s+|\s+and\s+", x) if w.strip() not in ("", "stop", "end", "close gripper", "open gripper", "close gripper slightly", "open gripper slightly"))


def before_last_close(krs) -> dict[str, list[str]]:
    """{task step of a two-arm chain (rows in order) after which some gripper still closes on something: the arms that move at the step, or
    whose jaws do}. A closing is open jaws at one keyframe and closed ones at a later one. Jaws that shut fully while their arm rests until
    they open again take nothing: the arm is parked."""
    last, was = -1, {}
    for k, r in enumerate(krs):
        for side, g in arm_grippers(r["gripper"]).items():
            shut = g.startswith("closed")
            if shut and was.get(side) == "open":
                during = krs[k:next((j for j in range(k + 1, len(krs)) if not arm_grippers(krs[j]["gripper"])[side].startswith("closed")), len(krs))]
                if any(PART_WAY in arm_grippers(x["gripper"])[side] or arm_moves_of(x["moves"], side) for x in during):
                    last = r["frame"]
            if shut or holds_nothing(g):
                was[side] = "closed" if shut else "open"
    busy = lambda r: [side for side in SIDES if arm_moves_of(r["moves"], side) or re.search(rf"\b{side} arm: [^;]*\bgripper\b", "; ".join(r["moves"] or []))]
    return {r["step_id"]: busy(r) for r in krs if r["is_task"] and r["frame"] < last}


PLAN_STEPS = ((30, 10), (15, 8), (0, 5))          # an episode of this many keyframes or more: at most so many plan steps


def plan_most(krs) -> int:
    """The most plan steps of a chain in a request with the sensors' additions. With five for every episode, a step of a long one named two objects and was ticked at the first (yam_abc 25851)."""
    return next(most for least, most in PLAN_STEPS if len(krs) >= least)


def expect_for(krs, ask: dict | None = None) -> dict:
    """What a reply must have (reason_format.validate), and what check() needs: the instruction's parts and
    the task steps whose gripper hint says the jaws are open."""
    krs = sorted(krs, key=lambda r: r["frame"])
    two = bool(arm_grippers(krs[0]["gripper"]))
    arms = {r["step_id"]: {k: g for k, g in arm_grippers(r["gripper"]).items() if holds_nothing(g)} for r in krs if r["is_task"]}
    busy = grip_changes([r for r in krs if r["is_task"]]) if two else []
    more = dict(grippers=[f"{s} gripper" for s in SIDES], open_arms={k: v for k, v in arms.items() if v}, busy=busy) if two else {}
    if (notes := note_spans(krs)) and not HIDE_NOTES:
        more.update(notes=notes, note_slack=NOTE_SLACK_S * krs[0]["rate"])
    if ask is not None:
        more.update(plain=" ".join([krs[0]["instruction"], *(krs[0].get("instructions") or [])]), obs=bool(ask.get("arm_obs")), digits=own_digits(krs))
        more["jaws"] = {r["step_id"]: r["jaws"] for r in krs if r.get("jaws")}
        more["unheld"] = {r["step_id"]: r["unheld"] for r in krs if r.get("unheld")}
        more["home"] = [r["step_id"] for r in krs if r["is_task"] and r.get("home")]
        import reason_sensors as sensors
        more["drives"] = krs[0].get("embodiment") in sensors.DRIVES
        more["grasps"] = {r["step_id"]: (r["frame"], r["took"], r["lifted"]) for r in krs if r["is_task"] and r.get("took") is not None}
        more["rows"] = {r["step_id"]: r["frame"] for r in krs}
        more["freed"] = rr.freed(krs, arm_grippers)
        if ask.get("cycles") and two:
            more.update(unfinished=before_last_close(krs))
    return dict(task_ids=[r["step_id"] for r in krs if r["is_task"]], motion_ids=[r["step_id"] for r in krs],
                episodes=1, names=[], plan_range=[1, 5 if ask is None else plan_most(krs)], ordered=True, ticks=ask is not None,
                parts=max(instruction_parts(t) for t in [krs[0]["instruction"], *(krs[0].get("instructions") or [])]),
                open_rows={r["step_id"]: (CLOSING if CLOSING in r["gripper"] else "open") if two else r["gripper"]
                           for r in krs if r["is_task"] and holds_nothing(r["gripper"])}, **more)


# "held" / "grasped" (said of an object) always count; "holds" / "carries" only with the gripper as the
# subject ("the bowl holds the soup" is no claim about the gripper).
_HOLDS = re.compile(r"\b(?:held|grasped|gripped|carried|clutched)\b|"
                    r"(?:gripper\}?|fingers|jaws|\barm)\W+(?:\w+\W+){0,3}?(?:holds|holding|grips|gripping|carries|carrying|clutches)\b",
                    re.I)
_NOT_HELD = re.compile(r"\b(?:nothing|no|no longer|not|never|yet|opening|opens|empty|releas\w*|let go|lets go|dropped|free|without|"
                       r"before|until|once|earlier|previously|about to|ready to|will|opened|after (?:clos|grasp)\w*)\b|n't|"
                       r"\bhold(?:s|ing)? (?:\w+ )?(?:still|steady|position|pose)\b", re.I)


# On an "open" keyframe the jaws are not closing either: the close the move hint announces comes later.
_SHUT = re.compile(r"(?:gripper\}?|fingers|jaws)\s+(?:(?:is|are|has|have|now|still|already|being|stays?|remains?|"
                   r"begins?|starts?|slowly|fully)\s+)*(?:closed|shut|closing|closes)\b|"
                   r"\bstopped part-way\b|\bclosed \{?gripper\b|\bfirm(?:ly)? (?:hold|grip)\b", re.I)


def held_claims(text: str, gripper: str = "closing") -> list[str]:
    """The sentences of a text that say something is held (and do not deny it), and on an "open" keyframe
    also those that say the jaws are closing, closed or shut."""
    pats = (_HOLDS, _SHUT) if gripper == "open" else (_HOLDS,)
    return [x.strip() for x in re.split(r"(?<=[.;!?])\s+", text or "")
            if any(p.search(x) for p in pats) and not _NOT_HELD.search(x)]


def arm_claims(text: str, side: str) -> list[str]:
    """The sentences that say the gripper of this side holds something ("the {left gripper} holds the shirt", "held by
    the {left gripper}"), for a two-arm robot whose other gripper may well hold it."""
    part = rf"\{{?{side}\s+(?:gripper|hand|arm|fingers|jaws)\}}?"
    pat = re.compile(rf"{part}\W+(?:(?:is|still|now|firmly|already)\W+){{0,3}}(?:holds|holding|grips|gripping|grasps|carries|carrying|clutches)\b|"
                     rf"\b(?:held|grasped|gripped|carried|clutched)\s+(?:\w+\s+)?(?:by|in|between|with)\s+(?:\w+\s+)?{part}", re.I)
    return [x.strip() for x in re.split(r"(?<=[.;!?])\s+", text or "") if pat.search(x) and not _NOT_HELD.search(x)]


_PICK = re.compile(r"(?:pick(?:\s+up)?|grasp|grab|take|lift|get|reach(?:\s+for)?)\b", re.I)


# The request's own words, and Chinese, Japanese or Korean characters: no label may have them (the audit of 26 December)
_ODD = re.compile(r"[\u2e80-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]|\b(?:the|this|these|move|gripper|per|by|to|from|following)\s+(?:\w+\s+)?hints?\b(?!\s+of\b)|\bhints?\s+(?!of\b)(?:\w+\s+)?(?:says?|said|shows?|reads?|gives?|tells?|means?|suggest(?:s|ed)?|indicates?|indicated|impl(?:y|ies|ied)|states?|points?|confirms?)\b|\bkey ?frames?\b|\bframe \d+|\bsensors?\b|\btimelines?\b|\bprompts?\b", re.I)


def odd_words(text: str | None, allowed: str = "") -> str | None:
    """The first sentence of a text with a word or character that no label may have, unless the instruction itself has it ("the motion sensor")."""
    for x in re.split(r"(?<=[.;!?])\s+", text or ""):
        if any(m[0].isascii() is False or ("hint" if "hint" in m[0].lower() else m[0].lower().rstrip("s").split()[-1]) not in (allowed or "").lower() for m in _ODD.finditer(x)):
            return x
    return None


def word_errors(reply: dict, allowed: str) -> list[str]:
    """Every text field of a reply that odd_words finds something in."""
    err = []

    def walk(at, x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in ("id", "effort"):
                    walk(f"{x['id']} {k}" if "id" in x else f"{at} {k}".strip(), v)
        elif isinstance(x, list):
            for v in x:
                walk(at, v)
        elif isinstance(x, str) and (bad := odd_words(x, allowed)):
            err.append(f"{at}: plain English about the scene only, no Chinese and no \"the hint\", \"keyframe\", \"sensor\", \"timeline\" or \"prompt\": {bad[:120]!r}")
    walk("", reply)
    return err


_OBS_HOLDS = re.compile(r"\b(?:holds?|holding|held|grips?|gripping|grasps|grasping|carries|carrying|shut on|closed on|closed around|lifts|lifting)\b", re.I)


_BY_OTHER = {a: re.compile(rf"\b(?:held|gripped|grasped|carried|lifted)\s+(?:\w+\s+){{0,2}}?(?:by|in|between)\s+(?:the\s+)?(?:other|{b})\b|"
                             rf"\b(?:other|{b})\s+(?:gripper|arm|hand)\s+(?:(?:is|still|now|already|firmly)\s+)*(?:holds?|holding|grips?|gripping|grasps|grasping|carries|carrying|lifts|lifting)\b", re.I)
              for a, b in (SIDES, SIDES[::-1])}


def obs_errors(reply: dict, expect: dict) -> list[str]:
    """What is wrong with arm_obs: its ids, its lengths, or an open gripper that it says holds something."""
    err, obs = [], reply.get("arm_obs")
    if not isinstance(obs, list) or [o.get("id") for o in obs if isinstance(o, dict)] != expect["task_ids"]:
        return [f"arm_obs: need exactly these ids in this order: {', '.join(expect['task_ids'])}"]
    for o in obs:
        for side in SIDES:
            x = o.get(side)
            if not isinstance(x, str) or not x.strip() or rf.words(x) > 15 or "{" in x or rf.digit(x, expect.get("digits") or []):
                err.append(f"{o['id']} arm_obs {side}: 1-12 words, no digits, no braces")
            elif (g := ((expect.get("open_arms") or {}).get(o["id"]) or {}).get(side)) and _OBS_HOLDS.search(_BY_OTHER[side].sub(" ", x)) and not _NOT_HELD.search(x):
                err.append(f"{o['id']} arm_obs {side}: the {side} gripper's hint here is {g.split(' (')[0]!r}, so it holds nothing: {x[:80]!r}")
    return err


_MEASURES = re.compile(r"\b(?:weigh|measur|scan|inspect|count)(?:e|s|es|ing)?\b", re.I)        # looking at a thing is a part of these tasks
_FILLER = re.compile(r"^\W*(check|verify|inspect|confirm|adjust|re-?adjust|wait|observe|monitor)\b(.*)", re.I | re.S)


def filler_errors(reply: dict, expect: dict) -> list[str]:
    """The subtasks that only fill a step while a gripper still has something to take (CYCLE_RULE). A word of the instruction is work ("check the
    scale"), a look at one of its things where the task is to measure ("check scale reading": "weigh the bag on the scale"), and so is "adjust <object>" while that arm, or any where none is named, moves."""
    err, left = [], expect.get("unfinished") or {}
    for s in reply.get("task_steps") or []:
        x = s.get("subtask")
        if s.get("id") not in left or not isinstance(x, str) or not (m := _FILLER.match(x)):
            continue
        verb, rest, busy = m[1].lower(), m[2].strip(" ."), left[s["id"]]
        plain = expect.get("plain") or ""
        if re.search(rf"\b{verb}(?:ing)?\b", plain, re.I) or _MEASURES.search(plain) and rf.content_words(rest) & rf.content_words(plain):
            continue
        named = [side for side in SIDES if re.search(rf"\b{side}\s+(?:gripper|arm|hand)\b", rest, re.I)]
        if "adjust" in verb and rest and any(side in busy for side in named or SIDES):
            continue
        err.append(f"{s['id']} subtask: a gripper still closes later, so the task goes on: name what the arms do next, not {x[:60]!r}")
    return err


_AT = r"\b(?:in|into|inside|on|onto|to|under|next|beside|over|at|back|with|using|near|between|behind|against|around|beneath|above|below|from|off|toward|towards|down|together)\b"
_PUTS = re.compile(r"^\W*(?:(?:pick\s+up|pick|take|grab|grasp|lift)\b(?P<took>.*?)(?:\band\s+then|\band|\bthen|,)\s+)?"
                   rf"(?P<verb>place|put|drop|insert|set|stack|store|load|pack|throw|deposit|hang|move|transfer|bring|return|relocate)\b(?:\s+(?:back|down)\b)?(?P<part>.*?)(?P<place>{_AT}.*)?$", re.I)
_GOES = re.compile(r"move|transfer|bring|return|relocate", re.I)              # only with a place are these done once the object is let go: "move the cup off the plate", "move it over the bin"
_INTO = re.compile(r"\b(?:in|into|inside|on|onto|to|under|next|beside|near|between|behind|against|beneath|below|at|back)\b", re.I)
_GRIPS = r"(?:the\s+)?(?:(?:left|right|closed|shut|partly|robot)\s+)*(?:gripper|fingers|jaws|arm|hand|tongs|air|mid-?\s?air)\b"
# "held upright in the holder" is not in the gripper
_IN_HAND = re.compile(rf"\bheld\b(?!\s+(?:(?!by|in|inside|on|against|between)\w+\s+){{0,2}}(?:by|in|inside|on|against|between)\s+(?!{_GRIPS}))|\b(?:gripped|grasped|carried)\b|\b(?:in|between)\s+{_GRIPS}", re.I)
# "on the tray, between the open fingers": just let go
_OPEN_GRIPS = re.compile(r"\b(?:held\s+|still\s+)*(?:in|inside|between|by)\s+(?:the\s+)?(?:(?:left|right|robot|partly|fully|wide|now)\s+)*(?:(?:gripper|robot|arm|hand)(?:\s*'?s)?\s+)?(?:(?:partly|fully|wide|now|two)\s+)*open(?:ed)?\s+(?:(?:left|right|robot)\s+)?(?:gripper|fingers|jaws|hand)\b", re.I)
_AROUND = re.compile(r"\bheld\s+(?:in|inside|between|by)\b.*\bpartly\s+open\s+(?:\w+\s+)?(?:gripper|fingers|jaws|hand)\b", re.I)                       # around a thick thing
_ANOTHER = re.compile(r"\b(?:second|third|fourth|next|other|another|last|remaining|rest)\b", re.I)


def _found(text: str, listed: list[str]) -> list[tuple[int, int, str]]:
    """The places of the object names (the longest first) in a text of norm_name's form, in order."""
    out = []
    for n in listed:                                                  # "small white bottle" before "white bottle"
        for m in re.finditer(rf"\b{re.escape(n)}\b", text):
            if all(m.end() <= a or m.start() >= b for a, b, _ in out):
                out.append((m.start(), m.end(), n))
    return sorted(out)


def _moved(step: str, listed: list[str]) -> tuple[list[str], str] | None:
    """(the objects that a plan step puts somewhere, the words for the place); None for another kind of step. A second object counts only where "and" or a comma joins it to the
    first: in "put the lid of the jar on the table" the jar stays. "The clear and green bottles" are the clear bottle and the green bottle."""
    m = _PUTS.match(step.strip(" ."))
    if not m or _GOES.match(m["verb"]) and not _INTO.match(m["place"] or ""):
        return None
    raw = m["part"] if re.search(r"\w", re.sub(r"\b(?:it|them|both|all|each)\b", "", m["part"], flags=re.I)) else m["took"] or ""
    raw = re.split(r"\bof\b", raw)[0] if not re.search(r"\b(?:piece|slice|pair|roll|stack|bunch|loaf|bar|set)s?\s+of\b", raw, re.I) else raw
    raw = re.split(_AT, raw)[0]                                       # "pick up the cup from the plate and put it in the bin"
    part = _plain_names(raw)
    got = _found(part, listed)
    mine = got[:1]
    for x in got[1:]:
        gap = part[mine[-1][1]:x[0]]
        if not re.fullmatch(r"\s*(?:, |and |the |a |an )*", gap):
            break
        mine.append(x)
    if len(mine) < 2 and (w := re.fullmatch(r"(?:the |both |a )*(.+?) and (?:the )?(.+) (\w+?)(?:es|s)", part)):
        both = [n for n in listed if n in {f"{w[1]} {w[3]}{e}" for e in ("", "e", "es")} | {f"{w[2]} {w[3]}{e}" for e in ("", "e", "es")}]
        if len(both) == 2:
            return both, m["place"] or ""
    return list(dict.fromkeys(n for *_, n in mine)), m["place"] or ""


def _plain_names(text: str) -> str:
    """norm_name, with the commas kept."""
    return " , ".join(rf.norm_name(x) for x in text.split(",")).replace(" , ", ", ").strip(" ,")


def tick_errors(reply: dict) -> list[str]:
    """Plan steps that put something somewhere and are ticked too early (PLAN_RULE): at the task step that ticks one, the memory still has one of its objects in the gripper, or, where the step
    names two, one of them is as it was at the start. Only the memory of that very step counts: an object that it leaves out may be anywhere. An object that a later step of the plan
    moves again, or another piece of the same name, may be in the gripper already."""
    err, start, changed, was = [], {}, set(), []
    listed = sorted({rf.norm_name(str(n)) for n in reply.get("objects") or []} - {""}, key=len, reverse=True)
    plan = [str(t) for t in reply.get("plan") or []]
    moves = [_moved(t, listed) for t in plan]
    for k, st in enumerate(reply.get("task_steps") or []):
        mem, now = st.get("memory") or {}, {}
        for o in mem.get("objects") or []:
            if isinstance(o, dict) and isinstance(o.get("state"), str):
                now[rf.norm_name(str(o.get("name")))] = rf.norm_step(o["state"])
        if k == 0:
            start = dict(now)
        changed |= {n for n, x in now.items() if n in start and x != start[n]}
        done = mem.get("done") if isinstance(mem.get("done"), list) else []
        for i, (t, it_is, before) in enumerate(zip(plan, done, was or [False] * len(done))):
            if it_is is not True or before is True or not moves[i]:
                continue
            mine, place = moves[i]
            later = {n for t2, m2 in zip(plan[i + 1:], moves[i + 1:]) for n in (m2[0] if m2 else [n for *_, n in _found(_plain_names(t2), listed)])}
            more = any(_ANOTHER.search(t2) for t2 in plan[i + 1:])
            for n in mine:
                x = now.get(n)
                if x is None:
                    continue
                held = (_AROUND.search(x) or _IN_HAND.search(_OPEN_GRIPS.sub(" ", x))) and not re.search(r"\b(?:not|no longer|released)\b", x) and n not in later and not more
                there = not rf.content_words(place) or re.search(r"\beach other\b|\btogether\b", place, re.I) or rf.content_words(place) & rf.content_words(x)
                if held or len(mine) > 1 and n in start and n not in changed and not there:
                    err.append(f"{st.get('id')} memory done: {t!r} is true here, but {n!r} is not in its place yet ({x}). A step is true only once every object it names is let go in its place"
                               + ("; better give each object its own plan step" if len(mine) > 1 else ""))
                    break
        was = done
    return err


def v2_errors(reply: dict, expect: dict) -> list[str]:
    """Run v2's checks on top of reason_format.validate: a task with several parts gets a plan of several
    steps that name their objects, a single-part task does not split a pick-up from the place, and "think" never says the gripper holds something on a keyframe
    whose jaws are open."""
    err = []
    plan = reply.get("plan") or []
    parts = expect.get("parts", 1)
    if parts >= 2 and len(plan) < 2:
        err.append(f"plan: the instruction names {parts} actions in sequence, so the plan needs one step per part "
                   f"({'two to five' if (expect.get('plan_range') or (1, 5))[1] == 5 else 'two or more'} steps), in order")
    if parts == 1:          # a single-part task: picking an object up to put it somewhere is not a step of its own
        for a, b in zip(plan, plan[1:]):
            m = _PICK.match(str(a).strip())
            obj = rf.content_words(str(a).strip()[m.end():]) if m else set()
            tool = re.search(r"\b(?:with|using)\b(.*)", str(b), re.I)                    # "take the tongs", "move the bread with the tongs": not the thing that is moved
            if obj and obj <= rf.content_words(str(b)) and not (tool and obj <= rf.content_words(tool[1])):
                err.append(f"plan steps {a!r} and {b!r}: the instruction is a single action, so picking the object up "
                           f"is part of the next step (its grasp is a subtask); merge them into one step that names the object "
                           f"(\"put the bowl on the stack\", not \"pick up the bowl and place it on the stack\")")
    err += tick_errors(reply) if expect.get("ticks") else []
    for t in plan:
        if re.search(r"\b(?:it|them|there)\b", str(t), re.I):
            err.append(f"plan step {t!r}: name the object instead of 'it', 'them' or 'there'")
    ids = [st.get("id") for st in reply.get("task_steps", [])]
    done = next((k for k, st in enumerate(reply.get("task_steps", [])) if rf.norm_step(st.get("subtask", "")) == rf.DONE_SUBTASK), len(ids))
    after = [i for i in ids[done + 1:] if i in set(expect.get("busy") or [])]
    if len(after) >= 2 and not expect.get("notes"):         # note_errors has the true end. Two arms: long episodes of many small steps, called done after the first few (the pilot)
        err.append(f"the subtask is 'done' from {ids[done]}, but the hints show the grippers still taking, holding or letting go of objects at "
                   f"{', '.join(after[:6])}: the task goes on. Look at those frames again, keep the plan step open until its goal is "
                   f"reached for good, and give those steps their real subtask")
    if expect.get("notes"):
        err += note_errors(reply.get("task_steps", []), expect["notes"], expect["note_slack"])
    for st in reply.get("task_steps", []):
        g = (expect.get("open_rows") or {}).get(st.get("id"))
        claims = held_claims(st.get("think", ""), g) if g else []
        if claims:
            err.append(f"{st.get('id')} think: the gripper hint here is {g.split(' (')[0]!r}, so the jaws are open in "
                       f"this frame and hold nothing; describe this frame (the fingers around, above or beside the "
                       f"object) and never say the gripper holds, grasps or carries anything"
                       + (" or that it is closing or closed" if g == "open" else "") + f": {claims[0][:120]!r}")
            continue
        for side, h in ((expect.get("open_arms") or {}).get(st.get("id")) or {}).items():
            c = arm_claims(st.get("think", ""), side)
            if c:
                err.append(f"{st.get('id')} think: the {side} gripper's hint here is {h.split(' (')[0]!r}, so it holds nothing in this "
                           f"frame; never say it holds, grasps or carries anything: {c[0][:120]!r}")
    return err


EARLY = "says too early that the task is over"


def end_errors(reply: dict) -> list[str]:
    """Steps before the last task step that say the task is over (rule 9), one line a step."""
    err, steps, plan = [], reply.get("task_steps") or [], reply.get("plan") or []
    more = "it is not the last task step, so keep the last plan step false and say what the robot still does"
    for st in steps[:-1]:
        mem = st.get("memory") or {}
        done = mem.get("done") or []
        bad = [k for k, x in (("subtask", rf.norm_step(st.get("subtask", "")) == rf.DONE_SUBTASK), ("memory done", len(done) == len(plan) > 0 and done[-1]),
                              ("think", ends.claims(st.get("think"))), ("event", ends.claims(mem.get("event")))) if x]
        if bad:
            err.append(f"{st.get('id')} {', '.join(bad)}: {EARLY}; {more}")
    last = int(str(steps[-1].get("id")).split("f")[-1]) if steps else 0
    err += [f"{s.get('id')} motion: {EARLY}; {more}" for s in reply.get("motion_steps") or []
            if int(str(s.get("id")).split("f")[-1]) < last and ends.claims(s.get("motion"))]
    return err


JAWS = "but the gripper was measured"


def jaw_spots(reply: dict, expect: dict) -> list[tuple[str, str, str, str]]:
    """The texts that call jaws open which the sensors are sure are shut, or say that open jaws hold something: the drop list's own reading and words
    (reason_sensors.check), so that a repair turn can save the step: (step, field, sentence, what is wrong)."""
    if not expect.get("jaws"):
        return []
    import reason_sensors as sensors
    kinds, err = {"shut, said open": "shut", "held, jaws open": "open"}, []
    for i, col, text in rr.texts(reply):
        if not (jaws := expect["jaws"].get(i)):
            continue
        if jaws in (sensors.STILL_OPEN, sensors.HALF_WAY):
            if x := col != "subtask" and sensors.held_early(text, jaws, held_claims):
                err.append((i, col, x, f"{i} {col}: {x[:120]!r}, {JAWS} still on its way shut here{', and as good as open' if jaws == sensors.STILL_OPEN else ''}, so it holds nothing yet. "
                                       "Look at this frame again and say where the fingers are"))
            continue
        arms = arm_grippers(jaws)
        for side, now in (arms or {"": jaws}).items():
            found = sensors.against_arm(text, side, now, True, arm_claims) if arms else sensors.against(text, now, None, None, "", held_claims)
            for kind, x in found:
                if kind in kinds and (col != "subtask" or kind.startswith("held")):        # "open the gripper" is an order
                    is_ = "open, with nothing in it" if kinds[kind] == "open" else "shut on something" if now == "held" else "shut"
                    err.append((i, col, x, f"{i} {col}: {x[:120]!r}, {JAWS} {is_} here{f' ({side} gripper)' if side else ''}. Look at this frame again and make the text agree"))
                    break
    return err


def jaw_errors(reply: dict, expect: dict) -> list[str]:
    """What is wrong at the jaw_spots. They fail no chain: cmd_label sends them back once."""
    return [x[-1] for x in jaw_spots(reply, expect)]


_PUSHES = re.compile(r"\b(?:push|slid|slide|knock|sweep|swept|nudg|shov|drag|wip|press|tip|brush)\w*\b", re.I)
_OFF = re.compile(r"\boff the (?:\w+ )?(?:table|desk|counter|mat|surface|floor)\b", re.I)


def unheld_spots(reply: dict, expect: dict) -> list[tuple[str, str, str, str]]:
    """Texts that say something is held or lifted where the sensors show that shut jaws hold nothing: (step, field, text, what is wrong). A tool that sits in the jaws from
    the start is held as long as they have not moved: then the first task step says so. A push may move a thing "off the mat", and where the jaws shut on
    nothing after a release, the memory's event may tell of the grasp before. Like the jaw_spots they fail no chain."""
    why, steps = expect.get("unheld") or {}, reply.get("task_steps") or []
    if not why or not steps:
        return []
    import reason_sensors as sensors
    lifts = lambda y: sensors._RAISED.search(sensors._ITSELF.sub(" ", _OFF.sub(" ", y) if _PUSHES.search(y) else y)) and not sensors._NOT_YET.search(y)
    says = lambda x, state=False: isinstance(x, str) and any((held_claims(y) and not sensors.not_the_hand(y, state)) or lifts(y)
                                                for y in sensors.sentences(x) if not sensors._MAYBE.search(y))
    texts = lambda s: [("think", s.get("think")), ("subtask", s.get("subtask")), ("memory event", (s.get("memory") or {}).get("event"))] + [
        ("memory objects", f"{o.get('name')}: {o.get('state')}") for o in (s.get("memory") or {}).get("objects") or [] if isinstance(o, dict)]
    tool, err = any(says(x) for _, x in texts(steps[0])), []
    for i, col, x in [(s.get("id"), *t) for s in steps for t in texts(s)] + [(s.get("id"), "motion", s.get("motion")) for s in reply.get("motion_steps") or []]:
        if i in why and says(x, col == "memory objects") and not (tool and why[i] == "start") and not (why[i] in ("nothing", "over") and col == "memory event"):
            err.append((i, col, x, f"{i} {col}: {str(x)[:120]!r}, {JAWS} shut with nothing in it here: the jaws {UNHELD[why[i]]}. If the object moves here, the closed gripper pushes, presses or turns it"))
    return err


def home_errors(reply: dict, expect: dict) -> list[str]:
    """Memories that have something done at a task step where no arm has moved yet (reason_sensors.progress_early). The chain fails if it stays: every later step reads that memory."""
    import reason_sensors as sensors
    err, home, plan = [], set(expect.get("home") or ()), [str(t) for t in reply.get("plan") or []]
    for s in reply.get("task_steps") or []:
        mem = s.get("memory") or {}
        if s.get("id") not in home or not isinstance(mem, dict):
            continue
        done = mem.get("done") if isinstance(mem.get("done"), list) else []
        states = {str(o.get("name")): str(o.get("state") or "") for o in mem.get("objects") or [] if isinstance(o, dict)}
        if x := sensors.progress_early(plan, [d is True for d in done], mem.get("event") if isinstance(mem.get("event"), str) else None, states, bool(expect.get("drives"))):
            err.append(f"{s['id']} memory: {x[:120]!r}, but the robot has not moved yet in this frame, so it has done nothing. Look at this frame again: keep every plan step false, tell only what is "
                       "there, and leave out of the plan what is already so before the robot moves")
    return err


_ONLY_PICKS = re.compile(r"^\W*(?:pick(?:\s+up)?|grasp|grab|take(?:\s+hold\s+of)?|lift(?:\s+up)?)\s+(?!.*(?:\b(?:and|then|to|into|onto|out|off|apart|over|with)\b|,))", re.I)


def pickup_spots(reply: dict, expect: dict) -> list[tuple[str, str, str, str]]:
    """Plan steps that only pick something up and are ticked on the way there (the jaws shut on nothing since the last step was ticked), or are still open two keyframes or more after the jaws
    closed on something and lifted it: (step, "memory done", plan step, what is wrong). The plan's last step may be true only at the last task step, so it is never late. They fail no chain."""
    grasps, rows, err = expect.get("grasps") or {}, expect.get("rows") or {}, []
    plan, was, ticked, steps = [str(t) for t in reply.get("plan") or []], [], -1, reply.get("task_steps") or []
    for s in steps:
        i, mem = s.get("id"), s.get("memory")
        done = mem.get("done") if isinstance(mem, dict) and isinstance(mem.get("done"), list) else []
        if i in grasps and len(done) == len(plan):
            f, took, up = grasps[i]
            new = [k for k, d in enumerate(done) if d is True and not (k < len(was) and was[k] is True)]
            for k in new:
                t = plan[k]
                if _ONLY_PICKS.search(t) and (took < 0 or took < ticked) and not (s is steps[-1] and k == len(plan) - 1):       # rule 9 asks for that one
                    err.append((i, "memory done", t, f"{i} memory done: {t!r} is true here, {JAWS} open or empty ever since {"the start" if ticked < 0 else "the last tick"}, so nothing is picked up yet. Keep it false until the "
                                                     "object is held or lifted off its place"))
                    break
            k = next((k for k, d in enumerate(done) if d is not True), None)
            if up >= 0 and k is not None and k < len(plan) - 1 and _ONLY_PICKS.search(plan[k]) and len(since := [x for x, r in rows.items() if up <= r <= f]) > 2:
                err.append((i, "memory done", plan[k], f"{i} memory done: {plan[k]!r} is still false here, {JAWS} shut on something that is lifted since {since[0]}. A pick-up is true from the first task "
                                                       "step where the object is held or lifted"))
            ticked = f if new else ticked
        was = done
    return err


def unheld_errors(reply: dict, expect: dict) -> list[str]:
    return [x[-1] for x in unheld_spots(reply, expect)]


def check(reply: dict, expect: dict) -> tuple[list[str], list[str]]:
    """(fixes, errors) of a parsed reply: reason_format's slip fixes and checks, then v2_errors and end_errors. A "stop"
    before the last task step becomes "hold still"."""
    fixes = rf.normalise(reply, later_episodes=False)
    last = (reply.get("task_steps") or [{}])[-1].get("id")
    for steps, key in (("task_steps", "think"), ("motion_steps", "motion")):
        for s in reply.get(steps) or []:
            if s.get("id") != last and isinstance(s.get(key), str) and (to := ends.still(s[key])) != s[key]:
                s[key] = to
                fixes.append(f"{s.get('id')} {key}: 'stop' -> 'hold still'")
    more = (word_errors(reply, expect["plain"]) if "plain" in expect else []) + (obs_errors(reply, expect) if expect.get("obs") else []) + filler_errors(reply, expect)
    return fixes, rf.validate(reply, expect) + v2_errors(reply, expect) + end_errors(reply) + home_errors(reply, expect) + more + unheld_errors(reply, expect) + [x[-1] for x in pickup_spots(reply, expect)] + lk.alike_errors(reply, expect.get("alike") or []) + jaw_errors(reply, expect)


def stored_check(a: dict, expect: dict) -> tuple[list[str], list[str]]:
    """check() of a reply from an earlier start of the run. One that was accepted stays accepted, and an early end alone
    fails none: the loader takes it out (reason_ends.clean_ends), and the drop list what goes against the jaws, so a new rule about it does not undo old labels."""
    fixes, errs = check(a["reply"], expect)
    return fixes, [] if not a.get("errors") else [e for e in errs if EARLY not in e and JAWS not in e]


OPEN_NOTE = " (nothing held in this frame)"   # pilot 7: fewer replies that narrate the coming close


def grip_line(gripper: str) -> str:
    """The gripper hint as the request shows it: an "open" keyframe says that nothing is held."""
    arms = arm_grippers(gripper)
    if arms:
        return "; ".join(f"{side} gripper {grip_line(g)}" for side, g in arms.items())
    return gripper + OPEN_NOTE if gripper == "open" else gripper


UNHELD = dict(start="have been shut since the episode began, so they have picked nothing up", nothing="are shut with nothing between them", over="have let go for the last time and shut on nothing, so nothing is held from here on")
NOT_LIFTED = "it has not moved up yet since the jaws closed"


def start_line(arms: str) -> str:
    """reason_ask's at_start in words."""
    who = arms.split(",")
    return ("still at its starting pose, it has not reached anything" if who == ["arm"] else
            "both arms are still at their starting pose, they have not reached anything" if len(who) == 2 else f"the {who[0]} arm is still at its starting pose, it has not reached anything")


def end_line(ids: list[str]) -> str:
    """Rule 9 with this chain's own ids, at the end of the request: with the rule alone, 34 of 48 first replies broke it."""
    if len(ids) < 2:
        return ""
    return (f"\nRule 9 for this episode: its last task step is {ids[-1]}. Only {ids[-1]} may have the subtask \"done\" and the last plan step true. At "
            f"every task step up to and including {ids[-2]}, the last entry of memory \"done\" is false and the subtask is an action that goes on with the "
            f"last open plan step, also when the object is already in place (\"let go of the cup\", \"move the gripper clear of the cup\").")


def picture(frames: Frames, shard: int, offset: int, size: int) -> dict:
    data = base64.standard_b64encode(frames.jpeg(shard, offset, size)).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def wrist_views(wrist: dict, r: dict, two: bool) -> list[tuple[str, dict]]:
    """[(its label, the picture)] of a row's wrist cameras. Two arms: a picture for each, from the store's pair, or cut out of the old picture that
    holds both and stretched back to its shape."""
    if not two:
        return [("wrist view", picture(wrist["wrist"], r["shard"], r["wrist_offset"], r["wrist_size"]))]
    labels = [f"{side.capitalize()} wrist (the {side} arm's camera)" for side in SIDES]
    if r["right_size"] >= 0:
        places = (("wrist_left", r["wrist_offset"], r["wrist_size"]), ("wrist_right", r["right_offset"], r["right_size"]))
        return [(label, picture(wrist[folder], r["shard"], off, size)) for label, (folder, off, size) in zip(labels, places) if size > 0]
    from PIL import Image
    im, out = Image.open(io.BytesIO(wrist["wrist"].jpeg(r["shard"], r["wrist_offset"], r["wrist_size"]))).convert("RGB"), []
    w, h = im.size
    for k, label in enumerate(labels):
        b = io.BytesIO()
        im.crop((k * w // 2, 0, (k + 1) * w // 2, h)).resize((w, h), Image.Resampling.BICUBIC).save(b, "JPEG", quality=90)
        out.append((label, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.standard_b64encode(b.getvalue()).decode()}"}}))
    return out


def build_messages(cid: str, krs, frames: Frames, system: str, wrist: dict | None = None, seen: str | None = None):
    """wrist: the Frames of the wrist folders, by name. seen: a line for the header (reason_look). The request of a chain. Rows that went through reason_ask.add carry what the sensors and the wrist cameras add; the others make the plain one."""
    krs = sorted(krs, key=lambda r: r["frame"])
    r0 = krs[0]
    rate, L = r0["rate"], r0["length"]
    others = [t for t in r0["instructions"] if t and norm_instr(t) != norm_instr(r0["instruction"])]
    head = [f"Chain {cid}: one episode (episode 1 in your reply), {L} frames at {rate:g} frames a second "
            f"({(L - 1) / rate:.1f} s).",
            f"Instruction: \"{r0['instruction']}\"."]
    if others:
        head.append("Other phrasings of the same instruction: " + "; ".join(f"\"{t}\"" for t in others) + ".")
    if "timeline" in r0 and (own := own_digits(krs)):               # a request with the sensors' additions
        head.append("Digits: these words of the instruction may be written as they are, a number only together with its word: " + ", ".join(f"\"{w}\"" for w in own) + "; no other digits.")
    if r0.get("timeline"):
        head.append(f"Gripper timeline (sensors): {r0['timeline']}")
    if seen:
        head.append(seen)
    if "timeline" in r0:
        head.append(f"Plan: at most {plan_most(krs)} steps for this episode, one object or container per step.")
    head.append("Known objects: none from the hints; name the task-relevant objects you see.")
    content = [{"type": "text", "text": "\n".join(head)}]
    for r in krs:
        kind = "task and motion step" if r["is_task"] else "motion step"
        mv = r["moves"]
        move = " / then ".join(mv) if mv else "end"
        text = (f"{r['step_id']} | frame {r['frame']}, {r['frame'] / rate:.1f} s | {kind}\n"
                f"- gripper: {grip_line(r['gripper'])}\n- move (robot frame), over the next second: {move}"
                + (f"\n- arm: {NOT_LIFTED}" if r.get("not_lifted") else "")
                + (f"\n- base: {BASE}" if r.get("base") else "")
                + (f"\n- jaws: they {UNHELD[r['unheld']]}" if r.get("unheld") else "")
                + (f"\n- arm: {start_line(r['at_start'])}" if r.get("at_start") else "")
                + (f"\n- annotated step: {r['note']}" if r.get("note") and not HIDE_NOTES else ""))
        content.append({"type": "text", "text": text})
        content.append(picture(frames, r["shard"], r["image_offset"], r["image_size"]))
        if r.get("wrist_size", 0) > 0 or r.get("right_size", -1) > 0:
            for label, view in wrist_views(wrist, r, bool(arm_grippers(r["gripper"]))):
                content += [{"type": "text", "text": f"{r['step_id']}, {label}"}, view]
        if r.get("mid_size"):
            content.append({"type": "text", "text": f"halfway to the next one, {r['mid_row'] / rate:.1f} s (no id)"})
            content.append(picture(frames, r["shard"], r["mid_offset"], r["mid_size"]))
    e = expect_for(krs)
    content.append({"type": "text", "text": "Task-step ids, in order: " + ", ".join(e["task_ids"])
                    + "\nMotion-step ids, in order: " + ", ".join(e["motion_ids"]) + end_line(e["task_ids"]) + "\nWrite the JSON reply."})
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def body_for(messages, temperature: float = 0.7) -> dict:
    return dict(model=MODEL, messages=messages, max_tokens=MAX_TOKENS, temperature=temperature, top_p=0.8,
                chat_template_kwargs={"enable_thinking": False})


def parse_reply(text: str):
    if not text:
        raise ValueError("empty reply")
    a, z = text.find("{"), text.rfind("}")
    if a < 0 or z < a:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[a:z + 1])


QUOTA = re.compile(r"quota|insufficient|credit|budget|billing|exceeded your|spend limit|out of tokens", re.I)


def is_quota(status: int, text: str) -> bool:
    """A quota or budget error, as opposed to a transient rate limit."""
    return status == 402 or (status in (403, 429) and bool(QUOTA.search(text or "")))


class Endpoint:
    """A small client for an OpenAI-compatible /chat/completions endpoint (requests, one session per
    thread). The key and the base URL stay inside this object; every error text is scrubbed of both."""

    def __init__(self):
        key = os.environ.get("OPI_LLM_KEY") or (CFG / "elm_key").read_text()
        base = os.environ.get("OPI_LLM_BASE_URL") or (CFG / "elm_base_url").read_text()
        self._key, self._base = key.strip(), base.strip().rstrip("/")
        if not self._key or not self._base:
            raise SystemExit("no endpoint: write the key and base URL to ~/.config/open-pi/elm_key and elm_base_url")
        self._local = threading.local()

    def scrub(self, text) -> str:
        return str(text).replace(self._key, "<key>").replace(self._base, "<endpoint>")

    def chat(self, body: dict):
        import requests
        s = getattr(self._local, "s", None)
        if s is None:
            s = self._local.s = requests.Session()
            s.headers["Authorization"] = f"Bearer {self._key}"
        t0 = time.time()
        try:
            r = s.post(self._base + "/chat/completions", json=body, timeout=TIMEOUT)
        except Exception as e:
            return 0, self.scrub(f"{type(e).__name__}: {e}")[:300], time.time() - t0
        if r.status_code != 200:
            return r.status_code, self.scrub(r.text)[:300], time.time() - t0
        try:
            return 200, r.json(), time.time() - t0
        except ValueError:
            return 0, "reply is not JSON", time.time() - t0


# ---------------------------------------------------------------- labelling

def read_jsonl(p: Path) -> list[dict]:
    out = []
    if p.exists():
        for line in open(p):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def best_replies(attempts: list[dict]) -> dict:
    """Per chain: the latest valid attempt, else the latest reply."""
    best = {}
    for a in attempts:
        if a["type"] != "reply":
            continue
        old = best.get(a["chain_id"])
        if old is None or not (old["errors"] == [] and a["errors"]):
            best[a["chain_id"]] = a
    return best


def write_replies(d: Path, attempts: list[dict]) -> dict:
    best = best_replies(attempts)
    with open(d / "replies.jsonl.tmp", "w") as f:
        for cid in sorted(best):
            a = best[cid]
            f.write(json.dumps(dict(chain_id=cid, round=a["try"], raw=a["raw"], reply=a["reply"], errors=a["errors"],
                                    fixes=a.get("fixes", []), model=a.get("model") or MODEL, mode="off", hints=HINTS, **{k: a[k] for k in ("ask", "left_out") if a.get(k)})) + "\n")
    os.replace(d / "replies.jsonl.tmp", d / "replies.jsonl")
    return best


def usage_of(a) -> tuple[int, int]:
    u = a.get("usage") or {}
    return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


def held_out(folder: Path, embodiment: str, ask: bool = False) -> bool:
    """Do the cloth tasks of this folder's labels give no reasoning? Once asked for, it is kept there (cloth.HELD) for every later pass."""
    if profile_for(embodiment)["moves"] != "two_arms":
        return False
    if ask and not (folder / cloth.HELD).exists():
        atomic_write_json(folder / cloth.HELD, dict(why="the cloth tasks give no reasoning (--no-cloth); delete this file to use them again"))
    return (folder / cloth.HELD).exists()


class SourceRun:
    """One source's run folder: its chains, the attempts so far and its counters."""

    def __init__(self, root: Path, source: str, run: str, max_chains: int | None, ids: set | None = None,
                 retry_failed: bool = False, ask: str = "sensors", no_cloth: bool = False):
        rm.need_rule(sys.modules[__name__], root, source)
        import reason_ask
        reason_ask.need_name(run)
        self.source, self.dir = source, out_root(root) / source / f"label-{run}"
        self.dir.mkdir(parents=True, exist_ok=True)
        kf = pq.read_table(out_root(root) / source / "keyframes.parquet").to_pylist()
        self.by_chain = collections.defaultdict(list)
        for r in kf:
            self.by_chain[r["chain_id"]].append(r)
        self.chains = sorted(self.by_chain, key=lambda c: self.by_chain[c][0]["order"])
        if ids:
            self.chains = [c for c in self.chains if c in ids]
        if held_out(self.dir, kf[0]["embodiment"], no_cloth):
            self.chains = [c for c in self.chains if not cloth.task(self.by_chain[c][0]["instruction"])]
        if ends.pick_only(source):                 # not asked about: any of the episode's instructions will do
            self.chains = [c for c in self.chains if not art.task(self.by_chain[c][0]["instruction"], list(self.by_chain[c][0].get("instructions") or []))]
        if max_chains:
            self.chains = self.chains[:max_chains]
        self.embodiment = kf[0]["embodiment"]
        self.ask, self.asked = ask_for(self.embodiment, ask, source), None
        if (self.ask or {}).get("look") == "end":
            self.chains = [c for c in self.chains if not lk.unread(self.by_chain[c][0]["instruction"])]
        self.temperature = (self.ask or {}).get("temperature", 0.7)
        if self.ask is not None:
            reason_ask.add(sys.modules[__name__], source, root, self.dir, {c: self.by_chain[c] for c in self.chains}, self.ask)
            self.asked = reason_ask.RULE
            if share := reason_ask.wrist_share(source, {c: self.by_chain[c] for c in self.chains}, self.ask):
                print(share, flush=True)
        self.system = system_prompt(self.embodiment, self.ask)
        self.frames, self.wrist = Frames(store(source, root) / "frames"), {k: Frames(store(source, root) / k) for k in ("wrist", "wrist_left", "wrist_right")}
        self.attempts = read_jsonl(self.dir / "attempts.jsonl")
        if other := {a.get("ask") for a in self.attempts if a["type"] in ("reply", "look")} - {self.asked}:
            raise SystemExit(f"{self.dir} has replies to requests by the rule {', '.join(str(x or 'plain') for x in other)}, not {self.asked or 'plain'}: take a new run name")
        self.expects = {c: expect_for(self.by_chain[c], self.ask) for c in self.chains}
        atomic_write_json(self.dir / "expect.json", self.expects)
        self.looks = collections.defaultdict(list)
        for a in self.attempts:
            if a["type"] == "look":
                self.looks[a["chain_id"]].append(a)
                if a["step"] == "alike" and a["reply"] and a["chain_id"] in self.expects:
                    self.expects[a["chain_id"]]["alike"] = a["reply"]["kinds"]
        self.looked = lk.looked(self.attempts) & set(self.expects)
        self.mismatched = lk.mismatched(self.attempts) & set(self.expects)         # settled: no labels, and build lists them
        for a in self.attempts:                 # check stored replies again under the current rules
            if a["type"] == "reply" and a.get("reply") and a["chain_id"] in self.expects:
                fixes, errs = stored_check(a, self.expects[a["chain_id"]])
                a["fixes"] = (a.get("fixes") or []) + fixes
                if a.get("finish_reason") not in ("stop", None):
                    errs = [f"finish reason {a.get('finish_reason')}"] + errs
                a["errors"] = errs
        best = best_replies(self.attempts)
        self.done = {c for c, a in best.items() if not a["errors"] and c in self.expects} | self.mismatched
        self.tried = collections.Counter(a["chain_id"] for a in self.attempts if a["type"] == "reply")
        if retry_failed:                      # a fresh first reply and its repairs for every failed chain
            for c in [c for c in self.tried if c not in self.done]:
                self.tried[c] = 0
        self.failed = {c for c in self.tried if c not in self.done and c in self.expects
                       and self.tried[c] >= tries_for(self.expects[c], best[c]["errors"])}
        self.tok_in = sum(usage_of(a)[0] for a in self.attempts)
        self.tok_out = sum(usage_of(a)[1] for a in self.attempts)
        self.f = open(self.dir / "attempts.jsonl", "a")
        self.job_done = 0

    def todo(self):
        return [c for c in self.chains if c not in self.done and c not in self.failed]

    def status(self, t_job, workers, stop, final=False) -> dict:
        tried = len(self.done) + len(self.failed)
        hours = (time.time() - t_job) / 3600
        rate = self.job_done / hours if hours > 0.05 else None
        left = len(self.chains) - tried
        st = dict(updated=time.strftime("%Y-%m-%d %H:%M:%S"), source=self.source, model=MODEL, mode="off", hints=HINTS,
                  chains_total=len(self.chains), chains_done=len(self.done), chains_failed=len(self.failed),
                  chains_mismatched=len(self.mismatched), chains_left=left, fail_rate=round(len(self.failed) / max(1, tried), 4),
                  tokens_in=self.tok_in, tokens_out=self.tok_out,
                  tokens_in_per_chain=round(self.tok_in / max(1, tried)), tokens_out_per_chain=round(self.tok_out / max(1, tried)),
                  workers=workers, job_chains_done=self.job_done, job_hours=round(hours, 2),
                  chains_per_hour=round(rate, 1) if rate else None, eta_hours=round(left / rate, 1) if rate else None,
                  stopped=stop, final=final)
        atomic_write_json(self.dir / "status.json", st)
        return st


def pause_for(pauses: int, failing_s: float, give_up_hours: float) -> float | None:
    """Seconds to wait after 8 failures in a row, with `pauses` pauses behind us and no success for failing_s; None: give up."""
    if failing_s >= give_up_hours * 3600:
        return None
    return min(PAUSE_S * 2 ** pauses, PAUSE_MAX_S)


def cmd_label(args):
    sources = [s for s in args.sources.split(",") if s]
    ids = {c for c in (args.ids or "").split(",") if c} or None
    runs = {s: SourceRun(args.root, s, args.run, args.max_chains, ids, args.retry_failed, getattr(args, "ask", "sensors"), getattr(args, "no_cloth", False)) for s in sources}
    top = out_root(args.root)
    if (top / f"STOP-{args.run}").exists():
        print(f"{top / f'STOP-{args.run}'} exists: not labelling.")
        return
    if getattr(args, "backend", "elm") == "ivy":
        import ivy_backend
        ep = ivy_backend.IvyEndpoint(top, args.ivy_project, args.ivy_floor)
    else:
        ep = Endpoint()
    model, most = getattr(ep, "model", MODEL), getattr(ep, "max_workers", MAX_WORKERS)
    lock = threading.Lock()
    t_job = time.time()
    state = dict(stop=None, in_a_row=0, pauses=0, failing=None, workers=max(1, min(args.workers, most)),
                 rate_limits=collections.deque())
    top_workers, raised, hours = state["workers"], time.time(), getattr(args, "hours", None)

    def write_status(final=False):
        per = {s: r.status(t_job, state["workers"], state["stop"], final) for s, r in runs.items()}
        tot = {k: sum(p[k] for p in per.values()) for k in ("chains_total", "chains_done", "chains_failed", "chains_left",
                                                            "tokens_in", "tokens_out", "job_chains_done")}
        tried = tot["chains_done"] + tot["chains_failed"]
        atomic_write_json(top / f"status-{getattr(args, 'status_name', None) or args.run}.json", dict(
            updated=time.strftime("%Y-%m-%d %H:%M:%S"), run=args.run, pid=os.getpid(), **tot,
            fail_rate=round(tot["chains_failed"] / max(1, tried), 4), workers=state["workers"],
            job_hours=round((time.time() - t_job) / 3600, 2), stopped=state["stop"], final=final, sources=per))

    def log(run: SourceRun, rec: dict):
        rec.update(t=round(time.time(), 1), workers=state["workers"], model=model, **({"ask": run.asked} if run.asked else {}))
        with lock:
            run.attempts.append(rec)
            run.f.write(json.dumps(rec) + "\n")
            run.f.flush()
            a, b = usage_of(rec)
            run.tok_in += a
            run.tok_out += b

    def one(run, cid, messages, tr, temperature=None):
        delay, spent = 10.0, 0.0
        while spent < TRIES:
            if state["stop"]:
                return None
            status, res, secs = ep.chat(body_for(messages, run.temperature if temperature is None else temperature))
            if status == 200:
                return res, secs
            log(run, {"chain_id": cid, "try": tr, "type": "http_error", "status": status, "error": res,
                      "seconds": round(secs, 1), "raw": None, "reply": None, "errors": [f"http {status}"]})
            if is_quota(status, res):
                with lock:
                    state["stop"] = state["stop"] or f"quota error (HTTP {status}): {res[:160]}"
                return None
            if status == 429:
                with lock:
                    now = time.time()
                    state["rate_limits"].append(now)
                    while state["rate_limits"] and now - state["rate_limits"][0] > 600:
                        state["rate_limits"].popleft()
                    if len(state["rate_limits"]) >= 20 and state["workers"] > args.min_workers:
                        state["workers"], state["dropped"] = args.min_workers, now
                        print(f"   {len(state['rate_limits'])} rate limits in 10 minutes: down to {args.min_workers} workers",
                              flush=True)
            if status in (400, 401, 404):
                return None
            spent += 0.2 if status == 429 else 1        # a rate limit says nothing about this chain: wait longer for it
            time.sleep(delay + random.random() * delay)
            delay = min(delay * 2, 120 if status == 429 else 300)
        return None

    def look(run: SourceRun, cid: str) -> dict | None:
        """The answer to the short question that comes first (reason_look.py), {} where the source has none; None: no reply."""
        if not (which := (run.ask or {}).get("look")):
            return {}
        used = {}

        def send(messages, temperature):
            got = one(run, cid, messages, -1, temperature)
            used.update(dict(usage=got[0].get("usage") or {}, seconds=round(got[1], 1)) if got else {})
            return None if got is None else got[0]["choices"][0]["message"].get("content") or ""
        return lk.ask(sys.modules[__name__], which, sorted(run.by_chain[cid], key=lambda r: r["frame"]), run.frames, run.wrist, run.looks[cid], send,
                      lambda rec: log(run, {"chain_id": cid, "type": "look", **rec, **({} if rec["step"] == "verdict" else used)}))

    def label(run: SourceRun, cid: str):
        expect = run.expects[cid]
        if (seen := look(run, cid)) is None:
            return None
        if seen.get("verdict"):
            with lock:
                run.looked.add(cid)
                if seen["verdict"] == "other":
                    run.mismatched.add(cid)
                if (why := lk.too_many(run.mismatched, run.looked)) and not getattr(args, "allow_many", False):
                    state["stop"] = state["stop"] or f"{run.source}: {why}"
        if seen.get("verdict") == "other":
            return True
        if seen.get("kinds"):
            expect["alike"] = seen["kinds"]
        messages = build_messages(cid, run.by_chain[cid], run.frames, run.system, run.wrist, lk.alike_line(expect.get("alike") or []))
        base, tr, tries = messages, run.tried[cid], LONG_TRIES
        kept = told = twice = False     # a reply is accepted already; the jaws' readings were sent back; so were the texts where only that word changed
        before, spots = None, []        # the reply before, and its sentences that went back for the jaws
        faults, odd = [], {}            # what was wrong with it; {step: its think} of the steps put back in part (rr.keep_ends)
        while tr < tries:
            got = one(run, cid, messages, tr)
            if got is None:
                return kept or None
            res, secs = got
            ch = res["choices"][0]
            text = ch["message"].get("content") or ""
            reply, errors, fixes, same, wrong, unheld = None, [], [], [], [], []
            try:
                reply = parse_reply(text)
                back, left = rr.keep_ends(reply, before, expect.get("freed") or (), rr.named(faults), lambda y: check(y, expect)[1])
                fixes, errors = check(reply, expect)
                thinks = {s.get("id"): s.get("think") for s in reply.get("task_steps") or []}
                odd = {i: t for i, t in {**odd, **{i: thinks[i] for i in left}}.items() if thinks.get(i) == t}
                unheld, faults = unheld_spots(reply, expect), errors
                wrong = [x[:3] for x in jaw_spots(reply, expect)]
                fixes, same = back + fixes, rr.flips(reply, spots, wrong)
            except (ValueError, json.JSONDecodeError, AttributeError, TypeError) as e:
                errors = [f"not valid JSON: {type(e).__name__}: {str(e)[:120]}"]
            if ch.get("finish_reason") not in ("stop", None):
                errors = [f"finish reason {ch.get('finish_reason')}"] + errors
            tries = tries_for(expect, errors)
            again, soft = [], [e for e in errors if EARLY in e or JAWS in e]
            if errors and len(soft) == len(errors) and (tr >= tries - 1 or all(JAWS in e for e in errors)):
                # the loader takes these out (reason_ends.clean_ends, drop_steps). What goes against the jaws has one repair turn first; this reply
                # stays the chain's if the next one is wrong
                again = errors if not told and not kept and any(JAWS in e for e in errors) else []
                fixes, errors = fixes + errors, []
            if same and not twice and not errors:
                again = again + rr.flip_errors(same)
            log(run, {"chain_id": cid, "try": tr, "type": "reply", "seconds": round(secs, 1),
                      "usage": res.get("usage") or {}, "finish_reason": ch.get("finish_reason"), "raw": text,
                      "reply": reply, "errors": errors, "fixes": fixes, "left_out": rr.left_out([*same, *(x[:3] for x in unheld), *((i, "think", t) for i, t in odd.items())], expect["task_ids"], expect["motion_ids"]),
                      "keyframes": len(expect["motion_ids"]), "task_steps": len(expect["task_ids"])})
            if not again and (kept or not errors):
                return True
            if again:
                kept, tries = True, tr + 2
            errors = errors + rr.flip_errors(same) if errors else again
            twice = twice or bool(same)
            if reply is not None:
                before, spots = reply, same + wrong
            told = told or any(JAWS in e for e in errors[:40])
            if tr < tries - 1:                # the repair turn answers the latest reply only
                messages = base + [{"role": "assistant", "content": text},
                                       {"role": "user", "content": "Your reply has these problems:\n"
                                        + "\n".join(f"- {e}" for e in errors[:40])
                                        + "\nWrite the whole JSON reply again with every problem fixed."}]
            tr += 1
        return False

    for r in runs.values():                 # known from an earlier start: no request more
        if (why := lk.too_many(r.mismatched, r.looked)) and not getattr(args, "allow_many", False):
            state["stop"] = state["stop"] or f"{r.source}: {why}"
    # Interleave the sources in proportion, so that all of them end together.
    queues = {s: r.todo() for s, r in runs.items()}
    order = [(s, c) for _, _, s, c in sorted(((k + 0.5) / len(q), sources.index(s), s, c) for s, q in queues.items()
                                             for k, c in enumerate(q))]
    print(f"label {args.run}: " + "; ".join(f"{s} {len(r.chains):,} chains, {len(r.done):,} done, {len(r.failed):,} failed"
                                            for s, r in runs.items()) + f"; {len(order):,} to do, {state['workers']} workers",
          flush=True)
    write_status()
    no_reply = collections.Counter()
    since = 0
    with ThreadPoolExecutor(most) as pool:
        it = iter(order)
        futs = {}

        def feed():
            while len(futs) < state["workers"] and not state["stop"]:
                nxt = next(it, None)
                if nxt is None:
                    return
                futs[pool.submit(label, runs[nxt[0]], nxt[1])] = nxt

        feed()
        while futs:
            fut = next(as_completed(futs))
            s, cid = futs.pop(fut)
            run = runs[s]
            try:
                ok = fut.result()
            except Exception as e:              # a bug or a bad frame: count it as no reply
                print(f"   {cid}: {type(e).__name__}: {ep.scrub(e)[:200]}", flush=True)
                ok = None
            pause = False
            with lock:
                if ok:
                    run.done.add(cid)
                    run.job_done += 1
                    state["in_a_row"], state["pauses"], state["failing"] = 0, 0, None
                elif ok is False:
                    run.failed.add(cid)
                    state["in_a_row"] += 1
                else:
                    no_reply[cid] += 1
                    state["in_a_row"] += 1
                done_n = sum(len(r.done) for r in runs.values())
                fail_n = sum(len(r.failed) for r in runs.values())
                if done_n + fail_n >= 60 and fail_n > (done_n + fail_n) / 3:
                    state["stop"] = state["stop"] or f"{fail_n} of {done_n + fail_n} chains failed"
                pause = state["in_a_row"] >= 8 and not state["stop"]
            since += 1
            if hours and time.time() - t_job > hours * 3600:
                state["stop"] = state["stop"] or TIME_UP
            with lock:                          # after a quiet quarter of an hour, a few more requests at once
                now, last = time.time(), max(raised, state.get("dropped", 0), *list(state["rate_limits"])[-1:])
                if state["workers"] < top_workers and now - last > 900:
                    state["workers"], raised = min(top_workers, state["workers"] + 4), now
            if since % 10 == 0:
                write_status()
            if since % 500 == 0:
                for r in runs.values():
                    write_replies(r.dir, r.attempts)
                print(f"   {done_n:,} done, {fail_n:,} failed | " + ", ".join(
                    f"{x}: {r.tok_in:,} in, {r.tok_out:,} out" for x, r in runs.items())
                    + f" | {(time.time() - t_job) / 3600:.2f} h, {state['workers']} workers", flush=True)
            if pause:
                state["failing"] = state["failing"] or time.time()
                state["in_a_row"] = 0
                nap = pause_for(state["pauses"], time.time() - state["failing"], args.give_up_hours)
                state["pauses"] += 1
                if nap is None:
                    state["stop"] = f"nothing but failures for {args.give_up_hours:g} hours"
                else:
                    print(f"   8 chains in a row failed: pausing {nap / 60:.0f} minutes (pause {state['pauses']})", flush=True)
                    write_status()
                    time.sleep(nap)
            feed()
    for r in runs.values():
        r.f.close()
        write_replies(r.dir, r.attempts)
    write_status(final=True)
    print(f"label {args.run}: " + "; ".join(f"{s} {len(r.done):,} of {len(r.chains):,} valid, {len(r.failed):,} failed, "
                                            f"{r.tok_in:,} in, {r.tok_out:,} out" for s, r in runs.items())
          + (f"; STOPPED: {state['stop']}" if state["stop"] else ""), flush=True)


# ---------------------------------------------------------------- building the dataset

DIRS = ("forward", "backward", "left", "right", "up", "down", "rotate", "tilt", "close", "open", "stop")


def build_rows(root: Path, source: str, run: str):
    """Reasoning rows of every chain with a valid reply, and the replies. `motion` agrees with its hint (rm.repair); `motion_raw` is the
    labeller's own text."""
    rm.need_rule(sys.modules[__name__], root, source)
    base = out_root(root) / source
    kf = pq.read_table(base / "keyframes.parquet").to_pylist()
    replies = {x["chain_id"]: x for x in read_jsonl(base / f"label-{run}" / "replies.jsonl")}
    by_chain = collections.defaultdict(list)
    for r in kf:
        by_chain[r["chain_id"]].append(r)
    rows, grips, tried, put_back = [], None, None, 0
    if kf and held_out(base / f"label-{run}", kf[0]["embodiment"]):
        by_chain = {c: rs for c, rs in by_chain.items() if not cloth.task(rs[0]["instruction"])}
    for cid in sorted(by_chain, key=lambda c: by_chain[c][0]["order"]):
        rep = replies.get(cid)
        if rep is None or rep["errors"] or rep["reply"] is None:
            continue
        if rep.get("ask"):                       # the hints this reply was asked with
            import reason_ask
            if rep["ask"] not in (reason_ask.RULE, *reason_ask.BUILDS):
                raise SystemExit(f"{source} {cid}: asked by the rule {rep['ask']}, and this code reads {reason_ask.RULE}: build it with the code that asked it")
            grips = reason_ask.asked(sys.modules[__name__], source, root, base / f"label-{run}") if grips is None else grips
            for r in by_chain[cid]:
                if (key := (r["episode_index"], r["frame"])) not in grips:
                    raise SystemExit(f"{source} {cid}: {reason_ask.FILE} has no frame {r['frame']}")
                r.update({k: grips[key][k] for k in ("gripper", "jaws")})
            if rep["ask"] in reason_ask.MENDS:   # its repairs could turn "move clear of the bin" back into the step before
                if tried is None:
                    tried = collections.defaultdict(list)
                    for a in read_jsonl(base / f"label-{run}" / "attempts.jsonl"):
                        tried[a["chain_id"]].append(a)
                expect = expect_for(by_chain[cid], ask_for(kf[0]["embodiment"], "sensors", source))
                put_back += len(rr.restore(rep, tried[cid], expect["freed"], lambda y: check(y, expect)[1]))
        y = rep["reply"]
        task = {s["id"]: s for s in y["task_steps"]}
        motion = {s["id"]: s["motion"] for s in y["motion_steps"]}
        e1 = y["episodes"][0]
        mem_prev, sub_prev, first = None, None, True
        krs = sorted(by_chain[cid], key=lambda r: r["frame"])
        for r in krs:
            row = dict(chain_id=cid, source=source, robot=r["robot"], embodiment=r["embodiment"], chain_len=1, position=0,
                       episode_index=r["episode_index"], split=r["split"], frame=r["frame"], rate=r["rate"],
                       step_id=r["step_id"], is_task=r["is_task"], instruction=r["instruction"],
                       chain_task=y["chain_task"], plan=list(y["plan"]), objects=y["objects"],
                       instruction_matches_video=bool(e1["instruction_matches_video"]),
                       task_done_at_end=bool(e1["task_done_at_end"]), gripper=r["gripper"],
                       gripper_cmd=r.get("gripper_cmd"), moves=r["moves"],
                       image_shard=r["shard"], image_offset=r["image_offset"], image_size=r["image_size"],
                       hints=HINTS, model=rep.get("model"), mode=rep.get("mode"), round=rep["round"],
                       raw_reply=rep["raw"] if first else None)
            first = False
            if r["is_task"]:
                s = task[r["step_id"]]
                mem = rf.expand_memory(y, s["memory"])
                row.update(memory_in=rf.render_memory(mem_prev), effort=s["effort"], think=rf.fill(s["think"], {})[0],
                           think_raw=s["think"], subtask=s["subtask"].strip().lower(),
                           memory_out=rf.render_memory(mem), memory_json=json.dumps(mem))
                mem_prev, sub_prev = mem, s["subtask"].strip().lower()
            else:
                row.update(memory_in=None, effort=None, think=None, think_raw=None, subtask=None, memory_out=None,
                           memory_json=None)
            m = motion[r["step_id"]]
            said = rf.fill(m, {})[0]
            if r is not krs[-1]:                 # the last keyframe alone may say that the robot stops
                said = rm.repair(said, r["moves"], sub_prev)       # its turns: repair_table, which has the poses
            row.update(latest_subtask=sub_prev, motion=said, motion_raw=m, points="[]")
            rows.append(row)
    if put_back:
        print(f"{source}: {put_back:,} end steps that a repair had turned into an earlier step, put back", flush=True)
    return rows, replies


def quality(rows, replies, attempts) -> dict:
    q = collections.Counter()
    words = collections.defaultdict(list)
    for r in rows:
        if r["is_task"]:
            q[f"effort {r['effort']}"] += 1
            words["think"].append(rf.words(r["think"]))
            words["subtask"].append(rf.words(r["subtask"]))
            words["memory"].append(rf.words(r["memory_out"]))
        words["motion"].append(rf.words(r["motion"]))
        q["motion: put right by its hint"] += r["motion"] != rf.fill(r["motion_raw"], {})[0]
        want = {d for m in r["moves"] for d in DIRS if re.search(rf"\b{d}", m)} - {"stop"}
        if want:
            got = {d for d in DIRS if re.search(rf"\b{d}", r["motion"].lower())}
            q["motion: rows with a hint direction"] += 1
            q["motion: names one of them"] += bool(want & got)
            g = {"close", "open"} & {d for d in DIRS if re.search(rf"\b{d} gripper", " ".join(r["moves"]))}
            if g:
                q["motion: rows where the gripper closes or opens"] += 1
                q["motion: says so"] += bool(g & got)
    for r in rows:
        if r["is_task"] and held_claims(r["think_raw"], r["gripper"]):
            q["think says held: rows with the gripper hint open or closing"] += holds_nothing(r["gripper"])
            q["think says held: rows with the gripper command open"] += r.get("gripper_cmd") == "open"
    chains = {r["chain_id"]: r for r in rows}
    plans = collections.Counter(len(r["plan"]) for r in chains.values())
    multi = [r for r in chains.values() if instruction_parts(r["instruction"]) >= 2]
    out = dict(plan_steps={str(k): plans[k] for k in sorted(plans)},
               multi_part_instructions=len(multi),
               multi_part_plan_steps=dict(collections.Counter(str(len(r["plan"])) for r in multi)),
               task_rows_open_or_closing=sum(r["is_task"] and holds_nothing(r["gripper"]) for r in rows),
               chains=len(chains), rows=len(rows), task_steps=sum(r["is_task"] for r in rows),
               instruction_mismatch=sum(not r["instruction_matches_video"] for r in chains.values()),
               task_done_at_end=sum(r["task_done_at_end"] for r in chains.values()),
               mean_objects=round(float(np.mean([len(r["objects"]) for r in chains.values()])), 2) if chains else 0,
               mean_words={k: round(float(np.mean(v)), 1) for k, v in words.items()}, **dict(q))
    if q["motion: rows with a hint direction"]:
        out["motion: direction share"] = round(q["motion: names one of them"] / q["motion: rows with a hint direction"], 3)
    if q["motion: rows where the gripper closes or opens"]:
        out["motion: gripper share"] = round(q["motion: says so"] / q["motion: rows where the gripper closes or opens"], 3)
    tried = len(replies)
    first_ok = sum(1 for a in attempts if a["type"] == "reply" and a["try"] == 0 and not a["errors"])
    errs = collections.Counter()
    for a in attempts:
        if a["type"] == "reply" and a["try"] == 0:
            for e in a["errors"]:
                errs[re.sub(r"e\d+f\d+", "<id>", re.sub(r"'[^']*'|\"[^\"]*\"", "<text>", e))[:90]] += 1
    tin = sum(usage_of(a)[0] for a in attempts)
    tout = sum(usage_of(a)[1] for a in attempts)
    out.update(chains_tried=tried, valid=len(chains), first_try_valid=first_ok,
               fail_rate=round(1 - len(chains) / max(1, tried), 4), tokens_in=tin, tokens_out=tout,
               tokens_in_per_chain=round(tin / max(1, tried)), tokens_out_per_chain=round(tout / max(1, tried)),
               http_errors=collections.Counter(str(a.get("status")) for a in attempts if a["type"] == "http_error"),
               fixes=sum(len(a.get("fixes") or []) for a in best_replies(attempts).values()),
               top_problems_first_try=errs.most_common(8))
    secs = [a["seconds"] for a in attempts if a["type"] == "reply"]
    if secs:
        out["median_seconds_per_reply"] = round(float(np.median(secs)), 1)
    return out


def write_flips(d: Path, replies, merge: bool = False) -> int:
    """The steps that the replies name in left_out, for the drop list, into the file beside a label table."""
    out = {}
    for x in replies:
        for s in ((x.get("reply") or {}).get("task_steps") or []) if x.get("left_out") and not x["errors"] else []:
            if s["id"] in x["left_out"]:
                out.setdefault(x["chain_id"].rsplit("-", 1)[1], {})[str(rf.parse_id(s["id"])[1])] = s["think"]
    n = sum(map(len, out.values()))
    if merge and (d / rr.FLIPPED).exists():
        out = {**json.loads((d / rr.FLIPPED).read_text()), **out}
    if out or (d / rr.FLIPPED).exists():
        atomic_write_json(d / rr.FLIPPED, out)
    return n


def told_of(root: Path | None, source: str, chains: set[str]) -> dict[str, str]:
    """{episode: instruction} of these chains."""
    kf = pq.read_table(out_root(root) / source / "keyframes.parquet", columns=["chain_id", "episode_index", "instruction"]).to_pylist() if chains else []
    return {str(e): t for e, t in sorted({(r["episode_index"], r["instruction"]) for r in kf if r["chain_id"] in chains})}


def write_mismatched(root: Path | None, source: str, d: Path, attempts: list[dict], many: bool = False) -> dict[str, str]:
    """{episode: instruction} of the chains whose instruction is another task's by both looks (reason_look), into the file that the loaders read beside a label
    table. An episode with labels is not in it. Too many of them (lk.too_many): refused, unless `many`."""
    if (why := lk.too_many(lk.mismatched(attempts), lk.looked(attempts))) and not many:
        raise SystemExit(f"{source}: {why}")
    gone = told_of(root, source, lk.mismatched(attempts, source) - {c for c, a in best_replies(attempts).items() if not a["errors"]})
    if gone or (d / ends.MISMATCHED).exists():
        atomic_write_json(d / ends.MISMATCHED, gone)
    return gone


def cmd_build(args):
    for s in args.sources.split(","):
        d = out_root(args.root) / s / f"label-{args.run}"
        rows, replies = build_rows(args.root, s, args.run)
        if rows:
            write_parquet(pa.Table.from_pylist(rows), d / "reasoning.parquet")
        attempts = read_jsonl(d / "attempts.jsonl")
        if n := write_flips(d, replies.values()):
            print(f"{s}: {n:,} steps that a repair left wrong -> {d / rr.FLIPPED}, for the drop list", flush=True)
        if gone := write_mismatched(args.root, s, d, attempts, getattr(args, "allow_many", False)):
            print(f"{s}: {len(gone):,} episodes whose instruction is another task's -> {d / ends.MISMATCHED}", flush=True)
        q = quality(rows, replies, attempts)
        atomic_write_json(d / "quality.json", q)
        print(f"{s}: {q['valid']:,} of {q['chains_tried']:,} chains valid ({q['fail_rate']:.1%} failed), "
              f"{q['rows']:,} rows -> {d / 'reasoning.parquet'}", flush=True)
        print(json.dumps({k: v for k, v in q.items() if k != "top_problems_first_try"}, indent=1, default=str))


# ---------------------------------------------------------------- contact sheets

def _font(size):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _wrap_text(draw, text, font, width):
    lines = []
    for para in str(text).split("\n"):
        line = ""
        for w in para.split():
            t = (line + " " + w).strip()
            if draw.textlength(t, font=font) <= width:
                line = t
            else:
                lines.append(line)
                line = w
        lines.append(line)
    return lines


def chain_page(rows, frames: Frames, max_cols=6):
    """One chain: a header, then its task keyframes (frame, effort, subtask, think, the motion text of
    the same keyframe and the memory) side by side, in rows of max_cols."""
    from PIL import Image, ImageDraw
    task = [r for r in rows if r["is_task"]]
    if len(task) > 2 * max_cols:                    # keep the first, the last and an even spread
        keep = np.unique(np.round(np.linspace(0, len(task) - 1, 2 * max_cols)).astype(int))
        task = [task[k] for k in keep]
    W, f, fb = 300, _font(12), _font(13)
    r0 = rows[0]
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    head = (f"{r0['chain_id']}  ({r0['robot']}, {len(rows)} keyframes, {r0['rate']:g} rows/s)\n"
            f"instruction: {r0['instruction']}\nchain task: {r0['chain_task']}   objects: {', '.join(r0['objects'])}\n"
            f"plan: " + " | ".join(f"{k + 1}. {t}" for k, t in enumerate(r0.get("plan") or [])) + "\n"
            f"instruction matches video: {r0['instruction_matches_video']}   done at end: {r0['task_done_at_end']}")
    head_lines = _wrap_text(probe, head, fb, max_cols * W - 10)
    cells = []
    for r in task:
        text = (f"[{r['step_id']}, {r['frame'] / r['rate']:.1f} s] effort {r['effort']}\n"
                f"SUBTASK: {r['subtask']}\nTHINK: {r['think']}\nMOTION: {r['motion']}\n"
                f"HINT: grip {r['gripper']}; move {' / '.join(r['moves'])}\n"
                f"MEMORY: " + " | ".join(x for x in r["memory_out"].split("\n")[1:-1]))
        cells.append((r, _wrap_text(probe, text, f, W - 8)))
    n_rows = (len(cells) + max_cols - 1) // max_cols
    text_h = max((len(c[1]) for c in cells), default=0) * 15 + 6
    H = 10 + len(head_lines) * 17 + n_rows * (256 + text_h + 8)
    page = Image.new("RGB", (max_cols * W, H), "white")
    d = ImageDraw.Draw(page)
    y = 5
    for line in head_lines:
        d.text((5, y), line, fill="black", font=fb)
        y += 17
    for k, (r, lines) in enumerate(cells):
        x, yy = (k % max_cols) * W, y + (k // max_cols) * (256 + text_h + 8)
        im = Image.open(io.BytesIO(frames.jpeg(r["image_shard"], r["image_offset"], r["image_size"]))).convert("RGB")
        page.paste(im.resize((256, 256)), (x + 22, yy))
        for i, line in enumerate(lines):
            d.text((x + 4, yy + 258 + 15 * i), line, fill="black", font=f)
    return page


def cmd_sheet(args):
    from PIL import Image
    dst = out_root(args.root) / args.out
    (dst / "sheets").mkdir(parents=True, exist_ok=True)
    pages, dump = [], []
    for s in args.sources.split(","):
        rows, replies = build_rows(args.root, s, args.run)
        by = collections.defaultdict(list)
        for r in rows:
            by[r["chain_id"]].append(r)
        ids = list(by)
        random.Random(args.seed).shuffle(ids)
        frames = Frames(store(s, args.root) / "frames")
        for cid in ids[:args.chains]:
            page = chain_page(by[cid], frames)
            page.save(dst / "sheets" / f"{cid}.jpg", quality=88)
            pages.append(page)
        for cid in ids:
            dump.append(dict(chain_id=cid, source=s, reply=replies[cid]["reply"], fixes=replies[cid].get("fixes", []),
                             rows=[{k: v for k, v in r.items() if k not in ("raw_reply",)} for r in by[cid]]))
        failed = [dict(chain_id=c, source=s, errors=x["errors"], raw=x["raw"]) for c, x in replies.items() if x["errors"]]
        dump += [dict(failed=True, **f) for f in failed]
    if pages:
        W = max(p.width for p in pages)
        sheet = Image.new("RGB", (W, sum(p.height + 12 for p in pages)), (90, 90, 90))
        y = 0
        for p in pages:
            sheet.paste(p, (0, y))
            y += p.height + 12
        sheet.save(dst / "contact_sheet.jpg", quality=85)
    with open(dst / "chains.json", "w") as fh:
        json.dump(dump, fh, indent=1, default=str)
    print(f"{len(pages)} chain pages -> {dst / 'sheets'}; contact sheet {dst / 'contact_sheet.jpg'}; "
          f"{len(dump)} chains -> {dst / 'chains.json'}", flush=True)


def cmd_status(args):
    p = out_root(args.root) / f"status-{args.run}.json"
    print(p.read_text() if p.exists() else f"no {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("chains", "label", "build", "sheet", "status"))
    ap.add_argument("--root", type=Path, default=None, help="data root (default $OPI_DATA or ~/open-pi-data)")
    ap.add_argument("--source", default="droid", help="chains: the source")
    ap.add_argument("--sources", default="droid,fractal", help="label, build, sheet: comma-separated sources")
    ap.add_argument("--n", type=int, default=None, help="chains: episodes to pick (default SELECT)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan", default=None, help="chains: take the episodes and texts of this reason_more.py plan")
    ap.add_argument("--status-name", default=None, help="label: write status-<name>.json (two processes on one run)")
    ap.add_argument("--hours", type=float, default=None, help="label: stop feeding after this many hours (resumable)")
    ap.add_argument("--give-up-hours", type=float, default=12, help="label: stop after this long with nothing but failures")
    ap.add_argument("--backend", choices=("elm", "ivy"), default="elm", help="label: the labeller (ivy: ivy_backend.py)")
    ap.add_argument("--ivy-project", default=None, help="label --backend ivy: the Ivy project for the videos")
    ap.add_argument("--ivy-floor", type=float, default=6.5, help="label --backend ivy: no new job under this balance (usd)")
    ap.add_argument("--run", default="off", help="the run folder label-<run>")
    ap.add_argument("--max-chains", type=int, default=None, help="label: only the first N chains of each source")
    ap.add_argument("--ids", default=None, help="label: only these chain ids (comma-separated)")
    ap.add_argument("--ask", choices=("sensors", "plain"), default="sensors", help="label: the request with the sensors' additions, or as it was until 26 December")
    ap.add_argument("--no-cloth", action="store_true", help="label: leave out the cloth tasks of the two-arm sources (reason_cloth.py)")
    ap.add_argument("--allow-many", action="store_true", help=f"label, build: go on where more than {lk.SHARE:.0%} of a source's episodes carry another task's instruction")
    ap.add_argument("--retry-failed", action="store_true", help="label: give failed chains a fresh set of tries")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--min-workers", type=int, default=MIN_WORKERS, help="label: the count to drop to on rate limits")
    ap.add_argument("--chains", type=int, default=5, help="sheet: chains per source")
    ap.add_argument("--out", default="pilot", help="sheet: folder under derived/reason-v2/")
    args = ap.parse_args()
    dict(chains=cmd_chains, label=cmd_label, build=cmd_build, sheet=cmd_sheet, status=cmd_status)[args.command](args)


if __name__ == "__main__":
    main()
