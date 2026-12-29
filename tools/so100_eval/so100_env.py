# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5", "pillow==13.0.0"]
# ///
"""A simulated SO-101 on a table, for pick-and-place: the robot half of so100_sim_eval.py.

The arm is MuJoCo Menagerie's robotstudio_so101 (Apache-2.0, pinned below): the maker's own model under LeRobot's present
calibration, with a wrist camera and gripper contacts made for grasping. The SO-100 has the same joints and nearly the
same links. The tables, objects and tasks are made here.

Joints, everywhere in this folder: six numbers, JOINTS, in the units of the arm (ArmUnits):
  degrees   LeRobot's present calibration with use_degrees: 0 in the middle of each joint's range (sim_server.py --so100-arm degrees)
  percent   the same in -100 ... 100 of the range (--so100-arm percent); one unit is SO100_DEGREES, as in training
  old       the calibration before June 2025, in degrees (--so100-arm old): lift = 90 - new lift, elbow = new elbow + 90
The gripper is 0 (shut) ... 100 (open) in all three. Only wire() and unwire() know the server's 7 slots, of which 5 is unused.

One step is one row of a policy chunk: 0.2 s, over which the command moves in a straight line to the row's target. That is
what a row is in training: the last command of its window (06-v2-data/convert.py), of a leader arm that moves smoothly.

Two backends with the same tasks, layouts and success rules: MujocoEnv, and StubEnv, which has the arm's
geometry but no physics and draws a plan of the table (for tests, no download, no graphics).

  uv run tools/so100_eval/so100_env.py --fetch      # the arm's files (23 MB), once, where there is internet
  uv run tools/so100_eval/so100_env.py --signs      # each joint's direction, measured on the model
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
SLOTS = (0, 1, 2, 3, 4, 6)                      # where they sit in the server's 7 numbers (convert.so100)
UNITS = ("degrees", "percent", "old")
SO100_DEGREES = (1.17, 1.031, 0.972, 1.071, 1.8)          # v2_frames.SO100_DEGREES (the test compares them)
# How each joint moves when its number grows, under the present calibration: (sign against the simulator's joint, zero, what one sees).
SIGNS = {
    "shoulder_pan": (1, "straight ahead", "turns clockwise from above, to the arm's right"),
    "shoulder_lift": (1, "middle of the range", "leans forward and down, out of the folded pose at -100"),
    "elbow_flex": (1, "middle of the range", "bends the forearm down; folded at about +96"),
    "wrist_flex": (1, "gripper in line with the forearm", "tips the gripper down"),
    "wrist_roll": (1, "jaws open in the arm's plane", "turns anticlockwise from above when the gripper points down"),
    "gripper": (1, "0 is shut", "opens the jaws"),
}
GRIP_SHUT, GRIP_OPEN = np.degrees(-0.174533), np.degrees(1.7453292)          # the model's jaw joint at 0 and 100
LIMITS = np.degrees([[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806], [-2.74385, 2.84121]])
START = np.array([0.0, -98.0, 95.0, 50.0, 0.0, 2.0])      # degrees: folded, as most recorded episodes start, the jaws just over the table
CONTROL_HZ = 5.0

MENAGERIE = "0b8773ab17a2472e819ac366cd9f73d4df352435"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{MENAGERIE}/robotstudio_so101/"
FILES = {
    "so101.xml": "982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805",
    "assets/base_motor_holder_so101_v1.stl": "8cd2f241037ea377af1191fffe0dd9d9006beea6dcc48543660ed41647072424",
    "assets/base_so101_v2.stl": "bb12b7026575e1f70ccc7240051f9d943553bf34e5128537de6cd86fae33924d",
    "assets/motor_holder_so101_base_v1.stl": "31242ae6fb59d8b15c66617b88ad8e9bded62d57c35d11c0c43a70d2f4caa95b",
    "assets/motor_holder_so101_wrist_v1.stl": "887f92e6013cb64ea3a1ab8675e92da1e0beacfd5e001f972523540545e08011",
    "assets/moving_jaw_so101_gripper_part0_v1.stl": "3a92e115d1934d4c45cff808c4eff2ea10361a137a7f89940033a1f8a821b88c",
    "assets/moving_jaw_so101_gripper_part1_v1.stl": "d10f6c671d26f62988ec95efee9370a0657b5833b3c5f8aad59fd69a87ef2aee",
    "assets/moving_jaw_so101_gripper_v1.stl": "e8a5dc040b98e27453a5b74f9087d1dbca14589cf9a17c4de7868d5ab98413cd",
    "assets/moving_jaw_so101_v1.stl": "785a9dded2f474bc1d869e0d3dae398a3dcd9c0c345640040472210d2861fa9d",
    "assets/rotation_pitch_so101_v1.stl": "9be900cc2a2bf718102841ef82ef8d2873842427648092c8ed2ca1e2ef4ffa34",
    "assets/sts3215_03a_no_horn_v1.stl": "75ef3781b752e4065891aea855e34dc161a38a549549cd0970cedd07eae6f887",
    "assets/sts3215_03a_v1.stl": "a37c871fb502483ab96c256baf457d36f2e97afc9205313d9c5ab275ef941cd0",
    "assets/under_arm_so101_v1.stl": "d01d1f2de365651dcad9d6669e94ff87ff7652b5bb2d10752a66a456a86dbc71",
    "assets/upper_arm_so101_v1.stl": "475056e03a17e71919b82fd88ab9a0b898ab50164f2a7943652a6b2941bb2d4f",
    "assets/waveshare_mounting_plate_so101_v2.stl": "e197e24005a07d01bbc06a8c42311664eaeda415bf859f68fa247884d0f1a6e9",
    "assets/wrist_roll_follower_so101_camera_mount.stl": "58c457b33a26d9c9bb337aa351173e7123f84719a93f486541adef6eba57ae21",
    "assets/wrist_roll_follower_so101_gripper_part0_v1.stl": "370eb470a6ab48b08febcaeb5274d2bcc91246692532ce12c795fb82977def72",
    "assets/wrist_roll_follower_so101_gripper_v1.stl": "65f32debcf265420c0160afe004f8befc5df4b3e578fd59ebaa62eade0371224",
    "assets/wrist_roll_follower_so101_v1.stl": "4b17b410a12d64ec39554abc3e8054d8a97384b2dc4a8d95a5ecb2a93670f5f4",
    "assets/wrist_roll_pitch_so101_v2.stl": "6c7ec5525b4d8b9e397a30ab4bb0037156a5d5f38a4adf2c7d943d6c56eda5ae",
}


# ---------- units ----------
def wire(six) -> np.ndarray:
    """Six joints as the server's 7 numbers, slot 5 empty."""
    six = np.asarray(six, np.float32)
    out = np.zeros((*six.shape[:-1], 7), np.float32)
    out[..., SLOTS] = six
    return out


def unwire(seven) -> np.ndarray:
    return np.asarray(seven, np.float64)[..., SLOTS]


class ArmUnits:
    """Between an arm's own units and degrees of the present calibration, which are the simulator's; the gripper is 0 ... 100 on both sides."""

    def __init__(self, units: str = "degrees"):
        if units not in UNITS:
            raise ValueError(f"units {units!r}: use {', '.join(UNITS)}")
        self.units = units
        self.gain, self.zero = np.ones(6), np.zeros(6)        # degrees = gain * own + zero
        if units == "percent":
            self.gain[:5] = SO100_DEGREES
        elif units == "old":                                  # LeRobot, docs/source/backwardcomp.mdx
            self.gain[1], self.zero[1], self.zero[2] = -1, 90, -90

    def to_degrees(self, own) -> np.ndarray:
        return np.asarray(own, np.float64) * self.gain + self.zero

    def from_degrees(self, deg) -> np.ndarray:
        return (np.asarray(deg, np.float64) - self.zero) / self.gain


def clip_joints(deg) -> np.ndarray:
    """Inside the joints' limits and the gripper's 0 ... 100, as the motors do."""
    d = np.array(deg, np.float64)
    d[..., :5] = np.clip(d[..., :5], *LIMITS.T)
    d[..., 5] = np.clip(d[..., 5], 0, 100)
    return d


# ---------- geometry ----------
PAN = np.array([0.0388, 0.0])                    # the pan axis on the table
SHOULDER = np.array([0.0304, 0.1166])            # the lift axis: out from the pan axis, up
UPPER, FORE = np.array([0.0280, 0.11257]), np.array([0.1349, 0.0052])      # to the elbow, to the wrist, with every joint at 0
HAND, SITE, ROLL0 = 0.15923, 0.012, -2.789       # wrist to between the jaws, that point beside the roll axis, the roll's own offset


def _cw(v, deg):
    """The (out, up) vector v, turned forward and down."""
    a = np.radians(deg)
    return np.array([v[0] * np.cos(a) + v[1] * np.sin(a), -v[0] * np.sin(a) + v[1] * np.cos(a)])


def fk(deg) -> dict:
    """tip (between the jaws), axis (the same height on the roll axis), approach (where the gripper points) and across (from the fixed jaw to the moving one)."""
    pan, lift, elbow, flex, roll = np.asarray(deg, float)[:5]
    out = np.array([np.cos(np.radians(-pan)), np.sin(np.radians(-pan)), 0.0])
    up, left = np.array([0, 0, 1.0]), np.array([-out[1], out[0], 0.0])
    at = lambda v: v[0] * out + v[1] * up
    tilt = lift + elbow + flex
    w = SHOULDER + _cw(UPPER, lift) + _cw(FORE, lift + elbow)
    approach, u = at(_cw([1, 0], tilt)), at(_cw([0, 1], tilt))
    r = np.radians(roll + ROLL0)
    across = np.cos(r) * u + np.sin(r) * left
    axis = np.array([*PAN, 0.0]) + at(w) + HAND * approach
    return dict(tip=axis + SITE * across, axis=axis, approach=approach, across=across)


def ik(axis, tilt: float = 90.0) -> tuple[np.ndarray, float]:
    """(pan, lift, elbow, flex in degrees that bring the roll axis' tip there, the tilt used): as near to `tilt` (90: straight down) as the arm reaches."""
    v = np.asarray(axis, float)[:2] - PAN
    r, pan = np.hypot(*v), -np.degrees(np.arctan2(v[1], v[0]))
    l1, l2 = np.hypot(*UPPER), np.hypot(*FORE)
    ang = lambda x: np.degrees(np.arctan2(x[1], x[0]))
    for t in np.arange(tilt, 29.0, -1.0):
        w = np.array([r, axis[2]]) - HAND * _cw([1, 0], t) - SHOULDER
        d = np.hypot(*w)
        if not abs(l1 - l2) < d < l1 + l2:
            continue
        bend = np.degrees(np.arccos((l1 ** 2 + d ** 2 - l2 ** 2) / (2 * l1 * d)))
        lift = ang(UPPER) - (ang(w) + bend)
        both = ang(FORE) - ang(w - _cw(UPPER, lift))
        q = np.array([pan, lift, both - lift, t - both])
        if np.all((q >= LIMITS[:4, 0]) & (q <= LIMITS[:4, 1])):
            return q, float(t)
    raise ValueError(f"out of reach: {np.round(axis, 3)}")


# ---------- tasks ----------
@dataclass(frozen=True)
class Thing:
    name: str
    shape: str                                   # box | sphere
    half: tuple                                  # half sizes, metres (a sphere: its radius three times)
    color: tuple
    mass: float = 0.02


@dataclass(frozen=True)
class Place:
    name: str
    shape: str                                   # bowl | plate | bin | zone
    inner: float                                 # the object's middle must be this near to the place's (bin, zone: in x and in y)
    outer: float                                 # nothing else starts this near
    color: tuple
    floor: float = 0.0                           # height of what the object rests on
    wall: float = 0.0


@dataclass(frozen=True)
class Task:
    text: str
    thing: Thing
    place: Place
    other: Thing | None = None                   # a second object, not asked for


CUBE = (0.0125,) * 3
BOWL = Place("bowl", "bowl", 0.045, 0.062, (0.93, 0.93, 0.90), 0.004, 0.035)
BIN = Place("bin", "bin", 0.050, 0.080, (0.35, 0.37, 0.42), 0.004, 0.040)
PLATE = Place("plate", "plate", 0.060, 0.072, (0.20, 0.40, 0.75), 0.006, 0.010)
ZONE = Place("zone", "zone", 0.045, 0.064, (0.30, 0.65, 0.35))
RED, BLUE = Thing("red cube", "box", CUBE, (0.80, 0.10, 0.08)), Thing("blue cube", "box", CUBE, (0.10, 0.25, 0.80))
TASKS = {
    "cube_in_bowl": Task("pick up the red cube and place it in the white bowl", RED, BOWL),
    "brick_in_bin": Task("grasp a lego block and put it in the bin", Thing("lego block", "box", (0.016, 0.008, 0.0095), (0.95, 0.75, 0.10), 0.01), BIN),
    "cube_on_plate": Task("put the green cube on the blue plate", Thing("green cube", "box", CUBE, (0.15, 0.60, 0.20)), PLATE),
    "ball_in_bowl": Task("pick up the orange ball and put it in the bowl", Thing("orange ball", "sphere", (0.018,) * 3, (0.95, 0.50, 0.05)), BOWL),
    "red_not_blue": Task("pick up the red cube and place it in the white bowl", RED, BOWL, BLUE),
    "cube_on_square": Task("pick up the blue cube and place it on the green square", BLUE, ZONE),
}


def layout(task: str, lid: int) -> dict:
    """Where everything starts in layout `lid` of a task: the same numbers on every machine. Object and place lie 16 ... 24 cm from
    the pan axis, within 55 degrees to either side, apart from each other and from the jaws of the folded arm, which starts within 2 degrees of START."""
    t = TASKS[task]
    rest, mount = fk(START)["tip"][:2], np.array([0.17, 0.055])          # the folded arm's jaws and its wrist camera
    g = np.random.default_rng(int.from_bytes(hashlib.sha256(f"so100-eval 1|{task}|{lid}".encode()).digest()[:8], "little"))

    def spot():
        r, a = g.uniform(0.16, 0.24), np.radians(g.uniform(-55, 55))
        return PAN + r * np.array([np.cos(a), np.sin(a)])
    while True:
        obj, place, other = spot(), spot(), spot()
        far = lambda a, b, d: np.hypot(*(a - b)) >= d
        clear = far(place, rest, t.place.outer + 0.035) and far(place, mount, t.place.outer) and far(obj, rest, 0.04) and (t.other is None or far(other, rest, 0.04))
        if clear and far(obj, place, t.place.outer + 0.05) and (t.other is None or (far(other, place, t.place.outer + 0.05) and far(other, obj, 0.07))):
            break
    yaw = g.uniform(-45, 45, 2)
    arm = START + np.r_[g.uniform(-2, 2, 5) * [1, 0.5, 0.5, 1, 1], 0]
    return dict(task=task, layout=int(lid), thing=[*obj.tolist(), float(yaw[0])], place=place.tolist(),
                other=[*other.tolist(), float(yaw[1])] if t.other else None, arm=arm.tolist())


# ---------- success ----------
class Progress:
    """How far an episode is, from facts that both backends give many times a second. Each step needs the one before it:
      grasped  both jaws on the object for GRASP seconds without a break
      lifted   grasped, and LIFT above where it started
      placed   after that inside the place, touching what it rests on, let go of and still
      success  placed for HOLD seconds: the episode ends
    pushed: it ended up in the place without being lifted there, which does not count. wrong_grasp: the other object was grasped."""
    GRASP, LIFT, HOLD, STILL = 0.2, 0.03, 1.0, 0.03          # seconds, metres, seconds, metres a second

    def __init__(self, task: Task, place):
        self.task, self.place, self.t = task, np.asarray(place, float), 0.0
        self.held = self.other_held = self.rest = 0.0
        self.first, self.nearest, self.height = {}, np.inf, 0.0
        self.pushed = False

    def inside(self, pos) -> bool:
        p, d = self.task.place, np.asarray(pos[:2]) - self.place
        near = np.hypot(*d) <= p.inner if p.shape in ("bowl", "plate") else np.abs(d).max() <= p.inner
        return bool(near and pos[2] <= p.floor + max(self.task.thing.half) + 0.012)

    def _mark(self, name):
        self.first.setdefault(name, round(self.t, 3))

    def update(self, dt, pos, tip, jaws: bool, touched: bool, speed: float, other_jaws: bool = False):
        """pos: the object's middle; jaws: both on it; touched: any part of the arm on it."""
        self.t += dt
        self.nearest = min(self.nearest, float(np.linalg.norm(np.asarray(pos) - tip)))
        up = pos[2] - self.task.thing.half[2]
        self.height = max(self.height, float(up))
        self.held = self.held + dt if jaws else 0.0
        self.other_held = self.other_held + dt if other_jaws else 0.0
        if self.held >= self.GRASP - 1e-9:
            self._mark("grasped")
            if up >= self.LIFT:
                self._mark("lifted")
        if self.other_held >= self.GRASP - 1e-9:
            self._mark("wrong_grasp")
        rests = self.inside(pos) and not touched and speed < self.STILL
        self.pushed = rests and "lifted" not in self.first
        self.rest = self.rest + dt if rests and "lifted" in self.first else 0.0
        if self.rest > 0:
            self._mark("placed")
        if self.rest >= self.HOLD - 1e-9:
            self._mark("success")

    @property
    def success(self) -> bool:
        return "success" in self.first

    def record(self) -> dict:
        return dict({k: k in self.first for k in ("grasped", "lifted", "placed", "success", "wrong_grasp")}, pushed=bool(self.pushed),
                    first_seconds=dict(self.first), nearest_cm=round(100 * self.nearest, 2), max_height_cm=round(100 * self.height, 2))


# ---------- environments ----------
class TabletopEnv:
    """reset(layout id) and step(six targets in the arm's units) give the observation: state (six numbers in the arm's units), front
    and wrist (480 x 640 x 3 uint8). A backend gives _reset, _advance, _joints and _picture."""
    backend = ""

    def __init__(self, task: str, units: str = "degrees", view: str = "front", hz: float = CONTROL_HZ):
        self.name, self.task, self.units, self.view, self.hz = task, TASKS[task], ArmUnits(units), view, float(hz)

    def reset(self, lid: int) -> dict:
        self.layout = layout(self.name, lid)
        self.progress = Progress(self.task, self.layout["place"])
        self.command, self.steps, self.clipped = clip_joints(self.layout["arm"]), 0, 0
        self._reset()
        return self.observe()

    def step(self, target) -> dict:
        want = self.units.to_degrees(target)
        if want.shape != (6,) or not np.isfinite(want).all():
            raise ValueError(f"a target is six finite numbers, got {target}")
        goal = clip_joints(want)
        self.clipped += bool(np.abs(goal - want).max() > 1e-3)
        self._advance(self.command, goal)
        self.command, self.steps = goal, self.steps + 1
        return self.observe()

    def observe(self) -> dict:
        return dict(state=self.units.from_degrees(self._joints()), front=self._picture(self.view), wrist=self._picture("wrist"))

    def close(self):
        pass


class StubEnv(TabletopEnv):
    """No physics: the arm is where it is told to be, an object between closing jaws sticks to them, and falls straight down when they open."""
    backend = "stub"
    TICKS = 10
    GAP = 0.00152                                # jaw distance per gripper unit, metres

    def _reset(self):
        put = lambda xyz, thing: np.array([*xyz[:2], thing.half[2]]) if thing else None
        self.q = self.command.copy()
        self.pos = {"thing": put(self.layout["thing"], self.task.thing), "other": put(self.layout["other"] or (0, 0), self.task.other)}
        self.holding, self.speed = None, 0.0

    def _joints(self):
        return self.q.copy()

    def _advance(self, a, b):
        things = {"thing": self.task.thing, "other": self.task.other}
        for k in range(1, self.TICKS + 1):
            shutting, self.q = b[5] < a[5], a + (b - a) * k / self.TICKS
            tip, gap, before = fk(self.q)["tip"], self.GAP * self.q[5], self.pos["thing"].copy()
            if self.holding:
                th = things[self.holding]
                if gap > 2 * min(th.half) + 0.004:
                    self._drop(self.holding, th)
                else:
                    self.pos[self.holding] = tip + self.grip
            elif shutting:
                for n, th in things.items():
                    if th and gap <= 2 * min(th.half) + 0.002 and np.linalg.norm(self.pos[n] - tip) < 0.02:
                        self.holding, self.grip = n, self.pos[n] - tip
                        break
            dt = 1 / self.hz / self.TICKS
            speed = float(np.linalg.norm(self.pos["thing"] - before)) / dt
            mine = self.holding == "thing"
            self.progress.update(dt, self.pos["thing"], tip, mine, mine, speed, self.holding == "other")

    def _drop(self, n, th):
        self.holding = None
        self.pos[n][2] = th.half[2]
        if self.progress.inside(self.pos[n]):
            self.pos[n][2] += self.task.place.floor

    def _picture(self, view):
        from PIL import Image, ImageDraw
        f = fk(self.q)
        mid, scale = (f["tip"][:2], 2400) if view == "wrist" else (np.array([0.2, 0.0]), 1100)
        xy = lambda p: (320 - (p[1] - mid[1]) * scale, 240 - (p[0] - mid[0]) * scale)          # ahead is up, the arm's right is right
        im = Image.new("RGB", (640, 480), (196, 178, 150))
        d, rgb = ImageDraw.Draw(im), lambda c: tuple(int(255 * x) for x in c)

        def blob(p, r, c, round_=True):
            x, y = xy(p)
            (d.ellipse if round_ else d.rectangle)((x - r * scale, y - r * scale, x + r * scale, y + r * scale), fill=rgb(c))
        pl = self.task.place
        blob(self.layout["place"], pl.inner, pl.color, pl.shape in ("bowl", "plate"))
        for n, th in (("other", self.task.other), ("thing", self.task.thing)):
            if th:
                blob(self.pos[n], th.half[0] * (1 + 2 * self.pos[n][2]), th.color, th.shape == "sphere")
        half = f["across"] * self.GAP * self.q[5] / 2
        d.line([xy(PAN), xy(f["tip"])], fill=(60, 60, 60), width=14)
        for s in (-1, 1):
            blob(f["tip"] + s * half, 0.004, (0.1, 0.1, 0.1))
        return np.asarray(im).copy()


VIEWS = {                                        # camera position, what it looks at, vertical field of view
    "front": ((0.66, 0.0, 0.44), (0.17, 0.0, 0.04), 46),           # opposite the arm, as most community sets
    "side": ((0.30, -0.56, 0.36), (0.18, 0.0, 0.04), 46),          # from the arm's right
    "top": ((0.20, 0.0, 0.70), (0.201, 0.0, 0.0), 46),             # from above, ahead is up
}


class MujocoEnv(TabletopEnv):
    backend = "mujoco"
    TRACK = 5                                    # physics steps (5 ms) between two looks at the progress

    def __init__(self, task, units="degrees", view="front", hz=CONTROL_HZ, assets=None):
        super().__init__(task, units, view, hz)
        if sys.platform == "linux" and not os.environ.get("DISPLAY"):
            os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco
        self.mj = mujoco
        self.model = self._scene(fetch(assets)).compile()
        self.data = mujoco.MjData(self.model)
        self.joint = [self.model.joint(j).qposadr[0] for j in JOINTS]
        self.motor = [self.model.actuator(j).id for j in JOINTS]
        self.body = {n: self.model.body(n).id for n in ("gripper", "moving_jaw_so101_v1", "place", "thing", *(["other"] if self.task.other else []))}
        self.arm = self._below(self.model.body("base").id)
        self.jaw = {self.body["gripper"]: 0, self.body["moving_jaw_so101_v1"]: 1}
        self.substeps = round(1 / self.hz / self.model.opt.timestep)
        self.renderer = None

    def _below(self, root):
        out = {root}
        for b in range(root + 1, self.model.nbody):
            if self.model.body_parentid[b] in out:
                out.add(b)
        return out

    def _scene(self, xml: Path):
        mj, s = self.mj, self.mj.MjSpec.from_file(str(xml))
        G, w = mj.mjtGeom, s.worldbody
        s.visual.global_.offwidth, s.visual.global_.offheight = 640, 480
        s.visual.headlight.ambient, s.visual.headlight.diffuse, s.visual.headlight.specular = [0.38] * 3, [0.22] * 3, [0.0] * 3
        s.visual.quality.shadowsize = 4096
        s.stat.extent, s.stat.center = 1.0, [0.2, 0, 0.1]
        s.visual.map.znear, s.visual.map.zfar = 0.004, 10          # metres now: by the room's own size the wrist camera would not see the jaws or what they hold
        w.add_light(pos=[0.5, -0.5, 1.6], dir=[-0.25, 0.3, -1], diffuse=[0.42] * 3, specular=[0.1] * 3, castshadow=True)
        w.add_geom(name="table", type=G.mjGEOM_BOX, size=[0.6, 0.6, 0.02], pos=[0.25, 0, -0.02], rgba=[0.77, 0.70, 0.59, 1], friction=[1, 0.005, 0.0005])
        for k, (pos, size) in enumerate((((-0.7, 0, 0.3), (0.01, 2, 1.3)), ((0, 1.4, 0.3), (2, 0.01, 1.3)), ((0, -1.4, 0.3), (2, 0.01, 1.3)), ((0, 0, -0.75), (2, 2, 0.01)))):
            w.add_geom(name=f"room{k}", type=G.mjGEOM_BOX, pos=pos, size=size, rgba=[0.72, 0.73, 0.74, 1], contype=0, conaffinity=0)
        for name, (pos, at, fovy) in VIEWS.items():
            z = np.subtract(pos, at) / np.linalg.norm(np.subtract(pos, at))
            x = np.cross([0, 0, 1.0], z)
            x /= np.linalg.norm(x)
            w.add_camera(name=name, pos=pos, xyaxes=[*x, *np.cross(z, x)], fovy=fovy)
        for part in ("lower_arm", "wrist", "gripper"):          # the model's boxes are coarse: folded, they would push the elbow 5 degrees out of its rest
            s.add_exclude(bodyname1="shoulder", bodyname2=part)
        self._add_place(w.add_body(name="place"), G)
        for name, th in (("thing", self.task.thing), ("other", self.task.other)):
            if th:
                b = w.add_body(name=name, pos=[0.5, 0.4, 0.05])
                b.add_freejoint()
                b.add_geom(name=name, type=G.mjGEOM_BOX if th.shape == "box" else G.mjGEOM_SPHERE, size=th.half, mass=th.mass, rgba=[*th.color, 1],
                           condim=6, friction=[1, 0.005, 0.0005], solref=[0.01, 1])
        return s

    def _add_place(self, b, G):
        """The place does not move: a bowl pushed over the table would change the task."""
        p, c = self.task.place, [*self.task.place.color, 1]
        if p.shape == "zone":
            b.add_geom(name="place", type=G.mjGEOM_BOX, size=[p.inner, p.inner, 0.0004], pos=[0, 0, 0.0004], rgba=c, contype=0, conaffinity=0)
            return
        mid = p.floor / 2
        if p.shape == "bin":
            r, h = p.inner + 0.004, p.wall / 2
            b.add_geom(name="place", type=G.mjGEOM_BOX, size=[r, r, mid], pos=[0, 0, mid], rgba=c)
            for k, (x, y) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
                b.add_geom(name=f"wall{k}", type=G.mjGEOM_BOX, size=[0.002 if x else r, 0.002 if y else r, h], pos=[x * r, y * r, h], rgba=c)
            return
        n, r = 24, p.outer - 0.004                # bowl and plate: a disc and a ring of small walls
        b.add_geom(name="place", type=G.mjGEOM_CYLINDER, size=[r, mid, 0], pos=[0, 0, mid], rgba=c)
        for k in range(n):
            a = 2 * np.pi * k / n
            b.add_geom(name=f"wall{k}", type=G.mjGEOM_BOX, size=[0.002, r * np.tan(np.pi / n) + 0.0005, p.wall / 2], pos=[r * np.cos(a), r * np.sin(a), p.wall / 2],
                       quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], rgba=c)

    @staticmethod
    def _sim(deg):
        """The six joints in the simulator's radians."""
        d = np.array(deg, float)
        d[5] = GRIP_SHUT + d[5] / 100 * (GRIP_OPEN - GRIP_SHUT)
        return np.radians(d)

    def _joints(self):
        d = np.degrees(self.data.qpos[self.joint])
        d[5] = np.clip((d[5] - GRIP_SHUT) / (GRIP_OPEN - GRIP_SHUT) * 100, 0, 100)
        return d

    def _reset(self):
        mj, m, d = self.mj, self.model, self.data
        m.body_pos[self.body["place"]][:2] = self.layout["place"]
        mj.mj_resetData(m, d)
        d.qpos[self.joint] = d.ctrl[self.motor] = self._sim(self.command)
        for name, th in (("thing", self.task.thing), ("other", self.task.other)):
            if th:
                x, y, yaw = self.layout[name]
                a = np.radians(yaw) / 2
                d.joint(m.body_jntadr[self.body[name]]).qpos[:] = [x, y, th.half[2] + 0.0005, np.cos(a), 0, 0, np.sin(a)]
        mj.mj_forward(m, d)
        for _ in range(100):                      # half a second to settle, before the episode's clock starts
            mj.mj_step(m, d)

    def _touches(self, name):
        """(both jaws are on it, any part of the arm is)."""
        me, seen, arm, m = self.body[name], set(), False, self.model
        for c in self.data.contact[: self.data.ncon]:
            pair = [int(m.geom_bodyid[g]) for g in c.geom]
            if me in pair and c.dist <= 0.0005:
                other = pair[0] if pair[1] == me else pair[1]
                arm |= other in self.arm
                if other in self.jaw:
                    seen.add(self.jaw[other])
        return len(seen) == 2, arm

    def _advance(self, a, b):
        mj, m, d = self.mj, self.model, self.data
        for k in range(1, self.substeps + 1):
            d.ctrl[self.motor] = self._sim(a + (b - a) * k / self.substeps)
            mj.mj_step(m, d)
            if k % self.TRACK == 0:
                jaws, touched = self._touches("thing")
                other = self._touches("other")[0] if self.task.other else False
                speed = float(np.linalg.norm(d.cvel[self.body["thing"]][3:]))
                self.progress.update(self.TRACK * m.opt.timestep, d.xpos[self.body["thing"]], d.site("gripperframe").xpos, jaws, touched, speed, other)

    def _picture(self, view):
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, 480, 640)
        self.renderer.update_scene(self.data, camera="wrist_cam" if view == "wrist" else view)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def make_env(backend: str, task: str, **kw) -> TabletopEnv:
    return {"mujoco": MujocoEnv, "stub": StubEnv}[backend](task, **kw)


# ---------- a scripted hand, to show that a task can be done ----------
def expert(task: str, lay: dict, hz: float = CONTROL_HZ) -> np.ndarray:
    """[steps, 6] targets in degrees that do a layout's task open loop, from where everything starts. It shows that the
    layouts are in reach and that the success rules can be met; it is no baseline."""
    t = TASKS[task]
    (x, y, yaw), th, pl = lay["thing"], t.thing, t.place
    half = th.half[1]                             # the jaws close over the short side, the object's own y
    pan = -np.degrees(np.arctan2(y - PAN[1], x - PAN[0]))
    if th.shape == "sphere":
        roll = 0.0
    else:
        turn = 90 if th.half[0] == th.half[1] else 180
        roll = (yaw + 90 + pan - ROLL0 + turn / 2) % turn - turn / 2          # the smallest turn that lines the jaws up
    a = np.radians(-pan + roll + ROLL0)
    grasp = np.array([x, y]) + (0.002 - half) * np.array([np.cos(a), np.sin(a)])        # beside the roll axis: the fixed jaw stands still
    hold, wide = max(0.0, 2 * half / StubEnv.GAP - 8), 2 * half / StubEnv.GAP + 26
    low, high = max(0.009, min(th.half[2], 0.016)), 0.085
    place = np.asarray(lay["place"], float)
    release = pl.floor + th.half[2] + (0.018 if pl.wall > 0.02 else 0.006)

    def joints(xy, z, grip):
        return np.r_[ik([*xy, z])[0], roll, grip]
    rows, at = [], np.array(lay["arm"], float)

    def joint_move(goal, sec):
        nonlocal at
        n = round(sec * hz)
        s = np.linspace(0, 1, n + 1)[1:]
        rows.extend(at + (goal - at) * (v * v * (3 - 2 * v)) for v in s)
        at = goal

    def vertical(xy, z0, z1, grip, sec):
        nonlocal at
        rows.extend(joints(xy, z, grip) for z in np.linspace(z0, z1, round(sec * hz) + 1)[1:])
        at = rows[-1]
    joint_move(np.r_[at[0], ik([PAN[0] + 0.16, 0, 0.125])[0][1:], at[4:]], 1.2)        # up first, over whatever stands in the way
    joint_move(joints(grasp, high, wide), 1.6)
    vertical(grasp, high, low, wide, 1.4)
    joint_move(joints(grasp, low, hold), 1.0)
    vertical(grasp, low, high, hold, 1.2)
    joint_move(joints(place, high, hold), 2.0)
    vertical(place, high, release, hold, 1.2)
    joint_move(joints(place, release, wide), 0.8)
    vertical(place, release, high, wide, 1.0)
    return np.stack(rows)


# ---------- the arm's files ----------
def asset_dir(folder=None) -> Path:
    return Path(folder or os.environ.get("OPI_SO101_ASSETS") or f"~/.cache/open-pi/so101-{MENAGERIE[:10]}").expanduser()


def assets_ready(folder=None) -> bool:
    return all((asset_dir(folder) / f).exists() for f in FILES)


def fetch(folder=None, download=False) -> Path:
    """The arm's MJCF; every file is compared with its hash. Missing files are downloaded only with download=True (so100_env.py --fetch);
    otherwise a missing file stops the run, so an ordinary eval never goes online."""
    d = asset_dir(folder)
    for name, want in FILES.items():
        f = d / name
        if not f.exists() and not download:
            raise SystemExit(f"{f} is missing. Run `so100_env.py --fetch` once (where there is internet) or point $OPI_SO101_ASSETS at the folder")
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(URL + name, timeout=60) as r:
                    data = r.read()
            except OSError as e:
                raise SystemExit(f"{name}: {e}. Run `so100_env.py --fetch` where there is internet and point $OPI_SO101_ASSETS at the folder")
            tmp = f.with_name(f"{f.name}.{os.getpid()}.part")
            tmp.write_bytes(data)
            tmp.replace(f)
        got = hashlib.sha256(f.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{f} is not the pinned file (sha256 {got[:12]}, not {want[:12]}); delete it and fetch again")
    return d / "so101.xml"


def signs(folder=None) -> dict[str, dict]:
    """Each joint moved by +20 from a pose with the gripper down, on the MuJoCo model: where the point between the jaws goes, how the gripper
    tilts and turns, and the jaws' distance."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(fetch(folder)))
    d = mujoco.MjData(m)

    def look(deg):
        d.qpos[[m.joint(j).qposadr[0] for j in JOINTS]] = MujocoEnv._sim(deg)
        mujoco.mj_forward(m, d)
        R = d.body("gripper").xmat.reshape(3, 3)
        return dict(tip=d.site("gripperframe").xpos.copy(), approach=-R[:, 2], across=R[:, 0].copy(),
                    gap=float(np.linalg.norm(d.geom("moving_jaw_sph_tip1").xpos - d.geom("fixed_jaw_sph_tip1").xpos)))
    base = np.array([0.0, -20, 20, 90, 0, 20])
    a, out = look(base), {}
    for k, j in enumerate(JOINTS):
        b = look(base + 20 * np.eye(6)[k])
        tilt = lambda v: np.degrees(np.arctan2(-v["approach"][2], v["approach"][0]))
        turn = np.degrees(np.arctan2(*b["across"][1::-1]) - np.arctan2(*a["across"][1::-1]))
        out[j] = dict(tip_cm=(100 * (b["tip"] - a["tip"])).round(2).tolist(), tilt_down=round(float(tilt(b) - tilt(a)), 1), turn_anticlockwise=round(float(turn), 1),
                      gap_mm=round(1000 * (b["gap"] - a["gap"]), 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--signs", action="store_true")
    ap.add_argument("--assets", default=None, help="folder of the arm's files (default $OPI_SO101_ASSETS, else ~/.cache/open-pi)")
    a = ap.parse_args()
    if a.fetch or not a.signs:
        print(f"the arm's files are in {fetch(a.assets, download=a.fetch).parent}")
    if a.signs:
        for j, r in signs(a.assets).items():
            print(f"+20 {j:<14} {r}   {SIGNS[j][2]}")


if __name__ == "__main__":
    main()
