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

The evaluator's scene is the default and does not change. Two options, both off, change what MujocoEnv shows:
  room_closed=True             adds the wall ahead of the arm and a ceiling. Without them the wrist camera, when it looks up or ahead, sees black
  rand=random_scene(...)       one drawn scene for one layout: surfaces, light, cameras, arm and object colours and sizes, extra objects, friction,
                               motor gain and the scripted hand's tilt and speed. sim_gen.py makes training episodes with it

  uv run tools/so100_eval/so100_env.py --fetch      # the arm's files (23 MB), once, where there is internet
  uv run tools/so100_eval/so100_env.py --signs      # each joint's direction, measured on the model
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass, replace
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


def layout(task: str, lid: int, spec: Task | None = None) -> dict:
    """Where everything starts in layout `lid` of a task: the same numbers on every machine. Object and place lie 16 ... 24 cm from
    the pan axis, within 55 degrees to either side, apart from each other and from the jaws of the folded arm, which starts within 2 degrees of START.
    spec: the task with other sizes (random_scene); its places then keep their distance by those."""
    t = spec or TASKS[task]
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


# ---------- drawn scenes, for training data ----------
BACKGROUNDS = Path(__file__).resolve().parents[1] / "sim_practice" / "backgrounds"          # photos of tables (Poly Haven, CC0), see backgrounds.py there
COLOURS = {"red": (0.80, 0.10, 0.08), "blue": (0.10, 0.25, 0.80), "green": (0.15, 0.60, 0.20), "yellow": (0.95, 0.80, 0.10), "orange": (0.95, 0.47, 0.05),
           "purple": (0.45, 0.15, 0.65), "pink": (0.95, 0.50, 0.68), "white": (0.93, 0.93, 0.90), "black": (0.06, 0.06, 0.07), "brown": (0.40, 0.23, 0.11),
           "grey": (0.45, 0.46, 0.48)}
PLAIN = {"cube_in_bowl": ("red", "white"), "brick_in_bin": ("yellow", "grey"), "cube_on_plate": ("green", "blue"), "ball_in_bowl": ("orange", "white"),
         "red_not_blue": ("red", "white"), "cube_on_square": ("blue", "green")}          # the colours of TASKS, by name: the object's, the place's
_INTO = ("put the {c} THING in the {p} PLACE", "grab the {c} THING and drop it into the {p} PLACE", "place the {c} THING inside the {p} PLACE",
         "move the {c} THING into the {p} PLACE", "take the {c} THING and put it in the {p} PLACE", "pick the {c} THING up and put it into the PLACE",
         "the {c} THING goes in the {p} PLACE")
_ONTO = ("place the {c} THING on the {p} PLACE", "grab the {c} THING and set it on the {p} PLACE", "move the {c} THING onto the {p} PLACE",
         "take the {c} THING and put it on the {p} PLACE", "pick up the {c} THING and put it down on the {p} PLACE", "put the {c} THING onto the PLACE",
         "the {c} THING goes on the {p} PLACE")
_say = lambda first, rest, thing, place: (first, *(x.replace("THING", thing).replace("PLACE", place) for x in rest))
PHRASES = {                                      # eight ways to ask; the first is the evaluator's, with the colours of the scene
    "cube_in_bowl": _say("pick up the {c} cube and place it in the {p} bowl", _INTO, "cube", "bowl"),
    "brick_in_bin": _say("grasp a lego block and put it in the bin", _INTO, "lego block", "bin"),
    "cube_on_plate": _say("put the {c} cube on the {p} plate", _ONTO, "cube", "plate"),
    "ball_in_bowl": _say("pick up the {c} ball and put it in the bowl", _INTO, "ball", "bowl"),
    "red_not_blue": _say("pick up the {c} cube and place it in the {p} bowl", _INTO, "cube", "bowl"),
    "cube_on_square": _say("pick up the {c} cube and place it on the {p} square", _ONTO, "cube", "square"),
}


def surface(s: dict) -> np.ndarray:
    """A drawn surface as a picture, [h, w, 3] uint8, that tiles without a seam."""
    g, a = np.random.default_rng(s["seed"]), np.array(s["rgb"])
    if s["kind"] == "plain":
        pic = np.ones((8, 8, 3)) * a
    elif s["kind"] == "checker":
        pic = np.where((np.indices((64, 64)) // 32).sum(0)[..., None] % 2, a, np.array(s["rgb2"]))
    elif s["kind"] == "noise":                   # soft spots of several sizes between two colours
        from PIL import Image
        v = sum(np.asarray(Image.fromarray(g.random((n, n)).astype(np.float32)).resize((256, 256), Image.Resampling.BICUBIC)) / k
                for k, n in enumerate(s["grains"], 1))
        v = np.clip((v - v.mean()) / (4 * v.std() + 1e-6) + 0.5, 0, 1)[..., None]
        pic = a * v + np.array(s["rgb2"]) * (1 - v)
    else:                                        # the table's part of a photo: above 42% of the height some show their wall
        from PIL import Image
        im = Image.open(BACKGROUNDS / s["file"]).convert("RGB")
        pic = np.asarray(im.crop((0, int(0.42 * im.height), im.width, im.height)).resize((512, 256), Image.Resampling.BICUBIC)) / 255 * a
    if s["kind"] in ("noise", "photo"):
        pic = np.concatenate([pic, pic[::-1]])
        pic = np.concatenate([pic, pic[:, ::-1]], 1)
    return np.ascontiguousarray(np.clip(255 * pic, 0, 255).astype(np.uint8))


def _surface(g, metres, soft=False) -> dict:
    """Draw one. metres: the range of what one tile covers; soft: pale, as most walls."""
    kind = str(g.choice(["photo", "plain", "checker", "noise"], p=[0.3, 0.45, 0.05, 0.2] if soft else [0.5, 0.2, 0.1, 0.2]))
    grey = g.uniform(0.5, 0.95) if soft else g.uniform(0.25, 0.95)
    tone = lambda spread: np.clip(grey + g.uniform(-spread, spread, 3), 0.05, 1).round(3).tolist()
    s = dict(kind=kind, seed=int(g.integers(2 ** 31)), metres=round(float(g.uniform(*metres)), 3), rgb=tone(0.1 if soft else 0.18))
    if kind == "photo":
        s.update(file=f"bg-{g.integers(16):02d}.jpg", rgb=g.uniform(0.75, 1.1, 3).round(3).tolist())
    elif kind == "checker":
        s.update(rgb2=tone(0.3), metres=round(s["metres"] / 4, 3))
    elif kind == "noise":
        s.update(rgb2=tone(0.3), grains=[int(x) for x in g.choice([3, 6, 12, 40, 120], 3, replace=False)])
    return s


def view_of(pos, at, roll=0.0, up=(0, 0, 1.0)) -> list[float]:
    """xyaxes of a camera at pos that looks at `at`, turned by `roll` degrees."""
    z = np.subtract(pos, at) / np.linalg.norm(np.subtract(pos, at))
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y, r = np.cross(z, x), np.radians(roll)
    return [*(x * np.cos(r) + y * np.sin(r)).tolist(), *(y * np.cos(r) - x * np.sin(r)).tolist()]


def in_view(cam: dict, points, margin=0.0) -> bool:
    """Are all the points in a 4:3 camera's picture, `margin` (a share of the half size) inside its edge?"""
    x, y = np.reshape(cam["xyaxes"], (2, 3))
    p = (np.asarray(points, float) - cam["pos"]) @ np.stack([x, y, np.cross(x, y)], 1)
    half = np.tan(np.radians(cam["fovy"]) / 2)
    return bool((p[:, 2] < 0).all() and (np.abs(p[:, :2]) <= -p[:, 2:] * half * np.array([4 / 3, 1]) * (1 - margin)).all())


def _camera(g, family, see) -> dict:
    """A place for the main camera: in front of the arm, above it or at its side, with the points `see` in the picture."""
    while True:
        at, dist, roll = np.array([0.18, 0, 0.04]) + g.uniform(-0.04, 0.04, 3), g.uniform(0.5, 0.9), g.uniform(-4, 4)
        if family == "top":
            lean, turn, up = np.radians(g.uniform(0, 20)), g.uniform(0, 2 * np.pi), (1.0, 0, 0)          # ahead is up, as in VIEWS
            pos = at + dist * np.array([np.sin(lean) * np.cos(turn), np.sin(lean) * np.sin(turn), np.cos(lean)])
        else:
            high, turn, up = g.uniform(0.25, 0.65), np.radians(g.uniform(-35, 35) + (0 if family == "front" else 90 * g.choice([-1, 1]))), (0, 0, 1.0)
            rise = high - at[2]
            if rise > 0.85 * dist:
                continue
            flat = np.sqrt(dist ** 2 - rise ** 2)
            pos = np.array([at[0] + flat * np.cos(turn), at[1] + flat * np.sin(turn), high])
        cam = dict(family=family, pos=pos.tolist(), at=at.tolist(), xyaxes=view_of(pos, at, roll, up), fovy=float(g.uniform(40, 70)))
        if in_view(cam, see, 0.05):
            return cam


def random_scene(name: str, lid: int, seed: int, family: str | None = None) -> dict:
    """Everything that MujocoEnv(name, rand=...) needs for one episode of layout `lid`, drawn from `seed`: the task with its sizes, colours and text, the
    layout with extra objects and the start, the look, the physics and the scripted hand's motion. family: front | top | side, else drawn 60 : 20 : 20.
    The same arguments give the same scene on every machine."""
    g, base = np.random.default_rng([101, seed, lid, list(TASKS).index(name)]), TASKS[name]
    kinds = [str(x) for x in g.permutation(list(COLOURS))]
    (c, p), rest = kinds[:2], kinds[2:]
    paint = lambda n: tuple(np.clip(np.array(COLOURS[n]) + g.uniform(-0.04, 0.04, 3), 0, 1).round(3).tolist())
    scale, mass = float(g.uniform(0.8, 1.25)), float(g.uniform(0.7, 1.3))

    def thing(t, colour):
        half = (float(g.uniform(0.010, 0.015)),) * 3 if t.half == CUBE else t.half
        return replace(t, name=f"{colour} {t.name.split(' ', 1)[1] if t.name.split()[0] in COLOURS else t.name}", half=half, color=paint(colour), mass=t.mass * mass)
    place = replace(base.place, color=paint(p))
    if place.shape in ("bowl", "plate"):
        place = replace(place, inner=place.inner * scale, outer=place.outer * scale)
    say = int(g.integers(8))
    spec = Task(PHRASES[name][say].format(c=c, p=p), thing(base.thing, c), place, thing(base.other, rest[0]) if base.other else None)
    roomy = replace(spec, place=replace(place, outer=max(place.outer, base.place.outer)))
    lay = layout(name, lid, roomy)
    lay["above"] = bool(g.random() < 0.2)
    while lay["above"]:                              # a hand that is over the table already
        r, a, high = g.uniform(0.14, 0.24), np.radians(g.uniform(-50, 50)), g.uniform(0.10, 0.20)
        try:
            lay["arm"] = [*ik([PAN[0] + r * np.cos(a), PAN[1] + r * np.sin(a), high], g.uniform(60, 90))[0].tolist(), float(g.uniform(-45, 45)), float(g.uniform(0, 50))]
            break
        except ValueError:
            continue

    # extra objects: off the way from the object to its place, and away from the jaws and the camera of the folded arm
    obj, goal, things, spots = np.array(lay["thing"][:2]), np.array(lay["place"]), [], []
    keep_off = [(obj, 0.09), (goal, place.outer + 0.05), (fk(START)["tip"][:2], 0.07), (np.array([0.17, 0.055]), 0.07), (PAN, 0.14)]
    keep_off += [(np.array(lay["other"][:2]), 0.07)] if lay["other"] else []
    # no second block where the text does not say which one, and none beside the cube and its bowl: that scene is red_not_blue, a held-out test
    shapes = ["sphere", "cylinder", "box"][: 2 if name == "cube_in_bowl" or "{c}" not in PHRASES[name][say] else 3]
    for colour in rest[1: 1 + int(g.integers(3))]:
        for _ in range(200):
            xy = g.uniform([0.02, -0.32], [0.42, 0.32])
            on = np.clip(np.dot(xy - obj, goal - obj) / np.dot(goal - obj, goal - obj), 0, 1)
            if all(np.hypot(*(xy - q)) >= d for q, d in keep_off) and np.hypot(*(xy - obj - on * (goal - obj))) >= 0.08:
                shape, r = str(g.choice(shapes)), g.uniform(0.010, 0.018, 3).tolist()
                half = (r[0],) * 3 if shape == "sphere" else (r[0], r[0], r[2]) if shape == "cylinder" else tuple(r)
                things.append(Thing(f"{colour} {shape}", shape, half, paint(colour), 0.02 * float(g.uniform(0.7, 1.3))))
                spots.append([*xy.tolist(), float(g.uniform(-45, 45))])
                keep_off.append((xy, 0.06))
                break
    lay["extras"] = spots

    # surfaces; on a table of its own colour an object could not be seen
    while True:
        table = _surface(g, (0.5, 1.2))
        mean = surface(table).reshape(-1, 3).mean(0) / 255
        if all(np.linalg.norm(mean - x.color) > 0.25 for x in (spec.thing, place)):
            break
    flat, back, ahead, side = float(g.uniform(0.5, 0.75)), float(g.uniform(0.5, 0.9)), float(g.uniform(1.3, 1.9)), float(g.uniform(1.1, 1.5))
    h = 0.5 ** 0.5                                   # a wall is a floor turned up, so that its picture lies on its face
    sizes = dict(table=dict(pos=[0.25, 0, -0.02], size=[flat, flat, 0.02]), room0=dict(pos=[-back, 0, 0.6], size=[1.4, 2, 0.01], quat=[h, 0, h, 0]),
                 room1=dict(pos=[0, side, 0.6], size=[2, 1.4, 0.01], quat=[h, h, 0, 0]), room2=dict(pos=[0, -side, 0.6], size=[2, 1.4, 0.01], quat=[h, h, 0, 0]),
                 room3=dict(pos=[0, 0, -0.75], size=[2, 2, 0.01]), room4=dict(pos=[ahead, 0, 0.6], size=[1.4, 2, 0.01], quat=[h, 0, h, 0]),
                 room5=dict(pos=[0, 0, 2.0], size=[2, 2, 0.01]))
    while True:                                      # each light 0.5 ... 1.6 times the evaluator's; together neither so dark nor so bright that a camera would adjust
        ambient, head, lamp = (float(v * g.uniform(0.5, 1.6)) for v in (0.38, 0.22, 0.42))
        if 0.8 <= ambient + head + lamp <= 1.3:
            break
    pos = np.array([0.5, -0.5, 1.6]) + g.uniform([-0.6, -0.3, -0.4], [0.4, 1.3, 0.25])
    aim = np.array([0.2, 0, 0]) + g.uniform(-0.2, 0.2, 3) * [1, 1, 0]
    light = dict(ambient=ambient, headlight=head, diffuse=(lamp * g.uniform(0.85, 1.1, 3)).tolist(), pos=pos.tolist(), dir=((aim - pos) / np.linalg.norm(aim - pos)).tolist(),
                 shadows=bool(g.random() < 0.8))
    links = np.clip(np.array(COLOURS[str(g.choice(list(COLOURS)))]) + g.uniform(-0.08, 0.08, 3), 0.03, 1)
    jaws = np.clip(np.array(COLOURS[str(g.choice(list(COLOURS)))]) + g.uniform(-0.08, 0.08, 3), 0.03, 1) if g.random() < 0.25 else links
    around = [[goal[0] + place.outer * x, goal[1] + place.outer * y, 0.02] for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    cam = _camera(g, family or str(g.choice(["front", "top", "side"], p=[0.6, 0.2, 0.2])), [[*obj, 0.0], [*obj, 0.06], *around])
    look = dict(table=table, walls=_surface(g, (0.8, 2.0), True), front=_surface(g, (0.8, 2.0), True), floor=_surface(g, (0.8, 2.0)),
                ceiling=dict(_surface(g, (1, 2), True), kind="plain", rgb=[round(float(g.uniform(0.6, 0.95)), 3)] * 3), sizes=sizes, light=light, camera=cam,
                wrist=dict(shift=g.uniform(-0.005, 0.005, 3).tolist(), turn=g.uniform(-5, 5, 3).tolist(), fovy=float(g.uniform(-10, 10))),
                arm=dict(links=links.tolist(), jaws=jaws.tolist()))
    return dict(name=name, task=spec, colours=[c, p], phrase=say, layout=lay, extras=things, look=look,
                physics=dict(friction=float(g.uniform(0.7, 1.3)), mass=mass, gain=float(g.uniform(0.7, 1.3))),
                motion=dict(tilt=float(g.uniform(60, 90)), speed=float(g.uniform(0.7, 1.3))))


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

    def __init__(self, task: str, units: str = "degrees", view: str = "front", hz: float = CONTROL_HZ, rand: dict | None = None):
        self.name, self.task, self.units, self.view, self.hz = task, TASKS[task], ArmUnits(units), view, float(hz)
        self.rand = rand                             # random_scene()'s, for one layout; view "scene" is its camera
        if rand:
            if rand["name"] != task:
                raise ValueError(f"the scene was drawn for {rand['name']}, not for {task}")
            self.task = rand["task"]

    def reset(self, lid: int) -> dict:
        if self.rand and lid != self.rand["layout"]["layout"]:
            raise ValueError(f"the scene was drawn for layout {self.rand['layout']['layout']}, not for {lid}")
        self.layout = self.rand["layout"] if self.rand else layout(self.name, lid)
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

    def __init__(self, task, units="degrees", view="front", hz=CONTROL_HZ, assets=None, room_closed=False, rand=None):
        super().__init__(task, units, view, hz, rand)
        self.room_closed = bool(room_closed or rand)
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
        if rand:
            self._vary()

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
        room = (((-0.7, 0, 0.3), (0.01, 2, 1.3)), ((0, 1.4, 0.3), (2, 0.01, 1.3)), ((0, -1.4, 0.3), (2, 0.01, 1.3)), ((0, 0, -0.75), (2, 2, 0.01)))
        if self.room_closed:                         # the same walls up to a ceiling above the lamp, and one ahead of the arm, behind the front camera
            room = tuple(((x, y, 0.6), (a, b, 1.4)) for (x, y, _), (a, b, _) in room[:3]) + (room[3], ((1.9, 0, 0.6), (0.01, 2, 1.4)), ((0, 0, 2.0), (2, 2, 0.01)))
        for k, (pos, size) in enumerate(room):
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
        if self.rand:
            self._dress(s, G)
        return s

    def _dress(self, s, G):
        """The drawn look, put on the finished scene before it is compiled."""
        mj, w, look = self.mj, s.worldbody, self.rand["look"]
        geoms = {g.name: g for g in w.geoms}
        for name, on in (("table", ("table",)), ("floor", ("room3",)), ("walls", ("room0", "room1", "room2")), ("front", ("room4",)), ("ceiling", ("room5",))):
            pic = surface(look[name])
            t = s.add_texture(name=name, type=mj.mjtTexture.mjTEXTURE_2D, width=pic.shape[1], height=pic.shape[0], nchannel=3)
            t.data = pic.tobytes()
            for g in on:
                size, geom = look["sizes"][g], geoms[g]
                geom.pos, geom.size = size["pos"], size["size"]
                if "quat" in size:
                    geom.quat = size["quat"]
                m = s.add_material(name=f"{g}_look", texrepeat=[2 * x / look[name]["metres"] for x in size["size"][:2]])
                m.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = name
                geom.material, geom.rgba = m.name, [0.5, 0.5, 0.5, 1]          # MuJoCo's "not set": the material counts
        light, head = w.lights[0], s.visual.headlight
        light.pos, light.dir, light.diffuse, light.castshadow = look["light"]["pos"], look["light"]["dir"], look["light"]["diffuse"], look["light"]["shadows"]
        if not look["light"]["shadows"]:             # a spot without shadows paints whatever lies above it black (MuJoCo 4.2 on a Mac)
            light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
        head.ambient, head.diffuse = [look["light"]["ambient"]] * 3, [look["light"]["headlight"]] * 3
        cam = look["camera"]
        w.add_camera(name="scene", pos=cam["pos"], xyaxes=cam["xyaxes"], fovy=cam["fovy"])
        for m in s.materials:
            if m.name.endswith("_v1_material") or m.name.endswith("_v2_material"):
                if "sts3215" not in m.name:          # the motors stay black
                    m.rgba = [*look["arm"]["jaws" if "jaw" in m.name or "follower" in m.name else "links"], 1]
        for k, th in enumerate(self.rand["extras"]):
            b = w.add_body(name=f"extra{k}", pos=[0.5, 0.4 + 0.1 * k, 0.05])
            b.add_freejoint()
            b.add_geom(name=f"extra{k}", type=dict(box=G.mjGEOM_BOX, sphere=G.mjGEOM_SPHERE, cylinder=G.mjGEOM_CYLINDER)[th.shape],
                       size=[th.half[0], th.half[2], 0] if th.shape == "cylinder" else th.half, mass=th.mass, rgba=[*th.color, 1],
                       condim=6, friction=[1, 0.005, 0.0005], solref=[0.01, 1])

    def _vary(self):
        """The drawn numbers that live in the compiled model: friction, motor gain, where the wrist camera sits."""
        m, phys, wrist = self.model, self.rand["physics"], self.rand["look"]["wrist"]
        m.geom_friction[:] *= phys["friction"]
        for k in self.motor:
            m.actuator_gainprm[k, 0] *= phys["gain"]
            m.actuator_biasprm[k, 1] *= phys["gain"]
            m.actuator_biasprm[k, 2] *= phys["gain"] ** 0.5                     # the damping of a softer motor shrinks less than its stiffness
        c, turn, q = self.model.camera("wrist_cam").id, np.radians(wrist["turn"]), np.zeros(4)
        angle = np.linalg.norm(turn)
        self.mj.mju_mulQuat(q, m.cam_quat[c].copy(), np.r_[np.cos(angle / 2), np.sin(angle / 2) * turn / max(angle, 1e-9)])
        m.cam_pos[c] += wrist["shift"]
        m.cam_quat[c], m.cam_fovy[c] = q, m.cam_fovy[c] + wrist["fovy"]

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
        for k, th in enumerate(self.rand["extras"] if self.rand else ()):
            x, y, yaw = self.layout["extras"][k]
            a = np.radians(yaw) / 2
            d.joint(m.body(f"extra{k}").jntadr[0]).qpos[:] = [x, y, th.half[2] + 0.0005, np.cos(a), 0, 0, np.sin(a)]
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
def expert(task: str, lay: dict, hz: float = CONTROL_HZ, spec: Task | None = None, tilt: float = 90.0, speed: float = 1.0, phases: list | None = None) -> np.ndarray:
    """[steps, 6] targets in degrees that do a layout's task open loop, from where everything starts. It shows that the
    layouts are in reach and that the success rules can be met; it is no baseline.
    For random_scene: spec, the task with its drawn sizes; tilt, how steeply the hand comes down (90: straight); speed, a factor; phases, a list that
    gets each row's part of the job ("up", "over", "down", "close", "lift", "carry", "lower", "open", "leave")."""
    t = spec or TASKS[task]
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
    if tilt < 90:                                 # a leaning hand: the roll that shows the same jaw direction from above, and the lower jaw clear of the table
        b, lean = np.radians(roll + ROLL0), np.radians(ik([*grasp, low], tilt)[1])
        r = np.arctan2(np.sin(b) * np.sin(lean), np.cos(b))
        roll = float(np.degrees(r) - ROLL0)
        low = max(low, 0.002 + 0.0052 * np.sin(lean) + np.cos(lean) * (0.0101 * abs(np.cos(r)) + 0.0046 * abs(np.sin(r))))
    place = np.asarray(lay["place"], float)
    release = pl.floor + th.half[2] + (0.018 if pl.wall > 0.02 else 0.006)

    def joints(xy, z, grip):
        return np.r_[ik([*xy, z], tilt)[0], roll, grip]
    rows, at, names = [], np.array(lay["arm"], float), [] if phases is None else phases

    def joint_move(goal, sec, name):
        nonlocal at
        n = round(sec * hz / speed)
        names.extend([name] * n)
        s = np.linspace(0, 1, n + 1)[1:]
        rows.extend(at + (goal - at) * (v * v * (3 - 2 * v)) for v in s)
        at = goal

    def vertical(xy, z0, z1, grip, sec, name):
        nonlocal at
        n = round(sec * hz / speed)
        names.extend([name] * n)
        rows.extend(joints(xy, z, grip) for z in np.linspace(z0, z1, n + 1)[1:])
        at = rows[-1]
    if not lay.get("above"):
        joint_move(np.r_[at[0], ik([PAN[0] + 0.16, 0, 0.125])[0][1:], at[4:]], 1.2, "up")        # up first, over whatever stands in the way
    joint_move(joints(grasp, high, wide), 1.6, "over")
    vertical(grasp, high, low, wide, 1.4, "down")
    joint_move(joints(grasp, low, hold), 1.0, "close")
    vertical(grasp, low, high, hold, 1.2, "lift")
    joint_move(joints(place, high, hold), 2.0, "carry")
    vertical(place, high, release, hold, 1.2, "lower")
    joint_move(joints(place, release, wide), 0.8, "open")
    vertical(place, release, high, wide, 1.0, "leave")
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
