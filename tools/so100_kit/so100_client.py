# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<2.6", "pillow>=11"]
# ///
"""Drive a real SO-100 or SO-101 arm with an open-pi policy behind stages/02-base-vla/sim_server.py.

  uv run tools/so100_kit/so100_client.py --mock-robot --seconds 10                                        # no arm, no camera
  uv run --with "lerobot[feetech]==0.7.1" tools/so100_kit/so100_client.py --port <port> --id my_arm --check-calib
  ... --port <port> --id my_arm --front-cam 0 --wrist-cam 1 --task "pick up the red cube" --dry-run       # the arm stays limp
  ... --port <port> --id my_arm --front-cam 0 --wrist-cam 1 --task "pick up the red cube"                 # the arm moves

NOT YET TRIED on a real arm, nor with the real checkpoint. README.md, next to this file, is the guide. What one request holds (sim_server.py, POST /act, an .npz):
  image         [256, 256, 3] uint8 RGB, the front camera squashed to a square with Pillow's bicubic filter, as the training
                pictures were (stages/06-v2-data/lerobot_io.py)
  wrist_image   the same for the wrist camera; left out with --no-wrist, when the checkpoint has no wrist input, and when the
                picture is nearly one colour (a lens cap), as in training
  past_images   [5, 256, 256, 3], the front camera 5, 4, 3, 2 and 1 s ago, oldest first, zeros where there is none; past_valid
                [5] bool says which exist
  state         [7]: five joints, an unused 0, the gripper. In degrees (or percent) of LeRobot's present calibration, gripper 0
                shut ... 100 open. The server turns shoulder_lift over itself where training did
  instruction, noise [8, 7], episode, step
The answer's chunk_raw [8, 7] holds ABSOLUTE joint targets in the same units, one per 0.2 s: the model works in movements
relative to `state`, and the server has already added `state` back. Slot 5 is unused there too. From here on everything is
in joint space, six numbers.

The loop reads the arm and the cameras --hz times a second. A request runs in the background while the arm keeps following the
chunks it has, so a slow network costs freshness and not smoothness, up to the 1.6 s that a chunk covers.
"""
from __future__ import annotations

import argparse
import contextlib
import http.client
import importlib.metadata
import io
import json
import os
import signal
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blending import BLEND_K, JOINTS, N, ChunkBlender, Pace, Ramp, SafetyGuard  # noqa: E402

SIDE = 256
USED = [0, 1, 2, 3, 4, 6]                                   # the six joints in the server's seven slots
SLOTS = [True, True, True, True, True, False, True]        # /info's dim_mask of an SO-100
BLANK_STD = 5.0                                             # v2_frames.WRIST_BLANK_STD: a wrist picture under it is no view
TAGS = ("so100", "so101")
# LeRobot's present calibration (since June 2025) puts zero in the middle of each joint's range. Half of the usual range, in degrees:
# v2_frames.SO100_DEGREES x 100, measured on 214 recorded sets.
HALF_RANGE = np.array([117.0, 103.1, 97.2, 107.1, 180.0])
ROLL_LIMIT = 160.0                                          # the SO-101 description's; the cable twists past it
GRIPPER = 5
LEROBOT = "0.7.1"                                           # the version whose code this was written against
# The hard limits. No option goes past them.
RATE = 5.0                                                  # the policy's steps a second
CAP_SPEED = 90.0                                            # real degrees a second, any joint and the jaw, the way back too
CAP_STEP = CAP_SPEED / RATE                                 # degrees a step
MIN_CONTROL = 20.0                                          # motor commands a second: with fewer, each one is a jump at the motor's own speed
# A target may always be this many degrees ahead of the arm: a loaded joint hangs a few degrees low, and a jaw has to squeeze.
LEAD = np.array([10.0] * 5 + [40.0])
JAW = 120.0                                                 # the jaw's usual range in degrees, for a made-up arm
CAP_GRIPPER = 50.0                                          # of the gripper's 0 ... 100, a step


# ---------- numbers: the arm's six joints and the server's seven slots ----------
def to_slots(six) -> np.ndarray:
    six = np.asarray(six, np.float32).reshape(N)
    return np.r_[six[:5], np.float32(0), six[5:]].astype(np.float32)


def from_slots(chunk) -> np.ndarray:
    return np.asarray(chunk)[..., USED]


class JointMap:
    """--joint-signs and --joint-offsets: between how this arm counts its joints and how the model expects them.
    model = sign x arm + offset; a turned gripper is 100 - arm + offset. The state goes in through to_model, the targets come
    out through to_arm, its exact inverse, so the weights and the server need no change."""

    def __init__(self, signs=None, offsets=None):
        self.signs = np.ones(N) if signs is None else np.asarray(signs, np.float64).reshape(N)
        self.offsets = np.zeros(N) if offsets is None else np.asarray(offsets, np.float64).reshape(N)
        if not np.isin(self.signs, (-1, 1)).all() or not np.isfinite(self.offsets).all():
            raise ValueError("joint signs are 1 or -1, offsets are plain numbers")
        self.zero = self.offsets.copy()
        if self.signs[GRIPPER] < 0:
            self.zero[GRIPPER] += 100

    def to_model(self, arm):
        return np.asarray(arm, np.float64) * self.signs + self.zero

    def to_arm(self, model):
        return (np.asarray(model, np.float64) - self.zero) * self.signs

    def turned(self, joint: int) -> "JointMap":
        """The same map with one joint counted the other way round."""
        s, o = self.signs.copy(), self.offsets.copy()
        s[joint], o[joint] = -s[joint], -o[joint]
        return JointMap(s, o)

    def moved(self, joint: int, by: float) -> "JointMap":
        o = self.offsets.copy()
        o[joint] += by
        return JointMap(self.signs, o)

    def flags(self) -> str:
        """The command line options that give this map. With "=": a value may start with a minus."""
        f = lambda x: ",".join(f"{v:g}" for v in x)
        return " ".join(([f"--joint-signs={f(self.signs)}"] if (self.signs < 0).any() else [])
                        + ([f"--joint-offsets={f(np.round(self.offsets, 1))}"] if self.offsets.any() else []))


def six(text: str) -> list[float]:
    v = [float(x) for x in text.split(",")]
    if len(v) != N:
        raise argparse.ArgumentTypeError(f"{N} numbers are needed ({', '.join(JOINTS)}), got {len(v)}")
    return v


def per_unit(units: str) -> np.ndarray:
    """Degrees in one unit of each arm joint."""
    return np.ones(5) if units == "degrees" else HALF_RANGE / 100


def true_degrees(units: str, calibration=None) -> np.ndarray:
    """Real degrees in one unit of each of the six joints, for the speed limits. A percent is a share of THIS arm's calibrated range, which may be
    wider than the usual one that per_unit goes by."""
    if not calibration:
        return np.r_[per_unit(units), JAW / 100]
    half = np.array([(calibration[j].range_max - calibration[j].range_min) * 180 / 4095 for j in JOINTS])
    return np.r_[np.ones(5) if units == "degrees" else half[:5] / 100, 2 * half[5] / 100]


def arm_limits(units: str, calibration=None) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) of the six joints in the arm's units: what LeRobot recorded for this arm, less a degree, else 95% of the usual range;
    the roll within ROLL_LIMIT either way. calibration: {joint: object with range_min and range_max}."""
    half = np.minimum(0.95 * HALF_RANGE, ROLL_LIMIT)
    unit = per_unit(units)
    if calibration:
        own = np.array([(calibration[j].range_max - calibration[j].range_min) * 180 / 4095 for j in JOINTS[:5]])
        half = np.minimum(np.maximum(own - 1, 1.0), [np.inf] * 4 + [ROLL_LIMIT])
        unit = unit if units == "degrees" else own / 100          # percent of this arm's own range
    half = half / unit
    return np.r_[-half, 0.0], np.r_[half, 100.0]


# ---------- pictures ----------
def prepare(frame: np.ndarray) -> np.ndarray:
    """An RGB frame of any size as the model saw its training pictures: 256 x 256, the whole frame squashed, Pillow bicubic."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"a camera frame is [height, width, 3] uint8, got {frame.shape} {frame.dtype}")
    if frame.shape[:2] == (SIDE, SIDE):
        return frame
    return np.asarray(Image.fromarray(frame).resize((SIDE, SIDE), Image.Resampling.BICUBIC))


class History:
    """The front camera's last seconds, by the clock: past(t) gives the frames `seconds` before t (oldest first) and which exist.
    A frame counts when it was taken within `slack` of the wanted moment."""

    def __init__(self, seconds=(5.0, 4.0, 3.0, 2.0, 1.0), slack: float = 0.1):
        self.seconds, self.slack = tuple(float(s) for s in seconds), float(slack) + 1e-6
        self.frames: deque = deque()

    def push(self, t: float, frame256: np.ndarray):
        self.frames.append((float(t), frame256))
        while self.frames and self.frames[0][0] < t - max(self.seconds) - self.slack:
            self.frames.popleft()

    def past(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        out, valid = np.zeros((len(self.seconds), SIDE, SIDE, 3), np.uint8), np.zeros(len(self.seconds), bool)
        for i, s in enumerate(self.seconds):
            if self.frames:
                when, frame = min(self.frames, key=lambda f: abs(f[0] - (t - s)))
                if abs(when - (t - s)) <= self.slack:
                    out[i], valid[i] = frame, True
        return out, valid


class Camera:
    """One OpenCV camera, read in a thread so that the loop always gets the newest frame at once, as RGB."""

    def __init__(self, source, width=640, height=480, fps=30, name="camera"):
        import cv2
        self.cv2, self.name = cv2, name
        source = int(source) if str(source).lstrip("-").isdigit() else str(source)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"{name}: no camera at {source!r}. `lerobot-find-cameras opencv` lists them")
        for k, v in ((cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height), (cv2.CAP_PROP_FPS, fps)):
            self.cap.set(k, v)
        self.last, self.stop = None, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        end = time.monotonic() + 5
        while self.last is None:
            if time.monotonic() > end:
                self.close()
                raise RuntimeError(f"{name}: the camera at {source!r} opens but gives no picture")
            time.sleep(0.02)

    def _run(self):
        while not self.stop.is_set():
            ok, bgr = self.cap.read()
            if ok:
                self.last = (time.monotonic(), self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB))
            else:
                time.sleep(0.02)

    def read(self) -> np.ndarray:
        t, frame = self.last
        if time.monotonic() - t > 1.0:
            raise RuntimeError(f"{self.name}: no new picture for a second (unplugged?)")
        return frame

    def close(self):
        self.stop.set()
        self.thread.join(1)
        self.cap.release()


class MockCamera:
    """A drawn table with a square that drifts, 640 x 480."""

    def __init__(self, name="front"):
        self.name, self.n = name, 0

    def read(self) -> np.ndarray:
        im = np.full((480, 640, 3), (150, 145, 140) if self.name == "front" else (90, 100, 120), np.uint8)
        x, y = 100 + 4 * self.n % 400, 200
        im[y:y + 80, x:x + 80] = (200, 40, 40)
        im[::16] = np.clip(im[::16].astype(int) - 60, 0, 255).astype(np.uint8)
        self.n += 1
        return im

    def close(self):
        pass


# ---------- arms ----------
class LeRobotArm:
    """A LeRobot SO follower. Checked against the code of lerobot 0.7.1, with made-up motors: NOT on a real arm. LeRobot is imported here only.
    open(torque=False) opens the serial port and nothing else: no register is written, the arm stays as limp as it was."""

    def __init__(self, port: str, arm_id: str | None, units: str, kind: str = "so101", calibration_dir=None):
        self.robot = _follower(port, arm_id, units, kind, calibration_dir)
        self.torque, self.name = False, f"{kind} on {port}"

    def open(self, torque: bool):
        self.robot.bus.connect()
        if torque:
            if not self.calibrated():
                self.robot.bus.disconnect(False)
                raise RuntimeError(NOT_CALIBRATED)
            try:
                self._configure_and_hold()
                self.torque = True
            except BaseException as e:
                try:
                    self.robot.bus.disconnect(True)
                except Exception as e2:  # noqa: BLE001
                    raise RuntimeError(f"{e}; {STILL_ON} ({e2})") from e
                raise

    def _configure_and_hold(self):
        """LeRobot's own motor settings. configure() writes them with the torque off and ends with bus.enable_torque(). The motors still
        have the goal of the last run then, and someone may have moved the arm since. So right before the torque comes on, in position
        mode by now, each motor gets the place where it is as its goal. Raw numbers, so nothing is rounded or cut to the calibrated range.
        Should a motor switch itself on at such a write, it holds where it is, which is what we want."""
        bus, held = self.robot.bus, []
        enable = bus.enable_torque

        def hold_then_enable(*args, **kw):
            for j, x in bus.sync_read("Present_Position", normalize=False, num_retry=2).items():
                bus.write("Goal_Position", j, int(x), normalize=False, num_retry=2)
            held.append(True)
            return enable(*args, **kw)
        bus.enable_torque = hold_then_enable
        try:
            self.robot.configure()
        finally:
            del bus.enable_torque
        if not held:
            raise RuntimeError("this LeRobot switches the torque on in another way than expected: not safe to go on")

    def calibrated(self) -> bool:
        """Do the motors hold the calibration of the file LeRobot has for this --id?"""
        return bool(self.robot.calibration) and bool(self.robot.bus.is_calibrated)

    def calibration(self):
        return self.robot.calibration or None

    def read(self) -> np.ndarray:
        for left in (2, 1, 0):                              # the bus drops a packet now and then
            try:
                got = self.robot.bus.sync_read("Present_Position")
                return np.array([got[j] for j in JOINTS], np.float64)
            except ConnectionError:
                if not left:
                    raise
                time.sleep(0.005)

    def send(self, target):
        if not self.torque:
            raise RuntimeError("this arm was opened for reading only")
        t = np.asarray(target, np.float64)
        if t.shape != (N,) or not np.isfinite(t).all():
            raise ValueError(f"not a target for six joints: {t}")
        self.robot.bus.sync_write("Goal_Position", {j: float(x) for j, x in zip(JOINTS, t)})

    def close(self):
        """Torque off, if we switched it on, and the port closed. Raises when the motors could not be reached: they may still be on."""
        if self.robot.bus.is_connected:
            self.robot.bus.disconnect(self.torque)
            self.torque = False


NOT_CALIBRATED = ("the motors do not hold a calibration for this --id. Run LeRobot's own calibration first (README.md, step 1): "
                  "lerobot-calibrate --robot.type=so101_follower --robot.port=<port> --robot.id=<id>")


STILL_ON = "COULD NOT SWITCH THE MOTORS OFF, they may still hold or push. Hold the arm, then use its power switch"
NEEDED = f'Start with: uv run --with "lerobot[feetech]=={LEROBOT}" tools/so100_kit/so100_client.py ...'


def lerobot_version() -> str | None:
    try:
        return importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError:
        return None


def check_lerobot(allow: bool, out=print):
    """Other versions talk to the motors in other ways, and with some a Ctrl+C can drop the arm."""
    v = lerobot_version()
    if v is None:
        raise SystemExit(f"LeRobot {LEROBOT} is needed for a real arm and is not installed. {NEEDED}")
    if v != LEROBOT:
        if not allow:
            raise SystemExit(f"this is LeRobot {v}; the kit is written for {LEROBOT}. {NEEDED}\n--allow-lerobot-version goes on anyway, at your own risk")
        out(f"WARNING LeRobot {v}, not {LEROBOT}: the kit was never checked with it as it is now")


def _follower(port, arm_id, units, kind, calibration_dir):
    """LeRobot's follower object, wherever this version keeps it."""
    import importlib
    cls = {"so100": "SO100Follower", "so101": "SO101Follower"}[kind]
    why = None
    for module in ("lerobot.robots.so_follower", f"lerobot.robots.{kind}_follower"):
        try:
            m = importlib.import_module(module)
            break
        except ImportError as e:
            if why is None or "so_follower" not in str(e):
                why = e
    else:
        raise SystemExit(f"LeRobot is needed for a real arm ({why}). {NEEDED}")
    more = dict(calibration_dir=Path(calibration_dir)) if calibration_dir else {}
    return getattr(m, cls)(getattr(m, cls + "Config")(port=port, id=arm_id, use_degrees=units == "degrees", **more))


class MockArm:
    """A made-up arm: it starts folded, as LeRobot's calibration counts that, and follows its commands with a little lag. turn and shift
    build one that counts a joint the other way or from another zero."""
    name = "mock arm"
    known_range = True                                      # its percents are of the usual range

    def __init__(self, units="degrees", start=None, turn=(), shift=None):
        self.at = np.array([2.0, -100.0, 96.0, 60.0, 0.0, 2.0]) if start is None else np.array(start, np.float64)
        self.at[:5] /= per_unit(units)
        for j in turn:
            self.at[j] = 100 - self.at[j] if j == GRIPPER else -self.at[j]
        self.at += 0 if shift is None else np.asarray(shift, np.float64)
        self.torque, self.sent, self.reads = False, [], 0

    def open(self, torque):
        self.torque = torque

    def calibrated(self):
        return True

    def calibration(self):
        return None

    def read(self):
        self.reads += 1
        return self.at.copy()

    def send(self, target):
        if not self.torque:
            raise RuntimeError("this arm was opened for reading only")
        self.sent.append(np.array(target, np.float64))
        self.at += 0.6 * (self.sent[-1] - self.at)

    def close(self):
        self.torque = False


# ---------- the policy server ----------
class PolicyServer:
    """sim_server.py over one kept-open HTTP connection. The server answers one connection at a time, so close() matters."""

    def __init__(self, url: str, wait: float = 600, timeout: float = 20, compress: bool = False, seed: int = 0):
        u = urlparse(url if "//" in url else "http://" + url)
        self.host, self.port, self.timeout, self.compress = u.hostname, u.port or 80, timeout, compress
        self.conn, self.rng = None, np.random.default_rng(seed)
        end = time.monotonic() + wait
        while True:
            try:
                self.info = json.loads(self._request("GET", "/info"))
                return
            except (OSError, http.client.HTTPException) as e:
                if time.monotonic() > end:
                    raise SystemExit(f"no policy server at {url}: {e or type(e).__name__}. Is sim_server.py running, and has it printed "
                                     "\"serving on\"? It answers one client at a time")
                time.sleep(1)

    def _request(self, method, path, body=None) -> bytes:
        for again in (True, False):
            fresh = self.conn is None
            if fresh:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            try:
                self.conn.request(method, path, body=body, headers={"Content-Type": "application/octet-stream"} if body is not None else {})
                r = self.conn.getresponse()
                data = r.read()
                break
            except TimeoutError:
                self.close()
                raise
            except (OSError, http.client.HTTPException):
                self.close()
                if fresh or not again:               # a kept-open connection may have gone stale: once more on a new one
                    raise
        if r.status != 200:
            self.close()                             # the server drops the connection after an error
            raise RuntimeError(f"the policy server refused the request: {r.status} {data[:400].decode(errors='replace')}")
        return data

    def act(self, front, wrist, past, valid, state6, task: str, step: int, episode: str = "") -> dict:
        """One chunk. Returns dict(chunk [8, 6] absolute targets, state_norm [6], nonfinite, model_seconds, seconds, text, wrist)."""
        t0 = time.monotonic()
        body = dict(image=np.ascontiguousarray(front, np.uint8), state=to_slots(state6), instruction=np.array(task),
                    noise=self.rng.standard_normal((8, 7)).astype(np.float32), past_images=np.ascontiguousarray(past, np.uint8),
                    past_valid=np.asarray(valid, bool), episode=np.array(episode), step=np.int64(step))
        if wrist is not None:
            body["wrist_image"] = np.ascontiguousarray(wrist, np.uint8)
        buf = io.BytesIO()
        (np.savez_compressed if self.compress else np.savez)(buf, **body)
        z = np.load(io.BytesIO(self._request("POST", "/act", buf.getvalue())), allow_pickle=False)
        chunk = z["chunk_raw"]
        if chunk.ndim != 2 or chunk.shape[1] != 7 or not np.isfinite(chunk).all():
            raise RuntimeError(f"the server's chunk is {chunk.shape} with {int((~np.isfinite(chunk)).sum())} numbers that are not finite; [8, 7] is expected")
        return dict(chunk=from_slots(chunk).astype(np.float64), state_norm=from_slots(z["state_norm"]), chunk_norm=from_slots(z["chunk_norm"]),
                    nonfinite=int(z["nonfinite"]), model_seconds=float(z["seconds"]), seconds=time.monotonic() - t0,
                    text=str(z["text"]) if "text" in z else "", wrist=bool(z["wrist"]) if "wrist" in z else False)

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def check_server(info: dict, units: str | None = None) -> dict:
    """What the client needs from /info: dict(units, wrist, horizon, seconds, fps). Stops with a reason when the server would not serve an
    SO-100. units: --units, for a server that serves a recorded set and so does not say how a new arm counts."""
    v = info.get("v2")
    if not v:
        raise SystemExit("this server has a v1 checkpoint, which knows the WidowX only")
    if v.get("embodiment") not in TAGS or list(v.get("dim_mask") or []) != SLOTS:
        raise SystemExit(f"this server serves the robot {v.get('embodiment')!r}, not an SO-100/SO-101: start it with --robot so101 --so100-arm degrees")
    key = str(v.get("stats_key") or "")
    said = key.removeprefix("new arm, ") if key.startswith("new arm, ") else None
    if said == "old":
        raise SystemExit("the server counts joints as LeRobot did before June 2025 (--so100-arm old). This client uses the present calibration: "
                         "restart the server with --so100-arm degrees")
    if said is None and units is None:
        raise SystemExit(f"the server scales the state by the recorded set {key!r}. For a real arm restart it with --so100-arm degrees, or, if this is "
                         "the very arm of that set, say how it counts with --units degrees|percent")
    if said and units and said != units:
        raise SystemExit(f"--units {units}, but the server was started with --so100-arm {said}")
    return dict(units=said or units, wrist=bool(v.get("wrist")), horizon=int(v.get("horizon") or 8),
                seconds=tuple(v.get("past_seconds") or (5, 4, 3, 2, 1)), fps=float(v.get("fps") or 5))


class Call:
    """One request in the background. A daemon thread: a server that hangs cannot keep the program from stopping."""

    def __init__(self, fn, step: int):
        self.step, self.result, self.error, self.done = step, None, None, threading.Event()
        self.thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self.thread.start()

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as e:  # noqa: BLE001 - handed to the loop
            self.error = e
        self.done.set()

    def get(self):
        if self.error is not None:
            raise self.error
        return self.result


# ---------- the calibration check ----------
# The folded rest pose, gripper shut: shoulder_lift at one end of its range and elbow_flex at the other. so100_calib.py: "the newer one
# counts from the middle of each joint's range, folded about -100 and +100, and shoulder_lift rises as the arm reaches out".
REST = {0: (0.0, 35.0), 1: (-103.0, 25.0), 2: (97.0, 25.0), GRIPPER: (0.0, 20.0)}
OLD_CALIBRATION = 130.0           # past it no joint counted from its middle can be
# Which way each joint counts, for the hand-moved part. Pan, wrist and roll are from the SO-101 robot description (TheRobotStudio,
# so101_new_calib), lift and elbow from the recorded sets too.
MOVES = ((0, "turn the whole arm to ITS OWN right (clockwise, seen from above)", 1),
         (1, "lean the upper arm forward, away from the base", 1),
         (2, "open the elbow, so the forearm comes away from the upper arm", -1),
         (3, "bend the wrist so the gripper points further down", 1),
         (4, "roll the gripper anticlockwise, seen from behind the arm", 1),
         (GRIPPER, "open the jaws wide", 1))
MOVED = 10.0


def degrees6(arm, units: str) -> np.ndarray:
    a = np.array(arm, np.float64)
    a[:5] *= per_unit(units)
    return a


def check_rest(arm, units: str = "degrees", jmap: JointMap | None = None) -> tuple[list[dict], JointMap]:
    """The arm folded at rest with the gripper shut: (a finding per joint that has a known place there, the map that would put it right).
    A finding: dict(joint, ok, says). arm: the six numbers as read."""
    jmap = jmap or JointMap()
    x, fix, out = degrees6(jmap.to_model(arm), units), jmap, []
    if max(x[1], x[2]) > OLD_CALIBRATION or np.abs(x[:4]).max() > 1.5 * OLD_CALIBRATION:
        out.append(dict(joint="calibration", ok=False, says=f"shoulder_lift reads {x[1]:.0f} and elbow_flex {x[2]:.0f}. That is LeRobot's calibration from before June 2025, or "
                                                            "none. Calibrate again with lerobot-calibrate; signs and offsets are no cure here"))
        return out, jmap
    unit = np.r_[per_unit(units), 1.0]
    for j, (want, slack) in REST.items():
        at, far = x[j], 100 - x[j] if j == GRIPPER else -x[j]
        if abs(at - want) <= slack:
            out.append(dict(joint=JOINTS[j], ok=True, says=f"{at:.0f} (about {want:.0f} expected)"))
        elif j != 0 and abs(far - want) <= slack:
            fix = fix.turned(j)
            out.append(dict(joint=JOINTS[j], ok=False, says=f"{at:.0f}, and {want:.0f} is expected: it COUNTS THE OTHER WAY ROUND"))
        else:
            fix = fix.moved(j, (want - at) / unit[j])
            out.append(dict(joint=JOINTS[j], ok=False, says=f"{at:.0f}, and {want:.0f} is expected: the zero is off by {at - want:+.0f}. Is the arm really folded, straight ahead "
                                                            "and shut? If so, calibrating again is the best cure"))
    return out, fix


def check_ranges(calibration) -> list[dict]:
    """Was each joint swept over its whole range at calibration? Zero is the middle of what was swept."""
    out = []
    for j, usual in zip(JOINTS[:4], HALF_RANGE):
        half = (calibration[j].range_max - calibration[j].range_min) * 180 / 4095
        ok = 0.75 * usual <= half <= 1.3 * usual
        out.append(dict(joint=j, ok=ok, says=f"calibrated over {2 * half:.0f} degrees (about {2 * usual:.0f} is usual)"
                                             + ("" if ok else ": calibrate again and move this joint to both of its ends")))
    return out


def check_move(joint: int, before, after, want: int, units: str = "degrees", jmap: JointMap | None = None) -> tuple[dict, JointMap]:
    """One joint moved by hand: did its number go the way training counts it?"""
    jmap = jmap or JointMap()
    d = float((degrees6(jmap.to_model(after), units) - degrees6(jmap.to_model(before), units))[joint])
    if abs(d) < MOVED:
        return dict(joint=JOINTS[joint], ok=None, says=f"moved only {d:+.0f}: not clear, do it again with a larger move"), jmap
    if np.sign(d) == want:
        return dict(joint=JOINTS[joint], ok=True, says=f"{d:+.0f}, the right way"), jmap
    return dict(joint=JOINTS[joint], ok=False, says=f"{d:+.0f}: it COUNTS THE OTHER WAY ROUND"), jmap.turned(joint)


def show(findings, out=print):
    for f in findings:
        out(f"  {'PASS' if f['ok'] else 'WARN'}  {f['joint']:<14} {f['says']}")


def check_calib(arm, units: str, jmap: JointMap, hand: bool = True, ask=input, out=print) -> int:
    """--check-calib. Reads only. 0: all passed, 1: something needs a look."""
    ok = arm.calibrated()
    out(f"== calibration check, {arm.name}, in {units}. The arm is only read; nothing here moves it.")
    out(f"  {'PASS' if ok else 'WARN'}  {'calibration':<14} " + ("the motors hold the calibration of this --id" if ok else NOT_CALIBRATED))
    if arm.calibration():
        got = check_ranges(arm.calibration())
        show(got, out)
        ok &= all(f["ok"] for f in got)
    if hand:
        ask("\n1. Fold the arm to its rest pose: pointing straight ahead, upper arm leaning all the way back, forearm folded onto it, jaws shut.\n"
            "   (It must be limp. If it holds, switch the arm's power off and on.) Then press Enter. ")
    raw = arm.read()
    out("  reads " + "  ".join(f"{j} {x:.1f}" for j, x in zip(JOINTS, raw)))
    got, fix = check_rest(raw, units, jmap)
    show(got, out)
    ok &= all(f["ok"] for f in got)
    if hand and got[0]["joint"] != "calibration":
        out("\n2. Now each joint by hand, about 30 degrees, one at a time. It does not matter where it ends.")
        for j, what, want in MOVES:
            while True:
                before = arm.read()
                ask(f"   {JOINTS[j]}: {what}, hold it there, press Enter. ")
                f, turned = check_move(j, before, arm.read(), want, units, fix)
                show([f], out)
                if f["ok"] is not None:
                    break
            if not f["ok"]:
                fix = turned
                ok = False
    if ok:
        out("== PASS: this arm counts its joints as the training arms do." if hand else
            "== PASS for the folded pose. Pan, wrist and roll are only checked by the hand-moved part (leave out --rest-only).")
        return 0
    out("== WARN: do not run the policy yet.")
    if fix.flags() != jmap.flags():
        out(f"   First choice: run lerobot-calibrate again, then this check.\n   Else add this to every command (check, dry run and run), and check again:\n     {fix.flags() or '(no sign or offset at all)'}")
    return 1


# ---------- the loop ----------
def limits_of(a, unit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(how far a joint may move in one step, its speed a second, how far a target may be ahead of the arm), in the arm's units. unit: true_degrees().
    --max-step-deg counts at the policy's 5 steps a second: with a higher --hz a step gets less, so that the speed stays the same."""
    step = np.r_[np.full(5, min(a.max_step_deg, CAP_STEP)), min(a.max_step_gripper, CAP_GRIPPER) * unit[GRIPPER]]
    speed = np.minimum(step * RATE, CAP_SPEED)
    if a.max_speed_deg is not None:
        speed[:5] = np.minimum(speed[:5], a.max_speed_deg)
    step = np.minimum(step, speed / a.hz)
    return step / unit, step * a.hz / unit, np.maximum(2 * np.maximum(step, step * a.hz / RATE), LEAD) / unit


def quietly(out):
    """The same printer, but one that does not mind a closed terminal: the arm still has to be brought down."""
    def say(text):
        with contextlib.suppress(OSError, ValueError):
            out(text)
    return say


def switch_off(arm, out=print) -> bool:
    """Close the arm; no signal can cut that short. False, and a loud word, if the motors could not be switched off."""
    names = [s for s in ("SIGINT", *STOPS, "SIGHUP") if hasattr(signal, s)]
    was = {s: signal.signal(getattr(signal, s), signal.SIG_IGN) for s in names} if threading.current_thread() is threading.main_thread() else {}
    try:
        arm.close()
        return True
    except Exception as e:  # noqa: BLE001 - there is nothing more to try, but the person must know
        out(f"\n{STILL_ON} ({type(e).__name__}: {e})")
        return False
    finally:
        for s, h in was.items():
            signal.signal(getattr(signal, s), h or signal.SIG_DFL)


def run(arm, front, wrist, server: PolicyServer, contract: dict, a, out=print, save=lambda log: None) -> dict:
    """Up to a.seconds of the policy on an opened arm. Returns what happened. save(log) is called when the arm stops, before the way
    back, so that a failure there loses nothing."""
    out = quietly(out)
    units, period = contract["units"], 1 / a.hz
    unit = true_degrees(units, arm.calibration())
    jmap = JointMap(a.joint_signs, a.joint_offsets)
    lo, hi = arm_limits(units, arm.calibration())
    most, speed, lead = limits_of(a, unit)
    guard, blender = SafetyGuard(most, lo, hi, lead), ChunkBlender(a.blend_k)
    every = a.exec_steps or (1 if a.blend_k else 4)
    ticks = 1 if a.dry_run else max(1, int(np.ceil(a.control_hz / a.hz - 1e-9)))
    history = History(contract["seconds"], period / 2)
    start = arm.read()
    guard.reset(start)
    odd = np.abs(degrees6(jmap.to_model(start), units)[:4]).max()
    if odd > OLD_CALIBRATION:
        raise RuntimeError(f"a joint reads {odd:.0f} degrees from its middle, which no calibrated SO arm does. Run --check-calib first")
    ramp, pace = Ramp(start, most, ticks), Pace(speed, period / ticks)
    episode = f"{time.strftime('%Y%m%d-%H%M%S')}"
    log = dict(task=a.task, units=units, hz=a.hz, blend_k=a.blend_k, exec_steps=every, dry_run=a.dry_run, arm=arm.name, joints=list(JOINTS),
               start=start.tolist(), steps=[], calls=[], stopped="", returned=False)
    call, due, late, said = None, 0, 0, set()
    once = lambda key, text: (said.add(key), out(text)) if key not in said else None
    head = "DRY RUN, the arm gets no command" if a.dry_run else "the arm moves now, slowly at first"
    out(f"== {head} | {a.task!r} | {a.hz:g} steps a second, a new chunk every {every} | "
        + ("newest chunk only" if not a.blend_k else f"chunks blended with k {a.blend_k:g}") + f" | at most {speed[0] * unit[0]:.3g} degrees a second, the jaw {speed[GRIPPER] * unit[GRIPPER]:.3g}")
    if not a.dry_run:
        out("== " + STOPPING[a.no_return])
    out(" step  " + "  ".join(f"{j[-8:]:>13}" for j in JOINTS) + "   now > target, answer time")
    t = time.monotonic()
    end_step = int(round(a.seconds * a.hz))
    try:
        for k in range(end_step):
            raw = arm.read()
            state = jmap.to_model(raw)
            pic = prepare(front.read())
            side = prepare(wrist.read()) if wrist is not None else None
            if side is not None and side.std() < BLANK_STD:
                once("blank", "WARNING the wrist picture is nearly one colour (a cap, no light?): sent without it")
                side = None
            history.push(t, pic)
            if a.preview and not k:
                Image.fromarray(np.concatenate([pic] + ([side] if side is not None else []), 1)).save(a.preview)
                out(f"what the model sees (front{', wrist' if side is not None else ''}): {a.preview}")
            if call is None and k >= due:
                past, valid = history.past(t)
                call = Call(lambda p=pic, w=side, q=past, v=valid, s=state, n=k: server.act(p, w, q, v, s, a.task, n, episode), k)
                due = k + every
                log["calls"].append(dict(step=k, past_valid=valid.tolist(), wrist=side is not None))
            if a.dry_run:
                guard.reset(raw)                      # the arm does not follow: each step's target from where it stands
            goal = target = None

            def aim():
                nonlocal goal, target
                target = blender.get(k)
                if target is not None:
                    goal, changed = guard.filter(jmap.to_arm(target), raw, k, 1.0 if a.dry_run else pace.share())
                    ramp.to(goal)
                    return changed
            changed = aim()
            for i in range(ticks):
                until = t + (i + 1) * period / ticks
                while True:
                    left = until - time.monotonic()
                    if call is not None and call.done.wait(max(0.0, left)):
                        got, at = call.get(), call.step
                        call = None
                        log["calls"][-1].update({x: got[x] for x in ("seconds", "model_seconds", "nonfinite", "text")}, state_norm=got["state_norm"].tolist(),
                                                chunk=got["chunk"].tolist(), used=False)
                        far = [JOINTS[j] for j in range(N) if abs(got["state_norm"][j]) > 1.8]
                        if far:
                            once("far" + ",".join(far), f"WARNING {', '.join(far)} is far outside where the training arms worked. Wrong calibration, or just an unusual pose? (--check-calib)")
                        if got["nonfinite"]:
                            once("nonfinite", "WARNING the model gave infinite or missing numbers: that chunk is not used. The arm goes on with the chunks it has, and holds when they run out")
                        elif k - at >= contract["horizon"]:
                            late += 1
                            once("late", f"WARNING the answers take {got['seconds']:.1f} s, longer than a chunk covers ({contract['horizon'] / a.hz:.1f} s): the arm holds. "
                                         "See \"slow network\" in README.md")
                        else:
                            log["calls"][-1]["used"] = True
                            blender.add(got["chunk"][:contract["horizon"]], at)
                            changed = aim()
                    elif left > 0 and call is None:
                        time.sleep(left)
                    if time.monotonic() >= until:
                        break
                if not a.dry_run:
                    if target is None:                # it holds: the next move starts slowly again
                        pace.restart()
                    arm.send(ramp.tick(pace.allow(time.monotonic())))
            row = dict(step=k, t=round(t, 4), state=raw.tolist(), target=None if target is None else target.tolist(),
                       command=None if goal is None else goal.tolist(), clamped=[] if changed is None else np.flatnonzero(changed).tolist())
            log["steps"].append(row)
            if k % (1 if a.dry_run else max(1, round(a.hz))) == 0:
                took = next((c["seconds"] for c in reversed(log["calls"]) if "seconds" in c), None)
                out(f"{k:>5}  " + "  ".join(f"{raw[j]:6.1f}>{goal[j]:6.1f}" if goal is not None else f"{raw[j]:6.1f}> hold " for j in range(N))
                    + (f"   {1000 * took:.0f} ms" if took is not None else "   waiting") + ("  clamped" if row["clamped"] else ""))
            t = max(t + period, time.monotonic() - 0.25 * period)       # behind: go on from now, no rush to catch up
        log["stopped"] = "time"
    except KeyboardInterrupt:
        log["stopped"] = "Ctrl+C"
        out("\nstopping")
    except Exception as e:  # noqa: BLE001 - the arm is brought down first, then main reports it
        log["stopped"] = f"{type(e).__name__}: {e}"
        out(f"\nERROR {log['stopped']}\nstopping")
    finally:
        try:
            save(log)
            if not a.dry_run and not a.no_return and (ramp.at != start).any():
                log["returned"] = go_back(arm, ramp.at, start, np.minimum(speed, a.return_speed / unit), lead, 1 / a.control_hz, out)
        except KeyboardInterrupt:
            out("\nstopped again: switching the motors off at once")
        except Exception as e:  # noqa: BLE001 - the torque must still go off
            out(f"the arm did not take the way back ({type(e).__name__}: {e}). HOLD THE ARM: in {GRAB:g} seconds the client tries to switch the motors off")
            with contextlib.suppress(KeyboardInterrupt):
                time.sleep(GRAB)
        finally:
            log["motors_off"] = switch_off(arm, out)
            if log["motors_off"] and not a.dry_run:
                out("the motors are off")
    secs = [c["seconds"] for c in log["calls"] if "seconds" in c]
    log.update(guard=guard.report(), late_chunks=late, median_answer_seconds=round(float(np.median(secs)), 4) if secs else None)
    out(f"== {len(log['steps'])} steps, {len(secs)} chunks, median answer {1000 * log['median_answer_seconds']:.0f} ms | targets clamped: "
        + (", ".join(f"{j} {100 * s:.0f}%" for j, s in log["guard"]["changed_share"].items() if s) or "none") if secs else "== no chunk arrived")
    return log


STOPPING = {False: "Ctrl+C, an error or the end of the time: the arm holds still for a second, goes slowly BACK TO WHERE IT STARTED and then goes LIMP. Ctrl+C twice: limp at once, "
                   "wherever it is",
            True: "Ctrl+C, an error or the end of the time: the arm goes LIMP AT ONCE, wherever it is (--no-return). Hold it"}
BLOCKED, GRAB, PATIENCE = 3.0, 5.0, 1.0                     # seconds without progress on the way back; to get hold of the arm then; to try a lost arm again


def patient(fn, *args):
    """fn, tried again for PATIENCE seconds when the arm does not answer: a dropped packet must not end the way back."""
    end = time.monotonic() + PATIENCE
    while True:
        try:
            return fn(*args)
        except (OSError, RuntimeError):
            if time.monotonic() > end:
                raise
            time.sleep(0.02)


def go_back(arm, at, start, speed, lead, tick: float, out=print) -> bool:
    """In a straight line in joint space to the pose the run began in, under the speed limit and with the slow start; then the torque can go off.
    speed: units a second, lead: how far a command may be ahead of the arm, six numbers each. An arm that something blocks is not pushed further: False.
    A jaw that something holds open is no blocked arm: it keeps its squeeze, and the arm goes on."""
    out("holding still for a second, then back to the start pose, then the motors go LIMP (Ctrl+C again: limp at once)")
    time.sleep(1.0)
    pace, at, progress, held = Pace(speed, tick), np.array(at, np.float64), time.monotonic(), False
    while (at != start).any():
        raw = patient(arm.read)
        now, left = time.monotonic(), start - at
        most = pace.allow(now)
        ahead = lambda to: (np.abs(to - raw) > lead) & (np.abs(to - raw) > np.abs(at - raw) + 1e-9)      # too far from the arm, and going further
        jaw = bool(ahead(at + np.clip(left, -most, most))[GRIPPER])
        if jaw:
            left[GRIPPER] = 0
            if not held:
                out("something holds the jaws open (an object?): the gripper keeps its squeeze and the arm goes on. IT DROPS when the motors go limp")
            held = True
            if not left.any():
                break
        f = min(1.0, float((most[left != 0] / np.abs(left[left != 0])).min()))
        to = np.where(left != 0, start, at) if f == 1 else at + left * f
        if ahead(to)[:GRIPPER].any():
            pace.restart()
            if now - progress > BLOCKED:
                out(f"something blocks the arm on its way back. HOLD IT: the motors go limp in {GRAB:g} seconds, where it is now")
                time.sleep(GRAB)
                return False
        else:
            at, progress = to, now
            patient(arm.send, at)
        time.sleep(max(0.0, now + tick - time.monotonic()))
    time.sleep(0.3)
    return True


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="README.md, next to this file, is the guide.")
    ap.add_argument("--server", default="http://127.0.0.1:8000", help="where sim_server.py listens")
    ap.add_argument("--wait", type=float, default=600, help="seconds to wait for the server to load its model")
    ap.add_argument("--timeout", type=float, default=20, help="seconds one request may take")
    ap.add_argument("--compress", action="store_true", help="compress the requests: for a slow network (a request is 1.4 MB without)")
    g = ap.add_argument_group("the arm")
    g.add_argument("--port", default=None, help="the arm's serial port (`lerobot-find-port`)")
    g.add_argument("--id", default=None, help="the --robot.id you calibrated with")
    g.add_argument("--arm", default="so101", choices=TAGS, help="which arm it is (LeRobot treats both alike)")
    g.add_argument("--calibration-dir", default=None, help="LeRobot's calibration folder, if not its default")
    g.add_argument("--units", default=None, choices=["degrees", "percent"], help="how the arm counts (default: as the server says, else degrees)")
    g.add_argument("--joint-signs", type=six, default=None, help="six 1 or -1, for joints that count the other way: --joint-signs=1,-1,1,1,1,1")
    g.add_argument("--joint-offsets", type=six, default=None, help="six numbers added after the signs, in the arm's units: --joint-offsets=0,5,0,0,0,0")
    g.add_argument("--allow-lerobot-version", action="store_true", help=f"use another LeRobot than {LEROBOT}, at your own risk")
    g.add_argument("--allow-odd-range", action="store_true", help="move although a joint's calibrated range looks wrong, at your own risk")
    g.add_argument("--mock-robot", action="store_true", help="a made-up arm and drawn cameras: tests the server and the network")
    g = ap.add_argument_group("the cameras")
    g.add_argument("--front-cam", default="0", help="OpenCV number, device path or stream address")
    g.add_argument("--wrist-cam", default="1", help="the same")
    g.add_argument("--no-wrist", action="store_true", help="run without a wrist camera")
    g.add_argument("--cam-size", default="640x480", help="what to ask the cameras for")
    g.add_argument("--preview", default=None, help="save what the model sees at the first step as this picture")
    g = ap.add_argument_group("the run")
    g.add_argument("--task", default="pick up the red cube", help="the instruction, in plain English")
    g.add_argument("--check-calib", action="store_true", help="check signs and zeros; the arm is only read. No server needed")
    g.add_argument("--rest-only", action="store_true", help="with --check-calib: read the folded pose at once, no questions")
    g.add_argument("--dry-run", action="store_true", help="real cameras and arm positions, printed targets, no motor command")
    g.add_argument("--seconds", type=float, default=60, help="how long to run")
    g.add_argument("--hz", type=float, default=5, help="steps a second (training: 5)")
    g.add_argument("--control-hz", type=float, default=30, help=f"motor commands a second, in small moves between two steps. Not below {MIN_CONTROL:g}, except in a dry run")
    g.add_argument("--blend-k", type=float, default=BLEND_K, help="how overlapping chunks are averaged, by weight exp(-k i) with i = 0 for the OLDEST. Below 0: the newest counts most "
                   f"(default {BLEND_K:g}). Above 0: the oldest counts most, as in ACT (0.01 there, close to a plain mean). 0: the newest chunk alone. The gripper always follows the newest")
    g.add_argument("--exec-steps", type=int, default=None, help="steps between two requests (default 1 with blending, 4 with --blend-k 0)")
    g.add_argument("--max-step-deg", type=float, default=5, help=f"the most an arm joint may move in one step of 0.2 s (default 5: 25 degrees a second, at any --hz). Never above {CAP_STEP:g}")
    g.add_argument("--max-speed-deg", type=float, default=None, help=f"a lower limit still, in degrees a second (default: 5 x --max-step-deg). Never above {CAP_SPEED:g}")
    g.add_argument("--max-step-gripper", type=float, default=15, help=f"the same for the gripper, in 0 ... 100 (default 15). Never above {CAP_GRIPPER:g}, and "
                   f"the jaw never turns faster than {CAP_SPEED:g} degrees a second")
    g.add_argument("--return-speed", type=float, default=20, help="degrees a second on the way back to the start pose; the run's own limit holds there too")
    g.add_argument("--no-return", action="store_true", help="at the end go limp where the arm is (hold it!)")
    g.add_argument("--yes", action="store_true", help="do not ask before the arm moves, nor for a look at the cameras")
    g.add_argument("--seed", type=int, default=0, help="for the policy's noise")
    g.add_argument("--log", default=None, help="save every step and chunk as this JSON file")
    return ap


def main(argv=None, arm=None, ask=input) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    caps = dict(hz=None, control_hz=None, seconds=None, max_step_deg=CAP_STEP, max_speed_deg=CAP_SPEED, max_step_gripper=CAP_GRIPPER, return_speed=CAP_SPEED)
    for name, cap in caps.items():
        x, flag = getattr(a, name), "--" + name.replace("_", "-")
        if x is None:
            continue
        if not (x > 0 and np.isfinite(x)):
            ap.error(f"{flag} must be above 0")
        if cap and x > cap:
            ap.error(f"{flag} {x:g} is above the hard limit of {cap:g}, which no option can raise ({CAP_SPEED:g} degrees a second for every joint)")
    if a.control_hz < MIN_CONTROL and not a.dry_run:
        ap.error(f"--control-hz {a.control_hz:g} is too low: below {MIN_CONTROL:g} the arm moves in jumps, each at the motor's own top speed")
    if a.exec_steps is not None and not 1 <= a.exec_steps <= 8:
        ap.error("--exec-steps is 1 to 8 (a chunk has 8 steps)")
    try:
        jmap = JointMap(a.joint_signs, a.joint_offsets)
        width, height = (int(x) for x in a.cam_size.lower().split("x"))
    except ValueError as e:
        ap.error(str(e))
    if not a.mock_robot and not a.port and arm is None:
        ap.error("--port is needed (or --mock-robot to try without an arm)")

    if not a.mock_robot and arm is None:
        check_lerobot(a.allow_lerobot_version)

    def make(units):
        return arm or (MockArm(units) if a.mock_robot else LeRobotArm(a.port, a.id, units, a.arm, a.calibration_dir))

    if a.check_calib:
        units = a.units or "degrees"
        robot = make(units)
        robot.open(torque=False)
        try:
            return check_calib(robot, units, jmap, hand=not a.rest_only and not (a.mock_robot and arm is None), ask=ask)
        finally:
            robot.close()

    for name in STOPS:
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop)
    if hasattr(signal, "SIGHUP"):                           # the terminal was closed
        signal.signal(signal.SIGHUP, _hang_up)
    server = PolicyServer(a.server, a.wait, a.timeout, a.compress, a.seed)
    cams = []
    try:
        contract = check_server(server.info, a.units)
        i = server.info
        print(f"server: {i.get('ckpt')} step {i.get('step')} ({i.get('weights')} weights), {i['v2']['embodiment']}, joints in {contract['units']}, "
              f"wrist camera {'used' if contract['wrist'] else 'not used'} by this checkpoint")
        if abs(contract["fps"] - a.hz) > 1e-6:
            print(f"WARNING the policy's steps are 1/{contract['fps']:g} s; --hz {a.hz:g} plays its movements {a.hz / contract['fps']:.2g} times as fast (the speed limit stays)")
        use_wrist = contract["wrist"] and not a.no_wrist
        for name, src in (("front", a.front_cam), ("wrist", a.wrist_cam))[:1 + use_wrist]:
            cams.append(MockCamera(name) if a.mock_robot else Camera(src, width, height, name=f"{name} camera"))
        robot = make(contract["units"])
        check_before_run(robot, a, contract["units"])
        if not a.dry_run and not a.yes and not a.mock_robot:
            show_cameras(cams, a)
            print(STOPPING[a.no_return])
            ask("Are the cameras the right way round? Clear the space around the arm and keep a hand on its power switch. The arm WILL MOVE. Enter to start, Ctrl+C to leave. ")
        say = quietly(print)

        def save(log):
            if not a.log:
                return
            try:                                            # the arm comes first: a full disk must not stop the way back
                path = Path(a.log)
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + ".part")
                part.write_text(json.dumps(dict(log, server={k: i.get(k) for k in ("ckpt", "step", "weights", "v2")})) + "\n")
                os.replace(part, path)
            except OSError as e:
                say(f"WARNING the log could not be written: {e}")
        try:                                                # open() too: a Ctrl+C right after it must still switch the motors off
            robot.open(torque=not a.dry_run)
            if a.dry_run and not robot.calibrated():
                print(f"WARNING {NOT_CALIBRATED}")
            log = run(robot, cams[0], cams[1] if use_wrist else None, server, contract, a, save=save)
        finally:
            switch_off(robot)                               # run() has done it, unless it stopped before its loop
        save(log)
        if a.log:
            say(f"log: {a.log}")
        return 0 if log["stopped"] in ("time", "Ctrl+C") and log["motors_off"] else 1
    finally:
        for c in cams:
            c.close()
        server.close()


def check_before_run(robot, a, units: str, out=print):
    """The range part of --check-calib again, before every run: a joint that was not swept to both ends has its zero in the wrong place. Whether the
    motors hold this calibration at all is checked when the arm is opened."""
    if not a.dry_run and units == "percent" and not robot.calibration() and not getattr(robot, "known_range", False):
        raise RuntimeError("this arm counts in percent of its range, and the range is not known: its speed cannot be limited, so it does not move. " + NOT_CALIBRATED)
    bad = [f for f in check_ranges(robot.calibration()) if not f["ok"]] if robot.calibration() else []
    if bad:
        show(bad, out)
        if not a.dry_run and not a.allow_odd_range:
            raise RuntimeError("the calibration looks wrong, so the arm does not move. Run lerobot-calibrate again (README.md, step 2). If the range is right for "
                               "this arm, --allow-odd-range goes on")


def show_cameras(cams, a, out=print):
    """Say which camera is which, and save what each sees, before the arm moves."""
    for c, name, src in zip(cams, ("front", "wrist"), (a.front_cam, a.wrist_cam)):
        out(f"{name} camera: --{name}-cam {src}")
    path = Path(a.preview or Path(tempfile.gettempdir()) / "so100_cameras.jpg")
    Image.fromarray(np.concatenate([prepare(c.read()) for c in cams], 1)).save(path)
    out(f"what they see now ({' on the left, '.join(('front', 'wrist')[:len(cams)])}{' on the right' if len(cams) > 1 else ''}): {path}")


# Stopped like Ctrl+C. Ctrl+Z and Ctrl+\ too: a sleeping or dead client would leave the motors on.
STOPS = ("SIGTERM", "SIGTSTP", "SIGQUIT")


def _stop(*_):
    raise KeyboardInterrupt


def _hang_up(*_):
    """Like SIGTERM, but once: a closing terminal may send it twice, and a second stop means limp at once."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    raise KeyboardInterrupt


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nstopped")
        sys.exit(130)
    except (RuntimeError, OSError) as e:                 # OSError: LeRobot's connection errors too
        sys.exit(f"ERROR {str(e).strip()}")
