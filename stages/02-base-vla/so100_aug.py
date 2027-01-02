"""Training only, all off by default (V2.md, section 5o): the state of an SO-100/101 arm that no store has (train.py --so100-state-jitter),
the same arm in a mirror (--so100-mirror), samples whose main picture is black (--so100-cam-drop), and stronger picture changes with a small turn ($OPI_V2_IMAGE_JITTER). A file of its own, so that the
mix cache's name (mix_cache.CODE) stays."""
from __future__ import annotations

import math
import os
import re

import numpy as np

from batches import ImageAug

# How far the range of a set's joints lies from the median range of all sets, in units of the normalised state (-1 ... 1), as standard
# deviations over 867 public SO-100/101 sets: the middle's shift, and the logarithm of the width's ratio. Pan, lift, elbow, flex, roll.
SHIFT, SPAN = np.array([0.40, 0.15, 0.25, 0.60, 1.00]), np.array([0.40, 0.16, 0.27, 0.40, 0.75])
JITTER = "OPI_V2_IMAGE_JITTER"
# --so100-mirror. PICTURES: every picture a v2 sample can hold, [..., H, W, 3]. MIRROR: the slots that count the other way in a mirror, shoulder_pan
# and wrist_roll. The other three turn in the arm's own upright plane, which a mirror keeps, and so does how far the jaw is open. SIDED: texts that a
# mirror makes untrue: a side, or a square of a chess board ("e2 to e4", "e2e4"), which a mirror puts on another file. FOREIGN: texts that may name a side in another
# language, as some owners of so100_v4 write: anything beyond ASCII (also an English text with a curly quote: it only loses its mirror), and the side words of Spanish,
# Portuguese, French, Italian, German and Dutch. PLACED: what names a place in the picture or a side, and is not turned here.
PICTURES = ("image", "past_images", "video_frames", "future_images", "wrist_image", "wrist_left_image", "wrist_right_image")
MIRROR = [0, 4]
SIDED = re.compile(r"left|right|clockwise|letter|word|\b(?:[a-hkqrn]?x?[a-h][1-8])+\b")          # with a piece's letter or a capture too: "nf3", "qxd4"
FOREIGN = re.compile(r"[^\x00-\x7f]|izquierd|derech|gauche|droite|link[es]|recht[es]|esquerd|direit|sinistr|destr")
MIRROR_RULE = 3     # which samples --so100-mirror leaves alone, in the run's arguments: 3 since 2 January, with FOREIGN; 2 from 31 December, with the squares; none there: 1, sides alone. Count up with every change
PLACED = ("reason", "boxes", "box", "points", "masks")
FLAT = 3.0          # --so100-cam-drop: a wrist picture whose pixels spread less shows nothing (v2_frames.WRIST_BLANK_STD, 5, before the colour jitter)


class StateJitter:
    """A source whose SO-100/101 samples have the five arm joints of their state moved and stretched, x times the measured size, as the state of
    an arm the run never saw is under sim_server.py --so100-arm. The draw number decides, so a resumed run sees the same. The targets, the
    gripper and every other robot stay as they are, and so does a sample without a draw (validation)."""

    def __init__(self, src, x, seed, clip=5.0):
        self.src, self.x, self.seed, self.clip = src, float(x), int(seed), float(clip)

    def __len__(self):
        return len(self.src)

    def get(self, i, draw=None):
        s = self.src.get(i, draw)
        if draw is None or s["embodiment"] not in ("so100", "so101"):
            return s
        g, state = np.random.default_rng((self.seed, 97, int(draw))), np.array(s["state"], np.float32)
        state[:5] = np.clip(state[:5] * np.exp(self.x * SPAN * g.standard_normal(5)) + self.x * SHIFT * g.standard_normal(5), -self.clip, self.clip)
        return dict(s, state=state)

    def __getattr__(self, name):
        if name == "src":            # not there yet while a worker unpickles it
            raise AttributeError(name)
        return getattr(self.src, name)


class Mirror:
    """A source whose SO-100/101 samples are mirrored left to right with probability p, a valid sample of the mirrored arm on the mirrored table. One
    draw decides for all of a sample: the current, past, future (V-JEPA 2's targets are made from them later) and wrist pictures are flipped,
    shoulder_pan and wrist_roll change sign in the state, the targets and the previous action, and the FAST codes are made again (codes: actions, robot,
    used slots -> codes). The sign change is exact in the normalised numbers too: the mirrored arm's own range is -hi ... -lo, and relative targets have a
    symmetric scale. Left as it is: every other robot, a sample without a draw (validation), one whose text names a side or may do so in another language (SIDED, FOREIGN), one with anything that names a
    place in the picture (PLACED: reasoning text with its points, boxes), and one whose future comes as ready-made latents, which cannot be flipped."""

    def __init__(self, src, p, seed, codes):
        self.src, self.p, self.seed, self.codes = src, float(p), int(seed), codes

    def __len__(self):
        return len(self.src)

    def turns(self, s, draw) -> bool:
        """Whether this draw mirrors sample s."""
        if draw is None or s["embodiment"] not in ("so100", "so101") or np.random.default_rng((self.seed, 101, int(draw))).random() >= self.p:
            return False
        ready = s.get("latents") is not None and (s.get("has_video") or s.get("has_clean"))
        text = s["instruction"].lower()
        return not (ready or SIDED.search(text) or FOREIGN.search(text) or any(s.get(k) is not None for k in PLACED))

    def get(self, i, draw=None):
        s = self.src.get(i, draw)
        if not self.turns(s, draw):
            return s
        s = dict(s, **{k: np.ascontiguousarray(s[k][..., ::-1, :]) for k in PICTURES if s.get(k) is not None})
        for k in ("state", "actions", "prev_action", "grasp_evt"):          # grasp_evt: --grasp-event-weight (frontier.py)
            if s.get(k) is not None:
                s[k] = np.array(s[k])
                s[k][..., MIRROR] *= -1
        if s.get("codes") is not None:
            s["codes"] = self.codes(s["actions"], s["embodiment"], s["action_dim_mask"])
        return s

    def __getattr__(self, name):
        if name == "src":            # not there yet while a worker unpickles it
            raise AttributeError(name)
        return getattr(self.src, name)


class CamDrop:
    """A source whose SO-100/101 samples lose their main picture with probability p and keep the wrist's: the policy then has to act by the wrist view, the state
    and the instruction, which look alike on a new table. The current and the past main pictures are black (the past ones show the same table). The wrist view, the
    state, the instruction, the actions and the FAST codes stay. The future of a picture that the model does not see is nothing to learn from: the sample has
    no video target (has_video, has_clean). Left as it is: every other robot, a sample without a draw (validation), one without a usable wrist view, one
    whose reasoning text, boxes or points are about the main picture (PLACED), and one that loses its wrist view in this draw: V2Samples' own
    wrist dropout, the same random number as there, so no sample loses both. draws: a stream of its own, so no other draw of the run moves."""

    def __init__(self, src, p, seed, wrist_dropout=0.0):
        self.src, self.p, self.seed, self.wrist_dropout = src, float(p), int(seed), float(wrist_dropout)

    def __len__(self):
        return len(self.src)

    def drops(self, s, draw) -> bool:
        """Whether this draw takes the main picture from sample s."""
        if draw is None or s["embodiment"] not in ("so100", "so101") or np.random.default_rng((self.seed, 103, int(draw))).random() >= self.p:
            return False
        wrist = s.get("wrist_image")
        if not s.get("has_wrist") or wrist is None or np.asarray(wrist).std() < FLAT or any(s.get(k) is not None for k in PLACED):
            return False
        from v2 import WRIST_STREAM
        return not (self.wrist_dropout > 0 and np.random.default_rng((self.seed, WRIST_STREAM, int(draw))).random() < self.wrist_dropout)

    def get(self, i, draw=None):
        s = self.src.get(i, draw)
        if not self.drops(s, draw):
            return s
        s = dict(s, **{k: np.zeros_like(s[k]) for k in ("image", "past_images", "video_frames") if s.get(k) is not None})
        if s.get("latents") is not None:
            s["latents"] = np.zeros_like(s["latents"])
        return dict(s, **{k: False for k in ("has_video", "has_clean") if k in s})

    def __getattr__(self, name):
        if name == "src":            # not there yet while a worker unpickles it
            raise AttributeError(name)
        return getattr(self.src, name)


class TurnedAug(ImageAug):
    """ImageAug after a turn of up to `turn` degrees, one a draw, the same on every frame of it: the current, the past and the future ones."""

    def __init__(self, turn, *a, **kw):
        super().__init__(*a, **kw)
        self.turn = float(turn)

    def params(self, draw, H, W):
        q = super().params(draw, H, W)
        full = tuple(self.scale) == (1.0, 1.0)          # a wrist view is not turned (v2_frames.wrist_aug)
        return dict(q, turn=0.0 if full else float(np.random.default_rng((self.seed, 4243, int(draw))).uniform(-self.turn, self.turn)))

    def apply(self, frame, q):
        from PIL import Image
        if q["turn"]:
            frame = np.asarray(Image.fromarray(frame).rotate(q["turn"], Image.Resampling.BILINEAR))
        return super().apply(frame, q)


def image_jitter() -> list[float] | None:
    """$OPI_V2_IMAGE_JITTER, "brightness,contrast,saturation,hue,turn" (0.3,0.4,0.4,0.05,5), or None: not set, ImageAug's own 0.1,0.1,0.1,0.05,0."""
    text = os.environ.get(JITTER)
    if not text:
        return None
    try:
        got = [float(x) for x in text.split(",")]
    except ValueError:
        got = []
    if len(got) != 5 or not all(math.isfinite(x) and x >= 0 for x in got) or max(got[:3]) >= 1 or got[3] > 0.5 or got[4] > 45:
        raise ValueError(f"{JITTER}={text}: five numbers, brightness,contrast,saturation (below 1), hue (at most 0.5) and turn (at most 45 degrees)")
    return got


def make_aug(seed, scale, ratio):
    """The robot pictures' crop and jitter: batches.ImageAug itself without the variable."""
    j = image_jitter()
    return ImageAug(seed=seed, scale=scale, ratio=ratio) if j is None else TurnedAug(j[4], seed, scale, ratio, *j[:4])


def settle_arguments(a, error):
    """The checks of --so100-state-jitter, --so100-mirror, --so100-cam-drop and the variable, whose value goes into the run's arguments (image_jitter)."""
    try:
        a.image_jitter = image_jitter() if a.stage == "2b" else None
    except ValueError as e:
        error(str(e))
    if not (math.isfinite(a.so100_state_jitter) and a.so100_state_jitter >= 0):
        error("--so100-state-jitter must be 0 or more")
    if a.so100_state_jitter and (a.stage != "2b" or a.v2_data == "bridge"):
        error("--so100-state-jitter belongs to stage 2b with a v2 loader, which has the SO-100")
    if not 0 <= a.so100_mirror <= 1:          # nan too
        error("--so100-mirror is a probability: 0 to 1")
    if a.so100_mirror and (a.stage != "2b" or a.v2_data == "bridge"):
        error("--so100-mirror belongs to stage 2b with a v2 loader, which has the SO-100")
    if a.so100_mirror:                        # without the mirror the arguments stay as they were
        a.so100_mirror_rule = MIRROR_RULE
    if not 0 <= a.so100_cam_drop <= 1:
        error("--so100-cam-drop is a probability: 0 to 1")
    if a.so100_cam_drop and (a.stage != "2b" or a.v2_data == "bridge" or not a.wrist):
        error("--so100-cam-drop belongs to stage 2b with a v2 loader and --wrist 1: only the wrist view is left of a sample's pictures")
    if a.image_jitter and a.no_image_aug:
        error(f"{JITTER} with --no-image-aug: one or the other")
    if a.image_jitter and a.image_jitter[4] and a.reasoning:
        error(f"{JITTER} turns the picture, and the points in the reasoning text follow its crop only: --reasoning 0, or a turn of 0")


def check_resume(a, was: dict) -> list[str]:
    """What a resume changes; a checkpoint without the settings had them off."""
    changed = [f"{k}={was.get(k) or off}, not {getattr(a, k) or off}" for k, off in (("so100_state_jitter", 0), ("so100_mirror", 0), ("so100_cam_drop", 0), ("image_jitter", None)) if (was.get(k) or off) != (getattr(a, k) or off)]
    if a.so100_mirror and was.get("so100_mirror") and (was.get("so100_mirror_rule") or 1) != MIRROR_RULE:
        changed.append(f"so100_mirror_rule={was.get('so100_mirror_rule') or 1}, not {MIRROR_RULE} (1 mirrors texts with a chess square too, 2 leaves them alone, 3 also texts in other languages that may name a side)")
    return changed
