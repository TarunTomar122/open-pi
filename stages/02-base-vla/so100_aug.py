"""Training only, both off by default (V2.md, section 5o): the state of an SO-100/101 arm that no store has (train.py --so100-state-jitter), and
stronger picture changes with a small turn ($OPI_V2_IMAGE_JITTER). A file of its own, so that the mix cache's name (mix_cache.CODE) stays."""
from __future__ import annotations

import math
import os

import numpy as np

from batches import ImageAug

# How far the range of a set's joints lies from the median range of all sets, in units of the normalised state (-1 ... 1), as standard
# deviations over 867 public SO-100/101 sets: the middle's shift, and the logarithm of the width's ratio. Pan, lift, elbow, flex, roll.
SHIFT, SPAN = np.array([0.40, 0.15, 0.25, 0.60, 1.00]), np.array([0.40, 0.16, 0.27, 0.40, 0.75])
JITTER = "OPI_V2_IMAGE_JITTER"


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
    """The checks of --so100-state-jitter and the variable, whose value goes into the run's arguments (image_jitter)."""
    try:
        a.image_jitter = image_jitter() if a.stage == "2b" else None
    except ValueError as e:
        error(str(e))
    if not (math.isfinite(a.so100_state_jitter) and a.so100_state_jitter >= 0):
        error("--so100-state-jitter must be 0 or more")
    if a.so100_state_jitter and (a.stage != "2b" or a.v2_data == "bridge"):
        error("--so100-state-jitter belongs to stage 2b with a v2 loader, which has the SO-100")
    if a.image_jitter and a.no_image_aug:
        error(f"{JITTER} with --no-image-aug: one or the other")
    if a.image_jitter and a.image_jitter[4] and a.reasoning:
        error(f"{JITTER} turns the picture, and the points in the reasoning text follow its crop only: --reasoning 0, or a turn of 0")


def check_resume(a, was: dict) -> list[str]:
    """What a resume changes; a checkpoint without the settings had them off."""
    return [f"{k}={was.get(k) or off}, not {getattr(a, k) or off}" for k, off in (("so100_state_jitter", 0), ("image_jitter", None)) if (was.get(k) or off) != (getattr(a, k) or off)]
