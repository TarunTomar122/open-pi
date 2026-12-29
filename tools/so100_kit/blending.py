"""Turn overlapping action chunks into one safe command per step, for a six-joint SO-100/SO-101 arm.

Everything here works on joint targets [6]: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper. The
policy server sends absolute targets (it has already added the arm's position), so chunks from different moments
can be averaged as they are. Needs numpy only.

  ChunkBlender   which target belongs to step k, from the chunks that cover it
  SafetyGuard    joint limits, and how far a target may move in one step
  Ramp           the short moves between two targets, at the motors' rate
  Pace           how far the joints may move in the command that goes out now: a speed limit by the clock, with a slow start
"""
from __future__ import annotations

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
N = len(JOINTS)
BLEND_K = -0.3


class ChunkBlender:
    """k: how the chunks that cover a step are averaged.
      k = 0   not at all: the newest chunk alone (receding horizon)
      k > 0   temporal ensembling as in ACT: weight exp(-k * i), i = 0 for the OLDEST chunk, so a small k (0.01) is close to a
              plain mean and a larger one trusts the older chunks more, which is smoother and slower to react
      k < 0   the same formula the other way round: the newest chunk weighs most
    The default, -0.3, is of the last kind: a policy that plans again at every step knows most in its newest chunk.
    Only the five arm joints are averaged. The gripper always comes from the newest chunk: the mean of "open" and "shut" is a
    half-closed jaw that nobody asked for.
    A chunk made at step s covers the steps s, s + 1, ... s + its length - 1."""

    def __init__(self, k: float = BLEND_K):
        self.k = float(k)
        self.chunks: list[tuple[int, np.ndarray]] = []          # (first step, [H, 6]), oldest first

    def add(self, chunk, step: int):
        c = np.array(chunk, np.float64)
        if c.ndim != 2 or c.shape[1] != N or not len(c):
            raise ValueError(f"a chunk is [steps, {N}] joint targets, got {c.shape}")
        if not np.isfinite(c).all():
            raise ValueError("the chunk has infinite or missing numbers")
        self.chunks = sorted([x for x in self.chunks if x[0] != step] + [(int(step), c)], key=lambda x: x[0])

    def covering(self, step: int) -> list[tuple[int, np.ndarray]]:
        """(the step a chunk was made at, its target for `step`), oldest first."""
        return [(s, c[step - s]) for s, c in self.chunks if 0 <= step - s < len(c)]

    def weights(self, n: int) -> np.ndarray:
        """The weights of n chunks, oldest first; they add up to 1."""
        if self.k == 0:
            return np.eye(n)[-1]
        x = -self.k * np.arange(n)
        w = np.exp(x - x.max())
        return w / w.sum()

    def get(self, step: int) -> np.ndarray | None:
        """The target for this step, or None when no chunk covers it. Steps are asked for in order: chunks that end before this
        one are forgotten."""
        self.chunks = [(s, c) for s, c in self.chunks if s + len(c) > step]
        got = self.covering(step)
        if not got:
            return None
        out = self.weights(len(got)) @ np.stack([x for _, x in got])
        out[N - 1] = got[-1][1][N - 1]
        return out


class SafetyGuard:
    """The last stop before the motors. A target is first put inside the joint limits, then within max_lead of where the arm really
    is, so a blocked arm is not pushed harder and harder, then within max_step of the target one step before.
    A target with infinite or missing numbers is not used at all: the arm holds.

    What it cannot do: it knows joints, not the table. A slow move within the limits can still touch something.

    max_step, max_lead (default twice max_step), lo, hi: one number or six, in the arm's own units."""

    def __init__(self, max_step, lo, hi, max_lead=None):
        six = lambda x: np.broadcast_to(np.asarray(x, np.float64), (N,)).copy()
        self.max_step, self.lo, self.hi = six(max_step), six(lo), six(hi)
        self.max_lead = six(max_lead) if max_lead is not None else 2 * self.max_step
        if not ((self.max_step > 0).all() and (self.max_lead > 0).all() and (self.lo < self.hi).all()):
            raise ValueError("max_step and max_lead must be above 0, and lo below hi")
        self.goal = self.before = None
        self.step = None
        self.checked = self.held = 0
        self.clipped = np.zeros(N, int)

    def reset(self, measured):
        """Start from here. A joint that already is outside its limits may stay there: its limit moves out to it, so that the
        first command never makes the arm jump."""
        m = np.asarray(measured, np.float64).reshape(N)
        if not np.isfinite(m).all():
            raise ValueError(f"the arm's position is not finite: {m}")
        self.lo, self.hi = np.minimum(self.lo, m), np.maximum(self.hi, m)
        self.goal = self.before = m.copy()
        self.step = None

    def filter(self, target, measured, step: int, share: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(the target the arm may go to, which joints were changed). step: a second target for the same step (a newer chunk
        came in) is measured from the step before too, so it cannot add a second max_step. share: how much of max_step is allowed
        now (Pace.share, the slow start)."""
        if self.goal is None:
            raise RuntimeError("call reset() with the arm's position first")
        if step != self.step:
            self.before, self.step = self.goal, step
        t, m = np.asarray(target, np.float64).reshape(N), np.asarray(measured, np.float64).reshape(N)
        self.checked += 1
        if not np.isfinite(t).all():
            self.held += 1
            self.goal = self.before
            return self.goal.copy(), np.ones(N, bool)
        x = np.clip(t, self.lo, self.hi)
        if np.isfinite(m).all():
            x = np.clip(x, m - self.max_lead, m + self.max_lead)
        most = self.max_step * min(1.0, share)
        x = np.clip(x, self.before - most, self.before + most)      # last, so it always holds; `before` is inside the limits
        changed = np.abs(x - t) > 1e-6
        self.clipped += changed
        self.goal = x
        return x.copy(), changed

    def report(self) -> dict:
        n = max(1, self.checked)
        return dict(targets=self.checked, held=self.held, changed_share={j: round(float(c / n), 4) for j, c in zip(JOINTS, self.clipped)})


class Ramp:
    """Straight moves from one target to the next in `ticks` small commands, never faster than max_step per `ticks`, or than what
    tick() is given."""

    def __init__(self, start, max_step, ticks: int):
        self.at = np.asarray(start, np.float64).reshape(N).copy()
        self.goal, self.left, self.ticks = self.at.copy(), 0, max(1, int(ticks))
        self.most = np.broadcast_to(np.asarray(max_step, np.float64), (N,)) / self.ticks

    def to(self, goal):
        self.goal, self.left = np.asarray(goal, np.float64).reshape(N).copy(), self.ticks

    def tick(self, most=None) -> np.ndarray:
        """The next command. most: how far it may be from the last one, instead of max_step / ticks (Pace.allow)."""
        most = self.most if most is None else most
        d = (self.goal - self.at) / max(1, self.left)
        self.at = self.at + np.clip(d, -most, most)
        self.left = max(0, self.left - 1)
        return self.at.copy()


class Pace:
    """The speed limit, by the clock and not by counting steps, so it holds at any --hz and when the loop runs late or catches up.
    speed: units a second, one number or six. tick: the seconds between two commands. The allowance starts at LOW of the speed and
    grows to all of it over SLOW_START seconds of motion; restart() begins that again, and so does a gap in the commands."""

    LOW, SLOW_START, GAP = 0.2, 2.5, 0.5

    def __init__(self, speed, tick: float):
        self.speed, self.tick = np.broadcast_to(np.asarray(speed, np.float64), (N,)).copy(), float(tick)
        if not (np.isfinite(self.speed).all() and (self.speed > 0).all() and self.tick > 0):
            raise ValueError("a speed limit and a tick are above 0")
        self.moving, self.last = 0.0, None

    def restart(self):
        self.moving = 0.0

    def share(self) -> float:
        return self.LOW + (1 - self.LOW) * min(1.0, self.moving / self.SLOW_START)

    def allow(self, now: float) -> np.ndarray:
        """How far each joint may move in the command that is sent at `now`. A late command gets no more than one tick's worth, an early
        one gets less, so commands that bunch up add no speed."""
        since = self.tick if self.last is None else max(0.0, now - self.last)
        if since > max(self.GAP, 3 * self.tick):
            self.restart()
        self.last = now
        dt = min(since, self.tick)
        most = self.speed * self.share() * dt
        self.moving += dt
        return most


def jerk(x, rate: float) -> np.ndarray:
    """The mean absolute third derivative of each joint of a trajectory [n, 6] (units a second cubed): low is smooth."""
    x = np.asarray(x, np.float64)
    return np.abs(np.diff(x, 3, axis=0)).mean(0) * rate ** 3 if len(x) > 3 else np.full(x.shape[-1], np.nan)
