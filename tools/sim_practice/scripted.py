"""The scripted expert of stage 5: clean demonstrations, and takeovers of an episode that a policy began.

It reads the true object poses, but moves only as a policy can: every step is a Bridge action (metres,
radians, gripper 0 or 1) inside Bridge's 1st to 99th percentile (LO, HI; what the action normaliser can
express), converted for the simulator by the policy's own function. It is closed on the controller's
target pose, so it can start from wherever a policy left the arm: it opens the gripper, rises, levels
roll and pitch, turns the wrist to the object as it lies now, grasps, checks, and tries again if it missed.
"""
from __future__ import annotations

import numpy as np
from transforms3d.euler import euler2mat, mat2euler
from transforms3d.quaternions import quat2mat

from practice_tasks import OBJECTS, REGISTRY

# Bridge's action percentiles (meta/stats.json), rounded inwards: x y z roll pitch yaw
LO = np.array([-0.0285, -0.0425, -0.0254, -0.0854, -0.0951, -0.1728])
HI = np.array([0.0284, 0.0417, 0.0400, 0.0856, 0.0791, 0.1669])
NEAR, TRANSIT = 0.022, 0.035          # metres a step near the objects and above them
CLOSE_STEPS, OPEN_STEPS = 3, 3
LOWEST = 0.018                        # a lower target presses the fingertips on the table, and they cannot close
SETTLED = 0.006                       # the arm is this close to where it was sent before the gripper moves
DOWN = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])      # sim_eval.DEFAULT_ROT: the gripper pointing down
wrap = lambda a, period=2 * np.pi: (a + period / 2) % period - period / 2


class Done(Exception):
    """The episode is over (its step limit)."""


class Scripted:
    def __init__(self, rec, task: str, rng, to_sim, noise: float = 1.0):
        self.rec, self.task, self.spec, self.rng, self.to_sim = rec, task, REGISTRY[task], rng, to_sim
        self.u = rec.env.unwrapped
        self.base = self.u.agent.robot.pose.inv()
        self.arm = self.u.agent.controller.controllers["arm"]
        self.src = self.u.episode_source_obj
        lay = self.u._layout["objects"]
        self.size = np.array(OBJECTS[lay[0]["name"]]["size"], float)
        self.round = bool(OBJECTS[lay[0]["name"]].get("round"))
        height = lambda o: OBJECTS[o["name"]]["size"][1 if o["upright"] else 2]
        self.tall = max([height(o) for o in lay[1:]] + [0.0])
        self.table = float(self.u.table_z - self.u.agent.robot.pose.p[2])
        self.speed = float(rng.uniform(1 - 0.2 * noise, 1.0))
        self.off = rng.normal(0, 0.003, 2) * noise
        self.place_off = np.clip(rng.normal(0, 0.005, 2), -0.01, 0.01) * noise
        self.yaw_off = float(rng.normal(0, 0.05)) * noise
        self.jitter = 0.0008 * noise
        self.tries = 0

    # ---- one step
    def target(self):
        t = self.arm._target_pose
        return np.array(t.p, float), quat2mat(t.q)

    def step(self, goal, yaw, open_, near=True):
        """One step towards the target position `goal` (robot frame) and wrist angle `yaw`, levelling on the way."""
        if self.rec.over():
            raise Done
        p, R = self.target()
        r0, p0, y0 = mat2euler(R @ DOWN.T)
        dy = 0.0 if yaw is None else float(np.clip(wrap(yaw - y0), LO[5] * self.speed, HI[5] * self.speed))
        dR = euler2mat(0, 0, y0 + dy) @ DOWN @ R.T              # what is left to turn: the yaw's share and all the tilt
        rpy = np.clip(mat2euler(dR), LO[3:], HI[3:])
        # The controller turns its target about the gripper's present position, which lags behind the target
        cur = np.array(self.arm.ee_pose_at_base.p, float)
        moved = cur + euler2mat(*rpy) @ (p - cur)
        d = np.asarray(goal, float) - moved
        n = np.linalg.norm(d)
        if n > 1e-4:
            top = (NEAR if near else TRANSIT) * self.speed
            d = d * min(1.0, top / n)
            if n > 0.01:
                d = d + self.rng.normal(0, self.jitter, 3)
            d = d / max(1.0, float(np.max(d / np.where(d > 0, HI[:3], LO[:3]))))      # slower, not another direction
        c = np.r_[d, rpy, 1.0 if open_ else 0.0]
        self.rec.step(self.to_sim(c[None])[0], c)
        return n

    def move(self, goal, yaw, open_, near=True, tol=0.004, most=40, turned=True):
        """Steps until the target pose is at the goal (and, with `turned`, at the wrist angle)."""
        for _ in range(most):
            p, R = self.target()
            y = mat2euler(R @ DOWN.T)[2]
            if np.linalg.norm(np.asarray(goal) - p) < tol and (yaw is None or not turned or abs(wrap(yaw - y)) < 0.03):
                return
            self.step(goal, yaw, open_, near)

    def settle(self, yaw, open_, most=2):
        for _ in range(most):
            p, _ = self.target()
            if np.linalg.norm(np.array(self.arm.ee_pose_at_base.p) - p) < SETTLED:
                return
            self.step(p, yaw, open_)

    # ---- what it sees
    def held(self) -> bool:
        return bool(self.u.agent.check_grasp(self.src))

    def lies(self):
        """The object now, in the robot's frame: its centre, half its height, and the wrist angle to grasp it."""
        pose = self.base * self.src.pose
        R = quat2mat(pose.q)
        half = 0.5 * float(np.abs(R[2]) @ self.size)
        y0 = mat2euler(self.target()[1] @ DOWN.T)[2]
        flat = [i for i in range(3) if abs(R[2, i]) < 0.5]
        if self.round or len(flat) < 2:
            return np.array(pose.p, float), half, y0 if abs(y0) < 1.4 else 0.0
        i, j = sorted(flat, key=lambda k: self.size[k])[:2]
        period = np.pi / 2 if self.size[j] < 1.1 * self.size[i] else np.pi
        want = float(np.arctan2(R[1, i], R[0, i])) - np.pi / 2          # the fingers close along the short side
        near0 = [wrap(want, period) + k * period for k in (-1, 0, 1)]   # a turn of `period` grasps the same way
        return np.array(pose.p, float), half, wrap(min(near0, key=lambda a: abs(a - y0) + 0.5 * abs(a)))

    # ---- the plan
    def run(self):
        """Pick and place until it holds; True if the plan came to its end."""
        try:
            if self.held() and self.spec["kind"] != "lift" and not self.rec.is_open:      # a takeover from a policy that has it
                self.tries += 1
                here, _ = self.target()
                self.move([*here[:2], max(self.table + self.tall + 0.05, here[2])], None, False, near=False, tol=0.01)
                if self.held() and self.put():
                    return True
            while self.tries < 4:
                self.tries += 1
                if self.pick() and self.put():
                    return True
        except Done:
            pass
        return False

    def pick(self) -> bool:
        p, half, yaw = self.lies()
        yaw = yaw + self.yaw_off
        off = self.off if self.tries == 1 else np.zeros(2)
        up = max(self.table + self.tall + 0.05, p[2] + 0.07)
        here, _ = self.target()
        if not self.rec.is_open:
            self.step(here, None, True)
        if here[2] < up - 0.01:
            self.move([*here[:2], up], yaw, True, near=False, tol=0.012, turned=False)
        self.move([*(p[:2] + off), up], yaw, True, near=False)
        p, half, yaw2 = self.lies()              # it may still have been rolling
        if abs(wrap(yaw2 - yaw)) > 0.2:
            yaw = yaw2
        z = max(p[2], self.table + LOWEST)
        self.move([*(p[:2] + off), z], yaw, True)
        self.settle(yaw, True)
        here, _ = self.target()
        for _ in range(CLOSE_STEPS):
            self.step(here, None, False)
        if not self.held():
            self.step(here, None, False)
            if not self.held():
                return False
        self.move([*here[:2], max(self.table + self.tall + 0.05, z + 0.10) if self.spec["kind"] == "lift" else
                   max(self.table + self.tall + 0.05, z + 0.05)], None, False, near=False, tol=0.01)
        return self.held()

    def put(self) -> bool:
        if self.spec["kind"] == "lift":
            here, _ = self.target()
            while True:
                self.step(here, None, False)
                if not self.held():
                    return False
        tgt = self.base * self.u.episode_target_obj.pose
        size = np.array(OBJECTS[self.spec["target"]]["size"], float)
        top = tgt.p[2] + 0.5 * float(np.abs(quat2mat(tgt.q)[2]) @ size)
        p, half, _ = self.lies()
        ee = np.array(self.arm.ee_pose_at_base.p, float)
        hang = p - ee                                       # the object is not always centred in the fingers
        drop = top + (0.012 if self.spec["kind"] == "in" else 0.006) + half - hang[2]
        goal = tgt.p[:2] + self.place_off * (0.5 if size[:2].min() < 0.06 else 1.0) - hang[:2]
        self.move([*goal, max(self.table + self.tall + 0.05, drop + 0.02)], None, False, near=False)
        if not self.held():
            return False
        self.move([*goal, drop], None, False)
        self.settle(None, False)
        here, _ = self.target()
        for _ in range(OPEN_STEPS):
            self.step(here, None, True)
        self.move([*here[:2], here[2] + 0.06], None, True, tol=0.01)
        for _ in range(4):                                  # does it stay?
            if self.rec.ok[-1]:
                return True
            self.step(self.target()[0], None, True)
        return bool(self.rec.ok[-1])
