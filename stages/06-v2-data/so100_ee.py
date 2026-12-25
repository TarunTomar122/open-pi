"""End-effector deltas for SO-100 and SO-101 (OPI_V2_SO100_EE=1), as Bridge's WidowX has them, so that a checkpoint
trained on Bridge meets numbers of the same meaning. Only numpy here.

A set's joints become degrees of the SO-101 model (so101_new_calib.urdf of TheRobotStudio/SO-ARM100, Apache-2.0;
the SO-100 has the same layout and nearly the same lengths):
  the older calibration (so100_calib.py: keep)   shoulder_lift = 90 - old, elbow_flex = old - 90, the others as they are
  the newer one (flip, and ArmnetBench)          -100 ... 100 is each joint's range, or degrees where the set has them
Then the tool's pose: x forward, y left, z up, and a rotation that is zero with the gripper straight down.
  state    x, y, z, roll, pitch, yaw, gripper
  action   step k: the move from target k - 1 to target k (step 0: from the state), x, y, z and the rotation in the
           base's axes, and the gripper's target
The way back adds the steps up and solves the five joints for each pose (damped least squares, from the joints of the
step before). Five joints cannot reach every pose, so a predicted chunk comes back as the nearest one.
"""
from __future__ import annotations

import numpy as np

from convert import matrix_to_rpy, rpy_to_matrix

# xyz and rpy of each joint's origin; every joint turns about its z axis. The last row is the tool frame.
CHAIN = (((0.0388353, 0.0, 0.0624), (3.14159265, 0.0, -3.14159265)),
         ((-0.0303992, -0.0182778, -0.0542), (-1.57079633, -1.57079633, 0.0)),
         ((-0.11257, -0.028, 0.0), (0.0, 0.0, 1.57079633)),
         ((-0.1349, 0.0052, 0.0), (0.0, 0.0, -1.57079633)),
         ((0.0, -0.0611, 0.0181), (1.57079633, 0.0486795, 3.14159265)))
TOOL = ((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159265, 0.0))
LIMIT = np.degrees([1.91986, 1.74533, 1.69, 1.65806, 2.79])
ORIGINS = [(np.array(x), rpy_to_matrix(np.array(r))) for x, r in CHAIN]
TOOL_X, TOOL_R = np.array(TOOL[0]), rpy_to_matrix(np.array(TOOL[1]))
ROT_WEIGHT = 0.1            # metres per radian in the solver's error
# The scales, around the 1st to 99th percentiles of the training sets; the steps' are symmetric, so no move is 0.
STEP = np.array([0.085, 0.085, 0.10, 0.40, 0.50, 0.70])
POSE_LO = np.array([0.0, -0.30, -0.10, -3.2, -1.6, -3.2])        # roll and yaw go all the way round
POSE_HI = np.array([0.45, 0.30, 0.50, 3.2, 1.6, 3.2])


def forward(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joints in degrees [..., 5] -> the tool's position [..., 3] and rotation [..., 3, 3] in the base's axes."""
    t = np.radians(np.asarray(q, np.float64))
    R, x = np.broadcast_to(np.eye(3), (*t.shape[:-1], 3, 3)), np.zeros((*t.shape[:-1], 3))
    for k, (o, Ro) in enumerate(ORIGINS):
        x = x + (R @ o[:, None])[..., 0]
        c, s, z = np.cos(t[..., k]), np.sin(t[..., k]), np.zeros(t.shape[:-1])
        Rz = np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, z + 1], -1)], -2)
        R = R @ Ro @ Rz
    return x + (R @ TOOL_X[:, None])[..., 0], R @ TOOL_R


def _down() -> np.ndarray:
    """The tool's rotation at pan 0 and roll 0 with the gripper straight down."""
    a = np.linspace(-180, 180, 7201)
    q = np.zeros((len(a), 5))
    q[:, 3] = a
    R = forward(q)[1]
    return R[int(np.argmin(R[:, 2, 2]))]          # the tool's z axis is the way the gripper points


DOWN = _down()


def pose(q):
    x, R = forward(q)
    return x, R @ DOWN.T


def rotvec(R) -> np.ndarray:
    """Rotation matrices -> axis times angle (radians)."""
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    a = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))[..., None]
    return w * np.where(a > 1e-6, a / np.maximum(2 * np.sin(a), 1e-9), 0.5)


def solve(x, R, q0, iters=30, damp=0.02) -> np.ndarray:
    """The joints (degrees) nearest to a tool pose, from q0 [..., 5], inside the joint limits."""
    q = np.array(q0, np.float64)
    for _ in range(iters):
        err = lambda qq: (lambda p: np.concatenate([x - p[0], ROT_WEIGHT * rotvec(R @ np.swapaxes(p[1], -1, -2))], -1))(pose(qq))
        e = err(q)
        J = np.stack([(e - err(q + 0.01 * np.eye(5)[k])) / 0.01 for k in range(5)], -1)      # per degree
        J = J * (180 / np.pi)
        A = np.swapaxes(J, -1, -2) @ J + damp ** 2 * np.eye(5)
        d = np.linalg.solve(A, (np.swapaxes(J, -1, -2) @ e[..., None]))[..., 0]
        q = np.clip(q + np.clip(np.degrees(d), -20, 20), -LIMIT * 1.15, LIMIT * 1.15)
        if np.abs(d).max() < 1e-5:
            break
    return q


class EeNorm:
    """v2_frames.Normaliser's interface (state, action, action_inverse) around a set's own joint Normaliser
    (joints), which also scales the gripper."""

    def __init__(self, joints, old: bool, percent: bool):
        self.joints, self.old = joints, bool(old)
        self.scale = LIMIT / 100 if percent and not old else np.ones(5)

    def degrees(self, raw):
        q = np.asarray(raw, np.float64)[..., :5] * self.scale
        if self.old:
            q = np.stack([q[..., 0], 90 - q[..., 1], q[..., 2] - 90, q[..., 3], q[..., 4]], -1)
        return q

    def native(self, q):
        if self.old:
            q = np.stack([q[..., 0], 90 - q[..., 1], q[..., 2] + 90, q[..., 3], q[..., 4]], -1)
        return q / self.scale

    def state(self, s):
        x, R = pose(self.degrees(s))
        p = np.concatenate([x, matrix_to_rpy(R)], -1)
        out = np.asarray(self.joints.state(s), np.float32).copy()
        out[..., :6] = np.clip(2 * (p - POSE_LO) / (POSE_HI - POSE_LO) - 1, -1, 1)
        return out

    def action(self, a, state=None):
        if state is None:
            raise ValueError("end-effector steps need the state")
        a = np.asarray(a, np.float32)
        x, R = pose(np.concatenate([self.degrees(state)[None], self.degrees(a)]))
        d = np.concatenate([np.diff(x, axis=0), rotvec(R[1:] @ np.swapaxes(R[:-1], -1, -2))], -1)
        out = np.asarray(self.joints.action(a, state), np.float32).copy()
        out[..., :6] = np.clip(d / STEP, -1, 1)
        return out

    def action_inverse(self, a, state=None):
        a = np.asarray(a, np.float32)
        d = np.clip(a[..., :6], -1, 1) * STEP
        q = self.degrees(state)
        x, R = pose(q)
        out = np.asarray(self.joints.action_inverse(a, state), np.float32).copy()       # the gripper
        for k in range(len(a)):
            ang = np.linalg.norm(d[k, 3:])
            u = d[k, 3:] / ang if ang > 1e-9 else np.zeros(3)
            K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
            x, R = x + d[k, :3], (np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K) @ R
            q = solve(x, R, q)
            out[k, :5] = self.native(q)
        return out
