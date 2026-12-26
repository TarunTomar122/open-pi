"""Where a YAM arm's gripper is, from its six joints, so that a two-arm move can be put into words ("left arm
forward, down") like the end-effector robots'. The link frames are those of i2rt's YAM in MuJoCo Menagerie
(i2rt_yam/yam.xml, MIT): joints turn about each link's z axis. x is forward from the arm's base, y left, z up."""
from __future__ import annotations

import numpy as np

# (position in the parent link, quaternion w x y z) of links 1 to 6, and the grasp point in link 6 (metres)
LINKS = (((0, 0, 0.0631), (1, 0, 0, 1)), ((2.5e-5, -0.02, 0.0409), (1, 1, 1, 1)), ((0.264, 0, 0), (0, 1, 0, 0)),
         ((-0.245, -0.06, 0), (1, 0, 0, 0)), ((-0.074, -0.0395, 2.5e-5), (1, -1, 1, 1)), ((0, 0.0353, 0.0395), (1, -1, 0, 0)))
GRASP = (0, 0, 0.1347)


def quat_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def gripper_pose(degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(positions (n, 3) in metres, rotations (n, 3, 3)) of the gripper in the arm's base frame; degrees: (n, 6)."""
    q = np.radians(np.atleast_2d(np.asarray(degrees, float)))
    n = len(q)
    p, R = np.zeros((n, 3)), np.repeat(np.eye(3)[None], n, 0)
    for k, (pos, quat) in enumerate(LINKS):
        p = p + R @ np.asarray(pos, float)
        c, s, turn = np.cos(q[:, k]), np.sin(q[:, k]), np.zeros((n, 3, 3))
        turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1], turn[:, 2, 2] = c, -s, s, c, 1
        R = R @ quat_matrix(quat) @ turn
    return p + R @ np.asarray(GRASP, float), R


def rpy_matrix(rpy) -> np.ndarray:
    """The rotation of roll, pitch, yaw in radians (about the fixed x, then y, then z axis): stages/06-v2-data/convert.rpy_to_matrix for one pose."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def turned(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """The rotation from Ra to Rb as a vector in the base frame (radians about x, y, z)."""
    D = Rb @ Ra.T
    a = np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))
    v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
    return v * (a / (2 * np.sin(a)) if 1e-6 < a < np.pi - 1e-3 else 0.5)
