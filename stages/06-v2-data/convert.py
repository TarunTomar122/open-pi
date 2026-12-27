"""Per-source conversion of state and action into the shared v2 layout, on the 5 Hz grid.

Only numpy here. Every robot ends up with 7 numbers of state and 7 of action per model step:

  slot      end-effector robots (Bridge, SOAR, Fractal, BC-Z, Taco Play, DROID)   SO-100 / SO-101
  0, 1, 2   x, y, z                                                          shoulder pan, shoulder lift, elbow flex
  3, 4, 5   roll, pitch, yaw                                                 wrist flex, wrist roll, (unused, masked)
  6         gripper, 1 = open, 0 = closed                                    gripper (min-max scaled per set, 1 = open)

A two-arm robot (YAM, R1 Lite) has 14: the left arm in 0-6 and the right in 7-13, each six joints and its gripper
(AgiBot and the two FR3 arms: a hand pose in centimetres and degrees instead of the joints).
Joints are in degrees and grippers in 0 ... 100 (100 = open), about SO-100's units, so the joint
thresholds of filter_v2.py and of OPI_V2_IDLE fit both.

Action slots 0-5 are end-effector changes over one model step for the end-effector robots, and
absolute joint targets for SO-100 (as in its own data, and as SmolVLA trains it).

The grid: a source with `step` native frames per model step keeps native frames 0, step, 2*step, ...
Grid row r stands for native frame f = r * step and carries
  state[r]   the state at f
  action[r]  what happens from f to f + step:
             delta sources: the sum of the native deltas f ... f + step - 1 (exact for positions;
                            for small rotations the sum of Euler deltas is the usual approximation)
             DROID:         pose[f + step] - pose[f], from the measured pose, angles wrapped
             joint targets: the last native target in the window, at f + step - 1
             gripper:       the last native gripper command in the window
At the end of an episode the window is cut short at the last frame.
A chunk of the model is then grid rows r ... r + horizon - 1, exactly as v1's chunk is Bridge rows
j ... j + 7.
"""
from __future__ import annotations

import numpy as np

from sources import ACT_DIM, STATE_DIM

# Which of the 7 slots each embodiment uses (the rest are padding, masked out of the loss).
DIM_MASK = {
    "widowx_bridge": [True] * 7,
    "google_fractal": [True] * 7,
    "google_bcz": [True] * 7,
    "franka_taco": [True] * 7,
    "franka_droid": [True] * 7,
    "so100": [True, True, True, True, True, False, True],
    "franka_molmoact": [True] * 7,
    "franka_fmb": [True] * 7,
    "franka_hydra": [True] * 7,
    "yam_bimanual": [True] * 14,
    "aloha_bimanual": [True] * 14,
    "agibot_g1": [True] * 14,
    "r1lite_bimanual": [True] * 14,
    "fr3_bimanual": [True] * 14,
}
# Slots that hold an angle in the state (centred on their circular mean before scaling).
STATE_ANGLES = {"widowx_bridge": [3, 4, 5], "google_fractal": [3, 4, 5], "google_bcz": [3, 4, 5],
                "franka_taco": [3, 4, 5], "franka_droid": [3, 4, 5], "so100": [],
                "franka_molmoact": [3, 4, 5], "franka_fmb": [3, 4, 5], "franka_hydra": [3, 4, 5],
                "yam_bimanual": [], "aloha_bimanual": [], "agibot_g1": [], "r1lite_bimanual": [],
                "fr3_bimanual": []}
# How the gripper slot is scaled: "none" when the source already gives 1 = open, 0 = closed in its
# action; "minmax" maps the 1st-99th percentile range to 0 ... 1.
GRIPPER_ACTION = {"widowx_bridge": "none", "google_fractal": "none", "google_bcz": "none", "franka_taco": "none",
                  "franka_droid": "none", "so100": "minmax",
                  "franka_molmoact": "none", "franka_fmb": "none", "franka_hydra": "none",
                  "yam_bimanual": "minmax", "aloha_bimanual": "minmax", "agibot_g1": "minmax", "r1lite_bimanual": "minmax",
                  "fr3_bimanual": "minmax"}
GRIPPER_STATE = {"widowx_bridge": "none", "google_fractal": "minmax", "google_bcz": "minmax",
                 "franka_taco": "none", "franka_droid": "minmax", "so100": "minmax",
                 "franka_molmoact": "minmax", "franka_fmb": "minmax", "franka_hydra": "minmax",
                 "yam_bimanual": "minmax", "aloha_bimanual": "minmax", "agibot_g1": "minmax", "r1lite_bimanual": "minmax",
                 "fr3_bimanual": "minmax"}
# Human video (role video_only): no state and no action at all.
DIM_MASK["human_hand"], STATE_ANGLES["human_hand"] = [False] * 7, []
GRIPPER_ACTION["human_hand"] = GRIPPER_STATE["human_hand"] = "none"
# Tracked hands (role human_pose, hand_pose.py): AgiBot's 14 slots and axes, in the levelled head frame; the gripper
# slots are never used, because a pinch read from keypoints is too noisy to train a gripper on.
DIM_MASK["human_hands"], STATE_ANGLES["human_hands"] = [k % 7 != 6 for k in range(14)], []
GRIPPER_ACTION["human_hands"] = GRIPPER_STATE["human_hands"] = "none"
# Embodiments stored with absolute joint targets whose arm targets the loader always serves as the target
# minus the chunk's first state (grippers stay absolute), scaled with the "relative" entries of
# stats.json: on YAM the current state alone explains about 79% of the variance of the absolute targets.
RELATIVE = frozenset({"yam_bimanual", "aloha_bimanual", "agibot_g1", "r1lite_bimanual", "fr3_bimanual", "human_hands"})
# Of those, the ones stored as end-effector poses (centimetres, and roll, pitch, yaw in degrees): the first slot
# of each roll, pitch, yaw triple. Their relative rotation is R_state^T R_target, not a difference of angles.
ROTATIONS = {"agibot_g1": (3, 10), "fr3_bimanual": (3, 10), "human_hands": (3, 10)}
# SO-100 / SO-101: a larger value means wider jaws on almost every set; the sets of
# sources.GRIPPER_LOW_OPEN_OWNERS are turned over by the loader after scaling (v2_frames.Normaliser),
# and a set whose gripper does not move takes the range of its robot type (stats_v2).


# The number of a source's converter, where it changed after stores were packed (missing: 1). pack_v2.py and fix_bcz.py
# write it to the store's info.json, and the loader refuses a store of another number.
CONVERTER = {"bc_z": 2}         # 2 (25 Dec): the state's axis-angle as roll, pitch, yaw, and the measured pose change


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def wrap_closed(a):
    """Angles into (-pi, pi] (README, M1). wrap() gives [-pi, pi); the two differ only at pi itself."""
    return np.pi - (np.pi - np.asarray(a, np.float64)) % (2 * np.pi)


def quat_xyzw_to_rpy(q: np.ndarray) -> np.ndarray:
    """Quaternions (x, y, z, w) to roll, pitch, yaw (rotations about fixed x, then y, then z)."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], -1)


def rpy_to_matrix(rpy) -> np.ndarray:
    """Roll, pitch, yaw in radians (fixed x, then y, then z) to rotation matrices, R = Rz Ry Rx."""
    r, p, y = np.moveaxis(np.asarray(rpy, np.float64), -1, 0)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
                     np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
                     np.stack([-sp, cp * sr, cp * cr], -1)], -2)


def rotvec_to_matrix(v) -> np.ndarray:
    """Axis-angle vectors (radians) to rotation matrices (Rodrigues)."""
    v = np.asarray(v, np.float64)
    a = np.linalg.norm(v, axis=-1)[..., None, None]
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)
    return np.eye(3) + np.sinc(a / np.pi) * K + 0.5 * np.sinc(a / (2 * np.pi)) ** 2 * (K @ K)


def matrix_to_rpy(R) -> np.ndarray:
    R = np.asarray(R, np.float64)
    return np.stack([np.arctan2(R[..., 2, 1], R[..., 2, 2]), np.arcsin(np.clip(-R[..., 2, 0], -1, 1)),
                     np.arctan2(R[..., 1, 0], R[..., 0, 0])], -1)


# ---------- the turn a change of roll, pitch and yaw stands for ----------
# An arm action here is the difference of two measured roll, pitch, yaw triples. Near pitch +-90 degrees (a Franka's gripper held level)
# a small turn of the hand can change roll and yaw by 100 degrees each in opposite directions: the numbers are right, their size is not
# the size of the motion. The loader mends such rows (audit of 26 December: 11,881 of DROID's, 0.18%).
MEASURED_TURNS = ("franka_droid", "franka_molmoact", "franka_fmb", "franka_hydra", "google_bcz")
TURN_RATIO, TURN_MIN, TURN_DAMP = 1.5, np.radians(15), 0.15


def turn_angle(rpy, delta) -> np.ndarray:
    """The angle in radians of the rotation from rpy to rpy + delta, whatever the Euler numbers say."""
    s = np.asarray(rpy, np.float64)
    a, b = rpy_to_matrix(s), rpy_to_matrix(s + np.asarray(delta, np.float64))
    return np.arccos(np.clip((np.einsum("...ij,...ij->...", a, b) - 1) / 2, -1, 1))


def _rotvec(R) -> np.ndarray:
    """Rotation matrices to axis-angle vectors (not for turns of 180 degrees)."""
    a = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    return v * np.where(a > 1e-6, a / np.maximum(np.sin(a), 1e-9), 1.0)[..., None]


def false_turns(rpy, delta) -> np.ndarray:
    """bool per row: a component of delta is over 15 degrees and over 1.5 times the true turn."""
    big = np.abs(np.asarray(delta, np.float64)).max(-1)
    out = big > TURN_MIN
    if out.any():
        out[out] = big[out] > TURN_RATIO * turn_angle(np.asarray(rpy)[out], np.asarray(delta)[out])
    return out


def short_turns(rpy, delta) -> np.ndarray:
    """delta with its false turns (false_turns) rewritten small: the roll, pitch, yaw change that comes closest to the same rotation
    without large numbers (damped least squares, damping 0.15). Every other row comes back as it is. On DROID's rows, after the
    loader's clip, the mean error of the turn falls from 4.1 to 2.3 degrees."""
    s, d = np.asarray(rpy, np.float64), np.array(delta, np.float64)
    at = np.flatnonzero(false_turns(s, d))
    if not len(at):
        return np.array(delta)
    s, goal = s[at], rpy_to_matrix(s[at] + d[at])
    x, eye = np.zeros_like(s), TURN_DAMP ** 2 * np.eye(3)
    for _ in range(4):
        r, p, y = np.moveaxis(s + x, -1, 0)
        cp, sp, cy, sy, o = np.cos(p), np.sin(p), np.cos(y), np.sin(y), np.zeros_like(p)
        J = np.stack([np.stack([cy * cp, sy * cp, -sp], -1), np.stack([-sy, cy, o], -1), np.stack([o, o, o + 1], -1)], -1)      # the axes of roll, pitch, yaw
        e = _rotvec(goal @ np.swapaxes(rpy_to_matrix(s + x), -1, -2))
        Jt = np.swapaxes(J, -1, -2)
        x = x + np.linalg.solve(Jt @ J + eye, np.einsum("nij,nj->ni", Jt, e)[..., None] - (TURN_DAMP ** 2 * x)[..., None])[..., 0]
    out = np.array(delta)
    out[at] = np.where((np.abs(x).max(-1) < np.abs(d[at]).max(-1))[:, None], x, d[at])
    return out



def relative_target(target, state, rotations=()) -> np.ndarray:
    """target - state, slot by slot; for each triple of `rotations` (its first position in the last axis, roll,
    pitch, yaw in degrees) the rotation from the state to the target in the state's own axes, R_state^T R_target,
    as roll, pitch, yaw in degrees: right across +-180, where a difference of angles is not."""
    t, s = np.broadcast_arrays(np.asarray(target, np.float64), np.asarray(state, np.float64))
    d = t - s
    for k in rotations:
        Rs, Rt = (rpy_to_matrix(np.radians(x[..., k: k + 3])) for x in (s, t))
        d[..., k: k + 3] = np.degrees(matrix_to_rpy(np.swapaxes(Rs, -1, -2) @ Rt))
    return d


def absolute_target(rel, state, rotations=()) -> np.ndarray:
    """relative_target's inverse; the angles come out within 180 degrees of the state's."""
    d, s = np.broadcast_arrays(np.asarray(rel, np.float64), np.asarray(state, np.float64))
    t = d + s
    for k in rotations:
        Rs, Rd = (rpy_to_matrix(np.radians(x[..., k: k + 3])) for x in (s, d))
        a = np.degrees(matrix_to_rpy(Rs @ Rd))
        t[..., k: k + 3] = s[..., k: k + 3] + (a - s[..., k: k + 3] + 180) % 360 - 180
    return t


def grid(L: int, step: int) -> np.ndarray:
    return np.arange(0, L, step)


def window_sum(a: np.ndarray, step: int) -> np.ndarray:
    """Sum of rows f ... f + step - 1 (cut at the end) for every grid frame f."""
    L = len(a)
    c = np.concatenate([np.zeros((1,) + a.shape[1:], np.float64), np.cumsum(a, 0, dtype=np.float64)])
    f = grid(L, step)
    return c[np.minimum(f + step, L)] - c[f]


def window_last(a: np.ndarray, step: int) -> np.ndarray:
    L = len(a)
    return a[np.minimum(grid(L, step) + step - 1, L - 1)]


def _out(state, action, state_dim=STATE_DIM, act_dim=ACT_DIM):
    s, a = np.asarray(state, np.float32), np.asarray(action, np.float32)
    assert s.shape[1] == state_dim and a.shape[1] == act_dim, (s.shape, a.shape)
    if not (np.isfinite(s).all() and np.isfinite(a).all()):
        raise ValueError("non-finite state or action")
    return s, a


def ipec_delta(state8: np.ndarray, action7: np.ndarray, step: int, kind: str):
    """The IPEC copies (Fractal, BC-Z, Taco Play): action = 6 end-effector deltas and the gripper
    (1 = open, 0 = closed, as OpenVLA's transforms left it). State: 8 numbers.
      fractal: x, y, z, quaternion (x, y, z, w), gripper closedness (1 = closed): turned into
               x, y, z, roll, pitch, yaw, openness
      bc_z:    bc_z() below: the measured pose change, not the stored deltas
      taco:    x, y, z, roll, pitch, yaw, pad, a value stored as "gripper": that value is not the
               gripper (it follows the arm's base rotation and stays put while the jaws open and
               close: the first arm joint of the original robot_obs). The jaws follow the binary
               command, so the state's gripper is the command in force at the frame, the previous
               frame's action gripper (1 = open, 0 = closed; the first frame takes its own)."""
    S, A = np.asarray(state8, np.float64), np.asarray(action7, np.float64)
    if kind == "fractal":
        st = np.concatenate([S[:, :3], quat_xyzw_to_rpy(S[:, 3:7]), 1 - S[:, 7:8]], 1)
    elif kind == "bc_z":
        return bc_z(S, A, step)
    elif kind == "taco_play":
        st = np.concatenate([S[:, :6], np.r_[A[:1, 6], A[:-1, 6]][:, None]], 1)
    else:
        raise ValueError(kind)
    f = grid(len(S), step)
    act = np.concatenate([window_sum(A[:, :6], step), window_last(A[:, 6:7], step)], 1)
    return _out(st[f], act)


def droid(cart6: np.ndarray, grip_state: np.ndarray, grip_action: np.ndarray, step: int):
    """DROID: the measured end-effector pose (x, y, z, roll, pitch, yaw) and gripper position
    (0 = open, 1 = closed). Action = the pose change over the model step, from the measured pose
    (as Bridge's action is the next state minus this one), and the commanded gripper turned over."""
    C = np.asarray(cart6, np.float64)
    L = len(C)
    f = grid(L, step)
    nxt = np.minimum(f + step, L - 1)
    d = C[nxt] - C[f]
    d[:, 3:6] = wrap(d[:, 3:6])
    g_state = 1 - np.asarray(grip_state, np.float64).reshape(L, 1)
    g_act = 1 - window_last(np.asarray(grip_action, np.float64).reshape(L, 1), step)
    st = np.concatenate([C, g_state], 1)[f]
    return _out(st, np.concatenate([d, g_act], 1))


def bridge_relabel(state7: np.ndarray, action7: np.ndarray):
    """SOAR (Bridge's WidowX at Bridge's 5 Hz): the state as given (x, y, z, roll, pitch, yaw, gripper,
    1 = open) and the arm action relabelled as Bridge's is in v1's copy: the next state minus this one
    (Octo's relabel_bridge_actions; data.md, P6), angles wrapped, 0 at the last step; the gripper action
    is the commanded absolute value (1 = open). SOAR's raw actions are the commanded deltas, which
    differ from the reached ones (correlation 0.65 to 0.93 per slot on the pilot)."""
    S, A = np.asarray(state7, np.float64), np.asarray(action7, np.float64)
    L = len(S)
    nxt = np.minimum(np.arange(L) + 1, L - 1)
    d = S[nxt, :6] - S[:, :6]
    d[:, 3:6] = wrap(d[:, 3:6])
    return _out(S, np.concatenate([d, A[:, 6:7]], 1))


def so100(state6: np.ndarray, action6: np.ndarray, step: int):
    """SO-100 / SO-101: 5 arm joints and the gripper, in the units of each set (degrees, or -100 ...
    100 for sets recorded with the newer calibration; scaled per set). Action = absolute targets."""
    S, A = np.asarray(state6, np.float64), np.asarray(action6, np.float64)
    pad = lambda X: np.concatenate([X[:, :5], np.zeros((len(X), 1)), X[:, 5:6]], 1)
    f = grid(len(S), step)
    return _out(pad(S)[f], pad(window_last(A, step)))


def pose_delta(cart6: np.ndarray, grip_open_state: np.ndarray, grip_open_cmd: np.ndarray, step: int, wrap_fn=wrap_closed):
    """A measured end-effector pose (x, y, z, roll, pitch, yaw) as DROID's: action = the pose change
    over the model step, angles wrapped (into (-pi, pi], README M1), and the last gripper command of
    the window. Both grippers come in already turned so that larger = more open (the command 1 =
    open, 0 = closed)."""
    C = np.asarray(cart6, np.float64)
    L = len(C)
    f = grid(L, step)
    nxt = np.minimum(f + step, L - 1)
    d = C[nxt] - C[f]
    d[:, 3:6] = wrap_fn(d[:, 3:6])
    g_state = np.asarray(grip_open_state, np.float64).reshape(L, 1)
    g_act = window_last(np.asarray(grip_open_cmd, np.float64).reshape(L, 1), step)
    return _out(np.concatenate([C, g_state], 1)[f], np.concatenate([d, g_act], 1))


def molmoact(state7: np.ndarray, del_action7: np.ndarray, step: int):
    """MolmoAct (allenai/MolmoAct2 copies): state x, y, z, rx, ry, rz and the gripper (0 = open, 1 =
    closed, continuous). Its action.del_ee_action is the next state minus this one, with the gripper
    command (1 = close) in slot 6; abs_ee_action equals the state. So the arm action is the measured
    pose's change over the model step, wrapped into (-pi, pi] (M1: the delta jumps by 2 pi where roll
    crosses +-pi, and roll sits near +-pi most of the time), and both grippers are turned over."""
    S, A = np.asarray(state7, np.float64), np.asarray(del_action7, np.float64)
    return pose_delta(S[:, :6], 1 - S[:, 6], 1 - A[:, 6], step)


def fmb(state8: np.ndarray, action7: np.ndarray, step: int):
    """FMB (IPEC's Open X-Embodiment copy): the state's slots named roll, pitch, yaw, pad hold the TCP
    quaternion (x, y, z, w; unit norm on every row), and the gripper is 1 = closed. The stored action is
    a clipped teleoperation velocity in -1 ... 1 whose rotation slots do not follow the pose (correlation
    under 0.04), so the action is the measured pose's change, as DROID's. Gripper command: 1 = close."""
    S, A = np.asarray(state8, np.float64), np.asarray(action7, np.float64)
    cart = np.concatenate([S[:, :3], quat_xyzw_to_rpy(S[:, 3:7])], 1)
    return pose_delta(cart, 1 - S[:, 7], 1 - A[:, 6], step)


def hydra(state8: np.ndarray, action7: np.ndarray, step: int):
    """Stanford Hydra (IPEC copy): state x, y, z, roll, pitch, yaw, pad, gripper width in metres (0.08 =
    open); action 6 commanded deltas and the gripper command (1 = open). The commanded deltas run about
    2-3 times the reached ones and their rotations follow the pose weakly (correlation 0.1 to 0.7), so
    the action is the measured pose's change, as DROID's."""
    S, A = np.asarray(state8, np.float64), np.asarray(action7, np.float64)
    return pose_delta(S[:, :6], S[:, 7], A[:, 6], step)


def bc_z(state8: np.ndarray, action7: np.ndarray, step: int):
    """BC-Z (IPEC copy): state x, y, z, a rotation, pad, gripper closedness; action 6 residuals and the gripper command
    (1 = open). The copy names the rotation's slots roll, pitch, yaw, but they hold an axis-angle vector: read as
    that, its step-to-step rotation follows the stored rotation action (correlation 0.60 per axis, in the hand's axes;
    0.35 to 0.54 as roll, pitch, yaw). The stored residuals aim about a second ahead, and two of them were summed: 5 times
    the arm's real step. So the action is the measured pose's change, as Hydra's and DROID's."""
    S, A = np.asarray(state8, np.float64), np.asarray(action7, np.float64)
    cart = np.concatenate([S[:, :3], matrix_to_rpy(rotvec_to_matrix(S[:, 3:6]))], 1)
    return pose_delta(cart, 1 - S[:, 7], A[:, 6], step)


def yam(state14: np.ndarray, action14: np.ndarray, step: int):
    """Two YAM arms: six joints in radians and a gripper (0 = closed, 1 = open) per arm, left then right.
    Joints to degrees, grippers to 0 ... 100. Action = the absolute targets (the leader arms' positions),
    the last one in the window; the loader makes the arm targets relative (RELATIVE)."""
    unit = np.where(np.arange(14) % 7 == 6, 100.0, 180.0 / np.pi)
    S, A = np.asarray(state14, np.float64) * unit, np.asarray(action14, np.float64) * unit
    return _out(S[grid(len(S), step)], window_last(A, step), 14, 14)


def r1lite(left_arm, left_grip, right_arm, right_grip, a_left_arm, a_left_grip, a_right_arm, a_right_grip, step: int):
    """Galaxea R1 Lite, the measured state and then the command, each: left arm [n, 6] in radians, left gripper [n] or [n, 1],
    right arm, right gripper. Joints to degrees. The grippers already are 0 ... 100 (100 = open) and are only clipped, so yam()
    cannot be used: it multiplies them by 100. Action = the leader arms' command, the last one in the window; the loader makes
    the arm targets relative (RELATIVE)."""
    def side(arm, grip):
        return np.c_[np.degrees(np.asarray(arm, np.float64)), np.clip(np.asarray(grip, np.float64).reshape(-1, 1), 0, 100)]
    S = np.c_[side(left_arm, left_grip), side(right_arm, right_grip)]
    A = np.c_[side(a_left_arm, a_left_grip), side(a_right_arm, a_right_grip)]
    return _out(S[grid(len(S), step)], window_last(A, step), 14, 14)


FINGER_M = 0.04                 # the ALOHA gripper's jaw position when open, metres


def aloha(state14: np.ndarray, action14: np.ndarray, step: int):
    """FineART's two ALOHA arms (Trossen), left then right, each: six joints in radians, then the jaw position in
    metres (0 = closed, 0.04 = open). The source names slots 5 and 12 "gripper": they are the sixth joint (the
    wrist's roll, -3.14 ... 3.14); the gripper is "gripper_finger", slots 6 and 13. Joints to degrees, grippers to
    0 ... 100. The source's action at a frame is the measured state of the next frame, so the last one in the window
    is the state at the next grid row; the loader makes the arm targets relative (RELATIVE)."""
    unit = np.where(np.arange(14) % 7 == 6, 100.0 / FINGER_M, 180.0 / np.pi)
    S, A = np.asarray(state14, np.float64) * unit, np.asarray(action14, np.float64) * unit
    return _out(S[grid(len(S), step)], window_last(A, step), 14, 14)


# Each angle of an AgiBot hand is stored within 180 degrees of its centre (roll, pitch, yaw of the left hand, then
# of the right): the branch cut lies where the data has almost no hands, so an angle rarely jumps by 360.
AGIBOT_CENTER = np.array([-135.0, 0.0, -160.0, -135.0, 0.0, 0.0])
AGIBOT_GRIPPER = (0.1235, 0.035)     # the measured gripper value closed and open: it grows as the jaws close (seen on video)


def agibot(state_ee18, action_ee18, grip2, step: int):
    """AgiBot G1, left arm then right, each: the hand's x, y, z in the robot's base frame (metres), the first two
    columns of its rotation matrix, and a measured gripper value (larger = more closed). Out: centimetres, roll, pitch, yaw in degrees,
    gripper 0 ... 100 (100 = open), 7 numbers per arm.

    The action the original data records is a copy of the state, useless as a target. This copy's action already is
    the state of the next frame (checked on every row of all 211 tasks), so it is used as it is, the last in the
    window: the pose at the next grid row. Shifting it again would aim a frame too far. The gripper target is the
    measured gripper at the same frame as the arm's target, so state and target share one scale.
    Angles run on without jumps within an episode; the episode's median lies within 180 degrees of the centre."""
    S, A, G = (np.asarray(x, np.float64) for x in (state_ee18, action_ee18, grip2))
    L, f = len(S), grid(len(S), step)
    shut, wide = AGIBOT_GRIPPER
    nxt = np.minimum(f + step, L - 1)
    st, ac = np.zeros((len(f), 14)), np.zeros((len(f), 14))
    for arm in (0, 1):
        out, src = 7 * arm, 9 * arm
        rpy = []
        for X in (S, A):
            x, y = X[:, src + 3: src + 6], X[:, src + 6: src + 9]
            rpy.append(np.degrees(matrix_to_rpy(np.stack([x, y, np.cross(x, y)], -1))))
        s = np.unwrap(rpy[0], period=360, axis=0)
        c = AGIBOT_CENTER[3 * arm: 3 * arm + 3]
        s -= 360 * np.round((np.median(s, 0) - c) / 360)
        a = s + (rpy[1] - s + 180) % 360 - 180           # the target next to its own frame's state
        st[:, out: out + 3], ac[:, out: out + 3] = 100 * S[f, src: src + 3], 100 * window_last(A[:, src: src + 3], step)
        st[:, out + 3: out + 6], ac[:, out + 3: out + 6] = s[f], window_last(a, step)
        g = 100 * (G[:, arm] - shut) / (wide - shut)
        st[:, out + 6], ac[:, out + 6] = g[f], g[nxt]
    return _out(st, ac, 14, 14)


# HABIT stores a hand's roll, pitch and yaw, and its pitch passes 75 degrees whenever a jaw points sideways (5% of the left arm's rows, 9% of
# the right's); near 90 roll and yaw jump. In a hand frame turned 45 degrees about its own y axis that is 0.01%. A jaw that points straight
# down, camera side forward, reads (0, 45, 0).
FR3_TILT = rpy_to_matrix(np.radians([[0.0, 45.0, 0.0]]))[0]


def clean_grip(measured, command) -> np.ndarray:
    """HABIT's measured gripper (0 = open, 1 = shut) without its false readings: on most frames where the command changes, the column holds
    the new command and not the reading (0, 0.60, 0.05, 1.00, 0.29 while the jaws close steadily). Those are read between their neighbours."""
    g, c = (np.asarray(x, np.float64).ravel() for x in (measured, command))
    echo = np.r_[False, np.diff(c) != 0] & (np.abs(g - c) < 1e-6)
    ok = np.flatnonzero(~echo)
    return np.clip(np.interp(np.arange(len(g)), ok, g[ok]) if len(ok) else g, 0, 1)


def fr3(state14, command_l, command_r, step: int):
    """HABIT's two Franka FR3 arms. state14: robot0's x, y, z, roll, pitch, yaw, gripper, then robot1's; robot0 is the left arm. The poses are
    measured, each in ITS OWN arm's base frame (metres, radians, R = Rz Ry Rx). command_l, command_r: the grippers' commands. Every
    gripper is 0 = open, 1 = shut in the source and turned over here. Out: centimetres, degrees of the tilted hand frame (FR3_TILT), gripper
    0 ... 100 (100 = open), the left arm first.

    Arm target: the measured pose at the next grid row, as for AgiBot. The recorded action is small scaled steps, and the recorded target poses
    have errors of up to 7 m; neither is an argument here. Gripper target: the last command in the window. Angles run on without jumps
    within an episode, and each one's median lies within 180 degrees of 0."""
    S = np.asarray(state14, np.float64)
    f = grid(len(S), step)
    nxt = np.minimum(f + step, len(S) - 1)
    st, ac = np.zeros((len(f), 14)), np.zeros((len(f), 14))
    for arm, cmd in enumerate((command_l, command_r)):
        o, cmd = 7 * arm, np.asarray(cmd, np.float64).ravel()
        r = np.unwrap(np.degrees(matrix_to_rpy(rpy_to_matrix(S[:, o + 3: o + 6]) @ FR3_TILT)), period=360, axis=0)
        r -= 360 * np.round(np.median(r, 0) / 360)
        X = np.concatenate([100 * S[:, o: o + 3], r], 1)
        st[:, o: o + 6], ac[:, o: o + 6] = X[f], X[nxt]
        st[:, o + 6] = 100 * (1 - clean_grip(S[:, o + 6], cmd)[f])
        ac[:, o + 6] = 100 * (1 - window_last(np.clip(cmd, 0, 1), step))
    return _out(st, ac, 14, 14)
