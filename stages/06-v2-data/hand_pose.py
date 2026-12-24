"""Human hands as two-arm poses, for the role human_pose (human1m_real, human1m_studio and egodex).

A source gives 21 keypoints per hand and the head camera's pose. Every source goes through the same steps here:

  1. palm_frame: a wrist pose built from the keypoints 0 (wrist), 5, 9 and 17 (the index, middle and little finger's
     knuckles). The sources' own wrist rotations have different axes, so they are never read.
     The axes are those of an AgiBot hand (convert.agibot): z runs from the wrist to the fingers (the gripper's
     approach), y from the index to the little finger's side, x = y x z (the way a pinch opens and closes).
     Origin: the wrist.
  2. plausible: which frames hold a hand at all. All-zero hands with a mask of 1, hands of the wrong size and hands
     behind the camera are out. No source's confidence value is read except EgoDex's.
  3. clean: gaps up to GAP_S are filled, the pose is smoothed lightly (SMOOTH_S) inside each unbroken stretch, and
     stretches shorter than RUN_S are dropped.
  4. to_store: the 5 Hz rows of the pose sidecar, pose/shard-XXXX.parquet beside data/: both wrists in a Z-up world
     (centimetres; roll, pitch, yaw in degrees), the head camera's pose, and whether each hand is there.
  5. serve: what the loader trains on. At a chunk's first row the head frame is levelled (origin at the head, x the way
     the head faces along the ground, y left, z up) and held still for the whole chunk, so the head's own motion does
     not show up as a motion of the hands. Grippers (slots 6 and 13) are always masked: a human pinch is too noisy.

Only numpy (and pyarrow in the file functions).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from convert import matrix_to_rpy, rpy_to_matrix

WRIST, INDEX, MIDDLE, LITTLE = 0, 5, 9, 17       # of the 21 keypoints (4 per finger, thumb first)
PALM_M, WIDTH_M = (0.05, 0.14), (0.03, 0.12)     # wrist to middle knuckle, index to little knuckle: a real hand
REACH_M = 1.3                                    # a hand is no further from its own head camera
SPEED_M_S = 6.0                                  # a wrist that jumps faster than this is a tracking error
GAP_S, SMOOTH_S, RUN_S = 0.2, 0.05, 0.4
FILL_M_S = 2.0                                   # a gap is filled only if the wrist crossed it no faster than this
POSE_DIR = "pose"
POSE_COLUMNS = ("episode", "row", "wrist", "head", "hand_ok")
POSE_MASK = [k % 7 != 6 for k in range(14)]      # the grippers are never trained
# State angles are served within 180 degrees of these (roll, pitch, yaw of the left hand, then of the right; measured
# on the packed stores: the circular means). Relative targets do not depend on them.
HAND_CENTER = np.array([-70.0, 35.0, -95.0, -70.0, -35.0, -90.0])


# ---------- keypoints to a palm pose ----------
def palm_frame(K) -> np.ndarray:
    """[..., 21, 3] keypoints to rotation matrices [..., 3, 3], columns x, y, z (the module text). A degenerate hand
    gives whatever: ask plausible first."""
    K = np.asarray(K, np.float64)
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    z = unit(K[..., MIDDLE, :] - K[..., WRIST, :])
    s = K[..., LITTLE, :] - K[..., INDEX, :]
    y = unit(s - (s * z).sum(-1, keepdims=True) * z)
    return np.stack([np.cross(y, z), y, z], -1)


def plausible(K_cam, mask=None) -> np.ndarray:
    """[N, 21, 3] keypoints in the camera's frame (metres, z forward) to a bool per frame."""
    K = np.asarray(K_cam, np.float64)
    ok = np.isfinite(K).all((-1, -2)) & (np.abs(K).sum((-1, -2)) > 0)
    K = np.where(ok[:, None, None], K, 0.0)
    size = lambda a, b: np.linalg.norm(K[:, a] - K[:, b], axis=-1)
    palm, width = size(MIDDLE, WRIST), size(LITTLE, INDEX)
    ok &= (palm > PALM_M[0]) & (palm < PALM_M[1]) & (width > WIDTH_M[0]) & (width < WIDTH_M[1])
    ok &= (K[:, WRIST, 2] > 0) & (np.linalg.norm(K[:, WRIST], axis=-1) < REACH_M)
    return ok if mask is None else ok & (np.asarray(mask) == 1)


# ---------- quaternions (x, y, z, w) ----------
def quat_to_matrix(q) -> np.ndarray:
    q = np.asarray(q, np.float64)
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def nearest_rotation(M) -> np.ndarray:
    """The rotation closest to each 3 x 3 matrix (a mean of rotations is not one)."""
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    U = U.copy()
    U[..., :, 2] *= d[..., None]
    return U @ Vt


# ---------- gaps and jitter ----------
def runs(ok) -> list[tuple[int, int]]:
    """[first, last + 1) of each stretch of True."""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(ok).astype(np.int8), 0]))
    return list(zip(e[::2].tolist(), e[1::2].tolist()))


def smooth(pos, R, a: int, b: int, sigma: float):
    """A Gaussian mean over frames a ... b - 1 only: positions, and rotations through the nearest rotation of the
    mean matrix. Near an end the window is cut and reweighted."""
    if sigma <= 0 or b - a < 3:
        return pos[a:b], R[a:b]
    w = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-w, w + 1) / sigma) ** 2)
    X = np.concatenate([pos[a:b], R[a:b].reshape(b - a, 9)], 1)
    pad = np.concatenate([np.zeros((w, 12)), X, np.zeros((w, 12))])
    one = np.concatenate([np.zeros(w), np.ones(b - a), np.zeros(w)])
    norm = np.convolve(one, k, "valid")
    Y = np.stack([np.convolve(pad[:, j], k, "valid") for j in range(12)], 1) / norm[:, None]
    return Y[:, :3], nearest_rotation(Y[:, 3:].reshape(-1, 3, 3))


def clean(pos, R, ok, fps: float):
    """(pos, R, ok) of one hand in the world, over the frames of a clip: jumps out, short gaps filled, light smoothing,
    short stretches out. Frames that are not ok hold zeros and the identity."""
    pos, R, ok = np.array(pos, np.float64), np.array(R, np.float64), np.array(ok, bool)
    for a, b in runs(ok):                             # a jump: both of its frames are in doubt
        j = np.flatnonzero(np.linalg.norm(np.diff(pos[a:b], axis=0), axis=1) * fps > SPEED_M_S) + a
        ok[j] = ok[j + 1] = False
    good = runs(ok)
    for (_, a), (b, _) in zip(good[:-1], good[1:]):
        if (b - a) / fps <= GAP_S + 1e-9:
            t = (np.arange(a, b) - (a - 1)) / (b - a + 1)
            if np.linalg.norm(pos[b] - pos[a - 1]) * fps / (b - a + 1) > FILL_M_S:
                continue
            pos[a:b] = pos[a - 1] + t[:, None] * (pos[b] - pos[a - 1])
            R[a:b] = nearest_rotation((1 - t)[:, None, None] * R[a - 1] + t[:, None, None] * R[b])
            ok[a:b] = True
    P, Q, keep = np.zeros_like(pos), np.tile(np.eye(3), (len(pos), 1, 1)), np.zeros(len(pos), bool)
    for a, b in runs(ok):
        if (b - a) / fps >= RUN_S:
            P[a:b], Q[a:b] = smooth(pos, R, a, b, SMOOTH_S * fps)
            keep[a:b] = True
    return P, Q, keep


# ---------- the sidecar ----------
def to_store(hands_cam, masks, cam_pos, cam_R, frames, fps: float) -> dict:
    """The sidecar's rows of a clip. hands_cam: (left, right) keypoints [N, 21, 3] in the camera's frame (x right,
    y down, z forward); masks: (left, right), 1 = there (or None); cam_pos, cam_R: the camera in a Z-up world
    [N, 3], [N, 3, 3]; frames: the clip's frame of each row."""
    C, Rc = np.asarray(cam_pos, np.float64), np.asarray(cam_R, np.float64)
    C, Rc = smooth(C, Rc, 0, len(C), SMOOTH_S * fps)
    raw_C, raw_R = np.asarray(cam_pos, np.float64), np.asarray(cam_R, np.float64)
    f = np.asarray(frames, np.int64)
    wrist, there = np.zeros((len(f), 14), np.float32), np.zeros((len(f), 2), bool)
    for h, (K, m) in enumerate(zip(hands_cam, masks)):
        K = np.asarray(K, np.float64)
        ok = plausible(K, m)
        K = np.where(ok[:, None, None], K, 0.0)
        pos = np.einsum("nij,nj->ni", raw_R, K[:, WRIST]) + raw_C
        P, Q, ok = clean(pos, np.where(ok[:, None, None], raw_R @ palm_frame(K), np.eye(3)), ok, fps)
        there[:, h] = ok[f]
        wrist[:, 7 * h: 7 * h + 3] = np.where(ok[f, None], 100 * P[f], 0)
        wrist[:, 7 * h + 3: 7 * h + 6] = np.where(ok[f, None], np.degrees(matrix_to_rpy(Q[f])), 0)
    head = np.concatenate([100 * C[f], np.degrees(matrix_to_rpy(Rc[f]))], 1).astype(np.float32)
    return dict(wrist=wrist, head=head, hand_ok=there)


def facing(head) -> np.ndarray:
    """The levelled head's yaw in degrees, from the sidecar's head pose [..., 6]. The camera's forward and up axes
    point the same way along the ground while the head looks anywhere between level and straight down, and their
    sum is never short there; the forward axis alone vanishes when the wearer looks down at the hands."""
    R = rpy_to_matrix(np.radians(np.asarray(head, np.float64)[..., 3:6]))
    h = R[..., :, 2] - R[..., :, 1]                   # forward + up (the camera's y points down)
    return np.degrees(np.arctan2(h[..., 1], h[..., 0]))


def in_head(wrist, head0, yaw0) -> np.ndarray:
    """World wrist rows [..., 14] in the levelled head frame head0 [..., 6] with yaw0 [...] (broadcast): a rotation
    about the vertical, so roll and pitch stay and yaw shifts. Angles come out within 180 degrees of HAND_CENTER."""
    w = np.array(wrist, np.float64)
    c, s = np.cos(np.radians(yaw0)), np.sin(np.radians(yaw0))
    out = np.zeros(np.broadcast_shapes(w.shape, np.asarray(head0).shape[:-1] + (14,)))
    for h in (0, 1):
        d = w[..., 7 * h: 7 * h + 3] - np.asarray(head0, np.float64)[..., :3]
        out[..., 7 * h] = c * d[..., 0] + s * d[..., 1]
        out[..., 7 * h + 1] = -s * d[..., 0] + c * d[..., 1]
        out[..., 7 * h + 2] = d[..., 2]
        a = np.stack(np.broadcast_arrays(w[..., 7 * h + 3], w[..., 7 * h + 4], w[..., 7 * h + 5] - yaw0), -1)
        m = HAND_CENTER[3 * h: 3 * h + 3]
        out[..., 7 * h + 3: 7 * h + 6] = m + (a - m + 180) % 360 - 180
    return out


def serve(wrist, head, ok, i: int, j) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(state [14], targets [len(j), 14], hands [2]) of a chunk that starts at row i with targets at the rows j, all
    in row i's levelled head frame. hands: seen at i and at every row of j. The numbers of a hand that is not, and
    both grippers, are zeros."""
    j = np.asarray(j)
    yaw = facing(head[i])
    hands = ok[i] & ok[j].all(0)
    use = np.repeat(hands, 7) & np.array(POSE_MASK)
    s = in_head(wrist[i], head[i], yaw)
    a = in_head(wrist[j], head[i], yaw)
    return np.where(use, s, 0), np.where(use, a, 0), hands


def full_rows(ok, first, last, steps: int) -> np.ndarray:
    """bool [N, 2]: hand h is there at row i and at the `steps` rows after it, all of the same clip. first, last: each
    row's clip as its first and last row numbers."""
    ok = np.asarray(ok, bool)
    n = len(ok)
    c = np.concatenate([np.zeros((1, 2), np.int64), np.cumsum(ok, 0)])
    end = np.minimum(np.arange(n) + steps, n - 1)
    return (np.arange(n)[:, None] + steps <= np.asarray(last)[:, None]) & (c[end + 1] - c[np.arange(n)] == steps + 1)


def meta_file(store: Path, name: str) -> Path:
    """A store's info.json or stats.json. EgoDex was packed without poses, and code that does not know this role still
    reads its meta/ folder, so the files that go with its poses are in pose/."""
    p = Path(store) / POSE_DIR / name
    return p if p.exists() else Path(store) / "meta" / name


def write_sidecar(path: Path, episode, row, wrist, head, hand_ok):
    import pyarrow as pa
    from common import write_parquet
    vec = lambda x, d, t: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(x).reshape(-1), t), d)
    write_parquet(pa.table({"episode": pa.array(episode, pa.int32()), "row": pa.array(row, pa.int32()),
                            "wrist": vec(np.asarray(wrist, np.float32), 14, pa.float32()),
                            "head": vec(np.asarray(head, np.float32), 6, pa.float32()),
                            "hand_ok": vec(np.asarray(hand_ok, bool), 2, pa.bool_())}), Path(path))


def read_sidecar(store: Path, shard: int):
    """The pose table of a data shard, or None when the store has none."""
    import pyarrow.parquet as pq
    p = Path(store) / POSE_DIR / f"shard-{shard:04d}.parquet"
    return pq.read_table(p, columns=list(POSE_COLUMNS)) if p.exists() else None


# ---------- EgoDex's own files ----------
EGODEX_JOINTS = ["Hand", *(f"{f}{j}" for f in ("Thumb",) for j in ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip")),
                 *(f"{f}Finger{j}" for f in ("Index", "Middle", "Ring", "Little")
                   for j in ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip"))]
Y_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])         # ARKit's world has y up: to z up
EGODEX_MIN_CONF = 0.5                                          # of the four joints of the palm


def egodex_hands(f) -> tuple[list, list, np.ndarray, np.ndarray]:
    """(hands in the camera's frame, masks, camera position, camera rotation) of an EgoDex annotation file (an open
    h5py.File). Its transforms are 4 x 4 poses in ARKit's world; the camera's axes are x right, y down, z forward."""
    cam = np.asarray(f["transforms/camera"], np.float64)
    R, C = cam[:, :3, :3], cam[:, :3, 3]
    hands, masks = [], []
    for side in ("left", "right"):
        P = np.stack([np.asarray(f[f"transforms/{side}{j}"][:, :3, 3], np.float64) for j in EGODEX_JOINTS], 1)
        hands.append(np.einsum("nji,nkj->nki", R, P - C[:, None]))
        m = np.ones(len(P), bool)
        for k in (WRIST, INDEX, MIDDLE, LITTLE):
            name = f"confidences/{side}{EGODEX_JOINTS[k]}"
            if name in f:
                m &= np.asarray(f[name]).reshape(-1) >= EGODEX_MIN_CONF
        masks.append(m.astype(np.int64))
    return hands, masks, C @ Y_UP.T, Y_UP @ R
