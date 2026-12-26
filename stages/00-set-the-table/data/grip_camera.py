# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Bridge grounding records whose gripper point disagrees with the cameras of the episodes that show the same scene.

ECoT placed the gripper in the picture by fitting one camera per episode to what its detector found. Where the detector followed something else
(a toy, a bottle, the power tool in the corner), the fitted camera is wrong, and so are all or many of the episode's points, though they move
with the robot. grip_frozen.py sees only the ones that stand still. The rest show only against other episodes: a scene's camera stands in one
place, so the robot's position gives the same picture point in all of them.

  1. cameras   In each task folder, fit cameras (RANSAC, a full pinhole camera from position to point) that at least MEMBERS episodes agree on
               within AGREE units. A camera is healthy if its points move with the robot in both directions of the picture (at least MOVES
               units per cm in the weaker one) and at most a fifth of them lie in the corner: this leaves out the ones fitted to the tool.
  2. same view For each episode, the healthy cameras of other episodes with the most similar first pictures (correlation of the
               48 x 48 grey pictures without their slow changes, at least SAME, or SAME_CORNER for a point in the corner), up to six.
  3. verdict   A point is wrong if it lies more than FAR units from where every one of these cameras puts the gripper. At least two are
               needed, else the point is not judged and stays. In the corner, one camera of three or more may agree: some are wrong themselves.
  4. the tool  In the kitchens of TOOL a power tool lies in the corner. Every corner point there is wrong: 96 of 96 that steps 1-3 left were.

Checked by eye on 26 December 2026: the numbers are in stages/00-set-the-table/data/README.md.

  python grip_camera.py [--root <root>] [--out grip_camera.csv] [--workers 4]      about 5 minutes on 5 cores; reads the records, one picture per
                                                                                  episode and the frame store's states

record_fixes.py reads grip_camera.csv (episode, first frame, last frame) for run v2, by grip_frozen.touched.
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":                 # one thread for each process; not for a program that only reads the list
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grip_frozen as G  # noqa: E402

LIST = Path(__file__).with_name("grip_camera.csv")
POINTS = 8                      # points per episode for the fits
AGREE, MEMBERS, GROUP = 45, 4, 5
TRIES, CAMERAS = 400, 16        # RANSAC draws per camera, cameras per folder
MOVES, IN_CORNER = 12.0, 0.2
SAME, SAME_CORNER, VIEWS, NEAREST = 0.5, 0.3, 6, 60
FAR = 150
TOOL = ("v1/toykitchen1", "v1/toykitchen2_room8052")      # env_key of meta/episode_table.parquet
SIDE = 48


# ---------------------------------------------------------------- one camera

def fit(X: np.ndarray, U: np.ndarray):
    """The camera that puts positions X (n x 3, metres) at points U (n x 2, 0-1000): least squares on the linear form, pulled weakly to an
    affine camera."""
    m, s = X.mean(0), max(float(X.std()), 1e-3)
    x, u = (X - m) / s, (U - 500) / 250
    H, z = np.c_[x, np.ones(len(x))], np.zeros((len(x), 4))
    A = np.r_[np.c_[H, z, -u[:, :1] * x], np.c_[z, H, -u[:, 1:] * x]]
    return m, s, np.linalg.solve(A.T @ A + np.eye(11) * 1e-3 * len(x) / 8, A.T @ np.r_[u[:, 0], u[:, 1]])


def project(camera, X: np.ndarray) -> np.ndarray:
    m, s, c = camera
    x = (X - m) / s
    H = np.c_[x, np.ones(len(x))]
    w = np.maximum(1 + x @ c[8:], 0.1)
    return np.c_[(H @ c[:4]) / w, (H @ c[4:8]) / w] * 250 + 500


def moves(camera, X: np.ndarray) -> float:
    """Units per cm in the picture's weaker direction, at the middle of X. About 20 for a real camera, under 3 for one fitted to a still thing."""
    c = X.mean(0)
    J = np.stack([(project(camera, (c + h)[None]) - project(camera, (c - h)[None]))[0] / 2 for h in np.eye(3) * 0.01], 1)
    return float(np.linalg.svd(J, compute_uv=False)[1])


def corner(U: np.ndarray) -> np.ndarray:
    return (U[..., 0] < G.CORNER[0]) & (U[..., 1] > G.CORNER[1])


# ---------------------------------------------------------------- 1. the cameras of one folder

def cameras(job) -> list[tuple]:
    """[(camera, its episodes)] of one folder: job is [(episode, X, U)], POINTS points each. Healthy ones only."""
    rng = np.random.default_rng(len(job))
    left, out = list(range(len(job))), []
    for _ in range(CAMERAS):
        if len(left) < GROUP:
            break
        X, U = np.stack([job[i][1] for i in left]), np.stack([job[i][2] for i in left])

        def off(cam):
            return np.median(np.linalg.norm(project(cam, X.reshape(-1, 3)).reshape(U.shape) - U, axis=2), axis=1)
        best, near = 0.0, None
        for _ in range(TRIES):
            p = rng.choice(len(left), 3, replace=False)
            d = off(fit(X[p].reshape(-1, 3), U[p].reshape(-1, 2)))
            score = (d < AGREE).sum() - d[d < AGREE].sum() / AGREE / 2
            if score > best:
                best, near = score, d < AGREE
        if near is None or near.sum() < MEMBERS:
            break
        for _ in range(4):
            cam = fit(X[near].reshape(-1, 3), U[near].reshape(-1, 2))
            d = off(cam) < AGREE
            if d.sum() < MEMBERS:
                break
            near = d
        if moves(cam, X[near].reshape(-1, 3)) >= MOVES and corner(U[near]).mean() <= IN_CORNER:
            out.append((cam, [job[i][0] for i, k in zip(left, near) if k]))
        left = [i for i, k in zip(left, near) if not k]
    return out


# ---------------------------------------------------------------- 2. the same view

def features(I: np.ndarray) -> np.ndarray:
    """n grey pictures (SIDE x SIDE) -> unit vectors whose product is the correlation of the pictures without their slow changes."""
    I = I.astype(np.float32)
    c = np.pad(np.pad(I, ((0, 0), (3, 3), (3, 3)), mode="edge").cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    h = I - (c[:, 7:, 7:] - c[:, :-7, 7:] - c[:, 7:, :-7] + c[:, :-7, :-7]) / 49
    h = np.clip(h / (np.sqrt((h ** 2).mean((1, 2), keepdims=True)) + 1), -2.5, 2.5).reshape(len(I), -1)
    h -= h.mean(1, keepdims=True)
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)


def views(like: np.ndarray, home: np.ndarray, own: np.ndarray) -> list[tuple[float, int]]:
    """[(likeness, camera)] of the most similar pictures of other episodes, each camera once. like: the likeness to every episode that has a
    camera, home: its camera, own: whether it is the episode itself."""
    top = np.argpartition(-like, min(NEAREST, len(like) - 1))[:NEAREST]
    out, seen = [], set()
    for i in top[np.argsort(-like[top])]:
        if not own[i] and int(home[i]) not in seen:
            seen.add(int(home[i]))
            out.append((float(like[i]), int(home[i])))
            if len(out) == VIEWS:
                break
    return out


# ---------------------------------------------------------------- 3. the verdict

def wrong(U: np.ndarray, X: np.ndarray, near: list[tuple[float, int]], cams) -> np.ndarray:
    """Which points of one episode (U, at positions X) are more than FAR units from where the cameras of the same view put the gripper."""
    out, c = np.zeros(len(U), bool), corner(U)
    far = np.stack([np.linalg.norm(project(cams[k], X) - U, axis=1) > FAR for _, k in near]) if near else np.zeros((0, len(U)), bool)
    for where, same in ((~c, SAME), (c, SAME_CORNER)):
        f = far[[s >= same for s, _ in near]]
        if len(f) >= 2:
            out |= where & (f.sum(0) >= len(f) - (same == SAME_CORNER and len(f) >= 3))
    return out


def spans(frames: np.ndarray, bad: np.ndarray) -> list[tuple[int, int]]:
    out = []
    for i in np.flatnonzero(bad):
        if out and bad[i - 1]:
            out[-1] = (out[-1][0], int(frames[i]))
        else:
            out.append((int(frames[i]), int(frames[i])))
    return out


# ---------------------------------------------------------------- making the list

def first_pictures(root: Path, files, episodes) -> dict[int, np.ndarray]:
    """{episode: the earliest frame that a record uses, grey, SIDE x SIDE}."""
    import pyarrow.parquet as pq
    from PIL import Image
    first = {}
    for f in files:
        t = pq.read_table(f, columns=["image_key", "image_tar", "image_offset", "image_size"])
        for key, *at in zip(*(t[c].to_pylist() for c in t.column_names)):
            e, j = map(int, key.split("/"))
            if e in episodes and (e not in first or j < first[e][0]):
                first[e] = (j, *at)
    fds = {n: os.open(root / n, os.O_RDONLY) for n in sorted({v[1] for v in first.values()})}

    def grey(e):
        _, tar, offset, size = first[e]
        im = Image.open(io.BytesIO(os.pread(fds[tar], size, offset)))
        im.draft("L", (128, 128))
        return np.asarray(im.convert("L").resize((SIDE, SIDE), Image.BOX))
    with ThreadPoolExecutor(6) as ex:
        out = dict(zip(sorted(first), ex.map(grey, sorted(first))))
    for fd in fds.values():
        os.close(fd)
    return out


def main():
    import pyarrow.parquet as pq
    from common import Paths
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=LIST)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    paths = Paths(a.root)
    rec = paths.imagetext / "records"
    files = [rec / "bridge_verified.parquet", *sorted((rec / "d7").glob("*.parquet"))]
    tr = {e: t for e, t in G.tracks(files).items() if len(t) >= 3}
    xyz = G.positions(paths.store, tr)
    P = {}                                   # episode: frames, positions, points
    for e, t in tr.items():
        j = np.array(sorted(t))
        P[e] = j, np.asarray(xyz[e], float)[np.minimum(j, len(xyz[e]) - 1)], np.array([t[k] for k in j], float)
    table = pq.read_table(paths.store_meta / "episode_table.parquet", columns=["episode_index", "ecot_key", "env_key"])
    folders, tool = collections.defaultdict(list), set()
    for e, k, env in zip(*(table[c].to_pylist() for c in table.column_names)):
        if env in TOOL:
            tool.add(e)
        if e in P and k:
            pick = np.linspace(0, len(P[e][0]) - 1, POINTS).round().astype(int)
            folders[k.split("#")[0].rsplit("/", 2)[0]].append((e, P[e][1][pick], P[e][2][pick]))
    with ProcessPoolExecutor(a.workers) as ex:
        found = [c for f in ex.map(cameras, [v for _, v in sorted(folders.items()) if len(v) >= GROUP], chunksize=4) for c in f]
    cams = [c for c, _ in found]
    print(f"{len(cams):,} cameras that {sum(len(m) for _, m in found):,} of {len(P):,} episodes agree on", flush=True)

    grey = first_pictures(paths.root, files, set(P))
    es = np.array(sorted(grey))
    F = np.concatenate([features(np.stack([grey[int(e)] for e in es[i:i + 4000]])) for i in range(0, len(es), 4000)])
    row = {int(e): i for i, e in enumerate(es)}
    bank = [(row[e], k, e) for k, (_, m) in enumerate(found) for e in m]
    B, home, who = F[[b[0] for b in bank]], np.array([b[1] for b in bank]), np.array([b[2] for b in bank])
    rows, n = [], collections.Counter()
    for i in range(0, len(es), 1000):
        for e, like in zip(es[i:i + 1000].tolist(), F[i:i + 1000] @ B.T):
            j, X, U = P[e]
            near = views(like, home, who == e)
            n["episodes judged"] += sum(s >= SAME for s, _ in near) >= 2
            bad = wrong(U, X, near, cams) | (corner(U) & (e in tool))
            n["points"] += len(bad)
            n["wrong points"] += int(bad.sum())
            n["episodes with wrong points"] += bool(bad.any())
            rows += [(e, *s) for s in spans(j, bad)]
    with open(a.out, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("episode", "first", "last"), *rows])
    print("; ".join(f"{k} {v:,}" for k, v in n.items()), "->", a.out)


if __name__ == "__main__":
    main()
