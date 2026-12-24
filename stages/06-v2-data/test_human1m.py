# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of tracked human hands in run v2 (role human_pose: hand_pose.py, human1m.py, v2_frames.py), on made-up data.

Run from the repo root:  uv run stages/06-v2-data/test_human1m.py [-k name]

  palm      the palm frame's axes on both hands; hands of zeros, of the wrong size or behind the camera are out
  clean     short gaps are filled, long ones and jumps are not, jitter shrinks, a constant pose stays
  head      hands at rest in the world have no motion however the head turns; the levelled frame's axes
  loader    state, targets, masks, tags, sampled rows and texts of a store with a pose sidecar; no value, partner or FrameSkip
  text      task texts to orders, real step texts against repeated ones, steps cut to a window
  windows   the window is where the hands are seen; the caps hold
  video     a cut of a video gives the same pictures as the whole file, by frame number
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert  # noqa: E402
import hand_pose as H  # noqa: E402
import human1m as M  # noqa: E402
import stats_v2  # noqa: E402
import test_v2_fixes as TF  # noqa: E402
import v2_frames as F  # noqa: E402
from load_options import LoadOptions  # noqa: E402


def hand(right=True, at=(0.0, 0.0, 0.4), tilt=0):
    """21 keypoints of a flat hand, palm down, fingers along +x, in a z-up frame."""
    K = np.zeros((21, 3))
    side = -1 if right else 1                         # the little finger's side of a palm-down hand: right hand, -y
    for f, (n, y) in enumerate(((5, -0.03), (9, -0.01), (13, 0.01), (17, 0.03))):
        for j in range(4):
            K[n + j] = (0.09 + 0.02 * j, side * y, 0)
    for j in range(4):
        K[1 + j] = (0.02 + 0.02 * j, -side * 0.04, 0)
    a = np.radians(tilt)                              # fingers down by `tilt`: exactly level is where roll and yaw merge
    return K @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]) + np.asarray(at)


def look(yaw=0.0, down=0.0):
    """A camera's rotation in a z-up world: facing yaw degrees, looking `down` degrees below level."""
    y, d = np.radians(yaw), np.radians(down)
    fwd = np.array([np.cos(y) * np.cos(d), np.sin(y) * np.cos(d), -np.sin(d)])
    right = np.array([np.sin(y), -np.cos(y), 0])
    return np.stack([right, np.cross(fwd, right), fwd], -1)


def test_palm():
    for right in (True, False):
        R = H.palm_frame(hand(right))
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
        assert np.allclose(R[:, 2], (1, 0, 0), atol=0.12)                          # z: to the fingers
        assert R[1, 1] * (-1 if right else 1) > 0.95                               # y: to the little finger
        assert R[2, 0] * (1 if right else -1) > 0.95                               # x: back of the right hand, palm of the left
    K = np.stack([hand()] * 5)
    K = np.stack([K[..., 1], K[..., 2] * 0, K[..., 2] + K[..., 0]], -1)              # somewhere before the camera
    K[1], K[2], K[3, :, 2] = 0, K[2] * 2, -K[3, :, 2]
    K[4, 0, 0] = np.nan
    assert H.plausible(K, np.ones(5)).tolist() == [True, False, False, False, False]
    assert not H.plausible(K, np.zeros(5)).any()


def test_clean():
    n, g = 120, np.random.default_rng(0)
    pos = np.stack([0.2 * np.arange(n) / 30, np.zeros(n), np.ones(n)], 1)
    R = np.stack([H.rpy_to_matrix(np.radians([0, 0, k])) for k in np.linspace(0, 40, n)])
    ok = np.ones(n, bool)
    ok[30:35] = ok[70:90] = False                    # 1/6 s and 2/3 s
    ok[100] = True
    P, Q, keep = H.clean(np.where(ok[:, None], pos, 0), np.where(ok[:, None, None], R, np.eye(3)), ok, 30)
    assert keep[30:35].all() and not keep[70:90].any() and keep[:70].all() and keep[90:].all()
    assert np.abs(P[5:65] - pos[5:65]).max() < 2e-3 and np.allclose(Q[5:65], R[5:65], atol=0.02) and not P[75].any()
    noisy = pos + g.normal(0, 0.004, pos.shape)
    P2, _, _ = H.clean(noisy, R, np.ones(n, bool), 30)
    assert np.std((P2 - pos)[8:-8]) < 0.6 * 0.004
    jump = pos.copy()
    jump[50:] += (0.5, 0, 0)
    _, _, keep = H.clean(jump, R, np.ones(n, bool), 30)
    assert not keep[49] and not keep[50] and keep[20] and keep[80]


def poses(n, yaw, move=0.0, lost=()):
    """The sidecar rows of a clip of n rows (5 Hz): both hands at rest (or the right one moving `move` m/s along the world's x)
    while the head faces yaw(row) degrees."""
    fr = 6 * n
    t = np.arange(fr) / 30
    Rc = np.stack([look(yaw(k / 6), 50) for k in range(fr)])
    C = np.tile([0.0, 0.0, 1.5], (fr, 1))
    hands = []
    for right in (False, True):
        W = np.stack([hand(right, (0.35 + (move * s if right else 0), -0.15 if right else 0.15, 1.1), 20) for s in t])
        hands.append(np.einsum("nji,nkj->nki", Rc, W - C[:, None]))
    masks = [np.ones(fr, int), np.ones(fr, int)]
    for h, a, b in lost:
        masks[h][6 * a: 6 * b] = 0
    return H.to_store(hands, masks, C, Rc, np.arange(n) * 6, 30)


def test_head():
    p = poses(30, lambda r: 20 * np.sin(r / 3))
    assert p["hand_ok"].all() and np.abs(H.facing(p["head"]) - 20 * np.sin(np.arange(30) / 3))[2:-2].max() < 1.5
    s, a, hands = H.serve(p["wrist"], p["head"], p["hand_ok"], 5, np.arange(6, 14))
    rel = convert.relative_target(a, s, (3, 10))
    assert hands.all() and np.abs(rel).max() < 0.5, np.abs(rel).max()               # a turning head moves no hand
    p = poses(30, lambda r: 90.0, move=0.1)          # facing +y: the world's x is to the right, the frame's -y
    s, a, _ = H.serve(p["wrist"], p["head"], p["hand_ok"], 10, np.arange(11, 19))
    d = a - s
    assert np.allclose(d[:, 8], -2 * np.arange(1, 9), atol=0.1) and np.abs(d[:, [7, 9]]).max() < 0.1 and np.abs(d[:, :3]).max() < 0.1
    assert np.isclose(s[8], -55, atol=0.6) and np.isclose(s[9], -40, atol=0.6)       # 35 + 20 cm to the right, 40 below the head
    assert not s[[6, 13]].any() and not a[:, [6, 13]].any()
    straight = H.facing(np.r_[0, 0, 0, np.degrees(convert.matrix_to_rpy(look(30, 89)))])
    assert abs(straight - 30) < 1e-6                  # looking straight down still has a heading


TEXT, STEPS = "pack the box", ["", "pick up a cup with the right hand", "put the cup into the box"]


def store(root, name="human1m_studio"):
    z = np.zeros((40, 7), np.float32)
    eps = [TF.episode(40, z, z, set_name="b", text=TEXT, split=sp, robot="human_hand") for sp in ("train", "train", "val")]
    TF.make_store(Path(root), name, eps, stats=False)
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = Path(root) / name
    et = pq.read_table(out / "meta" / "episodes.parquet")
    et = et.append_column("subtask_rows", pa.array([[0, 4, 20], [], []], pa.list_(pa.int64())))
    et = et.append_column("subtasks", pa.array([STEPS, [], []], pa.list_(pa.string())))
    pq.write_table(et, out / "meta" / "episodes.parquet")
    ps = [poses(40, lambda r: r, move=0.1, lost=[(0, 20, 30)]), poses(40, lambda r: 0.0), poses(40, lambda r: r, move=0.1)]
    for k in sorted(set(et["shard"].to_pylist())):
        d = pq.read_table(out / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row"])
        e, r = d["episode"].to_numpy(), d["row"].to_numpy()
        H.write_sidecar(out / "pose" / f"shard-{k:04d}.parquet", e, r, *(np.stack([ps[a][c][b] for a, b in zip(e, r)]) for c in ("wrist", "head", "hand_ok")))
    return out


def test_loader():
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        store(tmp)
        st = stats_v2.human_pose_stats(Path(tmp))
        assert st["rows"] == {"human1m_studio": 64}, st["rows"]                      # two train clips, 32 whole chunks each
        f = F.V2Frames("human1m_studio", "train", root=tmp, options=LoadOptions(idle=1.0))
        src = F.V2Source(f, latents=object(), video="frames")
        # the second clip is still; the first gives rows 0 ... 31, some with the right hand alone
        assert set(f.ep[f.sample_rows].tolist()) == {0} and f.frame[f.sample_rows].tolist() == list(range(32))
        both, right = src.get(3), src.get(15)
        assert both["embodiment"] == "human_hands" and right["embodiment"] == "human_right_hand"
        for s, dims in ((both, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]), (right, [7, 8, 9, 10, 11, 12])):
            assert np.flatnonzero(s["action_dim_mask"]).tolist() == dims == np.flatnonzero(s["state_dim_mask"]).tolist()
            off = ~s["action_dim_mask"]
            assert s["actions"].shape == (8, 14) and not s["actions"][:, off].any() and not s["state"][off].any() and not s["prev_action"][off].any()
            assert s["action_mask"].all() and s["value"] is None and s["has_video"] and s["video_valid"].all()
        i = src.row(3)
        state, target, _ = H.serve(f.wrist_pose, f.head, f.hand_ok, i, i + np.arange(1, 9))
        assert np.allclose(state, f.state[i], atol=1e-3)
        back = f.norm_of[0].action_inverse(both["actions"], state)
        inside = (np.abs(both["actions"]) < 0.999) & both["action_dim_mask"]
        assert np.abs(back - target)[inside].max() < 0.05
        assert src.partner(3) == -1 and src.importance_map(0.2)[0] is None and src.fast_coverage()["bc"]
        # texts: rows 0-3 have a step without words; from row 4 on half of the draws show the step
        assert f.human_text(2, 0) == (TEXT, None) and f.step_at(4) == STEPS[1] and f.step_at(25) == STEPS[2]
        got = [f.human_text(6, d) for d in range(400)]
        assert {t for t, _ in got} == {TEXT, STEPS[1]} and 0.42 < np.mean([t == TEXT for t, _ in got]) < 0.58
        assert all((r is None) == (t != TEXT) for t, r in got)
        assert next(r for t, r in got if t == TEXT) == dict(role="task", subtask=STEPS[1], subtask_only=True)
        # the ViT head's embeddings: a draw that shows a step gets that step's own row, and a table without the steps is refused
        import text_embed as E
        import pyarrow as pa
        import pyarrow.parquet as pq

        def write_table(meta, ts, emb):                  # p7_text.write_table's two files, without its torch
            np.save(meta / f"{F.TEXT_TABLE}.npy", emb)
            pq.write_table(pa.table({"row": pa.array(range(len(ts)), pa.int32()), "instruction": ts}), meta / f"{F.TEXT_TABLE}.parquet")
        vec = lambda ts: np.stack([np.random.default_rng(list(t.encode())).normal(0, 1, 768).astype(np.float32) for t in ts])
        meta = Path(tmp) / "human1m_studio" / "meta"
        assert set(E.store_texts(meta.parent)) == {TEXT, STEPS[1], STEPS[2]} == set(f.shown_texts())
        write_table(meta, [TEXT], vec([TEXT]))
        try:
            F.require_text_rows(f)
            raise AssertionError("a table without the step texts was accepted")
        except SystemExit as e:
            assert "no cached embedding" in str(e)
        write_table(meta, E.store_texts(meta.parent), vec(E.store_texts(meta.parent)))
        emb = F.V2Source(f, text=F.require_text_rows(f))
        shown = [emb.get(6, d) for d in range(40)]
        assert {x["instruction"] for x in shown} == {TEXT, STEPS[1]}
        assert all(x["has_text"] and np.array_equal(x["text_emb"], vec([x["instruction"]])[0]) for x in shown)
        got = F.chunks("train", n=20, root=tmp, data_root=tmp, options=LoadOptions(idle=1.0))
        assert {k: v.shape for k, v in got.items()} == {"human_hands": (20, 8, 12), "human_right_hand": (20, 8, 6)}
        (Path(tmp) / "human1m_studio" / "pose" / "shard-0000.parquet").unlink()
        try:
            F.V2Frames("human1m_studio", "train", root=tmp, options=LoadOptions())
            raise AssertionError("a store without its poses was accepted")
        except RuntimeError as e:
            assert "pose sidecar" in str(e)


def test_text():
    texts = ["The worker picks up a cup and places it on the shelf.", "The person repeatedly takes nails and hammers them in.", "The worker sorts beads.",
             "The worker folds a shirt.", "The person closes the lid.", "The worker washes, dries and stacks plates.", "The worker dries a cup.", "The worker stacks cups.",
             "The worker places a cup.", "The worker hammers a nail."]
    V = M.verbs_in(texts)
    assert M.command(texts[0], V) == "pick up a cup and place it on the shelf"
    assert M.command(texts[1], V) == "take nails and hammer them in"
    assert M.command(texts[5], V) == "wash, dry and stack plates"
    assert M.command("Placing cups on the table.", V) == "place cups on the table"
    assert M.command("The person carefully folds their left hand glove, then closes the box.", V) == "fold the left hand glove, then close the box"
    assert M.command("Pick up the cup", V) == "pick up the cup" and M.command("The person was gone.", V) == ""
    task = "The worker sorts beads."
    assert M.steps([task] * 50, task) == ([], [], False)                            # the flag says T1_T2, the text does not
    assert M.steps([task] * 20 + ["Pick a bead"] * 20, task)[2] is False             # one step only
    rows, names, real = M.steps(["Pick a bead"] * 20 + [task] * 10 + ["Drop a bead."] * 30, task)
    assert real and rows == [0, 20, 30] and names == ["pick a bead", "", "drop a bead"]
    assert M.window_steps(rows, names, 24, 36) == ([0, 1], ["", "drop a bead"])
    assert M.window_steps(rows, names, 6, 54) == ([0, 3, 4], names) and M.window_steps([], [], 0, 60) == ([], [])


def test_windows():
    seen = np.zeros((300 * 30, 2), bool)
    seen[4000:7000] = True
    speed = np.full(seen.shape, 0.1)
    a, n, facts = M.window(seen, speed, "x")
    assert a >= 3990 and a + n <= 7030 and n % 6 == 0 and 60 * 30 <= n <= 90 * 30 and facts["both"] > 0.97
    assert M.window(seen[:300], speed[:300], "x") == "short" and M.window(~seen[4000:7000], speed[:3000], "x") == "hands_not_seen"
    assert M.window(seen[4000:7000], speed[:3000] * 0.01, "x") == "nobody_moves"
    c = [dict(id=f"e{i}", n=60 * 30, collector=f"c{i % 5}", scene=f"s{i % 40}", task=f"t{i}", real_steps=i % 4 == 0) for i in range(600)]
    got = M.pick(c, 5.0, dict(collector=0.8, scene=0.3, task=0.5), 0.5)
    h = lambda k: max(sum(x["n"] / 108000 for x in got if x[k] == v) for v in {x[k] for x in got})
    assert h("collector") <= 0.8 + 1e-9 and h("scene") <= 0.3 + 1e-9 and 3.9 < sum(x["n"] for x in got) / 108000 <= 4.001
    assert [x["id"] for x in got] == [x["id"] for x in M.pick(c[::-1], 5.0, dict(collector=0.8, scene=0.3, task=0.5), 0.5)]


def test_video():
    import av
    with tempfile.TemporaryDirectory() as tmp:
        p, q = Path(tmp) / "a.mp4", Path(tmp) / "b.mkv"
        with av.open(str(p), "w") as c:
            s = c.add_stream("libx264", rate=30, options={"g": "50", "bf": "2"})
            s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
            for k in range(400):
                c.mux(s.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 20 + k % 200, np.uint8), format="rgb24")))
            c.mux(s.encode())
        M.cut(str(p), 5.0, 9.0, q)
        assert q.stat().st_size < p.stat().st_size
        got, all_ = M.frames_at(q, 5.0, 120, 6, 32), M.frames_at(p, 5.0, 120, 6, 32)
        assert len(got) == 20 and all(np.array_equal(x, y) for x, y in zip(got, all_))
        assert abs(int(got[1][0, 0, 0]) - (20 + 156 % 200)) <= 3
        assert M.frames_at(q, 5.0, 120, 6, 32, width=48)[0].shape == (32, 32, 3)
        try:
            M.frames_at(q, 5.0, 300, 6, 32)
            raise AssertionError("missing pictures were accepted")
        except ValueError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="")
    k = ap.parse_args().k
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f) and k in n]
    bad = 0
    for n, f in tests:
        t = time.time()
        try:
            f()
            print(f"PASS  {n}  ({time.time() - t:.1f} s)")
        except Exception:                             # noqa: BLE001
            bad += 1
            print(f"FAIL  {n}")
            traceback.print_exc()
    print(f"{len(tests) - bad} of {len(tests)} passed")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
