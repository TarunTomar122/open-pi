# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the FineART and AgiBot sources (bimanual.py), on made-up data; no downloads.

Run from the repo root:
  uv run stages/06-v2-data/test_bimanual.py              # every test
  uv run stages/06-v2-data/test_bimanual.py -k rotation  # names holding "rotation"

  slots       FineART: the slot named "gripper" is a wrist joint, "gripper_finger" the gripper, on both arms
  next_state  both sources: the target of a grid row is the state of the next one, not one frame later
  gripper     AgiBot: 100 = open although the raw value grows as the jaws close
  rotation    relative rotations across +-180 degrees and near pitch 90; the loader serves and inverts them
  smooth      a hand that turns through the branch cut is stored without a jump
  idle        AgiBot's idle filter sees either hand's motion and either gripper, 0.5 cm like 2 degrees
  picks       the hours cap, every task kept, no stride that hits one step only, what is left out
  rates       FineART's 90 Hz episodes; rows that cover only a third of the video are found and left out
  tasks       FineART's repaired task names are ones the loader keeps
  pack        made-up videos and tables through packing, sidecar, statistics and loader
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bimanual as B  # noqa: E402
import convert as C  # noqa: E402
import test_yam as T  # noqa: E402
import yam as Y  # noqa: E402
from sources import EMBODIMENTS, SOURCES, SPLIT_TAGS, label_problem  # noqa: E402
from test_v2_fixes import episode, make_store  # noqa: E402

ROT = (3, 10)


def hands(n, seed=0, turn=0.0):
    """A made-up AgiBot episode: ee_base state [n, 18], its action (the next state) and grippers [n, 2]. turn: how
    many degrees the left hand rolls over the episode, from 170."""
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    S = np.zeros((n, 18))
    rpy = np.zeros((n, 2, 3))
    for a in (0, 1):
        S[:, 9 * a: 9 * a + 3] = r.uniform(0.3, 0.8, 3) + 0.1 * np.sin(2 * np.pi * t[:, None] * r.uniform(0.5, 1.5, 3))
        rpy[:, a] = np.array([-110, 5, -100 * (1 - a)]) + 15 * np.sin(2 * np.pi * t[:, None] * r.uniform(0.5, 1.5, 3))
    if turn:
        rpy[:, 0, 0] = 170 + turn * t
    R = C.rpy_to_matrix(np.radians(rpy))
    for a in (0, 1):
        S[:, 9 * a + 3: 9 * a + 6], S[:, 9 * a + 6: 9 * a + 9] = R[:, a, :, 0], R[:, a, :, 1]
    G = np.c_[np.where(t < 0.5, 0.035, 0.12), np.where(t < 0.3, 0.12, 0.035)]
    return S, np.r_[S[1:], S[-1:]], G


def pose_store(eps, source="agibot"):
    return make_store(Path(tempfile.mkdtemp(prefix="opi-bi-")), source, eps)


def pose_episode(n=60, seed=0, turn=0.0, **kw):
    s, a = C.agibot(*hands(n * 3, seed, turn), 3)
    return episode(len(s), s, a, robot="agibot_g1", **kw)


def test_slots():
    n = 24
    S = np.zeros((n, 14))
    S[:, [5, 12]] = np.linspace(-3.14, 1.58, n)[:, None]       # "gripper": a wrist joint
    S[:, 6], S[:, 13] = np.linspace(0, 0.04, n), 0.02          # "gripper_finger": the jaw, metres
    A = np.r_[S[1:], S[-1:]]
    s, a = C.aloha(S, A, 6)
    assert np.allclose(s[:, [5, 12]], np.degrees(S[::6][:, [5, 12]]), atol=1e-3)
    assert np.allclose(s[:, 6], S[::6, 6] * 2500, atol=1e-3) and np.allclose(s[:, 13], 50) and a[-1, 6] == 100
    assert s.shape == a.shape == (4, 14)
    for name, tag, eid in (("fineart", "aloha", 10), ("agibot", "agibot", 11)):
        src = SOURCES[name]
        assert EMBODIMENTS[src.embodiment] == eid and SPLIT_TAGS[name] == tag and C.DIM_MASK[src.embodiment] == [True] * 14
        assert src.embodiment in C.RELATIVE and src.fps / src.step == 5
    assert len(set(EMBODIMENTS.values())) == len(EMBODIMENTS)
    assert not SOURCES["agibot"].redistribute and SOURCES["fineart"].redistribute


def test_next_state():
    S = np.random.default_rng(0).normal(0, 0.3, (62, 14))
    s, a = C.aloha(S, np.r_[S[1:], S[-1:]], 6)
    assert np.array_equal(a[:-1], s[1:])                       # one grid row, not one row and a frame
    S, A, G = hands(61)
    s, a = C.agibot(S, A, G, 3)
    assert len(s) == 21 and np.allclose(a[:-1], s[1:], atol=1e-3)
    assert np.allclose(s[1, :3], 100 * S[3, :3], atol=1e-3) and np.allclose(s[1, 7:10], 100 * S[3, 9:12], atol=1e-3)


def test_gripper():
    S, A, G = hands(60)
    s, a = C.agibot(S, A, G, 3)
    assert s[0, 6] == 100 and s[-1, 6] < 5 and s[0, 13] < 5 and s[-1, 13] == 100
    assert a[-1, 6] == s[-1, 6]


def test_rotation():
    R = lambda d: C.rpy_to_matrix(np.radians(d))
    r = np.random.default_rng(0)
    x = r.uniform(-1, 1, (500, 3)) * [180, 89, 180]
    assert np.allclose(R(np.degrees(C.matrix_to_rpy(R(x)))), R(x), atol=1e-9)
    # 179 to -179 is 2 degrees, whatever the branch each is written in
    for s, t in (((179, 0, 0), (-179, 0, 0)), ((179, 0, 0), (181, 0, 0)), ((-181, 0, 0), (181 - 360, 0, 0))):
        d = C.relative_target(np.array(t, float), np.array(s, float), (0,))
        assert np.allclose(d, [(t[0] - s[0] + 180) % 360 - 180, 0, 0], atol=1e-9), (s, t, d)
    # the rotation is R_state^T R_target, in the state's own axes: not a difference of the angles
    s, t = np.array([90.0, 0, 0]), np.array([90.0, 0, 10])
    d = C.relative_target(t, s, (0,))
    assert np.allclose(R(d), R(s).T @ R(t)) and np.allclose(d, [0, 10, 0], atol=1e-9)
    # small turns near pitch 90, where the angles themselves swing widely
    s = np.array([20.0, 89.5, -40])
    t = np.degrees(C.matrix_to_rpy(R(s) @ R([1.0, 1.0, 1.0])))
    assert np.abs(t - s).max() > 20 and np.allclose(C.relative_target(t, s, (0,)), 1, atol=1e-6)
    # inverse, both hands, positions a plain difference
    s, t = r.uniform(-80, 80, (50, 14)), r.uniform(-80, 80, (50, 14))
    rel = C.relative_target(t, s, ROT)
    back = C.absolute_target(rel, s, ROT)
    assert np.allclose(rel[:, :3], t[:, :3] - s[:, :3]) and np.allclose(back[:, [0, 1, 2, 6, 7, 8, 9, 13]], t[:, [0, 1, 2, 6, 7, 8, 9, 13]])
    assert np.allclose(R(back[:, 3:6]), R(t[:, 3:6]), atol=1e-9) and np.allclose(R(back[:, 10:13]), R(t[:, 10:13]), atol=1e-9)
    # the loader: statistics, targets of a hand that turns through 180, and the way back
    root = pose_store([pose_episode(seed=i, turn=40 if i % 2 else -40, split="val" if i == 5 else "train") for i in range(6)])
    st = json.load(open(root / "agibot" / "meta" / "stats.json"))
    assert st["relative"]["rotations"] == [3, 10] and st["slot_names"][3] == "left_roll"
    assert np.abs(st["relative"]["keys"]["agibot"]["p99"]).max() < 60
    fr = T.frames_of(root, "agibot")
    nm = fr.norm_of[0]
    lo, hi = nm.rel
    for i in range(0, len(fr), 7):
        a, _ = fr.chunk(i)
        raw = fr.action[int(fr.row_start[i]) + np.minimum(int(fr.frame[i]) + np.arange(8), int(fr.row_len[i]) - 1)]
        d = C.relative_target(raw, fr.state[i], ROT)[:, T.ARM]
        assert np.allclose(a[:, T.ARM], np.clip(2 * (d - lo) / (hi - lo) - 1, -2, 2), atol=1e-4)
        ok = (np.abs(a[:, T.ARM]) < 0.999).all(1)
        back = nm.action_inverse(a, fr.state[i])
        assert np.allclose(R(back[ok][:, 3:6]), R(raw[ok][:, 3:6]), atol=2e-3) and np.allclose(back[ok][:, :3], raw[ok][:, :3], atol=0.05)


def test_smooth():
    for turn in (40, -40, 300):
        s, a = C.agibot(*hands(180, 1, turn), 3)
        assert np.abs(np.diff(s, axis=0)).max(0)[T.ARM].max() < 8 and np.allclose(a[:-1], s[1:], atol=1e-3)
        assert (np.abs(np.median(s[:, 3:6], 0) - C.AGIBOT_CENTER[:3]) <= 180.01).all()


def test_idle():
    n = 60
    base = C.agibot(*[x[:1] for x in hands(3)], 3)[0]
    eps = []
    moves = ((0, 1.2), (3, 5.0), (9, 1.2), (12, 5.0), (6, -80.0), (13, 80.0))
    for slot, d in moves:
        S = np.tile(base, (n, 1))
        S[30:, slot] += np.linspace(0, d * (1 if slot % 7 == 6 else 4), 30)
        eps.append(episode(n, S, S.copy(), robot="agibot_g1"))
    eps += [pose_episode(seed=50 + i) for i in range(4)]
    S = np.tile(base, (n, 1))
    S[:, 0] += np.linspace(0, 1.2, n)                          # 0.16 cm in a chunk: still
    eps.append(episode(n, S, S.copy(), robot="agibot_g1"))
    fr = T.frames_of(pose_store(eps), "agibot", idle=1.0)
    st = fr.still_chunks()
    for e, (slot, _) in enumerate(moves):
        x = st[fr.ep_start[e]: fr.ep_start[e] + n]
        assert x[:22].all() and not x[31:50].any(), (slot, np.flatnonzero(x))
    assert st[fr.ep_start[10]: fr.ep_start[10] + n].all()


def test_picks():
    ep = lambda i, task, length=10800, sub=("x",), fps=30.0: dict(episode_index=i, task=task, length=length, fps=fps, subtasks=list(sub))
    eps = [ep(i, "a") for i in range(100)] + [ep(100 + i, "b") for i in range(20)] + [ep(200, "c", sub=())]
    p = B.pick_fineart(eps, 4.0)
    assert [sum(e["task"] == t for e in p) for t in "abc"] == [40, 20, 0]
    assert len(B.pick_fineart([ep(i, "a", 32400, fps=90.0) for i in range(100)], 4.0)) == 40       # hours by the episode's own rate
    r = lambda i, task, **kw: {**dict(task=task, episode_index=i, length=150, text="pick up the cup", dex=0.0, finite=True, not_unit=0.0,
                                      base_speed=0.0, step_cm=[1, 1], step_deg=[3, 3]), **kw}
    assert B.agibot_problem(r(0, "1")) == ""
    for kw, why in ((dict(dex=0.5), "dexterous hand"), (dict(base_speed=0.5), "base drives"), (dict(step_cm=[1, 50]), "pose jumps"),
                    (dict(step_deg=[70, 1]), "pose jumps"), (dict(length=20), "short"), (dict(text="Clap hands."), "no instruction"),
                    (dict(finite=False), "bad numbers")):
        assert B.agibot_problem(r(0, "1", **kw)) == why
    rows = [r(i, "1", step=i % 6) for i in range(6000)] + [r(i, "2", step=0) for i in range(5)]
    q = B.pick_agibot(rows, 2.8)
    one = [x for x in q if x["task"] == "1"]
    assert sum(x["task"] == "2" for x in q) == 5 and abs(sum(x["length"] for x in q) / 54000 - 2.8) < 0.1
    n = np.bincount([x["step"] for x in one], minlength=6)     # 1 in 6: a plain stride would give one step only
    assert n.min() > 0.6 * n.mean() and len({x["episode_index"] for x in one}) == len(one)
    units = B.make_units("agibot", [dict(src_episode=x["episode_index"], length=150, instructions=["t"], data="d", video="v", t0=0.0, wrist=[],
                                         extra=dict(source_task=x["task"])) for x in q])
    shards = B.make_shards(units, 3000)
    assert all(len({u["extra"]["source_task"] for u in s}) == 1 for s in shards) and sum(map(len, shards)) == len(units)
    assert all(sum(u["n_rows"] for u in s) <= 3050 for s in shards) and [u["episode"] for s in shards for u in s] == list(range(len(units)))


def test_rates():
    """FineART's 90 Hz episodes, and those whose rows cover a third of the video."""
    assert B.fineart_fps(30.0) == 30.0 and B.fineart_fps(89.99) == 90.0
    try:
        B.fineart_fps(45.0)
        raise AssertionError("45 rows per second passed")
    except ValueError:
        pass
    u = [dict(src_episode=i, length=900, instructions=["t"], data="d", video="v", t0=0.0, wrist=[], fps=f) for i, f in enumerate((30.0, 90.0))]
    assert [(x["fps"], x["step"], x["n_rows"]) for x in B.make_units("fineart", u)] == [(30.0, 6, 150), (90.0, 18, 50)]
    assert Y.segments([0.0, 4.0], ["a", "b"], 900, 90.0, 18)[0] == [0, 20] == Y.segments([0.0, 4.0], ["a", "b"], 300)[0]
    assert B.shown("fineart", [0, 18], 90.0) == [4, 18] and B.shown("fineart", [0, 6]) == [1, 6] and B.shown("agibot", [0, 3]) == [0, 3]
    lab = lambda peak, gap, move, **kw: {**dict(texts=["x"], finite=True, rows=900, step=[peak] * 14, end_gap=gap, end_motion=move), **kw}
    p = B.fineart_problem
    assert p(lab(0.02, 1.8, 0.0), 900, 30.0) and p(lab(0.02, 0.2, 0.3), 900, 30.0)
    assert not p(lab(0.02, 1.8, 0.3), 900, 90.0) and not p(lab(0.07, 1.8, 0.3), 900, 30.0) and not p(lab(0.02, 0.2, 0.0), 900, 30.0)
    assert p(lab(0.07, 0, 0, texts=[]), 900, 30.0) == "no subtasks" and p(lab(0.07, 0, 0), 901, 30.0) == "bad numbers"
    # a picture whose brightness follows the joints, beside all its rows and beside the first third at 90 Hz
    r = np.random.default_rng(0)
    speed = np.repeat(r.uniform(0, 3, 60), 45)                       # 2700 rows at 90 Hz
    x = np.cumsum(speed)
    pics = [np.full((64, 64, 3), v, np.float32) for v in x[::3]]     # the whole video, every third row
    state = lambda v: np.repeat(v[:, None], 14, 1)
    now, third = B.sync(pics, state(x[::3]))
    assert now > 0.95 and third < 0.6
    now, third = B.sync(pics, state(x[:900]))
    assert third > 0.9 and now < 0.6


def test_tasks():
    t = B.task_text
    assert t("Pick & Place hat") == "pick and place hat" and t("wrap mug") == "wrap the mug" and t("Coil cords") == t("Coiling cords")
    for x in [*B.FINEART_TASKS, "Sort batteries", "Insert USB", "Fold laundry", "Clean tablet"]:
        assert label_problem(t(x)) is None, (x, t(x))


def test_pack():
    import pack_v2
    import pyarrow as pa
    import pyarrow.parquet as pq
    import stats_v2
    from v2_frames import V2Source
    for name, fps, lens in (("fineart", 30, (100, 94)), ("agibot", 15, (60, 47))):
        raw, out = Path(tempfile.mkdtemp(prefix="opi-biraw-")), Path(tempfile.mkdtemp(prefix="opi-biout-"))
        src, cols = SOURCES[name], {c: [] for c in ["episode_index", "frame_index", *B.COLUMNS[name]]}
        for e, n in enumerate(lens):
            if name == "fineart":
                S = np.random.default_rng(e).normal(0, 0.3, (n, 14))
                S[:, [6, 13]] = np.abs(S[:, [6, 13]]).clip(0, 1) * 0.04
                x = [S, np.r_[S[1:], S[-1:]]]
            else:
                x = hands(n, e)
            cols["episode_index"] += [e] * n
            cols["frame_index"] += list(range(n))
            for c, v in zip(B.COLUMNS[name], x):
                cols[c] += v.tolist()
        vec = lambda v: pa.array(v, pa.list_(pa.float32(), len(v[0])))
        pq.write_table(pa.table({c: vec(v) if c.startswith(("obs", "act")) else v for c, v in cols.items()}), raw / "d.parquet")
        for cam, base in (("m", 40), ("l", 60), ("r", 130)):   # frame k of an episode has brightness base + k / 2; FineART's first is black
            pics = [np.full((90, 160, 3), 0 if name == "fineart" and k == 0 else base + k // 2, np.uint8) for n in lens for k in range(n)]
            if cam != "m":                                     # a wrist view shows something: 20 brighter above, 20 darker below
                for f in pics:
                    if f.any():
                        f[:45], f[45:] = f[:45] + 20, f[45:] - 20
            c = __import__("av").open(str(raw / f"{cam}.mp4"), "w")
            s = c.add_stream("libx264", rate=fps)
            s.codec_context.height, s.codec_context.width, s.codec_context.pix_fmt = 90, 160, "yuv420p"
            s.codec_context.options = {"crf": "8"}
            for f in pics:
                c.mux(s.encode(__import__("av").VideoFrame.from_ndarray(f, format="rgb24")))
            c.mux(s.encode())
            c.close()
        eps = [dict(src_episode=e, length=n, instructions=[f"do the task {e}"], data="d.parquet", video="m.mp4", t0=sum(lens[:e]) / fps,
                    wrist=[("l.mp4", sum(lens[:e]) / fps), ("r.mp4", sum(lens[:e]) / fps)],
                    extra=dict(source_task="7") if name == "agibot" else dict(subtask_rows=[0], subtasks=["Pick it up."])) for e, n in enumerate(lens)]
        units = [dict(u, root=str(raw), split="train") for u in B.make_units(name, eps)]
        plan = dict(format=pack_v2.FORMAT, source=name, repo=src.repo, revision=src.revision, max_episodes=None, episodes=2, shards=[units])
        store = out / name
        rep = T.quiet(pack_v2.pack_shard, src, store, 0, units, 1, packer=B.pack_episode)
        assert not rep["bad_episodes"] and rep["frames_std_below_2"] == rep["frames"], rep       # flat pictures
        w = Y.pack_wrist_shard(name, store, 0, units, 1, worker=B.wrist_episode)
        assert w["with_both"] == w["rows"] == rep["frames"], w
        info = T.quiet(pack_v2.finalize, src, store, plan)
        T.quiet(stats_v2.build, store)
        assert Y.wrist_info(name, store)["camera"] == dict(zip(("left", "right"), B.WRIST_KEYS[name]))
        assert info["embodiment_id"] == EMBODIMENTS[src.embodiment] and info["redistribute"] == src.redistribute
        s = V2Source(T.frames_of(out, name), wrist=False)
        n0 = -(-lens[0] // src.step)
        for i in (0, 3, n0 + 2):
            x, native = s.get(i), (i if i < n0 else i - n0) * src.step
            native = max(native, 1) if name == "fineart" else native
            assert x["state"].shape == (14,) and x["actions"].shape == (8, 14) and np.isfinite(x["actions"]).all()
            assert abs(x["image"].mean() - (40 + native // 2)) < 3, (name, i, x["image"].mean())
        import io
        from PIL import Image
        k = 3 * src.step // 2
        for folder, base in (("wrist_left", 60), ("wrist_right", 130)):
            t = pq.read_table(store / folder / "shard-0000.parquet").to_pylist()[3]
            blob = (store / folder / "shard-0000.tar").read_bytes()[t["wrist_offset"]: t["wrist_offset"] + t["wrist_size"]]
            im = np.asarray(Image.open(io.BytesIO(blob)))
            assert im.shape == (256, 256, 3) and abs(im.mean() - base - k) < 3 and 17 < im.std() < 23, (folder, im.mean(), im.std())
        et = pq.read_table(store / "meta" / "episodes.parquet").to_pylist()
        assert et[0]["source_task"] == "7" if name == "agibot" else et[0]["subtasks"] == ["Pick it up."]


if __name__ == "__main__":
    T.main.__globals__.update({k: v for k, v in globals().items() if k.startswith("test_")})
    for k in [k for k in vars(T) if k.startswith("test_") and k not in globals()]:
        delattr(T, k)
    T.main()
