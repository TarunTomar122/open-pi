# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the two-arm (14-number) layout and the YAM sources, on small synthetic stores; no real data needed.

Run from the repo root:
  uv run stages/06-v2-data/test_yam.py              # every test
  uv run stages/06-v2-data/test_yam.py -k idle      # names holding "idle"

  cap             the FAST cap is 48 in vla.py, fast_tokens.py and here; a 40-code chunk is kept, a 49-code one not
  normaliser      14 slots: every one scaled, arm targets relative to the state, grippers absolute at 6 and 13,
                  and the inverse gives the units back
  idle            the idle filter sees either arm and either gripper, in degrees and 0 ... 100
  filters         filter_v2.py and frame_importance.py read both arms and both grippers
  tasks           merged task strings, the per-episode instruction
  mistakes        subtask labels to rows; no drawn chunk touches a mistake, whose rows stay in the episode
  cap pick        5 hours a task: labelled episodes first, unlabelled ones fill up
  unlabelled      OPI_V2_UNLABELLED drops or down-weights the episodes without subtask labels
  picks           hours per task, even spacing, whole files
  pack            a made-up LeRobot video and table through yam.pack_episode, pack_shard, finalize, the statistics
                  and the loader
  wrist           the wrist pair: each view a picture of its own, cropped, in the loader's format; a missing video
  single arm      one-arm robots: the statistics, filter lists, frame scores, samples and FAST chunks are bit for bit
                  those of the code before the two-arm change (git commit BEFORE; skipped without git history)
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
import yam as Y  # noqa: E402
from load_options import LoadOptions  # noqa: E402
from sources import SOURCES, arm_slots, gripper_slots  # noqa: E402
from test_v2_fixes import FakeMulti, calib_store, eef_episode, episode, jpeg, make_store  # noqa: E402

REPO = HERE.parent.parent
BEFORE = "07b269b"          # v2 just before the two-arm branch was merged
ARM = [k for k in range(14) if k % 7 != 6]


def quiet(f, *a, **kw):
    with redirect_stdout(io.StringIO()):
        return f(*a, **kw)


def frames_of(root, source="yam_abc", split="train", **kw):
    from v2_frames import V2Frames
    return quiet(V2Frames, source, split, root=root, options=LoadOptions(**kw))


def walk(n, seed, both=True):
    """Raw YAM numbers (radians, 0 ... 1) at the 5 Hz grid: smooth arms elsewhere in every episode, grippers
    closing at different rows; the target leads the state by a row."""
    r = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n)[:, None]
    S = r.normal(0, 0.6, (1, 14)) + 0.4 * np.sin(t * r.uniform(1, 3, (1, 14)) + r.uniform(0, 6, (1, 14)))
    S[:, 6], S[:, 13] = np.where(np.arange(n) < n // 2, 0.95, 0.05), np.where(np.arange(n) < n // 3, 0.1, 0.9)
    if not both:
        S[:, 7:] = S[:1, 7:]
    return S, np.r_[S[1:], S[-1:]]


def yam_episode(S, A, **kw):
    s, a = C.yam(S, A, 1)
    kw.setdefault("robot", "yam_bimanual")
    return episode(len(s), s, a, **kw)


def yam_store(eps, source="yam_abc") -> Path:
    return make_store(Path(tempfile.mkdtemp(prefix="opi-yam-")), source, eps)


def walk_store(k=8, n=100) -> Path:
    return yam_store([yam_episode(*walk(n, i), split="val" if i == k - 1 else "train") for i in range(k)])


def test_cap():
    from v2_frames import FAST_MAX, V2Source
    code = lambda f: (REPO / "stages/02-base-vla" / f).read_text()
    assert FAST_MAX == 48 and re.search(r"^FAST_MAX = 48\b", code("vla.py"), re.M)
    assert re.search(r"^VOCAB, CHUNK, ACT_DIM, MAX_CODES = 1024, 8, 7, 48\b", code("fast_tokens.py"), re.M)
    fr = frames_of(walk_store(3))

    class Fixed(FakeMulti):
        def __init__(self, n):
            super().__init__(["yam"])
            self.n = n

        def encode(self, x, name):
            super().encode(x, name)
            return np.arange(self.n)
    for n, kept in ((40, True), (48, True), (49, False)):
        f = Fixed(n)
        got = V2Source(fr, fast=f).fast_coverage(8)
        assert got["share"] == float(kept) and got["tags"] == ["yam"], (n, got)
        assert f.seen[-1] == ((8, 14), "yam")


def test_normaliser():
    root = walk_store()
    st = json.load(open(root / "yam_abc" / "meta" / "stats.json"))
    assert st["relative"]["slots"] == ARM and len(st["slot_names"]) == 14
    fr = frames_of(root)
    assert fr.dim_mask.tolist() == [True] * 14 and gripper_slots(14) == [6, 13] and arm_slots(fr.dim_mask) == ARM
    nm = fr.norm_of[0]
    lo, hi = (np.array(st["relative"]["keys"]["yam_abc"][p], np.float32) for p in ("p01", "p99"))
    acts = []
    for i in range(0, len(fr), 3):
        a, m = fr.chunk(i)
        assert a.shape == (8, 14) and m.all() or not m.all()
        raw = fr.action[int(fr.row_start[i]) + np.minimum(int(fr.frame[i]) + np.arange(8), int(fr.row_len[i]) - 1)]
        want = np.clip(2 * (raw[:, ARM] - fr.state[i][ARM] - lo) / (hi - lo) - 1, -2, 2)          # target - state
        assert np.allclose(a[:, ARM], want, atol=1e-4)
        for g in (6, 13):                                                                         # absolute, 0 ... 1
            glo, ghi = nm.a_lo[g], nm.a_hi[g]
            assert np.allclose(a[:, g], np.clip((raw[:, g] - glo) / (ghi - glo), 0, 1), atol=1e-5)
        back = nm.action_inverse(a, fr.state[i])
        ok = np.abs(a[:, ARM]) < 0.999
        assert np.allclose(back[:, ARM][ok], raw[:, ARM][ok], atol=2e-2) and np.allclose(back[:, [6, 13]], raw[:, [6, 13]], atol=0.5)
        acts.append(a)
    s = nm.state(fr.state)
    A = np.concatenate(acts)
    assert np.abs(s[:, ARM]).max() <= 5 and np.abs(A[:, ARM]).max() <= 2
    assert s[:, [6, 13]].min() >= 0 and s[:, [6, 13]].max() <= 1
    # the right arm is scaled like the left: it spans its range (raw degrees would be tens)
    assert (s[:, 7:13].std(0) > 0.2).all() and (A[:, 7:13].std(0) > 0.1).all()
    from v2_frames import V2Source
    d = V2Source(fr).get(5)
    assert d["state"].shape == d["prev_action"].shape == (14,) and d["actions"].shape == (8, 14)
    assert np.abs(d["prev_action"]).max() <= 2
    # val uses the same numbers; statistics made before the relative part are refused
    assert np.array_equal(frames_of(root, split="val").norm_of[7].rel[0], nm.rel[0])
    del st["relative"]
    json.dump(st, open(root / "yam_abc" / "meta" / "stats.json", "w"))
    try:
        frames_of(root)
        raise AssertionError("a YAM store without relative statistics was accepted")
    except RuntimeError as e:
        assert "stats_v2.py" in str(e)


def test_idle():
    """Rows 0-29 still, then one thing moves: each arm and each gripper must end the still stretch."""
    n = 60
    eps = []
    moves = (0, 5, 7, 12, 6, 13)
    for slot in moves:
        S = np.tile(walk(1, 0)[0], (n, 1))
        S[30:, slot] += np.linspace(0, 0.8 if slot in (6, 13) else 1.0, 30) * (-1 if S[0, slot] > 0.5 else 1)
        eps.append(yam_episode(S, S.copy()))
    eps += [yam_episode(*walk(n, 50 + i)) for i in range(4)]
    fr = frames_of(yam_store(eps), idle=1.0)
    st = fr.still_chunks()
    for e, slot in enumerate(moves):
        x = st[fr.ep_start[e]: fr.ep_start[e] + n]
        assert x[:22].all() and not x[31:56].any(), (slot, np.flatnonzero(x))
    assert not st[fr.ep_start[6]:].reshape(4, n)[:, :50].all(1).any()
    assert len(fr.sample_rows) == int((~st).sum())


def test_filters():
    import filter_v2 as F
    import frame_importance as FI
    n = 40
    still = np.tile(walk(1, 0)[0], (n, 1))
    base = C.yam(still, still, 1)[0]
    assert F.joint_arm(7) == [0, 1, 2, 3, 4] and F.joint_arm(14) == ARM
    assert F.still_rows(base, base, True).all() and F.arm_motion(base, True) == 0
    for slot in (12, 13):                                      # the right wrist, the right gripper
        x = base.copy()
        x[20:, slot] += np.linspace(0, 60, 20)
        s = F.still_rows(x, x, True)
        assert s[:18].all() and not s[21:].any(), slot
        assert (F.arm_motion(x, True) > 50) == (slot == 12)
    x = base.copy()
    x[20:, 12] += 90
    assert F.spike_values(x, x, True).shape == (n - 1, 12) and np.abs(F.spike_values(x, x, True)).max() > 80
    # a fast motion the arm follows is no spike, a jump of the command alone is
    rng = np.random.default_rng(0)
    s = np.cumsum(rng.normal(0, 1, (60, 14)), 0)
    s[30:, 9] += 80
    a = np.r_[s[1:], s[-1:]]
    assert not F.unfollowed(s, a)[29, 7] and np.abs(np.diff(a[:, 9]))[28] > 70 and not F.unfollowed(s, a)[28, 7]
    a[45, 3] += 80
    u = F.unfollowed(s, a)
    assert u.shape == (59, 12) and u[44, 3] and not u[-2:].any()
    eps = [yam_episode(*walk(80, i)) for i in range(12)]
    eps[2]["state"][40:, 9] += 80                                # a real, fast motion of the right arm
    eps[2]["action"][39:, 9] += 80
    eps[3]["action"][40, 9] += 80                                # a glitch
    root = yam_store(eps)
    rows = {r["episode"]: r["reasons"] for r in quiet(F.run_source, root / "yam_abc", 1)}
    assert "action_spike" in str(rows[3]) and all("action_spike" not in str(v) for k, v in rows.items() if k != 3), rows
    # FrameSkip: closing the right gripper alone is a transition
    a = np.zeros((60, 14))
    a[:, 0] = np.linspace(0, 0.3, 60)
    a[30:, 13] = 1.0
    d = FI.episode_scores(a, a[:, [6, 13]])
    assert d["tier"][30] == 2 and abs(d["grip"][30] - 1) < 1e-9 and d["grip"][29] == 0
    root = walk_store(4)
    path, info = quiet(FI.score_v2_source, "yam_abc", root, visual=False)
    assert path.exists() and info["rows"] == 400


def test_tasks():
    t = Y.task_text
    assert t("yam_molmoact", "Folding clothes.") == t("yam_molmoact", "clothes folding") == "fold the clothes"
    for m in Y.TASKS.values():
        assert not set(m) & set(m.values()) and all(k == Y.normalise_instruction(k) for k in [*m, *m.values()])
    assert t("yam_abc", "Insert the plug") != t("yam_abc", "Insert the plug into the switch port")     # another object
    assert Y.instructions("yam_molmoact", "folding clothes", "Fold the red shirt.") == ["fold the clothes", "fold the red shirt"]
    assert Y.instructions("yam_molmoact", "folding clothes", "fold the clothes") == ["fold the clothes"]
    assert Y.instructions("yam_molmoact", "folding clothes", "word " * 31) == ["fold the clothes"]


def test_mistakes():
    rows, names, skip = Y.segments([4.0, 0.0, 2.1, 6.0, 7.0], ["Put it down.", "Pick up  the cup.", "mistake", "Mistake", "mistake"], 300)
    assert (rows, names) == ([0, 20], ["Pick up the cup.", "Put it down."]) and skip == [10, 20, 30, 50], (rows, names, skip)
    assert abs(Y.mistake_share(skip, 300) - 0.6) < 1e-9
    assert Y.segments([0.0], ["reset both arms"], 60) == ([0], ["reset both arms"], [])
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = walk_store(3, 60)
    plain = frames_of(root)
    f = root / "yam_abc" / "meta" / "episodes.parquet"
    t = pq.read_table(f)
    pq.write_table(t.append_column("skip_rows", pa.array([[10, 20, 58, 60], [], []], pa.list_(pa.int64()))), f)
    fr = frames_of(root)
    drawn = set(fr.sample_rows.tolist())
    for r in range(60):
        touches = any(r + k in range(a, b) for k in range(8) for a, b in ((10, 20), (58, 60)))
        assert (r in drawn) == (not touches), r
    assert all(60 + r in drawn for r in range(60)) and len(fr) == len(plain)       # the other episode is whole
    assert np.array_equal(fr[25]["past_images"], plain[25]["past_images"]) and fr.row_len[25] == plain.row_len[25] == 60


def test_picks():
    assert Y.even(10, 3) == [1, 5, 8] and Y.even(2, 5) == [0, 1] and Y.even(5, 0) == []
    h = Y.task_hours(dict(a=100, b=4, c=0.1), 10)
    assert abs(sum(h.values()) - 10) < 1e-9 and h["c"] == 0.1 and abs(h["a"] / h["b"] - 5) < 1e-6
    ep = lambda i, task, skip=(): dict(episode_index=i, task=task, length=10800, skip_rows=list(skip), video=f"v{i // 4}")
    eps = [ep(i, "a" if i < 90 else "b") for i in range(100)] + [ep(100, "c", (0, 1700))]
    p = Y.pick_abc(eps, 2.0)
    assert {e["task"] for e in p} == {"a", "b"} and abs(len(p) - 20) <= 1        # c is mostly a mistake
    q = Y.pick_files(eps[:100], 2.0)
    assert len(q) == 20 and len({e["video"] for e in q}) == 5


def test_cap_pick():
    """pick_cap: labelled first, then unlabelled, never over the cap, what is packed already counts."""
    ep = lambda i, task, lab, skip=(): dict(episode_index=i, task=task, length=54000, skip_rows=list(skip), labelled=lab)   # 0.5 h
    eps = ([ep(i, "big", i % 2 == 0) for i in range(100)] + [ep(100 + i, "mixed", i < 4) for i in range(20)]
           + [ep(200, "small", False), ep(201, "bad", True, (0, 8000)), ep(202, "full", True)])
    p = Y.pick_cap(eps, {"mixed": 1.2, "full": 5.0}, 5.0)
    by = lambda t: [e for e in p if e["task"] == t]
    assert len(by("big")) == 10 and all(e["labelled"] for e in by("big"))
    assert len(by("mixed")) == 7 and sum(e["labelled"] for e in by("mixed")) == 4       # 1.2 + 3.5 h
    assert len(by("small")) == 1 and not by("bad") and not by("full")
    assert [e["episode_index"] for e in p] == sorted(e["episode_index"] for e in p)


def test_unlabelled():
    """OPI_V2_UNLABELLED: off by default; 0 leaves the marked episodes out; a share keeps TD partners."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from v2_frames import V2Source
    root = walk_store(41, 80)
    f = root / "yam_abc" / "meta" / "episodes.parquet"
    t = pq.read_table(f)
    pq.write_table(t.append_column("has_subtasks", pa.array([i % 2 == 0 for i in range(41)])), f)
    assert frames_of(root).sample_rows is None                             # the default uses every row
    none, half = frames_of(root, unlabelled=0.0), frames_of(root, unlabelled=0.5)
    assert set((none.ep[none.sample_rows] % 2).tolist()) == {0} and len(none.sample_rows) == 20 * 80
    odd = half.ep[half.sample_rows] % 2 == 1
    assert (~odd).sum() == 20 * 80 and 0.35 < odd.sum() / (20 * 80) < 0.65, odd.sum()
    assert np.array_equal(half.sample_rows, frames_of(root, unlabelled=0.5).sample_rows)
    src = V2Source(half)
    for k in range(0, len(src), 5):
        i = src.row(k)
        assert (src.partner(k) >= 0) == (half.frame[i] + 4 < half.row_len[i])
    os.environ["OPI_V2_UNLABELLED"] = "0.25"
    try:
        assert LoadOptions.from_env().unlabelled == 0.25
    finally:
        os.environ.pop("OPI_V2_UNLABELLED")
    assert LoadOptions.from_env().unlabelled == 1.0


def write_video(path: Path, frames):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=30)
        x = s.codec_context
        x.height, x.width = frames[0].shape[:2]
        x.pix_fmt, x.options = "yuv420p", {"crf": "10", "g": "30"}
        for f in frames:
            c.mux(s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        c.mux(s.encode())


def test_pack():
    """Two episodes of 100 and 94 frames in one letterboxed video; frame k has brightness 40 + k."""
    import pack_v2
    import pyarrow as pa
    import pyarrow.parquet as pq
    import stats_v2
    raw, out = Path(tempfile.mkdtemp(prefix="opi-yamraw-")), Path(tempfile.mkdtemp(prefix="opi-yamout-"))
    lens = (100, 94)
    pics, cols = [], dict(episode_index=[], frame_index=[], state=[], action=[])
    for e, n in enumerate(lens):
        S, A = walk(n, e)
        for k in range(n):
            im = np.zeros((224, 224, 3), np.uint8)
            im[28:196] = 40 + k
            im[28:196, :60] = 230
            pics.append(im)
        cols["episode_index"] += [e] * n
        cols["frame_index"] += list(range(n))
        cols["state"] += S.tolist()
        cols["action"] += A.tolist()
    write_video(raw / "v.mp4", pics)
    vec = lambda x: pa.array(x, pa.list_(pa.float32(), 14))
    pq.write_table(pa.table({"episode_index": cols["episode_index"], "frame_index": cols["frame_index"],
                             "observation.state": vec(cols["state"]), "action": vec(cols["action"])}), raw / "d.parquet")
    src = SOURCES["yam_abc"]
    eps = [dict(episode_index=e, length=n, instructions=[f"task {e}"], data="d.parquet", video="v.mp4", t0=t0,
                extra=dict(subtask_rows=[0], subtasks=["Pick it up."], skip_rows=[2, 4] if e == 0 else []))
           for e, (n, t0) in enumerate(zip(lens, (0.0, 100 / 30)))]
    units = Y.make_units(src, eps, str(raw))
    assert [u["n_rows"] for u in units] == [17, 16]
    store = out / "yam_abc"
    (store / "meta").mkdir(parents=True)
    plan = dict(format=pack_v2.FORMAT, source="yam_abc", repo=src.repo, revision=src.revision, max_episodes=None,
                episodes=2, shards=[units])
    json.dump(plan, open(store / "meta" / "plan.json", "w"))
    rep = quiet(pack_v2.pack_shard, src, store, 0, units, 1, packer=Y.pack_episode)
    assert rep["episodes"] == 2 and not rep["bad_episodes"], rep
    info = quiet(pack_v2.finalize, src, store, plan)
    assert info["frames"] == 33 and info["dim_mask"] == [True] * 14
    quiet(stats_v2.build, store)
    et = pq.read_table(store / "meta" / "episodes.parquet").to_pylist()
    assert et[0]["skip_rows"] == [2, 4] and et[1]["subtasks"] == ["Pick it up."]
    t = pq.read_table(store / "data" / "shard-0000.parquet")
    S = np.array(t["state"].to_pylist())
    raw0, act0 = np.array(cols["state"]), np.array(cols["action"])
    unit = np.where(np.arange(14) % 7 == 6, 100, 180 / np.pi)
    assert np.allclose(S[3], raw0[18] * unit, atol=1e-3) and np.allclose(S[17 + 2], raw0[100 + 12] * unit, atol=1e-3)
    assert np.allclose(np.array(t["action"].to_pylist())[3], act0[23] * unit, atol=1e-3)            # the window's last
    fr = frames_of(out)
    for row, native in ((3, 18), (17 + 2, 12)):
        im = fr[row]["image"] if row < 17 else frames_of(out, split=et[1]["split"])[row]["image"]
        assert im.shape == (256, 256, 3)
        assert abs(im[:, 150:].mean() - (40 + native)) < 4 and im[0, 150:].mean() > 30, (row, im[:, 150:].mean())   # no bars left
    for top, bottom, want in ((0, 0, 0), (28, 28, 28), (35, 36, 36), (49, 49, 49), (60, 28, 28), (30, 0, 0), (224, 0, 0)):
        im = np.full((224, 224, 3), 90, np.uint8)
        im[:top] = im[224 - bottom:] = 1
        assert Y.bars([im]) == want, (top, bottom)


def wrist_videos(frames=230, per_episode=116):
    """(a folder with l.mp4 and r.mp4, letterboxed 224 x 224 as ABC's, two episodes in each; the plan's units). The left
    view's brightness is 40 + half the frame within the episode, the right one's 140 + that."""
    raw = Path(tempfile.mkdtemp(prefix="opi-yamwrist-"))
    for side, base in (("l", 40), ("r", 140)):
        pics = []
        for k in range(frames):                     # episode 0 at frame 0, episode 1 at frame 116 (one frame short)
            im = np.zeros((224, 224, 3), np.uint8)
            im[49:175] = base + (k % per_episode) // 2
            im[49:175, 100:124:4] = 255             # thin upright bars: gone in a picture squeezed to 128 columns
            pics.append(im)
        write_video(raw / f"{side}.mp4", pics)
    return raw, [dict(episode=e, length=115, fps=30.0, root=str(raw), wrist=[("l.mp4", e * 116 / 30), ("r.mp4", e * 116 / 30)])
                 for e in range(2)]


def test_wrist():
    """The wrist pair of a packed store: each camera in a picture of its own, no bars, read by the loader."""
    from v2_frames import V2Source
    big = [jpeg(100, 20, r, 256) for r in range(20)]
    root = yam_store([yam_episode(*walk(20, i), frames=big, split=sp) for i, sp in enumerate(("train", "val"))])
    raw, units = wrist_videos()
    store = root / "yam_abc"
    (store / "reports").mkdir(exist_ok=True)
    rep = Y.pack_wrist_shard("yam_abc", store, 0, units, 1)
    assert rep["with_both"] == rep["with_wrist"] == rep["rows"] == 40 and rep["bars"] == {"49/49": 2} and not rep["missing_why"], rep
    info = Y.wrist_info("yam_abc", store)
    assert info["coverage"] == info["both"] == 1.0 and info["near_blank_rows"] == dict(left=0, right=0)
    assert info["camera"] == dict(zip(("left", "right"), Y.WRIST_KEYS["yam_abc"])) and not (store / "wrist").exists()
    for split in ("train", "val"):
        src = V2Source(frames_of(root, split=split), wrist=True)
        for i in (0, 7, 18):
            x = src.get(i)
            assert x["has_wrist"] and "wrist_image" not in x
            for key, base in (("wrist_left_image", 40), ("wrist_right_image", 140)):
                w = x[key]
                assert w.shape == (256, 256, 3)
                flat = np.r_[w[:, 4:100].reshape(-1), w[:, 156:252].reshape(-1)]        # the full picture is this one camera's
                assert abs(flat.mean() - (base + 6 * i // 2)) < 4 and w[0, :100].mean() > base - 12 and w[-1, :100].mean() > base - 12
                assert np.ptp(w[128, 114:142].mean(-1)) > 60, "the thin bars are gone: a squeezed picture"
    # a missing video costs its own view only; the other camera and the other episode keep theirs
    units[1]["wrist"][1] = ("gone.mp4", 0.0)
    (store / "reports" / "wrist-pair-shard-0000.json").unlink()
    rep = Y.pack_wrist_shard("yam_abc", store, 0, units, 1)
    assert (rep["with_left"], rep["with_right"], rep["with_both"]) == (40, 20, 20) and list(rep["missing_why"]["1"]) == ["right"], rep
    x = V2Source(frames_of(root, split="val"), wrist=True).get(0)
    assert x["has_wrist"] and "wrist_left_image" in x and "wrist_right_image" not in x


# ---------- one-arm robots: nothing changes ----------
DUMP = r'''
import csv, io, json, os, sys, hashlib
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
code, root, out = sys.argv[1:4]
sys.path.insert(0, code + "/stages/06-v2-data")
import v2_frames as F, filter_v2, frame_importance as FI, stats_v2
from load_options import LoadOptions
assert F.__file__.startswith(code), F.__file__
F.FAST_MAX = 32                                   # the cap is an intended change
# So are (25 Dec) the state's clip at 5, not 1, and delta chunks that hold still past the episode's end: the state is
# compared within +-1, and the steps past the end are left out. And the actions' clip at 2: here at 1, as it was.
import inspect
if "action_clip" in inspect.signature(F.V2Frames).parameters:
    init = F.V2Frames.__init__
    F.V2Frames.__init__ = lambda self, *a, **k: init(self, *a, **{"action_clip": 1.0, **k})
# And (26 Dec) Taco Play's near-still test, which now reads its commands in units of 2 cm: here as metres, as it was.
if hasattr(F.SOURCES["taco_play"], "action_metres"):
    object.__setattr__(F.SOURCES["taco_play"], "action_metres", 1.0)
# And (26 Dec) the scale of SO-100's relative targets, which is symmetric now: here each set's p01 ... p99, as it was.
if hasattr(F, "use_scale"):
    F.V2Frames._relative_scale = lambda self, *a: {k: [x.tolist() for x in v] for k, v in F.relative_stats(self.dir, self.chunk_len, self.horizon).items()}
    F.use_scale = lambda n, m: n.set_relative(*m)
R = {}
def put(k, v):
    v = np.asarray(v)
    R[k] = hashlib.sha256(str((v.dtype, v.shape)).encode() + v.tobytes()).hexdigest()
class Fast:
    names = None
    def encode(self, x, name):
        return np.arange(1 + int(abs(float(np.asarray(x).sum())) * 10) % 40)
buf = io.StringIO()
with redirect_stdout(buf):
    for d in sorted(p for p in Path(root).iterdir() if (p / "meta" / "info.json").exists()):
        s = d.name
        stats_v2.build(d)
        R[s + "/stats"] = json.dumps(json.load(open(d / "meta/stats.json")), sort_keys=True)
        for tag, kw in dict(plain={}, idle=dict(idle=1.0), rel=dict(so100_relative=True, idle=0.5)).items():
            for split in ("train", "val"):
                try:
                    fr = F.V2Frames(s, split, root=root, labels="off", options=LoadOptions(**kw))
                except Exception as e:
                    # an empty split has its own kind of ValueError since 25 Dec
                    R[f"{s}/{tag}/{split}"] = type(e).__name__.replace("EmptySplit", "ValueError")
                    continue
                k = f"{s}/{tag}/{split}/"
                put(k + "still", fr.still_chunks())
                put(k + "sample", [-1] if fr.sample_rows is None else fr.sample_rows)
                src = F.V2Source(fr, fast=Fast())
                for i in range(0, len(src), 7):
                    x = src.get(i)
                    j = src.row(i)
                    inside = np.arange(8) < int(fr.row_len[j]) - int(fr.frame[j])
                    x["state"], x["actions"] = np.clip(x["state"], -1, 1), np.where(inside[:, None], x["actions"], np.float32(0))
                    for f in ("image", "past_images", "past_valid", "state", "state_dim_mask", "actions", "action_mask", "action_dim_mask", "prev_action"):
                        put(f"{k}{i}/{f}", x[f])
                    c = src.codes_at(i) if inside.all() else None
                    put(f"{k}{i}/codes", [-1] if c is None else c)
                    nm = fr.norm_of[int(fr.ep[j])]
                    put(f"{k}{i}/inverse", nm.action_inverse(x["actions"], fr.state[j]))
        path, info = FI.score_v2_source(s, root)
        import pyarrow.parquet as pq
        for c, v in pq.read_table(path).to_pydict().items():
            put(f"{s}/importance/{c}", v)
        path.unlink()
        os.environ["OPI_V2_SO100_CALIB"] = "off"
        sys.argv = ["filter_v2.py", "--data", root, "--out", out + ".lists", "--sources", s, "--workers", "1"]
        try:
            filter_v2.main()
        except SystemExit as e:
            assert not e.code, e
    for p in sorted(Path(out + ".lists").rglob("*")):
        if p.suffix == ".csv":
            # Two intended changes (26 Dec): the column spike_rule, and the spike's size where the true turn counts now.
            # The decision (keep, reasons) and every other column are compared.
            rows = list(csv.DictReader(p.read_text().splitlines()))
            for r in rows:
                r.pop("spike_rule", None)
                if p.stem in ("droid", "bc_z"):
                    r.pop("max_spike_sd")
            R["lists/" + p.name] = json.dumps(rows)
    assert any(k.startswith("lists/") for k in R)
json.dump(R, open(out, "w"))
'''


def test_single_arm():
    from test_v2_fixes import filter_stores, steps_store
    tmp = Path(tempfile.mkdtemp(prefix="opi-before-"))
    got = subprocess.run(["git", "-C", str(REPO), "archive", BEFORE, "stages/06-v2-data", "stages/00-set-the-table/data"],
                         capture_output=True)
    if got.returncode:
        print(f"  skipped: commit {BEFORE} is not in this checkout", flush=True)
        return
    (tmp / "old").mkdir()
    subprocess.run(["tar", "-x", "-C", str(tmp / "old")], input=got.stdout, check=True)
    (tmp / "dump.py").write_text(DUMP)
    extra = Path(tempfile.mkdtemp(prefix="opi-arms-"))
    rng = np.random.default_rng(0)

    def noisy(robot, **kw):
        n = 60
        S = np.c_[np.cumsum(rng.normal(0, 0.01, (n, 3)), 0), rng.normal(0, 0.5, (n, 3)), np.clip(rng.normal(0.5, 0.4, n), 0, 1)]
        return episode(n, S, np.c_[rng.normal(0, 0.02, (n, 6)), (S[:, 6] > 0.5)], robot=robot, **kw)
    for s, robot in (("droid", "franka"), ("fractal", "google_robot"), ("bc_z", "google_robot"), ("taco_play", "franka")):
        make_store(extra, s, [noisy(robot, split="val" if i == 5 else "train") for i in range(6)])
    n_keys = 0
    for root in (extra, calib_store(), filter_stores()[0], steps_store()):
        res = []
        for name, code in (("old", tmp / "old"), ("new", REPO)):
            out = tmp / f"{name}.json"
            r = subprocess.run([sys.executable, str(tmp / "dump.py"), str(code), str(root), str(out)], capture_output=True, text=True,
                               env={**os.environ, "PYTHONHASHSEED": "0"})     # stats_v2 pools its keys in set order
            assert r.returncode == 0, r.stderr[-2000:]
            res.append(json.load(open(out)))
            subprocess.run(["rm", "-rf", f"{out}.lists"])
        assert res[0].keys() == res[1].keys()
        diff = [k for k in res[0] if res[0][k] != res[1][k]]
        assert not diff, [(k, res[0][k][:3000], res[1][k][:3000]) for k in diff[:3]]
        n_keys += len(res[0])
    print(f"  one-arm robots: {n_keys} outputs identical to {BEFORE}'s", flush=True)
    assert n_keys > 1000


def main():
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and (only is None or only in n)]
    failed = 0
    for n, f in tests:
        t = time.time()
        try:
            f()
            print(f"PASS  {n}  ({time.time() - t:.1f} s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {n}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - failed} of {len(tests)} passed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
