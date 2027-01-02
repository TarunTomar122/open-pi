# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
#   "h5py==3.16.0",
#   "av==19.1.0",
#   "huggingface_hub>=0.34",
#   "pytest",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Tests of so100_v4 (SO-100/101 sets of new owners, each from its own repository) and so101_sim (our simulated demonstrations): what is accepted, each
episode's own text, the units by the servo's step, the cameras by their still pixels, copies of test recordings, the packer from download to one store,
the loader, the filter lists and train.py on the result, and that every other run keeps its mix cache and its mix. Made-up arms, pictures and LeRobot
folders on the CPU; nothing is downloaded.

  uv run tests/test_so100_v4_data.py

"Before" is the code of $OPI_V4_REF (default REF), the commit without these sources.
"""
import argparse
import csv
import io
import json
import os

import subprocess
import sys
import tarfile
import types
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
HERE, V2 = REPO / "stages" / "02-base-vla", REPO / "stages" / "06-v2-data"
sys.path[:0] = [str(HERE), str(V2), str(REPO / "stages" / "00-set-the-table" / "data")]
import build_manifest as M  # noqa: E402
import data_quality as DQ  # noqa: E402
import filter_v2  # noqa: E402
import mix_cache as MC  # noqa: E402
import pack_v2  # noqa: E402
import pack_wrist  # noqa: E402
import smoke_data  # noqa: E402
import so100_calib as K  # noqa: E402
import so100_leaks as L  # noqa: E402
import so100_units as U  # noqa: E402
import so100_v4_pack as P  # noqa: E402
import so100_views as VW  # noqa: E402
import sources as S  # noqa: E402
import stats_v2  # noqa: E402
import test_v2 as T2  # noqa: E402
import test_v2_fixes as TF  # noqa: E402
import train as T  # noqa: E402
import v2_frames as F  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_V4_REF", "ab3d47e")
OLD_STEP, NEW_STEP = 360 / 4096, 360 / 4095
RANGES = np.array([2662, 2346, 2211, 2437, 4095])            # servo positions in each joint's range, a common arm's
REV = "0123456789abcdef0123456789abcdef01234567"
SCENE, WRIST = "observation.images.front", "observation.images.wrist"


@fixture(autouse=True)
def plain_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("OPI_V2_") and k != "OPI_V2_REASON_PASSES" or k in (S.V4_DIR, "HF_HUB_CACHE"):
            monkeypatch.delenv(k)


# ---------- a made-up arm, its cameras and its LeRobot folder ----------
def arm(seed, n=150, unit="degrees", step=NEW_STEP, size=0.95):
    """(state, action) [n, 6] float32 of an arm in the newer calibration, read by servos: whole steps, in degrees (never past 100 at size 0.95) or percent."""
    X = []
    for x in TF.arm_rows("new", seed, n, alike=0.95):
        deg = x[:, :5] * size
        deg[:, 4] *= 5
        deg += np.random.default_rng((seed, 7)).normal(0, 0.15, 5)
        ticks = np.round(deg / OLD_STEP)
        q = ticks * step if unit == "degrees" else np.clip(ticks * 200 / RANGES, -100, 100)
        X.append(np.c_[q, x[:, 6]].astype(np.float32))
    return X[0], X[1]


_TEX = np.asarray(Image.fromarray(np.random.default_rng(3).integers(0, 256, (40, 40, 3), np.uint8)).resize((640, 640), Image.Resampling.BICUBIC))


def pictures(state, seed, side=96):
    """(scene, wrist) pictures of the rows: a room that stands still around a moving arm, and a table that moves under the gripper."""
    scene, wrist = [], []
    room = _TEX[seed % 50:seed % 50 + side, 300:300 + side]
    for s in state:
        a = room.copy()
        x, y = int(np.clip(side / 2 + s[0], 0, side - 14)), int(np.clip(side / 2 + s[1] / 3, 0, side - 14))
        a[y:y + 14, x:x + 14] = (230, 120, 20)
        scene.append(a)
        u, v = int(250 + 2.5 * s[0]), int(300 + 2.5 * s[1])
        wrist.append(_TEX[v:v + side, u:u + side].copy())
    return scene, wrist


def film(path, frames, fps):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=Fraction(int(fps)), options=dict(crf="16", g="10"))
        s.width, s.height, s.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        for im in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(im), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def lerobot(root, arms, texts, version="v3.0", robot="so_follower", fps=30, cameras=(SCENE, WRIST), licence="mit", files=1, swap=False, looks=None, **info):
    """A LeRobot folder of the episodes `arms` [(state, action)], episode k doing texts[k]; v3.0 with all of them in `files` shared files. swap: the two
    camera names exchanged."""
    vec = lambda X: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(X, np.float32).reshape(-1)), 6)
    names = list(dict.fromkeys(texts))[::-1]                    # task numbers in another order than the episodes
    tables, pics, at = [], [], 0
    for k, (s, a) in enumerate(arms):
        n = len(s)
        tables.append(pa.table({"observation.state": vec(s), "action": vec(a), "timestamp": pa.array(np.arange(n) / fps, pa.float32()), "frame_index": np.arange(n),
                                "episode_index": np.full(n, k), "index": np.arange(at, at + n), "task_index": np.full(n, names.index(texts[k]))}))
        pics.append(pictures(s, (looks or 0) + k)[::-1 if swap else 1])
        at += n
    f = {"observation.state": dict(dtype="float32", shape=[6], names=["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"])}
    f["action"] = f["observation.state"]
    f.update({c: dict(dtype="video", shape=[96, 96, 3]) for c in cameras})
    v3 = version == "v3.0"
    meta = dict(codebase_version=version, robot_type=robot, fps=fps, total_episodes=len(arms), total_frames=at, features=f, chunks_size=1000,
                data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet" if v3 else "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if v3
                else "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4", **info)
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(meta))
    if not v3:
        (root / "meta" / "tasks.jsonl").write_text("".join(json.dumps(dict(task_index=i, task=t)) + "\n" for i, t in enumerate(names)))
        (root / "meta" / "episodes.jsonl").write_text("".join(json.dumps(dict(episode_index=k, tasks=[texts[k]], length=len(s))) + "\n" for k, (s, _) in enumerate(arms)))
        for k, t in enumerate(tables):
            p = root / meta["data_path"].format(episode_chunk=0, episode_index=k)
            p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, p)
            for c, im in zip((SCENE, WRIST), pics[k]):
                film(root / meta["video_path"].format(episode_chunk=0, video_key=c, episode_index=k), im, fps)
        return root
    pq.write_table(pa.table({"task_index": pa.array(range(len(names)), pa.int64()), "__index_level_0__": names}), root / "meta" / "tasks.parquet")      # as pandas writes it
    eps, start = [], 0
    for j, part in enumerate(np.array_split(np.arange(len(arms)), files)):
        p = root / meta["data_path"].format(chunk_index=0, file_index=j)
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables([tables[k] for k in part]), p)
        t0, clips = 0, {c: [] for c in (SCENE, WRIST)}
        for k in part.tolist():
            n = len(arms[k][0])
            e = {"episode_index": k, "tasks": [texts[k]], "length": n, "data/chunk_index": 0, "data/file_index": j, "dataset_from_index": start, "dataset_to_index": start + n}
            for c, im in zip((SCENE, WRIST), pics[k]):
                e.update({f"videos/{c}/chunk_index": 0, f"videos/{c}/file_index": j, f"videos/{c}/from_timestamp": t0 / fps, f"videos/{c}/to_timestamp": (t0 + n) / fps})
                clips[c] += im
            eps.append(e)
            start, t0 = start + n, t0 + n
        for c in clips:
            film(root / meta["video_path"].format(video_key=c, chunk_index=0, file_index=j), clips[c], fps)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(eps), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    return root


def candidates(path, rows):
    """A candidate file of (set, role) or (set, role, licence)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("set revision robot codebase fps episodes frames hours cameras licence role".split())
        for name, role, *lic in rows:
            w.writerow([name, REV, "so_follower", "v3.0", 30, 50, 9000, 0.1, "front wrist", *(lic or ["mit"]), role])
    return path


TEXTS = ["Put the red cube in the bowl.", "Stack the blue cup on the plate.", "Push the green block to the left."]
WORLD = {"ann/so101_cubes": "train", "bob/pick_things": "train", "carl/so100_old": "train", "dora/so101_copy": "train", "eve/so101_swapped": "train",
         "fay/so101_filtered": "train", "gus/so101_nolicence": "train", "hal/so101_reupload": "train", "ivy/so101_bin": "train", "tess/so101_heldout": "holdout"}


@fixture(scope="module")
def world(tmp_path_factory):
    """Ten sets of ten owners on disk, each with one thing to find, and the sets of the 30 unseen owners. ann: v3.0, 60 short episodes in two files, degrees under 100;
    bob: percent; carl: v2.1; dora: a held-out recording, cut at another frame; hal: ann's first two episodes again and three of its own."""
    d = tmp_path_factory.mktemp("world")
    hub, r = d / "hub", lambda k, n: [arm(1000 * k + j) for j in range(n)]
    three = lambda n: [TEXTS[k % 3] for k in range(n)]
    lerobot(hub / "ann/so101_cubes", [arm(1000 + j, 60) for j in range(60)], [f"Move object number {k} to the tray." for k in range(60)], files=2)
    lerobot(hub / "bob/pick_things", [arm(2000 + j, unit="percent") for j in range(6)], three(6))
    lerobot(hub / "carl/so100_old", [arm(3000 + j, step=OLD_STEP) for j in range(6)], three(6), version="v2.1", robot="so100")
    test = [arm(9000 + j) for j in range(6)]
    lerobot(hub / "tess/so101_heldout", test, three(6))
    lerobot(hub / "dora/so101_copy", [*r(4, 4), tuple(x[7:] for x in test[3])], three(5), looks=40)
    lerobot(hub / "eve/so101_swapped", r(5, 5), three(5), swap=True)
    lerobot(hub / "fay/so101_filtered", [tuple(x + np.random.default_rng(j).normal(0, 0.03, x.shape).astype(np.float32) for x in arm(6000 + j)) for j in range(5)], three(5))
    lerobot(hub / "gus/so101_nolicence", r(7, 2), three(2))
    lerobot(hub / "hal/so101_reupload", [arm(1000, 60), arm(1001, 60), *r(8, 4)], ["Pick up the thing and drop it."] * 5 + ["test"], looks=80)
    lerobot(hub / "ivy/so101_bin", r(10, 6), three(6))
    for k, o in enumerate(sorted(S.UNSEEN_OWNERS)):
        lerobot_tables(hub / o / "so100_test", [arm(20_000 + 10 * k + j, 60) for j in range(2)])
    c = candidates(d / "candidates.csv", [(s, role, "cc-by-nc-4.0") if "nolicence" in s else (s, role) for s, role in WORLD.items()])
    return types.SimpleNamespace(dir=d, hub=hub, csv=c)


def lerobot_tables(root, arms):
    """Only what the fingerprints read: info.json and the tables."""
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text("{}")
    pq.write_table(pa.table({"observation.state": [x.tolist() for s, _ in arms for x in s], "episode_index": [k for k, (s, _) in enumerate(arms) for _ in s]}),
                   root / "data/chunk-000/file-000.parquet")


def cli(world, out, *flags):
    b = io.StringIO()
    with redirect_stdout(b):
        P.main(["--candidates", str(world.csv), "--out-root", str(out), "--local", str(world.hub), "--workers", "1", *map(str, flags)])
    return b.getvalue()


@fixture(scope="module")
def packed(world, tmp_path_factory):
    """The whole way: fingerprints, two jobs of an array, the contact sheet, the merge."""
    out = tmp_path_factory.mktemp("packed")
    data = out / "data"
    log = [cli(world, out, "--fingerprints")]
    log += [cli(world, out, "--shard-idx", k, "--num-shards", 2) for k in (1, 0)]
    log += [cli(world, out, "--sheet", 60), cli(world, out, "--merge", "--store", data / "datasets/v2/so100_v4")]
    os.environ.pop(S.V4_DIR, None)
    return types.SimpleNamespace(out=out, data=data, root=data / "datasets/v2", store=data / "datasets/v2/so100_v4", log=log,
                                 status={s["set"]: s for s in (json.loads(p.read_text()) for p in sorted((out / "status").glob("*.json")))})


# ---------- 1. which sets ----------
def test_candidates(tmp_path):
    """Roles, and no test owner gets through: not a held-out one, not one of the 30, whatever the file calls it. A file that contradicts itself is refused."""
    f = candidates(tmp_path / "c.csv", [("Ann/one", "train"), ("Tess/a", "holdout"), ("Tom/a", "heldout_test"), ("KIMZ1/so101_new", "train"), ("bob/x", "train")])
    rows = S.v4_candidates(f)
    assert [r["role"] for r in rows] == ["train", "heldout_test", "heldout_test", "train", "train"] and [r["at"] for r in rows] == [0, 1, 2, 3, 4]
    assert [r["set"] for r in S.v4_train_rows(rows)] == ["Ann/one", "bob/x"]
    assert len(S.UNSEEN_OWNERS) == 30 and S.v4_test_owners(rows) == S.UNSEEN_OWNERS | {"tess", "tom"}
    for bad, why in (([("ann/a", "train"), ("Ann/b", "holdout")], "not both"), ([("ann/a", "train"), ("ann/A", "train")], "twice"), ([("ann/a", "maybe")], "maybe"),
                     ([("ann/../x", "train")], "no <owner>/<set>")):
        with pytest.raises(SystemExit, match=why):
            S.v4_candidates(candidates(tmp_path / "bad.csv", bad))
    (tmp_path / "rev.csv").write_text(f.read_text().replace(REV, "main"))
    with pytest.raises(SystemExit, match="revision"):
        S.v4_candidates(tmp_path / "rev.csv")


def test_robot_names_and_rules():
    """so_follower and v3.0 for so100_v4 alone; the tag from the type or the set's name; the joints' order, the rate and the licence."""
    tag = lambda robot, name: S.tag_of("so100_v4", S.v4_robot(robot, name), True)
    assert [tag(*x) for x in (("so_follower", "a/so101_x"), ("so_follower", "a/SO-101-x"), ("so_follower", "a/pick"), ("so-101", "a/pick"), ("SO101_Follower", "a/p"),
                              ("so100", "so101fan/pick"))] == ["so101", "so101", "so100", "so101", "so101", "so100"]
    assert S.tag_of("so101_sim") == S.tag_of("so101_sim", split=True) == "so101"
    f = lambda names=None: dict(shape=[6], names=names)
    info = dict(robot_type="so_follower", codebase_version="v3.0", fps=30, features={"observation.state": f(), "action": f()})
    assert M.v4_problems(info, "mit") == [] == M.v4_problems({**info, "robot_type": "SO101_Follower", "codebase_version": "v2.0", "fps": 10.0}, "apache-2.0")
    assert "so_follower" not in M.SO_ROBOTS
    joints = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
    for change, lic, why in ((dict(robot_type="koch"), "mit", "robot koch"), (dict(codebase_version="v1.6"), "mit", "format v1.6"), (dict(fps=24), "mit", "24 fps"), ({}, "", "licence"),
                             ({}, "cc-by-nc-4.0", "not permissive"), (dict(features={"observation.state": dict(shape=[12]), "action": f()}), "mit", "not 6"),
                             (dict(features={"observation.state": f(joints[::-1]), "action": f(joints)}), "mit", "another order")):
        assert why in "; ".join(M.v4_problems({**info, **change}, lic)), why
    assert M.v4_problems({**info, "features": {"observation.state": f(dict(motors=joints)), "action": f([f"motor_{k}" for k in range(6)])}}, "mit") == []
    cams = lambda *n: M.v4_cameras(dict(features={f"observation.images.{x}": dict(dtype="video") for x in n}))
    short = lambda x: tuple(k and k.split(".")[-1] for k in x)
    assert short(cams("wrist", "front")) == ("front", "wrist") and short(cams("handeye", "fixed")) == ("fixed", "handeye")
    assert short(cams("top", "side", "arm_cam", "wrist_left")) == ("side", "wrist_left") and short(cams("front", "top")) == ("front", None)
    assert short(cams("front_depth", "top", "gripper")) == ("top", "gripper")


# ---------- 2. v3.0: each episode's own text, and no more than 40 of a set ----------
def test_every_episode_has_its_own_text(world, packed):
    """60 episodes in two shared files, each with a text of its own: the packed store has the first 40 and each one's own. (The code before gave all of a
    file the text of its first row.)"""
    et = [e for e in pq.read_table(packed.store / "meta/episodes.parquet").to_pylist() if e["set"] == "ann/so101_cubes"]
    assert [e["src_episode"] for e in et] == list(range(40)) and packed.status["ann/so101_cubes"]["texts"] == 40
    assert all(e["instruction"].lower().startswith(f"move object number {e['src_episode']} to the tray") for e in et), [e["instruction"] for e in et][:4]
    assert {e["tag"] for e in et} == {"so101"}


def test_pack_v2_by_itself(world, tmp_path, monkeypatch):
    """pack_v2.py and pack_wrist.py --source so100_v4 with the packer's lists: the same texts, the cap, and the two cameras of the manifest."""
    lists = tmp_path / "lists"
    rows = [dict(source="so100_v4", set=s, robot="so101_follower", main_camera=SCENE, keep="yes") for s in ("ann/so101_cubes", "carl/so100_old")]
    P.write_csv(lists / "so100_v4_manifest.csv", M.V4_MANIFEST, rows)
    P.write_csv(lists / "so100_v4_wrist.csv", ("source", "set", "camera", "view"), [dict(source="so100_v4", set=r["set"], camera=WRIST, view="wrist") for r in rows])
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/so100_v4").symlink_to(world.hub)
    src = S.SOURCES["so100_v4"]
    assert pack_v2.list_units(src, tmp_path / "raw", 3) == [] and S.set_camera(src, "ann/so101_cubes") == src.camera       # no list named: no set
    monkeypatch.setenv(S.V4_DIR, str(lists))
    with pytest.raises(SystemExit, match="max-episodes 40"):
        pack_v2.list_units(src, tmp_path / "raw", None)
    units = pack_v2.list_units(src, tmp_path / "raw", 40)
    ann = [u for u in units if u["set"].startswith("ann")]
    assert len(ann) == 40 and len(units) == 46 and len({u["instructions"][0] for u in ann}) == 40 and all(f"number {u['src_episode']} " in u["instructions"][0] for u in ann)
    with redirect_stdout(io.StringIO()):
        plan = pack_v2.make_plan(src, tmp_path / "raw", tmp_path / "v2/so100_v4", 3)
        pack_v2.pack_shard(src, tmp_path / "v2/so100_v4", 0, plan["shards"][0], 1)
        pack_v2.finalize(src, tmp_path / "v2/so100_v4", plan)
        jobs = pack_wrist.episode_jobs("so100_v4", tmp_path / "v2/so100_v4", tmp_path / "raw")
        rep = pack_wrist.pack_shard("so100_v4", tmp_path / "v2/so100_v4", 0, jobs, 1)
    assert rep["with_wrist"] == rep["rows"] > 0


# ---------- 3. units ----------
def grid(kind, seed, n=300, eps=6, amp=70):
    """States on one of the grids, never past 100; old and new: both degree steps, the second with half-step offsets."""
    rng = np.random.default_rng(seed)
    R, out = np.r_[rng.integers(1700, 2250, 2), rng.integers(2300, 3000, 2), 4095], []
    for _ in range(eps):
        t = np.linspace(0, 1, n)[:, None]
        deg = amp * rng.uniform(0.3, 1, 5) * np.sin(2 * np.pi * (t * rng.uniform(0.5, 2, 5) + rng.uniform(0, 1, 5)))
        k = np.round(deg / OLD_STEP + rng.normal(0, 1, (n, 5)))
        out.append(dict(old=k * OLD_STEP, new=(k + 0.5) * NEW_STEP, percent=k * 200 / R)[kind].astype(np.float32))
    return np.concatenate(out), np.repeat(np.arange(eps), n)


def test_units_by_the_servo_step():
    """240 sets that all stay under 100: degrees of both calibrations and percent, every one told right, and the trap by name: the old rule reads the sets in
    degrees as percent, which makes their wrist roll 1.8 times too large."""
    for kind, want in (("old", "degrees"), ("new", "degrees"), ("percent", "percent")):
        for seed in range(80):
            X, ep = grid(kind, seed)
            got, why = U.units(X, ep)
            assert np.abs(X).max() < 100 and got == want, (kind, seed, why)
    assert F.SO100_DEGREES[4] == 1.8
    X, ep = grid("new", 1)
    rng = np.random.default_rng(0)
    for name, Y in dict(filtered=X + rng.normal(0, 0.03, X.shape), rounded=np.round(X, 1), radians=np.radians(X), positions=np.round(X / NEW_STEP) + 2048, still=X * 0 + 3, empty=X[:0],
                        broken=np.where(np.arange(len(X))[:, None] == 5, np.nan, X), simulated=(X + rng.normal(0, 0.03, X.shape)) * 1.9).items():
        assert U.units(Y, ep[:len(Y)])[0] == "unsure", name
    mixed = X.copy()
    mixed[:, 2:] = grid("percent", 1)[0][:, 2:]
    assert U.units(mixed, ep)[0] == "unsure"                                    # two joints one way, three the other
    assert U.units(X * 1.9, ep)[0] == "unsure"                                   # past 100 on no servo's step
    Y = np.round(grid("new", 2, amp=150)[0] / NEW_STEP) * NEW_STEP
    assert np.abs(Y).max() > 100.5 and U.units(Y, ep)[0] == "degrees"
    shifted = X + ep[:, None] * 0.031                                           # calibrated again between episodes
    assert U.units(shifted, ep)[0] == "degrees"


def test_real_steps():
    """Steps measured on real sets on 1 January 2027: degrees at 0.087912 and 0.087891; a percent joint comes as near as 0.0871."""
    assert all(min(abs(s - d) for d in U.DEGREE_STEPS) < U.SAME for s in (0.087912, 0.087891))
    for steps in ((0.078555, 0.083963, 0.090868, 0.085288, 0.089166), (0.079936, 0.083438, 0.086957, 0.086468, 0.050403), (0.082816, 0.085616, 0.091491, 0.097656, 0.04884)):
        assert all(min(abs(s - d) for d in U.DEGREE_STEPS) > 10 * U.SAME for s in steps)


def test_the_trap_end_to_end(packed):
    """From the uploader's rows to the scale of the targets: a set in degrees that never passes 100 (ann) moves by its degrees, one in percent (bob) by the
    degrees of its percent. The old rule would have called both percent."""
    assert {s: x["units"] for s, x in packed.status.items() if x["result"] == "packed"} == {
        "ann/so101_cubes": "degrees", "bob/pick_things": "percent", "carl/so100_old": "degrees", "hal/so101_reupload": "degrees", "ivy/so101_bin": "degrees"}
    with redirect_stdout(io.StringIO()):
        _, sets = K.decide(K.measure(K.set_rows(packed.store)))
    calib = packed.out / "calib.json"
    calib.write_text(json.dumps(K.document(1, sets)))
    stats = json.loads((packed.store / "meta/stats.json").read_text())
    ann, bob = "so100_v4/ann/so101_cubes", "so100_v4/bob/pick_things"
    assert sets[ann]["verdict"] == sets[bob]["verdict"] == "flip"
    d, eps = pq.read_table(packed.store / "data/shard-0000.parquet"), {e["episode"] for e in pq.read_table(packed.store / "meta/episodes.parquet").to_pylist() if e["set"] == "ann/so101_cubes"}
    assert max(max(map(abs, x[:5])) for x, e in zip(d["state"].to_pylist(), d["episode"].to_pylist()) if e in eps) < 100
    assert F.so100_percent(str(calib), "so100_v4", bob, stats) and not F.so100_percent(str(calib), "so100_v4", ann, stats)
    scale = F.so100_relative_scales("58,98.2,94.1,67.9,61.5", packed.store, stats, [ann, bob], str(calib))
    assert np.allclose(scale[ann][1], [58, 98.2, 94.1, 67.9, 61.5]) and np.allclose(scale[bob][1], scale[ann][1] / F.SO100_DEGREES)
    old = K.decide(K.measure({k: {x: v for x, v in r.items() if x != "units"} for k, r in K.set_rows(packed.store).items()}))[1]        # the rule of the other stores
    calib.write_text(json.dumps(K.document(1, old)))
    os.utime(calib, ns=(1, 1))
    assert old[ann]["units"] == "unknown" and F.so100_percent(str(calib), "so100_v4", ann, stats)
    (packed.out / "calib.json").unlink()


def test_units_without_the_packers_file(packed, tmp_path):
    """A store that lost meta/so100_units.json: the packed 5 Hz rows say the same. An unsure one is left out by the verdict."""
    import shutil
    d = tmp_path / "so100_v4"
    shutil.copytree(packed.store, d, ignore=shutil.ignore_patterns("*.tar"))
    was = {k: v["units"] for k, v in K.measure(K.set_rows(d)).items()}
    (d / "meta" / K.UNITS_FILE).unlink()
    now = {k: v["units"] for k, v in K.measure(K.set_rows(d)).items()}
    assert set(was.values()) == {"degrees", "percent"} and all(now[k] in (was[k], "unsure") for k in was) and sum(now[k] == was[k] for k in was) >= 3, now
    v = K.measure(K.set_rows(d))["so100_v4/ann/so101_cubes"]
    assert K.decide(dict(a=dict(v, units="unsure")))[1]["a"]["verdict"] == "unsure"


def test_old_verdicts_stay(before, tmp_path):
    """so100_calib.py on the other stores, by the code before and this one: the same file, byte for byte."""
    percent = lambda s, a: tuple(np.c_[x[:, :5] / F.SO100_DEGREES, x[:, 5:]] for x in (s, a))
    arms = lambda kind, how=lambda *x: x, **kw: [TF.episode(120, *how(*TF.arm_rows(kind, j, alike=0.95)), **kw) for j in range(4)]
    for name in ("so100_v1", "so100_v2", "so100_v3"):
        TF.make_store(tmp_path, name, arms("old", set_name="a/old") + arms("new", percent, set_name="c/new") + arms("new", set_name="d/degrees") + arms("both", set_name="e/both")
                      + arms("radians", set_name="f/radians"))
    files = []
    for k, stages in enumerate((before, REPO / "stages")):
        files.append(tmp_path / f"{k}.json")
        subprocess.run([sys.executable, str(stages / "06-v2-data/so100_calib.py"), "--data", str(tmp_path), "--out", str(files[-1])], check=True, capture_output=True)
    assert files[0].read_bytes() == files[1].read_bytes() and {v["verdict"] for v in json.loads(files[0].read_text())["sets"].values()} == {"keep", "flip", "bad"}
    assert K.load_percent(files[1]) == {f"so100_v{k}/{s}" for k in (1, 2, 3) for s in ("c/new", "d/degrees")}


# ---------- 4. cameras ----------
def test_still_pixels():
    """A camera in the room is still and one on the gripper is not; exchanged, alike, moving and unreadable cameras are named."""
    st = np.concatenate([arm(50 + k, 40)[0] for k in range(3)])
    ep = np.repeat(np.arange(3), 40)
    scene, wrist = pictures(st, 5)
    at = VW.moving_pairs(st, ep)
    assert len(at) >= VW.MIN_PAIRS and (ep[at] == ep[at + VW.LAG]).all()
    a, b = (VW.still_share(lambda r, c=c: c[r], at) for c in (scene, wrist))
    assert a > 0.8 and b < 0.4 and VW.verdict(a, b) == "ok" and VW.verdict(b, a).startswith("cameras swapped")
    assert VW.verdict(a, a).startswith("cameras alike") and VW.verdict(0.82, 0.94).startswith("no gripper camera") and VW.verdict(0.35, 0.1).startswith("scene camera moves") and VW.verdict(None, b).startswith("cameras not checked")
    # a room camera named "wrist": still, but 0.10 less still than a wide room view; real wrist views stayed under 0.66 in 44 sets
    assert all(VW.verdict(s_, w_).startswith("no gripper camera: the wrist view stands still") for s_, w_ in ((0.95, 0.84), (0.90, 0.79), (0.85, 0.70)))
    assert VW.verdict(0.93, 0.66) == "ok" and VW.verdict(0.82, 0.26) == "ok"
    light = [np.clip(im.astype(int) + 20 * (k % 2), 0, 255).astype(np.uint8) for k, im in enumerate(scene)]
    assert VW.still_share(lambda r: light[r], at) > 0.7                         # a change of exposure is no motion
    assert VW.still_share(lambda r: None, at) is None and len(VW.moving_pairs(st * 0, ep)) == 0 and len(VW.moving_pairs(st[:1], ep[:1])) == 0


def test_cameras_in_the_packer(packed):
    s = packed.status
    assert s["eve/so101_swapped"]["result"] == "left out" and s["eve/so101_swapped"]["why"].startswith("cameras swapped")
    assert not (packed.out / "parts/eve__so101_swapped").exists()
    for x in s.values():
        if x["result"] == "packed":
            assert x["still_scene"] - x["still_wrist"] >= VW.MARGIN and x["rows_with_wrist"] == x["rows"] and (x["scene"], x["wrist"]) == (SCENE, WRIST)
    wrist = {r["set"] for r in csv.DictReader(open(packed.out / "lists/so100_v4_wrist.csv"))}
    assert wrist == {k for k, x in s.items() if x["result"] == "packed"}


def test_contact_sheet(packed):
    """One picture of each camera of every set that got that far, also of the one left out for its cameras, whose bar is red."""
    im = np.asarray(Image.open(packed.out / "contact_sheet.jpg").convert("RGB")).astype(int)
    assert "contact sheet of 6 sets" in packed.log[3] and im.shape[1] > 4 * 2 * VW.CELL
    red, green = (im[..., 0] > 170) & (im[..., 1] < 70) & (im[..., 2] < 70), (im[..., 1] > 110) & (im[..., 0] < 70) & (im[..., 2] < 90)
    row = VW.CELL + 6 + 1
    assert red[row].sum() + red[row + 1].sum() > 200 and green[row].sum() > 400


# ---------- 5. copies ----------
def test_fingerprints():
    """A recording is found again when it is cut, sampled at another frame, or stored at 5 Hz; two recordings of one task are not."""
    a, b = arm(1)[0], arm(2)[0]
    stored = lambda x, first=0: np.c_[x[first::6, :5], np.zeros(len(x[first::6])), x[first::6, 5]]
    index = L.Index()
    index.add("test:x/y/0", L.hashes(a))
    for again in (a, a[9:], a[:90], stored(a), stored(a, 3), a[::-1], a.astype(np.float64) + 1e-5):
        assert [n for n, s in index.copies(L.hashes(again)) if s > 0.9] == ["test:x/y/0"]
    assert index.copies(L.hashes(b)) == [] and index.copies(L.hashes(a[:5])) == [] and index.copies(L.hashes(a + 0.05)) == []
    assert len(L.hashes(np.repeat(a[:3], 50, 0))) == 3
    swapped = a[:, [1, 0, 2, 3, 4, 5]]
    assert index.copies(L.hashes(swapped)) == []                                # each joint has its own place


def test_index_round_trip(tmp_path):
    index = L.Index(owners=["b", "a"])
    for k in range(5):
        index.add(f"{'test' if k % 2 else 'train'}:s/{k}", L.hashes(arm(k, 40 + k)[0]))
    index.save(tmp_path / "i.npz")
    got = L.Index.load(tmp_path / "i.npz")
    assert got.names == index.names and got.owners == ["a", "b"] and all(np.array_equal(x, y) for x, y in zip(got.parts, index.parts))
    assert got.only("test").names == ["test:s/1", "test:s/3"] and got.copies(L.hashes(arm(3, 43)[0]))[0] == ("test:s/3", 1.0)


def test_copy_of_a_test_set_is_left_out(packed):
    """dora has one episode of a held-out owner's, cut by 7 frames, so none of its 5 Hz rows need be the same: the whole set is out before its videos are read."""
    d = packed.status["dora/so101_copy"]
    assert d["result"] == "left out" and "copy of a test recording: episode 4 is test:tess/so101_heldout/3" in d["why"] and "still_scene" not in d
    index = L.Index.load(packed.out / "fingerprints.npz")
    assert set(index.owners) == S.UNSEEN_OWNERS | {"tess"} and len(index) == 66 and "tess/so101_heldout" not in packed.status
    assert set(pq.read_table(packed.store / "meta/episodes.parquet")["set"].to_pylist()).isdisjoint({"dora/so101_copy", "tess/so101_heldout"})


def test_copy_of_another_set_leaves_once(packed):
    """hal uploaded two of ann's episodes again: the merge keeps ann's, and hal's own three. Its sixth has no usable text."""
    et = pq.read_table(packed.store / "meta/episodes.parquet").to_pylist()
    assert [e["src_episode"] for e in et if e["set"] == "hal/so101_reupload"] == [2, 3, 4] and packed.status["hal/so101_reupload"]["episodes_left_out"] == {"label_placeholder": 1}
    assert json.loads((packed.store / "meta/info.json").read_text())["plan_report"]["left_out_as_copies"] == 2


def test_an_index_that_is_not_whole(world, packed, tmp_path):
    """Without an index, or with a test owner missing in it, nothing is packed."""
    with pytest.raises(SystemExit, match="no .*fingerprints.npz"):
        cli(world, tmp_path, "--pilot", 1)
    index = L.Index.load(packed.out / "fingerprints.npz")
    index.owners = [o for o in index.owners if o not in ("tess", "wkal")]
    index.save(tmp_path / "fingerprints.npz")
    with pytest.raises(SystemExit, match="2 test owners: tess, wkal"):
        cli(world, tmp_path, "--pilot", 1)
    assert not (tmp_path / "status").exists()
    assert "0 sets for job 1" in cli(world, tmp_path, "--pilot", 1, "--shard-idx", 1, "--num-shards", 2, "--without-owners", "tess,WKAL")


def test_older_stores_in_the_index(world, packed, tmp_path):
    """--stores: an episode that so100_v3 has already is left out of a new set, the rest of the set stays."""
    full = lambda x: np.c_[x[::6, :5], np.zeros(len(x[::6])), x[::6, 5]]
    TF.make_store(tmp_path / "v2", "so100_v3", [TF.episode(25, *(full(x) for x in arm(10_000 + k)), set_name="z/old") for k in (2, 4)])
    out = tmp_path / "o"
    log = cli(world, out, "--fingerprints", "--stores", tmp_path / "v2")
    assert "so100_v3: 2 episodes" in log and "WARNING so100_v1" in log
    rows = [r for r in S.v4_train_rows(S.v4_candidates(world.csv)) if r["set"] == "ivy/so101_bin"]
    with redirect_stdout(io.StringIO()):
        got = P.one_set(rows[0], P.Local(world.hub), out, L.Index.load(out / "fingerprints.npz"), 40, 1, "x")
    assert got["result"] == "packed" and got["episodes"] == 4 and got["episodes_left_out"] == {"copy of so100_v3": 2}


def test_filter_catches_what_the_packer_did_not(packed, tmp_path):
    """filter_v2.py on a store that holds a test recording under another owner's name (packed some other way): every episode of that set gets the reason, and
    the other stores' lists are the same with and without so100_v4 beside them. Without the test index it stops."""
    import shutil
    root, full = tmp_path / "v2", lambda x: np.c_[x[::6, :5], np.zeros(len(x[::6])), x[::6, 5]]
    ep = lambda seed, name, **kw: TF.episode(25, *(full(x) for x in arm(seed)), set_name=name, **kw)
    TF.make_store(root, "so100_v1", [ep(700, "a/one"), ep(701, "a/one")])
    run = lambda out, *more: subprocess.run([sys.executable, str(V2 / "filter_v2.py"), "--data", str(root), "--out", str(tmp_path / out), "--workers", "1", *more], capture_output=True, text=True,
                                            env={**os.environ, "OPI_V2_SO100_CALIB": "off"})
    assert run("alone").returncode == 0
    TF.make_store(root, "so100_v4", [ep(9003, "thief/so101_x"), ep(702, "thief/so101_x"), ep(700, "honest/so101_y", split="val"), ep(703, "honest/so101_y")])
    p = run("none")
    assert p.returncode and "nobody can say" in p.stderr and not (tmp_path / "none").exists()
    shutil.copy(packed.store / "meta" / L.TEST_INDEX, root / "so100_v4/meta")
    p = run("both")
    assert p.returncode == 0 and "so100_v4: 2 episodes left out, in sets with a copy of a test episode" in p.stdout, p.stderr
    got = [(r["keep"], r["reasons"], r["dup_of"]) for r in csv.DictReader(open(tmp_path / "both/so100_v4.csv"))]
    assert got == [("no", "duplicate", "test:tess/so101_heldout/3")] * 2 + [("no", "duplicate", "so100_v1/0"), ("yes", "", "")]
    assert (tmp_path / "alone/so100_v1.csv").read_bytes() == (tmp_path / "both/so100_v1.csv").read_bytes()


# ---------- 6. the packer ----------
def test_what_is_left_out_and_why(packed):
    s = packed.status
    assert len(s) == 9 and {k for k, x in s.items() if x["result"] == "packed"} == {"ann/so101_cubes", "bob/pick_things", "carl/so100_old", "hal/so101_reupload", "ivy/so101_bin"}
    assert "licence cc-by-nc-4.0 not permissive" in s["gus/so101_nolicence"]["why"] and s["fay/so101_filtered"]["why"].startswith("units unsure")
    man = {r["set"]: r for r in csv.DictReader(open(packed.out / "lists/so100_v4_manifest.csv"))}
    assert set(man) == set(s) and {k for k, r in man.items() if r["keep"] == "yes"} == {k for k, x in s.items() if x["result"] == "packed"}
    assert all(r["revision"] == REV and r["role"] == "train" for r in man.values()) and "4 left out" in packed.log[3]


def test_store_is_whole(packed):
    """The merged store: every row's offsets give the picture of its own part, both tars read with tarfile, episodes unique, and the loader reads it all."""
    et = pq.read_table(packed.store / "meta/episodes.parquet").to_pylist()
    assert len(et) == len({e["episode"] for e in et}) == 40 + 6 + 6 + 3 + 6
    pack_wrist.check(packed.store, [0])
    d, w = (pq.read_table(packed.store / x / "shard-0000.parquet").to_pylist() for x in ("data", "wrist"))
    part = {}
    for e in {e["set"] for e in et}:
        p = packed.out / "parts" / e.replace("/", "__")
        for kind, tar, off, size in (("data", "frames", "jpeg_offset", "jpeg_size"), ("wrist", "wrist", "wrist_offset", "wrist_size")):
            blob = (p / tar / "shard-0000.tar").read_bytes()
            part.update({(kind, r["episode"], r["row"]): blob[r[off]:r[off] + r[size]] for r in pq.read_table(p / kind / "shard-0000.parquet").to_pylist()})
    for kind, rows, tar, off, size in (("data", d, "frames", "jpeg_offset", "jpeg_size"), ("wrist", w, "wrist", "wrist_offset", "wrist_size")):
        blob = (packed.store / tar / "shard-0000.tar").read_bytes()
        assert all(blob[r[off]:r[off] + r[size]] == part[kind, r["episode"], r["row"]] for r in rows)
        with tarfile.open(packed.store / tar / "shard-0000.tar") as t:
            assert len(t.getmembers()) >= len(rows)
    info = json.loads((packed.store / "meta/info.json").read_text())
    assert info["frames"] == len(d) == len(w) and "sim_data" not in info and info["domain"] == "real"
    assert {r["set"] for r in csv.DictReader(open(packed.store / "meta/so100_v4_sets.csv"))} == {e["set"] for e in et}
    with TF.clean_env(**T2.NO_FILTERS), redirect_stdout(io.StringIO()):
        f = F.V2Frames("so100_v4", "train", root=packed.root)
        x = F.V2Source(f, wrist=True).get(0)
    assert x["image"].shape == (256, 256, 3) and x["wrist_image"] is not None and len(f.ep) > 0


def test_many_shards(packed, world, tmp_path, monkeypatch):
    """A small shard size: the parts fall into several shards and every picture is still its own."""
    monkeypatch.setattr(pack_v2, "SHARD_FRAMES", 300)
    store = tmp_path / "so100_v4"
    cli(world, packed.out, "--merge", "--store", store)
    os.environ.pop(S.V4_DIR, None)
    shards = sorted((store / "data").glob("*.parquet"))
    assert len(shards) >= 3 and not store.with_name("so100_v4.tmp").exists()
    pack_wrist.check(store, list(range(len(shards))))
    look = lambda d: {(r["episode"], r["row"]): blob[r["jpeg_offset"]:r["jpeg_offset"] + r["jpeg_size"]] for p in sorted((d / "data").glob("*.parquet"))
                      for blob in [(d / "frames" / f"{p.stem}.tar").read_bytes()] for r in pq.read_table(p).to_pylist()}
    assert look(store) == look(packed.store)
    with pytest.raises(SystemExit, match="exists"):
        cli(world, packed.out, "--merge", "--store", store)


def test_goes_on_where_it_was(world, packed, tmp_path):
    """A second run packs nothing again; another candidate file in the same folder is refused; a merge before the end says what is missing."""
    times = {p: p.stat().st_mtime_ns for p in (packed.out / "status").glob("*.json")}
    assert "packed (" not in cli(world, packed.out) and times == {p: p.stat().st_mtime_ns for p in (packed.out / "status").glob("*.json")}
    other = types.SimpleNamespace(hub=world.hub, csv=candidates(tmp_path / "other.csv", [("zed/so101_z", "train"), ("tess/so101_heldout", "holdout")]))
    with pytest.raises(SystemExit, match="another --out-root"):
        cli(other, packed.out)
    (tmp_path / "fingerprints.npz").write_bytes((packed.out / "fingerprints.npz").read_bytes())
    with pytest.raises(SystemExit, match="9 sets are not done"):
        cli(world, tmp_path, "--merge", "--store", tmp_path / "so100_v4")


def test_pilot_picks_owners(tmp_path):
    rows = S.v4_candidates(candidates(tmp_path / "c.csv", [(f"o{k // 2}/s{k}", "train") for k in range(100)]))
    got = P.pilot_rows(rows, 20)
    assert len(got) == len({r["owner"] for r in got}) == 20 and got[0]["at"] == 0 and got[-1]["at"] == 98 and len(P.pilot_rows(rows, 500)) == 50
    assert sorted(r["at"] for k in range(7) for r in rows[k::7]) == list(range(100))


class FakeHub(P.Hub):
    """The Hub class without the internet: hf_hub_download copies from a folder and writes down what was asked for."""

    def __init__(self, folder, raw, delete, broken=()):
        self.raw, self.delete, self.token, self.source, self.asked, self.broken = raw, delete, None, P.Local(folder), [], set(broken)

    def look(self, r):
        return self.source.look(r)

    def get(self, r, names):
        import shutil
        for n in names:
            if r["set"] in self.broken:
                raise P.NetworkTrouble("the line is down")
            self.asked.append(n)
            to = self.folder(r) / n
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(self.source.folder(r) / n, to)
        return self.folder(r)


def test_downloads_only_what_it_needs(world, packed, tmp_path, monkeypatch):
    """Of a set with two files of 30 episodes and a third camera: 20 episodes need the first file of the two cameras used. --delete-raw takes the set's folder
    away and leaves its neighbour; a set left out for its units never asks for a video; a broken line is tried again."""
    rows = {r["set"]: r for r in S.v4_candidates(world.csv)}
    index = L.Index.load(packed.out / "fingerprints.npz")
    hub = FakeHub(world.hub, tmp_path / "raw", True)
    (world.hub / "ann/so101_cubes/videos/observation.images.top/chunk-000").mkdir(parents=True, exist_ok=True)
    (world.hub / "ann/so101_cubes/videos/observation.images.top/chunk-000/file-000.mp4").write_bytes(b"not needed")
    (tmp_path / "raw/ann/other").mkdir(parents=True)
    with redirect_stdout(io.StringIO()):
        got = P.one_set(rows["ann/so101_cubes"], hub, tmp_path / "o", index, 20, 1, "x")
        assert got["result"] == "packed" and got["episodes"] == 20
        assert sorted(hub.asked) == sorted(["meta/info.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet",
                                            f"videos/{SCENE}/chunk-000/file-000.mp4", f"videos/{WRIST}/chunk-000/file-000.mp4"])
        assert not (tmp_path / "raw/ann/so101_cubes").exists() and (tmp_path / "raw/ann/other").is_dir()
        hub.asked.clear()
        assert P.one_set(rows["fay/so101_filtered"], hub, tmp_path / "o", index, 20, 1, "x")["result"] == "left out" and not [n for n in hub.asked if "videos" in n]
        down = FakeHub(world.hub, tmp_path / "raw2", True, broken=["bob/pick_things"])
        assert P.one_set(rows["bob/pick_things"], down, tmp_path / "o", index, 20, 1, "x")["result"] == "error"
        for trouble in (MemoryError(), P.BrokenProcessPool("a worker was killed")):        # the machine's fault: no verdict on the set
            monkeypatch.setattr(P.pack_v2, "pack_shard", lambda *_, **__: (_ for _ in ()).throw(trouble))
            assert P.one_set(rows["bob/pick_things"], P.Local(world.hub), tmp_path / "o", index, 20, 1, "x")["result"] == "error"
        assert P.read_status(tmp_path / "o", rows["bob/pick_things"])["result"] == "error" and not (tmp_path / "o/parts/bob__pick_things").exists()
    (world.hub / "ann/so101_cubes/videos/observation.images.top/chunk-000/file-000.mp4").unlink()


def test_every_spelling_of_an_owner():
    """The Hub lists the sets of "KimZ1" and none of "kimz1": our lower-case names are looked up. Sets that are no LeRobot ones stay out."""
    sets = [types.SimpleNamespace(id=i, sha=REV, tags=t, siblings=[]) for i, t in (("KimZ1/a", ["LeRobot"]), ("KimZ1/text", []), ("kimz1121/b", ["LeRobot"]), ("wkal/c", ["LeRobot"]))]
    hub = object.__new__(P.Hub)
    hub.api = types.SimpleNamespace(list_datasets=lambda author=None, search=None, full=None: [d for d in sets if (d.id.split("/")[0] == author if author else search in d.id.lower())])
    assert [hub.sets_of(o) for o in ("kimz1", "wkal", "gone")] == [[dict(set="KimZ1/a", revision=REV, owner="kimz1")], [dict(set="wkal/c", revision=REV, owner="wkal")], []]


def test_where_downloads_go(monkeypatch, world, tmp_path):
    """$HF_HUB_CACHE, --raw and neither; the class is made with it and with --delete-raw."""
    made = []
    monkeypatch.setattr(P, "Hub", lambda raw, delete: made.append((raw, delete)) or (_ for _ in ()).throw(KeyboardInterrupt))
    go = lambda *x: pytest.raises(KeyboardInterrupt, P.main, ["--candidates", str(world.csv), "--out-root", str(tmp_path / "o"), "--fingerprints", *x])
    go()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    go("--delete-raw")
    go("--raw", str(tmp_path / "mine"))
    assert made == [(tmp_path / "o/raw", False), (tmp_path / "cache/open-pi-so100-v4", True), (tmp_path / "mine", False)]


def test_no_test_owner_can_be_merged(world, packed, tmp_path):
    """The last check of the merge, should all before it fail."""
    with pytest.raises(SystemExit, match="test owners among the packed sets: ann/so101_cubes"), redirect_stdout(io.StringIO()):
        P.merge(packed.out, S.v4_train_rows(S.v4_candidates(world.csv)), {"ann"}, L.Index(), tmp_path / "so100_v4", P.file_sha(world.csv), False)
    assert not list(tmp_path.iterdir())


# ---------- 7. the simulated source ----------
@fixture(scope="module")
def sim(packed):
    """so101_sim packed by pack_v2.py and pack_wrist.py from a v2.1 folder at 5 fps, beside so100_v4, with text tables, the calibration file and so100_v1."""
    raw = packed.out / "raw"
    lerobot(raw / "so101_sim", [tuple(x[::6] for x in arm(30_000 + k)) for k in range(8)], [TEXTS[k % 3] for k in range(8)], version="v2.1", robot="so101", fps=5)      # as tools/so100_eval/sim_gen.py writes it
    for tool, *flags in (("pack_v2.py", "--raw", raw, "--workers", 1, "--out"), ("stats_v2.py", "--out"), ("pack_wrist.py", "--raw", raw, "--workers", 1, "--data")):
        p = subprocess.run([sys.executable, str(V2 / tool), "--source", "so101_sim", *map(str, flags), str(packed.root)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
    with redirect_stdout(io.StringIO()):
        smoke_data.make_root(packed.data)
        percent = lambda s, a: tuple(np.c_[x[:, :5] / F.SO100_DEGREES, x[:, 5:]] for x in (s, a))
        big = lambda seed: [TF.jpeg(60 + (seed * 31 + r * 7) % 120, 20, 100 * seed + r, size=256) for r in range(60)]
        TF.make_store(packed.root, "so100_v1", [TF.episode(60, *how(*TF.arm_rows(kind, j, 60, alike=0.95)), set_name=name, split="val" if j == 3 else "train", frames=big(j + 10 * i))
                                               for i, (kind, how, name) in enumerate((("old", lambda *x: x, "a/old"), ("new", percent, "c/new"))) for j in range(4)])
        for s in ("so100_v4", "so101_sim"):
            TF.make_text_table(packed.root / s)
        packed.calib = packed.data / "derived/v2-quality/so100_calib.json"
        packed.calib.parent.mkdir(parents=True)
        sets = {}
        for s in ("so100_v1", "so100_v4"):
            sets.update(K.measure(K.set_rows(packed.root / s)))
        packed.calib.write_text(json.dumps(K.document(*K.decide(sets))))
    return packed


SPECIAL = dict(OPI_V2_SOURCES="so100_v1,so100_v4,so101_sim", OPI_V2_MIX="so100_v1=0.3,so100_v4=0.5,so101_sim=0.2", OPI_V2_LABELS="off", OPI_V2_FILTER="off", OPI_V2_TRIM="0",
               OPI_V2_IDLE="0", OPI_V2_SO100_SETS="off", OPI_V2_TAGS="split", OPI_V2_FAST_STEPS="valid", OPI_V2_ACTION_SCALE="symmetric", OPI_V2_SO100_RELATIVE="1",
               OPI_V2_SO100_SCALE="58,98.2,94.1,67.9,61.5")


def mix_of(sim, split="train", fast=None, **env):
    with TF.clean_env(**{k: v for k, v in {**SPECIAL, **env}.items() if v is not None}), redirect_stdout(io.StringIO()):
        return F.build_mix(split, argparse.Namespace(data_root=str(sim.data), wrist=1, reasoning=0, seed=0), fast=fast, root=sim.root, bridge=False)


def test_sim_store(sim):
    info = json.loads((sim.root / "so101_sim/meta/info.json").read_text())
    et = pq.read_table(sim.root / "so101_sim/meta/episodes.parquet").to_pylist()
    assert info["sim_data"] is True and info["domain"] == "sim" and info["redistribute"] is False and info["source_fps"] == [5.0] and len(et) == 8
    assert {(e["tag"], e["step"], e["length"] == e["n_rows"], e["success"]) for e in et} == {("so101", 1, True, True)} and len({e["instruction"] for e in et}) == 3
    with TF.clean_env(**T2.NO_FILTERS), redirect_stdout(io.StringIO()):
        f = F.V2Frames("so101_sim", "train", root=sim.root)
    assert f.no_video
    assert json.loads((sim.root / "so101_sim/meta/wrist.json").read_text())["coverage"] == 1


def test_sim_is_always_in_degrees(sim, tmp_path):
    """Its joints stay under 100 and have no servo step, so its numbers look like percent. They are never taken for it: not with a calibration file that says so, not without
    any file; its wrist roll keeps its scale, the loader turns none of it into degrees, and shoulder_lift is turned over as on the real arms of the newer calibration.
    so100_calib.py, asked for it, measures the same direction."""
    stats = json.loads((sim.root / "so101_sim/meta/stats.json").read_text())
    assert list(stats["keys"]) == ["so101_sim"] and "so101_sim" in S.SO100_IN_DEGREES
    assert max(abs(x) for d in ("state", "action") for q in ("p01", "p99") for x in stats["keys"]["so101_sim"][d][q][:5]) < 100
    p = subprocess.run([sys.executable, str(V2 / "so100_calib.py"), "--data", str(sim.root), "--sources", "so101_sim", "--out", str(tmp_path / "own.json")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    own = json.loads((tmp_path / "own.json").read_text())
    assert (own["sets"]["so101_sim"]["verdict"], own["sets"]["so101_sim"]["slots"], own["sets"]["so101_sim"]["units"]) == ("flip", [1], "degrees") and K.load_percent(tmp_path / "own.json") == set()
    own["sets"]["so101_sim"]["units"] = "percent"
    (tmp_path / "wrong.json").write_text(json.dumps(own))
    for calib in (tmp_path / "own.json", tmp_path / "wrong.json", sim.calib, ""):
        for key in ("so101_sim", "so101_sim/any"):
            assert F.so100_percent(str(calib), "so101_sim", key, stats) is False, calib
        assert np.allclose(F.so100_relative_scales("58,98.2,94.1,67.9,61.5", sim.root / "so101_sim", stats, ["so101_sim"], str(calib))["so101_sim"][1], [58, 98.2, 94.1, 67.9, 61.5])
        got = F.so100_ranges("so101_sim", stats, ["so101_sim"], str(calib), {})["so101_sim"]
        assert got["kind"] == "new" and np.allclose(got["state"], [stats["keys"]["so101_sim"]["state"][q][:5] for q in ("p01", "p99")])
        b = io.StringIO()
        with TF.clean_env(**{**SPECIAL, "OPI_V2_SO100_CALIB": str(calib) or "off"}), redirect_stdout(b):
            f = F.V2Frames("so101_sim", "train", root=sim.root)
        assert "one scale on all 1 sets: 58,98.2,94.1,67.9,61.5 degrees (0 of them turned into degrees" in b.getvalue() and "slots [1] turned over" in b.getvalue()
        assert all(list(n.turn) == [1] and np.allclose(n.rel_m[:5], [58, 98.2, 94.1, 67.9, 61.5]) for n in f.norm_of.values())
    full = json.loads(sim.calib.read_text())                                      # the file over all stores has no entry for it: the turn is Source.turn's and is made once
    assert not [k for k in full["sets"] if k.startswith("so101_sim")]


def test_sim_rows_are_the_folders(sim):
    """Nothing is left out, turned or scaled on the way into the store: its rows are the folder's rows, each episode with its own text."""
    import lerobot_io
    d = lerobot_io.LeRobotSet(sim.out / "raw/so101_sim")
    et = pq.read_table(sim.root / "so101_sim/meta/episodes.parquet").to_pylist()
    t = pq.read_table(sim.root / "so101_sim/data/shard-0000.parquet")
    X, A, ep = np.stack(t["state"].to_pylist()), np.stack(t["action"].to_pylist()), t["episode"].to_numpy()
    for e in et:
        raw = d.table(e["src_episode"], ["observation.state", "action"])
        for got, name in ((X, "observation.state"), (A, "action")):
            assert np.allclose(got[ep == e["episode"]][:, [0, 1, 2, 3, 4, 6]], lerobot_io.column(raw, name), atol=1e-4)
        assert e["instruction"].lower().rstrip(".") == d.episode(e["src_episode"])["tasks"][0].lower().rstrip(".")


def test_only_on_request(sim):
    """Both stores lie there; only a run that names them loads them."""
    assert set(mix_of(sim).sources) == {"so100_v1", "so100_v4", "so101_sim"}
    assert set(mix_of(sim, OPI_V2_SOURCES=None, OPI_V2_MIX="so100_v1=1").sources) == {"so100_v1"}
    assert set(mix_of(sim, OPI_V2_SOURCES=None, OPI_V2_MIX="so100_v1=0.5,so100_v4=0.5,so101_sim=0").sources) == {"so100_v1", "so100_v4"}
    assert set(mix_of(sim, OPI_V2_SOURCES=None, OPI_V2_MIX=None).sources) == {"so100_v1"}
    ask = lambda **env: S.requested(env)
    assert ask() == () == ask(OPI_V2_SOURCES="bridge,so100_v1", OPI_V2_MIX="so100_v4=1") and ask(OPI_V2_SOURCES="so101_sim,so100_v4") == S.ON_REQUEST
    assert ask(OPI_V2_MIX="bridge=1,so101_sim=0.1,so100_v4=0") == ("so101_sim",)


def test_samples(sim):
    """Every sample of both stores has pictures of both cameras, its text and targets in the shared scale; the simulated ones give no future pictures."""
    m = mix_of(sim)
    for name in ("so100_v4", "so101_sim"):
        s = m.sources[name]
        for i in np.linspace(0, len(s) - 1, 12).astype(int).tolist():
            x = s.get(i)
            assert x["image"].shape == x["wrist_image"].shape == (256, 256, 3) and x["instruction"] and np.isfinite(x["actions"]).all() and np.abs(x["actions"]).max() <= 2
    share = {n: float(m.share[n]) for n in m.names}
    assert share == pytest.approx(dict(so100_v1=0.3, so100_v4=0.5, so101_sim=0.2))


# ---------- 8. training ----------
@fixture(scope="module")
def tokenizer(sim, tmp_path_factory):
    """A FAST tokenizer fitted before the new stores came: its record has so100_v1 alone."""
    import fast_refit as R
    d = tmp_path_factory.mktemp("fast")
    m = mix_of(sim, OPI_V2_SOURCES="so100_v1", OPI_V2_MIX="so100_v1=1")
    R.refit(*(R.synthetic_chunks(k, n, j, dict(so100=6, so101=6)) for k, n, j in (("train", 6000, 0), ("val", 600, 1))), d, n_fit=6000, log=lambda *_: None,
            record=json.loads(json.dumps(m.fast_settings())))
    return R.MultiFast(d)


def test_the_old_tokenizer_serves(sim, tokenizer):
    """check_fast_record takes the tokenizer for a mix with the new stores and says so; the codes give the arm's moves back. Another scale, absolute targets, a fit without any
    SO-100 store and another store that was not in the fit are refused as before, and so is a resume with a source more."""
    m = mix_of(sim, fast=tokenizer)
    args = lambda **kw: argparse.Namespace(allow_resume_changes=False, fast_dir="made-up", action_clip=2.0, action_scale="symmetric", **kw)
    a = args()
    got, said = T2._said(T.check_fast_record, a, m, tokenizer)
    assert got is None and "so100_v4, so101_sim came after the tokenizer's fit" in said and set(a.fast_settings["stats"]) == {"so100_v1", "so100_v4", "so101_sim"}
    for name in ("so100_v4", "so101_sim"):
        x = m.sources[name].get(3)
        assert len(x["codes"]) and np.allclose(tokenizer.decode([list(x["codes"])], x["embodiment"])[0], x["actions"][:, x["action_dim_mask"]], atol=0.15), name
    fitted = tokenizer.manifest["fitted_on"]
    fake = lambda **kw: types.SimpleNamespace(manifest=dict(fitted_on={**fitted, **kw}))
    assert "so100_scale" not in fitted or "fitted with 1,2,3,4,5" in str(T2._said(T.check_fast_record, args(), m, fake(so100_scale="1,2,3,4,5"))[0])
    assert "not in the fit: so100_v1, so100_v4, so101_sim" in str(T2._said(T.check_fast_record, args(), m, fake(stats=dict(droid="x")))[0])
    run = m.fast_settings()
    assert DQ.fast_later(fitted, {**run, "so100_relative": False}) == [] and DQ.fast_later(None, run) == [] and DQ.fast_later(fitted, run) == ["so100_v4", "so101_sim"]
    more = types.SimpleNamespace(fast_settings=lambda: dict(run, stats={**run["stats"], "droid": "y"}))
    assert "not in the fit: droid" in str(T2._said(T.check_fast_record, args(), more, tokenizer)[0])
    was = json.loads(json.dumps(dict(fast_settings=dict(run, stats={"so100_v1": run["stats"]["so100_v1"]}), fast_files=a.fast_files)))
    assert "other FAST settings" in str(T2._said(T.check_fast_record, args(), m, tokenizer, was)[0])


def test_owner_power(sim):
    """--so100-owner-power counts so100_v4's owners: ann has most of the rows and gets less than her share."""
    assert DQ.COMMUNITY == ("so100_v1", "so100_v2", "so100_v3", "so100_v4")
    m = mix_of(sim)
    out, lines = DQ.rebuilt(m, power=0.5)
    _, got = DQ.owner_weights(m.sources["so100_v4"], 0.5)
    part = lambda d, o: d[o] / sum(d.values())
    assert got["owners"] == 5 and part(got["draws"], "ann") < part(got["rows"], "ann") and part(got["draws"], "hal") > part(got["rows"], "hal")
    assert "so100_v4" in out.row_weights and "so101_sim" not in out.row_weights and any("so100_v4" in x for x in lines)


SPECIALIST = ["--stage", "2b", "--recipe", "v2", "--v2-data", "v2_frames:source", "--no-video", "--jepa-future", "1", "--jepa-action-warm-steps", "1", "--jepa-lm-warmup", "1",
              "--jepa-lm-queries", "0.1", "--jepa-joint", "0.5", "--so100-owner-power", "0.5", "--so100-mirror", "0.5"]


def test_marked_as_simulated(monkeypatch):
    """sim_data when so101_sim is asked for by either variable, and then private; not otherwise, and never in a stage without the v2 loader. Resumed or taken up by
    --init-weights, it stays marked, and the note names what was trained on."""
    for env, want in (({}, False), (dict(OPI_V2_SOURCES="bridge,so100_v4"), False), (dict(OPI_V2_SOURCES="so100_v4,so101_sim"), True), (dict(OPI_V2_MIX="so100_v4=0.8,so101_sim=0.2"), True),
                      (dict(OPI_V2_MIX="so100_v4=1,so101_sim=0"), False)):
        with TF.clean_env(**env):
            a = T.parse_args(SPECIALIST)
            assert (a.sim_data, a.no_publish, getattr(a, "sim_sources", None)) == (want, want, ["so101_sim"] if want else None), env
            assert T.parse_args(["--stage", "2a"]).sim_data is False
    with TF.clean_env(OPI_V2_SOURCES="so100_v4,so101_sim"):
        sim_run = T.parse_args(SPECIALIST)
    real = T.parse_args(SPECIALIST)
    DQ.settle_sim(real, vars(sim_run))
    assert real.sim_data and real.no_publish and "ManiSkill" not in DQ.private_note(real, "ManiSkill") and "so101_sim" in DQ.private_note(real, "ManiSkill")
    practice = argparse.Namespace(practice_root="x")
    assert DQ.private_note(practice, "ManiSkill") == "ManiSkill"
    practice.sim_sources = ["so101_sim"]
    assert "ManiSkill" in DQ.private_note(practice, "ManiSkill") and "so101_sim" in DQ.private_note(practice, "ManiSkill")


def test_a_run_from_other_weights(sim, tokenizer, monkeypatch):
    """The specialist's command on the small model: weights of a run on so100_v1 are taken up with --init-weights, the old tokenizer, both new stores, the JEPA parts
    from step 1 on, the owners' weights and the mirror; the checkpoint says sim_data, and a stopped run goes on."""
    import torch
    env = {**T2.ENV, **SPECIAL, "PYTHONPATH": str(V2), "OPI_V2_RESEARCH_UNFILTERED": "1"}
    out = sim.out / "runs"

    def go(name, *flags, ok=True, **more):
        cmd = [sys.executable, str(HERE / "train.py"), "--smoke", *SPECIALIST, "--lm", "qwen3", "--quality-start", "2", "--run-id", name, "--allow-mix-drift", "--data-root", str(sim.data),
               "--out", str(out / name), "--page-out", str(out / "page"), "--fast-dir", str(tokenizer.folder), "--val-every", "0", "--wrist", "1", *map(str, flags)]
        p = subprocess.run(cmd, cwd=REPO, env={**env, **more}, capture_output=True, text=True)
        assert (p.returncode == 0) == ok, p.stdout[-3000:] + p.stderr[-4000:]
        return p.stdout + p.stderr
    log = go("first", "--steps", 2, OPI_V2_SOURCES="so100_v1", OPI_V2_MIX="so100_v1=1")
    first = torch.load(out / "first/final.pt", weights_only=False)
    assert "came after" not in log and first["args"]["sim_data"] is False and "sim_sources" not in first["args"] and not (out / "first/PRIVATE").exists()
    log = go("special", "--init-weights", out / "first/final.pt", "--steps", 4)
    ck = torch.load(out / "special/final.pt", weights_only=False)
    assert "so100_v4, so101_sim came after the tokenizer's fit" in log and "with a fresh optimiser" in log and "so100_v4: 5 owners" in log
    a = ck["args"]
    assert a["sim_data"] and a["no_publish"] and a["sim_sources"] == ["so101_sim"] and (a["jepa_action_warm_steps"], a["jepa_lm_warmup"]) == (1, 1)
    note = (out / "special/PRIVATE").read_text()
    assert "so101_sim" in note and "ManiSkill" not in note
    assert any(not torch.equal(v.float(), first["model"][k].float()) for k, v in ck["model"].items() if k in first["model"])
    go("half", "--init-weights", out / "first/final.pt", "--steps", 4, "--stop-at", 2)
    assert "resumed from step 2" in go("half", "--init-weights", out / "first/final.pt", "--steps", 4)
    half = torch.load(out / "half/final.pt", weights_only=False)
    assert all(torch.allclose(v.float(), half["model"][k].float(), atol=1e-5) for k, v in ck["model"].items()) and half["args"]["sim_sources"] == ["so101_sim"]



LEFT_OUT = {"ShunAB/so101_lego_to_plate_v2_3cam", "GeoGebra2/so101-blindness", "JairoEPP/so101_mars_dataset", "jasonmeaux/so101_punching_dataset_with_wrist_cam",
            "kamada-riku/so101_pick_toy_v15.1", "kamada-riku/so101_pick_toy_v16"}


def test_sets_left_out_by_hand(sim, tmp_path):
    """The 6 sets give no sample in training or validation under the default per-set rules, and every other set of the store stays."""
    import shutil

    import so100_sets
    assert {s for s, rule in so100_sets.load_rules("ivy", "so100_v4").items() if rule == "drop"} == LEFT_OUT == set(so100_sets.load_rules("ivy", "so100_v4"))
    shutil.copytree(sim.root / "so100_v4", tmp_path / "so100_v4")
    table = tmp_path / "so100_v4/meta/episodes.parquet"
    et = pq.read_table(table)
    names, off = et["set"].to_pylist(), {**T2.NO_FILTERS, "OPI_V2_LABELS": "off"}
    for split in ("train", "val"):
        here = sorted(set(names))
        new = {here[0]: sorted(LEFT_OUT)[split == "val"]}
        rows = [{k: v.replace(here[0], new[here[0]]) if k in ("set", "stats_key") else split if k == "split" else v for k, v in r.items()} for r in et.to_pylist()]
        pq.write_table(pa.Table.from_pylist(rows, et.schema), table)
        stats = json.loads((sim.root / "so100_v4/meta/stats.json").read_text())
        (table.parent / "stats.json").write_text(json.dumps(stats).replace(here[0], new[here[0]]))
        got = {}
        for rule in ("off", "ivy"):
            with TF.clean_env(**{**off, "OPI_V2_SO100_SETS": rule}), redirect_stdout(io.StringIO()):
                f = F.V2Frames("so100_v4", split, root=tmp_path)
            at = dict(zip(et["episode"].to_pylist(), [new.get(n, n) for n in names]))
            got[rule] = {at[e] for e in np.unique(f.ep).tolist()}
        assert got["off"] - got["ivy"] == set(new.values()) and got["ivy"] == {new.get(n, n) for n in here} - LEFT_OUT


def test_the_approved_mix_with_v4(sim):
    """A run with so100_v4 in $OPI_V2_MIX is held against MIX_WITH_V4, whatever it typed, also in the cool-down and after --mix-shares and the owners' weights;
    every other run against DEFAULT_MIX as before."""
    good = F.MIX_WITH_V4
    assert abs(sum(good.values()) - 1) < 1e-9 and {n for n in good if good[n] != F.DEFAULT_MIX.get(n)} == {"so100_v2", "so100_v3", "so100_v4"}
    text = lambda t: ",".join(f"{n}={v:g}" for n, v in t.items())
    got = mix_of(sim, OPI_V2_SOURCES=None, OPI_V2_MIX=text({**good, "so100_v4": 0.44}))
    both, _ = DQ.rebuilt(got, "", 0.5)
    assert got.target == both.target == good and got.cooldown().target == F.cooldown_weights(good)

    def problems(table, asked=""):
        target = dict(good)
        if asked:
            table, target["bc_z"] = DQ.new_shares(table, DQ.parse_shares(asked), lambda n: F.group_of(n) in (F.HUMAN, F.VALUE_POOL)), 0.0
        out = []
        for cool in (False, True):
            m, t = F.V2Mix.__new__(F.V2Mix), F.cooldown_weights(table) if cool else table
            m.target, m.share, m.no_labels = F.cooldown_weights(target) if cool else target, {n: v / sum(t.values()) for n, v in t.items() if v > 0}, []
            out.append(m.drift()[1])
        return out
    assert problems(good) == [[], []] == problems(good, "bc_z=0")
    for wrong in (dict(so100_v4=0.44), dict(so100_v4=0.0044), dict(so100_v4=0.0), dict(droid=0.0157), dict(so100_v2=0.0228), dict(so100_v2=0.0228, so100_v3=0.061655)):
        assert all(problems({**good, **wrong})), wrong
    assert mix_of(sim, OPI_V2_SOURCES=None, OPI_V2_MIX=None).target == F.DEFAULT_MIX == mix_of(sim, OPI_V2_SOURCES=None, OPI_V2_MIX="so100_v1=1").target
    assert mix_of(sim, OPI_V2_SOURCES=None, OPI_V2_MIX="so100_v1=0.5,so101_sim=0.5").target == F.DEFAULT_MIX          # simulated: only with --allow-mix-drift


# ---------- 9. every other run stays as it was ----------
@fixture(scope="module")
def before(tmp_path_factory):
    d = tmp_path_factory.mktemp("before")
    tar = subprocess.run(["git", "archive", REF, "stages"], cwd=REPO, capture_output=True)
    if tar.returncode:
        pytest.fail(f"{REF} is not in this repository: name the commit before so100_v4 in OPI_V4_REF")
    subprocess.run(["tar", "-x", "-C", str(d)], input=tar.stdout, check=True)
    return d / "stages"


NAME = """
import argparse, hashlib, io, json, pickle, sys
from contextlib import redirect_stdout
from pathlib import Path
sys.path[:0] = [sys.argv[1] + "/02-base-vla", sys.argv[1] + "/06-v2-data"]
import mix_cache as MC, v2_frames as F
data = Path(sys.argv[2])
a = argparse.Namespace(data_root=str(data), wrist=1, seed=0, reasoning=0, smoke=True)
root, out = data / "datasets" / "v2", []
for split in ("train", "val"):
    said, b = io.StringIO(), io.BytesIO()
    with redirect_stdout(said):
        m = F.build_mix(split, a)
    arrays = []
    MC._Pickler(b, {}, buffer_callback=lambda x: arrays.append(hashlib.sha256(x.raw()).hexdigest())).dump(m)
    out.append([MC.fingerprint(split, a, root), hashlib.sha256(b.getvalue()).hexdigest(), arrays, said.getvalue(), m.names])
print(json.dumps(out))
"""


@parametrize("env", [dict(OPI_V2_SOURCES="bridge,so100_v1", OPI_V2_MIX="bridge=0.4,so100_v1=0.6"), {}])
def test_other_runs_keep_their_cache_and_their_mix(sim, before, env):
    """The code before and this one, on the same data root with the two new stores lying in it and, for the code before, without them: the same cache name, the
    same pickled mix down to the byte, the same arrays and the same lines. So a cache that exists is the mix that this code would build."""
    import shutil
    got = []
    for stages in (before, REPO / "stages"):
        away = sim.out / "away"
        if stages == before:                       # it knows neither folder, but names every folder it sees
            away.mkdir()
            for s in S.ON_REQUEST:
                shutil.move(sim.root / s, away / s)
        try:
            p = subprocess.run([sys.executable, "-c", NAME, str(stages), str(sim.data)], capture_output=True, text=True, env={**T2.ENV, **T2.NO_FILTERS, "OPI_V2_LABELS": "off", "OPI_DATA": str(sim.data), **env})
        finally:
            if stages == before:
                for s in S.ON_REQUEST:
                    shutil.move(away / s, sim.root / s)
                away.rmdir()
        assert p.returncode == 0, p.stderr[-3000:]
        got.append(json.loads(p.stdout.splitlines()[-1]))
    for old, new in zip(*got):
        assert old[0] == new[0], "the cache name"
        assert old[3:] == new[3:] and old[1:3] == new[1:3], "the mix itself"


def test_what_names_the_cache(sim, tmp_path, monkeypatch):
    """mix_cache_same.json is up to date; a run with one of the new sources counts the files as they are; one more edit counts for everyone."""
    assert json.loads(MC.SAME.read_text()) == MC.same_as(REF) | dict(base=json.loads(MC.SAME.read_text())["base"]), "run mix_cache.py same --base " + REF
    plain, was = MC.plain_hashes(), MC.hashes_in(REF)
    assert MC.code_hashes() == was and list(MC.code_hashes()) == list(was) and plain != was
    with TF.clean_env(OPI_V2_SOURCES="so100_v1,so100_v4"):
        assert MC.code_hashes() == plain
    a = argparse.Namespace(data_root=str(sim.data))
    with TF.clean_env():
        one = MC.fingerprint("train", a, sim.root)
    f = sim.root / "so100_v4/meta/extra.txt"
    f.write_text("x")
    with TF.clean_env():
        assert MC.fingerprint("train", a, sim.root) == one                      # its store is not read, so it is no part of the name
    with TF.clean_env(OPI_V2_SOURCES="so100_v4"):
        two = MC.fingerprint("train", a, sim.root)
        f.unlink()
        assert MC.fingerprint("train", a, sim.root) != two
    import shutil
    shutil.copytree(REPO / "stages", tmp_path / "stages", ignore=shutil.ignore_patterns("*.parquet", "__pycache__"))
    monkeypatch.setattr(MC, "STAGES", tmp_path / "stages")
    assert MC.code_hashes() == was
    with open(tmp_path / "stages/06-v2-data/sources.py", "a") as g:
        g.write("# one more line\n")
    now = MC.code_hashes()
    assert {k for k in now if now[k] != was.get(k)} == {"06-v2-data/sources.py"} and now["06-v2-data/sources.py"] not in (was["06-v2-data/sources.py"], plain["06-v2-data/sources.py"])


def test_folders_made_again_keep_the_name(sim, tmp_path):
    """A data root laid out again on another day: the same files with their times in new folders. The name stays. A file's size, time or name changes it,
    and so does a file that is gone; a link to nothing is an error."""
    import shutil
    data = tmp_path / "data"
    shutil.copytree(sim.data, data, ignore=shutil.ignore_patterns("away"))
    made = ("derived/v2-quality/filter/so100_v1/episodes.csv", "derived/reason-v2/so100_v1/label-off/notes.txt", "derived/reason/label-off/notes.txt",
            "datasets/v2/so100_v1/meta/more/x.json", "datasets/v2/so100_v1/pose/more/x.npz", "datasets/bridge_jpeg/meta/more/x.json")
    for n in made:
        (data / n).parent.mkdir(parents=True, exist_ok=True)
        (data / n).write_text(n)
    folders = lambda: {p: p.stat().st_mtime_ns for p in data.rglob("*") if p.is_dir()}
    a = argparse.Namespace(data_root=str(data))

    def name():
        with TF.clean_env():
            return MC.fingerprint("train", a, data / "datasets/v2")
    one, old = name(), folders()
    shutil.copytree(data, tmp_path / "again", copy_function=shutil.copy2)
    shutil.rmtree(data)
    data.mkdir()
    for p in sorted((tmp_path / "again").rglob("*")):
        to = data / p.relative_to(tmp_path / "again")
        if p.is_file():
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, to)
        else:
            to.mkdir(exist_ok=True)
    for k, d in enumerate(sorted(folders())):
        os.utime(d, (1_900_000_000 + 60 * k,) * 2)
    assert set(folders()) == set(old) and all(folders()[d] != t for d, t in old.items()) and name() == one
    (data / "derived/v2-quality/empty").mkdir()
    assert name() == one                                                        # an empty folder holds nothing that the mix reads
    f = data / made[0]
    s, text = f.stat(), f.read_text()
    f.write_text(text + "x")
    os.utime(f, ns=(s.st_atime_ns, s.st_mtime_ns))
    assert name() != one                                                        # its size
    f.write_text(text)
    os.utime(f, (s.st_atime + 5, s.st_mtime + 5))
    assert name() != one                                                        # its time
    os.utime(f, ns=(s.st_atime_ns, s.st_mtime_ns))
    assert name() == one
    f.rename(f.with_name("other.csv"))
    assert name() != one
    f.with_name("other.csv").unlink()
    assert name() != one
    f.symlink_to(data / "nowhere")
    with pytest.raises(FileNotFoundError):
        name()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
