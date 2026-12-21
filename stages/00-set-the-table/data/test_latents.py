# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "pytest==8.4.2"]
# ///
"""Tests for the latent cache reader (latents.py), its use in loader.BridgeFrames, and the P8 plan.

They build a tiny fake data root in a temporary folder: a frame store of 6 episodes and a
latent cache whose every number encodes its own (episode, frame), so a wrong row shows at once.
No PyTorch and no VAE needed.

Run from the repo root:
  uv run stages/00-set-the-table/data/test_latents.py
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Paths  # noqa: E402
from latents import LatentCache, future_indices, latents_dir, shard_npy  # noqa: E402

# episode -> (length, split, instruction); episode 3 has no instruction, 5 is val
EPISODES = {0: (12, "train", "pick the spoon"), 1: (4, "train", "pick the spoon"), 2: (20, "train", "move the carrot"),
            3: (9, "train", ""), 4: (15, "train", "move the carrot"), 5: (11, "val", "open the drawer")}
CACHED = [0, 1, 2, 5]           # 4 is in the store but not in the cache


def code(ep, frame):
    return ep * 64 + frame       # exact in float16 for these sizes


def build_root(root: Path):
    paths = Paths(root)
    for d in (paths.store_meta, paths.store_frames, paths.store_data):
        d.mkdir(parents=True, exist_ok=True)
    rows, blob = [], io.BytesIO()
    for ep, (L, _, _) in EPISODES.items():
        for f in range(L):
            buf = io.BytesIO()
            Image.new("RGB", (256, 256), (ep * 20, f * 10, 100)).save(buf, format="JPEG")
            rows.append(dict(episode_index=ep, frame_index=f, offset=blob.tell(), size=len(buf.getvalue())))
            blob.write(buf.getvalue())
    paths.chunk_tar(0).write_bytes(blob.getvalue())     # FrameStore reads by offset, so plain bytes will do
    n = len(rows)
    pq.write_table(pa.table({
        "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
        "frame_index": pa.array([r["frame_index"] for r in rows], pa.int64()),
        "observation.state": pa.array([[0.0] * 8] * n, pa.list_(pa.float32(), 8)),
        "action": pa.array([[0.0] * 7] * n, pa.list_(pa.float32(), 7)),
        "jpeg_offset": pa.array([r["offset"] for r in rows], pa.int64()),
        "jpeg_size": pa.array([r["size"] for r in rows], pa.int32()),
    }), paths.chunk_table(0))
    pq.write_table(pa.table({
        "episode_index": pa.array(list(EPISODES), pa.int64()),
        "split": [v[1] for v in EPISODES.values()],
        "src": ["bridge_teleop"] * len(EPISODES),
        "has_instruction": [bool(v[2]) for v in EPISODES.values()],
        "instruction": [v[2] for v in EPISODES.values()],
        "scene_group": ["a", "b", "a", "a", "b", "a"],
    }), paths.store_meta / "episode_table.parquet")
    stats = dict(action=dict(p01=[-1.0] * 7, p99=[1.0] * 7), state=dict(p01=[-1.0] * 8, p99=[1.0] * 8))
    (paths.store_meta / "stats.json").write_text(json.dumps(stats))

    # The cache: episodes 0 and 1 in shard 0, episodes 2 and 5 in shard 1.
    (latents_dir(paths) / "shards").mkdir(parents=True)
    index = []
    for k, eps in enumerate([[0, 1], [2, 5]]):
        frames = [(ep, f) for ep in eps for f in range(EPISODES[ep][0])]
        arr = np.empty((len(frames), 16, 32, 32), np.float16)
        for r, (ep, f) in enumerate(frames):
            arr[r] = code(ep, f)
            index.append(dict(episode_index=ep, frame_index=f, split=EPISODES[ep][1], shard=k, row=r))
        np.save(shard_npy(paths, k), arr)
    pq.write_table(pa.Table.from_pylist(index), latents_dir(paths) / "index.parquet")
    return paths


@pytest.fixture(scope="module")
def root():
    with tempfile.TemporaryDirectory() as d:
        build_root(Path(d))
        yield Path(d)


def test_future_indices_clamp():
    assert future_indices(0, 20).tolist() == [5, 10]
    assert future_indices(12, 20).tolist() == [17, 19]
    assert future_indices(18, 20).tolist() == [19, 19]
    assert future_indices(2, 4).tolist() == [3, 3]


def test_cache_lookup(root):
    c = LatentCache(root)
    assert sorted(c.episodes().tolist()) == CACHED
    assert c.episodes("val").tolist() == [5]
    assert 4 not in c and 2 in c
    for ep in CACHED:
        L = EPISODES[ep][0]
        assert c.length(ep) == L
        for j in range(L):
            z = c.future(ep, j)
            assert z.shape == (2, 16, 32, 32) and z.dtype == np.float16
            want = [code(ep, min(j + 5, L - 1)), code(ep, min(j + 10, L - 1))]
            assert z[:, 0, 0, 0].tolist() == want
            assert (z == z[:, :1, :1, :1]).all()      # the whole latent is the right row
    with pytest.raises(IndexError):
        c.frames(1, [4])


def test_cache_rejects_a_gap(root):
    with tempfile.TemporaryDirectory() as d:
        paths = build_root(Path(d))
        t = pq.read_table(latents_dir(paths) / "index.parquet")
        keep = np.ones(len(t), bool)
        keep[3] = False                                 # drop frame 3 of episode 0
        pq.write_table(t.filter(pa.array(keep)), latents_dir(paths) / "index.parquet")
        with pytest.raises(ValueError):
            LatentCache(Path(d))


def test_bridge_frames_with_latents(root):
    from loader import BridgeFrames
    ds = BridgeFrames("train", root=root, latents=True)
    assert sorted(set(ds.ep.tolist())) == [0, 1, 2]     # 3 has no instruction, 4 is not cached, 5 is val
    for i in range(len(ds)):
        s = ds[i]
        L = EPISODES[s["episode"]][0]
        assert s["future_frames"].tolist() == future_indices(s["frame"], L).tolist()
        assert s["future_latents"][:, 0, 0, 0].tolist() == [code(s["episode"], f) for f in s["future_frames"]]
        assert s["image"].shape == (256, 256, 3)
    val = BridgeFrames("val", root=root, latents=True)
    assert set(val.ep.tolist()) == {5}
    plain = BridgeFrames("train", root=root)
    assert "future_latents" not in plain[0] and 4 in set(plain.ep.tolist())


def test_plan(root):
    from p8_latents import make_plan, systematic
    for n_items in (1, 7, 100, 1000):
        for n_take in (0, 1, 3, 50, 2000):
            idx = systematic(n_items, n_take, 0.37)
            assert len(idx) == min(n_take, n_items) and len(set(idx.tolist())) == len(idx)
    # Every (N / n)-th item: 3 tasks x 10 episodes, taking 15, gives each task 5.
    idx = systematic(30, 15, 0.5)
    assert np.bincount(idx // 10).tolist() == [5, 5, 5]
    plan, pool = make_plan(Paths(root), 3, 1, 2, only_present=False)
    assert pool["train"] == dict(episodes=4, frames=12 + 4 + 20 + 15)
    assert sorted(plan["episode_index"].to_pylist()) == plan["episode_index"].to_pylist()
    assert plan["split"].to_pylist().count("train") == 3 and plan["split"].to_pylist().count("val") == 1
    assert 3 not in plan["episode_index"].to_pylist()   # no instruction
    assert plan["shard"].to_pylist() == [0, 0, 1, 1]
    again, _ = make_plan(Paths(root), 3, 1, 2, only_present=False)
    assert again.equals(plan)                           # every array task makes the same plan
    # --all-train: the subset's rows and shards first, unchanged, then the other training episode.
    full, _ = make_plan(Paths(root), 3, 1, 2, only_present=False, all_train=True)
    assert full.slice(0, len(plan)).equals(plan)
    assert full["split"].to_pylist().count("train") == 4 and full["shard"].to_pylist()[len(plan):] == [2]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
