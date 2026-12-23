# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the v2 data fixes (load_options.py, so100_calib.py, filter_v2.py and the load-time
options of v2_frames.py), on small synthetic stores; no real data needed.

Run from the repo root:
  uv run stages/06-v2-data/test_v2_fixes.py           # every test
  uv run stages/06-v2-data/test_v2_fixes.py -k calib  # names holding "calib"

  calib          the shoulder_lift / elbow_flex check: keep, flip and unsure sets; the CLI's file and
                 summary; the loader turns slot 1 over on flipped sets only, in state and action, and
                 the inverse gives the units back; no file, no change
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
from load_options import LoadOptions  # noqa: E402
from sources import SOURCES  # noqa: E402

TEXT = "Pick up the cube and put it in the box."


# ---------- a small synthetic store, with real (tiny) JPEG frames ----------
def jpeg(value: int, noise: int = 0, seed: int = 0) -> bytes:
    """An 8 x 8 JPEG of one grey value (plus noise), quality 90 as the stores."""
    from PIL import Image
    im = np.full((8, 8, 3), value, np.uint8)
    if noise:
        im = np.clip(im.astype(int) + np.random.default_rng(seed).integers(-noise, noise + 1, im.shape), 0, 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(im).save(b, format="JPEG", quality=90)
    return b.getvalue()


def episode(n, state=None, action=None, set_name="", text=TEXT, frames=None, std=None, split="train", success=True,
            robot="so100", fps=30.0, step=6):
    """One episode for make_store. Defaults: a reaching motion (every arm slot a ramp), gripper
    closing half-way, a different noisy frame per row."""
    if state is None:
        t = np.linspace(0, 1, n)
        state = np.c_[np.outer(t, [30, 40, 50, 20, 10]), np.zeros(n), np.where(t < 0.5, 40.0, 2.0)]
    if action is None:
        action = np.r_[state[1:], state[-1:]]
    if frames is None:
        frames = [jpeg(60 + (r * 7) % 120, 20, r) for r in range(n)]
    if std is None:
        std = np.full(n, 40.0)
    return dict(state=np.asarray(state, np.float32), action=np.asarray(action, np.float32), set=set_name, text=text,
                frames=frames, std=np.asarray(std, np.float32), split=split, success=success, robot=robot, fps=fps,
                step=step)


def make_store(root: Path, source: str, eps: list[dict], stats: bool = True) -> Path:
    """A packed-store layout (pack_v2.py's) of the given episodes in one shard, with statistics."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import stats_v2
    from sources import tag_of
    src = SOURCES[source]
    d = Path(root) / source
    for sub in ("meta", "data", "frames"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    cols = {c: [] for c in ("episode", "row", "frame", "state", "action", "jpeg_offset", "jpeg_size", "pixel_std")}
    rows = []
    tar_path = d / "frames" / "shard-0000.tar"
    names = []
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tar:
        for k, e in enumerate(eps):
            n = len(e["state"])
            for r in range(n):
                info = tarfile.TarInfo(f"{k:07d}/{r:05d}.jpg")
                info.size = len(e["frames"][r])
                tar.addfile(info, io.BytesIO(e["frames"][r]))
                names.append(info.name)
                cols["episode"].append(k)
                cols["row"].append(r)
                cols["frame"].append(r * e["step"])
                cols["state"].append(e["state"][r])
                cols["action"].append(e["action"][r])
                cols["pixel_std"].append(float(e["std"][r]))
            set_name = e["set"]
            rows.append(dict(episode=k, set=set_name, robot=e["robot"], tag=tag_of(source, e["robot"]),
                             camera=src.camera if src.kind != "community" else "observation.images.image",
                             src_episode=k, length=n * e["step"], fps=e["fps"], step=e["step"], n_rows=n, shard=0,
                             split=e["split"], stats_key=f"{source}/{set_name}" if src.kind == "community" else source,
                             instruction=e["text"], instructions=[e["text"]], success=bool(e["success"])))
    with tarfile.open(tar_path, "r") as tar:
        where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
    vec = lambda X: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(X, np.float32).reshape(-1)), 7)
    pq.write_table(pa.table(dict(
        episode=pa.array(cols["episode"], pa.int32()), row=pa.array(cols["row"], pa.int32()),
        frame=pa.array(cols["frame"], pa.int32()), state=vec(cols["state"]), action=vec(cols["action"]),
        jpeg_offset=pa.array([where[m][0] for m in names], pa.int64()),
        jpeg_size=pa.array([where[m][1] for m in names], pa.int32()),
        pixel_std=pa.array(cols["pixel_std"], pa.float32()))), d / "data" / "shard-0000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), d / "meta" / "episodes.parquet")
    emb = src.embodiment
    info = dict(source=source, embodiment=emb, horizon=src.horizon, action=src.action, dim_mask=C.DIM_MASK[emb],
                state_angles=C.STATE_ANGLES[emb], gripper_state=C.GRIPPER_STATE[emb],
                gripper_action=C.GRIPPER_ACTION[emb], role=src.role, family=src.key_family)
    json.dump(info, open(d / "meta" / "info.json", "w"))
    if stats:
        with redirect_stdout(io.StringIO()):
            stats_v2.build(d)
    return Path(root)


def opts(**kw) -> LoadOptions:
    return LoadOptions(**kw)


# ---------- task 1: SO-100 calibration ----------
def calib_store() -> Path:
    """Three community sets: "a/old" (shoulder_lift and elbow_flex rise together, the larger set),
    "b/new" (shoulder_lift counts the other way, 90 units off), "c/still" (no shoulder motion)."""
    rng = np.random.default_rng(0)
    eps = []
    for k in range(6):
        n = 80
        t = np.sin(np.linspace(0, 3 * np.pi, n) + k)
        lift, elbow = 20 * t + rng.normal(0, 1, n), 30 * t + rng.normal(0, 1, n)
        s = np.c_[rng.normal(0, 5, n), lift, elbow, rng.normal(0, 5, (n, 2)), np.zeros(n), np.r_[np.full(n // 2, 30.0), np.full(n - n // 2, 2.0)]]
        eps.append(episode(n, s, np.r_[s[1:], s[-1:]], set_name="a/old"))
    for k in range(3):
        n = 80
        t = np.sin(np.linspace(0, 3 * np.pi, n) + k)
        lift, elbow = 90 - 20 * t + rng.normal(0, 1, n), 30 * t + rng.normal(0, 1, n)
        s = np.c_[rng.normal(0, 5, n), lift, elbow, rng.normal(0, 5, (n, 2)), np.zeros(n), np.r_[np.full(n // 2, 30.0), np.full(n - n // 2, 2.0)]]
        eps.append(episode(n, s, np.r_[s[1:], s[-1:]], set_name="b/new", robot="so101_follower"))
    for k in range(2):
        n = 80
        s = np.c_[rng.normal(0, 5, (n, 1)), 10 + rng.normal(0, 0.5, n), rng.normal(0, 5, (n, 3)), np.zeros(n), np.full(n, 20.0)]
        eps.append(episode(n, s, np.r_[s[1:], s[-1:]], set_name="c/still"))
    return make_store(Path(tempfile.mkdtemp(prefix="opi-calib-")), "so100_v1", eps)


def test_calib():
    import so100_calib as K
    from v2_frames import V2Frames
    root = calib_store()
    m = K.measure(K.set_rows(root / "so100_v1"))
    assert m["so100_v1/a/old"]["corr"] > 0.9 and m["so100_v1/b/new"]["corr"] < -0.9, m
    assert abs(m["so100_v1/c/still"]["corr"]) < K.MIN_CORR
    ref, v = K.decide(m)
    assert ref == 1 and {k: x["verdict"] for k, x in v.items()} == {
        "so100_v1/a/old": "keep", "so100_v1/b/new": "flip", "so100_v1/c/still": "unsure"}
    ref, v = K.decide(m, reference=-1)
    assert v["so100_v1/a/old"]["verdict"] == "flip" and v["so100_v1/b/new"]["verdict"] == "keep"
    # the CLI: the file and the summary the parent pastes back
    out = root / "calib.json"
    argv, sys.argv = sys.argv, ["so100_calib.py", "--data", str(root), "--out", str(out)]
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            K.main()
    finally:
        sys.argv = argv
    text = buf.getvalue()
    assert "histogram" in text and "so100_v1" in text and "1 sets to flip" in text, text
    assert K.load_flips(out) == {"so100_v1/b/new": [1]}
    # the loader: slot 1 turned over on b/new only, in state and action; nothing else changes
    plain = V2Frames("so100_v1", "train", root=root, labels="off", options=opts())
    with redirect_stdout(io.StringIO()):
        fixed = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(calib=str(out)))
    for e in fixed.ep_start:
        i = fixed.ep_start[e]
        s0, s1 = plain.norm_of[e].state(plain.state[i]), fixed.norm_of[e].state(fixed.state[i])
        a0, a1 = plain.chunk(i)[0], fixed.chunk(i)[0]
        assert plain.norm_of[e].turn == []
        if fixed.norm_of[e].turn == [1]:
            assert np.allclose(s1[1], -s0[1]) and np.allclose(a1[:, 1], -a0[:, 1]) and s0[1] != 0
            assert np.allclose(np.delete(s1, 1), np.delete(s0, 1)) and np.allclose(np.delete(a1, 1, 1), np.delete(a0, 1, 1))
            raw = fixed.action[i]
            assert np.allclose(fixed.norm_of[e].action_inverse(fixed.norm_of[e].action(raw[None]))[0], raw, atol=1e-3)
        else:
            assert np.array_equal(s0, s1) and np.array_equal(a0, a1)
    flipped = {e for e in fixed.ep_start if fixed.norm_of[e].turn}
    assert len(flipped) == 3, flipped
    # after the turn, b/new's shoulder_lift rises with its elbow, as on a/old
    S = np.stack([fixed.norm_of[e].state(fixed.state[fixed.ep_start[e]:fixed.ep_start[e] + fixed.ep_len[e]])
                  for e in sorted(flipped)]).reshape(-1, 7)
    assert K.corr(S[:, 1], S[:, 2]) > 0.9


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
