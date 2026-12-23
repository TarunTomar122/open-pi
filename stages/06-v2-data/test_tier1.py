# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the Tier-1 rules (README, "Rules for sets not converted yet") and of relabel_so100.py, on
small synthetic data; no download needed.

  uv run stages/06-v2-data/test_tier1.py           # every test
  uv run stages/06-v2-data/test_tier1.py -k fmb    # names holding "fmb"

  m1_roll_wrap     a roll that goes 3.1 -> -3.1 gives a delta of about +0.08 (not -6.2), through
                   convert.molmoact too; wrap_closed keeps +pi
  m2_synonyms      whole strings and verbs merge ("shut the door", "close door"), objects never do,
                   and every merge is logged
  fmb              F1 and F2 end to end: a synthetic FMB copy (LeRobot v2.1, real AV1-free MP4s) packs
                   only its multi-stage clip, relabelled, with the measured pose; an insert-only clip and
                   an unnamed one stay out, and the length never decides
  roboarena        R1 and R2 end to end: the stripped metadata, a pickled NPZ read safely, a packed
                   store with no "@" anywhere in its metadata; a pickle naming os.system is refused
                   and does not run
  relabel          relabel_so100.relabel_rows: usable relabels replace, the template original is kept
                   out of the phrasings, sets whose episode numbers differ are left alone, and running
                   it again changes nothing
"""
from __future__ import annotations

import io
import json
import os
import pickle
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
import tier1  # noqa: E402


def write_mp4(path: Path, n: int, fps: int = 10, size: int = 64, seed: int = 0):
    """n frames of noise with a moving bar, H.264 (or MPEG-4 if absent), at fps."""
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w") as c:
        try:
            s = c.add_stream("libx264", rate=fps)
        except Exception:
            s = c.add_stream("mpeg4", rate=fps)
        s.width = s.height = size
        s.pix_fmt = "yuv420p"
        for k in range(n):
            im = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            im[:, (k * 3) % size] = 255
            for pkt in s.encode(av.VideoFrame.from_ndarray(im, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


# ---------- M1 ----------
def test_m1_roll_wrap():
    d = C.wrap_closed(np.array([-3.1 - 3.1]))[0]
    assert abs(d - (2 * np.pi - 6.2)) < 1e-9 and 0.08 < d < 0.09, d
    assert C.wrap_closed(np.array([np.pi]))[0] == np.pi and C.wrap(np.array([np.pi]))[0] == -np.pi
    S = np.zeros((4, 7))
    S[:, 3] = [3.0, 3.1, -3.1, -3.0]                  # roll crosses +-pi going up
    A = np.zeros((4, 7))
    st, act = C.molmoact(S, A, 1)
    assert np.allclose(act[:3, 3], [0.1, 2 * np.pi - 6.2, 0.1], atol=1e-6), act[:, 3]
    assert (np.abs(act[:, 3]) < 0.2).all()
    assert np.allclose(st[:, 6], 1) and np.allclose(act[:, 6], 1)     # gripper 0 (open) -> 1 = open
    print("  M1: 3.1 -> -3.1 gives", round(float(act[1, 3]), 4))


# ---------- M2 ----------
def test_m2_synonyms():
    log = {}
    assert tier1.merge_task("Shut the door.", log) == "close the door"
    assert tier1.merge_task("close door", log) == "close the door"
    assert tier1.merge_task("Close the door", log) == "close the door"
    assert tier1.merge_task("cover the lid of food container", log) == "cover the lid of the food container"
    assert tier1.merge_task("put the mug in the sink", log) == "put the mug in the sink"     # objects stay
    assert tier1.merge_task("put the cup in the sink", log) == "put the cup in the sink"
    assert set(log) == {"shut the door", "close door", "cover the lid of food container"}, log
    for k, v in tier1.SAME_VERB.items():               # verbs map to verbs, one word each
        assert len(k.split()) == len(v.split()) == 1
    assert tier1.annotation_ok("Close the box lid.", "close the box") == "close the box lid"
    assert tier1.annotation_ok("Close the box.", "close the box") == ""
    assert tier1.annotation_ok(" ".join(["move"] * 31), "x") == ""
    print("  M2: merges", log)


# ---------- F1, F2 ----------
def fmb_copy(root: Path):
    """A tiny IPEC-style FMB copy (LeRobot v2.1): a multi-stage clip, an insert-only clip of the same
    length (the length must not decide), a short multi-stage clip, and one with no object name."""
    eps = [("Pick up the arch object.", 70), ("Insert the arch object.", 90), ("Pick up the red object.", 8),
           ("Pick up the object.", 20)]
    (root / "meta").mkdir(parents=True)
    cam = "observation.images.image_side_1"
    info = dict(codebase_version="v2.1", fps=10, chunks_size=1000, features={},
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    (root / "meta" / "info.json").write_text(json.dumps(info))
    with open(root / "meta" / "episodes.jsonl", "w") as f:
        for i, (t, n) in enumerate(eps):
            f.write(json.dumps(dict(episode_index=i, tasks=[t], length=n)) + "\n")
    rng = np.random.default_rng(0)
    for i, (t, n) in enumerate(eps):
        q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))          # gripper down (x, y, z, w)
        xyz = np.cumsum(rng.normal(0, 0.01, (n, 3)), 0) + [0.5, 0.0, 0.2]
        grip = (np.arange(n) >= n // 3).astype(float)       # closes a third of the way
        S = np.concatenate([xyz, q, grip[:, None]], 1).astype(np.float32)
        A = np.concatenate([np.clip(rng.normal(0, 0.5, (n, 6)), -1, 1), grip[:, None]], 1).astype(np.float32)
        p = root / "data" / "chunk-000" / f"episode_{i:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        vec = lambda X: pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1)), X.shape[1])
        pq.write_table(pa.table({"observation.state": vec(S), "action": vec(A), "frame_index": pa.array(np.arange(n)),
                                 "episode_index": pa.array([i] * n), "task_index": pa.array([0] * n)}), p)
        write_mp4(root / "videos" / "chunk-000" / cam / f"episode_{i:06d}.mp4", n, seed=i)
    return eps


def test_fmb():
    import pack_v2
    from sources import SOURCES
    src = SOURCES["fmb"]
    assert tier1.fmb_clip("Insert the 3 prong object.") == ("insert", "")
    assert tier1.fmb_clip("Pick up the 3 prong object.") == ("multi", "pick up the 3 prong object and insert it into the board")
    assert tier1.fmb_clip("Pick up the object.")[0] != "multi"
    with tempfile.TemporaryDirectory() as d:
        raw, out = Path(d) / "raw", Path(d) / "out"
        fmb_copy(raw / "fmb")
        plan = pack_v2.make_plan(src, raw, out / "fmb", None)
        units = [u for s in plan["shards"] for u in s]
        texts = [u["instructions"] for u in units]
        assert texts == [["pick up the arch object and insert it into the board"],
                         ["pick up the red object and insert it into the board"]], texts
        rep = plan["report"]
        assert rep["left_out"] == {"fmb_insert": 1, "fmb_other": 1}, rep
        assert rep["multi_under_6s"] == 1 and rep["insert_over_8s"] == 1, rep     # reported, never decisive
        for k, us in enumerate(plan["shards"]):
            pack_v2.pack_shard(src, out / "fmb", k, us, workers=1)
        info = pack_v2.finalize(src, out / "fmb", plan)
        assert info["episodes"] == 2 and info["bad_episodes"] == 0, info
        assert info["source_fps"] == [10.0] and info["model_hz"] == 5.0, info
        t = pq.read_table(out / "fmb" / "data" / "shard-0000.parquet")
        S = np.stack(t["state"].to_numpy(zero_copy_only=False))
        A = np.stack(t["action"].to_numpy(zero_copy_only=False))
        assert len(t) == 35 + 4, len(t)                       # 70 and 8 native frames at step 2
        assert np.allclose(np.abs(S[:, 3]), np.pi, atol=1e-5), S[:3, 3:6]     # roll from the quaternion
        assert (np.abs(A[:, 3:6]) < 1e-5).all()               # the orientation never changes
        assert set(np.round(S[:, 6], 3)) <= {0.0, 1.0} and S[0, 6] == 1.0      # 1 = open at the start
        print(f"  FMB: {info['episodes']} episodes packed, left out {rep['left_out']}")


def test_wrist_sidecar():
    """pack_wrist.py on the synthetic FMB store: one sidecar row per data row in the same order, -1 / 0
    for the episode whose wrist video is missing, frames readable at their offsets, and a sheet."""
    import pack_v2
    import pack_wrist as PW
    from sources import SOURCES
    src = SOURCES["fmb"]
    with tempfile.TemporaryDirectory() as d:
        raw, out = Path(d) / "raw", Path(d) / "out"
        eps = fmb_copy(raw / "fmb")
        for i, (t, n) in enumerate(eps):
            if i != 2:                                # the short multi-stage clip has no wrist video
                write_mp4(raw / "fmb" / "wrist" / "videos" / "chunk-000" / "observation.images.image_wrist_1"
                          / f"episode_{i:06d}.mp4", n, seed=10 + i)
        plan = pack_v2.make_plan(src, raw, out / "fmb", None)
        for k, us in enumerate(plan["shards"]):
            pack_v2.pack_shard(src, out / "fmb", k, us, workers=1)
        pack_v2.finalize(src, out / "fmb", plan)
        store = out / "fmb"
        jobs = PW.episode_jobs("fmb", store, raw)
        rep = PW.pack_shard("fmb", store, 0, jobs, workers=1)
        PW.check(store, [0])
        w = pq.read_table(store / "wrist" / "shard-0000.parquet")
        dd = pq.read_table(store / "data" / "shard-0000.parquet")
        assert w.column_names == ["episode", "row", "wrist_offset", "wrist_size", "wrist_std"] and len(w) == len(dd)
        off = w["wrist_offset"].to_numpy()
        assert (off[:35] >= 0).all() and (off[35:] == -1).all() and (w["wrist_size"].to_numpy()[35:] == 0).all(), off
        assert rep["missing_why"] == {"video not downloaded": 1}, rep
        from PIL import Image
        with open(store / "wrist" / "shard-0000.tar", "rb") as f:
            f.seek(int(off[3]))
            im = Image.open(io.BytesIO(f.read(int(w["wrist_size"][3].as_py()))))
        assert im.size == (256, 256)
        assert sorted(p.name for p in (store / "wrist").iterdir()) == ["shard-0000.parquet", "shard-0000.tar"]
        PW.sheet(store, 10, Path(d) / "sheet.jpg")
        print(f"  wrist: {rep['with_wrist']}/{rep['rows']} rows")


# ---------- R1, R2 ----------
def npz_bytes(obj) -> bytes:
    b = io.BytesIO()
    np.savez(b, data=np.array(obj, dtype=object), allow_pickle=True)
    return b.getvalue()


def evil_npz() -> bytes:
    """An .npz whose object array's pickle names os.system (it would print if it ran)."""
    from numpy.lib import format as npf
    payload = b"cos\nsystem\n(S'echo PWNED > /dev/null'\ntR."
    h = io.BytesIO()
    npf.write_array_header_1_0(h, {"descr": "|O", "fortran_order": False, "shape": (1,)})
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("data.npy", h.getvalue() + payload)
    return z.getvalue()


def test_roboarena():
    import roboarena as R
    import pack_v2
    from sources import SOURCES
    # R2: the refusal, before anything else
    for bad in (evil_npz(), pickle.dumps(os.system, protocol=2)):
        try:
            R.load_npz(bad) if bad[:2] == b"PK" else R.safe_loads(bad)
            raise AssertionError("an os.system pickle was loaded")
        except pickle.UnpicklingError as e:
            assert "os" in str(e) or "posix" in str(e), e
    # R1: the stripped session
    meta = {"evaluation_location": "somewhere", "evaluator_name": "someone@example.org",
            "session_creation_timestamp": "2025-10-17T08:45:57Z", "language_instruction": "open the fridge door",
            "preference": "TIE", "longform_feedback": "Ann said ... write to ann@example.org",
            "policies": {"A": {"policy_name": "p1", "binary_success": 0, "partial_success": 0.1, "duration": 39,
                               "notes": "x@y.z"},
                         "B": {"policy_name": "p2", "binary_success": 1, "partial_success": 1.0, "duration": 30}}}
    kept = R.strip_session(meta)
    assert set(kept) == {"language_instruction", "preference", "policies"} and not R.has_at(kept), kept
    assert set(kept["policies"]["A"]) == {"policy_name", "binary_success", "partial_success", "duration"}
    with tempfile.TemporaryDirectory() as d:
        raw, out = Path(d) / "raw", Path(d) / "out"
        root = raw / "roboarena_fail"
        rows = []
        rng = np.random.default_rng(1)
        for label, pol in kept["policies"].items():
            n = 31
            cart = np.cumsum(rng.normal(0, 0.005, (n, 6)), 0) + [0.5, 0, 0.3, np.pi - 0.01, 0, 0]
            steps = [dict(cartesian_position=cart[k].tolist(), joint_position=[0.0] * 7,
                          gripper_position=[float(k > 15)], action=[0.0] * 7 + [float(k > 12)]) for k in range(n)]
            npz = f"evaluation_sessions/s1/{label}_{pol['policy_name']}/x_npz_file.npz"
            vid = f"evaluation_sessions/s1/{label}_{pol['policy_name']}/x_video_right.mp4"
            (root / npz).parent.mkdir(parents=True, exist_ok=True)
            (root / npz).write_bytes(npz_bytes(steps))
            write_mp4(root / vid, n + 1, seed=3)           # one frame more than steps, as on the Hub
            rows.append(dict(session="s1", label=label, instruction=kept["language_instruction"],
                             preference=kept["preference"], **pol, npz_file=npz, video_left=None, video_right=vid))
        (root / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        st = R.steps_of(root / rows[0]["npz_file"])
        assert st["cartesian"].shape == (31, 6) and st["grip_cmd"][-1] == 1.0
        src = SOURCES["roboarena_fail"]
        plan = pack_v2.make_plan(src, raw, out / "roboarena_fail", None)
        units = [u for s in plan["shards"] for u in s]
        assert len(units) == 1 and units[0]["camera"] == "video_right" and units[0]["success"] is False, units
        for k, us in enumerate(plan["shards"]):
            pack_v2.pack_shard(src, out / "roboarena_fail", k, us, workers=1)
        info = pack_v2.finalize(src, out / "roboarena_fail", plan)
        assert info["episodes"] == 1 and info["bad_episodes"] == 0 and info["failures"] == 1, info
        et = pq.read_table(out / "roboarena_fail" / "meta" / "episodes.parquet")
        cols = set(et.column_names)
        assert {"policy_name", "partial_success", "preference", "duration"} <= cols, cols
        assert not cols & {"evaluator_name", "longform_feedback", "evaluation_location", "session_creation_timestamp"}
        texts = json.dumps(et.to_pylist(), default=str) + (out / "roboarena_fail" / "meta" / "info.json").read_text() \
            + (out / "roboarena_fail" / "meta" / "plan.json").read_text()
        assert "@" not in texts, "an @ survived in the packed metadata"
        A = np.stack(pq.read_table(out / "roboarena_fail" / "data" / "shard-0000.parquet")["action"].to_numpy(zero_copy_only=False))
        assert (np.abs(A[:, 3:6]) < 0.2).all(), A[:, 3:6]        # roll near pi does not jump
        print(f"  RoboArena: 1 failure packed, columns {sorted(cols & {'policy_name', 'partial_success', 'preference'})}, no @")


# ---------- relabels ----------
def test_relabel():
    import relabel_so100 as RL
    tmpl = "Grasp a lego block and put it in the bin."
    rows = [dict(episode=0, set="a/s1", src_episode=0, instruction=tmpl, instructions=[tmpl]),
            dict(episode=1, set="a/s1", src_episode=1, instruction="pick up the red cube", instructions=["pick up the red cube"]),
            dict(episode=2, set="a/s1", src_episode=2, instruction="pick up the red cube", instructions=["pick up the red cube"]),
            dict(episode=3, set="b/s2", src_episode=0, instruction=tmpl, instructions=[tmpl])]
    notes = {"a/s1": {0: "Grasp the red block and drop it in the box.", 1: "Pick up the red cube.", 2: "test1"},
             "b/s2": {0: "Pick up the cube", 5: "x"}}
    new, rep = RL.relabel_rows(rows, notes, {"a/s1": 3, "b/s2": 1})
    assert new[0]["instruction"] == "grasp the red block and drop it in the box" and new[0]["instructions"] == [new[0]["instruction"]]
    assert new[0]["label_source"] == "molmoact2" and new[0]["instruction_orig"] == tmpl
    assert new[1]["instructions"] == ["pick up the red cube"]                    # same text: one phrasing
    assert new[2]["label_source"] == "original"                                  # "test1" is a placeholder
    assert new[3]["label_source"] == "original" and rep["why_original"]["episode count differs"] == 1
    assert rep["template_replaced"] == 1 and rep["sets_relabelled"] == 1, rep
    again, rep2 = RL.relabel_rows(new, notes, {"a/s1": 3, "b/s2": 1})
    assert [r["instruction"] for r in again] == [r["instruction"] for r in new] and rep2 == rep
    print("  relabel:", {k: rep[k] for k in ("relabelled", "original", "template_replaced")})


TESTS = {n[5:]: f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)}


def main():
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    failed = 0
    for name, f in TESTS.items():
        if only and only not in name:
            continue
        try:
            f()
            print(f"ok    {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
