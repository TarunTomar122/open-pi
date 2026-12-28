# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the v2 data code, on synthetic numbers and on the small real sample of sample_fetch.py.

Run from the repo root:
  OPI_V2_SAMPLE=<folder> uv run stages/06-v2-data/test_v2_data.py           # every test
  OPI_V2_SAMPLE=<folder> uv run stages/06-v2-data/test_v2_data.py -k mix    # names holding "mix"
Without OPI_V2_SAMPLE only the synthetic tests run. The packed test store goes to a temporary folder.

  convert        quaternions, window sums and lasts, DROID's pose deltas across +-pi, the SO-100 slots,
                 the gripper turned over where the source counts closedness
  lerobot        tables match their metadata (v2.0, v2.1, v3.0); one seek per frame and one forward
                 decode give the same pixels; inside DROID's shared video files each episode starts
                 where the metadata says (its first frame is far from the previous episode's last)
  pack           every source packs; rows per episode = ceil(length / step); each stored JPEG is
                 the decoded frame (PSNR >= 30 dB); a second run skips finished shards
  stats          every key has entries; >= 90% of normalised values inside -1 ... 1; the
                 normaliser's inverse gives the action back
  loader         every key and shape of V2.md, section 2; past frames 1 s apart in real time
                 (native frame numbers 1 s x fps apart); Fractal's horizon of 5; SO-100's slot 5
                 masked; partner() is 0.8 s (4 rows, Fractal 2) later in the same episode
  mix            shares as asked, every row reachable, partners map to row + 4 of the same episode,
                 a Bridge-like source without fps gets fps and time
  fast hook      chunks() for fast_refit.py: per robot tag, [N, 8, D] at the robot's own width,
                 normalised; codes from a MultiFast-like tokenizer at that width, None for robots
                 it does not know
  robot mix      DEFAULT_MIX by group and the cool-down's (value pool 4%, human video 3%, the same robot shares)
  regroup        a missing source's share stays in its group; an empty group's goes to the others
  subsampled     a source larger than the pool keeps its TD partners and FrameSkip rows
  weights        mix_weights: n^0.43, floors and caps
  failure mix    the value-only failure sources' shares, t_ref, roles (synthetic)
  failures packed droid_fail from the sample: value only, ranked with DROID, DROID's statistics
  soar           a synthetic SOAR shard: index, filters, compaction, packing and the relabelled actions
  droid task map GUI categories never become instructions; matching on collector, length, extrinsics
  gripper        Taco Play's state gripper is the command in force; the community sets of
                 GRIPPER_LOW_OPEN_OWNERS are turned over after scaling (and back in the inverse); a
                 gripper that never moves takes its robot type's pooled range; a store packed with an
                 older gripper conversion is refused; on the sample, the reversed set reads open
                 where its jaws are open
  labels         the instruction rules on real community labels; the loader drops those episodes
                 by mode (off, drop, strict) and says how many
  cameras        the main-camera choice per community set; so100_cameras.csv and the manifest agree
                 (every kept set looked at, its camera one it has); the loader refuses a store packed
                 from a set's old camera or holding a set now left out
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
from sources import SOURCES, set_camera, source_step  # noqa: E402

# The test stores have no filter lists or calibration check, and these tests look at every row: the quality
# filters (on by default) are off here. test_v2_fixes.py tests them.
for _k in ("OPI_V2_FILTER", "OPI_V2_TRIM", "OPI_V2_IDLE", "OPI_V2_SO100_CALIB", "OPI_V2_SO100_SETS", "OPI_V2_SO100_RELATIVE"):
    os.environ[_k] = "off"
SAMPLE = Path(os.environ["OPI_V2_SAMPLE"]).expanduser() if os.environ.get("OPI_V2_SAMPLE") else None
_STORE = {}


# ---------- convert ----------
def test_convert():
    # Quaternion of roll 0.3, pitch -0.2, yaw 1.1 (fixed axes x, y, z).
    r, p, y = 0.3, -0.2, 1.1
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    q = np.array([[sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                   cr * cp * cy + sr * sp * sy]])
    assert np.allclose(C.quat_xyzw_to_rpy(q), [[r, p, y]], atol=1e-9)
    a = np.arange(10, dtype=float)[:, None]
    assert np.allclose(C.window_sum(a, 3)[:, 0], [0 + 1 + 2, 3 + 4 + 5, 6 + 7 + 8, 9])
    assert np.allclose(C.window_last(a, 3)[:, 0], [2, 5, 8, 9])
    # DROID: yaw crossing +-pi gives a small delta, not 2 pi; gripper turned over.
    L = 7
    cart = np.zeros((L, 6))
    cart[:, 0] = np.linspace(0, 0.6, L)
    cart[:, 5] = wrap_list = C.wrap(np.pi - 0.05 + 0.02 * np.arange(L))
    g = np.linspace(0, 1, L)
    st, act = C.droid(cart, g, g, 3)
    assert st.shape == (3, 7) and act.shape == (3, 7)
    assert np.allclose(act[0, 0], 0.3) and np.allclose(act[0, 5], 0.06, atol=1e-5), act[0]
    assert np.allclose(act[-1, :6], 0)                       # the last row: cut at the end
    assert np.allclose(st[:, 6], 1 - g[[0, 3, 6]]) and np.allclose(act[:, 6], 1 - g[[2, 5, 6]])
    assert abs(wrap_list[-1]) < np.pi
    # SO-100: joints in slots 0-4, slot 5 empty, gripper in slot 6, last target of the window.
    S = np.arange(12 * 6, dtype=float).reshape(12, 6)
    st, act = C.so100(S, S + 0.5, 6)
    assert st.shape == (2, 7) and np.all(st[:, 5] == 0) and np.allclose(st[1, [0, 6]], S[6, [0, 5]])
    assert np.allclose(act[0, [0, 6]], S[5, [0, 5]] + 0.5)
    assert C.DIM_MASK["so100"] == [True] * 5 + [False, True]
    # IPEC: Fractal's quaternion and closedness; BC-Z's pad dropped and closedness turned over.
    S8 = np.zeros((4, 8))
    S8[:, 6] = 1                                            # w = 1: no rotation
    S8[:, 7] = [0, 0.2, 0.9, 1]
    A7 = np.ones((4, 7))
    st, act = C.ipec_delta(S8, A7, 1, "fractal")
    assert np.allclose(st[:, 3:6], 0) and np.allclose(st[:, 6], [1, 0.8, 0.1, 0]) and np.allclose(act, 1)
    st, act = C.ipec_delta(np.c_[np.zeros((4, 6)), np.full(4, 7.0), [0.2, 0.4, 0.6, 0.8]], A7, 2, "bc_z")
    assert st.shape == (2, 7) and np.allclose(st[:, 6], [0.8, 0.4]) and np.allclose(act[:, :6], 0)      # the pose rests
    # Taco Play: the stored "gripper" (a joint angle) is ignored; the state's gripper is the previous
    # frame's command (the first frame takes its own).
    A = np.zeros((7, 7))
    A[:, 6] = [1, 1, 0, 0, 0, 1, 1]
    S8 = np.c_[np.zeros((7, 6)), np.zeros(7), np.linspace(-0.2, 0.4, 7)]
    st, act = C.ipec_delta(S8, A, 3, "taco_play")
    assert np.allclose(st[:, 6], [1, 0, 1]) and np.allclose(act[:, 6], [0, 1, 1])
    assert C.GRIPPER_STATE["franka_taco"] == "none"


# ---------- helpers for the real-sample tests ----------
def need_sample():
    if SAMPLE is None or not SAMPLE.exists():
        raise SkipTest("OPI_V2_SAMPLE is not set")


class SkipTest(Exception):
    pass


def sample_sets():
    from lerobot_io import LeRobotSet
    out = []
    for name, src in SOURCES.items():
        if src.kind == "bridge":
            continue
        base = SAMPLE / name
        roots = [base] if src.kind != "community" else sorted(p.parent for p in base.glob("*/*/meta"))
        for r in roots:
            if (r / "meta" / "info.json").exists():
                cam = set_camera(src, "/".join(r.parts[-2:]))
                ds = LeRobotSet(r, cameras=(cam,))
                eps = [e["episode_index"] for e in ds.episodes if ds.available(e["episode_index"], cam)]
                out.append((name, ds, eps, cam))
    return out


def packed_store() -> Path:
    """Pack every sample source once (3 episodes per set; DROID: those of its first files) into a
    temporary folder, with statistics."""
    if "root" in _STORE:
        return _STORE["root"]
    import pack_v2
    import stats_v2
    tmp = Path(tempfile.mkdtemp(prefix="opi-v2-test-"))
    for name in [n for n in SOURCES if SOURCES[n].kind != "bridge"]:
        src = SOURCES[name]
        if not (SAMPLE / (src.raw_from or name)).exists():
            continue
        out = tmp / name
        # droid_fail: the sample's failures have no instruction, so they are packed with empty text here
        plan = pack_v2.make_plan(src, SAMPLE, out, {"droid": 40, "droid_fail": 6, "soar_fail": 6}.get(name, 3),
                                 keep_unlabelled=name == "droid_fail")
        for k, units in enumerate(plan["shards"]):
            pack_v2.pack_shard(src, out, k, units, workers=1)
        pack_v2.finalize(src, out, plan)
        # Put one episode in val so both splits exist.
        import pyarrow.parquet as pq
        import pyarrow as pa
        t = pq.read_table(out / "meta" / "episodes.parquet").to_pylist()
        if all(r["split"] == "train" for r in t) and len(t) > 1:
            t[-1]["split"] = "val"
            pq.write_table(pa.Table.from_pylist(t), out / "meta" / "episodes.parquet")
        b = stats_v2.borrowed(out, tmp, Path(os.environ.get("OPI_DATA_ROOT", tmp / "no-bridge")))
        if b is not None:
            json.dump(b, open(out / "meta" / "stats.json", "w"))
        else:
            stats_v2.build(out)
    _STORE["root"] = tmp
    return tmp


# ---------- lerobot ----------
def test_lerobot():
    need_sample()
    from lerobot_io import column, decode_at, decode_range
    seen = set()
    for name, ds, eps, cam in sample_sets():
        seen.add(ds.version)
        src = SOURCES[name]
        ep = eps[0]
        t = ds.table(ep, ["observation.state"] if name != "droid" else ["observation.state.cartesian_position"])
        assert len(t) == ds.episode(ep)["length"]
        path, t0 = ds.video(ep, cam)
        L = ds.episode(ep)["length"]
        pick = [0, L // 2, L - 1]
        a = decode_range(path, t0, L, ds.fps, None, keep=pick)
        b = decode_at(path, t0, pick, ds.fps, None)
        for x, y in zip(a, b):
            assert x.shape == y.shape and np.array_equal(x, y), f"{name}: seek and forward decode differ"
        if ds.v3:
            # Each episode starts where the metadata says: across 6 boundaries the jump from one
            # episode's last frame to the next one's first is far larger than a step inside them.
            jumps, steps = [], []
            for e0, e1 in zip(eps[:6], eps[1:7]):
                p0, s0 = ds.video(e0, cam)
                p1, s1 = ds.video(e1, cam)
                if p0 != p1:
                    continue
                L0 = ds.episode(e0)["length"]
                last, prev_last = decode_at(p0, s0, [L0 - 1, L0 - 2], ds.fps, 64)
                first = decode_at(p1, s1, [0], ds.fps, 64)[0]
                jumps.append(np.abs(last.astype(float) - first).mean())
                steps.append(np.abs(last.astype(float) - prev_last).mean())
            assert jumps and np.median(jumps) > 3 * np.median(steps) + 1, (jumps, steps)
    assert {"v2.0", "v2.1", "v3.0"} <= seen, seen


# ---------- pack ----------
def test_pack():
    need_sample()
    import pyarrow.parquet as pq
    from PIL import Image
    from lerobot_io import LeRobotSet, decode_at
    root = packed_store()
    for info_path in sorted(root.glob("*/meta/info.json")):
        store = info_path.parent.parent
        info = json.load(open(info_path))
        name = info["source"]
        assert info["bad_episodes"] == 0, name
        et = pq.read_table(store / "meta" / "episodes.parquet").to_pylist()
        for e in et:
            assert e["n_rows"] == -(-e["length"] // e["step"]), e
        t = pq.read_table(store / "data" / "shard-0000.parquet").to_pylist()
        rows = [r for r in t if r["episode"] == et[0]["episode"]]
        assert [r["row"] for r in rows] == list(range(len(rows)))
        assert [r["frame"] for r in rows] == list(range(0, et[0]["length"], et[0]["step"]))
        # A stored JPEG against the frame decoded directly from the source video.
        e, r = et[0], rows[len(rows) // 2]
        src = SOURCES[name]
        assert e["camera"] == set_camera(src, e["set"])
        if src.kind == "soar_rlds":
            continue                                  # no video: SOAR stores JPEGs (test_soar)
        raw = SAMPLE / (src.raw_from or name)
        ds = LeRobotSet(Path(raw / e["set"]) if e["set"] else raw, cameras=(e["camera"],))
        path, t0 = ds.video(e["src_episode"], e["camera"])
        ref = decode_at(path, t0, [r["frame"]], ds.fps, 256)[0].astype(float)
        with open(store / "frames" / "shard-0000.tar", "rb") as f:
            f.seek(r["jpeg_offset"])
            got = np.asarray(Image.open(io.BytesIO(f.read(r["jpeg_size"]))).convert("RGB"), float)
        psnr = 10 * np.log10(255 ** 2 / max(1e-9, np.mean((got - ref) ** 2)))
        assert got.shape == (256, 256, 3) and psnr >= 30, (name, psnr)
    # A second run skips the finished shard.
    import pack_v2
    store = root / "taco_play"
    if store.exists():
        tar = store / "frames" / "shard-0000.tar"
        before = tar.stat().st_mtime_ns
        plan = json.load(open(store / "meta" / "plan.json"))
        pack_v2.pack_shard(SOURCES["taco_play"], store, 0, plan["shards"][0], workers=1)
        assert tar.stat().st_mtime_ns == before


# ---------- stats ----------
def test_stats():
    need_sample()
    from v2_frames import Normaliser
    root = packed_store()
    for p in sorted(root.glob("*/meta/stats.json")):
        st = json.load(open(p))
        assert st["from_split"] == "train" and st["keys"]
        assert min(st["inside_share"].values()) >= 0.9, st["inside_share"]
        key = next(iter(st["inside_share"]))
        n = Normaliser(st, key)
        e = st["keys"][st["fallback"].get(key, key)]
        a = (np.array(e["action"]["p01"]) + np.array(e["action"]["p99"])) / 2
        a[6] = 1.0 if st["gripper_action"] == "none" else a[6]
        back = n.action_inverse(n.action(a[None]))[0]
        assert np.allclose(back, a, atol=1e-4), (p, back, a)


# ---------- loader ----------
V2_KEYS = {"image": ((256, 256, 3), np.uint8), "past_images": ((5, 256, 256, 3), np.uint8),
           "past_valid": ((5,), np.bool_), "past_seconds": ((5,), np.float32), "state": ((7,), np.float32),
           "state_dim_mask": ((7,), np.bool_), "actions": ((8, 7), np.float32), "action_mask": ((8,), np.bool_),
           "action_dim_mask": ((7,), np.bool_), "prev_action": ((7,), np.float32)}


def check_sample(s, empty_text_ok=False):
    for k, (shape, dt) in V2_KEYS.items():
        assert k in s and s[k].shape == shape and s[k].dtype == dt, (k, getattr(s.get(k), "shape", None))
    assert isinstance(s["instruction"], str) and (s["instruction"] or empty_text_ok)
    assert s["embodiment"] in ("widowx", "google_robot", "franka", "so100", "so101")
    assert s["codes"] is None and s["reason"] is None
    v = s["value"]
    assert {"episode", "frame", "ep_len", "success", "key"} <= set(v)
    assert s["fps"] > 0 and abs(s["time"] - s["frame"] / s["fps"]) < 1e-9
    assert np.allclose(s["past_seconds"], [5, 4, 3, 2, 1])
    assert np.all(np.abs(s["actions"][:, :6]) <= 2) and np.all(np.abs(s["state"][:6]) <= 5)       # sources.ACTION_CLIP, STATE_CLIP


def test_loader():
    need_sample()
    import pyarrow.parquet as pq
    from v2_frames import V2Frames, V2Source
    root = packed_store()
    for info_path in sorted(root.glob("*/meta/info.json")):
        name = json.load(open(info_path))["source"]
        fr = V2Frames(name, "train", root=root)
        src = V2Source(fr)
        frames = {}
        for t in pq.read_table(root / name / "data" / "shard-0000.parquet", columns=["episode", "row", "frame"]).to_pylist():
            frames[(t["episode"], t["row"])] = t["frame"]
        et = {e["episode"]: e for e in pq.read_table(root / name / "meta" / "episodes.parquet").to_pylist()}
        for i in np.linspace(0, len(src) - 1, 7).astype(int):
            s = src.get(int(i))
            check_sample(s, empty_text_ok=name == "droid_fail")
            e = et[s["episode"]]
            # Past frames 1 s apart in real time: native frame numbers fps apart.
            rows, ok = fr.past(int(i))
            nat = [frames[(s["episode"], int(fr.frame[j]))] for j in rows]
            here = frames[(s["episode"], s["frame"])]
            for k, sec in enumerate([5, 4, 3, 2, 1]):
                if ok[k]:
                    assert abs((here - nat[k]) - sec * e["fps"]) <= e["step"] / 2 + 1e-9, (name, here, nat, e["fps"])
            p = src.partner(int(i))
            n = 2 if name == "fractal" else 4               # 0.8 s at 3 and at 5 Hz
            if p >= 0:
                assert fr.ep[p] == fr.ep[i] and fr.frame[p] == fr.frame[i] + n
            else:
                assert fr.frame[i] + n >= fr.row_len[i]
            if name == "fractal":
                assert s["fps"] == 3.0 and not s["action_mask"][5:].any()
            if name.startswith("so100"):
                assert not s["state_dim_mask"][5] and not s["action_dim_mask"][5]
                assert s["embodiment"] in ("so100", "so101")
        # Augmentation: one draw for all frames; draw None leaves the pictures alone.
        sys.path.insert(0, str(HERE.parent / "02-base-vla"))
        try:
            from batches import ImageAug
        except Exception:
            ImageAug = None
        if ImageAug is not None:
            a = V2Source(fr, augment=ImageAug(seed=0))
            assert np.array_equal(a.get(0)["image"], src.get(0)["image"])
            assert not np.array_equal(a.get(0, 3)["image"], src.get(0)["image"])


# ---------- mix ----------
class FakeBridge:
    """A Bridge-like source with get/partner and no fps, like the model side's BridgeV2Source."""

    def __init__(self, n_eps=5, length=12):
        self.ep = np.repeat(np.arange(n_eps), length)
        self.fr = np.tile(np.arange(length), n_eps)
        self.L = length

    def __len__(self):
        return len(self.ep)

    def partner(self, i):
        return i + 4 if self.fr[i] + 4 < self.L else -1

    def get(self, i, draw=None):
        return dict(episode=int(self.ep[i]), frame=int(self.fr[i]),
                    value=dict(episode=f"bridge/{self.ep[i]}", frame=int(self.fr[i]), ep_len=self.L, success=True,
                               key="widowx/demo"))


def test_mix():
    from v2_frames import V2Mix
    a, b = FakeBridge(5, 12), FakeBridge(20, 30)
    mix = V2Mix({"bridge": a, "other": b}, {"bridge": 0.7, "other": 0.3})
    assert abs(mix.share["bridge"] - 0.7) < 0.01 and len(mix) >= len(a) / 0.7
    seen = {0: set(), 1: set()}
    for i in range(len(mix)):
        k, row = mix.locate(i)
        seen[k].add(row)
        p = mix.partner(i)
        src = mix.sets[k]
        if p >= 0:
            k2, row2 = mix.locate(p)
            assert k2 == k and src.ep[row2] == src.ep[row] and src.fr[row2] == src.fr[row] + 4
        else:
            assert src.fr[row] + 4 >= src.L
    assert seen[0] == set(range(len(a))) and seen[1] == set(range(len(b)))
    s = mix.get(3)
    assert s["fps"] == 5.0 and s["time"] == s["value"]["frame"] / 5.0 and s["source"] == "bridge"
    if SAMPLE is not None and SAMPLE.exists():
        from v2_frames import build_mix
        os.environ.pop("OPI_V2_MIX", None)
        m = build_mix("train", root=packed_store(), bridge=False)
        for i in np.random.default_rng(0).integers(0, len(m), 20):
            g = m.get(int(i), int(i))
            check_sample(g, empty_text_ok=g["source"] == "droid_fail")


class FakeMulti:
    """Stands in for fast_refit.MultiFast: encode(chunk, robot) with a manifest of robots."""
    manifest = {"robots": {"franka": {"dim": 7, "tokenizer": "shared"}, "so100": {"dim": 6, "tokenizer": "shared"}}}

    def encode(self, chunk, robot):
        assert chunk.shape == (8, self.manifest["robots"][robot]["dim"]), chunk.shape
        return [int(abs(x) * 100) % 1024 for x in np.asarray(chunk).ravel()[:5]]


def test_fast_hook():
    need_sample()
    from v2_frames import RobotFast, V2Frames, V2Source, chunks
    root = packed_store()
    out = chunks("train", n=300, seed=0, root=root)
    for tag, arr in out.items():
        assert arr.dtype == np.float32 and arr.shape[:2] == (300, 8) and np.isfinite(arr).all()
        assert arr.shape[2] == (6 if tag.startswith("so10") else 7), (tag, arr.shape)
        assert np.abs(arr[..., :6]).max() <= 2
    assert {"franka", "google_robot"} <= set(out), set(out)
    fm = FakeMulti()
    for name, tag in (("droid", "franka"), ("so100_v1", "so100"), ("fractal", "google_robot")):
        if not (root / name).exists():
            continue
        s = V2Source(V2Frames(name, "train", root=root), fast=fm).get(0)
        if tag in fm.manifest["robots"]:
            assert isinstance(s["codes"], list) and all(0 <= c < 1024 for c in s["codes"])
        else:
            assert s["codes"] is None                 # a robot the tokenizer does not know
    assert RobotFast(fm, "franka").encode(np.zeros((8, 7))) == [0] * 5


class FakeSource(FakeBridge):
    """A FakeBridge with the frames attributes (f.ep, f.frame) that ReasonView reads."""

    def __init__(self, n_eps=5, length=12, tag="x"):
        super().__init__(n_eps, length)
        self.tag = tag
        self.f = type("F", (), {"ep": self.ep, "frame": self.fr})()

    def get(self, i, draw=None):
        return dict(super().get(i, draw), embodiment=self.tag, reason=None)


def fake_labels(episodes, length, every=4, task_every=8):
    rows = []
    for e in episodes:
        sub = None
        for fr in range(0, length, every):
            task = fr % task_every == 0
            sub = f"step {fr}" if task else sub
            rows.append(dict(episode_index=e, frame=fr, is_task=task, memory_in=f"<memory>{fr}</memory>" if task else None,
                             effort="high" if task else None, think=f"think {fr}" if task else None,
                             subtask=sub if task else None, memory_out=f"<memory>out {fr}</memory>" if task else None,
                             motion=f"motion {fr}", latest_subtask=sub))
    return rows


def test_reasoning_mix():
    """The per-robot reasoning shares (27% WidowX, 26.9% Franka, 15.4% Google robot, 15.4% SO-100/101, 15.3% YAM): reason_weights with every source, with some missing (a missing
    source's share stays with its robot, a missing robot's goes to the rest), with_reasoning (each
    view comes out of its source's own share, at most 75% of it), ReasonView (labelled rows only, partners inside the view,
    reason roles as v2.reason_at) and the draws of a V2Mix holding the views."""
    import v2_frames as F
    rw = F.reason_weights(F.REASON_MIX)
    assert all(abs(rw[k] - v) < 1e-12 for k, v in F.REASON_MIX.items()) and abs(sum(rw.values()) - 1) < 1e-12
    robot = {}
    for s, v in rw.items():
        robot[F.REASON_ROBOT[s]] = robot.get(F.REASON_ROBOT[s], 0) + v
    assert {k: round(v, 6) for k, v in robot.items()} == {"widowx": 0.567227, "franka": 0.141484, "so100/so101": 0.29129}
    up = 0.206 / 0.052                                                     # Fractal's 0.154 on the others' 0.052 (so100_v2, hydra and fmb are out too)
    assert set(F.REASON_MIX) == {"bridge", "so100_v1", "armnetbench", "molmoact_household", "molmoact_tabletop"}      # what the audit of 28 December left
    # Bridge, MolmoAct Household and so100_v1 only (DROID, Fractal and YAM give none since 27 December, FMB since the 28th): Franka keeps its share (all Household), SO-100/101 too.
    rw = F.reason_weights(["bridge", "droid", "fmb", "molmoact_household", "fractal", "so100_v1", "bc_z"])
    assert set(rw) == {"bridge", "molmoact_household", "so100_v1"}
    for s, v in (("bridge", 0.27), ("molmoact_household", 0.017 * up), ("so100_v1", 0.035 * up)):
        assert abs(rw[s] - v / 0.476) < 1e-12
    rw = F.reason_weights(["molmoact_household", "molmoact_tabletop"])
    assert abs(rw["molmoact_household"] - 0.012 / 0.017) < 1e-12 and abs(rw["molmoact_tabletop"] - 0.005 / 0.017) < 1e-12
    assert F.reason_weights(["bc_z", "droid", "fractal", "yam_abc", "yam_molmoact", "hydra", "fmb"]) == {}

    os.environ.pop("OPI_V2_REASON_SHARE", None)
    os.environ.pop("OPI_V2_FAILURES", None)
    # every view comes out of its own source's share: sources, robots and failures keep the table's
    base = F.DEFAULT_MIX
    for table, share, labelled in ((base, F.REASON_SHARE, ["bridge", "molmoact_household", "so100_v1"]),
                                   (base, F.REASON_SHARE, list(F.REASON_MIX)),
                                   (F.COOLDOWN_MIX, F.REASON_SHARE_COOLDOWN, list(F.REASON_MIX))):
        w = F.with_reasoning(table, labelled, share)
        assert abs(sum(w.values()) - 1) < 1e-9
        for k, v in table.items():
            view = w.get(k + "+reason", 0.0)
            assert abs(w[k] + view - v) < 1e-12 and view <= 0.75 * v + 1e-12, (k, w[k], view, v)
        views = {k: v for k, v in w.items() if k.endswith("+reason")}
        asked = min(share, 0.75 * sum(table[k] for k in labelled))        # less than `share` when every view is at its cap
        assert len(views) == len(labelled) and abs(sum(views.values()) - asked) < 1e-9, (labelled, share, views)
    w = F.with_reasoning(base, ["bridge", "molmoact_household", "so100_v1"], 0.05)             # no cap binds: the split as asked
    assert abs(w["bridge+reason"] / w["so100_v1+reason"] - 0.27 / (0.035 * up)) < 1e-9
    w = F.with_reasoning(base, list(F.REASON_MIX))                  # Bridge's 56.7% does not fit
    assert abs(w["bridge+reason"] - 0.75 * base["bridge"]) < 1e-12
    assert "droid+reason" not in w and w["droid"] == base["droid"] and "yam_abc+reason" not in w and w["yam_abc"] == base["yam_abc"] and "fractal+reason" not in w and w["fractal"] == base["fractal"]
    w = F.with_reasoning({"molmoact_household": 0.5, "so100_v1": 0.5}, ["molmoact_household", "so100_v1"], 0.9)      # no room for 0.9
    assert abs(w["molmoact_household+reason"] - 0.375) < 1e-9 and abs(w["so100_v1+reason"] - 0.375) < 1e-9
    assert F.with_reasoning(base, ["bc_z"]) == base
    os.environ["OPI_V2_REASON_SHARE"] = "0.05"
    try:
        assert abs(sum(v for k, v in F.with_reasoning(base, ["bridge", "so100_v1", "so100_v2"]).items() if k.endswith("+reason")) - 0.05) < 1e-12
    finally:
        os.environ.pop("OPI_V2_REASON_SHARE")

    # ReasonView: episodes 1 and 3 of 5 are labelled.
    src = FakeSource(5, 12, "widowx")
    view = F.ReasonView(src, fake_labels([1, 3], 12))
    assert len(view) == 24 and set(src.ep[view.rows].tolist()) == {1, 3}
    for i in range(len(view)):
        p = view.partner(i)
        row = view.rows[i]
        if src.fr[row] + 4 < 12:
            assert src.ep[view.rows[p]] == src.ep[row] and src.fr[view.rows[p]] == src.fr[row] + 4
        else:
            assert p == -1
    s = view.get(0)
    assert s["reason"]["role"] == "task" and s["reason"]["think"] == "think 0" and s["episode"] == 1
    assert view.get(4)["reason"]["role"] == "motion" and view.get(4)["reason"]["latest_subtask"] == "step 0"
    c = view.get(5)["reason"]
    assert c["role"] == "context" and c["memory_in"] == "<memory>out 0</memory>" and c["motion"] == "motion 4"
    assert src.get(int(view.rows[0]))["reason"] is None          # the plain source stays unlabelled
    try:                                                         # the model side's reason_at, when torch is here
        sys.path.insert(0, str(HERE.parent / "02-base-vla"))
        import v2 as W
        idx = F.reason_index(fake_labels([1], 12))
        for j in range(12):
            assert F.reason_at(idx[1], j) == W.reason_at(W.index_reasoning(fake_labels([1], 12))[1], j)
    except ImportError:
        pass

    # A V2Mix with the views: the reasoning draws split 56.7 / 14.1 / 29.1.
    names = {"bridge": "widowx", "molmoact_household": "franka", "so100_v1": "so100"}
    sources = {}
    for k, (n, tag) in enumerate(names.items()):
        sources[n] = FakeSource(10 + 5 * k, 12, tag)
        sources[n + "+reason"] = F.ReasonView(sources[n], fake_labels(range(2 + k), 12))
    w = F.with_reasoning({"bridge": 0.3, "molmoact_household": 0.18, "so100_v1": 0.15}, list(names), share=0.3)
    mix = F.V2Mix(sources, w)
    got = {}
    for i in range(len(mix)):
        s = mix.get(i)
        if s["reason"] is not None:
            got[s["embodiment"]] = got.get(s["embodiment"], 0) + 1
    tot = sum(got.values())
    assert abs(tot / len(mix) - 0.3) < 0.01, tot / len(mix)
    for tag, want in (("widowx", 0.27 / 0.476), ("franka", 0.017 * up / 0.476), ("so100", 0.035 * up / 0.476)):      # no cap binds
        assert abs(got[tag] / tot - want) < 0.01, (tag, got[tag] / tot, want)


def test_reason_tables_are_lazy():
    """The packers' images hold the loader and not reason_ends.py: v2_frames is imported there without it, and only a mix with reasoning asks for it (test_habit.test_image has a whole such image)."""
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); sys.modules['reason_ends'] = None\nimport v2_frames as F\nassert not {'REASON_MIX', 'REASON_ROBOT'} & set(vars(F)) and F.DEFAULT_MIX and F.V2Frames\n"
            "try:\n    F.REASON_MIX\nexcept ModuleNotFoundError as e:\n    assert 'reason_ends' in str(e)\nelse:\n    raise SystemExit('REASON_MIX without reason_ends')\n"
            "del sys.modules['reason_ends']\nassert F.REASON_MIX is F.reason_tables()[0] is F.REASON_MIX and F.REASON_ROBOT is F.reason_tables()[1] and set(F.REASON_MIX) == set(F.REASON_ROBOT)\n"
            "try:\n    F.no_such_name\nexcept AttributeError:\n    print('fine')" % str(HERE))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip().endswith("fine"), p.stderr[-2000:]


def fractal_on():
    """The shares as if Fractal's reasoning were switched on: it has the most repeats to limit."""
    from unittest import mock
    import v2_frames as F
    down = {s: w * 0.052 / 0.206 for s, w in F.REASON_MIX.items() if s != "bridge"}                 # the others give Fractal's share back
    both = mock.patch.dict(F.REASON_MIX, down, fractal=0.154 / 0.476), mock.patch.dict(F.REASON_ROBOT, fractal="google_robot")
    return both if "fractal" not in F.REASON_MIX else (mock.patch.dict(F.REASON_MIX), mock.patch.dict(F.REASON_ROBOT))


def test_reason_families():
    """The second round of labels (25 Dec; its rows as planned, less the chains expected to fail): no row above 12 passes,
    and with REASON_SHARE at 0.12 and 0.15 the Google and SO-100/101 families had reasoning on 23 to 26% of
    their draws. Since 28 Dec Franka has it on 0.6% (DROID, FMB and Hydra give none), SO-100/101 on 10% (so100_v2 and so100_v3 give none), Google and YAM on none, and 0.12 and 0.15 change next to nothing: the views are at their limits. Plain draws are not counted here; with them the shares are lower (V2.md, section 5f)."""
    import v2_frames as F
    rows = dict(bridge=806_211, hydra=157_873, fmb=99_939, molmoact_household=15_313, molmoact_tabletop=4_942, fractal=739_614,
                so100_v1=158_100, so100_v2=158_100, so100_v3=272_800, armnetbench=59_334)
    family = {g: list(F.MIX_GROUPS[g]) for g in ("Franka", "Google", "SO-100/101")} | {"YAM": ["yam_abc", "yam_molmoact"]}
    env = {"OPI_V2_REASON_SHARE": "0.12", "OPI_V2_REASON_SHARE_COOLDOWN": "0.15"}
    for setting in ({}, env):
        os.environ.update(setting)
        try:
            keep = F.reason_keep(F.DEFAULT_MIX, rows, 12.0)
            main = F.scale_reasoning(F.with_reasoning(F.DEFAULT_MIX, list(rows), F.reason_share()), keep)
            cool = F.scale_reasoning(F.with_reasoning(F.COOLDOWN_MIX, list(rows), F.reason_share(cooldown=True)), keep)
        finally:
            for k in setting:
                os.environ.pop(k)
        both = lambda a, b, k: 0.88 * a.get(k, 0.0) + 0.12 * b.get(k, 0.0)
        assert all(F.view_passes(main[s + "+reason"], cool[s + "+reason"], n, **F.REASON_RUN) < 12 + 1e-9 for s, n in rows.items() if s in F.REASON_MIX)
        for g, names in family.items():
            part = sum(both(main, cool, s + "+reason") for s in names) / sum(both(F.DEFAULT_MIX, F.COOLDOWN_MIX, s) for s in names)
            # YAM, DROID, Fractal, so100_v3, FMB and Hydra give no reasoning, and MolmoAct's rows are few
            lo, hi = {"Franka": (0.005, 0.007), "SO-100/101": (0.09, 0.11)}.get(g, (-1, 1e-9))
            assert lo < part < hi, (g, part)


def test_reason_passes():
    """The limit on repeats (25 Dec): over the launch run, both phases counted, no labelled row is drawn more than 12
    times; the views above it come down by one factor in both phases, their own source's plain samples take the draws,
    and nothing else moves. With the counts of the full stores, and through build_mix's V2Mix."""
    import v2_frames as F
    assert F.REASON_PASSES == F.reason_limit() == 16                    # decided on 27 December; 12 is given by hand below
    one, two = fractal_on()
    with one, two:
        rows = dict(bridge=806_211, fractal=151_614, molmoact_household=15_313, molmoact_tabletop=4_942,
                    armnetbench=59_334)                                   # the training split, 25 Dec
        base, cool = F.DEFAULT_MIX, F.COOLDOWN_MIX
        was = F.with_reasoning(base, list(rows), F.REASON_SHARE), F.with_reasoning(cool, list(rows), F.REASON_SHARE_COOLDOWN)
        keep = F.reason_keep(base, rows, 12.0)
        now = [F.scale_reasoning(w, keep) for w in was]
        passes = lambda w, s: F.view_passes(w[0][s + "+reason"], w[1][s + "+reason"], rows[s], **F.REASON_RUN)
        assert set(keep) == {s for s in rows if passes(was, s) > 12} >= {"fractal", "molmoact_household", "molmoact_tabletop"}
        assert passes(was, "fractal") > 80 and F.REASON_RUN == dict(steps=750_000, batch=256, cooldown=0.12)
        for s in rows:
            assert abs(passes(now, s) - min(12.0, passes(was, s))) < 1e-9, (s, passes(now, s))
        for w, before, table in zip(now, was, (base, cool)):
            assert abs(sum(w.values()) - 1) < 1e-9
            for k, v in table.items():
                assert abs(w[k] + w.get(k + "+reason", 0.0) - v) < 1e-12                  # every source's share
                assert k in keep or w[k] == before[k]                                     # the others as they were
        # more labels of a source raise its own limit and move no other's; enough of them lift it
        more = F.reason_keep(base, {**rows, "fractal": 3 * rows["fractal"]}, 12.0)
        assert abs(more["fractal"] - 3 * keep["fractal"]) < 1e-9 and all(abs(more[s] - keep[s]) < 1e-9 for s in keep if s != "fractal")
        assert "fractal" not in F.reason_keep(base, {**rows, "fractal": 20 * rows["fractal"]}, 12.0)
        assert F.reason_keep(base, rows, 0) == {} and F.reason_keep(base, {}, 12.0) == {}

        # with the sizes of the sources a labelled row's plain draws count too: 12 in all, not 12 on top of them (25 Dec)
        size = dict(bridge=1_900_000, fractal=3_711_968, droid=6_495_653, molmoact_household=325_807, molmoact_tabletop=122_052, fmb=470_495,
                    hydra=170_696, armnetbench=61_550)
        whole = {s: F.view_passes(base[s], cool[s], size[s], **F.REASON_RUN) for s in rows}
        less = F.reason_keep(base, rows, 12.0, size)
        now = [F.scale_reasoning(w, less) for w in was]
        for s, n in rows.items():
            plain = F.view_passes(now[0][s], now[1][s], size[s], **F.REASON_RUN)
            free = whole[s] + passes(was, s) * (1 - n / size[s])                          # without a limit
            assert abs(passes(now, s) + plain - min(12.0, free)) < 1e-9 and less.get(s, 1) <= keep.get(s, 1), (s, passes(now, s), plain, free)
        assert whole["molmoact_tabletop"] > 9 and passes(now, "molmoact_tabletop") < 3
        assert F.reason_keep(base, {"molmoact_household": 100}, 12.0, {"molmoact_household": 200_000}) == {"molmoact_household": 0.0}         # its plain draws alone pass 12
        assert F.reason_keep(base, {"molmoact_household": 200_000}, 12.0, {"molmoact_household": 200_000}) == {}               # every row is labelled: a view changes nothing

        # as build_mix makes it: the pool's own slots, the cool-down from the same factors, the table train.py prints
        src = {n: FakeSource(10, 12, n) for n in ("so100_v1", "bridge")}
        src["so100_v1+reason"] = F.ReasonView(src["so100_v1"], fake_labels(range(4), 12))
        t = {"so100_v1": 0.5, "bridge": 0.5}
        m = F.V2Mix(src, F.scale_reasoning(F.with_reasoning(t, ["so100_v1"], 0.25), {"so100_v1": 0.4}))
        m.table, m.reason_keep = t, {"so100_v1": 0.4}
        c = m.cooldown()
        assert abs(m.share["so100_v1+reason"] - 0.1) < 0.01 and abs(c.share["so100_v1+reason"] - 0.35 * 0.4) < 0.01
        assert c.reason_keep == m.reason_keep and abs(c.share["so100_v1"] + c.share["so100_v1+reason"] - 0.5) < 0.01
        lines = m.reason_table(750_000, 256, 0.12)
        assert "750,000 steps of 256" in lines[0] and "WARNING above the limit" in lines[2] and len(lines) == 4, lines
        v, p, x = (float(k.replace(",", "")) for k in lines[2].split("%")[-1].split("<-")[0].split())
        assert abs(v + p - x) < 0.11 and p > 0 and "plain" in lines[1], lines


def test_robot_mix():
    """The launch mix by group (24 Dec): the table's numbers, and the cool-down: the value pool at 4%, human video at
    4.5%, the demonstrations from 75 to 91.5%, each source by the same factor, WidowX included."""
    import v2_frames as F
    one, two = fractal_on()
    with one, two:

        def groups(w):
            by = {}
            for k, v in w.items():
                by[F.group_of(k)] = by.get(F.group_of(k), 0.0) + v
            return by
        want = {"Franka": 0.200925, "Google": 0.12787, "WidowX": 0.06137, "SO-100/101": 0.10963, "Bimanual": 0.250205, "Human video": 0.15,
                "Value pool": 0.10}
        got = groups(F.DEFAULT_MIX)
        assert set(got) == set(want) and all(abs(got[k] - v) < 1e-9 for k, v in want.items()), got
        assert abs(sum(F.DEFAULT_MIX.values()) - 1) < 1e-9
        # 28 Dec: four new stores; every other robot source gave up a twentieth, so their ratios are those of 26 December
        new, was = {"galaxea": 0.0145, "habit": 0.0145, "raiden_teleop": 0.0085, "raiden_paired": 0.005}, {
            "droid": 0.1653, "molmoact_household": 0.0157, "fmb": 0.0195, "molmoact_tabletop": 0.0061, "hydra": 0.0049, "fractal": 0.1082, "bc_z": 0.0264,
            "bridge": 0.0584, "bridge_ivy": 0.0062, "so100_v1": 0.0235, "so100_v2": 0.024, "so100_v3": 0.0649, "armnetbench": 0.003, "yam_abc": 0.1035,
            "fineart": 0.057, "agibot": 0.0442, "yam_molmoact": 0.0192, "soar": 0.0523, "roboarena_paired": 0.0164, "robocolosseum_franka": 0.0183,
            "robocolosseum_yam": 0.0075, "armnetbench_fail": 0.0055}
        assert {n for n, v in F.DEFAULT_MIX.items() if v > 0} == {*new, *was, *F.MIX_GROUPS[F.HUMAN]}
        assert all(F.DEFAULT_MIX[n] == v for n, v in new.items()) and all(abs(F.DEFAULT_MIX[n] - 0.95 * v) < 1e-12 for n, v in was.items())
        cool = groups(F.COOLDOWN_MIX)
        assert abs(sum(cool.values()) - 1) < 1e-9 and abs(cool["Value pool"] - 0.04) < 1e-9 and abs(cool["Human video"] - 0.045) < 1e-9
        for k, v in F.DEFAULT_MIX.items():
            f = {"Value pool": 4 / 10, "Human video": 4.5 / 15}.get(F.group_of(k), 91.5 / 75)
            assert abs(F.COOLDOWN_MIX[k] - f * v) < 1e-9, k
        small = F.cooldown_weights({"droid": 0.97, "egodex": 0.01, "soar": 0.02})          # already under the caps: left alone
        assert abs(small["egodex"] - 0.01) < 1e-9 and abs(small["soar"] - 0.02) < 1e-9
        # the groups agree with the roles and robots of the sources this checkout has
        from dataclasses import replace
        for n in F.DEFAULT_MIX:
            if n in F.SOURCES:
                assert (F.SOURCES[n].role == "value") == F.is_failure(n), n
        assert F.group_of("soar_fail") == "Value pool" and F.group_of("droid+reason") == "Franka" and F.group_of("drold") == "?"
        F.SOURCES["_h"] = replace(F.SOURCES["droid"], name="_h", role="video_only")      # human video is no failure
        try:
            assert F.group_of("_h") == "Human video" and not F.is_failure("_h")
        finally:
            del F.SOURCES["_h"]
        # V2Mix.cooldown: the same sources reweighted, more reasoning, failures at 4% of the draws
        sources = {n: FakeSource(10, 12, n) for n in ("bridge", "droid", "fractal", "soar")}
        sources["fractal+reason"] = F.ReasonView(sources["fractal"], fake_labels(range(4), 12))
        table = {n: F.DEFAULT_MIX[n] for n in sources if n in F.DEFAULT_MIX}
        mix = F.V2Mix(sources, F.with_reasoning(table, ["fractal"]))
        mix.table = table
        c = mix.cooldown()
        assert abs(c.share["soar"] - 0.04) < 0.005 and mix.share["soar"] > 0.05, c.share
        assert abs(c.share["droid"] / c.share["bridge"] - 16.53 / 5.84) < 0.03
        assert c.share["fractal+reason"] > mix.share["fractal+reason"] and c.sets[0] is mix.sets[0]
        assert any("WidowX" in x and "reasoning" in x for x in c.describe())


def test_regroup():
    """Missing sources: their share stays in their group while one of it is here, and only an empty group's share
    goes to the other groups; so no Bimanual share reaches Bridge while one two-arm store is here."""
    import v2_frames as F

    def groups(w):
        by = {}
        for k, v in w.items():
            by[F.group_of(k)] = by.get(F.group_of(k), 0.0) + v
        return by
    full, base = groups(F.DEFAULT_MIX), F.DEFAULT_MIX
    assert all(abs(F.regroup(base, base)[k] - v) < 1e-12 for k, v in base.items())
    r = F.regroup(base, [n for n in base if not n.startswith("yam")])                # no YAM: the other two-arm sets
    assert abs(r["bridge"] - base["bridge"]) < 1e-12 and all(abs(groups(r)[g] - v) < 1e-9 for g, v in full.items())
    assert abs(r["fineart"] - 0.250205 * 0.05415 / 0.13364) < 1e-9 and "yam_abc" not in r
    two = [n for n in base if F.group_of(n) != "Bimanual"]                           # no two-arm set at all
    r = F.regroup(base, two)
    assert abs(sum(r.values()) - 1) < 1e-9
    assert all(abs(r[n] - base[n] / (1 - full["Bimanual"])) < 1e-9 for n in two)
    r = F.regroup(base, ["bridge", "soar", "egodex"])
    assert abs(r["bridge"] - 0.06137 / 0.31137) < 1e-9 and abs(r["soar"] - 0.10 / 0.31137) < 1e-9
    assert F.regroup(base, ["sim_practice", "bridge"])["sim_practice"] == 0.0        # at 0 it does not hold its group


def test_mix_drift():
    """The launch guard: the approved mix passes in both phases, with reasoning views counted in their source; a source
    above 1.5 times or a group above 1.25 times its share stops the run unless it is allowed; so does any missing source
    of the mix, however small, and any source of REASON_MIX without labels; $OPI_V2_MIX does not move the target."""
    import v2_frames as F

    def mix(names, labelled=(), table=None):
        src = {n: FakeSource(10, 12, n) for n in names}
        t = F.regroup(table or F.DEFAULT_MIX, src)
        src.update({n + "+reason": F.ReasonView(src[n], fake_labels(range(4), 12)) for n in labelled})
        m = F.V2Mix(src, F.with_reasoning(t, list(labelled)))
        m.table, m.target = t, dict(F.DEFAULT_MIX)
        return m
    every = [n for n, v in F.DEFAULT_MIX.items() if v > 0]
    m = mix(every, F.REASON_MIX)
    text = F.check_drift({"main mix": m, "cool-down": m.cooldown()})
    assert "no share is too high" in text and "too high\n" not in text.replace("no share is too high", "")
    line = next(x for x in text.splitlines() if x.split()[:1] == ["bridge"])
    assert line.split()[1:] == ["5.55%", "5.55%", "1.00x"], line                  # source and view together
    # any one source gone: refused by name, also where the others stay under the limits (hydra: 2% more for Franka)
    high = lambda bad: [b for b in bad if " gets " in b]
    for gone in every:
        _, bad = mix([n for n in every if n != gone]).drift()
        assert any(b.startswith(f"{gone} is missing") for b in bad), (gone, bad)
    m = mix([n for n in every if n != "hydra"])
    assert high(m.drift()[1]) == [] and any(b.startswith("hydra is missing") for b in m.cooldown().drift()[1])
    try:
        F.check_drift({"main mix": m})
        raise AssertionError("a mix without hydra was let through")
    except SystemExit as e:
        assert "hydra is missing: its target is 0.47%" in str(e)
    # labels: a source of REASON_MIX without its view, in both phases
    m = mix(every, [n for n in F.REASON_MIX if n != "so100_v1"])
    m.no_labels = ["so100_v1"]
    for phase in (m, m.cooldown()):
        assert phase.drift()[1] == ["so100_v1 has no reasoning labels, and 25.8% of the reasoning draws are to come from it"]
    # both YAM sets gone: the other five two-arm sets at 1.87 times, their group as it was
    m = mix([n for n in every if not n.startswith("yam")])
    bad = high(m.drift()[1])
    assert [b.split()[0] for b in bad] == ["fineart", "agibot", "galaxea", "habit", "raiden_teleop"] and bad[0].startswith("fineart gets 10.1") and all("1.87x" in b for b in bad), bad
    # human video without holoassist: the other four within the limit; without Human-1M's two sources (10 of the 15
    # points) the other three get three times their share, in both phases
    assert "ssv2" not in every and high(mix([n for n in every if n != "holoassist"]).drift()[1]) == []
    m = mix([n for n in every if not n.startswith("human1m")])
    for phase in (m, m.cooldown()):
        bad = high(phase.drift()[1])
        assert len(bad) == 3 and bad[0].startswith("egodex gets") and all("3.00x" in x for x in bad), bad
    # two groups gone: every group at 1.67 times, and with it each source
    m = mix([n for n in every if F.group_of(n) not in ("Bimanual", "Human video")])
    _, bad = m.drift()
    assert sum(b.startswith("group ") for b in bad) == 5 and all("1.67x" in b for b in bad if b.startswith("group")), bad
    try:
        F.check_drift({"main mix": m})
        raise AssertionError("a drifted mix was let through")
    except SystemExit as e:
        assert "group Franka gets 33.5" in str(e) and "--allow-mix-drift" in str(e) and "target" in str(e)
    assert "WARNING --allow-mix-drift" in F.check_drift({"main mix": m}, allow=True)
    # another table is a drift too, and a source at 0 in the approved mix may not come back unseen
    _, bad = mix(every + ["roboarena_fail"], table={**F.DEFAULT_MIX, "roboarena_fail": 0.01}).drift()
    assert any(b.startswith("roboarena_fail") and "its target is 0" in b for b in bad), bad


def test_mix_contents():
    """What a resume compares (V2Mix.contents, train.settle_mix): the same sources give the same hash however they are
    built; another row count, other rows of the same count or other weights give another; and substitute() names
    another row of the same source, the same one for the same generator."""
    import v2_frames as F
    w = {"droid": 0.6, "bridge": 0.4}
    mk = lambda n=10, w=w: F.V2Mix({"droid": FakeSource(n, 12, "droid"), "bridge": FakeBridge(5, 12)}, w)
    m = mk()
    assert m.contents() == mk().contents() and m.contents()["rows"] == {"droid": len(m.sets[0]), "bridge": len(m.sets[1])}
    other = mk()
    other.sets[1].f = type("f", (), dict(ep=np.arange(60) // 12, frame=np.arange(60)[::-1]))()
    hashes = {x.contents()["hash"] for x in (m, mk(11), mk(w={"droid": 0.5, "bridge": 0.5}), other)}
    assert len(hashes) == 4, hashes
    for i in (0, len(m) - 1, m.partner(0)):
        j, j2 = (m.substitute(i, np.random.default_rng(3)) for _ in range(2))
        assert j == j2 and m.locate(j)[0] == m.locate(i)[0] and len(m) <= j < m.span
        assert m.get(j)["source"] == m.get(i)["source"]


def test_empty_split_only():
    """build_mix leaves out a store with nothing in the split (EmptySplit) and stops on any other error of a store,
    which it used to take for an empty one."""
    import tempfile
    from unittest import mock
    import v2_frames as F
    assert issubclass(F.EmptySplit, ValueError)
    with tempfile.TemporaryDirectory() as tmp:
        for n in ("droid", "fractal"):
            (Path(tmp) / n / "meta").mkdir(parents=True)
            (Path(tmp) / n / "meta" / "stats.json").write_text("{}")
        for err, needs in ((F.EmptySplit("droid: no train episodes"), "no weight on any of"),
                           (ValueError("droid: rows are not 0..n-1 in order"), "rows are not")):
            with mock.patch.object(F, "V2Frames", side_effect=err):
                try:
                    F.build_mix("train", None, root=tmp, bridge=False)
                    raise AssertionError("no error")
                except ValueError as e:
                    assert needs in str(e), e


def test_subsampled_mix():
    """A source too large for the pool (MAX_POOL) at its share: its slots walk its rows at a stride, its TD
    partners are still the rows 4 later (not lost), and FrameSkip's kept rows are the exact ones; the
    pool's own indices, and a source that fits, are as before."""
    import v2_frames as F

    class Big(FakeBridge):
        f = None

        def importance_map(self, ratio, mode):
            return np.minimum(np.arange(len(self)) // 5 * 5 + 5, len(self) - 1), dict(pruned=True)
    a, b = FakeBridge(5, 12), Big(50, 12)
    mix = F.V2Mix({"bridge": a, "big": b}, {"bridge": 0.6, "big": 0.4}, max_pool=300)
    assert mix.subsampled == ["big"] and mix.span == len(mix) + len(a) + len(b)
    n = 0
    for i in range(len(mix)):
        k, row = mix.locate(i)
        p, src = mix.partner(i), mix.sets[k]
        assert (p >= 0) == (src.fr[row] + 4 < 12)
        if p >= 0:
            k2, row2 = mix.locate(p)
            assert k2 == k and row2 == row + 4 and (p < len(mix)) == (k == 0)
            assert mix.get(p)["frame"] == mix.get(i)["frame"] + 4 and mix.get(p)["source"] == mix.names[k]
            n += k == 1
    assert n > 50
    snap, _ = mix.frame_importance(0.2)
    for i in range(len(mix)):
        k, row = mix.locate(i)
        assert mix.locate(int(snap[i])) == (k, row if k == 0 else int(b.importance_map(0.2, "snap")[0][row]))


def test_weights():
    from v2_frames import mix_weights
    w = mix_weights({"a": 1e6, "b": 1e4})
    assert abs(w["a"] / w["b"] - 100 ** 0.43) < 1e-6 and abs(sum(w.values()) - 1) < 1e-9
    w = mix_weights({"a": 1e6, "b": 1e4, "c": 1e5}, floor={"b": 0.3}, cap={"a": 0.4})
    assert abs(w["b"] - 0.3) < 1e-9 and abs(w["a"] - 0.4) < 1e-9 and abs(sum(w.values()) - 1) < 1e-9


# ---------- real failures (stage 5) ----------
def test_failure_mix():
    """The failures in DEFAULT_MIX: 10% of all draws, at the table's shares; $OPI_V2_FAILURES=off takes them out.
    reference_times: the task's median success length with 5 or more, else the source's; value-only
    sources never shape the FAST tokenizer; a source without other_instruction gives None through V2Mix."""
    import v2_frames as F
    from v2_frames import V2Mix, reference_times
    os.environ.pop("OPI_V2_FAILURES", None)
    fail = {k: v for k, v in F.DEFAULT_MIX.items() if F.is_failure(k)}
    assert fail == {"droid_fail": 0.0, "soar": 0.049685, "roboarena_paired": 0.01558, "robocolosseum_franka": 0.017385,
                    "robocolosseum_yam": 0.007125, "armnetbench_fail": 0.005225, "raiden_paired": 0.005, "roboarena_fail": 0.0, "sim_practice": 0.0}
    assert F.without_failures(F.DEFAULT_MIX) == F.DEFAULT_MIX
    os.environ["OPI_V2_FAILURES"] = "off"
    try:
        assert F.without_failures(F.DEFAULT_MIX) == {k: v for k, v in F.DEFAULT_MIX.items() if k not in fail}
    finally:
        os.environ.pop("OPI_V2_FAILURES")
    sec = {e: 10.0 + e for e in range(6)}
    sec[6] = 100.0
    t = reference_times(sec, {e: "a" if e < 5 else "b" for e in sec}, {e: True for e in sec})
    assert t[0] == 12.0 and t[5] == float(np.median(list(sec.values())))
    assert reference_times({1: 5.0, 2: 7.0}, {}, {1: False, 2: False}) == {1: 6.0, 2: 6.0}
    assert {SOURCES[n].role for n in ("droid_fail", "soar_fail")} == {"value"}
    assert SOURCES["droid_fail"].key_family == "droid" and not SOURCES["soar_fail"].redistribute
    mix = V2Mix({"bridge": FakeBridge(5, 12)}, {"bridge": 1.0})
    assert mix.other_instruction(0, 1) is None


def test_failures_packed():
    """droid_fail from the sample: every episode a failure, value only, ranked with DROID (key
    franka/droid), DROID's statistics, t_ref from DROID's successes; the samples keep the contract."""
    need_sample()
    from v2_frames import V2Frames, V2Source
    root = packed_store()
    if not (root / "droid_fail").exists() or not (root / "droid").exists():
        raise SkipTest("no DROID sample")
    info = json.load(open(root / "droid_fail" / "meta" / "info.json"))
    assert info["role"] == "value" and info["family"] == "droid" and info["failures"] == info["episodes"] > 0
    st = json.load(open(root / "droid_fail" / "meta" / "stats.json"))
    ref = json.load(open(root / "droid" / "meta" / "stats.json"))
    assert st["stats_from"] == "droid" and st["keys"]["droid_fail"] == ref["keys"]["droid"]
    fr = V2Frames("droid_fail", "train", root=root)
    ok = V2Frames("droid", "train", root=root)
    s = V2Source(fr).get(0, 3)
    check_sample(s, empty_text_ok=True)          # the sample's failures carry no instruction
    v = s["value"]
    assert v["success"] is False and v["bc"] is False and v["key"] == "franka/droid" and v["domain"] == "real"
    import pyarrow.parquet as pq
    d = pq.read_table(root / "droid" / "meta" / "episodes.parquet").to_pylist()
    med = float(np.median([(r["n_rows"] - 1) / (r["fps"] / r["step"]) for r in d]))
    assert abs(v["t_ref"] - med) < 1e-6, (v["t_ref"], med)
    s2 = V2Source(ok).get(0, 3)
    assert s2["value"]["success"] is True and s2["value"]["bc"] is True and s2["value"]["key"] == "franka/droid"
    alt = ok.other_instruction(0, 5)
    assert alt is None or alt != ok.task[int(ok.ep[0])]


def _soar_episode(n: int, text: str, success: int = 0, grip_scale: float = 1.0, seed: int = 0) -> bytes:
    """One synthetic SOAR record: n steps, state a smooth walk (yaw across +-pi), random commanded
    actions, 256 x 256 JPEGs, a goal image per step (dropped by compaction)."""
    from PIL import Image
    import tfrecord_io as T
    rng = np.random.default_rng(seed)
    st = np.zeros((n, 7))
    st[:, :3] = 0.3 + np.cumsum(rng.normal(0, 0.01, (n, 3)), 0)
    st[:, 5] = np.linspace(3.0, 3.4, n)
    st[:, 5] = (st[:, 5] + np.pi) % (2 * np.pi) - np.pi
    st[:, 6] = (np.arange(n) % 7 < 4) * grip_scale
    act = np.concatenate([rng.normal(0, 0.02, (n, 6)), (np.arange(n) % 5 < 3)[:, None]], 1)
    jp = []
    for k in range(n):
        b = io.BytesIO()
        Image.fromarray(np.full((256, 256, 3), (10 * k) % 255, np.uint8)).save(b, format="JPEG")
        jp.append(b.getvalue())
    return T.write_example({
        "episode_metadata/has_language": [1], "episode_metadata/success": [success],
        "episode_metadata/file_path": [b"soar/run_0"],
        "steps/language_instruction": [text.encode()] * n,
        "steps/action": [float(x) for x in act.ravel()], "steps/observation/state": [float(x) for x in st.ravel()],
        "steps/observation/image_0": jp, "steps/goal_image": jp, "steps/is_first": [1] + [0] * (n - 1)})


def test_soar():
    """SOAR's path without the network: a synthetic RLDS shard is indexed (successes, empty text and a
    gripper in other units left out), compacted (goal images gone, the same index and the same packed
    episode), and packed: one row per step, JPEGs back at 256 x 256, the arm action the next state
    minus this one with angles wrapped (bridge_relabel), the gripper command kept."""
    import pack_v2
    import soar
    import tfrecord_io as T
    sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
    src = SOURCES["soar_fail"]
    with tempfile.TemporaryDirectory() as d:
        raw = Path(d) / "soar_fail"
        (raw / "rlds").mkdir(parents=True)
        shard = raw / "rlds" / soar.FAILURE_FILE.format(3)
        recs = [_soar_episode(12, "Put the spoon in the pot", seed=1), _soar_episode(9, "open the drawer", success=1),
                _soar_episode(10, "  ", seed=2), _soar_episode(11, "stack the cups", grip_scale=100.0),
                _soar_episode(8, "move the cloth left", seed=3)]
        T.write_records(shard, recs)
        rows = soar.index(raw)
        assert [r["pos"] for r in rows] == [0, 1, 2, 3, 4] and soar.episode_id(rows[4]) == 3004
        units = pack_v2._finish_units(src, soar.list_units(src, Path(d), None))
        assert [u["src_episode"] for u in units] == [3000, 3004], units
        assert units[0]["instructions"] == ["put the spoon in the pot"] and units[0]["success"] is False
        assert len(soar.list_units(src, Path(d), 1)) == 1
        for i, u in enumerate(units):
            u["episode"] = i
        out = [soar.pack_episode(src, u) for u in units]
        before, after = soar.compact(shard)
        assert after < 0.75 * before and soar.compact(shard) == (before, after)
        assert soar.shard_files(raw) == [shard]                  # the .compact marker is not a shard
        assert "steps/goal_image" not in T.parse_example(next(T.records(shard)))
        units2 = pack_v2._finish_units(src, soar.list_units(src, Path(d), None))
        for i, u in enumerate(units2):
            u["episode"] = i
        for a, u in zip(out, units2):
            b = soar.pack_episode(src, u)
            assert "error" not in a and a["jpegs"] == b["jpegs"] and np.array_equal(a["action"], b["action"])
        s, act = soar.raw_arrays(soar.read_episode(units2[0]["root"], units2[0]["offset"], units2[0]["size"]))
        p = out[0]
        assert len(p["jpegs"]) == len(p["state"]) == 12 and np.array_equal(p["state"], s)
        d6 = p["action"][:-1, :6] - (s[1:, :6] - s[:-1, :6])
        d6[:, 3:6] = (d6[:, 3:6] + np.pi) % (2 * np.pi) - np.pi
        assert np.abs(d6).max() < 1e-5 and np.abs(p["action"][:, 5]).max() < 0.1     # yaw wrapped
        assert np.all(p["action"][-1, :6] == 0) and np.array_equal(p["action"][:, 6], act[:, 6])
        from PIL import Image
        assert Image.open(io.BytesIO(p["jpegs"][0])).size == (256, 256)


def test_droid_task_map():
    """droid_task_map: GUI categories and rule-breaking text are never instructions; a raw record
    matches a LeRobot failure only on collector, length + 1 and all three extrinsics; pack_v2 reads
    only the free-text rows and refuses a relabeller's."""
    import csv
    import pack_v2
    import droid_task_map as M
    assert M.kind_of("") == "none" and M.kind_of("put pen in cup") == "free"
    assert M.kind_of("Move object into or out of container (ex: drawer, clothes hamper, plate)") == "category"
    ext = [[0.1, 0.2, 0.3, 0.0, 0.1, 0.2], [0.4, 0.5, 0.6, 0.3, 0.2, 0.1], [0.0, 0.0, 0.1, 0.0, 0.0, 0.0]]
    lr = [dict(episode_index=7, collector_id="u1", length=50, **{b: ext[i] for i, (_, b) in enumerate(M.CAMS)}),
          dict(episode_index=8, collector_id="u1", length=60, **{b: ext[i] for i, (_, b) in enumerate(M.CAMS)}),
          dict(episode_index=9, collector_id="u2", length=40, **{b: ext[i] for i, (_, b) in enumerate(M.CAMS)})]
    near = [list(np.asarray(e) + 2e-6) for e in ext]
    far = [list(np.asarray(e) + 1e-3) for e in ext]
    meta = [dict(user_id="u1", trajectory_length=51, success=False, current_task="put pen in cup",
                 **{a: near[i] for i, (a, _) in enumerate(M.CAMS)}),
            dict(user_id="u1", trajectory_length=61, success=False, current_task="Clean (e.g. wipe) the table",
                 **{a: ext[i] for i, (a, _) in enumerate(M.CAMS)}),
            dict(user_id="u2", trajectory_length=41, success=False, current_task="fold towel",
                 **{a: far[i] for i, (a, _) in enumerate(M.CAMS)}),
            dict(user_id="u1", trajectory_length=51, success=True, current_task="x",
                 **{a: ext[i] for i, (a, _) in enumerate(M.CAMS)})]
    real = M.lerobot_failures
    M.lerobot_failures = lambda root, success=False: lr
    try:
        with tempfile.TemporaryDirectory() as d:
            for k, m in enumerate(meta):
                json.dump(m, open(Path(d) / f"metadata_{k}.json", "w"))
            st = M.build(Path(d), Path(d), Path(d) / "t.csv")
            assert dict(st) == {"free": 1, "category": 1, "no match": 1}, st
            rows = list(csv.DictReader(open(Path(d) / "t.csv")))
            assert [(r["episode_index"], r["kind"]) for r in rows] == [("7", "free"), ("8", "category")]
            assert pack_v2.load_task_map(Path(d) / "t.csv") == {7: "put pen in cup"}
            assert dict(M.build(Path(d), Path(d), Path(d) / "s.csv", True)) == {"unusable": 1, "no match": 2}      # the successes' text
            # a relabeller's rows are refused: its successes would need the same relabelling
            with open(Path(d) / "t.csv", "a", newline="") as f:
                csv.writer(f).writerow([9, "fold the towel", "vlm"])
            try:
                pack_v2.load_task_map(Path(d) / "t.csv")
                raise AssertionError("relabelled failures were accepted")
            except SystemExit as e:
                assert "relabeller" in str(e) and "vlm" in str(e)
    finally:
        M.lerobot_failures = real
    # the published folder's leftover data files: a row counts only in the file meta/episodes names
    import pyarrow as pa
    import pyarrow.parquet as pq
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for sub in ("meta/episodes/chunk-000", "data/chunk-000"):
            (root / sub).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist([{"episode_index": e, "length": 50 + e, "data/chunk_index": 0, "data/file_index": 0} for e in (0, 1)]),
                       root / "meta/episodes/chunk-000/file-000.parquet")
        for k, who in enumerate(("right", "stale")):
            pq.write_table(pa.Table.from_pylist([dict(episode_index=e, frame_index=0, is_episode_successful=bool(e), collector_id=who,
                                                      **{b: ext[i] for i, (_, b) in enumerate(M.CAMS)}) for e in (0, 1)]),
                           root / f"data/chunk-000/file-{k:03d}.parquet")
        got = lambda s: [(r["episode_index"], r["collector_id"], r["length"]) for r in M.lerobot_failures(root, s)]
        assert got(False) == [(0, "right", 50)] and got(True) == [(1, "right", 51)]


# ---------- gripper and labels: a small synthetic community store ----------
def synthetic_store(sets: dict[str, np.ndarray], instructions: dict[str, str], source="so100_v3",
                    robot="so101_follower", gripper_state=None, cameras: dict[str, str] | None = None) -> Path:
    """A packed-store layout without frames: each set one training episode whose state and action
    gripper follow the given values, the arm slots a ramp. cameras: set -> camera key in episodes.parquet
    (none: no camera column, as in a store packed before the camera check)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import stats_v2
    root = Path(tempfile.mkdtemp(prefix="opi-v2-syn-"))
    d = root / source
    (d / "meta").mkdir(parents=True)
    (d / "data").mkdir()
    eps, rows = [], dict(episode=[], row=[], state=[], action=[], jpeg_offset=[], jpeg_size=[])
    for k, (name, g) in enumerate(sets.items()):
        n = len(g)
        arm = np.linspace(-50, 50, n)[:, None] * np.ones((1, 5)) + k
        st = np.c_[arm, np.zeros(n), g].astype(np.float32)
        for r in range(n):
            rows["episode"].append(k)
            rows["row"].append(r)
            rows["state"].append(st[r])
            rows["action"].append(st[r])
            rows["jpeg_offset"].append(0)
            rows["jpeg_size"].append(1)
        eps.append(dict(episode=k, set=name, robot=robot, tag="so101", src_episode=0, length=6 * n, fps=30.0, step=6,
                        n_rows=n, shard=0, split="train", stats_key=f"{source}/{name}",
                        instruction=instructions[name], instructions=[instructions[name]],
                        **({"camera": cameras[name]} if cameras else {})))
    vec = lambda X: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(X, np.float32).reshape(-1)), 7)
    pq.write_table(pa.table(dict(episode=pa.array(rows["episode"], pa.int32()), row=pa.array(rows["row"], pa.int32()),
                                 state=vec(rows["state"]), action=vec(rows["action"]),
                                 jpeg_offset=pa.array(rows["jpeg_offset"], pa.int64()),
                                 jpeg_size=pa.array(rows["jpeg_size"], pa.int32()))), d / "data" / "shard-0000.parquet")
    pq.write_table(pa.Table.from_pylist(eps), d / "meta" / "episodes.parquet")
    info = dict(source=source, embodiment="so100", horizon=8, action="joint_abs", dim_mask=C.DIM_MASK["so100"],
                state_angles=[], gripper_state=gripper_state or C.GRIPPER_STATE["so100"],
                gripper_action=C.GRIPPER_ACTION["so100"])
    json.dump(info, open(d / "meta" / "info.json", "w"))
    stats_v2.build(d)
    return root


def test_gripper():
    import sources
    old, sources.GRIPPER_LOW_OPEN_OWNERS = sources.GRIPPER_LOW_OPEN_OWNERS, ("reversed",)     # no real uploader is listed
    try:
        _gripper()
    finally:
        sources.GRIPPER_LOW_OPEN_OWNERS = old
    assert old == ()


def _gripper():
    from sources import gripper_low_open
    from v2_frames import Normaliser, V2Frames
    assert gripper_low_open("so100_v3/reversed/redtape2") and gripper_low_open("reversed/x")
    assert not gripper_low_open("so100_v3/Jiangeng/so100_413") and not gripper_low_open("so100_v3:so101_follower")
    # Gripper values in each set's own units: open = 40 on the usual set; on the reversed one the
    # value falls as the jaws open (open = 2); a third set never moves its gripper (noise of 0.2).
    n = 600
    cycle = np.r_[np.zeros(n // 2), np.ones(n // 2)]             # 0 = closed, 1 = open, half each
    sets = {"someone/pick": 1 + 39 * cycle, "reversed/pick": 30 - 28 * cycle,
            "other/push": 0.5 + 0.2 * np.sin(np.arange(n))}
    root = synthetic_store(sets, {k: "Pick up the cube and put it in the box." for k in sets})
    st = json.load(open(root / "so100_v3" / "meta" / "stats.json"))
    assert set(st["gripper_static"]) == {"so100_v3/other/push"} and st["gripper_low_open"] == ["so100_v3/reversed/pick"]
    fr = V2Frames("so100_v3", "train", root=root)
    for name, g in sets.items():
        k = list(sets).index(name)
        i0 = fr.ep_start[k]
        state = lambda i: fr.norm_of[k].state(fr.state[i])
        s_closed, s_open = state(i0)[6], state(i0 + n - 1)[6]
        if name == "other/push":
            assert s_closed < 0.05 and s_open < 0.05, (s_closed, s_open)   # not stretched to 0 ... 1
        else:
            assert s_closed < 0.05 and s_open > 0.95, (name, s_closed, s_open)
            a = fr.chunk(i0 + n - 8)[0][:, 6]
            assert np.all(a > 0.95), (name, a)
    # The inverse gives each set's own units back, the reversed set included.
    for key, raw in (("so100_v3/reversed/pick", 2.0), ("so100_v3/someone/pick", 40.0)):
        nm = Normaliser(st, key)
        a = np.zeros((1, 7), np.float32)
        a[0, 6] = raw
        g = nm.action(a)[0, 6]
        assert g > 0.95 and abs(nm.action_inverse(nm.action(a))[0, 6] - raw) < 1e-3, (key, g)
    # A store packed with an older gripper conversion is refused, not silently read.
    old = synthetic_store({"x/y": 1 + 39 * cycle}, {"x/y": "Pick up the cube and put it in the box."},
                          gripper_state="none")
    try:
        V2Frames("so100_v3", "train", root=old)
        raise AssertionError("a store with another gripper conversion was accepted")
    except RuntimeError:
        pass
    if SAMPLE is not None and SAMPLE.exists() and (SAMPLE / "so100_v3" / "psg777").exists():
        # On the sample: psg777's arm rests with shut jaws (gripper about 2 in its units), like the others.
        f3 = V2Frames("so100_v3", "train", root=packed_store(), labels="off")
        import pyarrow.parquet as pq
        et = pq.read_table(packed_store() / "so100_v3" / "meta" / "episodes.parquet").to_pylist()
        for e in et:
            if e["set"].startswith("psg777/") and e["split"] == "train":
                i0 = f3.ep_start[e["episode"]]
                g0 = f3.norm_of[e["episode"]].state(f3.state[i0])[6]
                assert g0 < 0.2, g0


def test_labels():
    from sources import label_dropped, label_mode, label_problem
    cases = {
        ("Pick up the red cube and place it on top of the blue cube.", "Ityl/so100_recording2"): None,
        ("Ramasse la gomme et mets-la dans le bol.", "nebo1337/GetTheRubber"): None,
        ("Stack 3 Blocks on the chosen place.", "tenkau/SO101-Stack3Blocks"): None,
        ("", "lirislab/guess_who_so100"): "empty",
        ("toffee_to_hand", "0x00raghu/toffee_to_hand_2"): "identifier",
        ("so100_pick_taffy", "liyitenga/so100_pick_taffy10"): "identifier",
        ("Flip A0.", "kantine/flip_A0"): "identifier",
        ("test1", "liyitenga/so100_pick_taffy1"): "placeholder",
        ("Do Nothing", "andlyu/newiii_salad"): "placeholder",
        ("teleoperation", "HITHY/so100-kiwi"): "placeholder",
        ("task desc.", "1g0rrr/offline_dataset_name2"): "placeholder",
        ("Play LA", "Cidoyi/so100_all_notes"): "short",
        ("pack stuff.", "Jiafei1224/so100_pa222per"): "short",
        ("Pick up the red cube and put it in the box without errors.", "sixpigs1/so100_pick_cube_in_box_error"): "meta",
        ("0:4 expert test sample, 5:9 put items in the wrong box", "kantine/domotic_groceriesSorting_anomaly"): "meta",
        ("anomalies while pouring coffe in a cup: 0-4:pour coffee incorrectly", "kantine/x"): "meta",
        ("Grasp a lego block and put it in the bin.", "ganker5/so100_push_20250328"): "template",
    }
    for (text, st), want in cases.items():
        assert label_problem(text, st) == want, (text, label_problem(text, st), want)
    assert label_dropped("Grasp a lego block and put it in the bin.", "", "drop") is None
    assert label_dropped("Grasp a lego block and put it in the bin.", "", "strict") == "template"
    assert label_dropped("test", "", "off") is None and label_dropped("test", "", "drop") == "placeholder"
    os.environ["OPI_V2_LABELS"] = "strict"
    try:
        assert label_mode() == "strict"
    finally:
        os.environ.pop("OPI_V2_LABELS")
    assert label_mode() == "drop"
    from v2_frames import V2Frames
    g = np.r_[np.zeros(30), 40 * np.ones(30)]
    texts = {"a/good": "Pick up the cube and put it in the box.", "b/x": "test",
             "c/tmpl": "Grasp a lego block and put it in the bin.", "d/name": "push_0094"}
    root = synthetic_store({k: g for k in texts}, texts)
    eps = lambda fr: sorted({fr.instructions[int(e)][0] for e in fr.ep})
    assert len(eps(V2Frames("so100_v3", "train", root=root, labels="off"))) == 4
    fr = V2Frames("so100_v3", "train", root=root)
    assert eps(fr) == sorted([texts["a/good"], texts["c/tmpl"]]) and fr.label_drops == {"identifier": 1, "placeholder": 1}
    assert eps(V2Frames("so100_v3", "train", root=root, labels="strict")) == [texts["a/good"]]


# ---------- cameras ----------
def test_cameras():
    import csv
    from sources import CAMERA_CHECK, MANIFEST, camera_check, choose_camera, manifest_rows, set_camera
    from v2_frames import V2Frames
    # The choice, on a made-up check.
    check = {("s", "a/scene"): dict(view="scene", main_camera="image"),
             ("s", "a/switch"): dict(view="wrist", main_camera="image2"),
             ("s", "a/wrist"): dict(view="wrist", main_camera=""),
             ("s", "a/blank"): dict(view="blank", main_camera="")}
    two = ("image", "image2")
    assert choose_camera("s", "a/scene", two, check) == ("image", "")
    assert choose_camera("s", "a/switch", two, check) == ("image2", "")
    assert choose_camera("s", "a/switch", ("image",), check) == (None, "no main camera")
    assert choose_camera("s", "a/wrist", two, check) == (None, "main is wrist")
    assert choose_camera("s", "a/blank", two, check) == (None, "main camera blank")
    assert choose_camera("s", "a/new", two, check) == (None, "camera not checked")
    assert choose_camera("s", "a/new", ("image2",), check) == (None, "no main camera")
    # The committed check and the manifest agree: every kept set was looked at and uses the camera
    # the check names (one it has); a set without a scene camera is left out for that reason.
    check = camera_check()
    with open(CAMERA_CHECK, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(check) and {r["view"] for r in rows} <= {"scene", "wrist", "blank"}
    assert all(r["main_camera"] == "image" for r in rows if r["view"] == "scene")
    assert all(r["main_camera"] != "image" for r in rows if r["view"] != "scene")
    man = {(r["source"], r["set"]): r for r in manifest_rows(keep_only=False)}
    assert all(r["main_camera"] for r in man.values() if r["keep"] == "yes"), f"{MANIFEST.name} needs main_camera"
    for k, r in man.items():
        if r["keep"] == "yes":
            assert k in check and r["main_camera"] == check[k]["main_camera"] in r["cameras"].split(), k
            assert r["main_shape"], k
    for k, c in check.items():
        if not c["main_camera"]:
            assert man[k]["keep"] == "no" and man[k]["reason"] in ("main is wrist", "main camera blank"), k
    src = SOURCES["so100_v3"]
    switched = next(k[1] for k, r in man.items()
                    if k[0] == "so100_v3" and r["keep"] == "yes" and r["main_camera"] != "image")
    dropped = next(k[1] for k, c in check.items() if k[0] == "so100_v3" and not c["main_camera"])
    assert set_camera(src, switched) == "observation.images." + man["so100_v3", switched]["main_camera"]
    assert set_camera(src, "psg777/redtape2") == src.camera == "observation.images.image"
    assert set_camera(SOURCES["droid"], "") == SOURCES["droid"].camera
    # The loader refuses a store packed from the old camera of a switched set, or holding a set the
    # manifest now leaves out; the right camera, and sets the manifest does not list, pass.
    g = np.r_[np.zeros(30), np.ones(30)] * 40
    text = "Pick up the cube and put it in the box."
    for sets, cams in (({switched: g}, None), ({dropped: g}, None),
                       ({switched: g}, {switched: "observation.images.image"})):
        root = synthetic_store(sets, {k: text for k in sets}, cameras=cams)
        try:
            V2Frames("so100_v3", "train", root=root, labels="off")
            raise AssertionError(f"a stale store passed: {sets.keys()}, {cams}")
        except RuntimeError as e:
            assert "pack so100_v3 again" in str(e)
    ok = {switched: g, "psg777/redtape2": g, "someone/new": g}
    root = synthetic_store(ok, {k: text for k in ok}, cameras={k: set_camera(src, k) for k in ok})
    assert len(V2Frames("so100_v3", "train", root=root, labels="off").ep_start) == 3


def main():
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and (only is None or only in n)]
    failed = 0
    for n, f in tests:
        t = time.time()
        try:
            f()
            print(f"PASS  {n}  ({time.time() - t:.1f} s)", flush=True)
        except SkipTest as e:
            print(f"SKIP  {n}: {e}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {n}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - failed} of {len(tests)} passed or skipped", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
