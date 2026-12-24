# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "h5py==3.16.0"]
# ///
"""Tests of human video in run v2 (role video_only; human_video.py, v2_frames.py), on small synthetic data.

Run from the repo root:
  uv run stages/06-v2-data/test_human_video.py           # every test
  uv run stages/06-v2-data/test_human_video.py -k zip    # names holding "zip"

  role         a video_only sample has no action, no mask, no codes, no value and no TD partner; its targets are
               0.6 and 1.2 s ahead whatever the run's are, and lie inside the clip; the robots keep the run's
  exempt       a still clip with no motion stays: no filter list, idle rule, statistics, FrameSkip or
               FAST refit reads the source, and only clips with a known wrong text leave; the filter and score commands skip it by default
  mix          human video needs --video-all 1 and --pad-mask 1; its weight goes to the others when it is
               absent; the cool-down holds it at 3%; it is no failure
  disabled     ssv2 is never loaded, whatever the store and the mix say
  zip          an archive (plain and zip64 fields, stored and deflated) read by ranged requests over HTTP,
               and a damaged file refused
  egodex       the slice (every task, the common cap, the same picks again), the text rule and the 5 Hz grid
  ssv2         which templates stay, and a small folder packed by the command line and read by the loader
The model side (no action and no value loss from these rows, a mixed batch) is test_human_video in
stages/02-base-vla/test_v2.py.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import http.server
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import human_video as H  # noqa: E402
import test_v2_fixes as TF  # noqa: E402
import v2_frames as F  # noqa: E402
from load_options import LoadOptions  # noqa: E402
from sources import SOURCES  # noqa: E402

OFF = {k: "off" for k in ("OPI_V2_FILTER", "OPI_V2_TRIM", "OPI_V2_IDLE", "OPI_V2_SO100_CALIB", "OPI_V2_SO100_SETS",
                          "OPI_V2_LABELS", "OPI_V2_FAILURES")}


def clip(n, text="fold the towel", still=False, split="train"):
    z = np.zeros((n, 7), np.float32)
    frames = [TF.jpeg(90 if still else 40 + 5 * r, 0 if still else 20, r) for r in range(n)]
    return TF.episode(n, z, z, set_name="fold", text=text, frames=frames, split=split, robot="human_hand")


def human_store(root, name="egodex", eps=None):
    import stats_v2
    TF.make_store(root, name, eps or [clip(20), clip(12, still=True), clip(15, split="val")], stats=False)
    stats_v2.video_only_stats(Path(root) / name)
    return Path(root) / name


@contextlib.contextmanager
def environ(**kw):
    old = {k: os.environ.get(k) for k in kw}
    os.environ.update(kw)
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def test_role():
    with tempfile.TemporaryDirectory() as tmp:
        human_store(tmp)
        TF.make_store(Path(tmp), "droid", [TF.eef_episode(30)])
        for run in ((1.0, 2.0), (0.8, 1.6)):
            opts = LoadOptions(video_seconds=run)
            f, robot = F.V2Frames("egodex", "train", root=tmp, options=opts), F.V2Frames("droid", "train", root=tmp, options=opts)
            assert f.video_only and not robot.video_only
            assert np.allclose(f.future_seconds, (0.6, 1.2)) and np.allclose(robot.future_seconds, run)
            src = F.V2Source(f, latents=object(), video="frames")
            # 6 rows ahead must exist: rows 0-13 of the 20-row clip and 0-5 of the 12-row one
            assert len(src) == 14 + 6, len(src)
            for k in range(len(src)):
                s = src.get(k)
                assert s["value"] is None and s["codes"] is None and not s["action_mask"].any()
                assert not s["actions"].any() and not s["state"].any() and s["has_video"] and s["video_valid"].all()
                assert (s["future_frames"] - s["frame"]).tolist() == [3, 6] and np.allclose(s["future_seconds"], (0.6, 1.2))
                assert src.partner(k) == -1 and s["instruction"].strip()
            r = F.V2Source(robot, latents=object(), video="frames").get(0)
            assert r["value"] is not None and r["action_mask"].any()
            assert (r["future_frames"] - r["frame"]).tolist() == [int(round(x * 5)) for x in run]
        try:
            F.V2Frames("egodex", "train", root=tmp, options=LoadOptions(video_seconds=(0.5, 1.0, 2.0)))
            raise AssertionError("another number of targets than the run's was accepted")
        except RuntimeError as e:
            assert "video targets" in str(e)


def test_exempt():
    import frame_importance as FI
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = human_store(root)
        TF.make_store(root, "droid", [TF.eef_episode(30)])
        # a filter list that names every clip of it, and the idle rule: neither is read
        lists = root / "lists"
        lists.mkdir()
        f = F.V2Frames("egodex", "train", root=root, options=LoadOptions(filter_dir=str(lists), trim=True, idle=0.02))
        assert sorted(f.ep_start) == [0, 1] and len(f.sample_rows) == 20 and f.filter_drops == {} and not f.quality_problems
        bad = ["description unavailable", "dry hands using a towel", "remove airpods from ears while sitting"]
        fine = ["dry hands using a blue cloth", "remove the airpod without tip from the ear"]
        human_store(root / "texts", eps=[clip(20, t) for t in bad + fine])
        g = F.V2Frames("egodex", "train", root=root / "texts", options=LoadOptions())
        assert sorted(g.ep_start) == [3, 4] and g.filter_drops == {"wrong_text": 3}
        assert not any(H.egodex_text(dict(llm_description=t)) for t in bad) and all(H.egodex_text(dict(llm_description=t)) for t in fine)
        st = json.load(open(store / "meta" / "stats.json"))
        assert st["role"] == "video_only" and st["keys"] == {} and not f.norm_of
        rows, info = F.V2Source(f, latents=object(), video="frames").importance_map(0.2)
        assert rows is None and info["why"] == "video only"
        with environ(**OFF), contextlib.redirect_stdout(io.StringIO()):
            got = F.chunks("train", n=50, root=root, data_root=str(root))
        assert got and "human_hand" not in got, list(got)
        for argv in ([str(HERE / "filter_v2.py"), "--data", tmp, "--out", str(root / "o")],
                     [str(HERE / "frame_importance.py"), "--root", tmp, "--sources", "all"]):
            p = subprocess.run([sys.executable, *argv], capture_output=True, text=True)
            assert "egodex" not in p.stdout, p.stdout
            assert p.returncode == 0, p.stderr[-1500:]
        assert not (store / "meta" / FI.FILE).exists()


def test_mix():
    assert all(F.group_of(n) == F.HUMAN and not F.is_failure(n) and SOURCES[n].role == "video_only" for n in ("ssv2", "egodex"))
    assert {n: round(v, 9) for n, v in F.MIX_GROUPS[F.HUMAN].items()} == {"egodex": 0.05, "epic_kitchens": 0.03, "holoassist": 0.02}
    assert [round(F.COOLDOWN_MIX[n], 9) for n in ("egodex", "epic_kitchens", "holoassist")] == [0.015, 0.009, 0.006]
    assert F.group_of("epic_kitchens") == F.group_of("holoassist") == F.HUMAN and "ssv2" not in F.DEFAULT_MIX
    c = F.cooldown_weights({"droid": 40.0, "fractal": 40.0, "droid_fail": 10.0, "epic_kitchens": 6.0, "egodex": 4.0})
    assert abs(c["epic_kitchens"] + c["egodex"] - 0.03) < 1e-9 and abs(c["droid_fail"] - 0.04) < 1e-9 and abs(c["droid"] - 0.465) < 1e-9
    with tempfile.TemporaryDirectory() as tmp, environ(**OFF, OPI_V2_MIX="droid=60,egodex=40", OPI_V2_SOURCES="droid,egodex"):
        human_store(tmp)
        TF.make_store(Path(tmp), "droid", [TF.eef_episode(30)])

        def mix(**kw):
            out = io.StringIO()
            args = argparse.Namespace(**{**dict(data_root=None, video_all=1, reasoning=0, pad_mask=1), **kw})
            with contextlib.redirect_stdout(out):
                m = F.build_mix("train", args, latents=object(), root=tmp)
            return m, out.getvalue()
        assert set(mix()[0].names) == {"droid", "egodex"}
        m, text = mix(video_all=0)
        assert m.names == ["droid"] and "human video needs --video-all 1" in text
        m, text = mix(pad_mask=0)
        assert m.names == ["droid"] and "human video needs --pad-mask 1" in text


def test_disabled():
    """ssv2 may not be trained on (its licence): never loaded, even with its store here and a mix that names it."""
    assert "public weights" in SOURCES["ssv2"].disabled and [n for n, s in SOURCES.items() if s.disabled] == ["ssv2"]
    with tempfile.TemporaryDirectory() as tmp, environ(**OFF, OPI_V2_MIX="droid=60,ssv2=40"):
        human_store(tmp, "ssv2")
        TF.make_store(Path(tmp), "droid", [TF.eef_episode(30)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            m = F.build_mix("train", argparse.Namespace(data_root=None, video_all=1, reasoning=0, pad_mask=1), latents=object(),
                            root=tmp, bridge=False)
        assert m.names == ["droid"] and "ssv2 is packed here but disabled" in out.getvalue(), out.getvalue()
        assert "ssv2 (disabled: its licence" in out.getvalue()


class Ranged(http.server.BaseHTTPRequestHandler):
    def __init__(self, files, *a):
        self.files = files
        super().__init__(*a)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("content-length", str(len(self.files[self.path])))
        self.end_headers()

    def do_GET(self):
        a, b = self.headers["Range"].removeprefix("bytes=").split("-")
        data = self.files[self.path][int(a): int(b) + 1]
        self.send_response(206)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@contextlib.contextmanager
def server(files):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Ranged, files))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{s.server_port}"
    finally:
        s.shutdown()


def test_zip():
    g = np.random.default_rng(0)
    want = {"part/a/0.mp4": g.bytes(5000), "part/a/0.hdf5": b"x" * 9000, "part/b/12.mp4": g.bytes(10), "part/b/12.hdf5": b""}
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k, v in want.items():
            z.writestr(k, v, zipfile.ZIP_DEFLATED if k.endswith("5") else zipfile.ZIP_STORED)
    good = b.getvalue()
    hurt = bytearray(good)
    hurt[60] ^= 255                                    # inside the first file's bytes
    with server({"/good.zip": good, "/hurt.zip": bytes(hurt)}) as url:
        idx = H.read_index(f"{url}/good.zip")
        assert [e["name"] for e in idx] == list(want)
        for e in idx[:3]:
            assert H.read_member(f"{url}/good.zip", e) == want[e["name"]], e["name"]
        try:
            H.read_member(f"{url}/hurt.zip", idx[0])
            raise AssertionError("a damaged file was accepted")
        except IOError as e:
            assert "checksum" in str(e)
    # a zip64 entry: sizes and offset over 4 GB in the extra field
    big = (7 << 32, 6 << 32, 5 << 32)
    extra = struct.pack("<HHQQQ", 1, 24, *big)
    rec = b"PK\x01\x02" + struct.pack("<HHHHHHIIIHHHHHII", 45, 45, 0, 0, 0, 0, 9, 0xFFFFFFFF, 0xFFFFFFFF, 1, len(extra),
                                      0, 0, 0, 0, 0xFFFFFFFF) + b"n" + extra
    e, = H.parse_directory(rec)
    assert (e["size"], e["csize"], e["offset"], e["crc"]) == (*big, 9)


def test_egodex():
    from pack_v2 import split_of
    mk = lambda t, i, s: dict(clip=f"part1/{t}/{i}", task=t, archive="part1", seconds=s, video={}, notes={})
    clips = [mk("long", i, 30.0) for i in range(1000)] + [mk("short", i, 10.0) for i in range(36)] + \
            [mk("basic_pick_place", i, 20.0) for i in range(3000)] + [mk("long", "tiny", 1.0), mk("long", "huge", 90.0)]
    got, cap = H.pick(clips, 12.0)
    hours = {t: sum(c["seconds"] for c in got if c["task"] == t) / 3600 for t in ("long", "short", "basic_pick_place")}
    assert abs(hours["short"] - 0.1) < 1e-9 and abs(hours["basic_pick_place"] - 8) < 0.02 and abs(hours["long"] - 3.9) < 0.02, hours
    assert abs(cap - 3.9) < 0.01 and all(2 <= c["seconds"] <= 60 for c in got)
    assert [c["clip"] for c in H.pick(clips[::-1], 12.0)[0]] == [c["clip"] for c in got]
    shards = H.egodex_plan(got, 5000)
    units = [u for s in shards for u in s]
    assert [u["episode"] for u in units] == list(range(len(got))) and len(shards) > 1
    assert all(u["split"] == split_of(f"egodex/{u['src_episode']}") for u in units)
    # the instruction: the direction the clip was recorded in, and "stake" for "stack"
    assert H.egodex_text(dict(llm_description="Fold the towel.")).lower().startswith("fold the towel")
    two = dict(llm_description="Stake the cups", llm_description2="Unstake the cups")
    assert H.egodex_text(dict(two, which_llm_description="1")).lower().startswith("stack the cups")
    assert H.egodex_text(dict(two, which_llm_description="2")).lower().startswith("unstack the cups")
    assert H.egodex_text(two) == "" and H.egodex_text({}) == ""
    # the grid: every 6th frame at 30 Hz, the nearest frame at 12 Hz
    assert H.grid_rows(61, 30).tolist() == list(range(0, 61, 6)) and H.grid_rows(60, 30)[-1] == 54
    g12 = H.grid_rows(48, 12)
    assert g12[:6].tolist() == [0, 2, 5, 7, 10, 12] and np.abs(g12 / 12 - np.arange(len(g12)) / 5).max() <= 0.5 / 12 + 1e-9


def video(path, n, fps):
    """A clip whose frame k is grey 5 k."""
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("libvpx-vp9", rate=fps)
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 96, 64, "yuv420p"
        for k in range(n):
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.full((64, 96, 3), 5 * k, np.uint8), format="rgb24")))
        c.mux(s.encode())


def test_ssv2():
    drop = ["Pretending to pick [something] up", "Failing to put [something] into [something] because [something] does not fit",
            "Trying to bend [something unbendable] so nothing happens", "Showing [something] to the camera",
            "Turning the camera left while filming [something]", "Approaching [something] with your camera",
            "Moving away from [something] with your camera"]
    keep = ["Pushing [something] from left to right", "Folding [something]", "Closing [something]"]
    assert not any(map(H.ssv2_keep, drop)) and all(map(H.ssv2_keep, keep))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "webm").mkdir()
        labels = []
        for i, (n, t, text) in enumerate([(40, keep[0], "pushing a red cup from left to right"), (36, keep[1], "folding a towel"),
                                          (36, drop[0], "pretending to pick a cup up"), (12, keep[2], "closing a box")]):
            video(root / "webm" / f"{i}.webm", n, 12)
            labels.append(dict(id=str(i), label=text, template=t, placeholders=[]))
        labels.append(dict(id="99", label="folding a missing thing", template=keep[1], placeholders=[]))
        (root / "train.json").write_text(json.dumps(labels))
        p = subprocess.run([sys.executable, str(HERE / "human_video.py"), "ssv2", "--videos", str(root / "webm"),
                            "--labels", str(root / "train.json"), "--out", str(root / "v2"), "--workers", "2"], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        info = json.load(open(root / "v2" / "ssv2" / "meta" / "info.json"))
        assert info["episodes"] == 2 and info["role"] == "video_only" and info["redistribute"] is False, info    # the 1 s clip is out
        got = 0
        for split in ("train", "val"):
            try:
                f = F.V2Frames("ssv2", split, root=root / "v2", options=LoadOptions())
            except ValueError:                        # no clip fell into this split
                continue
            src = F.V2Source(f, latents=object(), video="frames")
            for k in range(len(src)):
                s = src.get(k)
                grey = s["video_frames"].reshape(3, -1).mean(1)
                want = 5 * np.round(s["frame"] * 2.4 + np.array([0, 3, 6]) * 2.4)      # the frame of each time
                assert np.abs(grey - want).max() < 5, (grey, want)
                assert any(x in s["instruction"].lower() for x in ("red cup", "towel"))
                got += 1
        assert got == (17 - 6) + (15 - 6), got


def main():
    only = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f) and (only is None or only in n)]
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
