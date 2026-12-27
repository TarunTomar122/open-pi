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
  segments     (human_segments.py) which actions of a long recording become clips, their texts, the plan (a recording stays
               in one shard and one split), a tar read by ranged requests, and a recording at a varying frame rate
               packed and read back by the loader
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
                          "OPI_V2_LABELS", "OPI_V2_FAILURES", "OPI_V2_SO100_RELATIVE")}


def clip(n, text="fold the towel", still=False, split="train"):
    z = np.zeros((n, 7), np.float32)
    frames = [TF.jpeg(90 if still else 40 + 5 * r, 0 if still else 20, r) for r in range(n)]
    return TF.episode(n, z, z, set_name="fold", text=text, frames=frames, split=split, robot="human_hand")


def human_store(root, name="epic_kitchens", eps=None):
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
            f, robot = F.V2Frames("epic_kitchens", "train", root=tmp, options=opts), F.V2Frames("droid", "train", root=tmp, options=opts)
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
            F.V2Frames("epic_kitchens", "train", root=tmp, options=LoadOptions(video_seconds=(0.5, 1.0, 2.0)))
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
        f = F.V2Frames("epic_kitchens", "train", root=root, options=LoadOptions(filter_dir=str(lists), trim=True, idle=0.02))
        assert sorted(f.ep_start) == [0, 1] and len(f.sample_rows) == 20 and f.filter_drops == {} and not f.quality_problems
        bad = ["description unavailable", "dry hands using a towel", "remove airpods from ears while sitting"]
        fine = ["dry hands using a blue cloth", "remove the airpod without tip from the ear"]
        st = human_store(root / "texts", "egodex", [clip(20, t) for t in bad + fine])      # EgoDex as packed, without its poses
        info = json.loads((st / "meta" / "info.json").read_text())
        (st / "meta" / "info.json").write_text(json.dumps(dict(info, role="video_only", embodiment="human_hand", dim_mask=[False] * 7)))
        g = F.V2Frames("egodex", "train", root=root / "texts", options=LoadOptions())
        assert g.video_only and any("no hand poses" in x for x in g.quality_problems)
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
                     [str(HERE / "frame_importance.py"), "--root", tmp, "--data-root", tmp, "--sources", "all"]):
            p = subprocess.run([sys.executable, *argv], capture_output=True, text=True)
            assert "epic_kitchens" not in p.stdout and "human1m" not in p.stdout, p.stdout
            assert p.returncode == 0, p.stderr[-1500:]
        assert not (store / "meta" / FI.FILE).exists()


def test_mix():
    assert all(F.group_of(n) == F.HUMAN and not F.is_failure(n) for n in ("ssv2", *F.MIX_GROUPS[F.HUMAN]))
    assert {n for n, s in SOURCES.items() if s.role == "human_pose"} == {"egodex", "human1m_real", "human1m_studio"}
    assert F.MIX_GROUPS[F.HUMAN] == {"human1m_real": 0.065, "human1m_studio": 0.035, "egodex": 0.02, "epic_kitchens": 0.02, "holoassist": 0.01}
    assert abs(sum(F.COOLDOWN_MIX[n] for n in F.MIX_GROUPS[F.HUMAN]) - 0.045) < 1e-9 and "ssv2" not in F.DEFAULT_MIX
    c = F.cooldown_weights({"droid": 40.0, "fractal": 40.0, "droid_fail": 10.0, "epic_kitchens": 6.0, "holoassist": 4.0})
    assert abs(c["epic_kitchens"] + c["holoassist"] - 0.045) < 1e-9 and abs(c["droid_fail"] - 0.04) < 1e-9 and abs(c["droid"] - 0.4575) < 1e-9
    with tempfile.TemporaryDirectory() as tmp, environ(**OFF, OPI_V2_MIX="droid=60,epic_kitchens=40", OPI_V2_SOURCES="droid,epic_kitchens"):
        human_store(tmp)
        TF.make_store(Path(tmp), "droid", [TF.eef_episode(30)])

        def mix(**kw):
            out = io.StringIO()
            args = argparse.Namespace(**{**dict(data_root=None, video_all=1, reasoning=0, pad_mask=1), **kw})
            with contextlib.redirect_stdout(out):
                m = F.build_mix("train", args, latents=object(), root=tmp)
            return m, out.getvalue()
        assert set(mix()[0].names) == {"droid", "epic_kitchens"}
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


def tar_of(files):
    import tarfile
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=tarfile.PAX_FORMAT) as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 1.5         # a fractional time forces a pax header
            t.addfile(info, io.BytesIO(data))
    return b.getvalue()


def test_segments():
    import hashlib
    from fractions import Fraction

    import av

    import human_segments as S
    # texts
    assert S.epic_text("still washing pan", "wash") == "wash pan" and S.epic_text("put down plate", "put-down") == "put down plate"
    assert S.epic_text("continue bringing cup", "bring") == "bring cup" and S.epic_text("stir", "stir") == ""
    a = {"Verb": "insert", "Noun": "hex_socket_head", "Adjective": ["third"], "adverbial": "right hand"}
    assert S.holo_text(a) == "insert the third hex socket screw with the right hand"
    assert S.holo_text({"Verb": "turn_on", "Noun": "dslr", "Adjective": "descriptive_- other"}) == "turn on the dslr camera"
    assert S.holo_text({"Verb": "grab", "Noun": "none"}) == ""
    # spans: 1.2 s is stretched to 2 s, shorter and very long ones are out
    assert S.span(3, 4.1) is None and S.span(3, 4.5) == (3, 5) and S.span(3, 9) == (3, 9) and S.span(0, 61) is None
    row = lambda k, n, a, b, cls=0: dict(video_id=f"P{k:02d}_01", narration_id=f"P{k:02d}_01_{n}", start_timestamp=f"00:01:{a:05.2f}",
                                         stop_timestamp=f"00:01:{b:05.2f}", narration="take cup", verb="take", verb_class=str(cls),
                                         noun_class="1", participant_id=f"P{k:02d}")
    info = {f"P{k:02d}_01": dict(fps="50") for k in range(200)}
    rows = [row(k, n, 5 * n, 5 * n + 3) for k in range(200) for n in range(6)] + [row(0, 7, 1, 1.5), row(0, 8, 1, 4, cls=72)]
    clips = S.epic_clips(rows, info)
    assert len(clips) == 1200 and clips[1]["start"] == 65.0 and clips[1]["stop"] == 68.0 and clips[1]["clip"] == "P00_01/1"
    assert abs(S.union_hours([dict(recording="a", start=0, stop=10), dict(recording="a", start=5, stop=20)]) * 3600 - 20) < 1e-9
    where = lambda names: {n: dict(url="", offset=0, size=1, md5="") for n in names}
    shards, videos, rep = S.make_plan("epic_kitchens", clips[::-1], where, 0, 400)
    units = [u for s in shards for u in s]
    assert [u["episode"] for u in units] == list(range(1200)) and len(videos) == 200 and len(shards) > 5 and rep["hours"] == 1.0
    of = lambda key: {u["recording"]: set() for u in units} | {r: {key(i, u) for i, s in enumerate(shards) for u in s if u["recording"] == r} for r in videos}
    assert all(len(x) == 1 for x in of(lambda i, u: i).values()) and all(len(x) == 1 for x in of(lambda i, u: u["split"]).values())
    assert {u["split"] for u in units} == {"train", "val"}
    assert S.make_plan("epic_kitchens", clips, where, 0, 400)[0] == shards
    assert abs(S.make_plan("epic_kitchens", clips, where, 0.5, 400)[2]["hours"] - 0.5) < 0.05
    with tempfile.TemporaryDirectory() as tmp:
        # a recording of 20 s at a varying rate: frame at time t is grey 10 t
        root = Path(tmp)
        times = np.cumsum(np.r_[0, np.tile([1 / 30, 1 / 20, 1 / 25], 160)])
        times = times[times < 20]
        with av.open(str(root / "rec.mp4"), "w") as c:
            s = c.add_stream("libx264", rate=30)
            s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 160, 96, "yuv420p"
            s.codec_context.time_base = s.time_base = Fraction(1, 30000)
            for t in times:
                fr = av.VideoFrame.from_ndarray(np.full((96, 160, 3), int(round(10 * t)) + 20, np.uint8), format="rgb24")
                fr.pts, fr.time_base = int(round(t * 30000)), Fraction(1, 30000)
                c.mux(s.encode(fr))
            c.mux(s.encode())
        imgs, got = S.decode_span(root / "rec.mp4", 7.03, 10.23)
        assert len(imgs) == 17 and np.abs(got - (7.03 + np.arange(17) / 5)).max() <= 0.026
        assert np.abs(np.array([i.mean() for i in imgs]) - 20 - 10 * got).max() < 2.5
        assert len(S.decode_span(root / "rec.mp4", 19.0, 22.0)[0]) in (5, 6)          # the recording ends before the clip
        data = (root / "rec.mp4").read_bytes()
        big = tar_of({"note.txt": b"x" * 700, "one/Export_py/Video_pitchshift.mp4": data, "two/" + "n" * 120 + "/v.mp4": data[:999]})
        with server({"/v.tar": big, "/rec.MP4": data}) as url:
            idx = S.tar_index(f"{url}/v.tar")
            assert [v[1] for v in idx.values()] == [700, len(data), 999] and list(idx)[2].startswith("two/n")
            off, size = idx["one/Export_py/Video_pitchshift.mp4"]
            assert big[off:off + size] == data
            videos = {"one": dict(url=f"{url}/v.tar", offset=off, size=size, md5=""),
                      "P01_01": dict(url=f"{url}/rec.MP4", offset=0, size=size, md5=hashlib.md5(data).hexdigest())}
            try:
                S.download({**videos["one"], "md5": "0" * 32}, root / "x.mp4")
                raise AssertionError("a wrong checksum was accepted")
            except IOError as e:
                assert "checksum" in str(e)
            for name, rec in (("holoassist", "one"), ("epic_kitchens", "P01_01")):
                mk = lambda k, a, b: dict(clip=f"{rec}/{k}", recording=rec, task="t", set="s", start=a, stop=b, seconds=b - a,
                                          action_seconds=b - a, text="dry hands with towel", fps=25.0)
                plan = S.make_plan(name, [mk(0, 1.0, 4.0), mk(1, 5.0, 7.0), mk(2, 19.0, 21.0)], lambda names: videos, 0, 100)[0]
                store = root / "v2" / name
                rep = S.pack_shard(name, store, 0, plan[0], videos, 1)
                assert rep["episodes"] == 2 and "shorter than 2 s" in rep["bad_episodes"][0]["error"], rep
                info = H.finalize(name, store, dict(shards=plan))
                assert info["hours_grid"] == round((16 + 11) / 5 / 3600, 2) and info["redistribute"] is (name == "holoassist")
                src = F.V2Source(F.V2Frames(name, plan[0][0]["split"], root=root / "v2", options=LoadOptions()), latents=object(), video="frames")
                assert len(src) == (16 - 6) + (11 - 6)          # "dry hands with towel" is wrong in EgoDex only
                for k in range(len(src)):
                    grey = src.get(k)["video_frames"].reshape(3, -1).mean(1)
                    assert np.abs(np.diff(grey) - 6).max() < 2 and src.get(k)["instruction"], grey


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
