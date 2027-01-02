# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "scikit-learn==1.7.2"]
# ///
"""Tests of the v2 data fixes (load_options.py, so100_calib.py, filter_v2.py and the load-time
options of v2_frames.py), on small synthetic stores; no real data needed.

Run from the repo root:
  uv run stages/06-v2-data/test_v2_fixes.py           # every test
  uv run stages/06-v2-data/test_v2_fixes.py -k calib  # names holding "calib"

  armnet turn    ArmnetBench's shoulder_lift turned over, wins and failures alike: the numbers of a store packed
                 the right way round, its statistics included; the reasoning texts' direction words too
  calib          the shoulder_lift / elbow_flex check: keep, flip and unsure sets; the CLI's file and
                 summary; the loader turns slot 1 over on flipped sets only, in state and action, and
                 the inverse gives the units back; no file, no change
  action scale   OPI_V2_ACTION_SCALE on every source, through the loader and in the FAST record: no movement is 0, grippers,
                 states and absolute targets are as before, range is as before bit for bit
  so100 symmetric  relative SO-100 targets: each set's own symmetric scale, turned joints, borrowed statistics, no range
  filter         every stage-1 rule on an episode made to break it (blank, frozen, no motion, gripper,
                 short, spike, label, duplicate across community sources), with 2 worker processes;
                 the idle trims; the loader leaves the dropped episodes out, ignores the reasons it is
                 told to, and with trims serves the trimmed episode numbered from 0
  soar domain    SOAR is the value domain "soar_paired", also from a store packed before that; ArmnetBench's wins
                 and failures share "armnetbench_paired" in the same way
  paraphrases    Fractal and BC-Z: 30% of training draws show a paraphrase, the value task stays
  roboarena done the 44 rollouts called failures whose task was done never load
  reason rows    reasoning text stays on its own picture with trims, idle chunks and half-weight sets; the
                 views pass the FAST report; chains of another packing are left out
  filters on     every quality filter is on by default, and a mix with one off or without its file is
                 refused (check_quality) unless OPI_V2_RESEARCH_UNFILTERED=1
  frame importance  FrameSkip's scores (frame_importance.py): the four signals on a made-up episode,
                 retention (count, first, last, gripper transitions, the sharpest change), snapping
                 and the uniform map; a scored store read back by the loader (V2Frames, V2Source:
                 every sample moves forward within its episode to a kept row; value-only sources and
                 stores without scores are left alone; idle-filtered samples); V2Mix keeps every
                 source's slots; the time per row and per thumbnail, and the estimate for 15M rows
  frame importance ends  the last chunk of an episode is drawn as without FrameSkip, on successes and on the
                 failures ranked against them alike; SOAR and the practice runs are left whole
  wrist          the wrist sidecar (wrist/shard-XXXX.parquet and .tar): joined on (episode, row as
                 packed) before the filters, the sort and OPI_V2_TRIM, in any row order; missing,
                 size-0 and near-blank rows have no view; an incomplete sidecar warns; a store
                 without one has none; V2Source gives has_wrist and wrist_image (colour jitter of its
                 own seed, no crop) only with wrist=True; the mix names the Tier-1 sets and warns
                 about a packed source without a weight
  so100 sets     the per-set text check (OPI_V2_SO100_SETS): wrong and unclear sets leave, a loose set is
                 sampled at every other row with its TD partners intact, the default text stays where
                 the set's check says it fits (filter lists and strict labels) and nowhere else;
                 without the option nothing changes; the committed file against the manifest
  bridge ivy     bridge_ivy.py on a small v1 Bridge store: only unlabelled teleoperated train episodes
                 with a written instruction; the rows equal BridgeFrames'; Bridge's tag, value key and
                 statistics; no val split; packing again with more labels; its share of the mixes and
                 how to switch it off
  draw weights   OPI_V2_AGIBOT_STATIC_WEIGHT and OPI_V2_TASK_TEMP: off, the mix of f843010; on, the exact shares, the limits
                 on how often a row comes round, true TD partners, and another hash and cache file
"""
from __future__ import annotations

import io
import json
import re
import os
import shutil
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
from load_options import SO100_SCALE, LoadOptions  # noqa: E402
from sources import SOURCES  # noqa: E402

TEXT = "Pick up the cube and put it in the box."


# ---------- a small synthetic store, with real (tiny) JPEG frames ----------
def jpeg(value: int, noise: int = 0, seed: int = 0, size: int = 8) -> bytes:
    """A size x size JPEG of one grey value (plus noise), quality 90 as the stores."""
    from PIL import Image
    im = np.full((size, size, 3), value, np.uint8)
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
    vec = lambda X: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(X, np.float32).reshape(-1)), len(X[0]))
    pq.write_table(pa.table(dict(
        episode=pa.array(cols["episode"], pa.int32()), row=pa.array(cols["row"], pa.int32()),
        frame=pa.array(cols["frame"], pa.int32()), state=vec(cols["state"]), action=vec(cols["action"]),
        jpeg_offset=pa.array([where[m][0] for m in names], pa.int64()),
        jpeg_size=pa.array([where[m][1] for m in names], pa.int32()),
        pixel_std=pa.array(cols["pixel_std"], pa.float32()))), d / "data" / "shard-0000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), d / "meta" / "episodes.parquet")
    make_text_table(d)
    emb = src.embodiment
    info = dict(source=source, embodiment=emb, horizon=src.horizon, action=src.action, dim_mask=C.DIM_MASK[emb],
                state_angles=C.STATE_ANGLES[emb], gripper_state=C.GRIPPER_STATE[emb],
                gripper_action=C.GRIPPER_ACTION[emb], converter=C.CONVERTER.get(source, 1), role=src.role,
                family=src.key_family)
    json.dump(info, open(d / "meta" / "info.json", "w"))
    if stats:
        with redirect_stdout(io.StringIO()):
            stats_v2.build(d)
    return Path(root)


def make_text_table(store: Path, leave_out=()):
    """The ViT head's instruction embeddings of a store (text_embed.py's two files): random numbers, one row for
    every text the loader can show but those in leave_out."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import v2_frames as F
    d = Path(store)
    texts = [t for t in F.shown_texts(pq.read_table(d / "meta" / "episodes.parquet")["instructions"].to_pylist(),
                                      F.load_paraphrases(d.name)) if t not in leave_out]
    np.save(d / "meta" / f"{F.TEXT_TABLE}.npy", np.random.default_rng(7).normal(0, 1, (len(texts), 768)).astype(np.float32))
    pq.write_table(pa.table({"row": pa.array(range(len(texts)), pa.int32()), "instruction": pa.array(texts, pa.string())}),
                   d / "meta" / f"{F.TEXT_TABLE}.parquet")


def make_wrist(store: Path, frames: dict, std: dict | None = None, order_seed: int = 0, shard: int = 0, folder: str = "wrist") -> Path:
    """A wrist sidecar beside a store's shard (pack layout of the wrist spec): <folder>/shard-XXXX.tar of
    JPEG bytes and <folder>/shard-XXXX.parquet with episode, row, wrist_offset, wrist_size, wrist_std for
    every key of frames ({(episode, row): JPEG bytes, or None for a row without a wrist view: offset -1,
    size 0}), the table's rows shuffled (order_seed) so a reader must join on the keys."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = Path(store) / folder
    d.mkdir(parents=True, exist_ok=True)
    tar_path = d / f"shard-{shard:04d}.tar"
    keys = sorted(frames)
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tar:
        for e, r in keys:
            if frames[(e, r)] is not None:
                info = tarfile.TarInfo(f"{e:07d}/{r:05d}.jpg")
                info.size = len(frames[(e, r)])
                tar.addfile(info, io.BytesIO(frames[(e, r)]))
    with tarfile.open(tar_path, "r") as tar:
        where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
    rows = []
    for e, r in keys:
        off, size = where.get(f"{e:07d}/{r:05d}.jpg", (-1, 0))
        rows.append(dict(episode=e, row=r, wrist_offset=off, wrist_size=size,
                         wrist_std=float((std or {}).get((e, r), 40.0)) if size else float("nan")))
    rows = [rows[i] for i in np.random.default_rng(order_seed).permutation(len(rows))]
    pq.write_table(pa.table(dict(episode=pa.array([x["episode"] for x in rows], pa.int32()),
                                 row=pa.array([x["row"] for x in rows], pa.int32()),
                                 wrist_offset=pa.array([x["wrist_offset"] for x in rows], pa.int64()),
                                 wrist_size=pa.array([x["wrist_size"] for x in rows], pa.int32()),
                                 wrist_std=pa.array([x["wrist_std"] for x in rows], pa.float32()))),
                   d / f"shard-{shard:04d}.parquet")
    return d


def opts(**kw) -> LoadOptions:
    return LoadOptions(**kw)


# ---------- task 1: SO-100 calibration ----------
class clean_env:
    """No OPI_V2_ variable but the given ones, for the length of the with block."""

    def __init__(self, **env):
        self.env = env

    def __enter__(self):
        self.old = {k: v for k, v in os.environ.items() if k.startswith("OPI_V2_")}
        for k in self.old:
            os.environ.pop(k)
        os.environ.update(self.env)

    def __exit__(self, *_):
        for k in [k for k in os.environ if k.startswith("OPI_V2_")]:
            os.environ.pop(k)
        os.environ.update(self.old)


def test_filters_on():
    """Every quality filter is on without any variable, its files found under the data root; build_mix
    reports each one that is off or without its file, and check_quality stops on any."""
    import filter_v2
    import load_options as LO
    import so100_calib as K
    from v2_frames import build_mix
    data = Path(tempfile.mkdtemp(prefix="opi-on-"))
    root = data / "datasets" / "v2"
    make_store(root, "droid", [eef_episode(40, still_start=12) for _ in range(3)])
    make_store(root, "so100_v1", [episode(40, set_name="u/one") for _ in range(3)])
    lists, calib = data / LO.DEFAULT_FILTER, data / LO.DEFAULT_CALIB

    def mix(**env):
        buf = io.StringIO()
        with clean_env(**env), redirect_stdout(buf):
            m = build_mix("train", root=root, bridge=False, weights={"droid": 0.5, "so100_v1": 0.5})
        return m, buf.getvalue()

    with clean_env():
        o = LoadOptions.from_env()
        assert o.filter_dir and o.trim and o.idle == 1.0 and o.calib and o.so100_unsure == "drop" and o.so100_sets == "ivy"
        assert not o.switched_off()
        r = o.resolved(root)
        assert (r.filter_dir, r.calib) == (str(lists), str(calib))
    # on, but nothing has made the files yet. SO-100's relative targets stop at once: nobody knows which sets count in degrees
    try:
        mix()
        raise AssertionError("one scale in degrees was used without the calibration verdicts")
    except RuntimeError as e:
        assert "so100_calib.py" in str(e) and "OPI_V2_SO100_RELATIVE=0" in str(e)
    m, log = mix(OPI_V2_SO100_RELATIVE="0")
    text = "\n".join(m.quality_problems)
    assert "droid: no filter list" in text and "so100_v1: no filter list" in text and "so100_v1: no calibration" in text, text
    try:
        LO.check_quality(m.quality_problems, {})
        raise AssertionError("a run without its filter lists was let through")
    except SystemExit as e:
        assert "droid: no filter list" in str(e) and "filter_v2.py" in str(e)
    for name in ("droid", "so100_v1"):
        with redirect_stdout(io.StringIO()):
            filter_v2.write_lists(lists, name, filter_v2.run_source(root / name, 1))
    json.dump(dict(format=K.FORMAT, slots=[1], sets={"so100_v1/u/one": dict(verdict="keep")}), open(calib, "w"))
    m, log = mix()
    assert m.quality_problems == [] and LO.check_quality([], {}) == "", m.quality_problems
    fr = m.sets[m.names.index("droid")].f
    assert fr.trims and fr.sample_rows is not None    # the trims and the idle chunks act without a variable
    for name, value in (("OPI_V2_FILTER", "off"), ("OPI_V2_TRIM", "0"), ("OPI_V2_IDLE", "0"), ("OPI_V2_SO100_CALIB", "off"),
                        ("OPI_V2_SO100_SETS", "off"), ("OPI_V2_LABELS", "off"), ("OPI_V2_FILTER_IGNORE", "short"),
                        ("OPI_V2_SO100_UNSURE", "keep")):
        m, _ = mix(**{name: value}, **(dict(OPI_V2_SO100_RELATIVE="0") if name == "OPI_V2_SO100_CALIB" else {}))
        assert len(m.quality_problems) == 1 and name in m.quality_problems[0], (name, m.quality_problems)
        try:
            LO.check_quality(m.quality_problems, {})
            raise AssertionError(f"{name}={value} was let through")
        except SystemExit:
            pass
    loud = LO.check_quality(m.quality_problems, {LO.UNFILTERED: "1"})
    assert "WARNING" in loud and "OPI_V2_SO100_UNSURE" in loud and "research only" in loud
    # a list made before the store was packed again does not pass silently
    keep = (lists / "droid.csv").read_text().splitlines()
    (lists / "droid.csv").write_text("\n".join(keep[:-1]) + "\n")
    m, _ = mix()
    assert len(m.quality_problems) == 1 and "1 of 3 train episodes are not in the filter list" in m.quality_problems[0]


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


def test_armnet_turn():
    """Source.turn: what the loader serves for ArmnetBench is, number for number, what it would serve had the
    store been packed with shoulder_lift the other way round and its statistics computed after that."""
    import shutil
    import so100_calib as K
    import stats_v2
    from dataclasses import replace
    from v2_frames import Normaliser, ReasonView, V2Frames, V2Source, turn_text
    assert {n for n, s in SOURCES.items() if s.turn} == {"armnetbench", "armnetbench_fail", "so101_sim"}
    assert all(SOURCES[n].turn == K.SLOTS for n in ("armnetbench", "armnetbench_fail"))

    def pack(sign):
        rng, root = np.random.default_rng(0), Path(tempfile.mkdtemp(prefix="opi-armnet-"))
        for name, ok in (("armnetbench", True), ("armnetbench_fail", False)):
            eps = []
            for k in range(4):
                n = 160
                t = np.sin(np.linspace(0, 3 * np.pi, n) + k)
                s = np.c_[rng.normal(0, 5, n), sign * (-13 - 40 * t + rng.normal(0, 2, n)), 50 * t + rng.normal(0, 2, n), rng.normal(0, 5, (n, 2)),
                          np.zeros(n), np.r_[np.full(n // 2, 30.0), np.full(n - n // 2, 2.0)]]
                eps.append(episode(n, s, np.r_[s[1:], s[-1:]], robot="so101", success=ok))
            d = make_store(root, name, eps) / name
            if not ok:                                            # the failures borrow the wins' statistics
                json.dump(stats_v2.borrowed(d, root), open(d / "meta" / "stats.json", "w"))
        return root
    raw, right = pack(1), pack(-1)
    ref, v = K.decide({n: K.measure(K.set_rows(raw / n))[n] for n in ("armnetbench", "armnetbench_fail")}, reference=1)
    assert {x["verdict"] for x in v.values()} == {"flip"}, v
    for relative in (False, True):
        for name in ("armnetbench", "armnetbench_fail"):
            o = opts(so100_relative=relative)
            with redirect_stdout(io.StringIO()) as out:
                a = V2Frames(name, "train", root=raw, options=o)
            assert "turned over" in out.getvalue()
            src, SOURCES[name] = SOURCES[name], replace(SOURCES[name], turn=())
            try:
                with redirect_stdout(io.StringIO()):
                    b, c = (V2Frames(name, "train", root=r, options=o) for r in (right, raw))
            finally:
                SOURCES[name] = src
            assert len(a) == len(b) and a.norm_of[0].turn == [1] and b.norm_of[0].turn == c.norm_of[0].turn == []
            Sa, Sb, Sc = (f.norm_of[0].state(f.state) for f in (a, b, c))
            assert np.allclose(Sa, Sb, atol=1e-5) and K.corr(Sa[:, 1], Sa[:, 2]) > 0.9 > -0.9 > K.corr(Sc[:, 1], Sc[:, 2])
            for i in range(0, len(a), 37):
                x, y, z = (f.chunk(i)[0] for f in (a, b, c))
                assert np.allclose(x, y, atol=1e-5) and np.allclose(x[:, 1], -z[:, 1], atol=1e-5)
            st = a.state[5]
            # back to the robot's own numbers (values inside the p01 ... p99 range: the rest is clipped)
            back, one = a.norm_of[0].action_inverse(a.norm_of[0].action(a.action[5:6], st), st)[0], a.action[5]
            inside = np.abs(a.norm_of[0].action(a.action[5:6], st)[0]) < 1
            assert inside[1] and np.allclose(back[inside], one[inside], atol=1e-3)
    # the policy server builds its Normaliser from the statistics alone
    assert Normaliser(json.load(open(raw / "armnetbench_fail" / "meta" / "stats.json")), "armnetbench_fail").turn == [1]
    # the reasoning texts name the raw direction: turned over with the numbers, and only with them
    for x, y in (("Move shoulder pan +, shoulder lift +, elbow -.", "Move shoulder pan +, shoulder lift -, elbow -."),
                 ("Shoulder pan minus, lift minus, elbow plus.", "Shoulder pan minus, lift plus, elbow plus."),
                 ("Goal: lift the cup. Lift shoulder and lower elbow.", "Goal: lift the cup. Lower shoulder and lower elbow."),
                 ("Move shoulder down, wrist flex up.", "Move shoulder up, wrist flex up."),
                 ("Lift shoulder plus, then lower the shoulder.", "Lift shoulder minus, then lift the shoulder."),
                 ("The cup lifts off. Move wrist roll +.", "The cup lifts off. Move wrist roll +.")):
        assert turn_text(x) == y, (x, turn_text(x))
    assert turn_text(None) is None
    for x, y in (("Move shoulder pan +, shoulder lift +, elbow -.", "Move shoulder pan +, shoulder lift -, elbow +."),
                 ("Move shoulder up and elbow up, wrist flex -.", "Move shoulder down and elbow down, wrist flex -."),
                 ("Lift shoulder and lower elbow.", "Lower shoulder and lift elbow."), ("Raise the elbow, elbow flex plus.", "Lower the elbow, elbow flex minus."),
                 ("Move shoulder and elbow.", "Move shoulder and elbow.")):
        assert turn_text(x, [1, 2]) == y, (x, turn_text(x, [1, 2]))
    # the elbow's own words, and the ones that are not its or the shoulder lift's
    for x, y in (("Pan left, lower shoulder, extend elbow, flex wrist up.", "Pan left, lift shoulder, retract elbow, flex wrist up."),
                 ("Lift shoulder, bend elbow.", "Lower shoulder, extend elbow."), ("Goal: reach. Retract elbow, roll wrist left.", "Goal: reach. Extend elbow, roll wrist left."),
                 ("Move shoulder up, elbow out, wrist flex up.", "Move shoulder down, elbow in, wrist flex up."),
                 ("Move shoulder pan left, elbow in, then elbow right.", "Move shoulder pan left, elbow out, then elbow left."),
                 ("Move shoulder and elbow down.", "Move shoulder and elbow up."), ("Lower shoulder and elbow.", "Lift shoulder and elbow."),
                 ("Pan shoulder minus, wrist flex out.", "Pan shoulder minus, wrist flex out.")):
        assert turn_text(x, [1, 2]) == y, (x, turn_text(x, [1, 2]))
    # only the lift turns: a direction said of both is said of each, any other stays the elbow's
    for x, y in (("Move shoulder and elbow down, wrist flex.", "Move shoulder up and elbow down, wrist flex."),
                 ("Move shoulder lift and elbow plus.", "Move shoulder lift minus and elbow plus."),
                 ("Pan left, lower shoulder and elbow.", "Pan left, lift shoulder and lower elbow."),
                 ("Lift shoulder and extend elbow, elbow out.", "Lower shoulder and extend elbow, elbow out."),
                 ("Lift shoulder, elbow minus.", "Lower shoulder, elbow minus."), ("Lift shoulder and elbow minus.", "Lower shoulder and elbow minus."),
                 ("Pan shoulder plus, lift minus.", "Pan shoulder plus, lift plus."), ("Pan shoulder up.", "Pan shoulder up."),
                 ("Goal: lift higher. Lift up the cup.", "Goal: lift higher. Lift up the cup."), ("Shoulder and elbow stay.", "Shoulder and elbow stay.")):
        assert turn_text(x) == y, (x, turn_text(x))
    text = "Move shoulder lift plus, elbow minus."
    lab = [dict(episode_index=0, frame=0, is_task=False, motion=text, memory_out=None, subtask=None, latest_subtask="reach")]
    with redirect_stdout(io.StringIO()):
        a, d = V2Frames("armnetbench", "train", root=raw, options=opts()), V2Frames("droid", "train", root=make_store(
            Path(tempfile.mkdtemp(prefix="opi-armnet-")), "droid", [eef_episode(40)]), options=opts())
    assert ReasonView(V2Source(a), lab).get(0)["reason"]["motion"] == "Move shoulder lift minus, elbow minus."
    assert ReasonView(V2Source(d), lab).get(0)["reason"]["motion"] == lab[0]["motion"] == text
    # a source with turned and unturned episodes (the community sets): each text follows its own episode
    from types import SimpleNamespace as NS
    mixed = NS(rows=np.arange(4), f=NS(ep=np.array([0, 0, 1, 1]), frame=np.array([0, 1, 0, 1]), norm_of={0: NS(turn=[1]), 1: NS(turn=[])}))
    view = ReasonView(mixed, lab + [dict(lab[0], episode_index=1)])
    assert [view.index[e][0][1]["motion"] for e in (0, 1)] == ["Move shoulder lift minus, elbow minus.", text]
    for r in (raw, right):
        shutil.rmtree(r)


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
        i, j = fixed.ep_start[e], plain.ep_start[e]
        s0, s1 = plain.norm_of[e].state(plain.state[j]), fixed.norm_of[e].state(fixed.state[i])
        a0, a1 = plain.chunk(j)[0], fixed.chunk(i)[0]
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
    # unsure sets (c/still): every episode leaves by default; OPI_V2_SO100_UNSURE=keep keeps them
    still = {e for e in plain.ep_start if plain.stats_key[e] == "so100_v1/c/still"}
    assert len(still) == 2 and not still & set(fixed.ep_start) and set(fixed.ep_start) == set(plain.ep_start) - still
    assert fixed.calib == dict(sets=3, flip=1, unsure_sets=1, unsure_episodes=2, bad_sets=0, bad_episodes=0, unknown=0), fixed.calib
    assert K.load_verdicts(out)["so100_v1/c/still"] == "unsure"
    with redirect_stdout(io.StringIO()):
        kept = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(calib=str(out), so100_unsure="keep"))
    assert set(kept.ep_start) == set(plain.ep_start) and kept.calib["unsure_episodes"] == 0
    assert {e for e in kept.ep_start if kept.norm_of[e].turn} == flipped
    # the variables: drop is the default with a verdict file, keep is asked for, and either needs one
    env = {k: os.environ.get(k) for k in ("OPI_V2_SO100_CALIB", "OPI_V2_SO100_UNSURE")}
    try:
        os.environ["OPI_V2_SO100_CALIB"] = str(out)
        os.environ.pop("OPI_V2_SO100_UNSURE", None)
        o = LoadOptions.from_env()
        assert o.so100_unsure == "drop" and "so100_unsure='drop'" in o.describe()
        os.environ["OPI_V2_SO100_UNSURE"] = "keep"
        assert LoadOptions.from_env().so100_unsure == "keep"
        os.environ["OPI_V2_SO100_CALIB"] = "off"
        try:
            LoadOptions.from_env()
            raise AssertionError("OPI_V2_SO100_UNSURE without a verdict file was accepted")
        except ValueError as e:
            assert "OPI_V2_SO100_CALIB" in str(e)
        os.environ.pop("OPI_V2_SO100_UNSURE")
        assert "so100_unsure" not in LoadOptions.from_env().describe()
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v



def arm_rows(kind: str, seed: int, n: int = 120, alike: float = 0.8):
    """(state, action) [n, 7] of an arm that reaches out and back twice with its gripper held level, counted as `kind` counts its
    joints. alike: how much elbow and shoulder move together (1: one motion; 0: each its own)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, n)
    a = (1 - np.cos(t)) / 2                                            # 0 folded ... 1 reached out
    b = alike * a + (1 - alike) * (1 - np.cos(2.7 * t + seed)) / 2
    lift, elbow = 190 - 130 * a, 178 - 130 * b                         # the old calibration
    wrist = lift - elbow + 60 + rng.normal(0, 0.5, n)                  # -lift + elbow + wrist: the gripper's tilt
    lift, elbow = dict(old=(lift, elbow), new=(90 - lift, elbow - 90), both=(180 - lift, 180 - elbow),
                       own_zero=(280 - lift, elbow - 88), wraps=((lift + 180) % 360 - 180, elbow), radians=(lift, elbow))[kind]
    pan = 30 * np.sin(t / 2) + rng.normal(0, 1, n)
    S = np.c_[pan, lift + rng.normal(0, 0.3, n), elbow + rng.normal(0, 0.3, n), wrist, 5 * np.sin(t), np.zeros(n), np.where(a > 0.5, 30.0, 2.0)]
    A = np.r_[S[1:], S[-1:]]
    if kind == "wraps":                                                # the state jumps by a turn, the target does not
        A[:, 1] = np.where(A[:, 1] < -90, A[:, 1] + 360, A[:, 1])
    if kind == "radians":
        A[:, :5] = np.radians(A[:, :5])
    return S, A


def test_calib_votes():
    """The three votes on real cases of the community sets: a weak correlation that range and tilt settle; a wrong strong-looking
    one that they outvote; both joints reversed; a zero of the owner's own; a joint that wraps; targets in other units."""
    import so100_calib as K
    from v2_frames import ReasonView, V2Frames, V2Source
    kinds = {"a/old": ("old", 0.8), "a/old2": ("old", 0.8), "b/old_board": ("old", 0.0), "c/new": ("new", 0.8), "c/new_board": ("new", 0.0),
             "d/both": ("both", 0.8), "e/own": ("own_zero", 0.8), "f/wraps": ("wraps", 0.8), "g/radians": ("radians", 0.8)}
    eps = [episode(120, *arm_rows(kind, 10 * k + j, alike=alike), set_name=name) for k, (name, (kind, alike)) in enumerate(kinds.items()) for j in range(5)]
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-votes-")), "so100_v1", eps)
    m = {k.split("/", 1)[1]: v for k, v in K.measure(K.set_rows(root / "so100_v1")).items()}
    ref, got = K.decide(m)
    assert ref == 1 and abs(m["b/old_board"]["corr"]) < 0.5 and abs(m["c/new_board"]["corr"]) < 0.5, {k: v["corr"] for k, v in m.items()}
    want = {"a/old": "keep", "a/old2": "keep", "b/old_board": "keep", "c/new": [1], "c/new_board": [1], "d/both": [1, 2], "e/own": [1],
            "f/wraps": "bad", "g/radians": "bad"}
    assert {k: v.get("slots", v["verdict"]) for k, v in got.items()} == want, {k: (v["verdict"], K.votes(v)) for k, v in got.items()}
    assert got["f/wraps"]["why"] == "wraps" and K.votes(m["e/own"])["range"] == 1        # the range alone has e/own wrong
    # sheep: a correlation of -0.52 against range and tilt; a set whose votes split stays unsure; and seen from the new calibration
    sheep = dict(m["b/old_board"], corr=-0.52)
    assert K.votes(sheep) == dict(corr=-1, range=1, pitch=1) and K.directions(sheep) == (1, 1)
    assert K.directions(dict(sheep, tilt=dict(sheep["tilt"], **{"-+": 10.0, "++": 10.5}))) == (0, 1)
    assert {k: v.get("slots", v["verdict"]) for k, v in K.decide(m, reference=-1)[1].items()} == {
        k: x if x == "bad" else [1] if x == "keep" else [2] if x == [1, 2] else "keep" for k, x in want.items()}
    # both joints reversed or not hangs on the tilt alone: close (paszea/so100_lego_mix, 15.3 against 13.7) is unsure, either way round
    lego = dict(corr=0.91, lift_p01=-9.6, lift_p99=129.4, elbow_p01=-0.4, elbow_p99=119.7, lift_first=-9.3, elbow_first=-0.2, follow_corr=0.97, follow_slope=0.97, apart=0.0)
    for usual, both, say in ((15.277, 13.683, "unsure"), (13.683, 15.277, "unsure"), (16.6, 13.683, [1, 2]), (13.683, 16.6, "keep")):
        v = K.decide({"x": dict(lego, tilt={"-+": usual, "--": 44.7, "++": 37.2, "+-": both})})[1]["x"]
        assert v.get("slots", v["verdict"]) == say, (usual, both, v)
    # folded low with the usual directions (a push task that rests stretched out) is not taken for reversed
    assert K.directions(dict(m["a/old"], lift_first=-9.0, elbow_first=17.0)) == (1, 1)
    # through the file and the loader: slots per set, the bad ones out whatever OPI_V2_SO100_UNSURE says
    out = root / "calib.json"
    json.dump(K.document(*K.decide(K.measure(K.set_rows(root / "so100_v1")))), open(out, "w"))
    with redirect_stdout(io.StringIO()) as said:
        fr = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(calib=str(out), so100_unsure="keep"))
    assert fr.calib == dict(sets=9, flip=4, unsure_sets=0, unsure_episodes=0, bad_sets=2, bad_episodes=10, unknown=0), fr.calib
    assert "10 episodes" in said.getvalue() and not fr.quality_problems
    assert {fr.stats_key[e].split("/", 1)[1] for e in fr.ep_start} == {k for k, v in want.items() if v != "bad"}
    # every arm now says the same thing: folded is high on both, and both fall as it reaches out
    for e, i in fr.ep_start.items():
        s, x = fr.norm_of[e].state(fr.state[i: i + 120]), fr.chunk(i + 8)[0]
        out_there = 30                                                 # reached out, a quarter of the way in
        assert s[0, 1] > 0.8 and (s[0, 2] > 0.3 or "board" in fr.stats_key[e]) and s[out_there, 1] < -0.8, (fr.stats_key[e], s[0], s[out_there])
        assert x[-1, 1] < x[0, 1], fr.stats_key[e]
        raw = fr.action[i + 40: i + 48]
        n = fr.norm_of[e]
        inside = np.abs(n.action(raw)[:, :5]) < 1
        assert np.allclose(n.action_inverse(n.action(raw))[:, :5][inside], raw[:, :5][inside], atol=1e-2)
    # the texts of a set with both joints reversed follow
    e = next(e for e in fr.ep_start if fr.stats_key[e].endswith("d/both"))
    lab = [dict(episode_index=e, frame=0, is_task=False, motion="Move shoulder lift +, elbow +.", memory_out=None, subtask=None, latest_subtask="reach")]
    view = ReasonView(V2Source(fr), lab)
    assert view.get(0)["reason"]["motion"] == "Move shoulder lift -, elbow -."
    # a file of the old rule still reads, and the loader says that it is old
    old = dict(format=K.FORMATS[1], slots=[1], sets={k: dict(verdict="flip" if "slots" in v else "keep") for k, v in json.load(open(out))["sets"].items()})
    json.dump(old, open(out, "w"))
    assert set(map(tuple, K.load_flips(out).values())) == {(1,)}
    with redirect_stdout(io.StringIO()):
        fr = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(calib=str(out)))
    assert len(fr.quality_problems) == 1 and "so100_calib.py again" in fr.quality_problems[0]


def test_gripper_reasons():
    """psg777's grippers count like all others (26 Dec): no set is turned over, and its labels, asked with open and shut the wrong way
    round, leave the reasoning view."""
    from sources import GRIPPER_LOW_OPEN_OWNERS, gripper_low_open, reason_gripper_wrong
    from v2_frames import ReasonView, V2Frames, V2Source
    assert GRIPPER_LOW_OPEN_OWNERS == () and not gripper_low_open("so100_v3/psg777/redtape1")
    assert reason_gripper_wrong("so100_v3/psg777/redtape1") and not reason_gripper_wrong("so100_v3/x/y") and not reason_gripper_wrong("droid")
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-psg-")), "so100_v3", [episode(40, set_name="psg777/redtape1"), episode(40, set_name="x/y")])
    fr = V2Frames("so100_v3", "train", root=root, labels="off", options=opts())
    for e, i in fr.ep_start.items():                                   # 40 open, then 2 shut
        assert fr.norm_of[e].state(fr.state[i])[6] > 0.95 and fr.norm_of[e].state(fr.state[i + 39])[6] < 0.05
        assert fr.chunk(i)[0][0, 6] > 0.95
    lab = [dict(episode_index=e, frame=0, is_task=False, motion="Close gripper.", memory_out=None, subtask=None, latest_subtask="reach") for e in (0, 1)]
    with redirect_stdout(io.StringIO()) as said:
        view = ReasonView(V2Source(fr), lab)
    assert set(view.index) == {1} and "1 labelled episodes left out" in said.getvalue() and set(fr.ep[view.frame_rows]) == {1}


def test_so100_scale():
    """OPI_V2_SO100_SCALE: five degrees are the same motion on every set, whatever its units, range and direction; it needs the
    relative targets and the verdicts, and the tokenizer record names it only then."""
    import so100_calib as K
    import v2_frames as F
    import fast_record
    kinds = {"a/old": "old", "c/new": "new", "d/both": "both"}
    eps = []
    for k, (name, kind) in enumerate(kinds.items()):
        for j in range(5):
            S, A = arm_rows(kind, j, alike=0.95)                       # the same motions in every set
            if kind == "new":                                          # -100 ... 100 of each joint's range
                S[:, :5], A[:, :5] = S[:, :5] / F.SO100_DEGREES, A[:, :5] / F.SO100_DEGREES
                assert np.abs(S[:, :5]).max() < 101
            eps.append(episode(120, S, A, set_name=name))
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-scale-")), "so100_v1", eps)
    calib = root / "calib.json"
    json.dump(K.document(*K.decide(K.measure(K.set_rows(root / "so100_v1")))), open(calib, "w"))
    assert K.load_percent(calib) == {"so100_v1/c/new"}
    load = lambda **kw: F.V2Frames("so100_v1", "train", root=root, labels="off", options=opts(calib=str(calib), so100_relative=True, **kw))
    with redirect_stdout(io.StringIO()) as said:
        one, own = load(so100_scale="50,90,90,60,60"), load()
    assert "one scale on all 3 sets" in said.getvalue()
    first = {k: next(i for e, i in one.ep_start.items() if one.stats_key[e].endswith(k)) for k in kinds}
    for j in range(0, 110, 7):
        x = {k: one.chunk(i + j)[0] for k, i in first.items()}
        raw = one.action[first["a/old"] + j: first["a/old"] + j + 8, :5] - one.state[first["a/old"] + j, :5]
        assert np.allclose(x["a/old"][:, :5], np.clip(raw / [50, 90, 90, 60, 60], -2, 2), atol=1e-4), j
        assert all(np.allclose(x[k][:, :5], x["a/old"][:, :5], atol=0.05) for k in kinds), j        # the noise is per joint reading
        assert np.allclose(x["a/old"][:, 6], own.chunk(first["a/old"] + j)[0][:, 6])
        for k, i in first.items():
            n, st = one.norm_of[int(one.ep[i])], one.state[i + j]
            assert np.allclose(n.action_inverse(x[k], st)[:, :5], one.action[i + j: i + j + 8, :5], atol=1e-2)
    assert F.fast_options(one.opts, 2.0)["so100_scale"] == "50,90,90,60,60" and "so100_scale" not in F.fast_options(opts(), 2.0)
    assert fast_record.problems(dict(F.fast_options(own.opts, 2.0), stats={}), dict(F.fast_options(one.opts, 2.0), stats={}))[0].startswith("OPI_V2_SO100_SCALE")
    for env, ok in ((dict(OPI_V2_SO100_SCALE="50,90,90,60,60"), True), (dict(OPI_V2_SO100_SCALE="50,90,90,60,60", OPI_V2_SO100_RELATIVE="0"), False),
                    (dict(OPI_V2_SO100_SCALE="50,90,90,60,60", OPI_V2_ACTION_SCALE="range"), False), (dict(OPI_V2_SO100_SCALE="50,90"), False),
                    (dict(OPI_V2_SO100_SCALE="pooled", OPI_V2_SO100_RELATIVE="1"), False), (dict(OPI_V2_SO100_SCALE=" 50, 90,90,60,60", OPI_V2_SO100_RELATIVE="1"), True)):
        with clean_env(**env):
            try:
                assert LoadOptions.from_env().so100_scale == "50,90,90,60,60" and ok, env
            except ValueError as e:
                assert not ok and "OPI_V2_SO100_SCALE" in str(e), env
    try:
        with redirect_stdout(io.StringIO()):
            F.V2Frames("so100_v1", "train", root=root, labels="off", options=opts(so100_relative=True, so100_scale="50,90,90,60,60"))
        raise AssertionError("degrees without the verdicts were accepted")
    except RuntimeError as e:
        assert "so100_calib" in str(e)


def test_so100_default():
    """What the launch trains the SO-100 family on, with no variable set: relative targets over one scale in degrees, the same for every
    set of every store and for ArmnetBench, wins and failures. Holding still is exactly 0 on the five joints, the gripper is the
    one of the absolute targets, and the target comes back to 1e-5 degrees. The numbers go into the run's settings, its mix hash
    and its cache name, and a tokenizer fitted on others is refused. The variables still choose other targets. A percent set too small
    for statistics of its own is turned into degrees like the others. A set that the reasoning labels leave out as a whole changes
    none of it: the refit does not know those labels, and its tokenizer is still this run's."""
    import argparse as ap
    import pyarrow as pa
    import pyarrow.parquet as pq
    import so100_calib as K
    import stats_v2
    import v2_frames as F
    import fast_record as FR
    import load_options as LO
    import mix_cache as MC
    from sources import SO100_IN_DEGREES
    data = Path(tempfile.mkdtemp(prefix="opi-so100def-"))
    root, inside = data / "datasets" / "v2", SO100_IN_DEGREES[0]                      # a set in degrees that looks like percent
    percent = lambda S, A: tuple(np.c_[x[:, :5] / F.SO100_DEGREES, x[:, 5:]] for x in (S, A))
    arms = lambda kind, how=lambda *x: x, **kw: [episode(120, *how(*arm_rows(kind, j, alike=0.95)), **kw) for j in range(5)]
    make_store(root, "so100_v1", arms("old", set_name="a/old") + arms("new", percent, set_name="c/new"))
    make_store(root, "so100_v3", arms("old", set_name="a/old") + arms("new", percent, set_name="c/new") + arms("new", set_name=inside.split("/", 1)[1])
               + arms("new", percent, set_name="s/small")[:2] + arms("old", set_name="w/wrong")[:2])
    small, wrong = "so100_v3/s/small", "so100_v3/w/wrong"
    packed = json.loads((root / "so100_v3" / "meta" / "stats.json").read_text())       # both on the pooled entry, whose sets in degrees go past 100
    assert set(packed["fallback"]) == {small, wrong} and packed["keys"][packed["fallback"][small]]["state"]["p99"][1] > 150
    make_store(root, "armnetbench", arms("new", robot="so101"))
    make_store(root, "armnetbench_fail", arms("new", robot="so101", success=False), stats=False)
    (root / "armnetbench_fail" / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(root / "armnetbench_fail", root)))
    calib = data / LO.DEFAULT_CALIB
    calib.parent.mkdir(parents=True)
    calib.write_text(json.dumps(K.document(*K.decide({**K.measure(K.set_rows(root / "so100_v1")), **K.measure(K.set_rows(root / "so100_v3"))}))))
    assert K.load_percent(calib) == {"so100_v1/c/new", "so100_v3/c/new", small, inside}      # inside: the file cannot tell, the steps of its servos can
    plain = dict(OPI_V2_LABELS="off", OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="0", OPI_V2_SO100_SETS="off")
    share = dict(so100_v1=0.4, so100_v3=0.3, armnetbench=0.2, armnetbench_fail=0.1)
    args = ap.Namespace(data_root=str(data))

    def run(**env):
        with clean_env(**plain, **env), redirect_stdout(io.StringIO()):
            m = F.V2Mix({n: F.V2Source(F.V2Frames(n, "train", root=root)) for n in share}, share)
            return m, F.fast_fitted_on(root=root, data_root=data), MC.fingerprint("train", args, root)
    mix, fit, name = run()
    deg = np.array([float(x) for x in SO100_SCALE.split(",")])
    assert (deg > 50).all() and (deg < 100).all()
    worst = most = 0.0
    absolute = {f.source: f for f in (s.f for s in run(OPI_V2_SO100_RELATIVE="0")[0].sets)}
    for f in (s.f for s in mix.sets):
        old = absolute[f.source]
        assert f.opts.so100_relative and old.rel_scale is None
        for e, i in f.ep_start.items():
            key, n = f.stats_key[e], f.norm_of[e]
            unit = F.SO100_DEGREES if key.endswith("c/new") or key == small else np.ones(5)
            assert np.array_equal(n.rel_m, deg / unit), key                           # the same degrees everywhere
            sign = np.where(np.isin(np.arange(5), n.turn), -1, 1)
            assert list(sign) == [1, 1 if key.endswith("a/old") or key == wrong else -1, 1, 1, 1], key
            for r in range(i, i + 110, 9):
                st, raw = f.state[r], f.action[r: r + 8]
                hold = np.tile(np.r_[st[:6], 25.0], (8, 1))
                assert (n.action(hold, st)[:, :5] == 0).all(), key                     # exactly
                x = f.chunk(r)[0]
                want = (raw[:, :5].astype(np.float64) - st[:5]) * unit * sign / deg    # degrees over the one scale
                assert np.abs(want).max() < 2 and np.allclose(x[:, :5], want, atol=1e-6), key
                assert np.array_equal(x[:, 5:], old.chunk(r)[0][:, 5:]) and np.array_equal(n.state(st), old.norm_of[e].state(st)), key
                back = n.action_inverse(x, st)
                worst, most = max(worst, float((np.abs(back[:, :5].astype(np.float64) - raw[:, :5]) * unit).max())), max(most, np.abs(want).max())
                assert np.array_equal(n.action_inverse(np.zeros((8, 7), np.float32), st)[:, :5], np.tile(st[:5], (8, 1))), key
    assert worst < 1e-5 and most > 0.5, (worst, most)
    # what a run writes down, and what another scale changes
    got = mix.so100_settings()
    assert got["so100_relative"] is True and got["so100_scale"] == deg.tolist() and json.loads(json.dumps(got)) == got
    assert got["so100_degrees"] == F.SO100_DEGREES.tolist()
    new = np.array(got["so100_arm"]["new"]["state"])
    assert got["so100_arm"]["new"]["sets"] == 4 and got["so100_arm"]["old"]["sets"] == 2, got["so100_arm"]      # c/new and ArmnetBench, twice each
    assert -105 < new[0, 1] < -90 and 25 < new[1, 1] < 35, new                        # 90 - lift, in degrees
    assert fit["so100_relative"] is True and fit["so100_scale"] == SO100_SCALE and FR.problems(fit, mix.fast_settings()) == []
    same = run(OPI_V2_SO100_RELATIVE="1", OPI_V2_SO100_SCALE=SO100_SCALE)[0]
    assert same.contents() == mix.contents() and same.fast_settings() == mix.fast_settings()
    # with reasoning labels, as in a launch: they say that both episodes of w/wrong and one of a/old show another task
    v3 = next(s.f for s in mix.sets if s.f.source == "so100_v3")
    gone = {e for e, k in v3.stats_key.items() if k == wrong} | {min(v3.ep_start)}
    lab = data / "derived" / "reason-v2" / "so100_v3" / "label-off" / "reasoning.parquet"
    lab.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(r, instruction_matches_video=r["episode_index"] not in gone)
                                         for r in reason_rows({e: 120 for e in v3.ep_start}, text=v3.instructions[0][0])]), lab)
    with clean_env(**plain), redirect_stdout(io.StringIO()):
        told = F.build_mix("train", ap.Namespace(data_root=str(data), reasoning=1), root=root, bridge=False, weights=share)
        cut = F.V2Frames("so100_v3", "train", root=root, mismatched={e: v3.instructions[e][0] for e in gone})
    left = next(s.f for n, s in zip(told.names, told.sets) if n == "so100_v3")
    assert "so100_v3" not in F.REASON_MIX and "so100_v3+reason" not in told.names and left.mismatched_drops == cut.mismatched_drops == 3
    assert wrong not in {left.stats_key[e] for e in left.ep_start} == {cut.stats_key[e] for e in cut.ep_start}
    assert cut.rel_scale == left.rel_scale == v3.rel_scale and set(v3.rel_scale) == {*packed["keys"], *packed["fallback"]}
    assert told.so100_scales() == mix.so100_scales() and FR.problems(fit, told.fast_settings()) == [], FR.problems(fit, told.fast_settings())
    names = {name}
    for env, word in ((dict(OPI_V2_SO100_SCALE="57,96,92,62.5,62.5"), "OPI_V2_SO100_SCALE: fitted with 58,98.2,"), (dict(OPI_V2_SO100_SCALE="symmetric"), "OPI_V2_SO100_SCALE"),
                      (dict(OPI_V2_SO100_RELATIVE="0"), "OPI_V2_SO100_RELATIVE: fitted with True, the run has False")):
        m, other, cache = run(**env)
        bad = FR.problems(fit, m.fast_settings())
        assert any(x.startswith(word) for x in bad) and any(x.startswith("other action statistics") for x in bad), (env, bad)
        assert FR.problems(other, m.fast_settings()) == [] and m.contents()["hash"] != mix.contents()["hash"] and m.contents()["rows"] == mix.contents()["rows"]
        assert m.so100_settings()["so100_scale"] == (None if "OPI_V2_SO100_RELATIVE" in env else "symmetric" if "symmetric" in env.values() else [57.0, 96.0, 92.0, 62.5, 62.5])
        assert (m.so100_settings()["so100_degrees"] is None) == ("57,96,92,62.5,62.5" not in env.values())
        assert cache not in names, env
        names.add(cache)
    was = LO.SO100_SCALE
    try:                                                                              # another default, and no variable
        LO.SO100_SCALE = "57,96,92,62.5,62.5"
        with clean_env(**plain):
            assert MC.fingerprint("train", args, root) not in names
    finally:
        LO.SO100_SCALE = was
    print(f"  one scale {SO100_SCALE}: worst round trip {worst:.1e} degrees, largest target {most:.2f}")


def scale_stats(name: str, seed: int = 0) -> dict:
    """Made-up statistics of a source, one-sided on purpose: a movement of 0 is far from the middle of p01 ... p99."""
    src, rng = SOURCES[name], np.random.default_rng(seed)
    dim = C.DIM_MASK[src.embodiment]
    D = len(dim)
    part = lambda lo, hi: dict(p01=(lo * rng.uniform(0.5, 1, D)).tolist(), p99=(hi * rng.uniform(0.5, 1, D)).tolist())
    st = dict(source=name, keys={name: dict(state=part(-1, 3), action=part(-0.02, 0.09), state_center=[0.0] * D)}, state_angles=[],
              gripper_state=C.GRIPPER_STATE[src.embodiment], gripper_action=C.GRIPPER_ACTION[src.embodiment])
    if src.embodiment in C.RELATIVE:
        slots = [k for k in range(D) if dim[k] and k % 7 != 6]
        st["relative"] = dict(slots=slots, keys={name: dict(p01=rng.uniform(-9, -2, len(slots)).tolist(), p99=rng.uniform(15, 40, len(slots)).tolist())},
                              rotations=list(C.ROTATIONS.get(src.embodiment, ())))
    return st


def test_action_scale_every_source():
    """OPI_V2_ACTION_SCALE on every source of sources.py: symmetric gives 0 for no movement on every movement slot, and changes nothing
    else; range gives the numbers of before, bit for bit; the inverse gives the action back under both."""
    from v2_frames import Normaliser
    kinds = {"delta": 0, "relative": 0, "absolute": 0}
    for name, src in SOURCES.items():
        if src.embodiment not in C.DIM_MASK or src.role == "video_only":
            continue
        st = scale_stats(name)
        e = st["keys"][name]
        D = len(e["action"]["p01"])
        old, new = Normaliser(st, name), Normaliser(st, name, action_scale="symmetric")
        assert old.action_scale == "range"
        arm, grips = [k for k in range(D) if k % 7 != 6], [k for k in range(D) if k % 7 == 6]
        kind = "relative" if src.embodiment in C.RELATIVE else "delta" if src.action == "delta_eef" else "absolute"
        kinds[kind] += 1
        moves = {"relative": st.get("relative", {}).get("slots"), "delta": arm, "absolute": []}[kind]
        rng = np.random.default_rng(1)
        s, a = rng.uniform(-1, 3, (50, D)).astype(np.float32), rng.uniform(-0.02, 0.09, (50, D)).astype(np.float32)
        if kind == "relative":
            a[:, moves] = s[:, moves] + rng.uniform(-9, 30, (50, len(moves)))
        still = a.copy()
        still[:, moves] = s[:, moves] if kind == "relative" else 0
        # no movement
        z = new.action(still, s)
        assert np.abs(z[:, moves]).max(initial=0) <= (1e-6 if kind == "relative" and new.rel_rot else 0), (name, z[0])
        if moves:
            assert np.abs(old.action(still, s)[:, moves]).max() > 0.1, name                # what it was
        # the size of a movement: m is the larger end
        r = st["relative"]["keys"][name] if kind == "relative" else {q: [e["action"][q][k] for k in moves] for q in ("p01", "p99")}
        m = np.maximum(np.abs(r["p01"]), np.abs(r["p99"]))
        lo, hi = new.rel if kind == "relative" else (new.a_lo[moves], new.a_hi[moves])
        assert np.allclose(hi, m) and np.array_equal(lo, -hi), name
        # everything else is as it was, bit for bit
        rest = [k for k in range(D) if k not in moves]
        assert np.array_equal(new.action(a, s)[:, rest], old.action(a, s)[:, rest]) and set(grips) <= set(rest), name
        assert np.array_equal(new.state(s), old.state(s)), name
        # range: the formula of before 26 December, written out
        f = lambda q, d=e["action"]: np.array(d[q], np.float32)
        want = np.clip(2 * (a - f("p01")) / (f("p99") - f("p01")) - 1, -2, 2)
        if kind == "relative":
            p, q = (np.array(r[x], np.float32) for x in ("p01", "p99"))
            d = C.relative_target(a[:, moves], s[:, moves], old.rel_rot) if old.rel_rot else a[:, moves] - s[:, moves]
            want[:, moves] = np.clip(2 * (d - p) / (q - p) - 1, -2, 2)
        for k in old.turn:
            want[:, k] *= -1
        assert np.array_equal(old.action(a, s)[:, arm], want[:, arm]), name
        # there and back
        for n in (old, new):
            x = n.action(a, s)
            ok = (np.abs(x[:, arm]) < 1.999).all(1)
            assert ok.sum() > 10 and np.allclose(n.action_inverse(x, s)[ok][:, arm], a[ok][:, arm], atol=1e-3 if kind == "relative" else 1e-5), name
    assert min(kinds.values()) >= 4, kinds
    # a slot that never moves: 0 all the same, and back
    st = scale_stats("droid")
    for q in ("p01", "p99"):
        st["keys"]["droid"]["action"][q][2] = 0.0
    n = Normaliser(st, "droid", action_scale="symmetric")
    assert n.action(np.zeros(7))[2] == 0 and np.isclose(n.action_inverse(n.action(np.full(7, 0.01)))[2], 0.01)
    for bad in (lambda: Normaliser(st, "droid", action_scale="set"), lambda: Normaliser(dict(st, source="nobody"), "droid", action_scale="symmetric")):
        try:
            bad()
            raise AssertionError("taken")
        except ValueError:
            pass


def test_action_scale_loader():
    """The same through packed stores and the loader's options: a delta store with its borrowed failures, a two-arm store with and one
    without rotations, absolute SO-100. Past an episode's end the arm reads 0; symmetric is the default of a run, range of LoadOptions()."""
    import stats_v2
    import v2_frames as F
    root, rng = Path(tempfile.mkdtemp(prefix="opi-sym-")), np.random.default_rng(0)
    make_store(root, "droid", [eef_episode(40, still_start=6) for _ in range(3)])
    make_store(root, "droid_fail", [eef_episode(40, success=False) for _ in range(2)], stats=False)
    (root / "droid_fail" / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(root / "droid_fail", root)))
    make_store(root, "so100_v1", [episode(80, set_name="a/one") for _ in range(3)])

    def two(name):
        eps = []
        for _ in range(3):
            S = np.cumsum(rng.uniform(-0.2, 1.0, (60, 14)), 0)          # mostly one way
            S[:, [6, 13]] = np.where(np.arange(60) < 30, 90.0, 5.0)[:, None]
            eps.append(episode(60, S, np.r_[S[1:], S[-1:]], robot=SOURCES[name].embodiment))
        make_store(root, name, eps)
    two("yam_molmoact")
    two("agibot")
    load = lambda name, how: F.V2Frames(name, "train", root=root, labels="off", options=opts(action_scale=how))
    with redirect_stdout(io.StringIO()):
        for name in ("droid", "droid_fail", "yam_molmoact", "agibot", "so100_v1"):
            fr, old = load(name, "symmetric"), load(name, "range")
            n, before = fr.norm_of[int(fr.ep[0])], old.norm_of[int(fr.ep[0])]
            moves = n.rel_slots or (n.arm if name.startswith("droid") else [])
            last = int(fr.row_len[0]) - 1                              # the chunk that starts at the last row: seven steps of padding
            x, y = fr.chunk(last)[0], old.chunk(last)[0]
            if moves:
                assert np.abs(x[1:][:, moves]).max() < 1e-5, (name, x[1:])
                assert np.abs(y[1:][:, moves]).max() > 0.1, name
            rest = [k for k in range(x.shape[1]) if k not in moves]
            for i in range(0, len(fr), 7):
                x, y = fr.chunk(i)[0], old.chunk(i)[0]
                assert np.array_equal(x[:, rest], y[:, rest]), name
                back, was = n.action_inverse(x, fr.state[i]), before.action_inverse(y, fr.state[i])
                ok = (np.abs(x) < 1.999) & (np.abs(y) < 1.999)
                assert np.allclose(back[ok], was[ok], atol=2e-2), name
        a, b = load("droid", "symmetric"), load("droid_fail", "symmetric")
    a, b = a.norm_of[0], b.norm_of[0]
    assert np.array_equal(a.a_lo, b.a_lo) and np.array_equal(a.a_hi, b.a_hi)                 # the parent's scale
    with clean_env():
        assert LoadOptions.from_env().action_scale == "symmetric" and LoadOptions().action_scale == "range"
    for how, ok in (("range", True), (" Symmetric", True), ("set", False)):
        with clean_env(OPI_V2_ACTION_SCALE=how):
            try:
                assert LoadOptions.from_env().action_scale == how.strip().lower() and ok
            except ValueError as e:
                assert not ok and "OPI_V2_ACTION_SCALE" in str(e)


def test_so100_symmetric():
    """Relative SO-100 targets: each set's own -m ... m, from the train episodes the filters leave, the same in every split and for the
    refit; small sets share the pooled one, over joints turned as the model sees them; ArmnetBench's failures take the wins' scale.
    p01 ... p99 is refused. The FAST record names the scale and hashes the numbers."""
    import so100_calib as K
    import stats_v2
    import v2_frames as F                             # puts fast_record's folder on the path
    import fast_record as FR
    rng = np.random.default_rng(0)
    root = Path(tempfile.mkdtemp(prefix="opi-so100sym-"))

    def reach(n, up, size, **kw):                                       # a shoulder that moves mostly one way (up: +-1)
        lift = np.cumsum(np.where(np.arange(n) % 12 < 10, 1.0, -0.4)) * size * up
        S = np.c_[rng.normal(0, 0.2, n), lift, np.cumsum(rng.uniform(-0.1, 0.5, (n, 3)), 0), np.zeros(n), np.where(np.arange(n) < n // 2, 30.0, 2.0)]
        return episode(n, S, np.r_[S[1:], S[-1:]], **kw)
    eps = [reach(150, 1, 1.0, set_name="a/big") for _ in range(4)] + [reach(150, -1, 1.0, set_name="b/turned") for _ in range(4)]
    eps += [reach(60, 1, 3.0, set_name="c/small"), reach(150, 1, 1.0, set_name="a/big", split="val")]
    make_store(root, "so100_v1", eps)
    calib = root / "calib.json"
    sets = {f"so100_v1/{k}": dict(verdict=v, units="degrees", slots=[1] if v == "flip" else [])
            for k, v in (("a/big", "keep"), ("b/turned", "flip"), ("c/small", "keep"))}
    calib.write_text(json.dumps(dict(format=K.FORMAT, sets=sets)))
    o = opts(calib=str(calib), so100_relative=True, action_scale="symmetric")
    load = lambda name, split="train", o=o, **kw: F.V2Frames(name, split, root=root, labels="off", options=o, **kw)
    F._REL_SCALE.clear()
    with redirect_stdout(io.StringIO()):
        va = load("so100_v1", "val")                                     # first: it asks for the training split
        tr = load("so100_v1")
        cut = load("so100_v1", mismatched={0: TEXT})                     # the reasoning labels leave an episode out: the refit does not know
    assert va.rel_scale is tr.rel_scale is cut.rel_scale and cut.mismatched_drops == 1
    assert set(tr.rel_scale) == {"", "so100_v1/a/big", "so100_v1/b/turned"}, tr.rel_scale
    diffs = lambda eps_, sign=lambda e: 1: np.concatenate([(tr.action[r + j] - tr.state[r])[None, :5] * np.array([1, sign(int(tr.ep[r])), 1, 1, 1])
                                                          for r in range(len(tr)) if int(tr.ep[r]) in eps_
                                                          for j in range(8) if tr.frame[r] + j < tr.row_len[r]])
    m = lambda v: np.abs(np.percentile(v, [1, 99], 0)).max(0)
    by = {k: {e for e, x in tr.stats_key.items() if x.endswith(k)} for k in ("a/big", "b/turned", "c/small")}
    assert np.allclose(tr.rel_scale["so100_v1/b/turned"], m(diffs(by["b/turned"])), rtol=1e-4)
    turned = lambda e: -1 if e in by["b/turned"] else 1
    assert np.allclose(tr.rel_scale[""], m(diffs(set(tr.ep_len), turned)), rtol=1e-4)
    for k, eps_ in by.items():
        n = tr.norm_of[min(eps_)]
        want = tr.rel_scale.get(f"so100_v1/{k}", tr.rel_scale[""])
        assert n.turn == ([1] if k == "b/turned" else []) and np.allclose(n.rel[1], want) and np.array_equal(n.rel[0], -n.rel[1])
        i = tr.ep_start[min(eps_)] + 5
        hold = np.r_[tr.state[i, :6], 30.0]
        assert np.abs(n.action(hold, tr.state[i])[:5]).max() == 0                          # hold still
        x = tr.chunk(i)[0]
        assert x[7, 1] > 0.3, (k, x[:, 1])                                                 # turned over: every shoulder goes the same way
        raw = tr.action[i: i + 8]
        assert np.allclose(n.action_inverse(x, tr.state[i])[:, :5], raw[:, :5], atol=1e-3)
    # ArmnetBench: the failures' own spread must not show
    make_store(root, "armnetbench", [reach(150, 1, 1.0, robot="so101") for _ in range(4)])
    make_store(root, "armnetbench_fail", [reach(150, 1, 4.0, robot="so101", success=False) for _ in range(4)], stats=False)
    (root / "armnetbench_fail" / "meta" / "stats.json").write_text(json.dumps(stats_v2.borrowed(root / "armnetbench_fail", root)))
    with redirect_stdout(io.StringIO()):
        w, f = load("armnetbench"), load("armnetbench_fail")
    assert np.array_equal(w.norm_of[0].rel[1], f.norm_of[0].rel[1]) and w.rel_scale["armnetbench"] == f.rel_scale[""]
    # the refit's record is the run's; other numbers, another hash; the absolute targets keep the hash they had
    with redirect_stdout(io.StringIO()):
        with clean_env(OPI_V2_LABELS="off"):
            fit = F.fast_fitted_on(root=root, data_root=root / "none", options=o)
        mix = F.V2Mix({n: F.V2Source(x) for n, x in (("so100_v1", cut), ("armnetbench", w), ("armnetbench_fail", f))},
                      dict(so100_v1=0.5, armnetbench=0.4, armnetbench_fail=0.1))
        plain = load("so100_v1", o=opts(calib=str(calib), action_scale="symmetric"))
    run = mix.fast_settings()
    assert FR.problems(fit, run) == [] and run["so100_scale"] == run["action_scale"] == "symmetric" and json.loads(json.dumps(fit)) == fit
    assert mix.so100_scales() == dict(so100_v1=tr.rel_scale, armnetbench=w.rel_scale, armnetbench_fail=f.rel_scale)
    st = json.loads((root / "so100_v1" / "meta" / "stats.json").read_text())
    assert plain.rel_scale is None and plain.action_stats == FR.stats_hash(st) != tr.action_stats
    other = {k: [1.01 * x for x in v] for k, v in tr.rel_scale.items()}
    assert FR.problems(dict(fit, stats=dict(fit["stats"], so100_v1=FR.stats_hash(st, other))), run) == ["other action statistics now than in the fit: so100_v1"]
    # refused
    for env, ok in ((dict(OPI_V2_SO100_RELATIVE="1"), True), (dict(OPI_V2_SO100_RELATIVE="1", OPI_V2_ACTION_SCALE="range"), False),
                    (dict(OPI_V2_SO100_RELATIVE="1", OPI_V2_SO100_SCALE="range"), False), (dict(OPI_V2_ACTION_SCALE="range"), True)):
        with clean_env(**env):
            try:
                x = LoadOptions.from_env()
                assert ok and x.so100_scale == SO100_SCALE and x.so100_relative == ("OPI_V2_SO100_RELATIVE" in env), env
            except ValueError as e:
                assert not ok and "range" in str(e), env
    try:
        load("so100_v1", o=opts(calib=str(calib), so100_relative=True, so100_scale="range"))
        raise AssertionError("relative targets under p01 ... p99 were taken")
    except ValueError as e:
        assert "OPI_V2_ACTION_SCALE" in str(e)


def test_action_scale_record():
    """The FAST record under the two scales: another setting and, for Bridge, another hash; a record from before the setting is range."""
    import v2_frames as F
    import fast_record as FR
    from common import Paths
    from loader import Normaliser, load_stats
    root = Path(tempfile.mkdtemp(prefix="opi-symrec-"))
    make_store(root, "droid", [eef_episode(40) for _ in range(3)])
    meta = Paths(root / "none").store_meta
    meta.mkdir(parents=True)
    q = lambda lo, hi: dict(p01=[lo] * 7, p99=[hi] * 7)
    (meta / "stats.json").write_text(json.dumps(dict(action=q(-0.02, 0.04), state=q(-1, 1))))
    fit = {how: F.fast_fitted_on(root=root, data_root=root / "none", options=opts(action_scale=how)) for how in ("range", "symmetric")}
    assert set(fit["range"]["stats"]) == {"droid", "bridge"}
    with redirect_stdout(io.StringIO()):
        run = F.V2Mix({"droid": F.V2Source(F.V2Frames("droid", "train", root=root, options=opts(action_scale="symmetric")))}, dict(droid=1.0)).fast_settings()
    old = {k: v for k, v in fit["range"].items() if k != "action_scale"}
    for f in (fit["range"], old):
        assert FR.problems(f, run) == ["OPI_V2_ACTION_SCALE: fitted with range, the run has symmetric"]
        assert [x.split(":")[0] for x in FR.problems(f, fit["symmetric"])] == ["OPI_V2_ACTION_SCALE", "other action statistics now than in the fit"]
    assert FR.problems(fit["symmetric"], run) == [] == FR.problems(old, fit["range"])
    st = load_stats(Paths(root / "none"))
    a, b = Normaliser(st), Normaliser(st, action_scale="symmetric")
    assert fit["range"]["stats"]["bridge"] == FR.bridge_hash(a) != FR.bridge_hash(b)
    assert np.array_equal(b.action(np.zeros(7))[:6], np.zeros(6)) and np.allclose(a.action(np.zeros(7))[:6], -1 / 3)


def test_prev_action_parity():
    """prev_action is the action of the row before, scaled and clipped as the actions are, on every kind of source: absolute, deltas, SO-100
    with relative targets (against the state of the sample's own row, as the chunk), and a set with turned joints."""
    import so100_calib as K
    from v2_frames import V2Frames, V2Source
    root = Path(tempfile.mkdtemp(prefix="opi-prev-"))
    make_store(root, "so100_v1", [episode(120, *arm_rows(k, j), set_name=n) for n, k in (("a/old", "old"), ("d/both", "both")) for j in range(6)])
    make_store(root, "droid", [eef_episode(60)])
    calib = root / "calib.json"
    json.dump(K.document(*K.decide(K.measure(K.set_rows(root / "so100_v1")))), open(calib, "w"))
    for name, o in (("so100_v1", opts(calib=str(calib))), ("so100_v1", opts(calib=str(calib), so100_relative=True)), ("droid", opts())):
        with redirect_stdout(io.StringIO()):
            fr = V2Frames(name, "train", root=root, labels="off", options=o)
        fr.action[7, :5] += 1e4                                          # a spike: clipped where the actions are
        src, most = V2Source(fr), 0.0
        for i in (*range(0, 40, 3), 8, len(fr) - 1):
            s, first = src.get(i), fr.frame[i] == 0
            raw = fr.action[i if first else i - 1]
            want = fr.norm_of[int(fr.ep[i])].action(raw[None], fr.state[i])[0]
            m = s["action_dim_mask"]
            assert np.allclose(s["prev_action"][m], want[m], atol=1e-6), (name, i)
            assert not o.so100_relative or first or not np.allclose(want[:5], fr.norm_of[int(fr.ep[i])].action(raw[None], fr.state[i - 1])[0][:5], atol=1e-6) or i == 8 or i > 110, (name, i)
            most = max(most, float(np.abs(s["prev_action"]).max()))
        assert most == 2.0, most


# ---------- task 2: stage-1 filters ----------
def eef_episode(n, still_start=0, still_end=0, text=TEXT, grip=True, **kw):
    """An end-effector episode (DROID's layout, 5 Hz grid): x moves 1 cm a row between the still
    ends; the gripper closes half-way; the action is the next state minus this one."""
    x = np.r_[np.zeros(still_start), 0.01 * np.arange(1, n - still_start - still_end + 1)]
    x = np.r_[x, np.full(still_end, x[-1])]
    g = np.where(np.arange(n) < n // 2, 1.0, 0.0) if grip else np.ones(n)
    S = np.c_[x, np.zeros((n, 5)), g]
    A = np.c_[np.r_[np.diff(S[:, :6], axis=0), np.zeros((1, 6))], g]
    kw.setdefault("robot", "franka")
    kw.setdefault("fps", 15.0)
    kw.setdefault("step", 3)
    return episode(n, S, A, text=text, **kw)


def filter_stores() -> Path:
    root = Path(tempfile.mkdtemp(prefix="opi-filter-"))
    eps = {}
    eps["good"] = eef_episode(40)
    eps["idle"] = eef_episode(40, still_start=10, still_end=12)
    std = np.full(40, 40.0)
    std[:6] = 2.0
    eps["blank"] = eef_episode(40, std=std)
    fr = [jpeg(60 + (r * 7) % 120, 20, r) for r in range(40)]
    fr[10:26] = [fr[10]] * 16                               # 15 intervals at 5 Hz: 3 s of one picture
    eps["frozen"] = eef_episode(40, frames=fr)
    still = eef_episode(40)
    still["state"][:, 0] = 0.0
    still["action"][:, 0] = 0.0
    eps["still"] = still
    eps["nogrip"] = eef_episode(40, text="Pick up the red cup.", grip=False)
    eps["short"] = eef_episode(6)
    sp = eef_episode(40)
    sp["action"][20, 1] = 5.0
    eps["spike"] = sp
    eps["empty"] = eef_episode(40, text="")
    make_store(root, "droid", list(eps.values()))
    names = list(eps)
    other = lambda seed: [jpeg(50 + (r * 11) % 150, 20, seed + r) for r in range(60)]
    a = [episode(60, set_name="u/one"),
         episode(58, set_name="u/tmpl", text="Grasp a lego block and put it in the bin.", frames=other(1000))]
    make_store(root, "so100_v1", a)
    b = [episode(59, set_name="w/other", frames=other(2000)), dict(a[0], set="w/copy", frames=other(3000))]      # a re-upload of u/one, seen by another camera
    make_store(root, "so100_v2", b)
    return root, names


def test_filter():
    import filter_v2 as Fl
    from v2_frames import V2Frames
    root, names = filter_stores()
    out = root / "lists"
    argv, sys.argv = sys.argv, ["filter_v2.py", "--data", str(root), "--out", str(out), "--workers", "2"]
    buf = io.StringIO()
    try:
        with clean_env(OPI_V2_SO100_CALIB="off"), redirect_stdout(buf):
            Fl.main()
    finally:
        sys.argv = argv
    text = buf.getvalue()
    assert "droid" in text and "so100_v2" in text and "OPI_V2_FILTER" in text, text
    d = Fl.read_lists(out, "droid")
    why = {names[e]: r["reasons"] for e, r in d.items()}
    assert why == {"good": [], "idle": [], "blank": ["blank_frames"], "frozen": ["frozen_video"],
                   "still": ["no_motion"],
                   "nogrip": ["gripper_never_moves"], "short": ["short"], "spike": ["action_spike"],
                   "empty": ["label_empty"]}, why
    # the idle episode: rows 0-9 at one pose (9 still steps), the last 13 rows at another (12 still
    # steps); 1 s (5 steps at 5 Hz) of each is kept
    idle = d[names.index("idle")]
    assert (idle["trim_start"], idle["trim_end"]) == (9 - 5, 12 - 5), idle
    assert all(r["trim_start"] == r["trim_end"] == 0 for k, r in d.items() if names[k] == "good")
    v1, v2 = Fl.read_lists(out, "so100_v1"), Fl.read_lists(out, "so100_v2")
    assert v1[0]["reasons"] == [] and v1[1]["reasons"] == ["label_template"], v1
    assert v2[0]["reasons"] == [] and v2[1]["reasons"] == ["duplicate"], v2
    summ = json.load(open(out / "summary.json"))["sources"]
    assert summ["droid"]["kept"] == 2 and summ["droid"]["reasons"]["short"] == 1
    # the loader
    with redirect_stdout(io.StringIO()):
        plain = V2Frames("droid", "train", root=root, options=opts())
        kept = V2Frames("droid", "train", root=root, options=opts(filter_dir=str(out)))
        trimmed = V2Frames("droid", "train", root=root, options=opts(filter_dir=str(out), trim=True))
        tm = V2Frames("so100_v1", "train", root=root, labels="off",
                      options=opts(filter_dir=str(out), filter_ignore=frozenset({"label_template"})))
        tm2 = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(filter_dir=str(out)))
    assert len(plain.ep_start) == len(names) and set(kept.ep_start) == {names.index("good"), names.index("idle")}
    assert kept.filter_drops["short"] == 1 and len(tm.ep_start) == 2 and len(tm2.ep_start) == 1
    e = names.index("idle")
    assert trimmed.ep_len[e] == 40 - 4 - 7 and kept.ep_len[e] == 40
    i = trimmed.ep_start[e]
    assert trimmed.frame[i] == 0 and np.array_equal(trimmed.state[i], kept.state[kept.ep_start[e] + 4])
    assert np.array_equal(trimmed.chunk(i + trimmed.ep_len[e] - 1)[1], np.r_[True, np.zeros(7, bool)])
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    et = pq.read_table(root / "droid" / "meta" / "episodes.parquet")
    one = et.filter(pc.equal(et["episode"], e))
    assert trimmed._reference_times(one)[e] == (29 - 1) / 5 and kept._reference_times(one)[e] == (40 - 1) / 5
    s = trimmed[i]
    assert s["frame"] == 0 and not s["past_valid"].any()
    # droid_fail takes its reference time from droid's episodes as trained: trimmed, also when none of its own has an idle end
    from unittest import mock
    cut = lambda n, a, b: {k: dict(reasons=[], trim_start=a, trim_end=b) for k in range(n)}
    lists = dict(droid=cut(len(names), 4, 7), droid_fail=cut(1, 0, 0))
    with redirect_stdout(io.StringIO()), mock.patch.object(Fl, "old_spike_rule", lambda *_: False), \
            mock.patch.object(Fl, "read_lists", lambda d, s: lists.get(s)):
        make_store(root, "droid_fail", [eef_episode(40, success=False)])
        ref = [V2Frames("droid_fail", "train", root=root, options=opts(filter_dir=str(out), trim=x)) for x in (False, True)]
    assert not ref[1].trims and [round(f.t_ref[0], 6) for f in ref] == [39 / 5, 28 / 5], [f.t_ref for f in ref]


# ---------- task 3: FAST coverage guard ----------
class FakeMulti:
    """Stands in for fast_refit.MultiFast: encode(chunk, robot) and a manifest."""

    def __init__(self, robots, all_pass=True, max_codes=10):
        self.manifest = dict(all_pass=all_pass, robots={r: dict(dim=7, tokenizer="shared", passes=all_pass)
                                                         for r in robots})
        self.max_codes = max_codes
        self.seen = []

    def encode(self, chunk, robot):
        self.seen.append((np.asarray(chunk).shape, robot))
        return [1] * self.max_codes


class FakeBridgeSrc:
    def __init__(self, fast):
        self.fast = fast

    def __len__(self):
        return 10


def guard_mix(fast, bridge_fast=None, root=None):
    from v2_frames import V2Frames, V2Mix, V2Source
    root = root or make_store(Path(tempfile.mkdtemp(prefix="opi-fast-")), "droid", [eef_episode(30) for _ in range(3)])
    if not (root / "droid_fail").exists():
        make_store(root, "droid_fail", [eef_episode(30, success=False) for _ in range(2)])
    with redirect_stdout(io.StringIO()):       # droid_fail warns that its statistics are its own
        srcs = {"bridge": FakeBridgeSrc(bridge_fast),
                "droid": V2Source(V2Frames("droid", "train", root=root, options=opts()), fast=fast),
                "droid_fail": V2Source(V2Frames("droid_fail", "train", root=root, options=opts()), fast=fast)}
    return V2Mix(srcs, {"bridge": 0.5, "droid": 0.4, "droid_fail": 0.1}), root


def test_fast_guard():
    good = FakeMulti(["widowx", "franka"])
    mix, root = guard_mix(good, bridge_fast=object())
    lines, problems = mix.fast_report(good, n=16)
    assert problems == [], problems
    assert any("droid (" in x and "100.0% of 16" in x for x in lines), lines
    assert all(shape == (8, 7) and robot == "franka" for shape, robot in good.seen)
    mix, _ = guard_mix(None, bridge_fast=None, root=root)            # no tokenizer at all
    _, problems = mix.fast_report(None)
    assert "no FAST tokenizer" in problems and any(p.startswith("droid has") for p in problems)
    assert not any(p.startswith("droid_fail") for p in problems)      # value only: not a problem
    v1 = object()                                                     # v1's Bridge tokenizer (no manifest)
    mix, _ = guard_mix(v1, bridge_fast=v1, root=root)
    lines, problems = mix.fast_report(v1)
    assert problems == ["droid has no FAST codes (unknown tags franka)"], problems
    failing = FakeMulti(["widowx", "franka"], all_pass=False)
    mix, _ = guard_mix(failing, bridge_fast=object(), root=root)
    _, problems = mix.fast_report(failing, n=4)
    assert len(problems) == 1 and "all_pass false" in problems[0], problems
    other = FakeMulti(["widowx", "so100"])
    mix, _ = guard_mix(other, bridge_fast=object(), root=root)
    _, problems = mix.fast_report(other, n=4)
    assert problems == ["droid has no FAST codes (unknown tags franka)"], problems
    long = FakeMulti(["widowx", "franka"], max_codes=60)              # every chunk over 48 codes
    mix, _ = guard_mix(long, bridge_fast=object(), root=root)
    lines, problems = mix.fast_report(long, n=4)
    assert problems == ["droid has no FAST codes"] and any("0.0% of 4" in x for x in lines), (problems, lines)


# ---------- task 4a, 4b: Fractal's valid steps, tags per source ----------
def steps_store() -> Path:
    root = Path(tempfile.mkdtemp(prefix="opi-steps-"))
    make_store(root, "fractal", [eef_episode(30, robot="google_robot", fps=3.0, step=1) for _ in range(3)])
    make_store(root, "bc_z", [eef_episode(30, robot="google_robot", fps=10.0, step=2) for _ in range(3)])
    make_store(root, "droid", [eef_episode(30) for _ in range(3)])
    make_store(root, "droid_fail", [eef_episode(30, success=False) for _ in range(2)])
    return root


def test_steps_and_tags():
    import v2_frames as F
    from v2_frames import V2Frames, V2Source
    root = steps_store()
    q = lambda name, **kw: V2Frames(name, "train", root=root, options=opts(**kw))
    with redirect_stdout(io.StringIO()):
        fr, bz, dr, df = q("fractal"), q("bc_z"), q("droid"), q("droid_fail")
    # the valid-step mask: Fractal's chunk is 5 steps, the rest padding the flow and ViT losses skip
    a, m = fr.chunk(0)
    assert m.tolist() == [True] * 5 + [False] * 3 and np.allclose(a[5:], a[4])
    assert fr.horizon == 5 and fr.fast_steps == 8 and {fr.tag[e] for e in fr.ep_start} == {"google_robot"}
    assert {bz.tag[e] for e in bz.ep_start} == {"google_robot"} and {df.tag[e] for e in df.ep_start} == {"franka"}
    assert {dr.tag[e] for e in dr.ep_start} == {"franka"}
    fm = FakeMulti(["google_robot", "google_robot_fractal", "google_robot_bcz", "franka_droid"])
    V2Source(fr, fast=fm).codes_at(0)
    assert fm.seen[-1] == ((8, 7), "google_robot")
    with redirect_stdout(io.StringIO()):
        fr2 = q("fractal", tags="split", fast_steps="valid")
        bz2, dr2 = q("bc_z", tags="split", fast_steps="valid"), q("droid", tags="split")
        df2 = q("droid_fail", tags="split")
    assert {fr2.tag[e] for e in fr2.ep_start} == {"google_robot_fractal"} and fr2.fast_steps == 5
    assert {bz2.tag[e] for e in bz2.ep_start} == {"google_robot_bcz"} and bz2.fast_steps == 8
    assert {dr2.tag[e] for e in dr2.ep_start} == {df2.tag[e] for e in df2.ep_start} == {"franka_droid"}
    V2Source(fr2, fast=fm).codes_at(0)
    assert fm.seen[-1] == ((5, 7), "google_robot_fractal")
    s = V2Source(fr2, fast=fm).get(0)
    assert s["embodiment"] == "google_robot_fractal" and s["value"]["key"] == "google_robot_fractal/fractal"
    assert V2Source(df2).get(0)["value"]["key"] == V2Source(dr2).get(0)["value"]["key"] == "franka_droid/droid"
    # chunks() for fast_refit.py, under the same options (data_root: or it adds this machine's own Bridge store)
    with redirect_stdout(io.StringIO()):
        out = F.chunks("train", n=20, root=root, data_root=root, options=opts(tags="split", fast_steps="valid"))
        assert out["google_robot_fractal"].shape == (20, 5, 7) and out["google_robot_bcz"].shape == (20, 8, 7)
        per = F.chunks("train", n=20, root=root, data_root=root, options=opts(), by="source")          # each source apart
        assert {k[0] for k in per} == {"fractal", "bc_z", "droid"} and all(c.shape == (20, 8, 7) for c in per.values()), list(per)
        try:
            F.chunks("train", n=20, root=root, data_root=root, options=opts(fast_steps="valid"))
            raise AssertionError("valid steps under a shared tag were accepted")
        except ValueError as e:
            assert "OPI_V2_TAGS=split" in str(e)


def test_fractal_fast_valid():
    """Fractal's FAST codes cover its 5 real steps: a gripper switch at step 5 is the last coded number, not one repeated
    three times, and the codes are those of the 5 steps alone. The refit's chunks and the launch's settings
    (modal/v2_gates.view, which clears every other OPI_V2_ variable) agree."""
    import ast
    import v2_frames as F
    root = Path(tempfile.mkdtemp(prefix="opi-fractal-"))
    n, eps = 24, []
    for k in range(3):                                 # a gripper that switches every 6 rows, an arm that never rests
        t = np.arange(n)
        g = (t // 6 % 2).astype(float)
        S = np.c_[np.cumsum(np.full((n, 6), 0.01 * (k + 1)), 0), g]
        eps.append(episode(n, S, np.c_[np.random.default_rng(k).normal(0, 0.05, (n, 6)), g], robot="google_robot", fps=3.0, step=1))
    make_store(root, "fractal", eps)
    src = ast.parse((HERE.parent / "02-base-vla" / "modal" / "v2_gates.py").read_text())
    call = next(x.value for x in src.body if isinstance(x, ast.Assign) and x.targets[0].id == "LOADER")
    env = {k.arg: k.value.value for k in call.keywords}
    must = dict(OPI_V2_TAGS="split", OPI_V2_FAST_STEPS="valid", OPI_V2_ACTION_SCALE="symmetric", OPI_V2_SO100_RELATIVE="1")
    assert must.items() <= env.items(), env            # the launch may choose more there (a mix, draw weights): what refuse_lost says to do
    env = must
    view = next(x for x in src.body if isinstance(x, ast.FunctionDef) and x.name == "view")
    calls = [ast.unparse(x) for x in view.body]
    assert next(i for i, x in enumerate(calls) if "startswith('OPI_V2_')" in x) < calls.index("e.update(LOADER)")

    class Keep(FakeMulti):
        def encode(self, chunk, robot):
            self.seen.append((np.array(chunk), robot))
            return [1]
    fm = Keep(["google_robot", "google_robot_fractal"])
    with clean_env(**env, OPI_V2_FILTER="off", OPI_V2_SO100_CALIB="off", OPI_V2_IDLE="off"), redirect_stdout(io.StringIO()):
        fr = F.V2Frames("fractal", "train", root=root)
        s = F.V2Source(fr, fast=fm)
        per = F.chunks("train", n=64, root=root, data_root=root)
    for i in range(len(fr)):
        a, m = fr.chunk(i)
        s.codes_at(i)
        got, robot = fm.seen[-1]
        assert robot == "google_robot_fractal" and got.shape == (5, 7) and np.array_equal(got, a[:5])
        assert np.array_equal(a[:5, 6][m[:5]], fr.action[i: i + 5, 6][: m.sum()])
    assert per["google_robot_fractal"].shape == (64, 5, 7) and "google_robot" not in per


def test_fast_fitted_on():
    """What the refit records (fast_fitted_on) and what a mix gives (V2Mix.fast_settings) agree under the same settings;
    each setting that differs, and a source whose action statistics were made again, is named. Changed state statistics,
    failure sources and sources the fit had besides do not count."""
    import fast_record as FR
    import v2_frames as F
    root = Path(tempfile.mkdtemp(prefix="opi-fitted-"))
    rng = np.random.default_rng(0)
    eps = lambda **kw: [episode(24, None, np.c_[rng.normal(0, 0.05, (24, 6)), np.ones(24)], **kw) for _ in range(3)]
    make_store(root, "fractal", eps(robot="google_robot", fps=3.0, step=1))
    make_store(root, "droid", eps())
    make_store(root, "droid_fail", eps(success=False))
    make_store(root, "taco_play", eps())

    def run(clip=2.0, **kw):
        with redirect_stdout(io.StringIO()):
            s = {n: F.V2Source(F.V2Frames(n, "train", root=root, options=opts(**kw), action_clip=clip)) for n in ("fractal", "droid", "droid_fail")}
        return F.V2Mix(s, dict(fractal=0.5, droid=0.4, droid_fail=0.1)).fast_settings()
    launch = dict(tags="split", fast_steps="valid")
    fit = F.fast_fitted_on(root=root, data_root=root / "none", options=opts(**launch))
    assert set(fit["stats"]) == {"fractal", "droid", "taco_play"} and fit["action_clip"] == 2 and fit["tags"] == "split", fit
    assert json.loads(json.dumps(fit)) == fit and set(run(**launch)["stats"]) == {"fractal", "droid"}
    assert FR.problems(fit, run(**launch)) == []
    assert [x.split(":")[0] for x in FR.problems(fit, run())] == ["OPI_V2_TAGS", "OPI_V2_FAST_STEPS"]
    assert FR.problems(fit, run(1.0, **launch)) == ["--action-clip: fitted with 2.0, the run has 1.0"]
    f = root / "droid" / "meta" / "stats.json"
    st = json.loads(f.read_text())
    for part, want in (("state", []), ("action", ["other action statistics now than in the fit: droid"])):
        for e in st["keys"].values():
            e[part]["p99"][0] += 0.01
        f.write_text(json.dumps(st))
        assert FR.problems(fit, run(**launch)) == want, part


def test_bcz_converter():
    """BC-Z: the state's rotation slots are an axis-angle vector, and the action is the measured pose change, whatever
    the stored residuals say. fix_bcz.py gives an old store the numbers of packing again (but the half step after the
    last row), goes on after a stop, and makes the statistics again; the loader refuses a store it has not been on."""
    import fix_bcz
    import pyarrow.parquet as pq
    import v2_frames as F
    rng = np.random.default_rng(0)
    # axis-angle: one axis at a time is roll, pitch or yaw; any other is the same rotation, up to half a turn and back
    for k in range(3):
        v = np.zeros((9, 3))
        v[:, k] = np.linspace(-1.5, 1.5, 9)
        assert np.allclose(C.matrix_to_rpy(C.rotvec_to_matrix(v)), v)
    v = rng.normal(0, 1, (200, 3))
    v *= (rng.uniform(0, np.pi, 200) / np.linalg.norm(v, axis=1))[:, None]
    R = C.rotvec_to_matrix(v)
    assert np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(3)) and np.allclose(np.linalg.det(R), 1)
    assert np.allclose(np.einsum("nij,nj->ni", R, v), v) and np.allclose(np.trace(R, axis1=1, axis2=2), 1 + 2 * np.cos(np.linalg.norm(v, axis=1)))
    assert np.allclose(C.rpy_to_matrix(C.matrix_to_rpy(R)), R) and np.allclose(C.rotvec_to_matrix(np.zeros(3)), np.eye(3))

    def raw(L):                                        # a hand near half a turn, as BC-Z's often is; residuals 5 times too long
        S = np.c_[np.cumsum(rng.normal(0, 0.01, (L, 3)), 0), [1.8, 1.6, -1.7] + np.cumsum(rng.normal(0, 0.03, (L, 3)), 0),
                  np.zeros(L), np.linspace(0.2, 1, L)]
        return S, np.c_[5 * np.gradient(S[:, :6], axis=0), np.arange(L) // 7 % 2]
    raws = [raw(L) for L in (41, 60, 61, 33)]
    new = [C.ipec_delta(S, A, 2, "bc_z") for S, A in raws]
    st, act = new[0]
    M = C.rotvec_to_matrix(raws[0][0][::2, 3:6])
    assert np.allclose(C.rpy_to_matrix(st[:, 3:6]), M, atol=1e-6) and np.allclose(st[:, 6], 1 - raws[0][0][::2, 7])
    assert np.allclose(act[:-1, :3], np.diff(raws[0][0][::2, :3], axis=0), atol=1e-6) and not act[-1, :6].any()
    assert np.allclose(C.rpy_to_matrix(st[:-1, 3:6] + act[:-1, 3:6]), M[1:], atol=1e-5) and np.abs(act[:, 3:6]).max() < np.pi

    def before(S, A):                                  # the converter of the stores packed until 25 December
        return (np.c_[S[:, :6], 1 - S[:, 7]][::2].astype(np.float32),
                np.c_[C.window_sum(A[:, :6], 2), C.window_last(A[:, 6:7], 2)].astype(np.float32))
    root = Path(tempfile.mkdtemp(prefix="opi-bcz-"))
    ep = lambda s, a: episode(len(s), s, a, robot="google_robot", fps=10.0, step=2)
    good = make_store(root / "new", "bc_z", [ep(*x) for x in new]) / "bc_z"
    old = make_store(root / "old", "bc_z", [ep(*before(*x)) for x in raws]) / "bc_z"
    info = json.loads((old / "meta" / "info.json").read_text())
    (old / "meta" / "info.json").write_text(json.dumps({k: v for k, v in info.items() if k != "converter"}))
    stale = (old / "meta" / "stats.json").read_text()
    try:
        F.V2Frames("bc_z", "train", root=root / "old", options=opts())
        raise AssertionError("a store of the old converter was read")
    except RuntimeError as e:
        assert "fix_bcz.py" in str(e), e
    with redirect_stdout(io.StringIO()):
        real, fix_bcz.stats_v2.build = fix_bcz.stats_v2.build, lambda d: 1 / 0         # stopped after the shards
        try:
            fix_bcz.fix(old)
        except ZeroDivisionError:
            pass
        finally:
            fix_bcz.stats_v2.build = real
        assert "converter" not in json.loads((old / "meta" / "info.json").read_text())
        assert fix_bcz.fix(old) == dict(shards=0) and fix_bcz.fix(old) == dict(shards=0)       # no shard is turned twice
        a, b = (F.V2Frames("bc_z", "train", root=root / r, options=opts()) for r in ("new", "old"))
    last = np.r_[a.ep[1:] != a.ep[:-1], True]
    assert np.allclose(a.state, b.state, atol=1e-5) and np.allclose(a.action[~last], b.action[~last], atol=1e-5)
    assert np.allclose(a.action[last, 6], b.action[last, 6]) and not b.action[last, :6].any()
    assert (old / "meta" / "stats.json").read_text() != stale
    p1, p2 = (np.array(json.loads((d / "meta" / "stats.json").read_text())["keys"]["bc_z"]["action"]["p99"]) for d in (good, old))
    assert np.allclose(p1, p2, rtol=0.05), (p1, p2)
    t = pq.read_table(old / "data" / "shard-0000.parquet")
    assert t.schema.names == pq.read_table(good / "data" / "shard-0000.parquet").schema.names


# ---------- task 4c: SO-100 relative targets, state dropout ----------
def test_relative():
    from v2_frames import V2Frames
    rng = np.random.default_rng(0)
    eps = []
    for k in range(10):
        n = 80
        walk = np.cumsum(rng.normal(0, 2, (n, 5)), 0) + rng.normal(0, 30, (1, 5))   # each episode elsewhere
        g = np.where(np.arange(n) < 40, 30.0, 3.0)
        S = np.c_[walk, np.zeros(n), g]
        A = np.r_[S[1:], S[-1:]] + np.c_[rng.normal(0, 0.3, (n, 5)), np.zeros((n, 2))]
        eps.append(episode(n, S, A, set_name="r/set", split="val" if k == 9 else "train"))
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-rel-")), "so100_v1", eps)
    with redirect_stdout(io.StringIO()):
        ab = V2Frames("so100_v1", "train", root=root, labels="off", options=opts())
        rel = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(so100_relative=True))
        rv = V2Frames("so100_v1", "val", root=root, labels="off", options=opts(so100_relative=True))
    e = next(iter(rel.ep_start))
    assert np.allclose(rel.norm_of[e].rel[0], rv.norm_of[next(iter(rv.ep_start))].rel[0])     # same statistics
    firsts_abs, firsts_rel, states = [], [], []
    for i in range(0, len(rel), 3):
        a_rel, m = rel.chunk(i)
        a_abs, _ = ab.chunk(i)
        nm = rel.norm_of[int(rel.ep[i])]
        assert np.allclose(a_rel[:, 6], a_abs[:, 6])                   # the gripper stays absolute
        raw = rel.action[int(rel.row_start[i]) + np.minimum(np.arange(int(rel.frame[i]), int(rel.frame[i]) + 8),
                                                              int(rel.row_len[i]) - 1)]
        back = nm.action_inverse(a_rel, rel.state[i])
        inside = (np.abs(a_rel[:, :5]) < 0.999).all(1)
        assert np.allclose(back[inside][:, :5], raw[inside][:, :5], atol=1e-2), (back[:, :5], raw[:, :5])
        firsts_abs.append(a_abs[0, :5])
        firsts_rel.append(a_rel[0, :5])
        states.append(ab.norm_of[int(ab.ep[i])].state(ab.state[i])[:5])
    X = np.c_[np.array(states), np.ones(len(states))]

    def r2(Y):
        Y = np.array(Y)
        res = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
        return 1 - res.var(0).sum() / Y.var(0).sum()
    assert r2(firsts_abs) > 0.95 and r2(firsts_rel) < 0.3, (r2(firsts_abs), r2(firsts_rel))
    try:
        rel.norm_of[e].action(rel.action[:1])
        raise AssertionError("relative targets without a state were accepted")
    except ValueError:
        pass
    # state dropout
    with redirect_stdout(io.StringIO()):
        dr = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(state_dropout={"*": 0.3}))
        one = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(state_dropout={"so100_v2": 1.0}))
    got = [dr[(5, d)] for d in range(200)]
    gone = [not g["state_dim_mask"].any() for g in got]
    assert 0.2 < np.mean(gone) < 0.4, np.mean(gone)
    assert all(not g["state"].any() for g, x in zip(got, gone) if x)
    assert all(np.array_equal(g["state_dim_mask"], dr.dim_mask) for g, x in zip(got, gone) if not x)
    assert dr[5]["state_dim_mask"].any() and one[(5, 3)]["state_dim_mask"].any()    # no draw; other source


# ---------- task 4d: idle chunks ----------
def test_idle_alike():
    """The near-still filter gives the value expert no clue: an episode's sampled rows are the same whether it is
    a demonstration, a failure of its sibling source or one of a paired store's wins and failures; and Bridge, through
    ThinnedBridge, loses the same rows as a packed WidowX store of the same episode."""
    import v2_frames as F
    from types import SimpleNamespace
    n = 80
    x = np.r_[np.zeros(20), 0.01 * np.arange(1, 21), np.full(40, 0.2)]
    g = np.where(np.arange(n) < 50, 1.0, 0.0)
    S = np.c_[x, np.zeros((n, 5)), g]
    A = np.c_[np.r_[np.diff(S[:, :6], axis=0), np.zeros((1, 6))], g]
    kept = {}
    for name, robot, fps, step in (("droid", "franka", 15.0, 3), ("droid_fail", "franka", 15.0, 3), ("roboarena_fail", "franka", 15.0, 3),
                                   ("soar", "widowx", 5.0, 1), ("bridge_ivy", "widowx", 5.0, 1)):
        root = make_store(Path(tempfile.mkdtemp(prefix="opi-alike-")), name,
                          [dict(episode(n, S, A, robot=robot, fps=fps, step=step), success=ok)
                           for ok in ((True, False) if name == "soar" else (not name.endswith("_fail"),))])
        with redirect_stdout(io.StringIO()):
            fr = F.V2Frames(name, "train", root=root, options=opts(idle=1.0))
        assert len(F.V2Source(fr)) == len(fr.sample_rows) < len(fr)
        for e, ok in fr.success.items():
            kept[name, bool(ok)] = [int(fr.frame[i]) for i in fr.sample_rows if fr.ep[i] == e]
    assert set(kept) >= {("droid", True), ("droid_fail", False), ("soar", True), ("soar", False)}, set(kept)
    first = kept["droid", True]
    assert 20 < len(first) < 60 and all(v == first for v in kept.values()), {k: len(v) for k, v in kept.items()}

    # Bridge: two episodes, the frames of v1's BridgeFrames (8 state numbers, the gripper last)
    f = SimpleNamespace(ep=np.repeat([3, 8], n), row_start=np.repeat([0, n], n), row_len=np.full(2 * n, n),
                        frame=np.tile(np.arange(n), 2), state=np.tile(np.c_[S[:, :6], np.zeros(n), S[:, 6]], (2, 1)),
                        action=np.tile(A, (2, 1)), chunk_len=8)

    class Base:
        fast, reasoned = "tok", None

        def __init__(self):
            self.f = f

        def partner(self, i):
            return i + 4 if f.frame[i] + 4 < n else -1

        def get(self, i, draw=None):
            return dict(row=i, index=i, reason=None)

        def importance_map(self, ratio, mode, rows=None):
            return np.arange(len(rows)), {}
    b = F.ThinnedBridge(Base())
    assert [int(f.frame[i]) for i in b.rows if f.ep[i] == 8] == first and len(b) == 2 * len(first) and b.fast == "tok"
    assert len(b.importance_map()[0]) == len(b)
    for k in range(len(b)):
        i, p = int(b.rows[k]), b.partner(k)
        assert b.get(k)["row"] == i and b.get(k)["index"] == k
        want = i + 4 if f.frame[i] + 4 < n and i + 4 in set(b.rows.tolist()) else -1
        assert (int(b.rows[p]) if p >= 0 else -1) == want
    # reasoning on a thinned Bridge: the view's rows are Bridge's sampled rows from the first label on
    blank = dict.fromkeys(F.REASON_COLUMNS)
    view = F.ReasonView(b, [dict(blank, episode_index=8, frame=j, is_task=True, think=f"t{j}", subtask="s") for j in (22, 30)])
    assert [int(f.frame[i]) for i in view.frame_rows] == [j for j in first if j >= 22] and set(f.ep[view.frame_rows]) == {8}
    for k in range(len(view)):
        s, j = view.get(k), int(f.frame[view.frame_rows[k]])
        assert s["row"] == n + j and (s["reason"]["role"] == "task") == (j in (22, 30))

    # Taco Play's 84 x 84 wrist camera is masked at load time, its pictures and texts stay
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-taco-")), "taco_play", [eef_episode(20)])
    make_wrist(root / "taco_play", {(0, r): jpeg(90, 20, r) for r in range(20)})
    fr = F.V2Frames("taco_play", "train", root=root, options=opts())
    s = F.V2Source(fr, wrist=True).get(3)
    assert fr.wrist_store is not None and fr.wrist_share() == 0.0
    assert s["has_wrist"] is False and "wrist_image" not in s and s["instruction"] == TEXT


def test_idle():
    import v2_frames as F
    from v2_frames import V2Frames, V2Source
    # end-effector: rows 0-19 still (gripper open), 20-39 moving, 40-59 still with the gripper closing
    # at row 50, 60-79 still
    n = 80
    x = np.r_[np.zeros(20), 0.01 * np.arange(1, 21), np.full(40, 0.2)]
    g = np.where(np.arange(n) < 50, 1.0, 0.0)
    S = np.c_[x, np.zeros((n, 5)), g]
    A = np.c_[np.r_[np.diff(S[:, :6], axis=0), np.zeros((1, 6))], g]
    root = make_store(Path(tempfile.mkdtemp(prefix="opi-idle-")), "droid",
                      [episode(n, S, A, robot="franka", fps=15.0, step=3), eef_episode(40)])
    with redirect_stdout(io.StringIO()):
        fr = V2Frames("droid", "train", root=root, options=opts(idle=1.0))
        plain = V2Frames("droid", "train", root=root, options=opts())
    e = 0
    st = fr.still_chunks()[fr.ep_start[e]: fr.ep_start[e] + n]
    # row 19's action already moves, so chunks from row 12 on are not still; the arm stops at row 39
    assert st[:12].all() and not st[12:39].any() and st[39:43].all(), np.flatnonzero(st)
    # the gripper command changes between rows 49 and 50: the chunks from rows 43-49 hold that change
    assert not st[43:50].any() and st[50:].all(), np.flatnonzero(st)
    assert plain.sample_rows is None and len(fr.sample_rows) == len(fr) - int(fr.still_chunks().sum())
    src, ps = V2Source(fr), V2Source(plain)
    assert len(src) < len(ps) == len(plain)
    for k in range(len(src)):
        i = src.row(k)
        assert src.get(k)["frame"] == fr.frame[i] and fr.ep[i] == src.get(k)["episode"]
        p = src.partner(k)
        if p >= 0:
            assert src.row(p) == i + 4 and fr.frame[i] + 4 < fr.row_len[i]
        else:
            assert fr.frame[i] + 4 >= fr.row_len[i] or (i + 4) not in set(fr.sample_rows.tolist())
    # SO-100: still, with a steady 3-unit offset between target and state: still all the same
    m = 60
    S2 = np.c_[np.full((m, 5), 10.0), np.zeros(m), np.full(m, 30.0)]
    A2 = S2 + np.r_[[3.0] * 5, 0, 0]
    S2[30:, 0] += np.linspace(0, 40, 30)                  # then it moves
    A2[30:, 0] += np.linspace(0, 40, 30)
    root2 = make_store(Path(tempfile.mkdtemp(prefix="opi-idle2-")), "so100_v1", [episode(m, S2, A2, set_name="z/z")])
    with redirect_stdout(io.StringIO()):
        so = V2Frames("so100_v1", "train", root=root2, labels="off", options=opts(idle=1.0))
    st = so.still_chunks()
    # the motion is 1.4 units a row from row 30: row 24's chunk (to row 31) moves 1.4 < 2, row 25's 2.8;
    # the last two rows' chunks are too short to move 2 units
    assert st[:25].all() and not st[25:58].any() and st[58:].all(), np.flatnonzero(st)
    with redirect_stdout(io.StringIO()):
        out = F.chunks("train", n=50, root=root, data_root=root, options=opts(idle=1.0))["franka"]
    assert out.shape == (50, 8, 7)
    # Taco Play commands in units of 2 cm: the same motions are still on the same rows
    A3 = A.copy()
    A3[:, :3] = A[:, :3] / 0.02 + 0.002                   # and a controller's crumbs, 0.04 mm a row
    root3 = make_store(Path(tempfile.mkdtemp(prefix="opi-idle3-")), "taco_play", [episode(n, S, A3, robot="franka", fps=15.0, step=3)])
    with redirect_stdout(io.StringIO()):
        taco = V2Frames("taco_play", "train", root=root3, options=opts(idle=1.0))
    assert np.array_equal(taco.still_chunks(), fr.still_chunks()[fr.ep_start[0]: fr.ep_start[0] + n])
    assert np.allclose(taco.action[:, :3], A3[:, :3])     # the actions themselves are as they were


# ---------- task 4e-g: video targets ----------
def test_video():
    from v2_frames import V2Frames, V2Source
    root = steps_store()
    with redirect_stdout(io.StringIO()):
        d0 = V2Frames("droid", "train", root=root, options=opts())
        d1 = V2Frames("droid", "train", root=root, options=opts(video_seconds=(0.8, 1.6), future_images=True))
        f1 = V2Frames("fractal", "train", root=root, options=opts(video_seconds=(0.8, 1.6)))
    e = next(iter(d1.ep_start))
    i0, L = d1.ep_start[e], d1.ep_len[e]
    assert d0[i0]["future_frames"].tolist() == [5, 10] and d0[i0]["future_seconds"].tolist() == [1, 2]
    s = d1[i0]
    assert s["future_frames"].tolist() == [4, 8] and np.allclose(s["future_seconds"], [0.8, 1.6])
    assert s["future_valid"].all() and s["future_images"].shape == (2, 8, 8, 3)
    assert np.array_equal(s["future_images"][1], d1.image(i0 + 8))
    late = d1[i0 + L - 6]                                         # row L-6: +4 inside, +8 past the end
    assert late["future_valid"].tolist() == [True, False] and late["future_frames"].tolist() == [L - 2, L - 1]
    assert "future_images" not in d0[i0]
    fe = next(iter(f1.ep_start))
    assert f1[f1.ep_start[fe]]["future_frames"].tolist() == [2, 5]       # 0.8 s and 1.6 s at 3 Hz
    g = V2Source(d1, latents=object()).get(L - 6)            # video="zeros": the earlier behaviour
    assert g["latents"].shape == (3, 16, 32, 32) and not g["has_video"] and g["video_valid"].tolist() == [True, False]
    assert "video_frames" not in g


def test_video_frames():
    """V2Source(video="frames") (train.py --video-all 1): every sample of a run with video carries the
    current frame and the target frames for the model side's encoder, augmented by the draw as the model's picture
    is (video_augment False, before 25 December: as stored);
    the targets at future_seconds at the source's own rate (DROID's 5 Hz grid: rows +5 and +10, or +4
    and +8 for 0.8 and 1.6 s; Fractal at 3 Hz: +3 and +6, or +2 and +5); a target past the episode's
    end is a clamped copy with video_valid False, and past_end="drop" gives that sample no video; no
    latents are made here, and without a latent cache (a run without video) nothing changes."""
    from v2_frames import V2Frames, V2Source
    root = steps_store()

    class Flip:                                   # an augmentation that changes every frame
        def __call__(self, stack, draw):
            return np.ascontiguousarray(255 - stack)

    want = {("droid", (1.0, 2.0)): [5, 10], ("droid", (0.8, 1.6)): [4, 8],
            ("fractal", (1.0, 2.0)): [3, 6], ("fractal", (0.8, 1.6)): [2, 5]}
    for (name, sec), rows in want.items():
        with redirect_stdout(io.StringIO()):
            fr = V2Frames(name, "train", root=root, options=opts(video_seconds=sec))
        src = V2Source(fr, augment=Flip(), latents=object(), video="frames", video_augment=False)
        e = next(iter(fr.ep_start))
        i0, L = fr.ep_start[e], fr.ep_len[e]
        s = src.get(i0 + 1, draw=3)
        assert s["fps"] == (3.0 if name == "fractal" else 5.0) and (s["future_frames"] - 1).tolist() == rows, (name, sec)
        assert s["has_video"] and s["video_valid"].all() and "latents" not in s and "future_images" not in s
        assert s["video_frames"].shape == (3, 8, 8, 3) and s["video_frames"].dtype == np.uint8
        assert np.array_equal(s["video_frames"][0], fr.image(i0 + 1))          # stored, while the model's frame is flipped
        assert np.array_equal(s["image"], 255 - fr.image(i0 + 1))
        for k, r in enumerate(rows):
            assert np.array_equal(s["video_frames"][1 + k], fr.image(i0 + 1 + r))
        np.testing.assert_allclose(s["future_seconds"], sec)
        same = V2Source(fr, augment=Flip(), latents=object(), video="frames")
        assert np.array_equal(same.get(i0 + 1, draw=3)["video_frames"], 255 - s["video_frames"])
        assert np.array_equal(same.get(i0 + 1)["video_frames"], s["video_frames"])          # no draw: as stored
        late = src.get(i0 + L - rows[1] + (rows[1] - rows[0]) // 2)            # the first target inside, the second past
        assert late["video_valid"].tolist() == [True, False] and late["has_video"]
        assert np.array_equal(late["video_frames"][2], fr.image(i0 + L - 1))    # a clamped copy of the last frame
        drop = V2Source(fr, latents=object(), video="frames", past_end="drop")
        assert not drop.get(i0 + L - 1)["has_video"] and drop.get(i0 + 1)["has_video"]
        assert "video_frames" not in V2Source(fr, video="frames").get(i0 + 1)  # no latent cache: a run without video
    try:
        V2Source(fr, latents=object(), video="online")
        raise AssertionError("an unknown video mode was taken")
    except ValueError:
        pass


# ---------- the wrist sidecar (stages/02-base-vla/V2.md, section 5e) ----------
def test_wrist():
    import v2_frames as F
    from v2_frames import V2Frames, V2Source
    root = Path(tempfile.mkdtemp(prefix="opi-wrist-"))
    n = 40
    eps = [eef_episode(n), eef_episode(n, still_start=10, still_end=12), eef_episode(n, split="val")]
    make_store(root, "droid", eps)
    make_store(root, "fractal", [eef_episode(30, robot="google_robot", fps=3.0, step=1) for _ in range(2)])
    wj = lambda e, r: jpeg(10 + (e * 50 + r * 3) % 200, 30, 7000 + 100 * e + r)       # a distinct view per row
    frames = {(e, r): wj(e, r) for e in range(3) for r in range(n)}
    frames[(0, 3)] = None                                      # no view: offset -1, size 0
    del frames[(0, 4)]                                         # a row the sidecar does not list
    make_wrist(root / "droid", frames, std={(0, 5): 1.0}, order_seed=3)       # (0, 5): a near-blank view
    # 1. the join, on (episode, row) whatever the sidecar's row order; missing, unlisted and blank rows have none
    buf = io.StringIO()
    with redirect_stdout(buf):
        fr = V2Frames("droid", "train", root=root, options=opts())
        fx = V2Frames("fractal", "train", root=root, options=opts())
    assert "does not list 1 data rows" in buf.getvalue(), buf.getvalue()
    i0, view = fr.ep_start[0], lambda f, i: f.wrist_images(i)["wrist_image"]
    has = [fr.has_wrist(i0 + r) for r in range(n)]
    assert has[3] is False and has[4] is False and has[5] is False and sum(has) == n - 3, has
    for r in (0, 6, n - 1):
        assert np.array_equal(view(fr, i0 + r), F._decode_jpeg(wj(0, r)))
    assert fr.wrist_share() == (2 * n - 3) / (2 * n)
    assert fx.wrist_store is None and not any(fx.has_wrist(i) for i in range(len(fx))) and fx.wrist_share() == 0.0
    # 2. before the episode filter and OPI_V2_TRIM: a trimmed episode's row k is the stored row k + trim_start
    lists = root / "lists"
    lists.mkdir()
    (lists / "droid.csv").write_text("episode,keep,reasons,trim_start,trim_end\n0,yes,,0,0\n1,yes,,4,7\n2,yes,,0,0\n")
    with redirect_stdout(io.StringIO()):
        tr = V2Frames("droid", "train", root=root, options=opts(filter_dir=str(lists), trim=True))
    j0 = tr.ep_start[1]
    assert tr.ep_len[1] == n - 11 and tr.frame[j0] == 0
    for k in (0, 5, n - 12):
        assert tr.has_wrist(j0 + k) and np.array_equal(view(tr, j0 + k), F._decode_jpeg(wj(1, k + 4))), k
    with redirect_stdout(io.StringIO()):
        va = V2Frames("droid", "val", root=root, options=opts())
    assert np.array_equal(view(va, va.ep_start[2] + 7), F._decode_jpeg(wj(2, 7)))
    # 3. V2Source: has_wrist and wrist_image only with wrist=True; colour jitter of its own seed, no crop

    class Aug:                                   # records how it was called (a batches.ImageAug stand-in)
        def __init__(self, seed=0, scale=(0.8, 1.0), ratio=(0.9, 1.1)):
            self.seed, self.scale, self.ratio, self.calls = seed, scale, ratio, []

        def __call__(self, x, draw):
            self.calls.append((self.seed, self.scale, self.ratio, np.asarray(x).ndim, draw))
            return np.ascontiguousarray(255 - np.asarray(x)) if self.scale == (1.0, 1.0) else np.asarray(x)

    aug = Aug(seed=11)
    plain = V2Source(fr, augment=aug).get(i0 + 6, draw=9)
    assert "has_wrist" not in plain and "wrist_image" not in plain and len(aug.calls) == 1
    src = V2Source(fr, augment=aug, wrist=True)
    assert src.wrist_augment["wrist_image"].seed == 11 + F.WRIST_AUG_SEED and src.wrist_augment["wrist_image"].scale == (1.0, 1.0)
    assert src.wrist_augment["wrist_image"].ratio == (1.0, 1.0) and aug.scale == (0.8, 1.0)          # the external one unchanged
    aug.calls.clear()
    src.wrist_augment["wrist_image"].calls = []                 # (a shallow copy shares the stand-in's list)
    s = src.get(i0 + 6, draw=9)
    assert s["has_wrist"] and np.array_equal(s["wrist_image"], 255 - F._decode_jpeg(wj(0, 6)))
    assert aug.calls == [(11, (0.8, 1.0), (0.9, 1.1), 4, 9)], aug.calls                 # the external stack, as before
    assert src.wrist_augment["wrist_image"].calls == [(11 + F.WRIST_AUG_SEED, (1.0, 1.0), (1.0, 1.0), 3, 9)]
    assert np.array_equal(s["image"], plain["image"]) and np.array_equal(s["past_images"], plain["past_images"])
    assert np.array_equal(src.get(i0 + 6)["wrist_image"], F._decode_jpeg(wj(0, 6)))     # no draw: as stored
    miss = src.get(i0 + 3, draw=9)
    assert miss["has_wrist"] is False and "wrist_image" not in miss
    assert V2Source(fx, wrist=True).get(0)["has_wrist"] is False
    assert F.WRIST_DENY_SET.search("Chojins/chess_game_000_white") and F.WRIST_DENY_SET.search("bensprenger/chess_game_001_blue_stereo")
    assert not F.WRIST_DENY_SET.search("bensprenger/left_arm_yellow_brick_in_box_v0")
    assert fr.wrist_keys == ("wrist_image",) and fr.n_wrist(i0 + 6) == 1 and fr.n_wrist(i0 + 3) == 0 and fr.wrist_images(i0 + 3) == {}
    assert fr.stitched is None and fr.stitched_rows == 0 and src.outline(i0 + 6)["n_wrist"] == 1      # one-arm stores: never stitched
    # 4. the mix: the Tier-1 sets are named; a packed source without a weight, or a typo, is reported
    tier1 = ("molmoact_household", "molmoact_tabletop", "fmb", "hydra", "armnetbench")
    assert all(F.DEFAULT_MIX[k] > 0 and F.COOLDOWN_MIX[k] > 0 for k in tier1)
    assert abs(sum(F.DEFAULT_MIX.values()) - 1) < 1e-9 and abs(sum(F.COOLDOWN_MIX.values()) - 1) < 1e-9
    warn = F.mix_warnings({"droid": 1, "fractal": 1}, {"droid": 0.5, "drold": 0.5})
    assert any(w.startswith("fractal is packed") for w in warn) and any(w.startswith("drold in the mix") for w in warn)
    assert F.mix_warnings({"droid": 1, "sim_practice": 1}, F.DEFAULT_MIX) == []          # 0 on purpose: no warning


# ---------- 24 Dec: Ivy's labels ----------
def test_so100_sets():
    import filter_v2 as Fl
    import so100_sets as Q
    from sources import manifest_rows
    from v2_frames import V2Frames, V2Source
    root = Path(tempfile.mkdtemp(prefix="opi-sets-"))
    tmpl = "Grasp a lego block and put it in the bin."
    names = [("u/good", TEXT), ("u/tmpl_ok", tmpl), ("u/tmpl_loose", tmpl), ("u/loose", TEXT), ("u/wrong", TEXT),
             ("u/unclear", TEXT), ("u/new", TEXT)]
    make_store(root, "so100_v1", [episode(41, set_name=n, text=t) for n, t in names])
    labels = root / "sets.json"
    verdict = {"u/good": "label_ok", "u/tmpl_ok": "label_ok", "u/tmpl_loose": "label_loose", "u/loose": "label_loose",
               "u/wrong": "label_wrong", "u/unclear": "unclear"}
    labels.write_text(json.dumps([dict(set="so100_v1", repo=n, verdict=v, episodes_in_set=1, episodes_checked=1, fits_yes=0,
                                       fits_partly=0, fits_no=0, fits_unclear=0) for n, v in verdict.items()]))
    rules = root / "sets.csv"
    Q.build(labels, rules)
    lists = root / "lists"
    base = dict(split="train", success=True, n_rows=41, seconds=8.2, trim_start=0, trim_end=0)
    Fl.write_lists(lists, "so100_v1", [dict(base, episode=k, set=n, reasons=["label_template"] if t == tmpl else [])
                                       for k, (n, t) in enumerate(names)])

    def load(labels="drop", **kw):
        buf = io.StringIO()
        with redirect_stdout(buf):
            f = V2Frames("so100_v1", "train", root=root, labels=labels, options=opts(**kw))
        return f, {names[e][0] for e in f.ep_start}, buf.getvalue()

    every = {n for n, _ in names}
    f, got, text = load()                              # without the option: as before, and it says so
    assert got == every and f.sample_rows is None and "OPI_V2_SO100_SETS=ivy" in text
    assert load(filter_dir=str(lists))[1] == every - {"u/tmpl_ok", "u/tmpl_loose"}
    f, got, text = load(so100_sets=str(rules))
    assert got == every - {"u/wrong", "u/unclear"} and f.set_drops == 2 and "not judged 1" in text, text
    f, got, text = load(so100_sets=str(rules), filter_dir=str(lists))
    assert got == {"u/good", "u/tmpl_ok", "u/loose", "u/new"} and f.template_recovered == 1, text
    assert load(labels="strict", so100_sets=str(rules))[1] == {"u/good", "u/tmpl_ok", "u/loose", "u/new"}
    # half weight: every other row of the loose set starts a sample; its partner (4 rows on) is one too
    s = V2Source(f)
    loose = next(e for e, (n, _) in enumerate(names) if n == "u/loose")
    per = {e: int((f.ep[s.rows] == e).sum()) for e in f.ep_start}
    assert per[loose] == 21 and all(n == 41 for e, n in per.items() if e != loose), per
    for k in range(len(s)):
        i, p = s.row(k), s.partner(k)
        assert (p == -1) == (f.frame[i] + 4 >= f.row_len[i]) and (p == -1 or s.row(p) == i + 4)
    assert s.get(int(np.flatnonzero(f.ep[s.rows] == loose)[3]))["frame"] == 6
    both, _, _ = load(so100_sets=str(rules), idle=1.0)
    idle, _, _ = load(idle=1.0)
    assert (both.frame[both.sample_rows][np.isin(both.ep[both.sample_rows], [loose])] % 2 == 0).all()
    assert len(both.sample_rows) <= len(idle.sample_rows)
    # the committed file: every kept set of so100_v1, _v2 and _v3, once, with the rule of its verdict
    import csv
    rows = list(csv.DictReader(open(Q.FILE, newline="")))
    count = lambda *src: {v: sum(r["verdict"] == v and r["source"] in src for r in rows) for v in Q.RULE}
    assert count("so100_v1", "so100_v2") == {"label_ok": 319, "label_loose": 48, "label_wrong": 26, "unclear": 10}
    assert count("so100_v3") == {"label_ok": 429, "label_loose": 79, "label_wrong": 14, "unclear": 3}, count("so100_v3")
    assert count("so100_v4") == {"label_ok": 0, "label_loose": 0, "label_wrong": 0, "unclear": 6}                 # left out by hand
    assert all(r["rule"] == Q.RULE[r["verdict"]] for r in rows)
    keys = [(r["source"], r["set"]) for r in rows]
    kept = {(r["source"], r["set"]) for r in manifest_rows()}
    assert len(set(keys)) == len(keys) and {k for k in keys if k[0] != "so100_v4"} <= kept         # so100_v4's manifest is beside its store
    assert sum(len(Q.load_rules("ivy", s)) for s in ("so100_v1", "so100_v2", "so100_v3", "so100_v4")) == len(rows)
    os.environ["OPI_V2_SO100_SETS"] = "ivy"
    try:
        assert LoadOptions.from_env().so100_sets == "ivy"
    finally:
        os.environ.pop("OPI_V2_SO100_SETS")


# ---------- reasoning labels under trims, idle chunks and half-weight sets ----------
def reason_rows(eps: dict, every=4, task_every=8, text=TEXT):
    """Label rows for {episode: rows as packed}: a keyframe every `every` stored rows that names its own row."""
    out = []
    for e, n in eps.items():
        for fr in range(0, n, every):
            task = fr % task_every == 0
            out.append(dict(episode_index=e, frame=fr, is_task=task, memory_in="<memory>\n</memory>" if task else None,
                            effort="low" if task else None, think=f"think {e}/{fr}" if task else None,
                            subtask=f"step {e}/{fr}" if task else None, memory_out=f"mem {e}/{fr}" if task else None,
                            motion=f"motion {e}/{fr}", latest_subtask=f"step {e}/{fr - fr % task_every}", instruction=text))
    return out


def test_reason_rows():
    """Reasoning text stays on its own picture with OPI_V2_TRIM and OPI_V2_IDLE both on, and on a half-weight
    set: every sample of the view carries the text of the last keyframe at or before its row AS PACKED, and
    a keyframe's own text only when the picture is that very row's. The picture is the witness: each stored
    frame's grey value is its row number."""
    import filter_v2
    from v2_frames import V2Frames, V2Mix, V2Source, ReasonView
    tmp = Path(tempfile.mkdtemp(prefix="opi-reason-"))
    grey = lambda n: [jpeg(20 + 3 * r) for r in range(n)]
    # droid: 1 episode still for 14 rows then moving, 1 still at both ends and in the middle, 1 moving throughout
    mid = eef_episode(60, still_start=11, still_end=13)
    for k in ("state", "action"):
        mid[k][24:36] = mid[k][24] if k == "state" else 0
        mid[k][24:36, 6] = mid[k][24, 6]
    eps = [eef_episode(50, still_start=14), mid, eef_episode(48)]
    for e in eps:
        e["frames"] = grey(len(e["state"]))
    root = make_store(tmp, "droid", eps)
    with redirect_stdout(io.StringIO()):
        filter_v2.write_lists(tmp / "f", "droid", filter_v2.run_source(root / "droid", 1))
        half = tmp / "half.csv"
        half.write_text("source,set,verdict,rule\nso100_v1,u/loose,label_loose,half\n")
        long = [episode(44, set_name="u/loose", frames=grey(44)) for _ in range(2)]
        make_store(tmp, "so100_v1", long)
        cases = [("droid", V2Frames("droid", "train", root=root, options=opts(filter_dir=str(tmp / "f"), trim=True, idle=1.0,
                                                                              filter_ignore=frozenset({"gripper_never_moves",
                                                                                                       "no_motion", "action_spike"})))),
                 ("so100_v1", V2Frames("so100_v1", "train", root=root, labels="off", options=opts(so100_sets=str(half))))]
    assert cases[0][1].trims and (cases[0][1].stored_row != cases[0][1].frame).any(), "no trim in the test"
    for name, fr in cases:
        src = V2Source(fr)
        assert fr.sample_rows is not None and len(fr.sample_rows) < len(fr), "no unsampled row in the test"
        labels = reason_rows({int(e): int(fr.stored_row[fr.ep == e].max()) + 1 for e in fr.ep_start})
        view = ReasonView(src, labels)
        assert len(view) == len(src) and view.info["wrong_text"] == 0
        kinds = set()
        for i in range(len(view)):
            s = view.get(i, 7)
            shown = int(round((float(s["image"].mean()) - 20) / 3))                # the row the picture is
            row = int(view.frame_rows[i])
            assert shown == int(fr.stored_row[row]), (name, i, shown, int(fr.stored_row[row]))
            e, r = s["episode"], s["reason"]
            assert r["motion"] == f"motion {e}/{shown - shown % 4}", (name, shown, r)
            assert (r["role"] == "context") == (shown % 4 != 0), (name, shown, r["role"])
            assert r["latest_subtask"] == f"step {e}/{shown - shown % 8}"
            kinds.add(r["role"])
            p = view.partner(i)
            if p >= 0:
                q = view.get(p)
                assert q["episode"] == e and int(round((float(q["image"].mean()) - 20) / 3)) == shown + 4
            assert src.get(int(view.rows[i]))["reason"] is None
        assert "context" in kinds and "task" in kinds, kinds
    # a random crop moves the points of the text with the picture, by the sample's own draw; without a draw there is no crop
    class Aug:
        params = staticmethod(lambda draw, H, W: dict(box=(0, 0, W // 2, H // 2) if draw % 2 else (0, 0, W, H)))
        __call__ = staticmethod(lambda frames, draw: frames)
    view = ReasonView(V2Source(cases[0][1], augment=Aug()), [dict(r, motion="The cup (400, 100) is by the pot (800, 100).") for r in reason_rows({0: 50})])
    said = [view.get(0, d)["reason"]["motion"] for d in (1, 2, None)]
    assert said == ["The cup (800, 200) is by the pot.", "The cup (400, 100) is by the pot (800, 100).", "The cup (400, 100) is by the pot (800, 100)."], said
    # FAST: a mix with views passes the start-up report, each view with its base's tags and codes
    fast = FakeMulti(("franka", "so100"))
    with redirect_stdout(io.StringIO()):
        src = V2Source(cases[0][1], fast=fast)
    view = ReasonView(src, reason_rows({0: 50, 1: 60}))
    mix = V2Mix({"droid": src, "droid+reason": view}, {"droid": 0.7, "droid+reason": 0.3})
    lines, problems = mix.fast_report(fast)
    assert not problems and any("droid+reason" in x and "franka" in x and "100.0%" in x for x in lines), (lines, problems)
    snap, info = mix.frame_importance(0.2)
    assert not info["droid+reason"]["pruned"]
    # labels made for another packing: the chain's instruction is not the episode's
    view = ReasonView(src, reason_rows({0: 50}) + reason_rows({1: 60}, text="Open the drawer."))
    assert view.info["wrong_text"] == 1 and set(cases[0][1].ep[view.frame_rows].tolist()) == {0}


def test_mismatched():
    """V2Frames(mismatched=): those episodes leave, with their times in the value expert's reference; one whose instruction
    is another one here (labels of another packing) stays, with a warning. reason_ends.mismatched reads a file's flags."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from v2_frames import EmptySplit, V2Frames, _reason_ends
    root = Path(tempfile.mkdtemp(prefix="opi-mism-"))
    make_store(root, "droid", [eef_episode(n) for n in (30, 40, 50)])
    read = lambda **kw: V2Frames("droid", "train", root=root, options=opts(), **kw)
    out = io.StringIO()
    with redirect_stdout(out):
        f0 = read()
        text = f0.instructions[1][0]
        f1 = read(mismatched={1: text.upper() + "."})
        f2 = read(mismatched={1: "something else", 99: text})
    assert set(f0.ep_len) == {0, 1, 2} and set(f1.ep_len) == {0, 2} == set(f1.t_ref) and f1.mismatched_drops == 1
    assert len(f0) - len(f1) == 40 and "1 episodes (40 frames) left out" in out.getvalue(), out.getvalue()
    assert set(f2.ep_len) == {0, 1, 2} and f2.mismatched_drops == 0 and "WARNING 2 episodes labelled" in out.getvalue()
    try:
        with redirect_stdout(io.StringIO()):
            read(mismatched={e: f0.instructions[e][0] for e in (0, 1, 2)})
        raise AssertionError("an empty split")
    except EmptySplit:
        pass
    p = root / "l.parquet"
    rows = reason_rows({0: 8, 1: 8, 2: 8})
    pq.write_table(pa.Table.from_pylist(rows), p)
    assert _reason_ends().mismatched(p) == {}                        # an older file without the flag
    pq.write_table(pa.Table.from_pylist([dict(r, instruction_matches_video={0: True, 1: False, 2: None}[r["episode_index"]]) for r in rows]), p)
    assert _reason_ends().mismatched(p) == {1: TEXT}
    # a cleaned table and mismatched.json beside it; an episode with rows in the table goes by its rows
    beside = p.with_name("mismatched.json")
    beside.write_text(json.dumps({"7": "wave", "0": TEXT}))
    assert _reason_ends().mismatched(p) == {1: TEXT, 7: "wave"}
    pq.write_table(pa.Table.from_pylist([r for r in rows if r["episode_index"] != 1]), p)
    beside.write_text(json.dumps({"1": TEXT}))
    assert _reason_ends().mismatched(p) == {1: TEXT}


def test_dropped_steps():
    """dropped_steps.json beside a label file: the listed step's samples leave the reasoning view and stay in the plain source, every other
    sample reads what it read before, and the mix's cache name changes. A load_clean without `drops` reads no such list (run v1's loader: test_v2.test_v1_reads_no_drops)."""
    import types
    import pyarrow as pa
    import pyarrow.parquet as pq
    import mix_cache as MC
    from v2_frames import REASON_COLUMNS, ReasonView, V2Frames, V2Source, _reason_ends, load_reasoning
    root = Path(tempfile.mkdtemp(prefix="opi-drop-"))
    store = root / "datasets" / "v2"
    make_store(store, "droid", [eef_episode(n) for n in (40, 50)])
    lab = root / "derived" / "reason-v2" / "droid" / "label-off" / "reasoning.parquet"
    lab.parent.mkdir(parents=True)
    rows = [dict(r, memory_in=f"mem {r['episode_index']}/{r['frame'] - 8}") if r["is_task"] and r["frame"] else r for r in reason_rows({0: 40, 1: 50})]
    pq.write_table(pa.Table.from_pylist(rows), lab)
    with redirect_stdout(io.StringIO()):
        src = V2Source(V2Frames("droid", "train", root=store, options=opts()))
    a = types.SimpleNamespace(data_root=str(root))
    old = ReasonView(src, load_reasoning(lab))
    name, v1 = MC.fingerprint("train", a, store), _reason_ends().load_clean(lab, REASON_COLUMNS)
    lab.with_name(_reason_ends().DROPPED).write_text(json.dumps({"rules": _reason_ends().DROP_RULES, "labels": _reason_ends().file_hash(lab), "1": {"16": dict(kind="lifted too early", says="think 1/16"), "48": dict(kind="x", says="think 1/48")}}))
    new = ReasonView(src, load_reasoning(lab))
    where = lambda v: {(int(v.f.ep[r]), int(v.stored[r])): i for i, r in enumerate(v.frame_rows)}
    was, now = where(old), where(new)
    gap = {(1, f) for f in (*range(16, 24), 48, 49)}
    assert set(was) - set(now) == gap & set(was) and (1, 16) in was and set(now) <= set(was) and len(src) == len(was)
    for k, i in now.items():
        x, y = old.outline(was[k])["reason"], new.outline(i)["reason"]
        assert (y == dict(x, memory_in="mem 1/8") if k == (1, 24) else x == y), k
    assert MC.fingerprint("train", a, store) != name
    assert _reason_ends().load_clean(lab, REASON_COLUMNS) == v1
    lab.with_name(_reason_ends().DROPPED).write_text(json.dumps({"refused": "2 of 2 episodes"}))         # no list could be made: no reasoning at all
    with redirect_stdout(io.StringIO()) as said:
        assert len(ReasonView(src, load_reasoning(lab))) == 0 and "none used" in said.getvalue()
    assert _reason_ends().load_clean(lab, REASON_COLUMNS) == v1


def test_soar_domain():
    """SOAR's value domain is "soar_paired": in sources.py (pack_v2.finalize writes it to info.json), and in the
    loader for a store packed before (no domain, or "real"); sim_practice is "sim", the rest "real"."""
    from v2_frames import V2Frames, V2Source
    assert {n: s.domain for n, s in SOURCES.items() if s.domain != "real" and s.kind not in ("paired", "view")} == {
        "soar": "soar_paired", "sim_practice": "sim", "so101_sim": "sim", "armnetbench": "armnetbench_paired",
        "armnetbench_fail": "armnetbench_paired"}                 # the paired sources: test_paired.py; the view: test_yam_mistakes.py
    assert "domain=src.domain" in (HERE / "pack_v2.py").read_text()
    tmp = Path(tempfile.mkdtemp(prefix="opi-soar-"))
    make_store(tmp, "soar", [eef_episode(30, robot="widowx", fps=5.0, step=1, success=k % 2 == 0) for k in range(4)])
    p = tmp / "soar" / "meta" / "info.json"
    for domain in (None, "real", "soar_paired"):
        info = {k: v for k, v in json.load(open(p)).items() if k != "domain"}
        json.dump(dict(info, **({"domain": domain} if domain else {})), open(p, "w"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            s = V2Source(V2Frames("soar", "train", root=tmp, options=opts())).get(0)
        assert s["value"]["domain"] == "soar_paired" and s["value"]["key"] == "widowx/soar"
        assert ("info.json says domain real" in buf.getvalue()) == (domain == "real")
    # ArmnetBench's two stores were packed as "real": both load as the one shared domain, under one value key
    tmp = Path(tempfile.mkdtemp(prefix="opi-armdom-"))
    for name, ok in (("armnetbench", True), ("armnetbench_fail", False)):
        s = np.c_[np.cumsum(np.ones((60, 6)), 0), np.r_[np.full(30, 30.0), np.full(30, 2.0)]]
        make_store(tmp, name, [episode(60, s + k, np.r_[s[1:], s[-1:]] + k, robot="so101", success=ok) for k in range(4)])
        p = tmp / name / "meta" / "info.json"
        info = dict(json.load(open(p)), domain="real")
        json.dump(info, open(p, "w"))
    buf = io.StringIO()
    with redirect_stdout(buf):
        v = {n: V2Source(V2Frames(n, "train", root=tmp, options=opts())).get(0)["value"] for n in ("armnetbench", "armnetbench_fail")}
    assert {x["domain"] for x in v.values()} == {"armnetbench_paired"} and len({x["key"] for x in v.values()}) == 1
    assert [v[n]["success"] for n in v] == [True, False] and buf.getvalue().count("info.json says domain real") == 2


def test_paraphrases():
    """Fractal and BC-Z show a paraphrase in 30% of their training draws, each about equally often, by the
    draw number alone; the original stays without a draw (validation), without the file or the key, and on
    other robots; the value task and its typical time never change."""
    import v2_frames as F
    tmp = Path(tempfile.mkdtemp(prefix="opi-para-"))
    texts = ["pick coke can", "move apple near sponge"]
    p = tmp / "p.json"
    p.write_text(json.dumps({texts[0]: ["grab the coke can", "take the can of coke", "pick up the coke can"], "close top drawer": ["x"]}))
    for name in ("fractal", "bc_z", "droid"):
        make_store(tmp, name, [eef_episode(20, text=texts[k % 2], robot="google_robot") for k in range(4)])

    def source(name, **env):
        buf = io.StringIO()
        with clean_env(**env), redirect_stdout(buf):
            return F.V2Source(F.V2Frames(name, "train", root=tmp, options=opts())), buf.getvalue()
    for name in ("fractal", "bc_z"):
        src, log = source(name, OPI_V2_PARAPHRASES=str(p))
        assert "50.0% of episodes" in log
        n = {}
        for d in range(3000):
            s = src.get(0, d)
            n[s["instruction"]] = n.get(s["instruction"], 0) + 1
            assert s["value"]["task"] == "pick coke can" and s["value"]["t_ref"] == src.get(0)["value"]["t_ref"]
        assert set(n) == {texts[0], "grab the coke can", "take the can of coke", "pick up the coke can"}, n
        assert abs(n[texts[0]] / 3000 - 0.7) < 0.03 and all(abs(v / 3000 - 0.1) < 0.025 for k, v in n.items() if k != texts[0]), n
        assert src.get(0, 5)["instruction"] == src.get(0, 5)["instruction"] and src.get(0)["instruction"] == texts[0]
        assert {src.get(25, d)["instruction"] for d in range(50)} == {texts[1]}                  # no key: the original
        assert {src.other_instruction(0, d) for d in range(50)} == {texts[1]}
        assert {src.other_instruction(25, d) for d in range(200)} == set(n)                     # a negative's text is reworded too
    for name, env in (("droid", {"OPI_V2_PARAPHRASES": str(p)}), ("fractal", {"OPI_V2_PARAPHRASES": str(tmp / "none.json")}),
                      ("fractal", {"OPI_V2_PARAPHRASES": "off"})):
        src, log = source(name, **env)
        assert {src.get(0, d)["instruction"] for d in range(50)} == {texts[0]}, (name, env)
        assert ("WARNING no paraphrases" in log) == ("none.json" in str(env))


def test_negative_texts():
    """A wrong instruction's text comes as a true draw's does: that of a randomly drawn row's episode, so long and frequent
    episodes count for what they are drawn, in one of the episode's phrasings, reworded as often as true draws are. It
    comes only from rows that are sampled, in a reasoning view only from the labelled ones; never the sample's own task,
    in any wording. A small model on the words, the same one for true draws and negatives, cannot tell them apart."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import v2_frames as F
    tmp = Path(tempfile.mkdtemp(prefix="opi-negtext-"))
    # episodes of 40, 10, 20 and 30 rows; the third has two phrasings, the first three paraphrases
    said = [["Pick coke can."], ["Move apple near sponge"], ["Open Drawer", "pull the drawer open"], ["close top drawer"]]
    para = {said[0][0]: ["grab the coke can", "take the can of coke", "lift it"], said[2][0]: ["get it open"]}
    p = tmp / "p.json"
    p.write_text(json.dumps(para))
    make_store(tmp, "fractal", [eef_episode(n, text=t[0], robot="google_robot", fps=3.0, step=1) for n, t in zip((40, 10, 20, 30), said)])
    ep = tmp / "fractal" / "meta" / "episodes.parquet"
    t = pq.read_table(ep)
    pq.write_table(t.set_column(t.column_names.index("instructions"), "instructions", pa.array(said)), ep)
    with clean_env(OPI_V2_PARAPHRASES=str(p)), redirect_stdout(io.StringIO()):
        src = F.V2Source(F.V2Frames("fractal", "train", root=tmp, options=opts()))
    f, N = src.f, 20_000
    g = np.random.default_rng(3)
    share = lambda x: {k: v / len(x) for k, v in zip(*np.unique(x, return_counts=True))}
    true = share([f.shown(int(f.ep[int(g.integers(len(f)))]), int(g.integers(1 << 31))) for _ in range(N)])
    assert all(src.get(i, d)["instruction"] == f.shown(int(f.ep[i]), d) for i, d in ((0, 5), (45, 7), (60, 8), (61, 9), (99, 1)))      # what get shows
    for i, own in ((45, {said[1][0]}), (0, {said[0][0], *para[said[0][0]]}), (60, {*said[2], *para[said[2][0]]})):
        neg = share([src.other_instruction(i, d) for d in range(N)])
        rest = {k: v for k, v in true.items() if k not in own}
        assert set(neg) == set(rest), (own, neg)
        assert all(abs(neg[k] - v / sum(rest.values())) < 0.012 for k, v in rest.items()), (own, neg, rest)
    f.unrated = {0}                                   # an episode without value data is no true draw of the value expert's
    assert not {src.other_instruction(45, d) for d in range(500)} & {said[0][0], *para[said[0][0]]}
    f.unrated = set()
    src.leave_out({3})                                # not sampled: its text neither; the view: only episodes 0 and 1 are labelled
    assert said[3][0] not in {src.other_instruction(45, d) for d in range(500)} and len(src) == 70 and src.partner(69) == -1
    row = lambda e, r: dict(episode_index=e, frame=r, is_task=True, instruction=said[e][0], memory_in=None, effort="low", think=None,
                            subtask="x", memory_out="m", motion="stay")
    view = F.ReasonView(src, [row(0, 0), row(1, 0)])
    assert {view.other_instruction(45, d) for d in range(500)} == {said[0][0], *para[said[0][0]]}
    mix = F.V2Mix({"fractal": src}, {"fractal": 1.0})
    assert mix.other_instruction(int(mix.offsets[0]), 3) == src.other_instruction(0, 3)


def test_droid_text_check():
    """droid_text_check.py: about 0.5 when wins and failures share their wording, near 1 when they do not (also on texts it never
    saw); the filter's dropped episodes and episodes without a text stay out."""
    import droid_text_check as T
    things = [f"{c} {o}" for c in ("red", "blue", "green", "small", "large", "round", "wooden", "plastic") for o in
              ("block", "cup", "bowl", "marker", "towel", "spoon", "lid", "box")]
    g = np.random.default_rng(0)
    long = lambda: ([f"Pick up the {things[g.integers(64)]} and put it on the {things[g.integers(64)]}."], "val" if g.random() < 0.1 else "train")
    note = lambda: ([f"{things[g.integers(64)]} in {things[g.integers(64)]}"], "val" if g.random() < 0.2 else "train")
    wins = [long() for _ in range(600)]
    same = T.check(wins, [long() for _ in range(150)])
    other = T.check(wins, [note() for _ in range(150)])
    assert 0.4 < same["by_episode"] < T.LIMIT and 0.35 < same["by_text"] < 0.65, same
    assert min(other[k] for k in ("by_episode", "by_text", "own_split")) > 0.95 and other["failure_texts_also_on_a_win"] == 0, other
    root = Path(tempfile.mkdtemp(prefix="opi-text-"))
    make_store(root, "droid", [eef_episode(12, text=t) for t in ("Open the drawer.", "", "Close the lid.")])
    (root / "f").mkdir()
    (root / "f" / "droid.csv").write_text("episode,keep\n0,yes\n1,yes\n2,no\n")
    assert [t for t, _ in T.episodes(root, "droid")] == [["Open the drawer."], ["Close the lid."]]
    assert [t for t, _ in T.episodes(root, "droid", root / "f")] == [["Open the drawer."]]
    assert [t for t, _ in T.episodes(root, "droid", None, {2: "lid closed", 1: "x"})] == [["lid closed"]]       # the operator's text


def test_roboarena_done():
    """The RoboArena rollouts whose task was done (roboarena_done.csv, 44) never load, by session and policy
    label whatever their episode number; a store that does not hold them is a quality problem."""
    import csv
    import pyarrow as pa
    import pyarrow.parquet as pq
    import v2_frames as F
    rows = list(csv.DictReader(open(F.ROBOARENA_DONE, newline="")))
    keys = [(r["session"], r["policy_label"]) for r in rows]
    assert len(rows) == len(set(keys)) == 44 and all(r["instruction"] for r in rows)
    tmp = Path(tempfile.mkdtemp(prefix="opi-ra-"))
    make_store(tmp, "roboarena_fail", [eef_episode(12, success=False) for _ in range(47)])
    p = tmp / "roboarena_fail" / "meta" / "episodes.parquet"
    # the 44 at other episode numbers, the other policy of one of their sessions, and two of another session
    other = (keys[0][0], "B" if keys[0][1] == "A" else "A")
    assert other not in keys
    who = [("s", "A")] + keys[:20] + [other] + keys[20:] + [("s", "B")]

    def load(who):
        t = pq.read_table(p)
        t = t.select([c for c in t.column_names if c not in ("session", "policy_label")])
        if who:
            t = t.append_column("session", pa.array([w[0] for w in who])).append_column("policy_label", pa.array([w[1] for w in who]))
        pq.write_table(t, p)
        buf = io.StringIO()
        with redirect_stdout(buf):
            return F.V2Frames("roboarena_fail", "train", root=tmp, options=opts()), buf.getvalue()
    fr, log = load(who)
    assert sorted(fr.ep_start) == [0, 21, 46] and "44 episodes left out" in log and not fr.quality_problems
    fr, log = load([("s", str(k)) for k in range(44)] + keys[:3])
    assert len(fr.ep_start) == 44 and "41 of the 44" in fr.quality_problems[0] and "WARNING" in log
    fr, _ = load(None)                                        # a store without the columns
    assert len(fr.ep_start) == 47 and "44 of the 44" in fr.quality_problems[0]


def bridge_v1_store(root: Path, eps: list[dict]):
    """A small v1 Bridge frame store (datasets/bridge_jpeg): one chunk, the episode table, statistics."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = root / "datasets" / "bridge_jpeg"
    for sub in ("meta", "data", "frames"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    cols = {c: [] for c in ("episode_index", "frame_index", "observation.state", "action", "jpeg_size", "pixel_std")}
    names = []
    with tarfile.open(d / "frames" / "chunk-000.tar", "w", format=tarfile.USTAR_FORMAT) as tar:
        for e in eps:
            for j in range(e["length"]):
                data = jpeg(60 + (7 * j) % 120, 20, 100 * e["episode_index"] + j, size=16)
                info = tarfile.TarInfo(f"{e['episode_index']:06d}/{j:03d}.jpg")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
                names.append(info.name)
                st = np.r_[rng.normal(0, 0.1, 6), 0.0, rng.random()]
                for c, v in (("episode_index", e["episode_index"]), ("frame_index", j), ("observation.state", st),
                             ("action", np.r_[rng.normal(0, 0.02, 6), float(j % 2)]), ("jpeg_size", len(data)),
                             ("pixel_std", 40.0)):
                    cols[c].append(v)
    with tarfile.open(d / "frames" / "chunk-000.tar") as tar:
        where = {m.name: m.offset_data for m in tar.getmembers()}
    vec = lambda X, k: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(X, np.float32).reshape(-1)), k)
    pq.write_table(pa.table({
        "episode_index": pa.array(cols["episode_index"], pa.int64()), "frame_index": pa.array(cols["frame_index"], pa.int64()),
        "observation.state": vec(cols["observation.state"], 8), "action": vec(cols["action"], 7),
        "jpeg_offset": pa.array([where[n] for n in names], pa.int64()), "jpeg_size": pa.array(cols["jpeg_size"], pa.int32()),
        "pixel_std": pa.array(cols["pixel_std"], pa.float32())}), d / "data" / "chunk-000.parquet")
    pq.write_table(pa.Table.from_pylist(eps), d / "meta" / "episode_table.parquet")
    q = lambda X: dict(p01=np.percentile(X, 1, 0).tolist(), p99=np.percentile(X, 99, 0).tolist())
    json.dump(dict(state=q(np.stack(cols["observation.state"])), action=q(np.stack(cols["action"]))),
              open(d / "meta" / "stats.json", "w"))


def test_bridge_ivy():
    import bridge_ivy as B
    import v2_frames as F
    from v2_frames import V2Frames, V2Source, build_mix
    root = Path(tempfile.mkdtemp(prefix="opi-bivy-"))
    ep = lambda k, split="train", text="", src="bridge_teleop", n=30: dict(
        episode_index=k, src=src, instruction=text, has_instruction=bool(text), length=n, split=split)
    bridge_v1_store(root, [ep(0, text="put the pot on the stove"), ep(1), ep(2, n=17), ep(3, "val"), ep(4, "test_env"), ep(5),
                           ep(6, src="bridge_scripted"), ep(7, n=12)])
    lab = lambda k, text="Move the green  can to the left.": dict(episode=k, ivy_instruction=text, ivy_completed="yes",
                                                                 ivy_confidence=0.9, model="m")
    labels = [lab(0), lab(1), lab(2, "open the drawer"), lab(3), lab(4), lab(5, " "), lab(6), lab(99)]
    v2 = root / "datasets" / "v2"
    quiet = io.StringIO()
    with redirect_stdout(quiet):
        info = B.build(root, labels, workers=2, n_check=9)
    assert info["episodes"] == 2 and info["frames"] == 47 and info["role"] == "bc" and info["redistribute"], info
    assert info["left_out"] == {"has Bridge's own instruction": 1, "Bridge's val split": 1, "Bridge's test_env split": 1,
                                "no instruction from Ivy": 1, "not teleoperated": 1, "not in Bridge's episode table": 1}
    assert "47 rows of 2 episodes equal Bridge's" in quiet.getvalue(), quiet.getvalue()
    assert sorted(p.name for p in v2.iterdir()) == ["bridge_ivy"]             # no side folder left
    fr = V2Frames("bridge_ivy", "train", root=v2, options=opts())
    assert sorted(fr.ep_start) == [1, 2] and fr.instructions[1] == ["move the green can to the left"]
    s = V2Source(fr, wrist=True).get(3, 5)
    assert s["embodiment"] == "widowx" and s["value"]["key"] == "widowx/demo" and s["value"]["bc"] and s["value"]["success"]
    assert s["has_wrist"] is False and s["state_dim_mask"].all() and s["fps"] == 5.0 and s["source"] == "bridge_ivy"
    assert V2Frames("bridge_ivy", "train", root=v2, options=opts(tags="split")).tag[1] == "widowx"
    st = json.load(open(v2 / "bridge_ivy" / "meta" / "stats.json"))
    assert st["stats_from"] == "bridge_v1" and st["state_angles"] == []
    try:
        V2Frames("bridge_ivy", "val", root=v2, options=opts())
        raise AssertionError("a val split")
    except ValueError:
        pass
    # more labels later: pack again; the latent statistics stay, and a damaged store is not put in place
    (v2 / "bridge_ivy" / "meta" / "latent_stats.json").write_text("{}")
    with redirect_stdout(io.StringIO()):
        info = B.build(root, labels + [lab(7)], workers=1, n_check=9)
    assert info["episodes"] == 3 and (v2 / "bridge_ivy" / "meta" / "latent_stats.json").exists()
    keep, B.pack_episode = B.pack_episode, lambda root, job: dict(episode=job[1]["episode"], error="broken")
    try:
        with redirect_stdout(io.StringIO()):
            B.build(root, labels, workers=1)
        raise AssertionError("a bad episode was let through")
    except SystemExit:
        pass
    finally:
        B.pack_episode = keep
    assert len(V2Frames("bridge_ivy", "train", root=v2, options=opts()).ep_start) == 3
    # the mix: 0.589 of WidowX's 6.137 points; a mix without it, or a share of 0, gives it no draws
    assert abs(F.DEFAULT_MIX["bridge"] + F.DEFAULT_MIX["bridge_ivy"] - 0.06137) < 1e-9 and F.DEFAULT_MIX["bridge_ivy"] == 0.00589
    make_store(v2, "droid", [eef_episode(40)])
    old = os.environ.pop("OPI_V2_MIX", None)
    try:
        with redirect_stdout(io.StringIO()):
            log = io.StringIO()
            with redirect_stdout(log):
                m = build_mix("train", root=v2, bridge=False)
            off = build_mix("train", root=v2, bridge=False, weights={**F.DEFAULT_MIX, "bridge": 0.30, "bridge_ivy": 0})
            os.environ["OPI_V2_MIX"] = "droid=1"
            env = build_mix("train", root=v2, bridge=False)
    finally:
        os.environ.pop("OPI_V2_MIX", None)
        if old is not None:
            os.environ["OPI_V2_MIX"] = old
    # a missing source: a loud warning, one line per group saying where its share goes. bridge_ivy and droid are all
    # there is of WidowX and Franka, so they take the shares of their groups, and split the empty groups' 74%
    text = log.getvalue()
    line = {x.strip().split(":")[0]: x for x in text.splitlines() if x.startswith("  ")}
    assert "sources of the mix are missing under" in text and "sim_practice" not in text.split("missing under")[1].split("!!!")[0]
    assert "yam_abc (no " in line["Bimanual"] and "the other groups" in line["Bimanual"] and "25.0% of the draws" in line["Bimanual"]
    assert "fractal (no store)" in line["Google"] and "hydra" in line["Franka"] and line["Franka"].endswith("go to droid")
    assert abs(m.share["bridge_ivy"] - 0.06137 / 0.262295) < 0.01 and off.names == env.names == ["droid"], m.share
    assert {m.get(i, i)["source"] for i in range(0, len(m), 7)} == {"bridge_ivy", "droid"}


# ---------- smoke_fixes.py ----------
def test_smoke():
    import smoke_fixes
    root = Path(tempfile.mkdtemp(prefix="opi-smoke-"))
    big = lambda n, seed: [jpeg(60 + (r * 7) % 120, 20, seed + r, size=256) for r in range(n)]
    make_store(root, "droid", [eef_episode(30, frames=big(30, 100 * k)) for k in range(3)])
    make_store(root, "fractal", [eef_episode(30, robot="google_robot", fps=3.0, step=1, frames=big(30, 1000 + k))
                                 for k in range(2)])
    make_store(root, "so100_v1", [episode(40, set_name="u/one", frames=big(40, 5000)),
                                  episode(40, set_name="u/unsure", frames=big(40, 6000))])
    import so100_calib as K
    calib = root / "calib.json"
    json.dump(dict(format=K.FORMAT, slots=[1], sets={"so100_v1/u/one": dict(verdict="keep"),
                                                     "so100_v1/u/unsure": dict(verdict="unsure")}), open(calib, "w"))
    env = dict(OPI_V2_TAGS="split", OPI_V2_FAST_STEPS="valid", OPI_V2_IDLE="1", OPI_V2_STATE_DROPOUT="0.5",
               OPI_V2_VIDEO_SECONDS="0.8,1.6", OPI_V2_FUTURE_IMAGES="1", OPI_V2_SO100_RELATIVE="1", OPI_V2_LABELS="off",
               OPI_V2_SO100_CALIB=str(calib))
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    argv, sys.argv = sys.argv, ["smoke_fixes.py", "--data", str(root), "--samples", "12"]
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            smoke_fixes.main()
    finally:
        sys.argv = argv
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    text = buf.getvalue()
    assert "smoke check passed" in text and "google_robot_fractal" in text and "FAIL" not in text, text
    row = next(x.split() for x in text.splitlines() if x.startswith("so100_v1 ") and x.split()[1].isdigit())
    assert row[1] == "1" and row[7] == "0" and row[8] == "1/1", row     # one episode left; unsure 1 set / 1 episode
    if os.environ.get("OPI_TEST_SHOW"):
        print(text)

# ---------- 24 Dec: FrameSkip's frame importance (stages/02-base-vla/V2.md, section 5d) ----------
def test_frame_importance():
    import frame_importance as FI
    from v2_frames import V2Frames, V2Mix, V2Source
    # one episode: a slow ramp, the gripper closing at row 30 and a sharp change of slot 1 at row 45
    T = 60
    a = np.zeros((T, 7))
    a[:, 0] = np.linspace(0, 0.3, T)
    a[45:, 1] = 0.8
    a[:, 6] = np.where(np.arange(T) < 30, 1.0, 0.0)
    d = FI.episode_scores(a, a[:, 6], FI.sample_rows(T), np.random.default_rng(0).random((16, 4)))
    assert d["tier"][0] == d["tier"][-1] == d["tier"][30] == 2 and d["tier"][45] >= 1, np.flatnonzero(d["tier"])
    for k in ("avi", "vac", "tpi", "grip"):
        assert d[k].min() >= 0 and d[k].max() <= 1 + 1e-9, k
    assert abs(d["tpi"][30] - 1.0) < 0.01 and d["tpi"][0] < d["tpi"][15] < d["tpi"][30]
    keep = FI.retain(d["score"], d["tier"], 0.2)
    assert keep.sum() == 12 and keep[[0, 30, 45, 59]].all(), np.flatnonzero(keep)
    assert FI.retain(d["score"][:4], d["tier"][:4], 0.2).all()            # K_min = 4: a short episode keeps all
    assert FI.retain(d["score"][:5], d["tier"][:5], 0.2).sum() == 4
    ep = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2])
    k = np.array([0, 1, 0, 0, 0, 0, 1, 0, 0], bool)
    assert FI.snap_forward(ep, k).tolist() == [1, 1, 2, 3, 6, 6, 6, 7, 8]          # nothing kept ahead: it stays
    assert FI.uniform_map(np.array([1, 0, 0, 1, 0, 0], bool)).tolist() == [0, 0, 0, 3, 3, 3]
    assert FI.uniform_map(np.array([1, 0, 1, 0, 0, 0], bool), np.array([0, 0, 0, 0, 1, 1], bool)).tolist() == [0, 0, 2, 2, 4, 5]
    assert FI.tail_rows(ep, 2).tolist() == [False, False, True, True, False, False, True, False, True]
    # a store, scored and read back
    tmp = Path(tempfile.mkdtemp(prefix="opi-fi-"))
    eps = [episode(60) for _ in range(4)] + [episode(40, split="val")]
    root = make_store(tmp, "so100_v1", eps)
    with redirect_stdout(io.StringIO()):
        path, info = FI.score_v2_source("so100_v1", root, visual=True)
        fr = V2Frames("so100_v1", "train", root=root, labels="off", options=opts())
    assert path.exists() and info["rows"] == 280 and info["decoded"] == 5 * 16, info
    keep, missing = fr.importance_keep(0.2)
    assert missing == 0 and len(keep) == len(fr) == 240
    per = np.bincount(fr.ep[keep])
    assert (per >= 10).all() and (per <= 14).all(), per                   # 20% of the 52 rows before the last chunk
    tail = fr.importance_tail()
    assert tail.sum() == 4 * 8 and not (keep & tail).any()
    src = V2Source(fr)
    m, inf = src.importance_map(0.2, "snap")
    assert inf["pruned"] and abs(inf["kept"] - keep.mean()) < 1e-3
    for i in range(len(src)):
        j = int(m[i])
        assert fr.ep[j] == fr.ep[i] and j >= i and (keep[j] or j == i), (i, j)
        assert keep[j] or not keep[i:fr.ep_start[int(fr.ep[i])] + 60].any()
    mu, _ = src.importance_map(0.2, "uniform")
    assert (mu[tail] == np.flatnonzero(tail)).all() and keep[mu[~tail]].all() and len(np.unique(mu[~tail])) == keep.sum()
    fr.role = "value"
    assert src.importance_map(0.2)[0] is None
    fr.role = "bc"
    # idle-filtered samples move within the sample space
    with redirect_stdout(io.StringIO()):
        fr_idle = V2Frames("so100_v1", "train", root=root, labels="off", options=opts(idle=1.0))
    s_idle = V2Source(fr_idle)
    mi, _ = s_idle.importance_map(0.2)
    assert len(mi) == len(s_idle) and (mi >= 0).all() and (mi < len(s_idle)).all()
    # a mix: a scored source and one without scores; every slot stays in its own source's block
    root2 = make_store(tmp, "droid", [eef_episode(40) for _ in range(3)])
    with redirect_stdout(io.StringIO()):
        dr = V2Source(V2Frames("droid", "train", root=root2, options=opts()))
    mix = V2Mix({"so100_v1": src, "droid": dr}, {"so100_v1": 0.5, "droid": 0.5})
    snap, minfo = mix.frame_importance(0.2)
    assert minfo["so100_v1"]["pruned"] and not minfo["droid"]["pruned"]
    for k, name in enumerate(mix.names):
        a_, b_ = int(mix.offsets[k]), int(mix.offsets[k + 1])
        assert (snap[a_:b_] >= a_).all() and (snap[a_:b_] < b_).all()
        if name == "droid":
            assert (snap[a_:b_] == np.arange(a_, b_)).all()
        else:
            rows = np.array([mix.locate(int(i))[1] for i in snap[a_:b_]])
            own = np.array([mix.locate(int(i))[1] for i in range(a_, b_)])
            assert (keep[rows] | (rows == own)).all() and keep[rows].mean() > 0.7
    b = FI.bench(n=100)
    est = FI.estimate(15e6, 55.0, b["seconds_per_row"], b["seconds_per_decode"], 8)
    print(f"  frame importance: {b['seconds_per_row'] * 1e6:.1f} us a row, {b['seconds_per_decode'] * 1e3:.2f} ms a "
          f"thumbnail; 15M rows (55 a episode) on 8 processes: {est['hours']} h", flush=True)


def test_frame_importance_ends():
    """FrameSkip leaves the end of an episode alone: with the change that made the old rule fail (a long
    reach after the last interesting row), a pruned step draws the last row as often as a full step does
    (1 in 45 here, not 1 in 4), and every row of the last chunk about once; rows before it still move to
    kept rows. The failures of PRUNED_FAILURES are pruned like the successes; SOAR and the practice runs
    are not. On Bridge the same rule holds (stages/02-base-vla/test_v2.py)."""
    import frame_importance as FI
    from v2_frames import PRUNED_FAILURES, V2Frames, V2Source
    assert set(PRUNED_FAILURES) == {"droid_fail", "roboarena_fail", "armnetbench_fail"}
    rng = np.random.default_rng(0)
    T, E = 45, 40
    x = np.zeros((E, T))
    for k in range(E):                                       # the motion ends about 12 rows before the episode does
        x[k, :T - 12] = np.cumsum(rng.random(T - 12) * 0.02)
        x[k, T - 12:] = x[k, T - 13] + 0.0005 * np.arange(1, 13)
    eps = []
    for k in range(E):
        g = np.where(np.arange(T) < 15 + k % 5, 1.0, 0.0)
        s = np.c_[x[k], np.zeros((T, 5)), g]
        eps.append(episode(T, s, np.c_[np.diff(s[:, :6], axis=0, append=s[-1:, :6]), g], robot="franka", fps=15.0, step=3))
    tmp = Path(tempfile.mkdtemp(prefix="opi-ends-"))
    kept = {}
    for name in ("droid", "droid_fail", "roboarena_fail", "soar", "sim_practice"):
        make_store(tmp, name, [dict(e, success=name in ("droid",)) for e in eps])
        with redirect_stdout(io.StringIO()):
            FI.score_v2_source(name, tmp, visual=False)
            fr = V2Frames(name, "train", root=tmp, options=opts())
        src = V2Source(fr)
        for mode in ("snap", "uniform"):
            m, info = src.importance_map(0.2, mode)
            if name in ("soar", "sim_practice"):
                assert m is None and info["why"] == "value only"
                continue
            draws = np.bincount(m, minlength=len(fr)).reshape(E, T)      # a full epoch of draws
            assert draws[:, -1].mean() <= 1.01 and abs(info["last_row_draws"] - 1 / T) < 0.002, (name, mode, info)
            assert (draws[:, -8:] == 1).all()                            # the last chunk: each row once, no pile-up
            head = fr.frame < T - 8
            assert (fr.frame[m[head]] < T - 8).all() and (m[head] != np.flatnonzero(head)).mean() > 0.4
            if mode == "snap":
                kept[name] = info["kept"]
        if name == "droid":                                              # the paper's rule, as it was
            sc = FI.read_scores(fr.dir / "meta" / FI.FILE)
            keep, _ = FI.keep_rows(sc, fr.ep, fr.stored_row, 0.2)
            old = np.bincount(FI.snap_forward(fr.ep, keep), minlength=len(fr)).reshape(E, T)[:, -1].sum() / len(fr)
            assert old > 0.15, old
    assert len(set(kept.values())) == 1, kept                            # the same rows, the same retention
    # a short episode still has rows to keep: at most half of it is its end
    ep = np.repeat([0, 1], [6, 40])
    assert FI.tail_rows(ep, 8).sum() == 3 + 8


def test_open_files_bounded():
    """A reader of many shards keeps at most fd_lru.MAX_FDS of them open (the v2 stores, Bridge's frames, the image-text
    tars, the latent cache's memory maps), closes the ones it drops, and reads the same bytes; the start-up check raises
    the soft limit and warns when it stays low."""
    import resource
    from types import SimpleNamespace
    import v2_frames as F          # puts the Bridge readers' folder on the path
    import fd_lru
    import imagetext_loader as IL
    import latents as LA
    import loader as BL
    is_open = lambda: len(os.listdir("/dev/fd"))
    n = 3 * fd_lru.MAX_FDS
    tmp = Path(tempfile.mkdtemp(prefix="opi-fds-"))
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        for k in range(n):
            (tmp / f"shard-{k:04d}.tar").write_bytes(f"{k:08d}".encode())
        (tmp / "datasets" / "bridge_latents" / "shards").mkdir(parents=True)
        for k in range(n):
            np.save(tmp / "datasets" / "bridge_latents" / "shards" / f"shard-{k:03d}.npy", np.full((2, 4), k, np.float16))
        name = lambda k: f"shard-{k:04d}.tar"
        cache = LA.LatentCache.__new__(LA.LatentCache)
        cache.paths, cache._maps, cache._pid = SimpleNamespace(root=tmp), {}, None
        tars = lambda st, key=lambda k: k: lambda k: int(st.read(key(k), 0, 8))
        readers = {"v2 store": tars(F.ShardStore(tmp)), "bridge": tars(BL.FrameStore(SimpleNamespace(chunk_tar=lambda k: tmp / name(k)))),
                   "image-text": tars(IL.TarReader(tmp), name), "latents": lambda k: int(cache._shard(k)[1, 0])}
        order = [*range(n), *np.random.default_rng(0).integers(0, n, 500).tolist()]
        for what, read in readers.items():
            before = is_open()
            assert all(read(k) == k for k in order), what
            grown = is_open() - before
            assert grown <= fd_lru.MAX_FDS + 2, (what, grown)
        fds: dict = {}                                       # the least recently used goes first, and is closed
        a, b = (fd_lru.lru_open(fds, k, tmp / name(k), limit=2) for k in (0, 1))
        assert fd_lru.lru_open(fds, 0, tmp / name(0), limit=2) == a
        fd_lru.lru_open(fds, 2, tmp / name(2), limit=2)
        assert list(fds) == [0, 2]
        hard = limits[1]
        resource.setrlimit(resource.RLIMIT_NOFILE, (1024, hard))
        line = fd_lru.raise_nofile()
        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] > 1024 and "was 1,024" in line and "WARNING" not in line, line
        resource.setrlimit(resource.RLIMIT_NOFILE, (1024, hard))
        assert "WARNING" in fd_lru.raise_nofile(want=1024)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
        shutil.rmtree(tmp, ignore_errors=True)


def test_every_row_has_a_slot():
    """The launch mix on the real stores' row counts (25 Dec): every row of every source has a slot of the pool, in the
    main mix and in the cool-down, and each source keeps its share. At the old limit of 64 million slots over half of
    yam_abc's, fineart's and agibot's rows had none."""
    import v2_frames as F
    rows = dict(bridge=1150027, fractal=3545586, bc_z=2356009, taco_play=67597, droid=6132776, droid_fail=273460, so100_v1=465640,
                so100_v2=476242, so100_v3=1488195, molmoact_household=317786, molmoact_tabletop=121094, fmb=451904, hydra=161483,
                armnetbench=59334, armnetbench_fail=194508, soar=1076302, robocolosseum_franka=389139, robocolosseum_yam=116110,
                roboarena_paired=244445, bridge_ivy=121783, egodex=1892933, human1m_real=5662593, human1m_studio=3373697,
                epic_kitchens=816525, holoassist=788091, yam_abc=14836742, yam_molmoact=860850, fineart=7602773, agibot=5778529,
                galaxea=2235160, habit=2195939, raiden_teleop=382878, raiden_paired=72150)

    class Rows:
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n
    src = {k: Rows(n) for k, n in rows.items()}
    for w in (F.DEFAULT_MIX, F.cooldown_weights(F.DEFAULT_MIX)):
        mix = F.V2Mix(src, w)
        assert not mix.subsampled and (mix.n >= mix.L).all()
        tot = sum(w[k] for k in src)
        assert all(abs(mix.share[k] - w[k] / tot) < 1e-6 for k in mix.names)
        k = mix.names.index("yam_abc")
        j = np.random.default_rng(0).integers(0, mix.L[k], 1000)              # the first slot of row j is row j
        assert all(mix.locate(int(mix.offsets[k] - (-x * mix.n[k] // mix.L[k]))) == (k, x) for x in j.tolist())
    # and no source's average row comes round more than 22 times over the launch run
    cool = F.cooldown_weights(F.DEFAULT_MIX)
    passes = {k: F.view_passes(w, cool[k], rows[k], **F.REASON_RUN) for k, w in F.DEFAULT_MIX.items() if w > 0}
    assert set(passes) <= set(rows) and all(0 < x <= 22 for x in passes.values()), passes
    old = F.V2Mix(src, F.DEFAULT_MIX, max_pool=64_000_000)
    lost = {n: 1 - a / b for n, a, b in zip(old.names, old.n, old.L)}
    assert all(lost[n] > 0.5 for n in ("yam_abc", "fineart", "agibot")), lost


def test_reasoning_share():
    """5.0% of the launch run's draws carry reasoning, with no labelled row above 16 passes (V2.md, section 5f): the shares that build_mix makes
    from the row counts of 28 December on the full stores (labelled rows, all rows)."""
    import v2_frames as F
    rows = dict(bridge=(773_150, 1_123_434), so100_v1=(103_949, 490_053), armnetbench=(40_471, 57_082), molmoact_household=(12_904, 315_762),
                molmoact_tabletop=(3_767, 119_907))
    assert set(rows) == set(F.REASON_MIX) and F.REASON_PASSES == 16
    keep = F.reason_keep(F.DEFAULT_MIX, {s: n for s, (n, _) in rows.items()}, F.REASON_PASSES, {s: n for s, (_, n) in rows.items()})
    main, cool = (F.scale_reasoning(F.with_reasoning(w, list(rows), x), keep) for w, x in ((F.DEFAULT_MIX, F.REASON_SHARE), (F.COOLDOWN_MIX, F.REASON_SHARE_COOLDOWN)))
    part = [sum(x for k, x in w.items() if k.endswith(F.REASON_SUFFIX)) for w in (main, cool)]
    assert np.allclose(part, (0.0490, 0.0598), atol=5e-4) and abs(0.88 * part[0] + 0.12 * part[1] - 0.0503) < 5e-4, part
    for s, (n, size) in rows.items():
        view, plain = F.view_passes(main[s + "+reason"], cool[s + "+reason"], n, **F.REASON_RUN), F.view_passes(main[s], cool[s], size, **F.REASON_RUN)
        assert view + plain < 16 + 1e-9, (s, view, plain)


# ---------- the draw weights: AgiBot's one-arm episodes, common tasks (OPI_V2_AGIBOT_STATIC_WEIGHT, OPI_V2_TASK_TEMP) ----------
def two_arm_episode(n, moving=(True, True), text=TEXT, source="agibot", **kw):
    """n rows of a two-arm robot; an arm that does not move keeps its pose and its open jaw."""
    s, t = np.zeros((n, 14)), np.arange(n)
    for a, on in enumerate(moving):
        s[:, 7 * a: 7 * a + 7] = [30, 10, 40, 20, 5, -10, 100]
        if on:
            s[:, 7 * a: 7 * a + 3] += np.outer(t, [1.0, -0.8, 0.5])
            s[:, 7 * a + 6] = np.where(t < n // 2, 90, 10)
    src = SOURCES[source]
    return episode(n, s, np.r_[s[1:], s[-1:]], text=text, robot=src.embodiment, fps=float(src.fps), step=src.step, **kw)


# yam_abc: 30 episodes of one task, 6 of another, 2 of a third and 1 of a fourth; agibot: 3 of 13 episodes use both arms
YAM_TASKS = ["put the screwdriver in the bin"] * 30 + ["fold the towel"] * 6 + ["water the plant"] * 2 + ["tie the ribbon"]
AGIBOT_ARMS = [(True, True)] * 3 + [(True, False)] * 4 + [(False, True)] * 6


def weight_store() -> Path:
    root = Path(tempfile.mkdtemp(prefix="opi-weights-"))
    make_store(root, "yam_abc", [two_arm_episode(24, text=t, source="yam_abc") for t in YAM_TASKS])
    make_store(root, "agibot", [two_arm_episode(24 + 2 * k, m, text=f"move thing {k}") for k, m in enumerate(AGIBOT_ARMS)]
               + [two_arm_episode(30, (True, False), split="val"), two_arm_episode(30, split="val")])
    return root


def weight_mix(root, split="train", args=None, **env):
    """(build_mix over the two stores, what it printed)."""
    import v2_frames as F
    out = io.StringIO()
    with clean_env(OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="off", OPI_V2_SOURCES="agibot,yam_abc", OPI_V2_MIX="yam_abc=0.6,agibot=0.4", **env), redirect_stdout(out):
        return F.build_mix(split, args, root=root, bridge=False), out.getvalue()


def drawn(mix, name) -> np.ndarray:
    """How many slots each row of a source has."""
    k = mix.names.index(name)
    return np.bincount([mix.locate(i)[1] for i in range(int(mix.offsets[k]), int(mix.offsets[k + 1]))], minlength=len(mix.sets[k]))


def test_draw_weights_off():
    """Without the options, and with them at 1, the mix is f843010's: the hash a checkpoint keeps, every slot's row and
    partner; its negatives' texts and its cool-down too."""
    import hashlib
    root = weight_store()
    a, said = weight_mix(root)
    b, _ = weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT="1", OPI_V2_TASK_TEMP="1.0", OPI_V2_TASK_MAX_RATIO="2")
    assert "draw weights" not in said and not a.row_weights and not a.first
    for m in (a, b):
        h = hashlib.sha256()
        for x in (m, m.cooldown()):
            h.update(np.array([(*x.locate(i), x.partner(i)) for i in range(len(x))], np.int64).tobytes())
            h.update(repr([x.other_instruction(i, i) for i in range(0, len(x), 7)]).encode())
        assert (m.contents()["hash"], h.hexdigest()[:16]) == GOLDEN, (m.contents()["hash"], h.hexdigest()[:16])
    for name, value in (("AGIBOT_STATIC_WEIGHT", "0"), ("AGIBOT_STATIC_WEIGHT", "2"), ("TASK_TEMP", "1.5"), ("TASK_TEMP", "fractal=-1"),
                        ("TASK_MAX_RATIO", "0.5"), ("ROW_PASSES", "-1")):
        try:
            with clean_env(**{f"OPI_V2_{name}": value}):
                LoadOptions.from_env()
        except ValueError as e:
            assert name in str(e)
        else:
            raise AssertionError((name, value))
    try:                                              # a root without stores stops as it did, with an option on too
        weight_mix(Path(tempfile.mkdtemp(prefix="opi-weights-")), OPI_V2_TASK_TEMP="0.5")
    except ValueError as e:
        assert "no weight on any of" in str(e)
    else:
        raise AssertionError("no error")
    for bad, why in (("soar=0.5", "only demonstrations"), ("armnetbench=0.5", "only demonstrations"), ("yam_abc=0.5,droid=0.5", "names droid, whose failures are sources of their own (droid_fail"), ("bridge=0.5", "no packed source"), ("yam_abd=0.5", "no packed source")):
        try:
            weight_mix(root, OPI_V2_TASK_TEMP=bad)
        except ValueError as e:
            assert why in str(e), (bad, e)
        else:
            raise AssertionError(bad)


GOLDEN = ("9a73efa5886ad708", "74607363773fa90f")          # test_draw_weights_off on f843010's code


def test_agibot_static_arm():
    """OPI_V2_AGIBOT_STATIC_WEIGHT: the episodes that use both arms are found from the arms' motion and get exactly the share
    of AgiBot's draws the weight gives; every row of the others is still drawn, at the reduced weight; TD partners are the
    true ones; the sources' shares, yam_abc and the validation split stay as they were."""
    root = weight_store()
    a, _ = weight_mix(root)
    for x in (0.25, 1 / 3):
        m, said = weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT=str(x), OPI_V2_ROW_PASSES="0")
        s = m.sets[m.names.index("agibot")]
        both = np.array([AGIBOT_ARMS[e] == (True, True) for e in s.f.ep])
        assert s.f.static_arm() == {e: v != (True, True) for e, v in enumerate(AGIBOT_ARMS)}
        got, was = drawn(m.cooldown(), "agibot"), both.mean()
        assert abs(got[both].sum() / got.sum() - was / (was + x * (1 - was))) < 0.01, (x, got[both].sum() / got.sum())
        got = drawn(m, "agibot")
        assert abs(got[both].sum() / got.sum() - was / (was + x * (1 - was))) < 0.01, (x, got[both].sum() / got.sum())
        assert got.min() >= 1 and abs(got[~both].mean() / got[both].mean() - x) < 0.02 and not m.subsampled
        assert all(abs(m.share[n] - a.share[n]) < 0.002 for n in a.names) and "yam_abc" not in m.row_weights
        assert "agibot: a row counts" in said and "episodes that use both arms are 23.1% of the episodes" in said, said
        n = 0
        for mix in (m, m.cooldown()):
            for i in range(0, mix.span, 3):           # past the pool too: rows by their own number
                (k, r), p = mix.locate(i), mix.partner(i)
                f = mix.sets[k].f
                assert (p >= 0) == (f.frame[r] + 4 < f.row_len[r])
                if p >= 0:
                    assert mix.locate(p) == (k, r + 4) and f.ep[r] == f.ep[r + 4]
                    n += 1
        assert n > 500
    v, _ = weight_mix(root, "val", OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_ROW_PASSES="0")
    assert not v.row_weights and v.contents() == weight_mix(root, "val")[0].contents() and v.pass_report(750_000, 256, 0.12) == []
    small, said = weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT="0.25")       # a few hundred rows: far above 10 passes as it is
    assert not small.row_weights and small.contents()["hash"] == a.contents()["hash"] and "agibot: every row alike" in said
    assert "draw_options" not in a.contents()


def test_arm_use():
    """When an arm counts as used: its hand goes somewhere, however slowly, its jaw really opens or closes, or it holds something, moving or
    not; not for a drift, a sway, a move under 12 cm or 60 degrees with an open jaw, a jaw change under 1.2 s, a bad reading or a sensor that
    wavers, and the episode's length does not matter.
    The left arm always works here; what the right one does, for either arm."""
    import v2_frames as F

    def rest(n, jaw=100.0):
        return np.tile([30.0, 10, 40, 20, 5, -10, jaw], (n, 1))

    def path(x, slot=0, **kw):                         # the hand follows x along one slot
        s = rest(len(x), **kw)
        s[:, slot] += x
        return s

    def bump(n, cm, rows, deg=0.0):                    # out for some rows, and back
        s = rest(n)
        s[n // 2: n // 2 + rows, 0] += cm
        s[n // 2: n // 2 + rows, 4] += deg
        return s

    def work(n, seconds, start, cm=5.0):               # cm a row (0.2 s), there and back
        k = np.arange(int(5 * seconds))
        x = np.zeros(n)
        x[start: start + len(k)] = cm * np.minimum(k, k[::-1])
        return path(x)

    def jaw(n, *stretches):                            # (from row, rows, by how much)
        s = rest(n)
        for a, k, by in stretches:
            s[a: a + k, 6] += by
        return s
    N = (10, 20, 40, 75, 300, 500)
    t = lambda n: np.arange(n) / 5
    noise = lambda n, a: np.random.default_rng(n).uniform(-a, a, n)
    no = [(f"0.6 cm twitch, {n} rows", bump(n, 0.6, 1)) for n in N] + [(f"10 cm and 50 degrees for half a second, {n} rows", bump(n, 10, 3, 50)) for n in N]
    no += [(f"1.2 cm out, back after {k / 5:g} s, {n} rows", bump(n, 1.2, k)) for n in N[1:] for k in (4, 5, 10)]          # the review's case
    no += [("1.2 cm and it stays", path(1.2 * (t(n) > 1))) for n in (10, 75)] + [("two shifts of 1.2 cm", path(1.2 * (t(75) > 3) + 1.2 * (t(75) > 9)))]
    no += [(f"sways 0.6 cm each way in {p} s", path(0.6 * np.sin(2 * np.pi * t(75) / p))) for p in (2, 3)]
    no += [(f"wavers by 3 mm, {n} rows", path(noise(n, 0.3)) + np.c_[np.zeros(n), noise(n + 1, 0.3)[:n], noise(n + 2, 0.3)[:n], np.zeros((n, 4))]) for n in (40, 500)]
    no += [("a pose reading jumps", bump(75, 30, 1, 60)), ("the first reading jumps", path(30.0 * (np.arange(75) == 0))), ("the last reading jumps", path(30.0 * (np.arange(75) == 74)))]
    no += [(f"{k} bad jaw readings apart, {n} rows", jaw(n, *((5 + 9 * i, 1, -40) for i in range(k)))) for n in (40, 75, 300) for k in (1, 2, 3)]
    no += [("two bad jaw readings in a row", jaw(75, (30, 2, -90))), ("the open jaw gives a little", jaw(75, (20, 30, -15)))]
    no += [("lifts at 0.3 cm/s for 20 s", path(0.3 * t(100))), ("turns at 1.5 degrees/s for 20 s", path(1.5 * t(100), 3)), ("5 cm each way in 4 s", path(5 * np.sin(2 * np.pi * t(75) / 4)))]
    no += [("goes 11.9 cm", path(11.9 * (t(75) > 5))), ("turns 59 degrees", path(59.0 * (t(75) > 5), 3)), ("the jaw closes for 1 s", jaw(75, (30, 5, -40)))]
    no += [("a thick thing for just under half of it", jaw(75, (0, 37, -22))), ("rests, jaw at 80", rest(75, 80.0))]
    pole = rest(300)                                   # pitch 90 degrees: roll and yaw run together, the hand itself is at rest
    pole[:, 4], pole[:, 3], pole[:, 5] = 90, 3.0 * np.arange(300), 3.0 * np.arange(300)
    no += [("at rest, pitch 90", pole), ("rests, jaw open", rest(75))]
    no += [("moves 10 cm, jaw open", path(np.clip(t(75), 0, 10))), ("moves 10 cm, jaw at 85", path(np.clip(t(75), 0, 10), jaw=85.0))]
    no += [(f"{'first second third'.split()[i]} angle {d} degrees off", path(1.0 * d * (np.arange(75) == i), slot)) for i in range(3) for d in (25, 75) for slot in (3, 4, 5)]
    yes = [(f"lifts at {v} cm/s for 20 s", path(v * t(100))) for v in (0.95, 1.05)] + [("turns at 3.9 degrees/s for 20 s", path(3.9 * t(100), 3))]
    yes += [("14 cm in 0.6 s, and it stays", path(np.clip(np.arange(75) - 30, 0, 3) * 14 / 3)), ("7 cm each way in 4 s", path(7 * np.sin(2 * np.pi * t(75) / 4)))]
    yes += [("goes 12.1 cm", path(12.1 * (t(75) > 5))), ("turns 61 degrees", path(61.0 * (t(75) > 5), 3))]
    yes += [("4 s of 60, late", work(300, 4, 270)), ("8 s of 100, late", work(500, 8, 450)), ("3 s of 8", work(40, 3, 10)), ("3 s of 15", work(75, 3, 50))]
    yes += [(f"works all along, {n} rows", work(n, n / 5, 0)) for n in (10, 20, 75, 500)]
    yes += [(f"the jaw closes for 1.2 s, {n} rows", jaw(n, (30, 6, -40))) for n in (75, 300)] + [("the jaw closes at the end", jaw(75, (69, 6, -95)))]
    slow = lambda n, by: by * np.arange(n) / (n - 1) * 1.3                                  # the first and last rows count less
    yes += [(f"holds and shifts 2.5 cm, jaw at {g}, {n} rows", path(slow(n, 2.5), jaw=g)) for g in (0.0, 3.0, 40.0, 70.0) for n in N]
    yes += [("holds and turns 12 degrees, jaw at 3", path(slow(75, 12), 4, jaw=3.0)), ("closes in 0.4 s, then holds", jaw(75, (2, 73, -95)))]
    yes += [("closes on a thick thing and holds", jaw(75, (20, 55, -23))), ("holds a thick thing for just over half of it", jaw(75, (0, 38, -22)))]
    # still hands with a jaw that is not open: on the real store all 45 looked at held something
    yes += [(f"holds still, jaw at {g}, {n} rows", rest(n, g)) for g in (0, 5, 40, 60, 79) for n in N]
    yes += [("holds still, jaw at 5, two readings open", rest(75, 5.0) + np.c_[np.zeros((75, 6)), 95.0 * np.isin(np.arange(75), (40, 41))])]
    yes += [("holds still, jaw at 5, wavers by 3 mm", path(noise(500, 0.3), jaw=5.0)), ("holds still, jaw at 5, the first reading off", rest(75, 5.0) + np.c_[np.zeros((75, 6)), 95.0 * (np.arange(75) == 0)])]
    cases, eps = [(name, right, on) for part, on in ((no, False), (yes, True)) for name, right in part], []
    for k, (_, right, _) in enumerate(cases):
        left = work(len(right), len(right) / 5, 0)
        s = np.c_[left, right] if k % 2 else np.c_[right, left]
        eps.append(episode(len(s), s, np.r_[s[1:], s[-1:]], robot=SOURCES["agibot"].embodiment, fps=float(SOURCES["agibot"].fps), step=SOURCES["agibot"].step))
    root = Path(tempfile.mkdtemp(prefix="opi-arms-"))
    make_store(root, "agibot", eps)
    with clean_env(OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="off"):
        f = F.V2Frames("agibot", "train", root=root)
    got, use, parts = f.static_arm(), f.arm_use(), f.arm_parts()
    wrong = [(cases[e][0], use[e].round(2).tolist()) for e in f.ep_start if got[e] == cases[e][2]]
    assert len(got) == len(cases) and not wrong, wrong
    assert all(use[e][1 - e % 2] >= 1 for e in f.ep_start), use       # the arm that works
    # what the log counts apart: used for the held jaw alone, closed all the way or on something thick
    for e, (name, _, _) in enumerate(cases):
        p = parts[e][e % 2]
        assert (p[2] >= 1 and p[:2].max() < 1) == ("hold" in name), (name, p)
        assert (p[3] < F.ARM_SHUT) == ("jaw at 0" in name or "jaw at 3" in name or "jaw at 5" in name or "then holds" in name), (name, p)
        assert p[4] == 80, p
    # a robot whose open jaws read 79 (left) and 110 (right): the line goes with them
    by = np.array([0.79, 1.1])
    for e in eps:
        e["state"][:, [6, 13]] *= by
    root = Path(tempfile.mkdtemp(prefix="opi-arms-"))
    make_store(root, "agibot", eps)
    with clean_env(OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="off"):
        f = F.V2Frames("agibot", "train", root=root)
    parts, got = f.arm_parts(), f.static_arm()
    assert np.allclose(parts[:, :, 4], 100 * by - F.ARM_LESS), parts[0]
    for e, (name, _, on) in enumerate(cases):
        if "jaw open" in name or "jaw at 3" in name or "jaw at 0" in name:
            assert got[e] != on, (name, parts[e])


def test_arm_use_log():
    """The start-up line names the episodes to look at on video, with the arm that decides, its rule, score and jaw: nearest the line (many
    with one score do not fill it, equal ones in no order, the same each time), any one-arm ones, and those that a jaw that is not open alone
    makes two-arm. It counts the still arms' jaws in tens."""
    import v2_frames as F
    eps = [two_arm_episode(24, m) for m in [(True, True)] * 3 + [(True, False)] * 6]
    eps[0]["state"][:, 0:7] = [30, 10, 40, 20, 5, -10, 100]                                 # its left arm goes 14.7 cm: less than the right one's held jaw
    eps[0]["state"][:, 0] += 0.7 * np.arange(24)
    eps[0]["state"][:, 7:13], eps[0]["state"][:, 13] = eps[0]["state"][:1, 7:13], 45
    eps[0]["state"][:, 7] += np.arange(24) / 8
    for jaw, by in ((0.0, 3.0), (45.0, 3.0), (45.0, 0.0), (5.0, 0.0), (79.0, 0.0)):         # the last three hold still
        e = two_arm_episode(24, (True, False), text=f"job {jaw} {by}")
        e["state"][:, 13] = jaw
        e["state"][:, 7] += by * np.arange(24) / 23
        eps.append(e)
    root = Path(tempfile.mkdtemp(prefix="opi-arms-"))
    make_store(root, "yam_abc", [two_arm_episode(24, source="yam_abc")])
    make_store(root, "agibot", eps)
    m, said = weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_ROW_PASSES="0")
    assert "episodes that use both arms are 57.1% of the episodes" in said, said
    assert "both only by a jaw that is not open: 42.9% of the episodes (14.3% closed all the way)" in said, said
    assert "a jaw is open from 70 up (left) and 80 up (right)" in said, said      # the left one opens to 90
    assert "counted in tens from 0 (closed) to 100: left 0 0 0 0 0 0 0 0 0 0, right 2 0 0 0 3 0 0 1 0 6;" in said, said

    def named(text, kind):
        return {int(e): (a, r, float(x), int(g)) for e, a, r, x, g in re.findall(r"(\d+) \((\w) (\w+) ([\d.]+), (\d+)\)", text.split(f"; {kind}: ")[-1].split(";")[0])}
    assert set(named(said, "one arm, any")) == set(range(3, 9)), said
    assert named(said, "both only by a jaw that is not open") == {e: ("R", "hold", 2.0, g) for e, g in ((0, 45), (9, 0), (10, 45), (11, 45), (12, 5), (13, 79))}, said
    assert named(said, "both, nearest the line")[0][:2] == ("L", "reach"), said
    w = m.row_weights["agibot"][::24]
    assert np.allclose(w / w[0], [1] * 3 + [0.25] * 6 + [1] * 5)
    # 60 episodes with a jaw change of exactly 1.2 s (score 1), then 40 that go 9 to 18 cm, all of one task
    eps = [two_arm_episode(24, (True, False)) for _ in range(100)]
    for k, e in enumerate(eps):
        if k < 60:
            e["state"][10: 16, 13] = 40
        else:
            e["state"][:, 7] += (9 + 9 * (k - 60) / 39) * np.arange(24) / 21
    root = Path(tempfile.mkdtemp(prefix="opi-arms-"))
    make_store(root, "yam_abc", [two_arm_episode(24, source="yam_abc")])
    make_store(root, "agibot", eps)
    said = [weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_ROW_PASSES="0")[1] for _ in range(2)]
    assert said[0] == said[1]
    both = named(said[0], "both, nearest the line")
    assert len(both) == 10 and all(x >= 1 and a == "R" for a, _, x, _ in both.values()), both
    assert [e for e in both if e < 60] != list(range(sum(e < 60 for e in both))), both
    one = named(said[0], "one arm, nearest the line")
    assert len(one) == 10 and all(r == "reach" and 0.75 < x < 1 for _, r, x, _ in one.values()), one
    for k, e in enumerate(eps):                        # with several tasks, one score of one rule comes once
        e["text"] = f"move thing {k}"
    make_store(root, "agibot", eps)
    both = named(weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_ROW_PASSES="0")[1], "both, nearest the line")
    assert len(both) == 10 and sorted(r for _, r, _, _ in both.values()) == ["jaw"] + ["reach"] * 9, both


def test_agibot_weight_warning():
    """An OPI_V2_AGIBOT_STATIC_WEIGHT under 0.5 gets a warning with the real store's numbers; 0.5, 1 and unset do not, nor does the validation
    split. The numbers fit the weights, and the default is off."""
    import v2_frames as F
    root = weight_store()
    for w, low in (("0.25", True), ("0.49", True), ("0.5", False), ("1", False), (None, False)):
        env = dict(OPI_V2_ROW_PASSES="0") | ({"OPI_V2_AGIBOT_STATIC_WEIGHT": w} if w else {})
        said = weight_mix(root, **env)[1]
        assert ("WARNING OPI_V2_AGIBOT_STATIC_WEIGHT" in said) == low, (w, said)
        assert not low or all(x in said for x in (f"STATIC_WEIGHT={w} is low", "36.2% of the episodes use both arms", "1 gives 41.3%, 0.5 gives 58.5%, 0.25 gives 73.8%")), said
        assert "WARNING OPI_V2_AGIBOT_STATIC_WEIGHT" not in weight_mix(root, "val", **env)[1]
    for w, p in F.AGIBOT_BOTH.items():
        assert abs(100 * 41.3 / (41.3 + 58.7 * w) - p) < 0.06, (w, p)
    with clean_env():
        assert LoadOptions.from_env().agibot_static_weight == LoadOptions().agibot_static_weight == 1


def test_task_balance():
    """OPI_V2_TASK_TEMP: the common task's share falls and the rare ones' rises, by the rows to the power; no row above
    OPI_V2_TASK_MAX_RATIO times the average nor above OPI_V2_ROW_PASSES; every episode is still drawn; a labelled episode is not
    raised; the negatives' texts come as often as the true draws'."""
    import types
    import pyarrow as pa
    import pyarrow.parquet as pq
    import v2_frames as F
    from collections import Counter
    root = weight_store()
    tasks = list(dict.fromkeys(YAM_TASKS))
    rows = np.array([YAM_TASKS.count(t) * 24 for t in tasks], float)

    def share(m):
        s = m.sets[m.names.index("yam_abc")]
        n = drawn(m, "yam_abc")
        assert n.min() >= 1
        by = Counter()
        for r, k in enumerate(n):
            by[s.f.task[int(s.f.ep[r])]] += int(k)
        return np.array([by[t] for t in tasks]) / n.sum()
    m, said = weight_mix(root, OPI_V2_TASK_TEMP="0.7", OPI_V2_ROW_PASSES="0")
    assert np.allclose(share(m), rows ** 0.7 / (rows ** 0.7).sum(), atol=0.005) and list(m.row_weights) == ["yam_abc"] and "yam_abc: a row counts" in said
    even, _ = weight_mix(root, OPI_V2_TASK_TEMP="yam_abc=0", OPI_V2_ROW_PASSES="0")       # each task a quarter, but for the limit of 3
    x = share(even) / (rows / rows.sum())
    assert np.allclose(x[2:], 3, atol=0.03) and x.max() < 3.03, x
    assert abs(share(even)[0] - share(even)[1]) < 0.005            # what the rare ones could not take, the others share
    s = m.sets[m.names.index("yam_abc")]
    passes = F.view_passes(0.6, 0.6, len(s), **F.REASON_RUN)
    near, _ = weight_mix(root, OPI_V2_TASK_TEMP="0", OPI_V2_ROW_PASSES=str(1.5 * passes))
    assert abs(near.row_weights["yam_abc"].max() - 1.5) < 1e-3
    # train.py's lines: the passes of its own run, and a warning when that is longer than the one the limit was made for
    assert near.row_passes == 1.5 * passes and even.row_passes == 0
    numbers = lambda x: np.array([float(x.split(s)[1].split()[0]) for s in ("an average row ", "the most drawn ")])
    line, = near.pass_report(**F.REASON_RUN)
    assert np.allclose(numbers(line), [passes, 1.5 * passes], rtol=2e-3) and "WARNING" not in line, line
    line, = near.pass_report(1_500_000, 256, 0.12)
    assert np.allclose(numbers(line), [2 * passes, 3 * passes], rtol=2e-3) and "WARNING above the limit" in line, line
    assert "WARNING" not in even.pass_report(1_500_000, 256, 0.12)[0] and m.pass_report(4, 8, 0.0)
    # a wrong instruction's text is as likely as a true draw's (wrong_text.py): here for a row of the rarest task
    k = even.names.index("yam_abc")
    i, true = int(even.offsets[k]) + int(even.first[k][-2]), share(even)[:3]
    assert even.sets[k].f.task[38] == tasks[3] and even.locate(i) == (k, len(s) - 1)
    said = Counter(even.other_instruction(i, d) for d in range(6000))
    assert np.allclose([said[t] / 6000 for t in tasks[:3]], true / true.sum(), atol=0.025), said
    # reasoning labels on the rarest task's episode: its view repeats it, so its plain rows stay at the average
    lab = root / "labels" / "yam_abc" / "label-off"
    lab.mkdir(parents=True)
    row = dict(episode_index=38, frame=0, is_task=True, memory_in=None, effort="low", think="x", subtask="x", memory_out="m", motion="stay",
               latest_subtask="x", instruction=tasks[3])
    pq.write_table(pa.Table.from_pylist([row]), lab / "reasoning.parquet")
    from unittest import mock
    import reason_ends
    with mock.patch.object(reason_ends, "NO_REASONING", {}), mock.patch.object(reason_ends, "NEW_ONLY", ()), mock.patch.dict(F.REASON_MIX, yam_abc=0.153), mock.patch.dict(F.REASON_ROBOT, yam_abc="yam"):      # as if switched on, and its labels had passed
        r, said_r = weight_mix(root, args=types.SimpleNamespace(reasoning=1), OPI_V2_TASK_TEMP="0", OPI_V2_ROW_PASSES="0", OPI_V2_REASON_PASSES="0",
                          OPI_V2_REASON_DIR=str(root / "labels"))
        w = r.row_weights["yam_abc"]
        assert "yam_abc+reason" in r.names and "yam_abc+reason" not in r.row_weights and w[-1] <= 1 and w[-30] > 2.9, w[-30:]
        # the passes it prints are those of the plain rows: the view's draws are not among them (reason_table has them)
        s, cool = r.sources["yam_abc"], r.cooldown()
        plain = F.view_passes(r.share["yam_abc"], cool.share["yam_abc"], len(s), **F.REASON_RUN)
        both = F.view_passes(r.share["yam_abc"] + r.share["yam_abc+reason"], cool.share["yam_abc"] + cool.share["yam_abc+reason"], len(s), **F.REASON_RUN)
        most = float(said_r.split(" plain passes (its reasoning view comes on top")[0].split()[-1])
        assert abs(most / (plain * w.max()) - 1) < 2e-3 and both > 1.1 * plain, (said_r, plain, both)
        assert np.allclose(numbers(r.pass_report(**F.REASON_RUN)[0]), [plain, plain * w.max()], rtol=2e-3)
        one = r.names.index("yam_abc+reason")
        assert r.locate(int(r.offsets[one])) == (one, 0) and r.sets[one].partner(0) == 4


def test_hydra_and_fmb_give_no_reasoning():
    """The final audit (20261228-0354) found 56% and 33% of their steps wrong. With their label files on the disk, no draw of either has a reasoning text, in the main
    mix and the cool-down, with the shares as DEFAULT_MIX has them; every draw is what it is without the files, and the labels' wrong episodes still leave."""
    import types
    from unittest import mock
    import pyarrow as pa
    import pyarrow.parquet as pq
    import v2_frames as F
    reason_ends, root = F._reason_ends(), Path(tempfile.mkdtemp(prefix="opi-audit7-"))
    out, names = ("hydra", "fmb"), ("hydra", "fmb", "molmoact_household")
    assert set(out) <= set(reason_ends.NO_REASONING) and not set(out) & (set(F.REASON_MIX) | set(F.REASON_ROBOT))
    assert F.DEFAULT_MIX["hydra"] > 0 < F.DEFAULT_MIX["fmb"] and not any(x.endswith(F.REASON_SUFFIX) and x.split("+")[0] in out for x in F.with_reasoning(F.DEFAULT_MIX, [*F.REASON_MIX, *out]))
    for n in names:
        make_store(root, n, [eef_episode(24) for _ in range(3)])
        lab = root / "labels" / n / "label-off"
        lab.mkdir(parents=True)
        rows = [dict(r, instruction_matches_video=e != 2) for e in range(3) for r in reason_rows({e: 24})]
        pq.write_table(pa.Table.from_pylist(rows), lab / "reasoning.parquet")

    def mix(reasoning, labels="labels"):
        with clean_env(OPI_V2_FILTER="off", OPI_V2_TRIM="0", OPI_V2_IDLE="off", OPI_V2_SOURCES=",".join(names), OPI_V2_REASON_PASSES="0", OPI_V2_REASON_DIR=str(root / labels)), redirect_stdout(io.StringIO()):
            m = F.build_mix("train", types.SimpleNamespace(reasoning=reasoning), root=root, bridge=False)
            return m, m.cooldown()
    whole = sum(F.DEFAULT_MIX[n] for n in names)
    for m, table in zip(mix(1), (F.DEFAULT_MIX, F.COOLDOWN_MIX)):
        assert set(m.names) == {*names, "molmoact_household+reason"} and not m.no_labels
        seen = {n: 0 for n in m.names}
        for i in range(len(m)):
            n = m.names[m.locate(i)[0]]
            seen[n] += 1
            assert (m.get(i)["reason"] is not None) == n.endswith("+reason"), n
        assert all(seen.values())
        for n in out:
            assert abs(seen[n] / len(m) - table[n] / sum(table[x] for x in names)) < 0.02, (n, seen, whole)
    m, plain = mix(1)[0], mix(0)[0]
    for n in out:                                                       # their samples are those of a run without reasoning
        a, b = m.sets[m.names.index(n)], plain.sets[plain.names.index(n)]
        assert len(a) == len(b) > 0 and set(np.unique(a.f.ep).tolist()) == {0, 1}
        for i in range(len(a)):
            x, y = a.get(i), b.get(i)
            assert np.array_equal(x["actions"], y["actions"]) and x["value"] == y["value"] and x["instruction"] == y["instruction"] and a.partner(i) == b.partner(i)
    with mock.patch.dict(reason_ends.NO_REASONING, clear=True):         # the files do hold reasoning: only the list keeps it out
        assert {x + "+reason" for x in names} <= set(mix_names(mix, F))


def mix_names(mix, F) -> list[str]:
    """The sources of a mix whose shares are made anew, as in a run that starts with another NO_REASONING."""
    was = {k: F.__dict__.pop(k) for k in ("REASON_MIX", "REASON_ROBOT") if k in F.__dict__}
    try:
        return mix(1)[0].names
    finally:
        F.__dict__.update(was)


def test_draw_weights_math():
    """levelled(): mean 1 and no group above its cap, on random groups, against a search for the factor. A pool too small for
    every row keeps true partners; FrameSkip's kept rows and --turn-boost's keep the weights."""
    import v2_frames as F
    g = np.random.default_rng(0)
    for _ in range(300):
        k = int(g.integers(1, 40))
        raw, cap, n = g.lognormal(0, 2, k), 1 + g.exponential(1, k) * (g.random(k) < 0.8), g.integers(1, 500, k)
        if g.random() < 0.3:
            cap[g.random(k) < 0.5] = np.inf
        w = F.levelled(raw, cap, n)
        assert (w <= cap * (1 + 1e-9)).all() and (w > 0).all() and abs((w * n).sum() / n.sum() - 1) < 1e-9, (raw, cap, n)
        lo, hi = 0.0, 1e12
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (np.minimum(raw * mid, cap) * n).sum() < n.sum() else (lo, mid)
        assert np.allclose(w, np.minimum(raw * hi, cap), rtol=1e-6)
    root = weight_store()
    m, _ = weight_mix(root, OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_TASK_TEMP="0", OPI_V2_ROW_PASSES="0")
    assert list(m.row_weights) == ["agibot", "yam_abc"] or list(m.row_weights) == ["yam_abc", "agibot"]
    small = F.V2Mix(m.sources, m.table, max_pool=700, row_weights=m.row_weights)
    assert set(small.subsampled) == {"agibot", "yam_abc"}
    for i in range(small.span):
        (k, r), p = small.locate(i), small.partner(i)
        assert p < 0 or small.locate(p) == (k, r + 4)
    for mix in (m, small):
        for s in mix.sets:
            s.importance_map = lambda ratio, mode, n=len(s): (np.minimum(np.arange(n) // 5 * 5 + 5, n - 1), dict(pruned=True))
        snap, _ = mix.frame_importance(0.2)
        for i in range(len(mix)):
            k, r = mix.locate(i)
            assert mix.locate(int(snap[i])) == (k, min(r // 5 * 5 + 5, len(mix.sets[k]) - 1))
    # --fi-draw uniform goes by rank over the whole source (the real map): refused with weights, as before without
    import frame_importance as FI
    plain, _ = weight_mix(root)
    for mix in (m, small, m.cooldown(), plain):
        for s in mix.sets:                             # AgiBot's episodes keep unequal shares of their rows
            s.importance_map = lambda ratio, mode, s=s: (getattr(FI, dict(uniform="uniform_map", snap="snap_forward")[mode])(
                *([] if mode == "uniform" else [s.f.ep]), s.f.frame % (2 + s.f.ep % 5) == 0), dict(pruned=True))
        try:
            mix.frame_importance(0.2, "uniform")
        except ValueError as e:
            assert mix is not plain and "--fi-draw uniform would undo the draw weights of" in str(e) and "agibot" in str(e)
        else:
            assert mix is plain
    k, both = m.names.index("agibot"), lambda x: np.array([AGIBOT_ARMS[x.f.ep[r]] == (True, True) for r in range(len(x))])
    snap, _ = m.frame_importance(0.2, "snap")
    a, b = int(m.offsets[k]), int(m.offsets[k + 1])
    was, now = (np.mean([both(m.sets[k])[m.locate(int(i))[1]] for i in at]) for at in (range(a, b), snap[a:b]))
    assert abs(was - now) < 1e-9 and was > 0.4, (was, now)
    # --turn-boost picks among the turning rows by their weight
    k = m.names.index("agibot")
    turn = F.TurnDraws(m, 3.0, 45.0, 0)
    assert all(len(t) == 0 for t in turn.turning)
    was, F.large_turns = F.large_turns, lambda f, rows, deg=45.0, block=0: np.asarray(rows) % 6 == 0
    try:
        turn = F.TurnDraws(m, 3.0, 45.0, 0)
    finally:
        F.large_turns = was
    w = m.row_weights["agibot"]
    s = w[::6].sum() / w.sum()
    assert abs(turn.p[k] - 2 * s / (1 + 2 * s)) < 1e-6
    i = int(m.offsets[k]) + 1
    got = np.array([m.locate(turn(i, d))[1] for d in range(20_000) if turn(i, d) != i])
    seen = np.bincount(got, minlength=len(w)) / len(got)
    assert (seen[np.arange(len(w)) % 6 != 0] == 0).all() and np.abs(seen[::6] - w[::6] / w[::6].sum()).max() < 0.01
    # and multiplies them after OPI_V2_ROW_PASSES was applied: train.py's line counts it, and stops above the limit
    m.row_passes, was, F.large_turns = 0.0, F.large_turns, lambda f, rows, deg=45.0, block=0: np.asarray(rows) % 6 == 0
    try:
        said = {n: x for n, x in zip(m.row_weights, m.pass_report(1000, 256, 0.12, 3.0))}
        x = F.view_passes(m.share["agibot"], m.cooldown().share["agibot"], len(w), 1000, 256, 0.12)
        hit = np.bincount([m.locate(turn(int(m.offsets[k]) + j, d))[1] for d in range(400) for j in range(0, int(m.n[k]), 3)], minlength=len(w))
        top = 3 * w[::6].max() / (1 + 2 * s)
        assert f"an average row {x:.1f} plain passes, the most drawn {x * top:.1f} (no limit)" in said["agibot"], (said, x, top)
        peak = hit[::6][w[::6] > 0.99 * w[::6].max()].mean() / hit.mean()          # the draws themselves
        assert abs(peak / top - 1) < 0.05, (peak, top)
        m.row_passes = 1.2 * x * float(w.max())        # fine without the boost, too low with it
        only = F.V2Mix(m.sources, m.table, row_weights={"agibot": w})
        only.row_passes = m.row_passes
        assert "WARNING" not in only.pass_report(1000, 256, 0.12)[0]
        try:
            only.pass_report(1000, 256, 0.12, 3.0)
        except SystemExit as e:
            assert "--turn-boost 3 takes rows of agibot above OPI_V2_ROW_PASSES" in str(e)
        else:
            raise AssertionError("not refused")
        # a run that is too long without the boost gets the warning it gets without it; a boost that changes nothing is not blamed
        line, = only.pass_report(3000, 256, 0.12, 1.1)
        assert line.endswith("WARNING above the limit, without --turn-boost too"), line
        assert only.pass_report(3000, 256, 0.12)[0].endswith("WARNING above the limit")
        F.large_turns = lambda f, rows, deg=45.0, block=0: np.zeros(len(rows), bool)
        assert "WARNING" not in only.pass_report(1000, 256, 0.12, 3.0)[0] and "without --turn-boost too" in only.pass_report(3000, 256, 0.12, 3.0)[0]
    finally:
        F.large_turns = was


def test_draw_weights_cache():
    """Either option gives another mix: another cache file, and another mix_used hash, on which a resume stops. The
    weights come back from the cache file as they were made."""
    import types
    import mix_cache as MC
    import v2_frames as F
    root = weight_store()
    a = types.SimpleNamespace(data_root=str(root))
    hashes, names = {}, {}
    for key, env in dict(off={}, arm=dict(OPI_V2_AGIBOT_STATIC_WEIGHT="0.25"), arm2=dict(OPI_V2_AGIBOT_STATIC_WEIGHT="0.33"), task=dict(OPI_V2_TASK_TEMP="0.7"),
                         task2=dict(OPI_V2_TASK_TEMP="0.5"), ratio=dict(OPI_V2_TASK_TEMP="0.7", OPI_V2_TASK_MAX_RATIO="1.2")).items():
        m, _ = weight_mix(root, OPI_V2_ROW_PASSES="0", **env)
        hashes[key] = m.contents()["hash"]
        assert m.contents().get("draw_options") == (None if key == "off" else dict(OPI_V2_AGIBOT_STATIC_WEIGHT="1", OPI_V2_TASK_TEMP="1", OPI_V2_TASK_MAX_RATIO="3", OPI_V2_ROW_PASSES="0") | env)
        with clean_env(**env):
            names[key] = MC.fingerprint("train", a, root)
    assert len(set(hashes.values())) == len(set(names.values())) == 6, (hashes, names)
    turned = F.V2Mix(m.sources, m.table, row_weights={n: w[::-1].copy() for n, w in m.row_weights.items()})       # as many slots, other rows
    assert turned.n.tolist() == m.n.tolist() and turned.contents()["hash"] != m.contents()["hash"]
    p = root / "one.mix"
    MC.save(p, m, {})
    got, _ = MC.load(p, {})
    assert got.contents() == m.contents() and got.row_passes == m.row_passes and [got.locate(i) for i in range(0, got.span, 5)] == [m.locate(i) for i in range(0, m.span, 5)]
    assert [got.partner(i) for i in range(0, got.span, 5)] == [m.partner(i) for i in range(0, m.span, 5)]

def test_draw_weights_modal():
    """modal/v2_gates.py: any loader option set in the shell, or in the container by something else, that LOADER does not pass on is refused
    by refuse_lost; view() asks before it clears the OPI_V2_ variables, and the import does not (halt and status must work; which commands ask:
    02-base-vla/test_v2_train_modal.py). Every variable the loader and train.py read is covered."""
    import ast
    src = ast.parse((HERE.parent / "02-base-vla" / "modal" / "v2_gates.py").read_text())
    ns = {}
    keep = [x for x in src.body if isinstance(x, ast.Assign) and x.targets[0].id in ("LOADER", "NOT_LOADER") or isinstance(x, ast.FunctionDef) and x.name in ("lost", "refuse_lost")]
    exec(compile(ast.Module(keep, []), "v2_gates", "exec"), ns)
    read = set()
    for p in (HERE / "load_options.py", HERE / "v2_frames.py", HERE.parent / "02-base-vla" / "train.py"):
        read |= set(re.findall(r"OPI_V2_[A-Z0-9_]*[A-Z0-9]", p.read_text()))
    assert len(keep) == 4 and read >= {*LoadOptions().draw_options(), "OPI_V2_MIX", "OPI_V2_STATE_DROPOUT", "OPI_V2_SO100_SCALE", "OPI_V2_SO100_CALIB"}
    assert read & set(ns["NOT_LOADER"]) == {"OPI_V2_MIX_CACHE"}, read & set(ns["NOT_LOADER"])
    assert "refuse_lost(os.environ)" not in [ast.unparse(x) for x in src.body]
    view = [ast.unparse(x) for x in next(x for x in src.body if isinstance(x, ast.FunctionDef) and x.name == "view").body]
    assert view.index("refuse_lost(os.environ)") < next(i for i, x in enumerate(view) if "startswith('OPI_V2_')" in x)
    ns["refuse_lost"](dict(ns["LOADER"], PATH="x", OPI_V2_MIX_CACHE="y", OPI_V2_TASK_TEMP=""))
    for k in sorted(read - {"OPI_V2_MIX_CACHE"}):
        for loader in ({}, {k: "0.5"}):
            ns["LOADER"] = loader
            try:
                ns["refuse_lost"]({k: "0.7"})
            except SystemExit as e:
                assert f"{k}=0.7: a Modal job would not get this" in str(e)
            else:
                raise AssertionError((k, loader))
        ns["refuse_lost"]({k: "0.5"})                  # LOADER has the same
    from types import SimpleNamespace
    # reasoning on DROID and yam_abc is switched on from the shell: into LOADER, and with the image into the containers, which read this file too
    keep = [x for x in src.body if isinstance(x, ast.Assign) and x.targets[0].id in ("LOADER", "REASONS") or isinstance(x, ast.Expr) and ast.unparse(x) == "LOADER.update(REASONS)"]
    for env in ({}, dict(OPI_V2_DROID_REASONING="1"), dict(OPI_V2_DROID_REASONING="pick"), dict(OPI_V2_SO100_V3_REASONING="1"), dict(OPI_V2_YAM_REASONING="1", OPI_V2_DROID_REASONING="0")):
        ns = dict(os=SimpleNamespace(environ=dict(env, OPI_V2_TASK_TEMP="")))
        exec(compile(ast.Module(keep, []), "v2_gates", "exec"), ns)
        assert len(keep) == 3 and {k: v for k, v in ns["LOADER"].items() if "REASONING" in k} == env
    assert "if REASONS:\n        img = img.env(REASONS)" in ast.unparse(src)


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
