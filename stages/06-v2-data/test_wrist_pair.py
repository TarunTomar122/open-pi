# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Tests of the two-arm stores' wrist views (wrist_pair.py, v2_frames.py), on small synthetic stores; no real data needed.

  uv run stages/06-v2-data/test_wrist_pair.py              # every test
  uv run stages/06-v2-data/test_wrist_pair.py -k fallback  # names holding "fallback"

  split         a stitched picture cut in two gives the two views, each 256 wide
  pair          the loader reads wrist_left/ and wrist_right/: the stored pictures, unchanged, with a colour draw each
  fallback      an old stitched wrist/ is cut in two, and every place that reads it says so
  mixed         a repack under way: shard by shard the pair if both sides are whole, else the old picture
  blind         a dead camera, in a pair and in a stitched picture, costs its own view only
  repack        a packed store with an old wrist/ gets its pair; data/, frames/ and wrist/ stay byte for byte; the check
                against the old pictures passes, and fails on swapped sides; lost rows are refused
  confirm       a right side that is wrong in one way each (the left view again, one row late, wrong in some episodes or
                in part of one, missing, blank) is refused, also where the two sides' common median looks fine
  killed        a job that dies between packing and confirming, or while confirming, leaves nothing that counts
  complete      with meta/wrist_pair.json a shard that lost a file is an error; without it, a shard with neither a pair nor
                an old picture is a loud warning
  workers       the YAM, RoboColosseum and Human-1M workers give full pictures from the videos
  modal_jobs    the Modal packers, run here on a packed store: only the wrist videos are fetched, only the pair is written
  sources       every two-camera packer's source is in sources.TWO_WRISTS, and no other
  dead_half     a stitched picture's dead half is not counted by outline (--balance-ranks)
  hide          OPI_V2_HIDE_STITCHED_WRISTS: a row with an old stitched picture has no wrist view, everything else stays
  mix           the banner and the shares of a mix; train.py's check refuses stitched draws unless they are allowed; the
                cache's name changes with the pair
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_yam as T  # noqa: E402
import wrist_pair as WP  # noqa: E402
import yam as Y  # noqa: E402
from load_options import LoadOptions  # noqa: E402
from sources import SOURCES, TWO_WRISTS  # noqa: E402
from test_v2_fixes import eef_episode, jpeg, make_store, make_wrist  # noqa: E402

LEFT, RIGHT = "wrist_left_image", "wrist_right_image"


def view(e, r, side):
    """A picture unlike any other: coarse blocks by episode, row and side."""
    base = np.random.default_rng((e, r, side)).integers(30, 226, (16, 16, 3), dtype=np.uint8)
    return np.kron(base, np.ones((16, 16, 1), np.uint8))


def to_jpeg(im):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(im).save(b, "JPEG", quality=95, subsampling=0)
    return b.getvalue()


def stitched(left, right):
    from PIL import Image
    half = lambda im: np.asarray(Image.fromarray(im).resize((128, 256), Image.Resampling.BICUBIC))
    return np.concatenate([half(left), half(right)], 1)


def decode(blob):
    from v2_frames import _decode_jpeg
    return _decode_jpeg(blob)


def two_arm_store(eps=2, n=20, source="yam_abc", shards=1):
    """A packed YAM store of 256 x 256 frames; shards 2: every second episode in shard 1."""
    big = [jpeg(100, 20, r, 256) for r in range(n)]
    root = T.yam_store([T.yam_episode(*T.walk(n, i), frames=big) for i in range(eps)], source)
    d = root / source
    (d / "reports").mkdir(exist_ok=True)
    if shards == 2:
        shutil.copy(d / "frames" / "shard-0000.tar", d / "frames" / "shard-0001.tar")
        t = pq.read_table(d / "data" / "shard-0000.parquet")
        odd = pc.equal(pc.bit_wise_and(t["episode"], pa.scalar(1, pa.int32())), 1)
        pq.write_table(t.filter(odd), d / "data" / "shard-0001.parquet")
        pq.write_table(t.filter(pc.invert(odd)), d / "data" / "shard-0000.parquet")
        e = pq.read_table(d / "meta" / "episodes.parquet")
        k = e.column_names.index("shard")
        pq.write_table(e.set_column(k, "shard", pa.array([x % 2 for x in e["episode"].to_pylist()], e["shard"].type)),
                       d / "meta" / "episodes.parquet")
    return root, d


def add_pair(d, eps, n=20, shard=0, **kw):
    for side, folder in enumerate(WP.DIRS.values()):
        make_wrist(d, {(e, r): to_jpeg(view(e, r, side)) for e in eps for r in range(n)}, shard=shard, folder=folder, **kw)


def add_stitched(d, eps, n=20, shard=0, dead=None, **kw):
    pic = lambda e, r, s: np.zeros((256, 256, 3), np.uint8) + 2 if (e, s) == dead else view(e, r, s)
    make_wrist(d, {(e, r): to_jpeg(stitched(pic(e, r, 0), pic(e, r, 1))) for e in eps for r in range(n)}, shard=shard, **kw)
    (d / "meta" / "wrist.json").write_text(json.dumps(dict(layout="left arm's wrist view in the left half, right arm's in the right half")))


def frames_and_text(root, source="yam_abc", **kw):
    from v2_frames import V2Frames
    b = io.StringIO()
    with redirect_stdout(b):
        f = V2Frames(source, "train", root=root, options=LoadOptions(), **kw)
    return f, b.getvalue()


def source_of(f, **kw):
    from v2_frames import V2Source
    b = io.StringIO()
    with redirect_stdout(b):
        s = V2Source(f, wrist=True, **kw)
    return s, b.getvalue()


def corr(a, b):
    return float(np.corrcoef(a.astype(np.float32).ravel(), b.astype(np.float32).ravel())[0, 1])


def test_split():
    a, b = view(0, 0, 0), view(0, 0, 1)
    left, right = WP.split_stitched(stitched(a, b))
    assert left.shape == right.shape == (256, 256, 3) and left.dtype == np.uint8
    assert corr(left, a) > 0.97 and corr(right, b) > 0.97 and abs(corr(left, b)) < 0.2 and abs(corr(right, a)) < 0.2
    fine = np.zeros((256, 256, 3), np.uint8)
    fine[:, ::2] = 255                                    # a column on, a column off: what 128 columns cannot hold
    half = WP.split_stitched(stitched(fine, fine))[0]
    assert np.abs(np.diff(half[128, 20:236, 0].astype(int))).mean() < 60, "detail that was not stored came back"
    for bad in (np.zeros((256, 128, 3), np.uint8), np.zeros((255, 255, 3), np.uint8)):
        try:
            WP.split_stitched(bad)
            raise RuntimeError("took a picture that is not stitched")
        except ValueError:
            pass


class Aug:
    """A batches.ImageAug stand-in that adds a number of its seed and the draw, and no crop."""
    scale, ratio = (0.8, 1.0), (0.9, 1.1)

    def __init__(self, seed=11):
        self.seed = seed

    def __call__(self, x, draw):
        return np.clip(np.asarray(x).astype(int) + self.seed % 97 + draw, 0, 255).astype(np.uint8)


def test_pair():
    root, d = two_arm_store()
    add_pair(d, (0, 1), order_seed=3)
    f, text = frames_and_text(root)
    s, said = source_of(f)
    assert "WARNING" not in text + said and f.stitched is None and f.stitched_rows == 0 and f.stitched_share() == 0
    assert f.wrist_keys == (LEFT, RIGHT) and f.wrist_share() == f.wrist_share(both=True) == 1.0
    for i in (0, 7, 25, 39):
        x, e, r = s.get(i), i // 20, i % 20
        assert x["has_wrist"] and "wrist_image" not in x
        for side, key in enumerate((LEFT, RIGHT)):         # the stored JPEG's own pixels: nothing resized or cut
            assert np.array_equal(x[key], decode(to_jpeg(view(e, r, side)))), (i, key)
        assert s.outline(i)["n_wrist"] == 2
    a = source_of(f, augment=Aug())[0]
    x = a.get(3, draw=5)
    seeds = [g.seed for g in a.wrist_augment.values()]
    assert len(set(seeds)) == 2 and 11 not in seeds and all(g.scale == g.ratio == (1.0, 1.0) for g in a.wrist_augment.values())
    for side, (key, seed) in enumerate(zip((LEFT, RIGHT), seeds)):
        assert np.array_equal(x[key], Aug(seed)(decode(to_jpeg(view(0, 3, side))), 5))
    # without the wrist camera nothing is read or said
    from v2_frames import V2Source
    assert not {LEFT, RIGHT, "has_wrist"} & set(V2Source(f).get(0)) and V2Source(f).outline(0)["n_wrist"] == 0


def test_fallback():
    root, d = two_arm_store()
    add_stitched(d, (0, 1))
    f, _ = frames_and_text(root)
    s, said = source_of(f)
    assert "WARNING 40 of 40 rows (1 shards)" in said and "old stitched picture" in said, said
    assert f.stitched_rows == 40 and f.stitched_share() == 1.0 and f.stitched_shards == [0]
    x = s.get(7)
    assert x["has_wrist"] and "wrist_image" not in x and x[LEFT].shape == x[RIGHT].shape == (256, 256, 3)
    assert corr(x[LEFT], view(0, 7, 0)) > 0.95 and corr(x[RIGHT], view(0, 7, 1)) > 0.95 and abs(corr(x[LEFT], x[RIGHT])) < 0.2
    # a one-arm store's wrist/ is never cut
    one = make_store(Path(tempfile.mkdtemp(prefix="opi-one-")), "droid", [eef_episode(20)])
    make_wrist(one / "droid", {(0, r): to_jpeg(view(0, r, 0)) for r in range(20)})
    g, _ = frames_and_text(one, "droid")
    y = g.wrist_images(4)
    assert list(y) == ["wrist_image"] and np.array_equal(y["wrist_image"], decode(to_jpeg(view(0, 4, 0)))) and not g.stitched_rows
    # a two-arm store whose wrist/ is described as something else is refused, not cut
    (d / "meta" / "wrist.json").write_text(json.dumps(dict(layout="one view")))
    try:
        frames_and_text(root)
        raise AssertionError("cut a picture that is not stitched")
    except RuntimeError as e:
        assert "side by side" in str(e)


def test_mixed():
    root, d = two_arm_store(eps=4, shards=2)
    add_stitched(d, (0, 2), shard=0)
    add_stitched(d, (1, 3), shard=1)
    add_pair(d, (1, 3), shard=1)
    f, _ = frames_and_text(root)
    s, said = source_of(f)
    assert f.stitched_shards == [0] and f.stitched_rows == 40 and f.stitched_share() == 0.5 and "40 of 80 rows" in said
    for i in range(0, 80, 9):
        e, r = i // 20, i % 20
        x = s.get(i)
        exact = [np.array_equal(x[k], decode(to_jpeg(view(e, r, side)))) for side, k in enumerate((LEFT, RIGHT))]
        assert exact == [bool(e % 2)] * 2, (e, exact)
        assert all(corr(x[k], view(e, r, side)) > 0.95 for side, k in enumerate((LEFT, RIGHT)))
    # one side alone, or a table without its tar, is no pair: the shard falls back
    for gone in ("wrist_right/shard-0001.parquet", "wrist_left/shard-0001.tar"):
        keep = (d / gone).read_bytes()
        (d / gone).unlink()
        assert frames_and_text(root)[0].stitched_shards == [0, 1], gone
        (d / gone).write_bytes(keep)
    # shard 0 done as well: nothing is stitched any more, and the old folder can go
    add_pair(d, (0, 2), shard=0)
    shutil.rmtree(d / "wrist")
    f, _ = frames_and_text(root)
    assert not f.stitched_shards and f.wrist_share(both=True) == 1.0 and "WARNING" not in source_of(f)[1]
    # neither pair nor picture for a shard: no view, and has_wrist says so
    for x in WP.DIRS.values():
        (d / x / "shard-0000.parquet").unlink()
    f, _ = frames_and_text(root)
    s, said = source_of(f)
    assert f.wrist_share() == 0.5 and s.get(0)["has_wrist"] is False
    assert f.wristless_shards == [0] and "WARNING 40 of 80 rows (1 shards, e.g. [0]) have NO WRIST VIEW" in said, said


def test_blind():
    # in a pair each camera has its own std: episode 0's right one is dead
    root, d = two_arm_store()
    add_pair(d, (0, 1))
    make_wrist(d, {(e, r): to_jpeg(view(e, r, 1)) for e in (0, 1) for r in range(20)}, std={(0, r): 2.0 for r in range(20)}, folder="wrist_right")
    f, _ = frames_and_text(root)
    s, _ = source_of(f)
    x = s.get(3)
    assert x["has_wrist"] and LEFT in x and RIGHT not in x and s.outline(3)["n_wrist"] == 1 and s.outline(23)["n_wrist"] == 2
    assert f.wrist_share() == 1.0 and f.wrist_share(both=True) == 0.5
    # in a stitched picture the whole one's std hides it: the half is measured when it is cut
    root, d = two_arm_store()
    add_stitched(d, (0, 1), dead=(0, 0))
    s, _ = source_of(frames_and_text(root)[0])
    x, y = s.get(3), s.get(23)
    assert x["has_wrist"] and LEFT not in x and corr(x[RIGHT], view(0, 3, 1)) > 0.95 and {LEFT, RIGHT} <= set(y)


def digest(d, *folders):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for x in folders for p in sorted((d / x).iterdir())}


def test_repack():
    root, d = two_arm_store()
    raw, units = T.wrist_videos()
    # the old sidecar, as the old packer made it from the same videos
    items = {}
    for u in units:
        _, got, cuts, why = Y.wrist_episode(("yam_abc", u, list(range(20)), list(range(0, 115, 6))))
        assert not why
        for a, b in zip(got["left"], got["right"]):
            items[(u["episode"], a[0])] = to_jpeg(stitched(decode(a[1]), decode(b[1])))
    # the store's own native frames, so that rows and pictures agree
    t = pq.read_table(d / "data" / "shard-0000.parquet")
    k = t.column_names.index("frame")
    pq.write_table(t.set_column(k, "frame", pa.array([6 * r for r in t["row"].to_pylist()], pa.int32())), d / "data" / "shard-0000.parquet")
    make_wrist(d, items)
    w = pq.read_table(d / "wrist" / "shard-0000.parquet").sort_by([("episode", "ascending"), ("row", "ascending")])
    pq.write_table(w, d / "wrist" / "shard-0000.parquet")
    (d / "reports" / "wrist-shard-0000.json").write_text("{}")            # the old packer's mark does not count
    before = digest(d, "data", "frames", "wrist")
    assert not WP.done(d, 0)
    rep = Y.pack_wrist_shard("yam_abc", d, 0, units, 1)
    assert WP.done(d, 0) and rep["with_both"] == 40 and digest(d, "data", "frames", "wrist") == before
    m = os.stat(d / "wrist_left" / "shard-0000.tar").st_mtime_ns
    assert Y.pack_wrist_shard("yam_abc", d, 0, units, 1) == rep and os.stat(d / "wrist_left" / "shard-0000.tar").st_mtime_ns == m
    assert rep["against_stitched"] == WP.confirm(d, 0) and not list(d.glob("wrist_*/*.part"))
    for c in rep["against_stitched"].values():
        assert c["episodes"] == 2 and c["rows"] == 12 and c["bad_rows"] == 0 and c["psnr_min"] > 30 and c["psnr_median"] > c["other_side"] + 10, c
    w = Y.wrist_info("yam_abc", d)
    assert w["rows_with_both"] == 40 and w["against_stitched"]["left"] == rep["against_stitched"]["left"]["lowest_episode"]
    (d / "meta" / "wrist_pair.json").unlink()
    # a pair that was never held against the old pictures does not finish a store
    WP.report_path(d, 0).write_text(json.dumps(dict(rep, against_stitched={})))
    try:
        Y.wrist_info("yam_abc", d)
        raise AssertionError("an unconfirmed shard finished the store")
    except ValueError as e:
        assert "never held against" in str(e) and not (d / "meta" / "wrist_pair.json").exists()
    # swapped sides show in the comparison
    os.rename(d / "wrist_left", d / "t"), os.rename(d / "wrist_right", d / "wrist_left"), os.rename(d / "t", d / "wrist_right")
    assert all(x["same"] < x["other"] - 10 for x in WP.compare(d, 0))
    try:                                                                  # and stop the job: the shard is not done any more
        WP.confirm(d, 0)
        raise AssertionError("swapped sides were taken")
    except ValueError as e:
        assert "matches the other side" in str(e) and not WP.done(d, 0) and not WP.ready(d, 0)
    Y.pack_wrist_shard("yam_abc", d, 0, units, 1)
    assert WP.confirm(d, 0)["left"]["rows"] == 12 and WP.done(d, 0)
    # rows that had a view and have none now are refused
    for x in WP.DIRS.values():
        p = d / x / "shard-0000.parquet"
        t = pq.read_table(p).to_pylist()
        for r in t[:3]:
            r.update(wrist_offset=-1, wrist_size=0)
        pq.write_table(pa.Table.from_pylist(t, schema=pq.read_schema(p)), p)
    try:
        WP.check(d, [0])
        raise RuntimeError("lost rows passed")
    except ValueError as e:
        assert "3 rows had a stitched wrist view" in str(e)
    try:
        WP.pack_shard("droid", d, 0, units, 1, Y.wrist_episode)
        raise RuntimeError("packed a pair for a one-arm store")
    except ValueError:
        pass


def slow(e, r, side):
    """A scene that moves a little from row to row: the next row matches at over 30 dB, as in a slow real video."""
    y, x = np.mgrid[:256, :256].astype(np.float32)
    z = 128 + 60 * np.sin((x + 1.5 * r) / 17 + 2 * e + 3 * side) * np.cos((y + r) / 23 + e - side) + 30 * np.sin((x - y) / 40 + side)
    return np.repeat(z[:, :, None], 3, 2).clip(0, 255).astype(np.uint8)


def confirm_store(right=None, left=None, eps=4, n=20, dead=None, **kw):
    """A store whose old pictures show slow() and whose pair shows left(e, r) and right(e, r) (default: the right ones; None:
    no view), rows in the data's order. dead: (episode, side) that is dark in the old pictures."""
    root, d = two_arm_store(eps=eps, n=n)
    true = lambda s: lambda e, r: slow(e, r, s)
    dark = np.zeros((256, 256, 3), np.uint8) + 2
    pics = {s: f or true(k) for k, (s, f) in enumerate((("left", left), ("right", right)))}
    keys = [(e, r) for e in range(eps) for r in range(n)]
    old = {(e, r): to_jpeg(stitched(*(dark if (e, s) == dead else slow(e, r, s) for s in (0, 1)))) for e, r in keys}
    new = {s: {k: None if f(*k) is None else to_jpeg(f(*k)) for k in keys} for s, f in pics.items()}
    std = {s: {k: float(decode(v).std()) for k, v in x.items() if v} for s, x in new.items()}
    make_wrist(d, old)
    for s in WP.SIDES:
        make_wrist(d, new[s], std=std[s], folder=WP.DIRS[s])
    for f in ("wrist", *WP.DIRS.values()):
        p = d / f / "shard-0000.parquet"
        pq.write_table(pq.read_table(p).sort_by([("episode", "ascending"), ("row", "ascending")]), p)
    WP.report_path(d, 0).write_text("{}")
    return d


def test_confirm():
    got = WP.confirm(confirm_store(), 0)
    assert all(x["episodes"] == 4 and x["rows"] == 24 and x["bad_rows"] == 0 and x["psnr_min"] > 36 for x in got.values()), got
    dark = np.zeros((256, 256, 3), np.uint8) + 2
    R = lambda e, r: slow(e, r, 1)
    late = lambda e, r: slow(e, max(r - 1, 0), 1)
    cases = dict(                                             # what the right side shows, what the message says, fine by the old rule?
        copy=(lambda e, r: slow(e, r, 0), "matches the other side", None),
        late=(late, "shifted in time", True),
        early=(lambda e, r: slow(e, r + 1, 1), "shifted in time", True),
        one_episode_late=(lambda e, r: late(e, r) if e == 2 else R(e, r), "episode 2, right: matches the row before or after better", True),
        half_the_episodes=(lambda e, r: R((e + 1) % 4 if e % 2 else e, r), "episode 1, right: matches its stitched half", True),
        one_episode=(lambda e, r: R(0, r) if e == 3 else R(e, r), "episode 3, right", True),
        end_of_an_episode=(lambda e, r: R(0, r) if e == 3 and r >= 13 else R(e, r), "episode 3, right: 2 of 6 rows do not match", True),
        missing=(lambda e, r: None, "right camera has no picture that is not blank", True),
        missing_in_one=(lambda e, r: None if e == 1 else R(e, r), "episode 1, right: no view on 6 rows", True),
        missing_in_part=(lambda e, r: None if e == 1 and r == 10 else R(e, r), "episode 1, right: no view on 1 rows", True),
        blank=(lambda e, r: dark, "right camera has no picture that is not blank", None),
        blank_in_one=(lambda e, r: dark if e == 1 else R(e, r), "episode 1, right", True))
    for name, (right, says, old_rule) in cases.items():
        d = confirm_store(right)
        if old_rule:                                          # both sides' rows in one median: what hid these before
            every = [a for x in WP.compare(d, 0) for a in x["each"]]
            assert np.median(every) > WP.MATCH_DB, (name, np.median(every))
        try:
            WP.confirm(d, 0)
        except ValueError as e:
            assert says in str(e), (name, str(e))
        else:
            raise AssertionError(f"{name}: a wrong right side was taken")
        assert not WP.done(d, 0) and not WP.ready(d, 0) and not list(d.glob("wrist_*t/shard*")), name      # taken away, wrist/ stays
        assert (d / "wrist" / "shard-0000.tar").exists()
    try:                                                      # the left side is judged in the same way
        WP.confirm(confirm_store(left=lambda e, r: slow(e, max(r - 1, 0), 0)), 0)
        raise AssertionError("a late left side was taken")
    except ValueError as e:
        assert "left: matches the row before" in str(e) and "right:" not in str(e)
    # a camera that is dead in the old picture too is what was recorded; a whole dead shard needs a person's word
    got = WP.confirm(confirm_store(lambda e, r: dark if e == 1 else R(e, r), dead=(1, 1)), 0)
    assert got["right"]["rows"] == 18 and got["left"]["rows"] == 24, got
    d = confirm_store(lambda e, r: dark, eps=1, dead=(0, 1))
    keep, WP.DEAD_CAMERAS = WP.DEAD_CAMERAS, frozenset({("yam_abc", 0, "right")})
    try:
        assert WP.confirm(d, 0)["right"]["rows"] == 0
    finally:
        WP.DEAD_CAMERAS = keep
    try:
        WP.confirm(d, 0)
        raise AssertionError("a dead camera was taken without a word")
    except ValueError as e:
        assert "DEAD_CAMERAS" in str(e)
    # one bad row in a shard is let through, as a broken video frame would be; a store without old pictures is checked alone
    got = WP.confirm(confirm_store(lambda e, r: R(3, 0) if (e, r) == (1, 0) else R(e, r)), 0)
    assert got["right"]["bad_rows"] == 1 and got["left"]["bad_rows"] == 0, got
    d = confirm_store()
    shutil.rmtree(d / "wrist")
    assert WP.confirm(d, 0) == {}


def test_killed():
    from unittest import mock
    root, d = two_arm_store()
    raw, units = T.wrist_videos()

    class Killed(BaseException):
        pass
    real = WP.confirm
    for when in ("before", "after"):
        def dies(*a, **k):
            if when == "after":
                real(*a, **k)
            raise Killed
        with mock.patch.object(WP, "confirm", dies):
            try:
                Y.pack_wrist_shard("yam_abc", d, 0, units, 1)
                raise AssertionError("not killed")
            except Killed:
                pass
        assert list(d.glob("wrist_left/*.part")) and not WP.done(d, 0) and not WP.ready(d, 0), when
        assert frames_and_text(root)[0].wristless_shards == [0]               # the loader does not read it either
        try:
            Y.wrist_info("yam_abc", d)
            raise AssertionError("an unconfirmed shard finished the store")
        except ValueError as e:
            assert "no wrist pair yet" in str(e)
    Y.pack_wrist_shard("yam_abc", d, 0, units, 1)                             # the next run packs it again
    assert WP.done(d, 0) and not list(d.glob("wrist_*/*.part")) and frames_and_text(root)[0].wrist_share(both=True) == 1.0


def test_complete():
    root, d = two_arm_store(eps=4, shards=2)
    add_pair(d, (0, 2), shard=0)
    add_pair(d, (1, 3), shard=1)
    add_stitched(d, (1, 3), shard=1)                                          # an old picture does not make up for a lost file
    (d / "meta" / "wrist_pair.json").write_text("{}")
    assert frames_and_text(root)[0].wrist_share(both=True) == 1.0
    for gone in ("wrist_right/shard-0001.tar", "wrist_left/shard-0001.parquet"):
        keep = (d / gone).read_bytes()
        (d / gone).unlink()
        try:
            frames_and_text(root)
            raise AssertionError(f"{gone} was missed by nobody")
        except RuntimeError as e:
            assert gone in str(e) and "1 of 2" in str(e), e
        (d / "meta" / "wrist_pair.json").rename(d / "meta" / "x")             # a repack under way: the old picture, said aloud
        f, _ = frames_and_text(root)
        assert f.stitched_shards == [1] and not f.wristless_shards
        (d / "wrist").rename(d / "w")                                         # and with neither, no view, said aloud
        f, _ = frames_and_text(root)
        said = source_of(f)[1]
        assert f.wristless_shards == [1] and f.wrist_share() == 0.5 and "NO WRIST VIEW" in said and "40 of 80 rows" in said, said
        (d / "w").rename(d / "wrist"), (d / "meta" / "x").rename(d / "meta" / "wrist_pair.json"), (d / gone).write_bytes(keep)
    assert "WARNING" not in source_of(frames_and_text(root)[0])[1]


def test_dead_half():
    root, d = two_arm_store(eps=3)
    add_stitched(d, (0, 1, 2), dead=(1, 0))
    s, _ = source_of(frames_and_text(root)[0])
    assert s.f.stitched_dead.tolist() == [[False, False], [True, False], [False, False]]
    for i in range(0, 60, 7):
        assert s.outline(i)["n_wrist"] == len(s.f.wrist_images(i)) == (1 if i // 20 == 1 else 2), i
    # a pair knows it from its own table, and nothing is probed
    add_pair(d, (0, 1, 2))
    f, _ = frames_and_text(root)
    assert source_of(f)[0].outline(25)["n_wrist"] == 2 and f.stitched_dead is None


def test_modal_jobs():
    """The four Modal packers on a packed store that has only the old wrist/, with a stand-in for the modal package and for
    the download: each fetches the wrist videos and nothing else, writes the pair and leaves every packed file as it is; a
    second run does nothing; their last step writes meta/wrist_pair.json and no other file of the store."""
    import importlib
    import types
    from unittest import mock
    keep = lambda *a, **k: a[0] if len(a) == 1 and not k and isinstance(a[0], types.FunctionType) else lambda f: f
    stub = mock.MagicMock()
    stub.App.return_value = types.SimpleNamespace(function=keep, local_entrypoint=keep)
    stub.is_local.return_value = False
    with mock.patch.dict(sys.modules, modal=stub):
        mods = {n: importlib.import_module(f"{n}_modal") for n in ("yam", "bimanual", "paired", "human1m")}
    for name, m in dict(yam_molmoact=mods["yam"], fineart=mods["bimanual"], robocolosseum_yam=mods["paired"], human1m_studio=mods["human1m"]).items():
        raw, units = T.wrist_videos()
        for u in units:
            u.update(src_episode=f"ep{u['episode']}", a=0, data="data.parquet", video=("main.mp4", 0.0) if m is mods["paired"] else "main.mp4",
                     videos={s: dict(t0=0.0) for s in ("wrist_left", "wrist_right")})
            (raw / u["src_episode"]).mkdir()
            for side, f in (("wrist_left", "l"), ("wrist_right", "r")):
                shutil.copy(raw / f"{f}.mp4", raw / u["src_episode"] / f"{side}.mkv")
        work = Path(tempfile.mkdtemp(prefix="opi-wp-modal-"))
        d = (work if m is mods["human1m"] else work / name / "stage" / "datasets" / "v2") / name
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(two_arm_store(source="yam_molmoact")[1], d)
        t = pq.read_table(d / "data" / "shard-0000.parquet")
        pq.write_table(t.set_column(t.column_names.index("frame"), "frame", pa.array([6 * r for r in t["row"].to_pylist()], pa.int32())),
                       d / "data" / "shard-0000.parquet")
        items = {}
        for u in units:
            _, new, _, _ = Y.wrist_episode(("yam_molmoact", u, list(range(20)), list(range(0, 115, 6))))
            items.update({(u["episode"], a[0]): to_jpeg(stitched(decode(a[1]), decode(b[1]))) for a, b in zip(new["left"], new["right"])})
        make_wrist(d, items)
        w = pq.read_table(d / "wrist" / "shard-0000.parquet").sort_by([("episode", "ascending"), ("row", "ascending")])
        pq.write_table(w, d / "wrist" / "shard-0000.parquet")
        (d / "meta" / "plan.json").write_text(json.dumps(dict(source=name, shards=[units])))
        (d / "reports" / "wrist-shard-0000.json").write_text("{}")
        (d / "reports" / "shard-0000.json").write_text(json.dumps(dict(
            tar_bytes=(d / "frames" / "shard-0000.tar").stat().st_size, episodes=2, frames=40, kb_per_frame=1.0, bad_episodes=[], short_videos=0)))
        got = []

        def fetch(names, root):
            got.extend(names)
            for n in names:
                (Path(root) / n).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(raw / n, Path(root) / n)
            return str(root)
        tmp = Path(tempfile.mkdtemp(prefix="opi-wp-raw-"))
        patch = dict(WORKERS=1, RAW=str(tmp))
        if m is mods["yam"]:
            (work / name / "wrist_plan.json").write_text(json.dumps({str(u["episode"]): u.pop("wrist") for u in units}))
            (d / "meta" / "plan.json").write_text(json.dumps(dict(source=name, shards=[units])))
            patch.update(WORK=str(work), _fetch=lambda s, names: fetch(names, tmp / s))
            run, last = lambda: m.wrist_shard(name, 0), lambda: m.wrist_finish_remote(name)
            for u in units:
                u["root"] = str(tmp / name)
            (d / "meta" / "plan.json").write_text(json.dumps(dict(source=name, shards=[units])))
        elif m is mods["bimanual"]:
            patch.update(WORK=str(work), _save=lambda s, n, root: fetch([n], root))
            run, last = lambda: m.fineart_shard(0)[0], lambda: m.wrist_finish_remote(name)
        elif m is mods["paired"]:
            patch.update(WORK=str(work), _fetch=lambda repo, rev, names, root: fetch(names, root))
            run, last = lambda: m.shard(name, 0), lambda: m.wrist_finish(name)
        else:
            patch.update(STORES=str(work), _fetch=lambda s, u, k, store: (Path(shutil.copytree(raw, tmp / "local", dirs_exist_ok=True)), {}))
            run, last = lambda: m.wrist_shard(name, 0), lambda: m.wrist_finish_remote(name)
        before = digest(d, "data", "frames", "wrist", "meta")
        with mock.patch.multiple(m, **patch), redirect_stdout(io.StringIO()):
            assert not WP.done(d, 0)
            r = run()
            assert WP.done(d, 0) and not r.get("skipped"), (name, r)
            assert set(got) == (set() if m is mods["human1m"] else {"l.mp4", "r.mp4"}), (name, got)
            for c in WP.confirm(d, 0).values():
                assert c["rows"] == 12 and c["other_side"] < c["psnr_median"] - 5, (name, c)
            assert r["against_stitched"] == WP.confirm(d, 0) if "against_stitched" in r else m is mods["paired"], (name, r)
            assert digest(d, "data", "frames", "wrist", "meta") == before, name
            assert run().get("skipped"), name
            w = last()
        assert w["rows_with_both"] == 40 and w["source"] == name, (name, w)
        (d / "meta" / "wrist_pair.json").unlink()
        assert digest(d, "data", "frames", "wrist", "meta") == before, name


def test_workers():
    import human1m as M
    import paired as P
    raw = Path(tempfile.mkdtemp(prefix="opi-wp-"))
    pic = lambda base, k: np.tile(np.where(np.arange(320) // 2 % 2, base + k, base + k - 30).astype(np.uint8)[None, :, None], (180, 1, 3))   # bars 2 of 320 wide
    for name, base in (("l", 60), ("r", 150)):
        T.write_video(raw / f"{name}.mp4", [pic(base, k) for k in range(61)])
    frames, rows = list(range(0, 61, 6)), list(range(11))
    u = dict(episode=4, root=str(raw), length=61, fps=30.0, wrist=[("l.mp4", 0.0), ("r.mp4", 0.0)])
    (raw / "ep").mkdir()
    for side, f in (("wrist_left", "l"), ("wrist_right", "r")):
        shutil.copy(raw / f"{f}.mp4", raw / "ep" / f"{side}.mkv")
    os.environ["OPI_HUMAN1M_RAW"] = str(raw)
    h = dict(episode=4, src_episode="ep", length=61, a=0, videos={s: dict(t0=0.0) for s in ("wrist_left", "wrist_right")})
    for name, fn, unit in (("yam_molmoact", Y.wrist_episode, u), ("robocolosseum_yam", P.wrist_episode, u), ("human1m_studio", M.wrist_episode, h)):
        e, items, cut, why = fn((name, unit, rows, frames))
        assert e == 4 and not why and set(items) == {"left", "right"}, (name, why)
        for side, base in (("left", 60), ("right", 150)):
            assert [r for r, _, _ in items[side]] == rows
            for r in (0, 5, 10):
                im = decode(items[side][r][1])
                assert im.shape == (256, 256, 3) and abs(im.mean() - (base + 6 * r - 15)) < 5, (name, side, r, im.mean())
                assert im[128].astype(float).std() > 5, "the bars are gone: squeezed on the way"
    gone = dict(u, wrist=[("l.mp4", 0.0), ("no.mp4", 0.0)])
    for name, fn in (("yam_molmoact", Y.wrist_episode), ("yam_abc", Y.wrist_episode), ("robocolosseum_yam", P.wrist_episode)):
        _, items, _, why = fn((name, gone, rows, frames))
        assert set(items) == {"left"} and set(why) == {"right"}, (name, why)
    try:
        P.wrist_frames(dict(u, stats_key="robocolosseum_yam"), frames)
        raise RuntimeError("two cameras went into one picture")
    except ValueError:
        pass


def test_sources():
    import bimanual as B
    import human1m as M
    import paired as P
    import raiden as R
    from v2_frames import wrist_views
    two = {n for keys in (Y.WRIST_KEYS, B.WRIST_KEYS, P.WRIST_KEYS, M.WRISTS, R.WRIST_KEYS) for n, c in keys.items() if len(c) == 2}
    assert two == set(TWO_WRISTS) and two <= set(SOURCES), two ^ set(TWO_WRISTS)
    assert all(SOURCES[n].embodiment in ("yam_bimanual", "aloha_bimanual", "agibot_g1", "r1lite_bimanual", "fr3_bimanual", "human_hands") for n in two)
    assert {n for n, s in SOURCES.items() if s.embodiment in ("yam_bimanual", "aloha_bimanual", "agibot_g1", "r1lite_bimanual", "fr3_bimanual") and not s.view_of} <= two
    sys.path.append(str(HERE.parent / "02-base-vla"))
    text = (HERE.parent / "02-base-vla" / "v2.py").read_text()
    for n in SOURCES:                                      # the model knows every key a loader gives, in the same order
        assert all(f'"{k}"' in text for k in wrist_views(n))
    assert text.index(f'"{LEFT}"') < text.index(f'"{RIGHT}"')
    # a source without a store (view_of) has the cameras of the one it reads
    assert {n for n, s in SOURCES.items() if s.view_of} == {"yam_abc_mistake"} and wrist_views("yam_abc_mistake") == wrist_views("yam_abc") == (LEFT, RIGHT)


def test_hide():
    """OPI_V2_HIDE_STITCHED_WRISTS (train.py --hide-stitched-wrists): off, a stitched row gives its two halves and train.py's
    check refuses the mix; on, it has no wrist view at all, the check passes and says so, and rows with a pair, one-arm
    stores and every other number of a sample stay as they were."""
    import argparse

    import mix_cache as MC
    import v2_frames as F
    root, d = two_arm_store(eps=4, shards=2)
    add_stitched(d, (0, 2), shard=0)
    add_pair(d, (1, 3), shard=1)
    make_store(root, "droid", [eef_episode(20, frames=[jpeg(100, 20, r, 256) for r in range(20)])])
    make_wrist(root / "droid", {(0, r): to_jpeg(view(0, r, 0)) for r in range(20)})

    def load(source, hide):
        b = io.StringIO()
        with redirect_stdout(b):
            f = F.V2Frames(source, "train", root=root, options=LoadOptions(hide_stitched_wrists=hide))
            s = F.V2Source(f, wrist=True)
        return s, b.getvalue()
    (was, said), (now, told) = load("yam_abc", False), load("yam_abc", True)
    assert was.f.stitched_rows == 40 and was.f.stitched_hidden == 0 and "WARNING 40 of 80 rows" in said and was.f.wrist_share(both=True) == 1.0
    assert now.f.stitched_rows == 0 and now.f.stitched_hidden == 40 and "WARNING" not in told and "40 of 80 rows (1 shards)" in told, told
    assert now.f.stitched_share() == 0 and now.f.wrist_share() == now.f.wrist_share(both=True) == 0.5 and now.f.stitched_dead is None
    for i in range(0, 80, 3):
        a, b, old = was.get(i), now.get(i), i // 20 in (0, 2)
        assert a["has_wrist"] and b["has_wrist"] is not old and now.outline(i)["n_wrist"] == (0 if old else 2)
        assert ({LEFT, RIGHT} & set(b)) == (set() if old else {LEFT, RIGHT}) and now.f.has_wrist(i) is not old
        assert a.keys() - b.keys() == ({LEFT, RIGHT} if old else set())
        assert all(np.array_equal(b[k], a[k]) for k in ("image", "past_images", "state", "actions", *(() if old else (LEFT, RIGHT))))
    one = [load("droid", h)[0] for h in (False, True)]
    assert all(np.array_equal(x.get(4)["wrist_image"], decode(to_jpeg(view(0, 4, 0)))) and not x.f.stitched_hidden for x in one)
    # train.py's check, without --allow-stitched-wrists
    mix = lambda a, b: F.V2Mix({"yam_abc": a, "droid": b}, {"yam_abc": 0.5, "droid": 0.5})
    try:
        F.check_stitched({"train": mix(was, one[0])})
        raise AssertionError("a mix with stitched draws was not refused")
    except SystemExit as e:
        assert "25.0% of all draws" in str(e), e
    text = F.check_stitched({"train": mix(now, one[1])})
    assert "no draw comes from an old stitched picture; hidden, so without a wrist view there: yam_abc (--hide" in text, text
    # the variable; a checkpoint's record names it only when it is on; a cached mix of the other kind is not read
    os.environ["OPI_V2_HIDE_STITCHED_WRISTS"] = "1"
    try:
        assert LoadOptions.from_env().hide_stitched_wrists and LoadOptions.from_env().record()["hide_stitched_wrists"] is True
    finally:
        del os.environ["OPI_V2_HIDE_STITCHED_WRISTS"]
    assert not LoadOptions.from_env().hide_stitched_wrists and "hide_stitched_wrists" not in LoadOptions.from_env().record()
    name = lambda **kw: MC.fingerprint("train", argparse.Namespace(data_root=str(root), wrist=1, **kw), root)
    assert name(hide_stitched_wrists=False) != name(hide_stitched_wrists=True)
    # every shard with its pair: nothing to hide, the same as without
    add_pair(d, (0, 2), shard=0)
    s, told = load("yam_abc", True)
    assert not s.f.stitched_hidden and s.f.wrist_share(both=True) == 1.0 and told == load("yam_abc", False)[1]


def test_mix():
    import argparse

    import mix_cache as MC
    import v2_frames as F
    root, d = two_arm_store(eps=4, shards=2)
    add_stitched(d, (0, 2), shard=0)
    add_stitched(d, (1, 3), shard=1)
    make_store(root, "droid", [eef_episode(20, frames=[jpeg(100, 20, r, 256) for r in range(20)])])
    make_wrist(root / "droid", {(0, r): to_jpeg(view(0, r, 0)) for r in range(20)})

    def mix():
        sets = {n: source_of(frames_and_text(root, n)[0])[0] for n in ("yam_abc", "droid")}
        return F.V2Mix(sets, {"yam_abc": 0.25, "droid": 0.75})
    m = mix()
    assert F.stitched_draws(m) == {"yam_abc": (1.0, 0.25)}
    text = F.stitched_report(m, "train")
    assert "25.0% of all draws" in text and "yam_abc: 100.0% of its samples (2 shards)" in text and "wrist_left/ and wrist_right/" in text, text
    assert F.wrist_draw_share(m) == 1.0 and F.wrist_draw_share(m, both=True) == 0.25
    a = argparse.Namespace(data_root=str(root), wrist=1)
    name = lambda: MC.fingerprint("train", a, root)
    first = name()
    assert name() == first
    try:
        F.check_stitched({"train": m, "val": m})
        raise AssertionError("a mix with stitched draws was not refused")
    except SystemExit as e:
        assert "25.0% of all draws" in str(e) and "yam_abc" in str(e) and "--allow-stitched-wrists" in str(e), e
    assert "WARNING --allow-stitched-wrists" in F.check_stitched({"train": m}, allow=True)
    add_pair(d, (0, 2), shard=0)
    second = name()
    assert second != first and F.stitched_draws(mix()) == {"yam_abc": (0.5, 0.125)}
    add_pair(d, (1, 3), shard=1)
    assert name() not in (first, second) and F.stitched_report(mix(), "train") == "" and F.stitched_draws(mix()) == {}
    assert "no draw comes from an old stitched picture" in F.check_stitched({"train": mix()})
    whole = name()                                         # a lost tar changes the name too: a cached mix cannot hide it
    (d / "wrist_left" / "shard-0001.tar").unlink()
    assert name() != whole


if __name__ == "__main__":
    T.main.__globals__.update({k: v for k, v in globals().items() if k.startswith("test_")})
    for k in [k for k in vars(T) if k.startswith("test_") and k not in globals()]:
        delattr(T, k)
    T.main()
