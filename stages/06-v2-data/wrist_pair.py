"""Two wrist cameras, two pictures: the wrist sidecar of the two-arm stores (sources.TWO_WRISTS).

  datasets/v2/<source>/wrist_left/shard-XXXX.{tar,parquet}     the left arm's camera, 256 x 256
  datasets/v2/<source>/wrist_right/shard-XXXX.{tar,parquet}    the right arm's camera, 256 x 256

Each folder is a sidecar as pack_wrist.py writes it: JPEG quality 90, 4:4:4, named <episode:07d>/<row:05d>.jpg; one row
per row of data/shard-XXXX.parquet in the same order (episode, row, wrist_offset, wrist_size, wrist_std; -1, 0 and 0
where that camera has no frame). A camera's picture is resized to 256 x 256 as the main frames are, so both views have
the full 256 columns. Each camera has its own wrist_std, so a dead one is seen and its partner still counts.

Until 26 December these stores had one sidecar, wrist/, with both views in ONE 256 x 256 picture, each squeezed to 128
columns ("stitched"). v2_frames.py still reads it for a shard that has no pair yet (split_stitched: cut in two and
stretched back, the lost columns stay lost) and says so loudly. wrist/ can go once meta/wrist_pair.json is written.

A shard is packed under names ending in .part, which the loader never reads. Only when its pictures are confirmed
(confirm: against the stitched ones, every episode and each side by itself) do both tars and then both Parquet files get
their real names, and reports/wrist-pair-shard-XXXX.json, the mark that the shard is done, comes last of all. A job killed
anywhere before that leaves nothing that counts, so the next run packs and confirms the shard again."""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from sources import IMAGE_SIZE, TWO_WRISTS  # noqa: E402

FORMAT = "open-pi v2 wrist pair 1"
SIDES = ("left", "right")
DIRS = {"left": "wrist_left", "right": "wrist_right"}
COLUMNS = ("episode", "row", "wrist_offset", "wrist_size", "wrist_std")
BLANK_STD = 5.0                      # v2_frames.WRIST_BLANK_STD
# confirm(): a new view squeezed to 128 columns against its stitched half. On 24 real episodes of three stores every one of
# 288 views matched at 36.5 dB or better (median 41), the other side at 8 to 16, the next row at 15 to 42.
MATCH_DB = 30.0                      # the least median match of an episode's side; a row under it is a bad row
SHIFT_DB = 1.0                       # how much better the row before or after may match (a still scene: the same up to noise)
BAD_IN_EPISODE, BAD_IN_SHARD = 0.2, 0.02
DEAD_CAMERAS: frozenset = frozenset()          # (store, shard, side) whose camera a person has seen to be dead throughout
STITCHED_LAYOUT = "half"             # a word of meta/wrist.json's layout in every stitched store


def paths(store: Path, side: str, k: int, part: bool = False) -> tuple[Path, Path]:
    """part: the names a shard has until its pictures are confirmed."""
    d, end = Path(store) / DIRS[side], ".part" if part else ""
    return d / f"shard-{k:04d}.tar{end}", d / f"shard-{k:04d}.parquet{end}"


def report_path(store: Path, k: int) -> Path:
    return Path(store) / "reports" / f"wrist-pair-shard-{k:04d}.json"


def ready(store: Path, k: int) -> bool:
    """Whether the loader reads shard k's pair: both tables and both tars are there."""
    return all(p.exists() for s in SIDES for p in paths(store, s, k))


def finished(store: Path) -> bool:
    """Whether every shard of the store is said to have its pair (info wrote the file after checking them all)."""
    return (Path(store) / "meta" / "wrist_pair.json").exists()


def missing(store: Path, k: int) -> str:
    return f"shard {k} without " + ", ".join(f"{p.parent.name}/{p.name}" for s in SIDES for p in paths(store, s, k) if not p.exists())


def done(store: Path, k: int) -> bool:
    return report_path(store, k).exists() and ready(store, k)


def split_stitched(im: np.ndarray, size: int = IMAGE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """The left and the right view of a stitched picture, each stretched back to size x size. It undoes the shape,
    not the loss: 128 columns stay 128 columns."""
    from PIL import Image
    if im.shape[0] != im.shape[1] or im.shape[1] % 2:
        raise ValueError(f"not a stitched wrist picture: {im.shape}")
    half = im.shape[1] // 2
    return tuple(np.asarray(Image.fromarray(np.ascontiguousarray(x)).resize((size, size), Image.Resampling.BICUBIC))
                 for x in (im[:, :half], im[:, half:]))


def encode(views: dict, rows) -> dict:
    """{side: pictures} -> {side: [(row, jpeg, std)]}, checking that every picture is a full one."""
    from pack_v2 import encode_frames
    out = {}
    for side, imgs in views.items():
        if any(im.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) for im in imgs) or len(imgs) != len(rows):
            raise ValueError(f"{side}: {len(imgs)} pictures of {({im.shape for im in imgs})} for {len(rows)} rows")
        jpegs, std = encode_frames(imgs)
        out[side] = list(zip(rows, jpegs, std))
    return out


def each_side(u: dict, rows, view) -> tuple[dict, dict]:
    """({side: [(row, jpeg, std)]}, {side: why not}) of an episode: view(i) gives camera i's pictures at 256 x 256 (0 the
    left one). One camera at a time, so an episode of minutes never holds both; a broken video costs its own view only."""
    items, why = {}, {}
    for i, side in enumerate(SIDES):
        try:
            items.update(encode({side: view(i)}, rows))
        except Exception as e:                        # noqa: BLE001
            why[side] = f"{type(e).__name__}: {str(e)[:120]}"
    return items, why


def pack_shard(name: str, store: Path, k: int, units: list[dict], workers: int, worker) -> dict:
    """Both sidecars of one data shard, confirmed before they count; data/ and frames/ are only read. units: the plan's units of the shard, each with
    wrist: [(left video, t0), (right video, t0)]. worker: (name, unit, rows, native frames) -> (episode,
    {side: [(row, jpeg, std)]}, [the bars cut, by camera], {side: why it has none})."""
    from common import atomic_write_json, write_parquet
    if name not in TWO_WRISTS:
        raise ValueError(f"{name} is not in sources.TWO_WRISTS: the loader would not look for a pair")
    store, t0 = Path(store), time.time()
    if done(store, k):
        return json.loads(report_path(store, k).read_text())
    d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "frame"])
    ep, row, frame = (d[c].to_numpy() for c in ("episode", "row", "frame"))
    by = {u["episode"]: u for u in units}
    work = [(name, by[int(e)], row[ep == e].tolist(), frame[ep == e].tolist()) for e in np.unique(ep)]
    found, why, cuts = {s: {} for s in SIDES}, {}, {}
    drop(store, k)                                    # what an older try left: nothing of it counts
    tmp = {s: paths(store, s, k, part=True)[0] for s in SIDES}
    for t in tmp.values():
        t.parent.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    tars = {s: tarfile.open(tmp[s], "w", format=tarfile.USTAR_FORMAT) for s in SIDES}
    try:
        for e, items, cut, bad in (pool.map(worker, work) if pool else map(worker, work)):
            if bad:
                why[str(e)] = bad
            c = "/".join(str(x) for x in cut)
            cuts[c] = cuts.get(c, 0) + 1
            for s, got in items.items():
                for r, data, std in got:
                    info = tarfile.TarInfo(f"{e:07d}/{r:05d}.jpg")
                    info.size, info.mtime, info.mode = len(data), 0, 0o444
                    tars[s].addfile(info, io.BytesIO(data))
                    found[s][(e, r)] = (info.name, std)
    finally:
        for t in tars.values():
            t.close()
        if pool:
            pool.shutdown()
    tables = {}
    for s in SIDES:
        with tarfile.open(tmp[s], "r") as tar:
            where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
        get = [found[s].get((int(e), int(r))) for e, r in zip(ep, row)]
        tables[s] = pa.table({"episode": pa.array(ep, pa.int32()), "row": pa.array(row, pa.int32()),
                              "wrist_offset": pa.array([where[g[0]][0] if g else -1 for g in get], pa.int64()),
                              "wrist_size": pa.array([where[g[0]][1] if g else 0 for g in get], pa.int32()),
                              "wrist_std": pa.array([g[1] if g else 0.0 for g in get], pa.float32())})
    for s in SIDES:
        write_parquet(tables[s], paths(store, s, k, part=True)[1])
    old = confirm(store, k, part=True)                # raises when the pictures are not the right ones
    for i in (0, 1):                                  # the tars, then the tables: the loader wants both
        for s in SIDES:
            os.replace(paths(store, s, k, part=True)[i], paths(store, s, k)[i])
    both = sum(1 for key in found["left"] if key in found["right"])
    rep = dict(shard=k, rows=len(d), episodes=len(work), with_both=both, **{f"with_{s}": len(found[s]) for s in SIDES},
               missing_why=why, bars=cuts, tar_bytes=sum(paths(store, s, k)[0].stat().st_size for s in SIDES),
               against_stitched=old, seconds=round(time.time() - t0, 1))
    rep["with_wrist"] = rep["with_left"] + rep["with_right"] - both          # rows with at least one view
    report_path(store, k).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_path(store, k), rep)    # last: marks the shard done
    return rep


def drop(store: Path, k: int):
    """Take shard k's pair away, confirmed or not: its mark first, so that no half of it is ever taken for a whole one."""
    report_path(store, k).unlink(missing_ok=True)
    for part in (False, True):
        for i in (1, 0):
            for s in SIDES:
                paths(store, s, k, part)[i].unlink(missing_ok=True)


def check(store: Path, shards, part: bool = False) -> dict:
    """Both sidecars of every shard fit its data shard: the same rows in the same order, offsets inside the tar. Returns
    {side: rows of a near-blank picture}. With the stitched sidecar still there, also that no row lost its wrist view."""
    blank = dict.fromkeys(SIDES, 0)
    for k in shards:
        d = pq.read_table(Path(store) / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row"])
        any_ = np.zeros(len(d), bool)
        for s in SIDES:
            tar_path, table_path = paths(store, s, k, part)
            w = pq.read_table(table_path)
            off, size = w["wrist_offset"].to_numpy(), w["wrist_size"].to_numpy()
            if not (tuple(w.column_names) == COLUMNS and w["episode"].equals(d["episode"].cast(pa.int32()))
                    and w["row"].equals(d["row"].cast(pa.int32())) and ((off == -1) == (size == 0)).all()
                    and (off + size <= tar_path.stat().st_size).all()):
                raise ValueError(f"{DIRS[s]} shard {k} does not fit data/")
            blank[s] += int((w["wrist_std"].to_numpy()[off >= 0] < BLANK_STD).sum())
            any_ |= off >= 0
        old = Path(store) / "wrist" / f"shard-{k:04d}.parquet"
        if old.exists():
            had = pq.read_table(old, columns=["episode", "row", "wrist_offset"])
            if not (had["episode"].equals(d["episode"].cast(pa.int32())) and had["row"].equals(d["row"].cast(pa.int32()))):
                raise ValueError(f"the stitched wrist shard {k} does not fit data/")
            lost = int(((had["wrist_offset"].to_numpy() >= 0) & ~any_).sum())
            if lost:
                raise ValueError(f"shard {k}: {lost} rows had a stitched wrist view and have neither view now")
    return blank


def info(name: str, store: Path, cameras) -> dict:
    """Check every shard and write meta/wrist_pair.json: from here on the stitched wrist/ is not needed."""
    from common import atomic_write_json
    store = Path(store)
    shards = sorted(int(p.stem[-4:]) for p in (store / "data").glob("shard-*.parquet"))
    left = [k for k in shards if not done(store, k)]
    if left:
        raise ValueError(f"{name}: {len(left)} of {len(shards)} shards have no wrist pair yet, e.g. {left[:5]}")
    blank = check(store, shards)
    reps = [json.loads(report_path(store, k).read_text()) for k in shards]
    never = [k for k, r in zip(shards, reps) if not r["against_stitched"] and (store / "wrist" / f"shard-{k:04d}.parquet").exists()]
    if never:                                         # wrist/ is deleted once this file is there
        raise ValueError(f"{name}: shards {never[:5]} were never held against their stitched pictures: run confirm on them")
    add = lambda key: sum(r[key] for r in reps)
    cuts = {}
    for r in reps:
        for c, n in r["bars"].items():
            cuts[c] = cuts.get(c, 0) + n
    # the lowest match of any episode, by side: what a person looks at before wrist/ goes
    low = {s: [r["against_stitched"][s]["lowest_episode"] for r in reps if r["against_stitched"] and r["against_stitched"][s]["rows"]] for s in SIDES}
    worst = {s: min(v) for s, v in low.items() if v}
    out = dict(format=FORMAT, source=name, camera=dict(zip(SIDES, cameras)), folders=DIRS,
               layout="one picture per camera, each at the full image size", image_size=IMAGE_SIZE, jpeg_quality=90,
               jpeg_subsampling="4:4:4", shards=len(shards), rows=add("rows"), rows_with_wrist=add("with_wrist"),
               rows_with_both=add("with_both"), rows_with_left=add("with_left"), rows_with_right=add("with_right"),
               coverage=round(add("with_wrist") / max(add("rows"), 1), 4), both=round(add("with_both") / max(add("rows"), 1), 4),
               episodes=add("episodes"), against_stitched=worst, near_blank_rows=blank, bars=cuts,
               episodes_missing_why={e: w for r in reps for e, w in r["missing_why"].items()}, gb=round(add("tar_bytes") / 1e9, 2))
    atomic_write_json(store / "meta" / "wrist_pair.json", out)
    return out


def psnr(a, b) -> float:
    return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(np.float32) - b) ** 2), 1e-6)))


def compare(store: Path, k: int, n: int = 6, part: bool = False) -> list[dict]:
    """Shard k's new pair against its stitched pictures: one entry per episode and side. On n rows spread over the episode,
    and on the first row where that side lost its view, the new view squeezed to 128 columns is held against its own half
    (same, in dB), against the other half (other) and against its own half one row earlier and later (shifted). lost: rows
    without the view although the half shows something; dead: rows where neither shows anything, which are not compared."""
    from PIL import Image
    store = Path(store)
    old = pq.read_table(store / "wrist" / f"shard-{k:04d}.parquet")
    new = {s: pq.read_table(paths(store, s, k, part)[1]) for s in SIDES}
    ep = old["episode"].to_numpy()
    at = {s: (t["wrist_offset"].to_numpy(), t["wrist_size"].to_numpy()) for s, t in dict(new, old=old).items()}
    fds = {s: os.open(p, os.O_RDONLY) for s, p in dict({s: paths(store, s, k, part)[0] for s in SIDES},
                                                       old=store / "wrist" / f"shard-{k:04d}.tar").items()}

    def read(which, i, width=0):
        im = Image.open(io.BytesIO(os.pread(fds[which], int(at[which][1][i]), int(at[which][0][i])))).convert("RGB")
        return np.asarray(im.resize((width, im.height), Image.Resampling.BICUBIC) if width else im)

    def episode(e):
        rows = np.flatnonzero((ep == e) & (at["old"][0] >= 0))
        seen = {}

        def halves(i):
            if i not in seen:
                im = read("old", i)
                seen[i] = im[:, :im.shape[1] // 2], im[:, im.shape[1] // 2:]
            return seen[i]
        out, spread = [], rows[np.unique(np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int))]
        for j, s in enumerate(SIDES):
            same, other, before, after, lost, dead = [], [], [], [], 0, 0
            for i in sorted({*spread.tolist(), *rows[at[s][0][rows] < 0][:1].tolist()}):
                half = halves(i)
                shows = half[j].std() >= BLANK_STD
                if at[s][0][i] < 0:
                    lost, dead = lost + bool(shows), dead + (not shows)
                    continue
                small = read(s, i, half[j].shape[1])
                if not shows and small.std() < BLANK_STD:
                    dead += 1
                    continue
                same.append(psnr(small, half[j]))
                other.append(psnr(small, half[1 - j]))
                for near, r in ((before, i - 1), (after, i + 1)):
                    if rows[0] <= r <= rows[-1] and at["old"][0][r] >= 0:
                        near.append(psnr(small, halves(r)[j]))
            med = lambda x: float(np.median(x)) if x else None
            out.append(dict(episode=int(e), side=s, rows=len(same), lost=lost, dead=dead, same=med(same), other=med(other), each=same, each_other=other,
                            shifted=max((med(x) for x in (before, after) if x), default=None)))
        return out
    try:
        with ThreadPoolExecutor(8) as pool:
            return [x for got in pool.map(episode, np.unique(ep[at["old"][0] >= 0]).tolist()) for x in got]
    finally:
        for fd in fds.values():
            os.close(fd)


def confirm(store: Path, k: int, part: bool = False) -> dict:
    """Whether shard k's pair is the right one: it fits data/ (check), each camera shows something, and it shows what the
    stitched pictures show (compare), each episode and each side judged by itself, so that one good side or many good
    episodes cannot hide a bad one. ValueError, and the pair is gone (drop), when

      - a side has no picture that is not blank in the whole shard (unless DEAD_CAMERAS names it);
      - a side lost its view on a row where the stitched picture shows one;
      - in any episode, a side's median match is under MATCH_DB, not above its match with the other side, or more than
        SHIFT_DB below its match with the row before or after (another moment of the same video);
      - rows under MATCH_DB, or nearer to the other side, are more than BAD_IN_EPISODE of an episode's or BAD_IN_SHARD of a
        side's (one row in a shard is let through).

    Returns the numbers, by side; {} for a store that has no stitched pictures. pack_shard runs it before a shard counts;
    run it again before wrist/ is deleted if anything was moved since."""
    store = Path(store)
    try:
        check(store, [k], part)
        bad = []
        for s in SIDES:
            w = pq.read_table(paths(store, s, k, part)[1], columns=["wrist_offset", "wrist_std"])
            if not ((w["wrist_offset"].to_numpy() >= 0) & (w["wrist_std"].to_numpy() >= BLANK_STD)).any() and (store.name, k, s) not in DEAD_CAMERAS:
                bad.append(f"the {s} camera has no picture that is not blank (if it was dead in every recording of this shard, add "
                           f"{(store.name, k, s)} to wrist_pair.DEAD_CAMERAS)")
        got = compare(store, k, part=part) if (store / "wrist" / f"shard-{k:04d}.parquet").exists() else None
        out = {}
        for s in SIDES if got is not None else ():
            eps, rows, low = [x for x in got if x["side"] == s], [], 0
            for x in eps:
                where, wrong = f"episode {x['episode']}, {s}: ", sum(a < MATCH_DB or a <= b for a, b in zip(x["each"], x["each_other"]))
                rows, low = rows + x["each"], low + wrong
                if x["lost"]:
                    bad.append(where + f"no view on {x['lost']} rows where the stitched picture has one")
                if not x["rows"]:
                    continue                          # a dead camera, in the old picture too
                if x["same"] < MATCH_DB:
                    bad.append(where + f"matches its stitched half at {x['same']:.1f} dB only")
                if x["same"] <= x["other"]:
                    bad.append(where + f"matches the other side as well or better ({x['same']:.1f} and {x['other']:.1f} dB)")
                if x["shifted"] is not None and x["shifted"] > x["same"] + SHIFT_DB:
                    bad.append(where + f"matches the row before or after better ({x['same']:.1f} and {x['shifted']:.1f} dB): shifted in time")
                if wrong > BAD_IN_EPISODE * x["rows"]:
                    bad.append(where + f"{wrong} of {x['rows']} rows do not match (the lowest at {min(x['each']):.1f} dB)")
            if low > max(1, BAD_IN_SHARD * len(rows)):
                bad.append(f"{s}: {low} of {len(rows)} rows do not match (the lowest at {min(rows):.1f} dB)")
            med = [x["same"] for x in eps if x["rows"]]
            out[s] = dict(episodes=len(eps), rows=len(rows), bad_rows=low, psnr_median=round(float(np.median(rows)), 1) if rows else None,
                          psnr_min=round(min(rows), 1) if rows else None, lowest_episode=round(min(med), 1) if med else None,
                          other_side=round(max(x["other"] for x in eps if x["rows"]), 1) if med else None)
        if bad:
            raise ValueError(f"{store.name} shard {k}: the new wrist views are not what the stitched pictures show; the pair is taken away. "
                             + "; ".join(bad[:6]) + (f"; and {len(bad) - 6} more" if len(bad) > 6 else ""))
        return out
    except ValueError:
        drop(store, k)
        raise
