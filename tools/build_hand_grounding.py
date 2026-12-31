# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "h5py==3.16.0"]
# ///
"""Questions about where the hands are, from the tracked hands of the packed human video stores, as two sets of the grounding pool. CPU only.

  python tools/build_hand_grounding.py build --root <root> --store human1m_real --poses30 <raw>/poses30
  python tools/build_hand_grounding.py build --root <root> --store human1m_studio --poses30 <raw>/poses30 --guessed-camera
  python tools/build_hand_grounding.py build --root <root> --store egodex --egodex-notes <folder>       (or --fetch-egodex: about the notes' size to download)
  python tools/build_hand_grounding.py finish --root <root> --set hand_human1m --stores human1m_real,human1m_studio
  python tools/build_hand_grounding.py check --root <root> --set hand_human1m
  python tools/build_hand_grounding.py sheet --root <root> --set hand_human1m --to sheet.png            the answers drawn on their pictures, for a look by eye

The records have imagetext.record_schema(), one question each, with the points on the 0-1000 grid of the whole picture, x first, as the Bridge gripper
questions (p12_bridge_big.py) have them:
  point       Where is the right hand?                                        the hand now
  point_1s    Where will the right hand be in 1 second?                       5 rows on
  trace       Where will the right hand go next?                              2, 4, 6, 8, 10 rows on
  trace_path  Where was the right hand 0.8 seconds ago, and where will ...    -4, -2, 0, 2, 4 rows
A hand's point is the middle of its palm: the mean of the wrist and the four knuckles (keypoints 0, 5, 9, 13, 17). The camera is on the head and
moves, so a point of another time is first put into the world, by that time's camera pose, and then into the camera of the picture that is
asked about: the answer is a place in the picture that the model sees. The projection is the one of human1m_modal.overlay_remote (a pinhole camera).

A question is left out when a hand is not tracked or has an impossible shape in any row from the first to the last of its window (hand_pose.plausible, and
the pose sidecar's hand_ok where the store has one), when a point lies behind the camera or outside the picture, when the hand jumps more than 50 pixels
of 256 between two rows, and for the traces when it moves less than 5 pixels: Bridge's limits.
At most one question a row, on a share of the rows (--share) picked by a hash, so two runs give the same records. Validation episodes give records of
the split "heldout".

Pictures are not copied: a record names the bytes in the store's own frames/shard-XXXX.tar, so the store has to be beside the set under --root. A store that
is packed again needs its records built again (check reads pictures and compares their hashes).

  hand_human1m   Human-1M, CC BY 4.0: may be passed on with credit
  hand_egodex    EgoDex, CC BY-NC-ND 4.0: PRIVATE. Its folder has a PRIVATE.txt and its manifest says private. Never to a public place

No run draws from these sets yet: the image-text mix needs a bucket for them (V2.md, section 5r). finish writes a set's manifest last; a set without one
is not whole.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "stages" / "00-set-the-table" / "data"), str(REPO / "stages" / "06-v2-data")]
import hand_pose as H  # noqa: E402
from imagetext import dhash, fmt_point, fmt_trace, parse_points, record_schema, stable_unit  # noqa: E402

PALM = [0, 5, 9, 13, 17]
SIDES = ("left", "right")
SIZE, STEP = 256, 6                              # the packed picture; frames of the 30 Hz tables for each 5 Hz row
MIN_MOVE, MAX_STEP = 5 / SIZE, 50 / SIZE         # p12_bridge.TRACE_MIN_MOVE and p12_bridge_big.MAX_STEP, as shares of the picture
MIN_Z = 0.05                                     # metres before the camera
ROWS = dict(point=(0,), point_1s=(5,), trace=(2, 4, 6, 8, 10), trace_path=(-4, -2, 0, 2, 4))
WEIGHT = dict(point=0.25, point_1s=0.3, trace=0.3, trace_path=0.15)          # how often a row that can give several kinds gives each
ASK = dict(point="Where is the {} hand? Answer with a point.",
           point_1s="Where will the {} hand be in 1 second? Answer with a point.",
           trace="Where will the {} hand go next? Answer with five points.",
           trace_path="Where was the {} hand 0.8 seconds ago, and where will it be 0.8 seconds from now? Answer with five points, 0.4 seconds apart.")
GROUP = "H"
STORES = dict(human1m_real="hand_human1m", human1m_studio="hand_human1m", egodex="hand_egodex")
LICENCE = dict(hand_human1m="CC BY 4.0", hand_egodex="CC BY-NC-ND 4.0, private use only")
PRIVATE = ("PRIVATE ONLY. These records are made from EgoDex (CC BY-NC-ND 4.0, Apple). They stay on private disks: never push them to a public Hugging Face "
           "repository or any other public place.")
# The cameras, (fx / width, fy / height, cx / width, cy / height): every store squashes the whole picture to 256 x 256, which keeps these shares.
# EgoDex publishes its own. Human-1M's real episodes bring theirs (meta/cameras.json, pixels of 1280 x 720). The studio's are not published: a guess that
# put all 21 points on the fingers in the overlays looked at (human1m_modal.overlay_remote).
EGODEX_CAMERA = (736.6339 / 1920, 736.6339 / 1080, 0.5, 0.5)
STUDIO_CAMERA = (522.73 / 1280, 522.73 / 720, 640.3 / 1280, 350.6 / 720)
CAMERA_SIZE = (1280, 720)
DONE = "manifest.json"


# ---------- Geometry ----------
def project(X, camera) -> np.ndarray:
    """Points [..., 3] in the camera's frame (x right, y down, z forward) to shares of the picture's width and height [..., 2]; NaN behind the camera."""
    X = np.asarray(X, np.float64)
    fx, fy, cx, cy = camera
    z = np.where(X[..., 2] > MIN_Z, X[..., 2], np.nan)
    return np.stack([fx * X[..., 0] / z + cx, fy * X[..., 1] / z + cy], -1)


def seen_from(X, C, R, now) -> np.ndarray:
    """Points X [n, 3], each in the camera frame of its own time (position C [n, 3], rotation R [n, 3, 3], camera to world), in the camera frame of
    time `now` (an index)."""
    world = np.einsum("nij,nj->ni", R, X) + C
    return (world - C[now]) @ R[now]


def inside(p) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return ((p >= 0) & (p < 1)).all(-1)          # NaN: False


def answer_points(kind, palm, ok, C, R, camera, r):
    """The kind's points about the picture of row r as shares of it [k, 2], or the reason why there are none. palm [rows, 3]: the hand in each row's own
    camera; ok [rows]: tracked."""
    at = [r + k for k in ROWS[kind]]
    a, b = min(r, *at), max(r, *at)
    if a < 0 or b >= len(palm):
        return "past the clip's end"
    if not ok[a:b + 1].all():
        return "hand not tracked"
    p = project(seen_from(palm[a:b + 1], C[a:b + 1], R[a:b + 1], r - a), camera)
    pick = p[[i - a for i in at]]
    if not inside(pick).all():
        return "outside the picture"
    with np.errstate(invalid="ignore"):
        if len(p) > 1 and not np.linalg.norm(np.diff(p, axis=0), axis=1).max() <= MAX_STEP:          # NaN: behind the camera on the way
            return "jumps"
    if len(pick) > 1 and np.abs(pick - pick[0]).max() < MIN_MOVE:
        return "stands still"
    return pick


def question(key, palm, ok, C, R, camera, r, why=None):
    """(kind, side, question, answer, points) about row r, or None. palm, ok: {side: ...}. Of the kinds and hands that this row can answer it
    takes one by the hash of `key`."""
    why = collections.Counter() if why is None else why
    can = {}
    for kind in ROWS:
        for side in SIDES:
            got = answer_points(kind, palm[side], ok[side], C, R, camera, r)
            if isinstance(got, str):
                why[f"{kind}: {got}"] += 1
            else:
                can.setdefault(kind, {})[side] = got
    if not can:
        return None
    u, kinds = stable_unit(f"hand-kind/{key}") * sum(WEIGHT[k] for k in can), list(can)
    kind = kinds[-1]
    for k in kinds:
        u -= WEIGHT[k]
        if u < 0:
            kind = k
            break
    sides = list(can[kind])
    side = sides[int(stable_unit(f"hand-side/{key}") * len(sides))]
    pts = can[kind][side]
    answer = fmt_trace(pts, 1, 1) if len(pts) > 1 else fmt_point(*pts[0], 1, 1)
    return kind, side, ASK[kind].format(side), answer, pts


# ---------- The hands of a clip, at its 5 Hz rows ----------
def clip_rows(hands_cam, masks, C, R, frames) -> dict:
    """What question() needs from a clip's 30 Hz hands: frames [rows] are the clip's frames of the packed rows."""
    f = np.asarray(frames, np.int64)
    if len(f) and not 0 <= f.min() <= f.max() < len(C):
        raise ValueError(f"rows at frames {f.min()} to {f.max()} of {len(C)}")
    palm = {s: np.nan_to_num(np.asarray(K, np.float64)[f][:, PALM].mean(1)) for s, K in zip(SIDES, hands_cam)}
    ok = {s: H.plausible(np.asarray(K)[f], np.asarray(m)[f]) for s, K, m in zip(SIDES, hands_cam, masks)}
    return dict(palm=palm, ok=ok, C=np.asarray(C, np.float64)[f], R=np.asarray(R, np.float64)[f])


def human1m_clips(table, units, rows) -> dict:
    """{episode: clip_rows} from a shard of poses30 (one row a frame, 30 a second). rows: {episode: its packed rows}."""
    table = table.combine_chunks()
    ids = np.asarray(table["id"].to_pylist(), object)
    cut = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    where = {ids[a]: (int(a), int(b - a)) for a, b in zip(cut[:-1], cut[1:])}
    out = {}
    for u in units:
        if u["episode"] not in rows:
            continue
        a, n = where[u["src_episode"]]
        if n != u["length"]:
            raise ValueError(f"{u['src_episode']}: {n} pose rows for {u['length']} frames")
        t = table.slice(a, n)
        arr = lambda c, *s: t[c].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(n, *s)
        out[u["episode"]] = clip_rows([arr("left", 21, 3), arr("right", 21, 3)], [t[f"{s}_mask"].to_numpy() for s in SIDES], arr("cam_pos", 3),
                                      H.quat_to_matrix(arr("cam_quat", 4)), np.asarray(rows[u["episode"]]) * STEP)
    return out


def egodex_clip(u, frames, notes=None):
    """clip_rows of an EgoDex clip, from <notes>/<archive>/<clip>.hdf5, or with notes None from the archive on the web."""
    import h5py
    if notes is not None:
        source = Path(notes) / u["archive"] / f"{u['src_episode']}.hdf5"
    else:
        import human_video as V
        source = io.BytesIO(V.read_member(f"{V.SOURCES['egodex'].repo}/{u['archive']}.zip", u["notes"]))
    with h5py.File(source) as f:
        hands, masks, C, R = H.egodex_hands(f)
    return clip_rows(hands, masks, C, R, np.minimum(frames, len(C) - 1))


def cameras(store, folder, guessed=False):
    """src_episode -> the camera of its pictures."""
    if store == "egodex":
        return lambda e: EGODEX_CAMERA
    p = folder / "meta" / "cameras.json"
    own = json.loads(p.read_text()) if p.exists() else {}
    w, h = CAMERA_SIZE

    def of(e):
        if e in own:
            fx, fy, cx, cy = own[e]
            return fx / w, fy / h, cx / w, cy / h
        if store == "human1m_studio" and guessed:
            return STUDIO_CAMERA
        return None
    return of


# ---------- Records ----------
def shard_records(root, store, k, share, poses30=None, notes=None, fetch=False, guessed=False) -> tuple[list[dict], dict]:
    """The records of one shard of a store, and what was left out."""
    folder, name = Path(root) / "datasets" / "v2" / store, STORES[store]
    units = json.loads((folder / "meta" / "plan.json").read_text())["shards"][k]
    d = pq.read_table(folder / "data" / f"shard-{k:04d}.parquet", columns=["episode", "row", "frame", "jpeg_offset", "jpeg_size"])
    ep, row, frame, off, size = (d[c].to_numpy() for c in d.column_names)
    et = pq.read_table(folder / "meta" / "episodes.parquet", columns=["episode", "split"])
    split = dict(zip(et["episode"].to_pylist(), et["split"].to_pylist()))
    side = H.read_sidecar(folder, k)
    if side is not None:
        if not (np.array_equal(side["episode"].to_numpy(), ep) and np.array_equal(side["row"].to_numpy(), row)):
            raise ValueError(f"{store}: the pose sidecar of shard {k} does not fit data/")
        there = side["hand_ok"].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, 2)
    at = {}
    for e in np.unique(ep).tolist():
        i = np.flatnonzero(ep == e)
        i = i[np.argsort(row[i])]
        if not np.array_equal(row[i], np.arange(len(i))):
            raise ValueError(f"{store}: episode {e} has rows missing")
        at[e] = i
    why, out, camera_of = collections.Counter(), [], cameras(store, folder, guessed)
    clips = None if store == "egodex" else human1m_clips(pq.read_table(Path(poses30) / store / f"shard-{k:04d}.parquet"), units, {e: row[i] for e, i in at.items()})
    if store == "egodex" and notes is None and not fetch:
        raise SystemExit("egodex: its hands are in the clips' own files: --egodex-notes <folder>, or --fetch-egodex to download them")
    tar = f"datasets/v2/{store}/frames/shard-{k:04d}.tar"
    with open(Path(root) / tar, "rb") as pictures:
        for u in units:
            e, i = u["episode"], at.get(u["episode"])
            if i is None or e not in split:
                why["episodes not in the store"] += 1
                continue
            camera = camera_of(u["src_episode"])
            if camera is None:
                why["episodes without a camera"] += 1
                continue
            keys = [f"{store}/{u['src_episode']}/{r}" for r in range(len(i))]
            chosen = [r for r, key in enumerate(keys) if stable_unit(f"hand-row/{key}") < share]
            if not chosen:
                continue
            c = clips[e] if clips is not None else egodex_clip(u, frame[i], notes)
            if side is not None:
                c["ok"] = {s: c["ok"][s] & there[i, h] for h, s in enumerate(SIDES)}
            for r in chosen:
                got = question(keys[r], c["palm"], c["ok"], c["C"], c["R"], camera, r, why)
                if got is None:
                    why["rows without a question"] += 1
                    continue
                kind, hand, q, a, _ = got
                pictures.seek(int(off[i[r]]))
                part = "train" if split[e] == "train" else "heldout"
                out.append(dict(id=f"{name}-{part}/{kind}/{store}/{e:07d}-{r:05d}-{hand}", source=name, group=GROUP, task=kind, split=part, licence=LICENCE[name],
                                turns=[dict(q=q, a=a)], image_tar=tar, image_offset=int(off[i[r]]), image_size=int(size[i[r]]), width=SIZE, height=SIZE,
                                image_key=f"{store}/{u['src_episode']}#{int(frame[i[r]])}", dhash=picture_hash(pictures.read(int(size[i[r]])))))
    return out, dict(why)


def picture_hash(data: bytes) -> int:
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    if im.size != (SIZE, SIZE):
        raise ValueError(f"a packed picture of {im.size}")
    return dhash(im)


def home(root, name) -> Path:
    return Path(root) / "derived" / "grounding" / name


def write_json(path, x):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(x, indent=1))
    os.replace(tmp, path)


def _job(job):
    root, store, k, kw = job
    to = home(root, STORES[store]) / "records" / f"{STORES[store]}-{store}-{k:04d}.parquet"
    facts = to.parent.parent / "reports" / f"{store}-{k:04d}.json"
    made = dict(share=kw["share"], guessed=bool(kw["guessed"]))
    if facts.exists() and to.exists():
        old = json.loads(facts.read_text())
        if old["made"] != made:
            raise SystemExit(f"{facts} was made with {old['made']}, not {made}: delete {to.parent.parent} to start again")
        return old
    recs, why = shard_records(root, store, k, **kw)
    tmp = to.with_name(to.name + ".tmp")          # not *.parquet: a half-written file is never read
    pq.write_table(pa.Table.from_pylist(recs, schema=record_schema()), tmp, compression="zstd")
    os.replace(tmp, to)
    kinds = collections.Counter(f"{r['split']}/{r['task']}" for r in recs)
    rep = dict(store=store, shard=k, records=len(recs), kinds=dict(kinds), left_out=why, made=made)
    write_json(facts, rep)
    return rep


def build(root, store, shards=None, workers=4, share=0.08, poses30=None, notes=None, fetch=False, guessed=False) -> list[dict]:
    """Every shard of a store (or the given ones); those already there are kept."""
    if store != "egodex" and poses30 is None:
        raise SystemExit(f"{store}: its hands are in the 30 Hz tables: --poses30 <folder>")
    if store == "human1m_studio" and not guessed:
        raise SystemExit("human1m_studio: its camera is not published. --guessed-camera takes the one that fitted the overlays; look at a sheet afterwards")
    if not 0 < share <= 1:
        raise SystemExit("--share: above 0, at most 1")
    name = STORES[store]
    to = home(root, name)
    if (to / DONE).exists():
        raise SystemExit(f"{to / DONE} exists: the set is whole. Delete {to} to build it again")
    for sub in ("records", "reports"):
        (to / sub).mkdir(parents=True, exist_ok=True)
    if name == "hand_egodex":
        (to / "PRIVATE.txt").write_text(PRIVATE + "\n")          # before the first record
    n = len(json.loads((Path(root) / "datasets" / "v2" / store / "meta" / "plan.json").read_text())["shards"])
    kw = dict(share=share, poses30=poses30, notes=notes, fetch=fetch, guessed=guessed)
    jobs = [(str(root), store, k, kw) for k in (range(n) if shards is None else shards)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(_job, jobs))
    return [_job(j) for j in jobs]


def finish(root, name, stores) -> dict:
    """The set's manifest, once every shard of these stores has its records."""
    to = home(root, name)
    wrong = [s for s in stores if STORES.get(s) != name]
    if wrong or not stores:
        raise SystemExit(f"--stores {','.join(stores)}: {name} is made from {', '.join(s for s, n in STORES.items() if n == name)}")
    reps = []
    for s in stores:
        n = len(json.loads((Path(root) / "datasets" / "v2" / s / "meta" / "plan.json").read_text())["shards"])
        gone = [k for k in range(n) if not (to / "reports" / f"{s}-{k:04d}.json").exists()]
        if gone:
            raise SystemExit(f"{s}: {len(gone)} of {n} shards have no records yet, the first is {gone[0]}")
        reps += [json.loads((to / "reports" / f"{s}-{k:04d}.json").read_text()) for k in range(n)]
    files = sorted((to / "records").glob(f"{name}-*.parquet"))
    have = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    if have != sum(r["records"] for r in reps):
        raise SystemExit(f"{have:,} records on the disk, {sum(r['records'] for r in reps):,} in the reports of {', '.join(stores)}: files of another store, or damaged ones")
    total = lambda key: dict(sum((collections.Counter(r[key]) for r in reps), collections.Counter()))
    private = name == "hand_egodex"
    man = dict(set=name, group=GROUP, private=private, **(dict(notice=PRIVATE) if private else {}), licence=LICENCE[name], stores=stores, records=have, turns=have,
               kinds=total("kinds"), left_out=total("left_out"), made={r["store"]: r["made"] for r in reps},
               pictures="read in place from datasets/v2/<store>/frames: the stores have to be under the same root")
    write_json(to / DONE, man)
    return man


def check(root, name, pictures=500) -> int:
    """Read the set back: the schema, the ids, every answer's numbers, and some pictures by their hash. Returns the number of records."""
    to = home(root, name)
    man = json.loads((to / DONE).read_text())
    t = pa.concat_tables([pq.read_table(f) for f in sorted((to / "records").glob(f"{name}-*.parquet"))])
    if t.schema != record_schema():
        raise ValueError(f"another schema: {t.schema}")
    if len(t) != man["records"] or len(set(t["id"].to_pylist())) != len(t):
        raise ValueError(f"{len(t)} records, {len(set(t['id'].to_pylist()))} ids, the manifest says {man['records']}")
    if man["private"] != (name == "hand_egodex") or man["private"] and not (to / "PRIVATE.txt").exists():
        raise ValueError("the set does not say that it is private")
    for r in t.select(["id", "source", "group", "task", "split", "licence", "turns"]).to_pylist():
        (turn,), hand = r["turns"], r["id"].rsplit("-", 1)[1]
        pts = parse_points(turn["a"])
        good = turn["a"] == ", ".join(f"({x}, {y})" for x, y in pts) and len(pts) == len(ROWS[r["task"]]) and all(0 <= v <= 1000 for p in pts for v in p)
        if not good or turn["q"] != ASK[r["task"]].format(hand) or (r["source"], r["group"], r["licence"]) != (name, GROUP, LICENCE[name]) or r["split"] not in ("train", "heldout"):
            raise ValueError(f"a bad record: {r}")
    for r in t.take(np.random.default_rng(0).permutation(len(t))[:pictures]).to_pylist():
        with open(Path(root) / r["image_tar"], "rb") as f:
            f.seek(r["image_offset"])
            if picture_hash(f.read(r["image_size"])) != r["dhash"]:
                raise ValueError(f"{r['id']}: another picture than the one it was made from: was the store packed again?")
    return len(t)


def sheet(root, name, to, n=24, seed=0, cols=4):
    """n records drawn on their pictures: the points in order, the first one white."""
    from PIL import Image, ImageDraw
    t = pa.concat_tables([pq.read_table(f) for f in sorted((home(root, name) / "records").glob(f"{name}-*.parquet"))])
    S, pick = 384, np.random.default_rng(seed).permutation(len(t))[:n]
    out = Image.new("RGB", (cols * (S + 8), -(-len(pick) // cols) * (S + 34)), "white")
    for c, r in enumerate(t.take(pick).to_pylist()):
        with open(Path(root) / r["image_tar"], "rb") as f:
            f.seek(r["image_offset"])
            im = Image.open(io.BytesIO(f.read(r["image_size"]))).convert("RGB").resize((S, S), Image.Resampling.BICUBIC)
        dr, px = ImageDraw.Draw(im), [(S * x / 1000, S * y / 1000) for x, y in parse_points(r["turns"][0]["a"])]
        if len(px) > 1:
            dr.line(px, fill=(255, 90, 0), width=3)
        for j, (x, y) in enumerate(px):
            dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill="white" if j == 0 else (255, 90, 0), outline="black")
        x0, y0 = (c % cols) * (S + 8), (c // cols) * (S + 34)
        out.paste(im, (x0, y0))
        q = r["turns"][0]["q"]
        for j, line in enumerate((q[:62], q[62:124])):
            ImageDraw.Draw(out).text((x0 + 2, y0 + S + 2 + 14 * j), line, fill="black")
    out.save(to)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    b = sub.add_parser("build")
    b.add_argument("--store", required=True, choices=list(STORES))
    b.add_argument("--share", type=float, default=0.08, help="of the 5 Hz rows; about 300,000 records over all three stores, a guess until the first shard's report")
    b.add_argument("--shards", type=int, nargs="*", default=None, help="only these (default: all)")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--poses30", default=None, help="Human-1M: the folder with <store>/shard-XXXX.parquet, the 30 Hz hands")
    b.add_argument("--guessed-camera", action="store_true", help="human1m_studio: use the guessed camera")
    b.add_argument("--egodex-notes", default=None, help="EgoDex: the folder with <archive>/<clip>.hdf5")
    b.add_argument("--fetch-egodex", action="store_true", help="EgoDex: read those files from Apple's archives instead")
    f = sub.add_parser("finish")
    f.add_argument("--stores", required=True, help="with commas between")
    c = sub.add_parser("check")
    c.add_argument("--pictures", type=int, default=500)
    s = sub.add_parser("sheet")
    s.add_argument("--to", required=True)
    s.add_argument("--n", type=int, default=24)
    s.add_argument("--seed", type=int, default=0)
    for p in (b, f, c, s):
        p.add_argument("--root", required=True, help="the data root: datasets/v2/<store> is read, derived/grounding/<set> is written")
    for p in (f, c, s):
        p.add_argument("--set", required=True, choices=sorted(set(STORES.values())))
    a = ap.parse_args(argv)
    if a.do == "build":
        if a.egodex_notes and a.fetch_egodex:
            ap.error("--egodex-notes or --fetch-egodex, not both")
        reps = build(a.root, a.store, a.shards, a.workers, a.share, a.poses30, a.egodex_notes, a.fetch_egodex, a.guessed_camera)
        print(json.dumps(dict(store=a.store, shards=len(reps), records=sum(r["records"] for r in reps))))
    elif a.do == "finish":
        print(json.dumps(finish(a.root, a.set, a.stores.split(",")), indent=1))
    elif a.do == "check":
        print(f"{check(a.root, a.set, a.pictures):,} records of {a.set}: fine")
    else:
        sheet(a.root, a.set, a.to, a.n, a.seed)
    if STORES.get(getattr(a, "store", None), getattr(a, "set", None)) == "hand_egodex":
        print(PRIVATE)


if __name__ == "__main__":
    main()
