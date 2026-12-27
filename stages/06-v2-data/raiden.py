# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""TRI Raiden, two YAM arms at 30 fps (CC BY-NC 4.0: private, never redistributed): which episodes are packed, how the pairs were
matched, and the packing. raiden_modal.py runs it on CPU containers.

  raiden_teleop   the 1,800 demonstrations, whole. They train the policy only: policy_type "teleoperated", so the loader takes no value data from them
  raiden_paired   rollouts of policies, in pairs of a win and a failure from one recorded start (raiden_pairs.csv). They train the value expert
                  only. The numbers are scaled by raiden_teleop's statistics, so the scale cannot tell the outcome

  joints    `observation.state` and `action` are 20 end-effector numbers in this source. The 14 joints are joint_state and joint_action, and the
            packer reads no other number. The grippers are clipped to 0 ... 1
  tail      the last 2 s or so of a rollout repeat one row of joints exactly while the pictures show the arms driving home. The episode ends
            where the joints freeze (frozen_tail), for the pictures too. Demonstrations have no such tail and are not cut
  pairs     failures run longer than wins. In the first list, 208 pairs, the length alone told the outcome with an AUROC of 0.61. So the
            pairs were chosen again over all starts with both outcomes: in each split, every task has as many wins as failures in each of its
            length bins, and as many of each policy. shortcuts() measures what is left; plan and finish stop above LIMIT, and the
            loader stops when a length bin is not even
  wrists    the wrist pictures are upright as they are. Nothing is rotated
  people    the episode tables hold the names of stations, runs and checkpoints, dates and notes. EPISODE_COLUMNS are the only ones read, a
            start is kept as a number, and finish refuses a store with another column than STORE_COLUMNS
  whole     finish writes meta/manifest.json last (store_manifest.py). The loader refuses a store without it

  uv run stages/06-v2-data/raiden.py pairs                                             # what raiden_pairs.csv gives away
  uv run stages/06-v2-data/raiden.py all --source raiden_teleop --raw <folder> --root <folder>       # on files that are here already
--root is the folder that holds the stores. It must be outside every git repository: hands and the lab are in the pictures.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import itertools
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "00-set-the-table" / "data")]
import convert  # noqa: E402
import store_manifest  # noqa: E402
from private_out import outside_repo  # noqa: E402

TELEOP, PAIRED = "raiden_teleop", "raiden_paired"
PAIRS = HERE / "raiden_pairs.csv"
TOP, LEFT, RIGHT = (f"observation.images.{c}" for c in ("top", "left_wrist", "right_wrist"))
WRIST_KEYS = {TELEOP: (LEFT, RIGHT), PAIRED: (LEFT, RIGHT)}
FPS, GRIPS = 30, (6, 13)
TAIL_FRAMES = (25, 90)                             # of 2,327 rollouts all but one: 28 to 81, median 60; the other one (110) is in no pair
LIMIT = 0.55                                       # the most an AUROC of shortcuts() may be, and 1 - LIMIT the least
JOINT_COLUMNS = ["episode_index", "frame_index", "joint_state", "joint_action"]
EPISODE_COLUMNS = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
                   *(f"videos/{c}/{x}" for c in (TOP, LEFT, RIGHT) for x in ("chunk_index", "file_index", "from_timestamp"))]
ROLLOUT_COLUMNS = ["eval/success", "eval/progress", "eval/policy_family", "eval/ic_distribution", "eval/ic_id"]
STORE_COLUMNS = {"episode", "set", "robot", "tag", "camera", "src_episode", "length", "fps", "step", "n_rows", "shard", "split", "stats_key",
                 "instruction", "instructions", "success", "policy_type", "match_group", "pair", "pair_by", "policy", "partial_success",
                 "tail_cut", "length_bin"}
DEMONSTRATIONS = 1800
PILOT_FILES, PILOT_EACH = 2, 4                     # a pilot reads two data files and packs a few episodes of each
# keyed by the first words, because one demonstration's text is cut off in the source; longer than the 32-token cap, or with a dash the others lack
TEXTS = {
    "place a mug tree in the middle": "place the mug tree in the middle of the table, then hang the three mugs on its branches",
    "pick up every utensil": "place every utensil into the tray, grouped by type: forks, knives and spoons apart",
    "pick up the mug and place it off": "move the mug to the side, wipe up the spill with the towel, then put the towel back to the side",
}


def text(raw: str) -> str:
    s = " ".join(raw.lower().split()).rstrip(".")
    return next((v for k, v in TEXTS.items() if s.startswith(k)), s)


# ---------- the numbers ----------
def frozen_tail(state: np.ndarray, action: np.ndarray) -> int:
    """How many rows at the end repeat the last one exactly, the first of them not counted."""
    x = np.concatenate([state, action], 1)
    moved = np.flatnonzero((x != x[-1]).any(1))
    return len(x) - 2 - int(moved[-1]) if len(moved) else len(x) - 1


@lru_cache(maxsize=1)
def _table(path: str):
    return pq.read_table(path, columns=JOINT_COLUMNS)


def joints(path, episode: int) -> tuple[np.ndarray, np.ndarray]:
    """An episode's 14 joints and 14 commands, every native frame, grippers within 0 ... 1."""
    from lerobot_io import column
    t = _table(str(path))
    t = t.filter(pc.equal(t["episode_index"], episode)).sort_by("frame_index")
    if not len(t) or t["frame_index"].to_pylist() != list(range(len(t))):
        raise ValueError(f"episode {episode}: its {len(t)} frames are not 0, 1, 2 ...")
    S, A = (np.array(column(t, c), np.float64) for c in ("joint_state", "joint_action"))
    if S.shape != (len(t), 14) or A.shape != S.shape or not (np.isfinite(S).all() and np.isfinite(A).all()):
        raise ValueError(f"episode {episode}: joints of shape {S.shape} and {A.shape}, or not finite")
    for g in GRIPS:
        S[:, g], A[:, g] = np.clip(S[:, g], 0, 1), np.clip(A[:, g], 0, 1)
    return S, A


# ---------- the pairs, and what they give away ----------
def pairs(path: Path | None = None) -> list[dict]:
    with open(path or PAIRS, newline="") as f:
        return [{k: v if k in ("split", "task") or k.endswith("_policy") else int(v) for k, v in r.items()} for r in csv.DictReader(f)]


def pairs_sha256() -> str:
    return hashlib.sha256(Path(PAIRS).read_bytes()).hexdigest()


def sides(rows: list[dict]) -> list[dict]:
    """The rollouts of raiden_pairs.csv's rows, a win and then a failure of each."""
    return [dict(success=s == "win", episode=r[s], policy=r[f"{s}_policy"], length=r[f"{s}_frames"], tail=r[f"{s}_tail"], bin=r[f"{s}_bin"],
                 task=r["task"], start=r["start"], split=r["split"]) for r in rows for s in ("win", "failure")]


def auroc(won, x) -> float:
    """P(x of a win > x of a failure), ties a half."""
    won, code = np.asarray(won, bool), np.unique(np.asarray(x), return_inverse=True)[1]
    a, b = (np.bincount(code[won == k], minlength=code.max() + 1).astype(float) for k in (True, False))
    return float((a * (np.cumsum(b) - b / 2)).sum() / (a.sum() * b.sum()))


def shortcuts(eps: list[dict]) -> dict[str, float]:
    """The AUROC of win against failure for what an episode is, over episodes and over their 5 Hz rows. A name's score is its own share of wins
    in these very episodes, so it is 0.5 or more; a length, a time or a place is ranked, so under 0.5 means that failures have more of it."""
    won = np.array([e["success"] for e in eps], bool)
    n = np.array([-(-e["length"] // convert_step()) for e in eps])
    at = np.repeat(np.arange(len(eps)), n)
    row = np.arange(len(at)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)

    def name(key, i):
        k = np.unique([key(e) for e in eps], return_inverse=True)[1][i]
        return auroc(won[i], (np.bincount(k, won[i]) / np.maximum(np.bincount(k), 1))[k])
    one = np.arange(len(eps))
    of = dict(policy=lambda e: e["policy"], task=lambda e: e["task"], start=lambda e: str(e["start"]))
    of["policy and task"] = lambda e: f"{e['policy']}, {e['task']}"
    out = {f"{k}, episodes": name(f, one) for k, f in of.items()} | {f"{k}, rows": name(of[k], at) for k in ("policy", "task")}
    out |= {"length, episodes": auroc(won, n), "length, rows": auroc(won[at], n[at]), "elapsed time, rows": auroc(won[at], row),
            "relative position, rows": auroc(won[at], row / np.maximum(n[at] - 1, 1)), "time to go, rows": auroc(won[at], n[at] - 1 - row)}
    return {k: round(v, 4) for k, v in out.items()}


def convert_step() -> int:
    from sources import SOURCES
    return SOURCES[PAIRED].step


def check_shortcuts(eps: list[dict]) -> dict:
    """shortcuts() of all pairs and of each split, or SystemExit: one of all pairs or of the training split is over LIMIT, or a length bin is not half
    and half. The validation split has few pairs, so its numbers are given and only its bins are judged."""
    out = {"all": shortcuts(eps)} | {s: shortcuts([e for e in eps if e["split"] == s]) for s in ("train", "val")}
    bad = [f"{s}: {k} {v:.3f}" for s in ("all", "train") for k, v in out[s].items() if not 1 - LIMIT < v < LIMIT]
    n = collections.Counter()
    for e in eps:
        n[e["split"], e["task"], e["bin"]] += 1 if e["success"] else -1
    bad += [f"{s}, {t}, length bin {b}: {abs(d)} more {'wins' if d > 0 else 'failures'}" for (s, t, b), d in n.items() if d]
    if bad:
        raise SystemExit("the pairs give the outcome away: " + "; ".join(bad))
    return out


# ---------- the plan ----------
def read_episodes(files, source: str) -> list[dict]:
    """The episode tables, EPISODE_COLUMNS (and ROLLOUT_COLUMNS) of them."""
    cols = EPISODE_COLUMNS + (ROLLOUT_COLUMNS if source == PAIRED else [])
    return sorted((r for f in files for r in pq.read_table(f, columns=cols).to_pylist()), key=lambda r: r["episode_index"])


def data_file(r: dict) -> str:
    return f"data/chunk-{r['data/chunk_index']:03d}/file-{r['data/file_index']:03d}.parquet"


def _unit(src, r: dict, length: int, success: bool, extra: dict) -> dict:
    v = lambda c: [f"videos/{c}/chunk-{r[f'videos/{c}/chunk_index']:03d}/file-{r[f'videos/{c}/file_index']:03d}.mp4", float(r[f"videos/{c}/from_timestamp"])]
    return dict(set="", root="", robot=src.embodiment, camera=src.camera, src_episode=r["episode_index"], length=length, fps=src.fps, step=src.step,
                instructions=[text(r["tasks"][0])], success=success, data=data_file(r), video=v(TOP), wrist=[v(LEFT), v(RIGHT)], extra=extra)


def pilot_part(source: str, rows: list[dict], table: list[dict]):
    """(episode rows, pairs) of a pilot: PILOT_FILES data files, a few episodes or pairs of each."""
    by = {r["episode_index"]: data_file(r) for r in rows}
    if source == TELEOP:
        names = sorted(set(by.values()))
        names = names[:: max(1, len(names) // PILOT_FILES)][:PILOT_FILES]
        return [r for f in names for r in [r for r in rows if by[r["episode_index"]] == f][:PILOT_EACH]], []
    inside = lambda names: [p for p in table if {by[p["win"]], by[p["failure"]]} <= set(names)]
    used = sorted({by[p[s]] for p in table for s in ("win", "failure")})
    best = max(itertools.combinations(used, min(PILOT_FILES, len(used))), key=lambda names: min(PILOT_EACH, len(inside(names))))
    return rows, inside(best)[:PILOT_EACH]


def make_plan(source: str, rows: list[dict], tails: dict[int, int] | None = None, table: list[dict] | None = None, pilot: bool = False,
              whole: bool = True) -> dict:
    """rows: read_episodes(); tails: {episode: frozen_tail} of every rollout in the table, measured in the data files. whole: every
    demonstration and every pair, or SystemExit."""
    import pack_v2
    from sources import SOURCES
    src, by, units, report = SOURCES[source], {r["episode_index"]: r for r in rows}, [], {}
    if source == TELEOP:
        if whole and sorted(by) != list(range(DEMONSTRATIONS)):
            raise SystemExit(f"{len(by)} demonstrations, not {DEMONSTRATIONS}")
        units = [_unit(src, r, r["length"], True, dict(policy_type="teleoperated")) for r in rows]
    else:
        table = pairs() if table is None else table
        setup = lambda e: (by[e]["tasks"][0], by[e]["eval/ic_distribution"], by[e]["eval/ic_id"])
        setups: dict = {}
        for n, p in enumerate(table):
            w, f = by[p["win"]], by[p["failure"]]
            if setup(p["win"]) != setup(p["failure"]) or setups.setdefault(p["start"], setup(p["win"])) != setup(p["win"]):
                raise SystemExit(f"pair {n}: not from one start")
            if not w["eval/success"] or w["eval/progress"] != 1 or f["eval/success"]:
                raise SystemExit(f"pair {n}: not a full win and a failure")
            for s, r in (("win", w), ("failure", f)):
                e, cut = r["episode_index"], tails[r["episode_index"]]
                got = (text(r["tasks"][0]), r["eval/policy_family"], r["length"] - cut, cut)
                if got != (p["task"], p[f"{s}_policy"], p[f"{s}_frames"], p[f"{s}_tail"]) or not TAIL_FRAMES[0] <= cut <= TAIL_FRAMES[1]:
                    raise SystemExit(f"rollout {e}: the source says {got}, not what raiden_pairs.csv says")
                even = {} if pilot else dict(length_bin=p[f"{s}_bin"])                # a few pairs are not matched
                units.append(dict(_unit(src, r, r["length"] - cut, s == "win", dict(
                    match_group=f"{source}/{p['start']:03d}", pair=n, pair_by="same_policy" if p["win_policy"] == p["failure_policy"] else "start",
                    policy=r["eval/policy_family"], partial_success=float(r["eval/progress"]), tail_cut=cut, **even)), split=p["split"]))
        if len(set(setups.values())) != len(setups) or len({u["src_episode"] for u in units}) != len(units):
            raise SystemExit("a start has two numbers, or a rollout is in two pairs")
        if whole and len(table) != len(pairs()):
            raise SystemExit(f"{len(table)} pairs, not the {len(pairs())} of raiden_pairs.csv")
        report = dict(pairs=len(table), starts=len(setups), tail_frames=[min(tails.values()), max(tails.values())])
        if not pilot:
            report["auroc"] = check_shortcuts(sides(table))
    units.sort(key=lambda u: u["src_episode"])
    splits = [u.get("split") for u in units]
    shards, cur = [], []
    for i, (u, s) in enumerate(zip(pack_v2._finish_units(src, units), splits)):
        u.update(episode=i, split=s or u["split"])
        cur.append(u)
        if sum(x["n_rows"] for x in cur) >= pack_v2.SHARD_FRAMES or i == len(units) - 1:
            shards.append(cur)
            cur = []
    report["hours"] = round(sum(u["length"] for u in units) / FPS / 3600, 2)
    return dict(format=pack_v2.FORMAT, source=source, repo=src.repo, revision=src.revision, max_episodes=None, pilot=pilot, whole=whole and not pilot,
                episodes=len(units), report=report, shards=shards, **(dict(pairs_sha256=pairs_sha256()) if source == PAIRED else {}))


def write_plan(store: Path, plan: dict) -> dict:
    from common import atomic_write_json
    if list((store / "reports").glob("*shard-*.json")):
        raise SystemExit(f"{store} has packed shards: remove it to plan again")
    (store / "meta").mkdir(parents=True, exist_ok=True)
    atomic_write_json(store / "meta" / "plan.json", plan)
    return dict(episodes=plan["episodes"], shards=len(plan["shards"]), **plan["report"])


def read_plan(store: Path) -> dict:
    """The store's plan. RuntimeError when raiden_pairs.csv is another file than the one it was made from: what is packed holds the old pairs."""
    if not (store / "meta" / "plan.json").exists():
        raise SystemExit(f"{store} has no plan yet")
    plan = json.loads((store / "meta" / "plan.json").read_text())
    if plan["source"] == PAIRED and plan.get("pairs_sha256") != (now := pairs_sha256()):
        raise RuntimeError(f"{store}: its plan was made from another list of pairs (sha256 {str(plan.get('pairs_sha256'))[:12]}) than {Path(PAIRS).name} is now "
                           f"({now[:12]}). Remove the store and plan it again, or put the old list back")
    return plan


# ---------- packing ----------
def pack_episode(job) -> dict:
    """pack_v2.pack_shard's worker. The length is the plan's, so joints, commands and pictures all end where the joints freeze."""
    import pack_v2
    from lerobot_io import decode_range
    _, u = job
    try:
        S, A = joints(Path(u["root"]) / u["data"], u["src_episode"])
        n, cut = u["length"], u["extra"].get("tail_cut", 0)
        if n + cut != len(S) or (cut and frozen_tail(S, A) != cut):
            raise ValueError(f"{len(S)} rows with a tail of {frozen_tail(S, A)}, the plan says {n} and a tail of {cut}")
        state, action = convert.yam(S[:n], A[:n], u["step"])
        frames = convert.grid(n, u["step"])
        jpegs, std = pack_v2.encode_frames(decode_range(Path(u["root"]) / u["video"][0], u["video"][1], n, u["fps"], 256, keep=frames))
    except Exception as e:                            # noqa: BLE001
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    return dict(episode=u["episode"], frames=frames, state=state, action=action, jpegs=jpegs, std=std, short=0)


def wrist_episode(job):
    """wrist_pair.pack_shard's worker: left, then right, both as stored."""
    import wrist_pair as WP
    from lerobot_io import decode_range
    _, u, rows, frames = job
    view = lambda i: decode_range(Path(u["root"]) / u["wrist"][i][0], u["wrist"][i][1], u["length"], u["fps"], 256, keep=frames)
    items, why = WP.each_side(u, rows, view)
    return u["episode"], items, [0, 0], why


def packed(store: Path, k: int) -> bool:
    import pack_v2
    import wrist_pair
    tar, table, report = pack_v2.shard_paths(store, k)
    return (report.exists() and table.exists() and tar.exists() and tar.stat().st_size == json.loads(report.read_text())["tar_bytes"]
            and wrist_pair.done(store, k))


def losses(store: Path, k: int, units: list[dict]) -> dict[int, str]:
    """{episode number in the source: why} of a packed shard: what is not in it, or lacks a wrist view."""
    import pack_v2
    import wrist_pair
    bad = {b["episode"]: b["error"] for b in json.loads(pack_v2.shard_paths(store, k)[2].read_text())["bad_episodes"]}
    wrist = json.loads(wrist_pair.report_path(store, k).read_text())["missing_why"]
    return {u["src_episode"]: f"not packed: {bad[u['episode']]}" if u["episode"] in bad else f"no wrist view: {wrist[str(u['episode'])]}"
            for u in units if u["episode"] in bad or str(u["episode"]) in wrist}


def todo(store: Path) -> list[int]:
    """The shards that are not packed, or not whole."""
    return [k for k, units in enumerate(read_plan(store)["shards"]) if not packed(store, k) or losses(store, k, units)]


def files(plan: dict, k: int) -> list[str]:
    return sorted({f for u in plan["shards"][k] for f in (u["data"], u["video"][0], *(v for v, _ in u["wrist"]))})


def pack(store: Path, raw: Path, k: int, workers: int) -> dict:
    """Shard k: the main frames and both wrist views. One that is packed but not whole is packed again."""
    import pack_v2
    import wrist_pair
    from sources import SOURCES
    t0, plan = time.time(), read_plan(store)
    units, main = [dict(u, root=str(raw)) for u in plan["shards"][k]], pack_v2.shard_paths(store, k)
    store_manifest.drop(store)
    if packed(store, k) and losses(store, k, units):
        wrist_pair.drop(store, k)
        main[2].unlink()
    for f in main:                                    # half-written files of a job that was killed
        for old in f.parent.glob(f.name + ".tmp*"):
            old.unlink()
    rep = pack_v2.pack_shard(SOURCES[plan["source"]], store, k, units, workers, packer=pack_episode)
    if not rep["episodes"]:
        main[2].unlink()                              # so that the next run tries again
        raise ValueError(f"no episode of shard {k} packs: {rep['bad_episodes'][0]['error']}")
    w = wrist_pair.pack_shard(plan["source"], store, k, units, workers, wrist_episode)
    return dict(shard=k, episodes=rep["episodes"], planned=len(units), rows=rep["frames"], both_wrists=w["with_both"], lost=losses(store, k, units),
                seconds=round(time.time() - t0))


def finish(store: Path) -> dict:
    """episodes, info, statistics and wrist list of a store with every shard whole, what the loader makes of it, and the manifest, last of all."""
    import pack_v2
    import paired
    import stats_v2
    import wrist_pair
    from load_options import LoadOptions
    from sources import SOURCES
    from v2_frames import V2Frames, V2Source
    plan, source = read_plan(store), store.name
    left = [k for k in range(len(plan["shards"])) if not packed(store, k)]
    lost = {e: why for k, units in enumerate(plan["shards"]) if k not in left for e, why in losses(store, k, units).items()}
    if plan["source"] != source or left or lost:
        raise SystemExit(f"{store}: the plan is of {plan['source']}, {len(left)} shards are not packed {left[:10]}, {len(lost)} episodes are not whole {lost}. "
                         "Pack them again; if a rollout cannot be packed, match the pairs again without it")
    if source == PAIRED:
        store_manifest.check(store.parent / TELEOP)   # its statistics are the ones to use
    store_manifest.drop(store)
    info = pack_v2.finalize(SOURCES[source], store, plan)
    t = pq.read_table(store / "meta" / "episodes.parquet")
    if strange := set(t.column_names) - STORE_COLUMNS:
        raise SystemExit(f"{store}: columns that do not belong in a store: {sorted(strange)}")
    info.update(units="joints in degrees, grippers 0 ... 100 (100 = open); left arm 0-6, right arm 7-13", pilot=plan["pilot"])
    told = {}
    if source == PAIRED:
        ok = t["success"].to_pylist()
        info.update(value_only=True, successes=sum(ok), failures=len(ok) - sum(ok), pairs=len(ok) // 2, labels="scored by the people who ran the policies")
    pack_v2.atomic_write_json(store / "meta" / "info.json", info)
    if source == PAIRED:
        told = dict(store=paired.check_store(store))
        if not plan["pilot"]:                         # from the packed table, not from the plan
            told["auroc"] = check_shortcuts([dict(r, task=r["instruction"], start=r["match_group"], bin=r["length_bin"]) for r in t.to_pylist()])
        st = stats_v2.borrowed(store, store.parent)
        pack_v2.atomic_write_json(store / "meta" / "stats.json", st)
    else:
        st = stats_v2.build(store)
        lo, hi = (np.array(st["keys"][source]["state"][p])[list(GRIPS)] for p in ("p01", "p99"))
        if lo.min() < 0 or hi.max() > 100 or hi.max() <= 1:
            raise SystemExit(f"grippers of {lo} ... {hi}, not of 0 ... 100")
    wrist = wrist_pair.info(source, store, WRIST_KEYS[source])
    rows = {}
    with store_manifest.unfinished(store):
        for split in ("train", "val"):
            if split not in t["split"].to_pylist():
                continue
            s = V2Source(V2Frames(source, split, root=store.parent, options=LoadOptions()))
            rows[split] = len(s)
            values = [s.outline(i)["value"] for i in np.linspace(0, len(s) - 1, 200).astype(int).tolist()]
            if any((v is None) != (source == TELEOP) for v in values) or s.f.value_only != (source == PAIRED):
                raise SystemExit(f"{source}: demonstrations must have no value data, and rollouts nothing else")
    store_manifest.write(store, source=source, pilot=plan["pilot"], episodes=len(t), rows=info["frames"], private=SOURCES[source].attribution)
    return dict(source=source, pilot=plan["pilot"], episodes=len(t), frames=info["frames"], hours=info["hours_native"], jpeg_gb=info["jpeg_gb"],
                blank=info["frames_std_below_2"], wrist={c: wrist[c] for c in ("coverage", "both", "near_blank_rows", "gb")}, samples=rows,
                inside=st.get("inside_share"), **told)


def sheet(store: Path, k: int, episodes: int = 6) -> tuple[bytes, list[str]]:
    """A PNG of evenly spaced episodes of a packed shard, five moments each, the last one the episode's last row: the top camera above the left and
    the right wrist's; and a line of text for each episode."""
    from PIL import Image

    import wrist_pair
    d = pq.read_table(store / "data" / f"shard-{k:04d}.parquet", columns=["episode", "jpeg_offset", "jpeg_size"])
    units, ep = {u["episode"]: u for u in read_plan(store)["shards"][k]}, d["episode"].to_numpy()
    es = np.unique(ep)[np.unique(np.linspace(0, len(np.unique(ep)) - 1, episodes).astype(int))].tolist()
    views = [(store / "frames" / f"shard-{k:04d}.tar", d["jpeg_offset"], d["jpeg_size"], 0, 0, 200)]
    for i, s in enumerate(wrist_pair.SIDES):
        tar, table = wrist_pair.paths(store, s, k)
        w = pq.read_table(table, columns=["wrist_offset", "wrist_size"])
        views.append((tar, w["wrist_offset"], w["wrist_size"], 100 * i, 200, 100))
    page, notes = Image.new("RGB", (1000, 310 * len(es)), "white"), []
    for i, e in enumerate(es):
        rows = np.flatnonzero(ep == e)
        for j, r in enumerate(rows[np.linspace(0, len(rows) - 1, 5).astype(int)].tolist()):
            for tar, off, size, x, y, side in views:
                if off[r].as_py() >= 0:
                    with open(tar, "rb") as f:
                        f.seek(off[r].as_py())
                        page.paste(Image.open(io.BytesIO(f.read(size[r].as_py()))).resize((side, side)), (200 * j + x, 310 * i + y))
        u = units[e]
        notes.append(f"line {i + 1}: episode {u['src_episode']}, {len(rows)} rows, {'win' if u['success'] else 'failure'}, tail cut "
                     f"{u['extra'].get('tail_cut', 0)} frames: {u['instructions'][0]}")
    b = io.BytesIO()
    page.save(b, "PNG")
    return b.getvalue(), notes


def tails_of(rows: list[dict], table: list[dict], path) -> dict[int, int]:
    """{rollout: frozen_tail} of the table's pairs, one data file after the other. path(name): where that file is."""
    by = {r["episode_index"]: data_file(r) for r in rows}
    return {e: frozen_tail(*joints(path(by[e]), e)) for e in sorted((p[s] for p in table for s in ("win", "failure")), key=lambda e: (by[e], e))}


def main():
    global PAIRS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job", choices=["pairs", "plan", "pack", "finish", "sheet", "all"])
    ap.add_argument("--source", choices=[TELEOP, PAIRED])
    ap.add_argument("--raw", type=Path, help="the source's files as on the Hub (plan, pack)")
    ap.add_argument("--root", type=Path, help="the folder that holds the stores. Private: never one that is uploaded")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pairs", type=Path, default=PAIRS, help="another list of pairs, for tests")
    ap.add_argument("--part", action="store_true", help="for tests: files that hold a part of the source")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    PAIRS = a.pairs                                   # what the plan is made from, and checked against
    if a.job == "pairs":
        print(json.dumps(check_shortcuts(sides(pairs())), indent=1))
        return
    if a.root is None or a.source is None or (a.raw is None and a.job in ("plan", "pack", "all")):
        ap.error("--source, --root and, for plan and pack, --raw are needed")
    store = outside_repo(a.root, "--root") / a.source
    if a.job in ("plan", "all"):
        rows, table = read_episodes(sorted((a.raw / "meta" / "episodes").rglob("*.parquet")), a.source), pairs() if a.source == PAIRED else []
        if a.pilot:
            rows, table = pilot_part(a.source, rows, table)
        print(json.dumps(write_plan(store, make_plan(a.source, rows, tails_of(rows, table, lambda f: a.raw / f), table, a.pilot,
                                                     whole=not (a.pilot or a.part)))), flush=True)
    if a.job in ("pack", "all"):
        for k in todo(store):
            print(json.dumps(pack(store, a.raw, k, a.workers)), flush=True)
    if a.job in ("finish", "all"):
        print(json.dumps(finish(store), indent=1), flush=True)
    if a.job in ("sheet", "all"):
        out = outside_repo(a.root, "--root") / f"{a.source}-sheets"
        out.mkdir(exist_ok=True)
        for k in range(len(read_plan(store)["shards"])):
            png, notes = sheet(store, k)
            (out / f"{k:04d}.png").write_bytes(png)
            print(*notes, sep="\n", flush=True)


if __name__ == "__main__":
    main()
