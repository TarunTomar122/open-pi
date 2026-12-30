# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Replay recorded SO-100/SO-101 episodes through a RUNNING sim_server.py and compare its joint targets with what the person did.

  uv run tools/so100_kit/replay_check.py --server http://127.0.0.1:8000 --data <datasets/v2/so100_v3> --episodes 10 --out replay.json
  uv run tools/so100_kit/replay_check.py --server ... --data <a LeRobot dataset folder> --front-key observation.images.front \
      --wrist-key observation.images.wrist                                       # your own recordings, before the arm ever moves

--data is one of
  a packed v2 store (datasets/v2/so100_v1, _v2, _v3, armnetbench: pack_v2.py's layout); --split val, the held-out episodes, by default
  a LeRobot dataset folder (format v2.0, v2.1 or v3.0; pictures in the Parquet files or in videos)

Every step sends the recorded pictures (front, wrist, the five past ones), the recorded joints and the task over HTTP exactly as
so100_client.py does, and gets a chunk. It is an open-loop check: the next step's input is the recording's, whatever the policy said, so
the numbers say whether the policy, the units, the signs and the cameras fit together. They are not a success rate.

What comes out (degrees; the gripper in 0 ... 100), also as JSON with --out:
  chunk      the raw chunks against the next 8 recorded targets, beside an arm that stands still
  blended    what blending.py would send at each step, for each --blend-k; 0 is the newest chunk alone, a new one every --exec-steps
    mae, hold_mae, corr   per joint: mean error, the error of standing still, and the correlation of the two trajectories
    corr_move             the same of target minus the position the chunk started from: corr is high for any policy that starts from the right
                          place, corr_move only for one that moves the right way. Averaged chunks started from several places, so theirs is
                          the average of these places by the same weights. Whole chunks have it too, and that is the number to judge an
                          arm by that the run never saw: an error near "standing still" can hide that the policy moves the wrong way
    gripper               shut or open (the middle of the recorded range), accuracy and the F1 score of "shut"
    jerk, true_jerk       smoothness, the mean third derivative (degrees a second cubed)
    clamped, true_clamped share of targets that the client's safety guard would have changed, and of the person's own commands
  disagree   how far two chunks, made one step apart, differ on the steps they share

The server may have been started for a new arm (--so100-arm degrees: the test nearest to a friend's arm) or for one recorded set (--robot-store,
--stats-key). Sets that count their joints another way than the server expects are turned into its units or left out, never sent as they are.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
V2_DATA = HERE.parents[1] / "stages" / "06-v2-data"
sys.path[:0] = [str(HERE), str(V2_DATA)]
from blending import BLEND_K, JOINTS, N, ChunkBlender, SafetyGuard, jerk  # noqa: E402
from so100_client import BLANK_STD, HALF_RANGE, TAGS, History, PolicyServer, arm_limits, from_slots, prepare  # noqa: E402

FORMAT = "open-pi so100 replay 1"
RATE = 5.0
DEG = HALF_RANGE / 100            # degrees in one unit of a joint counted in percent of its range


@dataclass
class Episode:
    """One recorded episode on the policy's grid: state, action [n, 6] in the recording's units; front(i), wrist(i) give step i's
    pictures as RGB (wrist: None without one)."""
    name: str
    key: str                       # its set
    task: str
    rate: float
    state: np.ndarray
    action: np.ndarray
    front: object
    wrist: object


# ---------- a packed v2 store ----------
def _picture(tar: Path, offset: int, size: int) -> np.ndarray:
    with open(tar, "rb") as f:
        f.seek(offset)
        return np.asarray(Image.open(io.BytesIO(f.read(size))).convert("RGB"))


def store_episodes(store: Path, split: str = "val", sets=None) -> list[dict]:
    """The rows of the store's episode table to choose from."""
    import pyarrow.parquet as pq
    rows = pq.read_table(store / "meta" / "episodes.parquet").to_pylist()
    return [r for r in rows if (split == "all" or r["split"] == split) and (not sets or r["stats_key"] in sets or r["set"] in sets)]


def store_episode(store: Path, r: dict) -> Episode:
    import pyarrow.parquet as pq
    only = [("episode", "=", r["episode"])]
    name = f"shard-{r['shard']:04d}"
    t = pq.read_table(store / "data" / f"{name}.parquet", filters=only).sort_by("row")
    cols = {c: np.asarray(t[c].combine_chunks().flatten().to_numpy()).reshape(len(t), -1) for c in ("state", "action")}
    off, size, rows = (t[c].to_numpy() for c in ("jpeg_offset", "jpeg_size", "row"))
    wrist = {}
    if (store / "wrist" / f"{name}.parquet").exists():
        w = pq.read_table(store / "wrist" / f"{name}.parquet", filters=only)
        wrist = {int(k): (int(o), int(s)) for k, o, s in zip(w["row"].to_pylist(), w["wrist_offset"].to_pylist(), w["wrist_size"].to_pylist()) if o >= 0 and s > 0}
    side = lambda i: _picture(store / "wrist" / f"{name}.tar", *wrist[int(rows[i])]) if int(rows[i]) in wrist else None
    return Episode(f"{r['stats_key']} #{r['episode']}", r["stats_key"], r["instruction"] or "", r["fps"] / r["step"], from_slots(cols["state"]).astype(np.float64),
                   from_slots(cols["action"]).astype(np.float64), lambda i: _picture(store / "frames" / f"{name}.tar", int(off[i]), int(size[i])), side)


def store_units(store: Path, keys, calib: str | None) -> dict[str, str]:
    """{set: degrees | percent | old | a reason to leave it out}, by so100_calib.py's verdicts: from the file given or found where the loader finds
    it, else measured on the store now (the tables only)."""
    import so100_calib as K
    import v2_frames as F
    from load_options import LoadOptions
    from sources import SOURCES
    source = json.loads((store / "meta" / "info.json").read_text())["source"]
    if SOURCES[source].embodiment != "so100":
        raise SystemExit(f"{store} holds {SOURCES[source].embodiment}, not SO-100/SO-101 arms")
    if SOURCES[source].kind != "community":                 # ArmnetBench: LeRobot's present calibration, in degrees
        return {k: "degrees" for k in keys}
    stats = json.loads((store / "meta" / "stats.json").read_text())
    found = Path(LoadOptions.from_env().resolved(store.resolve().parent).calib or "none")      # as the loader: OPI_V2_SO100_CALIB, else <data root>/derived/...
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(calib) if calib else found
        if not file.exists():
            if calib:
                raise SystemExit(f"no {calib}")
            print("no so100_calib.json beside the store: measuring which way its sets count", flush=True)
            file = Path(tmp) / "calib.json"
            file.write_text(json.dumps(K.document(*K.decide(K.measure(K.set_rows(store))))))
        said, turned = K.load_verdicts(file), K.load_flips(file)
        out = {}
        for k in keys:
            v = said.get(k, "not in the verdict file")
            out[k] = ("old" if v == "keep" else f"left out by the calibration check: {v}" if v != "flip" else
                      "left out: its elbow counts the other way too" if list(turned[k]) != [1] else
                      "percent" if F.so100_percent(str(file), source, k, stats) else "degrees")
        return out


# ---------- a LeRobot dataset ----------
def lerobot_episode(ds, e: int, front: str, wrist: str | None, key: str) -> Episode:
    """One episode of a lerobot_io.LeRobotSet on the 5 Hz grid, as pack_v2.py packs one: every step-th frame, with the last command of the step."""
    import lerobot_io as L
    from convert import so100
    step = max(1, round(ds.fps / RATE))
    cams = [c for c in (front, wrist) if c]
    kind = {c: ds.features[c]["dtype"] for c in cams}
    t = ds.table(e, ["observation.state", "action"] + [c for c in cams if kind[c] == "image"])
    state, action = (L.column(t, c) for c in ("observation.state", "action"))
    if state.shape[1] != N or action.shape[1] != N:
        raise SystemExit(f"{ds.root}: {state.shape[1]} joints in the state and {action.shape[1]} in the action; one SO arm has {N}")
    s7, a7 = so100(state, action, step)[:2]
    rows = np.arange(0, len(state), step)[:len(s7)]

    @lru_cache(maxsize=4)
    def frames(cam):
        if kind[cam] == "image":
            return [np.asarray(Image.open(io.BytesIO(x["bytes"]) if x.get("bytes") else ds.root / x["path"]).convert("RGB")) for x in t[cam].take(rows).to_pylist()]
        path, t0 = ds.video(e, cam)
        return L.decode_range(path, t0, len(state), ds.fps, 256, keep=rows)
    task = (ds.episode(e)["tasks"] or [""])[0]
    return Episode(f"{key} #{e}", key, task, ds.fps / step, from_slots(np.asarray(s7)).astype(np.float64), from_slots(np.asarray(a7)).astype(np.float64),
                   lambda i: frames(front)[i], (lambda i: frames(wrist)[i]) if wrist else (lambda i: None))


# ---------- units ----------
def served(info: dict) -> tuple[str | None, str | None]:
    """(how the server's new arm counts, or None; the recorded set it serves, or None)"""
    v = info.get("v2") or {}
    if v.get("embodiment") not in TAGS:
        raise SystemExit(f"this server serves the robot {v.get('embodiment')!r}, not an SO-100/SO-101: start it with --robot so101 --so100-arm degrees")
    key = str(v.get("stats_key") or "")
    return (key.removeprefix("new arm, "), None) if key.startswith("new arm, ") else (None, key)


def factor(units: str, key: str, new: str | None, one: str | None) -> tuple[np.ndarray, np.ndarray] | str:
    """(what the recording's arm joints are multiplied by for the server, what the server's are for degrees), or why the set cannot be sent."""
    same = np.ones(5)
    if units not in ("degrees", "percent", "old"):
        return units
    if one is not None:
        return (same, DEG if units == "percent" else same) if key == one else f"the server serves {one}"
    if (units == "old") != (new == "old"):
        return (f"it counts by {'the calibration from before June 2025' if units == 'old' else 'the present calibration'}, the server was started with "
                f"--so100-arm {new} (use {'old' if units == 'old' else 'degrees'})")
    if new == "old":
        return same, same
    into = {("degrees", "degrees"): same, ("percent", "percent"): same, ("percent", "degrees"): DEG, ("degrees", "percent"): 1 / DEG}[units, new]
    return into, DEG if new == "percent" else same


# ---------- the replay ----------
def replay(ep: Episode, server, scale, seconds, wrist_on: bool, max_steps: int | None = None, seed: int = 0) -> dict:
    """The server's chunk at every step of one episode: dict(state, action [n, 6], chunks [n, 8, 6]) in the server's units, and the
    answer times. n: the steps with a chunk; `action` goes on to the episode's end."""
    into = np.r_[scale, 1.0]
    state, action = ep.state * into, ep.action * into
    n = min(len(state), max_steps or len(state))
    history, server.rng = History(seconds, 0.5 / ep.rate), np.random.default_rng(seed)
    chunks, secs, views = [], [], 0
    for i in range(n):
        pic, side = prepare(ep.front(i)), ep.wrist(i) if wrist_on else None
        side = prepare(side) if side is not None else None
        side = side if side is not None and side.std() >= BLANK_STD else None
        t = i / ep.rate
        history.push(t, pic)
        got = server.act(pic, side, *history.past(t), state[i], ep.task, i, ep.name)
        if got["nonfinite"]:
            raise SystemExit(f"{ep.name} step {i}: the model gave {got['nonfinite']} infinite or missing numbers")
        chunks.append(got["chunk"])
        secs.append(got["seconds"])
        views += got["wrist"]
    return dict(state=state[:n], action=action, chunks=np.stack(chunks), seconds=secs, wrist_steps=views)


def through_blender(r: dict, k: float, every: int, horizon: int, guard: SafetyGuard):
    """(the target blending.py gives at each step [n, 6], the position the newest chunk started from [n, 6], the positions that the blended chunks started
    from, blended alike [n, 6]: what a policy that stands still would be sent, how many targets the guard changed): the client's loop with
    answers that take no time."""
    b, still, out, base, start, changed = ChunkBlender(k), ChunkBlender(k), [], [], [], 0
    guard.reset(r["state"][0])
    for i in range(len(r["chunks"])):
        if i % every == 0:
            b.add(r["chunks"][i][:horizon], i)
            still.add(np.tile(r["state"][i], (horizon, 1)), i)
        x = b.get(i)
        changed += bool(guard.filter(x, r["state"][i], i)[1].any())
        out.append(x)
        base.append(r["state"][i - i % every])
        start.append(still.get(i))
    return np.stack(out), np.stack(base), np.stack(start), changed


def person_clamped(r: dict, guard: SafetyGuard) -> int:
    """How many of the person's own commands the guard would have changed."""
    guard.reset(r["state"][0])
    return sum(bool(guard.filter(r["action"][i], r["state"][i], i)[1].any()) for i in range(len(r["chunks"])))


def corr(parts, pool=False) -> list:
    """Per joint, the correlation over (prediction, truth) pairs [n, 6], each episode's mean taken out; None for a joint that does not move.
    pool: one number for all joints together."""
    a, b = (np.concatenate([p[k] - p[k].mean(0) for p in parts]) for k in (0, 1))
    if pool:
        a, b = a.reshape(-1, 1), b.reshape(-1, 1)
    d = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return [round(float(x), 4) if s > 1e-9 else None for x, s in zip((a * b).sum(0) / np.maximum(d, 1e-12), d)]


def named(x, digits=3) -> dict:
    return {j: None if v is None or not math.isfinite(v) else round(float(v), digits) for j, v in zip(JOINTS, x)}


def gripper_scores(pred, true, hold) -> dict | None:
    """Shut (below the middle of the recorded 5% ... 95% range) or open, against the recorded command. None: it was hardly used."""
    lo, hi = np.percentile(true, [5, 95])
    if hi - lo < 5:
        return None
    mid = (lo + hi) / 2

    def f1(x):
        p, t = x < mid, true < mid
        hit = (p & t).sum()
        return round(float(2 * hit / max(1, p.sum() + t.sum())), 4)
    return dict(shut_below=round(float(mid), 2), accuracy=round(float(((pred < mid) == (true < mid)).mean()), 4), f1_shut=f1(pred), hold_f1_shut=f1(hold),
                shut_share=round(float((true < mid).mean()), 4))


def score(runs: list[dict], ks, exec_steps: int, horizon: int, rate: float, most, limits, deg) -> dict:
    """The report's numbers over all episodes. deg: from the server's units to degrees."""
    d = np.r_[deg, 1.0]
    err, hold, dis, moves = [], [], [], []
    for r in runs:
        n = len(r["chunks"])
        at = np.arange(n)[:, None] + np.arange(horizon)
        ok = at < len(r["action"])
        true = r["action"][np.minimum(at, len(r["action"]) - 1)]
        err.append((np.abs(r["chunks"][:, :horizon] - true) * d)[ok])
        hold.append((np.abs(r["state"][:, None] - true) * d)[ok])
        moves.append(tuple(((x - r["state"][:, None]) * d)[ok] for x in (r["chunks"][:, :horizon], true)))
        if n > 1:
            dis.append((np.abs(r["chunks"][:-1, 1:horizon] - r["chunks"][1:, :horizon - 1]) * d).reshape(-1, N))
    mae, still = np.concatenate(err).mean(0), np.concatenate(hold).mean(0)
    out = dict(chunk=dict(mae=named(mae), hold_mae=named(still), arm_mae=round(float(mae[:5].mean()), 3), arm_hold_mae=round(float(still[:5].mean()), 3),
                          corr_move=named_corr(corr(moves)), arm_corr_move=corr([(p[:, :5], t[:, :5]) for p, t in moves], pool=True)[0]),
               disagree=named(np.concatenate(dis).mean(0)) if dis else None, blended={})
    for k in ks:
        every = 1 if k else exec_steps
        got = [(through_blender(r, k, every, horizon, SafetyGuard(most, *limits)), r) for r in runs]
        pred = [x[0] * d for x, _ in got]
        base, start = ([x[j] * d for x, _ in got] for j in (1, 2))
        true = [r["action"][:len(r["chunks"])] * d for _, r in got]
        P, B, A = (np.concatenate(x) for x in (pred, base, true))
        e, h = np.abs(P - A).mean(0), np.abs(B - A).mean(0)
        smooth = lambda x: named(np.nanmean([jerk(y, rate) for y in x], 0) if any(len(y) > 3 for y in x) else np.full(N, np.nan), 1)
        out["blended"][f"{k:g}"] = dict(new_chunk_every=every, mae=named(e), hold_mae=named(h), arm_mae=round(float(e[:5].mean()), 3), arm_hold_mae=round(float(h[:5].mean()), 3),
                                        beats_standing_still={j: bool(x < y) for j, x, y in zip(JOINTS, e, h)}, corr=named_corr(corr(list(zip(pred, true)))),
                                        corr_move=named_corr(corr([(p - b, t - b) for p, b, t in zip(pred, start, true)])), gripper=gripper_scores(P[:, 5], A[:, 5], B[:, 5]),
                                        jerk=smooth(pred), true_jerk=smooth(true), clamped=round(sum(x[3] for x, _ in got) / len(P), 4),
                                        true_clamped=round(sum(person_clamped(r, SafetyGuard(most, *limits)) for r in runs) / len(P), 4))
    return out


def named_corr(x) -> dict:
    return dict(zip(JOINTS, x))


def table(doc: dict) -> str:
    f = lambda x, p=2: "      -" if x is None else f"{x:7.{p}f}"
    row = lambda name, d, p=2: f"  {name:<26}" + " ".join(f(d[j], p) for j in JOINTS) if d else ""
    lines = [f"== {doc['episodes']} episodes of {len(doc['sets'])} sets, {doc['steps']} steps | {doc['server']['ckpt']} step {doc['server']['step']} | wrist view on {100 * doc['wrist_share']:.0f}% of steps "
             f"| answer {1000 * doc['answer_seconds']['median']:.0f} ms (95%: {1000 * doc['answer_seconds']['p95']:.0f})", " " * 28 + " ".join(f"{j[-7:]:>7}" for j in JOINTS)]
    c = doc["chunk"]
    lines += ["whole chunks (degrees; gripper 0 ... 100)", row("error", c["mae"]), row("standing still", c["hold_mae"]), row("correlation of the move", c["corr_move"])]
    for k, b in doc["blended"].items():
        lines += [f"sent to the arm with --blend-k {k} (a new chunk every {b['new_chunk_every']})", row("error", b["mae"]), row("standing still", b["hold_mae"]), row("correlation", b["corr"]),
                  row("correlation of the move", b["corr_move"]), row("jerk", b["jerk"], 0), row("the person's jerk", b["true_jerk"], 0)]
        if b["gripper"]:
            g = b["gripper"]
            lines.append(f"  gripper shut or open: accuracy {g['accuracy']:.2f}, F1 {g['f1_shut']:.2f} (standing still {g['hold_f1_shut']:.2f})")
        lines.append(f"  better than standing still on {sum(b['beats_standing_still'].values())} of {N} joints; the safety guard would change {100 * b['clamped']:.1f}% of targets "
                     f"({100 * b['true_clamped']:.1f}% of the person's own commands)")
    return "\n".join(x for x in lines if x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--wait", type=float, default=600)
    ap.add_argument("--compress", action="store_true")
    ap.add_argument("--data", required=True, help="a packed v2 store of SO-100/101 arms, or a LeRobot dataset folder")
    ap.add_argument("--split", default="val", choices=["val", "train", "all"], help="of a packed store (default val: held out)")
    ap.add_argument("--sets", default=None, help="only these sets of a packed store, comma-separated (<owner>/<set>)")
    ap.add_argument("--episodes", type=int, default=10, help="how many, spread evenly over what there is")
    ap.add_argument("--max-steps", type=int, default=None, help="only the first steps of each episode")
    ap.add_argument("--calib", default=None, help="so100_calib.json (default: beside the store, else measured now)")
    ap.add_argument("--front-key", default=None, help="LeRobot dataset: the front camera's feature (default: its first camera)")
    ap.add_argument("--wrist-key", default=None, help="LeRobot dataset: the wrist camera's feature (default: one with \"wrist\" in its name)")
    ap.add_argument("--units", default="degrees", choices=["degrees", "percent", "old"], help="LeRobot dataset: how it counts the joints")
    ap.add_argument("--no-wrist", action="store_true", help="do not send the wrist pictures")
    ap.add_argument("--blend-k", type=float, nargs="+", default=[BLEND_K, 0.01, 0.0], help="the blendings to compare (no extra calls)")
    ap.add_argument("--exec-steps", type=int, default=4, help="for --blend-k 0: steps between two chunks")
    ap.add_argument("--max-step-deg", type=float, default=5, help="for the share of targets the guard would change (the client's default: 5)")
    ap.add_argument("--max-step-gripper", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="save the report as this JSON file")
    a = ap.parse_args(argv)
    root = Path(a.data).expanduser()
    packed = (root / "meta" / "episodes.parquet").is_file()
    if not packed and not (root / "meta" / "info.json").exists():
        raise SystemExit(f"{root}: neither a packed v2 store (meta/episodes.parquet) nor a LeRobot dataset (meta/info.json)")
    server = PolicyServer(a.server, a.wait, compress=a.compress)
    try:
        new, one = served(server.info)
        v = server.info["v2"]
        horizon = int(v["horizon"])
        if packed:
            rows = store_episodes(root, a.split, set(a.sets.split(",")) if a.sets else None)
            if not rows:
                raise SystemExit(f"{root}: no episode of split {a.split}" + (f" in {a.sets}" if a.sets else ""))
            units = store_units(root, sorted({r["stats_key"] for r in rows}), a.calib)
            load = lambda r: store_episode(root, r)
            key_of = lambda r: r["stats_key"]
        else:
            from lerobot_io import LeRobotSet
            info = json.loads((root / "meta" / "info.json").read_text())
            cams = [k for k, f in info["features"].items() if f["dtype"] in ("video", "image")]
            wrist = a.wrist_key or next((c for c in cams if "wrist" in c), None)
            front = a.front_key or next((c for c in cams if c != wrist), None)
            if front not in cams or wrist not in (None, *cams):
                raise SystemExit(f"{root} has the cameras {', '.join(cams) or '(none)'}: name them with --front-key and --wrist-key")
            print(f"front camera {front}, wrist camera {wrist or '(none)'}; joints in {a.units}", flush=True)
            ds = LeRobotSet(root, tuple(c for c in (front, wrist) if c and info["features"][c]["dtype"] == "video"))
            rows, units = [e["episode_index"] for e in ds.episodes], {root.name: a.units}
            load = lambda e: lerobot_episode(ds, e, front, wrist, root.name)
            key_of = lambda e: root.name
        ways = {k: factor(u, k, new, one) for k, u in units.items()}
        out_of = {k: w for k, w in ways.items() if isinstance(w, str)}
        for k, why in sorted(out_of.items())[:5]:
            print(f"left out: {k}: {why}", flush=True)
        if len(out_of) > 5:
            print(f"left out: {len(out_of) - 5} more sets", flush=True)
        rows = [r for r in rows if key_of(r) not in out_of]
        if not rows:
            raise SystemExit("no episode is left that this server can be compared on (the reasons are above)")
        rows = [rows[int(i)] for i in np.unique(np.linspace(0, len(rows) - 1, min(a.episodes, len(rows))).astype(int))]
        runs, names, rate = [], [], RATE
        deg = next(iter(ways[key_of(r)][1] for r in rows))
        for j, r in enumerate(rows):
            t0, ep = time.time(), load(r)
            rate = ep.rate
            if abs(rate - float(v["fps"])) > 0.5:
                print(f"left out: {ep.name}: {rate:g} steps a second, the server's policy has {v['fps']:g}", flush=True)
                continue
            runs.append(replay(ep, server, ways[key_of(r)][0], v["past_seconds"], bool(v["wrist"]) and not a.no_wrist, a.max_steps, a.seed + j))
            names.append(dict(name=ep.name, set=ep.key, units=units[ep.key], task=ep.task, steps=len(runs[-1]["chunks"])))
            print(f"[{j + 1}/{len(rows)}] {ep.name}: {names[-1]['steps']} steps in {time.time() - t0:.0f} s, {ep.task!r}", flush=True)
        if not runs:
            raise SystemExit("no episode could be replayed")
    finally:
        server.close()
    unit = np.r_[deg, 1.0]
    steps, secs = sum(n["steps"] for n in names), np.concatenate([r["seconds"] for r in runs])
    # the guard's limits belong to the present calibration; an arm of the old one is only checked for its speed
    limits = (-1e4, 1e4) if any(n["units"] == "old" for n in names) else arm_limits("degrees" if np.all(deg == 1) else "percent")
    doc = dict(format=FORMAT, server={k: server.info.get(k) for k in ("ckpt", "step", "weights", "run_id", "v2")}, data=root.name, split=a.split if packed else None,
               episodes=len(runs), steps=steps, sets=sorted({n["set"] for n in names}), left_out=out_of, joints=list(JOINTS), units="degrees, gripper 0 ... 100", rate=rate,
               wrist_share=round(sum(r["wrist_steps"] for r in runs) / steps, 4), answer_seconds=dict(median=round(float(np.median(secs)), 4), p95=round(float(np.percentile(secs, 95)), 4)),
               **score(runs, a.blend_k, a.exec_steps, horizon, rate, np.r_[np.full(5, a.max_step_deg), a.max_step_gripper] / unit, limits, deg), per_episode=names)
    print(table(doc))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
