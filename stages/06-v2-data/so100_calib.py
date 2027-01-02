# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Which way the shoulder and elbow of each community SO-100/101 set count: one verdict per set.

LeRobot's first SO-100 calibration ("old") counts shoulder_lift and elbow_flex from a fixed pose: folded they
read about 190 and 180, and both fall as the arm reaches out. The newer one ("new", so100_follower and
so101_follower) counts from the middle of each joint's range, folded about -100 and +100, and shoulder_lift
rises as the arm reaches out. A few people's arms count both joints the other way (folded about -10 and 0, both
rise). The offset does not matter to us: every set is scaled with its own statistics (stats_v2.py). The
direction does: a joint that counts the other way gives the model the opposite meaning for its slot.

Three votes on shoulder_lift, from the packed rows alone:
  corr    the correlation of shoulder_lift with elbow_flex, once |corr| >= --min-corr: they rise and fall
          together in the old way (+) and against each other in the new one (-)
  range   where shoulder_lift lives: past LIFT_OLD in the old way, below LIFT_NEW in the new one
  pitch   the gripper keeps its tilt while the arm reaches, so over one second the changes of lift, elbow and
          wrist_flex cancel: -lift + elbow + wrist in the old way, +lift + elbow + wrist in the new one. The
          vote goes to the sum that varies less, once the other varies PITCH_MARGIN times as much
|corr| >= STRONG_CORR decides alone; under it two votes must agree and be more than those against (a set with a
quiet wrist, or one that spends its time over a board, has a weak correlation and still a plain range and tilt).
An arm whose joints both count the other way has the old correlation and range; it starts its episodes folded
at FOLDED_LOW or less on both, and +lift - elbow + wrist varies less than -lift + elbow + wrist. Here too one sum must vary
PITCH_MARGIN times as much as the other: between the two such a set is unsure, for both joints hang on it.

The verdicts, against the reference, the old calibration (most frames count its way, and sources.Source.turn turns
ArmnetBench to it):
  keep    every joint counts as the reference does
  flip    `slots`, the joints that count the other way: [1] shoulder_lift, [1, 2] with elbow_flex
  unsure  the votes do not settle it
  bad     the recorded targets do not lead to the next state (another unit or calibration for the two, a joint
          that jumps by a turn, a target that is no command): row r's target against row r + 1's state, each
          joint's mean taken out, the five joints together: correlation above FOLLOW_CORR, slope in FOLLOW_SLOPE,
          and no joint WRAP or more apart on over WRAP_SHARE of the rows
The loader turns the slots of a flip over (after scaling, in state and action) with OPI_V2_SO100_CALIB=<the
json>, and leaves out bad sets always and unsure ones unless OPI_V2_SO100_UNSURE=keep. Nothing is turned over
without the file.

  uv run stages/06-v2-data/so100_calib.py --data <datasets/v2> --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sources import SIM_SOURCES, SOURCES  # noqa: E402

FORMAT = "open-pi so100 calibration 2"
FORMATS = (FORMAT, "open-pi so100 calibration 1")     # 1 (before 26 Dec): by the correlation alone, one slot list
RULE = "votes of corr(lift, elbow), the lift's range and the gripper's tilt; both joints reversed: folded low and the tilt, unsure if close; targets must follow"
SLOTS = (1,)              # the slots a "flip" turns over unless its entry says otherwise: shoulder_lift
LIFT, ELBOW, WRIST = 1, 2, 3
MIN_CORR, STRONG_CORR = 0.5, 0.8
LIFT_OLD, LIFT_NEW = 105.0, -40.0
PITCH_MARGIN = 1.2
FOLDED_LOW = 30.0
LAG = 5                   # rows between the two readings of the pitch vote: one second
FOLLOW_CORR, FOLLOW_SLOPE, FOLLOW_ROWS = 0.9, (0.8, 1.25), 50
WRAP, WRAP_SHARE = 180.0, 0.01
MAX_FRAMES = 20_000       # frames per set used for the correlation (evenly spaced)


UNITS_FILE = "so100_units.json"       # so100_v4_pack.py's {set: degrees | percent}, from the uploader's own rows


def units_reader(store: Path):
    """For so100_v4 a function (stats key, states, episode of each row) -> degrees | percent | unsure: what so100_units.py read when the set was
    packed, else what it reads off the packed rows. A simulated store is in degrees: it is written so, and has no servo steps to read. None for the
    other stores, whose units stay "unknown" under 100."""
    if store.name in SIM_SOURCES:
        return lambda *_: "degrees"
    if store.name != "so100_v4":
        return None
    import so100_units
    f = store / "meta" / UNITS_FILE
    said = json.loads(f.read_text()) if f.exists() else {}
    return lambda k, S, ep: said.get(k.partition("/")[2]) or so100_units.units(S, ep)[0]


def set_rows(store: Path, max_frames: int = MAX_FRAMES) -> dict[str, dict]:
    """{stats key: dict(robot, episodes, frames, state, first, step, target, after)} for every set of a packed
    community store, all splits: frames counts every row, state [n, 7] float64 holds at most max_frames evenly
    spaced ones, first [episodes, 7] each episode's first state, step [m, 3] the changes of lift, elbow and wrist_flex over
    LAG rows, and target, after [k, 5] row r's arm targets and row r + 1's arm state. so100_v4's also say their units (units_reader)."""
    et = pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "shard", "stats_key", "robot"])
    key_of = dict(zip(et["episode"].to_pylist(), et["stats_key"].to_pylist()))
    robot = dict(zip(et["stats_key"].to_pylist(), et["robot"].to_pylist()))
    n_eps: dict[str, int] = {}
    for k in key_of.values():
        n_eps[k] = n_eps.get(k, 0) + 1
    parts: dict[str, list] = {}
    for shard in sorted(set(et["shard"].to_pylist())):
        t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "row", "state", "action"])
        t = t.sort_by([("episode", "ascending"), ("row", "ascending")])
        ep = t["episode"].to_numpy()
        S, A = (t[c].combine_chunks().flatten().to_numpy().reshape(len(t), -1) for c in ("state", "action"))
        keys = np.array([key_of.get(int(e), "") for e in ep], object)
        for k in sorted(set(keys.tolist()) - {""}):     # sorted: the same stores give the same file
            at = keys == k
            parts.setdefault(k, []).append((S[at], A[at, :5], ep[at]))
    out, units_of = {}, units_reader(store)
    for k, p in parts.items():
        S, A, ep = (np.concatenate([x[j] for x in p]) for j in range(3))
        said = dict(units=units_of(k, S, ep)) if units_of else {}
        S = S.astype(np.float64)
        total = len(S)
        far = np.flatnonzero(ep[LAG:] == ep[:-LAG])
        near = np.flatnonzero(ep[1:] == ep[:-1])
        out[k] = dict(robot=robot.get(k, ""), episodes=n_eps.get(k, 0), frames=total,
                      state=S[np.linspace(0, total - 1, max_frames).astype(int)] if total > max_frames else S,
                      first=S[np.r_[True, ep[1:] != ep[:-1]]], step=(S[far + LAG] - S[far])[:, [LIFT, ELBOW, WRIST]],
                      target=A[near].astype(np.float64), after=S[near + 1, :5], **said)
    return out


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 1e-12 else 0.0


def tilt(step: np.ndarray) -> dict[str, float]:
    """{signs of lift and elbow: how much the gripper's tilt varies over LAG rows if they count that way}, from the changes
    [n, 3] of lift, elbow and wrist_flex (rms, their units). "-+" is the old calibration, "++" the new one."""
    s = {"+": 1, "-": -1}
    return {a + b: round(float(np.sqrt(np.mean((s[a] * step[:, 0] + s[b] * step[:, 1] + step[:, 2]) ** 2))), 3) if len(step) else 0.0
            for a in "-+" for b in "+-"}


def follows(target: np.ndarray, after: np.ndarray) -> dict:
    """Do the targets [n, 5] lead to the states one row later [n, 5]? follow (corr, slope of the target on the
    state) and apart, the largest share of a joint's rows WRAP or more apart."""
    if len(target) < FOLLOW_ROWS:
        return dict(follow_corr=None, follow_slope=None, apart=None)
    off = target - after
    apart = float((np.abs(off - np.median(off, 0)) >= WRAP).mean(0).max())
    a, s = target - target.mean(0), after - after.mean(0)
    ss = float((s * s).sum())
    return dict(follow_corr=round(corr(a.ravel(), s.ravel()), 4), follow_slope=round(float((a * s).sum()) / ss, 4) if ss > 1e-12 else 0.0,
                apart=round(apart, 4))


def measure(rows: dict[str, dict]) -> dict[str, dict]:
    """Per set: the correlation, how much each joint moves (p01 ... p99, its own units), the pose its episodes start in,
    the gripper's tilt under each pair of signs, whether its targets lead to the next state, and a guess of
    the units (degrees when a joint goes past +-100, else unknown; for so100_v4 what its servo steps say)."""
    out = {}
    for k, r in rows.items():
        S = r["state"]
        lo, hi = np.percentile(S[:, :5], 1, axis=0), np.percentile(S[:, :5], 99, axis=0)
        out[k] = dict(robot=r["robot"], episodes=r["episodes"], frames=int(r.get("frames", len(S))), sampled=int(len(S)),
                      corr=round(corr(S[:, LIFT], S[:, ELBOW]), 4),
                      lift_p01=round(float(lo[LIFT]), 2), lift_p99=round(float(hi[LIFT]), 2),
                      lift_median=round(float(np.median(S[:, LIFT])), 2),
                      elbow_p01=round(float(lo[ELBOW]), 2), elbow_p99=round(float(hi[ELBOW]), 2),
                      lift_first=round(float(np.median(r["first"][:, LIFT])), 2), elbow_first=round(float(np.median(r["first"][:, ELBOW])), 2),
                      tilt=tilt(r["step"]), **follows(r["target"], r["after"]),
                      units=r.get("units") or ("degrees" if np.abs(S[:, :5]).max() > 100.5 else "unknown"))
    return out


def votes(v: dict, min_corr: float = MIN_CORR) -> dict[str, int]:
    """{corr, range, pitch: +1 the lift counts the old way, -1 the new way, 0 it cannot tell}."""
    old, new = v["lift_p99"] > LIFT_OLD and v["lift_p01"] > LIFT_NEW, v["lift_p01"] < LIFT_NEW and v["lift_p99"] <= LIFT_OLD
    a, b = v["tilt"]["-+"], v["tilt"]["++"]
    return dict(corr=int(np.sign(v["corr"])) if abs(v["corr"]) >= min_corr else 0, range=int(old) - int(new),
                pitch=1 if b > PITCH_MARGIN * a else -1 if a > PITCH_MARGIN * b else 0)


def directions(v: dict, min_corr: float = MIN_CORR) -> tuple[int, int]:
    """(shoulder_lift, elbow_flex) of one measured set: +1 as the old calibration counts, -1 the other way; lift 0:
    not settled."""
    x = votes(v, min_corr)
    n = sum(x.values())
    lift = x["corr"] if abs(v["corr"]) >= max(STRONG_CORR, min_corr) else int(np.sign(n)) if max(list(x.values()).count(1), list(x.values()).count(-1)) >= 2 else 0
    if lift > 0 and v["lift_p99"] > LIFT_OLD and max(v["lift_first"], v["elbow_first"]) < FOLDED_LOW:
        usual, both = v["tilt"]["-+"], v["tilt"]["+-"]
        return (-1, -1) if usual > PITCH_MARGIN * both else (lift if both > PITCH_MARGIN * usual else 0, 1)
    return lift, 1


def fault(v: dict) -> str | None:
    """Why the set's targets are not commands of its own arm, or None."""
    if v["follow_corr"] is None:
        return None
    if v["apart"] > WRAP_SHARE:
        return "wraps"
    if not (v["follow_corr"] > FOLLOW_CORR and FOLLOW_SLOPE[0] <= v["follow_slope"] <= FOLLOW_SLOPE[1]):
        return "targets do not lead to the state"
    return None


def decide(sets: dict[str, dict], reference: int = 1, min_corr: float = MIN_CORR) -> tuple[int, dict]:
    """(reference sign, sets with a verdict, and `slots` on the sets to flip). The reference is the shoulder_lift direction
    that counts as right: +1 the old calibration's, -1 the new one's."""
    out = {}
    for k, v in sets.items():
        (lift, elbow), why = directions(v, min_corr), fault(v)
        slots = [s for s, d in ((LIFT, lift * reference), (ELBOW, elbow)) if d < 0]
        verdict = "bad" if why else "unsure" if not lift or v.get("units") == "unsure" else "flip" if slots else "keep"
        out[k] = dict(v, verdict=verdict, **(dict(slots=slots) if verdict == "flip" else {}), **(dict(why=why) if why else {}))
    return reference, out


def document(reference: int, sets: dict[str, dict], min_corr: float = MIN_CORR) -> dict:
    """The verdict file."""
    return dict(format=FORMAT, reference_sign=reference, min_corr=min_corr, slots=list(SLOTS), rule=RULE, sets=sets)


def _read(path: str | Path) -> dict:
    d = json.load(open(path))
    if d.get("format") not in FORMATS:
        raise ValueError(f"{path}: not a so100_calib.py verdict file")
    return d


def load_flips(path: str | Path) -> dict[str, list[int]]:
    """{stats key: slots to turn over} from a verdict file (only the sets marked flip)."""
    d = _read(path)
    return {k: list(v.get("slots") or d.get("slots", SLOTS)) for k, v in d["sets"].items() if v["verdict"] == "flip"}


def load_percent(path: str | Path) -> set[str]:
    """The sets that may count their joints in -100 ... 100 of the range: the newer calibration's (shoulder_lift counts the
    new way, elbow_flex the usual one) that never go past 100. A set of so100_v4 says it itself (units "percent")."""
    d = _read(path)
    new = "flip" if d.get("reference_sign", 1) > 0 else "keep"
    return {k for k, v in d["sets"].items() if v["verdict"] == new and ELBOW not in v.get("slots", ()) and v.get("units") != "degrees"
            or v.get("units") == "percent"}


def digest(path: str | Path) -> str:
    """A hash of what a verdict file says of every set (its verdict, slots and units), whatever the order or the measurements."""
    d, flips = _read(path), load_flips(path)
    said = {k: [v["verdict"], flips.get(k, []), v.get("units", "unknown")] for k, v in d["sets"].items()}
    return hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()[:16]


def outdated(path: str | Path) -> bool:
    """Is a verdict file from an older rule, which turns some sets the wrong way and leaves good ones out?"""
    return _read(path)["format"] != FORMAT


def load_verdicts(path: str | Path) -> dict[str, str]:
    """{stats key: keep | flip | unsure | bad} for every set in a verdict file."""
    return {k: v["verdict"] for k, v in _read(path)["sets"].items()}


def summary(reference: int, sets: dict[str, dict], min_corr: float) -> str:
    lines = [f"so100 calibration check: reference sign {'+' if reference > 0 else '-'} "
             f"(shoulder_lift with elbow_flex), a vote at |corr| >= {min_corr}, alone at {STRONG_CORR}"]
    by_src: dict[str, dict] = {}
    for k, v in sets.items():
        d = by_src.setdefault(k.split("/")[0], {})
        s, f = d.get(v["verdict"], (0, 0))
        d[v["verdict"]] = (s + 1, f + v["frames"])
    lines.append(f"{'source':<10} {'keep sets':>9} {'flip sets':>9} {'unsure':>7} {'bad':>5}   {'frames keep / flip / unsure / bad':>42}")
    tot = {}
    for src, d in sorted(by_src.items()):
        g = lambda x: d.get(x, (0, 0))
        lines.append(f"{src:<10} {g('keep')[0]:>9} {g('flip')[0]:>9} {g('unsure')[0]:>7} {g('bad')[0]:>5}   "
                     f"{g('keep')[1]:>9,} / {g('flip')[1]:>9,} / {g('unsure')[1]:>9,} / {g('bad')[1]:>9,}")
        for x in ("keep", "flip", "unsure", "bad"):
            a, b = tot.get(x, (0, 0))
            tot[x] = (a + g(x)[0], b + g(x)[1])
    frames = sum(b for _, b in tot.values()) or 1
    lines.append(f"all: {tot.get('flip', (0, 0))[0]} sets to flip, {100 * tot.get('flip', (0, 0))[1] / frames:.1f}% of "
                 f"frames; {tot.get('unsure', (0, 0))[0]} unsure; {tot.get('bad', (0, 0))[0]} bad")
    both = [k for k, v in sets.items() if ELBOW in v.get("slots", ())]
    if both:
        lines.append(f"elbow_flex turned over too ({len(both)} sets, {sum(sets[k]['frames'] for k in both):,} frames): {', '.join(sorted(both))}")
    lines += [f"{x} ({', '.join(f'{k}: {v}' for k, v in votes(sets[n], min_corr).items())}{', ' + sets[n]['why'] if 'why' in sets[n] else ''}): {n} "
              f"({sets[n]['frames']:,} frames)" for x in ("unsure", "bad") for n in sorted(sets) if sets[n]["verdict"] == x]
    lines.append("histogram of the per-set correlation (sets, frames):")
    edges = np.linspace(-1, 1, 21)
    c = np.array([v["corr"] for v in sets.values()])
    fr = np.array([v["frames"] for v in sets.values()])
    idx = np.clip(np.digitize(c, edges) - 1, 0, 19)
    for b in range(20):
        n = int((idx == b).sum())
        if n:
            lines.append(f"  {edges[b]:+.1f} .. {edges[b + 1]:+.1f}  {'#' * min(60, n):<60} {n:>4} sets {int(fr[idx == b].sum()):>9,}")
    lines.append("by robot type and units (keep / flip / unsure / bad sets):")
    by_rob: dict[tuple, dict] = {}
    for v in sets.values():
        d = by_rob.setdefault((v["robot"] or "?", v["units"]), {})
        d[v["verdict"]] = d.get(v["verdict"], 0) + 1
    for (rob, units), d in sorted(by_rob.items()):
        lines.append(f"  {rob:<18} {units:<8} {d.get('keep', 0):>5} / {d.get('flip', 0):>5} / {d.get('unsure', 0):>5} / {d.get('bad', 0):>5}")
    flips = sorted((k for k, v in sets.items() if v["verdict"] == "flip"), key=lambda k: -sets[k]["frames"])
    if flips:
        lines.append("largest sets to flip: " + ", ".join(f"{k} ({sets[k]['corr']:+.2f})" for k in flips[:10]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the store root, datasets/v2")
    ap.add_argument("--out", required=True, help="the verdict file (json)")
    ap.add_argument("--sources", default=None, help="default: every community source packed. so101_sim can be named too, to check its "
                    "direction; the loader takes that from sources.py and not from this file")
    ap.add_argument("--min-corr", type=float, default=MIN_CORR)
    ap.add_argument("--reference", type=int, choices=(1, -1), default=1,
                    help="the shoulder_lift direction that counts as right: 1 the old calibration's (default), -1 the new one's")
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    a = ap.parse_args()
    root = Path(a.data).expanduser()
    names = a.sources.split(",") if a.sources else [n for n, s in SOURCES.items() if s.kind == "community"]
    sets = {}
    for name in names:
        store = root / name
        if not (store / "meta" / "episodes.parquet").exists():
            print(f"{name}: not packed here, skipped", flush=True)
            continue
        m = measure(set_rows(store, a.max_frames))
        print(f"{name}: {len(m)} sets measured", flush=True)
        sets.update(m)
    if not sets:
        raise SystemExit("no community store found")
    ref, out = decide(sets, a.reference, a.min_corr)
    doc = document(ref, out, a.min_corr)
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).expanduser().write_text(json.dumps(doc, indent=1) + "\n")
    print(summary(ref, out, a.min_corr))
    print(f"wrote {a.out}; use it with OPI_V2_SO100_CALIB={a.out} (its unsure sets are then left out; "
          "OPI_V2_SO100_UNSURE=keep keeps them)")


if __name__ == "__main__":
    main()
