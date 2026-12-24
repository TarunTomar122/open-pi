# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Which community SO-100/101 sets use the other shoulder_lift calibration: one verdict per set.

LeRobot's newer calibration (the so100_follower / so101_follower robots) counts joints from the
middle of each joint's range instead of from a fixed pose, and on shoulder_lift the direction is
reported to be reversed as well. The offset does not matter to us: every community set is scaled
with its own statistics (stats_v2.py), which removes it. The direction does: a set whose
shoulder_lift counts the other way gives the model the opposite meaning for slot 1.

The check, per set, from the packed rows alone: the correlation of shoulder_lift (slot 1) with
elbow_flex (slot 2) over the set's frames. When the arm reaches out and back the two joints move
together, so the sign of the correlation follows the direction of shoulder_lift (if elbow_flex
keeps its own). The reference sign is the one held by most frames of the confident sets, unless
--reference gives it. A set is
  keep    |corr| >= --min-corr and the reference sign
  flip    |corr| >= --min-corr and the other sign
  unsure  weaker than that (too little shoulder or elbow motion to tell): never flipped
The loader turns slot 1 over (after scaling, in state and action) on the sets marked flip, with
OPI_V2_SO100_CALIB=<the json>. Nothing is flipped without the file.

  uv run stages/06-v2-data/so100_calib.py --data <datasets/v2> --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sources import SOURCES  # noqa: E402

FORMAT = "open-pi so100 calibration 1"
SLOTS = (1,)              # the slots a "flip" turns over: shoulder_lift
LIFT, ELBOW = 1, 2
MIN_CORR = 0.5
MAX_FRAMES = 20_000       # frames per set used for the correlation (evenly spaced)


def set_rows(store: Path, max_frames: int = MAX_FRAMES) -> dict[str, dict]:
    """{stats key: dict(robot, episodes, frames, state [n, 7] float64)} for every set of a packed
    community store, all splits: frames counts every row, state holds at most max_frames evenly
    spaced ones."""
    et = pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "shard", "stats_key", "robot"])
    key_of = dict(zip(et["episode"].to_pylist(), et["stats_key"].to_pylist()))
    robot = dict(zip(et["stats_key"].to_pylist(), et["robot"].to_pylist()))
    n_eps: dict[str, int] = {}
    for k in key_of.values():
        n_eps[k] = n_eps.get(k, 0) + 1
    parts: dict[str, list] = {}
    for shard in sorted(set(et["shard"].to_pylist())):
        t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "state"])
        ep = t["episode"].to_numpy()
        S = t["state"].combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        keys = np.array([key_of.get(int(e), "") for e in ep], object)
        for k in set(keys.tolist()) - {""}:
            parts.setdefault(k, []).append(S[keys == k])
    out = {}
    for k, p in parts.items():
        S = np.concatenate(p).astype(np.float64)
        total = len(S)
        if len(S) > max_frames:
            S = S[np.linspace(0, len(S) - 1, max_frames).astype(int)]
        out[k] = dict(robot=robot.get(k, ""), episodes=n_eps.get(k, 0), frames=total, state=S)
    return out


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 1e-12 else 0.0


def measure(rows: dict[str, dict]) -> dict[str, dict]:
    """Per set: the correlation, how much each joint moves (p01 ... p99, its own units) and a guess of
    the units (degrees when a joint goes past +-100, else unknown)."""
    out = {}
    for k, r in rows.items():
        S = r["state"]
        lo, hi = np.percentile(S[:, :5], 1, axis=0), np.percentile(S[:, :5], 99, axis=0)
        out[k] = dict(robot=r["robot"], episodes=r["episodes"], frames=int(r.get("frames", len(S))), sampled=int(len(S)),
                      corr=round(corr(S[:, LIFT], S[:, ELBOW]), 4),
                      lift_p01=round(float(lo[LIFT]), 2), lift_p99=round(float(hi[LIFT]), 2),
                      lift_median=round(float(np.median(S[:, LIFT])), 2),
                      elbow_p01=round(float(lo[ELBOW]), 2), elbow_p99=round(float(hi[ELBOW]), 2),
                      units="degrees" if np.abs(S[:, :5]).max() > 100.5 else "unknown")
    return out


def decide(sets: dict[str, dict], reference: int | None = None, min_corr: float = MIN_CORR) -> tuple[int, dict]:
    """(reference sign, sets with a verdict). The reference is the sign of most confident frames."""
    conf = {k: v for k, v in sets.items() if abs(v["corr"]) >= min_corr}
    if reference is None:
        pos = sum(v["frames"] for v in conf.values() if v["corr"] > 0)
        neg = sum(v["frames"] for v in conf.values() if v["corr"] < 0)
        reference = 1 if pos >= neg else -1
    out = {}
    for k, v in sets.items():
        if abs(v["corr"]) < min_corr:
            verdict = "unsure"
        else:
            verdict = "keep" if np.sign(v["corr"]) == reference else "flip"
        out[k] = dict(v, verdict=verdict)
    return reference, out


def _read(path: str | Path) -> dict:
    d = json.load(open(path))
    if d.get("format") != FORMAT:
        raise ValueError(f"{path}: not a so100_calib.py verdict file")
    return d


def load_flips(path: str | Path) -> dict[str, list[int]]:
    """{stats key: slots to turn over} from a verdict file (only the sets marked flip)."""
    d = _read(path)
    slots = list(d.get("slots", SLOTS))
    return {k: slots for k, v in d["sets"].items() if v["verdict"] == "flip"}


def load_verdicts(path: str | Path) -> dict[str, str]:
    """{stats key: keep | flip | unsure} for every set in a verdict file."""
    return {k: v["verdict"] for k, v in _read(path)["sets"].items()}


def summary(reference: int, sets: dict[str, dict], min_corr: float) -> str:
    lines = [f"so100 calibration check: reference sign {'+' if reference > 0 else '-'} "
             f"(corr of shoulder_lift with elbow_flex), confident at |corr| >= {min_corr}"]
    by_src: dict[str, dict] = {}
    for k, v in sets.items():
        d = by_src.setdefault(k.split("/")[0], {})
        s, f = d.get(v["verdict"], (0, 0))
        d[v["verdict"]] = (s + 1, f + v["frames"])
    lines.append(f"{'source':<10} {'keep sets':>9} {'flip sets':>9} {'unsure':>7}   {'frames keep / flip / unsure':>30}")
    tot = {}
    for src, d in sorted(by_src.items()):
        g = lambda x: d.get(x, (0, 0))
        lines.append(f"{src:<10} {g('keep')[0]:>9} {g('flip')[0]:>9} {g('unsure')[0]:>7}   "
                     f"{g('keep')[1]:>9,} / {g('flip')[1]:>9,} / {g('unsure')[1]:>9,}")
        for x in ("keep", "flip", "unsure"):
            a, b = tot.get(x, (0, 0))
            tot[x] = (a + g(x)[0], b + g(x)[1])
    frames = sum(b for _, b in tot.values()) or 1
    lines.append(f"all: {tot.get('flip', (0, 0))[0]} sets to flip, {100 * tot.get('flip', (0, 0))[1] / frames:.1f}% of "
                 f"frames; {tot.get('unsure', (0, 0))[0]} unsure")
    lines.append("histogram of the per-set correlation (sets, frames):")
    edges = np.linspace(-1, 1, 21)
    c = np.array([v["corr"] for v in sets.values()])
    fr = np.array([v["frames"] for v in sets.values()])
    idx = np.clip(np.digitize(c, edges) - 1, 0, 19)
    for b in range(20):
        n = int((idx == b).sum())
        if n:
            lines.append(f"  {edges[b]:+.1f} .. {edges[b + 1]:+.1f}  {'#' * min(60, n):<60} {n:>4} sets {int(fr[idx == b].sum()):>9,}")
    lines.append("by robot type and units (keep / flip / unsure sets):")
    by_rob: dict[tuple, dict] = {}
    for v in sets.values():
        d = by_rob.setdefault((v["robot"] or "?", v["units"]), {})
        d[v["verdict"]] = d.get(v["verdict"], 0) + 1
    for (rob, units), d in sorted(by_rob.items()):
        lines.append(f"  {rob:<18} {units:<8} {d.get('keep', 0):>5} / {d.get('flip', 0):>5} / {d.get('unsure', 0):>5}")
    flips = sorted((k for k, v in sets.items() if v["verdict"] == "flip"), key=lambda k: -sets[k]["frames"])
    if flips:
        lines.append("largest sets to flip: " + ", ".join(f"{k} ({sets[k]['corr']:+.2f})" for k in flips[:10]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the store root, datasets/v2")
    ap.add_argument("--out", required=True, help="the verdict file (json)")
    ap.add_argument("--sources", default=None, help="community sources, default every one packed")
    ap.add_argument("--min-corr", type=float, default=MIN_CORR)
    ap.add_argument("--reference", type=int, choices=(1, -1), default=None,
                    help="the sign that counts as right (default: the sign of most confident frames)")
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
    doc = dict(format=FORMAT, reference_sign=ref, min_corr=a.min_corr, slots=list(SLOTS),
               rule="flip = |corr(shoulder_lift, elbow_flex)| >= min_corr with the sign opposite the reference",
               sets=out)
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).expanduser().write_text(json.dumps(doc, indent=1) + "\n")
    print(summary(ref, out, a.min_corr))
    print(f"wrote {a.out}; use it with OPI_V2_SO100_CALIB={a.out} (its unsure sets are then left out; "
          "OPI_V2_SO100_UNSURE=keep keeps them)")


if __name__ == "__main__":
    main()
