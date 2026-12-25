# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Units check of the SO-100 and SO-101 sets: does the arm go where it is told?

An SO-100 set stores the joint targets it was sent (action) and the measured joints (state), each in the
units of its own calibration. Where the two do not agree (another calibration for the leader arm, a target
that is no command, a joint that wraps round) a policy trained on target minus state learns nonsense. So
for every set we pair the target of row r with the state of row r + 1, one 5 Hz step later, take each arm
joint's mean out, and pool the five joints:
  corr    their correlation                           must be above 0.9
  slope   of the target on the state, least squares   must be in 0.8 ... 1.25
  offset  the largest median difference of a joint    must be below 30 units
A set that fails one is "bad". The gripper is left out: a closed gripper is told to go past the object.

  uv run stages/06-v2-data/so100_units.py --data <datasets/v2> --out <derived/v2-quality/so100_units.json>
The loader reads the file with OPI_V2_SO100_UNITS=<it>.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import SOURCES  # noqa: E402

FORMAT = "open-pi so100 units 1"
MIN_CORR, SLOPE, MAX_OFFSET, MIN_ROWS = 0.9, (0.8, 1.25), 30.0, 50


def follow(target: np.ndarray, state: np.ndarray) -> dict:
    """target [n, 5] and the state one step later [n, 5] -> the measures and the verdict."""
    if len(target) < MIN_ROWS:
        return dict(rows=len(target), corr=None, slope=None, offset=None, verdict="bad")
    a, s = target.astype(np.float64), state.astype(np.float64)
    off = np.abs(np.median(a - s, 0))
    a, s = a - a.mean(0), s - s.mean(0)
    xy, xx, yy = float((a * s).sum()), float((s * s).sum()), float((a * a).sum())
    corr = xy / np.sqrt(xx * yy) if xx * yy > 1e-12 else 0.0
    slope = xy / xx if xx > 1e-12 else 0.0
    ok = corr > MIN_CORR and SLOPE[0] <= slope <= SLOPE[1] and off.max() < MAX_OFFSET
    return dict(rows=len(target), corr=round(float(corr), 4), slope=round(float(slope), 4), offset=round(float(off.max()), 2),
                verdict="ok" if ok else "bad")


def measure(store: Path) -> dict[str, dict]:
    """{stats key: follow()} of a packed store."""
    et = pq.read_table(store / "meta" / "episodes.parquet", columns=["episode", "shard", "stats_key"])
    key = dict(zip(et["episode"].to_pylist(), et["stats_key"].to_pylist()))
    parts: dict[str, list] = {}
    for shard in sorted(set(et["shard"].to_pylist())):
        t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet", columns=["episode", "row", "state", "action"])
        t = t.sort_by([("episode", "ascending"), ("row", "ascending")])
        ep = t["episode"].to_numpy()
        S, A = (t[c].combine_chunks().flatten().to_numpy().reshape(len(t), -1)[:, :5] for c in ("state", "action"))
        r = np.flatnonzero(ep[1:] == ep[:-1])
        keys = np.array([key.get(int(e), "") for e in ep[r]], object)
        for k in set(keys.tolist()) - {""}:
            i = r[keys == k]
            parts.setdefault(k, []).append((A[i], S[i + 1]))
    return {k: follow(*(np.concatenate([p[j] for p in v]) for j in (0, 1))) for k, v in parts.items()}


def _sets(path) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("format") != FORMAT:
        raise ValueError(f"{path}: not a so100_units.py verdict file")
    return d["sets"]


def load_bad(path) -> set[str]:
    return {k for k, v in _sets(path).items() if v["verdict"] == "bad"}


def load_known(path) -> set[str]:
    return set(_sets(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the store root, datasets/v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default=None, help="default: every packed SO-100 store")
    a = ap.parse_args()
    root = Path(a.data).expanduser()
    names = a.sources.split(",") if a.sources else [n for n, s in SOURCES.items() if s.embodiment == "so100"]
    sets = {}
    for n in names:
        if (root / n / "meta" / "episodes.parquet").exists():
            m = measure(root / n)
            bad = {k: v for k, v in m.items() if v["verdict"] == "bad"}
            print(f"{n}: {len(m)} sets, {len(bad)} bad ({sum(v['rows'] for v in bad.values()) / 18000:.2f} of "
                  f"{sum(v['rows'] for v in m.values()) / 18000:.1f} hours)", flush=True)
            for k, v in sorted(bad.items(), key=lambda x: -x[1]["rows"]):
                print(f"  {k}: {v}", flush=True)
            sets.update(m)
    if not sets:
        raise SystemExit("no packed SO-100 store found")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(format=FORMAT, min_corr=MIN_CORR, slope=SLOPE, max_offset=MAX_OFFSET, sets=sets), indent=1) + "\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
