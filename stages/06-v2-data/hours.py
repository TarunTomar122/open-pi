# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Hours of every packed v2 source, by group of the mix: as packed, and as the loader serves them (quality filters,
calibration, trims and the environment's options applied), with the share of the served train rows that training draws
start from (near-still chunks, mistakes and half-weight sets left out).

  uv run stages/06-v2-data/hours.py --data <datasets/v2> [--out hours.json]

Hours are robot time: rows over the grid rate of their episode. Bridge is v1's own store and is read from its table.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v2_frames import MIX_GROUPS, V2Frames  # noqa: E402


def packed(store: Path) -> tuple[int, float]:
    et = pq.read_table(store / "meta" / "episodes.parquet")
    hz = dict(zip(et["episode"].to_pylist(), et["fps"].to_numpy() / et["step"].to_numpy()))
    h = 0.0
    for p in sorted((store / "data").glob("shard-*.parquet")):
        ep, n = np.unique(pq.read_table(p, columns=["episode"])["episode"].to_numpy(), return_counts=True)
        h += sum(c / hz[int(e)] for e, c in zip(ep, n)) / 3600
    return len(et), h


def served(name: str, root: Path) -> dict:
    out = {}
    for split in ("train", "val"):
        try:
            f = V2Frames(name, split, root=root)
        except ValueError:                           # no episode of this split
            out[split] = dict(episodes=0, hours=0.0, drawn=0.0)
            continue
        out[split] = dict(episodes=len(f.ep_len), hours=sum(n / f.fps[e] for e, n in f.ep_len.items()) / 3600,
                          drawn=1.0 if f.sample_rows is None else len(f.sample_rows) / max(1, len(f)),
                          problems=f.quality_problems)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root, res = Path(a.data).expanduser(), {}
    print(f"{'source':<22}{'episodes':>9}{'packed h':>10}{'train h':>9}{'val h':>7}{'drawn':>7}")
    for group, names in MIX_GROUPS.items():
        tot = np.zeros(3)
        for name in names:
            if name == "bridge" or not (root / name / "meta" / "episodes.parquet").exists():
                print(f"{name:<22}" + ("(v1's store)" if name == "bridge" else "not packed here"), flush=True)
                continue
            with redirect_stdout(sys.stderr):
                n, h = packed(root / name)
                s = served(name, root)
            res[name] = dict(group=group, episodes=n, packed_hours=h, **s)
            tot += (h, s["train"]["hours"], s["val"]["hours"])
            print(f"{name:<22}{n:>9,}{h:>10.1f}{s['train']['hours']:>9.1f}{s['val']['hours']:>7.1f}{100 * s['train']['drawn']:>6.1f}%", flush=True)
        print(f"{'= ' + group:<22}{'':>9}{tot[0]:>10.1f}{tot[1]:>9.1f}{tot[2]:>7.1f}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
