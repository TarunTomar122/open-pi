# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Hours of every packed v2 source, by group of the mix: as packed, and as the loader serves them (quality filters,
calibration, trims and the environment's options applied), with the share of the served train rows that training draws
start from (near-still chunks, mistakes and half-weight sets left out). The episodes of tasks with one outcome only, which
build_mix takes from the paired sets (v2_frames.settle_outcomes), are still counted here.

  uv run stages/06-v2-data/hours.py --data <datasets/v2> [--out hours.json]

Hours are robot time: rows over the grid rate of their episode. Bridge is v1's own store (its episodes with an instruction).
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
        h += sum(c / hz[int(e)] for e, c in zip(ep, n) if int(e) in hz) / 3600     # rows of episodes left out later stay in the shards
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


def bridge(root: Path) -> dict:
    """v1's Bridge store, as the v2 mix takes it (5 Hz) without the listed episodes, with the near-still rule of the run."""
    sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
    import episode_faults
    from loader import BridgeFrames
    from load_options import LoadOptions
    from v2_frames import bridge_still
    out, idle = {}, LoadOptions.from_env().idle
    for split in ("train", "val"):
        f = BridgeFrames(split, root=root.parent.parent, wrap_turns=True,
                         without=episode_faults.bridge(root.parent / "bridge_jpeg" / "meta" / "episode_table.parquet", split)[0])
        out[split] = dict(episodes=int((np.asarray(f.frame) == 0).sum()), hours=len(f) / 5 / 3600,
                          drawn=float(1 - bridge_still(f, idle).mean()) if idle > 0 else 1.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--sources", default=None, help="default: every source of the mix")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root, res = Path(a.data).expanduser(), {}
    print(f"{'source':<22}{'episodes':>9}{'packed h':>10}{'train h':>9}{'val h':>7}{'drawn':>7}")
    for group, names in MIX_GROUPS.items():
        tot = np.zeros(3)
        names = [n for n in names if a.sources is None or n in a.sources.split(",")]
        for name in names:
            store = root.parent / "bridge_jpeg" if name == "bridge" else root / name
            if not (store / "meta").exists():
                print(f"{name:<22}not packed here", flush=True)
                continue
            with redirect_stdout(sys.stderr):
                s = bridge(root) if name == "bridge" else served(name, root)
                n, h = ((sum(s[x]["episodes"] for x in s), sum(s[x]["hours"] for x in s)) if name == "bridge" else packed(store))
            res[name] = dict(group=group, episodes=n, packed_hours=h, **s)
            tot += (h, s["train"]["hours"], s["val"]["hours"])
            print(f"{name:<22}{n:>9,}{h:>10.1f}{s['train']['hours']:>9.1f}{s['val']['hours']:>7.1f}{100 * s['train']['drawn']:>6.1f}%", flush=True)
        if not names:
            continue
        print(f"{'= ' + group:<22}{'':>9}{tot[0]:>10.1f}{tot[1]:>9.1f}{tot[2]:>7.1f}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
