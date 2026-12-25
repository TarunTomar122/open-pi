# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Bring a bc_z store packed before 25 December up to convert.bc_z without packing its pictures again.

The old rows hold the state's rotation as the source has it, an axis-angle vector read as roll, pitch, yaw, and as action
the sum of the commanded residuals, which reach about a second ahead. Both can be put right from the store itself:
every grid row's measured pose is there, so the state is turned into roll, pitch, yaw and the arm's action becomes the
pose change to the next row, as convert.bc_z gives. The one difference to packing again: an episode with an even number
of frames has one more frame after its last grid row, and that last half step counts as standing still here.

Each shard's table is replaced whole and marks itself, so a stopped run goes on where it was. Then stats.json is made
again, and meta/info.json gets the converter's number last: until it is there, V2Frames refuses the store.
Afterwards run filter_v2.py on bc_z again (its spike rule reads the actions), then the FAST refit.

  uv run stages/06-v2-data/fix_bcz.py [--out <store root>]          # default $OPI_DATA/datasets/v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import convert  # noqa: E402
import stats_v2  # noqa: E402
from common import atomic_write_json, data_root, write_parquet  # noqa: E402

NAME = "bc_z"
MARK = b"converter"


def relabel(ep: np.ndarray, S: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """State and action of convert.bc_z from a shard's old rows (each episode's rows together, in order)."""
    S, A = np.array(S, np.float64), np.array(A, np.float64)
    S[:, 3:6] = convert.matrix_to_rpy(convert.rotvec_to_matrix(S[:, 3:6]))
    d = np.zeros((len(S), 6))
    same = np.flatnonzero(ep[1:] == ep[:-1])
    d[same] = S[same + 1, :6] - S[same, :6]
    d[:, 3:6] = convert.wrap_closed(d[:, 3:6])
    A[:, :6] = d
    return S.astype(np.float32), A.astype(np.float32)


def fix(store: Path) -> dict:
    want = convert.CONVERTER[NAME]
    path = store / "meta" / "info.json"
    info = json.loads(path.read_text())
    if info["source"] != NAME:
        raise SystemExit(f"{store} holds {info['source']}, not {NAME}")
    if info.get("converter", 1) == want:
        print(f"{NAME}: already up to date", flush=True)
        return dict(shards=0)
    done = 0
    shards = sorted((store / "data").glob("shard-*.parquet"))
    if len(shards) != info.get("shards", len(shards)):
        raise SystemExit(f"{store}: {len(shards)} shards, info.json says {info['shards']}")
    for p in shards:
        t = pq.read_table(p)
        if (t.schema.metadata or {}).get(MARK) == str(want).encode():
            continue
        ep, row = t["episode"].to_numpy(), t["row"].to_numpy()
        new = np.r_[True, ep[1:] != ep[:-1]]
        if not ((row == 0) == new).all() or not (np.diff(row)[~new[1:]] == 1).all():
            raise SystemExit(f"{p.name}: the rows of its episodes are not in order")
        vec = lambda c: t[c].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(len(t), 7)
        for c, x in zip(("state", "action"), relabel(ep, vec("state"), vec("action"))):
            t = t.set_column(t.schema.get_field_index(c), c, pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), 7))
        write_parquet(t.replace_schema_metadata({**(t.schema.metadata or {}), MARK: str(want).encode()}), p)
        done += 1
    stats_v2.build(store)
    atomic_write_json(path, dict(info, converter=want))
    print(f"{NAME}: {done} of {len(shards)} shards rewritten, stats.json made again", flush=True)
    return dict(shards=done)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="the store root, default $OPI_DATA/datasets/v2")
    a = ap.parse_args()
    fix((Path(a.out).expanduser() if a.out else data_root() / "datasets" / "v2") / NAME)


if __name__ == "__main__":
    main()
