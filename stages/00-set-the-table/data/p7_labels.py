# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "orjson==3.13.0"]
# ///
"""P7: the per-frame subtask labels (docs/data.md, step P7 and section 5.3).

For IPEC frame j the label is read at raw step j + 1 (docs/data.md, 4.6), never at j:
  subtask      the cleaned steering subtask step_to_subtask_dict[traj_idx][str(j + 1)]; or, for an
               episode with an instruction but no steering labels, the cleaned ECoT subtask at
               raw step j + 1 unless it is only movement words; otherwise empty
  subtask_src  steer, ecot or none
  raw_step     j + 1
Written to datasets/bridge_jpeg/labels/chunk-XXX.parquet, one row per frame of every matched
episode, in the same order as the frame tables. These files hold label text from the steering
and ECoT sets: they live under the data root and are never committed.

The stage-1 text embeddings and the token counts are in p7_text.py (it needs PyTorch).

Run from the repo root (reading the ECoT file takes about 8 GB of memory):
  uv run stages/00-set-the-table/data/p7_labels.py
"""
import argparse
import collections

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from common import (CHUNK_SIZE, ECOT_FILE, Checks, Paths, banner, clean_subtask, ecot_key, ecot_rel_path,
                    is_only_movement, write_parquet)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--partial", action="store_true", help="for tests: only some episodes are in the table")
    args = ap.parse_args()
    paths = Paths()
    banner("P7 labels", paths)
    checks = Checks("p7_labels", paths)

    episodes = pq.read_table(paths.store_meta / "episode_table.parquet").to_pylist()
    steer = orjson.loads((paths.raw_steering / "step_to_subtask_dict.json").read_bytes())
    need_ecot = {e["ecot_key"] for e in episodes if e["has_instruction"] and str(e["traj_idx"]) not in steer}
    need_ecot.add(next((e["ecot_key"] for e in episodes if e["episode_index"] == 0), None))
    raw = orjson.loads((paths.raw_ecot / ECOT_FILE).read_bytes())
    ecot = {}
    for abs_path, eps in raw.items():
        rel = ecot_rel_path(abs_path)
        for ep_id, e in eps.items():
            k = ecot_key(rel, int(ep_id))
            if k in need_ecot:
                ecot[k] = e
    del raw

    by_chunk = collections.defaultdict(list)
    for e in episodes:
        by_chunk[e["episode_index"] // CHUNK_SIZE].append(e)
    counts = collections.Counter()
    ep_kind = collections.Counter()
    unit = {}
    for c in sorted(by_chunk):
        cols = collections.defaultdict(list)
        for e in sorted(by_chunk[c], key=lambda e: e["episode_index"]):
            ep, L = e["episode_index"], e["length"]
            labels = steer.get(str(e["traj_idx"]))
            fallback = e["has_instruction"] and labels is None
            reasoning = (ecot.get(e["ecot_key"]) or {}).get("reasoning") if fallback else None  # some ECoT episodes have no reasoning
            got = collections.Counter()
            for j in range(L):
                raw_step = j + 1
                text, src = "", "none"
                if labels is not None and str(raw_step) in labels:
                    text, src = clean_subtask(labels[str(raw_step)]), "steer"
                elif reasoning is not None:
                    t = clean_subtask(reasoning.get(str(raw_step), {}).get("subtask", ""))
                    if t and not is_only_movement(t):
                        text, src = t, "ecot"
                if not text:
                    src = "none"
                cols["episode_index"].append(ep)
                cols["frame_index"].append(j)
                cols["raw_step"].append(raw_step)
                cols["subtask"].append(text)
                cols["subtask_src"].append(src)
                got[src] += 1
                if ep == 0 and j in (0, 5):
                    unit[j] = dict(steer_raw=labels.get(str(raw_step)) if labels else None, subtask=text, src=src)
            counts.update(got)
            if e["has_instruction"] and e["src"] == "bridge_teleop":
                ep_kind["steer" if got["steer"] else "ecot" if got["ecot"] else "none"] += 1
        table = pa.table(cols, schema=pa.schema([("episode_index", pa.int64()), ("frame_index", pa.int64()),
                                                 ("raw_step", pa.int64()), ("subtask", pa.string()),
                                                 ("subtask_src", pa.string())]))
        write_parquet(table, paths.chunk_labels(c))

    # Unit test of docs/data.md, 4.6, on IPEC episode 0.
    if 0 in unit:
        prims = ecot[next(e["ecot_key"] for e in episodes if e["episode_index"] == 0)]["features"]["move_primitive"]
        ok = (unit[5]["steer_raw"] == "Grasp the spoon in the basket" and unit[5]["subtask"] == "grasp the spoon in the basket"
              and prims[5 + 1] == "close gripper" and unit[0]["steer_raw"] == "Reach for the spoon in the basket")
        checks.check("1. episode 0: frame 5 gives 'Grasp the spoon in the basket' and 'close gripper'; "
                     "frame 0 gives 'Reach for the spoon in the basket'", ok,
                     dict(frame0=unit[0], frame5=unit[5], ecot_primitive_frame5=prims[6]))
    else:
        checks.check("1. episode 0 is in the episode table (needed for the unit test)", args.partial)
    checks.info("frames by subtask source", dict(counts))
    checks.info("teleoperated instruction episodes by label source (data.md: 38,454 steer, 172 ecot, 34 none)", dict(ep_kind))
    if not args.partial:
        checks.check("2. 1,298,818 frames carry a steering subtask (less any unmatched)",
                     1_290_000 <= counts["steer"] <= 1_298_818, counts["steer"])
    checks.finish()


if __name__ == "__main__":
    main()
