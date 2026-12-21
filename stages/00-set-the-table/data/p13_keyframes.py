# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "orjson==3.13.0"]
# ///
"""P13 keyframes: pick the keyframes of every chain and collect the hints the labelling model sees (docs/reasoning.md).

Keyframes (reason_format.keyframes): a task-level step every 8 frames (1.6 s) and on the episode's
last frame, and a motion-level step every 4 frames (0.8 s, the re-plan interval of our action
chunks); every task step is also a motion step.

Hints for each keyframe, from labels read at raw step j + 1 for frame j (docs/data.md, 4.6):
  - the episode's instruction;
  - ECoT: the plan, the subtask and the move primitive (the robot's own frame: forward, left, up);
  - the steering subtask, cleaned as in P7;
  - the gripper: ECoT's tracked point on the 0-1000 grid, whether it is open (state), and its path
    over the next 2 s (0.4 s apart), with the P12 jump rule (no step over 50 pixels);
  - ECoT's object boxes, with the P12 name rules (p12_bridge.clean_label, the colour and counting
    rules, the arm rule of p12_bridge_big). p13_detect.py later checks each box with OWLv2 and
    finds the names that have no box at that frame.
Also, for each episode, its object names: the cleaned ECoT names of its keyframes, most frequent
first, at most 8. p13_detect.py runs these names on every keyframe of the episode.

Output: derived/reason/keyframes.parquet (one row per keyframe) and keyframes.json (counts).

Run from the repo root:
  uv run stages/00-set-the-table/data/p13_keyframes.py [--max-chains N]
"""
import argparse
import collections
import json
import time

import numpy as np
import pyarrow.parquet as pq

import p12_bridge as base
import p12_bridge_big as big
import reason_format as rf
from common import Checks, Paths, atomic_write_json, banner, clean_subtask
from imagetext import _grid
from reason_io import FrameStore, episode_table, load_labels, reason_dir, write_table

MAX_NAMES = 8
FRAME = 256


def grid_pt(p):
    return [_grid(p[0], FRAME), _grid(p[1], FRAME)]


def objects_at(lab, s, gp):
    """Cleaned (name, box in pixels) at raw step s, with the P12 name and arm rules."""
    objs = [(n, b) for n, b in base.frame_objects(lab["bboxes"][s]) if big.name_ok(n)] if lab["bboxes"] else []
    if gp is not None and base.valid_point(gp):
        objs = [(n, b) for n, b in objs if not (b[0] <= gp[0] <= b[2] and b[1] <= gp[1] <= b[3] and b[1] < big.ARM_TOP
                                                and (b[2] - b[0]) * (b[3] - b[1]) > big.ARM_AREA * FRAME * FRAME)]
    count = collections.Counter(n for n, _ in objs)
    return [(n, b) for n, b in objs if count[n] == 1]


def most_common(values):
    values = [v for v in values if v]
    return collections.Counter(values).most_common(1)[0][0] if values else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-chains", type=int, default=None, help="for tests: only the first N chains")
    args = ap.parse_args()
    paths = Paths()
    banner("P13 keyframes", paths)
    checks = Checks("p13_keyframes", paths)
    t0 = time.time()
    out = reason_dir(paths)
    chains = pq.read_table(out / "chains.parquet").to_pylist()
    if args.max_chains:
        keep = sorted({c["chain_id"] for c in chains})[:args.max_chains]
        chains = [c for c in chains if c["chain_id"] in set(keep)]
    et = {r["episode_index"]: r for r in episode_table(paths)}
    labels, _, steer = load_labels(paths, {et[c["episode_index"]]["ecot_key"] for c in chains},
                                   {e: et[e]["traj_idx"] for e in {c["episode_index"] for c in chains}})
    fs = FrameStore(paths)
    rows, stats = [], collections.Counter()
    for c in sorted(chains, key=lambda c: c["episode_index"]):
        ep = c["episode_index"]
        e = et[ep]
        lab = labels.get(e["ecot_key"])
        L = e["length"]
        if lab is None or lab["n_steps"] != L + 2:
            stats["episodes without matching ECoT labels"] += 1
            continue
        fr = fs.rows(ep)
        if len(fr) != L:
            stats["episodes with a frame count unlike the table"] += 1
            continue
        task, motion = rf.keyframes(L)
        gp = lab["gripper"]
        st = steer.get(e["traj_idx"], {})
        reas = lab["reasoning"]
        plan = most_common([(reas.get(str(s)) or {}).get("plan", "") for s in range(1, L + 1)])
        names = collections.Counter()
        for j in motion:
            for n, _ in objects_at(lab, j + 1, gp[j + 1] if gp else None):
                names[n] += 1
        ep_names = [n for n, _ in names.most_common(MAX_NAMES)]
        for j in motion:
            s = j + 1
            r = reas.get(str(s)) or {}
            g = gp[s] if gp and base.valid_point(gp[s]) else None
            path = []
            for k in rf.FUTURE:
                if j + k > L - 1 or not gp or not base.valid_point(gp[s + k]) or not big.smooth(gp, s, s + k):
                    break
                path.append(grid_pt(gp[s + k]))
            off, size, state, action = fr[j]
            objs = objects_at(lab, s, gp[s] if gp else None)
            rows.append(dict(
                chain_id=c["chain_id"], position=c["position"], chain_len=c["chain_len"], episode_index=ep, frame=j,
                length=L, step_id=rf.step_id(c["position"] + 1, j), is_task=j in task, is_motion=True,
                image_tar=fs.tar(ep), image_offset=off, image_size=size, instruction=e["instruction"],
                ecot_plan=plan, ecot_subtask=(r.get("subtask") or "").strip(), ecot_move=(r.get("move") or "").strip(),
                ecot_primitive=lab["prims"][s] if lab["prims"] else "",
                ecot_primitives_ahead=[lab["prims"][x] for x in range(s, min(s + 4, L + 1))] if lab["prims"] else [],
                steer_subtask=clean_subtask(st.get(str(s), "")) if st else "",
                gripper=grid_pt(g) if g else None, gripper_path=path, gripper_open=bool(state[7] > 0.5),
                gripper_command_open=bool(action[6] > 0.5),
                ecot_boxes=json.dumps([[n, [_grid(v, FRAME) for v in b]] for n, b in objs]),
                episode_names=ep_names))
            stats["keyframes"] += 1
            stats["task keyframes"] += j in task
            stats["keyframes with a gripper point"] += g is not None
            stats["keyframes with a steering subtask"] += bool(st.get(str(s)))
            stats["ECoT boxes kept"] += len(objs)
    write_table(rows, out / "keyframes.parquet")
    report = dict(chains=len({r["chain_id"] for r in rows}), episodes=len({r["episode_index"] for r in rows}),
                  **dict(stats), seconds=round(time.time() - t0))
    report["keyframes per episode"] = round(stats["keyframes"] / max(1, report["episodes"]), 2)
    report["task keyframes per episode"] = round(stats["task keyframes"] / max(1, report["episodes"]), 2)
    atomic_write_json(out / "keyframes.json", report)
    checks.check("every chain episode has keyframes", report["episodes"] == len({c["episode_index"] for c in chains}),
                 dict(with_keyframes=report["episodes"], in_chains=len({c["episode_index"] for c in chains})))
    checks.info("keyframes", report)
    checks.finish(report)


if __name__ == "__main__":
    main()
