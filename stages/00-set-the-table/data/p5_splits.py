# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""P5: environment names, the splits and the episode table (docs/data.md, step P5).

Every matched episode gets an environment key from its ECoT path (common.env_key) and a scene
group from env_map.csv, the committed map next to this script. Then:
  test_env  every episode whose scene group is held out: robot_desk, tool_chest, realkitchen1
            (proposed in docs/decisions.md, pending a visual check). No stage trains on them.
  val       4% of the rest, random, stratified by source (teleoperated or scripted) and by
            whether the episode has an instruction.
  train     everything else.
  fold      hash(ECoT key) mod 2, for the stage-5 cross-fitting (training episodes; -1 elsewhere).
Unmatched episodes (P3) are dropped from everything.

The scripted folders name no scene. Look at p5_scripted_first_frames.png; if a folder shows a
held-out scene, change its scene_group in env_map.csv to that scene and run this step again.

Outputs: datasets/bridge_jpeg/meta/episode_table.parquet, splits.json and a copy of env_map.csv.
docs/data.md lists the episode table under P7; it is written here because every column of it is
known at this step, and P6, P7 and the loader all read it.

Run from the repo root:  uv run stages/00-set-the-table/data/p5_splits.py
"""
import argparse
import collections
import json
import random
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import (ENV_MAP_CSV, N_EPISODES, Checks, Paths, atomic_write_json, banner, contact_sheet, ecot_key,
                    env_key, normalise_instruction, read_env_map, read_ipec_episodes, stable_fold, write_parquet)

HELD_OUT_SCENES = ["robot_desk", "tool_chest", "realkitchen1"]
VAL_FRACTION = 0.04
SEED = 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--partial", action="store_true", help="for tests: the join covers only some episodes")
    args = ap.parse_args()
    paths = Paths()
    banner("P5 splits", paths)
    checks = Checks("p5_splits", paths)

    join = pq.read_table(paths.join / "ipec_to_ecot.parquet").to_pylist()
    ipec = read_ipec_episodes(paths)
    env_map = read_env_map()
    matched = [r for r in join if r["resolution"] != "unmatched"]
    print(f"{len(matched)} matched of {len(join)} joined episodes", flush=True)

    rows = []
    for r in matched:
        ep = r["ep"]
        key = env_key(r["ecot_path"])
        if key not in env_map:
            raise SystemExit(f"environment {key} is not in env_map.csv; add it")
        raw = ipec[ep]["instruction"]
        rows.append(dict(episode_index=ep, src=r["src"], instruction=normalise_instruction(raw),
                         has_instruction=bool(raw.strip()), length=ipec[ep]["length"], env_key=key,
                         scene_group=env_map[key], ecot_key=ecot_key(r["ecot_path"], r["ecot_episode_id"]),
                         traj_idx=r["traj_idx"], success=1 if r["src"] == "bridge_teleop" else None))

    # Splits.
    rng = random.Random(SEED)
    strata = collections.defaultdict(list)
    for x in rows:
        if x["scene_group"] in HELD_OUT_SCENES:
            x["split"] = "test_env"
        else:
            strata[(x["src"], x["has_instruction"])].append(x)
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda x: x["episode_index"])
        rng.shuffle(group)
        n_val = round(VAL_FRACTION * len(group))
        for i, x in enumerate(group):
            x["split"] = "val" if i < n_val else "train"
    for x in rows:
        x["fold"] = stable_fold(x["ecot_key"]) if x["split"] == "train" else -1
    rows.sort(key=lambda x: x["episode_index"])

    schema = pa.schema([("episode_index", pa.int64()), ("src", pa.string()), ("instruction", pa.string()),
                        ("has_instruction", pa.bool_()), ("length", pa.int32()), ("env_key", pa.string()),
                        ("scene_group", pa.string()), ("split", pa.string()), ("fold", pa.int8()),
                        ("traj_idx", pa.int64()), ("success", pa.int8()), ("ecot_key", pa.string())])
    write_parquet(pa.Table.from_pylist(rows, schema=schema), paths.store_meta / "episode_table.parquet")
    by_split = {s: [x["episode_index"] for x in rows if x["split"] == s] for s in ("train", "val", "test_env")}
    counts = {s: dict(episodes=len(v), frames=sum(ipec[e]["length"] for e in v),
                      with_instruction=sum(1 for x in rows if x["split"] == s and x["has_instruction"]))
              for s, v in by_split.items()}
    atomic_write_json(paths.store_meta / "splits.json",
                      dict(version=1, seed=SEED, val_fraction=VAL_FRACTION, held_out_scenes=HELD_OUT_SCENES,
                           counts=counts, **by_split))
    shutil.copyfile(ENV_MAP_CSV, paths.store_meta / "env_map.csv")

    # Checks.
    groups = {s: {x["scene_group"] for x in rows if x["split"] == s} for s in by_split}
    overlap = groups["test_env"] & (groups["train"] | groups["val"])
    checks.check("no scene group is in test_env and also in train or val", not overlap, sorted(overlap))
    checks.check("the split table has one row for every matched episode",
                 len(rows) == len(matched) == len({x["episode_index"] for x in rows}), len(rows))
    teleop_keys = {x["env_key"] for x in rows if not x["env_key"].startswith("scripted/")}
    checks.info("environment keys", dict(teleoperated=len(teleop_keys),
                                         scripted_folders=len({x["env_key"] for x in rows} - teleop_keys)))
    checks.info("split sizes", counts)
    if not args.partial:
        n_unmatched = N_EPISODES - len(matched)
        checks.check("test_env is 2,523 episodes and 79,675 frames, less any unmatched",
                     2523 - n_unmatched <= counts["test_env"]["episodes"] <= 2523, counts["test_env"])
        checks.info("data.md estimates", "val about 2,027 episodes (1,446 with an instruction); train about 48,640 (34,700)")

    # Pictures for the visual checks, if the JPEG store is built.
    try:
        from loader import FrameStore
        store = FrameStore(paths)
        first = {}
        for c in sorted({x["episode_index"] // 1000 for x in rows}):
            if not paths.chunk_table(c).exists():
                continue
            t = pq.read_table(paths.chunk_table(c), columns=["episode_index", "frame_index", "jpeg_offset", "jpeg_size"])
            t = t.filter(pc.equal(t["frame_index"], 0))
            for e, o, s in zip(t["episode_index"].to_pylist(), t["jpeg_offset"].to_pylist(), t["jpeg_size"].to_pylist()):
                first[e] = (c, o, s)
        def sheet(name, keys, per_key):
            imgs, caps = [], []
            for k in keys:
                eps = [x["episode_index"] for x in rows if x["env_key"] == k and x["episode_index"] in first]
                for e in random.Random(SEED).sample(eps, min(per_key, len(eps))):
                    imgs.append(store.image(*first[e]))
                    caps.append(f"{k}\nepisode {e}")
            if imgs:
                contact_sheet(imgs, caps, cols=per_key if per_key > 1 else 6, out=paths.checks / name)
                checks.look(name, f"{len(imgs)} first frames in derived/checks/{name}")
        sheet("p5_scripted_first_frames.png", sorted(k for k in env_map if k.startswith("scripted/")), 1)
        sheet("p5_test_env_first_frames.png", sorted(k for k in env_map if env_map[k] in HELD_OUT_SCENES), 3)
    except FileNotFoundError as e:
        checks.info("sheets skipped", f"the JPEG store is not built yet ({e})")
    checks.finish()


if __name__ == "__main__":
    main()
