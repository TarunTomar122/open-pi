# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5", "pillow==13.0.0", "av==19.1.0", "pyarrow==26.0.1"]
# ///
"""Record demos of the scripted hand on the simulated SO-101 (so100_env.py), as the LeRobot folder that tools/so100_kit/finetune.py trains on.

  uv run tools/so100_eval/record_sim_demos.py --out sim_demos                                    # 12 demos of cube_in_bowl
  uv run tools/so100_kit/finetune.py --ckpt final.pt --ema --data sim_demos --out sim_arm
  uv run tools/so100_eval/so100_sim_eval.py --ckpt sim_arm/policy.pt --tasks cube_in_bowl --layout-start 100

A rehearsal of the whole way a real arm goes (record, fine-tune, serve, run), not a source of training data for the main run.

One row is one step of the arm, with what so100_sim_eval.py would have sent and received there:
  observation.state          the six joints before the step, in --units, so100_env.JOINTS' order
  action                     the absolute target that env.step was given at that step
  observation.images.front   the --view camera before the step, squashed to 256 x 256 by the evaluator's own shrink(), as a PNG in the Parquet file
  observation.images.wrist   the wrist camera, the same way
No joint is turned over here: shoulder_lift stays as the arm counts it, and the policy's own code turns it, in training as in serving.

The scripted hand is open loop, so an episode can fail. With --only-success (the default) it is left out and the next layout is tried, until there are
--episodes good ones. meta/sim_record.json lists the layouts recorded and the ones left out. Score on others: --layout-start past the largest of them.

The format is LeRobot's v2.1 with images in the Parquet files, without meta/episodes_stats.jsonl, which finetune.py does not need and LeRobot's own loader does.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so100_env as E  # noqa: E402
import so100_sim_eval as M  # noqa: E402

POLICY_HZ, PHYSICS_HZ = 5, 200                  # finetune.py takes whole multiples of the first, MuJoCo's steps (5 ms) whole fractions of the second
SECONDS = 30.0                                  # an episode's limit, as in so100_sim_eval.py
UNITS = ("degrees", "percent")                  # what finetune.py takes
CAMERAS = {"observation.images.front": "front", "observation.images.wrist": "wrist"}


def png(frame: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(M.shrink(frame)).save(b, "PNG")
    return b.getvalue()


def record(env: E.TabletopEnv, lid: int) -> dict:
    """One episode of the scripted hand, as run_episode plays it without a policy: {column: one entry a step}."""
    obs = env.reset(lid)
    script = env.units.from_degrees(E.expert(env.name, env.layout, env.hz))
    rows = {k: [] for k in ("observation.state", "action", *CAMERAS)}
    while env.steps < round(SECONDS * env.hz) and not env.progress.success:
        target = script[min(env.steps, len(script) - 1)]
        rows["observation.state"].append(obs["state"])
        rows["action"].append(target)
        for column, camera in CAMERAS.items():
            rows[column].append(png(obs[camera]))
        obs = env.step(target)
    return rows


def write_episode(root: Path, rows: dict, episode: int, first: int, hz: float):
    """first: how many rows the episodes before it have."""
    n = len(rows["action"])
    six = lambda x: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(x, np.float32).ravel()), 6)
    picture = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    cols = {k: six(rows[k]) for k in ("observation.state", "action")}
    cols.update({k: pa.array([dict(bytes=x, path=f"frame_{i:06d}.png") for i, x in enumerate(rows[k])], picture) for k in CAMERAS})
    cols.update(timestamp=pa.array(np.arange(n) / hz, pa.float32()), frame_index=pa.array(np.arange(n)), episode_index=pa.array(np.full(n, episode)),
                index=pa.array(first + np.arange(n)), task_index=pa.array(np.zeros(n, np.int64)))
    f = root / "data" / f"chunk-{episode // 1000:03d}" / f"episode_{episode:06d}.parquet"
    f.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), f)


def write_meta(root: Path, text: str, lengths: list[int], hz: float, said: dict):
    """info.json comes last: a folder without it is an unfinished recording, which finetune.py refuses."""
    meta, n = root / "meta", len(lengths)
    meta.mkdir(parents=True, exist_ok=True)
    lines = lambda name, rows: (meta / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines("tasks.jsonl", [dict(task_index=0, task=text)])
    lines("episodes.jsonl", [dict(episode_index=i, tasks=[text], length=k) for i, k in enumerate(lengths)])
    (meta / "sim_record.json").write_text(json.dumps(said, indent=1) + "\n")
    joints = dict(dtype="float32", shape=[6], names=[f"{j}.pos" for j in E.JOINTS])
    feats = {"observation.state": joints, "action": joints, **{c: dict(dtype="image", shape=[M.SIDE, M.SIDE, 3], names=["height", "width", "channels"]) for c in CAMERAS},
             "timestamp": dict(dtype="float32", shape=[1], names=None), **{k: dict(dtype="int64", shape=[1], names=None) for k in ("frame_index", "episode_index", "index", "task_index")}}
    (meta / "info.json").write_text(json.dumps(dict(
        codebase_version="v2.1", robot_type="so101_follower", total_episodes=n, total_frames=sum(lengths), total_tasks=1, total_videos=0, total_chunks=-(-n // 1000), chunks_size=1000,
        fps=int(hz), splits=dict(train=f"0:{n}"), data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", video_path=None, features=feats), indent=1) + "\n")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="a new folder for the dataset")
    ap.add_argument("--task", default="cube_in_bowl", choices=list(E.TASKS))
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--layout-start", type=int, default=0, help="the first layout; the score should use others, such as 100 and up")
    ap.add_argument("--units", default="degrees", choices=UNITS, help="how the simulated arm counts its joints; finetune.py needs the same --units")
    ap.add_argument("--view", default="front", choices=list(E.VIEWS), help="where the main camera stands; score with the same --view")
    ap.add_argument("--backend", default="mujoco", choices=["mujoco", "stub"], help="stub: no physics, for tests")
    ap.add_argument("--assets", default=None, help="folder of the arm's files (default: where so100_sim_eval.py looks)")
    ap.add_argument("--hz", type=float, default=E.CONTROL_HZ, help="steps a second: 5, as the policy works, or a multiple that divides 200")
    ap.add_argument("--only-success", action=argparse.BooleanOptionalAction, default=True, help="leave out episodes in which the scripted hand fails")
    a = ap.parse_args(argv)
    if a.episodes < 1 or a.layout_start < 0:
        ap.error("--episodes starts at 1, --layout-start at 0")
    if a.hz < POLICY_HZ or a.hz % POLICY_HZ or PHYSICS_HZ % a.hz:
        ap.error(f"--hz {a.hz:g}: {POLICY_HZ} or a multiple of it that divides {PHYSICS_HZ}, such as 10 or 20")
    out = Path(a.out).expanduser()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"{out} is there already: give another --out")
    env = E.make_env(a.backend, a.task, units=a.units, view=a.view, hz=a.hz, **(dict(assets=a.assets) if a.backend == "mujoco" else {}))
    used, left_out, lengths, lid = [], [], [], a.layout_start
    try:
        while len(used) < a.episodes:
            if len(left_out) > a.episodes + 10:
                raise SystemExit(f"the scripted hand failed on {len(left_out)} layouts and did {len(used)}: the simulator is not set up right (so100_sim_eval.py --policy expert)")
            rows, good = record(env, lid), env.progress.success
            if good or not a.only_success:
                write_episode(out, rows, len(used), sum(lengths), a.hz)
                used.append(lid)
                lengths.append(len(rows["action"]))
            else:
                left_out.append(lid)
            print(f"{a.task} layout {lid}: {'success' if good else 'failed'}, {env.steps} steps" + ("" if good or not a.only_success else ", left out"), flush=True)
            lid += 1
    finally:
        env.close()
    said = dict(task=a.task, text=env.task.text, layouts=used, left_out=left_out, next_layout=lid, only_success=a.only_success, units=a.units, view=a.view, backend=a.backend, hz=a.hz,
                arm=f"mujoco_menagerie {E.MENAGERIE[:10]} robotstudio_so101" if a.backend == "mujoco" else "stub")
    write_meta(out, env.task.text, lengths, a.hz, said)
    print(f"{len(used)} demos, {sum(lengths)} steps in {out}. Score on layouts from {lid} up (--layout-start), which are not in it", flush=True)
    return said


if __name__ == "__main__":
    main()
