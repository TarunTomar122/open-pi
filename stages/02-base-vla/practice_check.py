"""Check the practice tasks in the simulator: a contact sheet of first frames, and a scripted
expert that reads the true object poses, so we know each task can be solved and each success
check fires. Runs in the pipeline-check environment (the simulator's), no GPU model needed.

  $PY stages/02-base-vla/practice_check.py --sheet stages/02-base-vla/practice_sheet.jpg
  $PY stages/02-base-vla/practice_check.py --expert 10 --out outputs/practice-check   # 10 dev layouts a task

The expert moves the gripper through waypoints with the same delta-pose actions a policy sends
(position change in the robot base frame, at most 2 cm a step; turn about the vertical; gripper
+1 open, -1 closed): up above the tallest object, over the source, down, close, up, over the target, down, open. It uses dev
layouts only (ids 1000 and up) and its episodes are never training data. docs/evaluation.md asks
for at least 90% expert success before a task is frozen; a task under 70% is dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from transforms3d.euler import quat2euler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import practice_envs as E  # noqa: E402
import practice_tasks as P  # noqa: E402

STEP = 0.02     # metres per step, at most, near objects
TRANSIT = 0.03  # metres per step, at most, above every object


def at_base(env, pose):
    return env.agent.robot.pose.inv() * pose


def expert_episode(env, task: str, layout_id: int, frames: list | None = None):
    """One scripted episode; returns (success at the last step, ever, first success step, flags)."""
    obs, info = env.reset(options={"obj_init_options": {"episode_id": layout_id}})
    u = env.unwrapped
    spec = P.REGISTRY[task]
    tcp0 = at_base(u, u.tcp.pose)
    target = np.array(tcp0.p, float)
    yaw_done = 0.0
    src = at_base(u, u.episode_source_obj.pose)
    src_obj = P.OBJECTS[spec["source"]]
    src_h = src_obj["size"][2]
    table = at_base(u, u.episode_source_obj.pose).p[2] - src_h / 2
    grasp_z = max(src.p[2], table + 0.012)
    # the gripper closes across the world y axis; turn it to the object's yaw away from its usual one
    obj_yaw = quat2euler(u.episode_source_obj.pose.q, "sxyz")[2]
    want_yaw = 0.0
    if "yaw0" in src_obj:
        want_yaw = float(np.arctan2(np.sin(obj_yaw - src_obj["yaw0"]), np.cos(obj_yaw - src_obj["yaw0"])))
    # travel above the tallest other object (an upright can is 12 to 13 cm), so the arm knocks nothing over
    lay = u._layout["objects"]
    tallest = max([P.OBJECTS[o["name"]]["size"][1 if o["upright"] else 2] for o in lay[1:]] + [0.0])
    clear = table + tallest + 0.05
    up = max(clear, grasp_z + 0.07)
    plan = [("move", [tcp0.p[0], tcp0.p[1], max(tcp0.p[2], up)], 1), ("move", [src.p[0], src.p[1], up], 1),
            ("turn", want_yaw, 1), ("move", [src.p[0], src.p[1], grasp_z], 1), ("hold", 3, -1),
            ("move", [src.p[0], src.p[1], max(clear, grasp_z + 0.10)], -1)]
    if spec["kind"] != "lift":
        tgt = at_base(u, u.episode_target_obj.pose)
        th = P.OBJECTS[spec["target"]]["size"][2]
        top = tgt.p[2] + th / 2
        drop = top + (0.01 if spec["kind"] == "in" else 0.005) + src_h / 2
        plan += [("move", [tgt.p[0], tgt.p[1], max(clear, max(drop, top) + 0.06)], -1),
                 ("move", [tgt.p[0], tgt.p[1], drop], -1),
                 ("hold", 6, 1), ("move", [tgt.p[0], tgt.p[1], drop + 0.06], 1)]
    plan += [("hold", 60, 1 if spec["kind"] != "lift" else -1)]
    ever, first, step, done, info = False, None, 0, False, {}
    flags = {}
    for what, arg, grip in plan:
        n_hold = arg if what == "hold" else 0
        while not done:
            a = np.zeros(7)
            a[6] = grip
            if what == "move":
                d = np.asarray(arg) - target
                if np.linalg.norm(d) < 1e-3:
                    break
                fast = abs(d[2]) < 1e-3 and target[2] >= clear - 1e-3   # level travel above everything
                d = d * min(1.0, (TRANSIT if fast else STEP) / np.linalg.norm(d))
                a[:3] = d
                target = target + d
            elif what == "turn":
                d = arg - yaw_done
                if abs(d) < 1e-3:
                    break
                d = float(np.clip(d, -0.25, 0.25))
                a[5] = d
                yaw_done += d
            else:
                if n_hold <= 0:
                    break
                n_hold -= 1
            obs, _, terminated, truncated, info = env.step(a)
            step += 1
            if frames is not None:
                frames.append(obs["image"]["3rd_view_camera"]["rgb"])
            for k in ("is_src_obj_grasped", "consecutive_grasp", "moved_correct_obj", "moved_wrong_obj"):
                flags[k] = flags.get(k, False) or bool(info.get(k))
            if info.get("success") and not ever:
                ever, first = True, step
            done = truncated
        if done:
            break
    return bool(info.get("success")), ever, first, step, flags


def contact_sheet(tasks, layout_ids, path: Path):
    tiles = []
    for task in tasks:
        env = E.make(task)
        for lid in layout_ids:
            obs, _ = env.reset(options={"obj_init_options": {"episode_id": lid}})
            img = np.ascontiguousarray(obs["image"]["3rd_view_camera"]["rgb"][..., :3]).astype(np.uint8)
            img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
            band = np.full((44, 320, 3), 250, np.uint8)
            cls = P.REGISTRY[task]["cls"].lower()
            cv2.putText(band, P.instruction(task), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.putText(band, f"{task.replace('practice_', '')} | layout {lid} | {cls}", (6, 37),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
            tiles.append(np.vstack([img, band]))
        env.close()
    cols = 4 if len(layout_ids) == 1 else len(layout_ids)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"contact sheet: {len(tasks)} tasks x {len(layout_ids)} layouts -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=P.RUNNABLE, choices=P.RUNNABLE)
    ap.add_argument("--sheet", default=None, help="write a contact sheet of first frames here (PNG)")
    ap.add_argument("--sheet-layouts", type=int, nargs="+", default=[P.DEV_START])
    ap.add_argument("--expert", type=int, default=0, help="scripted-expert episodes per task (dev layouts)")
    ap.add_argument("--layout-start", type=int, default=P.DEV_START)
    ap.add_argument("--out", default=None, help="folder for the expert's results.json and first-episode clips")
    args = ap.parse_args()
    if args.sheet:
        contact_sheet(args.tasks, args.sheet_layouts, Path(args.sheet))
    if not args.expert:
        return
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    results = {}
    for task in args.tasks:
        env = E.make(task)
        eps = []
        for lid in range(args.layout_start, args.layout_start + args.expert):
            frames = [] if (out and not eps) else None
            t0 = time.time()
            ok, ever, first, steps, flags = expert_episode(env, task, lid, frames)
            eps.append(dict(layout=lid, success=ok, ever=ever, first=first, steps=steps, seconds=round(time.time() - t0, 1),
                            **flags))
            print(f"{task} layout {lid}: {'SUCCESS' if ok else 'fail'} (ever {ever}, first {first}) {steps} steps "
                  f"{flags} {eps[-1]['seconds']} s", flush=True)
            if frames:
                import imageio
                imageio.mimsave(out / f"expert-{P.short(task)}-{lid}.mp4", [f[..., :3] for f in frames], fps=10)
        env.close()
        results[task] = dict(cls=P.REGISTRY[task]["cls"], success=float(np.mean([e["success"] for e in eps])),
                             grasped=float(np.mean([e["is_src_obj_grasped"] for e in eps])), episodes=eps)
    print("== expert success at the last step: " + ", ".join(f"{P.short(t)} {r['success']:.2f}" for t, r in results.items()))
    if out:
        (out / "expert.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
