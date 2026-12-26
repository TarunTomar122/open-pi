"""One worker of a suite run: takes the episodes of its share that are not done yet, and appends a line per
episode to <out>/episodes.jsonl. run.py starts several, each in its simulator's own environment.
Every line says which model played it (identity.stamp). If the server's model is not run.json's, or changes while an episode
runs, that episode is not kept and the worker ends with code CHANGED.

  $PY worker.py --robot google_robot --server http://localhost:8800 --out DIR --share 0/5
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import identity  # noqa: E402
import suite_common as C  # noqa: E402

CHANGED = 3
MODULES = {"google_robot": "sim_google", "widowx": "sim_widowx", "franka": "sim_franka", "yam": "sim_yam"}


def configure(sim, policy):
    if hasattr(sim, "configure"):
        sim.configure(policy.info["robots"][sim.ROBOT])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=sorted(MODULES))
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--share", default="0/1", help="k/n: every n-th scene group from the k-th on")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0, help="at most this many episodes of each task (a smoke test)")
    ap.add_argument("--gif", type=int, default=2, help="clips of the first N episodes of each task")
    a = ap.parse_args()
    eps = [e for e in json.loads((HERE / "episodes.json").read_text())["episodes"] if e["robot"] == a.robot]
    if a.tasks:
        eps = [e for e in eps if e["task"] in a.tasks]
    seen, clip, some = {}, set(), []
    for e in eps:
        k = seen[e["task"]] = seen.get(e["task"], 0) + 1
        if k <= a.gif:
            clip.add(e["id"])
        if not a.limit or k <= a.limit:
            some.append(e)
    log = a.out / "episodes.jsonl"
    done = {json.loads(line)["id"] for line in log.open()} if log.exists() else set()
    k, n = (int(x) for x in a.share.split("/"))
    todo = [e for e in some[k::n] if e["id"] not in done]
    policy = C.Policy(a.server)
    mine, f = identity.stamp(policy.info, a.robot), a.out / "run.json"
    kept = json.loads(f.read_text()) if f.exists() else {}
    if kept.get("identity") and identity.stamp({**kept["info"], "robots": kept["robots"]}, a.robot) != mine:
        print(f"the server at {a.server} does not serve the model of {f}", flush=True)
        sys.exit(CHANGED)
    served = {k: policy.info.get(k) for k in ("run_id", "step", "weights", "weights_digest")}
    act = int(policy.info["robots"][a.robot]["act_steps"])
    sim = importlib.import_module(MODULES[a.robot]).Sim()
    configure(sim, policy)
    failures = 0
    for e in todo:
        try:
            rec, frames, traj = C.run_episode(sim, policy, e, act, e["id"] in clip)
            now = policy.look()
        except Exception:            # noqa: BLE001 - reported, and run.py refuses a report with a hole in it
            traceback.print_exc()
            failures += 1
            if failures > 3:
                sys.exit(1)
            sim = importlib.import_module(MODULES[a.robot]).Sim()
            configure(sim, policy)
            continue
        if identity.stamp(now, a.robot) != mine:
            print(f"{e['id']}: not kept. The server at {a.server} serves another model now (step {now.get('step')} of {now.get('run_id')})", flush=True)
            sys.exit(CHANGED)
        rec["served"], rec["stamp"] = served, mine
        name = e["id"].replace("/", "_")
        notes = rec.pop("notes")
        if frames and "cleared" in rec:      # the long tasks: a film with the count on it, to put checkpoints side by side
            C.write_mp4(frames, notes, a.out / "videos" / f"{name}.mp4", sim.HZ)
        elif frames:
            C.write_gif(frames, a.out / "clips" / f"{name}-{'ok' if rec['success'] else 'fail'}.gif", sim.HZ)
        (a.out / "traj").mkdir(parents=True, exist_ok=True)
        C.np.savez_compressed(a.out / "traj" / f"{name}.npz", **traj)
        rec["worker"], rec["at"] = a.share, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        C.append(log, rec)
        print(f"{e['id']}: {'SUCCESS' if rec['success'] else 'fail'} (ever {rec['success_ever']}, progress {rec['progress']}) "
              f"{rec['steps']} steps, {rec['calls']} calls, {rec['seconds']} s, of it policy {rec['policy_seconds']} s", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
