"""One worker of a suite run: takes the episodes of its share that are not done yet, and appends a line per
episode to <out>/episodes.jsonl. run.py starts several, each in its simulator's own environment.
Every line says which model and which code played it (identity.stamp). The worker ends with code CHANGED, and does not keep the
episode it is at, when the server serves another model or other code than run.json says, when the folder holds another one's
episodes, or when run.json changes under it: it is read again before every line that is written.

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


def other(out: Path, robot: str, mine: str, had: bool = True) -> str:
    """Why the folder is not that of the policy with this stamp, or "". had: there was a run.json when this worker started; a worker
    started by hand needs none."""
    f = out / "run.json"
    if not f.exists():
        return f"{f} is gone: the folder was set aside" if had else ""
    kept = json.loads(f.read_text())
    if kept.get("identity") != identity.FORMAT:
        return f"{f} is from an older suite"
    if identity.stamps(kept, robot)[-1] != mine:
        return f"{f} names another model or other code (step {kept['info'].get('step')} of {kept['info'].get('run_id')})"
    return ""


def main():
    code = identity.client_files()               # as imported, or about to be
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
    lines = [json.loads(line) for line in log.open()] if log.exists() else []
    done = {d["id"] for d in lines}
    k, n = (int(x) for x in a.share.split("/"))
    todo = [e for e in some[k::n] if e["id"] not in done]
    policy = C.Policy(a.server)
    mine, had = identity.stamp(policy.info, a.robot, code), (a.out / "run.json").exists()

    def stop(why, e=None):
        print((f"{e['id']}: not kept. " if e else "") + why, flush=True)
        sys.exit(CHANGED)
    if why := other(a.out, a.robot, mine, had):
        stop(f"the server at {a.server} or this worker's code is not the folder's: {why}")
    known = identity.stamps(json.loads((a.out / "run.json").read_text()), a.robot) if had else [mine]
    if odd := [d["id"] for d in lines if d["robot"] == a.robot and d.get("stamp") not in known]:
        stop(f"{len(odd)} episodes in {log} were played by another model or other code, {odd[0]} first")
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
        if identity.stamp(now, a.robot, code) != mine:
            stop(f"the server at {a.server} serves another model or other code now (step {now.get('step')} of {now.get('run_id')})", e)
        if why := other(a.out, a.robot, mine, had):
            stop(why, e)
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
        if why := other(a.out, a.robot, mine, had):       # again: a film takes seconds to write
            stop(why, e)
        C.append(log, rec)
        print(f"{e['id']}: {'SUCCESS' if rec['success'] else 'fail'} (ever {rec['success_ever']}, progress {rec['progress']}) "
              f"{rec['steps']} steps, {rec['calls']} calls, {rec['seconds']} s, of it policy {rec['policy_seconds']} s", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
