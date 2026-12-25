"""The suite's driver and its report.

  python run.py go --server http://localhost:8800 --out DIR --envs envs.json [--robots yam franka] [--workers 6]
  python run.py report --out DIR [--json]
  python run.py compare DIR_A DIR_B ...

go starts the workers (each in its simulator's own Python) robot by robot, starts them again where they stopped, and
ends with the report. envs.json names each robot's Python and its variables; it holds machine paths, so it is not in
the repository:
  {"franka": {"python": "...", "env": {"MLSPACES_ASSETS_DIR": "..."}, "workers": 4}, ...}

The score of a robot is the plain mean of its tasks' success rates (so a task with more layouts weighs no more), and
the suite's score is the plain mean of the four robots. Success is the task's condition at the last step of the
benchmark's own step limit. A robot whose list is not complete gets no score. `extra` tasks and `cleared` counts
(clear the desk, bottles in the bin) stand beside the score.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze  # noqa: E402

ROBOTS = ("widowx", "google_robot", "franka", "yam")


def frozen() -> list[dict]:
    return json.loads((HERE / "episodes.json").read_text())["episodes"]


def results(out: Path) -> dict:
    f, r = out / "episodes.jsonl", {}
    for line in (f.open() if f.exists() else ()):
        d = json.loads(line)
        r.setdefault(d["id"], d)
    return r


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else None


def report(out: Path) -> dict:
    got, by = results(out), defaultdict(lambda: defaultdict(list))
    for e in frozen():
        by[e["robot"]][e["task"]].append(e)
    meta = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    rep = dict(policy=meta.get("info", {}), episodes_sha256=freeze.digest(), robots={}, extra={}, cleared={})
    if meta.get("episodes_sha256") not in (None, rep["episodes_sha256"]):
        raise SystemExit("this run used another episodes.json: check out the suite it was made with")
    for robot in ROBOTS:
        tasks, var, whole = {}, 0.0, True
        for task, eps in by[robot].items():
            rs = [got[e["id"]] for e in eps if e["id"] in got]
            row = dict(done=len(rs), of=len(eps), success=mean(r["success"] for r in rs), success_ever=mean(r["success_ever"] for r in rs),
                       progress=mean(r["progress"] for r in rs), progress_best=mean(r["progress_best"] for r in rs),
                       nonfinite=sum(r["nonfinite_calls"] for r in rs))
            c = [r for r in rs if "cleared" in r]
            if c:
                rep["cleared"][f"{robot}/{task}"] = dict(done=len(rs), of=len(eps), mean_cleared=mean(r["cleared"] for r in c),
                                                         mean_objects=mean(r["objects"] for r in c), all_cleared=row["success"])
            if eps[0].get("extra"):
                rep["extra"][f"{robot}/{task}"] = row
                continue
            tasks[task] = row
            whole &= len(rs) == len(eps)
            if rs:                       # (s + 1) / (n + 2) keeps the error of a task at 0% or 100% from being 0
                p, n = (row["success"] * len(rs) + 1) / (len(rs) + 2), len(rs)
                var += p * (1 - p) / n
        if tasks:
            k = len(tasks)
            rep["robots"][robot] = dict(tasks=tasks, complete=whole, episodes=sum(t["done"] for t in tasks.values()),
                                        score=mean(t["success"] for t in tasks.values()) if whole else None,
                                        plus_minus=1.96 * math.sqrt(var) / k if whole else None,
                                        progress=mean(t["progress_best"] for t in tasks.values()) if whole else None)
    r = rep["robots"].values()
    all_in = len(rep["robots"]) == len(ROBOTS) and all(x["complete"] for x in r)
    rep["score"] = mean(x["score"] for x in r) if all_in else None
    rep["plus_minus"] = math.sqrt(sum(x["plus_minus"] ** 2 for x in r)) / len(ROBOTS) if all_in else None
    return rep


def pc(x):
    return "    -" if x is None else f"{100 * x:5.1f}"


def show(rep: dict):
    i = rep["policy"]
    print(f"{i.get('policy', '?')}  step {i.get('step', '?')}  {i.get('weights', '')}   episodes.json {rep['episodes_sha256'][:12]}")
    print(f"{'':34s}{'done':>9s}  last   ever   best progress   (%)")
    for robot, r in rep["robots"].items():
        s = f"{pc(r['score'])} +- {100 * r['plus_minus']:.1f}   best progress {pc(r['progress'])}" if r["complete"] else f"incomplete: {r['episodes']} episodes, no score"
        print(f"{robot}: {s}")
        for t, x in r["tasks"].items():
            print(f"    {t:30s}{x['done']:4d}/{x['of']:<4d} {pc(x['success'])}  {pc(x['success_ever'])}  {pc(x['progress_best'])}")
    print("four-robot average: " + (f"{pc(rep['score'])} +- {100 * rep['plus_minus']:.1f}" if rep["score"] is not None else "not yet: it needs all four robots complete"))
    for t, c in rep["cleared"].items():
        if c["done"]:
            print(f"{t}: cleared {c['mean_cleared']:.2f} of {c['mean_objects']:.1f} on average, everything in {pc(c['all_cleared'])}% of {c['done']} ({c['of']} in the list)")


def go(a):
    a.out.mkdir(parents=True, exist_ok=True)
    envs = json.loads(a.envs.read_text())
    info = json.loads(urllib.request.urlopen(a.server.rstrip("/") + "/info", timeout=60).read())
    robots = [r for r in (a.robots or ROBOTS) if r in info["robots"] and r in envs]
    f, sha = a.out / "run.json", freeze.digest()
    old = json.loads(f.read_text()) if f.exists() else None
    keep = {k: info.get(k) for k in ("policy", "step", "weights", "ckpt", "reasoning", "quality")}
    if old and (old["episodes_sha256"] != sha or old["info"] != keep):
        raise SystemExit(f"{a.out} holds another policy's or another list's episodes: use a new folder")
    f.write_text(json.dumps(dict(info=keep, episodes_sha256=sha, robots=info["robots"], started=(old or {}).get("started") or time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
    want = defaultdict(set)
    for e in frozen():
        if (not a.tasks or e["task"] in a.tasks):
            want[e["robot"]].add(e["id"])
    for robot in robots:
        for attempt in range(3):
            left = want[robot] - set(results(a.out))
            if not left:
                break
            n = min(a.workers or envs[robot].get("workers", 4), len(left))
            print(f"{robot}: {len(left)} episodes to do, {n} workers" + (f" (try {attempt + 1})" if attempt else ""), flush=True)
            ps, t0 = [], time.time()
            for k in range(n):
                cmd = [envs[robot]["python"], str(HERE / "worker.py"), "--robot", robot, "--server", a.server, "--out", str(a.out),
                       "--share", f"{k}/{n}"] + (["--tasks", *a.tasks] if a.tasks else [])
                log = open(a.out / f"{robot}-{k}.log", "a")
                ps.append(subprocess.Popen(cmd, env={**os.environ, **envs[robot].get("env", {})}, stdout=log, stderr=log, cwd=HERE))
            for p in ps:
                p.wait()
            print(f"  {(time.time() - t0) / 60:.0f} min", flush=True)
    rep = report(a.out)
    (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    show(rep)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    g = sub.add_parser("go")
    g.add_argument("--server", required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--envs", type=Path, required=True)
    g.add_argument("--robots", nargs="*")
    g.add_argument("--tasks", nargs="*")
    g.add_argument("--workers", type=int, default=0, help="per robot, one robot at a time (0: what envs.json says)")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--json", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("runs", type=Path, nargs="+")
    a = ap.parse_args()
    if a.do == "go":
        go(a)
    elif a.do == "report":
        rep = report(a.out)
        print(json.dumps(rep, indent=1)) if a.json else show(rep)
    else:
        for x in a.runs:
            rep = report(x)
            print(f"{x.name:28s} average {pc(rep['score'])}  " + "  ".join(f"{k} {pc(v['score'])}" for k, v in rep["robots"].items()) + "  "
                  + "  ".join(f"{k} {v['mean_cleared']:.1f}/{v['mean_objects']:.1f}" for k, v in rep["cleared"].items() if v["done"]))


if __name__ == "__main__":
    main()
