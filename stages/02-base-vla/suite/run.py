"""The suite's driver and its report.

  python run.py go --server http://localhost:8800 --out DIR --envs envs.json [--robots yam franka] [--workers 6] [--force]
  python run.py report --out DIR [--json]
  python run.py compare DIR_A DIR_B ...        # each against DIR_A, episode by episode

go starts the workers (each in its simulator's own Python) robot by robot, starts them again where they stopped, and
ends with the report. envs.json names each robot's Python and its variables; it holds machine paths, so it is not in
the repository:
  {"franka": {"python": "...", "env": {"MLSPACES_ASSETS_DIR": "..."}, "workers": 4}, ...}

DIR belongs to one served model (identity.py: run, step, weights, settings, robots). go refuses a folder that holds another
one's episodes and names what differs; --force moves what is there into DIR/old-<time>/ and starts again. report refuses
episodes that another model played.

The score of a robot is the plain mean of its tasks' success rates (so a task with more layouts weighs no more), and
the suite's score is the plain mean of the four robots. Success is the task's condition at the last step of the
benchmark's own step limit. A robot whose list is not complete gets no score. `extra` tasks and `cleared` counts
(clear the desk, bottles in the bin) stand beside the score.

Every number comes with its 95% range: Wilson's for a task, and for a robot from its tasks'. Several seeds on one layout count
as one draw as far as the layout decides the outcome (spread). compare redraws whole layouts, the same ones for both runs: they
met the same layouts with the same noise, so the difference is known better than either score.

A broken call is a chunk with a number that was infinite or missing; the server turns those numbers into 0. Any of them is printed
as a WARNING and makes the exit code 2; a robot with more than BROKEN_MOST of its calls broken gets no score.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze  # noqa: E402
import identity  # noqa: E402

ROBOTS = ("widowx", "google_robot", "franka", "yam")
Z = 1.96
BROKEN_MOST = 0.001         # of a robot's calls: above it the score says more about the numbers than about the policy
REDRAWS = 2000
CHANGED = 3                 # worker.py: the server serves another model


def frozen() -> list[dict]:
    return json.loads((HERE / "episodes.json").read_text())["episodes"]


def results(out: Path) -> dict:
    f, r = out / "episodes.jsonl", {}
    for line in (f.open() if f.exists() else ()):
        d = json.loads(line)
        r.setdefault(d["id"], d)
    return r


def record(out: Path) -> dict:
    f = out / "run.json"
    return json.loads(f.read_text()) if f.exists() else {}


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else None


# ---------- how sure ----------
def wilson(p: float, n: float) -> tuple[float, float]:
    """Wilson's 95% range of a share p seen on n independent trials (n need not be whole)."""
    d, mid = 1 + Z * Z / n, p + Z * Z / (2 * n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return max(0.0, (mid - half) / d), min(1.0, (mid + half) / d)


def spread(rs: list[dict]) -> float:
    """How many independent trials the episodes of a task are worth, for new layouts. One seed per layout: as many as there are.
    Several seeds (the WidowX's three): as many as the spread between the layouts' own means allows, at most the episodes and, when
    every episode ends the same way, the layouts."""
    by = defaultdict(list)
    for r in rs:
        by[r["layout"]].append(float(r["success"]))
    n, L, p = len(rs), len(by), mean(float(r["success"]) for r in rs)
    if n == L or L < 2:
        return float(L)
    if p in (0.0, 1.0):
        return float(L)
    between = sum((mean(v) - p) ** 2 for v in by.values()) / (L * (L - 1))
    return n / max(1.0, between / (p * (1 - p) / (n - 1)))


def percentile(v: list[float], q: float) -> float:
    v = sorted(v)
    at = q * (len(v) - 1)
    i = int(at)
    return v[i] + (at - i) * (v[min(i + 1, len(v) - 1)] - v[i])


def difference(a: dict, b: dict, robot: str) -> dict | None:
    """The robot's score in run b minus run a (each {episode id: record}), with its 95% range: layouts redrawn with all their seeds,
    the same ones in both runs. None unless both have every episode. draws: for the four-robot average."""
    tasks, changed = defaultdict(lambda: defaultdict(list)), 0
    for e in frozen():
        if e["robot"] != robot or e.get("extra"):
            continue
        if e["id"] not in a or e["id"] not in b:
            return None
        d = int(b[e["id"]]["success"]) - int(a[e["id"]]["success"])
        changed += d != 0
        tasks[e["task"]][e["layout"]].append(d)
    per = [[mean(v) for v in t.values()] for t in tasks.values()]
    g = random.Random(robot)
    draws = [mean(sum(g.choices(v, k=len(v))) / len(v) for v in per) for _ in range(REDRAWS)] if changed else [0.0] * REDRAWS
    return dict(diff=mean(mean(v) for v in per), changed=changed, low=percentile(draws, 0.025), high=percentile(draws, 0.975), draws=draws)


# ---------- the report ----------
def check_stamps(out: Path, meta: dict, got: dict):
    """Every episode was played by the model that run.json names."""
    want = {r: identity.stamp({**meta["info"], "robots": meta["robots"]}, r) for r in meta["robots"]}
    odd = [d for d in got.values() if d.get("stamp") != want.get(d["robot"])]
    if odd:
        by = sorted({f"step {(d.get('served') or {}).get('step')} of {(d.get('served') or {}).get('run_id')}" for d in odd})
        raise SystemExit(f"{out}: {len(odd)} of {len(got)} episodes were not played by the model in run.json (step {meta['info'].get('step')} of "
                         f"{meta['info'].get('run_id')}) but by {', '.join(by)}: no report. {odd[0]['id']} is the first")


def report(out: Path) -> dict:
    got, by = results(out), defaultdict(lambda: defaultdict(list))
    for e in frozen():
        by[e["robot"]][e["task"]].append(e)
    meta = record(out)
    rep = dict(policy=meta.get("info", {}), identified=bool(meta.get("identity")), not_trained=meta.get("not_trained") or [],
               episodes_sha256=freeze.digest(), robots={}, extra={}, cleared={}, broken={}, texts_cut=[0, 0])
    if meta.get("episodes_sha256") not in (None, rep["episodes_sha256"]):
        raise SystemExit("this run used another episodes.json: check out the suite it was made with")
    if rep["identified"]:
        check_stamps(out, meta, got)
    for robot in ROBOTS:
        tasks, var, whole = {}, 0.0, True
        for task, eps in by[robot].items():
            rs = [got[e["id"]] for e in eps if e["id"] in got]
            row = dict(done=len(rs), of=len(eps), success=mean(r["success"] for r in rs), success_ever=mean(r["success_ever"] for r in rs),
                       progress=mean(r["progress"] for r in rs), progress_best=mean(r["progress_best"] for r in rs),
                       nonfinite=sum(r["nonfinite_calls"] for r in rs), calls=sum(r.get("calls") or 0 for r in rs), low=None, high=None)
            for i, k in enumerate(("texts_cut", "texts_written")):
                rep["texts_cut"][i] += sum(r.get(k) or 0 for r in rs)
            if row["nonfinite"]:
                rep["broken"][f"{robot}/{task}"] = dict(calls=row["nonfinite"], of=row["calls"], episodes=sum(r["nonfinite_calls"] > 0 for r in rs))
            if rs:
                n = spread(rs)
                row["low"], row["high"] = wilson(row["success"], n)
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
                p = (row["success"] * n + 1) / (n + 2)
                var += p * (1 - p) / n
        if tasks:
            k, calls, bad = len(tasks), sum(t["calls"] for t in tasks.values()), sum(t["nonfinite"] for t in tasks.values())
            why = None if whole else f"incomplete: {sum(t['done'] for t in tasks.values())} episodes"
            if whole and bad > BROKEN_MOST * calls:
                why = f"{bad:,} of {calls:,} calls broken"
            rep["robots"][robot] = dict(tasks=tasks, complete=whole, episodes=sum(t["done"] for t in tasks.values()), calls=calls, nonfinite=bad,
                                        no_score=why, score=mean(t["success"] for t in tasks.values()) if why is None else None,
                                        plus_minus=Z * math.sqrt(var) / k if why is None else None,
                                        ever=mean(t["success_ever"] for t in tasks.values()) if whole else None,
                                        progress=mean(t["progress_best"] for t in tasks.values()) if whole else None)
    r = rep["robots"].values()
    all_in = len(rep["robots"]) == len(ROBOTS) and all(x["score"] is not None for x in r)
    rep["score"] = mean(x["score"] for x in r) if all_in else None
    rep["plus_minus"] = math.sqrt(sum(x["plus_minus"] ** 2 for x in r)) / len(ROBOTS) if all_in else None
    rep["nonfinite"] = sum(x["calls"] for x in rep["broken"].values())
    return rep


def pc(x):
    return "    -" if x is None else f"{100 * x:5.1f}"


def signed(x):
    return f"{100 * x:+.1f}"


def warnings(rep: dict, name: str = "") -> list[str]:
    at = f"WARNING {name}: " if name else "WARNING "
    out = []
    if rep["nonfinite"]:
        out.append(f"{at}{rep['nonfinite']:,} BROKEN CALLS: the chunk held infinite or missing numbers, which became 0. The model or its precision is at fault: "
                   + ", ".join(f"{t} {x['calls']:,} of {x['of']:,} in {x['episodes']} episodes" for t, x in rep["broken"].items()))
    if rep["texts_cut"][0]:
        out.append(f"{at}{rep['texts_cut'][0]:,} of {rep['texts_cut'][1]:,} reasoning texts ran into the token cap and were cut")
    if rep["not_trained"]:
        out.append(f"{at}the run did not train on {', '.join(rep['not_trained'])}: the robot, its scaling and its tag are new to the checkpoint")
    if not rep["identified"]:
        out.append(f"{at}the folder is from before 26 December and does not say which run or settings played its episodes")
    return out


def show(rep: dict):
    i = rep["policy"]
    print(f"{i.get('policy', '?')}  run {i.get('run_id') or '?'}  step {i.get('step', '?')}  {i.get('weights', '')}  {i.get('ckpt') or ''}  "
          f"digest {i.get('weights_digest') or '-'}   episodes.json {rep['episodes_sha256'][:12]}")
    said = warnings(rep)
    print("".join(f"{w}\n" for w in said), end="")
    print(f"{'':34s}{'done':>9s}  last  (95% range)      ever   best progress   (%)")
    for robot, r in rep["robots"].items():
        print(f"{robot}: " + (f"{pc(r['score'])} +- {100 * r['plus_minus']:.1f}   any time {pc(r['ever'])}   best progress {pc(r['progress'])}"
                              if r["no_score"] is None else f"NO SCORE, {r['no_score']}"))
        for t, x in r["tasks"].items():
            print(f"    {t:30s}{x['done']:4d}/{x['of']:<4d} {pc(x['success'])}  ({pc(x['low'])} to {pc(x['high'])})  {pc(x['success_ever'])}  {pc(x['progress_best'])}"
                  + (f"   BROKEN CALLS {x['nonfinite']:,} of {x['calls']:,}" if x["nonfinite"] else ""))
    print("four-robot average: " + (f"{pc(rep['score'])} +- {100 * rep['plus_minus']:.1f}" if rep["score"] is not None else "not yet: it needs a score of all four robots"))
    for t, c in rep["cleared"].items():
        if c["done"]:
            print(f"{t}: cleared {c['mean_cleared']:.2f} of {c['mean_objects']:.1f} on average, everything in {pc(c['all_cleared'])}% of {c['done']} ({c['of']} in the list)")
    if rep["nonfinite"]:                 # again at the end: the first lines scroll away
        print(said[0])


def compare(runs: list[Path]) -> tuple[list[dict], int]:
    """Every run's scores with their ranges, and each run against the first. Those differences, and the broken calls of all runs."""
    reps = [report(x) for x in runs]
    for x, rep in zip(runs, reps):
        print("".join(f"{w}\n" for w in warnings(rep, x.name)), end="")
    out, first = [], results(runs[0])
    cell = lambda k, v: f"{k} " + (f"{pc(v['score'])} +- {100 * v['plus_minus']:.1f}" if v.get("score") is not None else f"    - ({v.get('no_score') or 'not all robots'})")
    print("success at the last step, % +- half of the 95% range")
    for x, rep in zip(runs, reps):
        print(f"{x.name:28s} {cell('average', rep)}   " + "   ".join(cell(k, v) for k, v in rep["robots"].items()))
        print(f"{'':28s} at any time: " + "   ".join(f"{k} {pc(v['ever'])}" for k, v in rep["robots"].items())
              + "".join(f"   {k} cleared {v['mean_cleared']:.1f}/{v['mean_objects']:.1f}" for k, v in rep["cleared"].items() if v["done"]))
    for x, rep in zip(runs[1:], reps[1:]):
        got, ds = results(x), {}
        print(f"\n{x.name} minus {runs[0].name}, points (95% range over layouts, the same ones for both)")
        for robot in ROBOTS:
            if any(r["robots"][robot]["score"] is None for r in (reps[0], rep)):
                print(f"    {robot:14s} no difference: one of the two has no score")
                continue
            d = ds[robot] = difference(first, got, robot)
            print(f"    {robot:14s} {signed(d['diff']):>6s}  ({signed(d['low'])} to {signed(d['high'])})   {d['changed']} episodes end otherwise"
                  + ("" if d["low"] > 0 or d["high"] < 0 else ": no clear difference" if d["changed"] else ": the same result everywhere"))
        if len(ds) == len(ROBOTS):
            draws = [mean(v) for v in zip(*(d["draws"] for d in ds.values()))]
            d = ds["average"] = dict(diff=mean(d["diff"] for d in ds.values()), low=percentile(draws, 0.025), high=percentile(draws, 0.975))
            print(f"    {'average':14s} {signed(d['diff']):>6s}  ({signed(d['low'])} to {signed(d['high'])})")
        out.append(dict(run=x.name, against=runs[0].name, **{k: {a: b for a, b in d.items() if a != "draws"} for k, d in ds.items()}))
    return out, sum(rep["nonfinite"] for rep in reps)


# ---------- a run ----------
def set_aside(out: Path):
    """--force: everything in the folder goes into old-<time>/. Nothing is deleted and nothing is mixed."""
    old = out / time.strftime("old-%Y%m%dT%H%M%S", time.gmtime())
    here = [f for f in out.iterdir() if not f.name.startswith("old-")]
    if here:
        old.mkdir()
        for f in here:
            f.rename(old / f.name)
        print(f"set aside what was in {out}: {old}", flush=True)


def claim(out: Path, info: dict, force: bool = False):
    """Write run.json for the served model, or stop if the folder holds another one's episodes."""
    out.mkdir(parents=True, exist_ok=True)
    if force:
        set_aside(out)
    sha, old = freeze.digest(), record(out)
    here = dict(identity.of(info), robots=info["robots"])
    why = []
    if not old and results(out):
        why = ["there is no run.json, so nobody knows whose they are"]
    elif old and not old.get("identity"):
        why = ["run.json is from before 26 December and does not name the run, the settings or the weights"]
    elif old:
        why = identity.differences({**old["info"], "robots": old["robots"]}, here)
    if old and old.get("episodes_sha256") != sha:
        why.append("another episodes.json")
    if why and not results(out):         # a run that never finished an episode: nothing to mix with
        old, why = {}, []
    if why:
        raise SystemExit(f"{out} holds the episodes of another policy, or of one that cannot be told apart from this one:\n  " + "\n  ".join(why)
                         + "\nUse a new --out for this checkpoint, or --force to set the old episodes aside and start again")
    (out / "run.json").write_text(json.dumps(dict(
        identity=identity.FORMAT, info=identity.of(info), robots={**(old.get("robots") or {}), **info["robots"]}, not_trained=info.get("not_trained") or [],
        ckpt_mtime=info.get("ckpt_mtime"), episodes_sha256=sha, started=old.get("started") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))


def go(a) -> dict:
    envs = json.loads(a.envs.read_text())
    info = json.loads(urllib.request.urlopen(a.server.rstrip("/") + "/info", timeout=60).read())
    robots = [r for r in (a.robots or ROBOTS) if r in info["robots"] and r in envs]
    claim(a.out, info, a.force)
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
            if any(p.returncode == CHANGED for p in ps):
                raise SystemExit(f"stopped: the server at {a.server} no longer serves the model of {a.out / 'run.json'}. The episodes in the "
                                 "folder are that model's; serve it again to go on")
    rep = report(a.out)
    (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    show(rep)
    return rep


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
    g.add_argument("--force", action="store_true", help="set aside what --out holds (in old-<time>/) and start again")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--json", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("runs", type=Path, nargs="+")
    a = ap.parse_args()
    if a.do == "go":
        broken = go(a)["nonfinite"]
    elif a.do == "report":
        rep = report(a.out)
        print(json.dumps(rep, indent=1)) if a.json else show(rep)
        broken = rep["nonfinite"]
    else:
        broken = compare(a.runs)[1]
    sys.exit(2 if broken else 0)


if __name__ == "__main__":
    main()
