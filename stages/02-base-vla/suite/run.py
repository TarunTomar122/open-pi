"""The suite's driver and its report.

  python run.py go --server http://localhost:8800 --out DIR --envs envs.json [--robots yam franka] [--workers 6]
                [--force] [--force-code]
  python run.py report --out DIR [--json]
  python run.py compare DIR_A DIR_B ...        # each against DIR_A, episode by episode

go starts the workers (each in its simulator's own Python) robot by robot, starts them again where they stopped, and
ends with the report. envs.json names each robot's Python and its variables; it holds machine paths, so it is not in
the repository:
  {"franka": {"python": "...", "env": {"MLSPACES_ASSETS_DIR": "..."}, "workers": 4}, ...}

DIR belongs to one served model (identity.py: run, step, weights, settings, robots) and one version of the code around it. go
refuses a folder that holds another one's episodes and names what differs; --force moves what is there into DIR/old-<time>/ and
starts again. After a change to the code alone, --force-code goes on instead: run.json names both versions and the report counts
the episodes of each. report refuses episodes that another model played. One go at a time writes to a folder (run.lock).

The score of a robot is the plain mean of its tasks' success rates (so a task with more layouts weighs no more), and
the suite's score is the plain mean of the four robots. Success is the task's condition at the last step of the
benchmark's own step limit. A robot whose list is not complete gets no score. `extra` tasks and `cleared` counts
(clear the desk, bottles in the bin) stand beside the score.

Every number comes with its 95% range: Wilson's for a task, and for a robot from its tasks'. Several seeds on one layout count
as one draw as far as the layout decides the outcome (spread). compare redraws whole layouts, the same ones for both runs: they
met the same layouts with the same noise, so the difference is known better than either score.

A broken call is a chunk with a number that was infinite or missing; the server turns those numbers into 0. Any of them is printed
as a WARNING; a robot with more than BROKEN_MOST of its calls broken gets no score.

Exit codes: 0 done; 1 stopped, with the reason (another model's folder, a folder in use); 2 a wrong command line; 4 done, but with
broken calls; 5 episodes are missing, also when calls were broken: for go, of those it was asked for (run it again); for report and
compare, of a robot that has some.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from operator import mul
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze  # noqa: E402
import identity  # noqa: E402

ROBOTS = ("widowx", "google_robot", "franka", "yam")
Z = 1.96
BROKEN_MOST = 0.001         # of a robot's calls: above it the score says more about the numbers than about the policy
REDRAWS, FLIPS = 2000, 4000
CHANGED = 3                 # worker.py: another model, other code or another folder than it started with
BROKEN, MISSING = 4, 5      # exit codes; 2 is argparse's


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
    the same ones in both runs. None unless both have every episode. p: see flips. draws, parts: for the four-robot average."""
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
    parts = [d / len(v) / len(per) for v in per for d in v if d]
    return dict(diff=mean(mean(v) for v in per), changed=changed, low=percentile(draws, 0.025), high=percentile(draws, 0.975), p=flips(parts), draws=draws, parts=parts)


def flips(parts: list[float]) -> float:
    """How often a difference this large comes from nothing: if the two runs were equally good, what each changed layout adds to the
    difference could as well have had the other sign. The redrawn range is too narrow when few layouts change: 4 changes, all one way,
    exclude 0 there, and here p is 0.125. It takes 6 to get under 0.05."""
    g, seen = random.Random(0), abs(sum(parts)) - 1e-12
    if not parts:
        return 1.0
    if len(parts) <= 12:                 # all of them
        each = [abs(sum(x if k >> i & 1 else -x for i, x in enumerate(parts))) for k in range(2 ** len(parts))]
        return sum(x >= seen for x in each) / len(each)
    return (1 + sum(abs(sum(map(mul, parts, g.choices((1, -1), k=len(parts))))) >= seen for _ in range(FLIPS))) / (1 + FLIPS)


def verdict(d: dict) -> str:
    return ("" if (d["low"] > 0 or d["high"] < 0) and d["p"] < 0.05 else ": the same result everywhere" if not d["changed"]
            else f": too few changes to tell (p {d['p']:.2f})" if len(d["parts"]) < 6 else f": no clear difference (p {d['p']:.2f})")


# ---------- the report ----------
def check_stamps(out: Path, meta: dict, got: dict):
    """Every episode was played by the model that run.json names."""
    want = {r: identity.stamps(meta, r) for r in meta["robots"]}
    odd = [d for d in got.values() if d.get("stamp") not in want.get(d["robot"], ())]
    if odd:
        by = sorted({f"step {(d.get('served') or {}).get('step')} of {(d.get('served') or {}).get('run_id')}" for d in odd})
        raise SystemExit(f"{out}: {len(odd)} of {len(got)} episodes were not played by the model in run.json (step {meta['info'].get('step')} of "
                         f"{meta['info'].get('run_id')}) but by {', '.join(by)}: no report. {odd[0]['id']} is the first. "
                         "Use a new --out, or go --force to set them all aside and start again")


def by_code(meta: dict, got: dict) -> dict | None:
    """After --force-code: when each version of the code began, what changed, and how many episodes of each robot it played. A
    robot whose files did not change counts for the earliest version."""
    code = meta["code"]
    if len(code) < 2:
        return None
    robots = {r: identity.stamps(meta, r) for r in {d["robot"] for d in got.values()}}
    n = [defaultdict(int) for _ in code]
    for d in got.values():
        n[robots[d["robot"]].index(d["stamp"])][d["robot"]] += 1
    return dict(since=[v["since"] for v in code], episodes=[dict(x) for x in n],
                changed=[identity.code_differences(v, w, ROBOTS) for v, w in zip(code, code[1:])])


def report(out: Path) -> dict:
    got, by = results(out), defaultdict(lambda: defaultdict(list))
    for e in frozen():
        by[e["robot"]][e["task"]].append(e)
    meta = record(out)
    rep = dict(policy=meta.get("info", {}), identified=meta.get("identity") == identity.FORMAT, code=None, not_trained=meta.get("not_trained") or [],
               episodes_sha256=freeze.digest(), robots={}, extra={}, cleared={}, broken={}, texts_cut=[0, 0])
    if meta.get("episodes_sha256") not in (None, rep["episodes_sha256"]):
        raise SystemExit("this run used another episodes.json: check out the suite it was made with")
    if rep["identified"]:
        check_stamps(out, meta, got)
        rep["code"] = by_code(meta, got)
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
    rep["missing"] = {k: x["of"] - x["done"] for k, x in {**{f"{n}/{t}": x for n, v in rep["robots"].items() if v["episodes"] for t, x in v["tasks"].items()},
                                                          **{k: x for k, x in rep["extra"].items() if x["done"]}}.items() if x["done"] < x["of"]}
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
        out.append(f"{at}the folder is from an older suite and does not say which run, settings or code played its episodes")
    if rep["code"]:
        c = rep["code"]
        out.append(f"{at}{len(c['since'])} VERSIONS OF THE CODE played this (--force-code): " + "; ".join(
            (f"then changed {' and '.join(c['changed'][i - 1])}; " if i else "") + f"from {t} " + (", ".join(f"{k} {n}" for k, n in sorted(e.items())) or "no") + " episodes"
            for i, (t, e) in enumerate(zip(c["since"], c["episodes"]))))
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


def exit_code(broken, missing) -> int:
    return MISSING if missing else BROKEN if broken else 0


def compare(runs: list[Path]) -> tuple[list[dict], list[dict]]:
    """Every run's scores with their ranges, and each run against the first. Those differences, and the reports."""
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
            print(f"    {robot:14s} {signed(d['diff']):>6s}  ({signed(d['low'])} to {signed(d['high'])})   {d['changed']} episodes end otherwise" + verdict(d))
        if len(ds) == len(ROBOTS):
            draws = [mean(v) for v in zip(*(d["draws"] for d in ds.values()))]
            parts = [x / len(ROBOTS) for d in ds.values() for x in d["parts"]]
            d = ds["average"] = dict(diff=mean(d["diff"] for d in ds.values()), changed=sum(d["changed"] for d in ds.values()), low=percentile(draws, 0.025), high=percentile(draws, 0.975), p=flips(parts), parts=parts)
            print(f"    {'average':14s} {signed(d['diff']):>6s}  ({signed(d['low'])} to {signed(d['high'])})" + verdict(d))
        a, b = (record(f) for f in (runs[0], x))
        if reps[0]["identified"] and rep["identified"] and (c := identity.code_differences(a["code"][-1], b["code"][-1], [r for r in ROBOTS if r in ds])):
            print(f"    note: the two were played by other code: {' and '.join(c)}")
        out.append(dict(run=x.name, against=runs[0].name, **{k: {a: b for a, b in d.items() if a not in ("draws", "parts")} for k, d in ds.items()}))
    return out, reps


# ---------- a run ----------
def write_json(f: Path, x):
    """Whole or not at all: a worker may read it at any moment."""
    new = f.with_name(f".{f.name}.{os.getpid()}")
    new.write_text(json.dumps(x, indent=1))
    os.replace(new, f)


def machine() -> str:
    """This machine and, where that can be told, this container: where a process number means something."""
    out = [socket.gethostname()]
    for f, read in (("/proc/sys/kernel/random/boot_id", lambda f: Path(f).read_text()), ("/proc/self/ns/pid", os.readlink)):
        try:
            out.append(read(f))
        except OSError:                      # not Linux
            pass
    return identity.word(out)


class Hold:
    """<out>/run.lock, while go runs: one run at a time writes to a folder. It names the machine, the process and the model, and is
    touched every BEAT seconds. A second go is refused while the first one lives: its process exists, or on another machine, which
    cannot be asked, the file was touched in the last DEAD seconds. The lock of a run that is gone is taken over."""
    BEAT, DEAD = 15, 120

    def __init__(self, out: Path, info: dict):
        self.f, self.out, self.lost, self.end = out / "run.lock", out, False, threading.Event()
        self.me = dict(host=socket.gethostname(), machine=machine(), pid=os.getpid(), stamp=identity.word([identity.of(info), info["robots"], identity.client_files()]),
                       run_id=info.get("run_id"), step=info.get("step"), since=now(), token=os.urandom(8).hex())

    def read(self, f: Path | None = None) -> dict | None:
        try:
            return json.loads((f or self.f).read_text())
        except FileNotFoundError:
            return None
        except ValueError:                   # it is being written
            return {}

    def age(self) -> float:
        """Seconds since it was touched, by the clock of the disk it is on: two machines' own clocks may differ."""
        t = self.f.with_name(f".clock.{self.me['token']}")
        try:
            t.touch()
            return t.stat().st_mtime - self.f.stat().st_mtime
        except FileNotFoundError:
            return math.inf
        finally:
            t.unlink(missing_ok=True)

    def lives(self, there: dict) -> bool:
        if there.get("machine") != self.me["machine"]:
            return self.age() < self.DEAD
        try:
            os.kill(int(there["pid"]), 0)
        except ProcessLookupError:
            return False
        except PermissionError:              # somebody else's process, so there is one
            pass
        return True

    def take(self, there: dict) -> bool:
        """Put this run's lock in the place of a dead one. Of several runs that find it dead, the one that creates the file named after
        it may, and only while the dead one is still there: a run that comes later sees the new lock."""
        only, new = (self.f.with_name(f".run.lock.{x}") for x in (there.get("token"), self.me["token"]))
        try:
            os.close(os.open(only, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            return False
        try:
            if self.read() != there:
                return False
            new.write_text(json.dumps(self.me))
            os.replace(new, self.f)
            return True
        finally:
            only.unlink(missing_ok=True)

    def __enter__(self):
        for n in range(20):
            try:
                with os.fdopen(os.open(self.f, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644), "w") as h:
                    h.write(json.dumps(self.me))
                break
            except FileExistsError:
                there = self.read()
            if there is None or (not there and n < 10):                     # gone since, or not written yet
                time.sleep(0.1)
                continue
            if self.lives(there):
                raise SystemExit(f"{self.out} is in use: another run.py go (process {there.get('pid')} on {there.get('host')}, since {there.get('since')}) plays step "
                                 f"{there.get('step')} of {there.get('run_id')} into it. Use another --out, or wait. If that run is gone, delete {self.f}")
            if self.take(there):
                print(f"took over {self.out} from a run that is gone (process {there.get('pid')} on {there.get('host')}, since {there.get('since')})", flush=True)
                break
            time.sleep(0.1)
        else:
            raise SystemExit(f"could not get {self.f}. If no other run uses {self.out}, delete it and any .run.lock.* beside it")
        threading.Thread(target=self.beat, daemon=True).start()
        return self

    def beat(self):
        while not self.end.wait(self.BEAT):
            try:
                there = self.read()
            except OSError:                  # a passing read error on a shared disk: try again at the next beat
                continue
            if (there or {}).get("token") != self.me["token"]:
                self.lost = True
                return
            try:
                os.utime(self.f)
            except OSError:
                pass

    def __exit__(self, *_):
        self.end.set()
        if (self.read() or {}).get("token") == self.me["token"]:
            self.f.unlink(missing_ok=True)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def set_aside(out: Path):
    """--force: everything in the folder goes into old-<time>/. Nothing is deleted and nothing is mixed."""
    old = out / time.strftime("old-%Y%m%dT%H%M%S", time.gmtime())
    here = [f for f in out.iterdir() if not f.name.startswith(("old-", "run.lock", "."))]
    if here:
        old.mkdir()
        for f in here:
            f.rename(old / f.name)
        print(f"set aside what was in {out}: {old}", flush=True)


def claim(out: Path, info: dict, force: bool = False, force_code: bool = False):
    """Write run.json for the served model, or stop if the folder holds another one's episodes, or the same one's by other code."""
    out.mkdir(parents=True, exist_ok=True)
    if force:
        set_aside(out)
    sha, old, got = freeze.digest(), record(out), results(out)
    here = dict(identity.of(info), robots=info["robots"])
    why, stop = [], "\nUse a new --out for this checkpoint, or --force to set the old episodes aside and start again"
    if not old and got:
        why = ["there is no run.json, so nobody knows whose they are"]
    elif old and old.get("identity") != identity.FORMAT:
        why = ["run.json is from an older suite and does not name the run, the settings, the weights and the code"]
    elif old:
        why = identity.differences({**old["info"], "robots": old["robots"]}, here)
    if old and old.get("episodes_sha256") != sha:
        why.append("another episodes.json")
    if why and got:
        raise SystemExit(f"{out} holds the episodes of another policy, or of one that cannot be told apart from this one:\n  " + "\n  ".join(why) + stop)
    if why:                                  # a run that never finished an episode: nothing to mix with
        old = {}
    code = [identity.version(info, now())]
    if old:
        check_stamps(out, old, got)
        changed = identity.code_differences(old["code"][-1], code[0], {d["robot"] for d in got.values()})
        if changed and not force_code:
            raise SystemExit(f"{out} holds {len(got)} episodes of this model, played by other code:\n  " + "\n  ".join(changed) + stop
                             + "\nIf the change cannot matter to a score, --force-code goes on with both: run.json names the two versions, and the report counts "
                             "the episodes of each")
        code = old["code"] + code if changed else [*old["code"][:-1], dict(code[0], since=old["code"][-1]["since"])]
    more = {r for r in old.get("not_trained") or [] if r not in info["robots"]}           # another server of this folder said so
    write_json(out / "run.json", dict(
        identity=identity.FORMAT, info=identity.of(info), robots={**(old.get("robots") or {}), **info["robots"]}, code=code,
        not_trained=sorted(more | set(info.get("not_trained") or [])), ckpt_mtime=info.get("ckpt_mtime"), episodes_sha256=sha, started=old.get("started") or now()))


def play(a, envs: dict, robot: str, n: int, hold: Hold):
    """n workers over what the robot lacks. Stops with the reason if one of them met another model, other code or another folder."""
    ps, logs, t0 = [], [], time.time()
    try:
        for k in range(n):
            cmd = [envs[robot]["python"], str(HERE / "worker.py"), "--robot", robot, "--server", a.server, "--out", str(a.out),
                   "--share", f"{k}/{n}"] + (["--tasks", *a.tasks] if a.tasks else [])
            logs.append(open(a.out / f"{robot}-{k}.log", "a+", errors="replace"))
            ps.append(subprocess.Popen(cmd, env={**os.environ, **envs[robot].get("env", {})}, stdout=logs[k], stderr=logs[k], cwd=HERE))
        while any(p.poll() is None for p in ps):
            if hold.lost:
                raise SystemExit(f"stopped: {hold.f} is gone or another run's, so {a.out} is no longer this run's")
            time.sleep(0.2)
    finally:                                 # also after Ctrl-C or a SIGTERM: a worker left behind would go on writing
        for p in ps:
            if p.poll() is None:
                p.terminate()
        for p in ps:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        for x in logs:                       # by what is open: the folder may have been set aside
            x.seek(0)
        said = [x.read().strip().splitlines()[-1:] for x in logs]
        [x.close() for x in logs]
    print(f"  {(time.time() - t0) / 60:.0f} min", flush=True)
    if odd := [k for k, p in enumerate(ps) if p.returncode == CHANGED]:
        raise SystemExit(f"stopped: {' '.join(said[odd[0]])}\nThe episodes in {a.out} are those of the model and the code in its run.json; serve those again to go on")


def go(a) -> tuple[dict, int]:
    """The report, and how many of the episodes that it was asked for are missing."""
    envs = json.loads(a.envs.read_text())
    info = json.loads(urllib.request.urlopen(a.server.rstrip("/") + "/info", timeout=60).read())
    robots = [r for r in (a.robots or ROBOTS) if r in info["robots"] and r in envs]
    if not robots:
        raise SystemExit(f"nothing to play: the server has {', '.join(info['robots'])}, {a.envs} has {', '.join(envs)}")
    if odd := set(a.tasks or ()) - {e["task"] for e in frozen()}:
        raise SystemExit(f"no such task: {', '.join(sorted(odd))}")
    want = defaultdict(set)
    for e in frozen():
        if (not a.tasks or e["task"] in a.tasks):
            want[e["robot"]].add(e["id"])
    a.out.mkdir(parents=True, exist_ok=True)
    was = {s: signal.signal(s, lambda n, _: sys.exit(128 + n)) for s in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(s) == signal.SIG_DFL}
    try:
        with Hold(a.out, info) as hold:
            claim(a.out, info, a.force, a.force_code)
            for robot in robots:
                for attempt in range(3):
                    left = want[robot] - set(results(a.out))
                    if not left:
                        break
                    n = min(a.workers or envs[robot].get("workers", 4), len(left))
                    print(f"{robot}: {len(left)} episodes to do, {n} workers" + (f" (try {attempt + 1})" if attempt else ""), flush=True)
                    play(a, envs, robot, n, hold)
                    check_stamps(a.out, record(a.out), results(a.out))
            rep, got = report(a.out), results(a.out)
            missing = {r: len(want[r] - set(got)) for r in (a.robots or robots)}
            write_json(a.out / "report.json", rep)
    finally:
        for s, h in was.items():
            signal.signal(s, h)
    show(rep)
    for r, n in missing.items():
        if n:
            print(f"NOT FINISHED: {n} of {len(want[r])} {r} episodes are missing. " + (f"See {a.out}/{r}-*.log, and run the same command again" if r in robots else
                  "The server does not serve this robot" if r not in info["robots"] else "envs.json does not name it"))
    return rep, sum(missing.values())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    g = sub.add_parser("go")
    g.add_argument("--server", required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--envs", type=Path, required=True)
    g.add_argument("--robots", nargs="*", choices=ROBOTS)
    g.add_argument("--tasks", nargs="*")
    g.add_argument("--workers", type=int, default=0, help="per robot, one robot at a time (0: what envs.json says)")
    g.add_argument("--force", action="store_true", help="set aside what --out holds (in old-<time>/) and start again")
    g.add_argument("--force-code", action="store_true", help="go on with --out although the code has changed since its episodes; both versions are recorded")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--json", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("runs", type=Path, nargs="+")
    a = ap.parse_args()
    if a.do == "go":
        rep, missing = go(a)
        sys.exit(exit_code(rep["nonfinite"], missing))
    if a.do == "report":
        reps = [report(a.out)]
        print(json.dumps(reps[0], indent=1)) if a.json else show(reps[0])
    else:
        reps = compare(a.runs)[1]
    sys.exit(exit_code(any(r["nonfinite"] for r in reps), any(r["missing"] for r in reps)))


if __name__ == "__main__":
    main()
