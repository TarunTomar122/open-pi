"""Stage 5's rounds on one machine: train, check, keep or drop, practise, and again (docs/evaluation.md, 4.7).

  PY tools/sim_practice/stage5_driver.py --root DIR --init final.pt --data-root DIR --train-python PY --sim-env FILE [...]

A round: 1,500 training steps from the best weights so far (their evaluation EMA, a fresh optimiser), on half
Bridge and half practice data; the dev check (300 episodes of the held-out tasks, 189 of the training tasks); the
fixed Bridge validation error. The round is kept if the held-out tasks are won more often than by the best weights
so far and the Bridge error is at most 5% above that of the starting weights. Then the best weights practise
(1,596 episodes with scripted takeovers, half as many if they go slower than 1,000 an hour), for the next round.
After two rounds in a row that were not kept, or when the time is up, a last run of 1,500 steps with a falling
learning rate starts from the best weights, and the same check decides whether it or they are the final weights
(FINAL.json). The official test tasks are never run here.

Every part leaves a file when it is done, so the same command goes on where it stopped. A TERM signal stops the
training after its current step (it saves) and ends the rest. Everything under --root is private (sim_data).
Run it with the training environment's python (practice_tasks.py needs numpy).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
S2 = REPO / "stages" / "02-base-vla"
sys.path.insert(0, str(S2))
import practice_tasks as P  # noqa: E402

MAE_SLACK, FLAT = 1.05, 2
# The simulator crashes now and then when it starts (a segmentation fault in its renderer): it is started again at once,
# and goes on with the episodes nobody has claimed yet. Those of the crashed process come in the next pass.
SIM = """source "{env}"; cd "{repo}"; trap 'kill $CHILD 2>/dev/null; exit 143' TERM
exec_sim() {{ for go in $(seq 12); do "$PY" tools/sim_practice/rollout.py "$@" & CHILD=$!; wait $CHILD; rc=$?; [ $rc = 0 ] && return 0; echo "rollout.py: code $rc"; sleep 2; done; return $rc; }}
"""
RUNNING: list[subprocess.Popen] = []
QUIT = {"why": None}


def say(m):
    print(f"[{datetime.now(timezone.utc):%d %b %H:%M:%S} UTC] {m}", flush=True)


def write(path: Path, d):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=1) + "\n")
    os.replace(tmp, path)


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def stop(sig, frame):
    QUIT["why"] = f"signal {sig}"
    for p in RUNNING:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)


def start(cmd, log: Path, env=None):
    if QUIT["why"]:
        raise SystemExit(f"stopped: {QUIT['why']}")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env=env)
    RUNNING.append(p)
    return p


def end(p, wait=60):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(wait)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if p in RUNNING:
        RUNNING.remove(p)


def finish(p, what, log):
    code = p.wait()
    RUNNING.remove(p)
    if QUIT["why"]:
        raise SystemExit(f"stopped: {QUIT['why']}")
    if code:
        raise RuntimeError(f"{what} ended with code {code}; see {log}")


class Driver:
    def __init__(self, a):
        self.a, self.root = a, a.root
        self.env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        self.deadline = datetime.fromisoformat(a.deadline).timestamp()
        self.ports = 20300

    # ---- one part each
    def train(self, out: Path, init: Path, seed: int, last=False):
        if (out / "results.json").exists() and (out / "final.pt").exists():
            return
        a = self.a
        cmd = [a.train_python, S2 / "train.py", "--stage", "2b", "--lm", "qwen3", "--run-id", f"s5-{out.name}", "--out", out,
               "--page-out", self.root / "page", "--data-root", a.data_root, "--init-weights", init, "--practice-root", self.root / "data",
               "--practice-share", 0.5, "--practice-demo-share", 0.4, "--practice-rounds", 2, "--no-video-data", "--merged-final",
               "--steps", a.steps, "--seed", seed, "--batch", 256, "--micro-batch", 128, "--text-batch", 64, "--text-micro-batch", 64,
               "--text-weight", 0.1, "--lr-new", 5e-5, "--lr-lm", 5e-6, "--lr-vision", 2.5e-6, "--freeze-steps", 0, "--ramp-steps", 100,
               "--vision-freeze-steps", 0, "--vision-ramp-steps", 100, "--new-warmup", 100, "--weight-decay", 0.01, "--eval-ema", 0.998,
               "--eval-ema-every", 1, "--eval-ema-device", "model", "--fast-scale", 10, "--video", "--think-rows", "--still-pad",
               "--state-clip", 5, "--turn-share", 0.3, "--reasoning", a.reasoning, "--reason-share", 0.225, "--reason-done-last",
               "--no-expert-checkpointing", "--no-publish", "--val-every", 0, "--ckpt-every-min", 30, "--workers", a.workers]
        cmd += (["--compile"] if a.compile else []) + (["--decay-frac", 1.0] if last else []) + a.train_args
        log = out.with_name(out.name + "-train.log")
        for attempt in range(3):
            p = start(cmd, log, self.env)
            yield p
            if p.wait() == 0 and (out / "final.pt").exists():
                RUNNING.remove(p)
                return
            RUNNING.remove(p)
            if QUIT["why"]:
                raise SystemExit(f"stopped: {QUIT['why']}")
            say(f"training of {out.name} ended with code {p.returncode}; starting it again (it resumes from its checkpoint)")
        raise RuntimeError(f"training of {out.name} failed three times; see {log}")

    def trained(self, *args, **kw):
        for _ in self.train(*args, **kw):
            pass

    def simulate(self, name, ckpt: Path, out: Path, groups, dev: bool, procs: int, slow=0):
        """rollout.py with the weights ckpt until every episode of `groups` [(tasks, layouts)] has its file. slow: if fewer than
        1,000 episodes an hour come in, stop at this many."""
        a = self.a
        want = [out / ("dev/2b" if dev else "2b") / t / f"{i}-0.{'json' if dev else 'npz'}" for tasks, (lo, hi) in groups
                for t in tasks for i in range(lo, hi + 1)]
        have = lambda: sum(f.exists() for f in want)
        if have() == len(want) or (out / "DONE").exists():
            return
        self.ports += 1
        log = self.root / "logs" / name
        server = start([a.train_python, REPO / "tools/sim_practice/server.py", "--ckpt", ckpt, "--ema", "--port", self.ports, "--stats",
                        Path(a.data_root) / "datasets/bridge_jpeg/meta/stats.json"], log / "server.log", self.env)
        cap, t0 = len(want), None
        try:
            for go in range(4):
                n0 = have()
                if n0 >= cap:
                    break
                stamp = f"{int(time.time())}"
                ps = []
                for k in range(procs):
                    jobs = " && ".join(f"exec_sim --policy 2b --server http://127.0.0.1:{self.ports} {'--dev' if dev else '--takeover'} --tasks "
                                       f"{' '.join(tasks)} --layouts {lo}-{hi} --claims {stamp}-{g} --tag {name} --seconds 36000 --out {out}"
                                       for g, (tasks, (lo, hi)) in enumerate(groups))
                    ps.append(start(["bash", "-c", SIM.format(env=a.sim_env, repo=REPO) + jobs],
                                    log / f"sim-{k}.log"))
                while any(p.poll() is None for p in ps):
                    time.sleep(5)
                    n = have()
                    if t0 is None and n > n0:
                        t0, n1 = time.time(), n
                    if slow and t0 and cap > slow and time.time() - t0 > 600 and (n - n1) / (time.time() - t0) * 3600 < 1000:
                        cap = slow
                        say(f"{name}: {(n - n1) / (time.time() - t0) * 3600:.0f} episodes an hour, so {slow} are enough")
                    if n >= cap < len(want):
                        for f in (out / "claims").glob(f"{stamp}-*"):
                            (f / "STOP").touch()
                    if server.poll() is not None or QUIT["why"]:
                        for p in ps:
                            end(p, 5)
                codes = [p.wait() for p in ps]
                for p in ps:
                    if p in RUNNING:
                        RUNNING.remove(p)
                if QUIT["why"]:
                    raise SystemExit(f"stopped: {QUIT['why']}")
                if server.poll() is not None:
                    raise RuntimeError(f"the policy server of {name} died; see {log / 'server.log'}")
                if any(codes):
                    say(f"{name}: simulator processes ended with {codes}; {have()} of {len(want)} episodes are there")
        finally:
            end(server)
        n = have()
        if n < min(cap, len(want)) * 0.97:
            raise RuntimeError(f"{name}: only {n} of {len(want)} episodes ran; see {log}")
        (out / "DONE").write_text(f"{n} of {len(want)}\n")
        say(f"{name}: {n} episodes" + (f", {(n - n1) / max(time.time() - t0, 1) * 3600:.0f} an hour" if t0 else ""))

    def check(self, name, ckpt: Path, out: Path, procs=None) -> dict:
        """The dev check and the Bridge error of one set of weights."""
        done = read(out / "check.json")
        if done:
            return done
        a = self.a
        lo = P.DEV_START
        self.simulate(f"{name}-dev", ckpt, out, [(P.HOLDOUT_TASKS, (lo, lo + a.dev_holdout - 1)), (P.PRACTICE_TASKS, (lo, lo + a.dev_train - 1))],
                      True, procs or a.procs)
        r = dict(ckpt=str(ckpt))
        for key, tasks in (("holdout", P.HOLDOUT_TASKS), ("train", P.PRACTICE_TASKS)):
            wins = {P.short(t): [read(f)["success"] for f in sorted((out / "dev/2b" / t).glob("*.json"))] for t in tasks}
            n, w = sum(map(len, wins.values())), sum(map(sum, wins.values()))
            r[key] = dict(wins=w, episodes=n, rate=w / max(n, 1), by_task={k: f"{sum(v)}/{len(v)}" for k, v in wins.items()})
        f = out / "bridge.json"
        if not f.exists():
            log = self.root / "logs" / f"{name}-bridge.log"
            finish(start([a.train_python, S2 / "bridge_eval.py", "run", "--ckpt", ckpt, "--ema", "--index", self.index, "--name", name, "--out", f,
                          "--data-root", a.data_root], log, self.env), "bridge_eval.py", log)
        b = read(f)
        r.update(mae=b["main"]["mae"][0], mae_turn=b["turn"]["mae"][0])
        write(out / "check.json", r)
        say(f"{name}: held-out {r['holdout']['wins']}/{r['holdout']['episodes']} ({r['holdout']['rate']:.1%}), training tasks "
            f"{r['train']['rate']:.1%}, Bridge error {r['mae']:.4f}")
        return r

    def packed(self, raw: Path, name: str, rnd: int):
        out = self.root / "data" / name
        if not (out / "info.json").exists():
            shutil.rmtree(out, ignore_errors=True)
            log = self.root / "logs" / f"pack-{name}.log"
            finish(start([self.a.train_python, S2 / "stage5.py", "pack", "--raw", raw, "--out", out, "--round", rnd], log, self.env), "stage5.py pack", log)
        i = read(out / "info.json")
        say(f"{name}: {i['kept']} of {i['episodes_read']} episodes kept, {i['steps']:,} steps, {i['outcomes']}")
        self.copy(out)

    def copy(self, path: Path):
        """To the backup folder, in the background; copies() waits for all of them."""
        if self.a.backup:
            to = self.a.backup / path.relative_to(self.root)
            to.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen(["bash", "-c", 'mkdir -p "$(dirname "$2")"; rm -rf "$2.part"; cp -r "$1" "$2.part" && rm -rf "$2" && mv "$2.part" "$2"',
                                  "copy", str(path), str(to)])
            self.copies.append((p, path))

    def wait_copies(self):
        for p, path in self.copies:
            if p.wait():
                say(f"WARNING: the copy of {path} failed (code {p.returncode})")
        self.copies = []

    # ---- all of it
    def run(self):
        a, self.copies = self.a, []
        for d in ("data", "logs", "page"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        (self.root / "PRIVATE").write_text("Simulator practice (sim_data): private storage only.\n")
        if a.backup:
            a.backup.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copy(self.root / "PRIVATE", a.backup / "PRIVATE")
        self.index = a.index or self.root / "bridge-val-index.json"
        if not Path(self.index).exists():
            log = self.root / "logs" / "bridge-index.log"
            finish(start([a.train_python, S2 / "bridge_eval.py", "pick", "--index", self.index, "--data-root", a.data_root], log, self.env), "bridge_eval.py pick", log)
        if not (self.root / "data/demos/info.json").exists():
            self.packed(a.demos, "demos", 0)
        state = read(self.root / "state.json") or dict(best=str(a.init), best_name="start", rounds=[], hours=[])
        save = lambda: (write(self.root / "state.json", state), self.copy(self.root / "state.json"))

        def judge(name, folder, c, record):
            """Keep or drop; record(kept) puts it in the state, which is saved before any weights go."""
            start_ = read(self.root / "start/check.json")
            best, limit = state.get("best_rate", start_["holdout"]["rate"]), MAE_SLACK * start_["mae"]
            keep = c["holdout"]["rate"] > best and c["mae"] <= limit
            say(f"{name}: {'KEPT' if keep else 'dropped'} (held-out {c['holdout']['rate']:.1%} against {best:.1%}; Bridge error {c['mae']:.4f}, at most {limit:.4f})")
            gone = folder / "final.pt"
            if keep:
                gone = Path(state["best"]) if state["best_name"] != "start" else None
                state.update(best=str(folder / "final.pt"), best_name=name, best_rate=c["holdout"]["rate"])
            record(keep)
            save()
            if keep:
                self.copy(folder / "final.pt")
                self.wait_copies()
            if gone:
                gone.unlink(missing_ok=True)
                if a.backup and keep:        # the backup holds the best weights alone
                    (a.backup / gone.relative_to(self.root)).unlink(missing_ok=True)
            shutil.rmtree(folder / "ckpt", ignore_errors=True)

        while True:
            r = len(state["rounds"]) + 1
            flat = 0
            for x in reversed(state["rounds"]):
                if x["kept"]:
                    break
                flat += 1
            need = (state["hours"][-1] if state["hours"] else a.round_hours) + a.last_hours
            left = (self.deadline - time.time()) / 3600
            if flat >= FLAT or r > a.max_rounds or (left < need and not (self.root / f"round-{r:02d}").exists()):
                say(f"no more rounds: {flat} flat, {r - 1} done, {left:.1f} h left ({need:.1f} needed for one more and the last run)")
                break
            t0, name = time.time(), f"round-{r:02d}"
            folder = self.root / name
            folder.mkdir(exist_ok=True)
            # the practice of the best weights so far, on layouts no round has used; round 1 has the demonstrations alone
            if r > 1:
                n, lo, pack = a.layouts, P.ROLLOUT_START + 900 + 200 * (r - 2), f"practice-{r - 1:02d}"
                if not (self.root / "data" / pack / "info.json").exists():
                    self.simulate(f"{name}-practice", Path(state["best"]), folder / "raw", [(P.PRACTICE_TASKS, (lo, lo + n - 1))], False,
                                  a.procs, slow=a.slow)
                    self.packed(folder / "raw", pack, r - 1)
                shutil.rmtree(folder / "raw", ignore_errors=True)
            say(f"{name}: training from {state['best_name']}")
            t = self.train(folder, Path(state["best"]), 100 + r)
            first = next(t, None)
            if r == 1:                       # the starting weights' own check runs beside the first round
                self.check("start", Path(a.init), self.root / "start", procs=a.side_procs)
            if first is not None:
                for _ in t:
                    pass
            c = self.check(name, folder / "final.pt", folder)
            came, hours = state["best_name"], (time.time() - t0) / 3600
            judge(name, folder, c, lambda kept: (state["rounds"].append(dict(name=name, kept=kept, start=came, check=c, hours=hours)),
                                                 state["hours"].append(hours)))
        final = read(self.root / "FINAL.json")
        if not final:
            if (self.deadline - time.time()) / 3600 > a.last_hours * 0.8 and state["best_name"] != "start" and not state.get("last"):
                folder = self.root / "last"
                folder.mkdir(exist_ok=True)
                say(f"the last run, with a falling learning rate, from {state['best_name']}")
                self.trained(folder, Path(state["best"]), 999, last=True)
                c = self.check("last", folder / "final.pt", folder)
                judge("last", folder, c, lambda kept: state.update(last=dict(kept=kept, check=c)))
            h = hashlib.sha256()
            with open(state["best"], "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
            final = dict(name=state["best_name"], file=state["best"], sha256=h.hexdigest(), sim_data=True, rounds=state["rounds"], last=state.get("last"))
            write(self.root / "FINAL.json", final)
            self.copy(self.root / "FINAL.json")
            self.copy(self.root / "logs")
        self.wait_copies()
        say(f"done: the final weights are {final['name']} ({final['file']})" + (": nothing beat the starting weights" if final["name"] == "start" else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="the starting weights (final.pt with an evaluation EMA)")
    ap.add_argument("--demos", type=Path, help="rollout.py's folder of clean demonstrations, if <root>/data/demos is not packed yet")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--reasoning", required=True)
    ap.add_argument("--train-python", required=True)
    ap.add_argument("--sim-env", required=True, help="a shell file that sets $PY and the simulator's variables")
    ap.add_argument("--index", type=Path, help="bridge_eval.py's fixed frames (default: picked once)")
    ap.add_argument("--backup", type=Path, help="a private folder on another disk: the best weights, the packed data and the results go there")
    ap.add_argument("--deadline", required=True, help="when the last check must be over, e.g. 2026-12-26T20:00+00:00")
    ap.add_argument("--round-hours", type=float, default=3.0, help="what a round is taken to need before one has been timed")
    ap.add_argument("--last-hours", type=float, default=2.0)
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--side-procs", type=int, default=2, help="simulators beside the training of round 1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--layouts", type=int, default=76, help="practice episodes per task and round")
    ap.add_argument("--slow", type=int, default=800)
    ap.add_argument("--dev-holdout", type=int, default=50)
    ap.add_argument("--dev-train", type=int, default=9)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--train-args", nargs=argparse.REMAINDER, default=[], help="tests: more arguments for train.py, last")
    a = ap.parse_args()
    a.root = a.root.resolve()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    d = Driver(a)
    try:
        d.run()
    except BaseException as e:
        for p in list(RUNNING):
            end(p, 300 if QUIT["why"] else 60)
        if QUIT["why"]:
            say(f"stopped ({QUIT['why']}); the same command goes on")
            sys.exit(0)
        say(f"FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
