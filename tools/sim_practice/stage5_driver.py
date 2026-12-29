"""Stage 5's rounds on one machine: train, check, keep or drop, practise, and again (docs/evaluation.md, 4.7).

  PY tools/sim_practice/stage5_driver.py --root DIR --init final.pt --data-root DIR --train-python PY --sim-env FILE [...]

A round: 1,500 training steps from the best weights so far (their evaluation EMA, a fresh optimiser), on half
Bridge and half practice data; the dev check (500 episodes of the held-out tasks, 189 of the training tasks); the
fixed Bridge validation error. The round is kept if the held-out tasks are won more often than by the best weights
so far and the Bridge error is at most 10% above that of the starting weights (7% for the last run). Then the best weights practise
(1,596 episodes with scripted takeovers, half as many if they go slower than 1,000 an hour), for the next round.
After three rounds in a row that were not kept, or when the time is up, a last run of 1,500 steps with a falling
learning rate starts from the best weights, and the same check decides whether it or they are the final weights
(FINAL.json). The official test tasks are never run here.

Every part leaves a file when it is done, so the same command goes on where it stopped. A TERM signal stops the
training after its current step (it saves) and ends the rest. Everything under --root is private (sim_data).

--farm DIR: the episodes run on other machines' small GPUs, as a Slurm array of farm_worker.sh, one policy server in half
precision and --farm-sims simulators on each. DIR is on a disk that all machines share and holds code/ (this repository),
simenv.sh and whatever that reads. The weights (slim.py) go straight to the nodes' memory, and the practice for the next round
already runs beside a round's dev check: it is thrown away if the round is dropped. If no GPU comes free within
--farm-pending seconds, or the farm fails, the episodes run here as without it.
Run it with the training environment's python (practice_tasks.py needs numpy).

The starting weights may be v1's or run v2's, 1.7B or 4B, with 64 or 256 image tokens: the model's flags come from the
checkpoint. The settings of a round were chosen on the 1.7B model with 64 image tokens; give the larger ones a smaller --micro-batch (and what else
differs: --v2-data, --gpus, ...) behind --train-args. Each round needs weights with an evaluation EMA; raw_init.py makes such a file from raw weights.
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
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
S2 = REPO / "stages" / "02-base-vla"
sys.path.insert(0, str(S2))
import practice_tasks as P  # noqa: E402
sys.path.insert(0, str(REPO / "tools" / "sim_practice"))
import direct_states as D  # noqa: E402
DIRECT_PRACTICE, DIRECT_DEV = 100000, 200000     # rollout.py --direct's layout ids

MAE_SLACK, LAST_SLACK, FLAT = 1.10, 1.07, 3     # a round ends at the full learning rate, so its Bridge error may be higher than the cooled last run's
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
        self.jobs, self.sent, self.sends, self.lock = set(), {}, {}, threading.Lock()      # the farm: array jobs, weights in use, copies on the way
        self.dev_sent, self.no_gpu = threading.Event(), 0        # see practise_ahead(); when a call last gave up waiting for a GPU

    def room(self, what):
        """Others fill this disk too: stop before a part that writes a lot, not in the middle of a file."""
        free = shutil.disk_usage(self.root).free / 1e9
        if free < self.a.keep_free_gb:
            QUIT["why"] = f"only {free:.0f} GB free on the disk of {self.root}, less than {self.a.keep_free_gb:.0f}, before {what}"
            raise SystemExit(QUIT["why"])

    # ---- one part each
    def train(self, out: Path, init: Path, seed: int, last=False):
        if (out / "results.json").exists() and (out / "final.pt").exists():
            return
        a = self.a
        m = self.model
        cmd = [a.train_python, S2 / "train.py", "--stage", "2b", "--recipe", "pi1", *m["flags"], "--run-id", f"s5-{out.name}", "--out", out,
               "--page-out", self.root / "page", "--data-root", a.data_root, "--init-weights", init, "--practice-root", self.root / "data",
               "--practice-share", 0.5, "--practice-demo-share", 0.4, "--practice-rounds", 3, "--merged-final",
               "--steps", a.steps, "--seed", seed, "--batch", 256, "--micro-batch", 128, "--text-batch", 64, "--text-micro-batch", 64,
               "--text-weight", 0.1, "--lr-new", 5e-5, "--lr-lm", 5e-6, "--lr-vision", 2.5e-6, "--freeze-steps", 0, "--ramp-steps", 100,
               "--vision-freeze-steps", 0, "--vision-ramp-steps", 100, "--new-warmup", 100, "--weight-decay", 0.01, "--eval-ema", 0.998,
               "--eval-ema-every", 1, "--eval-ema-device", "model", "--turn-share", 0.3, "--no-expert-checkpointing", "--no-publish",
               "--val-every", 0, "--ckpt-every-min", 40, "--keep-free-gb", a.keep_free_gb and 60, "--workers", a.workers]
        cmd += ["--no-video-data"] if m["video"] else []
        cmd += ["--fast-dir", a.fast_dir] if a.fast_dir else []
        cmd += ["--reasoning-parquet", a.reasoning] if a.reasoning else []
        cmd += (["--compile"] if a.compile else []) + (["--decay-frac", 1.0] if last else []) + a.train_args
        self.room(f"the training of {out.name}")
        log = out.with_name(out.name + "-train.log")
        for attempt in range(3):
            for f in [*out.glob("*.tmp*"), *(out / "ckpt").glob("*.tmp*")]:      # half a file, of a save that failed
                f.unlink()
            p = start(cmd, log, dict(self.env, **m["env"]))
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
        if a.farm and self.farm(name, ckpt, out, groups, dev, want, pending=None if dev else a.farm_wait):
            return
        self.ports += 1
        log = self.root / "logs" / name
        server = start([a.train_python, REPO / "tools/sim_practice/server.py", "--ckpt", ckpt, "--ema", "--port", self.ports, "--data-root", a.data_root, "--stats",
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
                    jobs = " && ".join(f"exec_sim --policy 2b --server http://127.0.0.1:{self.ports} {self.mode(dev)} --tasks "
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

    # ---- the farm
    def slurm(self, *cmd):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_", "SRUN_"))}     # not this step's own settings
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env, timeout=120)
        if r.returncode:
            raise RuntimeError(f"{cmd[0]}: {r.stderr.strip()[-300:]}")
        return r.stdout

    def cancel(self, job):
        if job in self.jobs:                 # only jobs of our own
            self.jobs.discard(job)
            subprocess.run(["scancel", job], capture_output=True)

    def send(self, weights: Path, need: Path):
        """The weights, through Slurm, to the memory of each node that asks for them; one copy at a time per node."""
        for f in sorted(need.glob("*")) if need.exists() else []:
            node = f.name.rsplit("-", 3)[0]            # <node>-<pass>-<time>-<task>
            with self.lock:
                p, at = self.sends.get((node, weights.name), (None, 0))
                if p and p.poll() is None:
                    continue
                if p:                        # the last one is over: its askers take their files away within seconds
                    if p.returncode == 0 and time.time() - at < 30:
                        continue
                    if at == 0:
                        self.sends[node, weights.name] = p, time.time()
                        if p.returncode == 0:
                            continue
                        say(f"sending the weights to {node} ended with code {p.returncode}")
                        p.asker.unlink(missing_ok=True)      # perhaps of a job that was killed; a living one asks again
                        if p.asker == f:
                            continue
                try:
                    job = f.read_text().strip()
                except OSError:
                    continue
                if not job:
                    continue
                to = f"{self.a.farm_tmp}/{weights.name}"
                env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_", "SRUN_"))}
                with open(weights, "rb") as src:
                    p = subprocess.Popen(["srun", f"--jobid={job}", "--overlap", "--ntasks=1", "--cpus-per-task=1", "bash", "-c",
                                          f"umask 077; cat > '{to}.part{job}' && mv '{to}.part{job}' '{to}' || exit 1; exec 8> '{to}.lock'; flock -n 8 && rm -f '{to}'; exit 0"], stdin=src, env=env,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                p.asker = f
                self.sends[node, weights.name] = p, 0

    def farm(self, name, ckpt: Path, out: Path, groups, dev: bool, want, link=None, pending=None) -> bool:
        """The episodes of simulate() on the farm. False: not all of them came; what came is in `out`.
        link: for a call in a thread; link.n is the number of episodes so far, and setting link.drop ends the call.
        pending: how long to wait for a first GPU (default --farm-pending)."""
        try:
            return self._farm(name, ckpt, out, groups, dev, want, link, pending or self.a.farm_pending)
        except (RuntimeError, OSError, subprocess.SubprocessError, shutil.Error) as e:
            say(f"{name}: the farm failed: {e}")
            return False

    def _farm(self, name, ckpt, out, groups, dev, want, link, pending):
        a = self.a
        share = a.farm / "run" / name
        shutil.rmtree(share, ignore_errors=True)
        (share / "out").mkdir(parents=True)
        (share / "groups").write_text("".join(f"{lo}-{hi} {' '.join(tasks)}\n" for tasks, (lo, hi) in groups))
        t0 = time.time()
        with self.lock:
            key = f"opi-s5-{ckpt.parent.name}-{int(ckpt.stat().st_mtime)}.pt"      # farm_worker.sh clears only this prefix
            weights = self.root / "farm" / key
            weights.parent.mkdir(exist_ok=True)
            self.sent[key] = self.sent.get(key, 0) + 1
            if not weights.exists():
                r = subprocess.run([str(x) for x in (a.train_python, REPO / "tools/sim_practice/slim.py", ckpt, weights)], capture_output=True, text=True, env=self.env)
                if r.returncode:
                    self.sent[key] -= 1
                    raise RuntimeError(f"slim.py: {(r.stdout + r.stderr).strip()[-300:]}")
        rel = [f.relative_to(out) for f in want]
        got = lambda: sum((share / "out" / f).exists() for f in rel)
        job, n, first, ran, dropped = None, 0, None, False, lambda: link is not None and link.drop.is_set()
        try:
            for go in range(3):              # a second and a third pass for the episodes of crashed simulators
                n0 = n = got()
                if n == len(want) or dropped():
                    break
                if link is not None and link.after:
                    link.after.wait(3600)
                    if dropped():
                        break
                size = a.farm_gpus if go == 0 else min(4, a.farm_gpus)
                job = self.slurm("sbatch", "--parsable", f"--array=0-{size - 1}", "--job-name=opi-s5-farm", f"--output={share}/slurm-%A-%a.out", *a.farm_sbatch.split(),
                                 a.farm / "code/tools/sim_practice/farm_worker.sh", a.farm / "code", a.farm / "simenv.sh", a.train_python, f"{a.farm_tmp}/{key}",
                                 Path(a.data_root) / "datasets/bridge_jpeg/meta/stats.json", share, f"{go}-{int(time.time())}", a.farm_sims,
                                 self.mode(dev), name).strip().split(";")[0]
                self.jobs.add(job)
                if dev:
                    self.dev_sent.set()
                last, bad = time.time(), 0
                if last - self.no_gpu < 900:             # another call has just waited in vain
                    pending = min(pending, 60)
                while True:
                    time.sleep(a.farm_poll)
                    if QUIT["why"]:
                        raise SystemExit(f"stopped: {QUIT['why']}")
                    if dropped():
                        go = None
                        break
                    self.send(weights, share / "need")
                    m = got()
                    if m > n:
                        n, last, first = m, time.time(), first or time.time()
                        if link is not None:
                            link.n = n
                    if n == len(want):
                        break
                    try:
                        states = self.slurm("squeue", "-h", "-j", job, "-o", "%T").split()
                        bad = 0
                    except (RuntimeError, subprocess.SubprocessError) as e:      # an array that is over is unknown after a while
                        bad += 1
                        states = [] if "Invalid job" in str(e) or bad > 10 else ["UNKNOWN"]
                    if not states:
                        break
                    if not ran and set(states) != {"PENDING"}:
                        ran, last = True, time.time()
                    if time.time() - last > (a.farm_wait if ran else pending):
                        say(f"{name}: no new episode from the farm in {time.time() - last:.0f} s ({n} of {len(want)}; jobs {sorted(set(states))})")
                        self.no_gpu = self.no_gpu if ran else time.time()
                        go = None
                        break
                self.cancel(job)
                n = got()
                if go is None or n == n0:
                    break
            if dropped():
                shutil.rmtree(share, ignore_errors=True)
                return False
            for f in rel:                    # what came, to its place; whole files only
                src, to = share / "out" / f, out / f
                if src.exists() and not to.exists():
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, to.with_name(to.name + ".part"))
                    os.replace(to.with_name(to.name + ".part"), to)
            if (share / "logs").exists():
                shutil.copytree(share / "logs", self.root / "logs" / name / "farm", dirs_exist_ok=True)
        finally:
            if job:
                self.cancel(job)
            with self.lock:
                self.sent[key] -= 1
                if not self.sent[key]:
                    weights.unlink(missing_ok=True)
        if n < 0.97 * len(want):
            say(f"{name}: {n} of {len(want)} episodes came from the farm")
            return False
        (out / "DONE").write_text(f"{n} of {len(want)}, farm\n")
        shutil.rmtree(share, ignore_errors=True)
        say(f"{name}: {n} of {len(want)} episodes from the farm in {(time.time() - t0) / 60:.1f} min"
            + (f", {n / max(time.time() - first, 1) * 3600:.0f} an hour once running" if first else ""))
        return True

    def mode(self, dev: bool) -> str:
        """rollout.py's flags for a dev check or for practice."""
        if self.a.direct:
            return f"--direct {self.a.direct}" + (" --dev" if dev else "")
        return "--dev" if dev else "--takeover"

    def dev_groups(self):
        if self.a.direct:
            return [(list(D.TASKS), (DIRECT_DEV, DIRECT_DEV + self.a.dev_holdout - 1))]
        lo = P.DEV_START
        return [(P.HOLDOUT_TASKS, (lo, lo + self.a.dev_holdout - 1)), (P.PRACTICE_TASKS, (lo, lo + self.a.dev_train - 1))]

    def in_thread(self, name, ckpt, out, groups, dev, pending, after=None):
        want = [out / ("dev/2b" if dev else "2b") / t / f"{i}-0.{'json' if dev else 'npz'}" for tasks, (lo, hi) in groups for t in tasks for i in range(lo, hi + 1)]
        link = SimpleNamespace(n=0, after=after, drop=threading.Event())
        link.thread = threading.Thread(target=self.farm, args=(name, ckpt, out, groups, dev, want, link, pending), daemon=True)
        link.thread.start()
        return link

    def check(self, name, ckpt: Path, out: Path) -> dict:
        """The dev check and the Bridge error of one set of weights."""
        done = read(out / "check.json")
        if done:
            return done
        a = self.a
        self.simulate(f"{name}-dev", ckpt, out, self.dev_groups(), True, a.procs)
        self.dev_sent.set()
        r = dict(ckpt=str(ckpt))
        for key, tasks in ((("holdout", D.TASKS), ("train", ())) if a.direct else (("holdout", P.HOLDOUT_TASKS), ("train", P.PRACTICE_TASKS))):
            wins = {(t if a.direct else P.short(t)): [d["success"] for f in sorted((out / "dev/2b" / t).glob("*.json")) if not (d := read(f)).get("skipped")] for t in tasks}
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
            finish(start([self.a.train_python, S2 / "stage5.py", "pack", "--raw", raw, "--out", out, "--round", rnd,
                          "--guided-cap", self.a.guided_cap, "--keep-tail", *self.a.keep_tail], log, self.env), "stage5.py pack", log)
        i = read(out / "info.json")
        say(f"{name}: {i['kept']} of {i['episodes_read']} episodes kept, {i['steps']:,} steps, {i['outcomes']}")
        self.copy(out)

    def copy(self, path: Path, then_remove=None):
        """To the backup folder, in the background; wait_copies() waits for all of them. then_remove: a file of the
        backup that goes once the copy is whole."""
        if self.a.backup:
            to = self.a.backup / path.relative_to(self.root)
            to.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen(["bash", "-c", 'mkdir -p "$(dirname "$2")"; rm -rf "$2.part"; cp -r "$1" "$2.part" && rm -rf "$2" && mv "$2.part" "$2" && { [ -z "$3" ] || rm -f "$3"; }',
                                  "copy", str(path), str(to), str(then_remove or "")])
            self.copies.append((p, path))

    def wait_copies(self):
        for p, path in self.copies:
            if p.wait():
                say(f"WARNING: the copy of {path} failed (code {p.returncode})")
        self.copies = []

    def practice(self, r):
        """Round r's practice episodes: layouts no other round uses."""
        if self.a.direct:              # round r practises before its training, from the best weights so far
            lo = DIRECT_PRACTICE + self.a.layouts * (r - 1)
            return [(list(D.TASKS), (lo, lo + self.a.layouts - 1))]
        lo = P.ROLLOUT_START + 900 + 200 * (r - 2)
        return [(P.PRACTICE_TASKS, (lo, lo + self.a.layouts - 1))]

    def practise_ahead(self, r, ckpt: Path):
        """On the farm, beside the dev check of the same weights: round r's practice, in case they are kept. Its jobs go
        to the queue after those of the check, which must not wait for them."""
        self.dev_sent.clear()
        out = self.root / "ahead"                    # not yet the round's folder: that would count as begun
        if (out / "DONE").exists() and (out / "FROM").read_text() == ckpt.parent.name:
            return None
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        (out / "FROM").write_text(ckpt.parent.name)
        return self.in_thread(f"round-{r:02d}-practice", ckpt, out, self.practice(r), False, self.a.farm_wait, self.dev_sent)

    # ---- all of it
    def run(self):
        a, self.copies = self.a, []
        for d in ("data", "logs", "page"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        (self.root / "PRIVATE").write_text("Simulator practice (sim_data): private storage only.\n")
        if a.backup:
            a.backup.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copy(self.root / "PRIVATE", a.backup / "PRIVATE")
        # what the starting weights are: v1 or run v2, 1.7B or 4B, 64 or 256 image tokens (stage5.py, model_flags)
        log = self.root / "model.json"
        if not log.exists():
            got = subprocess.run([str(a.train_python), str(S2 / "stage5.py"), "flags", "--ckpt", str(a.init)], capture_output=True, text=True, env=self.env, cwd=REPO)
            if got.returncode:
                raise RuntimeError(f"stage5.py flags: {(got.stdout + got.stderr).strip()[-500:]}")
            write(log, json.loads(got.stdout.strip().splitlines()[-1]))
        self.model = read(log)
        if self.model["fast_files"] and not a.fast_dir:
            raise SystemExit("the starting weights were trained with a run-v2 FAST tokenizer: give its folder (--fast-dir)")
        if a.reasoning and not self.model["reasoning"]:
            raise SystemExit("--reasoning: the starting weights were not trained with written reasoning")
        say(f"{'a run-v2' if self.model['v2'] else 'a v1'} model: {' '.join(self.model['flags'])}")
        if self.model["v2"] and "--v2-data" not in map(str, a.train_args):
            say("warning: a run-v2 model without --v2-data behind --train-args trains on the WidowX alone, the value expert sees no failed "
                "episode, and the keep rule checks only the WidowX: do not use such weights as the general v2 model")
        self.index = a.index or self.root / "bridge-val-index.json"
        if not Path(self.index).exists():
            log = self.root / "logs" / "bridge-index.log"
            finish(start([a.train_python, S2 / "bridge_eval.py", "pick", "--index", self.index, "--data-root", a.data_root], log, self.env), "bridge_eval.py pick", log)
        if not a.direct and not (self.root / "data/demos/info.json").exists():
            self.packed(a.demos, "demos", 0)
        state = read(self.root / "state.json") or dict(best=str(a.init), best_name="start", rounds=[], hours=[])
        save = lambda: (write(self.root / "state.json", state), self.copy(self.root / "state.json"))

        def judge(name, folder, c, record, slack=MAE_SLACK):
            """Keep or drop; record(kept) puts it in the state, which is saved before any weights go."""
            start_ = read(self.root / "start/check.json")
            best, limit = state.get("best_rate", start_["holdout"]["rate"]), slack * start_["mae"]
            keep = c["holdout"]["rate"] > best and c["mae"] <= limit
            say(f"{name}: {'KEPT' if keep else 'dropped'} (held-out {c['holdout']['rate']:.1%} against {best:.1%}; Bridge error {c['mae']:.4f}, at most {limit:.4f})")
            gone = folder / "final.pt"
            if keep:
                gone = Path(state["best"]) if state["best_name"] != "start" else None
                state.update(best=str(folder / "final.pt"), best_name=name, best_rate=c["holdout"]["rate"])
            record(keep)
            save()
            if keep:                         # the backup holds the best weights alone
                self.copy(folder / "final.pt", then_remove=a.backup / gone.relative_to(self.root) if a.backup and gone else None)
            if gone:
                gone.unlink(missing_ok=True)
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
            if r > 1 or a.direct:
                pack = f"practice-{r - 1:02d}" if not a.direct else f"practice-{r:02d}"
                ahead = self.root / "ahead"
                if not (self.root / "data" / pack / "info.json").exists():
                    if (ahead / "FROM").exists() and not (folder / "raw").exists() and (ahead / "FROM").read_text() == state["best_name"]:
                        os.replace(ahead, folder / "raw")
                    self.simulate(f"{name}-practice", Path(state["best"]), folder / "raw", self.practice(r), False, a.procs, slow=a.slow)
                    self.packed(folder / "raw", pack, r if a.direct else r - 1)
                shutil.rmtree(folder / "raw", ignore_errors=True)
                shutil.rmtree(ahead, ignore_errors=True)          # or practice of weights that were dropped
            say(f"{name}: training from {state['best_name']}")
            t = self.train(folder, Path(state["best"]), 100 + r)
            # The starting weights' dev episodes run on the farm beside the first round. Nothing else of theirs runs here
            # before that training is over: one large model at a time in this job's memory.
            side, start_ = None, self.root / "start"
            for _ in t:
                if r == 1 and a.farm and not side and not (start_ / "check.json").exists() and not (start_ / "DONE").exists():
                    side = self.in_thread("start-dev", Path(a.init), start_, self.dev_groups(), True, 3600)
            if side:
                if not side.n:               # no GPU came all that time
                    side.drop.set()
                side.thread.join()
            self.check("start", Path(a.init), start_)
            took = (time.time() - t0) / 3600
            more = (self.deadline - time.time()) / 3600 > took + a.last_hours and r < a.max_rounds
            ahead = self.practise_ahead(r + 1, folder / "final.pt") if a.farm and more else None
            c = self.check(name, folder / "final.pt", folder)
            came, hours = state["best_name"], (time.time() - t0) / 3600
            judge(name, folder, c, lambda kept: (state["rounds"].append(dict(name=name, kept=kept, start=came, check=c, hours=hours)),
                                                 state["hours"].append(hours)))
            if ahead:                        # of no use if the round was dropped
                if state["best_name"] != name:
                    ahead.drop.set()
                ahead.thread.join()
        final = read(self.root / "FINAL.json")
        if not final:
            if (self.deadline - time.time()) / 3600 > a.last_hours * 0.8 and state["best_name"] != "start" and not state.get("last"):
                folder = self.root / "last"
                folder.mkdir(exist_ok=True)
                say(f"the last run, with a falling learning rate, from {state['best_name']}")
                self.trained(folder, Path(state["best"]), 999, last=True)
                c = self.check("last", folder / "final.pt", folder)
                judge("last", folder, c, lambda kept: state.update(last=dict(kept=kept, check=c)), LAST_SLACK)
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
    ap.add_argument("--reasoning", default=None, help="the Bridge reasoning labels (P13's reasoning.parquet), for a run-v2 checkpoint trained with "
                                                      "reasoning; without them the Bridge samples of the rounds bring none")
    ap.add_argument("--fast-dir", default=None, help="the FAST tokenizer folder of the starting weights' run, if it had its own (run v2)")
    ap.add_argument("--guided-cap", type=int, default=0, help="stage5.py pack --guided-cap: at most this many guided wins a task and round")
    ap.add_argument("--keep-tail", nargs="*", default=[], choices=D.TASKS, help="stage5.py pack --keep-tail")
    ap.add_argument("--direct", type=Path, default=None,
                    help="the direct side run: practice on the four test tasks from direct_states.py's states (this folder, "
                         "on a disk the farm shares); no demonstrations, no takeovers, the dev check on the dev states")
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
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--layouts", type=int, default=76, help="practice episodes per task and round")
    ap.add_argument("--slow", type=int, default=800)
    ap.add_argument("--dev-holdout", type=int, default=100)
    ap.add_argument("--dev-train", type=int, default=9)
    ap.add_argument("--keep-free-gb", type=float, default=25, help="no training starts with less free on the disk: its final.pt takes 10 (a full checkpoint, ~46 GB, always leaves 60)")
    ap.add_argument("--farm", type=Path, help="run the episodes on other machines' GPUs through Slurm, from this shared folder")
    ap.add_argument("--farm-gpus", type=int, default=8, help="GPUs of one array; two arrays run at a time")
    ap.add_argument("--farm-sims", type=int, default=4, help="simulators on each of them")
    ap.add_argument("--farm-sbatch", default=os.environ.get("OPI_FARM_SBATCH", "--gres=gpu:1 -c 5 --mem=32000 -t 02:00:00"),
                    help="what sbatch gets for each farm GPU job (partition, GPU type, nodes to avoid); set $OPI_FARM_SBATCH for your cluster")
    ap.add_argument("--farm-tmp", default="/dev/shm/opi-s5-farm", help="where a farm node keeps the weights")
    ap.add_argument("--farm-wait", type=float, default=2700, help="give the farm up after this many seconds without a new episode (for practice, also without a first GPU)")
    ap.add_argument("--farm-pending", type=float, default=900, help="a dev check: run it here if no GPU has come free after this many seconds (here it takes about 25 minutes)")
    ap.add_argument("--farm-poll", type=float, default=10)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--train-args", nargs=argparse.REMAINDER, default=[], help="tests: more arguments for train.py, last")
    a = ap.parse_args()
    a.root = a.root.resolve()
    if not a.direct and (a.guided_cap or a.keep_tail):
        ap.error("--guided-cap and --keep-tail belong to --direct")
    if a.direct:
        a.direct = a.direct.resolve()
        D.check(a.direct)              # the lists and their distance from the 24 standard states, before anything runs
        if a.layouts * a.max_rounds > D.N_PRACTICE:
            ap.error(f"--layouts {a.layouts} x --max-rounds {a.max_rounds} is more than the {D.N_PRACTICE} practice states")
        if a.dev_holdout > D.N_DEV:
            ap.error(f"--dev-holdout: {D.N_DEV} dev states")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    d = Driver(a)
    try:
        d.run()
    except BaseException as e:
        for job in list(d.jobs):
            d.cancel(job)
        for p in list(RUNNING):
            end(p, 300 if QUIT["why"] else 60)
        if QUIT["why"]:
            say(f"stopped ({QUIT['why']}); the same command goes on")
            sys.exit(0)
        say(f"FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
