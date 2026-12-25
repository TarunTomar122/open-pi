"""Tests of stage 5's data path on made-up data (no simulator, no download beyond the tokenizer). Run from the repo root:
  uv run --with-requirements stages/02-base-vla/train.py stages/02-base-vla/test_stage5.py
Everything is written to a new temporary folder."""
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import practice_tasks as P  # noqa: E402
import stage5 as S5  # noqa: E402


def episode(folder, task, layout, n=20, policy="clean", win=12, takeover=None, seed=0, **over):
    """A made-up rollout file. win: the first step after which the task holds to the end (None: never)."""
    rng = np.random.default_rng((seed, layout))
    jpegs = []
    for k in range(n + 1):
        b = io.BytesIO()
        Image.fromarray(np.full((256, 256, 3), (k * 9 % 256, layout % 256, 90), np.uint8)).save(b, format="JPEG", quality=90)
        jpegs.append(b.getvalue())
    success = np.zeros(n + 1, bool)
    if win is not None:
        success[win:] = True
        success[max(win - 3, 0)] = True                   # a success that does not last
    actor = np.zeros(n, np.uint8)
    if takeover is not None:
        actor[takeover:] = 1
    meta = dict(task=task, instruction=P.REGISTRY[task]["instruction"], policy=policy, layout=layout, background="bg-01", **over)
    f = Path(folder) / policy / task / f"{layout}-0.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    command = np.c_[rng.uniform(-0.02, 0.02, (n, 6)), np.arange(n) % 2].astype(np.float32)
    np.savez(f, jpeg=np.frombuffer(b"".join(jpegs), np.uint8), jpeg_size=np.array([len(j) for j in jpegs], np.int32),
             state=np.c_[np.arange(n + 1), np.zeros((n + 1, 6))].astype(np.float32), command=command, actor=actor, success=success,
             meta=np.array(json.dumps(meta)))
    return command


class Norm:
    action = staticmethod(lambda a: np.array(a, np.float32))
    state7 = staticmethod(lambda s: np.array(s, np.float32))


def refuses(fn, what):
    try:
        fn()
    except (ValueError, SystemExit):
        return
    raise AssertionError(f"accepted {what}")


def test_data(tmp):
    t0, t1 = sorted(P.PRACTICE_TASKS)[:2]         # as pack reads the folders
    c = episode(tmp / "raw0", t0, 1100)
    for k in range(1101, 1104):
        episode(tmp / "raw0", t1, k)
    episode(tmp / "raw0", t1, 1104, win=None)
    info = S5.pack(tmp / "raw0", tmp / "p" / "demos", 0)
    assert info["kept"] == 4 and info["outcomes"] == {"demo": 4, "failed": 1} and info["sim_data"], info
    episode(tmp / "raw1", t0, 2000, policy="2b", win=10)
    takeover = episode(tmp / "raw1", t0, 2001, policy="2b", win=15, takeover=8)
    episode(tmp / "raw1", t0, 2002, policy="2b", win=None, takeover=8)
    info = S5.pack(tmp / "raw1", tmp / "p" / "round-01", 1)
    assert info["outcomes"] == {"auto": 1, "takeover": 1, "failed": 1}, info
    for r in (2, 3):
        episode(tmp / f"raw{r}", t1, 2000 + r * 100, policy="2b", win=10)
        S5.pack(tmp / f"raw{r}", tmp / "p" / f"round-0{r}", r)
    f = S5.PracticeFrames(tmp / "p", Norm, rounds=None)
    assert [e["steps"] for e in f.episodes[:4]] == [17] * 4                        # won for good at 12, plus 5 steps
    assert [(e["kind"], e["steps"]) for e in f.episodes[4:6]] == [("auto", 15), ("takeover", 12)]
    s = f[0]
    assert np.allclose(s["actions"], c[:8]) and s["action_mask"].all() and s["episode"] == -1 and s["text_row"] == -1
    last = f[16]
    assert last["action_mask"].tolist() == [True] + [False] * 7 and (last["actions"][1:, :6] == 0).all()
    assert (last["actions"][:, 6] == c[16, 6]).all()
    at = 4 * 17 + 15                                                                 # the takeover starts at its own first step
    s = f[at]
    assert np.allclose(s["actions"], takeover[8:16]) and s["state"][0] == 8 and abs(int(s["image"][0, 0, 0]) - 72) < 4 and s["frame"] == 0
    assert {d.name for d in S5.PracticeFrames(tmp / "p", Norm, rounds=2).dirs} == {"demos", "round-02", "round-03"}
    # the draws: shares, and the same order after a restart anywhere
    bridge = lambda start: itertools.count(start)
    f = S5.PracticeFrames(tmp / "p", Norm, rounds=2)
    order = lambda start: S5.MixOrder(bridge, f, 10 ** 7, 0.5, 0.4, 3, start)
    full = list(itertools.islice(iter(order(0)), 20000))
    for start in (1, 99, 100, 257, 1234):
        assert list(itertools.islice(iter(order(start)), 300)) == full[start:start + 300], start
    practice = np.array([x - 10 ** 7 for x in full if x >= 10 ** 7])
    assert len(practice) == 10000 and [x for x in full if x < 10 ** 7] == list(range(10000))
    demo = np.array([f.episodes[f.of[i]]["kind"] == "demo" for i in practice]).mean()
    assert abs(demo - 0.4) < 0.02, demo
    only = S5.PracticeFrames(tmp / "p", Norm, rounds=0)
    assert S5.MixOrder(bridge, only, 0, 0.5, 0.4, 3).demos == 1.0
    # what may never be trained on
    good = dict(task=t0, layout=1100, policy="clean")
    ok, act = np.arange(6) > 2, np.zeros(5, np.uint8)
    S5.segment(good, ok, act)
    for bad in (dict(task=P.HOLDOUT_TASKS[0]), dict(task=P.VALUE_CHECK_TASKS[0]), dict(task=P.TEST_TASKS[0]), dict(layout=1099), dict(layout=5),
                dict(policy="expert"), dict(background="test photo")):
        refuses(lambda: S5.segment({**good, **bad}, ok, act), bad)
    print("PASS packing, chunks, draws and refusals")


def run(tmp, *args, ok=True):
    r = subprocess.run([sys.executable, str(HERE / "train.py"), "--stage", "2b", "--smoke", "--data-root", str(tmp / "data"), "--page-out",
                        str(tmp / "page"), "--video", "--state-clip", "5", "--still-pad", *map(str, args)], capture_output=True, text=True)
    if (r.returncode == 0) != ok:
        raise AssertionError(r.stdout[-3000:] + r.stderr[-3000:])
    return r.stdout + r.stderr


def test_train(tmp):
    import torch
    for t in P.PRACTICE_TASKS[:3]:
        for k in range(1100, 1104):
            episode(tmp / "rawd", t, k)
        episode(tmp / "raw1", t, 2000, policy="2b", takeover=6)
    S5.pack(tmp / "rawd", tmp / "pr" / "demos", 0)
    run(tmp, "--run-id", "first", "--out", tmp / "first", "--steps", 4)
    kw = ["--init-weights", tmp / "first" / "final.pt", "--practice-root", tmp / "pr", "--no-video-data", "--merged-final", "--val-every", 0,
          "--weight-decay", 0.01, "--freeze-steps", 0, "--ramp-steps", 2, "--vision-freeze-steps", 0, "--vision-ramp-steps", 2, "--eval-ema", 0.9]
    log = run(tmp, "--run-id", "r1", "--out", tmp / "r1", "--steps", 4, *kw)
    assert "50% of the robot draws, 100% of those demonstrations" in log and "its evaluation EMA" in log, log[-2000:]
    a, b = (torch.load(tmp / d / "final.pt", weights_only=False) for d in ("first", "r1"))
    assert b["step"] == 4 and b["args"]["sim_data"] and (tmp / "r1" / "PRIVATE").exists() and not (tmp / "r1" / "ckpt" / "latest.pt").exists()
    assert all(torch.equal(b["model"][k], v) for k, v in b["ema"].items())
    start = {**a["model"], **a["ema"]}
    moved = {k for k, v in b["model"].items() if not torch.equal(v, start[k])}
    assert not any(k.startswith("video.") for k in moved) and any(k.startswith("expert.") for k in moved), sorted(moved)[:5]
    assert any(k.startswith("lm.") for k in moved) and any(k.startswith("vision.") for k in moved)
    # round 2 from round 1's file, stopped and resumed, gives the weights of one go
    S5.pack(tmp / "raw1", tmp / "pr" / "round-01", 1)
    kw[1] = tmp / "r1" / "final.pt"
    log = run(tmp, "--run-id", "r2", "--out", tmp / "r2", "--steps", 6, *kw)
    assert "40% of those demonstrations" in log
    run(tmp, "--run-id", "r2b", "--out", tmp / "r2b", "--steps", 6, "--stop-at", 3, *kw)
    assert "resumed from step 3" in run(tmp, "--run-id", "r2b", "--out", tmp / "r2b", "--steps", 6, *kw)
    x, y = (torch.load(tmp / d / "final.pt", weights_only=False)["model"] for d in ("r2", "r2b"))
    worst = max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
    assert worst < 1e-6, worst
    # a run of other settings, or without what the weights need, is refused
    log = run(tmp, "--run-id", "bad", "--out", tmp / "bad", "--steps", 2, *kw, "--state-clip", 1, ok=False)
    assert "was trained with state_clip" in log
    # the farm's file and its quick load give the model the plain server has, in half precision
    sys.path.insert(0, str(HERE.parents[1] / "tools/sim_practice"))
    import argparse
    import server
    import slim
    slim.slim(tmp / "first/final.pt", tmp / "slim.pt")
    ar = lambda f: argparse.Namespace(ckpt=str(f), ema=True, random=None)
    u, w = server._load_model(ar(tmp / "first/final.pt"))[0].half(), server.load_model(ar(tmp / "slim.pt"))[0].half()
    for x, y in ((dict(u.named_parameters()), dict(w.named_parameters())), (dict(u.named_buffers()), dict(w.named_buffers()))):
        assert set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x), "the farm's weights differ"
    assert len(dict(u.named_parameters())) > 100 and torch.randn(3).normal_().std() > 0
    print("PASS training from another run's weights with practice data, stop and resume")


FAKE = """#!{py}
# stands in for the simulator's python: makes up rollout.py's files, better each round, one crash on the way
import json, sys, time
from pathlib import Path
sys.path.insert(0, {here!r})
import practice_tasks as P
from test_stage5 import episode
v = {{a[2:]: sys.argv[i + 1] for i, a in enumerate(sys.argv) if a.startswith("--") and i + 1 < len(sys.argv)}}
i = sys.argv.index("--tasks")
tasks = [t for t in sys.argv[i + 1:] if t.startswith("practice_")]
lo, hi = map(int, v["layouts"].split("-"))
out, dev = Path(v["out"]), "--dev" in sys.argv
good = {{"start-dev": 1, "round-01-dev": 2, "round-02-dev": 1, "round-03-dev": 2}}.get(v["tag"], 2)
n = 0
for t in tasks:
    for k in range(lo, hi + 1):
        f = out / ("dev/2b" if dev else "2b") / t / f"{{k}}-0.{{'json' if dev else 'npz'}}"
        if f.exists():
            continue
        n += 1
        if n == 5 and "round-02" in v["tag"] and not (out / "crashed").exists():
            (out / "crashed").touch()
            sys.exit(139)
        f.parent.mkdir(parents=True, exist_ok=True)
        if dev:
            f.write_text(json.dumps(dict(task=t, success=(k - lo) < good)))
        else:
            episode(out, t, k, policy="2b", takeover=6 if k % 2 else None)
"""


SBATCH = """#!/bin/bash
# stands in for sbatch: runs every task of the array at once, here
[ -e {tmp}/broken ] && {{ echo "no such partition" >&2; exit 1; }}
echo "$*" >> {tmp}/sbatch.log; [ -z "${{SLURM_JOB_ID:-}}" ] || exit 9
while [ "${{1#-}}" != "$1" ]; do case $1 in --array=*) last=${{1##*-}};; -p|-c|-t) shift;; esac; shift; done
J=$(( $$ * 100 )); mkdir -p {tmp}/jobs
for k in $(seq 0 $last); do SLURM_JOB_ID=$((J + k)) SLURM_ARRAY_TASK_ID=$k "$@" > {tmp}/jobs/$J-$k.out 2>&1 & echo $! >> {tmp}/jobs/$J; done
echo "$J;cluster"
"""
SQUEUE = """#!/bin/bash
for p in $(cat {tmp}/jobs/$3); do kill -0 $p 2>/dev/null && echo RUNNING; done; exit 0
"""
SCANCEL = """#!/bin/bash
kill $(cat {tmp}/jobs/$1) 2>/dev/null; exit 0
"""
FLOCK = """#!{py}
import fcntl, sys
a = sys.argv[1:]
try:
    fcntl.flock(int(a[-1]), (fcntl.LOCK_SH if "-s" in a else fcntl.LOCK_EX) | (fcntl.LOCK_NB if "-n" in a else 0) if "-u" not in a else fcntl.LOCK_UN)
except BlockingIOError:
    sys.exit(1)
"""
SRUN = """#!/bin/bash
echo "$1" >> {tmp}/srun.log; [ "$1" = --jobid=999 ] && exit 1; while [ "${{1#-}}" != "$1" ]; do shift; done; exec "$@"
"""


def test_driver(tmp, farm=False):
    """The rounds from start to end with small random models; the simulator is made up. farm: and so is Slurm."""
    for t in P.PRACTICE_TASKS[:3]:
        episode(tmp / "rawd", t, 1100)
    run(tmp, "--run-id", "first", "--out", tmp / "first", "--steps", 2, "--think-rows")
    import test_stage4 as T4
    T4.DATA, T4.REASON = tmp / "data", tmp / "reasoning.parquet"
    T4.make_reasoning()
    fake = tmp / "fakepy"
    fake.write_text(FAKE.format(py=sys.executable, here=str(HERE)))
    fake.chmod(0o700)
    (tmp / "env.sh").write_text(f'PY="{fake}"\n')
    from loader import BridgeFrames
    f = BridgeFrames("val", root=tmp / "data")
    k = [[int(f.ep[i]), int(f.frame[i])] for i in range(0, len(f), 9)]
    (tmp / "index.json").write_text(json.dumps(dict(main=k, turn=k[:4])))
    cmd = [sys.executable, str(HERE.parents[1] / "tools/sim_practice/stage5_driver.py"), "--root", tmp / "s5", "--init", tmp / "first/final.pt",
           "--demos", tmp / "rawd", "--data-root", tmp / "data", "--reasoning", tmp / "reasoning.parquet", "--train-python", sys.executable, "--sim-env", tmp / "env.sh",
           "--index", tmp / "index.json", "--backup", tmp / "home", "--deadline", "2099-01-01T00:00+00:00", "--steps", 2, "--procs", 2, "--layouts", 2,
           "--dev-holdout", 3, "--dev-train", 1, "--keep-free-gb", 0, "--no-compile", "--workers", 0, "--train-args", "--smoke", "--data-root", tmp / "data",
           "--batch", 4, "--micro-batch", 2, "--text-batch", 4, "--text-micro-batch", 2, "--turn-share", 0]   # the made-up episodes have no turns
    cmd = [str(c) for c in cmd]
    env = dict(os.environ, SLURM_JOB_ID="1")
    if farm:
        (tmp / "bin").mkdir()
        for n, text in dict(sbatch=SBATCH, squeue=SQUEUE, scancel=SCANCEL, flock=FLOCK, srun=SRUN).items():
            (tmp / "bin" / n).write_text(text.format(tmp=tmp, py=sys.executable))
            (tmp / "bin" / n).chmod(0o700)
        env["PATH"] = f"{tmp / 'bin'}:{env['PATH']}"
        (tmp / "farm").mkdir()
        (tmp / "farm/code").symlink_to(HERE.parents[1])
        (tmp / "farm/simenv.sh").write_text((tmp / "env.sh").read_text())
        i = cmd.index("--no-compile")
        cmd[i:i] = ["--farm", str(tmp / "farm"), "--farm-gpus", "2", "--farm-sims", "2", "--farm-poll", "1", "--farm-tmp", str(tmp / "node")]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    logs = "\n".join(f"== {p}\n{p.read_text()[-1500:]}" for p in tmp.glob("s5/**/*.log")) if r.returncode else ""
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:] + logs[-6000:]
    s, final = (json.loads((tmp / "home" / n).read_text()) for n in ("state.json", "FINAL.json"))
    assert [x["kept"] for x in s["rounds"]] == [True, False, False, False], r.stdout
    assert final["name"] == "round-01" and (tmp / "home/round-01/final.pt").exists() and (tmp / "home/data/practice-02/info.json").exists()
    assert len(list((tmp / "s5").glob("**/*.pt"))) == 1 and any("rollout.py: code 139" in p.read_text() for p in (tmp / "s5/logs").glob("**/sim-*.log"))
    assert "done" in subprocess.run(cmd, capture_output=True, text=True).stdout           # again: nothing left to do
    if farm:
        sent = (tmp / "sbatch.log").read_text().splitlines()
        used = [x for x in r.stdout.splitlines() if "episodes from the farm" in x]
        assert len(used) >= 7 and "round-02-practice" in r.stdout and not list((tmp / "farm/run").glob("*")), r.stdout + str(sent)
        assert (tmp / "home/data/practice-01/info.json").exists() and "the farm failed" not in r.stdout
        time.sleep(4)
        assert not [f for f in (tmp / "node").glob("*") if f.suffix != ".lock"] and len((tmp / "srun.log").read_text().split()) >= 4, list((tmp / "node").glob("*"))
        assert "round-02: dropped" in r.stdout and "round-01-dev: " in r.stdout and "training from start" in r.stdout
        # a killed job's request for the weights does not hold up the others on its node
        sys.path.insert(0, str(HERE.parents[1] / "tools/sim_practice"))
        import argparse
        import stage5_driver as SD
        old, os.environ["PATH"] = os.environ["PATH"], env["PATH"]
        d, need = SD.Driver(argparse.Namespace(root=tmp, deadline="2099-01-01T00:00+00:00", farm_tmp=str(tmp / "node"))), tmp / "need"
        need.mkdir(), (tmp / "w.pt").write_text("weights"), (need / "n-0-1-0").write_text("999\n"), (need / "n-0-1-1").write_text("5\n")
        lock = subprocess.Popen(["bash", "-c", f"exec 8> {tmp}/node/w.pt.lock; flock -s 8; sleep 20"], env=env)
        for _ in range(40):
            d.send(tmp / "w.pt", need)
            time.sleep(0.25)
            if (tmp / "node/w.pt").exists():
                break
        lock.kill()
        assert (tmp / "node/w.pt").read_text() == "weights" and [f.name for f in need.iterdir()] == ["n-0-1-1"]
        os.environ["PATH"] = old
        # a farm that does not work: the episodes run here
        shutil.rmtree(tmp / "s5"), shutil.rmtree(tmp / "home"), (tmp / "broken").touch()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert r.returncode == 0 and "the farm failed: sbatch: no such partition" in r.stdout and "episodes from the farm" not in r.stdout, r.stdout + r.stderr[-1500:]
        print("PASS the driver with the farm, and with one that fails")
        return
    print("PASS the driver: a kept round, three flat ones, a simulator crash, the last run, the backup")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="opi-stage5-") as d:
        for n, (name, f) in enumerate(dict(data=test_data, train=test_train, driver=test_driver, farm=lambda t: test_driver(t, farm=True)).items()):
            if len(sys.argv) < 2 or name in sys.argv[1:]:
                f(Path(d) / str(n))
