"""Collect the practice runs on Modal: noisy-expert rollouts on CPUs, 2b rollouts on L40S cards.

Built on the eval app (stages/02-base-vla/modal/sim_app.py): the same image (simulator with Mesa's
CPU renderer, the policy server's environment, stats.json) and the same checkpoint in the opi-sim
volume. rollout.py records the episodes, pack.py turns them into a v2 frame store.

  export MODAL_ENVIRONMENT=tarun
  modal run tools/sim_practice/app.py::expert --layouts 1100-1109                 # a pilot, CPU only
  modal run tools/sim_practice/app.py::policy --layouts 1100-1109 --minutes 15    # a pilot, one L40S
  nohup modal run --detach tools/sim_practice/app.py::policy --layouts 1100-1299 --containers 2 --minutes 55 > log &
  modal run tools/sim_practice/app.py::pack [--push]                              # CPU: pack, check, upload

Every container has a hard timeout, works to an earlier deadline of its own, commits what it has
every few minutes and exits as soon as its last episode is done; none waits for work and none is
retried. A second call skips finished episodes. Raw episodes stay in the opi-sim-practice volume (raw/).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = "/root/open-pi"
sys.path.insert(0, str(HERE.parents[1] / "stages/02-base-vla/modal") if modal.is_local() else f"{REPO}/stages/02-base-vla/modal")
import sim_app as A  # noqa: E402  (the eval app: image, volumes, paths, CPU renderer)

RAW = "/practice/raw"
CKPT = f"{A.SIM}/ckpt/s2b-qwen3-1/weights-step010000.pt"
# US dollars an hour: L40S, one CPU core, one GiB of memory (Modal's price list, December 2026)
PRICE_GPU, PRICE_CORE, PRICE_GIB = 1.95, 0.0473, 0.0080
CPU, CPU_GIB, GPU_CPU, GPU_GIB = 16, 24, 16, 48

app = modal.App("open-pi-sim-practice")
vol = modal.Volume.from_name("opi-sim-practice", create_if_missing=True, version=2)
image = A.image.add_local_dir(HERE, f"{REPO}/tools/sim_practice", ignore=lambda p: "__pycache__" in p.as_posix())
pack_image = (modal.Image.debian_slim(python_version="3.12")
              .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "huggingface_hub==2.8.0")
              .add_local_file(Path(A.__file__), f"{REPO}/stages/02-base-vla/modal/sim_app.py")   # this module imports it
              .add_local_dir(HERE, f"{REPO}/tools/sim_practice", ignore=lambda p: "__pycache__" in p.as_posix()))
say = A.say


def worker(args: list[str]) -> list[str]:
    """A rollout.py command line in the simulator's environment."""
    cmd = " ".join(["exec", '"$PY"', "tools/sim_practice/rollout.py", *args])
    return ["bash", "-c", f'source {A.PC}/env.sh; export PYTHONPATH="$OVERLAY_DIR" PYTHONDONTWRITEBYTECODE=1 '
                          f'MS2_RENDERER_LOG_LEVEL=error; {cmd}']


def run_workers(args: list[str], procs: int, minutes: float, server: subprocess.Popen | None = None) -> dict:
    """procs rollout.py processes over the job list; commits the volume every 3 minutes and returns when
    they end. Stops everything one minute before the container's own timeout."""
    env = dict(os.environ, **A.CPU_RENDER_ENV, LP_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run(worker(["--warm"]), cwd=REPO, env=env, check=True)
    t0 = time.time()
    ps = [subprocess.Popen(worker([*args, "--shard", f"{k}/{procs}", "--out", RAW, "--seconds", str(int(minutes * 60 - 150))]),
                           cwd=REPO, env=env) for k in range(procs)]
    last = time.time()
    while any(p.poll() is None for p in ps):
        time.sleep(2)
        if time.time() - last > 180:
            vol.commit()
            last = time.time()
        if time.time() - t0 > minutes * 60 - 60 or (server is not None and server.poll() is not None):
            say("stopping the workers: out of time, or the policy server died")
            for p in ps:
                p.kill()
            break
    codes = [p.wait() for p in ps]
    vol.commit()
    return dict(codes=codes, minutes=round((time.time() - t0) / 60, 2))


def cost(seconds: float, cores: int, gib: int, gpu: bool) -> float:
    return round(seconds / 3600 * (PRICE_CORE * cores + PRICE_GIB * gib + (PRICE_GPU if gpu else 0)), 3)


@app.function(image=image, volumes={"/practice": vol}, cpu=CPU, memory=CPU_GIB * 1024, timeout=3600, max_containers=4,
              single_use_containers=True, retries=0)
def expert_rollouts(layouts: str, tasks: list[str], levels: dict, seed: int, minutes: float) -> dict:
    t0 = time.time()
    args = ["--policy", "expert", "--layouts", layouts, "--seed", str(seed), *tasks, "--levels", f"'{json.dumps(levels)}'"]
    r = run_workers(args, 2 * CPU - 6, minutes)
    return dict(r, layouts=layouts, dollars=cost(time.time() - t0, CPU, CPU_GIB, False))


@app.function(image=image, gpu=A.GPU, volumes={"/practice": vol, A.SIM: A.sim_vol, A.DATA: A.data_vol}, cpu=GPU_CPU,
              memory=GPU_GIB * 1024, timeout=3600, max_containers=4, single_use_containers=True, retries=0)
def policy_rollouts(layouts: str, extra: list[str], seed: int, minutes: float) -> dict:
    t0 = time.time()
    env = {k: v for k, v in os.environ.items() if k not in ("UV_NO_CACHE", "UV_INDEX_URL", "TRANSFORMERS_CACHE")}
    env.update(HF_HOME=A.HF_HOME, HF_HUB_OFFLINE="1")
    py = next(Path(A.UV_CACHE).glob("environments-v2/sim-server-*/bin/python"))
    server = subprocess.Popen([str(py), "tools/sim_practice/server.py", "--ckpt", CKPT, "--ema", "--port", "20200",
                               "--stats", f"{A.STATS_ROOT}/datasets/bridge_jpeg/meta/stats.json"], cwd=REPO, env=env)
    try:
        args = ["--policy", "2b", "--server", "http://127.0.0.1:20200", "--layouts", layouts, "--seed", str(seed), *extra]
        r = run_workers(args, 28, minutes - 1, server)
    finally:
        server.kill()
    return dict(r, layouts=layouts, dollars=cost(time.time() - t0, GPU_CPU, GPU_GIB, True))


@app.function(image=pack_image, volumes={"/practice": vol}, secrets=A.secrets, cpu=8, memory=16384, timeout=2400, retries=0)
def pack_remote(args: list[str]) -> str:
    """CPU: pack.py on the raw episodes (it writes store/ in the volume, and uploads with --push)."""
    r = subprocess.run([sys.executable, "tools/sim_practice/pack.py", "--raw", RAW, "--out", "/practice/store", *args],
                       cwd=REPO, capture_output=True, text=True)
    vol.commit()
    return f"exit {r.returncode}\n{r.stdout[-6000:]}{r.stderr[-3000:]}"


# ---------------------------------------------------------------- on the laptop

def split_range(layouts: str, n: int) -> list[str]:
    a, b = map(int, layouts.split("-"))
    cut = [a + (b + 1 - a) * i // n for i in range(n + 1)]
    return [f"{x}-{y - 1}" for x, y in zip(cut, cut[1:]) if y > x]


def task_list(tasks: str) -> list[str]:
    """rollout.py's own argument: nothing for all 8 practice tasks (it refuses any other task)."""
    return ["--tasks", *tasks.split(",")] if tasks else []


def report(calls):
    total = 0.0
    for c in calls:
        r = c.get()
        total += r["dollars"]
        print(json.dumps(r), flush=True)
    print(f"about ${total:.2f} in all", flush=True)


@app.local_entrypoint()
def expert(layouts: str, tasks: str = "", levels: str = "{}", seed: int = 0, containers: int = 1, minutes: float = 30):
    fn = expert_rollouts.with_options(timeout=int(minutes * 60))
    report([fn.spawn(x, task_list(tasks), json.loads(levels), seed, minutes) for x in split_range(layouts, min(containers, 4))])


@app.local_entrypoint()
def policy(layouts: str, tasks: str = "", seed: int = 0, containers: int = 1, minutes: float = 15, ensemble: str = "none",
           control: bool = False):
    more = task_list(tasks) + ["--ensemble", ensemble] + (["--control"] if control else [])
    fn = policy_rollouts.with_options(timeout=int(minutes * 60))
    report([fn.spawn(x, more, seed, minutes) for x in split_range(layouts, min(containers, 4))])


@app.local_entrypoint()
def pack(extra: str = "", push: bool = False):
    print(pack_remote.remote(extra.split() + (["--push"] if push else [])))
