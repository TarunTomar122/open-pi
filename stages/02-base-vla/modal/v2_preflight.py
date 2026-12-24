"""The pre-flight of run v2 on Modal: the real Qwen3-4B recipe on the full mix, 8 x H100 with FSDP2, for a few hundred
steps, to measure start-up, memory, speed and the loader before the long run; then the time per action chunk on one H100.
V2_PREFLIGHT.md next to this file has the results.

  modal run --detach stages/02-base-vla/modal/v2_preflight.py::loader   # CPU: builds the mix's start-up cache; the loader's speed and memory
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::pack     # CPU: the bytes the run will read, in one file
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::tiny     # 2 x L4: the tiny model on the full stores, stop and resume
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::one      # 1 x H100: a few 4B steps, then the serving benchmark
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::eight    # 8 x H100: the measurements
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::latency  # 1 x H100: the serving benchmark on that run's weights

The data volume is mounted read-only. Run them in this order.
pack's --steps must match eight's --steps: the cool-down starts at 88% of --steps, and its reads are only on the
local disk if pack listed them.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = "/root/open-pi"
sys.path[:0] = [str(HERE), f"{REPO}/stages/02-base-vla/modal"]
import v2_gates as Gt  # noqa: E402  (the image, and view(): the links to every full store)

DATA, RUNS, WORK = "/data", "/runs", "/opi"
VENV, TRAIN = Gt.VENV, Gt.TRAIN
FAST = f"{Gt.GATES}/derived/fast/v2-scale10-v1024"
app = modal.App("open-pi-v2-preflight")
data_ro = modal.Volume.from_name("opi-data", create_if_missing=False, version=2).read_only()
runs_vol = modal.Volume.from_name("opi-runs", create_if_missing=False, version=2)
image = Gt.image
vols = {DATA: data_ro, RUNS: runs_vol}


def say(*x):
    print(time.strftime("%H:%M:%S"), "preflight:", *x, flush=True)


def sweep(mark: str):
    """Ends every process that carries this mark in its environment. A train.py that stops on an error leaves helpers of
    the compiler behind; they hold the output open, and a container that waits for its end sits idle with its GPUs."""
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and int(d.name) != os.getpid() and mark.encode() in (d / "environ").read_bytes():
                os.kill(int(d.name), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def sh(cmd, e, log: Path, timeout: float, stop: str = "") -> tuple[int, str]:
    """Run cmd from the repository root with a hard stop after `timeout` seconds; every line stamped in the log.
    stop: end it as soon as a line holds this text (exit code 0)."""
    say("$ " + " ".join(cmd).replace(REPO + "/", ""))
    t0, lines, hit = time.time(), [], threading.Event()
    mark = f"OPI_SH_MARK={uuid.uuid4().hex}"
    log.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["timeout", "--signal=TERM", "--kill-after=60", str(int(timeout)), *cmd], cwd=REPO,
                         env=dict(e, **dict([mark.split("=")])), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def read():
        with open(log, "a") as f:
            for line in p.stdout:
                line = f"[{time.time() - t0:7.1f}] {line}"
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
                lines.append(line)
                if stop and stop in line:
                    hit.set()
    r = threading.Thread(target=read, daemon=True)
    r.start()
    while p.poll() is None and not hit.is_set():
        time.sleep(0.5)
    if not hit.is_set():
        r.join(5)
    sweep(mark)
    rc = 0 if hit.is_set() else p.wait()
    r.join(20)
    say(f"exit {rc} after {time.time() - t0:.0f} s")
    return rc, "".join(lines)


def recipe(*extra: str) -> list[str]:
    """The launch command's data and recipe flags (the README's launch checklist, step 7), random 4B weights."""
    return ["--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--micro-batch", "32", "--init", "none", "--data-root", Gt.ROOT,
            "--v2-data", "v2_frames:source", "--fast-dir", FAST, "--reasoning-parquet",
            f"{Gt.ROOT}/derived/reason/label-off/reasoning.parquet", "--wrist", "1", "--val-every", "0", "--no-publish",
            "--ckpt-every-min", "100000", *extra]


STAGE = "stages/02-base-vla/modal/v2_stage_reads.py"
PACK = f"{RUNS}/v2-preflight/reads"             # the bytes the run's first steps read (v2_stage_reads.py)
CACHE = f"{RUNS}/v2-preflight/mix-cache"        # the mix as built once on a CPU machine (mix_cache.py)


def keep(tag: str):
    """The text outputs to the opi-runs volume, v2-preflight/<tag>/."""
    dst = Path(RUNS) / "v2-preflight" / tag
    dst.mkdir(parents=True, exist_ok=True)
    for p in [*Path(WORK).glob("log/*"), *Path(WORK).glob("page/runs/*/*.json*")]:
        shutil.copy(p, dst / (p.name if p.parent.name == "log" else f"{p.parent.name}-{p.name}"))
    runs_vol.commit()


# ---------------------------------------------------------------- CPU: the loader
@app.function(image=image, volumes=vols, cpu=32.0, memory=131072, timeout=50 * 60, single_use_containers=True)
def loader_remote(workers: str, batches: int, local: bool, tokens: bool) -> str:
    """local: with the reads that pack listed on the local disk; otherwise straight from the volume."""
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=CACHE)
    if local:                      # the mix first: building it reads pictures that no draw does
        log = Path(WORK) / "log" / "loader-local.log"
        rc, out = sh([VENV, "stages/02-base-vla/modal/v2_loader_bench.py", "--build-only", "--", *recipe("--run-id", "v2-preflight-loader")],
                     e, log, 25 * 60)
        if rc or plant(e, log)[0]:
            return out[-3000:]
    rc, out = sh([VENV, "stages/02-base-vla/modal/v2_loader_bench.py", "--workers", *workers.split(","), "--batches", str(batches),
                  *(["--from-start"] if local else []), *(["--lengths", f"{WORK}/log/lengths.npz"] if tokens else []), "--", *recipe("--run-id", "v2-preflight-loader")], e, Path(WORK) / "log" / f"loader{'-local' if local else ''}.log", 45 * 60)
    keep("loader")
    return "\n".join(x for x in out.splitlines() if "BENCH" in x) + (out[-3000:] if rc else "")


@app.function(image=image, volumes=vols, cpu=32.0, memory=131072, ephemeral_disk=512 * 1024, timeout=40 * 60, single_use_containers=True)
def pack_remote(steps: int) -> str:
    """The bytes the first `steps` steps read, in one file on the runs volume, and a trial of the local copies."""
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=CACHE)
    log = Path(WORK) / "log" / "pack.log"
    rc, out = sh([VENV, STAGE, "pack", "--out", PACK, "--steps", str(steps), "--", *recipe("--run-id", "v2-preflight-pack")], e, log, 35 * 60)
    if rc == 0:
        runs_vol.commit()
        rc, o = plant(e, log)
        out += o
    keep("pack")
    return "\n".join(x for x in out.splitlines() if "PACK" in x or "PLANT" in x) + (out[-3000:] if rc else "")


def plant(e: dict, log: Path):
    return sh([VENV, STAGE, "plant", "--pack", PACK, "--root", Gt.ROOT, "--disk", f"{WORK}/disk"], e, log, 600)


# ---------------------------------------------------------------- GPUs
class Watch:
    """nvidia-smi once a second: every GPU's utilisation, memory and power, into log/gpus.csv."""

    def __enter__(self):
        f = Path(WORK) / "log" / "gpus.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
                                   "--format=csv,noheader,nounits", "-l", "1"], stdout=open(f, "a"))

    def __exit__(self, *_):
        self.p.terminate()


def gpu_env(local: bool = True) -> dict:
    """The data root, with the mix's start-up cache and (local) the run's own reads on the local disk."""
    t0 = time.time()
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=f"{WORK}/mix-cache", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(["cp", "-r", CACHE, f"{WORK}/mix-cache"], check=True)
    say(f"copied the mix cache in {time.time() - t0:.0f} s; {os.cpu_count()} CPUs; " + subprocess.run(
        "nvidia-smi --query-gpu=name --format=csv,noheader | uniq -c; free -g | sed -n 2p; df -h /opi | tail -1", shell=True,
        capture_output=True, text=True).stdout.replace("\n", "; "))
    if local:
        rc, _ = plant(e, Path(WORK) / "log" / "plant.log")
        if rc:
            raise RuntimeError("the local copies failed")
    return e


def train_cmd(run_id: str, *extra: str) -> list[str]:
    return [VENV, TRAIN, *recipe("--run-id", run_id, "--log-every", "1", "--out", f"{WORK}/runs/{run_id}", "--page-out",
                                 f"{WORK}/page", *extra)]


def serve(e: dict, ckpt: str, minutes: float):
    return sh([VENV, "stages/02-base-vla/modal/v2_serve_bench.py", "--ckpt", ckpt, "--data-root", Gt.ROOT, "--out",
               f"{WORK}/log/latency.json"], e, Path(WORK) / "log" / "serve.log", minutes * 60)


@app.function(image=image, gpu="L4:2", volumes=vols, cpu=16.0, memory=131072, timeout=25 * 60, single_use_containers=True)
def tiny_remote(ema_device: str) -> str:
    """2 x L4: the tiny model on the full stores with the start-up cache, two processes, stopped and resumed."""
    import re
    e = gpu_env(local=False)
    version = int(re.search(r"^VERSION = (\d+)", Path(f"{REPO}/stages/02-base-vla/smoke_data.py").read_text(), re.M)[1])
    (Path(Gt.ROOT) / "smoke.json").write_text(json.dumps(dict(version=version, n_train_eps=24, n_val_eps=4, ep_len=16,
                                                              n_records=160, n_heldout=24, seed=0)))
    args = ["--smoke", "--gpus", "2", "--device", "cuda", "--batch", "32", "--micro-batch", "16", "--video-encoder", "wan", "--steps", "10",
            "--workers", "6", "--latent-check-frames", "0", "--eval-ema-device", ema_device]
    out = ""
    with Watch():
        for extra in (["--stop-at", "6"], []):
            cmd = train_cmd("v2-preflight-tiny", *args, *extra)
            cmd[cmd.index("qwen3-4b")] = "qwen3"
            rc, o = sh(cmd, e, Path(WORK) / "log" / "tiny.log", 11 * 60)
            out += o[-5000:]
            if rc:
                break
    keep("tiny")
    return out


@app.function(image=image, gpu="H100!", volumes=vols, cpu=16.0, memory=196608, ephemeral_disk=512 * 1024, timeout=30 * 60,
              single_use_containers=True)
def one_remote(steps: int, workers: int, ema_device: str, bench: bool) -> str:
    """1 x H100: a few steps of the 4B model with one micro-batch a step, then the serving benchmark on its final.pt."""
    e = gpu_env()
    try:
        with Watch():
            rc, out = sh(train_cmd("v2-preflight-one", "--batch", "32", "--steps", str(steps), "--workers", str(workers),
                                   "--cooldown-frac", "0", "--eval-ema-device", ema_device), e, Path(WORK) / "log" / "one.log", 14 * 60)
            if rc == 0 and bench:
                _, o = serve(e, f"{WORK}/runs/v2-preflight-one/final.pt", 9)
                out += o
        return out[-9000:]
    finally:
        keep("one")


@app.function(image=image, gpu="H100!:8", volumes=vols, cpu=64.0, memory=409600, ephemeral_disk=700 * 1024, timeout=58 * 60,
              single_use_containers=True)
def eight_remote(steps: int, stop_at: int, workers: int, budget_min: float) -> str:
    """8 x H100 ("H100!": Modal may otherwise move an "H100" job to another GPU type): eight_run after its set-up."""
    return eight_run(gpu_env(), time.time(), steps, stop_at, workers, budget_min)


def eight_run(e: dict, t0: float, steps: int, stop_at: int, workers: int, budget_min: float) -> str:
    """The recipe to `stop_at` (past the unfreezing at step 200) with a step profile near the end (step_profile.py), a
    sharded save, then the same command again: the resume, the cool-down's mix and final.pt."""
    left = lambda: budget_min * 60 - (time.time() - t0)
    cmd = lambda *x: train_cmd("v2-preflight-eight", "--gpus", "8", "--steps", str(steps), "--workers", str(workers),
                               "--eval-ema-device", "model", *x)
    try:
        with Watch():
            rc, out = sh(cmd("--stop-at", str(stop_at), "--profile-from", str(stop_at - 28), "--profile-steps", "20"), e,
                         Path(WORK) / "log" / "eight.log", left() - 60)
            f = Path(WORK) / "runs" / "v2-preflight-eight" / "profile.json"
            if f.exists():
                shutil.copy(f, Path(WORK) / "log" / "eight-profile.json")
            ck = Path(WORK) / "runs" / "v2-preflight-eight" / "ckpt" / "sharded"
            say("shards: " + ", ".join(f"{p.name} {p.stat().st_size / 1e9:.1f} GB" for p in sorted(ck.glob("*.pt"))))
            keep("eight")
            if rc == 0 and left() > 7 * 60:
                rc, o = sh(cmd(), e, Path(WORK) / "log" / "eight-resumed.log", left() - 60)
                out += o
                f = Path(WORK) / "runs" / "v2-preflight-eight" / "final.pt"
                if rc == 0 and f.exists() and left() > 180:
                    dst = Path(RUNS) / "v2-preflight" / "eight"
                    shutil.copy(f, dst / "final.pt")
                    say(f"final.pt ({f.stat().st_size / 1e9:.1f} GB) copied to the volume")
        return out[-6000:]
    finally:
        say(f"{(time.time() - t0) / 60:.1f} minutes on 8 GPUs, {(time.time() - t0) / 450:.2f} GPU-hours")
        keep("eight")


@app.function(image=image, gpu="H100!", volumes=vols, cpu=8.0, memory=131072, timeout=15 * 60, single_use_containers=True)
def serve_remote() -> str:
    """1 x H100: the serving benchmark on the 8-GPU run's final.pt."""
    e = Gt.view()
    try:
        return serve(e, f"{RUNS}/v2-preflight/eight/final.pt", 13)[1][-9000:]
    finally:
        keep("serve")


@app.local_entrypoint()
def pack(steps: int = 300):
    print(pack_remote.remote(steps))


@app.local_entrypoint()
def tiny(ema_device: str = "cpu"):
    print(tiny_remote.remote(ema_device))


@app.local_entrypoint()
def one(steps: int = 6, workers: int = 8, ema_device: str = "cpu", bench: bool = True):
    print(one_remote.remote(steps, workers, ema_device, bench))


@app.local_entrypoint()
def eight(steps: int = 300, stop_at: int = 250, workers: int = 4, budget_min: float = 50.0):
    print(eight_remote.remote(steps, stop_at, workers, budget_min))


@app.local_entrypoint()
def latency():
    print(serve_remote.remote())


@app.local_entrypoint()
def loader(workers: str = "24,48,96", batches: int = 60, local: bool = False, tokens: bool = False):
    print(loader_remote.remote(workers, batches, local, tokens))
