"""The pre-flight of run v2 on Modal: the real Qwen3-4B recipe on the full mix, 8 x H100 with FSDP2, for a few hundred
steps, to measure start-up, memory, speed and the loader before the long run; then the time per action chunk on one H100.
V2_PREFLIGHT.md next to this file has the results.

  modal run --detach stages/02-base-vla/modal/v2_preflight.py::loader   # CPU: builds the mix's start-up cache; the loader's speed and memory
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::probe    # CPU: the shortcut probe on the launch mix (V2.md, section 5b)
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::pack     # CPU: the bytes the run will read, in one file
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::tiny     # 2 x L4: the tiny model on the full stores, stop and resume
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::one      # 1 x H100: a few 4B steps, then the serving benchmark
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::eight    # 8 x H100: the measurements
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::latency  # 1 x H100: the serving benchmark on that run's weights

The stability run (V2_STABILITY.md), three hours of the whole recipe; the same --steps for both:

  modal run --detach stages/02-base-vla/modal/v2_preflight.py::prepare --steps 3800     # CPU: the mix cache and the read pack, on several machines
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::long --steps 3800        # 8 x H100, then final.pt checked there and again on a CPU machine

The check before the launch (V2_VERIFY.md), about an hour: validation on the 4B model, a real stop, and a resume on
8 GPUs that must give the run without it bit for bit (--deterministic):

  modal run --detach stages/02-base-vla/modal/v2_preflight.py::verify --tag a --no-gpus # CPU: the mix cache and the read pack
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::verify_tiny              # 2 x L4: the same steps, tiny model
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::verify --tag a --no-prepare                              # 8 x H100
  modal run --detach stages/02-base-vla/modal/v2_preflight.py::verify_clean             # deletes its read pack

The launch recipe's mix cache alone (about 6 minutes on a CPU machine; 25+ since the four new stores of 28 December), for runs on Modal; its name covers the paths and
file times, so the training machine builds its own at its first start:

  modal run --detach stages/02-base-vla/modal/v2_preflight.py::cache

The --steps here are the lengths of these checks. The launch run's (750,000 at batch 256) are in V2.md, section 6b.
The data volume is mounted read-only. Run them in this order.
pack's --steps must match eight's --steps: the cool-down starts at 88% of --steps, and its reads are only on the
local disk if pack listed them. (v2_stage_reads.py --run-steps lists the first steps of a longer run.)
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
FAST = f"{Gt.GATES}/derived/fast/{Gt.FAST}"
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


def sh(cmd, e, log: Path, timeout: float, stop: str = "", watch=None) -> tuple[int, str]:
    """Run cmd from the repository root with a hard stop after `timeout` seconds; every line stamped in the log.
    stop: end it as soon as a line holds this text (exit code 0). watch: called with every line, and with None twice a
    second; a text it gives back ends the command (exit code 99) and goes into the log."""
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
                if watch is not None and not why:
                    why.extend(x for x in [watch(line)] if x)
    why = []
    r = threading.Thread(target=read, daemon=True)
    r.start()
    while p.poll() is None and not hit.is_set() and not why:
        time.sleep(0.5)
        if watch is not None:
            why.extend(x for x in [watch(None)] if x)
    if why:
        say("WATCH ended the command: " + why[0])
        with open(log, "a") as f:
            f.write(f"[{time.time() - t0:7.1f}] WATCH ended the command: {why[0]}\n")
        sweep(mark)
        p.wait()
        r.join(20)
        return 99, "".join(lines) + why[0]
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
            f"{Gt.ROOT}/derived/reason/label-off/reasoning.parquet", "--wrist", "1", "--allow-stitched-wrists", "--val-every", "0", "--no-publish",
            "--ckpt-every-min", "100000", *extra]


STAGE = "stages/02-base-vla/modal/v2_stage_reads.py"
PACK = f"{RUNS}/v2-preflight/reads"             # the bytes the run's first steps read (v2_stage_reads.py)
CACHE = f"{RUNS}/v2-preflight/mix-cache"        # the mix as built once on a CPU machine (mix_cache.py)


LAUNCH_CACHE = f"{RUNS}/v2-preflight/launch/mix-cache"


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


@app.function(image=image, volumes=vols, cpu=32.0, memory=131072, timeout=75 * 60, single_use_containers=True)
def cache_remote() -> str:
    """Both mixes of the launch recipe, built once into LAUNCH_CACHE."""
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=LAUNCH_CACHE)
    rc, out = sh([VENV, "stages/02-base-vla/modal/v2_loader_bench.py", "--build-only", "--", *recipe("--run-id", "v2-launch-cache")],
                 e, Path(WORK) / "log" / "cache.log", 70 * 60)  # 28 Dec: the train mix alone took 25 min with the four new stores
    keep("launch")
    return "\n".join(x for x in out.splitlines() if "mix cache" in x or "reasoning samples" in x) + (out[-3000:] if rc else "")


@app.function(image=image, volumes=vols, cpu=16.0, memory=131072, timeout=75 * 60, single_use_containers=True)
def probe_remote(draws: int) -> str:
    """shortcut_probe.py on the launch recipe's mix; its table and log also go to v2-probe/ in the opi-runs volume."""
    e = Gt.view()                  # no OPI_V2_MIX_CACHE: the probe builds the mix with every picture replaced, which no run may read back
    out = Path(RUNS) / "v2-probe"
    out.mkdir(parents=True, exist_ok=True)
    table = out / "probe.md"
    table.unlink(missing_ok=True)
    # the one package that the probe needs and train.py does not
    subprocess.run(["uv", "pip", "install", "-q", "--python", VENV, "scikit-learn==1.7.2"], check=True)
    rc, text = sh([VENV, "stages/06-v2-data/shortcut_probe.py", "--draws", str(draws), "--out", str(table), "--",
                   *recipe("--run-id", "v2-probe")], e, Path(WORK) / "log" / "probe.log", 70 * 60)
    shutil.copy(Path(WORK) / "log" / "probe.log", out / "probe.log")
    runs_vol.commit()
    return (table.read_text() if table.exists() else text[-6000:]) + f"\nexit {rc} (1: something is flagged, or an error)"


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


def plant(e: dict, log: Path, folder: str = PACK, workers: int = 32):
    return sh([VENV, STAGE, "plant", "--pack", folder, "--root", Gt.ROOT, "--disk", f"{WORK}/disk", "--workers", str(workers)], e, log, 1200)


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


def gpu_env(local: bool = True, cache: str = CACHE, reads: str = PACK, workers: int = 32) -> dict:
    """The data root, with the mix's start-up cache and (local) the run's own reads on the local disk."""
    t0 = time.time()
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=f"{WORK}/mix-cache", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(["cp", "-r", cache, f"{WORK}/mix-cache"], check=True)
    say(f"copied the mix cache in {time.time() - t0:.0f} s; {os.cpu_count()} CPUs; " + subprocess.run(
        "nvidia-smi --query-gpu=name --format=csv,noheader | uniq -c; free -g | sed -n 2p; df -h /opi | tail -1", shell=True,
        capture_output=True, text=True).stdout.replace("\n", "; "))
    if local:
        rc, _ = plant(e, Path(WORK) / "log" / "plant.log", reads, workers)
        if rc:
            raise RuntimeError("the local copies failed")
    return e


def train_cmd(run_id: str, *extra: str) -> list[str]:
    return [VENV, TRAIN, *recipe("--run-id", run_id, "--log-every", "1", "--out", f"{WORK}/runs/{run_id}", "--page-out",
                                 f"{WORK}/page", *extra)]


def serve(e: dict, ckpt: str, minutes: float):
    return sh([VENV, "stages/02-base-vla/modal/v2_serve_bench.py", "--ckpt", ckpt, "--data-root", Gt.ROOT, "--out",
               f"{WORK}/log/latency.json"], e, Path(WORK) / "log" / "serve.log", minutes * 60)


@app.function(image=image, gpu="L4:2", volumes=vols, cpu=16.0, memory=131072, timeout=50 * 60, single_use_containers=True)
def tiny_remote(ema_device: str, cache: str = CACHE) -> str:
    """2 x L4: the tiny model on the full stores with the start-up cache, two processes, stopped and resumed; then
    check_final.py on its final.pt."""
    import re
    e = gpu_env(local=False, cache=cache)
    version = int(re.search(r"^VERSION = (\d+)", Path(f"{REPO}/stages/02-base-vla/smoke_data.py").read_text(), re.M)[1])
    (Path(Gt.ROOT) / "smoke.json").write_text(json.dumps(dict(version=version, n_train_eps=24, n_val_eps=4, ep_len=16,
                                                              n_records=160, n_heldout=24, seed=0)))
    args = ["--smoke", "--gpus", "2", "--device", "cuda", "--batch", "32", "--micro-batch", "16", "--video-encoder", "wan", "--steps", "10",
            "--workers", "6", "--latent-check-frames", "0", "--eval-ema-device", ema_device, "--source-losses", "5"]
    out = ""
    with Watch():
        for extra in (["--stop-at", "6"], []):
            cmd = train_cmd("v2-preflight-tiny", *args, *extra)
            cmd[cmd.index("qwen3-4b")] = "qwen3"
            rc, o = sh(cmd, e, Path(WORK) / "log" / "tiny.log", 22 * 60)
            out += o[-5000:]
            if rc:
                break
        else:
            out += check_final(e, Path(WORK) / "runs" / "v2-preflight-tiny", Path(WORK) / "log" / "tiny.log")[1]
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


# ---------------------------------------------------------------- the stability run
LONG = f"{RUNS}/v2-preflight/long"              # its mix cache, reads, logs and final.pt
CHECK = "stages/02-base-vla/check_final.py"


def long_recipe(steps: int, *extra: str) -> list[str]:
    """The launch flags of the long run: the recipe, saves every hour, the evaluation EMA on the GPUs and the losses by source."""
    return recipe("--run-id", "v2-stability", "--steps", str(steps), "--ckpt-every-min", "60", "--eval-ema-device", "model",
                  "--source-losses", "50", *extra)


def check_final(e: dict, run: Path, log: Path, threads: int = 16):
    return sh([VENV, CHECK, "--final", str(run / "final.pt"), "--sharded", str(run / "ckpt" / "sharded"), "--report",
               f"{WORK}/log/final-check.json", "--threads", str(threads)], e, log, 20 * 60)


class Trouble:
    """What ends the long run early: no line for `stall` seconds once it trains (`start` before that), or losses that are not
    finite for `bad` steps in a row. A step that is not finite is always noted."""

    def __init__(self, stall=900.0, start=1500.0, bad=20):
        import re
        self.stall, self.start, self.bad = stall, start, bad
        self.last, self.training, self.run, self.steps = time.time(), False, 0, []
        self.step, self.nan = re.compile(r"\] step +(\d+) \|"), re.compile(r"(?<![a-z])(nan|inf)(?![a-z])", re.I)

    def __call__(self, line):
        if line is None:
            quiet = time.time() - self.last
            return f"no output for {quiet:.0f} s" if quiet > (self.stall if self.training else self.start) else None
        self.last = time.time()
        m = self.step.search(line)
        if m:
            self.training = True
            self.run = self.run + 1 if self.nan.search(line) else 0
            if self.run:
                self.steps.append(int(m[1]))
            if self.run >= self.bad:
                return f"{self.run} steps in a row with a loss that is not finite, up to step {m[1]}"
        return None


@app.function(image=image, volumes=vols, cpu=32.0, memory=196608, timeout=90 * 60, single_use_containers=True)
def list_remote(steps: int, parts: int, folder: str = LONG, extra: tuple = ()) -> int:
    """The long run's mix cache, and the list of what it reads, in parts. extra: flags of the run that change its reads."""
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=f"{folder}/mix-cache")
    shutil.rmtree(f"{folder}/reads", ignore_errors=True)
    rc, out = sh([VENV, STAGE, "list", "--out", f"{folder}/reads", "--parts", str(parts), "--steps", str(steps), "--",
                  *long_recipe(steps, *extra)], e, Path(WORK) / "log" / "list.log", 85 * 60)
    keep(Path(folder).name)
    if rc:
        raise RuntimeError(out[-3000:])
    return len(list(Path(f"{folder}/reads").glob("list-*.npz")))


@app.function(image=image, volumes=vols, cpu=8.0, memory=32768, ephemeral_disk=512 * 1024, timeout=60 * 60, retries=1, single_use_containers=True)
def copy_remote(part: int, folder: str = LONG) -> str:
    e = Gt.view()
    runs_vol.reload()
    rc, out = sh([VENV, STAGE, "copy", "--out", f"{folder}/reads", "--part", str(part), "--root", Gt.ROOT], e,
                 Path(WORK) / "log" / f"copy-{part:03d}.log", 55 * 60)
    if rc:
        raise RuntimeError(out[-3000:])
    runs_vol.commit()
    return out.strip().splitlines()[-1]


@app.function(image=image, gpu="H100!:8", volumes=vols, cpu=64.0, memory=409600, ephemeral_disk=900 * 1024, timeout=235 * 60,
              retries=0, single_use_containers=True, max_containers=1)
def long_remote(steps: int, workers: int, tag: str) -> dict:
    """The run, watched (Trouble), then check_final.py on its final.pt and a copy on the volume. One start for each tag: Modal
    may start a function again when it moves it, and that would pay for the hours twice."""
    t0, mark = time.time(), Path(LONG) / f"started-{tag}"
    runs_vol.reload()
    if mark.exists():
        return dict(ok=False, why=f"{mark.name} exists: this run was started before")
    mark.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    runs_vol.commit()
    log, run = Path(WORK) / "log" / "long.log", Path(WORK) / "runs" / "v2-stability"
    trouble, done = Trouble(), threading.Event()

    def saver():
        while not done.wait(300):
            try:
                keep("long")
            except Exception as x:              # noqa: BLE001 (the log's copy must never stop the run)
                say(f"the logs were not copied: {x}")
    r = dict(ok=False)
    try:
        e = gpu_env(cache=f"{LONG}/mix-cache", reads=f"{LONG}/reads", workers=64)
        threading.Thread(target=saver, daemon=True).start()
        with Watch():
            cmd = [VENV, TRAIN, *long_recipe(steps, "--gpus", "8", "--workers", str(workers), "--log-every", "1", "--out", str(run),
                                             "--page-out", f"{WORK}/page")]
            rc, _ = sh(cmd, e, log, 210 * 60, watch=trouble)
        r.update(exit=rc, not_finite_steps=trouble.steps[:200], train_minutes=round((time.time() - t0) / 60, 1))
        if rc == 0 and (run / "final.pt").exists():
            rc, out = check_final(e, run, log, 64)
            r.update(ok=rc == 0, check=[x[10:] for x in out.splitlines() if "FINAL" in x])
            shutil.copy(run / "final.pt", f"{LONG}/final.pt")
        return r
    finally:
        done.set()
        r["gpu_hours"] = round((time.time() - t0) / 450, 2)
        say(json.dumps(r))
        keep("long")


# ---------------------------------------------------------------- the check before the launch
VERIFY = f"{RUNS}/v2-preflight/verify"
VAL = ("--val-every", "205")                   # validation at steps 0 and 205, with the recipe's own sizes


def launcher_pid(mark: str):
    """The torch.distributed.run process of the training that carries this mark (sh)."""
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and b"torch.distributed.run" in (d / "cmdline").read_bytes().split(b"\0") \
                    and mark.encode() in (d / "environ").read_bytes():
                return int(d.name)
        except OSError:
            pass


def verify_run(e: dict, cmd: list, gpus: int, at: dict, t0: float, budget_min: float, tag: str) -> dict:
    """a      from step 0 to at["stop"], with validation, saving at at["save"] on the way
    b      back to that save, and at at["term"] a SIGTERM to the launcher, as a machine that is taken away gives: a real stop with
           a save. Its first step must log what a's did; the later ones differ in the last digits, as two runs of one
           command do on a GPU
    ref    on from b's save to at["stop"] with --deterministic, saving at at["again"] on the way
    again  back to that save, to at["stop"]: every step must log what ref's did, and the last checkpoint must be ref's bit for bit
           on every GPU (compare_ckpts.py)"""
    import re
    logs, run = Path(WORK) / "log", Path(WORK) / "runs" / "v2-verify"
    ck, metrics = run / "ckpt", Path(WORK) / "page" / "runs" / "v2-verify" / "metrics.jsonl"
    r, left = dict(ok=False, set_up_minutes=round((time.time() - t0) / 60, 1)), lambda: budget_min * 60 - (time.time() - t0)
    cmd = [*cmd, "--gpus", str(gpus), "--log-every", "1", "--out", str(run), "--page-out", f"{WORK}/page", "--run-id", "v2-verify",
           "--ckpt-every-min", "100000", "--keep-ckpts", "2", "--stop-at", str(at["stop"])]
    exact = ["--deterministic", "--latent-check-frames", "0", "--val-every", "0"]
    keys = ("lr", "grad_norm", "grad_norm_backbone", "grad_norm_expert", "grad_norm_value", "grad_norm_video_parts", "advantage_std", "quality_mean")

    def phase(name, *extra, watch=None, env=()):
        t = time.time()
        rc, out = sh([*cmd, *extra], dict(e, **dict(env)), logs / f"verify-{name}.log", left(), watch=watch or Trouble(stall=1500))
        rows = {}
        for x in map(json.loads, open(metrics)) if metrics.exists() else ():
            if x.get("loss"):
                rows[x["step"]] = dict(x["loss"], step_s=x.get("step_s"), **{k: x.get(k) for k in keys})
        r[name] = dict(exit=rc, minutes=round((time.time() - t) / 60, 1), step=torch_step(ck / "sharded"),
                       resumed=re.findall(rf"resumed from step (\d+) \({gpus} GPUs\)", out),
                       guards=[x[10:210] for x in out.splitlines() if "the step is left out" in x or "could not be read" in x],
                       validations=[x[10:] for x in out.splitlines() if "held-out answers" in x])
        keep(tag)
        return rows

    def back_to(step):
        """The save before the last one becomes the last one."""
        (ck / "sharded").rename(run / "reference")
        (ck / f"sharded-step{step:07d}").rename(ck / "sharded")

    def against(x, y, lo, hi):
        """Steps lo to hi of two runs: which differ in any logged number, and the largest relative difference of a loss or norm."""
        num = lambda d: {k: v for k, v in d.items() if k != "step_s" and v is not None}
        odd = [s for s in range(lo, hi + 1) if s not in x or s not in y or num(x[s]) != num(y[s])]
        far = [abs(x[s][k] - y[s][k]) / max(abs(x[s][k]), 1e-3) for s in range(lo, hi + 1) if s in x and s in y for k in num(x[s]) if y[s].get(k) is not None]
        return dict(steps=[lo, hi], differ=odd, largest_relative=round(max(far), 6) if far else None)
    try:
        with Watch():
            a = phase("a", "--ckpt-at", str(at["save"]))
            if r["a"]["exit"] or r["a"]["step"] != at["stop"]:
                return r
            steps = sorted(v["step_s"] for s, v in a.items() if s > at["save"] - 19 and s != at["save"] + 1)      # not the save's own
            r["step_s"] = dict(steps=len(steps), mean=round(sum(steps) / len(steps), 3), median=steps[len(steps) // 2])
            back_to(at["save"])
            shutil.rmtree(run / "reference")
            trouble, sent = Trouble(stall=1500), {}

            def at_step(line):
                if line and not sent and f"] step {at['term']:6d} |" in line:
                    pid = launcher_pid("OPI_SH_MARK=")
                    if pid:
                        sent.update(at=time.time())
                        os.kill(pid, signal.SIGTERM)
                return trouble(line)
            b = phase("b", "--latent-check-frames", "0", "--val-every", "0", watch=at_step)
            stopped = r["b"]["step"]
            r["b"]["seconds_from_signal_to_end"] = round(time.time() - sent["at"], 1) if sent else None
            if not at["save"] < stopped < at["again"]:
                return r
            r["b_first_step_as_a"] = against(a, b, at["save"] + 1, at["save"] + 1)
            r["b_later_steps_as_a"] = against(a, b, at["save"] + 2, stopped)
            det = dict(CUBLAS_WORKSPACE_CONFIG=":4096:8", TORCHINDUCTOR_MAX_AUTOTUNE_GEMM="0")
            ref = phase("ref", *exact, "--ckpt-at", str(at["again"]), env=det)
            if r["ref"]["exit"] or r["ref"]["step"] != at["stop"]:
                return r
            r["ref_as_a"] = against(a, ref, stopped + 1, at["stop"])
            back_to(at["again"])
            again = phase("again", *exact, env=det)
        r["again_as_ref"] = against(ref, again, at["again"] + 1, at["stop"])
        r["example"] = dict(ref=ref.get(at["stop"]), again=again.get(at["stop"]))
        rc, out = sh([VENV, "stages/02-base-vla/compare_ckpts.py", "--a", str(run / "reference"), "--b", str(ck / "sharded"),
                      "--report", str(logs / "verify-ckpts.json")], e, logs / "verify-compare.log", min(left(), 12 * 60))
        r["checkpoint_same"] = rc == 0
        r["ok"] = (rc == 0 and r["again"]["exit"] == 0 and r["again"]["step"] == at["stop"] and not r["again_as_ref"]["differ"]
                   and not r["b_first_step_as_a"]["differ"])
        return r
    finally:
        r["gpu_hours"] = round((time.time() - t0) * gpus / 3600, 2)
        say(json.dumps(r))
        (logs / "verify.json").write_text(json.dumps(r, indent=1) + "\n")
        keep(tag)


@app.function(image=image, gpu="H100!:8", volumes=vols, cpu=64.0, memory=409600, ephemeral_disk=900 * 1024, timeout=90 * 60,
              retries=0, single_use_containers=True, max_containers=1)
def verify_remote(steps: int, at: dict, workers: int, tag: str) -> dict:
    """verify_run on the 4B recipe. One start for each tag, as long_remote."""
    t0, mark = time.time(), Path(VERIFY) / f"started-{tag}"
    runs_vol.reload()
    if mark.exists():
        return dict(ok=False, why=f"{mark.name} exists: this run was started before")
    mark.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    runs_vol.commit()
    e = gpu_env(cache=f"{VERIFY}/mix-cache", reads=f"{VERIFY}/reads", workers=64)
    return verify_run(e, [VENV, TRAIN, *long_recipe(steps, *VAL, "--workers", str(workers))], 8, at, t0, 80, "verify")


@app.function(image=image, gpu="L4:2", volumes=vols, cpu=16.0, memory=131072, ephemeral_disk=512 * 1024, timeout=60 * 60, retries=0,
              single_use_containers=True, max_containers=1)
def verify_tiny_remote() -> dict:
    """The rehearsal: the same steps with the tiny model on the full stores, read from the volume, on 2 x L4."""
    import re
    t0 = time.time()
    e = gpu_env(local=False, cache=f"{VERIFY}/mix-cache")
    version = int(re.search(r"^VERSION = (\d+)", Path(f"{REPO}/stages/02-base-vla/smoke_data.py").read_text(), re.M)[1])
    (Path(Gt.ROOT) / "smoke.json").write_text(json.dumps(dict(version=version, n_train_eps=24, n_val_eps=4, ep_len=16,
                                                              n_records=160, n_heldout=24, seed=0)))
    cmd = [VENV, TRAIN, *long_recipe(20, "--val-every", "7", "--workers", "6")]
    cmd[cmd.index("qwen3-4b")] = "qwen3"
    cmd += ["--smoke", "--device", "cuda", "--batch", "32", "--micro-batch", "16", "--video-encoder", "wan", "--val-samples", "64",
            "--val-batch", "32", "--gate-vqa", "32", "--gate-box", "32", "--latent-check-frames", "0"]
    return verify_run(e, cmd, 2, dict(save=8, term=10, again=13, stop=16), t0, 55, "verify-tiny")


def torch_step(folder: Path) -> int:
    """The step of a sharded checkpoint (this file's own Python has no torch)."""
    p = subprocess.run([VENV, "-c", "import sys, torch; print(torch.load(sys.argv[1], weights_only=False)['step'])",
                        str(folder / "meta.pt")], capture_output=True, text=True)
    return int(p.stdout) if p.returncode == 0 else -1


@app.function(image=image, volumes=vols, cpu=2.0, memory=4096, timeout=20 * 60, single_use_containers=True)
def verify_clean_remote() -> str:
    """Deletes the check's read pack (bytes of the stores); its logs and its mix cache stay."""
    shutil.rmtree(f"{VERIFY}/reads", ignore_errors=True)
    runs_vol.commit()
    return ", ".join(sorted(p.name for p in Path(VERIFY).iterdir()))


@app.function(image=image, volumes=vols, cpu=16.0, memory=131072, timeout=40 * 60, single_use_containers=True)
def recheck_remote() -> str:
    """The volume's copy of final.pt, from the start on another machine: the same digests, and into a new model."""
    e = Gt.view()
    runs_vol.reload()
    rc, out = sh([VENV, CHECK, "--final", f"{LONG}/final.pt", "--against", f"{LONG}/final-check.json", "--build", "--report",
                  f"{WORK}/log/final-recheck.json"], e, Path(WORK) / "log" / "recheck.log", 35 * 60)
    keep("long")
    return "\n".join(x for x in out.splitlines() if "FINAL" in x) + (f"\nexit {rc}\n{out[-3000:]}" if rc else "")


@app.function(image=image, gpu="H100!", volumes=vols, cpu=8.0, memory=131072, timeout=15 * 60, single_use_containers=True)
def serve_remote() -> str:
    """1 x H100: the serving benchmark on the 8-GPU run's final.pt."""
    e = Gt.view()
    try:
        return serve(e, f"{RUNS}/v2-preflight/eight/final.pt", 13)[1][-9000:]
    finally:
        keep("serve")


@app.local_entrypoint()
def cache():
    Gt.refuse_lost(os.environ)
    print(cache_remote.remote())


@app.local_entrypoint()
def probe(draws: int = 8000):
    Gt.refuse_lost(os.environ)
    print(probe_remote.remote(draws))


@app.local_entrypoint()
def pack(steps: int = 300):
    Gt.refuse_lost(os.environ)
    print(pack_remote.remote(steps))


@app.local_entrypoint()
def prepare(steps: int = 3800, parts: int = 24):
    Gt.refuse_lost(os.environ)
    n = list_remote.remote(steps, parts)
    for line in copy_remote.map(range(n), order_outputs=False):
        print(line, flush=True)
    print(f"prepared {n} parts", flush=True)


@app.local_entrypoint()
def long(tag: str, steps: int = 3800, workers: int = 4):
    Gt.refuse_lost(os.environ)
    r = long_remote.remote(steps, workers, tag)
    print(json.dumps(r, indent=1), flush=True)
    if r["ok"]:
        print(recheck_remote.remote(), flush=True)


@app.local_entrypoint()
def verify(tag: str, steps: int = 300, workers: int = 4, parts: int = 8, prepare: bool = True, gpus: bool = True):
    Gt.refuse_lost(os.environ)
    if prepare:
        n = list_remote.remote(steps, parts, VERIFY, VAL)
        for line in copy_remote.map(range(n), kwargs=dict(folder=VERIFY), order_outputs=False):
            print(line, flush=True)
        print(f"prepared {n} parts", flush=True)
    if gpus:
        print(json.dumps(verify_remote.remote(steps, dict(save=220, term=228, again=240, stop=250), workers, tag), indent=1), flush=True)


@app.local_entrypoint()
def verify_tiny():
    Gt.refuse_lost(os.environ)
    print(json.dumps(verify_tiny_remote.remote(), indent=1), flush=True)


@app.local_entrypoint()
def verify_clean():
    print(verify_clean_remote.remote())


@app.local_entrypoint()
def recheck():
    Gt.refuse_lost(os.environ)
    print(recheck_remote.remote())


@app.local_entrypoint()
def tiny(ema_device: str = "cpu", long_cache: bool = False):
    Gt.refuse_lost(os.environ)
    print(tiny_remote.remote(ema_device, f"{LONG}/mix-cache" if long_cache else CACHE))


@app.local_entrypoint()
def one(steps: int = 6, workers: int = 8, ema_device: str = "cpu", bench: bool = True):
    Gt.refuse_lost(os.environ)
    print(one_remote.remote(steps, workers, ema_device, bench))


@app.local_entrypoint()
def eight(steps: int = 300, stop_at: int = 250, workers: int = 4, budget_min: float = 50.0):
    Gt.refuse_lost(os.environ)
    print(eight_remote.remote(steps, stop_at, workers, budget_min))


@app.local_entrypoint()
def latency():
    Gt.refuse_lost(os.environ)
    print(serve_remote.remote())


@app.local_entrypoint()
def loader(workers: str = "24,48,96", batches: int = 60, local: bool = False, tokens: bool = False):
    Gt.refuse_lost(os.environ)
    print(loader_remote.remote(workers, batches, local, tokens))
