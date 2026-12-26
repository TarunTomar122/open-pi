"""Run v2's training on Modal, from the first step to final.pt: the launch command of V2.md, section 6b, in attempts of at most 24 hours,
Modal's limit for one call. The deployed app keeps itself going; no laptop has to stay on:

  MODAL_ENVIRONMENT=tarun modal deploy stages/02-base-vla/modal/v2_train.py
  MODAL_ENVIRONMENT=tarun modal run stages/02-base-vla/modal/v2_train.py::launch --init v2-train/s2a-qwen3-4b-1/final.pt    # a path in opi-runs
  MODAL_ENVIRONMENT=tarun modal run stages/02-base-vla/modal/v2_train.py::status        # who trains, the last checkpoint
  MODAL_ENVIRONMENT=tarun modal run stages/02-base-vla/modal/v2_train.py::halt          # save, stop, and start nothing more; launch goes on

launch --gpu B200 takes B200s, with an image of its own (torch for CUDA 13.0). --extra="<flags>" adds train.py flags, section 6c's for example.
All attempts of a run need the same number of GPUs, and launch must be given the same arguments each time: train.py refuses others.

How it works:
- *keeper* (a small CPU function) starts one attempt after another until <out>/final.pt is on the volume, and hands over to a new keeper
  before its own 24 hours are over. It goes by final.pt and never by an exit code: a stop at --max-hours exits with 0 too. Three attempts in
  a row without a new checkpoint end it, so an error that comes back does not burn GPU hours for ever.
- *An attempt* takes the run's lock (keep_running.Lock; one writer for <out>, and a dead one's lock falls after three minutes), copies the
  stores to the local disk, and starts train.py with --max-hours 23, less what the copying took: it saves, commits and ends before Modal
  would kill it.
- *Everything the run writes* is on the opi-runs volume, under v2-train/<run id>: ckpt/, weights/, final.pt, page/ (the run page) and log/. Modal
  commits the volume every few seconds and at the end, and so do we every five minutes and after the last save.
- *A preemption*: Modal interrupts the container, kills it 30 s later and starts the same call again on another machine. The interrupt goes on to
  torchrun as SIGTERM, but a save of 94 GB takes longer than 30 s, so expect to lose the steps since the last one (--ckpt-every-min 60).

"H100", not "H100!": Modal may then give a faster GPU, for the price of the H100. The stores are copied since the loader gets a third of the samples it needs
from the volume (V2_PREFLIGHT.md); that is about 2 TB [est], with the GPUs waiting. --data volume leaves the copy out, for a short test.
Not tried on Modal yet (26 December): before the launch, run a short one (--run-id drill --init none --steps 400 --extra="--ckpt-every-min 3"), stop
its container by hand after a save, and look whether the next attempt goes on from there.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = "/root/open-pi"
sys.path[:0] = [str(HERE), f"{REPO}/stages/02-base-vla/modal"]
import keep_running as K  # noqa: E402
import v2_gates as Gt  # noqa: E402
import v2_preflight as Pf  # noqa: E402

APP = "open-pi-v2-train"
HOME = f"{Pf.RUNS}/v2-train"                     # a run's folder is HOME/<run id>
RUN_ID, STEPS, GPUS, MAX_HOURS = "v2-qwen3-4b-1", 750_000, 8, 23.0
DAY = 24 * 3600                                  # Modal's limit for one call
DISK = 3 * 1024 * 1024                           # MiB of local disk, the most Modal gives: the stores are about 2 TB [est]
app = modal.App(APP)
runs_vol, vols = Pf.runs_vol, Pf.vols
table = modal.Dict.from_name("open-pi-v2-train", create_if_missing=True)      # the locks, the attempt under way, a wish to stop
secrets = [modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")]
image = Gt.image
# The cu126 build of the script's torch does not know the B200 (it needs CUDA 12.8 or later); cu130 has the same version (tried on one, 26 December).
image_b200 = Gt.make_image("https://download.pytorch.org/whl/cu130")


# ---------- the command ----------
def train_cmd(run_id: str, init: str, steps: int, gpus: int, max_hours: float, extra: str = "") -> list[str]:
    """The launch command (V2.md, section 6b), with everything it writes on the volume and an end before Modal's."""
    out = f"{HOME}/{run_id}"
    return [Gt.VENV, Gt.TRAIN, "--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--gpus", str(gpus), "--batch", "256", "--micro-batch", "32",
            "--steps", str(steps), "--run-id", run_id, "--init", init if init == "none" else f"{Pf.RUNS}/{init}", "--data-root", Gt.ROOT,
            "--v2-data", "v2_frames:source", "--wrist", "1", "--fast-dir", Pf.FAST,
            "--reasoning-parquet", f"{Gt.ROOT}/derived/reason/label-off/reasoning.parquet",
            "--eval-ema-device", "model", "--val-every", "5000", "--ckpt-every-min", "60", "--keep-ckpts", "2", "--source-losses", "50",
            *extra.split(), "--out", out, "--page-out", f"{out}/page", "--no-publish", "--max-hours", f"{max_hours:.2f}"]


def data_links(root: Path) -> list[Path]:
    """What the steps read: the stores, Bridge's pictures, the image-text records and the grounding pool. The rest is read at the start only."""
    links = [*(root / "datasets" / "v2").iterdir(), *(root / x for x in ("datasets/bridge_jpeg", "derived/imagetext", "derived/grounding"))]
    return sorted(p for p in links if p.is_symlink())


def problems(out: Path, init: str, cache: Path) -> list[str]:
    """What would stop an attempt on its first minutes, found on the keeper's CPU."""
    bad = []
    if K.saved(out) is None and init != "none" and not (Path(Pf.RUNS) / init).is_file():
        bad.append(f"no checkpoint yet, and no {init} in opi-runs to start from (--init: a 4B stage 2a's final.pt)")
    if not any(cache.glob("train-*.mix")):
        bad.append(f"no mix cache in {cache}: v2_preflight.py::cache makes it on a CPU in 6 minutes, the GPUs would wait for it")
    return bad


# ---------- one attempt ----------
def guarded(*a) -> dict:
    """An error comes back as a dict: raised, a TimeoutError of the attempt's would look to the keeper like an attempt that still runs."""
    try:
        return attempt(*a)
    except Exception as x:                         # noqa: BLE001
        traceback.print_exc()
        return dict(error=f"{type(x).__name__}: {str(x)[-1500:]}")


def attempt(run_id: str, init: str, steps: int, gpus: int, max_hours: float, data: str, extra: str) -> dict:
    t0, out = time.time(), Path(HOME) / run_id
    lock = K.Lock(table, run_id, modal.current_function_call_id())
    if not lock.acquire():
        K.say("refused: " + lock.why)
        return dict(refused=lock.why, holder=(lock.last()[1] or {}).get("call"))
    log = Path(Pf.WORK) / "log" / f"attempt-{lock.n:04d}.log"      # on the local disk: an append a line is no work for a volume

    def commit():
        if log.exists():
            (out / "log").mkdir(parents=True, exist_ok=True)
            shutil.copy(log, out / "log" / log.name)
        runs_vol.commit()
    try:
        runs_vol.reload()
        if K.finished(out, steps):
            return dict(exit=0, why="final.pt was there already")
        e = dict(Gt.view(), OPI_V2_MIX_CACHE=f"{Pf.WORK}/mix-cache", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        if Path(Pf.LAUNCH_CACHE).is_dir():
            shutil.copytree(Pf.LAUNCH_CACHE, e["OPI_V2_MIX_CACHE"], copy_function=shutil.copyfile, dirs_exist_ok=True)
        if data == "local":
            K.copy_local(data_links(Path(Gt.ROOT)), Path(Gt.ROOT), Path(Pf.WORK) / "disk")
        left = max(0.25, max_hours - (time.time() - t0) / 3600)      # Modal's 24 hours began with the call, not with train.py; 0 is no limit
        r = K.run(train_cmd(run_id, init, steps, gpus, left, extra), e, REPO, log, lock, halt=lambda: table.get(f"{run_id} halt", False), every=commit)
        return dict(r, final=K.finished(out, steps), hours=round((time.time() - t0) / 3600, 2), attempt=lock.n)
    finally:
        try:
            if not lock.lost.is_set():
                commit()
        finally:
            lock.release()                                    # last: from here on another attempt may write


gpu_kw = dict(volumes=vols, secrets=secrets, cpu=64.0, memory=409600, ephemeral_disk=DISK, timeout=DAY, retries=0, single_use_containers=True,
              max_containers=1)      # no retries: the keeper starts the next one, and Modal itself starts a preempted call again


@app.function(image=image, gpu=f"H100:{GPUS}", **gpu_kw)
def train_remote(*a) -> dict:
    return guarded(*a)


@app.function(image=image_b200, gpu=f"B200:{GPUS}", **gpu_kw)
def train_b200(*a) -> dict:
    return guarded(*a)


# ---------- attempt after attempt ----------
def wait(call: str, seconds: float = 60.0) -> dict | None:
    """What this call gave back; None while it runs (or waits for its GPUs); dict(error=...) when it failed or Modal ended it."""
    from modal.exception import FunctionTimeoutError
    try:
        return modal.FunctionCall.from_id(call).get(timeout=seconds)
    except FunctionTimeoutError as x:              # Modal's 24 hours, not our 60 seconds: it is over
        return dict(error=f"FunctionTimeoutError: {x}")
    except TimeoutError:
        return None
    except Exception as x:                         # noqa: BLE001 (whatever the attempt died of)
        return dict(error=f"{type(x).__name__}: {str(x)[-1500:]}")


@app.function(image=image, volumes=vols, cpu=0.25, memory=1024, timeout=DAY, retries=3, single_use_containers=True)
def keeper(run_id: str, init: str, steps: int, gpu: str, gpus: int, max_hours: float, data: str, extra: str) -> dict:
    t0, out, args = time.time(), Path(HOME) / run_id, (run_id, init, steps, gpu, gpus, max_hours, data, extra)
    lock = K.Lock(table, f"{run_id} keeper", modal.current_function_call_id())
    if not lock.acquire():
        K.say("refused: " + lock.why)
        return dict(done=False, why=lock.why)

    def fresh(f, *x):                              # as the attempts left it: this container opens no file on the volume for longer
        def g():
            runs_vol.reload()
            return f(out, *x)
        return g
    try:
        runs_vol.reload()
        bad = [] if K.finished(out, steps) else problems(out, init, Path(Pf.LAUNCH_CACHE))
        if bad:
            return dict(done=False, why="; ".join(bad))
        f = (train_b200 if gpu.startswith("B200") else train_remote).with_options(gpu=f"{gpu}:{gpus}")
        r = K.respawn(lambda: f.spawn(run_id, init, steps, gpus, max_hours, data, extra).object_id, wait, fresh(K.finished, steps), fresh(K.saved),
                      call=table.get(f"{run_id} call"), note=lambda c: table.put(f"{run_id} call", c), halt=lambda: table.get(f"{run_id} halt", False),
                      until=t0 + 23.5 * 3600)
    finally:
        lock.release()
    if r["hand_over"]:
        keeper.spawn(*args)
    K.say(json.dumps(r))
    return r


# ---------- by hand ----------
@app.local_entrypoint()
def launch(init: str = "", run_id: str = RUN_ID, steps: int = STEPS, gpu: str = "H100", gpus: int = GPUS, max_hours: float = MAX_HOURS,
           data: str = "local", extra: str = ""):
    """Starts the deployed app's keeper, which starts or resumes the run. A second launch of the same run is refused."""
    if data not in ("local", "volume"):
        raise SystemExit("--data: local or volume")
    if not 0 < max_hours <= 23.5:
        raise SystemExit("--max-hours: up to 23.5, since Modal ends the call at 24 and the last validation, the save and the commit come after it")
    if not init:
        raise SystemExit("--init: the 4B stage 2a's final.pt, as a path in the opi-runs volume, or none (random weights, a test)")
    e = K.Lock(table, f"{run_id} keeper", None).last()[1]
    if K.Lock(table, run_id, None).alive(e):
        raise SystemExit(f"{run_id} has a keeper already ({e['call']}). To change something: halt, wait for the save, launch again")
    table.put(f"{run_id} halt", False)
    call = modal.Function.from_name(APP, "keeper").spawn(run_id, init, steps, gpu, gpus, max_hours, data, extra)
    print(f"{run_id}: keeper {call.object_id} started; the logs: modal app logs {APP}")


@app.local_entrypoint()
def halt(run_id: str = RUN_ID):
    """The attempt under way saves and ends, and no other one starts. launch goes on from there."""
    table.put(f"{run_id} halt", True)
    print(f"{run_id}: asked to stop. It takes the rest of a step, or of a validation, then the save: see status")


@app.local_entrypoint()
def status(run_id: str = RUN_ID):
    for name in (f"{run_id} keeper", run_id):
        lock = K.Lock(table, name, None)
        n, e = lock.last()
        print(f"{name}: " + ("never started" if e is None else f"number {n} ({e['call']}), " + (
            f"alive, last sign of life {time.time() - e['beat']:.0f} s ago" if lock.alive(e) else "ended" if e["done"] else "dead")))
    print("asked to stop: " + ("yes" if table.get(f"{run_id} halt", False) else "no"))
    for d in ("", "/ckpt/sharded", "/weights"):
        try:
            for f in runs_vol.iterdir(f"v2-train/{run_id}{d}", recursive=False):
                print(f"  {f.path}  {f.size / 1e9:.1f} GB  {time.strftime('%d %b %H:%M', time.localtime(f.mtime))}")
        except Exception as x:                     # noqa: BLE001 (nothing there yet)
            print(f"  v2-train/{run_id}{d}: {type(x).__name__}")
