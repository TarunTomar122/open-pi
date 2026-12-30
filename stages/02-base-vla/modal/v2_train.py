"""Run v2's training on Modal, from the first step to final.pt: the launch command of V2.md, section 6b, in attempts of at most 24 hours,
Modal's limit for one call. The deployed app keeps itself going; no laptop has to stay on:

  MODAL_ENVIRONMENT=tarun modal deploy stages/02-base-vla/modal/v2_train.py
  MODAL_ENVIRONMENT=tarun modal run stages/02-base-vla/modal/v2_train.py::launch --init v2-train/s2a-qwen3-4b-1/final.pt    # a path in opi-runs
  MODAL_ENVIRONMENT=tarun modal run stages/02-base-vla/modal/v2_train.py::status        # who trains, the last checkpoint
  MODAL_ENVIRONMENT=tarun modal run stages/02-base-vla/modal/v2_train.py::halt          # save, stop, and start nothing more; launch goes on

launch --gpu B200 takes B200s, with an image of its own (torch for CUDA 13.0). --extra="<flags>" adds train.py flags, section 6c's for example.
launch keeps its arguments and refuses other ones for the same run: a typing error would copy the data to 8 GPUs before train.py refuses it.
--change takes them all the same (B200s for the rest of the run, a flag in --extra); train.py still checks what its checkpoint allows.

How it works:
- *keeper* (a small CPU function) starts one attempt after another until <out>/final.pt is on the volume, and hands over to a new keeper
  before its own 24 hours are over. It goes by final.pt and never by an exit code: a stop at --max-hours exits with 0 too. So that an error that
  comes back does not burn GPU hours for ever, three attempts in a row that bring the checkpoint to no higher step end it, and so do 60 in all (a
  run needs about 26; a shorter --max-hours allows more, and --max-attempts sets the number). It ends at once when train.py refuses the command. A
  new launch counts from nothing again. While Modal cannot be reached, it asks again. Before its first attempt it works out the names of the two
  mix caches that this very command will look for (mix_names), and starts nothing when one is not there: 8 GPUs would build it.
- *An attempt* takes the run's lock (keep_running.Lock; one writer for <out>, and a dead one's lock falls after 45 seconds once Modal
  says that its call has ended, as after `modal app stop`, and after three minutes in any case), copies the
  stores to the local disk, and starts train.py with --max-hours 23, less what the copying took: it saves, commits and ends before Modal
  would kill it.
- *Everything the run writes* is on the opi-runs volume, under v2-train/<run id>: ckpt/, weights/, final.pt, page/ (the run page) and log/. Modal
  commits the volume every few seconds and at the end, and so do we every five minutes and after the last save.
- *A preemption*: Modal interrupts the container, kills it 30 s later and starts the same call again on another machine. The interrupt goes on to
  torchrun as SIGTERM, but a save of 94 GB takes longer than 30 s, so expect to lose the steps since the last one (--ckpt-every-min 60).

"H100!", with the "!": the very card of the rehearsal (80 GB). Without it Modal may give the next one up, whose speed and
memory nobody has measured. The stores are copied since the loader gets a third of the samples it needs
from the volume (V2_PREFLIGHT.md); that is about 2 TB [est], with the GPUs waiting. --data volume leaves the copy out, for a short test.
--data <folder>/reads, a folder of opi-runs with the read packs of a short run (v2_stage_reads.py list and copy), puts only those reads in memory:
105 GB for 3,000 steps in 2 minutes (27 December). A long run reads more than a machine holds, so it keeps --data local.
The 4B rehearsal of 27 December went through a stop by hand, a resume and an end at the time limit. After a change to this file, run a short one
(--run-id drill --init none --steps 400 --extra="--ckpt-every-min 3"), stop its container by hand after a save, and look whether the next attempt
goes on from there.
"""
from __future__ import annotations

import json
import os
import math
import re
import shutil
import subprocess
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
RUN_ID, STEPS, GPU, GPUS, MAX_HOURS = "v2-qwen3-4b-1", 750_000, "H100!", 8, 23.0
ARGS = ("init", "steps", "gpu", "gpus", "max_hours", "data", "extra")      # of launch, and in this order of keeper after the run's name
MORE = ("--allow-more-steps", "--allow-resume-changes")      # what train.py wants for a resume with a larger --steps
# What the 4B rehearsal of 27 December settled (V2.md, section 6b). The next step's batches and video latents are made while a step runs, and the last 4
# LM layers and the action expert keep their activations. 4 is what auto chose there; pinned, since auto falls to 0 when --video-encode-chunk is over 10.
# No validation at step 0: it took 11 minutes of 8 GPUs.
# The systems probe of 28 December (8 x H100): SigLIP compiled too, 2.2% a step; saves in a thread, about 165 s fewer a save and the same files.
FASTER = ("--device-prefetch", "1", "--lm-checkpoint-skip", "4", "--val-at-start", "0", "--varlen-lm", "1", "--two-backward", "1",
          "--fuse-vision", "1", "--async-save", "1")
AHEAD = ("--wan-prefetch", "1")                  # only beside --device-prefetch 1, and with video targets that come as frames
KEEP_EXPERT = "--no-expert-checkpointing"        # only beside --two-backward 1: with one backward pass it does not fit beside kept LM layers on 80 GB
# The image-text batches (--text-every cannot change once the run has begun) and the four noise draws of an action chunk, as decided on 28 December
LEARN = ("--text-weight", "0.4", "--text-every", "4", "--flow-draws", "4", "--tau-strata", "1")
# Decided on 30 December: the reasoning loss is divided by a fixed number of written tokens. 390 is what a whole step of 256 (all GPUs together) writes on
# average with the launch mix, counted on its mix cache with the Qwen3-4B tokenizer (V2.md, section 6b). Another batch or mix needs another number.
REASON_DENOM = ("--reason-denom", "390")
# Decided on 28 December: four older two-arm stores (21.3% of the draws) keep the wrist pictures that hold both views (V2.md, section 5e). Without
# this train.py refuses to start. It is no part of the mix cache's name (mix_cache.ARGS).
STITCHED = "--allow-stitched-wrists"
QUALITY_START = 750_001                          # train.py's own with --recipe v2: the quality token comes on at this step
OURS = ("--steps", "--gpus", "--init", "--run-id", "--out", "--page-out", "--max-hours")      # train.py flags that the launcher sets and goes by
DAY = 24 * 3600                                  # Modal's limit for one call
SHM, SHM_LEFT = "/dev/shm", 150 << 30            # memory as a disk, and what of it stays free for the data workers
DISK = 3 * 1024 * 1024                           # MiB of local disk, the most Modal gives: the stores are about 2 TB [est]
app = modal.App(APP)
runs_vol, vols = Pf.runs_vol, Pf.vols
table = modal.Dict.from_name("open-pi-v2-train", create_if_missing=True)      # the locks, the attempt under way, a wish to stop, launch's
#                                                arguments and the count of the attempts; Modal drops an entry that nobody touched for 7 days
secrets = [modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")]
image = Gt.image
# The cu126 build of the script's torch does not know the B200 (it needs CUDA 12.8 or later); cu130 has the same version (tried on one, 26 December).
image_b200 = Gt.make_image("https://download.pytorch.org/whl/cu130")


# ---------- the command ----------
def train_cmd(run_id: str, init: str, steps: int, gpus: int, max_hours: float, extra: str = "") -> list[str]:
    """The launch command (V2.md, section 6b), with everything it writes on the volume and an end before Modal's.
    --extra comes after our flags, so it can turn one off. --two-backward 0 there takes KEEP_EXPERT away too, --device-prefetch 0 AHEAD, and
    --reasoning 0 REASON_DENOM."""
    out, flags = f"{HOME}/{run_id}", given(extra)
    return [Gt.VENV, Gt.TRAIN, "--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--gpus", str(gpus), "--batch", "256", "--micro-batch", "32",
            "--steps", str(steps), "--run-id", run_id, "--init", init if init == "none" else f"{Pf.RUNS}/{init}", "--data-root", Gt.ROOT,
            "--v2-data", "v2_frames:source", "--wrist", "1", STITCHED, "--fast-dir", Pf.FAST,
            "--reasoning-parquet", f"{Gt.ROOT}/derived/reason/label-off/reasoning.parquet",
            "--eval-ema-device", "model", "--val-every", "5000", "--ckpt-every-min", "60", "--keep-ckpts", "2", "--source-losses", "50",
            *LEARN, *(REASON_DENOM if is_on(flags, "--reasoning") else ()), *FASTER, *(AHEAD if ahead(flags) else ()), *(("--parallel-val", "1") if gpus > 1 else ()),      # train.py refuses that one on a single GPU
            *((KEEP_EXPERT,) if is_on(flags, "--two-backward") else ()),
            *extra.split(), "--out", out, "--page-out", f"{out}/page", "--no-publish", "--max-hours", f"{max_hours:.2f}"]


def given(extra: str) -> dict[str, str]:
    """The flags in --extra with their values, the last one of each as in train.py, and by their full names: train.py also takes the beginning of one."""
    here = HERE.parent / "train.py"
    known = set(re.findall(r'add_argument\("(--[\w-]+)"', (here if here.exists() else Path(REPO) / Gt.TRAIN).read_text()))
    out, flag = {}, ""
    for w in extra.split():
        if w.startswith("--"):
            flag, _, value = w.partition("=")
            like = [k for k in known if k.startswith(flag)]
            flag = like[0] if flag not in known and len(like) == 1 else flag
            out[flag] = value
        elif flag:
            out[flag] = f"{out[flag]} {w}".strip()
    return out


def is_on(flags: dict[str, str], name: str) -> bool:
    """Whether a 0/1 flag that the launch sets to 1 is still on after --extra."""
    return int(flags.get(name, "1")) != 0


def ahead(flags: dict[str, str]) -> bool:
    """Whether AHEAD has something to encode, and a thread to do it: train.py refuses it otherwise."""
    return (is_on(flags, "--device-prefetch") and is_on(flags, "--video-all") and "--no-video" not in flags
            and flags.get("--v2-data", "") != "bridge")


def quality_start(flags: dict[str, str]) -> int:
    return int(flags.get("--quality-start", QUALITY_START))


def bad_extra(extra: str, steps: int = STEPS) -> list[str]:
    """What --extra may not hold: --stop-at, with which every attempt would train one step and end well, what the launcher sets itself, and what
    train.py refuses beside the launch's flags: it would say so on the 8 GPUs, after the copy of the data."""
    words = [w.split("=")[0] for w in extra.split() if w.startswith("--")]
    bad = [f"--extra may not hold {w} ({f}: " + ("every attempt would end there)" if f == "--stop-at" else "the launcher sets it)")
           for w in words for f in ("--stop-at", *OURS) if len(w) > 3 and f.startswith(w)][:3]
    if bad:
        return bad
    try:
        flags = given(extra)
        two, wan = is_on(flags, "--two-backward"), int(flags.get("--wan-prefetch", "0"))
        if KEEP_EXPERT in flags and not two:
            bad.append(f"--extra may not hold {KEEP_EXPERT} with --two-backward 0 (the two sides' activations do not fit together)")
        if wan and not ahead(flags):
            bad.append("--wan-prefetch 1 needs --device-prefetch 1 and video targets that come as frames")
        if not is_on(flags, "--pack") and (two or is_on(flags, "--varlen-lm")):
            bad.append("--pack 0 needs --two-backward 0 and --varlen-lm 0 beside it")
        if "--text-ratio" in flags:
            bad.append("--text-ratio sets --text-every, and the launch gives that one: use --text-every")
        if two and is_on(flags, "--quality"):
            if flags.get("--fail-policy") == "low_q":
                bad.append("--fail-policy low_q needs --two-backward 0 beside it")
            if quality_start(flags) < steps:
                bad.append(f"--two-backward 1 needs the quality token off all run, and it comes on at step {quality_start(flags):,} of {steps:,}: add "
                           f"--quality-start {steps} (with --allow-resume-changes, if the run has a checkpoint), or --two-backward 0")
    except ValueError as x:
        bad.append(f"--extra holds a value that is no number: {x}")
    return bad


def other_args(was: dict | None, now: dict) -> list[str]:
    """How launch's arguments differ from those the run was launched with."""
    return [f"--{k.replace('_', '-')} was {was.get(k)!r}, now {now[k]!r}" for k in ARGS if was.get(k) != now[k]] if was else []


def attempts_needed(steps: int, max_hours: float) -> int:
    """About how many attempts a run without trouble takes: 750,000 steps are 24 days with validations and saves (V2.md, section 6b), and an
    attempt trains for --max-hours less about 45 minutes for the copy and the start [est], and for a quarter of an hour at the least (attempt)."""
    return math.ceil(steps * (24 * 24 / 750_000) / max(0.25, max_hours - 0.75))


def most_attempts(steps: int, max_hours: float) -> int:
    """The attempts a launch allows by itself: twice what the run needs, and never fewer than 60."""
    return max(K.MOST, 2 * attempts_needed(steps, max_hours))


def keep_cache(local: Path, at: Path):
    """A mix cache that this attempt had to build (the loader's code or the data changed since the one on the volume) goes to the volume, for the
    next attempts: 6 minutes of 8 GPUs each time."""
    for f in local.glob("*.mix"):
        if not (at / f.name).exists():
            at.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, at / f"{f.name}.tmp")
            (at / f"{f.name}.tmp").replace(at / f.name)
            K.say(f"kept the new mix cache {f.name}")


def data_links(root: Path) -> list[Path]:
    """What the steps read: the stores, Bridge's pictures, the image-text records and the grounding pool. The rest is read at the start only."""
    links = [*(root / "datasets" / "v2").iterdir(), *(root / x for x in ("datasets/bridge_jpeg", "derived/imagetext", "derived/grounding"))]
    return sorted(p for p in links if p.is_symlink())


# For the training's own Python, whose versions of numpy and pyarrow are part of the names. The arguments go through train.py's parser and the
# rest is what mix_cache.cached does with them, so the names are those that the attempt will look for.
MIX_NAMES = """
import json, sys
import train, mix_cache, v2_frames
a = train.parse_args(sys.argv[1:])
splits = ("train", "val") if a.v2_data == "v2_frames:source" else ()
print("MIXES", json.dumps([mix_cache.fingerprint(s, a, v2_frames.store_root(a), [a.reasoning_parquet]) + ".mix" for s in splits]))
"""


def mix_names(cmd: list[str]) -> list[str]:
    """The file names of the training and the validation mix cache that this train.py command reads in an attempt; none for a command without the
    v2 loader. It looks at the stores' files but builds nothing."""
    p = subprocess.run([Gt.VENV, "-c", MIX_NAMES, *cmd[2:]], cwd=REPO, env=Gt.view(), capture_output=True, text=True)
    if p.returncode == 2:                          # the parser's own exit code
        raise ValueError("train.py does not take the command: " + p.stderr.strip().splitlines()[-1])
    got = [x for x in p.stdout.splitlines() if x.startswith("MIXES ")]
    if p.returncode or not got:                    # an error, so that Modal starts the keeper again
        raise RuntimeError(f"the names of the mix caches could not be worked out (exit {p.returncode}): {(p.stderr or p.stdout)[-1500:]}")
    return json.loads(got[-1].split(" ", 1)[1])


def problems(out: Path, init: str, cache: Path, mixes: list[str]) -> list[str]:
    """What would stop an attempt on its first minutes, or let its GPUs wait, found on the keeper's CPU. mixes: the caches it needs (mix_names)."""
    bad = []
    if K.saved(out) < 0 and init != "none" and not (Path(Pf.RUNS) / init).is_file():
        bad.append(f"no checkpoint yet, and no {init} in opi-runs to start from (--init: a 4B stage 2a's final.pt)")
    gone = [n for n in mixes if not (cache / n).is_file()]
    if gone:
        bad.append(f"no mix cache for this launch in {cache}: expected {', '.join(mixes)}; missing {', '.join(gone)}; found "
                   f"{', '.join(sorted(p.name for p in cache.glob('*.mix'))) or 'none'}. The names hold the loader's code, its settings and the data's "
                   "files, so one of those changed since the cache was made. v2_preflight.py::cache makes it on a CPU in about 25 minutes; here the "
                   "GPUs would wait for it")
    return bad


def plant_pack(e: dict, folder: Path, threads: int = 96):
    """A short run's own reads (v2_stage_reads.py list and copy) in place of the stores. The packs are copied whole first, with many threads:
    planting straight from the volume reads a store file's part of a pack with one thread. All of it goes into memory if there is room: 5.4
    million small writes went to the container's disk at 95 MB/s on 27 December (19 minutes of 8 GPUs, and then the time limit), to /dev/shm in
    2. A read that is not in the pack gives zeros, which are no picture, so the run cannot train on a wrong one."""
    t0, work = time.time(), Path(Pf.WORK)
    size = K.pack_bytes(folder)
    if not size:
        raise RuntimeError(f"no read packs in {folder}")
    at = work / "pack"
    if shutil.disk_usage(SHM).free > 2.2 * size + SHM_LEFT:      # the pack and the files made of it, beside what the loaders share
        at = Path(SHM) / "pack"
        (Path(SHM) / "disk").mkdir(exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        (work / "disk").symlink_to(Path(SHM) / "disk")            # where Pf.plant puts the files
    K.copy_pack(folder, at, threads)
    K.say(f"copied {size / 1e9:.1f} GB of read packs to {at} in {time.time() - t0:.0f} s")
    rc, out = Pf.plant(e, work / "log" / "plant.log", str(at), min(64, os.cpu_count() or 32))
    if rc:
        raise RuntimeError(f"planting the read packs failed: {out[-1500:]}")
    shutil.rmtree(at)
    K.say(f"the reads are in place after {time.time() - t0:.0f} s")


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
    halt = lambda: table.get(f"{run_id} halt", False)
    lock = K.Lock(table, run_id, modal.current_function_call_id(), ended=ended)
    if not lock.acquire():
        K.say("not this one: " + lock.why)
        return dict(busy=lock.why, holder=(lock.last()[1] or {}).get("call"))
    log = Path(Pf.WORK) / "log" / f"attempt-{lock.n:04d}.log"      # on the local disk: an append a line is no work for a volume
    mixes = Path(Pf.WORK) / "mix-cache"

    def commit():
        if log.exists():
            (out / "log").mkdir(parents=True, exist_ok=True)
            shutil.copy(log, out / "log" / log.name)
        try:
            keep_cache(mixes, Path(Pf.LAUNCH_CACHE))
        except OSError as x:                       # the next attempt builds it again
            K.say(f"the mix cache was not kept: {x}")
        runs_vol.commit()
    try:
        runs_vol.reload()
        if K.finished(out, steps):
            return dict(exit=0, why="final.pt was there already")
        if K.wanted(halt):
            raise K.Halted("asked to stop before the start")
        e = dict(Gt.view(), OPI_V2_MIX_CACHE=str(mixes), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TORCH_ELASTIC_SHUTDOWN_TIMEOUT=str(K.SAVE))
        if Path(Pf.LAUNCH_CACHE).is_dir():
            shutil.copytree(Pf.LAUNCH_CACHE, mixes, copy_function=shutil.copyfile, dirs_exist_ok=True)
        if data == "local":
            K.copy_local(data_links(Path(Gt.ROOT)), Path(Gt.ROOT), Path(Pf.WORK) / "disk", halt=halt)
        elif data != "volume":                     # a folder of opi-runs with a short run's own reads
            plant_pack(e, Path(Pf.RUNS) / data)
        if K.wanted(halt):
            raise K.Halted("asked to stop before the training")
        left = max(0.25, max_hours - (time.time() - t0) / 3600)      # Modal's 24 hours began with the call, not with train.py; 0 is no limit
        r = K.run(train_cmd(run_id, init, steps, gpus, left, extra), e, REPO, log, lock, halt=halt, every=commit)
        return dict(r, final=K.finished(out, steps), hours=round((time.time() - t0) / 3600, 2), attempt=lock.n)
    except K.Halted as x:
        K.say(str(x))
        return dict(exit=None, why=str(x), attempt=lock.n)
    finally:
        try:
            if not lock.lost.is_set():
                commit()
        finally:
            lock.release()                                    # last: from here on another attempt may write


gpu_kw = dict(volumes=vols, secrets=secrets, cpu=64.0, memory=409600, ephemeral_disk=DISK, timeout=DAY, retries=0, single_use_containers=True,
              max_containers=1)      # no retries: the keeper starts the next one, and Modal itself starts a preempted call again


@app.function(image=image, gpu=f"{GPU}:{GPUS}", **gpu_kw)
def train_remote(*a) -> dict:
    return guarded(*a)


@app.function(image=image_b200, gpu=f"B200:{GPUS}", **gpu_kw)
def train_b200(*a) -> dict:
    return guarded(*a)


# ---------- attempt after attempt ----------
def wait(call: str, seconds: float = 60.0) -> dict | None:
    """What this call gave back; None while it runs (or waits for its GPUs), or while Modal cannot be asked; dict(error=...) when it failed or
    Modal ended it."""
    from modal.exception import FunctionTimeoutError
    try:
        return modal.FunctionCall.from_id(call).get(timeout=seconds)
    except FunctionTimeoutError as x:              # Modal's 24 hours, not our 60 seconds: it is over
        return dict(error=f"FunctionTimeoutError: {x}")
    except TimeoutError:
        return None
    except Exception as x:                         # noqa: BLE001
        if K.away(x):                              # of the question, not of the call: what an attempt raises comes back as a dict (guarded)
            K.say(f"could not ask about {call}, so it counts as running: {type(x).__name__}: {x}")
            time.sleep(seconds)
            return None
        return dict(error=f"{type(x).__name__}: {str(x)[-1500:]}")


# What Modal raises for a call that is over without a result (modal 1.7.0; RemoteError with no text after `modal app stop`, 27 December).
OVER = {"FunctionTimeoutError", "OutputExpiredError", "RemoteError", "InternalFailure"}


def ended(call: str) -> bool:
    """Whether Modal says that this call is over: it gave something back, failed, or was cancelled. No while it runs or waits for a machine (a
    preempted call does, it starts again), and no for any answer that does not say so: a network fault, a missing right, an unknown id. The lock's
    time rule decides then."""
    try:
        modal.FunctionCall.from_id(call).get(timeout=0)
        return True
    except Exception as x:                         # noqa: BLE001
        return bool(OVER & {c.__name__ for c in type(x).__mro__})


@app.function(image=image, volumes=vols, cpu=0.25, memory=1024, timeout=DAY, retries=3, single_use_containers=True)
def keeper(run_id: str, init: str, steps: int, gpu: str, gpus: int, max_hours: float, data: str, extra: str, most: int = 0) -> dict:
    t0, out, args = time.time(), Path(HOME) / run_id, (run_id, init, steps, gpu, gpus, max_hours, data, extra, most)
    key = lambda what: f"{run_id} {what}"
    ask = lambda f, *x: K.patient(f, *x, until=t0 + 23.8 * 3600)      # Modal starts a keeper again only three times
    lock = K.Lock(table, f"{run_id} keeper", modal.current_function_call_id(), ended=ended)
    if not ask(lock.acquire):
        K.say("refused: " + lock.why)
        return dict(done=False, why=lock.why)

    def fresh(f, *x):                              # as the attempts left it: this container opens no file on the volume for longer
        def g():
            runs_vol.reload()
            return f(out, *x)
        return g
    try:
        bad, call = [], ask(table.get, key("call"))
        if not ask(fresh(K.finished, steps)):
            # with an attempt under way (this keeper took over from another) the caches were checked before it began
            try:
                mixes = [] if call and not ended(call) else mix_names(train_cmd(run_id, init, steps, gpus, max_hours, extra))
                bad = ask(problems, out, init, Path(Pf.LAUNCH_CACHE), mixes)
            except ValueError as x:
                bad = [str(x)]
        if bad:
            K.say("refused: " + "; ".join(bad))
            return dict(done=False, why="; ".join(bad))
        ask(table.put, key("args"), dict(zip(ARGS, args[1:])))      # launch wrote them; once a day here, so that Modal does not drop them
        f = (train_b200 if gpu.startswith("B200") else train_remote).with_options(gpu=f"{gpu}:{gpus}")
        r = K.respawn(lambda: f.spawn(run_id, init, steps, gpus, max_hours, data, extra).object_id, wait, fresh(K.finished, steps), fresh(K.saved),
                      call=ask(table.get, key("call")), note=lambda c: table.put(key("call"), c), halt=lambda: table.get(key("halt"), False),
                      holder=K.Lock(table, run_id, None, ended=ended).holder, tally=ask(table.get, key("tally")), keep=lambda t: table.put(key("tally"), t),
                      most=most or most_attempts(steps, max_hours), until=t0 + 23.5 * 3600)
    finally:
        ask(lock.release)
    if r["hand_over"]:
        ask(keeper.spawn, *args)                   # twice does no harm: the second one finds the lock taken
    K.say(json.dumps(r))
    return r


# ---------- by hand ----------
@app.local_entrypoint()
def launch(init: str = "", run_id: str = RUN_ID, steps: int = STEPS, gpu: str = GPU, gpus: int = GPUS, max_hours: float = MAX_HOURS,
           data: str = "local", extra: str = "", change: bool = False, max_attempts: int = 0):
    """Starts the deployed app's keeper, which starts or resumes the run. Refused: a second launch while a keeper lives, and arguments other than
    the run's first ones (--change takes them). max_attempts: the most attempts of this launch; 0 = by --steps and --max-hours (most_attempts).
    Refused too: a loader option set in this shell alone, which the run would not get."""
    Gt.refuse_lost(os.environ)
    if data not in ("local", "volume") and not data.strip("/").endswith("/reads"):
        raise SystemExit("--data: local, volume, or a folder of read packs in opi-runs (<name>/reads)")
    if not 0 < max_hours <= 23.5:
        raise SystemExit("--max-hours: up to 23.5, since Modal ends the call at 24 and the last validation, the save and the commit come after it")
    if not init:
        raise SystemExit("--init: the 4B stage 2a's final.pt, as a path in the opi-runs volume, or none (random weights, a test)")
    if max_attempts < 0:
        raise SystemExit("--max-attempts: the most attempts of this launch, or 0 to go by --steps and --max-hours")
    if bad_extra(extra, steps):
        raise SystemExit("; ".join(bad_extra(extra, steps)))
    lock = K.Lock(table, f"{run_id} keeper", None, ended=ended)
    e = lock.last()[1]
    if lock.alive(e):
        raise SystemExit(f"{run_id} has a keeper already ({e['call']}). To change something: halt, wait for the save, launch again")
    now = dict(zip(ARGS, (init, steps, gpu, gpus, max_hours, data, extra)))
    was = table.get(f"{run_id} args")
    other = other_args(was, now)
    if other and not change:
        raise SystemExit(f"{run_id} was launched with other arguments: {'; '.join(other)}. Give the same ones, or --change if the new ones are meant "
                         "(right when nothing was trained yet)")
    if was and steps > was["steps"]:
        # --allow-more-steps lets nothing but the steps through, and a later --quality-start is another setting
        same = quality_start(given(was["extra"])) == quality_start(given(extra))
        if not set(MORE if same else MORE[1:]) & set(extra.split()):
            kept = " ".join(w for w in extra.split() if w not in MORE)
            raise SystemExit(f"--steps goes from {was['steps']:,} to {steps:,}. Without {MORE[0] if same else MORE[1]} train.py refuses to resume with that, "
                             f'and only after the copy of the data. Add it: --change --extra="{f"{kept} {MORE[0] if same else MORE[1]}".strip()}"')
    most, need = max_attempts or most_attempts(steps, max_hours), attempts_needed(steps, max_hours)
    table.put(f"{run_id} args", now)
    table.put(f"{run_id} tally", None)             # the attempts are counted from this launch
    table.put(f"{run_id} halt", False)
    call = modal.Function.from_name(APP, "keeper").spawn(run_id, init, steps, gpu, gpus, max_hours, data, extra, most)
    print(f"{run_id}: keeper {call.object_id} started; the logs: modal app logs {APP}")
    print(f"at most {most} attempts; {steps:,} steps from the start need about {need} of {max_hours:g} hours each [est]"
          + (". WARNING that is more than the most, so a new launch may be needed on the way" if need > most else ""))


@app.local_entrypoint()
def halt(run_id: str = RUN_ID):
    """The attempt under way saves and ends, and no other one starts. launch goes on from there. Never refused for what the shell holds."""
    table.put(f"{run_id} halt", True)
    print(f"{run_id}: asked to stop. It takes the rest of a step, or of a validation, then the save: see status")


@app.local_entrypoint()
def status(run_id: str = RUN_ID):
    if Gt.lost(os.environ):
        print(f"WARNING {Gt.lost(os.environ)}: set in this shell alone. The run does not have it, and launch stops until it is unset or in LOADER")
    for name in (f"{run_id} keeper", run_id):
        lock = K.Lock(table, name, None, ended=ended)
        n, e = lock.last()
        print(f"{name}: " + ("never started" if e is None else f"number {n} ({e['call']}), " + (
            f"alive, last sign of life {time.time() - e['beat']:.0f} s ago" if lock.alive(e) else "ended" if e["done"] else "dead")))
    print("asked to stop: " + ("yes" if table.get(f"{run_id} halt", False) else "no"))
    t = table.get(f"{run_id} tally")
    print("attempts since the launch: " + (f"{t['attempts']}, of which {t['stuck']} in a row at the end without a new step; the checkpoint after the "
                                           f"last one: step {t['step']}" if t else "none"))
    print(f"launched with: {json.dumps(table.get(f'{run_id} args'))}")
    for d in ("", "/ckpt/sharded", "/weights"):
        try:
            for f in runs_vol.iterdir(f"v2-train/{run_id}{d}", recursive=False):
                print(f"  {f.path}  {f.size / 1e9:.1f} GB  {time.strftime('%d %b %H:%M', time.localtime(f.mtime))}")
        except Exception as x:                     # noqa: BLE001 (nothing there yet)
            print(f"  v2-train/{run_id}{d}: {type(x).__name__}")
