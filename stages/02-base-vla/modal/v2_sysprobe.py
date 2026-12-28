"""One 8 x H100 systems probe of the launch recipe (V2.md, section 6b): where the long steps come from, what the candidate speed flags save
and cost in memory, and whether --async-save writes what a save on the spot writes. sysprobe.py, next to train.py, does the measuring.

  modal run --detach stages/02-base-vla/modal/v2_sysprobe.py::prepare --steps 800      # CPU: the reads of the launch's first steps, packed
  modal run --detach stages/02-base-vla/modal/v2_sysprobe.py::tiny --tag t1            # 2 x L4: the tiny model on the same batches
  modal run --detach stages/02-base-vla/modal/v2_sysprobe.py::eight --tag e1 --plan "base:200,skip8:24,..." --hours 0.9     # 8 x H100
  modal run stages/02-base-vla/modal/v2_sysprobe.py::compare --tag e1                  # CPU: the two copies of the checkpoint, bit for bit
  modal run stages/02-base-vla/modal/v2_sysprobe.py::clean                             # deletes the reads and the checkpoints

The command is v2_train.train_cmd's, the launch's own, with random weights, no validation, everything training from step 0 (the steady state) and
another place for what it writes: sysprobe/ in opi-runs. Never v2-train/.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = "/root/open-pi"
sys.path[:0] = [str(HERE), f"{REPO}/stages/02-base-vla/modal"]
import v2_gates as Gt  # noqa: E402
import v2_preflight as Pf  # noqa: E402
import v2_train as Tr  # noqa: E402

app = modal.App("open-pi-v2-sysprobe")
HOME = f"{Pf.RUNS}/sysprobe"
image, vols, runs_vol = Gt.image, Pf.vols, Pf.runs_vol
STEADY = ("--freeze-steps", "0", "--ramp-steps", "1", "--vision-freeze-steps", "0", "--vision-ramp-steps", "1")
DONE = "SYSPROBE rank 0: DONE"


def cmd(tag: str, out: str, extra: str = "") -> list[str]:
    c = Tr.train_cmd(f"sysprobe-{tag}", "none", Tr.STEPS, Tr.GPUS, 0.0, extra)
    return [*c, "--out", out, "--page-out", f"{out}/page", "--val-every", "0", "--ckpt-every-min", "100000", "--log-every", "1", *STEADY,
            "--allow-stitched-wrists"]      # nothing trained here is kept


def keep(tag: str):
    dst = Path(HOME) / tag
    dst.mkdir(parents=True, exist_ok=True)
    for p in (Path(Pf.WORK) / "log").rglob("*"):
        if p.is_file():
            q = dst / p.relative_to(Path(Pf.WORK) / "log")
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, q)
    runs_vol.commit()


class Keep:
    """The logs on the volume every minute and a half."""

    def __init__(self, tag):
        self.tag, self.done = tag, threading.Event()

    def __enter__(self):
        def loop():
            while not self.done.wait(90):
                try:
                    keep(self.tag)
                except Exception as x:             # noqa: BLE001
                    Pf.say(f"the logs were not copied: {x}")
        threading.Thread(target=loop, daemon=True).start()

    def __exit__(self, *_):
        self.done.set()
        keep(self.tag)


def ready() -> dict:
    """The data root with the launch's mix cache and the packed reads in memory."""
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=f"{Pf.WORK}/mix-cache", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    shutil.copytree(Pf.LAUNCH_CACHE, f"{Pf.WORK}/mix-cache", copy_function=shutil.copyfile, dirs_exist_ok=True)
    before = {p.name for p in Path(f"{Pf.WORK}/mix-cache").glob("*.mix")}
    if (Path(HOME) / "reads").exists():
        Tr.plant_pack(e, Path(HOME) / "reads")
    Pf.say(f"mix caches: {sorted(before)}")
    return e


def go(e: dict, name: str, c: list[str], plan: str, minutes: float, pair: bool = False) -> int:
    log = Path(Pf.WORK) / "log"
    arms = [[k, int(n)] for k, n in (x.split(":") for x in plan.split(",") if x)]
    e = dict(e, OPI_SYSPROBE=str(log / name), OPI_SYSPROBE_PLAN=json.dumps(arms), OPI_SYSPROBE_PAIR=str(int(pair)), TORCH_LOGS="recompiles")
    return Pf.sh(c, e, log / f"{name}.log", minutes * 60, stop=DONE, watch=Pf.Trouble(stall=600, start=900))[0]


@app.function(image=image, volumes=vols, cpu=32.0, memory=196608, timeout=60 * 60, single_use_containers=True)
def list_remote(steps: int, parts: int) -> int:
    e = dict(Gt.view(), OPI_V2_MIX_CACHE=f"{Pf.WORK}/mix-cache")
    shutil.copytree(Pf.LAUNCH_CACHE, f"{Pf.WORK}/mix-cache", copy_function=shutil.copyfile, dirs_exist_ok=True)
    shutil.rmtree(f"{HOME}/reads", ignore_errors=True)
    args = cmd("reads", f"{Pf.WORK}/none")[2:]
    i = args.index("--steps")
    del args[i:i + 2]
    rc, out = Pf.sh([Pf.VENV, Pf.STAGE, "list", "--out", f"{HOME}/reads", "--parts", str(parts), "--steps", str(steps), "--run-steps", str(Tr.STEPS),
                     "--", *args], e, Path(Pf.WORK) / "log" / "list.log", 55 * 60)
    Pf.say("built a new cache" if len(list(Path(f"{Pf.WORK}/mix-cache").glob("*.mix"))) > 2 else "used the launch's cache")
    keep("prepare")
    if rc:
        raise RuntimeError(out[-3000:])
    return len(list(Path(f"{HOME}/reads").glob("list-*.npz")))


@app.function(image=image, volumes=vols, cpu=8.0, memory=32768, timeout=40 * 60, retries=1, single_use_containers=True)
def copy_remote(part: int) -> str:
    e = Gt.view()
    runs_vol.reload()
    rc, out = Pf.sh([Pf.VENV, Pf.STAGE, "copy", "--out", f"{HOME}/reads", "--part", str(part), "--root", Gt.ROOT], e,
                    Path(Pf.WORK) / "log" / f"copy-{part:03d}.log", 35 * 60)
    if rc:
        raise RuntimeError(out[-3000:])
    runs_vol.commit()
    return out.strip().splitlines()[-1]


@app.function(image=image, gpu="L4:2", volumes=vols, cpu=16.0, memory=131072, ephemeral_disk=512 * 1024, timeout=60 * 60, retries=0,
              single_use_containers=True, max_containers=1)
def tiny_remote(tag: str, plan: str, minutes: float, pair_at: int, extra: str, twice: bool) -> str:
    e = dict(ready(), OPI_SYSPROBE_TINY="1")
    c = cmd(tag, f"{Pf.WORK}/run", extra)
    c += ["--gpus", "2", "--batch", "64", "--latent-check-frames", "0", "--video-encoder", "wan", "--workers", "5",
          "--lm-checkpoint-skip", "1", *(("--async-save", "1", "--ckpt-at", str(pair_at)) if pair_at else ())]
    with Keep(tag):
        rc = go(e, "first", c, plan, minutes, bool(pair_at))
        if rc == 0 and pair_at:
            ck = Path(Pf.WORK) / "run" / "ckpt"
            rc, _ = Pf.sh([Pf.VENV, "stages/02-base-vla/compare_ckpts.py", "--a", str(ck / "reference"), "--b", str(ck / "sharded"), "--report",
                           f"{Pf.WORK}/log/same.json"], e, Path(Pf.WORK) / "log" / "compare.log", 300)
        if rc == 0 and twice:
            rc = go(e, "second", c, "base:30", 8)
    return f"exit {rc}"


@app.function(image=image, gpu="H100!:8", volumes=vols, cpu=64.0, memory=409600, ephemeral_disk=700 * 1024, timeout=62 * 60, retries=0,
              single_use_containers=True, max_containers=1)
def eight_remote(tag: str, plan: str, minutes: float, pair_at: int, extra: str, plan2: str, extra2: str) -> str:
    """The plan with a checkpoint written both ways at step pair_at; then, from that checkpoint, a second start with extra2's flags. One start for
    each tag: Modal may start a function again when it moves it. minutes: all of it, with the set-up."""
    t0, mark = time.time(), Path(HOME) / f"started-{tag}"
    runs_vol.reload()
    if mark.exists():
        return f"{mark.name} exists: this run was started before"
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    runs_vol.commit()
    left = lambda: minutes - (time.time() - t0) / 60
    out, rc2 = f"{HOME}/{tag}/run", None
    with Keep(tag), Pf.Watch():
        e = ready()
        Pf.say(f"set up in {minutes - left():.1f} minutes")
        rc = go(e, "first", cmd(tag, out, f"{extra} --async-save 1 --ckpt-at {pair_at}"), plan, left() - 1, True)
        if "SKIP" in extra2:         # the most layers whose arm stayed under 73 GiB on every GPU
            peak = {}
            for r in (x for f in (Path(Pf.WORK) / "log" / "first").glob("rank*.jsonl") for x in map(json.loads, open(f))):
                peak[r["skip"]] = max(peak.get(r["skip"], 0), r["mem"]["peak"])
            extra2 = extra2.replace("SKIP", str(max([k for k, v in peak.items() if v < 73], default=4)))
            Pf.say(f"peaks by layers kept: {peak}; the second start: {extra2}")
        if plan2 and left() > 7 and (Path(out) / "ckpt" / "sharded" / "meta.pt").exists():
            rc2 = go(e, "second", cmd(tag, out, extra2), plan2, left() - 1)
    return f"exit {rc}, {rc2}; {(time.time() - t0) / 60:.1f} minutes of 8 GPUs"


@app.function(image=image, volumes=vols, cpu=16.0, memory=131072, timeout=40 * 60, single_use_containers=True)
def compare_remote(tag: str) -> str:
    runs_vol.reload()
    ck = Path(HOME) / tag / "run" / "ckpt"
    rc, out = Pf.sh([Pf.VENV, "stages/02-base-vla/compare_ckpts.py", "--a", str(ck / "reference"), "--b", str(ck / "sharded"), "--report",
                     f"{HOME}/{tag}/same.json"], Gt.view(), Path(Pf.WORK) / "log" / "compare.log", 38 * 60)
    runs_vol.commit()
    return f"exit {rc}\n{out[-3000:]}"


@app.function(image=image, volumes=vols, cpu=2.0, memory=4096, timeout=20 * 60, single_use_containers=True)
def clean_remote() -> str:
    for p in (Path(HOME) / "reads", *Path(HOME).glob("*/run")):
        shutil.rmtree(p, ignore_errors=True)
    runs_vol.commit()
    return ", ".join(sorted(str(p.relative_to(HOME)) for p in Path(HOME).rglob("*") if p.is_file()))


@app.local_entrypoint()
def prepare(steps: int = 800, parts: int = 8):
    Gt.refuse_lost(os.environ)
    n = list_remote.remote(steps, parts)
    for line in copy_remote.map(range(n), order_outputs=False):
        print(line, flush=True)
    print(f"prepared {n} parts", flush=True)


@app.local_entrypoint()
def tiny(tag: str, plan: str = "base:200", minutes: float = 25.0, pair_at: int = 0, extra: str = "", twice: bool = False):
    Gt.refuse_lost(os.environ)
    print(tiny_remote.remote(tag, plan, minutes, pair_at, extra, twice), flush=True)


@app.local_entrypoint()
def eight(tag: str, plan: str, minutes: float = 55.0, pair_at: int = 0, extra: str = "", plan2: str = "", extra2: str = ""):
    Gt.refuse_lost(os.environ)
    print(eight_remote.remote(tag, plan, minutes, pair_at, extra, plan2, extra2), flush=True)


@app.local_entrypoint()
def compare(tag: str):
    print(compare_remote.remote(tag), flush=True)


@app.local_entrypoint()
def clean():
    print(clean_remote.remote(), flush=True)
