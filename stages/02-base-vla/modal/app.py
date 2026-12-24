"""Stage 3 on Modal: keep the video run (2b with --video) training on one H100 while the cluster
is away, from the run folder on Hugging Face, and hand it back the same way. README.md next to
this file has the commands.

  modal run stages/02-base-vla/modal/app.py::prepare            # CPU: data, weights, 2a init -> volume
  modal run --detach stages/02-base-vla/modal/app.py::run --run-id s3-qwen3-1
  modal run stages/02-base-vla/modal/app.py::stop --run-id s3-qwen3-1
  modal run stages/02-base-vla/modal/app.py::hf_status --run-id s3-qwen3-1
  OPI_APP=open-pi-s4 modal run stages/02-base-vla/modal/app.py::data4       # CPU: the stage-4 data -> volume

The training command is the cluster's stage-3 job (opi-s3-slice.sbatch) with its arguments
unchanged; only the folders differ and a time budget is worked out from the deadline. The trainer
resumes from <out>/ckpt/latest.pt, which `run` first pulls from the run repository on Hugging Face
(box/hf_runs.py pull). While it trains, every new checkpoint (and the small files at least every
30 minutes) goes back up with box/hf_runs.py push, the same cleaned upload the box and the cluster
use, and a copy goes to the opi-runs volume. At the end (time budget, stop request or a finished
run) the trainer saves a checkpoint and the last push follows.

Secrets (made once from the laptop, never printed): opi-hf holds HF_TOKEN; opi-private holds the
private leak patterns (OPI_PRIVATE_PATTERNS_TEXT), without which hf_runs.py uploads no text files.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL_REPO = HERE.parents[2] if modal.is_local() else HERE   # in the container app.py sits alone
REPO = "/root/open-pi"                       # the repository inside the container
TRAIN = "stages/02-base-vla/train.py"
HF_RUNS = "stages/02-base-vla/box/hf_runs.py"
HF_BACKUP = "stages/00-set-the-table/data/hf_backup.py"

DATA = "/data"                               # the opi-data volume
OPI_DATA = f"{DATA}/open-pi-data"            # the data root (hf_backup.py paths)
HF_HOME = f"{DATA}/hf-home"                  # pinned weights, tokenizers, the FAST code
INIT_RUN = "s2a-qwen3-1"
INIT = f"{DATA}/init/{INIT_RUN}/final.pt"    # the stage-2a weights stage 3 started from
RUNS = "/runs"                               # the opi-runs volume: a copy of each run folder
WORK = "/opi"                                # local disk: the live run folder and the push state

# The sets that 2b with --video reads (box/run.sh SETS).
SETS = "bridge-frames,bridge-grounding,robot-scenes,imagetext-web,fast,fast-codes,bridge-latents"

# cluster/opi-s3-slice.sbatch, as is (MB=64 there; the batch stays 256, so 4 micro-batches a step).
# 8 CPUs and 48 GiB of memory, as the cluster job asks for.
MICRO_BATCH = 64
S3_ARGS = ["--stage", "2b", "--lm", "qwen3", "--micro-batch", str(MICRO_BATCH), "--init", INIT,
           "--fast-scale", "10", "--video", "--ckpt-every-min", "30", "--keep-weights-at", "1000", "2000"]

# Stage 4 (stage4.py): its private data, in a folder of its own on the opi-data volume.
STAGE4 = f"{DATA}/stage4"
STAGE4_REPOS = dict(soar="tarat122/open-pi-soar-private", reasoning="tarat122/open-pi-bridge-reasoning")
PRIVATE_MAX_GB = "0.5"                       # a private run pushes only files up to this size; the volume keeps the rest

TIMEOUT_S = 24 * 3600                        # Modal's longest
END_MARGIN_MIN = 35                          # kept free at the end: the last checkpoint and push
PUSH_CHECK_S = 120                           # how often to look for a new checkpoint
PUSH_EVERY_MIN = 30                          # small files go up at least this often

app = modal.App(os.environ.get("OPI_APP", "open-pi-s3"))      # stage 4: OPI_APP=open-pi-s4
data_vol = modal.Volume.from_name("opi-data", create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name("opi-runs", create_if_missing=True, version=2)
control = modal.Dict.from_name("opi-control", create_if_missing=True)
secrets = [modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")]


def _code_ignore(p: Path) -> bool:
    s = p.as_posix()
    return "__pycache__" in s or s.endswith((".pyc", ".jpg", ".png", ".gif", ".mp4"))


# Two virtual environments at fixed paths, from the scripts' own dependency lists (uv export):
# /opt/venv/train for train.py, /opt/venv/hub for hf_runs.py and hf_backup.py. The code goes in
# last, so a code change rebuilds only that layer.
VENV_TRAIN, VENV_HUB = "/opt/venv/train/bin/python", "/opt/venv/hub/bin/python"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"      # the index train.py names for Linux


def _venv(name: str, script: str) -> str:
    return (f"cd {REPO} && uv venv -q /opt/venv/{name} --python 3.12 && uv export -q --script {script} --no-hashes "
            f"> /tmp/req-{name}.txt && uv pip install -q --python /opt/venv/{name}/bin/python -r /tmp/req-{name}.txt "
            f"--extra-index-url {TORCH_INDEX} --index-strategy unsafe-best-match")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates", "build-essential", "rsync", "libgl1", "libglib2.0-0")
    .pip_install("uv==0.12.13")
    .env({"UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(LOCAL_REPO / TRAIN, f"{REPO}/{TRAIN}", copy=True)
    .add_local_file(LOCAL_REPO / HF_RUNS, f"{REPO}/{HF_RUNS}", copy=True)
    .run_commands(_venv("train", TRAIN), _venv("hub", HF_RUNS),
                  f"{VENV_TRAIN} -c 'import torch, numpy, transformers'", f"{VENV_HUB} -c 'import huggingface_hub, pyarrow'")
    .add_local_dir(LOCAL_REPO / "stages", f"{REPO}/stages", copy=True, ignore=_code_ignore)
    .add_local_dir(LOCAL_REPO / "tools", f"{REPO}/tools", copy=True, ignore=_code_ignore)
)


# ---------------------------------------------------------------- in the container

def say(*a):
    print(time.strftime("%H:%M:%S"), "modal:", *a, flush=True)


def container_env() -> dict:
    """The private patterns go into the file hf_runs.py reads (mode 600, never printed)."""
    cfg = Path.home() / ".config" / "open-pi"
    cfg.mkdir(parents=True, exist_ok=True)
    os.chmod(cfg, 0o700)
    pat = cfg / "private-patterns.txt"
    text = os.environ.get("OPI_PRIVATE_PATTERNS_TEXT", "")
    if text.strip():
        pat.write_text(text)
        os.chmod(pat, 0o600)
    else:
        say("warning: no private patterns, so hf_runs.py will upload no text files")
    env = {k: v for k, v in os.environ.items() if k != "OPI_PRIVATE_PATTERNS_TEXT"}
    # The Hub's chunk cache stays on the local disk, not in the data volume.
    env.update(OPI_DATA=OPI_DATA, HF_HOME=HF_HOME, HF_XET_CACHE=f"{WORK}/xet-cache", OPI_PRIVATE_PATTERNS=str(pat),
               OPI_LEAK_PATTERNS=str(pat), OPI_PUSH_STATE=f"{WORK}/push-state.json")
    return env


def sh(cmd: list[str], env: dict, check=True) -> int:
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    if check and rc:
        raise RuntimeError(f"{Path(cmd[1]).name if len(cmd) > 1 else cmd[0]} exit {rc}")
    return rc


def hf_runs(env: dict, *args: str, check=True) -> int:
    return sh([VENV_HUB, HF_RUNS, *args], env, check)


@app.function(image=image, volumes={DATA: data_vol}, secrets=secrets, cpu=8, memory=16384,
              timeout=4 * 3600)
def prepare(restore: bool = True, verify: bool = True):
    """CPU only. Restore the stage-3 data sets from Hugging Face into the opi-data volume (a second
    call downloads only what is missing), check them, fetch the pinned weights, and bring the
    stage-2a final.pt that stage 3 started from."""
    env = container_env()
    t0 = time.time()
    Path(OPI_DATA).mkdir(parents=True, exist_ok=True)
    if restore:
        say(f"restore {SETS} -> {OPI_DATA}")
        sh([VENV_HUB, HF_BACKUP, "restore", "--sets", SETS], env)
        data_vol.commit()
        say(f"restore done in {(time.time() - t0) / 60:.0f} min")
    if verify:
        rep = f"{WORK}/verify.json"
        Path(WORK).mkdir(parents=True, exist_ok=True)
        sh([VENV_HUB, HF_BACKUP, "verify", "--sets", SETS, "--report", rep], env, check=False)
        bad = [r for r in json.loads(Path(rep).read_text())
               if r["only_on_hub"] or r["missing"] or r["size_mismatch"]]
        for r in bad:
            say("verify:", r["set"], r["status"], "only on hub", r["only_on_hub"], r["missing_examples"][:2],
                r["mismatch_examples"][:2])
        if any(r["only_on_hub"] for r in bad):
            raise RuntimeError("some files are on the Hub but not in the volume; run prepare again")
    sh([VENV_TRAIN, TRAIN, "--stage", "2b", "--lm", "qwen3", "--fetch"], env)
    if not Path(INIT).exists():
        hf_runs(env, "get", "--path", f"{INIT_RUN}/out/final.pt", "--dest", INIT)
    data_vol.commit()
    du = subprocess.run(["du", "-sh", OPI_DATA, HF_HOME, INIT], capture_output=True, text=True).stdout
    say(f"ready in {(time.time() - t0) / 60:.0f} min\n{du}")


@app.function(image=image, volumes={DATA: data_vol}, secrets=secrets, cpu=4, memory=8192, timeout=3 * 3600)
def stage4_data() -> str:
    """CPU only. SOAR (private) and the reasoning labels from Hugging Face to the opi-data volume."""
    env = container_env()
    code = """
import os, sys
from huggingface_hub import HfApi, snapshot_download
api = HfApi(token=os.environ["HF_TOKEN"])
for kv in sys.argv[2:]:
    name, repo = kv.split("=")
    dest = f"{sys.argv[1]}/{name}"
    snapshot_download(repo, repo_type="dataset", local_dir=dest, token=os.environ["HF_TOKEN"], max_workers=8)
    files = [e for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True) if hasattr(e, "size")]
    bad = [e.path for e in files if not os.path.exists(f"{dest}/{e.path}") or os.path.getsize(f"{dest}/{e.path}") != e.size]
    print(name, len(files), "files", round(sum(e.size for e in files) / 1e9, 2), "GB; wrong or missing:", bad, flush=True)
    if bad: sys.exit(1)
"""
    r = subprocess.run([VENV_HUB, "-c", code, STAGE4, *[f"{k}={v}" for k, v in STAGE4_REPOS.items()]],
                       capture_output=True, text=True, env=env)
    data_vol.commit()
    return r.stdout + (r.stderr[-1500:] if r.returncode else "")


# What a stage-4 run reads at random all the time: from the local disk, since the volume is too slow
# for two GPUs (24 Dec 2026: 52 robot samples/s per 3 workers from the volume).
LOCAL_SETS = ("datasets/bridge_jpeg", "datasets/bridge_latents")


def local_data() -> tuple[str, str]:
    """Copy LOCAL_SETS and SOAR to the local disk; every other set of the data root is a link to the volume.
    Returns the local data root and the local SOAR folder."""
    from concurrent.futures import ThreadPoolExecutor
    root, soar = Path(WORK) / "data", Path(WORK) / "soar"
    jobs = [(Path(OPI_DATA) / s, root / s) for s in LOCAL_SETS] + [(Path(STAGE4) / "soar", soar)]
    for top in Path(OPI_DATA).iterdir():
        if top.name == "datasets":
            (root / "datasets").mkdir(parents=True, exist_ok=True)
            for d in top.iterdir():
                if f"datasets/{d.name}" not in LOCAL_SETS:
                    (root / "datasets" / d.name).symlink_to(d)
        else:
            root.mkdir(parents=True, exist_ok=True)
            (root / top.name).symlink_to(top)
    files = [(f, dst / f.relative_to(src)) for src, dst in jobs for f in src.rglob("*") if f.is_file()]
    t0 = time.time()

    def copy(ft):
        ft[1].parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(*ft)
        return ft[1].stat().st_size
    with ThreadPoolExecutor(24) as ex:
        n = sum(ex.map(copy, sorted(files, key=lambda ft: -ft[0].stat().st_size)))
    say(f"copied {n / 1e9:.0f} GB of training data to the local disk in {time.time() - t0:.0f} s")
    return str(root), str(soar)


def mirror(run_id: str, out: Path, page: Path):
    """Copy the run folder to the opi-runs volume (only what changed), then commit."""
    dst = Path(RUNS) / run_id
    for src, d in ((out, dst / "out"), (page, dst / "run-page")):
        if src.exists():
            d.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", "--exclude", "*.tmp*", "--exclude", ".pull",
                            f"{src}/", f"{d}/"], check=False)
    runs_vol.commit()


class Lease:
    """One trainer per run id: a heartbeat in the opi-control dict. A second call for the same
    run id exits at once (a GPU never waits); a retry of the same call (Modal restarting a
    preempted input) takes the lease over."""

    def __init__(self, run_id: str):
        self.key, self.me = f"lease/{run_id}", modal.current_function_call_id() or f"local-{time.time():.0f}"

    def take(self):
        cur = control.get(self.key)
        if cur and cur.get("who") != self.me and time.time() - cur["beat"] < 300:
            raise RuntimeError(f"another trainer holds this run (heartbeat {time.time() - cur['beat']:.0f} s ago); "
                               "stop it first, or wait 5 minutes after it died")
        self.beat()

    def beat(self):
        control[self.key] = {"who": self.me, "beat": time.time()}

    def drop(self):
        cur = control.get(self.key)
        if cur and cur.get("who") == self.me:
            control.pop(self.key)


@app.function(image=image, gpu="H100", volumes={DATA: data_vol, RUNS: runs_vol}, secrets=secrets,
              cpu=8, memory=49152, ephemeral_disk=512 * 1024, timeout=TIMEOUT_S, single_use_containers=True)
def train(run_id: str, deadline: float, fresh: bool = False, extra: list[str] | None = None,
          final_push: bool = True, private: bool = False, branch_from: str = "", gpus: int = 1) -> dict:
    """Resume run_id from Hugging Face, train until the deadline (Unix time) less END_MARGIN_MIN,
    pushing every new checkpoint, then save, push and return a summary.
    private (stage 4 with the value expert): the opi-runs volume keeps the checkpoints, and only small
    files go to a private repository; hf_runs.py refuses a public one. branch_from: another run's full
    checkpoint on the opi-runs volume, which starts run_id when it has no checkpoint yet. gpus: how
    many GPUs train.py runs on (ranks.py)."""
    t0 = time.time()
    env = container_env()
    if private:
        env.update(OPI_RUNS_PRIVATE="1", OPI_PUSH_MAX_FILE_GB=PRIVATE_MAX_GB)
    out, page_root = Path(WORK) / "runs" / run_id, Path(WORK) / "page"
    page = page_root / "runs" / run_id
    # The log's name, like the run id, must not contain the container's host name ("modal"):
    # hf_runs.py cleans host names out of repository paths and skips any path that needs it.
    log_path = Path(WORK) / "logs" / "cloud-train.log"
    if "modal" in run_id.lower():
        raise ValueError("a run id with 'modal' in it cannot be pushed (hf_runs.py treats it as the host name)")
    # Everything comes from the Hub or the volume, never from an earlier call's local disk.
    subprocess.run(["rm", "-rf", str(out), str(page), f"{WORK}/push-state.json"], check=False)
    for d in (out, page, log_path.parent):
        d.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    say(f"run {run_id} | GPU {gpu} | deadline {dt.datetime.fromtimestamp(deadline, dt.timezone.utc):%Y-%m-%d %H:%M} UTC")
    lease = Lease(run_id)
    lease.take()
    control.pop(f"stop/{run_id}", None)

    # ---- the checkpoint: Hugging Face first, the volume copy if the Hub has none
    if not private:
        hf_runs(env, "pull", "--run-id", run_id, "--out", str(out), "--page", str(page))
    ckpt = out / "ckpt" / "latest.pt"
    vol_ckpt = Path(RUNS) / run_id / "out" / "ckpt" / "latest.pt"
    if not ckpt.exists() and vol_ckpt.exists():
        say("restoring the volume copy" if private else "the Hub has no checkpoint for this run; restoring the volume copy")
        subprocess.run(["rsync", "-a", f"{Path(RUNS) / run_id / 'out'}/", f"{out}/"], check=True)
        if (Path(RUNS) / run_id / "run-page").exists():
            subprocess.run(["rsync", "-a", f"{Path(RUNS) / run_id / 'run-page'}/", f"{page}/"], check=True)
    branch, extra = [], list(extra or [])
    if private and f"{STAGE4}/soar" in extra:
        copying = threading.Thread(target=lambda: found.update(zip(("root", "soar"), local_data())))
        found: dict = {}
        copying.start()
    else:
        copying = None
    if not ckpt.exists() and branch_from:
        src, local = Path(RUNS) / branch_from, Path(WORK) / "branch.pt"
        if not src.exists():
            lease.drop()
            raise RuntimeError(f"no {branch_from} on the opi-runs volume")
        subprocess.run(["cp", str(src), str(local)], check=True)      # the source is only read
        branch = ["--branch-from", str(local)]
        say(f"a new run from {branch_from} ({local.stat().st_size / 1e9:.1f} GB, {(time.time() - t0) / 60:.1f} min in)")
    if not ckpt.exists() and not fresh and not branch:
        lease.drop()
        raise RuntimeError(f"no checkpoint for {run_id} on the Hub or the volume; refusing to start it from "
                           "scratch (pass --fresh for a new run)")
    if ckpt.exists():
        say(f"resuming from {ckpt.stat().st_size / 1e9:.1f} GB checkpoint ({(time.time() - t0) / 60:.1f} min in)")
    elif not branch:
        say("no checkpoint: a fresh run from the stage-2a weights")
    if not Path(INIT).exists():
        raise RuntimeError("the stage-2a init is missing from the opi-data volume; run prepare first")

    if copying:
        copying.join()
        if len(found) < 2:
            lease.drop()
            raise RuntimeError("the copy of the training data to the local disk failed")
        env["OPI_DATA"] = found["root"]
        extra[extra.index(f"{STAGE4}/soar")] = found["soar"]
    hours = (deadline - END_MARGIN_MIN * 60 - time.time()) / 3600
    hours = min(hours, (TIMEOUT_S - END_MARGIN_MIN * 60 - (time.time() - t0)) / 3600)
    if hours < 0.02:
        lease.drop()
        return dict(run_id=run_id, status="past the deadline; nothing to do")
    cmd = [VENV_TRAIN, TRAIN, *S3_ARGS, "--run-id", run_id, "--max-hours", f"{hours:.3f}",
           "--out", str(out), "--page-out", str(page_root), "--no-publish", *(["--gpus", str(gpus)] if gpus > 1 else []), *branch, *(extra or [])]
    tenv = dict(env, HF_HUB_OFFLINE="1", OPI_SET_CURRENT="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    say(f"train for at most {hours:.2f} h: " + " ".join(cmd[1:]))
    proc = subprocess.Popen(cmd, cwd=REPO, env=tenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1)

    def ask_to_stop():      # by file and by signal: either is enough
        (out / "STOP").touch()
        try:
            proc.send_signal(signal.SIGUSR1)
        except ProcessLookupError:
            pass

    def forward(signum, _frame):      # Modal stopping the container: ask the trainer to save
        say(f"got signal {signum}; asking the trainer to save and stop")
        ask_to_stop()
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)

    steps: list[str] = []

    def pump():
        with open(log_path, "a") as logf:
            for line in proc.stdout:
                sys.stdout.write(line)
                logf.write(line)
                logf.flush()
                if line.startswith("step "):
                    steps.append(line.strip())
                    del steps[:-50]
    reader = threading.Thread(target=pump, daemon=True)
    reader.start()

    push_args = ["push", "--run-id", run_id, "--out", str(out), "--page", str(page),
                 "--log", str(log_path), "--log-prefix", ""]
    done = threading.Event()

    def backups():
        last_mtime = ckpt.stat().st_mtime_ns if ckpt.exists() else 0
        last_push, stop_sent = time.time(), False
        while not done.wait(PUSH_CHECK_S):
            lease.beat()
            if not stop_sent and control.get(f"stop/{run_id}"):
                say("stop requested: the trainer saves a checkpoint and stops")
                ask_to_stop()
                stop_sent = True
            m = ckpt.stat().st_mtime_ns if ckpt.exists() else 0
            if private and m != last_mtime:      # the volume is the checkpoint's only copy: it comes first
                say("backup: copying to the opi-runs volume")
                mirror(run_id, out, page)
                last_mtime = m
            if m != last_mtime or time.time() - last_push > PUSH_EVERY_MIN * 60:
                say("backup: pushing to Hugging Face")
                if hf_runs(env, *push_args, check=False) == 0:
                    last_push = time.time()
                    if m != last_mtime:
                        mirror(run_id, out, page)
                        last_mtime = m
                else:
                    say("backup failed; the next one retries")
    bt = threading.Thread(target=backups, daemon=True)
    bt.start()

    rc = proc.wait()
    reader.join(timeout=30)
    done.set()
    bt.join(timeout=3600)          # an upload in flight finishes first (hf_runs.py also locks)
    say(f"trainer exit {rc} after {(time.time() - t0) / 3600:.2f} h")
    finished = (out / "results.json").exists()
    pushed = False
    if final_push:
        big = ["--big"] if finished and not private else []
        pushed = hf_runs(env, *push_args, *big, check=False) == 0 or hf_runs(env, *push_args, *big, check=False) == 0
        if not pushed:
            say("FINAL PUSH FAILED: the volume copy is the newest; push it with app.py::push_volume (CPU)")
    if private or not pushed:       # with the Hub up to date, the GPU does not wait for a second copy
        mirror(run_id, out, page)
    lease.drop()
    rate = [float(m.group(1)) for s in steps if (m := re.search(r"([\d.]+) samples/s", s))]
    peak = [float(m.group(1)) for s in steps if (m := re.search(r"peak ([\d.]+) GiB", s))]
    return dict(run_id=run_id, exit=rc, finished=finished, hours=round((time.time() - t0) / 3600, 3),
                last_steps=[s[:120] for s in steps[-3:]], samples_per_s=rate[-5:], peak_gib=max(peak) if peak else None)


@app.function(image=image, secrets=secrets, cpu=2, memory=4096, timeout=900)
def hf_status_remote(run_id: str) -> str:
    """The run folder on Hugging Face: each file's size and last commit, and the run page status."""
    code = r"""
import json, os, sys
from huggingface_hub import HfApi, hf_hub_download
run = sys.argv[1]
api = HfApi(token=os.environ["HF_TOKEN"])
repo = "tarat122/open-pi-runs"
try:
    files = [e for e in api.list_repo_tree(repo, path_in_repo=run, recursive=True, expand=True)
             if e.__class__.__name__ == "RepoFile"]
except Exception as e:
    print(f"{run}: nothing on the Hub ({type(e).__name__})"); sys.exit(0)
for e in sorted(files, key=lambda e: e.path):
    if e.size > 1e6 or e.path.endswith(("status.json", "results.json")):
        print(f"{e.path:60s} {e.size / 1e9:8.2f} GB  {e.last_commit.date:%Y-%m-%d %H:%M} UTC")
st = f"{run}/run-page/status.json"
if any(e.path == st for e in files):
    print(json.dumps(json.load(open(hf_hub_download(repo, st, token=os.environ["HF_TOKEN"]))), indent=1)[:1500])
"""
    return subprocess.run([VENV_HUB, "-c", code, run_id], capture_output=True, text=True, cwd=REPO,
                          env=os.environ).stdout


@app.function(image=image, volumes={RUNS: runs_vol}, secrets=secrets, cpu=4, memory=16384, timeout=3 * 3600)
def push_volume_remote(run_id: str, as_run_id: str = "", check_pull: bool = False) -> str:
    """CPU only. Push the volume copy of a run to the Hub (when a final push failed), as run_id or
    under another id; with check_pull, pull it back into a second folder and compare the sizes."""
    env = container_env()
    dest = as_run_id or run_id
    if "modal" in dest.lower():
        raise ValueError("a run id with 'modal' in it cannot be pushed (hf_runs.py treats it as the host name)")
    src = Path(RUNS) / run_id
    if not (src / "out").exists():
        raise RuntimeError(f"the volume has no copy of {run_id}")
    out, page = Path(WORK) / "runs" / dest, Path(WORK) / "page" / "runs" / dest
    for a, b in ((src / "out", out), (src / "run-page", page)):
        b.mkdir(parents=True, exist_ok=True)
        if a.exists():
            subprocess.run(["rsync", "-a", "--exclude", "*.tmp*", "--exclude", ".*", f"{a}/", f"{b}/"], check=True)
    t0 = time.time()
    hf_runs(env, "push", "--run-id", dest, "--out", str(out), "--page", str(page))
    report = [f"pushed {dest} in {time.time() - t0:.0f} s"]
    if check_pull:
        t0 = time.time()
        env2 = dict(env, OPI_PUSH_STATE=f"{WORK}/pull-check-state.json")
        out2, page2 = Path(WORK) / "check" / "out", Path(WORK) / "check" / "page"
        hf_runs(env2, "pull", "--run-id", dest, "--out", str(out2), "--page", str(page2))
        mine = {p.relative_to(out).as_posix(): p.stat().st_size for p in out.rglob("*") if p.is_file()}
        back = {p.relative_to(out2).as_posix(): p.stat().st_size for p in out2.rglob("*") if p.is_file()}
        big = {k: v for k, v in mine.items() if v > 1e8}
        report.append(f"pulled back in {time.time() - t0:.0f} s; large files "
                      + ", ".join(f"{k} {v / 1e9:.2f} GB -> {back.get(k, 0) / 1e9:.2f} GB" for k, v in big.items()))
        report.append(f"files: {len(mine)} here, {len(back)} pulled back, missing {sorted(set(mine) - set(back))[:5]}")
    return "\n".join(report)


# ---------------------------------------------------------------- on the laptop

def _deadline(hours: float, stop_by: str) -> float:
    d = time.time() + hours * 3600
    if stop_by:
        t = dt.datetime.fromisoformat(stop_by)
        if t.tzinfo is None:
            raise SystemExit("--stop-by needs a time zone, e.g. 2026-12-24T11:00:00+00:00")
        d = min(d, t.timestamp())
    return d


@app.local_entrypoint()
def run(run_id: str = "s3-qwen3-1", hours: float = 24.0, stop_by: str = "", fresh: bool = False,
        extra: str = "", private: bool = False, branch_from: str = "", gpus: int = 0):
    """Train run_id on one H100 until --stop-by (or for --hours), then hand back through the Hub.
    --gpus N asks for exactly N H100s (0: one, as before); --private and --branch-from: see train()."""
    deadline = _deadline(hours, stop_by)
    print(f"run {run_id} until {dt.datetime.fromtimestamp(deadline, dt.timezone.utc):%Y-%m-%d %H:%M} UTC "
          f"(the trainer stops {END_MARGIN_MIN} min earlier to save and push)")
    fn = train.with_options(gpu=f"H100!:{gpus}", cpu=8.0 * gpus, memory=49152 * gpus) if gpus else train
    res = fn.remote(run_id, deadline, fresh=fresh, extra=extra.split() if extra else None, private=private,
                    branch_from=branch_from, gpus=max(1, gpus))
    print(json.dumps(res, indent=1))


@app.local_entrypoint()
def smoke(minutes: float = 2.0, run_id: str = "s3-cloud-smoke", resume_minutes: float = 1.0):
    """A scratch run: a fresh start from the 2a weights with a push, then a second container
    that pulls it back from the Hub, resumes, saves and pushes again. The trainer's budget counts
    its start (about 3 minutes with the first validation), so each part takes a few steps; keep
    the whole test near 10 GPU minutes."""
    a = train.remote(run_id, time.time() + (minutes + END_MARGIN_MIN) * 60, fresh=True)
    print("first part:", json.dumps(a, indent=1))
    b = train.remote(run_id, time.time() + (resume_minutes + END_MARGIN_MIN) * 60)
    print("resume part:", json.dumps(b, indent=1))


@app.local_entrypoint()
def data4():
    """The stage-4 data to the opi-data volume (CPU)."""
    print(stage4_data.remote())


@app.local_entrypoint()
def stop(run_id: str = "s3-qwen3-1"):
    """Ask a running trainer to save a checkpoint, push it and stop (within about 2 minutes plus a
    step, the save and the upload)."""
    control[f"stop/{run_id}"] = True
    print(f"stop requested for {run_id}; follow it with: modal app logs {app.name}")


@app.local_entrypoint()
def hf_status(run_id: str = "s3-qwen3-1"):
    print(hf_status_remote.remote(run_id))


@app.local_entrypoint()
def push_volume(run_id: str = "s3-qwen3-1", as_run_id: str = "", check_pull: bool = False):
    """Push the opi-runs volume copy of a run to the Hub (CPU), e.g. after a failed final push."""
    print(push_volume_remote.remote(run_id, as_run_id, check_pull))
