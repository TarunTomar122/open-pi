"""Run v2 smoke test on Modal: the 4B v2 stack (FSDP2, Qwen3-4B-Base shapes, 256 + 16 image tokens,
online Wan VAE video targets on every robot source, --pad-mask) for a few steps on 2 x H100, to
catch problems before the 8 x H100 run. V2_SMOKE.md next to this file has the commands and results.

  modal run stages/02-base-vla/modal/v2_smoke.py::prepare     # CPU: 4B tokenizer and weights, Wan VAE, FAST refit
  modal run stages/02-base-vla/modal/v2_smoke.py::debug       # CPU: the tiny model on the real slice, 2 gloo processes
  modal run stages/02-base-vla/modal/v2_smoke.py::gpu_debug   # 2 x L4: NCCL gradient check, tiny model on CUDA
  modal run stages/02-base-vla/modal/v2_smoke.py::h100        # 2 x H100: the measurements
  modal run stages/02-base-vla/modal/v2_smoke.py::latents     # 1 x L4: latent statistics per source

The data: a slice of the v2 stores (shard 0 of each source, with episodes.parquet cut to it) put
into the opi-data volume under open-pi-data/datasets/v2/, next to the Bridge sets that the stage-3
app restored there. Nothing here pushes to Hugging Face or publishes a run page; the logs and a
summary go to the opi-runs volume under v2-smoke/. Separate from the stage-3 app (open-pi-s3):
its own app name, no lease, no control dict, and it never touches the stage-3 run folders.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL_REPO = HERE.parents[2] if modal.is_local() else HERE
REPO = "/root/open-pi"
TRAIN = "stages/02-base-vla/train.py"
FAST_REFIT = "stages/02-base-vla/fast_refit.py"
P8 = "stages/00-set-the-table/data/p8_latents.py"
NCCL_GRAD = "stages/02-base-vla/modal/nccl_grad.py"
LATENT_COMPARE = "stages/02-base-vla/modal/latent_compare.py"

DATA = "/data"                                # the opi-data volume
OPI_DATA = f"{DATA}/open-pi-data"
HF_HOME = f"{DATA}/hf-home"
FAST_DIR = f"{OPI_DATA}/derived/fast/v2-smoke-slice"    # the tiny refit on the slice (not the run's)
SOURCES = ["droid", "fractal", "bc_z", "taco_play", "so100_v1", "so100_v2"]
RUNS = "/runs"                                # the opi-runs volume: logs and the summary
WORK = "/opi"                                 # local disk: run folders and sharded checkpoints

app = modal.App("open-pi-v2-smoke")
data_vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
runs_vol = modal.Volume.from_name("opi-runs", create_if_missing=False, version=2)
data_ro = data_vol.read_only()               # every function but prepare reads the data only
secrets = [modal.Secret.from_name("opi-hf")]

VENV = "/opt/venv/train/bin/python"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"


def _code_ignore(p: Path) -> bool:
    s = p.as_posix()
    return "__pycache__" in s or s.endswith((".pyc", ".jpg", ".png", ".gif", ".mp4"))


# The stage-3 app's image, with train.py's environment only.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates", "build-essential", "rsync", "libgl1", "libglib2.0-0")
    .pip_install("uv==0.12.13")
    .env({"UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(LOCAL_REPO / TRAIN, f"{REPO}/{TRAIN}", copy=True)
    .run_commands(f"cd {REPO} && uv venv -q /opt/venv/train --python 3.12 && uv export -q --script {TRAIN} --no-hashes "
                  f"> /tmp/req.txt && uv pip install -q --python {VENV} -r /tmp/req.txt "
                  f"--extra-index-url {TORCH_INDEX} --index-strategy unsafe-best-match",
                  f"{VENV} -c 'import torch, numpy, transformers, diffusers, accelerate'")
    .add_local_dir(LOCAL_REPO / "stages", f"{REPO}/stages", copy=True, ignore=_code_ignore)
    .add_local_dir(LOCAL_REPO / "tools", f"{REPO}/tools", copy=True, ignore=_code_ignore)
)


def say(*a):
    print(time.strftime("%H:%M:%S"), "smoke:", *a, flush=True)


def env(**extra) -> dict:
    e = dict(os.environ, OPI_DATA=OPI_DATA, HF_HOME=HF_HOME, HF_XET_CACHE=f"{WORK}/xet-cache",
             PYTHONPATH=f"{REPO}/stages/06-v2-data", OPI_SET_CURRENT="0", PYTHONWARNINGS="ignore",
             OPI_V2_RESEARCH_UNFILTERED="1",          # a one-shard slice has no filter lists; never a main run
             OPI_V2_SO100_RELATIVE="0")               # nor so100_calib.py's verdicts, which the relative targets need
    e.update(extra)
    return e


def sh(cmd: list[str], e: dict, log: Path | None = None, timeout: float | None = None) -> tuple[int, str]:
    """Run cmd from the repository root; stream and keep its output."""
    say("$ " + " ".join(c.replace(REPO + "/", "") for c in cmd))
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=REPO, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    f = open(log, "a") if log else None
    try:
        for line in p.stdout:
            sys.stdout.write(line)
            lines.append(line)
            if f:
                f.write(line)
                f.flush()
            if timeout and time.time() - t0 > timeout:
                say(f"over {timeout:.0f} s: stopping it")
                p.kill()
                break
        rc = p.wait()
    finally:
        if f:
            f.close()
    say(f"exit {rc} after {time.time() - t0:.0f} s")
    return rc, "".join(lines)


# ---------------------------------------------------------------- CPU: staging and debugging

@app.function(image=image, volumes={DATA: data_vol}, secrets=secrets, cpu=8, memory=32768, timeout=3600)
def prepare_remote(fit_chunks: int = 50_000, check_chunks: int = 5_000, refit: bool = True) -> str:
    """The slice is there; the 4B tokenizer and weights and the Wan VAE in the volume; a FAST refit
    on the slice (with Bridge from the volume) for --fast-dir."""
    e = env()
    rep = []
    for s in SOURCES:
        d = Path(OPI_DATA) / "datasets" / "v2" / s
        files = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())
        rep.append(f"{s}: {sum((d / f).stat().st_size for f in files) / 1e9:.2f} GB, {files}")
    say("slice:\n" + "\n".join(rep))
    for cmd in ([VENV, TRAIN, "--stage", "2b", "--lm", "qwen3-4b", "--fetch"], [VENV, P8, "--fetch"]):
        rc, _ = sh(cmd, e)
        if rc:
            raise RuntimeError(f"{cmd[1]} exit {rc}")
    data_vol.commit()
    if refit:
        rc, out = sh([VENV, FAST_REFIT, "--chunks", "v2_frames:chunks", "--out", FAST_DIR,
                      "--fit-chunks", str(fit_chunks), "--check-chunks", str(check_chunks)], e)
        data_vol.commit()
        rep.append(out[-3000:])
        if rc not in (0, 1):
            raise RuntimeError(f"fast_refit exit {rc}")
    return "\n".join(rep)


def smoke_root() -> str:
    """train.py --smoke writes its made-up data root (smoke_data.make_root) into --data-root unless the
    root's smoke.json stamp matches: it must never write into the real data. So the tiny-model runs get
    a local root of links to the (read-only) volume's folders, with the stamp in place."""
    # smoke_data.VERSION, read from the file (this process has no numpy to import smoke_data with)
    version = int(re.search(r"^VERSION = (\d+)", Path(f"{REPO}/stages/02-base-vla/smoke_data.py").read_text(), re.M)[1])
    root = Path(WORK) / "smoke-root"
    root.mkdir(parents=True, exist_ok=True)
    for p in Path(OPI_DATA).iterdir():
        if not (root / p.name).exists():
            (root / p.name).symlink_to(p)
    (root / "smoke.json").write_text(json.dumps(dict(version=version, n_train_eps=24, n_val_eps=4, ep_len=16,
                                                     n_records=160, n_heldout=24, seed=0)))
    return str(root)


def smoke_cmd(run_id: str, *extra: str) -> list[str]:
    """The tiny model on the real slice: every v2 path, small and fast (train.py --smoke)."""
    return [VENV, TRAIN, "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--run-id", run_id,
            "--data-root", smoke_root(), "--v2-data", "v2_frames:source", "--allow-mix-drift", "--fast-dir", FAST_DIR,
            "--video-encoder", "wan", "--out", f"{WORK}/runs/{run_id}", "--page-out", f"{WORK}/page", *extra]


@app.function(image=image, volumes={DATA: data_ro}, secrets=secrets, cpu=8, memory=32768, timeout=2400)
def debug_remote(steps: int = 6, stop_at: int = 3) -> str:
    """CPU, 2 gloo processes: the tiny model with the real slice, FAST refit and Wan VAE; stop and resume."""
    e = env(HF_HUB_OFFLINE="1")
    log = Path(WORK) / "debug.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    base = ["--gpus", "2", "--steps", str(steps), "--val-every", "0", "--latent-check-frames", "4",
            "--latent-stats-frames", "64"]
    rc, out = sh(smoke_cmd("v2-smoke-dbg", *base, "--stop-at", str(stop_at)), e, log)
    if rc:
        return out[-6000:]
    rc, out2 = sh(smoke_cmd("v2-smoke-dbg", *base), e, log)
    return (out + out2)[-8000:]


# ---------------------------------------------------------------- GPUs

@app.function(image=image, gpu="L4:2", volumes={DATA: data_ro}, secrets=secrets, cpu=8, memory=32768, timeout=1200,
              single_use_containers=True)
def gpu_debug_remote(steps: int = 6, stop_at: int = 3) -> str:
    """2 x L4 (cheap): the NCCL gradient check, then the tiny model on CUDA with NCCL, the real Wan VAE
    and the real slice; stop at stop_at and resume."""
    e = env(HF_HUB_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log = Path(WORK) / "gpu-debug.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    rc, g = sh([VENV, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", NCCL_GRAD], e, log, 600)
    base = ["--gpus", "2", "--device", "cuda", "--steps", str(steps), "--val-every", "0", "--latent-check-frames", "16"]
    rc, out = sh(smoke_cmd("v2-smoke-gpudbg", *base, "--stop-at", str(stop_at)), e, log, 600)
    if rc:
        return g[-2000:] + out[-6000:]
    rc, out2 = sh(smoke_cmd("v2-smoke-gpudbg", *base), e, log, 600)
    return g[-1500:] + "\n" + (out + out2)[-7000:]


@app.function(image=image, gpu="L4", volumes={DATA: data_ro}, secrets=secrets, cpu=8, memory=32768, timeout=900,
              single_use_containers=True)
def latents_remote(n: int = 512) -> str:
    """1 x L4: per-source latent statistics against Bridge's, with Bridge's own noise floor and the
    online encoder against the Bridge cache (latent_compare.py)."""
    rc, out = sh([VENV, LATENT_COMPARE, "--n", str(n)], env(HF_HUB_OFFLINE="1"), None, 800)
    js = [line for line in out.splitlines() if line.startswith("{")]
    return js[-1] if js else out[-4000:]


def run_cmd(run_id: str, steps: int, *extra: str) -> list[str]:
    """V2.md section 6b's pilot command on 2 GPUs: random 4B weights, the slice, micro-batch 32."""
    return [VENV, TRAIN, "--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--gpus", "2", "--micro-batch", "32",
            "--init", "none", "--run-id", run_id, "--data-root", OPI_DATA, "--v2-data", "v2_frames:source", "--allow-mix-drift",
            "--fast-dir", FAST_DIR, "--steps", str(steps), "--log-every", "1", "--val-every", "0",
            "--ckpt-every-min", "100000", "--no-publish", "--out", f"{WORK}/runs/{run_id}",
            "--page-out", f"{WORK}/page", *extra]


def step_rows(run_id: str) -> dict[int, dict]:
    out = {}
    p = Path(WORK) / "page" / "runs" / run_id / "metrics.jsonl"
    if p.exists():
        for line in p.open():
            r = json.loads(line)
            if "loss" in r:
                out[r["step"]] = r
    return out


def keep_logs(tag: str):
    """The text outputs (logs, metrics, status) to the opi-runs volume under v2-smoke/<tag>/."""
    dst = Path(RUNS) / "v2-smoke" / tag
    dst.mkdir(parents=True, exist_ok=True)
    for p in Path(WORK).glob("*.log"):
        shutil.copy(p, dst / p.name)
    for p in (Path(WORK) / "page" / "runs").glob("*/*"):
        if p.is_file() and p.suffix in (".jsonl", ".json"):
            (dst / p.parent.name).mkdir(exist_ok=True)
            shutil.copy(p, dst / p.parent.name / p.name)
    runs_vol.commit()


def compare(a: dict, b: dict, steps) -> dict:
    """Largest difference of each logged loss term between two runs over the given steps."""
    worst, same = {}, True
    for s in steps:
        if s not in a or s not in b:
            return dict(missing_step=s)
        for k, v in a[s]["loss"].items():
            w = b[s]["loss"].get(k)
            if w is None or v is None:
                continue
            d = abs(v - w)
            same &= d == 0
            worst[k] = max(worst.get(k, 0.0), d / max(abs(v), 1e-12))
    return dict(bit_identical=same, worst_rel={k: f"{v:.2e}" for k, v in sorted(worst.items())})


@app.function(image=image, gpu="H100:2", volumes={DATA: data_ro, RUNS: runs_vol}, secrets=secrets, cpu=16,
              memory=163840, ephemeral_disk=512 * 1024, timeout=33 * 60, single_use_containers=True)
def h100_remote(steps: int = 16, stop_at: int = 10, check_frames: int = 256, budget_min: float = 31.0) -> dict:
    """2 x H100: (1) the NCCL gradient check; (2) a straight run of `steps` steps (speed, memory, encoder
    time, the latent check); (3) the same run stopped at `stop_at` (a sharded checkpoint), then (4)
    resumed to `steps`. (2) against (3) on the first steps is the GPU's own noise floor; (2) against (4)
    after the stop is the resume. Each part checks the time left and is skipped rather than cut off."""
    t0 = time.time()
    left = lambda: budget_min * 60 - (time.time() - t0)
    e = env(HF_HUB_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    Path(WORK).mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().replace("\n", "; ")
    say(f"GPUs: {gpu}")
    res: dict = dict(gpus=gpu)
    try:
        rc, g = sh([VENV, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", NCCL_GRAD], e,
                   Path(WORK) / "nccl-grad.log", 300)
        js = [line for line in g.splitlines() if line.startswith("{")]
        res["nccl_gradients"] = json.loads(js[-1]) if js else dict(exit=rc, tail=g[-1500:])
        say(f"gradient check: {res['nccl_gradients']}")

        t1 = time.time()
        rc, out = sh(run_cmd("v2-smoke-straight", steps, "--latent-check-frames", str(check_frames)), e,
                     Path(WORK) / "straight.log", max(60, left() - 60))
        extra: list[str] = []
        if rc and re.search(r"OutOfMemoryError|CUDA out of memory", out):
            # 2 GPUs hold 4 times the 8-GPU share of the sharded state (about 28 GB more): free the gathered
            # weights after each forward pass (about 9 GB) and try once more at the same micro-batch
            res["oom_at_mb32"] = [l.strip()[:300] for l in out.splitlines() if "out of memory" in l.lower()][:2]
            extra = ["--reshard-after-forward"]
            shutil.rmtree(Path(WORK) / "runs" / "v2-smoke-straight", ignore_errors=True)
            shutil.rmtree(Path(WORK) / "page" / "runs" / "v2-smoke-straight", ignore_errors=True)
            t1 = time.time()
            rc, out = sh(run_cmd("v2-smoke-straight", steps, "--latent-check-frames", str(check_frames), *extra), e,
                         Path(WORK) / "straight.log", max(60, left() - 60))
        res["straight"] = dict(exit=rc, minutes=round((time.time() - t1) / 60, 1), extra=extra)
        res["latent_check"] = [l.strip() for l in out.splitlines() if l.startswith(("latents ", "WARNING", "video targets"))]
        res["start_lines"] = [l.strip()[:300] for l in out.splitlines()
                              if l.startswith(("v2 robot mix", "v2:", "FAST", "parameters", "model", "image-text"))][:12]
        rows = step_rows("v2-smoke-straight")
        res["steps"] = {s: dict(loss=r["loss"], samples_per_s=r.get("samples_per_s"), peak_gib=r.get("peak_gib"),
                                video_encode_s=r.get("video_encode_s"), video_encoded_frames=r.get("video_encoded_frames"),
                                video_fallbacks=r.get("video_fallbacks"), video_share=r.get("video_share"))
                        for s, r in rows.items()}
        if rc:
            res["straight"]["tail"] = out[-4000:]
            return res
        need = (time.time() - t1) * 1.4 + 120       # the stopped and the resumed part take about as long together
        if left() < need:
            res["resume"] = f"skipped: {left() / 60:.1f} min left, about {need / 60:.1f} needed"
            return res
        t2 = time.time()
        rc, out = sh(run_cmd("v2-smoke-resume", steps, "--stop-at", str(stop_at), "--latent-check-frames", "0", *extra), e,
                     Path(WORK) / "stopped.log", max(60, left() - 30))
        ck = Path(WORK) / "runs" / "v2-smoke-resume" / "ckpt" / "sharded"
        res["stopped"] = dict(exit=rc, minutes=round((time.time() - t2) / 60, 1),
                              shards={p.name: round(p.stat().st_size / 1e9, 2) for p in sorted(ck.glob("*.pt"))})
        if rc:
            res["stopped"]["tail"] = out[-4000:]
            return res
        t3 = time.time()
        rc, out = sh(run_cmd("v2-smoke-resume", steps, "--latent-check-frames", "0", *extra), e, Path(WORK) / "resumed.log",
                     max(60, left() - 20))
        res["resumed"] = dict(exit=rc, minutes=round((time.time() - t3) / 60, 1),
                              line=next((l.strip() for l in out.splitlines() if l.startswith("resumed from")), None))
        if rc:
            res["resumed"]["tail"] = out[-4000:]
        b = step_rows("v2-smoke-resume")
        res["noise_floor_steps_1_to_stop"] = compare(rows, b, range(1, stop_at + 1))
        res["resume_steps_after_stop"] = compare(rows, b, range(stop_at + 1, steps + 1))
        res["resumed_steps"] = {s: r["loss"] for s, r in b.items() if s > stop_at}
        return res
    finally:
        res["minutes"] = round((time.time() - t0) / 60, 1)
        (Path(WORK) / "summary.json").write_text(json.dumps(res, indent=1, default=str))
        shutil.copy(Path(WORK) / "summary.json", Path(WORK) / "summary.log")
        keep_logs(time.strftime("%Y%m%d-%H%M"))


# ---------------------------------------------------------------- on the laptop

@app.local_entrypoint()
def prepare(fit_chunks: int = 50_000, check_chunks: int = 5_000, refit: bool = True):
    print(prepare_remote.remote(fit_chunks, check_chunks, refit))


@app.local_entrypoint()
def debug(steps: int = 6, stop_at: int = 3):
    print(debug_remote.remote(steps, stop_at))


@app.local_entrypoint()
def gpu_debug(steps: int = 6, stop_at: int = 3):
    print(gpu_debug_remote.remote(steps, stop_at))


@app.local_entrypoint()
def latents(n: int = 512):
    print(latents_remote.remote(n))


@app.local_entrypoint()
def h100(steps: int = 16, stop_at: int = 10, check_frames: int = 256, budget_min: float = 31.0):
    res = h100_remote.remote(steps, stop_at, check_frames, budget_min)
    print(json.dumps(res, indent=1, default=str))
