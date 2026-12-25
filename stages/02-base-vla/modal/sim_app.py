"""The stage-2 SimplerEnv evaluation (sim_eval.sh) on one Modal L40S, for when the cluster cannot
run it. README.md next to this file has the commands and the results.

  modal run stages/02-base-vla/modal/sim_app.py::smoke                       # random weights, 2 episodes
  modal run stages/02-base-vla/modal/sim_app.py::evaluate --ckpt s3-qwen3-1/out/final.pt --ema --publish

The container runs sim_eval.sh as it is: the policy server (sim_server.py, its own uv environment)
and the simulator client (the pipeline-check environment, SAPIEN 2 on Vulkan) on the one GPU.
Both environments, stage 1's overlay, the YCB pack and stats.json are baked into the image, so a
run starts at once. The L40S (48 GB) is the Modal card closest to the 48 GB card the first stage-2b
numbers came from; the server picks bf16 on it, as it did there.

Vulkan: Modal's GPU containers get the NVIDIA compute libraries and the Vulkan ICD file
(/etc/vulkan/icd.d/nvidia_icd.json) but not the graphics half of the driver (libGLX_nvidia,
libnvidia-glcore, libnvidia-glvkspirv, ...). Those must match the host driver exactly, so `prep`
(CPU) unpacks NVIDIA's driver package of that version into the opi-sim volume once, and each GPU
run copies them into the system library folder before preflight. A host with another driver
version unpacks its own (about a minute, once).

Where things go, all in the opi-sim volume (the GPU never downloads a checkpoint):
  nvidia/<driver version>/     the driver's userspace libraries
  ckpt/<run id>/<file>         checkpoints fetched from the run repository on Hugging Face (fetch, CPU)
  page/<run id>/               the run page folder pulled before an eval (so the client can add to it)
  evals/<label>/               out/ (outputs/stage2/<run id>/sim/<tag>/: results.json, GIFs, .npz),
                               page/ (the run page after the client's update), eval.log
`publish` (CPU) then pulls the run page again, merges the eval into it (clips, sim-eval-<tag>.json,
the eval line in metrics.jsonl), leak-scans the cleaned copies and pushes with box/hf_runs.py push,
which puts out/sim/<tag>/ and the run page files under <run id>/ in the run repository, as the box
does after an eval.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL_REPO = HERE.parents[2] if modal.is_local() else HERE
REPO = "/root/open-pi"
PC = "stages/00-set-the-table/pipeline-check"
SIM_EVAL = "stages/02-base-vla/sim_eval.sh"
SERVER = "stages/02-base-vla/sim_server.py"
HF_RUNS = "stages/02-base-vla/box/hf_runs.py"
PC_HOME = "/opt/openpizero"                  # the simulator environment, in the image
STATS_ROOT = "/opt/opi-data"                 # only datasets/bridge_jpeg/meta/stats.json, in the image
DATA = "/data"                               # the opi-data volume: the pinned LM and vision configs
HF_HOME = f"{DATA}/hf-home"
RUNS = "/runs"                               # the opi-runs volume (app.py), for fetch_volume only
SIM = "/sim"                                 # the opi-sim volume (above)
PRACTICE = "/practice"                       # the opi-sim-practice volume (tools/sim_practice), for run_gates only
BRIDGE_ROOT = f"{DATA}/open-pi-data"         # the full data root and the SOAR store of app.py, for run_gates only
SOAR = f"{DATA}/stage4/soar"
PRACTICE_STORE = f"{PRACTICE}/store/datasets/v2/sim_practice"
VALUE_GATES = "stages/02-base-vla/value_gates.py"
WORK = "/opi"                                # local disk
LIBDIR = "/usr/lib/x86_64-linux-gnu"
DRIVER = "620.70.10"                         # the L40S hosts' driver on 23 Dec 2026
DRIVER_URL = "https://us.download.nvidia.com/tesla/{v}/NVIDIA-Linux-x86_64-{v}.run"
GPU = "L40S"
LAVAPIPE_ICD = "/opt/vklayer/lvp_icd.json"   # Mesa's Vulkan on the CPU (a link to its ICD file)
EVAL_TIMEOUT_S = 2 * 3600                    # the full test is about 40 minutes of simulator
MAX_VARIANTS = 2                             # policy servers side by side on the L40S (13.4 GiB each)
VARIANT_STAGGER_S = 60

app = modal.App("open-pi-sim")
data_vol = modal.Volume.from_name("opi-data", version=2)
sim_vol = modal.Volume.from_name("opi-sim", create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name("opi-runs", version=2)
practice_vol = modal.Volume.from_name("opi-sim-practice", version=2)
secrets = [modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")]


def _code_ignore(p: Path) -> bool:
    s = p.as_posix()
    return "__pycache__" in s or s.endswith((".pyc", ".jpg", ".png", ".gif", ".mp4"))


VENV_HUB = "/opt/venv/hub/bin/python"
HF_USER = "tarat122"                         # hf_backup.USER: the owner of the run repository
UV_CACHE = "/opt/uv-cache"                   # the policy server's environment, built into the image
STATS_FETCH = ("from huggingface_hub import hf_hub_download; "
               "hf_hub_download('tarat122/open-pi-bridge-frames', 'datasets/bridge_jpeg/meta/stats.json', "
               f"repo_type='dataset', local_dir='{STATS_ROOT}')")

# The layer that lets SAPIEN's renderer start on lavapipe (vk_strip_layer.c): the loader accepts
# VK_KHR_external_semaphore_fd because the layer's manifest lists it, and the layer drops it.
LAYER_DIR = "/opt/vklayer"
LAYER = "VK_LAYER_OPI_strip_extensions"
LAYER_JSON = json.dumps({"file_format_version": "1.1.2", "layer": {
    "name": LAYER, "type": "GLOBAL", "library_path": f"{LAYER_DIR}/libopi_strip_layer.so", "api_version": "1.3.0",
    "implementation_version": "1", "description": "drops the device extensions the driver lacks",
    "device_extensions": [{"name": "VK_KHR_external_semaphore_fd", "spec_version": "1",
                           "entrypoints": ["vkGetSemaphoreFdKHR", "vkImportSemaphoreFdKHR"]}],
    "functions": {"vkGetInstanceProcAddr": "strip_GetInstanceProcAddr",
                  "vkGetDeviceProcAddr": "strip_GetDeviceProcAddr"}}})
CPU_RENDER_ENV = {"VK_ICD_FILENAMES": LAVAPIPE_ICD, "VK_LAYER_PATH": LAYER_DIR, "VK_INSTANCE_LAYERS": LAYER}

# Ubuntu 24.04 for Mesa 25 (Debian 12's lavapipe lacks features SAPIEN requires).
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("git", "curl", "ca-certificates", "unzip", "rsync", "procps", "build-essential", "libvulkan1",
                 "libvulkan-dev", "mesa-vulkan-drivers", "libgl1", "libegl1", "libglib2.0-0", "libx11-6", "libxext6",
                 "libxrender1", "libxi6")
    .pip_install("uv==0.12.13")
    .env({"UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "NVIDIA_DRIVER_CAPABILITIES": "all", "OPI_PC_HOME": PC_HOME, "OPI_DATA": STATS_ROOT})
    .add_local_file(HERE / "vk_strip_layer.c", f"{LAYER_DIR}/vk_strip_layer.c", copy=True)
    .run_commands(f"cd {LAYER_DIR} && gcc -shared -fPIC -O2 -Wall -o libopi_strip_layer.so vk_strip_layer.c",
                  f"echo '{LAYER_JSON}' > {LAYER_DIR}/opi_strip_layer.json",
                  f"ln -s $(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -1) {LAVAPIPE_ICD} && test -f {LAVAPIPE_ICD}")
    # 1. The simulator environment (sim_eval.sh --setup without the apt and stats parts).
    .add_local_dir(LOCAL_REPO / PC, f"{REPO}/{PC}", copy=True, ignore=_code_ignore)
    .run_commands(f"cd {REPO} && bash {PC}/setup.sh --steps clone,venv,overlay,ycb")
    # 2. The policy server's environment (uv's cached script environment) and the Hub tools.
    .add_local_file(LOCAL_REPO / SERVER, f"{REPO}/{SERVER}", copy=True)
    .add_local_file(LOCAL_REPO / HF_RUNS, f"{REPO}/{HF_RUNS}", copy=True)
    .run_commands(
        # uv run builds and caches the script's environment; the run stops at the first import of
        # the code, which comes in step 3, so its exit status does not matter here. Modal's build
        # sets UV_NO_CACHE and a PyPI mirror; both go, so sim_eval.sh's uv run finds this cache.
        f"cd {REPO} && (env -u UV_NO_CACHE -u UV_INDEX_URL UV_CACHE_DIR={UV_CACHE} uv run -q {SERVER} --help "
        f"> /dev/null 2>&1 || true) && ls {UV_CACHE}/environments-v2",
        f"cd {REPO} && uv venv -q /opt/venv/hub --python 3.12 && uv export -q --script {HF_RUNS} --no-hashes "
        f"> /tmp/req-hub.txt && uv pip install -q --python {VENV_HUB} -r /tmp/req-hub.txt",
        f"{VENV_HUB} -c \"{STATS_FETCH}\"")
    # 3. The code, last, so a code change rebuilds only this layer.
    .add_local_dir(LOCAL_REPO / "stages", f"{REPO}/stages", copy=True, ignore=_code_ignore)
    .add_local_dir(LOCAL_REPO / "tools", f"{REPO}/tools", copy=True, ignore=_code_ignore)
)


# ---------------------------------------------------------------- in the container

def say(*a):
    print(time.strftime("%H:%M:%S"), "sim-app:", *a, flush=True)


def hub_env() -> dict:
    """The private patterns go into the file hf_runs.py reads (mode 600, never printed)."""
    cfg = Path.home() / ".config" / "open-pi"
    cfg.mkdir(parents=True, exist_ok=True)
    os.chmod(cfg, 0o700)
    pat = cfg / "private-patterns.txt"
    text = os.environ.get("OPI_PRIVATE_PATTERNS_TEXT", "")
    if not text.strip():
        raise RuntimeError("no private patterns in the opi-private secret: nothing may be pushed")
    pat.write_text(text)
    os.chmod(pat, 0o600)
    env = {k: v for k, v in os.environ.items() if k != "OPI_PRIVATE_PATTERNS_TEXT"}
    env.update(OPI_PRIVATE_PATTERNS=str(pat), OPI_LEAK_PATTERNS=str(pat), OPI_PUSH_STATE=f"{WORK}/push-state.json",
               HF_XET_CACHE=f"{WORK}/xet-cache")
    return env


def hf_runs(env: dict, *args: str):
    rc = subprocess.run([VENV_HUB, HF_RUNS, *args], cwd=REPO, env=env).returncode
    if rc:
        raise RuntimeError(f"hf_runs.py {args[0]} exit {rc}")


def unpack_driver(version: str) -> Path:
    """The driver package's userspace libraries (lib*.so.<version>) in nvidia/<version>/."""
    dest = Path(SIM) / "nvidia" / version
    if (dest / ".ok").exists():
        return dest
    if not re.fullmatch(r"\d+\.\d+(\.\d+)?", version):
        raise ValueError(f"odd driver version {version!r}")
    t0 = time.time()
    run, tmp = Path(WORK) / f"nvidia-{version}.run", Path(WORK) / f"nvidia-{version}"
    run.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sfL", "-o", str(run), DRIVER_URL.format(v=version)], check=True)
    subprocess.run(["sh", str(run), "--extract-only", "--target", str(tmp)], check=True, stdout=subprocess.DEVNULL)
    dest.mkdir(parents=True, exist_ok=True)
    libs = sorted(p for p in tmp.glob(f"lib*.so.{version}") if p.is_file())
    for p in libs:
        shutil.copy2(p, dest / p.name)
    for p in tmp.glob("*.json"):              # the ICD and EGL vendor files, for reference
        shutil.copy2(p, dest / p.name)
    (dest / ".ok").write_text(f"{len(libs)} libraries\n")
    sim_vol.commit()
    shutil.rmtree(tmp, ignore_errors=True)
    run.unlink(missing_ok=True)
    say(f"unpacked {len(libs)} libraries of driver {version} in {time.time() - t0:.0f} s")
    return dest


def install_graphics():
    """Put the graphics half of the host's driver where the Vulkan loader finds it."""
    version = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.split("\n")[0].strip()
    src = unpack_driver(version)
    n = 0
    for p in src.glob("lib*.so.*"):
        if not (Path(LIBDIR) / p.name).exists():
            shutil.copy2(p, Path(LIBDIR) / p.name)
            n += 1
    subprocess.run(["ldconfig"], check=True)
    icd = Path("/etc/vulkan/icd.d/nvidia_icd.json")
    if not icd.exists():
        icd.parent.mkdir(parents=True, exist_ok=True)
        icd.write_text(json.dumps({"file_format_version": "1.0.0",
                                   "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}))
    say(f"driver {version}: {n} graphics libraries added")


VKCHECK = r"""
import os, sys, time
import numpy as np
import sapien.core as sapien
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
sapien.SapienRenderer.set_log_level("info")
for kw in (dict(offscreen_only=True), dict(offscreen_only=True, device="cpu")):
    try:
        sapien.SapienRenderer(**kw)
        print("vkcheck: renderer OK with", kw, flush=True)
    except Exception as e:
        print("vkcheck: renderer failed with", kw, e, flush=True)
t0 = time.time()
env = simpler_env.make("widowx_carrot_on_plate")
obs, _ = env.reset(options={"obj_init_options": {"episode_id": 0}})
print(f"vkcheck: env made and reset in {time.time() - t0:.1f} s", flush=True)
t0 = time.time()
for i in range(30):
    obs, *_ = env.step(np.zeros(7))
img = get_image_from_maniskill2_obs_dict(env, obs)
dt = (time.time() - t0) / 30
print(f"vkcheck: {dt * 1000:.0f} ms per env step, image {img.shape} std {img.std():.1f}", flush=True)
np.save(sys.argv[1], img)
"""


@app.function(image=image, gpu=GPU, volumes={SIM: sim_vol}, cpu=16, memory=16384, timeout=900,
              single_use_containers=True)
def vkcheck(icd: str = "nvidia") -> str:
    """GPU, a few minutes: what the Vulkan loader and SAPIEN see, and the simulator's speed with
    the NVIDIA driver (icd=nvidia) or Mesa's CPU renderer (icd=lavapipe)."""
    if icd == "nvidia":
        install_graphics()
    files = {"nvidia": "/etc/vulkan/icd.d/nvidia_icd.json", "lavapipe": LAVAPIPE_ICD}
    env = dict(os.environ, VK_LOADER_DEBUG="error,warn", **(CPU_RENDER_ENV if icd == "lavapipe" else {}),
               VK_ICD_FILENAMES=files[icd])
    r = subprocess.run([f"{PC_HOME}/venv/bin/python", "-c", VKCHECK, f"{WORK}-frame-{icd}.npy"], capture_output=True,
                       text=True, env=env, cwd=f"{PC_HOME}")
    return f"$ simulator with the {icd} ICD (exit {r.returncode})\n" + r.stdout[-3000:] + r.stderr[-4000:]


FRAME = r"""
import sys
import imageio
import numpy as np
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
env = simpler_env.make(sys.argv[1])          # as preflight.check_render: layout 0, one zero step
obs, info = env.reset(options={"obj_init_options": {"episode_id": 0}})
obs, *_ = env.step(np.zeros(7))
imageio.imwrite(sys.argv[2], get_image_from_maniskill2_obs_dict(env, obs))
"""


@app.function(image=image, volumes={SIM: sim_vol}, cpu=8, memory=8192, timeout=600)
def frame(task: str = "widowx_carrot_on_plate") -> str:
    """CPU only: preflight's first frame of a task through lavapipe, to frames/<task>-lavapipe.png,
    for a side-by-side with a frame the NVIDIA driver drew."""
    dest = Path(SIM) / "frames" / f"{task}-lavapipe.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([f"{PC_HOME}/venv/bin/python", "-c", FRAME, task, str(dest)], check=True, cwd=PC_HOME,
                   env=dict(os.environ, **CPU_RENDER_ENV))
    sim_vol.commit()
    return str(dest)


@app.function(image=image, volumes={SIM: sim_vol}, cpu=2, memory=4096, timeout=1200)
def prep(version: str = DRIVER):
    """CPU: unpack a driver version's libraries into the volume (once per version)."""
    unpack_driver(version)


CKPT_INFO = r"""
import json, pickle, sys, zipfile
class Stub:                      # stands in for every torch object; only plain values are read
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return Stub()
    def __setstate__(self, state): pass
class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("builtins", "collections", "datetime", "pathlib", "argparse", "types"):
            return super().find_class(module, name)
        return Stub
    def persistent_load(self, pid):
        return None
z = zipfile.ZipFile(sys.argv[1])
pkl = next(n for n in z.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
ck = Reader(z.open(pkl)).load()
ee = ck.get("eval_ema") if isinstance(ck.get("eval_ema"), dict) else {}
print(json.dumps(dict(step=ck.get("step"), keys=sorted(k for k in ck if isinstance(k, str)),
                      eval_ema="shadow" in ee, eval_ema_decay=ee.get("decay"),
                      final_ema="ema" in ck and "ema_info" in ck, stage=(ck.get("args") or {}).get("stage"),
                      video=(ck.get("args") or {}).get("video"))))
"""


def ckpt_info(path: Path) -> dict:
    """The step, the stage and which EMA weights a checkpoint holds, read from its pickle alone."""
    r = subprocess.run([VENV_HUB, "-c", CKPT_INFO, str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


@app.function(image=image, volumes={SIM: sim_vol}, secrets=secrets, cpu=4, memory=8192, timeout=3600)
def fetch(path: str, page: bool = True, force: bool = False) -> dict:
    """CPU: one checkpoint file of the run repository into ckpt/<run id>/ (force: again, e.g. a
    ckpt/latest.pt that has moved on), and (page) the run's page folder into page/<run id>/.
    Returns its path in the volume and what it holds (ckpt_info)."""
    env = hub_env()
    run_id, name = path.split("/")[0], Path(path).name
    dest = Path(SIM) / "ckpt" / run_id / name
    if dest.exists() and not force:
        say(f"{path} already in the volume ({dest.stat().st_size / 1e9:.2f} GB)")
    else:
        t0 = time.time()
        part = dest.with_name(dest.name + ".part")
        hf_runs(env, "get", "--path", path, "--dest", str(part))
        os.replace(part, dest)
        say(f"fetched {path} in {time.time() - t0:.0f} s")
    info = ckpt_info(dest)
    say(f"{name}: step {info['step']}, stage {info['stage']}, video {info['video']}, eval_ema {info['eval_ema']} "
        f"(decay {info['eval_ema_decay']}), final ema {info['final_ema']}, {dest.stat().st_size / 1e9:.2f} GB")
    if page:
        pull_page(env, run_id, Path(SIM) / "page" / run_id)
    sim_vol.commit()
    return dict(path=str(dest), size_gb=round(dest.stat().st_size / 1e9, 2), **info)


@app.function(image=image, volumes={SIM: sim_vol, RUNS: runs_vol.read_only()}, cpu=4, memory=8192, timeout=3600)
def fetch_volume(path: str) -> dict:
    """CPU: a checkpoint of a run whose weights stay on the opi-runs volume (app.py run --private), for
    example s4-qwen3-1/out/weights-step022000.pt, into ckpt/<run id>/. The run's copy is only read."""
    run_id, src = path.split("/")[0], Path(RUNS) / path
    dest = Path(SIM) / "ckpt" / run_id / src.name
    if not src.exists():
        raise RuntimeError(f"no {path} on the opi-runs volume")
    if not dest.exists() or dest.stat().st_size != src.stat().st_size or src.name == "latest.pt":
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        shutil.copyfile(src, part)
        os.replace(part, dest)
        sim_vol.commit()
    return dict(path=str(dest), size_gb=round(dest.stat().st_size / 1e9, 2), **ckpt_info(dest))


PULL_PAGE = r"""
import json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, "stages/02-base-vla/box")
import hf_runs as H
from huggingface_hub import hf_hub_download
run, dest = sys.argv[1], Path(sys.argv[2])
shutil.rmtree(dest, ignore_errors=True)
pre = f"{run}/run-page/"
files = [f for f in H.api().list_repo_files(H.RUNS_REPO) if f.startswith(pre)]
pulled = {}
for f in files:
    t = dest / f[len(pre):]
    t.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(hf_hub_download(H.RUNS_REPO, f, token=H.token(), local_dir=t.parent / ".pull"))
    os.replace(tmp, t)
    shutil.rmtree(t.parent / ".pull", ignore_errors=True)
    pulled[f] = [t.stat().st_size, t.stat().st_mtime_ns]
if len(sys.argv) > 3:      # mark them as on the Hub, so the next push sends only what changed
    st = Path(sys.argv[3])
    s = json.loads(st.read_text()) if st.exists() else {}
    s.setdefault(H.RUNS_REPO, {}).update(pulled)
    st.write_text(json.dumps(s))
print(f"pulled {len(files)} run page files of {run}")
"""


def pull_page(env: dict, run_id: str, dest: Path, state: str | None = None):
    args = [VENV_HUB, "-c", PULL_PAGE, run_id, str(dest)] + ([state] if state else [])
    subprocess.run(args, cwd=REPO, env=env, check=True)


@app.function(image=image, volumes={SIM: sim_vol}, secrets=secrets, cpu=2, memory=4096, timeout=900)
def page_pull(run_id: str):
    """CPU: the run page folder alone into page/<run id>/."""
    pull_page(hub_env(), run_id, Path(SIM) / "page" / run_id)
    sim_vol.commit()


RENDERERS = {"cpu": "Mesa lavapipe (Vulkan on the CPU, through vk_strip_layer.c); the policy on the GPU",
             "nvidia": "the NVIDIA Vulkan driver"}


@app.function(image=image, gpu=GPU, volumes={SIM: sim_vol, DATA: data_vol}, cpu=16, memory=65536,
              timeout=EVAL_TIMEOUT_S, single_use_containers=True)
def run_eval(ckpt: str, run_id: str, label: str, client_args: list[str], ema: bool = False,
             page: bool = False, renderer: str = "cpu", variants: list[list[str]] | None = None) -> dict:
    """GPU: sim_eval.sh [--ema] CKPT --run-id RUN_ID [client args]. ckpt is random:<lm> or a path
    in the volume. With page, the client updates a copy of page/<run id>/. Everything it writes
    goes to evals/<label>/ in the volume.

    variants: up to MAX_VARIANTS client configurations run side by side, each as its own
    sim_eval.sh (its own policy server, port and simulator) with client_args + the variant's
    arguments, e.g. [["--ensemble", "adaptive"], ["--ensemble", "vote"]]. Each server holds 13.4 GiB
    of the L40S's 44.4, so two fit; the simulator draws on the CPU, and the two runs share the card.
    Each variant needs its own output tag (a different --ensemble, suite or inference option gives
    one). sim_eval.sh hands a variant's --center-crop to its own server."""
    t0 = time.time()
    variants = variants or [[]]
    if len(variants) > MAX_VARIANTS or (page and len(variants) > 1):
        raise ValueError(f"at most {MAX_VARIANTS} variants, and the run page only with one")
    env = {k: v for k, v in os.environ.items() if k not in ("UV_NO_CACHE", "UV_INDEX_URL")}
    env.update(HF_HOME=HF_HOME, HF_HUB_OFFLINE="1", UV_CACHE_DIR=UV_CACHE)
    if renderer == "nvidia":       # needs Modal's "graphics" GPU capability, off in our workspace
        install_graphics()
    else:
        env.update(CPU_RENDER_ENV)
    out_root = Path(REPO) / "outputs" / "stage2" / run_id
    page_root = Path(WORK) / "page"
    args = ["bash", SIM_EVAL] + (["--ema"] if ema else []) + [ckpt, "--run-id", run_id]
    if page:
        base = Path(SIM) / "page" / run_id
        if not (base / "run.json").exists():
            raise RuntimeError(f"no run page for {run_id} in the volume (fetch pulls it)")
        shutil.copytree(base, page_root / "runs" / run_id)
        args += ["--page-out", str(page_root)]
    args += client_args
    # HF_HOME (above): the pinned tokenizer and model configs from the opi-data volume, read only.
    procs, logs, readers = [], [], []
    for i, v in enumerate(variants):
        if i:      # the first server is loading the 2.5B weights in host memory; let it get to the card
            time.sleep(VARIANT_STAGGER_S)
        pre = f"[v{i + 1}] " if len(variants) > 1 else ""
        say(f"running {pre}" + " ".join(args[1:] + v))
        p = subprocess.Popen(args + v, cwd=REPO, env=dict(env, OPI_SIM_PORT=str(20123 + i)), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines: list[str] = []

        def pump(p=p, lines=lines, pre=pre):
            for line in p.stdout:
                sys.stdout.write(pre + line)
                lines.append(pre + line)
        th = threading.Thread(target=pump, daemon=True)
        th.start()
        procs.append(p), logs.append(lines), readers.append(th)
    codes = [p.wait() for p in procs]
    for th in readers:
        th.join(timeout=30)
    rc = max(codes, key=abs)
    log_lines = [line for lines in logs for line in lines]
    # The renderer is part of the record: the cluster's numbers come from the NVIDIA driver.
    new = list(out_root.glob("sim/*/results.json"))
    tags = {f.parent.name for f in new}
    for f in new + [page_root / "runs" / run_id / f"sim-eval-{t}.json" for t in tags]:
        try:
            d = json.loads(f.read_text())
            d["renderer"] = RENDERERS[renderer]
            f.write_text(json.dumps(d, indent=1) + "\n")
        except (OSError, ValueError) as e:
            say(f"could not note the renderer in {f.name}: {type(e).__name__}")
    dest = Path(SIM) / "evals" / label
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    (dest / "eval.log").write_text("".join(log_lines))
    if out_root.exists():
        shutil.copytree(out_root, dest / "out" / run_id)
    if page and (page_root / "runs" / run_id).exists():
        shutil.copytree(page_root / "runs" / run_id, dest / "page" / run_id)
    logs_dir = Path(REPO) / "outputs" / "stage2" / "sim-logs"      # and the written texts of --reason
    for f in [*logs_dir.glob("server-*.log"), *logs_dir.glob("texts-*.jsonl")]:
        shutil.copy2(f, dest / f.name)
    for f in (Path(REPO) / "outputs" / "stage2" / "sim-preflight").glob("*/preflight_*"):
        shutil.copy2(f, dest / f.name)
    sim_vol.commit()
    res = sorted((dest / "out" / run_id).glob("sim/*/results.json"))
    runs = []
    for f in res:
        r = json.loads(f.read_text())
        runs.append(dict(tag=r["tag"], mean=r["mean_success"], episodes=r["episodes_total"],
                         tasks={t: v["success"] for t, v in r["tasks"].items()},
                         successes={t: v["successes"] for t, v in r["tasks"].items()},
                         ensemble=r.get("ensemble", "none"), query_every=r.get("query_every"), alpha=r.get("alpha"),
                         gripper_rule=r.get("gripper_rule"),
                         **{k: r.get(k) for k in ("noise", "gripper_hysteresis", "center_crop", "max_steps", "best_of")},
                         sim_minutes=round(r["wall_seconds"] / 60, 1), weights=r.get("weights"),
                         precision=r["server"]["precision"], step=r["checkpoint"]["step"], timing=r.get("timing"),
                         results=str(f.relative_to(SIM))))
    summary = dict(runs[-1]) if runs else {}
    if len(runs) > 1:
        summary = {"runs": runs}
    return dict(exit=rc, exits=codes, label=label, renderer=renderer, minutes=round((time.time() - t0) / 60, 1),
                **summary)


@app.function(image=image, gpu=GPU, volumes={SIM: sim_vol, DATA: data_vol.read_only(), PRACTICE: practice_vol.read_only()},
              cpu=8, memory=65536, timeout=45 * 60, single_use_containers=True)
def run_gates(ckpt: str, label: str, ema: bool = True, extra: list[str] | None = None) -> dict:
    """GPU: value_gates.py on a checkpoint in the opi-sim volume. The report stays in evals/<label>/ there."""
    t0 = time.time()
    # value_gates.py needs exactly the policy server's packages, which the image already holds.
    found = sorted(Path(UV_CACHE).glob("environments-v2/sim-server-*/bin/python"))
    if not found:
        raise RuntimeError("the image has no policy server environment")
    dest = Path(SIM) / "evals" / label
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    env = dict(os.environ, HF_HOME=HF_HOME, HF_HUB_OFFLINE="1", OPI_DATA=BRIDGE_ROOT)
    cmd = [str(found[0]), VALUE_GATES, "--ckpt", ckpt, *(["--ema"] if ema else []), "--soar", SOAR,
           "--practice", PRACTICE_STORE, "--out", str(dest / "value-gates.json"), *(extra or [])]
    say("running " + " ".join(cmd[1:]))
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    with open(dest / "gates.log", "w") as log:
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
    rc = p.wait()
    sim_vol.commit()
    f = dest / "value-gates.json"
    return dict(exit=rc, label=label, minutes=round((time.time() - t0) / 60, 1),
                report=json.loads(f.read_text()) if f.exists() else None)


MERGE = r"""
import json, os, shutil, sys
from pathlib import Path
mine, fresh, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
step = int(tag[4:10])
ENS = ("ensemble", "query_every", "alpha", "ensemble_horizon", "vote_tau", "gripper_rule")   # as sim_eval.same_ensemble
OPT = {"noise": "fresh", "gripper_hysteresis": None, "center_crop": 1.0, "max_steps": None, "best_of": 1}   # as sim_eval.OPTION_DEFAULTS
def set_options(d):
    return {k: d[k] for k, v in OPT.items() if d.get(k, v) != v}
def same_ensemble(a, b):
    if set_options(a) != set_options(b):
        return False
    if a.get("ensemble", "none") == "none" and b.get("ensemble", "none") == "none":
        return True
    return all(a.get(k) == b.get(k) for k in ENS)
summ = json.loads((mine / f"sim-eval-{tag}.json").read_text())
mine_ens = {k: summ.get(k) for k in ENS} if summ.get("ensemble", "none") != "none" else {}
mine_ens.update(set_options(summ))
# The clips (not those of a run with an ensemble or another option, as sim_eval.update_run_page) and the summary of this eval.
shutil.copy2(mine / f"sim-eval-{tag}.json", fresh / f"sim-eval-{tag}.json")
rollouts = []
if not mine_ens:
    src = mine / "samples" / f"step{step:06d}"
    (fresh / "samples" / src.name).mkdir(parents=True, exist_ok=True)
    for g in src.glob("sim-*.gif"):
        shutil.copy2(g, fresh / "samples" / src.name / g.name)
    # This step's rollouts in samples/index.json, as sim_eval.update_run_page writes them.
    mi = json.loads((mine / "samples" / "index.json").read_text())
    rollouts = next(c for c in mi["checkpoints"] if c["step"] == step)["rollouts"]
    fp = fresh / "samples" / "index.json"
    idx = json.loads(fp.read_text()) if fp.exists() else {"checkpoints": []}
    cps = idx.setdefault("checkpoints", [])
    cp = next((c for c in cps if c.get("step") == step), None)
    if cp is None:
        cp = {"step": step, "examples": [], "rollouts": []}
        cps.append(cp)
        cps.sort(key=lambda c: c["step"])
    cp["rollouts"] = rollouts
    fp.write_text(json.dumps(idx, indent=1) + "\n")
# The eval line in metrics.jsonl (an earlier line of the same eval is replaced).
line = None
for raw in (mine / "metrics.jsonl").read_text().splitlines():
    try:
        row = json.loads(raw)
    except ValueError:
        continue
    ev = row.get("eval") or {}
    if (row.get("step") == step and ev.get("sim", "").startswith("original SimplerEnv") and ev.get("protocol")
            and same_ensemble(ev, mine_ens)):
        line = row
if line is None:
    sys.exit("no eval line for this step in the eval's metrics.jsonl")
mf = fresh / "metrics.jsonl"
keep = []
for raw in (mf.read_text().splitlines() if mf.exists() else []):
    try:
        row = json.loads(raw)
    except ValueError:
        continue
    ev = row.get("eval") or {}
    if (row.get("step") == step and ev.get("sim") == line["eval"]["sim"] and ev.get("protocol") == line["eval"]["protocol"]
            and same_ensemble(ev, line["eval"])):
        continue
    keep.append(raw)
keep.append(json.dumps(line))
mf.write_text("".join(l + "\n" for l in keep))
print(f"merged {tag}: {len(rollouts)} clips, eval line mean {line['eval']['success']}")
"""

SCAN = r"""
import re, subprocess, sys
from pathlib import Path
sys.path.insert(0, "stages/02-base-vla/box")
import hf_runs as H
cl = H.Cleaner()
if not cl.have_patterns:
    sys.exit("no private patterns")
roots, scan = [Path(p) for p in sys.argv[2:]], Path(sys.argv[1])
n = 0
for root in roots:
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() in H.AS_IS or ".pull" in p.parts:
            continue
        t = scan / root.name / p.relative_to(root)
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text(cl.text(p.read_text(errors="replace")))
        n += 1
hits = 0
for name, f in (("tools/leak_patterns.txt", Path("tools/leak_patterns.txt")), ("the private pattern file", H.PATTERNS)):
    for i, pat in enumerate(f.read_text().splitlines(), 1):
        pat = pat.strip()
        if not pat or pat.startswith("#"):
            continue
        r = subprocess.run(["grep", "-E", "-i", "-r", "-l", "-e", pat, str(scan)], capture_output=True, text=True,
                           env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
        if r.returncode > 1:
            print(f"leak scan: {name} line {i} is not a valid pattern"); hits += 1
        elif r.stdout.strip():
            for hit in r.stdout.split():
                print(f"leak scan: {Path(hit).relative_to(scan)} matches {name} line {i}")
            hits += 1
print(f"leak scan: {n} text files (cleaned as hf_runs.py cleans them), {hits} patterns matched")
sys.exit(2 if hits else 0)
"""


@app.function(image=image, volumes={SIM: sim_vol}, secrets=secrets, cpu=2, memory=8192, timeout=1800)
def publish_remote(label: str, run_id: str, dry_run: bool = False) -> str:
    """CPU: merge evals/<label>/ into a fresh pull of the run page, leak-scan the cleaned text files,
    then push out/sim/<tag>/ and the run page with hf_runs.py push (dry_run: everything but the push)."""
    env = hub_env()
    src = Path(SIM) / "evals" / label
    res = sorted((src / "out" / run_id).glob("sim/*/results.json"))
    if not res:
        raise RuntimeError(f"no results.json under evals/{label}")
    tag = res[-1].parent.name
    out = Path(WORK) / "out" / run_id
    shutil.copytree(res[-1].parent, out / "sim" / tag)
    page = Path(WORK) / "page" / run_id
    pull_page(env, run_id, page, env["OPI_PUSH_STATE"])
    subprocess.run([VENV_HUB, "-c", MERGE, str(src / "page" / run_id), str(page), tag], cwd=REPO, env=env,
                   check=True)
    r = subprocess.run([VENV_HUB, "-c", SCAN, f"{WORK}/scan", str(out), str(page)], cwd=REPO, env=env,
                       capture_output=True, text=True)
    report = r.stdout + r.stderr[-2000:]
    print(report, flush=True)
    if r.returncode:
        raise RuntimeError("the leak scan matched or failed; nothing was pushed\n" + report)
    st = json.loads(Path(env["OPI_PUSH_STATE"]).read_text()).get(f"{HF_USER}/open-pi-runs", {})
    files = {f"{run_id}/out/{q.relative_to(out).as_posix()}" for q in out.rglob("*") if q.is_file()}
    files |= {f"{run_id}/run-page/{q.relative_to(page).as_posix()}" for q in page.rglob("*") if q.is_file()
              and st.get(f"{run_id}/run-page/{q.relative_to(page).as_posix()}") != [q.stat().st_size, q.stat().st_mtime_ns]}
    report += f"to push: {len(files)} files: " + ", ".join(sorted(f for f in files if not f.endswith(".npz")))[:1500] + "\n"
    if dry_run:
        return report + "dry run: nothing pushed"
    hf_runs(env, "push", "--run-id", run_id, "--out", str(out), "--page", str(page))
    return report + f"pushed {run_id}/out/sim/{tag}/ and the run page"


# ---------------------------------------------------------------- on the laptop

@app.local_entrypoint()
def smoke(episodes: int = 2, renderer: str = "cpu", page_run: str = "", variants: str = ""):
    """Random weights, the carrot task, a few episodes: preflight, the server and the client. With
    --page-run RUN, the client also writes into a copy of RUN's run page, and the publish step runs
    as a dry run (merge and leak scan, no push). --variants "A;B": two client configurations side
    by side, as evaluate's (e.g. "--ensemble adaptive;--ensemble vote")."""
    vs = [v.split() for v in variants.split(";")] if variants else None
    if vs and page_run:
        raise SystemExit("--variants without --page-run")
    if renderer == "nvidia":
        prep.remote()
    if page_run:
        page_pull.remote(page_run)
    label = f"smoke-random-{renderer}" + ("-page" if page_run else "") + ("-variants" if vs else "")
    res = run_eval.with_options(timeout=1200).remote(
        "random:qwen3", page_run or "s2-sim-random", label,
        ["--tasks", "widowx_carrot_on_plate", "--episodes", str(episodes), "--videos", "none"]
        + ([] if page_run else ["--no-page"]), renderer=renderer, page=bool(page_run), variants=vs)
    print(json.dumps(res, indent=1))
    if page_run and res["exit"] == 0:
        print(publish_remote.remote(label, page_run, dry_run=True))


@app.local_entrypoint()
def evaluate(ckpt: str, ema: bool = False, publish: bool = False, label: str = "", extra: str = "",
             renderer: str = "cpu", step: int = -1, force: bool = False, variants: str = "", minutes: int = 0, from_volume: bool = False):
    """The official test (4 tasks x 24 layouts x seed 0) of a checkpoint in the run repository,
    e.g. --ckpt s3-qwen3-1/out/final.pt --ema. --publish puts the results in the run folder on the
    Hub; without it they stay in the volume (evals/<label>/). --extra: more client arguments.
    --variants "A;B": two client configurations side by side in one container, each with --extra
    plus its own arguments, e.g. --variants "--ensemble adaptive;--ensemble vote" (no --publish).
    An empty one is the plain policy: --variants ";--best-of 8".
    --minutes: a stricter time limit for the GPU container than EVAL_TIMEOUT_S.
    --from-volume: the checkpoint is on the opi-runs volume, as those of a private run (stage 4); its
    results stay in the opi-sim volume, so no --publish."""
    if from_volume and publish:
        raise SystemExit("--from-volume is for private runs: no --publish")
    run_id = ckpt.split("/")[0]
    label = label or re.sub(r"[^a-z0-9-]+", "-", f"{run_id}-{Path(ckpt).stem}-{'ema' if ema else 'raw'}-l40s".lower())
    if renderer == "nvidia":
        prep.remote()
    got = fetch_volume.remote(ckpt) if from_volume else fetch.remote(ckpt, page=publish, force=force)
    print(json.dumps(got))
    if step >= 0 and got["step"] != step:
        raise SystemExit(f"{ckpt} is at step {got['step']}, not {step}; nothing evaluated")
    if ema and not (got["eval_ema"] or got["final_ema"]):
        raise SystemExit(f"{ckpt} holds no evaluation EMA")
    path = got["path"]
    args = extra.split() if extra else []     # the client's defaults otherwise, as on the cluster
    vs = [v.split() for v in variants.split(";")] if variants else None
    if publish and any(a.split("=")[0] == "--max-steps" for a in args):
        raise SystemExit("--max-steps is not the official protocol: its results stay off the run page, so no --publish")
    if vs and publish:
        raise SystemExit("--variants runs stay in the volume: run the chosen setting alone with --publish")
    fn = run_eval.with_options(timeout=minutes * 60) if minutes else run_eval
    res = fn.remote(path, run_id, label, args + ([] if publish else ["--no-page"]), ema=ema, page=publish,
                    renderer=renderer, variants=vs)
    print(json.dumps(res, indent=1))
    if res["exit"] != 0:
        raise SystemExit("the eval failed; nothing was published")
    if publish:
        print(publish_remote.remote(label, run_id))


@app.local_entrypoint()
def gates(ckpt: str, raw: bool = False, label: str = "", step: int = -1, minutes: int = 0, extra: str = ""):
    """The value expert's four checks (value_gates.py) on a checkpoint of the opi-runs volume, e.g.
    --ckpt s4-qwen3-1/out/weights-step024000.pt, with its EMA weights unless --raw. Everything stays
    in the opi-sim volume (evals/<label>/)."""
    run_id = ckpt.split("/")[0]
    label = label or re.sub(r"[^a-z0-9-]+", "-", f"{run_id}-{Path(ckpt).stem}-gates-{'raw' if raw else 'ema'}".lower())
    got = fetch_volume.remote(ckpt)
    print(json.dumps(got))
    if step >= 0 and got["step"] != step:
        raise SystemExit(f"{ckpt} is at step {got['step']}, not {step}; nothing checked")
    fn = run_gates.with_options(timeout=minutes * 60) if minutes else run_gates
    res = fn.remote(got["path"], label, ema=not raw, extra=extra.split() if extra else None)
    print(json.dumps(res, indent=1))
    if res["exit"] != 0:
        raise SystemExit("the checks did not finish")


@app.local_entrypoint()
def publish(label: str, run_id: str):
    print(publish_remote.remote(label, run_id))


@app.local_entrypoint()
def vulkan_check(icd: str = "nvidia"):
    print(vkcheck.remote(icd))


@app.local_entrypoint()
def get(ckpt: str, page: bool = False, force: bool = False):
    """CPU only: fetch a checkpoint (and the run page) into the volume ahead of an eval."""
    print(json.dumps(fetch.remote(ckpt, page=page, force=force), indent=1))


@app.local_entrypoint()
def first_frame(task: str = "widowx_carrot_on_plate"):
    print(frame.remote(task))
