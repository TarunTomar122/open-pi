"""The gates before run v2's launch, on the full stores of every source, on Modal (stages/06-v2-data/README.md,
"Launch checklist"):

  modal run --detach stages/02-base-vla/modal/v2_gates.py::pull      # CPU: the stores that are not in the volume yet
  modal run stages/02-base-vla/modal/v2_gates.py::bcz                # CPU, once: the bc_z store to the present converter, its statistics
  modal run --detach stages/02-base-vla/modal/v2_gates.py::filters   # CPU: the quality lists and the SO-100 calibration
  modal run --detach stages/02-base-vla/modal/v2_gates.py::latents   # 1 x L4: every source's Wan latent statistics
  modal run --detach stages/02-base-vla/modal/v2_gates.py::fast      # CPU: the FAST refit, checked robot by robot and source by source
  modal run --detach stages/02-base-vla/modal/v2_gates.py::codes     # CPU: Bridge's precomputed FAST codes (v1's tokenizer)
  modal run --detach stages/02-base-vla/modal/v2_gates.py::hours     # CPU: the hours table
  modal run --detach stages/02-base-vla/modal/v2_gates.py::smoke     # 1 x L4: train.py --smoke, every guard on

Run them in this order: each reads what the ones before it wrote. The results are under open-pi-data/v2-gates/derived in
the opi-data volume (v2-quality, fast/<FAST>, reports); latent_stats.json goes into each store's meta folder.
Nothing is sent to Hugging Face. Start a detached run with nohup and a log file, never inside a timeout.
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
DATA = "/data"
BASE = f"{DATA}/open-pi-data"                 # the sets the stage-3 app and the packers left in the volume
GATES = f"{BASE}/v2-gates"                    # what this app adds: the pulled stores and the results
ROOT = "/opi/data"                            # a container's data root: links into the volume
OWNER = "tarat122"
FAST = "v2-scale10-v1024-split-clip2-sym"     # the refit with symmetric action scales (26 Dec); v2-scale10-v1024-split-clip2 of 25 Dec is refused under them
BRIDGE_FAST = "scale10-v1024"                 # v1's Bridge tokenizer, for the precomputed codes (--v2-data bridge and v1)
# The launch's loader settings (V2.md, section 6b): a robot tag per source, and FAST codes over a source's valid steps only.
# Fractal's chunk is 5 steps of real motion; coded at 8, steps 6 to 8 were copies of step 5 and hid gripper switches.
# The arm's movements are scaled around 0, so "do not move" is 0 on every source (V2.md, section 2), SO-100 too: its targets are
# relative, over one scale in degrees (load_options.SO100_SCALE).
LOADER = dict(OPI_V2_TAGS="split", OPI_V2_FAST_STEPS="valid", OPI_V2_ACTION_SCALE="symmetric", OPI_V2_SO100_RELATIVE="1")
# Reasoning on DROID and yam_abc (reason_ends.SWITCHES): set in the shell they are passed on, by way of the image, without a change here
REASONS = {k: os.environ[k] for k in ("OPI_V2_DROID_REASONING", "OPI_V2_YAM_REASONING", "OPI_V2_SO100_V3_REASONING", "OPI_V2_FRACTAL_REASONING") if os.environ.get(k)}
LOADER.update(REASONS)
# A container never sees the shell's variables and view() clears its own: a job runs with LOADER and nothing else. A loader option set
# in the shell alone (OPI_V2_MIX, the draw weights, ...) would be lost without a word, so every command that starts such a job calls
# refuse_lost first, and so does view(). Not on import: v2_train.py's halt and status must work whatever the shell holds.
# NOT_LOADER: each job sets its own cache folder, and the rest is for tools on this machine.
NOT_LOADER = ("OPI_V2_MIX_CACHE", "OPI_V2_REF", "OPI_V2_STORE", "OPI_V2_FAST", "OPI_V2_SAMPLE")


def lost(env) -> str:
    """The OPI_V2_ variables of env, but those in NOT_LOADER, that LOADER does not pass on as they are, or ""."""
    return ", ".join(f"{k}={v}" for k, v in sorted(env.items()) if k.startswith("OPI_V2_") and k not in NOT_LOADER and v and v != LOADER.get(k))


def refuse_lost(env) -> None:
    """SystemExit when a job would not get an OPI_V2_ variable of env."""
    if lost(env):
        raise SystemExit(f"{lost(env)}: a Modal job would not get this. Write it into LOADER in stages/02-base-vla/modal/v2_gates.py (then make the "
                         "mix cache again, and deploy again what is deployed), or unset it")


VENV = "/opt/venv/train/bin/python"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"

# stores the volume already holds whole (the ones in datasets/v2 for droid, fractal, bc_z, taco_play, so100_v1 and _v2 are
# one-shard slices of the first smoke test, so those are pulled)
IN_VOLUME = {
    "yam_abc": "derived/yam/yam_abc/stage/datasets/v2/yam_abc",
    "yam_molmoact": "derived/yam/yam_molmoact/stage/datasets/v2/yam_molmoact",
    "fineart": "derived/bimanual/fineart/stage/datasets/v2/fineart",
    "agibot": "derived/bimanual/agibot/stage/datasets/v2/agibot",
    "galaxea": "derived/bimanual/galaxea/stage/datasets/v2/galaxea",
    "habit": "derived/bimanual/habit/stage/datasets/v2/habit",
    "raiden_teleop": "derived/raiden/full/stage/datasets/v2/raiden_teleop",
    "raiden_paired": "derived/raiden/full/stage/datasets/v2/raiden_paired",      # beside raiden_teleop: it is scaled by its statistics
    "roboarena_paired": "derived/paired/roboarena_paired/stage/datasets/v2/roboarena_paired",
    "robocolosseum_franka": "derived/paired/robocolosseum_franka/stage/datasets/v2/robocolosseum_franka",
    "robocolosseum_yam": "derived/paired/robocolosseum_yam/stage/datasets/v2/robocolosseum_yam",
    "so100_v3": "datasets/v2/so100_v3", "egodex": "datasets/v2/egodex",
    "epic_kitchens": "datasets/v2/epic_kitchens", "holoassist": "datasets/v2/holoassist",
    "human1m_real": "v2-gates/datasets/v2/human1m_real", "human1m_studio": "v2-gates/datasets/v2/human1m_studio"}   # human1m_modal.py
# store -> the Hub repositories that make it up (the store, then its wrist views)
PULL = {
    "droid": ["v2-droid", "v2-droid-wrist"], "droid_fail": ["v2-droid-fail", "v2-droid-fail-wrist"],
    "fractal": ["v2-fractal"], "bc_z": ["v2-bc-z"], "taco_play": ["v2-taco-play", "v2-taco-play-wrist"],
    "so100_v1": ["v2-so100-v1", "v2-so100-v1-wrist"], "so100_v2": ["v2-so100-v2", "v2-so100-v2-wrist"],
    "armnetbench": ["v2-armnetbench"], "armnetbench_fail": ["v2-armnetbench-fail"], "bridge_ivy": ["v2-bridge-ivy"],
    "fmb": ["v2-fmb"], "hydra": ["v2-hydra"], "molmoact_household": ["v2-molmoact-household"],
    "molmoact_tabletop": ["v2-molmoact-tabletop"], "soar": ["soar-private"], "reasoning": ["reasoning-v2", "reasoning"]}
COMMUNITY = ["so100_v1", "so100_v2", "so100_v3"]      # one filter run: duplicates are looked for across them
STORES = [s for s in [*IN_VOLUME, *PULL] if s != "reasoning"]

app = modal.App("open-pi-v2-gates")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("opi-hf")]


def _code_ignore(p: Path) -> bool:
    s = p.as_posix()
    return "__pycache__" in s or s.endswith((".pyc", ".jpg", ".png", ".gif", ".mp4"))


def make_image(index: str = TORCH_INDEX):
    """train.py's environment and this checkout. index: another CUDA build of the same torch (v2_train.py: cu130 for the B200)."""
    cuda = index.rsplit("/", 1)[1]
    script = f"sed 's/{TORCH_INDEX.rsplit('/', 1)[1]}/{cuda}/g' {TRAIN} > /tmp/train.py && " if index != TORCH_INDEX else ""
    check = f"import torch, numpy, transformers, diffusers, accelerate; assert torch.__version__.endswith(\"+{cuda}\"), torch.__version__" if script else (
        "import torch, numpy, transformers, diffusers, accelerate")
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "curl", "ca-certificates", "build-essential", "rsync", "libgl1", "libglib2.0-0")
        .pip_install("uv==0.12.13")
        .env({"UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
              "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
        .add_local_file(LOCAL_REPO / TRAIN, f"{REPO}/{TRAIN}", copy=True)
        .run_commands(f"cd {REPO} && {script}uv venv -q /opt/venv/train --python 3.12 && uv export -q --script {'/tmp/train.py' if script else TRAIN} --no-hashes "
                      f"> /tmp/req.txt && uv pip install -q --python {VENV} -r /tmp/req.txt "
                      f"--extra-index-url {index} --index-strategy unsafe-best-match",
                      f"{VENV} -c '{check}'")
    )
    if REASONS:
        img = img.env(REASONS)
    return (img.add_local_dir(LOCAL_REPO / "stages", f"{REPO}/stages", ignore=_code_ignore)
            .add_local_dir(LOCAL_REPO / "tools", f"{REPO}/tools", ignore=_code_ignore))


image = make_image()
hub_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==2.8.0").env(
    {"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"})


def store_dir(name: str) -> Path:
    return Path(BASE) / IN_VOLUME[name] if name in IN_VOLUME else Path(GATES) / "datasets" / "v2" / name


def view() -> dict:
    """The container's data root: links to every whole store, the Bridge sets and the derived folders."""
    root = Path(ROOT)
    (root / "datasets" / "v2").mkdir(parents=True, exist_ok=True)
    (root / "derived").mkdir(exist_ok=True)

    def link(to: Path, at: Path):
        if to.exists() and not at.is_symlink():
            at.symlink_to(to)
    for s in STORES:
        link(store_dir(s), root / "datasets" / "v2" / s)
    for d in (Path(BASE) / "datasets").iterdir():
        if d.name != "v2":
            link(d, root / "datasets" / d.name)
    link(Path(BASE) / "raw", root / "raw")         # the Wan VAE's and the models' files
    for sub in ("v2-quality", "fast", "reports"):
        (Path(GATES) / "derived" / sub).mkdir(parents=True, exist_ok=True)
    for base in (GATES, BASE):                    # ours first
        for d in (Path(base) / "derived").iterdir():
            link(d, root / "derived" / d.name)
    refuse_lost(os.environ)                       # a secret or an image may set one here too
    e = {k: v for k, v in os.environ.items() if not k.startswith("OPI_V2_")}
    e.update(LOADER)                              # after the strip: what the launch sets, for every job of this app
    e.update(OPI_DATA=ROOT, HF_HOME=f"{DATA}/hf-home", HF_XET_CACHE="/opi/xet-cache", OPI_SET_CURRENT="0",
             PYTHONWARNINGS="ignore", HF_HUB_OFFLINE="1", PYTHONPATH=f"{REPO}/stages/06-v2-data:{REPO}/stages/02-base-vla")
    return e


def sh(cmd: list[str], e: dict, name: str) -> tuple[int, str]:
    """Run cmd from the repository root, stream it, keep its output in derived/reports/<name>.log."""
    print("$ " + " ".join(cmd).replace(REPO + "/", ""), flush=True)
    t0, lines = time.time(), []
    p = subprocess.Popen(cmd, cwd=REPO, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    print(f"exit {rc} after {time.time() - t0:.0f} s", flush=True)
    f = Path(GATES) / "derived" / "reports" / f"{name}.log"
    f.write_text("".join(lines) + f"\nexit {rc}\n")
    return rc, "".join(lines)


# ---------- the stores ----------
@app.function(image=hub_image, volumes={DATA: vol}, secrets=secrets, cpu=4.0, memory=16384, timeout=3 * 3600,
              ephemeral_disk=512 * 1024, retries=1, max_containers=8)
def pull_one(name: str) -> str:
    from huggingface_hub import HfApi, snapshot_download
    dst = store_dir(name) if name != "reasoning" else Path(GATES) / "derived"
    stamp = Path(GATES) / "pulled" / f"{name}.json"
    if stamp.exists():
        return f"{name}: already pulled"
    t0, tmp, want = time.time(), Path("/tmp/pull"), {}
    for repo in PULL[name]:
        rid = f"{OWNER}/open-pi-{repo}"
        allow = {"reasoning": ["derived/reason/label-off/reasoning.parquet"],
                 "reasoning-v2": ["derived/reason-v2/*/label-off/reasoning.parquet", "derived/reason-v2/*/label-off/mismatched.json",
                                  "derived/reason-v2/*/label-off/dropped_steps.json"]}.get(repo)
        info = HfApi().dataset_info(rid, files_metadata=True)
        snapshot_download(rid, repo_type="dataset", revision=info.sha, local_dir=tmp / repo, allow_patterns=allow, max_workers=8)
        shutil.rmtree(tmp / repo / ".cache", ignore_errors=True)
        size = {s.rfilename: s.size for s in info.siblings}
        src = tmp / repo / ("derived" if name == "reasoning" else "" if repo == "soar-private" else f"datasets/v2/{name}")
        for p in sorted(src.rglob("*")):
            rel = p.relative_to(src)
            if not p.is_file() or (repo == "soar-private" and len(rel.parts) == 1):
                continue
            assert p.stat().st_size == size[p.relative_to(tmp / repo).as_posix()], p
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
            want[rel.as_posix()] = p.stat().st_size
        shutil.rmtree(tmp / repo)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(dict(files=len(want), bytes=sum(want.values()))))
    vol.commit()
    return f"{name}: {len(want)} files, {sum(want.values()) / 1e9:.1f} GB in {time.time() - t0:.0f} s"


@app.local_entrypoint()
def pull(only: str = ""):
    for r in pull_one.map(only.split(",") if only else list(PULL), return_exceptions=True):
        print(r, flush=True)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=3600, single_use_containers=True)
def bcz_remote() -> str:
    e = view()
    rc, text = sh([VENV, "stages/06-v2-data/fix_bcz.py", "--out", f"{ROOT}/datasets/v2"], e, "fix-bcz")
    vol.commit()
    return text[-3000:] + f"\nexit {rc}"


@app.local_entrypoint()
def bcz():
    refuse_lost(os.environ)
    print(bcz_remote.remote())


# ---------- gate 3: the quality lists ----------
@app.function(image=image, volumes={DATA: vol}, cpu=8.0, memory=49152, timeout=3 * 3600, max_containers=10)
def filter_one(names: list[str]) -> str:
    e = view()
    out = Path("/opi/filter")
    if names == COMMUNITY:
        rc, _ = sh([VENV, "stages/06-v2-data/so100_calib.py", "--data", f"{ROOT}/datasets/v2", "--out", "/opi/calib.json"], e, "so100-calib")
        if rc:
            raise RuntimeError("so100_calib failed")
        shutil.copyfile("/opi/calib.json", Path(GATES) / "derived" / "v2-quality" / "so100_calib.json")
        e = {**e, "OPI_V2_SO100_CALIB": "/opi/calib.json"}
    rc, text = sh([VENV, "stages/06-v2-data/filter_v2.py", "--data", f"{ROOT}/datasets/v2", "--out", str(out), "--sources",
                   ",".join(names), "--workers", "8", "--nice", "0"], e, f"filter-{names[0]}")
    if rc:
        raise RuntimeError(f"filter_v2 failed on {names}")
    dst = Path(GATES) / "derived" / "v2-quality" / "filter"
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copyfile(out / f"{n}.csv", dst / f"{n}.csv")
    shutil.copyfile(out / "summary.json", Path(GATES) / "derived" / "reports" / f"filter-{names[0]}.json")
    vol.commit()
    return text[-2500:]


@app.local_entrypoint()
def filters(only: str = ""):
    refuse_lost(os.environ)
    human = {"egodex", "epic_kitchens", "holoassist", "human1m_real", "human1m_studio"}
    jobs = [COMMUNITY] + [[s] for s in STORES if s not in human and s not in COMMUNITY]
    if only:
        jobs = [j for j in jobs if j[0] in only.split(",")]
    for j, r in zip(jobs, filter_one.map(jobs, return_exceptions=True)):
        print(f"=== {','.join(j)}\n{r}", flush=True)


# ---------- gate 2: latent statistics ----------
@app.function(image=image, gpu="L4", volumes={DATA: vol}, cpu=6.0, memory=65536, timeout=2 * 3600, single_use_containers=True)
def latents_remote(sources: str, force: bool) -> str:
    e = view()
    cmd = [VENV, "stages/02-base-vla/source_latent_stats.py", "--sources", sources or ",".join(STORES), "--compare"]
    rc, text = sh(cmd + (["--force"] if force else []), e, "latent-stats")
    vol.commit()
    have = {s: (store_dir(s) / "meta" / "latent_stats.json").exists() for s in STORES}
    return text[-9000:] + f"\nexit {rc}; without statistics: {[s for s, ok in have.items() if not ok]}"


@app.local_entrypoint()
def latents(sources: str = "", force: bool = False):
    refuse_lost(os.environ)
    print(latents_remote.remote(sources, force))


# ---------- gate 1: FAST ----------
@app.function(image=image, volumes={DATA: vol}, cpu=8.0, memory=131072, timeout=4 * 3600, single_use_containers=True)
def fast_remote(by_source: int, name: str) -> str:
    dst = Path(GATES) / "derived" / "fast" / name
    if dst.exists():                              # a run may be using it, and its numbers are on record
        raise SystemExit(f"{name} exists in the volume: give the new fit its own --name")
    e = view()
    rc, text = sh([VENV, "stages/02-base-vla/fast_refit.py", "--chunks", "v2_frames:chunks", "--by-source", str(by_source),
                   "--out", "/opi/fast"], e, f"fast-refit-{name}")
    if (Path("/opi/fast") / "tokenizers.json").exists():
        shutil.copytree("/opi/fast", dst)
    vol.commit()
    return text[-9000:] + f"\nexit {rc}"


@app.local_entrypoint()
def fast(by_source: int = 5000, name: str = FAST):
    refuse_lost(os.environ)
    print(fast_remote.remote(by_source, name))


@app.function(image=image, volumes={DATA: vol}, cpu=8.0, memory=32768, timeout=2 * 3600, single_use_containers=True)
def codes_remote(name: str) -> str:
    e = view()
    out = Path(BASE) / "derived" / "fast_codes" / name
    if out.exists():
        raise SystemExit(f"{out.name} exists in the volume")
    # v1's tokenizer was fitted on actions clipped at 1 and scaled p01-p99, so these codes are for runs with --action-clip 1
    # and the range action scale only (fast_codes.load)
    tok = ["--fast-dir", f"{BASE}/derived/fast/{BRIDGE_FAST}"]
    rc, text = sh([VENV, "stages/02-base-vla/fast_codes.py", "build", *tok, "--out", "/opi/codes", "--workers", "8"], e, "fast-codes")
    if rc == 0 and text.count('"ok": true') == 2:       # train and val, each compared with live encoding
        shutil.copytree("/opi/codes", out)
    vol.commit()
    return text[-3000:] + f"\nexit {rc}; {'kept as ' + out.name if out.exists() else 'NOT kept'}"


@app.local_entrypoint()
def codes(name: str):
    refuse_lost(os.environ)
    print(codes_remote.remote(name))


@app.function(image=image, volumes={DATA: vol}, cpu=4.0, memory=65536, timeout=2 * 3600, single_use_containers=True)
def hours_remote(sources: str) -> str:
    e = view()
    rc, text = sh([VENV, "stages/06-v2-data/hours.py", "--data", f"{ROOT}/datasets/v2", "--out", f"{GATES}/derived/reports/hours{'-part' if sources else ''}.json",
                   *(["--sources", sources] if sources else [])],
                  e, "hours")
    vol.commit()
    return "\n".join(x for x in text.splitlines() if re.search(r"^(source|=|\w+ +([\d,]+ +[\d.]+|not packed|\())", x)) + f"\nexit {rc}"


@app.local_entrypoint()
def hours(sources: str = ""):
    refuse_lost(os.environ)
    print(hours_remote.remote(sources))


# ---------- gate 4: train.py --smoke on the full recipe ----------
@app.function(image=image, gpu="L4", volumes={DATA: vol}, cpu=8.0, memory=131072, timeout=2 * 3600, single_use_containers=True)
def smoke_remote(steps: int) -> str:
    """The tiny model on every real store with the launch recipe. No --allow-mix-drift and no research switch: the
    filter, drift and FAST guards must pass as they would at launch. The smoke.json stamp keeps train.py from
    writing its made-up data into the root (smoke_data.make_root)."""
    e = view()
    version = int(re.search(r"^VERSION = (\d+)", Path(f"{REPO}/stages/02-base-vla/smoke_data.py").read_text(), re.M)[1])
    (Path(ROOT) / "smoke.json").write_text(json.dumps(dict(version=version, n_train_eps=24, n_val_eps=4, ep_len=16,
                                                           n_records=160, n_heldout=24, seed=0)))
    rc, text = sh([VENV, TRAIN, "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--device", "cuda", "--run-id",
                   "v2-gate-smoke", "--data-root", ROOT, "--v2-data", "v2_frames:source", "--fast-dir",
                   f"{GATES}/derived/fast/{FAST}", "--reasoning-parquet", f"{ROOT}/derived/reason/label-off/reasoning.parquet",
                   "--wrist", "1", "--video-encoder", "wan", "--steps", str(steps), "--batch", "32", "--micro-batch", "16",
                   "--out", "/opi/run", "--page-out", "/opi/page"], e, "smoke")
    vol.commit()
    return text[-14000:] + f"\nexit {rc}"


@app.local_entrypoint()
def smoke(steps: int = 24):
    refuse_lost(os.environ)
    print(smoke_remote.remote(steps))
