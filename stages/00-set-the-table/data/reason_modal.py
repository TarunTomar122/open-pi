"""The second round of reasoning labels (reason_more.py) on Modal, CPU containers only:

  modal run stages/00-set-the-table/data/reason_modal.py::plan                         # pick the episodes, make the keyframes
  modal run stages/00-set-the-table/data/reason_modal.py::label --run pilot --max-chains 6 --sheet pilot.jpg
  nohup modal run --detach stages/00-set-the-table/data/reason_modal.py::label &       # the full run; ends by itself
  modal run stages/00-set-the-table/data/reason_modal.py::status --names one-arm,yam   # the --name of each label call
  modal run stages/00-set-the-table/data/reason_modal.py::publish                      # to the loader's folder and the Hub

label talks to the labeller's endpoint with the key and address in the open-pi folder of the user's config, sent as a secret of this run
and never printed. It stops feeding after 22 hours and starts again where it was (a Modal call lasts at most 24), and
publishes at the end. A quota error ends it for good: publish then has what there is. To stop it by hand, stop the app.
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
LOCAL_REPO = HERE.parents[2] if modal.is_local() else HERE
REPO, DATA, ROOT = "/opt/open-pi", "/data", "/opi/data"
BASE, GATES = f"{DATA}/open-pi-data", f"{DATA}/open-pi-data/v2-gates"        # as v2_gates.py
IN_VOLUME = {"yam_abc": "derived/yam/yam_abc/stage/datasets/v2/yam_abc", "so100_v3": "datasets/v2/so100_v3",
             "yam_molmoact": "derived/yam/yam_molmoact/stage/datasets/v2/yam_molmoact"}
SOURCES = "droid,fractal,so100_v1,so100_v2,so100_v3,yam_abc,yam_molmoact"
CFG = Path.home() / ".config" / "open-pi"

app = modal.App("open-pi-v2-reason")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.12").apt_install("fonts-dejavu-core")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "requests==2.34.2", "huggingface_hub==2.8.0")
         .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
         .add_local_dir(LOCAL_REPO / "stages", f"{REPO}/stages",
                        ignore=lambda p: "__pycache__" in p.as_posix() or p.suffix in (".pyc", ".jpg", ".png", ".gif", ".mp4"))
         .add_local_dir(LOCAL_REPO / "tools", f"{REPO}/tools", ignore=lambda p: p.suffix != ".txt"))
endpoint = [modal.Secret.from_dict({"OPI_LLM_KEY": (CFG / "elm_key").read_text().strip(),
                                    "OPI_LLM_BASE_URL": (CFG / "elm_base_url").read_text().strip()}
                                   if modal.is_local() else {})]


def view() -> str:
    """A data root of links into the volume; the new chains' own root sees the same stores."""
    root = Path(ROOT)
    (root / "datasets" / "v2").mkdir(parents=True, exist_ok=True)
    for s in SOURCES.split(","):
        at = root / "datasets" / "v2" / s
        if not at.is_symlink():
            at.symlink_to(f"{BASE}/{IN_VOLUME[s]}" if s in IN_VOLUME else f"{GATES}/datasets/v2/{s}")
    if not (root / "derived").is_symlink():
        (root / "derived").symlink_to(f"{GATES}/derived")
    more = Path(GATES) / "derived" / "reason-v2-more"
    more.mkdir(exist_ok=True)
    # reason_v2.py reads <root>/datasets/v2 and writes <root>/derived/reason-v2: the link is made in the container only
    top = Path("/opi/more")
    top.mkdir(exist_ok=True)
    (more / "derived").mkdir(exist_ok=True)
    for name, to in (("datasets", root / "datasets"), ("derived", more / "derived"), ("plans", more / "plans")):
        if not (top / name).is_symlink():
            (top / name).symlink_to(to)
    sys.path[:0] = [f"{REPO}/stages/00-set-the-table/data", f"{REPO}/stages/06-v2-data"]
    return str(top)


def run(script: str, *args, **env):
    subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/{script}", *args], check=True, cwd=REPO, env={**os.environ, **env})


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=49152, timeout=3 * 3600)
def plan_one(source: str) -> dict:
    top = view()
    run("reason_more.py", "plan", "--root", ROOT, "--sources", source)
    run("reason_v2.py", "chains", "--root", top, "--source", source, "--plan", f"{top}/plans/{source}.json")
    vol.commit()
    p = json.load(open(f"{top}/plans/{source}.json"))
    c = json.load(open(f"{top}/derived/reason-v2/{source}/chains.json"))
    return dict(source=source, info=p["info"], **{k: c[k] for k in ("chains", "keyframes", "task_steps", "distinct_instructions", "mean_seconds")})


@app.local_entrypoint()
def plan(sources: str = SOURCES):
    for r in plan_one.map(sources.split(","), return_exceptions=True):
        print(json.dumps(r) if isinstance(r, dict) else f"FAILED {type(r).__name__}: {str(r)[:300]}", flush=True)


def may_publish(st: dict) -> bool:
    """A run publishes when it has gone through its chains, or when the labeller's quota ended it for good; not when it
    stopped because too many chains failed (25 December: a restart did, and published 445 chains of 32,941)."""
    return not st["stopped"] or st["stopped"].startswith("quota")


# one at a time; a call that ends with an error starts again and goes on where it was
@app.function(image=image, volumes={DATA: vol}, cpu=3.0, memory=32768, timeout=24 * 3600, max_containers=1, secrets=endpoint,
              retries=modal.Retries(max_retries=5, initial_delay=60.0, backoff_coefficient=1.0))
def label_remote(sources: str, run_name: str, max_chains: int, workers: int, min_workers: int, chains: int, name: str,
                 hide_notes: bool = False) -> tuple[str, bytes]:
    top = view()
    os.environ["OPI_HIDE_NOTES"] = str(int(hide_notes))
    more = ["--max-chains", str(max_chains)] if max_chains else []
    t0, again = time.time(), False
    for _ in range(4):                       # chains without a reply are left for the next pass; the last pass retries the failed ones
        run("reason_v2.py", "label", "--root", top, "--sources", sources, "--run", run_name, "--workers", str(workers), "--min-workers",
            str(min_workers), "--hours", str(round(22 - (time.time() - t0) / 3600, 2)), "--status-name", name, *more,
            *(["--retry-failed"] if again else []))
        vol.commit()
        st = json.load(open(f"{top}/derived/reason-v2/status-{name}.json"))
        if st["stopped"] or again or run_name != "off":
            break
        again = st["chains_left"] < 20
    if st["stopped"] == "time limit":
        raise RuntimeError("time limit: the retry goes on from here")
    sheet = b""
    if chains:
        run("reason_v2.py", "build", "--root", top, "--sources", sources, "--run", run_name)
        run("reason_v2.py", "sheet", "--root", top, "--sources", sources, "--run", run_name, "--chains", str(chains), "--out", f"sheet-{run_name}")
        sheet = Path(f"{top}/derived/reason-v2/sheet-{run_name}/contact_sheet.jpg").read_bytes()
        vol.commit()
    elif run_name == "off" and may_publish(st):
        publish_remote.spawn(sources)
    elif run_name == "off":
        print(f"NOT published: {st['stopped']}, {st['chains_left']:,} chains left", flush=True)
    return json.dumps(st), sheet


@app.local_entrypoint()
def label(sources: str = SOURCES, run: str = "off", max_chains: int = 0, workers: int = 64, min_workers: int = 32, chains: int = 0, sheet: str = "",
          name: str = "", hide_notes: bool = False):
    st, jpg = label_remote.remote(sources, run, max_chains, workers, min_workers, chains or (3 if sheet else 0), name or run, hide_notes)
    if sheet:
        Path(sheet).write_bytes(jpg)
    print(st)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=49152, timeout=4 * 3600, max_containers=1,
              secrets=[modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")])
def publish_remote(sources: str, hub: bool = True) -> str:
    """The joined tables to the loader's folder, then hf_backup.py's two sets (it scans the public one for leaks first)."""
    view()
    run("reason_more.py", "publish", "--root", ROOT, "--sources", sources)
    vol.commit()
    if not hub:
        return "published to the volume"
    patterns = os.environ.get("OPI_PRIVATE_PATTERNS_TEXT", "").strip()
    if not patterns:
        raise RuntimeError("no private patterns in the opi-private secret: nothing may be pushed")
    Path("/tmp/patterns.txt").write_text(patterns + "\n")
    p = subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/hf_backup.py", "sync", "--sets", "reasoning-v2,reasoning-v2-runs"],
                       capture_output=True, text=True, env={**os.environ, "OPI_DATA": ROOT, "OPI_LEAK_PATTERNS": "/tmp/patterns.txt"})
    print(p.stdout[-4000:], p.stderr[-2000:], flush=True)
    if p.returncode:
        raise RuntimeError("hf_backup.py failed")
    return p.stdout[-1500:]


@app.local_entrypoint()
def publish(sources: str = SOURCES, hub: bool = True):
    print(publish_remote.remote(sources, hub))


@app.function(image=image, volumes={DATA: vol}, cpu=0.5, memory=1024, timeout=300)
def status_remote(run_name: str) -> str:
    p = Path(f"{GATES}/derived/reason-v2-more/derived/reason-v2/status-{run_name}.json")
    return p.read_text() if p.exists() else "{}"


@app.local_entrypoint()
def status(names: str = "off"):
    for n in names.split(","):
        print(status_remote.remote(n))
