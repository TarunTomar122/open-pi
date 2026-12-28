"""The second round of reasoning labels (reason_more.py) on Modal, CPU containers only:

  modal run stages/00-set-the-table/data/reason_modal.py::plan --sources so100_v1      # pick the episodes, make the keyframes
  modal run stages/00-set-the-table/data/reason_modal.py::label --sources so100_v1 --run pilot --max-chains 6 --sheet pilot.jpg
  modal run --detach stages/00-set-the-table/data/reason_modal.py::label --sources <source in NEW_ONLY> --run sensors16      # the full run; returns at once, ends by itself
  modal run stages/00-set-the-table/data/reason_modal.py::status --names one-arm,yam   # the --name of each label call
  modal run stages/00-set-the-table/data/reason_modal.py::motion [--write]             # reason_motion.py: count; then put the hints and texts right
  modal run stages/00-set-the-table/data/reason_modal.py::motion_bridge [--write]      # the same for Bridge's own labels (reason_motion_bridge.py);
                                                                                       # refused while another open-pi app is at work
  modal run stages/00-set-the-table/data/reason_modal.py::sensors [--write]            # reason_sensors.py: count; then write dropped_steps.json
  modal run stages/00-set-the-table/data/reason_modal.py::finds --sources fractal,droid [--write]     # wrong instructions that any run found, for sources without reasoning
  modal run stages/00-set-the-table/data/reason_modal.py::publish --sources so100_v1 --cleaner <commit>      # to the loader's folder and the Hub

label, publish --allow-many: go on where more than 5% of a source's episodes carry another task's instruction, once somebody has looked at them.
label --ask plain sends the request as it was until 26 December, without the sensors' additions (reason_ask.py).
label --ivy-project <id> --workers 160 uses the second labeller (ivy_backend.py). Otherwise it talks to the first labeller's endpoint with the key and address in the open-pi folder of the user's config, sent as a secret of this run
and never printed. It stops feeding after 22 hours and starts again where it was (a Modal call lasts at most 24). A run
publishes nothing by itself. To stop it by hand, stop the app.
"""
from __future__ import annotations

import json
import os
import shutil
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
SWITCHES = {"droid": "OPI_V2_DROID_REASONING", "yam_abc": "OPI_V2_YAM_REASONING", "so100_v3": "OPI_V2_SO100_V3_REASONING", "fractal": "OPI_V2_FRACTAL_REASONING"}      # reason_ends.SWITCHES: set in the shell, they go into the image, so the containers read the same
ON = {s: os.environ.get(k, "").strip().lower() for s, k in SWITCHES.items()}
if bad := [SWITCHES[s] for s, x in ON.items() if x not in ("", "0", "1", "off", "on") and (s, x) != ("droid", "pick")]:
    raise SystemExit(f"{', '.join(bad)}: use 1 or 0 (for DROID also pick)")
ON = {s: "pick" if x == "pick" else "1" for s, x in ON.items() if x in ("1", "on", "pick")}
SOURCES = ",".join(["droid"] * ("droid" in ON) + ["fractal"] * ("fractal" in ON) + ["so100_v1"] + ["so100_v3"] * ("so100_v3" in ON) + ["yam_abc"] * ("yam_abc" in ON))
NO_REASONING = ",".join([s for s in SWITCHES if s not in ON] + ["yam_molmoact", "so100_v2", "hydra", "fmb"])            # reason_ends.NO_REASONING: only by name, for a pilot
FIRST_ONLY = "molmoact_household,molmoact_tabletop,armnetbench"      # labelled in the first round alone
NEW_ONLY = ""                                  # the sources whose labels of the newest run in LONG count (reason_ends.ASKS)
LONG = ("off", "sensors16")                   # the runs over whole sources: detached, several passes, failed chains again; any other name is a pilot
OLD_RUNS = ("sensors15", "sensors9", "sensors6")            # reason_ask.ASKED_BY: other rules than this code's; to go on with one, use the checkout it was started from
CFG = Path.home() / ".config" / "open-pi"

app = modal.App("open-pi-v2-reason")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.12").apt_install("fonts-dejavu-core", "ffmpeg")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "requests==2.34.2", "huggingface_hub==2.8.0", "orjson==3.13.0")
         .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", **{SWITCHES[s]: x for s, x in ON.items()}})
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
    for s in f"{SOURCES},{FIRST_ONLY},{NO_REASONING}".split(","):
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
def plan(sources: str):
    """Always by name: the episodes are picked anew, and runs asked with the keyframes that are there cannot go on."""
    for r in plan_one.map(sources.split(","), return_exceptions=True):
        print(json.dumps(r) if isinstance(r, dict) else f"FAILED {type(r).__name__}: {str(r)[:300]}", flush=True)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=49152, timeout=3 * 3600)
def motion_one(source: str, write: bool) -> str:
    """The hints of the chains still to label, and the texts of the labelled ones (reason_motion.py)."""
    top, out = view(), []
    dry = [] if write else ["--dry-run"]
    for command, root, needs in (("rehint", top, "keyframes.parquet"), ("repair", ROOT, "label-off/reasoning.parquet")):
        if not Path(f"{root}/derived/reason-v2/{source}/{needs}").exists():
            out.append(f"{command} {source}: no files ({needs})")
            continue
        p = subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/reason_motion.py", command, "--root", root, "--sources", source, *dry],
                           capture_output=True, text=True, cwd=REPO)
        if p.returncode:
            raise RuntimeError(f"{command}: {p.stderr[-1500:]}")
        out.append(f"{command}: {p.stdout.strip()}")
    if all(": no files" in x for x in out):
        raise RuntimeError("no files: neither keyframes nor labels")
    if write:
        vol.commit()
    return "\n".join(out)


@app.local_entrypoint()
def motion(sources: str = f"{SOURCES},{FIRST_ONLY}", write: bool = False):
    """Counts for every source; with --write, and only if every source passed, the files are then put right. Refused while a label run is going."""
    names = sources.split(",")
    for w in (False, True) if write else (False,):
        print("writing" if w else "counting (nothing is written)", flush=True)
        got = list(motion_one.map(names, [w] * len(names), return_exceptions=True))
        for s, r in zip(names, got):
            print(r if isinstance(r, str) else f"FAILED {s}: {type(r).__name__}: {str(r)[:1500]}", flush=True)
        if failed := [s for s, r in zip(names, got) if not isinstance(r, str)]:
            raise SystemExit(f"FAILED: {', '.join(failed)}" + ("" if w else ": nothing was written"))


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=3600)
def motion_bridge_one(write: bool) -> str:
    p = subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/reason_motion_bridge.py", "--root", BASE,
                        "--file", f"{GATES}/derived/reason/label-off/reasoning.parquet", *([] if write else ["--dry-run"])], capture_output=True, text=True, cwd=REPO)
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])
    if write:
        vol.commit()
    return p.stdout.strip()


@app.local_entrypoint()
def motion_bridge(write: bool = False, sure: bool = False):
    """Bridge's "Stop." texts (reason_motion_bridge.py): counts; with --write they are then put right in the file that the v2 runs read. Refused
    while a run reads or makes these labels. A container sees no other one's processes, so any of our apps at work counts; --sure says that you
    looked and none of them uses Bridge's labels."""
    if write and not sure and (live := busy(app_list(), app.app_id)):
        raise SystemExit(f"nothing written: at work now: {', '.join(live)}. Wait, or add --sure if none of them uses Bridge's labels")
    for w in (False, True) if write else (False,):
        print("writing" if w else "counting (nothing is written)", flush=True)
        print(motion_bridge_one.remote(w), flush=True)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=65536, timeout=3600)
def sensors_one(source: str, write: bool, allow_many: bool = False, no_cloth: bool = False) -> tuple[bool, str]:
    """(did it work, its counts and what went wrong)."""
    view()
    p = subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/reason_sensors.py", "--root", ROOT, "--sources", source, *(["--drops"] if write else []), *(["--allow-many"] if allow_many else []), *(["--no-cloth"] if no_cloth else [])],
                       capture_output=True, text=True, cwd=REPO)
    if write:
        vol.commit()
    return p.returncode == 0, "\n".join(p.stdout.strip().splitlines()[-1:] + ([p.stderr.strip()[-1500:]] if p.returncode else []))


@app.local_entrypoint()
def sensors(sources: str = f"{SOURCES},{FIRST_ONLY}", write: bool = False, allow_many: bool = False, no_cloth: bool = False):
    """The labels against the gripper's readings (reason_sensors.py): counts; with --write also dropped_steps.json beside each label file. A source that
    would lose too many whole episodes is refused, unless --allow-many; the others are still done. --no-cloth: the cloth tasks of the YAM sources give no
    reasoning (their actions and video stay)."""
    names, bad = sources.split(","), []
    for s, x in zip(names, sensors_one.starmap([(s, write, allow_many, no_cloth) for s in names], return_exceptions=True)):
        ok, text = x if isinstance(x, tuple) else (False, f"{type(x).__name__}: {str(x)[:600]}")
        print(text if ok else f"FAILED {s}: {text}", flush=True)
        bad += [] if ok else [s]
    if bad:
        raise SystemExit(f"FAILED: {', '.join(bad)}")


def app_list() -> list[dict]:
    p = subprocess.run([sys.executable, "-m", "modal", "app", "list", "--json"], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"nothing written: cannot see which apps are at work ({p.stderr.strip()[-300:]}). Look yourself, then add --sure")
    return json.loads(p.stdout)


def busy(apps: list[dict], own: str | None) -> list[str]:
    """Our apps of `modal app list` that have containers at work, without this one."""
    return [f"{a['description']} ({a['app_id']})" for a in apps
            if a["description"].startswith("open-pi") and a["app_id"] != own and a["state"] != "stopped" and int(a["tasks"])]


def finished(st: dict) -> bool:
    """The run went through its chains, or the labeller's quota ended it for good."""
    return not st["stopped"] or st["stopped"].startswith("quota")


# one at a time; a call that ends with an error starts again and goes on where it was
@app.function(image=image, volumes={DATA: vol}, cpu=3.0, memory=32768, timeout=24 * 3600, max_containers=1, secrets=endpoint,
              retries=modal.Retries(max_retries=5, initial_delay=60.0, backoff_coefficient=1.0))
def label_remote(sources: str, run_name: str, max_chains: int, workers: int, min_workers: int, chains: int, name: str,
                 hide_notes: bool = False, ivy_project: str = "", ivy_floor: float = 6.5, ask: str = "sensors", no_cloth: bool = False, allow_many: bool = False) -> tuple[str, bytes]:
    top = view()
    os.environ["OPI_HIDE_NOTES"] = str(int(hide_notes))
    many = ["--allow-many"] if allow_many else []
    more = ["--ask", ask] + (["--no-cloth"] if no_cloth else []) + many + (["--max-chains", str(max_chains)] if max_chains else [])
    if ivy_project:                          # the second labeller (ivy_backend.py); its relay must be running
        more += ["--backend", "ivy", "--ivy-project", ivy_project, "--ivy-floor", str(ivy_floor)]
    t0, again = time.time(), False
    for _ in range(4):                       # chains without a reply are left for the next pass; the last pass retries the failed ones
        run("reason_v2.py", "label", "--root", top, "--sources", sources, "--run", run_name, "--workers", str(workers), "--min-workers",
            str(min_workers), "--hours", str(round(22 - (time.time() - t0) / 3600, 2)), "--status-name", name, *more,
            *(["--retry-failed"] if again else []))
        vol.commit()
        st = json.load(open(f"{top}/derived/reason-v2/status-{name}.json"))
        if st["stopped"] or again or run_name not in LONG:
            break
        again = st["chains_left"] < 20
    if st["stopped"] == "time limit":
        raise RuntimeError("time limit: the retry goes on from here")
    sheet = b""
    if chains and "--allow-many" not in (st["stopped"] or ""):       # `build` would refuse too: a person looks first
        run("reason_v2.py", "build", "--root", top, "--sources", sources, "--run", run_name, *many)
        run("reason_v2.py", "sheet", "--root", top, "--sources", sources, "--run", run_name, "--chains", str(chains), "--out", f"sheet-{run_name}")
        sheet = Path(f"{top}/derived/reason-v2/sheet-{run_name}/contact_sheet.jpg").read_bytes()
        vol.commit()
    elif run_name in LONG:
        print(f"{'finished' if finished(st) else 'STOPPED: ' + st['stopped']}, {st['chains_left']:,} chains left; nothing is published (see `publish`)", flush=True)
    return json.dumps(st), sheet


@app.local_entrypoint()
def label(sources: str = "", run: str = "off", max_chains: int = 0, workers: int = 64, min_workers: int = 32, chains: int = 0, sheet: str = "",
          name: str = "", hide_notes: bool = False, ivy_project: str = "", ivy_floor: float = 6.5, ask: str = "sensors", no_cloth: bool = False, allow_many: bool = False):
    if run in OLD_RUNS:
        raise SystemExit(f"nothing labelled: the run {run} goes by an older rule. Go on with it from the checkout it was started from, or take a new run name")
    new = run in LONG[1:]
    if not sources:
        raise SystemExit("nothing labelled: name the --sources")
    if new and (other := set(sources.split(",")) - set(NEW_ONLY.split(","))):
        raise SystemExit(f"nothing labelled: `publish` takes the run {run} for {NEW_ONLY or 'no source'} alone, not for {', '.join(sorted(other))}")
    args = (sources, run, max_chains, workers, min_workers, chains or (3 if sheet else 0), name or run, hide_notes, ivy_project, ivy_floor, ask, no_cloth, allow_many)
    if run in LONG and not (max_chains or chains or sheet):
        # spawned: Modal cancels a .remote call when the process that made it goes away, even in a detached app
        print("started", label_remote.spawn(*args).object_id, "(see `status`)")
        return
    st, jpg = label_remote.remote(*args)
    if jpg:
        Path(sheet).write_bytes(jpg) if sheet else None
    elif sheet:
        print(f"no pictures: {sheet} is left as it is")
    print(st)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=49152, timeout=4 * 3600, max_containers=1,
              secrets=[modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")])
def publish_remote(sources: str, hub: bool, sets: str = "v2", allow_many: bool = False) -> str:
    """The joined raw tables to the loader's folder (the loaders clean them as they read). hub: then, in this order, the raw
    files to the private set, the cleaned export to the public set, and the raw files the public set still has are deleted.
    sets: v2 (all that), bridge (the public Bridge set, in the same order; it needs nothing of the runs)."""
    view()
    if "v2" in sets.split(",") or not hub:
        run("reason_more.py", "publish", "--root", ROOT, "--sources", sources, *(["--allow-many"] if allow_many else []))
        vol.commit()
    if not hub:
        return "published to the volume"
    patterns = os.environ.get("OPI_PRIVATE_PATTERNS_TEXT", "").strip()
    if not patterns:
        raise RuntimeError("no private patterns in the opi-private secret: nothing may be pushed")
    Path("/tmp/patterns.txt").write_text(patterns + "\n")

    def sync(name: str, root: str, *more):
        p = subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/hf_backup.py", "sync", "--sets", name, *more],
                           capture_output=True, text=True, env={**os.environ, "OPI_DATA": root, "OPI_LEAK_PATTERNS": "/tmp/patterns.txt"})
        print(p.stdout[-4000:], p.stderr[-2000:], flush=True)
        last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        if p.returncode or not last.endswith(("OK", "in sync")):
            raise RuntimeError(f"{name} was not synced: {last[-300:]}")

    out = []
    if "v2" in sets.split(","):
        sync("reasoning-v2-runs", ROOT, "--rehash")            # a container has no record of the last upload: a changed file of the same size would stay old, and `retire` trusts this set
        run("reason_more.py", "export", "--root", ROOT, "--sources", sources)
        vol.commit()
        clean = f"{ROOT}/derived/reason-v2-clean"
        sync("reasoning-v2", clean, "--rehash")
        skipped = tuple(json.loads(Path(f"{clean}-skipped.json").read_text()))
        out.append(retire(clean, "reasoning-v2", "reasoning-v2-runs", "derived/", only=tuple(sources.split(","))) + (f"; left as they are in the public set: {', '.join(skipped)}" if skipped else ""))
    if "bridge" in sets.split(","):
        raw, clean = bridge_raw(), "/opi/bridge"
        run("reason_public.py", "--clean-from", raw, "--out", f"{clean}/derived/reason_public", OPI_DATA=clean)
        sync("reasoning-public", clean, "--rehash")
        out.append(retire(f"{clean}/derived/reason_public", "reasoning-public", "reasoning", "data/", BRIDGE_RAW))
    return "\n".join(out)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=24576, timeout=3600, max_containers=1,
              secrets=[modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")])
def empty_remote(sources: str, write: bool) -> str:
    """The public reasoning tables of these sources, each replaced by an empty one, and their lists of episodes with another task's instruction, brought up to date. These files (and the set's README) are sent, and nothing
    is deleted; the old tables stay in the Hub's history. Without write it says what would change."""
    from huggingface_hub import HfApi
    import pyarrow.parquet as pq
    view()
    import hf_backup as H
    from reason_ends import NO_REASONING
    names = sources.split(",")
    if bad := [x for x in names if x not in NO_REASONING]:
        raise RuntimeError(f"{', '.join(bad)} gives reasoning: nothing is emptied")
    s, clean = {x.name: x for x in H.SETS}["reasoning-v2"], f"{ROOT}/derived/reason-v2-clean"
    api, tables = HfApi(token=H.token()), {f"derived/reason-v2/{x}/label-off/reasoning.parquet" for x in names}
    there = lambda: {x.path: x.blob_id for x in api.list_repo_tree(s.repo, repo_type="dataset", recursive=True) if hasattr(x, "blob_id")}
    before = there()
    if lost := tables - set(before):
        raise RuntimeError(f"{s.repo} has no {', '.join(sorted(lost))}")
    run("reason_more.py", "export", "--root", ROOT, "--sources", sources)
    keep = tables | {x.replace("reasoning.parquet", "mismatched.json") for x in tables}
    for p in [p for p in Path(clean).rglob("*") if p.is_file()]:
        if p.relative_to(clean).as_posix() not in keep:
            p.unlink()                                   # the chains and keyframes that are public stay as they are
    files = sorted(H.local_files(s, Path(clean)))
    if set(files) != keep or any(pq.read_metadata(f"{clean}/{x}").num_rows for x in tables):
        raise RuntimeError(f"nothing sent: the copy is not empty tables and their lists alone: {files}")
    if not write:
        return f"{s.repo}: would send {', '.join(files)} and the README; nothing sent"
    patterns = os.environ.get("OPI_PRIVATE_PATTERNS_TEXT", "").strip()
    if not patterns:
        raise RuntimeError("no private patterns in the opi-private secret: nothing may be pushed")
    Path("/tmp/patterns.txt").write_text(patterns + "\n")
    p = subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/hf_backup.py", "sync", "--sets", s.name, "--rehash"], capture_output=True, text=True,
                       env={**os.environ, "OPI_DATA": clean, "OPI_LEAK_PATTERNS": "/tmp/patterns.txt"})
    after = there()
    changed = sorted(f for f in {*before, *after} if before.get(f) != after.get(f))
    said = f"{s.repo}: changed {', '.join(changed) or 'nothing'}; {len(set(before) & set(after)) - sum(f in before and f in after for f in changed)} files as before"
    if p.returncode or not p.stdout.strip().endswith(("OK", "in sync")) or set(changed) - keep - {"README.md"}:
        raise RuntimeError(f"LOOK AT THE HUB. {said}. {p.stdout[-600:]} {p.stderr[-600:]}")
    return said + (f". Already as they should be: {', '.join(sorted(tables - set(changed)))}" if tables - set(changed) else "")


@app.local_entrypoint()
def empty(sources: str, cleaner: str = "", write: bool = False):
    """Replace the public reasoning tables of sources without reasoning by empty ones: an action of its own, never part of a publish. --cleaner: the merged commit, as for publish."""
    path = "stages/00-set-the-table/data/reason_ends.py"
    if write and (not cleaner or subprocess.run(["git", "show", f"{cleaner}:{path}"], cwd=LOCAL_REPO, capture_output=True, check=True).stdout != (LOCAL_REPO / path).read_bytes()):
        raise SystemExit("nothing sent: give --cleaner <commit> with the reason_ends.py that is here, once it is merged")
    print(empty_remote.remote(sources, write))


BRIDGE_RAW = "raw-public/"                # in the private set "reasoning": the public Bridge set as it was before the cleaning


def bridge_raw() -> str:
    """The raw Bridge export, from its private backup; the first time, that backup is made from the public set and checked."""
    from huggingface_hub import HfApi, snapshot_download
    import hf_backup as H
    api, sets, to = HfApi(token=H.token()), {s.name: s for s in H.SETS}, Path("/opi/bridge-raw")
    public, private = sets["reasoning-public"].repo, sets["reasoning"].repo
    if not api.repo_info(private, repo_type="dataset").private:
        raise RuntimeError(f"{private} is not private")
    if BRIDGE_RAW + "stats.json" not in api.list_repo_files(private, repo_type="dataset"):
        rev = api.repo_info(public, repo_type="dataset").sha
        snapshot_download(public, repo_type="dataset", revision=rev, local_dir=to, token=H.token(),
                          allow_patterns=["data/*", "stats.json", "README.md"])
        if "think_raw" not in json.loads((to / "stats.json").read_text())["columns"]:
            raise RuntimeError("the public Bridge set is not the raw one, and there is no private backup of it")
        api.upload_folder(repo_id=private, repo_type="dataset", folder_path=to, path_in_repo=BRIDGE_RAW.rstrip("/"),
                          ignore_patterns=[".cache/*"], commit_message="The public Bridge reasoning set before the cleaning")
        def blobs(repo, at, **kw):
            return {f.path.removeprefix(at): f.blob_id for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, **kw)
                    if hasattr(f, "blob_id") and f.path.startswith(at) and not f.path.endswith(".gitattributes")}
        if (was := blobs(public, "", revision=rev)) != blobs(private, BRIDGE_RAW):
            raise RuntimeError(f"the private backup differs from the public set ({len(was)} files): nothing was changed there")
        shutil.rmtree(to)
    snapshot_download(private, repo_type="dataset", local_dir=to, token=H.token(), allow_patterns=[BRIDGE_RAW + "*"])
    return f"{to}/{BRIDGE_RAW.rstrip('/')}"


def retire(clean: str, public: str, private: str, under: str, kept_at: str = "", only: tuple = ()) -> str:
    """Delete the files of the public set (in the folder `under`) that are neither in the cleaned export nor of a kind the set
    publishes, once the private set has every one of them (in the folder kept_at). The first round's chains and keyframes are not
    on the volume, so not in the export: they stay (on 26 December they were deleted with the raw files, and put back). only: the sources that this
    publish names; nothing outside their folders is ever deleted, whether the export has it or not."""
    from huggingface_hub import HfApi
    import hf_backup as H
    api, sets = HfApi(token=H.token()), {s.name: s for s in H.SETS}
    part, public, private = sets[public].parts[0], sets[public].repo, sets[private].repo
    have = {p.relative_to(clean).as_posix() for p in Path(clean).rglob("*") if p.is_file()}
    kept = set(api.list_repo_files(private, repo_type="dataset"))
    old = [f for f in api.list_repo_files(public, repo_type="dataset") if f.startswith(under) and f not in have
           and not H.published_kind(part, f) and (not only or any(f"/{s}/" in f for s in only))]
    lost = [f for f in old if kept_at + f not in kept]
    if lost:
        raise RuntimeError(f"not in the private set, so nothing was deleted: {lost[:5]}")
    if old:
        api.delete_files(public, old, repo_type="dataset", commit_message="Raw labels replaced by the cleaned ones")
    return f"{public}: {len(have)} files, {len(old)} raw files deleted"


@app.local_entrypoint()
def publish(cleaner: str = "", sources: str = "", hub: bool = True, sets: str = "v2", allow_many: bool = False):
    """Only the named sources go to the Hub; what is public of the others stays as it is. --sets bridge: only the public Bridge set. --cleaner: the commit with the agreed version of reason_ends.py; the code sent must contain exactly that file."""
    if not sources and ("v2" in sets.split(",") or not hub):
        raise SystemExit("nothing published: name the --sources")
    if hub:
        path = "stages/00-set-the-table/data/reason_ends.py"
        if not cleaner:
            raise SystemExit("give --cleaner <commit>: the public labels need the agreed cleaner")
        agreed = subprocess.run(["git", "show", f"{cleaner}:{path}"], cwd=LOCAL_REPO, capture_output=True, check=True).stdout
        if agreed != (LOCAL_REPO / path).read_bytes():
            raise SystemExit(f"{path} here is not the one of {cleaner}: merge it first")
    print(publish_remote.remote(sources, hub, sets, allow_many))


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=24576, timeout=3600, max_containers=1)
def finds_remote(sources: str, write: bool) -> str:
    view()
    p = subprocess.run([sys.executable, f"{REPO}/stages/00-set-the-table/data/reason_more.py", "finds", "--root", ROOT, "--sources", sources, *(["--write"] if write else [])], capture_output=True, text=True, cwd=REPO)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-1500:])
    if write:
        vol.commit()
    return p.stdout.strip()


@app.local_entrypoint()
def finds(sources: str, write: bool = False):
    """The sources that give no reasoning: the episodes that any of their runs found to carry another task's instruction, counted; --write also lists them for the loader."""
    print(finds_remote.remote(sources, write))


@app.function(image=image, volumes={DATA: vol}, cpu=0.5, memory=1024, timeout=300)
def status_remote(run_name: str) -> str:
    p = Path(f"{GATES}/derived/reason-v2-more/derived/reason-v2/status-{run_name}.json")
    return p.read_text() if p.exists() else "{}"


@app.local_entrypoint()
def status(names: str = "off"):
    for n in names.split(","):
        print(status_remote.remote(n))
