"""Pack the paired value stores (paired.py) on Modal CPU containers and send them to the Hub.

Run from the repo root with MODAL_ENVIRONMENT set, after paired.py has written <folder>/<source>.plan.json:
  modal run stages/06-v2-data/paired_modal.py::index --work <folder>      # RoboArena's stripped index, before its plan
  modal run stages/06-v2-data/paired_modal.py::pilot --source <name> --work <folder> --pairs 6   # a store of its own
  modal run --detach stages/06-v2-data/paired_modal.py::pack --source <name> --work <folder>     # plan, shards, checks
  modal run --detach stages/06-v2-data/paired_modal.py::upload --repo <repo> --sources a,b --readme <card>
Start a detached run with nohup and a log file, never inside a timeout: killing the local client can cancel it.
CPU containers only, each with a timeout. A shard downloads only the files it needs and deletes them after;
a done shard is skipped, so a failed run is started again as it was.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = "/data"
WORK = f"{DATA}/open-pi-data/derived/paired"     # <source>/stage is repo-shaped: datasets/v2/<source>/...
RAW = "/tmp/raw"
CODE = "/opt/opi/stages/06-v2-data"
CPU, WORKERS = 4.0, 8
STATS_REPO = {"droid": "open-pi-v2-droid", "yam_molmoact": "open-pi-v2-yam-molmoact"}

app = modal.App("open-pi-paired")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("opi-hf")]
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "huggingface_hub==2.8.0")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1"}))
git_image = image.apt_install("git").pip_install("pyyaml==6.0.3")
if modal.is_local():
    _add = lambda im: (im.add_local_dir(HERE, CODE, ignore=_skip)
                       .add_local_file(HERE.parent / "00-set-the-table" / "data" / "common.py",
                                       "/opt/opi/stages/00-set-the-table/data/common.py"))
    image, git_image = _add(image), _add(git_image)


def _code():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def _store(source: str, pilot: bool = False) -> Path:
    return Path(WORK) / (source + ("-pilot" if pilot else "")) / "stage" / "datasets" / "v2" / source


def _fetch(repo: str, revision: str, names: list[str], root: str, threads: int = 4) -> str:
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    def one(name):
        for attempt in range(8):
            try:
                return hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=root)
            except Exception as e:                # noqa: BLE001
                print(f"download: {type(e).__name__}, retry {attempt + 1}", flush=True)
                time.sleep(30 * (attempt + 1))
        raise RuntimeError(f"could not download {name}")
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, names))
    return root


@app.function(image=git_image, cpu=2.0, memory=8192, timeout=1200)
def index_remote() -> list[dict]:
    """RoboArena's stripped index. The 3,883 metadata files name their evaluators, so the release's small files
    are fetched in one go into memory (/dev/shm), never to a disk, and only the stripped rows leave
    (roboarena.py, R1). The videos and NPZs stay pointers."""
    import subprocess

    import yaml
    _code()
    import paired
    from sources import SOURCES
    src, d = SOURCES["roboarena_paired"], "/dev/shm/ra"
    git = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True, text=True,
                                    env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")).stdout
    os.makedirs(d)
    try:
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", f"https://huggingface.co/datasets/{src.repo}", src.revision)
        git("checkout", "-q", "FETCH_HEAD", "--", "evaluation_sessions")
        files = [p for p in git("ls-files").splitlines()]
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        metas = [(p.split("/")[1], yaml.load(open(f"{d}/{p}"), Loader=loader)) for p in files if p.count("/") == 2 and p.endswith("/metadata.yaml")]
        return paired.index_roboarena(metas, files)
    finally:
        shutil.rmtree(d, ignore_errors=True)


@app.function(image=image, volumes={DATA: vol}, timeout=600)
def put_plan(plan: dict, pilot: bool) -> int:
    _code()
    import pack_v2
    from common import atomic_write_json
    out = _store(plan["source"], pilot)
    old = out / "meta" / "plan.json"
    if list((out / "reports").glob("shard-*.json")) and json.load(open(old)) != plan:
        raise SystemExit(f"{plan['source']} has shards of another plan: remove its stage to plan again")
    atomic_write_json(old, plan)
    vol.commit()
    return len(plan["shards"])


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=CPU, memory=16384, timeout=5400, retries=1,
              max_containers=6)
def shard(source: str, k: int, pilot: bool = False) -> dict:
    """One data shard and its wrist sidecar."""
    _code()
    import pack_v2
    import pack_wrist
    import paired
    import wrist_pair
    from sources import SOURCES, TWO_WRISTS
    t0, src, out, two = time.time(), SOURCES[source], _store(source, pilot), source in TWO_WRISTS
    main = pack_v2.shard_paths(out, k)[2].exists()
    if main and (wrist_pair.done(out, k) if two else (out / "wrist" / f"shard-{k:04d}.parquet").exists()):
        return dict(shard=k, skipped=True)
    units = json.load(open(out / "meta" / "plan.json"))["shards"][k]
    # a shard whose main frames are packed keeps them and needs its wrist videos only
    names = sorted({n for u in units for n in ([] if main else [u.get("data") or u.get("npz"), u["video"][0]]) + [w[0] for w in u["wrist"]]})
    root = _fetch(src.repo, src.revision, names, f"{RAW}/{source}-{k}")
    t_dl, gb = time.time() - t0, sum(os.path.getsize(f"{root}/{n}") for n in names) / 1e9
    units = [dict(u, root=root) for u in units]
    rep = json.load(open(pack_v2.shard_paths(out, k)[2])) if main else pack_v2.pack_shard(src, out, k, units, WORKERS, packer=paired.pack_episode)
    bad = {b["episode"] for b in rep["bad_episodes"]}
    if two:
        wr = wrist_pair.pack_shard(source, out, k, units, WORKERS, paired.wrist_episode)
        print(json.dumps(dict(shard=k, against_stitched=wr["against_stitched"])), flush=True)
    else:
        jobs = {u["episode"]: dict(source=source, camera="wrist", unit=u) for u in units if u["episode"] not in bad}
        wr = pack_wrist.pack_shard(source, out, k, jobs, WORKERS)
        pack_wrist.check(out, [k])
    vol.commit()
    shutil.rmtree(root, ignore_errors=True)
    r = dict(shard=k, episodes=rep["episodes"], frames=rep["frames"], kb=rep["kb_per_frame"], bad=len(bad),
             errors=rep["bad_episodes"][:3], short=rep["short_videos"], wrist_rows=wr["with_wrist"], wrist_missing=wr["missing_why"],
             files=len(names), download_gb=round(gb, 1), download_s=round(t_dl), seconds=round(time.time() - t0))
    print(json.dumps(r), flush=True)
    return r


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=2.0, memory=16384, timeout=1800)
def finish(source: str, pilot: bool = False) -> dict:
    """episodes.parquet, info.json, wrist.json (or wrist_pair.json) and the borrowed statistics; then paired.check_store and a load."""
    _code()
    import pyarrow.parquet as pq

    import pack_v2
    import pack_wrist
    import paired
    import stats_v2
    from load_options import LoadOptions
    import wrist_pair
    from sources import SOURCES, TWO_WRISTS
    from v2_frames import V2Frames, V2Source
    src, out = SOURCES[source], _store(source, pilot)
    plan = json.load(open(out / "meta" / "plan.json"))
    info = pack_v2.finalize(src, out, plan)
    p = out / "meta" / "episodes.parquet"
    t = pq.read_table(p)
    whole = paired.drop_halves(t)
    pq.write_table(whole, p.with_suffix(".tmp"), compression="zstd")
    os.replace(p.with_suffix(".tmp"), p)
    ok = whole["success"].to_pylist()
    rows = whole["n_rows"].to_pylist()
    info.update(value_only=True, episodes=len(whole), successes=sum(ok), failures=len(ok) - sum(ok), pairs=len(ok) // 2,
                halves_dropped=len(t) - len(whole), frames_listed=sum(rows), match_groups=len(set(whole["match_group"].to_pylist())),
                win_rows=sum(n for n, y in zip(rows, ok) if y), plan_report=plan["report"],
                hours_native=round(sum(n / f for n, f in zip(whole["length"].to_pylist(), whole["fps"].to_pylist())) / 3600, 2),
                camera=src.camera if source != "roboarena_paired" else "per episode (episodes.parquet)",
                labels="scored by the people who ran the policies; failures scored above "
                       f"{paired.MAX_PARTIAL} left out (paired.py)")
    if source == "robocolosseum_yam":
        info["units"] = "joints in degrees, grippers 0 ... 100 (100 = open); left arm 0-6, right arm 7-13"
    pack_v2.atomic_write_json(out / "meta" / "info.json", info)
    if source in TWO_WRISTS:
        w = wrist_pair.info(source, out, paired.WRIST_KEYS[source])
    else:
        reps = [json.load(open(out / "reports" / f"wrist-shard-{k:04d}.json")) for k in range(len(plan["shards"]))]
        pack_wrist.check(out, list(range(len(reps))))
        add = lambda key: sum(r[key] for r in reps)
        w = dict(format=pack_wrist.FORMAT, source=source, camera=list(paired.WRIST_KEYS.get(source, ("video_wrist",))), layout="one view",
                 image_size=256, jpeg_quality=90, jpeg_subsampling="4:4:4", shards=len(reps), rows=add("rows"), rows_with_wrist=add("with_wrist"),
                 coverage=round(add("with_wrist") / max(add("rows"), 1), 4), episodes=add("episodes"),
                 episodes_with_wrist=add("episodes_with_wrist"), gb=round(add("tar_bytes") / 1e9, 2))
        pack_v2.atomic_write_json(out / "meta" / "wrist.json", w)
    checks = paired.check_store(out)
    from huggingface_hub import HfApi
    me, name = HfApi().whoami()["name"], f"datasets/v2/{src.stats_from}/meta/stats.json"
    root = Path(_fetch(f"{me}/{STATS_REPO[src.stats_from]}", "main", [name], "/tmp/stats")) / "datasets" / "v2"
    st = stats_v2.borrowed(out, root)
    pack_v2.atomic_write_json(out / "meta" / "stats.json", st)
    fr = V2Frames(source, "train", root=out.parent, options=LoadOptions())
    s = V2Source(fr).get(len(fr) // 2)
    vol.commit()
    return dict(source=source, episodes=info["episodes"], pairs=info["pairs"], dropped=info["halves_dropped"], bad=info["bad_episodes"],
                frames=info["frames_listed"], win_share_of_rows=round(info["win_rows"] / info["frames_listed"], 3), hours=info["hours_native"],
                gb=info["jpeg_gb"], wrist_gb=w["gb"], wrist_coverage=w["coverage"],
                blank=info["frames_std_below_2"], short=info["short_videos"], inside=st["inside_share"], checks=checks,
                sample={k: str(v) for k, v in s["value"].items()}, train_rows=len(fr))


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=8192, timeout=1800, max_containers=6)
def motion(source: str, k: int, pilot: bool = False) -> list[dict]:
    _code()
    import paired
    return paired.view_motion(_store(source, pilot), k)


@app.function(image=image, volumes={DATA: vol}, secrets=secrets, cpu=2.0, memory=4096, timeout=3 * 3600)
def send(repo: str, sources: list[str], readme: str, batch_gb: float = 10.0) -> dict:
    """The stores to one public dataset repository, in commits of about batch_gb; a rerun sends what is missing."""
    from huggingface_hub import HfApi, create_repo
    _code()
    from sources import SOURCES
    if not all(SOURCES[s].redistribute for s in sources):
        raise SystemExit("a source here may not be redistributed")
    api = HfApi()
    repo = f"{api.whoami()['name']}/{repo}"
    create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
    sent, n_missing, gb = 0, 0, 0.0
    api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset", commit_message="Card")
    for s in sources:
        stage = Path(WORK) / s / "stage"
        size = {p.relative_to(stage).as_posix(): p.stat().st_size for p in stage.rglob("*")
                if p.is_file() and ".tmp" not in p.name and p.name != "plan.json"}

        def missing():
            have = {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True) if hasattr(e, "size")}
            # tables and small files are always sent again: a new one can have the old one's size
            return [f for f in sorted(size) if have.get(f) != size[f]]
        todo = sorted(set(missing()) | {f for f in size if "/meta/" in f})
        batches, cur, n = [], [], 0
        for f in todo:
            cur.append(f)
            n += size[f]
            if n >= batch_gb * 1e9:
                batches.append(cur)
                cur, n = [], 0
        for b in batches + ([cur] if cur else []):
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=stage, allow_patterns=b, commit_message=f"{s}: {len(b)} files")
            print(f"{s}: {len(b)} files sent", flush=True)
        sent += len(todo)
        n_missing += len(missing())
        gb += sum(size.values()) / 1e9
    return dict(repo=repo, sent=sent, n_missing=n_missing, gb=round(gb, 2), private=api.repo_info(repo, repo_type="dataset").private)


def _run(source: str, plan: dict, pilot: bool):
    n, bad = put_plan.remote(plan, pilot), 0
    for r in shard.starmap([(source, k, pilot) for k in range(n)], return_exceptions=True):
        if isinstance(r, Exception):
            bad += 1
            print("shard failed:", type(r).__name__, str(r)[:300], flush=True)
        else:
            print(json.dumps(r), flush=True)
    print(f"{source}: {n - bad} of {n} shards done", flush=True)
    if not bad:
        print(json.dumps(finish.remote(source, pilot), indent=1), flush=True)


@app.local_entrypoint()
def index(work: str):
    rows = index_remote.remote()
    Path(work, "roboarena_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} rollouts", flush=True)


@app.local_entrypoint()
def pilot(source: str, work: str, pairs: int = 6):
    """A few whole pairs, evenly spaced over the plan and over how they were paired, in a store of their own."""
    plan = json.load(open(Path(work) / f"{source}.plan.json"))
    units = [u for s in plan["shards"] for u in s]
    how = {u["extra"]["pair"]: u["extra"]["pair_by"] for u in units}
    pick = []
    for h in sorted(set(how.values())):
        ps = sorted(p for p, x in how.items() if x == h)
        k = max(1, round(pairs / len(set(how.values()))))
        pick += [ps[int((i + 0.5) * len(ps) / k)] for i in range(min(k, len(ps)))]
    units = [dict(u, episode=i) for i, u in enumerate(u for u in units if u["extra"]["pair"] in set(pick))]
    _run(source, dict(plan, episodes=len(units), shards=[units]), True)


@app.local_entrypoint()
def pack(source: str, work: str):
    _run(source, json.load(open(Path(work) / f"{source}.plan.json")), False)


@app.local_entrypoint()
def check(source: str):
    """The last step of pack alone, for a store whose shards are all there."""
    print(json.dumps(finish.remote(source), indent=1), flush=True)


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=1800)
def wrist_finish(source: str) -> dict:
    _code()
    import paired
    import wrist_pair
    w = wrist_pair.info(source, _store(source), paired.WRIST_KEYS[source])
    vol.commit()
    return w


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=2048, timeout=300)
def n_shards(source: str) -> int:
    return len(json.load(open(_store(source) / "meta" / "plan.json"))["shards"])


@app.local_entrypoint()
def wrists(source: str = "robocolosseum_yam"):
    """The wrist pair of a packed two-arm store (sources.TWO_WRISTS): shard() leaves the main frames as they are."""
    n, bad = n_shards.remote(source), 0
    for r in shard.starmap([(source, k) for k in range(n)], return_exceptions=True):
        bad += isinstance(r, Exception)
        print(f"failed: {type(r).__name__} {str(r)[:300]}" if isinstance(r, Exception) else json.dumps(r), flush=True)
    print(f"{source}: {n - bad} of {n} shards done", flush=True)
    if not bad:
        print(json.dumps(wrist_finish.remote(source), indent=1), flush=True)


@app.local_entrypoint()
def views(source: str, work: str):
    """How much every episode's two views change (paired.view_motion), to <folder>/<source>.views.json."""
    n = len(json.load(open(Path(work) / f"{source}.plan.json"))["shards"])
    rows = [r for part in motion.starmap([(source, k) for k in range(n)]) for r in part]
    Path(work, f"{source}.views.json").write_text(json.dumps(rows))
    print(f"{source}: {len(rows)} episodes", flush=True)


@app.local_entrypoint()
def upload(repo: str, sources: str, readme: str):
    print(json.dumps(send.remote(repo, sources.split(","), open(readme).read()), indent=1))
