# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0", "pyarrow==26.0.1", "numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Move stage-2 runs (and, for tests, a small part of the data) between a rented GPU machine and
Hugging Face. job.sh calls it.

  uv run --script hf_runs.py restore --data-root DIR [--mix 2a] [--tiny]
      Download only the files that stage 2a and its gate read: the image-text index, the checked
      Bridge records, any D7 shards, and the image tar files that the training records of the mix
      and every held-out record point to. Which dataset repository holds a file comes from
      SETS in stages/00-set-the-table/data/hf_backup.py. --tiny downloads the tables and only the
      smallest tar file (a test of the plumbing). A full run restores every set with hf_backup.py instead.
  uv run --script hf_runs.py ensure-repo
      Create the private run repository if it is missing; stop if it is public.
  uv run --script hf_runs.py pull --run-id ID --out DIR --page DIR
      Download a run saved earlier (the resumable checkpoint, the gate baseline, the run page),
      so that training continues where it stopped.
  uv run --script hf_runs.py push --run-id ID --out DIR --page DIR [--log FILE ...] [--big]
      Upload what changed since the last push. --big also sends final.pt. baseline.pt is never sent.
  uv run --script hf_runs.py get --path RUN_ID/FILE --dest LOCAL
      Download one file (an eval-step copy of the weights, say).
  uv run --script hf_runs.py delete --path RUN_ID[/FILE]
      Remove a run (test runs) or one of its files (a finished run's latest.pt) from the repository.

Layout in the run repository:  <run id>/out/...  (the run's output folder: ckpt/latest.pt,
final.pt, gate-baseline.json, gate-*.json, results.json),  <run id>/run-page/...  and
<run id>/logs/... . After a large file is replaced, the history is squashed so the old copy
stops counting against the account's private storage.

The token comes from $HF_TOKEN or ~/.config/open-pi/hf_token. It is never printed.
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stages" / "00-set-the-table" / "data"))
import hf_backup as HB  # noqa: E402  (SETS: which dataset repository holds which paths)

RUNS_REPO = os.environ.get("OPI_RUNS_REPO", f"{HB.USER}/open-pi-runs")
STATE = Path(os.environ.get("OPI_PUSH_STATE", "~/.cache/open-pi-runs-push.json")).expanduser()
BIG = 1 << 30                                  # files above this trigger a history squash when replaced
SKIP = ("*.tmp*", "*/final-step*.pt", "final-step*.pt")


def say(*a):
    print(time.strftime("%H:%M:%S"), "hf_runs:", *a, flush=True)


def token() -> str:
    t = os.environ.get("HF_TOKEN") or (HB.TOKEN_FILE.read_text().strip() if HB.TOKEN_FILE.exists() else "")
    if not t:
        sys.exit("hf_runs: no token (HF_TOKEN or ~/.config/open-pi/hf_token)")
    return t


def api():
    from huggingface_hub import HfApi
    return HfApi(token=token())


# ---------- restore ----------

def holder(path: str):
    """The backup set (hf_backup.SETS) whose parts hold this path under the data root."""
    for s in HB.SETS:
        for part in s.parts:
            if path == part.path:
                rel = Path(path).name
            elif path.startswith(part.path.rstrip("/") + "/"):
                rel = path[len(part.path.rstrip("/")) + 1:]
            else:
                continue
            if part.include is not None and not any(fnmatch.fnmatch(rel, g) for g in part.include):
                continue
            if any(fnmatch.fnmatch(rel, g) for g in part.exclude):
                continue
            return s
    return None


def download(hf, files: list[str], root: Path):
    """Download data-root paths, grouped by the repository that holds them."""
    from huggingface_hub import snapshot_download
    by_set: dict[str, list[str]] = {}
    for f in files:
        s = holder(f)
        if s is None:
            sys.exit(f"hf_runs: no backup set holds {f}")
        by_set.setdefault(s.name, []).append(f)
    for name, fs in by_set.items():
        s = HB.BY_NAME[name]
        base = s.base.rstrip("/")
        pats = [f[len(base) + 1:] if base else f for f in fs]
        t0 = time.time()
        say(f"download {len(pats)} files from {s.repo}")
        snapshot_download(s.repo, repo_type="dataset", local_dir=root / s.base, token=token(),
                          allow_patterns=pats, max_workers=16)
        say(f"  done in {time.time() - t0:.0f} s")


def cmd_restore(a):
    root = Path(a.data_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    hf = api()
    # 1. The tables: the index, the checked Bridge records and any D7 shards.
    wanted = ["derived/imagetext/index.parquet", "derived/imagetext/records/bridge_verified.parquet"]
    g = HB.BY_NAME["bridge-grounding"]
    d7 = [f for f in hf.list_repo_files(g.repo, repo_type="dataset")
          if fnmatch.fnmatch(f, "derived/imagetext/records/d7/*.parquet")]
    download(hf, wanted + d7, root)
    # 2. The image tar files those records point to, for the mix's training buckets and every held-out record.
    sys.path.insert(0, str(REPO / "stages" / "00-set-the-table" / "data"))
    from imagetext_loader import ImageTextRecords, mix_weights
    train = ImageTextRecords("train", root=root)
    w = mix_weights(train, a.mix)
    codes = set(train.tar_code[w > 0].tolist())
    tars = {train.tar_names[c] for c in codes}
    held = ImageTextRecords("heldout", root=root, d7_glob=None)
    tars |= set(held.tar_names)
    tars = sorted(tars)
    sizes = {}
    for name in {holder(t).name for t in tars if holder(t)}:
        s = HB.BY_NAME[name]
        info = hf.dataset_info(s.repo, files_metadata=True)
        base = s.base.rstrip("/")
        for sib in info.siblings:
            sizes[f"{base}/{sib.rfilename}" if base else sib.rfilename] = sib.size or 0
    missing = [t for t in tars if t not in sizes]
    if missing:
        sys.exit(f"hf_runs: {len(missing)} tar files are on no repository, e.g. {missing[:3]}")
    total = sum(sizes[t] for t in tars)
    say(f"mix {a.mix}: {len(train):,} training records ({int((w > 0).sum()):,} drawn), {len(held):,} held out; "
        f"{len(tars)} tar files, {total / 1e9:.1f} GB")
    if a.tiny:
        tars = [min(tars, key=lambda t: sizes[t])]
        total = sizes[tars[0]]
        say(f"--tiny: only {tars[0]} ({total / 1e6:.0f} MB)")
    free = shutil.disk_usage(root).free
    have = sum((root / t).stat().st_size for t in tars if (root / t).exists())
    if free < total - have + a.headroom_gb * 1e9:
        sys.exit(f"hf_runs: {free / 1e9:.0f} GB free, need {(total - have) / 1e9:.0f} GB plus {a.headroom_gb} GB headroom")
    download(hf, tars, root)
    bad = [t for t in tars if not (root / t).exists() or (root / t).stat().st_size != sizes[t]]
    if bad:
        sys.exit(f"hf_runs: {len(bad)} files are missing or the wrong size after the download, e.g. {bad[:3]}")
    say(f"restore done: {len(tars)} tar files check out")


# ---------- runs ----------

def ensure_repo(hf):
    hf.create_repo(RUNS_REPO, repo_type="model", private=True, exist_ok=True)
    if not hf.model_info(RUNS_REPO).private:
        sys.exit(f"hf_runs: {RUNS_REPO} is public; runs go only to a private repository")


def cmd_ensure_repo(a):
    ensure_repo(api())
    say(f"{RUNS_REPO} is private and ready")


def cmd_pull(a):
    from huggingface_hub import hf_hub_download
    hf = api()
    ensure_repo(hf)
    files = [f for f in hf.list_repo_files(RUNS_REPO) if f.startswith(a.run_id + "/")]
    dest = {"out": Path(a.out), "run-page": Path(a.page)}
    n, pulled = 0, {}
    for f in files:
        top, rel = f[len(a.run_id) + 1:].split("/", 1) if "/" in f[len(a.run_id) + 1:] else ("", "")
        # Not needed to resume: the eval-step weights and the simulator outputs (many small files).
        if (top not in dest or rel == "baseline.pt" or rel.startswith(("eval-ckpt/", "sim/"))
                or any(fnmatch.fnmatch(rel, p) for p in SKIP)):
            continue
        target = dest[top] / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(hf_hub_download(RUNS_REPO, f, token=token(), local_dir=target.parent / ".pull"))
        os.replace(tmp, target)
        n += 1
        say(f"pulled {f} ({target.stat().st_size / 1e6:.1f} MB)")
        pulled[f] = [target.stat().st_size, target.stat().st_mtime_ns]
    # What came down is already on the Hub: the next push skips it until it changes.
    if pulled:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        st = json.loads(STATE.read_text()) if STATE.exists() else {}
        st.setdefault(RUNS_REPO, {}).update(pulled)
        STATE.write_text(json.dumps(st))
    for d in dest.values():
        shutil.rmtree(d / ".pull", ignore_errors=True)
        for sub in list(d.rglob(".pull")):
            shutil.rmtree(sub, ignore_errors=True)
    say(f"pull: {n} files of run {a.run_id}" if n else f"pull: nothing saved yet for run {a.run_id}")


def changed(files: dict[str, Path], state: dict) -> dict[str, Path]:
    out = {}
    for repo_path, p in files.items():
        st = p.stat()
        if state.get(repo_path) != [st.st_size, st.st_mtime_ns]:
            out[repo_path] = p
    return out


def remote_sizes(hf) -> dict[str, int]:
    return {e.path: e.size for e in hf.list_repo_tree(RUNS_REPO, recursive=True) if hasattr(e, "size")
            and e.__class__.__name__ == "RepoFile"}


def fit_quota(hf, stats: dict, remote: dict) -> list[str]:
    """Make room in the account's private storage (OPI_HF_QUOTA_GB, default 95 of the free 100 GB)
    for the files about to go up. In order: remove the old copies of large files this push
    replaces (the copy on this machine is newer); then the oldest eval-step weights
    (<run>/out/eval-ckpt/*), keeping the newest of each run. Returns the files that still do not
    fit; they wait for a later push."""
    limit = float(os.environ.get("OPI_HF_QUOTA_GB", 95)) * 1e9
    if not any(v[0] > BIG // 8 for v in stats.values()):    # small pushes: no need to look (saves API calls)
        return []
    try:
        others = sum(b for r, b in HB.private_used_bytes()[1] if not r.endswith("/" + RUNS_REPO))
    except Exception as e:      # the storage figures are a guide; never stop a backup over them
        say(f"quota: could not read the private storage in use ({type(e).__name__}); pushing anyway")
        return []
    new = sum(v[0] for v in stats.values())

    def used():
        return others + sum(remote.values())

    def remove(paths, why):
        for rp in paths:
            hf.delete_file(rp, repo_id=RUNS_REPO, commit_message=f"quota: remove {rp}")
            remote.pop(rp, None)
            say(f"quota: removed {rp} ({why})")
        hf.super_squash_history(repo_id=RUNS_REPO, commit_message="squash after a quota cleanup")

    if used() + new <= limit:
        return []
    say(f"quota: {used() / 1e9:.1f} GB in use + {new / 1e9:.1f} GB new > {limit / 1e9:.0f} GB")
    old = [rp for rp, v in stats.items() if v[0] > BIG and rp in remote]
    if old:
        remove(old, "replaced by this push")
    if used() + new > limit:
        evals = sorted(rp for rp in remote if "/out/eval-ckpt/" in rp)
        newest = {rp.split("/")[0]: rp for rp in evals}        # sorted: the last per run is its newest step
        drop = []
        for rp in evals:
            if rp in newest.values():
                continue
            drop.append(rp)
            if used() + new - sum(remote[d] for d in drop) <= limit:
                break
        if drop:
            remove(drop, "older eval-step weights")
    if used() + new <= limit:
        return []
    wait = sorted((rp for rp, v in stats.items() if v[0] > BIG), key=lambda rp: -stats[rp][0])
    left, out = used() + new, []
    for rp in wait:
        if left <= limit:
            break
        out.append(rp)
        left -= stats[rp][0]
    say(f"quota: NOT uploading {out}: the private storage is full; free some or raise OPI_HF_QUOTA_GB")
    return out


def cmd_push(a):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    lock = open(STATE.with_suffix(".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)       # one push at a time (the periodic backup and the final one)
    state_all = json.loads(STATE.read_text()) if STATE.exists() else {}
    state = state_all.setdefault(RUNS_REPO, {})
    files: dict[str, Path] = {}
    for top, d in (("out", Path(a.out)), ("run-page", Path(a.page))):
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            rel = p.relative_to(d).as_posix()
            if not p.is_file() or ".pull" in rel or any(fnmatch.fnmatch(rel, g) for g in SKIP):
                continue
            # baseline.pt (the projector-only weights) stays on the machine: gate-baseline.json is
            # what the gate needs, and private storage is limited.
            if top == "out" and (rel == "baseline.pt" or (rel == "final.pt" and not a.big)):
                continue
            files[f"{a.run_id}/{top}/{rel}"] = p
    for f in a.log or []:
        p = Path(f)
        if p.is_file():
            files[f"{a.run_id}/logs/{a.log_prefix}{p.name}"] = p
    todo = changed(files, state)
    if not todo:
        say("push: nothing new")
        return
    hf = api()
    ensure_repo(hf)
    # Hard links freeze each file as it is now: the trainer replaces latest.pt by renaming a new file
    # over it, which leaves the linked copy intact while it uploads.
    stage = STATE.parent / "open-pi-runs-stage"
    shutil.rmtree(stage, ignore_errors=True)
    for repo_path, p in todo.items():
        t = stage / repo_path
        t.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p, t)
        except OSError:
            shutil.copy2(p, t)
    stats = {rp: [p.stat().st_size, p.stat().st_mtime_ns] for rp, p in todo.items()}
    remote = remote_sizes(hf)
    for rp in fit_quota(hf, stats, remote):        # files that do not fit even after pruning wait
        stats.pop(rp)
        (stage / rp).unlink()
    if not stats:
        return
    remote = remote_sizes(hf)
    size = sum(v[0] for v in stats.values())
    t0 = time.time()
    say(f"push: {len(stats)} files, {size / 1e9:.2f} GB: {', '.join(sorted(stats))[:300]}")
    hf.upload_folder(repo_id=RUNS_REPO, folder_path=stage, commit_message=f"{a.run_id}: backup",
                     ignore_patterns=[".cache/*"])
    say(f"push: done in {time.time() - t0:.0f} s")
    replaced_big = [rp for rp, v in stats.items() if v[0] > BIG and rp in remote]
    if replaced_big:
        hf.super_squash_history(repo_id=RUNS_REPO, commit_message="squash: keep only the newest checkpoints")
        say(f"push: squashed the history ({len(replaced_big)} large files replaced)")
    state.update(stats)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state_all))
    os.replace(tmp, STATE)
    shutil.rmtree(stage, ignore_errors=True)


def cmd_delete(a):
    """A whole run folder (its push records go too), or one file of a run (its push record stays,
    so the copy on this machine is not sent again)."""
    hf = api()
    ensure_repo(hf)
    path = a.path.strip("/")
    if not path or ".." in path.split("/"):
        sys.exit("hf_runs: --path takes a run id or a file under one")
    files = hf.list_repo_files(RUNS_REPO)
    if "/" in path:
        if path not in files:
            say(f"delete: {path} is not there")
            return
        hf.delete_file(path, repo_id=RUNS_REPO, commit_message=f"remove {path}")
    else:
        if not any(f.startswith(path + "/") for f in files):
            say(f"delete: nothing under {path}/")
            return
        hf.delete_folder(path, repo_id=RUNS_REPO, commit_message=f"remove {path}")
        if STATE.exists():
            st = json.loads(STATE.read_text())
            st[RUNS_REPO] = {k: v for k, v in st.get(RUNS_REPO, {}).items() if not k.startswith(path + "/")}
            STATE.write_text(json.dumps(st))
    hf.super_squash_history(repo_id=RUNS_REPO, commit_message=f"squash after removing {path}")
    say(f"delete: removed {path} and squashed the history")


def cmd_get(a):
    """One file of the run repository to a local path (an eval-step copy, say)."""
    from huggingface_hub import hf_hub_download
    hf = api()
    if a.path not in hf.list_repo_files(RUNS_REPO):
        sys.exit(f"hf_runs: {a.path} is not in {RUNS_REPO}")
    dest = Path(a.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(hf_hub_download(RUNS_REPO, a.path, token=token(), local_dir=dest.parent / ".pull"))
    os.replace(tmp, dest)
    shutil.rmtree(dest.parent / ".pull", ignore_errors=True)
    say(f"got {a.path} ({dest.stat().st_size / 1e9:.2f} GB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("restore")
    r.add_argument("--data-root", required=True)
    r.add_argument("--mix", default="2a")
    r.add_argument("--tiny", action="store_true")
    r.add_argument("--headroom-gb", type=float, default=60, help="disk to keep free for checkpoints")
    sub.add_parser("ensure-repo")
    for name in ("pull", "push"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--page", required=True)
        if name == "push":
            p.add_argument("--log", nargs="*")
            p.add_argument("--log-prefix", default="")
            p.add_argument("--big", action="store_true")
    d = sub.add_parser("delete")
    d.add_argument("--path", required=True)
    g = sub.add_parser("get")
    g.add_argument("--path", required=True)
    g.add_argument("--dest", required=True)
    a = ap.parse_args()
    if getattr(a, "run_id", None) and not all(c.isalnum() or c == "-" for c in a.run_id):
        sys.exit("hf_runs: a run id is letters, digits and dashes")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    {"restore": cmd_restore, "ensure-repo": cmd_ensure_repo, "pull": cmd_pull, "push": cmd_push,
     "delete": cmd_delete, "get": cmd_get}[a.cmd](a)


if __name__ == "__main__":
    main()
