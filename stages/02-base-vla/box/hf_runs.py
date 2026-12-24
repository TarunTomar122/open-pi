# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0", "pyarrow==26.0.1", "numpy==2.5.5", "pillow==13.0.0"]
# ///
"""Move stage-2 runs (and, for tests, a small part of the data) between a rented GPU machine and
Hugging Face. run.sh calls it.

  uv run --script hf_runs.py restore --data-root DIR [--mix 2a] [--tiny]
      Download only the files that stage 2a and its gate read: the image-text index, the checked
      Bridge records, any D7 shards, and the image tar files that the training records of the mix
      and every held-out record point to. Which dataset repository holds a file comes from
      SETS in stages/00-set-the-table/data/hf_backup.py. --tiny downloads the tables and only the
      smallest tar file (a test of the plumbing). A full run restores every set with hf_backup.py instead.
  uv run --script hf_runs.py ensure-repo
      Create the public run repository if it is missing, or make it public.
  uv run --script hf_runs.py pull --run-id ID --out DIR --page DIR
      Download a run saved earlier (the resumable checkpoint, the gate baseline, the run page),
      so that training continues where it stopped.
  uv run --script hf_runs.py push --run-id ID --out DIR --page DIR [--log FILE ...] [--big]
      Upload what changed since the last push. --big also sends final.pt. baseline.pt is never sent.
      The repository is public, so every file is cleaned on the way up (below).
  uv run --script hf_runs.py get --path RUN_ID/FILE --dest LOCAL
      Download one file (an eval-step copy of the weights, say).
  uv run --script hf_runs.py delete --path RUN_ID[/FILE]
      Remove a run (test runs) or one of its files (a finished run's latest.pt) from the repository.

Layout in the run repository:  <run id>/out/...  (the run's output folder: ckpt/latest.pt,
final.pt, gate-baseline.json, gate-*.json, results.json),  <run id>/run-page/...  and
<run id>/logs/... . After a large file is replaced, the history is squashed so old copies do not
pile up. OPI_RUNS_CAP_GB (default 500) caps the repository's size.

OPI_RUNS_PRIVATE=1 uses a private repository (open-pi-runs-private) instead, and stops if it is public.
A run folder that holds a file named PRIVATE goes nowhere else. OPI_PUSH_MAX_FILE_GB leaves out larger files.

The run repository is public, so nothing private may go up. The uploaded copy of each file is
cleaned; the file on the machine is left as it is:
  text files (logs, JSON, the run page, ...): every match of the leak patterns (tools/
      leak_patterns.txt and the private pattern file ~/.config/open-pi/private-patterns.txt) becomes
      "[removed]", and so do home folders (a user's folder under /home or /Users, /root,
      this machine's home), this machine's host name and user name, GPU model names, e-mail and IP addresses, and
      host names other than a few public sites. Without the private pattern file, text files are
      not uploaded at all.
  checkpoints (.pt, a zip with a small pickle and the tensors): the same cleaning is applied to the
      strings in the pickle (the training settings hold folder paths); the tensors are copied as
      they are. A checkpoint with nothing to clean goes up unchanged.
  other binary files: images, videos and arrays go up as they are; anything else is left out.

The token comes from $HF_TOKEN or ~/.config/open-pi/hf_token. It is never printed.
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import getpass
import json
import os
import re
import shutil
import socket
import struct
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stages" / "00-set-the-table" / "data"))
import hf_backup as HB  # noqa: E402  (SETS: which dataset repository holds which paths)

PRIVATE_RUNS = os.environ.get("OPI_RUNS_PRIVATE", "0") == "1"      # a run that must stay private (stage 4 with --value)
RUNS_REPO = os.environ.get("OPI_RUNS_REPO", f"{HB.USER}/open-pi-runs" + ("-private" if PRIVATE_RUNS else ""))
STATE = Path(os.environ.get("OPI_PUSH_STATE", "~/.cache/open-pi-runs-push.json")).expanduser()
BIG = 1 << 30                                  # files above this trigger a history squash when replaced
MAX_FILE = float(os.environ.get("OPI_PUSH_MAX_FILE_GB", "inf")) * 1e9     # larger files are not pushed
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


# ---------- cleaning what goes up (the run repository is public) ----------

PATTERNS = Path(os.environ.get("OPI_PRIVATE_PATTERNS", "~/.config/open-pi/private-patterns.txt")).expanduser()
REMOVED = "[removed]"
# Binary files that hold no text worth cleaning; they go up as they are.
AS_IS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".webm", ".npy", ".npz", ".safetensors"}
GPU_NAMES = [
    r"\bNVIDIA\b[^\n\r\"',;|()\[\]{}<>]*",                    # "NVIDIA <model> ..." up to a delimiter
    r"\b(?:Tesla|GeForce|Quadro|TITAN|Radeon|Instinct)\b[^\n\r\"',;|()\[\]{}<>]*",
    r"\b[GR]TX[ -]?(?:PRO[ -]?)?[A-Z]?\d{3,4}\w*",
    r"\b(?:GH|GB|MI)\d{3}[A-Z]{0,2}\b",
    r"\b[AHBLVTPK]\d{2,3}[A-Z]{0,2}(?:[- ](?:SXM\d?|PCIe|NVL|HBM\de?|\d+ ?GB))*\b",   # a letter, 2-3 digits, a suffix
    r"\b(?:[TL]4|A(?:2|10G?))\b",
    r"\b(?:Blackwell|Hopper|Ampere|Ada Lovelace|Lovelace|Volta|Turing)\b",
]


# Sites whose names may stay in logs (download and error messages).
PUBLIC_DOMAINS = ["github.com", "githubusercontent.com", "huggingface.co", "hf.co", "pytorch.org", "pypi.org",
                  "pythonhosted.org", "astral.sh", "nvidia.com", "ubuntu.com", "python.org"]


class Cleaner:
    """Rewrites text so that nothing private is left in it. Built once per push."""

    def __init__(self):
        self.have_patterns = PATTERNS.is_file() and PATTERNS.stat().st_size > 0
        rules: list[tuple[re.Pattern, str]] = []

        def add(rx, flags=0, new=REMOVED):
            rules.append((re.compile(rx, flags), new))

        # This machine's home folder, host name and user name first, whole, before any pattern
        # below can cut them into pieces.
        for h in sorted({str(Path.home()).rstrip("/"), os.environ.get("HOME", "").rstrip("/")} - {""}, key=len, reverse=True):
            if len(h) > 1:
                add(re.escape(h) + r"(?![\w.-])")
        add(r"/(?:home|Users)/[^/\s\"'<>:;,]+")
        add(r"(?<![\w./~-])/root(?=/|[\s\"'<>:;,]|$)")
        names = set()
        for n in (socket.gethostname(), socket.getfqdn()):
            names |= {n, n.split(".")[0]}
        for n in sorted((n for n in names if len(n) >= 3 and n.lower() not in ("localhost", "localdomain")),
                        key=len, reverse=True):
            add(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", re.I)
        for u in sorted({getpass.getuser()} | {os.environ.get(k, "") for k in ("USER", "LOGNAME", "SUDO_USER")}):
            if len(u) >= 2 and u != "root":     # "root" is no secret, and the word is everywhere
                add(r"(?<![A-Za-z0-9])" + re.escape(u) + r"(?![A-Za-z0-9])", re.I)
        add(r"\bhf_[A-Za-z0-9]{20,}")                                  # a Hugging Face token, just in case
        for g in GPU_NAMES:
            add(g)
        add(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*")                          # e-mail addresses, user@host
        add(r"(?<![\w.])(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")     # IPv4
        add(r"(?<![\w:])(?:[0-9a-f]{1,4}:){5,7}[0-9a-f]{1,4}(?![\w:])", re.I)                   # IPv6
        add(r"(?<![\w:])(?:[0-9a-f]{1,4}:){1,6}:(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,5})?(?![\w:])", re.I)
        add(r"\bip-\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}\b")                  # cloud host names made of an IP
        add(r"(?<![\w.-])(?!(?:[\w-]+\.)*(?:" + "|".join(map(re.escape, PUBLIC_DOMAINS)) + r")(?![\w.-]))"
            r"(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|io|ai|co|uk|de|fr|eu|cloud|dev|internal|local|lan|localdomain)"
            r"(?![\w.-])", re.I)                                           # host names, except public sites
        if self.have_patterns:
            os.environ["OPI_LEAK_PATTERNS"] = str(PATTERNS)
            rules += [(p, REMOVED) for _, _, p in HB.leak_patterns()]   # the patterns are never printed
        self.rules = rules

    def text(self, t: str) -> str:
        for rx, new in self.rules:
            t = rx.sub(new, t)
        return t

    def name(self, t: str) -> str:
        """For strings inside a checkpoint: Python names (dictionary keys, modules, classes) stay."""
        return t if re.fullmatch(r"[A-Za-z_][\w.]*", t) else self.text(t)


def clean_pickle(data: bytes, fix) -> bytes:
    """Apply fix to every string in a pickle, by rewriting its opcodes (the data is never
    unpickled). Changed strings are written as BINUNICODE; framing, an optional hint, is dropped
    when anything changes."""
    import pickletools
    ops = list(pickletools.genops(data))
    out, changed = bytearray(), False
    for i, (op, arg, pos) in enumerate(ops):
        end = ops[i + 1][2] if i + 1 < len(ops) else len(data)
        if op.name == "FRAME":
            continue
        if op.name in ("BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "UNICODE") and isinstance(arg, str):
            new = fix(arg)
            if new != arg:
                b = new.encode("utf-8", "surrogatepass")
                out += b"X" + struct.pack("<I", len(b)) + b
                changed = True
                continue
        out += data[pos:end]
    return bytes(out) if changed else data


def clean_checkpoint(src: Path, dst: Path, fix) -> bool:
    """A torch checkpoint is a zip: a small data.pkl (the settings, step, the layout of the
    tensors) and one entry per tensor. If the pickle needs cleaning, write dst with the cleaned
    pickle and every other entry copied byte for byte, each aligned to 64 bytes as torch writes
    them (so it still loads with mmap=True). Returns False, writing nothing, when it is clean."""
    with zipfile.ZipFile(src) as z:
        infos = z.infolist()
        pk = [i for i in infos if i.filename == "data.pkl" or i.filename.endswith("/data.pkl")]
        if len(pk) != 1:
            raise ValueError(f"{src.name}: not a torch checkpoint (no single data.pkl)")
        old = z.read(pk[0])
        new = clean_pickle(old, fix)
        if new == old:
            return False
        with open(dst, "wb") as f, zipfile.ZipFile(f, "w", zipfile.ZIP_STORED, allowZip64=True) as w:
            for info in infos:
                zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                zi.compress_type = zipfile.ZIP_STORED
                zi.file_size = len(new) if info is pk[0] else info.file_size
                # local header: 30 bytes, the name, the zip64 field (20) and our padding field (4 + n)
                pad = -(f.tell() + 30 + len(info.filename.encode()) + 20 + 4) % 64
                zi.extra = struct.pack("<HH", 0x5A5A, pad) + b"Z" * pad
                with w.open(zi, "w", force_zip64=True) as out:
                    if info is pk[0]:
                        out.write(new)
                    else:
                        with z.open(info) as src_entry:
                            shutil.copyfileobj(src_entry, out, 64 << 20)
    return True


def stage_clean(src: Path, dst: Path, cl: Cleaner) -> str:
    """Put the copy of src that may go public at dst. Returns what was done: linked, cleaned,
    unchanged, or skipped: <why>."""
    def link():
        try:
            os.link(src, dst)        # a hard link freezes the file as it is now
        except OSError:
            shutil.copy2(src, dst)

    ext = src.suffix.lower()
    if ext in AS_IS:
        link()
        return "linked"
    if ext in (".pt", ".pth") and zipfile.is_zipfile(src):
        if clean_checkpoint(src, dst, cl.name):
            return "cleaned"
        link()
        return "unchanged"
    raw = src.read_bytes()
    if b"\0" in raw[:8192]:
        return "skipped: a binary file of an unknown kind"
    if not cl.have_patterns:
        return f"skipped: text file, and no private pattern file at {PATTERNS.name}"
    t = raw.decode("utf-8", errors="replace")
    c = cl.text(t)
    dst.write_text(c, encoding="utf-8")
    return "cleaned" if c != t else "unchanged"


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
    """The run repository is public (we release the weights anyway). With OPI_RUNS_PRIVATE=1 it is a
    private one, which is checked and never changed: a public repository stops the command."""
    if PRIVATE_RUNS:
        hf.create_repo(RUNS_REPO, repo_type="model", private=True, exist_ok=True)
        if hf.model_info(RUNS_REPO).private is not True:
            sys.exit(f"hf_runs: refused: {RUNS_REPO} is public and this run is private")
        return
    hf.create_repo(RUNS_REPO, repo_type="model", private=False, exist_ok=True)
    if hf.model_info(RUNS_REPO).private:
        hf.update_repo_settings(RUNS_REPO, private=False, repo_type="model")
        say(f"{RUNS_REPO} was private; it is public now")


def cmd_ensure_repo(a):
    ensure_repo(api())
    say(f"{RUNS_REPO} is {'private' if PRIVATE_RUNS else 'public'} and ready")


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


def fit_cap(hf, stats: dict, remote: dict) -> list[str]:
    """Keep the repository under OPI_RUNS_CAP_GB (default 500) after this push. In order: remove
    the old copies of large files this push replaces (the copy on this machine is newer); then the
    oldest eval-step weights (<run>/out/eval-ckpt/*), keeping the newest of each run. Returns the
    files that still do not fit; they wait for a later push."""
    limit = float(os.environ.get("OPI_RUNS_CAP_GB", 500)) * 1e9
    new = sum(v[0] for v in stats.values())

    def used():
        return sum(remote.values())

    def remove(paths, why):
        for rp in paths:
            hf.delete_file(rp, repo_id=RUNS_REPO, commit_message=f"size cap: remove {rp}")
            remote.pop(rp, None)
            say(f"size cap: removed {rp} ({why})")
        hf.super_squash_history(repo_id=RUNS_REPO, commit_message="squash after a size-cap cleanup")

    if used() + new <= limit:
        return []
    say(f"size cap: {used() / 1e9:.1f} GB in the repository + {new / 1e9:.1f} GB new > {limit / 1e9:.0f} GB")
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
    say(f"size cap: NOT uploading {out}; free some room or raise OPI_RUNS_CAP_GB")
    return out


def cmd_push(a):
    if (Path(a.out) / "PRIVATE").exists() and not PRIVATE_RUNS:
        sys.exit("hf_runs: refused: this run is marked PRIVATE, and the repository is public (set OPI_RUNS_PRIVATE=1)")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    lock = open(STATE.with_suffix(".lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)       # one push at a time (the periodic backup and the final one)
    state_all = json.loads(STATE.read_text()) if STATE.exists() else {}
    state = state_all.setdefault(RUNS_REPO, {})
    files: dict[str, Path] = {}
    left_out: list[str] = []
    for top, d in (("out", Path(a.out)), ("run-page", Path(a.page))):
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            rel = p.relative_to(d).as_posix()
            if not p.is_file() or ".pull" in rel or any(fnmatch.fnmatch(rel, g) for g in SKIP):
                continue
            # baseline.pt (the projector-only weights) stays on the machine: gate-baseline.json is
            # all the gate needs.
            if top == "out" and (rel == "baseline.pt" or (rel == "final.pt" and not a.big)):
                continue
            if p.stat().st_size > MAX_FILE:
                left_out.append(rel)
                continue
            files[f"{a.run_id}/{top}/{rel}"] = p
    for f in a.log or []:
        p = Path(f)
        if p.is_file():
            files[f"{a.run_id}/logs/{a.log_prefix}{p.name}"] = p
    if left_out:
        say(f"push: over OPI_PUSH_MAX_FILE_GB, not sent: {', '.join(left_out)}")
    todo = changed(files, state)
    if not todo:
        say("push: nothing new")
        return
    hf = api()
    ensure_repo(hf)
    # The staged copy is what goes public: cleaned, or a hard link to the file as it is now (the
    # trainer replaces latest.pt by renaming a new file over it, which leaves a linked copy intact).
    stage = STATE.parent / "open-pi-runs-stage"
    shutil.rmtree(stage, ignore_errors=True)
    cl = Cleaner()
    if not cl.have_patterns:
        say(f"push: no private pattern file ({PATTERNS.name}; box.sh setup copies it): text files stay here")
    stats, done = {}, {}
    for repo_path, p in todo.items():
        st = p.stat()
        if cl.text(repo_path) != repo_path:
            say(f"push: skipped a file whose name would need cleaning ({len(repo_path)} characters)")
            continue
        t = stage / repo_path
        t.parent.mkdir(parents=True, exist_ok=True)
        how = stage_clean(p, t, cl)
        if how.startswith("skipped"):
            say(f"push: {repo_path} {how}")
            continue
        done[how] = done.get(how, 0) + 1
        stats[repo_path] = [st.st_size, st.st_mtime_ns]
    if done:
        say("push: staged " + ", ".join(f"{n} {k}" for k, n in sorted(done.items())))
    sizes = {rp: [(stage / rp).stat().st_size, v[1]] for rp, v in stats.items()}
    remote = remote_sizes(hf)
    for rp in fit_cap(hf, sizes, remote):        # files that do not fit even after pruning wait
        stats.pop(rp)
        sizes.pop(rp)
        (stage / rp).unlink()
    if not stats:
        shutil.rmtree(stage, ignore_errors=True)
        return
    remote = remote_sizes(hf)
    size = sum(v[0] for v in sizes.values())
    t0 = time.time()
    say(f"push: {len(stats)} files, {size / 1e9:.2f} GB: {', '.join(sorted(stats))[:300]}")
    hf.upload_folder(repo_id=RUNS_REPO, folder_path=stage, commit_message=f"{a.run_id}: backup",
                     ignore_patterns=[".cache/*"])
    say(f"push: done in {time.time() - t0:.0f} s")
    replaced_big = [rp for rp, v in sizes.items() if v[0] > BIG and rp in remote]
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
