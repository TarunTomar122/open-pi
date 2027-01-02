"""A start-up cache for the v2 mix. Reading every store's tables, filters, trims and reasoning labels takes many minutes,
and on several GPUs every process does it. With OPI_V2_MIX_CACHE=<folder> the first process builds the mix, writes it
there once and the others (and every later start) map the same file, so the big arrays are in memory once.

The file is used only for exactly the run that made it: its name is a hash of the split, the arguments and OPI_V2_*
variables the loader reads, how the SO-100 targets are scaled (also when no variable says it), the loader's code, and the name,
size and time of every table and list it reads (the reasoning labels: their contents) and of
the wrist cameras' picture files, so that a lost one is seen here and not at the first draw. Anything
else gives a new name, and the mix is built again. Unset, nothing changes. Folders do not count: laying the same
files out again makes new folders, and until 2 January 2027 each time gave a new name (caches from before have other names now).

One exception for the code: mix_cache_same.json lists files whose present contents give every run without sources.ON_REQUEST the very mix that an earlier
version gave (tests/test_so100_v4_data.py builds it both ways), each with both hashes. For such a run a listed file counts under its earlier hash, or not at
all if it is new, so the caches that exist stay good. It holds for exactly the contents listed: one more edit, and the file counts as what it is. A run that
asks for one of ON_REQUEST gets the hashes as they are. Remake the list only after a change that was tested to change no mix:
  uv run stages/06-v2-data/mix_cache.py same --base <commit>

The format is pickle protocol 5 with the arrays' bytes beside it in one file, mapped read-only. A cache is this
project's own output: never load one from somewhere else (a pickle runs code).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import mmap
import os
import pickle
import stat
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from load_options import LoadOptions  # noqa: E402
from sources import ON_REQUEST, requested  # noqa: E402

STAGES = HERE.parent
ENV = "OPI_V2_MIX_CACHE"
ARGS = ("video_all", "video_augment", "pad_mask", "reasoning", "reasoning_parquet", "latent_stats", "wrist", "hide_stitched_wrists", "data_root", "value_step",
        "seed", "crop_scale", "crop_ratio", "image_aug", "vit_head_text", "vit_text_dropout", "smoke", "state_clip", "action_clip")      # what build_mix and its sources read, or are handed
CODE = ("06-v2-data/*.py", "06-v2-data/*.csv", "06-v2-data/paraphrase/*.json", "00-set-the-table/data/*.py", "00-set-the-table/data/*.csv",
        "02-base-vla/v2.py", "02-base-vla/batches.py", "02-base-vla/fast_record.py", "02-base-vla/wrong_text.py")
ALIGN = 4096
SAME = HERE / "mix_cache_same.json"          # {"base": commit, "files": {path: [hash now, its hash in base or null if it is new]}}


def _files(folder: Path, patterns):
    """One line a file: its name, size and time. No folder, whose time says only when the files were laid out; a broken link is an error."""
    for pat in patterns:
        for p in sorted(folder.glob(pat)):
            s = p.stat()
            if stat.S_ISDIR(s.st_mode):
                continue
            yield f"{p.relative_to(folder)} {s.st_size} {int(s.st_mtime)}"


def plain_hashes(stages: Path | None = None) -> dict[str, str]:
    """{path: hash} of the loader's code under a stages folder, each file as it is."""
    stages = Path(stages or STAGES)
    return {str(p.relative_to(stages)): hashlib.sha256(p.read_bytes()).hexdigest() for pat in CODE for p in sorted(stages.glob(pat))}


def code_hashes() -> dict[str, str]:
    """The same, in the same order, as this run's name counts the files (the module text: SAME)."""
    same = {} if requested() or not SAME.exists() else json.loads(SAME.read_text())["files"]
    out = plain_hashes()
    for name, (now, was) in same.items():
        if out.get(name) == now:
            out[name] = was                           # its place stays: the order of the names is part of the name
    return {k: v for k, v in out.items() if v is not None}


def hashes_in(commit: str) -> dict[str, str]:
    """plain_hashes of a commit of this repository."""
    import subprocess
    import tarfile
    import tempfile
    tar = subprocess.run(["git", "archive", commit, "stages"], cwd=STAGES.parent, capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as d, tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(d, filter="data")
        return plain_hashes(Path(d) / "stages")


def same_as(base: str) -> dict:
    """What SAME should hold: every file of the code that differs from its version in the commit `base`."""
    was, now = hashes_in(base), plain_hashes()
    gone = sorted(set(was) - set(now))
    if gone:
        raise SystemExit(f"{', '.join(gone)}: in {base} and not here, so the names cannot stay")
    return dict(base=base, files={k: [h, was.get(k)] for k, h in now.items() if was.get(k) != h})


def fingerprint(split: str, args, root: Path, extra=()) -> str:
    """The name of the cache file for this split and these settings (the module text)."""
    h = hashlib.sha256()
    add = lambda *x: h.update((json.dumps(x, default=str) + "\n").encode())
    add("mix-cache 1", split, sys.version_info[:2], __import__("numpy").__version__, __import__("pyarrow").__version__)
    add({k: getattr(args, k, None) for k in ARGS})
    add({k: v for k, v in sorted(os.environ.items()) if k.startswith("OPI_V2_") and k != ENV} | {"OPI_DATA": os.environ.get("OPI_DATA")})
    o = LoadOptions.from_env()
    add("so100 targets", o.so100_relative, o.so100_scale)
    for name, sha in code_hashes().items():
        add(name, sha)
    root, unread = Path(root), set(ON_REQUEST) - set(requested())
    for d in sorted(root.iterdir()) if root.is_dir() else ():
        if d.is_dir() and d.name not in unread:
            add(d.name, list(_files(d, ("meta/*", "data/*.parquet", "wrist/*.parquet", "wrist_left/*.parquet", "wrist_right/*.parquet", "wrist*/*.tar", "pose/*"))))
    # so100_v4 reads its set lists from $OPI_SO100_V4_DIR: a set turned to keep=no, or the variable unset, must give a new name.
    if "so100_v4" in requested():
        v4 = os.environ.get("OPI_SO100_V4_DIR")
        add("so100_v4 lists", v4, [(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
                                   for p in (sorted(Path(v4).glob("so100_v4_*.csv")) if v4 and Path(v4).is_dir() else ())])
    data = Path(getattr(args, "data_root", None) or root.parents[1])
    add("bridge", list(_files(data / "datasets", ("bridge_jpeg/meta/*", "bridge_jpeg/*/*.parquet"))))
    for name in ("v2-quality", "reason-v2", "reason"):
        add(name, list(_files(data / "derived" / name, ("*", "*/*", "*/*/*"))))
    # The reasoning labels by their contents: they also say which episodes leave the mix (reason_ends.mismatched), and one
    # flag turned over can leave a file's size and its time in seconds as they were.
    labels = Path(os.environ.get("OPI_V2_REASON_DIR") or data / "derived" / "reason-v2")
    bridge = getattr(args, "reasoning_parquet", None)
    for p in [*sorted(labels.glob("*/label-off/reasoning.parquet")), *([Path(bridge)] if bridge and Path(bridge).exists() else [])]:
        # reason_ends.MISMATCHED: the episodes a cleaned table has no rows of; DROPPED: the steps that give no reasoning
        for q in (p, p.with_name("mismatched.json"), p.with_name("dropped_steps.json")):
            if q.exists():
                add("labels", p.parent.parent.name, q.name, hashlib.sha256(q.read_bytes()).hexdigest())
    for f in extra:
        if f and Path(f).exists():
            s = Path(f).stat()
            add("file", str(f), s.st_size, int(s.st_mtime))
    return f"{split}-{h.hexdigest()[:24]}"


class _Pickler(pickle.Pickler):
    """Live objects (the tokenizer, the latent cache, the augmentation) are named, not stored: the run that loads the
    file hands in its own. Open file handles are dropped (they are opened again on the first read)."""

    def __init__(self, f, live, **kw):
        super().__init__(f, protocol=5, **kw)
        self.live = {id(v): k for k, v in live.items() if v is not None}

    def persistent_id(self, obj):
        return self.live.get(id(obj))

    def reducer_override(self, obj):
        d = getattr(obj, "__dict__", None)
        if not isinstance(obj, type) and isinstance(d, dict) and "_fds" in d and "_pid" in d:
            return _handles, (type(obj), dict(d, _fds={}, _pid=None))
        return NotImplemented


def _handles(cls, state):
    obj = cls.__new__(cls)
    obj.__dict__.update(state)
    return obj


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, live, **kw):
        super().__init__(f, **kw)
        self.live = live

    def persistent_load(self, name):
        if self.live.get(name) is None:
            raise pickle.UnpicklingError(f"the cached mix needs this run's {name}")
        return self.live[name]


def save(path: Path, obj, live: dict, log: str = ""):
    """obj in one file: the arrays' bytes page-aligned, then the pickle and an index, then the index's place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    bufs, body = [], io.BytesIO()
    _Pickler(body, live, buffer_callback=lambda b: bufs.append(b)).dump(obj)
    with open(tmp, "wb") as f:
        spans = []
        for b in bufs:
            raw = b.raw()
            at = -(-f.tell() // ALIGN) * ALIGN if raw.nbytes >= ALIGN else -(-f.tell() // 64) * 64
            f.seek(at)
            f.write(raw)
            spans.append((at, raw.nbytes))
        at = f.tell()
        f.write(body.getbuffer())
        index = json.dumps(dict(spans=spans, body=[at, body.getbuffer().nbytes], log=log)).encode()
        f.write(index)
        f.write(len(index).to_bytes(8, "little"))
    os.replace(tmp, path)


def load(path: Path, live: dict):
    """(the object, the text it printed when it was built)."""
    with open(path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(m)
    n = int.from_bytes(view[-8:], "little")
    index = json.loads(bytes(view[-8 - n:-8]))
    a, size = index["body"]
    obj = _Unpickler(io.BytesIO(view[a:a + size]), live, buffers=[view[s:s + k] for s, k in index["spans"]]).load()
    return obj, index["log"]


class _Tee(io.StringIO):
    def __init__(self, out):
        super().__init__()
        self.out = out

    def write(self, s):
        self.out.write(s)
        return super().write(s)

    def flush(self):
        self.out.flush()


def cached(split: str, args, root: Path, live: dict, build):
    """build(), or its cached result. One process builds (a lock file); the others wait for it and map the file."""
    folder = os.environ.get(ENV)
    if not folder:
        return build()
    import fcntl
    t0 = time.time()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{fingerprint(split, args, root, [getattr(args, 'reasoning_parquet', None)])}.mix"
    with open(folder / f"{path.name}.lock", "w") as lock:
        if not path.exists():
            fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            tee = _Tee(sys.stdout)
            with contextlib.redirect_stdout(tee):
                obj = build()
            save(path, obj, live, tee.getvalue())
            print(f"v2 mix cache ({split}): built in {time.time() - t0:.0f} s and kept in {path.name} "
                  f"({path.stat().st_size / 1e9:.1f} GB)", flush=True)
            del obj
            obj, _ = load(path, live)
            return obj
    obj, log = load(path, live)
    print(log, end="")
    print(f"v2 mix cache ({split}): {path.name} loaded in {time.time() - t0:.0f} s (the lines above are from when it was built)",
          flush=True)
    return obj


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Keep the names of existing mix caches after a change that changes no mix (the module text).")
    ap.add_argument("what", choices=["same"])
    ap.add_argument("--base", required=True, help="the commit whose caches stay good")
    got = same_as(ap.parse_args().base)
    SAME.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    print(f"{SAME.name}: {len(got['files'])} files count as in {got['base']} for a run without {' and '.join(ON_REQUEST)}: {', '.join(sorted(got['files']))}")
