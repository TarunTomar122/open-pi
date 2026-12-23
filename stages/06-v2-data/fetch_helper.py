# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0"]
# ///
"""The Python half of fetch_v2.sh: what to download for a source, how big it is, and whether the
download is complete.

  fetch_helper.py info SOURCE              repo, revision and the GB to download, tab-separated
  fetch_helper.py includes SOURCE          the --include patterns, one per line
  fetch_helper.py verify SOURCE DEST       compare DEST with the Hub listing (names and sizes);
                                           on success write DEST/.fetched and exit 0
The patterns take the main camera only, with the tables and the metadata: for DROID that is 167 GB
of its 415 GB; for the community sets, each kept set of so100_manifest.csv and nothing else.
"""
import fnmatch
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import SOURCES, manifest_rows, read_token, set_camera  # noqa: E402


def includes(name: str) -> list[str]:
    src = SOURCES[name]
    if src.kind == "lerobot_v2":
        return ["meta/*", "data/*", f"videos/*/{src.camera}/*"]
    if src.kind == "lerobot_v3":
        return ["meta/*", "data/*", f"videos/{src.camera}/*"]
    if src.kind == "tier1_v2" and not src.raw_from:
        return ["meta/*", "data/*", f"videos/*/{src.camera}/*"]
    if src.kind == "tier1_v3" and not src.raw_from:
        return ["meta/*", "data/*", f"videos/{src.camera}/*"]
    if src.kind == "community":
        out = []
        for r in manifest_rows(name):
            out += [f"{r['set']}/meta/*", f"{r['set']}/data/*", f"{r['set']}/videos/*/{set_camera(src, r['set'])}/*"]
        return out
    raise SystemExit(f"{name}: nothing to fetch (Bridge comes from the v1 restore)")


def gb(name: str) -> float:
    src = SOURCES[name]
    if src.kind == "community":
        return round(sum(float(r["gb_main_camera"]) for r in manifest_rows(name)), 1)
    return src.gb_download


def hub_files(name: str) -> dict[str, int]:
    src = SOURCES[name]
    pats = includes(name)
    api = HfApi(token=read_token())
    for attempt in range(6):
        try:
            files = api.list_repo_tree(src.repo, repo_type="dataset", revision=src.revision, recursive=True)
            out = {}
            for f in files:
                size = getattr(f, "size", None)
                if size is not None and any(fnmatch.fnmatch(f.path, p) for p in pats):
                    out[f.path] = size
            return out
        except Exception:
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))


def verify(name: str, dest: Path) -> int:
    want = hub_files(name)
    missing, wrong = [], []
    for path, size in want.items():
        p = dest / path
        if not p.exists():
            missing.append(path)
        elif p.stat().st_size != size:
            wrong.append(path)
    total = sum(want.values())
    print(f"{name}: {len(want)} files, {total / 1e9:.1f} GB on the Hub; {len(missing)} missing, {len(wrong)} of the wrong size",
          flush=True)
    for p in (missing + wrong)[:10]:
        print(f"  {p}", flush=True)
    if missing or wrong:
        return 1
    src = SOURCES[name]
    (dest / ".fetched").write_text(json.dumps(dict(repo=src.repo, revision=src.revision, files=len(want), bytes=total,
                                                   finished=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    return 0


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("info", "includes", "verify"):
        raise SystemExit(__doc__)
    cmd, name = sys.argv[1], sys.argv[2]
    if name not in SOURCES:
        raise SystemExit(f"unknown source {name}; known: {', '.join(SOURCES)}")
    src = SOURCES[name]
    if cmd == "info":
        print(f"{src.repo}\t{src.revision}\t{gb(name)}")
    elif cmd == "includes":
        print("\n".join(includes(name)))
    else:
        sys.exit(verify(name, Path(sys.argv[3]).expanduser()))


if __name__ == "__main__":
    main()
