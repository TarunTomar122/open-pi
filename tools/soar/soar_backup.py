# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.8.0"]
# ///
"""Copy the packed SOAR store to a PRIVATE Hugging Face dataset, or fetch it back. SOAR must never be public, so
this refuses to upload unless the repository is private, before and after, and unless a stranger gets an error.

  soar_backup.py up   --store $OPI_DATA/datasets/v2/soar
  soar_backup.py down --store $OPI_DATA/datasets/v2/soar
"""
from __future__ import annotations

import argparse
import os
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

REPO = "tarat122/open-pi-soar-private"
SKIP = ["meta/plan.json", "*.tmp*"]                  # the packing plan holds paths of the machine that packed it
CARD = """---
viewer: false
---
Private. Do not make this public or share it.

SOAR episodes (Zhou et al., CoRL 2024, arXiv 2407.20635) packed for the open-π1 v2 value expert: successes and
failures in equal numbers in every robot and scene. The data has no public licence and may not be redistributed.
How it was made: tools/soar in the open-pi repository.
"""


def token() -> str:
    return os.environ.get("HF_TOKEN") or Path("~/.config/open-pi/hf_token").expanduser().read_text().strip()


def must_be_private(api: HfApi):
    if api.repo_info(REPO, repo_type="dataset").private is not True:
        raise SystemExit(f"STOPPED: {REPO} is not private")
    try:
        urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}", timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            return
        raise
    raise SystemExit(f"STOPPED: {REPO} opens without a login")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["up", "down"])
    ap.add_argument("--store", required=True)
    a = ap.parse_args()
    store = Path(a.store).expanduser()
    api = HfApi(token=token())
    if a.what == "down":
        api.snapshot_download(REPO, repo_type="dataset", local_dir=store, ignore_patterns=["README.md", ".gitattributes"])
        return
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    must_be_private(api)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=REPO, repo_type="dataset")
    api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=store, ignore_patterns=SKIP, commit_message="SOAR v2 store")
    must_be_private(api)
    there = {f.rfilename: f.size for f in api.repo_info(REPO, repo_type="dataset", files_metadata=True).siblings}
    here = {str(p.relative_to(store)): p.stat().st_size for p in store.rglob("*") if p.is_file() and p.name != "plan.json"
            and ".cache" not in p.parts}
    wrong = [f for f, n in here.items() if there.get(f) != n]
    print(f"{REPO}: private, {len(here)} files, {sum(here.values()) / 1e9:.1f} GB; missing or different: {len(wrong)}")
    if wrong:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
