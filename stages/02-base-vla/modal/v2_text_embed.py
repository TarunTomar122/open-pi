"""The ViT head's instruction embeddings (stages/06-v2-data/text_embed.py) of every packed store in the opi-data volume,
written beside each store's meta, and a check of the real loader with them.

  modal run --detach stages/02-base-vla/modal/v2_text_embed.py::build    # 1 x L4, a few minutes: the files, and derived/reports/text_embed.json
  modal run --detach stages/02-base-vla/modal/v2_text_embed.py::check    # CPU, read-only: the recipe's mix, every source's samples against its file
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
REPO = "/root/open-pi"
sys.path[:0] = [str(HERE), f"{REPO}/stages/02-base-vla/modal"]
import v2_gates as Gt  # noqa: E402  (where every full store is, and the training image)

SIGLIP = "google/siglip2-base-patch16-256"
app = modal.App("open-pi-v2-text-embed")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", index_url=Gt.TORCH_INDEX)
         .pip_install("transformers==4.57.6", "sentencepiece", "numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download as s; s('{SIGLIP}', local_dir='/opt/siglip')\"")
         .add_local_dir(Gt.LOCAL_REPO / "stages", f"{REPO}/stages", ignore=Gt._code_ignore))


@app.function(image=image, gpu="L4", volumes={"/data": vol}, cpu=4.0, memory=16384, timeout=25 * 60, retries=0,
              single_use_containers=True, max_containers=1)
def build_remote(sources: str) -> str:
    t0, root = time.time(), Path(Gt.ROOT)
    (root / "datasets" / "v2").mkdir(parents=True)
    for s in Gt.STORES:
        assert (Gt.store_dir(s) / "meta" / "episodes.parquet").exists(), s
        (root / "datasets" / "v2" / s).symlink_to(Gt.store_dir(s))
    (root / "datasets" / "bridge_jpeg").symlink_to(Path(Gt.BASE) / "datasets" / "bridge_jpeg")
    name = "text_embed" + (f"-{sources.replace(',', '-')}" if sources else "")      # some sources only: keep the full report
    report = Path(Gt.GATES) / "derived" / "reports" / f"{name}.json"
    subprocess.run([sys.executable, "stages/06-v2-data/text_embed.py", "--data-root", str(root), "--weights", "/opt/siglip",
                    "--report", str(report), *(["--sources", sources] if sources else [])], cwd=REPO, check=True)
    vol.commit()
    return f"{report.read_text()}\n{(time.time() - t0) / 60:.1f} GPU minutes"


CHECK = '''
import sys, json, collections, numpy as np, pyarrow.parquet as pq
import train as T, v2_frames as F
a = T.parse_args(sys.argv[1:])
mixes = {s: F.source(s, a) for s in ("train", "val")}
print("CHECK", T.vit_text_report(*mixes.values()), flush=True)
for split, mix in mixes.items():
    for n, s in zip(mix.names, mix.sets):
        base = getattr(s, "base", s)
        if base.text is None:
            print("CHECK", split, n, "no table", flush=True)
            continue
        meta = s.f.dir / "meta" if hasattr(s.f, "dir") else s.f.paths.store_meta
        table, t = np.load(meta / "text_siglip2_base.npy", mmap_mode="r"), pq.read_table(meta / "text_siglip2_base.parquet")
        row = dict(zip(t["instruction"].to_pylist(), t["row"].to_pylist()))
        has, blank = 0, 0
        for d in range(24):
            x = s.get(int(np.random.default_rng((5, d)).integers(len(s))), d)
            want = table[row[x["instruction"]]] if x["has_text"] else np.zeros(768, np.float32)
            assert np.array_equal(x["text_emb"], want), (n, x["instruction"])
            has, blank = has + bool(x["has_text"]), blank + (not x["instruction"].strip())
        print("CHECK", split, n, json.dumps(dict(rows_in_use=len(base.text), with_text=f"{has}/24", blank=blank)), flush=True)
'''


@app.function(image=Gt.image, volumes={"/data": vol.read_only()}, cpu=16.0, memory=131072, timeout=40 * 60, retries=0,
              single_use_containers=True, max_containers=1)
def check_remote() -> str:
    os.makedirs(f"{Gt.ROOT}/derived", exist_ok=True)
    e = Gt.view()
    p = subprocess.run([Gt.VENV, "-c", CHECK, "--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--data-root", Gt.ROOT,
                        "--v2-data", "v2_frames:source", "--reasoning-parquet", f"{Gt.ROOT}/derived/reason/label-off/reasoning.parquet",
                        "--wrist", "1"], cwd=f"{REPO}/stages/02-base-vla", env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return "\n".join(x for x in p.stdout.splitlines() if "CHECK" in x) + (f"\nexit {p.returncode}\n{p.stdout[-4000:]}" if p.returncode else "\nPASS")


@app.local_entrypoint()
def build(sources: str = ""):
    print(build_remote.remote(sources))


@app.local_entrypoint()
def check():
    Gt.refuse_lost(os.environ)
    print(check_remote.remote())
