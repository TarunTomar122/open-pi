"""Pack human video on Modal CPU containers, onto the volume: the EgoDex slice (human_video.py; its licence
allows no public copy, and the private Hub quota has no room for it), EPIC-KITCHENS-100 (non-commercial: the same)
and HoloAssist (both human_segments.py). HoloAssist alone also goes to a public repository (upload).

Run from the repo root with MODAL_ENVIRONMENT set:
  modal run stages/06-v2-data/human_modal.py::plan --archives test --hours 0.5 --store egodex_pilot   # a pilot
  modal run stages/06-v2-data/human_modal.py::shards --store egodex_pilot
  modal run stages/06-v2-data/human_modal.py::finish --store egodex_pilot --sheet sheet.jpg
  modal run stages/06-v2-data/human_modal.py::plan --hours 150                                        # the slice
  modal run --detach stages/06-v2-data/human_modal.py::shards                 # a done shard is skipped
  modal run stages/06-v2-data/human_modal.py::finish --sheet sheet.jpg
  modal run stages/06-v2-data/human_modal.py::latents                         # meta/latent_stats.json
EPIC-KITCHENS-100 and HoloAssist (`<source>_pilot` is a pilot store of any source; --hours 0: every usable clip):
  modal run stages/06-v2-data/human_modal.py::plan_segments --store epic_kitchens_pilot --recordings 4
  modal run stages/06-v2-data/human_modal.py::plan_segments --store epic_kitchens --hours 0
  modal run stages/06-v2-data/human_modal.py::plan_segments --store holoassist --hours 65
  then shards, finish and latents as above, with --store <name>
  modal run --detach stages/06-v2-data/human_modal.py::upload                 # holoassist to the Hub, with hf_backup.py
Start a detached run with nohup and a log file, never inside a timeout. CPU containers only, each with a
timeout; they stop when their work is done. The clips are read straight from Apple's archives by ranged
requests and never stored.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = "/data"
ROOT = f"{DATA}/open-pi-data/datasets/v2"
CODE = "/opt/opi/stages/06-v2-data"
WORKERS = 8

app = modal.App("open-pi-human")
vol = modal.Volume.from_name("opi-data", create_if_missing=False, version=2)
_skip = lambda p: "__pycache__" in str(p) or str(p).endswith((".pyc", ".jpg", ".png"))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0", "h5py==3.16.0")
         .env({"PYTHONUNBUFFERED": "1"}))
if modal.is_local():
    hub_image = image.pip_install("huggingface_hub==2.8.0").env({"OPI_DATA": f"{DATA}/open-pi-data"})
    image = (image.add_local_dir(HERE, CODE, ignore=_skip)
             .add_local_file(HERE.parent / "00-set-the-table" / "data" / "common.py",
                             "/opt/opi/stages/00-set-the-table/data/common.py"))
    hub_image = (hub_image.add_local_file(HERE.parent / "00-set-the-table" / "data" / "hf_backup.py", "/opt/opi/stages/00-set-the-table/data/hf_backup.py")
                 .add_local_file(HERE.parents[1] / "tools" / "leak_patterns.txt", "/opt/opi/tools/leak_patterns.txt"))
    latent_image = (modal.Image.debian_slim(python_version="3.12")          # source_latent_stats.py's packages, torch for the CPU
                    .pip_install("torch==2.14.1", "torchvision==0.29.1", index_url="https://download.pytorch.org/whl/cpu")
                    .pip_install("transformers==4.57.6", "numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "scipy==1.18.1",
                                 "diffusers==0.39.0")
                    .env({"OPI_DATA": f"{DATA}/open-pi-data", "HF_HUB_OFFLINE": "1"})
                    .add_local_dir(HERE, CODE, ignore=_skip)
                    .add_local_dir(HERE.parent / "02-base-vla", "/opt/opi/stages/02-base-vla", ignore=_skip)
                    .add_local_dir(HERE.parent / "01-noise-into-motion" / "policy", "/opt/opi/stages/01-noise-into-motion/policy", ignore=_skip)
                    .add_local_dir(HERE.parent / "00-set-the-table", "/opt/opi/stages/00-set-the-table", ignore=_skip))
else:
    latent_image = hub_image = image


def source_of(store: str) -> str:
    return store.removesuffix("_pilot")


def _plan(store: str) -> dict:
    sys.path.insert(0, CODE)
    return json.load(open(f"{ROOT}/{store}/meta/plan.json"))


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=1200)
def plan_remote(store: str, archives: list[str], hours: float) -> dict:
    sys.path.insert(0, CODE)
    import human_video as H
    import pack_v2
    src = H.SOURCES["egodex"]
    out = Path(ROOT) / store
    if list((out / "reports").glob("shard-*.json")):
        raise SystemExit(f"{store} has packed shards: remove it to plan again")
    clips = [c for a in archives for c in H.egodex_clips(a, H.read_index(f"{src.repo}/{a}.zip"))]
    picked, cap = H.pick(clips, hours)
    shards = H.egodex_plan(picked, pack_v2.SHARD_FRAMES)
    rep = dict(archives=archives, clips=len(clips), hours_in_archives=round(sum(c["seconds"] for c in clips) / 3600, 1),
               tasks_in_archives=len({c["task"] for c in clips}), picked=len(picked), tasks=len({c["task"] for c in picked}),
               hours=round(sum(c["seconds"] for c in picked) / 3600, 1), cap_hours_per_task=round(cap, 3),
               gb_to_read=round(sum(c["video"]["csize"] + c["notes"]["csize"] for c in picked) / 1e9, 1), shards=len(shards))
    pack_v2.atomic_write_json(out / "meta" / "plan.json", dict(format=pack_v2.FORMAT, source="egodex", repo=src.repo,
                                                               revision=src.revision, episodes=len(picked), report=rep, shards=shards))
    vol.commit()
    return rep


@app.function(image=image, volumes={DATA: vol}, cpu=1.0, memory=8192, timeout=2400)
def plan_segments_remote(store: str, hours: float, recordings: int) -> dict:
    sys.path.insert(0, CODE)
    import human_segments as S
    import pack_v2
    source = source_of(store)
    src, out = S.SOURCES[source], Path(ROOT) / store
    if list((out / "reports").glob("shard-*.json")):
        raise SystemExit(f"{store} has packed shards: remove it to plan again")
    clips, where = S.load(source)
    # EPIC's videos are 1.8 GB each, so its shards are half the size
    shards, videos, rep = S.make_plan(source, clips, where, hours, pack_v2.SHARD_FRAMES // (2 if source == "epic_kitchens" else 1), recordings)
    pack_v2.atomic_write_json(out / "meta" / "videos.json", videos)
    pack_v2.atomic_write_json(out / "meta" / "plan.json", dict(format=pack_v2.FORMAT, source=source, repo=src.repo, revision=src.revision,
                                                               episodes=rep["picked"], report=rep, shards=shards))
    vol.commit()
    return rep


@app.function(image=image, volumes={DATA: vol}, cpu=4.0, memory=8192, timeout=3600, retries=1, max_containers=20)
def shard(store: str, k: int) -> dict:
    return _shard(store, k)


# EPIC's videos come from Bristol at about 15 MB/s a connection to a UK container and 1.5 to a US one (24 Dec), and the
# download is most of the time: little CPU is reserved for it, and 8 containers of 2 connections go easy on the server.
@app.function(image=image, volumes={DATA: vol}, cpu=(0.5, 8.0), memory=(2048, 8192), timeout=3600, retries=1, max_containers=8, region="uk")
def shard_uk(store: str, k: int) -> dict:
    return _shard(store, k, streams=2)


def _shard(store: str, k: int, streams: int = 4) -> dict:
    units = _plan(store)["shards"][k]
    import human_segments as S
    import human_video as H
    t0 = time.time()
    source, out = source_of(store), Path(ROOT) / store
    if source in S.SEGMENTED:
        rep = S.pack_shard(source, out, k, units, json.load(open(out / "meta" / "videos.json")), WORKERS, streams)
    else:
        rep = H.pack_shard(source, out, k, units, WORKERS)
    vol.commit()
    why: dict[str, int] = {}
    for b in rep["bad_episodes"]:
        key = b["error"].split(":")[0] if not b["error"][:1].isdigit() else "row count"
        why[key] = why.get(key, 0) + 1
    r = dict(shard=k, episodes=rep["episodes"], frames=rep["frames"], kb=rep["kb_per_frame"], bad=why,
             blank=rep["frames_std_below_2"], seconds=round(time.time() - t0))
    print(json.dumps(r), flush=True)
    return r


@app.function(image=image, volumes={DATA: vol}, timeout=300)
def n_shards(store: str) -> int:
    return len(_plan(store)["shards"])


@app.function(image=image, volumes={DATA: vol}, cpu=2.0, memory=16384, timeout=1800)
def finish_remote(store: str, rows: int) -> tuple[dict, bytes]:
    """Metadata and stats.json, the numbers of the store, and a contact sheet: `rows` random training samples
    as the loader serves them (current frame, targets at 0.6 and 1.2 s, and the instruction)."""
    import io

    import numpy as np
    from PIL import Image, ImageDraw
    plan = _plan(store)
    import human_video as H
    from load_options import LoadOptions
    from v2_frames import V2Frames, V2Source
    out, source = Path(ROOT) / store, source_of(store)
    info = H.finalize(source, out, plan)
    link = Path("/tmp/stores") / source                 # a pilot store under its source's name
    link.parent.mkdir(exist_ok=True)
    os.symlink(out, link)
    got = {}
    for split in ("train", "val"):
        try:
            got[split] = V2Frames(source, split, root=link.parent, options=LoadOptions())
        except ValueError as e:                       # a pilot too small for a val clip
            print(split, e, flush=True)
    f = got["train"]
    secs = {s: round(len(x) / 5 / 3600, 2) for s, x in got.items()}
    n_tasks = lambda x: len({t for t in x.task.values()})
    src = V2Source(f, latents=object(), video="frames")
    g = np.random.default_rng(0)
    sheet = Image.new("RGB", (3 * 256 * 2 + 20, 280 * ((rows + 1) // 2)), "white")
    change = []
    for j, k in enumerate(g.integers(0, len(src), max(rows, 200))):
        s = src.get(int(k))
        v = s["video_frames"].astype(np.float32)
        change.append([np.abs(v[1] - v[0]).mean(), np.abs(v[2] - v[0]).mean()])
        assert s["value"] is None and s["codes"] is None and not s["action_mask"].any() and s["has_video"]
        if j < rows:
            x, y = (j % 2) * (3 * 256 + 20), (j // 2) * 280
            for i in range(3):
                sheet.paste(Image.fromarray(s["video_frames"][i]), (x + i * 256, y))
            ImageDraw.Draw(sheet).text((x + 2, y + 260), f"{s['instruction'][:125]}", fill="black")
    vol.commit()
    b = io.BytesIO()
    sheet.save(b, format="JPEG", quality=88)
    return dict(episodes=info["episodes"], frames=info["frames"], jpeg_gb=info["jpeg_gb"], bad=info["bad_episodes"],
                blank=info["frames_std_below_2"], hours=secs, samples=len(src), instructions=n_tasks(f), tasks=len(
                    {u["set"] for s in plan["shards"] for u in s}), future_seconds=f.future_seconds.tolist(),
                pixel_change=np.mean(change, 0).round(2).tolist(),
                still_share=round(float((np.array(change)[:, 1] < 2).mean()), 3)), b.getvalue()


@app.function(image=latent_image, volumes={DATA: vol}, cpu=8.0, memory=16384, timeout=3000)
def latents_remote(store: str, n: int):
    """source_latent_stats.py on the store, with the run's encoder (the Wan 2.1 VAE), in float32 on the CPU."""
    import subprocess
    subprocess.run([sys.executable, "/opt/opi/stages/02-base-vla/source_latent_stats.py", "--sources", store, "--root", ROOT,
                    "--n", str(n), "--device", "cpu", "--chunk", "4"], check=True, env={**os.environ, "OMP_NUM_THREADS": "8"})
    vol.commit()
    return json.load(open(f"{ROOT}/{store}/meta/latent_stats.json"))


@app.function(image=hub_image, volumes={DATA: vol}, cpu=2.0, memory=8192, timeout=3 * 3600,
              secrets=[modal.Secret.from_name("opi-hf"), modal.Secret.from_name("opi-private")])
def upload_remote() -> str:
    """The holoassist store to its public repository with hf_backup.py sync, which scans it for leaks first and
    compares every file's size at the end."""
    import subprocess
    import urllib.request
    patterns = os.environ.get("OPI_PRIVATE_PATTERNS_TEXT", "").strip()
    if not patterns:
        raise RuntimeError("no private patterns in the opi-private secret: nothing may be pushed")
    Path("/tmp/patterns.txt").write_text(patterns + "\n")
    text = urllib.request.urlopen("https://raw.githubusercontent.com/spdx/license-list-data/main/text/CDLA-Permissive-2.0.txt", timeout=60).read()
    if b"makes available the text of this agreement" not in text:
        raise RuntimeError("that is not the CDLA-Permissive-2.0 text")
    (Path(ROOT) / "holoassist" / "meta" / "LICENSE-CDLA-Permissive-2.0.txt").write_bytes(text)
    vol.commit()
    p = subprocess.run([sys.executable, "/opt/opi/stages/00-set-the-table/data/hf_backup.py", "sync", "--sets", "v2-holoassist"],
                       capture_output=True, text=True, env={**os.environ, "OPI_LEAK_PATTERNS": "/tmp/patterns.txt"})
    print(p.stdout, p.stderr[-2000:], flush=True)
    return p.stdout[-1500:]


@app.local_entrypoint()
def upload():
    print(upload_remote.remote())


@app.local_entrypoint()
def latents(store: str = "egodex", n: int = 512):
    print(json.dumps(latents_remote.remote(store, n)))


@app.local_entrypoint()
def plan(store: str = "egodex", archives: str = "part1,part2,part3,part4,part5,extra", hours: float = 150.0):
    print(json.dumps(plan_remote.remote(store, archives.split(","), hours), indent=1))


@app.local_entrypoint()
def plan_segments(store: str, hours: float = 0.0, recordings: int = 0):
    print(json.dumps(plan_segments_remote.remote(store, hours, recordings), indent=1))


@app.local_entrypoint()
def shards(store: str = "egodex", first: int = 0, last: int = -1):
    n = n_shards.remote(store)
    ks, bad = list(range(first, n if last < 0 else last + 1)), 0
    for r in (shard_uk if source_of(store) == "epic_kitchens" else shard).starmap([(store, k) for k in ks], return_exceptions=True):
        bad += isinstance(r, Exception)
        print(f"shard failed: {type(r).__name__} {str(r)[:300]}" if isinstance(r, Exception) else json.dumps(r), flush=True)
    print(f"{store}: {len(ks) - bad} of {len(ks)} shards done", flush=True)


@app.local_entrypoint()
def finish(store: str = "egodex", sheet: str = "", rows: int = 24):
    rep, jpg = finish_remote.remote(store, rows)
    if sheet:
        Path(sheet).write_bytes(jpg)
    print(json.dumps(rep, indent=1))
