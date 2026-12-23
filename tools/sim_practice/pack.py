# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pyarrow>=17", "pillow>=10", "huggingface_hub>=1"]
# ///
"""Pick the practice runs and pack them as a v2 frame store, datasets/v2/sim_practice (branch v2,
stages/06-v2-data/v2_frames.V2Frames reads it like every other source).

  python tools/sim_practice/pack.py --raw RAW --count                 # what the raw episodes hold
  python tools/sim_practice/pack.py --raw RAW --out STORE [--push]    # STORE/datasets/v2/sim_practice/...

Which episodes. For each task, --wins wins and --fails failures (150 each). Up to --policy-share of
each side comes from the 2b policy, and the 2b failures are cut to the number of its wins times
--policy-ratio, so the kind of motion alone does not give the outcome away. The rest is the noisy
expert, spread evenly over its layouts.

What an episode holds. One row per 0.2 s step, as Bridge: the frame, the state, and the action
relabelled as Bridge's and SOAR's are (the arm: the next state minus this one; the gripper: the
command). The command that was sent is kept in the extra column `command`. Every simulated episode is
60 steps long whatever happens, so the idle end is cut: a win ends 1 s after the success that lasts
to the end began, a failed expert run 1 s after its plan ended, a failed 2b run at step 60. The label
is always the task condition at step 60. A win's length then says how fast it was.

Normalisation: v1's Bridge statistics, as for soar_fail, so V cannot tell simulator runs by their
scaling. Split: 4% of (task, layout) pairs go to val, with every run of that layout.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = "sim_practice"
REPO_ID = "tarat122/open-pi-sim-practice"
BRIDGE_STATS = ("tarat122/open-pi-bridge-frames", "datasets/bridge_jpeg/meta/stats.json")
TAIL = 5                       # rows kept after the success or the end of the plan (1 s)
VAL_PERCENT = 4
SHARD_ROWS = 40_000
READERS = 32
# as stages/06-v2-data: convert.py's constants of the embodiment widowx_bridge
EMBODIMENT = dict(embodiment="widowx_bridge", embodiment_id=0, action="delta_eef", horizon=8, dim_mask=[True] * 7,
                  state_angles=[3, 4, 5], gripper_action="none", gripper_state="none")


def read(path: Path) -> dict:
    z = np.load(path)
    off = np.r_[0, np.cumsum(z["jpeg_size"])]
    blob = z["jpeg"].tobytes()
    return dict(meta=json.loads(str(z["meta"])), state=z["state"], command=z["command"], success=z["success"],
                jpegs=[blob[a:b] for a, b in zip(off, off[1:])])


def ahead(paths: list[Path]):
    """read() of each path in order, READERS at a time, with only a few episodes held in memory."""
    with ThreadPoolExecutor(READERS) as pool:
        for k in range(0, len(paths), READERS):
            yield from pool.map(read, paths[k:k + READERS])


def outcome(path: Path) -> tuple[dict, np.ndarray]:
    with np.load(path) as z:
        return json.loads(str(z["meta"])), z["success"]


def scan(raw: Path) -> list[dict]:
    out = []
    paths = sorted(raw.glob("*/practice_*/*.npz"))
    with ThreadPoolExecutor(READERS) as pool:                # the raw episodes sit on a network volume
        found = list(pool.map(outcome, paths))
    for p, (m, ok) in zip(paths, found):
        end = len(ok) - 1
        if m["success"]:
            s = end
            while ok[s - 1]:
                s -= 1
            m["success_row"] = s                         # where the success that lasts to the end began
            end = min(end, s + TAIL)
        elif m["policy"] == "expert":
            end = min(end, m["plan_end"] + TAIL)
        out.append(dict(m, path=str(p), end=int(end)))
    return out


def order(e: dict) -> str:
    """A fixed shuffle, so no choice depends on the layout number."""
    return hashlib.sha256(f"pick|{e['policy']}|{e['task']}|{e['layout']}|{e['seed']}|{e.get('ensemble', '')}".encode()).hexdigest()


def choose(eps: list[dict], a) -> list[dict]:
    keep = []
    for task in sorted({e["task"] for e in eps}):
        of = lambda pol, win: sorted((e for e in eps if e["task"] == task and e["policy"] == pol and e["success"] == win), key=order)
        w2 = of("2b", True)[:int(a.wins * a.policy_share)]
        f2 = of("2b", False)[:min(int(a.fails * a.policy_share), max(a.policy_min, int(len(w2) * a.policy_ratio)))]
        got = w2 + f2 + of("expert", True)[:a.wins - len(w2)] + of("expert", False)[:a.fails - len(f2)]
        n = Counter(e["success"] for e in got)
        if n[True] < a.wins or n[False] < a.fails:
            print(f"note: {task} has {n[True]} wins and {n[False]} failures (asked {a.wins} and {a.fails})")
        keep += got
    return sorted(keep, key=order)                       # tasks and outcomes mixed in every shard


def table(eps: list[dict]) -> str:
    rows = ["| Task | Wins | Failures | 2b wins | 2b failures | Expert wins | Expert failures | Rows |", "|---|---|---|---|---|---|---|---|"]
    def line(name, xs):
        c = Counter((e["policy"], e["success"]) for e in xs)
        w, f = c["2b", True] + c["expert", True], c["2b", False] + c["expert", False]
        return (f"| {name} | {w} | {f} | {c['2b', True]} | {c['2b', False]} | {c['expert', True]} | {c['expert', False]} | "
                f"{sum(e['end'] + 1 for e in xs):,} |")
    for t in sorted({e["task"] for e in eps}):
        rows.append(line(next(e["instruction"] for e in eps if e["task"] == t), [e for e in eps if e["task"] == t]))
    return "\n".join(rows + [line("**all**", eps)])


def relabel(state: np.ndarray, grip: np.ndarray) -> np.ndarray:
    """convert.bridge_relabel: the next state minus this one, angles wrapped, 0 at the last row."""
    s = state.astype(np.float64)
    d = np.zeros((len(s), 7))
    d[:-1, :6] = s[1:, :6] - s[:-1, :6]
    d[:, 3:6] = (d[:, 3:6] + np.pi) % (2 * np.pi) - np.pi
    d[:, 6] = grip
    return d.astype(np.float32)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def bridge_entry(path: str | None) -> dict:
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(*BRIDGE_STATS, repo_type="dataset")
    b = json.load(open(path))
    part = lambda d: {q: [float(x) for x in b[d][q][:6]] + [0.0 if q == "p01" else 1.0] for q in ("p01", "p99")}
    return dict(rows=0, state=part("state"), action=part("action"), state_center=[0.0] * 7)


def pack(eps: list[dict], out: Path, stats: str | None) -> dict:
    d = out / "datasets" / "v2" / SOURCE
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("meta", "data", "frames"):
        (d / sub).mkdir(parents=True)
    shards, cur, n = [], [], 0
    for i, e in enumerate(eps):
        cur.append((i, e))
        n += e["end"] + 1
        if n >= SHARD_ROWS:
            shards.append(cur)
            cur, n = [], 0
    if cur:
        shards.append(cur)
    vec = lambda rows: pa.FixedSizeListArray.from_arrays(pa.array(np.concatenate(rows).astype(np.float32).reshape(-1)), 7)
    ep_rows, allS, allA, n_bytes = [], [], [], 0
    from PIL import Image
    for k, part in enumerate(shards):
        cols = {c: [] for c in ("episode", "row", "size", "std", "name")}
        S, Act, Cmd = [], [], []
        tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"shard-{k:04d}.tar"
        with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
            for (i, e), r in zip(part, ahead([Path(e["path"]) for _, e in part])):
                m = e["end"] + 1
                st = r["state"][:m]
                cmd = np.concatenate([r["command"], np.r_[np.zeros(6), r["command"][-1, 6]][None]])[:m].astype(np.float32)
                S.append(st)
                Cmd.append(cmd)
                Act.append(relabel(st, cmd[:, 6]))
                for row in range(m):
                    data = r["jpegs"][row]
                    info = tarfile.TarInfo(f"{i:07d}/{row:05d}.jpg")
                    info.size, info.mtime, info.mode = len(data), 0, 0o444
                    tar.addfile(info, io.BytesIO(data))
                    cols["episode"].append(i), cols["row"].append(row), cols["size"].append(len(data))
                    cols["name"].append(info.name)
                    cols["std"].append(float(np.asarray(Image.open(io.BytesIO(data))).std()))
                    n_bytes += len(data)
                split = "val" if zlib.crc32(f"{SOURCE}/{e['task']}/{e['layout']}".encode()) % 100 < VAL_PERCENT else "train"
                noise = e.get("noise") or {}
                ep_rows.append(dict(
                    episode=i, set="", robot="widowx_bridge", tag="widowx", camera="3rd_view_camera", src_episode=e["layout"],
                    length=m, fps=5.0, step=1, n_rows=m, shard=k, split=split, stats_key=SOURCE,
                    instruction=e["instruction"], instructions=[e["instruction"]], success=bool(e["success"]),
                    sim_data=True, match_group=e["task"], task_id=e["task"], policy=e["policy"], ensemble=e.get("ensemble", "none" if e["policy"] == "2b" else ""), layout=e["layout"], seed=e["seed"],
                    background=e["background"], full_steps=e["steps"], success_row=e.get("success_row", -1),
                    ever_success=e["first_success"] is not None, ever_grasped=bool(e["flags"]["is_src_obj_grasped"]),
                    moved_wrong_obj=bool(e["flags"]["moved_wrong_obj"]), noise_level=float(noise.get("level", -1.0)),
                    wrong_object=bool(noise.get("wrong", False)), retried=bool(e.get("retried", False))))
        with tarfile.open(tmp) as tar:
            where = {t.name: t.offset_data for t in tar.getmembers()}
        shutil.move(tmp, d / "frames" / f"shard-{k:04d}.tar")
        pq.write_table(pa.table({
            "episode": pa.array(cols["episode"], pa.int32()), "row": pa.array(cols["row"], pa.int32()),
            "frame": pa.array(cols["row"], pa.int32()), "state": vec(S), "action": vec(Act), "command": vec(Cmd),
            "jpeg_offset": pa.array([where[x] for x in cols["name"]], pa.int64()),
            "jpeg_size": pa.array(cols["size"], pa.int32()), "pixel_std": pa.array(cols["std"], pa.float32())}),
            d / "data" / f"shard-{k:04d}.parquet", compression="zstd")
        allS += S
        allA += Act
        print(f"shard {k}: {len(part)} episodes, {len(cols['row']):,} rows", flush=True)
    pq.write_table(pa.Table.from_pylist(ep_rows), d / "meta" / "episodes.parquet", compression="zstd")
    entry = bridge_entry(stats)
    z = []
    for X, key in ((np.concatenate(allS), "state"), (np.concatenate(allA), "action")):
        lo, hi = np.array(entry[key]["p01"][:6]), np.array(entry[key]["p99"][:6])
        z.append(np.abs(2 * (X[:, :6] - lo) / (hi - lo) - 1) <= 1)
    inside = dict(state=[round(float(x), 3) for x in z[0].mean(0)], action=[round(float(x), 3) for x in z[1].mean(0)])
    write_json(d / "meta" / "stats.json", dict(
        source=SOURCE, from_split="train", stats_from="bridge_v1", stats_path=BRIDGE_STATS[1], keys={SOURCE: entry}, fallback={},
        dim_mask=[True] * 7, state_angles=[], gripper_action="none", gripper_state="none", gripper_static={}, gripper_low_open=[],
        normalise="v1 Bridge: slots 0-5 p01..p99 to -1..1, clipped; gripper unchanged",
        inside_share={SOURCE: round(float(np.concatenate([x.ravel() for x in z]).mean()), 4)}, inside_share_slots=inside))
    rows = sum(e["end"] + 1 for e in eps)
    info = dict(format="open-pi v2 frame store 1", source=SOURCE, repo=REPO_ID, revision="main",
                licence="private: renders of ManiSkill assets, treated as CC BY-NC 4.0", **EMBODIMENT, camera="3rd_view_camera",
                model_hz=5.0, chunk=8, past_seconds=[5, 4, 3, 2, 1], image_size=256, jpeg_quality=90, jpeg_subsampling=0,
                role="value", family="practice", stats_from="bridge_v1", redistribute=False, sim_data=True, domain="sim",
                match_group="task", wrist=False,
                attribution="SimplerEnv and ManiSkill2_real2sim scenes; YCB scans (Calli et al. 2015, CC BY 4.0); table photos "
                            "from Poly Haven (CC0)",
                failures=sum(not e["success"] for e in eps), episodes=len(eps), frames=rows, bad_episodes=0,
                shards=len(shards), jpeg_gb=round(n_bytes / 1e9, 2),
                val_episodes=sum(r["split"] == "val" for r in ep_rows))
    write_json(d / "meta" / "info.json", info)
    return dict(info, inside=inside)


CARD = """---
license: other
pretty_name: "open-π1: simulator practice runs, wins and failures (private)"
tags:
- robotics
- open-pi
---

# open-π1: simulator practice runs, wins and failures (private)

{episodes:,} simulated WidowX episodes on the 8 practice tasks of [open-π1](https://github.com/TarunTomar122/open-pi), each
labelled success or fail, for the value expert of run v2. None of them is one of the four WidowX test tasks, none shares an
object with them, and the table photos are not the test photo.

{table}

The frames are 256 × 256 JPEG at 5 Hz in the v2 frame format (`frames/`, `data/`, `meta/`). `episodes.parquet` holds the
instruction, `success`, `policy` (`2b`: our stage-2b checkpoint at step 10,000; `expert`: a scripted expert with drawn
mistakes), the layout id, the background, `match_group` (the task) and `sim_data` (always true). There is no wrist view.
Built by `tools/sim_practice/` in the repository, with the choices in `docs/pilots/2026-12-24-sim-practice.md`.

Restore into the data root:

```bash
hf download {repo} --repo-type dataset --local-dir "$OPI_DATA" --exclude README.md .gitattributes
```

Private because the renders show ManiSkill assets, which we treat as CC BY-NC 4.0. YCB scans: Calli et al. 2015, CC BY 4.0.
Table photos: Poly Haven, CC0.
"""


def push(out: Path, info: dict, eps: list[dict]):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN") or Path("~/.config/open-pi/hf_token").expanduser().read_text().strip())
    (out / "README.md").write_text(CARD.format(episodes=info["episodes"], table=table(eps), repo=REPO_ID))
    api.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(REPO_ID).private:
        sys.exit(f"{REPO_ID} is public: nothing uploaded")
    api.upload_folder(repo_id=REPO_ID, repo_type="dataset", folder_path=out, allow_patterns=["README.md", f"datasets/v2/{SOURCE}/**"],
                      delete_patterns=[f"datasets/v2/{SOURCE}/**"], commit_message=f"{info['episodes']} practice runs")
    size = sum(p.stat().st_size for p in (out / "datasets").rglob("*") if p.is_file())
    print(f"pushed {size / 1e9:.2f} GB to {REPO_ID} (private)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out")
    ap.add_argument("--count", action="store_true", help="only print what the raw episodes hold")
    ap.add_argument("--wins", type=int, default=150)
    ap.add_argument("--fails", type=int, default=150)
    ap.add_argument("--policy-share", type=float, default=0.5, help="at most this share of each side from the 2b policy")
    ap.add_argument("--policy-ratio", type=float, default=1.5, help="2b failures kept per 2b win")
    ap.add_argument("--policy-min", type=int, default=45, help="2b failures kept at least, per task")
    ap.add_argument("--stats", help="v1's Bridge stats.json (default: from the public Bridge frame set)")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    eps = scan(Path(a.raw))
    print(f"{len(eps)} raw episodes\n{table(eps)}")
    if a.count:
        return
    eps = choose(eps, a)
    out = Path(a.out)
    info = pack(eps, out, a.stats)
    print(f"\npacked\n{table(eps)}\n{json.dumps(info)}")
    if a.push:
        push(out, info, eps)


if __name__ == "__main__":
    main()
