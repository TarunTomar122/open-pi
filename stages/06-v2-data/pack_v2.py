# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Pack one v2 source into a frame store like Bridge's (docs/pilots/2026-12-21-v2-data.md).

The training loader cannot decode AV1 video fast enough on the box's CPUs (the pilot measured
about 11 samples a second per process on the fly, against about 450 from JPEG), so every source is
decoded once, here, into JPEG frames of 256 x 256 on the 5 Hz grid, with state and action already
in the shared 7-slot layout (convert.py).

Input:  $OPI_DATA/raw/v2/<source>/       as fetch_v2.sh downloaded it (LeRobot v2.0, v2.1 or v3.0)
Output: $OPI_DATA/datasets/v2/<source>/
  meta/plan.json             which episodes go into which shard (made once, then reused)
  frames/shard-XXXX.tar      JPEG bytes (quality 90, 4:4:4, plain bicubic resize to 256 x 256)
  data/shard-XXXX.parquet    one row per grid frame: episode, row, frame (native index), state[7],
                             action[7], jpeg_offset, jpeg_size, pixel_std
  reports/shard-XXXX.json    counts, sizes, times, bad episodes; written last, it marks the shard done
  meta/episodes.parquet      one row per packed episode (finalize)
  meta/info.json             the source's layout, embodiment, rate, masks (finalize)
Statistics come after, from stats_v2.py.

Episodes kept: every episode with an instruction (the Tier-1 sets: tier1.py's rules); for DROID only those marked successful, and for
droid_fail (from the same download) only those marked failed, tagged success False for the value
expert (docs/pilots/2026-12-21-real-failures.md). soar_fail reads SOAR's RLDS failure split
(soar.py). DROID's collector and building fields are never read. Split: 2% of episodes go to `val` by a hash of their
key, the rest to `train`.

The job is resumable shard by shard and meant to run at low priority beside the v1 run:
  uv run stages/06-v2-data/pack_v2.py --source droid --workers 3
  uv run stages/06-v2-data/pack_v2.py --source fractal --raw <folder> --out <folder> --max-episodes 20   (a test)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import convert  # noqa: E402
from common import JPEG_QUALITY, JPEG_SUBSAMPLING, atomic_write_json, data_root, normalise_instruction, write_parquet  # noqa: E402
from lerobot_io import LeRobotSet, column, decode_range  # noqa: E402
from sources import (ACT_DIM, CHUNK, EMBODIMENTS, IMAGE_SIZE, MODEL_HZ, PAST_SECONDS, SIM_SOURCES, SOURCES, STATE_DIM,  # noqa: E402
                     manifest_rows, set_camera, source_step, tag_of)

FORMAT = "open-pi v2 frame store 1"
SHARD_FRAMES = 40_000            # stored frames per shard, about 0.8 GB of JPEG
TIER1_KINDS = ("tier1_v2", "tier1_v3", "roboarena")      # tier1.py's sources
VAL_PERCENT = 2
DROID_TEXT = ["language_instruction", "language_instruction_2", "language_instruction_3"]


def split_of(key: str) -> str:
    return "val" if zlib.crc32(key.encode()) % 100 < VAL_PERCENT else "train"


def set_roots(src, raw: Path) -> list[tuple[str, Path, str]]:
    """(set name, folder, robot type) for the source: one folder, or each kept community set on disk."""
    base = raw / (src.raw_from or src.name)
    if src.kind != "community":
        return [("", base, src.embodiment)]
    out = []
    for r in manifest_rows(src.name):
        p = base / r["set"]
        if (p / "meta" / "info.json").exists():
            out.append((r["set"], p, r["robot"]))
    return out


def tasks_v2(root: Path) -> dict[int, str]:
    out = {}
    for line in open(root / "meta" / "tasks.jsonl"):
        if line.strip():
            r = json.loads(line)
            out[int(r["task_index"])] = r["task"]
    return out


def task_texts(root: Path) -> dict[int, str]:
    """{task index: text} of a LeRobot folder: meta/tasks.jsonl, or v3.0's meta/tasks.parquet, whose text is the table's index (a pandas one)
    or a column."""
    if (root / "meta" / "tasks.jsonl").exists():
        return tasks_v2(root)
    t = pq.read_table(root / "meta" / "tasks.parquet")
    text = [n for n in t.column_names if pa.types.is_string(t[n].type) or pa.types.is_large_string(t[n].type)]
    text = "task" if "task" in text else text[0] if len(text) == 1 else None
    if text is None or "task_index" not in t.column_names:
        raise ValueError(f"{root}/meta/tasks.parquet has the columns {t.column_names}: no task_index, or no one text column")
    return {int(i): s or "" for i, s in zip(t["task_index"].to_pylist(), t[text].to_pylist())}


def episode_text(ds: LeRobotSet, e: dict, texts: dict[int, str]) -> str:
    """One episode's own instruction: the task of its frames (the community sets store a cleaned task there, marked "remapped"), else the
    episode list's text. A v3.0 file holds many episodes, so its rows are read by episode; the first row of the file is another one's."""
    if ds.v3:
        t = ds.table(e["episode_index"], ["task_index"])
    else:
        t = pq.read_table(ds.data_path(e["episode_index"]), columns=["task_index"])
    ti = int(t["task_index"][0].as_py()) if len(t) else -1
    return normalise_instruction(texts.get(ti) or (e["tasks"][0] if e["tasks"] else ""))


def load_task_map(path: str | None) -> dict[int, str]:
    """A CSV (episode_index, task) or JSON {episode_index: task} giving an instruction to DROID episodes
    that have none: in lerobot/droid_1.0.1 almost every failure has no language (the real-failures note),
    so droid_fail packs only what such a map (or the episode itself) names."""
    if not path:
        return {}
    p = Path(path).expanduser()
    if p.suffix == ".json":
        return {int(k): str(v) for k, v in json.load(open(p)).items()}
    import csv
    with open(p, newline="") as f:           # droid_task_map.py's CSV: only free-text tasks become instructions
        rows = list(csv.DictReader(f))
    other = sorted({r.get("kind", "free") for r in rows} - TASK_KINDS)
    if other:
        raise SystemExit(f"{p.name}: task kind(s) {other} look like a relabeller's output. Failures named by a "
                         "relabeller need their matched DROID successes rewritten by the same relabeller, or V "
                         "learns the wording style as failure (README, 'Rules for sets not converted yet', D1)")
    return {int(r["episode_index"]): r["task"] for r in rows if r.get("kind", "free") == "free"}


LAST_REPORT: dict = {}           # what tier1.list_units left out and why (kept in plan.json)


# droid_task_map.py's kinds: the operator's own text ("free") is used, the rest never is. Any other kind
# is refused above until the success side of a relabelling exists.
TASK_KINDS = {"free", "category", "unusable", "none"}


def list_units(src, raw: Path, max_episodes: int | None, task_map: dict | None = None,
               keep_unlabelled: bool = False) -> list[dict]:
    """Every episode worth packing, in a fixed order, with its instruction(s). task_map: instructions
    for DROID episodes without one; keep_unlabelled: pack a value-only DROID episode with no instruction
    at all (empty text; tests only, since V would learn "no instruction = failure")."""
    task_map = task_map or {}
    if src.kind == "paired":
        raise SystemExit(f"{src.name}: planned by paired.py and packed by paired_modal.py")
    if src.kind in TIER1_KINDS:
        import tier1
        units, report = tier1.list_units(src, raw, max_episodes)
        print(f"{src.name}: {len(units)} episodes to pack; " + json.dumps(report), flush=True)
        LAST_REPORT.clear()
        LAST_REPORT.update(report)
        return _finish_units(src, units)
    if src.kind == "soar_rlds":
        import soar
        units = soar.list_units(src, raw, max_episodes)
        return _finish_units(src, units)
    units = []
    for set_name, root, robot in set_roots(src, raw):
        cam = set_camera(src, set_name)               # community sets: the manifest's main_camera
        ds = LeRobotSet(root, cameras=(cam,))
        step = source_step(src, ds.fps)
        eps = [e for e in ds.episodes if ds.available(e["episode_index"], cam)]
        if src.name == "so100_v4" and not max_episodes:
            raise SystemExit("so100_v4: --max-episodes 40 (so that no set outweighs the others)")
        if max_episodes and src.kind != "lerobot_v3":    # DROID: the first N of the kept outcome, below
            eps = eps[:max_episodes]
        if src.kind == "lerobot_v3":                 # DROID: success flag and the three instructions
            want = {e["episode_index"] for e in eps}
            first = {}
            for path in sorted({ds.data_path(e) for e in want}):
                t = pq.read_table(path, columns=["episode_index", "frame_index", "is_episode_successful"] + DROID_TEXT)
                t = t.filter(pc.and_(pc.equal(t["frame_index"], 0), pc.is_in(t["episode_index"], pa.array(sorted(want)))))
                for r in t.to_pylist():
                    first[int(r["episode_index"])] = r
            want = src.role == "bc"                  # droid: the successes; droid_fail: the failures
            for e in eps:
                r = first.get(e["episode_index"])
                if r is None or bool(r["is_episode_successful"]) != want:
                    continue
                texts = list(dict.fromkeys(normalise_instruction(r[c] or "") for c in DROID_TEXT))
                texts = [x for x in texts if x]
                if not texts and e["episode_index"] in task_map:
                    texts = [normalise_instruction(task_map[e["episode_index"]])]
                if not texts and keep_unlabelled and src.role == "value":
                    texts = [""]
                if texts:
                    units.append(dict(set=set_name, root=str(root), robot=robot, camera=cam,
                                      src_episode=e["episode_index"], length=e["length"], fps=ds.fps, step=step,
                                      instructions=texts, success=want))
                    if max_episodes and len(units) >= max_episodes:
                        break
        else:
            task_text = task_texts(root)
            for e in eps:
                text = episode_text(ds, e, task_text)
                if text:
                    units.append(dict(set=set_name, root=str(root), robot=robot, camera=cam,
                                      src_episode=e["episode_index"], length=e["length"], fps=ds.fps, step=step,
                                      instructions=[text]))
    return _finish_units(src, units)


def _finish_units(src, units: list[dict]) -> list[dict]:
    for u in units:
        key = f"{src.name}/{u['set']}/{u['src_episode']}"
        u["split"] = split_of(key)
        u["stats_key"] = f"{src.name}/{u['set']}" if src.kind == "community" else src.name
        u["n_rows"] = -(-u["length"] // u["step"])
        u.setdefault("success", True)
    return units


def make_plan(src, raw: Path, out: Path, max_episodes: int | None, task_map: dict | None = None,
              keep_unlabelled: bool = False) -> dict:
    path = out / "meta" / "plan.json"
    if path.exists():
        plan = json.load(open(path))
        stale = [u["set"] for s in plan["shards"] for u in s
                 if src.kind == "community" and u.get("camera", src.camera) != set_camera(src, u["set"])]
        if stale:
            raise SystemExit(f"{path}: the camera of {len(stale)} episodes (first: {stale[0] or src.name}) differs "
                             "from the manifest's; delete the store and pack again")
        if plan["max_episodes"] == max_episodes:
            return plan
        raise SystemExit(f"{path} was made with --max-episodes {plan['max_episodes']}; delete the store to change it")
    units = list_units(src, raw, max_episodes, task_map, keep_unlabelled)
    shards, cur, n = [], [], 0
    for i, u in enumerate(units):
        u["episode"] = i
        cur.append(u)
        n += u["n_rows"]
        if n >= SHARD_FRAMES:
            shards.append(cur)
            cur, n = [], 0
    if cur:
        shards.append(cur)
    plan = dict(format=FORMAT, source=src.name, repo=src.repo, revision=src.revision, max_episodes=max_episodes,
                task_map=len(task_map or {}), keep_unlabelled=keep_unlabelled, episodes=len(units), shards=shards,
                report=dict(LAST_REPORT) if src.kind in TIER1_KINDS else {})
    atomic_write_json(path, plan)
    return plan


def pack_episode(job):
    """In a worker process: read one episode's table, convert it, decode its grid frames to JPEG."""
    name, u = job
    src = SOURCES[name]
    if src.kind == "soar_rlds":
        import soar
        return soar.pack_episode(src, u)
    if src.kind in TIER1_KINDS:
        import tier1
        return tier1.pack_episode(src, u)
    ds = LeRobotSet(u["root"], cameras=(u.get("camera", src.camera),))
    ep, step, L = u["src_episode"], u["step"], u["length"]
    try:
        if src.kind == "lerobot_v3":                 # DROID and its failures
            t = ds.table(ep, ["observation.state.cartesian_position", "observation.state.gripper_position",
                              "action.gripper_position"])
            state, action = convert.droid(column(t, "observation.state.cartesian_position"),
                                          column(t, "observation.state.gripper_position"),
                                          column(t, "action.gripper_position"), step)
        else:
            t = ds.table(ep, ["observation.state", "action"])
            S, A = column(t, "observation.state"), column(t, "action")
            if src.kind == "community":
                state, action = convert.so100(S, A, step)
            else:
                state, action = convert.ipec_delta(S, A, step, name)
        path, t0 = ds.video(ep, u.get("camera", src.camera))
        frames = convert.grid(L, step)
        try:
            imgs = decode_range(path, t0, L, ds.fps, IMAGE_SIZE, keep=frames)
            short = 0
        except ValueError:
            # A video one frame shorter than its table: allow it only for the last grid frame.
            imgs = decode_range(path, t0, L, ds.fps, IMAGE_SIZE, keep=frames[:-1])
            imgs.append(imgs[-1])
            short = 1
    except Exception as e:
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = encode_frames(imgs)
    return dict(episode=u["episode"], frames=frames, state=state, action=action, jpegs=jpegs, std=std, short=short)


def encode_frames(imgs) -> tuple[list[bytes], list[float]]:
    """JPEG bytes (quality 90, 4:4:4, as every store) and the pixel spread of each 256 x 256 frame."""
    jpegs, std = [], []
    for im in imgs:
        b = io.BytesIO()
        Image.fromarray(im).save(b, format="JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)
        jpegs.append(b.getvalue())
        std.append(float(im.std()))
    return jpegs, std


def shard_paths(out: Path, k: int):
    return (out / "frames" / f"shard-{k:04d}.tar", out / "data" / f"shard-{k:04d}.parquet",
            out / "reports" / f"shard-{k:04d}.json")


def pack_shard(src, out: Path, k: int, units: list[dict], workers: int, packer=None):
    """packer: the worker for one episode, (source name, unit) -> pack_episode's dict (default pack_episode;
    bridge_ivy.py has its own)."""
    packer = packer or pack_episode
    tar_path, table_path, report_path = shard_paths(out, k)
    if report_path.exists():
        r = json.load(open(report_path))
        if tar_path.exists() and tar_path.stat().st_size == r["tar_bytes"] and table_path.exists():
            return r
    t_start = time.time()
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(tar_path.name + f".tmp{os.getpid()}")
    cols = {c: [] for c in ("episode", "row", "frame", "state", "action", "name", "pixel_std")}
    bad, short, n_bytes = [], 0, 0
    jobs = [(src.name, u) for u in units]
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    results = pool.map(packer, jobs, chunksize=2) if pool else map(packer, jobs)
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
        for res in results:
            if "error" in res:
                bad.append(dict(episode=res["episode"], error=res["error"]))
                continue
            ep = res["episode"]
            for r, (f, data) in enumerate(zip(res["frames"], res["jpegs"])):
                info = tarfile.TarInfo(f"{ep:07d}/{r:05d}.jpg")
                info.size, info.mtime, info.mode = len(data), 0, 0o444
                tar.addfile(info, io.BytesIO(data))
                n_bytes += len(data)
                cols["name"].append(info.name)
            n = len(res["frames"])
            cols["episode"] += [ep] * n
            cols["row"] += list(range(n))
            cols["frame"] += res["frames"].tolist()
            cols["state"] += list(res["state"])
            cols["action"] += list(res["action"])
            cols["pixel_std"] += res["std"]
            short += res["short"]
    if pool:
        pool.shutdown()
    with tarfile.open(tmp, "r") as tar:
        where = {m.name: (m.offset_data, m.size) for m in tar.getmembers()}
    vec = lambda rows, d: pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(rows, np.float32).reshape(-1)), d)
    table = pa.table({
        "episode": pa.array(cols["episode"], pa.int32()),
        "row": pa.array(cols["row"], pa.int32()),
        "frame": pa.array(cols["frame"], pa.int32()),
        "state": vec(cols["state"], len(cols["state"][0])) if cols["state"] else pa.array([], pa.list_(pa.float32(), STATE_DIM)),
        "action": vec(cols["action"], len(cols["action"][0])) if cols["action"] else pa.array([], pa.list_(pa.float32(), ACT_DIM)),
        "jpeg_offset": pa.array([where[n][0] for n in cols["name"]], pa.int64()),
        "jpeg_size": pa.array([where[n][1] for n in cols["name"]], pa.int32()),
        "pixel_std": pa.array(cols["pixel_std"], pa.float32()),
    })
    write_parquet(table, table_path)
    os.replace(tmp, tar_path)
    std = np.asarray(cols["pixel_std"], np.float32)
    report = dict(shard=k, episodes=len(units) - len(bad), frames=len(table), bad_episodes=bad, short_videos=short,
                  tar_bytes=tar_path.stat().st_size, jpeg_bytes=n_bytes,
                  kb_per_frame=round(n_bytes / max(1, len(table)) / 1000, 2),
                  frames_std_below_2=int((std < 2).sum()), seconds=round(time.time() - t_start, 1), processes=workers)
    atomic_write_json(report_path, report)
    print(f"{src.name} shard {k:04d}: {report['episodes']} episodes, {report['frames']} frames, "
          f"{report['kb_per_frame']} KB per frame, {len(bad)} bad, {report['seconds']} s", flush=True)
    return report


def finalize(src, out: Path, plan: dict):
    """Check every shard and write meta/episodes.parquet and meta/info.json."""
    rows, reports = [], []
    for k, units in enumerate(plan["shards"]):
        tar_path, table_path, report_path = shard_paths(out, k)
        if not report_path.exists():
            raise SystemExit(f"shard {k} is not packed yet")
        rep = json.load(open(report_path))
        reports.append(rep)
        bad = {b["episode"] for b in rep["bad_episodes"]}
        t = pq.read_table(table_path, columns=["episode", "row"])
        eps = t["episode"].to_numpy()
        counts = dict(zip(*np.unique(eps, return_counts=True)))
        for u in units:
            if u["episode"] in bad:
                continue
            n = int(counts.get(u["episode"], 0))
            if n != u["n_rows"]:
                raise SystemExit(f"shard {k} episode {u['episode']}: {n} rows, expected {u['n_rows']}")
            rows.append(dict(episode=u["episode"], set=u["set"], robot=u["robot"], tag=tag_of(src.name, u["robot"]),
                             camera=u.get("camera", src.camera),
                             src_episode=u["src_episode"], length=u["length"],
                             fps=u["fps"], step=u["step"], n_rows=n, shard=k, split=u["split"],
                             stats_key=u["stats_key"], instruction=u["instructions"][0],
                             instructions=u["instructions"], success=bool(u.get("success", True)),
                             **u.get("extra", {})))
    write_parquet(pa.Table.from_pylist(rows), out / "meta" / "episodes.parquet")
    bad = sum(len(r["bad_episodes"]) for r in reports)
    frames = sum(r["frames"] for r in reports)
    info = dict(format=FORMAT, source=src.name, repo=src.repo, revision=src.revision, licence=src.licence,
                embodiment=src.embodiment, embodiment_id=EMBODIMENTS[src.embodiment],
                camera=src.camera if src.kind not in ("community", "roboarena") else "per set or episode (episodes.parquet)",
                action=src.action, horizon=src.horizon, model_hz=MODEL_HZ, chunk=CHUNK, past_seconds=PAST_SECONDS,
                image_size=IMAGE_SIZE, jpeg_quality=JPEG_QUALITY, jpeg_subsampling=JPEG_SUBSAMPLING,
                dim_mask=convert.DIM_MASK[src.embodiment], state_angles=convert.STATE_ANGLES[src.embodiment],
                gripper_action=convert.GRIPPER_ACTION[src.embodiment], gripper_state=convert.GRIPPER_STATE[src.embodiment],
                converter=convert.CONVERTER.get(src.name, 1), role=src.role, family=src.key_family, domain=src.domain, stats_from=src.stats_from, redistribute=src.redistribute,
                attribution=src.attribution, failures=sum(1 for r in rows if not r["success"]),
                source_fps=sorted({float(r["fps"]) for r in rows}), steps=sorted({int(r["step"]) for r in rows}),
                hours_native=round(sum(r["length"] / float(r["fps"]) for r in rows) / 3600, 2),
                hours_grid=round(sum(r["n_rows"] * r["step"] / float(r["fps"]) for r in rows) / 3600, 2),
                plan_report=plan.get("report", {}),
                episodes=len(rows), frames=frames, bad_episodes=bad, shards=len(plan["shards"]),
                **(dict(sim_data=True) if src.name in SIM_SOURCES else {}),
                jpeg_gb=round(sum(r["jpeg_bytes"] for r in reports) / 1e9, 2),
                frames_std_below_2=sum(r["frames_std_below_2"] for r in reports),
                short_videos=sum(r["short_videos"] for r in reports))
    atomic_write_json(out / "meta" / "info.json", info)
    print(f"{src.name}: {len(rows)} episodes, {frames} frames, {info['jpeg_gb']} GB, {bad} bad episodes", flush=True)
    return info


def parse_ranges(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [k for k in out if k < n]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=[s for s in SOURCES if SOURCES[s].kind not in ("bridge", "bridge_ivy", "yam", "bimanual", "view")])
    ap.add_argument("--raw", help="default $OPI_DATA/raw/v2")
    ap.add_argument("--out", help="default $OPI_DATA/datasets/v2")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--shards", help="e.g. 0-9; default all")
    ap.add_argument("--max-episodes", type=int, help="for tests: the first N episodes of each set")
    ap.add_argument("--no-finalize", action="store_true")
    ap.add_argument("--nice", type=int, default=19, help="raise this process's niceness to this value")
    ap.add_argument("--task-map", help="droid_fail: CSV (episode_index,task) or JSON of instructions for episodes without one")
    ap.add_argument("--keep-unlabelled", action="store_true",
                    help="droid_fail: also pack failures with no instruction (empty text; tests only)")
    args = ap.parse_args()
    try:
        os.nice(max(0, args.nice - os.nice(0)))
    except OSError:
        pass
    src = SOURCES[args.source]
    raw = Path(args.raw).expanduser() if args.raw else data_root() / "raw" / "v2"
    out = (Path(args.out).expanduser() if args.out else data_root() / "datasets" / "v2") / src.name
    plan = make_plan(src, raw, out, args.max_episodes, load_task_map(args.task_map), args.keep_unlabelled)
    print(f"{src.name}: {plan['episodes']} episodes in {len(plan['shards'])} shards", flush=True)
    for k in parse_ranges(args.shards, len(plan["shards"])):
        pack_shard(src, out, k, plan["shards"][k], args.workers)
    if not args.no_finalize and not args.shards:
        finalize(src, out, plan)


if __name__ == "__main__":
    main()
