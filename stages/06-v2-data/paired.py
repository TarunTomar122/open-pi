# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "huggingface_hub==2.8.0"]
# ///
"""Policy rollouts in win and failure pairs, for the value expert only: which rollouts, how they are paired,
and how one is packed. paired_modal.py runs the packing on CPU containers.

  robocolosseum_franka, robocolosseum_yam   RoboColosseum 25K's open track (Apache-2.0): two policies run the
                                            same prompt from the same start and a person scores both
  roboarena_paired                          RoboArena's wins (binary_success 1) and as many of its failures (MIT);
                                            it replaces roboarena_fail

Which rollouts:
  - RoboColosseum: only open-weight robot policies (model_kind "vla"), never a trial driven by a commercial
    language model.
  - No failure scored above MAX_PARTIAL: in Ivy's check of RoboArena, 10 of the 21 failures scored above 0.75
    looked done, against 34 of 279 below it (docs/pilots/2026-12-24-ivy-labels.md).
  - The 44 RoboArena failures whose video shows the task done (roboarena_done.csv) are never picked.
  - Nothing under MIN_SECONDS, no empty instruction, none with an "@", no comparison whose note is only "test".

Pairing, one failure for one win, each used once, by the closest tie there is (pair_by in episodes.parquet):
  same_policy    the same policy on the same task in the same scene
  start          the other policy's run in the same comparison or session: same start, same words
  scene_task     another run of the same task in the same scene
  scene_policy   the same policy in the same scene on another task
Policies differ in how often they win, so "which policy is this" is a shortcut to the outcome that only the
first and the last tie close; plan prints how much it tells (shortcuts). Wins left without a failure are
dropped, so a store is exactly half and half, in all and within every match_group (the win's scene). Both
halves of a pair go to the same split.
RoboColosseum's scene is the evaluator's label. RoboArena states none; the lab and the day stand in for it.

Personal data: evaluator ids, notes, site names, scene labels and timestamps are read to choose and pair, and
never written: a scene becomes a number. RoboArena's metadata is only ever held in memory (roboarena.py, R1).

  modal run stages/06-v2-data/paired_modal.py::index --work <folder>            # RoboArena's stripped index
  uv run stages/06-v2-data/paired.py plan --source <name> --work <folder>       # <folder>/<name>.plan.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import convert  # noqa: E402
from common import normalise_instruction  # noqa: E402
from sources import IMAGE_SIZE, SOURCES  # noqa: E402

MAX_PARTIAL = 0.75
MIN_SECONDS = 4.0
PAIR_BY = ("same_policy", "start", "scene_task", "scene_policy")
DONE = HERE / "roboarena_done.csv"
# RoboArena sessions whose main camera shows no robot and no task (a blurred cloth, the ceiling, the chairs), found
# with view_motion and looked at. Their pairs leave the finished store.
BLIND = {"2362b3c9-60d0-481b-9bc8-8ac7f0c109e6", "bd973959-ea32-4353-a475-dbae99bace95", "e4f4e6ca-6f0a-44c3-9de4-9a9173372bb3",
         "0a25f1d8-f70c-4665-a1d2-9ef150eaf466", "abf5d28a-ab1f-411a-9d7f-9311319b1478"}
FOLDER = {"robocolosseum_franka": "open-track/franka", "robocolosseum_yam": "open-track/bimanual-yam"}
WRIST_KEYS = {"robocolosseum_franka": ("observation.images.head_image",),
              "robocolosseum_yam": ("observation.images.left_image", "observation.images.right_image")}


# ---------- pairing ----------
def pair(rows: list[dict]) -> list[tuple[dict, dict, str]]:
    """[(win, failure, how)]. rows: success, policy, length, id (any stable text), start, scene, task. In each
    tier a win takes, among the free failures with its key, one of its own policy first, then the one
    nearest in length."""
    keys = {"same_policy": lambda r: (r["scene"], r["task"], r["policy"]), "start": lambda r: r["start"],
            "scene_task": lambda r: (r["scene"], r["task"]), "scene_policy": lambda r: (r["scene"], r["policy"])}
    order = lambda r: zlib.crc32(r["id"].encode())
    wins = sorted((r for r in rows if r["success"]), key=order)
    fails = sorted((r for r in rows if not r["success"]), key=order)
    used, out = set(), []
    for how in PAIR_BY:
        key, free = keys[how], {}
        for f in fails:
            if f["id"] not in used:
                free.setdefault(key(f), []).append(f)
        left = []
        for w in wins:
            have = free.get(key(w))
            if not have:
                left.append(w)
                continue
            f = min(have, key=lambda f: (f["policy"] != w["policy"], abs(f["length"] - w["length"]), order(f)))
            have.remove(f)
            used.add(f["id"])
            out.append((w, f, how))
        wins = left
    return out


def usable(r: dict, fps: float) -> str:
    """"" for a rollout to choose from, or why it is left out."""
    if not r["task"]:
        return "no_instruction"
    if "@" in r["task"]:
        return "at_sign"
    if r["length"] < MIN_SECONDS * fps:
        return "short"
    if not r["success"] and r["partial"] > MAX_PARTIAL:
        return "nearly_done"
    return ""


def auroc(score, label) -> float:
    s, y = np.asarray(score, float), np.asarray(label, bool)
    order = np.argsort(s, kind="stable")
    rank = np.empty(len(s))
    rank[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                            # ties share their mean rank
        rank[s == v] = rank[s == v].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def tells(keys, label) -> float:
    """How well a fact (the policy, the scene) alone tells the outcome: AUROC of the win rate of its value.
    0.5 is chance; the value expert has to beat it."""
    n, w = Counter(keys), Counter(k for k, y in zip(keys, label) if y)
    return auroc([w[k] / n[k] for k in keys], label)


def report(rows, left_out, pairs) -> dict:
    flat = [(r, r["success"]) for w, f, _ in pairs for r in (w, f)]
    y = [s for _, s in flat]
    return dict(candidates=len(rows), left_out=dict(sorted(left_out.items())), wins=sum(r["success"] for r in rows),
                failures=sum(not r["success"] for r in rows), pairs=len(pairs), pair_by=dict(Counter(h for *_, h in pairs)),
                scenes=len({r["scene"] for r, _ in flat}), tasks=len({r["task"] for r, _ in flat}),
                policies={p: [sum(1 for r, s in flat if r["policy"] == p and s), sum(1 for r, s in flat if r["policy"] == p and not s)]
                          for p in sorted({r["policy"] for r, _ in flat})},
                shortcuts=dict(policy=round(tells([r["policy"] for r, _ in flat], y), 3),
                               scene=round(tells([r["scene"] for r, _ in flat], y), 3),
                               length=round(auroc([-r["length"] for r, _ in flat], y), 3)))


# ---------- RoboColosseum ----------
def scene_label(site, scene) -> str:
    return f"{site or ''}|" + re.sub(r"[\W_]+", " ", str(scene or "").lower()).strip()


def robocolosseum_rows(table: pa.Table, fps: float) -> tuple[list[dict], Counter]:
    """The trials to choose from, out of the open track's result table."""
    rows, out = [], Counter()
    for r in table.to_pylist():
        if r["model_kind"] != "vla":
            out["language_model"] += 1
            continue
        x = dict(id=str(r["episode_index"]), src_episode=int(r["episode_index"]), success=bool(r["success"]),
                 partial=float(r["partial_success"] or 0), policy=r["policy"], length=int(r["frames"]),
                 start=r["comparison_id"], scene=scene_label(r["site"], r["scene"]), task=normalise_instruction(r["instruction"] or ""))
        why = "test" if str(r["evaluator_note"] or "").strip().lower() in ("test", "testing") else usable(x, fps)
        if why:
            out[why] += 1
        else:
            rows.append(x)
    return rows, out


def lerobot_files(root: Path, cams) -> dict[int, dict]:
    """{episode: length, data file, videos {camera: (file, start time)}} of a LeRobot v3.0 folder, by its
    episode tables; paths relative to root."""
    cols = ["episode_index", "length", "data/chunk_index", "data/file_index"]
    vid = {c: [f"videos/{c}/{x}" for x in ("chunk_index", "file_index", "from_timestamp")] for c in cams}
    t = pa.concat_tables([pq.read_table(f, columns=cols + sum(vid.values(), [])) for f in sorted(root.glob("meta/episodes/*/*.parquet"))])
    return {int(r["episode_index"]): dict(
        length=int(r["length"]), data=f"data/chunk-{r[cols[2]]:03d}/file-{r[cols[3]]:03d}.parquet",
        videos={c: (f"videos/{c}/chunk-{r[a]:03d}/file-{r[b]:03d}.mp4", float(r[s])) for c, (a, b, s) in vid.items()})
        for r in t.to_pylist()}


def plan_robocolosseum(source: str, work: Path) -> dict:
    from huggingface_hub import snapshot_download
    from sources import read_token
    src, folder = SOURCES[source], FOLDER[source]
    root = Path(snapshot_download(src.repo, repo_type="dataset", revision=src.revision, local_dir=work / "robocolosseum",
                                  allow_patterns=[f"{folder}/meta/*"], token=read_token())) / folder
    rows, left = robocolosseum_rows(pq.read_table(root / "meta" / "robocolosseum" / "episodes.parquet"), src.fps)
    files = lerobot_files(root, (src.camera,) + WRIST_KEYS[source])
    for r in rows:
        f = files[r["src_episode"]]
        if f["length"] != r["length"]:
            raise SystemExit(f"{source} episode {r['src_episode']}: {r['length']} frames in the results, {f['length']} in the data")
        r["files"] = dict(data=f"{folder}/{f['data']}", video=[f"{folder}/{f['videos'][src.camera][0]}", f["videos"][src.camera][1]],
                          wrist=[[f"{folder}/{f['videos'][c][0]}", f["videos"][c][1]] for c in WRIST_KEYS[source]])
    return make_plan(source, rows, left)


# ---------- RoboArena ----------
def day_of(path: str) -> str:
    """The day in a rollout's file name: ..._2025-10-17T08:48:05.1_... or ..._2025_04_29_10_46_23_..."""
    m = re.search(r"_(\d{4})([-_])(\d{2})\2(\d{2})[T_]\d", path)
    return "".join(m.group(1, 3, 4)) if m else ""


def index_roboarena(metas, files) -> list[dict]:
    """One stripped row per rollout (roboarena.strip_session), with its files and its scene, a number for the lab
    and the day. metas: (session, metadata.yaml as read) pairs, held in memory only (R1); files: every path of
    the release. The lab's name and the metadata's timestamps are not returned."""
    import roboarena as R
    runs: dict = {}
    for p in files:
        x = p.split("/")
        m = re.search(r"_(npz_file|video_left|video_right|video_wrist)\.(npz|mp4)$", x[-1])
        if len(x) == 4 and m:
            runs.setdefault((x[1], x[2].split("_", 1)[0]), {})[m.group(1)] = p
    scenes, out = {}, []
    for sid, meta in sorted(metas, key=lambda x: x[0]):
        s, place = R.strip_session(meta or {}), str((meta or {}).get("evaluation_location") or "").strip().lower()
        for label, pol in s["policies"].items():
            r = runs.get((sid, label), {})
            day = day_of(r.get("npz_file") or "")
            row = dict(session=sid, label=label, instruction=s["language_instruction"] or "", preference=s["preference"], **pol)
            if R.has_at(row):
                row["instruction"] = ""              # an address in the text: the rollout is then left out
            out.append(dict(row, scene=scenes.setdefault((place, day), len(scenes)) if day else None, **r))
    return out


def roboarena_rows(index: list[dict], done: set, fps: float) -> tuple[list[dict], Counter]:
    rows, out = [], Counter()
    for r in index:
        cam = next((c for c in ("video_left", "video_right") if r.get(c)), None)
        if r.get("binary_success") not in (0, 1) or not r.get("npz_file") or not cam or r.get("scene") is None:
            out["incomplete"] += 1
            continue
        if (r["session"], r["label"]) in done:
            out["done_by_ivy"] += 1
            continue
        # duration counts from 0: the NPZ holds one step more, and the packer checks it
        x = dict(id=f"{r['session']}/{r['label']}", src_episode=0, success=bool(r["binary_success"]),
                 partial=float(r["partial_success"] or 0), policy=r["policy_name"] or "", length=int(r["duration"] or 0) + 1,
                 start=r["session"], scene=r["scene"], task=normalise_instruction(r["instruction"] or ""), camera=cam,
                 extra=dict(session=r["session"], policy_label=r["label"]),
                 files=dict(npz=r["npz_file"], video=[r[cam], 0.0], wrist=[[r["video_wrist"], 0.0]] if r.get("video_wrist") else []))
        why = usable(x, fps)
        if why:
            out[why] += 1
        else:
            rows.append(x)
    return rows, out


def done_list() -> set:
    with open(DONE, newline="") as f:
        return {(r["session"], r["policy_label"]) for r in csv.DictReader(f)}


def plan_roboarena(source: str, work: Path) -> dict:
    index = [json.loads(x) for x in open(work / "roboarena_index.jsonl")]
    rows, left = roboarena_rows(index, done_list(), SOURCES[source].fps)
    return make_plan(source, rows, left)


# ---------- the plan ----------
def make_plan(source: str, rows: list[dict], left: Counter) -> dict:
    """pack_v2's plan.json: the episodes in the order of the source's files, so a shard needs few of its videos."""
    import pack_v2
    src, pairs = SOURCES[source], pair(rows)
    scene_no = {s: i for i, s in enumerate(sorted({w["scene"] for w, *_ in pairs}, key=str))}
    pairs.sort(key=lambda p: p[0]["id"])
    units = []
    for n, (w, f, how) in enumerate(pairs):
        for r in (w, f):
            units.append(dict(set="", root="", robot=src.embodiment, camera=r.get("camera", src.camera), length=r["length"],
                              src_episode=r["src_episode"], fps=src.fps, step=src.step, instructions=[r["task"]],
                              success=r["success"], **r["files"],
                              extra=dict(match_group=f"{source}/{scene_no[w['scene']]:03d}", pair=n, pair_by=how,
                                         policy=r["policy"], partial_success=r["partial"], **r.get("extra", {}))))
    if source == "roboarena_paired":                  # its rollouts have no number of their own
        for i, u in enumerate(units):
            u["src_episode"] = i
    units.sort(key=lambda u: u["src_episode"])
    pack_v2._finish_units(src, units)
    shards, cur, n = [], [], 0
    for i, u in enumerate(units):
        u["episode"] = i
        u["split"] = pack_v2.split_of(f"{source}/pair/{u['extra']['pair']}")       # a pair is never split
        cur.append(u)
        n += u["n_rows"]
        if n >= pack_v2.SHARD_FRAMES:
            shards.append(cur)
            cur, n = [], 0
    if cur:
        shards.append(cur)
    rep = report(rows, left, pairs)
    rep["hours"] = round(sum(u["length"] / u["fps"] for u in units) / 3600, 2)
    return dict(format=pack_v2.FORMAT, source=source, repo=src.repo, revision=src.revision, max_episodes=None,
                episodes=len(units), report=rep, shards=shards)


# ---------- one episode ----------
@lru_cache(maxsize=1)
def _table(path: str):
    want = ["episode_index", "frame_index", "observation.state", "observation.cartesian_position", "action"]
    return pq.read_table(path, columns=[c for c in want if c in pq.read_schema(path).names])


def numbers(source: str, u: dict) -> tuple[np.ndarray, np.ndarray]:
    """The episode's state and action rows. Franka: DROID's rule, the measured pose and its change, because the
    commands mean different things for different policies. YAM: the YAM stores' rule (convert.yam)."""
    if source == "roboarena_paired":
        import roboarena
        st = roboarena.steps_of(Path(u["root"]) / u["npz"])
        if len(st["cartesian"]) != u["length"]:
            raise ValueError(f"{len(st['cartesian'])} steps, the plan says {u['length']}")
        return convert.droid(st["cartesian"], st["gripper"], st["grip_cmd"], u["step"])
    from lerobot_io import column
    t = _table(f"{u['root']}/{u['data']}")
    t = t.filter(pc.equal(t["episode_index"], u["src_episode"])).sort_by("frame_index")
    if t["frame_index"].to_pylist() != list(range(u["length"])):
        raise ValueError(f"{len(t)} rows, the episode list says {u['length']}")
    S, A = column(t, "observation.state"), column(t, "action")
    if source == "robocolosseum_yam":
        return convert.yam(S, A, u["step"])
    return convert.droid(column(t, "observation.cartesian_position"), S[:, 7], np.clip(A[:, 7], 0, 1), u["step"])


def pictures(source: str, u: dict, video, frames) -> tuple[list[np.ndarray], int]:
    """(the grid frames at 256 x 256, 1 if the video is a little short)."""
    path, t0 = Path(u["root"]) / video[0], video[1]
    if source == "roboarena_paired":
        import roboarena
        imgs = roboarena.decode_index(path, u["length"], frames)
        return list(imgs), int(imgs.short)
    from lerobot_io import decode_range
    try:
        return decode_range(path, t0, u["length"], u["fps"], IMAGE_SIZE, keep=frames), 0
    except ValueError:                                # only the last grid frame may be missing
        imgs = decode_range(path, t0, u["length"], u["fps"], IMAGE_SIZE, keep=frames[:-1])
        return imgs + [imgs[-1]], 1


def pack_episode(job) -> dict:
    import pack_v2
    source, u = job
    try:
        state, action = numbers(source, u)
        frames = convert.grid(u["length"], u["step"])
        imgs, short = pictures(source, u, u["video"], frames)
    except Exception as e:                            # noqa: BLE001
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = pack_v2.encode_frames(imgs)
    return dict(episode=u["episode"], frames=frames, state=state, action=action, jpegs=jpegs, std=std, short=short)


def wrist_frames(u: dict, frames) -> tuple[dict, str]:
    """pack_wrist.wrist_frames for one of the plan's units with one wrist camera: ({native frame: picture}, why there are
    none). Two cameras are two pictures: wrist_episode."""
    if not u["wrist"]:
        return {}, "no wrist camera"
    if len(u["wrist"]) != 1:
        raise ValueError(f"{u['stats_key']} has {len(u['wrist'])} wrist cameras: pack them with wrist_pair.py")
    return dict(zip([int(f) for f in frames], pictures(u["stats_key"], u, u["wrist"][0], frames)[0])), ""


def wrist_episode(job):
    """wrist_pair.pack_shard's worker (robocolosseum_yam): each camera's frames, resized as the main ones."""
    import wrist_pair as WP
    name, u, rows, frames = job
    items, why = WP.each_side(u, rows, lambda i: pictures(name, u, u["wrist"][i], frames)[0])
    return u["episode"], items, [0, 0], why


# ---------- the finished store ----------
def check_store(store: Path) -> dict:
    """What the loader and the balance rely on: whole pairs, half and half in all and in every match_group, one
    split per pair, a value-only store in its own domain, and no personal field."""
    info = json.load(open(store / "meta" / "info.json"))
    t = pq.read_table(store / "meta" / "episodes.parquet")
    e = t.to_pylist()
    by: dict = {}
    group: dict = {}
    for r in e:
        by.setdefault(r["pair"], []).append(r)
        group.setdefault(r["match_group"], []).append(r["success"])
    assert all(sorted(r["success"] for r in p) == [False, True] and len({r["split"] for r in p}) == 1
               and len({r["match_group"] for r in p}) == 1 for p in by.values()), "a pair is not one win and one failure"
    assert all(sum(g) * 2 == len(g) for g in group.values()), "a match_group is not half and half"
    assert info["value_only"] and info["domain"] == SOURCES[info["source"]].domain and info["role"] == "value"
    bad = {c for c in t.column_names if re.search(r"evaluator|note|feedback|location|site|country|_at$", c)}
    assert not bad and "@" not in json.dumps(e) + json.dumps(info), f"personal fields: {bad}"
    if "session" in t.column_names:
        assert not {(r["session"], r["policy_label"]) for r in e} & done_list(), "a done rollout is in the store"
        assert not {r["session"] for r in e} & BLIND, "a session with a blind camera is in the store"
    return dict(pairs=len(by), groups=len(group), val=sum(r["split"] == "val" for r in e))


def view_motion(store: Path, k: int, n: int = 12) -> list[dict]:
    """How much the main and the wrist picture of each of shard k's episodes change: n frames spread over the
    episode as 32 x 32 grey, every cell's range over them, and of those the 95th percentile (0 to 255). A main
    view that stays still while the wrist's changes looks at the ceiling, or past the robot."""
    import io

    from PIL import Image

    def spread(folder, table, off, size):
        t = pq.read_table(store / table / f"shard-{k:04d}.parquet", columns=["episode", "row", off, size])
        t = t.filter(pc.greater(t[size], 0)).sort_by([("episode", "ascending"), ("row", "ascending")])
        ep, o, s = (t[c].to_numpy() for c in ("episode", off, size))
        out = {}
        with open(store / folder / f"shard-{k:04d}.tar", "rb") as f:
            for e in np.unique(ep):
                at, g = np.flatnonzero(ep == e), []
                for i in at[np.linspace(0, len(at) - 1, min(n, len(at))).round().astype(int)]:
                    f.seek(int(o[i]))
                    im = Image.open(io.BytesIO(f.read(int(s[i])))).convert("L").resize((32, 32), Image.Resampling.BOX)
                    g.append(np.asarray(im, np.float32))
                out[int(e)] = round(float(np.percentile(np.ptp(np.stack(g), 0), 95)), 1)
        return out
    main = spread("frames", "data", "jpeg_offset", "jpeg_size")
    import wrist_pair as WP
    folders = tuple(WP.DIRS.values()) if WP.ready(store, k) else ("wrist",)
    views = [spread(d, d, "wrist_offset", "wrist_size") for d in folders]      # two cameras: the one that moves more
    return [dict(episode=e, main=m, wrist=max((v[e] for v in views if e in v), default=None)) for e, m in main.items()]


def drop_halves(table: pa.Table) -> pa.Table:
    """Without the rollouts of BLIND sessions, and without the partner of any episode that is gone (these, or
    one that would not pack): a pair stays whole or leaves."""
    if "session" in table.column_names:
        table = table.filter(pa.array([s not in BLIND for s in table["session"].to_pylist()], pa.bool_()))
    n = Counter(table["pair"].to_pylist())
    return table.filter(pa.array([n[p] == 2 for p in table["pair"].to_pylist()], pa.bool_()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["plan"])
    ap.add_argument("--source", choices=[n for n, s in SOURCES.items() if s.kind == "paired"])
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    work = Path(a.work).expanduser()
    plan = (plan_roboarena if a.source == "roboarena_paired" else plan_robocolosseum)(a.source, work)
    (work / f"{a.source}.plan.json").write_text(json.dumps(plan))
    print(json.dumps(dict(source=a.source, episodes=plan["episodes"], shards=len(plan["shards"]), **plan["report"]), indent=1))


if __name__ == "__main__":
    main()
