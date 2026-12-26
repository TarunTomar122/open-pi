# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Pack bridge_ivy: Bridge's teleoperated episodes that have no instruction of their own, with the one Ivy
wrote (GPT 6.1 Sol; docs/pilots/2026-12-24-ivy-labels.md), as a v2 store (pack_v2.py's format).

Everything but the text is Bridge's: the JPEG bytes are copied out of v1's frame store
(datasets/bridge_jpeg, which holds every Bridge episode) without decoding, state and action are its rows
as BridgeFrames serves them (5 Hz, the padding number dropped, the action the next state minus this one),
and the statistics are v1's (stats_from "bridge_v1"). Bridge has no wrist view, and neither has this.

Which episodes: teleoperated, no instruction in Bridge, a non-empty Ivy instruction, and Bridge's own
`train` split (meta/episode_table.parquet). Episodes of `val` and of `test_env` (the held-out scenes:
robot_desk, tool_chest, realkitchen1) stay out, so there is a train split only. That is the only scene
rule the bridge source has (p5_splits.py). An episode keeps its Bridge number.

  OPI_DATA=... uv run stages/06-v2-data/bridge_ivy.py [--labels <bridge_instructions.json>] [--workers 3]
Labels: $OPI_DATA/derived/ivy/bridge/bridge_instructions.json by default. Run it again when there are more
labels: the store is built in a side folder, checked row by row against BridgeFrames on --check episodes,
and only then takes the old one's place. It carries over meta/latent_stats.json (the same camera and
scenes) and meta/frame_importance.parquet (new episodes have no scores and keep every row until
frame_importance.py runs again). Then: hf_backup.py sync --sets v2-bridge-ivy.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
import pack_v2 as P  # noqa: E402
import stats_v2  # noqa: E402
from common import CHUNK_SIZE, STATE_KEEP, Paths, atomic_write_json, normalise_instruction, write_parquet  # noqa: E402
from loader import FrameStore, fixed_list_to_numpy  # noqa: E402
from sources import SOURCES  # noqa: E402

NAME = "bridge_ivy"
CARRY = ("latent_stats.json", "frame_importance.parquet")
IVY_COLUMNS = ("ivy_completed", "ivy_confidence")


def list_units(labels: list[dict], table: list[dict]) -> tuple[list[dict], dict]:
    """(units for pack_v2, counts of what was left out). table: Bridge's episode table as rows."""
    src = SOURCES[NAME]
    by = {r["episode_index"]: r for r in table}
    units, left = [], {}
    for x in sorted(labels, key=lambda r: int(r["episode"])):
        ep = int(x["episode"])
        b = by.get(ep)
        text = normalise_instruction(x.get("ivy_instruction") or "")
        why = ("no instruction from Ivy" if not text else "not in Bridge's episode table" if b is None else
               "not teleoperated" if b["src"] != "bridge_teleop" else "has Bridge's own instruction" if b["has_instruction"]
               else None if b["split"] == "train" else f"Bridge's {b['split']} split")
        if why:
            left[why] = left.get(why, 0) + 1
            continue
        units.append(dict(episode=ep, set="", root="", robot=src.embodiment, camera=src.camera, src_episode=ep,
                          length=int(b["length"]), fps=5.0, step=1, instructions=[text], success=True))
    if len({u["episode"] for u in units}) != len(units):
        raise SystemExit("the labels name an episode twice")
    units = P._finish_units(src, units)
    for u in units:
        u["split"] = "train"                          # Bridge's split, not pack_v2's hash
    return units, left


@lru_cache(maxsize=1)
def _chunk(root: str, c: int):
    t = pq.read_table(Paths(root).chunk_table(c), columns=["episode_index", "frame_index", "observation.state", "action",
                                                           "jpeg_offset", "jpeg_size", "pixel_std"])
    return t.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])


@lru_cache(maxsize=1)
def _frames(root: str) -> FrameStore:
    return FrameStore(Paths(root))


def pack_episode(root: str, job):
    """pack_v2.pack_episode for one Bridge episode, out of v1's frame store."""
    _, u = job
    ep = u["src_episode"]
    try:
        t = _chunk(root, ep // CHUNK_SIZE)
        t = t.filter(pc.equal(t["episode_index"], ep))
        if len(t) != u["length"] or t["frame_index"].to_pylist() != list(range(len(t))):
            raise ValueError(f"{len(t)} rows in the frame store, {u['length']} in the episode table")
        state = fixed_list_to_numpy(t["observation.state"], 8).astype(np.float32)[:, STATE_KEEP]
        action = fixed_list_to_numpy(t["action"], 7).astype(np.float32)
        if not (np.isfinite(state).all() and np.isfinite(action).all()):
            raise ValueError("non-finite state or action")
        read = _frames(root).read
        jpegs = [read(ep // CHUNK_SIZE, o, n) for o, n in zip(t["jpeg_offset"].to_pylist(), t["jpeg_size"].to_pylist())]
    except Exception as e:
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    return dict(episode=u["episode"], frames=np.arange(len(t)), state=state, action=action, jpegs=jpegs,
                std=t["pixel_std"].to_pylist(), short=0)


def check(root: Path, store_root: Path, n: int, seed: int = 0) -> dict:
    """The new store against BridgeFrames on n random episodes: the same picture, normalised state and
    actions at every row; and no episode outside Bridge's unlabelled train split. Raises on a difference."""
    from load_options import LoadOptions
    from loader import BridgeFrames
    from v2_frames import V2Frames
    new = V2Frames(NAME, "train", root=store_root, options=LoadOptions())
    nm = new.norm_of[next(iter(new.ep_start))]
    ref = BridgeFrames("train", episodes="all", root=root, state_clip=nm.state_clip, action_clip=nm.action_clip,
                       action_scale=nm.action_scale)
    first = {int(e): i for i, e in zip(np.flatnonzero(ref.frame == 0).tolist(), ref.ep[ref.frame == 0])}
    eps = sorted(new.ep_start)
    wrong = [e for e in eps if e not in first or ref.episode_instruction[e]]
    if wrong:
        raise SystemExit(f"{len(wrong)} episodes are not in Bridge's unlabelled train split, e.g. {wrong[:5]}")
    rows = 0
    for e in np.random.default_rng(seed).permutation(eps)[:n].tolist():
        i, j = new.ep_start[e], first[e]
        L = new.ep_len[e]
        if L != int(ref.row_len[j]):
            raise SystemExit(f"episode {e}: {L} rows, Bridge has {int(ref.row_len[j])}")
        for r in range(L):
            a, b = new[i + r], ref[j + r]
            for k, tol in (("image", 0), ("state", 1e-5), ("actions", 1e-5), ("action_mask", 0)):
                if a[k].shape != b[k].shape or np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max() > tol:
                    raise SystemExit(f"episode {e} row {r}: {k} differs from Bridge's")
            rows += 1
    return dict(episodes=min(n, len(eps)), rows=rows)


def build(root: Path, labels: list[dict], store_root: Path | None = None, workers: int = 3, n_check: int = 20) -> dict:
    """Pack, borrow Bridge's statistics, check, and put the store in place. Returns its info.json."""
    src = SOURCES[NAME]
    store_root = store_root or root / "datasets" / "v2"
    final, side = store_root / NAME, store_root / f".{NAME}.new"
    units, left = list_units(labels, pq.read_table(Paths(root).store_meta / "episode_table.parquet").to_pylist())
    if not units:
        raise SystemExit("no episode to pack")
    print(f"{NAME}: {len(labels)} labels, {len(units)} episodes to pack; left out: "
          + (", ".join(f"{v} ({k})" for k, v in sorted(left.items())) or "none"), flush=True)
    if side.exists():
        shutil.rmtree(side)
    out = side / NAME
    shards, cur, n = [], [], 0
    for u in units:
        cur.append(u)
        n += u["n_rows"]
        if n >= P.SHARD_FRAMES:
            shards.append(cur)
            cur, n = [], 0
    if cur:
        shards.append(cur)
    plan = dict(format=P.FORMAT, source=NAME, repo=src.repo, revision=src.revision, max_episodes=None,
                episodes=len(units), left_out=left, shards=shards)
    atomic_write_json(out / "meta" / "plan.json", plan)
    for k, us in enumerate(shards):
        rep = P.pack_shard(src, out, k, us, workers, packer=partial(pack_episode, str(root)))
        if rep["bad_episodes"]:
            raise SystemExit(f"shard {k}: {len(rep['bad_episodes'])} bad episodes, e.g. {rep['bad_episodes'][:3]}")
    P.finalize(src, out, plan)
    # who wrote the text, and what the model said about it
    by = {int(x["episode"]): x for x in labels}
    t = pq.read_table(out / "meta" / "episodes.parquet")
    eps = t["episode"].to_pylist()
    t = t.append_column("label_source", pa.array(["ivy"] * len(t)))
    for c in IVY_COLUMNS:
        t = t.append_column(c, pa.array([by[e].get(c) for e in eps]))
    write_parquet(t, out / "meta" / "episodes.parquet")
    info = json.loads((out / "meta" / "info.json").read_text())
    info.update(labels="open-pi-ivy-labels on the Hub: bridge_instructions", label_model=sorted({str(x.get("model")) for x in labels}),
                labels_read=len(labels), left_out=left)
    atomic_write_json(out / "meta" / "info.json", info)
    st = stats_v2.borrowed(out, side, root)
    if st is None:
        raise SystemExit("v1's Bridge statistics (datasets/bridge_jpeg/meta/stats.json) are not here")
    atomic_write_json(out / "meta" / "stats.json", st)
    if n_check:
        c = check(root, side, n_check)
        print(f"{NAME}: {c['rows']} rows of {c['episodes']} episodes equal Bridge's; {100 * st['inside_share'][NAME]:.1f}% of "
              "normalised values inside -1..1", flush=True)
    for f in CARRY:
        if (final / "meta" / f).exists():
            shutil.copy2(final / "meta" / f, out / "meta" / f)
            print(f"{NAME}: {f} carried over from the store before", flush=True)
    old = store_root / f".{NAME}.old"
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.replace(final, old)
    os.replace(out, final)
    shutil.rmtree(side)
    if old.exists():
        shutil.rmtree(old)
    print(f"{NAME}: in place at {final}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", help="default $OPI_DATA")
    ap.add_argument("--labels", help="bridge_instructions.json (default: the copy under the data root)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--check", type=int, default=20, help="episodes compared with BridgeFrames")
    a = ap.parse_args()
    try:
        os.nice(max(0, 19 - os.nice(0)))
    except OSError:
        pass
    root = Paths(Path(a.data_root).expanduser() if a.data_root else None).root
    labels = Path(a.labels).expanduser() if a.labels else root / "derived/ivy/bridge/bridge_instructions.json"
    build(root, json.loads(labels.read_text()), workers=a.workers, n_check=a.check)


if __name__ == "__main__":
    main()
