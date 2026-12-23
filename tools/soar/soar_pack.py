# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""Pack the episodes soar_select.py chose into a v2 frame store, datasets/v2/soar, with branch v2's own packer.

The shards, tables and checks are pack_v2.py's (stages/06-v2-data); only two steps are ours: the list of episodes
(select.parquet) and reading one episode out of the zip. State and action are relabelled as Bridge's
(convert.bridge_relabel), as SOAR's robot, rate and camera are Bridge's. meta/episodes.parquet gains match_group
(robot + scene), policy and soar_folder; meta/info.json gains value_only (soar_v2.patch reads it). There is no wrist
camera, so the store has no wrist sidecar and every sample has has_wrist False.

  soar_pack.py --v2 <a checkout of branch v2> --raw <raw>/soar --out $OPI_DATA/datasets/v2 [--workers 3]
Resumable shard by shard. Then stats_v2.py's borrowed Bridge statistics are written too, when they exist.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def use_v2(v2: str | Path):
    """Put branch v2's data code on the path, with `soar` registered; returns pack_v2."""
    v2 = Path(v2).expanduser().resolve()
    for p in (HERE, v2 / "stages" / "00-set-the-table" / "data", v2 / "stages" / "06-v2-data"):
        sys.path.insert(0, str(p))
    os.environ["SOAR_V2_CODE"] = str(v2)
    import soar_source
    soar_source.register()
    import pack_v2
    return pack_v2


def read_member(zip_path: str, header_offset: int, compress_size: int, compress_type: int) -> bytes:
    """One file of the zip by its place, without reading the zip's directory of 347,703 entries."""
    with open(zip_path, "rb") as f:
        f.seek(header_offset)
        h = f.read(30)
        if h[:4] != b"PK\x03\x04":
            raise ValueError("not a zip entry")
        n, e = struct.unpack("<HH", h[26:30])
        f.seek(n + e, 1)
        b = f.read(compress_size)
    return zlib.decompress(b, -15) if compress_type == 8 else b


def pack_episode(job):
    """In a worker: decode one episode's video to JPEG frames, state and action as Bridge's."""
    _, u = job
    if "pack_v2" not in sys.modules:                  # a spawned worker (macOS)
        use_v2(os.environ["SOAR_V2_CODE"])
    import av
    import convert
    import pack_v2
    try:
        data = read_member(u["root"], u["header_offset"], u["compress_size"], u["compress_type"])
        with av.open(io.BytesIO(data)) as c:
            imgs = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        m = np.load(Path(u["root"]).parent / "motion.npy", mmap_mode="r")[u["first_row"]:u["first_row"] + u["length"]]
        if len(imgs) != u["length"]:
            raise ValueError(f"{len(imgs)} frames for {u['length']} steps")
        if imgs[0].shape != (256, 256, 3):
            raise ValueError(f"frames of {imgs[0].shape}")
        state, action = convert.bridge_relabel(m[:, :7], m[:, 7:])
    except Exception as e:                            # noqa: BLE001
        return dict(episode=u["episode"], error=f"{type(e).__name__}: {str(e)[:200]}")
    jpegs, std = pack_v2.encode_frames(imgs)
    return dict(episode=u["episode"], frames=np.arange(len(state)), state=state, action=action, jpegs=jpegs, std=std,
                short=0)


def units(raw: Path, max_episodes: int | None) -> list[dict]:
    """The chosen episodes in a fixed, shuffled order (so every shard holds every scene and both outcomes)."""
    from common import normalise_instruction
    t = pq.read_table(raw / "select.parquet").to_pylist()
    order = np.random.default_rng(20261224).permutation(len(t))
    out = []
    for i in order[:max_episodes]:
        r = t[int(i)]
        out.append(dict(set="", root=str(raw / "soar.zip"), robot="widowx", camera="image_0", src_episode=r["index"],
                        length=r["steps"], fps=5, step=1, instructions=[normalise_instruction(r["instruction"])],
                        success=r["success"], first_row=r["first_row"], header_offset=r["header_offset"],
                        compress_size=r["compress_size"], compress_type=r["compress_type"],
                        match_group=r["match_group"], policy=r["policy"], soar_folder=r["folder"]))
    return out


def add_columns(store: Path, plan: dict):
    """match_group, policy and soar_folder into meta/episodes.parquet; the pair counts into meta/info.json."""
    extra = {u["episode"]: u for s in plan["shards"] for u in s}
    p = store / "meta" / "episodes.parquet"
    t = pq.read_table(p)
    eps = t["episode"].to_pylist()
    for c in ("match_group", "policy", "soar_folder"):
        t = t.append_column(c, pa.array([extra[e][c] for e in eps]))
    tmp = p.with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, p)
    info = json.load(open(store / "meta" / "info.json"))
    ok = t["success"].to_pylist()
    info.update(value_only=True, successes=sum(ok), match_groups=len(set(t["match_group"].to_pylist())), wrist=False,
                labels="SOAR's own VLM judge; its successes kept only if the robot held something and let go "
                       "(tools/soar/soar_select.py)")
    json.dump(info, open(store / "meta" / "info.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v2", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", help="where v1's Bridge statistics are (default: two folders above --out)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-episodes", type=int)
    a = ap.parse_args()
    raw, out = Path(a.raw).expanduser(), Path(a.out).expanduser()
    P = use_v2(a.v2)
    if hasattr(os, "nice"):
        os.nice(max(0, 19 - os.nice(0)))
    if not (raw / "motion.npy").exists():             # one flat array the workers can map: state, then action
        m = np.load(raw / "motion.npz")
        np.save(raw / "motion.tmp.npy", np.concatenate([m["state"], m["action"]], 1))
        os.replace(raw / "motion.tmp.npy", raw / "motion.npy")
    P.list_units = lambda src, _raw, n, *_: P._finish_units(src, units(raw, n))
    me = sys.modules.setdefault("soar_pack", sys.modules[__name__])     # so workers find pack_episode by name
    pack_episode.__module__ = "soar_pack"
    P.pack_episode = me.pack_episode
    src = P.SOURCES["soar"]
    store = out / "soar"
    plan = P.make_plan(src, raw, store, a.max_episodes)
    print(f"soar: {plan['episodes']} episodes in {len(plan['shards'])} shards", flush=True)
    for k, us in enumerate(plan["shards"]):
        P.pack_shard(src, store, k, us, a.workers)
    P.finalize(src, store, plan)
    add_columns(store, plan)
    import stats_v2
    b = stats_v2.borrowed(store, out, Path(a.data_root).expanduser() if a.data_root else None)
    if b is None:
        print("soar: no Bridge statistics here; stats.json not written", flush=True)
    else:
        P.atomic_write_json(store / "meta" / "stats.json", b)
        print(f"soar: Bridge's statistics; share of numbers inside their range {b['inside_share']}", flush=True)


if __name__ == "__main__":
    main()
