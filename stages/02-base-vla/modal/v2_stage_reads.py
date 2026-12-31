"""The bytes a short run will read, taken off a network volume beforehand, so that the GPUs do not wait for it.

A v2 training sample needs about ten small reads (the current, past and target frames, the wrist view), and one read of a
network volume takes tens of milliseconds, against a fraction of one on the local disk of a training machine. The draws of
a run are known in advance: they follow from the seed. So a CPU machine lists every read of the first steps and packs
those bytes in one file, and the GPU machine writes them to sparse copies of the store files on its local disk: files of
the full size with only those bytes in them. The loader's code does not change and does the same work as on a machine
that holds the stores. A read that was not listed gives zeros, which are not a JPEG, so it stops the run.

  python v2_stage_reads.py pack --out <folder> --steps 260 -- <train.py arguments>     # with OPI_V2_MIX_CACHE set
  python v2_stage_reads.py pack --out <folder> --steps 260 --run-steps 750000 -- ...   # the first 260 steps of a run of 750,000

--run-steps is train.py's --steps, from which the cool-down starts (its last 12%). Without it the run is as long as the pack, --steps.
  python v2_stage_reads.py plant --pack <folder> --root <data root of links> --disk <local folder>

A long run reads too much for one machine (4,000 steps: about 160 GB in millions of spans). `list` writes the reads down in
--parts parts, each with its own files; `copy --part k`, on a machine each, makes part k a pack of its own under
<out>/part-<k>; `plant` puts one pack or all the parts in place.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GAP = 1 << 16                     # reads of one file closer than this become one


# ---------- which bytes ----------
def record():
    """Patch the four readers so that they note (file, offset, size) and give blank pictures. Returns the list."""
    import latents
    import loader
    import imagetext_loader
    import v2_frames
    got, blank = [], np.zeros((256, 256, 3), np.uint8)

    def patch(cls, path):
        def image(self, k, offset, size):
            got.append((str(path(self, k)), int(offset), int(size)))
            return blank
        cls.image = image
    patch(v2_frames.ShardStore, lambda s, k: Path(s.folder) / f"shard-{k:04d}.tar")
    patch(loader.FrameStore, lambda s, k: s.paths.chunk_tar(k))

    def text(self, i):
        got.append((str(Path(self.reader.root) / self.tar_names[self.tar_code[i]]), int(self.offset[i]), int(self.size[i])))
        return blank
    imagetext_loader.ImageTextRecords.image = text
    nbytes, heads = int(np.prod(latents.LATENT_SHAPE)) * 2, {}

    def frames(self, ep, js):
        i = self._pos[int(ep)]
        k, js = int(self.ep_shard[i]), np.asarray(js, np.int64)
        p = latents.shard_npy(self.paths, k)
        if k not in heads:
            heads[k] = np.load(p, mmap_mode="r").offset
        got.append((str(p), 0, int(heads[k])))
        got.extend((str(p), int(heads[k] + (self.ep_row[i] + j) * nbytes), nbytes) for j in js)
        return np.random.default_rng(0).standard_normal((len(js), *latents.LATENT_SHAPE)).astype(np.float16)
    latents.LatentCache.frames = frames
    return got


def _job(args):
    """Every read of these draws of one stream."""
    name, part = args
    src, got = _job.streams[name], _job.got
    got.clear()
    for i, k in part:
        src[i] if name == "text" else src.get(i, k)
    out = sorted(set(got))
    got.clear()
    return out


def text_draws(recs, a, steps, ahead=0) -> list:
    """The image-text draws of the first `steps` steps, in train.py's order: only every --text-every-th step takes a
    batch. ahead: batches more, since the workers read past the last one used."""
    import train as T
    text = T.Numbered(T.ResumableWeighted(T.mix_weights(recs, T.DQ.text_mix(a)), a.seed, 0), 0)
    return list(islice(iter(text), (T.text_steps(steps, a.text_every) + ahead) * a.text_batch))


def validation_draws(a, vsrc) -> tuple[list, list]:
    """(the ordinary validation's samples, the others a validation reads): the fixed frames (fixed_val.py) and the video
    checks per source, chosen as train.py chooses them."""
    import fixed_val as FV
    import train as T
    import v2 as W
    val, more = T.fixed_subset(len(vsrc), a.val_samples, a.seed + 2), []
    if a.val_fixed_every and hasattr(vsrc, "locate"):
        doc = FV.load(a.val_index) if a.val_index else FV.build(vsrc, FV.parse_sizes(a.val_fixed), 45.0, val if a.val_samples > 0 else ())
        fixed = FV.resolve(vsrc, doc)
        drawn = fixed.pop("mix")
        val = drawn.tolist() if len(drawn) else val
        more += [i for v in fixed.values() for i in v.tolist()]
    if a.video:
        more += [i for b in W.source_batches(vsrc, a.val_video_samples, a.val_batch, a.seed + 4) for i in b]
    return [int(i) for i in val], more


def reads(argv, steps) -> set:
    """argv: train.py's arguments, with the run's own --steps in them; steps: how many of its first steps to list."""
    sys.path.insert(0, str(HERE.parent))
    import fast_refit
    import train as T
    import v2 as W
    import v2_frames as VF
    from latents import LatentCache
    a = T.parse_args(argv)
    a.steps = a.steps or steps
    paths = T.Paths(a.data_root)
    cache, aug = LatentCache(paths=paths), T.SA.make_aug(a.seed, a.crop_scale, a.crop_ratio)       # as train.py (crop, and the jitter its variable asks for)
    fast = fast_refit.MultiFast(a.fast_dir)
    src, vsrc = (W.make_source(a, s, T.BridgeFrames, fast, None, g, cache) for s, g in (("train", aug), ("val", None)))
    src = T.DQ.training_mix(a, src)                    # --so100-owner-power, --mix-shares: other draws, as train.py
    recs = T.text_records(a, paths.root)
    got = record()
    VF.V2Source._codes = lambda self, *x: None         # only the reads matter
    aug.__class__.__call__ = lambda self, x, draw: x
    T.latent_stats(cache, a.latent_stats_frames, a.seed)
    val, more = validation_draws(a, vsrc)
    for i in {int(i) for i in [*val[:: max(1, len(val) // 32)][:32], *val[:512]]}:
        vsrc.get(i)
    if a.val_every:                                    # every validation reads the same samples, records and questions
        import gate as G
        for i in dict.fromkeys([*val, *more]):
            vsrc.get(i)
        it_root = T.Paths(a.imagetext_root or a.data_root).root
        held = T.ImageTextRecords("heldout", root=it_root, d7_glob=None)
        for i in T.fixed_subset(len(held), min(a.val_samples, len(held)), a.seed + 3):
            held.image(int(i))
        for sources, tasks, limit in ((["vqav2"], None, a.gate_vqa), (["bridge"], ["box"], a.gate_box)) if a.gate_every else ():
            held, qs = G.heldout_questions(it_root, sources, tasks=tasks, limit=limit, seed=0)
            for i in {q[0] for q in qs}:
                held.image(i)
    for name, s in zip(src.names, src.sets):           # the start-up check of the latent statistics
        if getattr(s, "video", "") == "frames":
            for i in np.random.default_rng((a.seed, 404, len(name))).integers(0, len(s), min(a.latent_check_frames, len(s))):
                s.get(int(i))
    everything = set(got)
    cool_at = T.cooldown_start(a)
    cool_at = steps if cool_at is None else min(cool_at, steps)
    n = lambda k: k * a.batch
    order = lambda s, at, to: list(islice(iter(W.PairedNumbered(range(len(s)), a.seed, s.partner, n(at))), n(to - at)))
    ahead = 24                                         # the workers of a stream read some steps past its last one
    jobs, streams = [], dict(main=src, text=recs)
    parts = lambda name, draws: [(name, draws[k:k + 256]) for k in range(0, len(draws), 256)]
    jobs += parts("main", order(src, 0, cool_at + ahead))
    if cool_at < steps:
        streams["cool"] = src.cooldown()
        jobs += parts("cool", order(streams["cool"], cool_at, steps + ahead))
    jobs += parts("text", text_draws(recs, a, steps, ahead))
    _job.streams, _job.got = streams, got
    print(f"PACK {len(jobs) * 256:,} draws to list", flush=True)
    import multiprocessing as mp
    with ProcessPoolExecutor(min(32, os.cpu_count()), mp_context=mp.get_context("fork")) as pool:
        for r in pool.map(_job, jobs, chunksize=4):
            everything.update(r)
    return everything


# ---------- the pack ----------
def pack(out: Path, everything, root: Path, threads: int):
    """data.bin and index.json/npz: every read's bytes, in the order of (file, offset)."""
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted(everything)
    names = sorted({r[0] for r in rows})
    fid = {n: k for k, n in enumerate(names)}
    f = np.array([fid[r[0]] for r in rows], np.int32)
    off, size = np.array([r[1] for r in rows], np.int64), np.array([r[2] for r in rows], np.int64)
    at = np.r_[0, np.cumsum(size)]
    new = np.r_[True, (f[1:] != f[:-1]) | (off[1:] > off[:-1] + size[:-1] + GAP)]
    first = np.r_[np.flatnonzero(new), len(rows)]
    print(f"PACK {len(rows):,} reads of {len(names)} files, {at[-1] / 1e9:.1f} GB, in {len(first) - 1:,} spans", flush=True)
    fds = [os.open(n, os.O_RDONLY) for n in names]
    tmp = Path("/tmp/data.bin")
    dst = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC)

    def copy(k):
        a, b = first[k], first[k + 1]
        lo, hi = int(off[a]), int((off[a:b] + size[a:b]).max())
        data = os.pread(fds[f[a]], hi - lo, lo)
        assert len(data) == hi - lo, names[f[a]]
        for i in range(a, b):
            os.pwrite(dst, data[off[i] - lo: off[i] - lo + size[i]], int(at[i]))
    t0 = time.time()
    with ThreadPoolExecutor(threads) as pool:
        for n, _ in enumerate(pool.map(copy, range(len(first) - 1), chunksize=16)):
            if n % 20000 == 0:
                print(f"PACK {n:,} spans after {time.time() - t0:.0f} s", flush=True)
    os.close(dst)
    np.savez(out / "index.npz", f=f, off=off, size=size)
    (out / "files.json").write_text(json.dumps([[str(Path(n).relative_to(root)), os.stat(n).st_size] for n in names]))
    import shutil
    shutil.copy(tmp, out / "data.bin")
    print(f"PACK done in {time.time() - t0:.0f} s", flush=True)


def split(everything, parts: int) -> list:
    """The reads in `parts` lists with about as many reads each, every file whole in one of them."""
    by = {}
    for r in everything:
        by.setdefault(r[0], []).append(r)
    out = [[] for _ in range(parts)]
    for n in sorted(by, key=lambda n: (-len(by[n]), n)):
        min(out, key=len).extend(by[n])
    return [x for x in out if x]


def write_lists(out: Path, everything, parts: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    lists = split(everything, parts)
    for k, rows in enumerate(lists):
        names = sorted({r[0] for r in rows})
        fid = {n: i for i, n in enumerate(names)}
        np.savez(out / f"list-{k:03d}.npz", names=np.array(names), f=np.array([fid[r[0]] for r in rows], np.int32),
                 off=np.array([r[1] for r in rows], np.int64), size=np.array([r[2] for r in rows], np.int64))
    print(f"PACK {len(everything):,} reads, {sum(r[2] for r in everything) / 1e9:.1f} GB, in {len(lists)} parts", flush=True)
    return len(lists)


def read_list(f: Path) -> list:
    z = np.load(f)
    names = z["names"].tolist()
    return [(names[i], o, s) for i, o, s in zip(z["f"].tolist(), z["off"].tolist(), z["size"].tolist())]


# ---------- the local copies ----------
def own(folder: Path, root: Path):
    """Make every folder from root down to `folder` a real one: a link becomes a folder of links to its entries."""
    for p in [*reversed([q for q in folder.parents if q != root and root in q.parents]), folder]:
        if p.is_symlink():
            src = Path(os.path.realpath(p))
            p.unlink()
            p.mkdir()
            for x in src.iterdir():
                (p / x.name).symlink_to(x)


def _plant(args):
    data, dst, off, size, at, mtime = args
    s, d = os.open(data, os.O_RDONLY), os.open(dst, os.O_WRONLY)
    k = 0
    while k < len(off):                     # 64 MB of the pack at a time
        e = max(k + 1, int(np.searchsorted(at, at[k] + (1 << 26))))
        buf = memoryview(os.pread(s, int(at[min(e, len(off)) - 1] + size[min(e, len(off)) - 1] - at[k]), int(at[k])))
        for i in range(k, min(e, len(off))):
            os.pwrite(d, buf[at[i] - at[k]: at[i] - at[k] + size[i]], int(off[i]))
        k = e
    os.close(s)
    os.close(d)
    os.utime(dst, ns=(mtime, mtime))        # the mix cache's name holds the wrist shards' times (mix_cache.py)
    return int(size.sum())


def plant(folder: Path, root: Path, disk: Path, workers: int = 32):
    """The pack in `folder`, or every part-* pack in it."""
    t0 = time.time()
    parts = sorted(folder.glob("part-*")) or [folder]
    jobs = [j for p in parts for j in plant_jobs(p, root, disk)]
    jobs.sort(key=lambda j: -len(j[2]))
    with ProcessPoolExecutor(workers) as pool:
        done = sum(pool.map(_plant, jobs))
    print(f"PLANT {done / 1e9:.1f} GB into {len(jobs)} files from {len(parts)} packs in {time.time() - t0:.0f} s", flush=True)


def plant_jobs(folder: Path, root: Path, disk: Path) -> list:
    """Empty local files in place of the store files' links, and what _plant has to write into each."""
    files = json.loads((folder / "files.json").read_text())
    z = np.load(folder / "index.npz")
    f, off, size = z["f"], z["off"], z["size"]
    at = np.r_[0, np.cumsum(size)]
    cut = np.searchsorted(f, np.arange(len(files) + 1))
    jobs = []
    for k, (rel, total) in enumerate(files):
        here = root / rel
        own(here.parent, root)
        mtime = here.stat().st_mtime_ns
        dst = disk / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as g:
            g.truncate(total)
        here.unlink()
        here.symlink_to(dst)
        a, b = cut[k], cut[k + 1]
        jobs.append((str(folder / "data.bin"), str(dst), off[a:b], size[a:b], at[a:b], mtime))
    return jobs


def main():
    cut = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pack", "plant", "list", "copy"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steps", type=int, default=260, help="the first steps of the run to list")
    ap.add_argument("--run-steps", type=int, default=None, help="the run's own --steps, if it is longer (default: --steps)")
    ap.add_argument("--threads", type=int, default=512)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--disk", type=Path)
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(sys.argv[1:cut])
    if a.what == "plant":
        return plant(a.pack, a.root, a.disk, a.workers)
    if a.what == "copy":
        return pack(a.out / f"part-{a.part:03d}", read_list(a.out / f"list-{a.part:03d}.npz"), a.root, a.threads)
    import torch
    torch.set_num_threads(1)
    if (a.run_steps or a.steps) < a.steps:
        ap.error(f"--run-steps {a.run_steps} is less than --steps {a.steps}")
    got = reads([*sys.argv[cut + 1:], "--steps", str(a.run_steps or a.steps)], a.steps)
    if a.what == "list":
        return write_lists(a.out, got, a.parts)
    pack(a.out, got, Path(sys.argv[sys.argv.index("--data-root") + 1]), a.threads)


if __name__ == "__main__":
    main()
