# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "diffusers==0.43.0",
#   "huggingface_hub==2.8.0",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
# ]
#
# # Same torch as p7_text.py: on Linux from the PyTorch CUDA 12.6 index, on a Mac the plain wheel.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""P8: the Wan 2.1 latent cache for stage 3 (docs/data.md, step P8; docs/architecture.md, 7.2).

Stage 3 trains the action expert to also predict the Wan 2.1 VAE latents of frames j + 5 and
j + 10. This step encodes those frames once, so training never runs the VAE.

Which frames. The subset of architecture.md 7.2 and data.md P8: about 9,000 episodes of the
stage-2 training set (split "train", teleoperated, with an instruction) and 300 episodes of "val",
each taken whole, so every frame a sample can ask for (j + 5 and j + 10, clamped to the last
frame) is in the cache, and so is the current frame j for the "beats copying the current frame"
check. The episodes are spread evenly over tasks: within each split they are sorted by scene
group, then instruction, then a fixed hash, and every (N / n)-th one is taken from a fixed random
start. That gives each instruction and scene its share of the subset, rounding included, even
when most instructions have only a few episodes. About 316,000 frames and 10.4 GB [est].

How a frame is encoded. Each frame is read from the JPEG store (so the policy and the targets
see the same pixels), mapped from 0 ... 255 to -1 ... 1 and encoded alone as a one-frame clip
by the frozen VAE (Wan-AI/Wan2.1-T2V-1.3B-Diffusers, subfolder vae, pinned in common.REVISIONS).
We keep the mean of the latent distribution and normalise each of the 16 channels with the
VAE's own latents_mean and latents_std, (z - mean) / std, as LeRobot's FastWAM policy does.
One frame gives 16 x 32 x 32 numbers, stored as float16 (32,768 bytes).

Precision. The 11 GB cards have no bfloat16, so the VAE runs in float16 on a GPU (float32 on a
CPU). A batch with any infinite or missing number is encoded again in float32, and the report
counts how often that happened. --bench measures the float16 against the float32 encode first.

Output, in datasets/bridge_latents/:
  plan.parquet, plan.json   the chosen episodes, their shard, and the disk cost of other choices
  shards/shard-XXX.npy      [rows, 16, 32, 32] float16, memory-mappable (np.load(..., mmap_mode="r"))
  shards/shard-XXX.parquet  episode_index, frame_index, split of each row
  shards/shard-XXX.json     written last: it marks the shard as finished, with its statistics
  index.parquet             all rows: episode_index, frame_index, split, shard, row (from --merge)
  report.json               counts, channel statistics, speed, the decode check (from --merge)
and derived/checks/p8_latents.json with the checks, and derived/checks/p8_decode_sheet_N.png:
200 cached latents decoded back to pictures next to the original frames, for a person to look
at the gripper, the spoon and the carrot. latents.LatentCache reads the cache.

Run from the repo root:
  uv run stages/00-set-the-table/data/p8_latents.py --fetch            # once, with network: the VAE
  uv run stages/00-set-the-table/data/p8_latents.py --plan-only        # the subset and disk costs
  uv run stages/00-set-the-table/data/p8_latents.py --bench 1000       # float16 against float32
  uv run stages/00-set-the-table/data/p8_latents.py                    # every shard, then --merge
  uv run stages/00-set-the-table/data/p8_latents.py --task 2 --tasks 8 # shards 2, 10, 18, ...
  uv run stages/00-set-the-table/data/p8_latents.py --merge            # index, checks, decode sheet
  uv run stages/00-set-the-table/data/p8_latents.py --all-train --plan-only   # extend to every train episode

--all-train extends the cache to every stage-2 training episode, so that stage 3 puts the video loss
on every robot sample. The subset above stays as it is, shards 0 ... 72; the other training
episodes follow in episode order, 128 to a shard, from shard 73 on. The plan then holds both
(plan.json: all_train, subset_shards), and later runs pick the flag up from plan.json by themselves.
In a Slurm array job, --task and --tasks default to $SLURM_ARRAY_TASK_ID and $SLURM_ARRAY_TASK_COUNT,
and the merge runs as its own job afterwards. A finished shard is skipped, so a job can simply be
submitted again after a time limit or a failure.
A laptop test on a few episodes:
  uv run stages/00-set-the-table/data/p8_latents.py --train-episodes 30 --val-episodes 4 --only-present --partial
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import (CHUNK_SIZE, N_FRAMES, REVISIONS, Checks, Paths, atomic_copy, atomic_write_json, banner,
                    contact_sheet, n_cpus, scratch_dir, write_parquet)
from latents import LATENT_SHAPE, LatentCache, latents_dir, shard_npy

VAE_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
TRAIN_EPISODES = 9000
VAL_EPISODES = 300
SHARD_EPISODES = 128           # about 4,400 frames and 140 MB per shard
SEED = 0
N_DECODE = 200
BYTES_PER_FRAME = int(np.prod(LATENT_SHAPE)) * 2


# ---------- The plan: which episodes, in which shard ----------
def unit(key: str) -> float:
    """A fixed number in [0, 1) from a string, the same on every machine."""
    return int(hashlib.sha1(key.encode()).hexdigest()[:15], 16) / 16 ** 15


def systematic(n_items: int, n_take: int, start: float) -> np.ndarray:
    """Positions of every (N / n)-th item from a random start: exactly n_take of n_items."""
    if n_take >= n_items:
        return np.arange(n_items)
    k = np.floor(np.arange(n_items + 1) * n_take / n_items + start)
    return np.flatnonzero(k[1:] != k[:-1])


def stage2_episodes(paths: Paths, only_present: bool) -> pa.Table:
    """The stage-2 set of loader.BridgeFrames (teleoperated, with an instruction), train and val."""
    et = pq.read_table(paths.store_meta / "episode_table.parquet")
    mask = pc.and_(pc.and_(pc.equal(et["src"], "bridge_teleop"), et["has_instruction"]),
                   pc.is_in(et["split"], pa.array(["train", "val"])))
    et = et.filter(mask)
    if "scene_group" not in et.column_names:
        et = et.append_column("scene_group", pa.array([""] * len(et)))
    # Episode lengths from the frame store itself, the source the shards are read from.
    lengths = {}
    for c in sorted(set((et["episode_index"].to_numpy() // CHUNK_SIZE).tolist())):
        p = paths.chunk_table(c)
        if not p.exists():
            if only_present:
                continue
            raise FileNotFoundError(p)
        e = pq.read_table(p, columns=["episode_index"])["episode_index"].to_numpy()
        u, n = np.unique(e, return_counts=True)
        lengths.update(zip(u.tolist(), n.tolist()))
    eps = et["episode_index"].to_pylist()
    missing = [e for e in eps if e not in lengths]
    if missing and not only_present:
        raise ValueError(f"{len(missing)} stage-2 episodes have no frames in the store, e.g. {missing[:5]}")
    keep = pa.array([e in lengths for e in eps])
    et = et.filter(keep)
    return et.append_column("n_frames", pa.array([lengths[e] for e in et["episode_index"].to_pylist()], pa.int32()))


def make_plan(paths: Paths, n_train: int, n_val: int, shard_episodes: int, only_present: bool,
              all_train: bool = False):
    et = stage2_episodes(paths, only_present)
    rows = et.select(["episode_index", "split", "scene_group", "instruction", "n_frames"]).to_pylist()
    chosen, pool = [], {}
    for split, n in (("train", n_train), ("val", n_val)):
        group = sorted((r for r in rows if r["split"] == split),
                       key=lambda r: (r["scene_group"] or "", r["instruction"], unit(f"p8/{r['episode_index']}")))
        pool[split] = dict(episodes=len(group), frames=sum(r["n_frames"] for r in group))
        chosen += [group[i] for i in systematic(len(group), n, unit(f"p8-start/{split}/{SEED}"))]
    chosen.sort(key=lambda r: r["episode_index"])     # shards then read the tar files in order
    for i, r in enumerate(chosen):
        r["shard"] = i // shard_episodes
    if all_train:
        # Every other training episode, after the subset's shards, so the subset's rows and shards
        # stay exactly as they were.
        n0 = -(-len(chosen) // shard_episodes)
        have = {r["episode_index"] for r in chosen}
        rest = sorted((r for r in rows if r["split"] == "train" and r["episode_index"] not in have),
                      key=lambda r: r["episode_index"])
        for i, r in enumerate(rest):
            r["shard"] = n0 + i // shard_episodes
        chosen += rest
    plan = pa.Table.from_pylist(chosen, schema=pa.schema([
        ("episode_index", pa.int64()), ("split", pa.string()), ("scene_group", pa.string()),
        ("instruction", pa.string()), ("n_frames", pa.int32()), ("shard", pa.int32())]))
    return plan, pool


def disk_options(plan: pa.Table, pool: dict) -> dict:
    """What each choice of frames would cost on disk, full 16 x 32 x 32 and 2x pooled 16 x 16 x 16."""
    n_sub = int(pc.sum(plan["n_frames"]).as_py() or 0)
    eps = plan["n_frames"].to_numpy()
    n_targets = int(np.maximum(eps - 5, 1).sum())     # frames that are some sample's j + 5 or j + 10
    n_stage2 = pool["train"]["frames"] + pool["val"]["frames"]

    def cost(n):
        return dict(frames=int(n), gb=round(n * BYTES_PER_FRAME / 1e9, 2), gb_pooled=round(n * BYTES_PER_FRAME / 4e9, 2))
    return {
        "subset, whole episodes (chosen)": cost(n_sub),
        "subset, only frames that are some sample's t+5 or t+10": cost(n_targets),
        "all stage-2 train and val frames": cost(n_stage2),
        "all Bridge frames": cost(N_FRAMES),
    }


def load_or_write_plan(paths: Paths, args):
    d = latents_dir(paths)
    p = d / "plan.parquet"
    if not args.all_train and (d / "plan.json").exists() and json.load(open(d / "plan.json")).get("all_train"):
        print("plan.json says the cache covers every training episode: running with --all-train", flush=True)
        args.all_train = True
    plan, pool = make_plan(paths, args.train_episodes, args.val_episodes, args.shard_episodes, args.only_present,
                           args.all_train)
    n_sub = (min(args.train_episodes, pool["train"]["episodes"]) + min(args.val_episodes, pool["val"]["episodes"]))
    subset_shards = -(-n_sub // args.shard_episodes)
    write = not p.exists()
    if p.exists():
        old = pq.read_table(p)
        extends = args.all_train and len(old) < len(plan) and plan.slice(0, len(old)).equals(old)
        if extends:
            # The subset's plan is the start of this one: keep a copy of it, then write the larger plan.
            atomic_copy(p, d / "plan-subset.parquet")
            if (d / "plan.json").exists():
                atomic_copy(d / "plan.json", d / "plan-subset.json")
            write = True
        elif not old.equals(plan):
            raise SystemExit(f"{p} exists and differs from the plan made now (other options or a new episode "
                             f"table?). Delete datasets/bridge_latents/ to start again.")
    if write:
        write_parquet(plan, p)    # every array task makes the same plan, so a race writes the same bytes
        atomic_write_json(d / "plan.json", dict(
            train_episodes=args.train_episodes, val_episodes=args.val_episodes, shard_episodes=args.shard_episodes,
            all_train=bool(args.all_train),
            subset_shards=subset_shards,
            seed=SEED, vae=VAE_REPO, vae_revision=REVISIONS[VAE_REPO], pool=pool,
            chosen={s: dict(episodes=int(pc.sum(pc.equal(plan["split"], s)).as_py()),
                            frames=int(pc.sum(plan.filter(pc.equal(plan["split"], s))["n_frames"]).as_py() or 0))
                    for s in ("train", "val")},
            shards=int(pc.max(plan["shard"]).as_py()) + 1 if len(plan) else 0,
            disk=disk_options(plan, pool)))
    return plan


# ---------- Frames ----------
def shard_frames(paths: Paths, plan: pa.Table, k: int) -> pa.Table:
    """The frame-table rows of shard k's episodes: where each JPEG sits, in (episode, frame) order."""
    s = plan.filter(pc.equal(plan["shard"], k))
    eps = s["episode_index"].to_numpy()
    split_of = dict(zip(eps.tolist(), s["split"].to_pylist()))
    parts = []
    for c in sorted(set((eps // CHUNK_SIZE).tolist())):
        t = pq.read_table(paths.chunk_table(c), columns=["episode_index", "frame_index", "jpeg_offset", "jpeg_size"])
        t = t.filter(pc.is_in(t["episode_index"], pa.array(eps)))
        parts.append(t.append_column("chunk", pa.array(np.full(len(t), c, np.int16))))
    t = pa.concat_tables(parts).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    t = t.append_column("split", pa.array([split_of[e] for e in t["episode_index"].to_pylist()]))
    ep, fr = t["episode_index"].to_numpy(), t["frame_index"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    lengths = np.diff(np.r_[starts, len(ep)])
    assert (fr == np.arange(len(ep)) - np.repeat(starts, lengths)).all(), f"shard {k}: frames are not 0..L-1"
    want = dict(zip(eps.tolist(), s["n_frames"].to_pylist()))
    got = dict(zip(ep[starts].tolist(), lengths.tolist()))
    assert got == want, f"shard {k}: the frame store does not hold the planned frames"
    return t


class JpegFrames:
    """Frames of a list of tar locations as uint8 arrays, for a DataLoader with workers."""

    def __init__(self, paths: Paths, chunk, offset, size):
        from loader import FrameStore
        self.store, self.chunk, self.offset, self.size = FrameStore(paths), chunk, offset, size

    def __len__(self):
        return len(self.chunk)

    def __getitem__(self, i):
        return self.store.image(int(self.chunk[i]), int(self.offset[i]), int(self.size[i]))


def collate_uint8(batch):
    import torch
    return torch.from_numpy(np.stack(batch))


def frame_loader(frames, batch: int, workers: int):
    import torch
    return torch.utils.data.DataLoader(frames, batch_size=batch, num_workers=workers, collate_fn=collate_uint8,
                                       pin_memory=torch.cuda.is_available(),
                                       prefetch_factor=4 if workers else None)


# ---------- The VAE ----------
def vae_dir(paths: Paths):
    return paths.weights(VAE_REPO) / "vae"


def fetch(paths: Paths):
    """Download the VAE at its pinned commit into raw/weights/, as P1 does for the other weights."""
    from huggingface_hub import snapshot_download
    snapshot_download(VAE_REPO, revision=REVISIONS[VAE_REPO], local_dir=paths.weights(VAE_REPO),
                      allow_patterns=["vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
    print(f"{VAE_REPO} (vae) at {REVISIONS[VAE_REPO][:12]} in {vae_dir(paths)}")


def one_frame_convs(vae):
    """Make every causal 3D convolution of the VAE run as a 2D one on one-frame clips.

    A causal convolution with a time kernel of k pads the clip with k - 1 zero frames in front.
    On a one-frame clip with nothing cached, only the last time slice of the kernel ever meets
    a non-zero input, so the 3D convolution equals a 2D one with that slice: the same sums,
    without two thirds of the work and memory spent multiplying zeros. Any other call (more than
    one frame, a cached frame, a time stride) takes the original path. Returns how many layers
    were changed."""
    import torch.nn.functional as F
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    def make(conv, original):
        w2d = conv.weight[:, :, -1].contiguous()      # [out, in, kh, kw]: the slice that meets the frame
        pad2d = list(conv._padding[:4])

        def forward(x, cache_x=None):
            if x.shape[2] != 1 or cache_x is not None:
                return original(x, cache_x)
            y = F.conv2d(F.pad(x[:, :, 0], pad2d), w2d, conv.bias, conv.stride[1:], 0, conv.dilation[1:], conv.groups)
            return y.unsqueeze(2)
        return forward

    n = 0
    for m in vae.modules():
        if isinstance(m, WanCausalConv3d) and m._padding[4] == m.kernel_size[0] - 1 and m._padding[5] == 0 \
                and m.stride[0] == 1 and m.dilation[0] == 1:
            m.forward = make(m, m.forward)
            n += 1
    return n


def pick_device(name):
    import torch
    return name or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class Encoder:
    """The frozen Wan 2.1 VAE. Frames go to the card as uint8; scaling, encoding and the channel
    normalisation happen there. A float32 copy is made only if a float16 batch goes non-finite."""

    def __init__(self, paths: Paths, device: str, dtype: str, fast: bool = True):
        import torch
        from diffusers import AutoencoderKLWan
        src = vae_dir(paths)
        if not (src / "config.json").exists():
            raise SystemExit(f"no VAE in {src}; run p8_latents.py --fetch first (it needs network)")
        self.device = device
        self.dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[
            dtype if dtype != "auto" else ("float32" if device == "cpu" else "float16")]
        self.src = src
        self.fast = fast
        self.vae = self._load(self.dtype)
        cfg = self.vae.config
        self.mean = torch.tensor(cfg.latents_mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(cfg.latents_std, device=device).view(1, -1, 1, 1)
        assert cfg.z_dim == LATENT_SHAPE[0], cfg.z_dim
        self._fp32 = None
        self.fallbacks = 0

    def _load(self, dtype):
        from diffusers import AutoencoderKLWan
        vae = AutoencoderKLWan.from_pretrained(self.src, torch_dtype=dtype).to(self.device).eval().requires_grad_(False)
        if self.fast:
            one_frame_convs(vae)
        return vae

    def fp32(self):
        import torch
        if self._fp32 is None:
            self._fp32 = self.vae if self.dtype == torch.float32 else self._load(torch.float32)
        return self._fp32

    def _encode(self, vae, x_uint8):
        import torch
        x = x_uint8.to(self.device, non_blocking=True).permute(0, 3, 1, 2).to(vae.dtype)
        x = (x / 127.5 - 1).unsqueeze(2)                       # [B, 3, 1, H, W]: a one-frame clip
        z = vae.encode(x).latent_dist.mean[:, :, 0].float()   # [B, 16, H/8, W/8]
        return (z - self.mean) / self.std

    def encode(self, x_uint8):
        """uint8 [B, H, W, 3] -> normalised float32 latents [B, 16, H/8, W/8] on the device."""
        import torch
        with torch.inference_mode():
            z = self._encode(self.vae, x_uint8)
            if not torch.isfinite(z).all():
                self.fallbacks += 1
                z = self._encode(self.fp32(), x_uint8)
        return z

    def encode_chunks(self, xs):
        """encode() on each batch of the list xs, with one read from the GPU for all of them and not one each: the
        same latents, and a batch that went non-finite is again encoded in float32, on its own."""
        import torch
        with torch.inference_mode():
            zs = [self._encode(self.vae, x) for x in xs]
            ok = torch.stack([torch.isfinite(z).all() for z in zs]).tolist() if zs else []
            for i, good in enumerate(ok):
                if not good:
                    self.fallbacks += 1
                    zs[i] = self._encode(self.fp32(), xs[i])
        return zs

    def decode(self, z_norm, vae=None):
        """Normalised latents [B, 16, h, w] -> uint8 frames [B, 8h, 8w, 3] on the CPU."""
        import torch
        vae = vae or self.vae
        with torch.inference_mode():
            z = (z_norm.to(self.device).float() * self.std + self.mean).to(vae.dtype).unsqueeze(2)
            x = vae.decode(z).sample[:, :, 0].float()
            if not torch.isfinite(x).all() and vae is not self.fp32():
                return self.decode(z_norm, self.fp32())
            x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return x.permute(0, 2, 3, 1).cpu().numpy()


def sync(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def peak_memory_gb(device):
    import torch
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if device == "mps":
        return round(torch.mps.driver_allocated_memory() / 1e9, 2)
    return None


def device_name(device):
    import torch
    return torch.cuda.get_device_name() if device == "cuda" else device


def psnr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image PSNR in dB between two uint8 stacks [N, H, W, 3]."""
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).reshape(len(a), -1).mean(1)
    return 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))


# ---------- Encoding one shard ----------
def shard_paths(paths: Paths, k: int):
    d = latents_dir(paths) / "shards"
    return shard_npy(paths, k), d / f"shard-{k:03d}.parquet", d / f"shard-{k:03d}.json"


def shard_done(paths: Paths, plan: pa.Table, k: int) -> bool:
    npy, table, rep = shard_paths(paths, k)
    if not (rep.exists() and npy.exists() and table.exists()):
        return False
    r = json.load(open(rep))
    s = plan.filter(pc.equal(plan["shard"], k))
    return (r["episodes"] == s["episode_index"].to_pylist()
            and npy.stat().st_size == r["npy_bytes"] and r["rows"] == int(pc.sum(s["n_frames"]).as_py()))


def run_shard(paths: Paths, enc: Encoder, plan: pa.Table, k: int, batch: int, workers: int) -> dict:
    t0 = time.time()
    t = shard_frames(paths, plan, k)
    n = len(t)
    tmp = scratch_dir(f"p8-shard{k:03d}")
    npy, table, rep = shard_paths(paths, k)
    out = np.lib.format.open_memmap(tmp / npy.name, mode="w+", dtype=np.float16, shape=(n, *LATENT_SHAPE))
    frames = JpegFrames(paths, t["chunk"].to_numpy(), t["jpeg_offset"].to_numpy(), t["jpeg_size"].to_numpy())
    s1 = np.zeros(LATENT_SHAPE[0]); s2 = np.zeros(LATENT_SHAPE[0])
    lo, hi, nonfinite, zero_rows, i = np.inf, -np.inf, 0, 0, 0
    fallbacks0 = enc.fallbacks
    t_gpu = 0.0
    for x in frame_loader(frames, batch, workers):
        tg = time.time()
        z16 = enc.encode(x).half().cpu().numpy()          # as stored
        zf = z16.astype(np.float64)
        nonfinite += int((~np.isfinite(zf)).sum())
        zero_rows += int((np.abs(zf).reshape(len(zf), -1).max(1) == 0).sum())
        s1 += zf.sum((0, 2, 3))
        s2 += (zf ** 2).sum((0, 2, 3))
        lo, hi = min(lo, float(zf.min())), max(hi, float(zf.max()))
        out[i:i + len(x)] = z16
        t_gpu += time.time() - tg
        i += len(x)
    assert i == n, (i, n)
    out.flush()
    del out
    write_parquet(t.select(["episode_index", "frame_index", "split"]), tmp / table.name)
    secs = time.time() - t0
    report = dict(shard=k, episodes=sorted(set(t["episode_index"].to_pylist())), rows=n,
                  npy_bytes=(tmp / npy.name).stat().st_size, channel_sum=s1, channel_sumsq=s2,
                  min=lo, max=hi, nonfinite=nonfinite, all_zero_rows=zero_rows,
                  float32_fallback_batches=enc.fallbacks - fallbacks0, dtype=str(enc.dtype).replace("torch.", ""),
                  device=device_name(enc.device), batch=batch, workers=workers,
                  seconds=round(secs, 1), seconds_gpu=round(t_gpu, 1), frames_per_second=round(n / secs, 1))
    atomic_copy(tmp / npy.name, npy)
    atomic_copy(tmp / table.name, table)
    report["seconds_with_copy"] = round(time.time() - t0, 1)
    atomic_write_json(rep, report)        # last: it marks the shard finished
    shutil.rmtree(tmp, ignore_errors=True)
    return report


# ---------- The float16 against float32 benchmark (data.md P8, check 1; question Q7) ----------
def bench(paths: Paths, plan: pa.Table, n: int, batch: int, workers: int, device: str, checks: Checks):
    import torch
    parts, k = [], 0
    while sum(len(x) for x in parts) < n and k <= int(pc.max(plan["shard"]).as_py()):
        parts.append(shard_frames(paths, plan, k))
        k += 1
    t = pa.concat_tables(parts).slice(0, n)
    rng = np.random.default_rng(SEED)
    frames = JpegFrames(paths, t["chunk"].to_numpy(), t["jpeg_offset"].to_numpy(), t["jpeg_size"].to_numpy())
    imgs = np.stack([frames[i] for i in range(len(frames))])
    res = {}
    for dtype in ("float32", "float16"):
        enc = Encoder(paths, device, dtype)
        enc.fallbacks = 0
        if device == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        enc.encode(torch.from_numpy(imgs[:batch]))          # warm-up
        sync(device)
        t0 = time.time()
        zs = []
        for i in range(0, len(imgs), batch):
            zs.append(enc.encode(torch.from_numpy(imgs[i:i + batch])).cpu())
        sync(device)
        secs = time.time() - t0
        z = torch.cat(zs)
        raw = []   # the same frames without the float32 fallback, to see whether float16 itself overflows
        with torch.inference_mode():
            for i in range(0, len(imgs), batch):
                raw.append(enc._encode(enc.vae, torch.from_numpy(imgs[i:i + batch])).cpu())
        raw = torch.cat(raw)
        res[dtype] = dict(z=z, seconds=secs, fps=len(imgs) / secs, peak_gb=peak_memory_gb(device),
                          nonfinite_without_fallback=int((~raw.isfinite()).sum()), fallbacks=enc.fallbacks, enc=enc)
    enc32 = res["float32"]["enc"]
    # Decode both in float32, so only the encode precision differs, and compare with the originals.
    sub = rng.choice(len(imgs), size=min(len(imgs), 200), replace=False)
    dec = {d: np.concatenate([enc32.decode(res[d]["z"][sub[i:i + batch]]) for i in range(0, len(sub), batch)])
           for d in res}
    p32, p16 = psnr(dec["float32"], imgs[sub]), psnr(dec["float16"], imgs[sub])
    z16 = res["float16"]["z"].half().float()   # as stored
    diff = (z16 - res["float32"]["z"]).abs()
    out = dict(frames=len(imgs), device=device_name(device), batch=batch,
               fps_float32=round(res["float32"]["fps"], 1), fps_float16=round(res["float16"]["fps"], 1),
               peak_gb_float32=res["float32"]["peak_gb"], peak_gb_float16=res["float16"]["peak_gb"],
               nonfinite_float16=res["float16"]["nonfinite_without_fallback"],
               nonfinite_float32=res["float32"]["nonfinite_without_fallback"],
               latent_abs_diff_max=round(float(diff.max()), 4), latent_abs_diff_mean=round(float(diff.mean()), 5),
               latent_abs_max=round(float(res["float32"]["z"].abs().max()), 2),
               decode_psnr_float32=round(float(p32.mean()), 3), decode_psnr_float16=round(float(p16.mean()), 3),
               psnr_float16_vs_float32_db=round(float(psnr(dec["float16"], dec["float32"]).mean()), 2))
    checks.check("float16 encode has no infinite or missing value", out["nonfinite_float16"] == 0, out["nonfinite_float16"])
    checks.check("float16 costs under 0.1 dB of decode PSNR", abs(out["decode_psnr_float32"] - out["decode_psnr_float16"]) < 0.1,
                 f"{out['decode_psnr_float32']} dB (32-bit) against {out['decode_psnr_float16']} dB (16-bit)")
    for k, v in out.items():
        print(f"   {k}: {v}")
    return out


# ---------- The merge: index, checks, decode sheet ----------
def merge(paths: Paths, plan: pa.Table, checks: Checks, args, device):
    d = latents_dir(paths)
    n_shards = int(pc.max(plan["shard"]).as_py()) + 1
    parts, reps = [], []
    for k in range(n_shards):
        npy, table, rep = shard_paths(paths, k)
        t = pq.read_table(table)
        parts.append(t.append_column("shard", pa.array(np.full(len(t), k, np.int32)))
                      .append_column("row", pa.array(np.arange(len(t), dtype=np.int64))))
        reps.append(json.load(open(rep)))
    index = pa.concat_tables(parts)
    write_parquet(index, d / "index.parquet")
    rows = len(index)
    planned = int(pc.sum(plan["n_frames"]).as_py())
    s1 = np.sum([r["channel_sum"] for r in reps], 0)
    s2 = np.sum([r["channel_sumsq"] for r in reps], 0)
    per_ch = rows * LATENT_SHAPE[1] * LATENT_SHAPE[2]
    mean = s1 / per_ch
    std = np.sqrt(np.maximum(s2 / per_ch - mean ** 2, 0))
    nonfinite = sum(r["nonfinite"] for r in reps)
    zero_rows = sum(r["all_zero_rows"] for r in reps)
    fallbacks = sum(r["float32_fallback_batches"] for r in reps)
    gpu_s = sum(r["seconds"] for r in reps)
    checks.check("rows match the plan", rows == planned, f"{rows:,} rows, {planned:,} planned")
    checks.check("no infinite or missing value", nonfinite == 0, nonfinite)
    checks.check("no all-zero row", zero_rows == 0, zero_rows)
    checks.check("each channel's mean is near 0 (|mean| < 1)", bool((np.abs(mean) < 1).all()), mean.round(3).tolist())
    # Wan's constants were measured on its own video latents, so Bridge frames need not give exactly
    # 1. A person decides whether stage 3 rescales with these measured numbers (in report.json).
    near_one = bool(((std > 0.5) & (std < 2)).all())
    (checks.info if near_one else checks.look)(
        "each channel's std" + ("" if near_one else " is not near 1; stage 3 may rescale with report.json's "
                                "channel_mean and channel_std"), std.round(3).tolist())
    checks.info("float32 fallback batches", fallbacks)
    if not args.partial:
        n_tr = int(pc.sum(pc.equal(plan["split"], "train")).as_py())
        n_va = int(pc.sum(pc.equal(plan["split"], "val")).as_py())
        if args.all_train:
            pool = json.load(open(d / "plan.json"))["pool"]
            checks.check("every training episode and 300 val episodes",
                         n_tr == pool["train"]["episodes"] and n_va == args.val_episodes,
                         dict(train=n_tr, val=n_va, train_pool=pool["train"]["episodes"]))
        else:
            checks.check("about 9,000 train and 300 val episodes",
                         n_tr == args.train_episodes and n_va == args.val_episodes, dict(train=n_tr, val=n_va))
    cache = LatentCache(paths=paths)
    checks.check("LatentCache opens the index", len(cache.episodes()) == len(plan), len(cache.episodes()))

    # Decode check (architecture.md 7.5, check 4): 200 random cached latents against their originals.
    import torch
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(rows, size=min(N_DECODE, rows), replace=False))
    sel = index.take(pa.array(pick))
    eps, frs = sel["episode_index"].to_numpy(), sel["frame_index"].to_numpy()
    z = np.stack([cache.frames(e, [f])[0] for e, f in zip(eps, frs)])
    # The original JPEGs, located through the frame store tables.
    want = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(eps, frs))}
    loc = [None] * len(pick)
    for c in sorted(set((eps // CHUNK_SIZE).tolist())):
        t = pq.read_table(paths.chunk_table(c), columns=["episode_index", "frame_index", "jpeg_offset", "jpeg_size"])
        t = t.filter(pc.is_in(t["episode_index"], pa.array(np.unique(eps))))
        for e, f, o, s in zip(*(t[n].to_pylist() for n in t.column_names)):
            if (e, f) in want:
                loc[want[(e, f)]] = (c, o, s)
    frames = JpegFrames(paths, *(np.array(v) for v in zip(*loc)))
    orig = np.stack([frames[i] for i in range(len(frames))])
    enc = Encoder(paths, device, args.dtype)
    dec = np.concatenate([enc.decode(torch.from_numpy(z[i:i + args.batch])) for i in range(0, len(z), args.batch)])
    p = psnr(dec, orig)
    checks.info("decode PSNR of 200 cached latents, dB", dict(mean=round(float(p.mean()), 2), min=round(float(p.min()), 2),
                                                             p05=round(float(np.percentile(p, 5)), 2)))
    sheets = []
    per_sheet, cols = 50, 10
    for s in range(0, len(pick), per_sheet):
        ims, caps = [], []
        for i in range(s, min(s + per_sheet, len(pick))):
            ims += [orig[i], dec[i]]
            caps += [f"ep {eps[i]} frame {frs[i]}\noriginal", f"decoded latent\n{p[i]:.1f} dB"]
        out = paths.checks / f"p8_decode_sheet_{s // per_sheet + 1}.png"
        contact_sheet(ims, caps, cols=cols, out=out)
        sheets.append(out.name)
    checks.look("decode sheets: originals (left) next to decoded latents (right); are the gripper, spoon and "
                "carrot still there?", [str(paths.checks / n) for n in sheets])

    report = dict(rows=rows, episodes=len(plan), shards=n_shards, bytes=sum(r["npy_bytes"] for r in reps),
                  channel_mean=mean.round(4).tolist(), channel_std=std.round(4).tolist(),
                  min=min(r["min"] for r in reps), max=max(r["max"] for r in reps),
                  nonfinite=nonfinite, all_zero_rows=zero_rows, float32_fallback_batches=fallbacks,
                  dtypes=sorted({r["dtype"] for r in reps}), devices=sorted({r["device"] for r in reps}),
                  gpu_seconds=round(gpu_s, 1), frames_per_second=round(rows / max(gpu_s, 1e-9), 1),
                  decode_psnr=dict(mean=float(p.mean()), min=float(p.min()), p05=float(np.percentile(p, 5))),
                  decode_sheets=sheets, vae=VAE_REPO, vae_revision=REVISIONS[VAE_REPO])
    atomic_write_json(d / "report.json", report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true", help="download the VAE weights and stop (needs network)")
    ap.add_argument("--plan-only", action="store_true", help="write the plan and the disk costs, then stop")
    ap.add_argument("--bench", type=int, default=0, metavar="N", help="float16 against float32 on N frames, then stop")
    ap.add_argument("--merge", action="store_true", help="only the merge: index, checks and decode sheet")
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)),
                    help="this run encodes shards task, task + tasks, ...")
    ap.add_argument("--train-episodes", type=int, default=TRAIN_EPISODES)
    ap.add_argument("--val-episodes", type=int, default=VAL_EPISODES)
    ap.add_argument("--shard-episodes", type=int, default=SHARD_EPISODES)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=None, help="JPEG-reading processes (default: cores - 1)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"],
                    help="auto: float16 on a GPU, float32 on a CPU")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best available)")
    ap.add_argument("--all-train", action="store_true",
                    help="every stage-2 training episode: the subset's shards, then the rest from the next shard on")
    ap.add_argument("--only-present", action="store_true", help="for tests: plan only episodes the store holds")
    ap.add_argument("--partial", action="store_true", help="for tests: skip the episode-count check")
    args = ap.parse_args()
    paths = Paths()
    if args.fetch:
        fetch(paths)
        return
    banner("P8 latents", paths)
    plan = load_or_write_plan(paths, args)
    info = json.load(open(latents_dir(paths) / "plan.json"))
    n_shards = info["shards"]
    print(f"plan: {info['chosen']} in {n_shards} shards", flush=True)
    for k, v in info["disk"].items():
        print(f"   {k}: {v['frames']:,} frames, {v['gb']} GB (pooled 16 x 16 x 16: {v['gb_pooled']} GB)", flush=True)
    if args.plan_only:
        return
    import torch
    device = pick_device(args.device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    workers = args.workers if args.workers is not None else max(0, n_cpus() - 1)

    if args.bench:
        checks = Checks("p8_bench", paths)
        out = bench(paths, plan, args.bench, args.batch, workers, device, checks)
        checks.finish(dict(bench=out))
        return

    checks = Checks("p8_latents", paths)
    if not args.merge:
        mine = [k for k in range(n_shards) if k % args.tasks == args.task]
        todo = [k for k in mine if not shard_done(paths, plan, k)]
        print(f"task {args.task} of {args.tasks}: {len(mine)} shards, {len(todo)} to encode", flush=True)
        if todo:
            enc = Encoder(paths, device, args.dtype)
            print(f"VAE on {device_name(device)} ({enc.dtype}), batch {args.batch}, {workers} reading workers", flush=True)
            for k in todo:
                r = run_shard(paths, enc, plan, k, args.batch, workers)
                print(f"   shard {k:03d}: {r['rows']} frames in {r['seconds_with_copy']} s ({r['frames_per_second']} "
                      f"per second), float32 fallbacks {r['float32_fallback_batches']}, peak {peak_memory_gb(device)} GB",
                      flush=True)
        if args.tasks > 1:
            return     # the array's merge runs as its own job once every task is done
    missing = [k for k in range(n_shards) if not shard_done(paths, plan, k)]
    if not checks.check("every shard is finished", not missing, f"{n_shards - len(missing)} of {n_shards}"
                        + (f"; missing e.g. {missing[:8]}" if missing else "")):
        checks.finish()
        return
    report = merge(paths, plan, checks, args, device)
    checks.finish(dict(report={k: report[k] for k in ("rows", "episodes", "bytes", "frames_per_second", "decode_psnr")}))


if __name__ == "__main__":
    main()
