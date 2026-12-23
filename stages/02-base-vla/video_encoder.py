"""The frozen encoder of run v2's video targets (V2.md, section 5c).

Bridge's video targets come from the P8 latent cache. Every other robot's come as frames (the
v2 loader's `video_frames`: the current frame and the target frames, not augmented), and the
training step encodes them on its own GPU just before the forward pass (v2.encode_video), with no
graph. So no latent of DROID, Fractal, BC-Z, Taco Play or SO-100 is ever stored.

kinds
  wan    the P8 encoder itself (stages/00-set-the-table/data/p8_latents.Encoder): the frozen
         Wan 2.1 VAE (Wan-AI/Wan2.1-T2V-1.3B-Diffusers, subfolder vae, pinned in common.REVISIONS),
         each frame a one-frame clip with the causal 3D convolutions run as 2D ones, the mean of the
         latent distribution, normalised with Wan's own latents_mean and latents_std: the numbers
         the Bridge cache holds, made the same way. float16 on a GPU, as P8 made the cache (a chunk
         that goes non-finite is encoded again in float32 and counted); float32 on the CPU. The
         weights come once with `p8_latents.py --fetch`.
  tiny   a fixed stand-in for laptop tests: average pooling to 32 x 32 and the fixed channel mix of
         smoke_data.py's made-up cache. No download; deterministic; [N, 16, 32, 32] like Wan.

The encoder is not part of the model: no parameter of it is in VLA.parameters(), so the optimiser,
the gradient clip, FSDP's shards, the evaluation EMA and the checkpoints never see it. On several
GPUs every rank holds a whole copy (about 0.25 GB in float16 with the decoder, which diffusers'
encode path still counts) and encodes its own samples; no collective runs inside it, so ranks with
different numbers of video samples cannot wait on each other.

Latents leave the encoder as float16, the cache's storage type, so a frame gives the same numbers
whether it came from the cache or from here, up to the GPU's arithmetic.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import vla as V      # puts the stage-0 data folder (p8_latents, common) on the path

KINDS = ("wan", "tiny")


class TinyEncoder(nn.Module):
    """The laptop stand-in: uint8 frames [N, H, W, 3] -> [N, 16, 32, 32] with fixed weights. It follows
    the made-up latent cache of smoke_data.py (each frame pooled to 32 x 32 and mixed into 16 channels by
    the same fixed matrix), so its latents sit on the cache's scale, plus a small fixed 3 x 3 filter so
    that detail within a pooled cell counts too."""

    def __init__(self, seed: int = 1):
        super().__init__()
        mix = np.random.default_rng(seed).normal(0, 0.3, (V.LAT_C, 4))[:, :3]        # smoke_data.make_root's
        self.register_buffer("mix", torch.from_numpy(mix).float()[:, :, None, None])
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("w", torch.randn(V.LAT_C, 3, 3, 3, generator=g) * 0.05)

    @torch.no_grad()
    def forward(self, x_uint8):
        x = x_uint8.to(self.w.device).permute(0, 3, 1, 2).float() / 127.5 - 1
        x = F.adaptive_avg_pool2d(x, V.LAT_SIDE)
        return F.conv2d(x, self.mix) + F.conv2d(x, self.w, padding=1)


class VideoEncoder:
    """encoder(frames) -> float16 latents. frames: uint8 [N, H, W, 3] (a tensor on any device);
    the result [N, 16, 32, 32] sits on `device`. Frames go through in chunks of `chunk`, which
    bounds the encoder's working memory (P8's path keeps every convolution's input in diffusers'
    frame cache until the chunk is done: about 0.8 GB a frame in float32 on the CPU, so about 0.4 in
    float16; 8 frames, about 3.3 GB). It runs before each forward pass, when the previous micro-batch's
    activations are freed, and the caching allocator reuses that memory for the forward pass.
    frames and seconds count the work done, for the log (seconds include a device sync)."""

    def __init__(self, kind: str, device, paths=None, dtype: str = "auto", chunk: int = 8):
        if kind not in KINDS:
            raise ValueError(f"video encoder {kind!r}: use one of {KINDS}")
        self.kind, self.device, self.chunk = kind, torch.device(device), max(1, int(chunk))
        self.frames, self.seconds = 0, 0.0
        if kind == "tiny":
            self.net = TinyEncoder().to(self.device).eval()
            self.dtype = "float32"
        else:
            import p8_latents as P8
            self.net = P8.Encoder(paths, str(self.device), dtype)     # checks z_dim == 16
            self.dtype = str(self.net.dtype).replace("torch.", "")

    @property
    def fallbacks(self) -> int:
        """Chunks encoded again in float32 because float16 gave a non-finite number (wan only)."""
        return int(getattr(self.net, "fallbacks", 0))

    def n_params(self) -> int:
        mods = [self.net] if self.kind == "tiny" else [self.net.vae]
        return int(sum(t.numel() for m in mods for t in list(m.parameters()) + list(m.buffers())))

    def describe(self) -> str:
        if self.kind == "tiny":
            return "a fixed tiny stand-in (laptop tests), float32"
        return (f"the Wan 2.1 VAE as P8 ran it ({self.dtype}, {self.n_params() / 1e6:.0f}M frozen numbers, "
                f"chunks of {self.chunk} frames)")

    def __call__(self, frames) -> torch.Tensor:
        frames = torch.as_tensor(frames)
        if frames.dtype != torch.uint8 or frames.dim() != 4 or frames.shape[-1] != 3:
            raise ValueError(f"the video encoder takes uint8 frames [N, H, W, 3], not {tuple(frames.shape)} {frames.dtype}")
        t0 = time.perf_counter()
        outs = []
        for s in range(0, len(frames), self.chunk):
            x = frames[s:s + self.chunk]
            z = self.net(x) if self.kind == "tiny" else self.net.encode(x)
            # float16 as the cache stores them; clone: an ordinary tensor (encode runs in inference mode)
            outs.append(z.to(torch.float16).clone())
        z = torch.cat(outs) if outs else torch.zeros((0, V.LAT_C, V.LAT_SIDE, V.LAT_SIDE), dtype=torch.float16,
                                                     device=self.device)
        if z.shape[1:] != (V.LAT_C, V.LAT_SIDE, V.LAT_SIDE):
            raise ValueError(f"latents {tuple(z.shape[1:])}, the video parts take {(V.LAT_C, V.LAT_SIDE, V.LAT_SIDE)}: "
                             "frames must be 256 x 256")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.frames += len(frames)
        self.seconds += time.perf_counter() - t0
        return z


def channel_stats(z) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation of latents [N, 16, h, w] (float64 numpy)."""
    z = torch.as_tensor(z).double().cpu()
    return z.mean((0, 2, 3)).numpy(), z.std((0, 2, 3)).numpy()


def latent_check(encoder, sources: dict, lat_mean, lat_std, n: int = 64, seed: int = 0, ratio=(0.67, 1.5),
                 shift: float = 0.5) -> tuple[list[str], list[str]]:
    """The start-up check that one set of latent statistics (the Bridge cache's, as in stage 3) fits
    every source: n frames of each source that carries video frames (its current frames, at rows
    drawn at random), encoded, and per channel their mean and standard deviation in units of the
    training statistics. Returns (log lines, warnings): a warning when some channel's standard
    deviation is outside `ratio` times the training one, or its mean more than `shift` training
    standard deviations away. sources: {name: an object with __len__ and get(i) giving video_frames}."""
    m0, s0 = np.asarray(lat_mean, np.float64), np.asarray(lat_std, np.float64)
    lines, warns = [], []
    for name, src in sources.items():
        rng = np.random.default_rng((seed, 404, len(name)))
        frames = []
        for i in rng.integers(0, len(src), min(n, len(src))):
            s = src.get(int(i))
            if s.get("video_frames") is not None:
                frames.append(np.asarray(s["video_frames"])[0])
        if not frames:
            continue
        mean, std = channel_stats(encoder(torch.from_numpy(np.stack(frames))))
        r = std / s0
        d = (mean - m0) / s0
        lines.append(f"latents {name} ({len(frames)} frames): std / training std {r.min():.2f}-{r.max():.2f}, "
                     f"mean shift {np.abs(d).max():.2f} training std at most")
        if r.min() < ratio[0] or r.max() > ratio[1] or np.abs(d).max() > shift:
            warns.append(f"{name}: latent statistics off the training ones (std ratio {r.min():.2f}-{r.max():.2f}, "
                         f"mean shift up to {np.abs(d).max():.2f} std)")
    return lines, warns
