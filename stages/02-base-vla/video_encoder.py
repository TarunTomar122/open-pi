"""The frozen encoder of run v2's video targets (V2.md, section 5c).

Every source's video targets come as frames (the v2 loader's `video_frames`: the current frame and the
target frames, with the crop and jitter of the model's picture; with train.py --video-augment 0 as stored,
and Bridge's from the P8 latent cache), and the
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

import functools
import threading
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


def _norm(x, gamma, scale):
    """diffusers' WanRMS_norm: unit length over the channels, in float32."""
    return F.normalize(x.float(), dim=1).to(x.dtype) * scale * gamma


class _Norm(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.scale = m.scale
        self.register_buffer("gamma", m.gamma.detach().reshape(-1, 1, 1).clone())

    def forward(self, x):
        return _norm(x, self.gamma, self.scale)


def _conv2d(m) -> nn.Conv2d:
    """A convolution of the VAE as a 2D one: a 2D one's copy, or the last time slice of a causal 3D one's kernel, the only
    one that meets a frame with nothing before it (p8_latents.one_frame_convs)."""
    if isinstance(m, nn.Conv3d):
        w, stride, pad = m.weight[:, :, -1], m.stride[1:], (m._padding[2], m._padding[0])
        if m.stride[0] != 1 or m._padding[4] != m.kernel_size[0] - 1:
            raise ValueError(f"not a causal convolution of stride 1 in time: {m}")
    else:
        w, stride, pad = m.weight, m.stride, m.padding
    out = nn.utils.skip_init(nn.Conv2d, w.shape[1] * m.groups, w.shape[0], w.shape[2:], stride=stride, padding=pad,
                             dilation=m.dilation[-2:], groups=m.groups, bias=m.bias is not None, device=w.device, dtype=w.dtype)
    with torch.no_grad():
        out.weight.copy_(w)
        if m.bias is not None:
            out.bias.copy_(m.bias)
    return out


class _Res(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.act = m.nonlinearity
        self.norm1, self.conv1, self.norm2, self.conv2 = _Norm(m.norm1), _conv2d(m.conv1), _Norm(m.norm2), _conv2d(m.conv2)
        self.short = nn.Identity() if isinstance(m.conv_shortcut, nn.Identity) else _conv2d(m.conv_shortcut)

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        return self.conv2(self.act(self.norm2(h))) + self.short(x)


class _Attn(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.norm, self.qkv, self.proj = _Norm(m.norm), _conv2d(m.to_qkv), _conv2d(m.proj)

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).flatten(2).transpose(1, 2).unsqueeze(1).chunk(3, -1)
        a = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        return self.proj(a.squeeze(1).transpose(1, 2).unflatten(2, x.shape[2:])) + x


class FusedWan(nn.Module):
    """diffusers' AutoencoderKLWan.encode for one-frame clips, written as the 2D network it then is: no cache of past frames
    (every convolution's input copied for a next frame that never comes), no time axis, and one graph that
    torch.compile can fuse. frames [N, 3, H, W] -> the mean of the latent distribution [N, z, H / 8, W / 8]. It copies the
    weights it uses. A VAE it does not know (Wan 2.2's patches and residual blocks) is refused."""

    def __init__(self, vae):
        super().__init__()
        from diffusers.models.autoencoders import autoencoder_kl_wan as A
        e = vae.encoder
        if vae.config.patch_size is not None or vae.use_tiling or vae.use_slicing:
            raise ValueError("FusedWan is Wan 2.1's encoder without patches, tiles or slices")

        def part(m):
            if isinstance(m, A.WanResidualBlock):
                return _Res(m)
            if isinstance(m, A.WanAttentionBlock):
                return _Attn(m)
            if isinstance(m, A.WanResample) and m.mode in ("downsample2d", "downsample3d"):      # the time step waits for a second clip
                return nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), _conv2d(m.resample[1]))
            raise ValueError(f"FusedWan does not know {type(m).__name__}")
        mid = [e.mid_block.resnets[0]]
        for attn, res in zip(e.mid_block.attentions, e.mid_block.resnets[1:]):
            mid += [attn, res]
        self.net = nn.Sequential(_conv2d(e.conv_in), *(part(m) for m in [*e.down_blocks, *mid]), _Norm(e.norm_out),
                                 e.nonlinearity, _conv2d(e.conv_out), _conv2d(vae.quant_conv))
        self.eval().requires_grad_(False).to(memory_format=torch.channels_last)

    def forward(self, x):
        return self.net(x).chunk(2, 1)[0]


class VideoEncoder:
    """encoder(frames) -> float16 latents. frames: uint8 [N, H, W, 3] (a tensor on any device);
    the result [N, 16, 32, 32] sits on `device`. Frames go through in chunks of `chunk`, which
    bounds the encoder's working memory (P8's path keeps every convolution's input in diffusers'
    frame cache until the chunk is done: about 0.8 GB a frame in float32 on the CPU, so about 0.4 in
    float16; 8 frames, about 3.3 GB). It runs before each forward pass, when the previous micro-batch's
    activations are freed, and the caching allocator reuses that memory for the forward pass.
    frames and seconds count the work done, for the log. On a GPU seconds is the GPU's own time, from events that
    are read when seconds is (once a log line): the step never waits for them.
    With train.py --wan-prefetch the feed's thread calls encode(frames, work) on its own stream a step early, and the step
    that trains on the latents counts that work (count). One call at a time: diffusers keeps the frame cache in the module."""

    def __init__(self, kind: str, device, paths=None, dtype: str = "auto", chunk: int = 8, fuse: bool = False):
        """fuse (train.py --fuse-encoder; wan only): encode through FusedWan, compiled. The float32 fallback stays P8's."""
        if kind not in KINDS:
            raise ValueError(f"video encoder {kind!r}: use one of {KINDS}")
        self.kind, self.device, self.chunk = kind, torch.device(device), max(1, int(chunk))
        self.frames, self.seconds = 0, 0.0          # seconds = x also forgets the events not read yet
        self.lock = threading.Lock()
        if kind == "tiny":
            self.net = TinyEncoder().to(self.device).eval()
            self.dtype = "float32"
        else:
            import p8_latents as P8
            self.net = P8.Encoder(paths, str(self.device), dtype)     # checks z_dim == 16
            self.dtype = str(self.net.dtype).replace("torch.", "")
        self.fused = None
        if fuse and kind == "wan":
            self.fused = torch.compile(FusedWan(self.net.vae), fullgraph=True)
            self.net._encode = functools.partial(self._fused_encode, self.net._encode)

    def _fused_encode(self, plain, vae, x_uint8):
        """p8_latents.Encoder._encode through FusedWan."""
        if vae is not self.net.vae:
            return plain(vae, x_uint8)
        x = x_uint8.to(self.device, non_blocking=True).permute(0, 3, 1, 2).to(vae.dtype)
        x = (x / 127.5 - 1).contiguous(memory_format=torch.channels_last)
        torch._dynamo.maybe_mark_dynamic(x, 0)          # the last chunk is shorter
        return (self.fused(x).float() - self.net.mean) / self.net.std

    def warm(self):
        """Compiles the --fuse-encoder function now, in the thread that calls this (not beside the step's own compiles).
        Two sizes: the second makes the number of frames free, so the shorter last chunks fit too."""
        if self.fused is not None:
            for n in (self.chunk, max(2, self.chunk - 2)):
                self.encode(torch.zeros((n, 8 * V.LAT_SIDE, 8 * V.LAT_SIDE, 3), dtype=torch.uint8), [])

    @property
    def seconds(self) -> float:
        for a, b in self._events:
            b.synchronize()
            self._seconds += a.elapsed_time(b) / 1000
        self._events = []
        return self._seconds

    @seconds.setter
    def seconds(self, x):
        self._seconds, self._events = float(x), []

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
                f"chunks of {self.chunk} frames{', one compiled function' if self.fused is not None else ''})")

    def __call__(self, frames) -> torch.Tensor:
        work = []
        z = self.encode(frames, work)
        self.count(work)
        return z

    def encode(self, frames, work) -> torch.Tensor:
        """The latents, on the caller's current stream; what they took goes into the list `work`, for count()."""
        # always in its own precision: validation's reports call it inside the model's autocast, where a GPU would
        # turn its convolutions into bf16, and training calls it outside
        with self.lock, torch.autocast(self.device.type, enabled=False):
            return self._encode(frames, work)

    def count(self, work):
        for n, t in work:
            self.frames += n
            if isinstance(t, tuple):
                self._events.append(t)
            else:
                self._seconds += t

    def _encode(self, frames, work) -> torch.Tensor:
        frames = torch.as_tensor(frames)
        if frames.dtype != torch.uint8 or frames.dim() != 4 or frames.shape[-1] != 3:
            raise ValueError(f"the video encoder takes uint8 frames [N, H, W, 3], not {tuple(frames.shape)} {frames.dtype}")
        cuda = self.device.type == "cuda"
        t0 = torch.cuda.Event(enable_timing=True) if cuda else time.perf_counter()
        if cuda:
            t0.record(torch.cuda.current_stream(self.device))
        xs = list(frames.split(self.chunk)) if len(frames) else []
        zs = [self.net(x) for x in xs] if self.kind == "tiny" else self.net.encode_chunks(xs)
        # float16 as the cache stores them; clone: an ordinary tensor (encode runs in inference mode)
        outs = [z.to(torch.float16).clone() for z in zs]
        z = torch.cat(outs) if outs else torch.zeros((0, V.LAT_C, V.LAT_SIDE, V.LAT_SIDE), dtype=torch.float16,
                                                     device=self.device)
        if z.shape[1:] != (V.LAT_C, V.LAT_SIDE, V.LAT_SIDE):
            raise ValueError(f"latents {tuple(z.shape[1:])}, the video parts take {(V.LAT_C, V.LAT_SIDE, V.LAT_SIDE)}: "
                             "frames must be 256 x 256")
        if cuda:
            t1 = torch.cuda.Event(enable_timing=True)
            t1.record(torch.cuda.current_stream(self.device))
        work.append((len(frames), (t0, t1) if cuda else time.perf_counter() - t0))
        return z


def channel_stats(z) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation of latents [N, 16, h, w] (float64 numpy)."""
    z = torch.as_tensor(z).double().cpu()
    return z.mean((0, 2, 3)).numpy(), z.std((0, 2, 3)).numpy()


# ---------- per-source latent statistics (V2.md, section 5c; 24 Dec) ----------
# Each frame-borne source's own per-channel mean and standard deviation of its encoded current
# frames, in <store>/<source>/meta/latent_stats.json (source_latent_stats.py). With train.py
# --latent-stats per_source a source's latents are normalised with its own numbers (map_latents);
# Bridge keeps the latent cache's statistics, exactly as in stage 3.
STATS_FILE = "latent_stats.json"
STATS_VERSION = 1


def encoder_id(encoder) -> str:
    """What the statistics depend on: "tiny", or "wan@<the VAE's pinned revision>"."""
    if encoder.kind == "tiny":
        return "tiny"
    from common import REVISIONS
    return f"wan@{REVISIONS['Wan-AI/Wan2.1-T2V-1.3B-Diffusers'][:12]}"


def source_stats(encoder, frames, n: int = 512, seed: int = 0, batch: int = 64) -> dict:
    """The statistics of one source: n current frames at rows drawn at random from its training
    split (frames: an object with __len__ and image(row), as v2_frames.V2Frames), encoded, and per
    channel the mean and standard deviation over the frames and the 32 x 32 positions."""
    rows = np.random.default_rng((seed, 505)).integers(0, len(frames), int(n))
    s1, s2, cnt = np.zeros(V.LAT_C), np.zeros(V.LAT_C), 0
    t0 = time.perf_counter()
    for k in range(0, len(rows), batch):
        z = encoder(torch.from_numpy(np.stack([frames.image(int(i)) for i in rows[k:k + batch]]))).double().cpu()
        s1 += z.sum((0, 2, 3)).numpy()
        s2 += (z ** 2).sum((0, 2, 3)).numpy()
        cnt += z.shape[0] * z.shape[2] * z.shape[3]
    mean = s1 / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12))
    return dict(version=STATS_VERSION, mean=[float(x) for x in mean], std=[float(x) for x in std], frames=int(len(rows)),
                seed=int(seed), split="train", encoder=encoder_id(encoder), seconds=round(time.perf_counter() - t0, 1))


def read_stats(path):
    """A latent_stats.json as dict(mean, std, ...) with numpy arrays, or None if there is none."""
    import json
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    d["mean"], d["std"] = np.asarray(d["mean"], np.float64), np.asarray(d["std"], np.float64)
    if d["mean"].shape != (V.LAT_C,) or d["std"].shape != (V.LAT_C,) or not (d["std"] > 0).all():
        raise ValueError(f"{p}: not {V.LAT_C} channel means and positive standard deviations")
    return d


def stats_hash(mean, std) -> str:
    """The short name of a source's statistics in a run's arguments (train.py: latent_stats_used)."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps([np.round(mean, 6).tolist(), np.round(std, 6).tolist()]).encode()).hexdigest()[:12]


def map_latents(z, src_mean, src_std, lat_mean, lat_std):
    """Latents [N, 16, h, w] of a source with its own statistics (src_mean, src_std: [16], or [N, 16]
    per row), put where the model's normalisation ((z - lat_mean) / lat_std, the Bridge cache's
    numbers) gives (z - src_mean) / src_std: centred, unit-scale targets for every source, while
    Bridge's stay exactly as they were. Computed in float32, returned in z's dtype."""
    f = lambda t: torch.as_tensor(t, dtype=torch.float32, device=z.device)
    sm, ss = f(src_mean), f(src_std)
    if sm.dim() == 1:
        sm, ss = sm[None], ss[None]
    lm, ls = f(lat_mean)[None, :, None, None], f(lat_std)[None, :, None, None]
    return ((z.float() - sm[:, :, None, None]) / ss[:, :, None, None] * ls + lm).to(z.dtype)


def latent_check(encoder, sources: dict, lat_mean, lat_std, n: int = 64, seed: int = 0, ratio=(0.67, 1.5),
                 shift: float = 0.5, own: dict | None = None) -> tuple[list[str], list[str]]:
    """The start-up check that the latent statistics a source is normalised with fit it: n frames
    of each source that carries video frames (its current frames, at rows drawn at random),
    encoded, and per channel their mean and standard deviation in units of the statistics it trains
    with: its own (own[name] = (mean, std), --latent-stats per_source) or else the training ones
    (the Bridge cache's, as in stage 3). Returns (log lines, warnings): a warning when some channel's
    standard deviation is outside `ratio` times that one, or its mean more than `shift` of its
    standard deviations away. sources: {name: an object with __len__ and get(i) giving video_frames}."""
    from batches import read_or_replace
    lines, warns = [], []
    for name, src in sources.items():
        mine = (own or {}).get(name)
        m0, s0 = (np.asarray(lat_mean, np.float64), np.asarray(lat_std, np.float64)) if mine is None else \
            (np.asarray(mine[0], np.float64), np.asarray(mine[1], np.float64))
        which = "training" if mine is None else "its own"
        rng = np.random.default_rng((seed, 404, len(name)))
        frames = []
        for i in rng.integers(0, len(src), min(n, len(src))):
            _, s = read_or_replace(src.get, int(i), lambda g: g.integers(len(src)), (seed, int(i)))
            if s.get("video_frames") is not None:
                frames.append(np.asarray(s["video_frames"])[0])
        if not frames:
            continue
        mean, std = channel_stats(encoder(torch.from_numpy(np.stack(frames))))
        r = std / s0
        d = (mean - m0) / s0
        lines.append(f"latents {name} ({len(frames)} frames): std / {which} std {r.min():.2f}-{r.max():.2f}, "
                     f"mean shift {np.abs(d).max():.2f} {which} std at most")
        if r.min() < ratio[0] or r.max() > ratio[1] or np.abs(d).max() > shift:
            warns.append(f"{name}: latent statistics off {'the training ones' if mine is None else 'its own'} (std ratio "
                         f"{r.min():.2f}-{r.max():.2f}, mean shift up to {np.abs(d).max():.2f} std)")
    return lines, warns
