# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
#   "diffusers==0.39.0",
#   "accelerate==1.14.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Laptop tests of run v2's video encoder (video_encoder.py; V2.md, section 5c) with the real Wan 2.1
VAE class on the CPU: its full-size architecture with random weights (diffusers' default config is
Wan 2.1's), saved where P8 keeps the downloaded weights in a temporary data root. Nothing is
downloaded; about a minute.

Run from the repo root:
  uv run stages/02-base-vla/test_video_encoder.py

Tests:
  wan        VideoEncoder("wan") (P8's Encoder: one-frame clips, 3D convolutions as 2D ones, Wan's
             latents_mean and latents_std) equals diffusers' stock encode of the same frames, up to the
             float16 the latents leave in; any chunk size gives the same latents; it is frozen and
             apart from the model; it refuses frames that are not uint8 256 x 256; without weights it
             says to fetch them; through v2.encode_video it fills exactly the rows with frames
  chunks     one read from the GPU for all chunks: the latents of one chunk at a time, bit for bit, with
             the float32 fallback for the chunk that needs it
  fused      --fuse-encoder: the one-frame encode as a 2D network, compiled, against P8's path
  ahead      --wan-prefetch: encoded by the feed's thread one step early, bit for bit, the fallback too
  sizes      the VAE's size and FLOPs per frame are the ones estimate_memory.py counts
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402  (puts the stage-0 data folder on the path)
import estimate_memory as EM  # noqa: E402
import video_encoder as VE  # noqa: E402

_ROOT = {}


def wan_root() -> Path:
    """A temporary data root holding a random-weight Wan 2.1 VAE where P8's --fetch puts the real one."""
    if "root" not in _ROOT:
        from diffusers import AutoencoderKLWan
        import p8_latents as P8
        from common import Paths
        root = Path(tempfile.mkdtemp(prefix="opi-wan-"))
        torch.manual_seed(0)
        AutoencoderKLWan().eval().save_pretrained(P8.vae_dir(Paths(root)))
        _ROOT["root"] = root
    return _ROOT["root"]


def frames(n=5, seed=0):
    """Pictures with structure (a gradient, a square, noise), uint8 [n, 256, 256, 3]."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:256]
    out = []
    for k in range(n):
        im = np.stack([xx, yy, (xx + yy) // 2], -1).astype(np.int16) // 2 + 40
        x0, y0 = g.integers(20, 180, 2)
        im[y0:y0 + 60, x0:x0 + 60] = g.integers(0, 256, 3)
        out.append(np.clip(im + g.integers(-10, 11, im.shape), 0, 255).astype(np.uint8))
    return torch.from_numpy(np.stack(out))


def stock(root, x):
    """diffusers' own encode, no 2D shortcut: the mean of the latent distribution, Wan's normalisation."""
    from diffusers import AutoencoderKLWan
    import p8_latents as P8
    from common import Paths
    vae = AutoencoderKLWan.from_pretrained(P8.vae_dir(Paths(root))).eval()
    with torch.inference_mode():
        z = vae.encode((x.permute(0, 3, 1, 2).float() / 127.5 - 1).unsqueeze(2)).latent_dist.mean[:, :, 0].float()
    m = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1)
    s = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1)
    return (z - m) / s


def test_wan():
    import v2 as W
    from common import Paths
    root = wan_root()
    x = frames(5)
    enc = VE.VideoEncoder("wan", "cpu", paths=Paths(root), chunk=2)
    assert enc.dtype == "float32" and "Wan 2.1" in enc.describe()
    t0 = time.time()
    z = enc(x)
    secs = time.time() - t0
    ref = stock(root, x)
    assert z.shape == (5, 16, 32, 32) and z.dtype == torch.float16
    err = float((z.float() - ref).abs().max())
    tol = float(ref.abs().max()) * 2 ** -10 + 1e-4         # float16 rounding of the result
    assert err <= tol, (err, tol)
    z1 = VE.VideoEncoder("wan", "cpu", paths=Paths(root), chunk=5)(x)
    assert float((z1.float() - z.float()).abs().max()) <= tol
    assert enc.frames == 5 and enc.fallbacks == 0
    # frozen and outside any model: no gradient anywhere, no graph on the latents
    assert not any(p.requires_grad for p in enc.net.vae.parameters()) and z.grad_fn is None
    for bad in (x.float(), x[:, :128, :128]):
        try:
            enc(bad)
            raise AssertionError(f"took frames {tuple(bad.shape)} {bad.dtype}")
        except ValueError:
            pass
    try:
        VE.VideoEncoder("wan", "cpu", paths=Paths(tempfile.mkdtemp(prefix="opi-nowan-")))
        raise AssertionError("built without weights")
    except SystemExit as e:
        assert "--fetch" in str(e)
    # through encode_video: rows 0 and 2 have frames, row 1 (Bridge, cached) keeps its latents
    lat = torch.zeros(3, 3, 16, 32, 32, dtype=torch.float16)
    lat[1] = 0.5
    b = dict(latents=lat, video_frames=torch.stack([x[:3], x[2:]]), video_rows=torch.tensor([0, 2]))
    out = W.encode_video(b, enc)
    close = lambda a, b_: float((a.float() - b_.float()).abs().max()) <= tol      # other chunks, same numbers
    assert close(out["latents"][0], z[:3]) and close(out["latents"][2], z[2:])
    assert bool((out["latents"][1] == 0.5).all()) and "video_frames" not in out
    return dict(max_err=round(err, 6), tol=round(tol, 6), cpu_frames_per_s=round(5 / secs, 2),
                latent_abs_mean=round(float(ref.abs().mean()), 3))


def test_chunks():
    """encode_chunks reads the GPU once for all chunks: bit for bit the latents of encode() chunk by chunk, also when a
    chunk goes non-finite (that chunk alone is encoded again in float32, and counted). Another chunk size gives the same
    latents up to rounding; seconds counts up and can be set back."""
    import p8_latents as P8
    from common import Paths
    x = frames(5, seed=3)
    enc = VE.VideoEncoder("wan", "cpu", paths=Paths(wan_root()), chunk=2)
    net = enc.net
    old = lambda: torch.cat([net.encode(x[s:s + 2]).to(torch.float16) for s in range(0, 5, 2)])
    z, want = enc(x), old()
    assert torch.equal(z, want) and enc.fallbacks == 0 and enc.seconds > 0
    enc.seconds = 0.0
    assert enc.seconds == 0.0 and len(enc(x[:0])) == 0
    plain, net._fp32 = net._encode, object()        # a stand-in "float32 copy"; the first VAE breaks on one frame
    def broken(vae, xb):
        out = plain(net.vae, xb)
        if vae is net.vae and any(torch.equal(f, x[2]) for f in xb):
            out = out.clone()
            out[0, 0, 0, 0] = float("nan")
        return out
    net._encode = broken
    z2, n2 = enc(x), enc.fallbacks
    assert n2 == 1 and torch.equal(z2, old()) and enc.fallbacks == 2 and torch.equal(z2, want)
    net._encode = plain
    z5 = VE.VideoEncoder("wan", "cpu", paths=Paths(wan_root()), chunk=32)(x)
    off = float((z5.float() - want.float()).abs().max())
    assert off <= float(want.abs().max()) * 2 ** -10 + 1e-4, off
    return dict(other_chunk_max_diff=off)


def test_sizes():
    from diffusers import AutoencoderKLWan
    from torch.utils.flop_counter import FlopCounterMode
    import p8_latents as P8
    from common import Paths
    vae = AutoencoderKLWan.from_pretrained(P8.vae_dir(Paths(wan_root()))).eval()
    n = sum(p.numel() for p in vae.parameters())
    assert n == EM.WAN_PARAMS, n
    P8.one_frame_convs(vae)
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        vae.encode(torch.zeros(1, 3, 1, 256, 256))
    flop = fc.get_total_flops()
    assert abs(flop - EM.WAN_FLOP_PER_FRAME) / EM.WAN_FLOP_PER_FRAME < 0.01, flop
    return dict(params=n, gflop_per_frame=round(flop / 1e9, 1))


def test_fused():
    """--fuse-encoder: FusedWan is diffusers' one-frame encode written as a 2D network. Run as it stands it gives P8's
    latents up to float32 rounding, and exactly where the memory layout is the same; compiled and channels-last, in the
    encoder's own chunks (a shorter last one, and one of a single frame), the same up to rounding; the finite check and
    the float32 fallback are P8's; a VAE with other parts is refused."""
    import p8_latents as P8
    from common import Paths
    x = frames(5, seed=5)
    enc = VE.VideoEncoder("wan", "cpu", paths=Paths(wan_root()), chunk=2)
    px = (x.permute(0, 3, 1, 2).float() / 127.5 - 1).contiguous()
    f = VE.FusedWan(enc.net.vae)
    with torch.inference_mode():
        want = enc.net.vae.encode(px.unsqueeze(2)).latent_dist.mean[:, :, 0]
        eager = f(px.contiguous(memory_format=torch.channels_last))
        plain = f.to(memory_format=torch.contiguous_format)(px)
    top = float(want.abs().max())
    off = {k: float((v - want).abs().max()) / top for k, v in dict(channels_last=eager, contiguous=plain).items()}
    assert max(off.values()) < 1e-4, off
    fused = VE.VideoEncoder("wan", "cpu", paths=Paths(wan_root()), chunk=2, fuse=True)
    assert "compiled" in fused.describe() and enc.fused is None and "compiled" not in enc.describe()
    z0, z1 = enc(x), fused(x)              # chunks of 2, 2 and 1
    tol = float(z0.abs().max()) * 2 ** -10 + 1e-3
    err = float((z0.float() - z1.float()).abs().max())
    assert z1.dtype == torch.float16 and z1.grad_fn is None and err <= tol, (err, tol)
    assert fused.n_params() == enc.n_params() and fused.frames == 5 and fused.fallbacks == 0
    # a chunk that goes non-finite is encoded again by the float32 copy, on P8's own path
    net, inner = fused.net, fused.fused
    net._fp32 = P8.Encoder(Paths(wan_root()), "cpu", "float32").vae
    fused.fused = lambda y: inner(y) * (float("nan") if len(y) == 1 else 1.0)
    z2 = fused(x)
    assert fused.fallbacks == 1 and torch.equal(z2[:4], z1[:4]) and torch.equal(z2[4:], enc(x[4:]))
    enc.net.vae.use_slicing = True
    try:
        VE.FusedWan(enc.net.vae)
        raise AssertionError("a sliced VAE was accepted")
    except ValueError:
        pass
    return dict(eager_against_p8=off, compiled_max_diff=err, tol=round(tol, 5))


def test_ahead():
    """--wan-prefetch: the Wan VAE in the feed's thread (batches.DeviceFeed), one step early. Bit for bit the latents of the step's own
    call, in the batches' order; a chunk that goes non-finite is encoded again in float32 and counted there too; the --fuse-encoder
    function is compiled at the start (warm), so the thread compiles nothing, for a full chunk and for a shorter one."""
    import p8_latents as P8
    import v2 as W
    from batches import DeviceFeed
    from common import Paths
    xs = [frames(3, seed=k) for k in range(4)]                       # chunks of 2 and 1
    batch = lambda x: dict(latents=torch.zeros(2, 3, 16, 32, 32, dtype=torch.float16), video_frames=x[None], video_rows=torch.tensor([1]))
    out = {}
    for name, fuse in (("eager", False), ("compiled", True)):
        enc = VE.VideoEncoder("wan", "cpu", paths=Paths(wan_root()), chunk=4 if fuse else 2, fuse=fuse)
        net, plain = enc.net, enc.net._encode
        net._fp32 = P8.Encoder(Paths(wan_root()), "cpu", "float32").vae

        def broken(vae, x):                                          # float16 "overflows" on one picture
            z = plain(vae, x)
            return z * float("nan") if vae is net.vae and any(torch.equal(f, xs[2][0]) for f in x) else z
        net._encode = broken
        enc.warm()
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        want = [W.encode_video(batch(x), enc)["latents"] for x in xs]
        again = enc.fallbacks

        def finish(b):
            work = []
            return dict(W.encode_video(b, lambda f: enc.encode(f, work)), work=work)
        feed, it = DeviceFeed("cpu"), iter(xs)
        feed.line("robot", lambda: [batch(next(it))], finish=finish)
        got = [feed.next("robot")[1][0] for _ in xs]
        feed.close()
        assert all(torch.equal(g["latents"], w) and [n for n, _ in g["work"]] == [3] for g, w in zip(got, want)), name
        assert again == 1 and enc.fallbacks == 2 and float(want[2][1].abs().sum()) > 0 and torch.isfinite(want[2]).all()
        out[name] = dict(graphs_compiled_in_the_thread=int(torch._dynamo.utils.counters["stats"]["unique_graphs"] - graphs), fallbacks=enc.fallbacks - again)
        assert out[name]["graphs_compiled_in_the_thread"] == 0, out
    return out


TESTS = [test_wan, test_chunks, test_fused, test_ahead, test_sizes]


def main():
    report, ok = {}, True
    try:
        for t in TESTS:
            t0 = time.time()
            try:
                res = t()
                report[t.__name__] = dict(pass_=True, seconds=round(time.time() - t0, 1), **(res or {}))
            except AssertionError as e:
                ok = False
                report[t.__name__] = dict(pass_=False, error=repr(e)[:1500])
            print(t.__name__, json.dumps(report[t.__name__], default=str), flush=True)
    finally:
        if "root" in _ROOT:
            shutil.rmtree(_ROOT["root"], ignore_errors=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
