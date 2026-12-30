# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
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
"""How much of a frozen encoder's change is pixel noise, and how much motion it holds: V-JEPA 2 (last layer and layer 12) against V-JEPA 2.1, on real Bridge frames
through the code of training (jepa_future.JepaEncoder: 64 tokens a frame, the change z(t + 8) - z(t)).

  uv run tools/check_vjepa21_noise.py --root $OPI_DATA            # under a minute on an A100, with the weights fetched before (--fetch)
  uv run tools/check_vjepa21_noise.py --root $OPI_DATA --speed 1  # also --jepa-compile and --jepa-async-stream on this GPU: same numbers? any faster?

  noise +-1    |z(x + noise) - z(x)|^2 over |z(t + 8) - z(t)|^2, where noise is -1, 0 or +1 grey level on every colour value of the same frame. Lower is better
  noise, real  the share of the change that is one frame's own noise in real video: 2 x 2/3 |z(t + 8) - mean of its neighbours|^2 over the change. An upper limit:
               motion that speeds up or slows down counts too
  still 80%    the first, over the cells that change least. moving 20%: over the others
  motion R2    how well a linear map (ridge, its strength chosen on a fifth of the training episodes) reads the net x, y, z action of the 8 steps from the
               change, on episodes it has not seen. Higher is better
"""
import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "stages" / "02-base-vla"), str(REPO / "stages" / "00-set-the-table" / "data")]
import jepa_future as J  # noqa: E402

OLD, NEW = J.DEFAULT_MODEL, "apiantonio/vjepa2.1-vit-large-384"
ARMS = {"2.0, last layer": (OLD, 0, 0), "2.0, layer 12": (OLD, 12, 0), "2.1, last layer": (NEW, 0, 0), "2.1, layer 12": (NEW, 12, 0),
        "2.1 at 256, last": (NEW, 0, 256), "2.1 at 256, layer 12": (NEW, 12, 256)}
STEPS, AT = 8, (0, 7, 8, 9)               # the frames of a window


def windows(root, episodes, per):
    """(frames uint8 [windows, 4, 256, 256, 3], net action [windows, 3], episode [windows]) from the Bridge store."""
    from loader import BridgeFrames
    f, rng = BridgeFrames("train", root=root, normalise=False), np.random.default_rng(0)
    starts = np.flatnonzero(f.frame == 0)
    starts = starts[f.row_len[starts] > AT[-1] + per]
    x, act, ep = [], [], []
    for s in rng.permutation(starts)[:episodes]:
        for t in rng.choice(f.row_len[s] - AT[-1], per, replace=False):
            x.append([f.store.image(int(f.chunk[i]), int(f.offset[i]), int(f.size[i])) for i in s + t + np.array(AT)])
            act.append(f.action[s + t:s + t + STEPS, :3].sum(0))
            ep.append(int(f.ep[s]))
    return torch.from_numpy(np.array(x)), torch.from_numpy(np.array(act)), np.array(ep)


def unpack(path):
    """The same from a file: jpeg (bytes), action and episode, so that it runs without the store."""
    from PIL import Image
    d = np.load(path, allow_pickle=False)
    at = np.r_[0, np.cumsum(d["size"].ravel())]
    x = [np.array(Image.open(io.BytesIO(d["jpeg"][a:b].tobytes())).convert("RGB")) for a, b in zip(at, at[1:])]
    return torch.from_numpy(np.array(x)).unflatten(0, (-1, len(AT))), torch.from_numpy(d["action"]), d["episode"]


def motion_r2(d, act, ep):
    """R2 over held-out episodes (a fifth), by ridge regression on the inner products of the changes."""
    x, y = d.flatten(1).double(), act.double().to(d.device)
    names = np.random.default_rng(1).permutation(np.unique(ep))
    part = {e: 5 * i // len(names) for i, e in enumerate(names)}
    part = torch.tensor([part[e] for e in ep], device=d.device)
    test, tune, fit = part == 0, part == 1, part > 1

    def score(train, held, lam):
        m, c = x[train].mean(0), y[train].mean(0)
        a, b = x[train] - m, x[held] - m
        k = a @ a.T
        w = torch.linalg.solve(k + lam * k.diagonal().mean() * torch.eye(len(k), device=k.device, dtype=k.dtype), y[train] - c)
        return float(1 - (y[held] - c - b @ a.T @ w).pow(2).sum() / (y[held] - y[held].mean(0)).pow(2).sum())
    lam = max((10.0 ** e for e in range(-4, 4)), key=lambda v: score(fit, tune, v))
    return score(~test, test, lam), lam


def measure(enc, x, act, ep, noise):
    z = enc(x.flatten(0, 1)).unflatten(0, x.shape[:2])
    d = z[:, 2] - z[:, 0]
    size, off = d.pow(2).sum(-1), (enc((x[:, 0].short() + noise).clamp(0, 255).to(torch.uint8)) - z[:, 0]).pow(2).sum(-1)      # [windows, tokens]
    own = (z[:, 2] - (z[:, 1] + z[:, 3]) / 2).pow(2).sum(-1)
    top = torch.zeros_like(size, dtype=torch.bool).scatter_(1, size.topk(round(0.2 * size.shape[1]), dim=1).indices, True)
    r2, lam = motion_r2(d.cpu() if d.device.type == "mps" else d, act, ep)
    share = lambda a, m: float(a[m].sum() / size[m].sum())
    every = torch.ones_like(top)
    return dict(noise=share(off, every), real=4 / 3 * share(own, every), still=share(off, ~top), moving=share(off, top), r2=r2, lam=lam, change=float(size.mean() / d.shape[-1]))


def speed(x, device, model, layer):
    """The two flags on this GPU: the features' largest difference, and seconds for one micro-batch's 96 frames. For the stream: beside a stand-in for the step (attention and
    matrix products that keep the GPU busy about as long as the encoder does)."""
    def clock(f, n=5):
        out = []
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            f()
            torch.cuda.synchronize()
            out.append(time.perf_counter() - t0)
        return min(out)
    frames = x.flatten(0, 1)[:96].to(device)
    plain = J.JepaEncoder(model, 64, device, layer=layer)
    fast = J.JepaEncoder(model, 64, device, layer=layer, compiled=True)
    want, got = plain(frames), fast(frames)
    a, b = clock(lambda: plain(frames)), clock(lambda: fast(frames))
    print(f"  --jepa-compile: {'on' if fast.fast is not None else 'gave up'}; off by {float((got - want).norm() / want.norm()):.2e} of the features; {1000 * a:.0f} -> {1000 * b:.0f} ms", flush=True)
    m = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)

    def work(n):
        y = m
        for _ in range(n):
            y = (m @ y) * 1e-2
        return y
    n = max(1, round(a / clock(lambda: work(20)) * 20))
    b0 = dict(ids=torch.zeros(32, 1, device=device), has_video=torch.ones(32, dtype=torch.bool, device=device), video_frames=frames.unflatten(0, (32, 3)), video_rows=torch.arange(32, device=device))
    side = J.Beside(device)

    def step(stream):
        t = J.with_targets(b0, plain, stream=stream)
        y = work(n)
        return J.ready(t["jepa_delta"]).float().pow(2).sum() + 0 * y.float().sum()
    same = all(torch.equal(J.ready(J.with_targets(b0, plain, stream=side)["jepa_delta"]), J.with_targets(b0, plain)["jepa_delta"]) for _ in range(20))
    print(f"  --jepa-async-stream: the same bits in 20 tries: {same}; encoder and stand-in step {1000 * clock(lambda: step(None)):.0f} -> {1000 * clock(lambda: step(side)):.0f} ms", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="the data folder (its datasets/bridge_jpeg is read); none: $OPI_DATA")
    ap.add_argument("--pack", default=None, help="a file of windows in the place of the store")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--per", type=int, default=2, help="windows an episode")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--arms", default="", help="a part of the names, such as '2.1'; none: all")
    ap.add_argument("--speed", type=int, default=0, choices=[0, 1])
    ap.add_argument("--fetch", action="store_true", help="download the two encoders' pinned files and stop")
    a = ap.parse_args()
    if a.fetch:
        for m in (OLD, NEW):
            J.fetch(m)
        return
    t0 = time.time()
    x, act, ep = unpack(a.pack) if a.pack else windows(a.root, a.episodes, a.per)
    act = (act - act.mean(0)) / act.std(0)
    noise = torch.randint(-1, 2, x[:, 0].shape, generator=torch.Generator().manual_seed(0), dtype=torch.int16)
    print(f"{len(x)} windows of {len(set(ep.tolist()))} episodes, read in {time.time() - t0:.0f} s; on {a.device}", flush=True)
    print(f"{'':22}{'noise +-1':>10}{'still 80%':>11}{'moving 20%':>12}{'noise, real':>13}{'motion R2':>11}{'ridge':>8}{'change':>8}{'frames/s':>10}")
    for name, (model, layer, side) in ARMS.items():
        if a.arms not in name:
            continue
        enc = J.JepaEncoder(model, 64, a.device, layer=layer, side=side)
        enc(x[:2, 0])
        t = time.time()
        r = measure(enc, x, act, ep, noise)
        print(f"{name:22}{r['noise']:10.1%}{r['still']:11.1%}{r['moving']:12.1%}{r['real']:13.1%}{r['r2']:11.3f}{r['lam']:8.0e}{r['change']:8.3f}{5 * len(x) / (time.time() - t):10.0f}", flush=True)
        del enc
    if a.speed and torch.device(a.device).type == "cuda":
        for model, layer in ((OLD, 0), (OLD, 12), (NEW, 0)):
            print(f"{model}, {'layer 12' if layer else 'last layer'}:")
            speed(x, a.device, model, layer)
    print(f"{time.time() - t0:.0f} s in all")


if __name__ == "__main__":
    main()
