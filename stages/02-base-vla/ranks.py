"""Training on several GPUs of one machine (train.py --gpus N), with the same step as on one.

The step's micro-batches are dealt out: with 4 of them and 2 ranks, rank 0 computes the first and the
third, rank 1 the second and the fourth. Every loss is a sum divided by its count over the whole batch
(sum()), the gradients are added up over the ranks (add_gradients()), and then every rank takes the same
clip and optimiser step, so the weights stay equal; same_weights() checks that at every checkpoint. The
flow and video noise is drawn as on one GPU: a rank also draws, and throws away, the noise of the
micro-batches it does not compute (skip_noise()). So the data, the noise and the update are those of one
GPU, up to the rounding of a sum in another order (test_stage4.py). Two things differ: micro-batches that
are regrouped by length are regrouped within a rank, so a sample may get another sample's noise.

The process that was started is rank 0. It starts the others, writes every file, runs the validations
and takes the signals; if one process dies, all stop.
"""
from __future__ import annotations

import datetime as dt
import os
import socket
import subprocess
import sys
import threading
import time

import torch
import torch.distributed as dist
from torch.utils.data import Sampler

import vla as V


class Ranks:
    def __init__(self, world=1, device="cpu"):
        self.world, self.rank, self.device, self.children = world, int(os.environ.get("OPI_RANK", 0)), device, []
        if world == 1:
            return
        if self.rank == 0:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            os.environ.update(OPI_PORT=str(port))
            for r in range(1, world):
                self.children.append(subprocess.Popen([sys.executable, *sys.argv], env={**os.environ, "OPI_RANK": str(r)},
                                                      stdout=subprocess.DEVNULL, start_new_session=True))
        self.closing = False
        threading.Thread(target=self._watch, args=(os.getppid(),), daemon=True).start()
        if device == "cuda":
            torch.cuda.set_device(self.rank)
        # A validation or a checkpoint on rank 0 keeps the others waiting, so the limit is long; a dead
        # process is seen by _watch within seconds.
        dist.init_process_group("nccl" if device == "cuda" else "gloo", init_method=f"tcp://127.0.0.1:{os.environ['OPI_PORT']}",
                                rank=self.rank, world_size=world, timeout=dt.timedelta(hours=2))

    def _watch(self, parent):
        while not self.closing:
            time.sleep(2)
            dead = [c.returncode for c in self.children if c.poll() is not None]
            if self.closing:
                return
            if any(dead) or (self.rank and os.getppid() != parent):
                print(f"rank {self.rank}: another process stopped ({dead or 'rank 0'}); stopping", file=sys.stderr, flush=True)
                for c in self.children:
                    c.kill()
                os._exit(1)

    def sum(self, *xs):
        """Each number, added up over the ranks."""
        if self.world == 1:
            return xs
        t = torch.tensor([float(x) for x in xs], dtype=torch.float64, device=self.device)
        dist.all_reduce(t)
        return tuple(t.tolist())

    def gather(self, xs):
        """The ranks' lists of whole numbers, one after another: [rank 0's list, rank 1's, ...]."""
        if self.world == 1:
            return [list(xs)]
        t = torch.tensor(list(xs), dtype=torch.int64, device=self.device)
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t)
        return [o.tolist() for o in out]

    def add_gradients(self, params):
        """Every .grad becomes the sum over the ranks. A parameter without one on some rank counts as zero
        there; without one on every rank it keeps none."""
        if self.world == 1:
            return
        have = torch.tensor([p.grad is not None for p in params], dtype=torch.int32, device=self.device)
        dist.all_reduce(have, op=dist.ReduceOp.MAX)
        work = []
        for p, h in zip(params, have.tolist()):
            if h:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                work.append(dist.all_reduce(p.grad, async_op=True))
        for w in work:
            w.wait()

    def agree(self, why):
        """A stop on any rank stops all of them."""
        if self.world == 1:
            return why
        some = self.sum(bool(why))[0]
        return why or ("another rank stops" if some else None)

    def same_weights(self, module):
        """Stops the run if the ranks' weights are not bit-identical (a sum and a sum of squares of each)."""
        if self.world == 1:
            return
        with torch.no_grad():
            t = torch.stack([torch.stack([p.double().sum(), p.double().square().sum()]) for p in module.parameters()])
        ref = t.clone()
        dist.broadcast(ref, 0)
        bad = self.sum(int((ref != t).any(1).sum()))[0]
        if bad:
            raise SystemExit(f"the ranks' weights differ in {int(bad)} tensors")

    def close(self):
        if self.world > 1:
            self.sum(0)
            self.closing = True
            dist.destroy_process_group()
            for c in self.children:
                c.wait(timeout=120)


class Dealt(Sampler):
    """The blocks of a sampler that are this rank's: blocks number rank, rank + world, ..."""

    def __init__(self, inner, block, rank, world):
        self.inner, self.block, self.rank, self.world = inner, block, rank, world

    def __iter__(self):
        for n, x in enumerate(self.inner):
            if n // self.block % self.world == self.rank:
                yield x


def skip_noise(n, n_cached, gen, vgen):
    """Draw what VLA.robot_loss draws for a micro-batch of n samples, n_cached of them with latents."""
    if not n:
        return
    torch.randn((n, V.CHUNK, V.ACT_DIM), generator=gen)
    V.S1.sample_tau(n, gen)
    if vgen is not None and n_cached:
        frames = len(V.VIDEO_OFFSETS)
        torch.randn((n_cached, frames, V.LAT_C, V.LAT_SIDE, V.LAT_SIDE), generator=vgen)
        for _ in range(2):
            V.sample_video_tau(n_cached, vgen, 3.0)
        torch.rand(n_cached, frames * V.N_PER_FRAME, generator=vgen)
