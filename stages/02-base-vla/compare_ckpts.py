"""Do two sharded checkpoints (ckpt/sharded, several GPUs) hold the same state, bit for bit? For the resume check: a run
that was stopped and resumed against one that was not (modal/v2_preflight.py::verify).

  python stages/02-base-vla/compare_ckpts.py --a <run>/ckpt/sharded --b <other>/ckpt/sharded --report same.json

Compares, for every GPU's file: the weights, Adam's moments and step counts, the self-flow teacher, the evaluation EMA, the
value expert's slow copy, ranks and balance, and the random streams. Exit code 0 only if every number is the same. torch's own
random state is reported but does not count: each start of a DataLoader draws a number from it, so a resumed run has another
one, and nothing in training draws from it (every draw has its own generator, "gen", "vgen" and the draw numbers).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

SKIP = ("seconds",)      # the evaluation EMA's own clock
NOT_USED = "torch_rng"


def leaves(x, name=""):
    """(path, value) of every number, string and tensor of a nested dict or list."""
    if isinstance(x, dict):
        for k in x:
            if k not in SKIP:
                yield from leaves(x[k], f"{name}/{k}")
    elif isinstance(x, (list, tuple)):
        for k, v in enumerate(x):
            yield from leaves(v, f"{name}/{k}")
    else:
        yield name, x


def same(x, y) -> bool:
    if torch.is_tensor(x) or torch.is_tensor(y):
        return torch.is_tensor(x) and torch.is_tensor(y) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return np.array_equal(np.asarray(x), np.asarray(y))
    return type(x) is type(y) and x == y


def compare_file(pair) -> dict:
    a, b = (dict(leaves(torch.load(p, map_location="cpu", weights_only=False, mmap=True))) for p in pair)
    out = dict(file=Path(pair[0]).name, compared=0, tensors=0, numbers=0, only_in_one=sorted(set(a) ^ set(b))[:20], different=[],
               parts={})
    for k in a.keys() & b.keys():
        x, y = a[k], b[k]
        part = out["parts"].setdefault(k.split("/")[1], [0, 0])
        part[0] += 1
        out["compared"] += 1
        if torch.is_tensor(x):
            out["tensors"], out["numbers"] = out["tensors"] + 1, out["numbers"] + x.numel()
        if not same(x, y):
            part[1] += 1
            if k.split("/")[1] == NOT_USED:
                continue
            far = (float((x.float() - y.float()).abs().max()) if torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape
                   and x.numel() else None)
            out["different"].append([k, far])
    out["different"].sort(key=lambda d: -(d[1] or 0))
    return out


def compare(a: Path, b: Path, workers: int = 8) -> dict:
    ranks = sorted(p.name for p in a.glob("rank*.pt"))
    if not ranks or ranks != sorted(p.name for p in b.glob("rank*.pt")):
        return dict(same=False, why="not the same files")
    # spawn: Linux would fork, and a fork of a process whose torch threads have run can wait for ever (test_multigpu.py)
    with ProcessPoolExecutor(min(workers, len(ranks)), mp_context=multiprocessing.get_context("spawn")) as pool:
        files = list(pool.map(compare_file, [(str(a / n), str(b / n)) for n in ranks]))
    parts = {}
    for f in files:
        for k, (n, d) in f["parts"].items():
            p = parts.setdefault(k, [0, 0])
            p[0], p[1] = p[0] + n, p[1] + d
    bad = [f for f in files if f["different"] or f["only_in_one"]]
    return dict(same=not bad, files=len(files), tensors=sum(f["tensors"] for f in files), numbers=sum(f["numbers"] for f in files),
                parts={k: dict(compared=n, different=d) for k, (n, d) in sorted(parts.items())},
                different=sum(len(f["different"]) for f in files),
                first=[dict(file=f["file"], only_in_one=f["only_in_one"], different=f["different"][:8]) for f in bad[:3]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    o = ap.parse_args()
    r = compare(o.a, o.b, o.workers)
    if o.report:
        o.report.write_text(json.dumps(r, indent=1) + "\n")
    print("COMPARE " + json.dumps(r), flush=True)
    sys.exit(0 if r["same"] else 1)


if __name__ == "__main__":
    main()
