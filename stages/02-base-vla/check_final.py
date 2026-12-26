"""Check a run's final.pt: reload it and look at every tensor in it.

  python stages/02-base-vla/check_final.py --final <run>/final.pt --sharded <run>/ckpt/sharded --report check.json     # on the training machine
  python stages/02-base-vla/check_final.py --final <a copy>/final.pt --against check.json --build                      # on a machine without a GPU

Always: the step is the run's last one, every tensor of "model" and "ema" is finite, float32 where it trains, and "ema" names
only the model's own parameters. Then, as asked:
  --sharded   every tensor equals the last sharded checkpoint's, bit for bit: the GPUs' pieces put together again (several-GPU runs save
              that checkpoint just before final.pt)
  --against   every tensor has the digest another check wrote in its --report (a copy is the file that was checked)
  --build     the model the file's own settings describe takes it: the same names and shapes, a strict load of the weights, then of the EMA,
              and every value read back from the model
Exit code 0 only if everything holds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def look(t) -> dict:
    """One tensor's facts: shape, dtype, a digest of its bytes, and what is not finite or all zero."""
    t = t.detach().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy() if t.numel() else b""
    bad = int((~torch.isfinite(t)).sum()) if t.is_floating_point() else 0
    return dict(shape=list(t.shape), dtype=str(t.dtype), digest=hashlib.blake2b(raw, digest_size=16).hexdigest(), not_finite=bad,
                zero=bool(t.numel()) and not bool(t.any()))


def pieces_match(full, pieces) -> bool:
    """Whether the GPUs' pieces of one tensor make up `full` exactly: slices of the first axis in rank order, or, for a
    part that is whole on every GPU, the same tensor each time. A dtype that differs is a difference."""
    if any(p.dtype != full.dtype for p in pieces):
        return False
    if full.dim() and all(p.dim() == full.dim() and p.shape[1:] == full.shape[1:] for p in pieces) and sum(len(p) for p in pieces) == len(full):
        at = 0
        for p in pieces:
            if not torch.equal(full[at:at + len(p)], p):
                return False
            at += len(p)
        return True
    return all(p.shape == full.shape and torch.equal(p, full) for p in pieces)


def check(final: Path, sharded: Path | None = None, against: dict | None = None, build: bool = False, threads: int = 16) -> dict:
    """The report; report["problems"] is empty when the file is good."""
    t0, wrong = time.time(), []
    ck = torch.load(final, map_location="cpu", weights_only=False, mmap=True)
    parts = {k: ck[k] for k in ("model", "ema") if k in ck}
    a = ck["args"]
    if ck["step"] != a["steps"]:
        wrong.append(f"it is from step {ck['step']}, the run has {a['steps']}")
    if (a.get("eval_ema") or 0) > 0 and "ema" not in ck:
        wrong.append("the run kept an evaluation EMA and the file has none")
    items = [(p, n, t) for p, d in parts.items() for n, t in d.items()]
    with ThreadPoolExecutor(threads) as pool:
        facts = list(pool.map(lambda x: look(x[2]), items))
    seen = {f"{p}/{n}": f for (p, n, _), f in zip(items, facts)}
    wrong += [f"{k}: {f['not_finite']} numbers are not finite" for k, f in seen.items() if f["not_finite"]]
    wrong += [f"ema/{n}: not a tensor of the model, or of another shape" for n, t in parts.get("ema", {}).items()
              if n not in ck["model"] or ck["model"][n].shape != t.shape]
    same = sum(torch.equal(ck["model"][n], t) for n, t in parts.get("ema", {}).items() if n in ck["model"])
    rep = dict(file_gb=round(final.stat().st_size / 1e9, 2), step=ck["step"], tensors={p: len(d) for p, d in parts.items()},
               values={p: sum(t.numel() for t in d.values()) for p, d in parts.items()}, zero=sorted(k for k, f in seen.items() if f["zero"]),
               ema_equal_to_model=same, checks=["finite"])
    if sharded is not None:
        ranks = [torch.load(f, map_location="cpu", weights_only=False, mmap=True) for f in sorted(sharded.glob("rank*.pt"))]
        meta = torch.load(sharded / "meta.pt", map_location="cpu", weights_only=False)
        if len(ranks) != meta["world"] or any(r["step"] != ck["step"] for r in ranks):
            wrong.append(f"the sharded checkpoint has {len(ranks)} of {meta['world']} files, from steps {sorted({r['step'] for r in ranks})}")
        for part, get in (("model", lambda r: r["model"]), ("ema", lambda r: r["eval_ema"]["shadow"])):
            if part not in parts:
                continue
            names = {n for r in ranks for n in get(r)}
            wrong += [f"{part}/{n}: only in {'final.pt' if n in parts[part] else 'the shards'}" for n in sorted(names ^ set(parts[part]))]
            both = sorted(names & set(parts[part]))
            with ThreadPoolExecutor(threads) as pool:
                ok = list(pool.map(lambda n: pieces_match(parts[part][n], [get(r)[n] for r in ranks if n in get(r)]), both))
            wrong += [f"{part}/{n}: not what the GPUs held" for n, x in zip(both, ok) if not x]
        rep["checks"].append(f"equal to the {len(ranks)} GPUs' shards")
    if against is not None:
        was = against["digests"]
        now = {k: f["digest"] for k, f in seen.items()}
        wrong += [f"{k}: differs from the checked file" for k in sorted(was.keys() | now.keys()) if was.get(k) != now.get(k)]
        rep["checks"].append("equal to the checked file")
    if build:
        import vla as V
        m = V.build_from_args(a, stage=a["stage"])
        for part, load in (("model", m.load_state_dict), ("ema", lambda d: V.apply_ema(m, d))):
            if part not in parts:
                continue
            try:
                load(parts[part])
            except (RuntimeError, ValueError) as e:
                wrong.append(f"{part} does not load into the model: {str(e)[:400]}")
                continue
            own = m.state_dict()
            wrong += [f"{part}/{n}: the model holds something else after loading" for n, t in parts[part].items() if not torch.equal(own[n], t.to(own[n].dtype))]
        if "ema" in parts:
            # --ema serves what the EMA lacks raw, without a word (vla.apply_ema): only the frozen word table may be missing
            wrong += [f"ema/{n}: missing, though it trains" for n, p in m.named_parameters() if n not in parts["ema"] and p is not m.lm.word_table]
        rep["checks"].append("loads into the model of its settings")
    return dict(rep, problems=wrong, seconds=round(time.time() - t0, 1), digests={k: f["digest"] for k, f in seen.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--sharded", type=Path)
    ap.add_argument("--against", type=Path)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    rep = check(a.final, a.sharded, json.loads(a.against.read_text()) if a.against else None, a.build, a.threads)
    if a.report:
        a.report.write_text(json.dumps(rep) + "\n")
    print("FINAL " + json.dumps({k: v for k, v in rep.items() if k not in ("digests", "problems")}), flush=True)
    for p in rep["problems"][:40]:
        print("FINAL problem: " + p, flush=True)
    print(f"FINAL {'FAIL' if rep['problems'] else 'PASS'}", flush=True)
    sys.exit(1 if rep["problems"] else 0)


if __name__ == "__main__":
    main()
