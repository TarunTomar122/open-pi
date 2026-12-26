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
"""One FAST tokenizer for every robot of run v2 (V2.md, section 2), with a per-robot check.

Run v2 trains on several robots with different numbers of action dimensions. We first fit ONE
shared byte-pair vocabulary of 1,024 codes on a mix of every robot's normalised 8-step chunks,
each chunk at its own width (FAST's cosine transform runs along time, so a 6-number and a 14-number
chunk share one vocabulary, as FAST+ does). Then we check it on every robot's held-out chunks: the
largest round-trip error must stay under 0.15 (normalised units) and the share of chunks with more
than 48 codes (left out of the FAST loss) under 2%. Only a robot that fails gets its own tokenizer,
fitted on its chunks alone and checked the same way; the model tells the robots apart by the
embodiment tag in the prompt. The result is a folder with the shared tokenizer, any per-robot
ones, and tokenizers.json, which maps each robot to its tokenizer and holds every check. --by-source N
checks N held-out chunks of every source apart as well, with its robot's tokenizer.

Run from the repo root (on the training machine, once the v2 data is packed):
  uv run stages/02-base-vla/fast_refit.py --chunks <module>:<function>
  uv run stages/02-base-vla/fast_refit.py --chunks synthetic --out /some/folder     # a quick try

--chunks names a function(split=, n=, seed=) that returns {robot: float32 [N, T, D]} chunks,
normalised with that robot's own statistics, for split "train" or "val"; T is 8, or fewer for a
robot whose chunk covers fewer steps (Fractal's 5 with the loader's OPI_V2_FAST_STEPS=valid); the
cosine transform runs along time, so lengths can differ as widths do. "bridge" gives Bridge alone
and "synthetic" gives made-up robots (the test). MultiFast(folder) encodes and decodes by robot, at
the robot's own width and steps (tokenizers.json). With the v2 loader, run it once after every
load-time option of the run is set (v2_frames.chunks reads the same environment as training).
tokenizers.json records what the fit saw ("fitted_on", fast_record.py): the tags, the FAST steps, the
action clip and scale (OPI_V2_ACTION_SCALE), the SO-100 targets (relative or not, and the five degrees that scale them:
OPI_V2_SO100_RELATIVE and _SCALE, load_options.SO100_SCALE) and each source's action statistics. train.py refuses the folder if
any of them differs.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_record  # noqa: E402
import fast_tokens as FT  # noqa: E402

MAX_ERROR, MAX_LONG = 0.15, 0.02        # the per-robot check: round-trip error, share over the cap (FT.MAX_CODES)


# ---------- Chunks ----------
def synthetic_chunks(split="train", n=20_000, seed=0, robots=None):
    """Made-up normalised chunks: smooth random walks at widths 7, 6 and 14 (a WidowX-, an SO-100-
    and a two-arm-like robot), and "odd", whose chunks are a few fixed high-frequency patterns,
    which a vocabulary fitted mostly on smooth motion codes poorly and its own vocabulary codes well."""
    rng = np.random.default_rng((seed, 0 if split == "train" else 1))
    robots = robots or dict(arm7=7, arm6=6, bimanual14=14, odd=11)
    patterns = np.random.default_rng(123).uniform(-1.0, 1.0, (4, FT.CHUNK, 11))      # the same in both splits
    out = {}
    for name, d in robots.items():
        if name == "odd":
            out[name] = patterns[rng.integers(0, len(patterns), n)].astype(np.float32)
            continue
        start = rng.uniform(-0.8, 0.8, (n, 1, d))
        vel = rng.normal(0, 0.08, (n, 1, d)) + np.cumsum(rng.normal(0, 0.02, (n, FT.CHUNK, d)), 1)
        out[name] = np.clip(start + np.cumsum(vel, 1), -1, 1).astype(np.float32)
    return out


def run_scale() -> str:
    """The run's OPI_V2_ACTION_SCALE, as the v2 loader reads it (Bridge alone has no loader to ask)."""
    sys.path.append(str(HERE.parent / "06-v2-data"))
    from load_options import action_scale
    return action_scale(os.environ.get("OPI_V2_ACTION_SCALE"))


def bridge_chunks(split="train", n=200_000, seed=0, root=None, action_clip=1.0, action_scale="range"):
    sys.path.insert(1, str(FT.REPO / "stages" / "00-set-the-table" / "data"))
    from loader import BridgeFrames
    ds = BridgeFrames(split, root=root, action_clip=action_clip, action_scale=action_scale)
    idx = np.sort(np.random.default_rng((seed, split == "val")).choice(len(ds), min(n, len(ds)), replace=False))
    return {"widowx": FT.chunks_of(ds, idx)}


def load_chunks(spec, split, n, seed, root=None, action_clip=2.0, **kw):
    if spec == "synthetic":
        return synthetic_chunks(split, n, seed)
    if spec == "bridge":
        return bridge_chunks(split, n, seed, root, action_clip, run_scale())
    mod, fn = spec.split(":")
    fn = getattr(importlib.import_module(mod), fn)
    if "action_clip" in inspect.signature(fn).parameters:
        kw["action_clip"] = action_clip
    return fn(split=split, n=n, seed=seed, **kw)


def fitted_on(spec, root=None, action_clip=2.0):
    """The record of the fit for tokenizers.json (fast_record.py), or None for chunks that cannot say (train.py then
    refuses the tokenizer)."""
    if spec == "bridge":
        sys.path.insert(1, str(FT.REPO / "stages" / "00-set-the-table" / "data"))
        from loader import Normaliser, Paths, load_stats
        how = run_scale()
        return dict(action_clip=float(action_clip), action_scale=how,
                    stats=dict(bridge=fast_record.bridge_hash(Normaliser(load_stats(Paths(root)), action_scale=how))))
    fn = getattr(importlib.import_module(spec.split(":")[0]), "fast_fitted_on", None) if ":" in spec else None
    return None if fn is None else fn(action_clip=action_clip)


# ---------- Fit and check ----------
def mix(chunks, n_fit, weights=None, seed=0):
    """A fit set of about n_fit chunks: each robot's share follows weights (equal by default), as
    many as it has at most; the list mixes widths."""
    names = sorted(chunks)
    w = np.array([float((weights or {}).get(k, 1.0)) for k in names])
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    out = []
    for k, share in zip(names, w):
        c = chunks[k]
        take = min(len(c), max(1, int(round(share * n_fit))))
        out += [x.astype(np.float64) for x in c[rng.choice(len(c), take, replace=False)]]
    order = rng.permutation(len(out))
    return [out[i] for i in order]


def fit(data, scale=10.0, vocab=FT.VOCAB, action_clip=0.0):
    """FAST's own fit, but without the byte-level tokenizer's text rule, which never joins a digit, a letter and a
    punctuation mark into one code. FAST writes each cosine number as the character chr(number - lowest), so that rule
    cuts a chunk wherever the numbers cross such a border. Actions clipped at 2 have the lowest number -57, which makes
    zero a "9" and one a ":": every change of sign was a cut, and the same motion took 20% more codes than at clip 1.

    Also with every cosine number the actions can reach in the vocabulary, as one tiny chunk each. A number that the fit's sample
    does not hold has no code: it is dropped from a chunk without a word, and the chunk decodes to nothing. A joint held at
    the clip for all 8 steps is that rare (1 in 40,000 SO-100 chunks, relative targets). action_clip: the run's, up to
    which an action can go although the sample may not (0: up to the sample's largest)."""
    from tokenizers import ByteLevelBPETokenizer, pre_tokenizers

    def whole():
        bpe = ByteLevelBPETokenizer()
        bpe._tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        return bpe
    most = max(float(action_clip), *(float(np.abs(x).max()) for x in data))
    top = int(np.around(most * scale * FT.CHUNK ** 0.5))      # a constant chunk's one number, the largest there is
    data = [*data, *(np.full((FT.CHUNK, 1), k / scale / FT.CHUNK ** 0.5) for k in range(-top, top + 1))]
    cls = FT.fast_class()
    mod = sys.modules[cls.__module__]
    was, mod.ByteLevelBPETokenizer = mod.ByteLevelBPETokenizer, whole
    try:
        with redirect_stdout(io.StringIO()):
            return cls.fit(data, scale=scale, vocab_size=vocab)
    finally:
        mod.ByteLevelBPETokenizer = was


def roundtrip(proc, chunks):
    """decode(encode(chunk)) against the chunk, at the robot's own width."""
    T, D = chunks.shape[1:]
    codes = [list(proc(c.astype(np.float64)[None])[0]) for c in chunks]
    lens = np.array([len(c) for c in codes])
    buf = io.StringIO()
    with redirect_stdout(buf):
        dec = proc.decode(codes, time_horizon=T, action_dim=D)
    err = np.abs(dec - chunks)
    per = err.max(axis=(1, 2))
    return dict(chunks=int(len(chunks)), dim=int(D), max_error=float(err.max()), p99_chunk_max_error=float(np.quantile(per, 0.99)),
                mean_error=float(err.mean()), decode_failures=int(buf.getvalue().count("Error decoding tokens")),
                codes_mean=float(lens.mean()), codes_p95=float(np.quantile(lens, 0.95)), codes_max=int(lens.max()),
                share_over_cap=float(np.mean(lens > FT.MAX_CODES)))


def passes(c, max_error=MAX_ERROR, max_long=MAX_LONG):
    return c["max_error"] < max_error and c["share_over_cap"] < max_long and c["decode_failures"] == 0


def refit(train, val, out, scale=10.0, vocab=FT.VOCAB, n_fit=200_000, weights=None, max_error=MAX_ERROR,
          max_long=MAX_LONG, seed=0, log=print, record=None, action_clip=0.0):
    """Fit the shared tokenizer on the mix, check each robot, and fit a robot's own tokenizer only
    where the shared one fails. Writes out/shared, out/robot-<name> and out/tokenizers.json, with record
    (fitted_on) in it as "fitted_on". action_clip: the run's (fit)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shared = fit(mix(train, n_fit, weights, seed), scale, vocab, action_clip)
    shared.save_pretrained(str(out / "shared"))
    man = dict(scale=scale, vocab=vocab, max_error=max_error, max_long=max_long, n_fit=n_fit, seed=seed,
               weights=weights or "equal", fitted_on=record, robots={})
    for name in sorted(val):
        c = roundtrip(shared, val[name])
        r = dict(dim=int(val[name].shape[-1]), steps=int(val[name].shape[1]), tokenizer="shared", check_shared=c,
                 passes=passes(c, max_error, max_long))
        log(f"{name}: shared max error {c['max_error']:.3f}, over {FT.MAX_CODES} codes {c['share_over_cap']:.1%}, "
            f"mean codes {c['codes_mean']:.1f} -> {'pass' if r['passes'] else 'fail'}")
        if not r["passes"]:
            own = fit(mix({name: train[name]}, n_fit, None, seed), scale, vocab, action_clip)
            own.save_pretrained(str(out / f"robot-{name}"))
            c2 = roundtrip(own, val[name])
            r.update(tokenizer=f"robot-{name}", check_own=c2, passes=passes(c2, max_error, max_long))
            log(f"{name}: own max error {c2['max_error']:.3f}, over {FT.MAX_CODES} codes {c2['share_over_cap']:.1%}, "
                f"mean codes {c2['codes_mean']:.1f} -> {'pass' if r['passes'] else 'FAIL: needs another scale or a look'}")
        man["robots"][name] = r
    man["seconds"] = round(time.time() - t0, 1)
    man["all_pass"] = all(r["passes"] for r in man["robots"].values())
    (out / "tokenizers.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def check_sources(folder, val, max_error=MAX_ERROR, max_long=MAX_LONG, log=print):
    """The same check for every source apart: {(source, robot tag): chunks} coded with that robot's tokenizer. A
    small source's failure would be lost in its robot's average. Adds "sources" to tokenizers.json, and a
    source that fails clears all_pass."""
    mf = MultiFast(folder)
    man, mf.manifest["sources"] = mf.manifest, {}
    for (name, robot), c in sorted(val.items()):
        r = roundtrip(mf.proc(robot), c)
        ok = passes(r, max_error, max_long)
        man["sources"].setdefault(name, {})[robot] = dict(tokenizer=man["robots"][robot]["tokenizer"], check=r, passes=ok)
        log(f"{name} ({robot}): max error {r['max_error']:.3f}, over {FT.MAX_CODES} codes {r['share_over_cap']:.2%}, "
            f"mean codes {r['codes_mean']:.1f} -> {'pass' if ok else 'FAIL'}")
        man["all_pass"] = man["all_pass"] and ok
    (Path(folder) / "tokenizers.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


class MultiFast:
    """Encode and decode by robot with a refit folder. Loaded lazily (picklable for DataLoader workers)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "tokenizers.json").read_text())
        self._procs = {}

    def proc(self, robot):
        name = self.manifest["robots"][robot]["tokenizer"]
        if name not in self._procs:
            self._procs[name] = FT.fast_class().from_pretrained(str(self.folder / name))
        return self._procs[name]

    def encode(self, chunk, robot) -> list[int]:
        return list(self.proc(robot)(np.asarray(chunk, np.float64)[None])[0])

    def decode(self, codes_list, robot) -> np.ndarray:
        r = self.manifest["robots"][robot]
        return self.proc(robot).decode([list(c) for c in codes_list], time_horizon=int(r.get("steps", FT.CHUNK)),
                                       action_dim=r["dim"])

    def __getstate__(self):
        return {"folder": self.folder, "manifest": self.manifest, "_procs": {}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", default="synthetic", help="bridge, synthetic, or <module>:<function>")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None, help="default: <data root>/derived/fast/v2-scale<s>-v1024")
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--action-clip", type=float, default=2.0, help="the run's train.py --action-clip (2 under --recipe v2)")
    ap.add_argument("--fit-chunks", type=int, default=200_000)
    ap.add_argument("--check-chunks", type=int, default=10_000)
    ap.add_argument("--weights", default=None, help="JSON {robot: weight} for the fit mix (default: equal)")
    ap.add_argument("--by-source", type=int, default=0,
                    help="also check this many held-out chunks of every source apart (a --chunks function that takes "
                         "by=\"source\", as v2_frames:chunks does)")
    ap.add_argument("--max-error", type=float, default=MAX_ERROR)
    ap.add_argument("--max-long", type=float, default=MAX_LONG)
    a = ap.parse_args()
    if a.out is None:
        from common import Paths
        a.out = str(Paths(a.data_root).root / "derived" / "fast" / f"v2-scale{a.scale:g}-v{FT.VOCAB}")
    record = fitted_on(a.chunks, a.data_root, a.action_clip)      # before the chunks are read
    train = load_chunks(a.chunks, "train", a.fit_chunks, 0, a.data_root, a.action_clip)
    val = load_chunks(a.chunks, "val", a.check_chunks, 1, a.data_root, a.action_clip)
    man = refit(train, val, a.out, a.scale, FT.VOCAB, a.fit_chunks, json.loads(a.weights) if a.weights else None,
                a.max_error, a.max_long, record=record, action_clip=a.action_clip)
    if a.by_source:
        man = check_sources(a.out, load_chunks(a.chunks, "val", a.by_source, 2, a.data_root, a.action_clip, by="source"),
                            a.max_error, a.max_long)
    print(json.dumps({k: (v["tokenizer"], v["passes"]) for k, v in man["robots"].items()}, indent=1))
    print("all robots pass" + (" and all sources" if a.by_source else "") if man["all_pass"] else "a robot or source fails: see tokenizers.json")
    sys.exit(0 if man["all_pass"] else 1)


if __name__ == "__main__":
    main()
