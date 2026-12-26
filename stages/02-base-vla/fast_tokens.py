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
"""The FAST action tokenizer for stage 2b (docs/architecture.md, section 6.2).

FAST turns an 8 x 7 chunk of normalised actions into a short list of codes: a discrete cosine
transform along time, rounding of the coefficients times a scale, then byte-pair encoding. This
script uses the public code of `physical-intelligence/fast` (its UniversalActionProcessor, pinned to
one commit) and fits a new byte-pair vocabulary of 1,024 codes on chunks of the Bridge training
split, as the architecture asks. The fitted tokenizer is saved under $OPI_DATA/derived/fast/scale<s>-v1024/.

Run from the repo root:
  uv run stages/02-base-vla/fast_tokens.py fit      # fit on training chunks, then check on validation chunks
  uv run stages/02-base-vla/fast_tokens.py check    # only the round-trip check

The check is check 4 of architecture.md, section 6.6: decode(encode(chunk)) against the chunk on
up to 10,000 validation chunks, the largest error, the share of chunks with more than 48 codes
(left out of the FAST loss), and decoding failures. The rounding sets the error. The public scale
of 10 rounds each cosine coefficient to a step of 0.1, which allows errors near 0.1 in normalised
units, above the 0.02 bound of the check; a larger scale lowers the error and makes the code lists
longer. We keep the public scale of 10 until the check has run on the Bridge training split, and
choose the scale (--scale here, --fast-scale in train.py) from its numbers before stage 2b.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(1, str(REPO / "stages" / "00-set-the-table" / "data"))
from common import REVISIONS, Paths  # noqa: E402

FAST_REPO = "physical-intelligence/fast"
VOCAB, CHUNK, ACT_DIM, MAX_CODES = 1024, 8, 7, 48


def fast_class():
    """The public processor class, from the pinned commit (downloaded once, then cached)."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    return get_class_from_dynamic_module("processing_action_tokenizer.UniversalActionProcessor", FAST_REPO,
                                         revision=REVISIONS[FAST_REPO])


def default_dir(paths: Paths, scale: float, action_clip: float = 1.0, action_scale: str = "range") -> Path:
    clip = "" if action_clip == 1 else f"-clip{action_clip:g}"
    return paths.root / "derived" / "fast" / f"scale{scale:g}-v{VOCAB}{clip}{'' if action_scale == 'range' else '-sym'}"


def fitted_clip(folder) -> float:
    """Where the actions were clipped that a tokenizer was fitted on (fit.json; before 25 Dec always 1)."""
    return float(json.loads((Path(folder) / "fit.json").read_text()).get("action_clip", 1.0))


def fitted_scale(folder) -> str:
    """How those actions were scaled (loader.Normaliser's action_scale; before 26 Dec always range)."""
    return json.loads((Path(folder) / "fit.json").read_text()).get("action_scale", "range")


class Fast:
    """Encode chunks to codes and back. Loaded lazily, so it can be handed to DataLoader workers."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self._proc = None

    @property
    def proc(self):
        if self._proc is None:
            self._proc = fast_class().from_pretrained(str(self.folder))
        return self._proc

    def encode(self, chunk: np.ndarray) -> list[int]:
        return list(self.proc(np.asarray(chunk, np.float64)[None])[0])

    def decode(self, codes_list) -> np.ndarray:
        return self.proc.decode([list(c) for c in codes_list], time_horizon=CHUNK, action_dim=ACT_DIM)

    def __getstate__(self):          # send only the folder to worker processes
        return {"folder": self.folder, "_proc": None}


def chunks_of(ds, idx) -> np.ndarray:
    """Normalised 8-action chunks at the given rows of a BridgeFrames split, padded past the
    episode end as the loader does (loader.delta_chunk)."""
    from loader import delta_chunk
    out = np.empty((len(idx), CHUNK, ACT_DIM), np.float32)
    for n, i in enumerate(idx):
        s, L, j = int(ds.row_start[i]), int(ds.row_len[i]), int(ds.frame[i])
        out[n] = ds.norm.action(delta_chunk(ds.action, s, L, j, CHUNK))
    return out


def roundtrip(fast: Fast, chunks: np.ndarray) -> dict:
    import io
    from contextlib import redirect_stdout
    codes = [fast.encode(c) for c in chunks]
    lens = np.array([len(c) for c in codes])
    buf = io.StringIO()
    with redirect_stdout(buf):              # the public decoder prints each failure
        dec = fast.decode(codes)
    failed = buf.getvalue().count("Error decoding tokens")
    err = np.abs(dec - chunks)
    per_chunk = err.max(axis=(1, 2))
    return dict(chunks=int(len(chunks)), max_error=float(err.max()), p99_chunk_max_error=float(np.quantile(per_chunk, 0.99)),
                mean_error=float(err.mean()), max_error_per_dim=[round(float(x), 5) for x in err.max(axis=(0, 1))],
                share_below_0_02=float(np.mean(per_chunk < 0.02)), decode_failures=int(failed),
                codes_mean=float(lens.mean()), codes_p95=float(np.quantile(lens, 0.95)), codes_max=int(lens.max()),
                share_over_cap=float(np.mean(lens > MAX_CODES)), passes_0_02=bool(err.max() < 0.02))


def fit(paths: Paths, scale=10.0, n_fit=200_000, n_check=10_000, seed=0, out=None, action_clip=1.0, action_scale="range") -> Path:
    from loader import BridgeFrames
    out = Path(out or default_dir(paths, scale, action_clip, action_scale))
    train = BridgeFrames("train", root=paths.root, action_clip=action_clip, action_scale=action_scale)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(train), min(n_fit, len(train)), replace=False))
    t0 = time.time()
    data = chunks_of(train, idx)
    proc = fast_class().fit(list(data.astype(np.float64)), scale=scale, vocab_size=VOCAB)
    out.mkdir(parents=True, exist_ok=True)
    proc.save_pretrained(str(out))
    info = dict(fast_repo=FAST_REPO, revision=REVISIONS[FAST_REPO], scale=scale, vocab=VOCAB, fit_chunks=int(len(idx)),
                fit_frames_total=int(len(train)), seed=seed, action_clip=float(action_clip), min_token=int(proc.min_token), seconds=round(time.time() - t0, 1))
    if action_scale != "range":
        info["action_scale"] = action_scale
    info["check"] = check(paths, out, n_check, seed, action_clip, action_scale)
    (out / "fit.json").write_text(json.dumps(info, indent=1) + "\n")
    return out


def check(paths: Paths, folder, n=10_000, seed=0, action_clip=1.0, action_scale="range") -> dict:
    from loader import BridgeFrames
    val = BridgeFrames("val", root=paths.root, action_clip=action_clip, action_scale=action_scale)
    idx = np.sort(np.random.default_rng(seed + 1).choice(len(val), min(n, len(val)), replace=False))
    return roundtrip(Fast(folder), chunks_of(val, idx))


def ensure(paths: Paths, scale=10.0, folder=None, action_clip=1.0, action_scale="range") -> Path:
    """The fitted tokenizer's folder, fitting it first if it is not there yet. One fitted on actions clipped
    elsewhere is refused: it has no codes for the numbers beyond its own clip. So is one fitted on another action scale."""
    folder = Path(folder or default_dir(paths, scale, action_clip, action_scale))
    if not (folder / "fit.json").exists():
        print(f"fitting the FAST tokenizer into {folder.name} (scale {scale:g}, vocabulary {VOCAB})", flush=True)
        fit(paths, scale=scale, out=folder, action_clip=action_clip, action_scale=action_scale)
    if fitted_clip(folder) != action_clip:
        raise SystemExit(f"the FAST tokenizer {folder.name} was fitted on actions clipped at {fitted_clip(folder):g}, this run "
                         f"clips at {action_clip:g} (--action-clip)")
    if fitted_scale(folder) != action_scale:
        raise SystemExit(f"the FAST tokenizer {folder.name} was fitted on actions scaled by {fitted_scale(folder)}, this run's are by "
                         f"{action_scale} (OPI_V2_ACTION_SCALE)")
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["fit", "check"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--fit-chunks", type=int, default=200_000)
    ap.add_argument("--check-chunks", type=int, default=10_000)
    ap.add_argument("--folder", default=None)
    ap.add_argument("--action-clip", type=float, default=1.0, help="the run's (train.py --action-clip): 1 for v1, 2 for v2")
    ap.add_argument("--action-scale", choices=["range", "symmetric"], default="range", help="the run's: range for v1, symmetric for v2")
    args = ap.parse_args()
    paths = Paths(args.data_root)
    if args.what == "fit":
        folder = fit(paths, args.scale, args.fit_chunks, args.check_chunks, out=args.folder, action_clip=args.action_clip, action_scale=args.action_scale)
        print(json.dumps(json.loads((folder / "fit.json").read_text()), indent=1))
    else:
        folder = args.folder or default_dir(paths, args.scale, args.action_clip, args.action_scale)
        print(json.dumps(check(paths, folder, args.check_chunks, action_clip=fitted_clip(folder), action_scale=fitted_scale(folder)), indent=1))


if __name__ == "__main__":
    main()
