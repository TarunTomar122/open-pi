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
"""Precomputed FAST codes for every Bridge chunk, so stage-2b training does not run the FAST
encoder on the CPU for every draw.

For each frame of a BridgeFrames split (the stage-2 episodes: teleoperated, with an instruction)
it writes the FAST codes of that frame's normalised 8-action chunk, exactly as
batches.RobotSamples would encode it while loading: the same chunk (past the episode's
end the arm stands still: loader.delta_chunk), the same normalisation and the same fitted tokenizer (fast_tokens.py). Every
code is kept, also for chunks with more than 48 codes, which training leaves out of the FAST loss.

  derived/fast_codes/<tokenizer folder>/<split>.parquet   episode_index, frame_index, codes (list of int16)
  derived/fast_codes/<tokenizer folder>/<split>.json      the tokenizer's fingerprint, counts, code lengths

The fingerprint covers the tokenizer's files and the normalisation statistics (stats.json). When
training loads the codes it checks the fingerprint and compares a random sample of rows with the
live encoder; on any difference, or if the files are missing, it encodes while loading as before.

Run from the repo root:
  uv run stages/02-base-vla/fast_codes.py build                 # train and val, scale 10
  uv run stages/02-base-vla/fast_codes.py build --split val --workers 8
  uv run stages/02-base-vla/fast_codes.py check                 # compare 2,000 rows per split with live encoding
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(1, str(REPO / "stages" / "00-set-the-table" / "data"))
sys.path.insert(0, str(HERE))
from common import Paths  # noqa: E402
import fast_tokens as FT  # noqa: E402
from loader import delta_chunk  # noqa: E402

VERSION = 3       # 3: the action clip is on record, that of the tokenizer's fit; 2: no motion past the episode's end (1 repeated the last arm delta); older files are refused
SPLITS = ("train", "val")


def default_dir(paths: Paths, tok_folder) -> Path:
    return paths.root / "derived" / "fast_codes" / Path(tok_folder).name


def fingerprint(tok_folder, paths: Paths) -> str:
    """sha256 over the fitted tokenizer's files (names and bytes) and the normalisation statistics."""
    h = hashlib.sha256()
    for f in sorted(Path(tok_folder).iterdir()):
        if f.is_file():
            h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    h.update(b"stats.json\0" + (paths.store_meta / "stats.json").read_bytes())
    return h.hexdigest()


def chunk_at(frames, i: int) -> np.ndarray:
    """Row i's normalised chunk, computed as BridgeFrames.__getitem__ does (without reading the image)."""
    s, L, j = int(frames.row_start[i]), int(frames.row_len[i]), int(frames.frame[i])
    actions = delta_chunk(frames.action, s, L, j, frames.chunk_len)
    if frames.normalise:
        actions = frames.norm.action(actions)
    return actions.astype(np.float32)


def _key(ep, frame):
    return np.asarray(ep, np.int64) * (1 << 32) + np.asarray(frame, np.int64)


class FastCodes:
    """The precomputed codes of the rows of one BridgeFrames object: codes[i] is the list of row i."""

    def __init__(self, values: np.ndarray, offsets: np.ndarray, rows: np.ndarray):
        self.values, self.offsets, self.rows = values, offsets, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i) -> list[int]:
        r = self.rows[int(i)]
        return self.values[self.offsets[r]:self.offsets[r + 1]].tolist()


def load(folder, frames, fast, split, quiet=False):
    """The codes of `frames` (any BridgeFrames of this split, also a subset of its episodes), or None
    (with the reason printed) if they are missing or were made with another tokenizer or statistics."""
    folder = Path(folder)
    table, meta = folder / f"{split}.parquet", folder / f"{split}.json"
    say = (lambda m: None) if quiet else (lambda m: print(f"FAST codes: {m}; encoding while loading", flush=True))
    if not table.exists() or not meta.exists():
        say(f"no precomputed {split} codes in {folder.name}")
        return None
    info = json.loads(meta.read_text())
    if info.get("version") != VERSION or info.get("fingerprint") != fingerprint(fast.folder, frames.paths):
        say(f"the {split} codes in {folder.name} were made with another tokenizer or other statistics")
        return None
    if info["action_clip"] != frames.norm.action_clip:
        say(f"the {split} codes in {folder.name} are of actions clipped at {info['action_clip']:g}, not {frames.norm.action_clip:g}")
        return None
    if info.get("action_scale", "range") != frames.norm.action_scale:
        say(f"the {split} codes in {folder.name} are of actions scaled by {info.get('action_scale', 'range')}, not {frames.norm.action_scale}")
        return None
    t = pq.read_table(table)
    codes = t["codes"].combine_chunks()
    values = codes.values.to_numpy(zero_copy_only=False).astype(np.int16)
    offsets = codes.offsets.to_numpy().astype(np.int64)
    keys = _key(t["episode_index"].to_numpy(), t["frame_index"].to_numpy())
    want = _key(frames.ep, frames.frame)
    pos = np.searchsorted(keys, want)
    found = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == want)
    if not found.all():
        say(f"{int((~found).sum())} of {len(want)} frames have no precomputed {split} code")
        return None
    return FastCodes(values, offsets, pos.astype(np.int64))


def load_checked(folder, frames, fast, split, n=256, seed=0, quiet=False):
    """load(), then the codes of n random rows compared with live encoding; None on any difference."""
    codes = load(folder, frames, fast, split, quiet=quiet)
    if codes is None or not len(codes):
        return codes
    rng = np.random.default_rng((seed, 77))
    idx = rng.choice(len(frames), min(n, len(frames)), replace=False)
    bad = [int(i) for i in idx if codes[i] != fast.encode(chunk_at(frames, int(i)))]
    if bad:
        if not quiet:
            print(f"FAST codes: {len(bad)} of {len(idx)} sampled {split} rows differ from live encoding (e.g. row "
                  f"{bad[0]}); encoding while loading", flush=True)
        return None
    if not quiet:
        print(f"FAST codes: precomputed {split} codes for {len(frames):,} frames; {len(idx)} sampled rows match live "
              "encoding", flush=True)
    return codes


# ---------- Building ----------
_W = {}


def _init(folder, action, row_start, row_len, frame, chunk_len, norm):
    class _F:            # the fields chunk_at reads
        pass
    f = _F()
    f.action, f.row_start, f.row_len, f.frame, f.chunk_len = action, row_start, row_len, frame, chunk_len
    f.normalise, f.norm = norm is not None, norm
    _W.update(frames=f, fast=FT.Fast(folder))


def _encode(span):
    a, b = span
    f, fast = _W["frames"], _W["fast"]
    return [fast.encode(chunk_at(f, i)) for i in range(a, b)]


def build(paths: Paths, tok_folder, split, out=None, workers=0, block=20_000) -> Path:
    from loader import BridgeFrames
    out = Path(out or default_dir(paths, tok_folder))
    out.mkdir(parents=True, exist_ok=True)
    frames = BridgeFrames(split, root=paths.root, action_clip=FT.fitted_clip(tok_folder), action_scale=FT.fitted_scale(tok_folder))
    N = len(frames)
    t0 = time.time()
    spans = [(a, min(a + block, N)) for a in range(0, N, block)]
    args = (str(tok_folder), frames.action, frames.row_start, frames.row_len, frames.frame, frames.chunk_len, frames.norm)
    codes = []
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, initializer=_init, initargs=args) as ex:
            for k, part in enumerate(ex.map(_encode, spans)):
                codes += part
                if (k + 1) % 10 == 0:
                    print(f"  {split}: {len(codes):,} of {N:,} chunks, {time.time() - t0:.0f} s", flush=True)
    else:
        _init(*args)
        for span in spans:
            codes += _encode(span)
    lens = np.array([len(c) for c in codes])
    flat = np.fromiter((x for c in codes for x in c), np.int64, count=int(lens.sum()))
    if len(flat) and (flat.min() < 0 or flat.max() >= FT.VOCAB):
        raise ValueError(f"a FAST code is outside 0 ... {FT.VOCAB - 1}")
    table = pa.table({"episode_index": pa.array(frames.ep, pa.int32()), "frame_index": pa.array(frames.frame, pa.int32()),
                      "codes": pa.array(codes, pa.list_(pa.int16()))})
    tmp = out / f".{split}.parquet.tmp"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out / f"{split}.parquet")
    fit = json.loads((Path(tok_folder) / "fit.json").read_text())
    info = dict(version=VERSION, split=split, tokenizer=Path(tok_folder).name, scale=fit.get("scale"), vocab=FT.VOCAB,
                action_clip=frames.norm.action_clip, **({} if frames.norm.action_scale == "range" else dict(action_scale=frames.norm.action_scale)),
                fingerprint=fingerprint(tok_folder, paths), frames=int(N), episodes=int(len(np.unique(frames.ep))),
                codes_mean=round(float(lens.mean()), 3) if N else None, codes_max=int(lens.max()) if N else None,
                share_over_cap=round(float(np.mean(lens > FT.MAX_CODES)), 5) if N else None,
                seconds=round(time.time() - t0, 1))
    (out / f"{split}.json").write_text(json.dumps(info, indent=1) + "\n")
    return out


def check(paths: Paths, tok_folder, split, folder=None, n=2000, seed=0) -> dict:
    from loader import BridgeFrames
    folder = Path(folder or default_dir(paths, tok_folder))
    frames = BridgeFrames(split, root=paths.root, action_clip=FT.fitted_clip(tok_folder), action_scale=FT.fitted_scale(tok_folder))
    fast = FT.Fast(tok_folder)
    codes = load(folder, frames, fast, split)
    if codes is None:
        return dict(split=split, ok=False, why="missing or made with another tokenizer")
    idx = np.random.default_rng((seed, 78)).choice(len(frames), min(n, len(frames)), replace=False)
    bad = sum(codes[i] != fast.encode(chunk_at(frames, int(i))) for i in idx)
    return dict(split=split, rows=len(frames), compared=int(len(idx)), differ=int(bad), ok=bad == 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["build", "check"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--scale", type=float, default=10.0, help="which fitted tokenizer (fast_tokens.py --scale)")
    ap.add_argument("--fast-dir", default=None, help="a fitted tokenizer folder (default derived/fast/scale<s>-v1024)")
    ap.add_argument("--action-clip", type=float, default=1.0, help="without --fast-dir: the tokenizer fitted at this clip")
    ap.add_argument("--action-scale", choices=["range", "symmetric"], default="range", help="without --fast-dir: the one fitted on this scale")
    ap.add_argument("--split", choices=SPLITS, action="append", help="default: train and val")
    ap.add_argument("--out", default=None, help="default derived/fast_codes/<tokenizer folder>")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--check-rows", type=int, default=2000)
    args = ap.parse_args()
    paths = Paths(args.data_root)
    tok = Path(args.fast_dir or FT.default_dir(paths, args.scale, args.action_clip, args.action_scale))
    if not (tok / "fit.json").exists():
        raise SystemExit(f"no fitted FAST tokenizer in {tok.name}; run fast_tokens.py fit first")
    for split in args.split or SPLITS:
        if args.what == "build":
            folder = build(paths, tok, split, args.out, args.workers)
            print(json.dumps(json.loads((folder / f"{split}.json").read_text())), flush=True)
        print(json.dumps(check(paths, tok, split, args.out, args.check_rows)), flush=True)


if __name__ == "__main__":
    main()
