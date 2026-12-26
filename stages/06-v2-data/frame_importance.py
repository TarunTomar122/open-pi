# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "av==19.1.0"]
# ///
"""FrameSkip's frame-importance scores (Yu et al., "FrameSkip: Learning from Fewer but More Informative
Frames in VLA Training", arXiv 2605.13757) for the v2 robot sources: one CPU pass, written once per
store as meta/frame_importance.parquet, read by the loader when train.py runs --frame-importance.

The score of row t of an episode of T rows (the paper's section 3, our reading where it is silent):
  AVI   action variation: |a_t - a_(t-1)| + 0.1 x the mean over action numbers of the variance of
        a_(t+1 ... t+3) (k = 3, lambda = 0.1); row 0 takes row 1's difference
  VAC   visual-action coherence: |v_t - v_(t-1)| / (|a_t - a_(t-1)| + eps), on at most 16 frames of
        the episode, evenly spaced, and interpolated back to every row; clipped at its 95th
        percentile. The paper's v_t is a DINOv2 feature; ours is a 16 x 16 grey thumbnail of the
        stored JPEG (decoded at 1/8 scale), so the pass needs no network and no GPU
  TPI   task progress: exp(-(p - 0.5)^2 / 0.2) at p = t / (T - 1) (the paper's fallback without
        stage annotations; its main setting fits a mixture on 5% hand-annotated episodes)
  each min-max normalised within the episode (a constant one counts 0), then
  I = 0.6 AVI + 0.2 VAC + 0.2 TPI, times (1 + G), G the episode's min-max normalised change of the
  commanded gripper (slot 6, 0 ... 1 after normalisation; the larger change of the two on a two-arm
  robot, slots 6 and 13): the paper's gripper factor.
Retention (the paper's pruner, retain()): K = max(4, floor(r T)) rows per episode, r = 0.2. Kept
always (tier 2): the first and last rows and every gripper transition (the commanded gripper
crosses 0.5); then (tier 1) the rows whose action change is in the episode's top decile, by score;
then the rest by score, until K. Tier-2 rows beyond K stay, so a short episode may keep more.
The end of an episode is left out of all this (24 Dec; tail_rows()): its last chunk's worth of rows (but
at most half of a short episode) are never kept rows to move to, and each draw of one stays where it is.
With the paper's rule every draw after the last interesting row moved to the very last row, whose chunk is
one real step and seven masked ones: 4 to 32% of a source's draws, against 0.3 to 4% without FrameSkip.
The file keeps the components, the score and the tier, so the loader can retain at any ratio.

Sampling (the loader and v2.PairedImportance): a drawn row moves forward to the next kept row of
its episode, as the paper's index remapping does, and stays where it is when none is left (the paper: the
last kept one), so the source's share of the mix is unchanged; snap_forward() and uniform_map().

Run from the repo root, once the stores are packed (and after any re-pack):
  uv run stages/06-v2-data/frame_importance.py --sources all --workers 8
  uv run stages/06-v2-data/frame_importance.py --sources droid,fractal --no-visual   # AVI, TPI, gripper only
  uv run stages/06-v2-data/frame_importance.py --estimate 15000000                   # time for 15M rows
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FILE = "frame_importance.parquet"
W_AVI, W_VAC, W_TPI = 0.6, 0.2, 0.2          # Eq. 6
AVI_K, AVI_LAMBDA = 3, 0.1                   # Eq. 1
VAC_FRAMES, VAC_CLIP_Q, VAC_EPS = 16, 0.95, 0.01   # appendix A.2; eps (per step, normalised units) is ours
TPI_SIGMA2 = 0.2                             # the fallback prior
GRIP_LEVEL = 0.5                             # the gripper slots: sources.gripper_slots (6, and 13 with two arms)
RATIO, K_MIN = 0.2, 4                        # r (section 4); K_min is not in the paper
THUMB = 16                                   # thumbnail side (grey)
VERSION = 1


# ---------- the score of one episode ----------
def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def action_change(a: np.ndarray) -> np.ndarray:
    """|a_t - a_(t-1)| per row; row 0 takes row 1's (the paper pads the first frame so)."""
    T = len(a)
    if T < 2:
        return np.zeros(T)
    d = np.linalg.norm(np.diff(a, axis=0), axis=1)
    return np.r_[d[0], d]


def avi(a: np.ndarray, k: int = AVI_K, lam: float = AVI_LAMBDA) -> np.ndarray:
    T = len(a)
    var = np.zeros(T)
    for t in range(T - 1):
        w = a[t + 1: t + 1 + k]
        var[t] = w.var(axis=0).mean() if len(w) > 1 else 0.0
    return action_change(a) + lam * var


def vac(a: np.ndarray, idx: np.ndarray, feats: np.ndarray | None, eps: float = VAC_EPS) -> np.ndarray:
    """Visual change over action change between the sampled rows idx (feats [len(idx), F]), each
    interval's ratio placed at its middle and interpolated to every row; clipped at the 95th percentile."""
    T = len(a)
    if feats is None or len(idx) < 2:
        return np.zeros(T)
    ch = action_change(a)
    cum = np.r_[0.0, np.cumsum(ch[1:])]                    # cum[t] = sum of changes over rows 1 ... t
    dv = np.linalg.norm(np.diff(feats, axis=0), axis=1)
    gap = np.diff(idx).astype(np.float64)
    da = cum[idx[1:]] - cum[idx[:-1]]
    r = (dv / gap) / (da / gap + eps)
    mid = (idx[1:] + idx[:-1]) / 2.0
    out = np.interp(np.arange(T), mid, r)
    return np.minimum(out, np.quantile(out, VAC_CLIP_Q))


def tpi(T: int, sigma2: float = TPI_SIGMA2) -> np.ndarray:
    p = np.arange(T) / max(T - 1, 1)
    return np.exp(-((p - 0.5) ** 2) / sigma2)


def sample_rows(T: int, n: int = VAC_FRAMES) -> np.ndarray:
    """At most n rows of an episode of T, evenly spaced, first and last included."""
    return np.unique(np.round(np.linspace(0, T - 1, min(n, T))).astype(np.int64))


def episode_scores(a: np.ndarray, grip: np.ndarray | None = None, idx: np.ndarray | None = None,
                   feats: np.ndarray | None = None) -> dict:
    """The components, the score and the tier of every row of one episode. a [T, D]: the normalised
    actions (used numbers only); grip [T] or [T, arms]: the commanded gripper (0 ... 1) or None; feats: the visual
    features of rows idx, or None (VAC then counts 0)."""
    a = np.asarray(a, np.float64)
    T = len(a)
    c_avi, c_vac, c_tpi = minmax(avi(a)), minmax(vac(a, idx, feats)) if feats is not None else np.zeros(T), minmax(tpi(T))
    g = np.zeros(T)
    trans = np.zeros(T, bool)
    if grip is not None and T > 1:
        gr = np.asarray(grip, np.float64).reshape(T, -1)
        g = minmax(np.r_[0.0, np.abs(np.diff(gr, axis=0)).max(1)])
        hi = gr > GRIP_LEVEL
        trans[1:] = (hi[1:] != hi[:-1]).any(1)
    score = (W_AVI * c_avi + W_VAC * c_vac + W_TPI * c_tpi) * (1.0 + g)
    tier = np.zeros(T, np.int8)
    ch = action_change(a)
    if T > 1:
        tier[ch >= np.quantile(ch, 0.9)] = 1
    tier[trans] = 2
    tier[0] = tier[-1] = 2
    return dict(avi=c_avi, vac=c_vac, tpi=c_tpi, grip=g, score=score, tier=tier)


# ---------- retention and sampling ----------
def retain(score: np.ndarray, tier: np.ndarray, ratio: float = RATIO, k_min: int = K_MIN) -> np.ndarray:
    """bool [T]: the kept rows of one episode (see the module's docstring)."""
    T = len(score)
    K = max(k_min, int(np.floor(ratio * T)))
    if K >= T:
        return np.ones(T, bool)
    keep = tier >= 2
    room = K - int(keep.sum())
    if room > 0:
        rest = np.flatnonzero(~keep)
        order = rest[np.lexsort((-score[rest], -tier[rest]))]      # tier first, then score, both descending
        keep[order[:room]] = True
    return keep


def retain_all(ep: np.ndarray, score: np.ndarray, tier: np.ndarray, ratio: float = RATIO, k_min: int = K_MIN) -> np.ndarray:
    """retain() per episode over rows sorted by episode (ep contiguous)."""
    keep = np.zeros(len(ep), bool)
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], len(ep)]):
        keep[s:e] = retain(score[s:e], tier[s:e], ratio, k_min)
    return keep


def tail_rows(ep: np.ndarray, n: int) -> np.ndarray:
    """bool: the last n rows of each episode, at most half of its rows (rows sorted by episode)."""
    if not len(ep):
        return np.zeros(0, bool)
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    lens = np.diff(np.r_[starts, len(ep)])
    left = np.repeat(np.r_[starts[1:], len(ep)], lens) - np.arange(len(ep))       # rows to the end, this one counted
    return left <= np.repeat(np.minimum(n, lens // 2), lens)


def snap_forward(ep: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """int64 [n]: for each row, the first kept row at or after it in the same episode, else the row
    itself: draws never pile up on an episode's last kept row, and the tail (never kept) stays put."""
    n = len(ep)
    idx = np.arange(n)
    if n == 0:
        return idx
    nxt = np.minimum.accumulate(np.where(keep, idx, n)[::-1])[::-1]
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    lens = np.diff(np.r_[starts, n])
    e_of = np.repeat(np.r_[starts[1:], n], lens)
    return np.where(nxt < e_of, nxt, idx).astype(np.int64)


def uniform_map(keep: np.ndarray, tail: np.ndarray | None = None) -> np.ndarray:
    """int64 [n]: the r-th of the R rows outside the tail -> the floor(r K / R)-th kept row, so every kept
    row (K of them) is drawn about equally often (--fi-draw uniform); tail rows stay themselves. Without
    kept rows the identity."""
    out, kept = np.arange(len(keep), dtype=np.int64), np.flatnonzero(keep)
    if len(kept):
        head = out if tail is None else np.flatnonzero(~tail)
        out[head] = kept[(np.arange(len(head)) * len(kept)) // len(head)]
    return out


def read_scores(path: Path):
    """(episode int64, row int64, score float64, tier int8) of a frame_importance.parquet, or None."""
    path = Path(path)
    if not path.exists():
        return None
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["episode", "row", "score", "tier"])
    return (t["episode"].to_numpy().astype(np.int64), t["row"].to_numpy().astype(np.int64),
            t["score"].to_numpy().astype(np.float64), t["tier"].to_numpy().astype(np.int8))


def lookup(scores, ep: np.ndarray, row: np.ndarray):
    """(score, tier, found) for rows (ep, row) from read_scores(); rows not in the file are not found."""
    e, r, sc, ti = scores
    key = (e << 32) | r
    order = np.argsort(key, kind="stable")
    key, sc, ti = key[order], sc[order], ti[order]
    want = (np.asarray(ep, np.int64) << 32) | np.asarray(row, np.int64)
    pos = np.clip(np.searchsorted(key, want), 0, max(len(key) - 1, 0))
    found = (key[pos] == want) if len(key) else np.zeros(len(want), bool)
    return np.where(found, sc[pos], 0.0), np.where(found, ti[pos], 0).astype(np.int8), found


def keep_rows(scores, ep: np.ndarray, row: np.ndarray, ratio: float = RATIO, k_min: int = K_MIN,
              tail: np.ndarray | None = None):
    """(keep [n] bool, episodes without scores) for loaded rows sorted by episode: retention per
    episode over the rows given (a trimmed episode retains r of what is left) outside the tail
    (tail_rows; its rows are never kept); an episode with a row missing from the file keeps every row."""
    sc, ti, found = lookup(scores, ep, row)
    head = np.ones(len(ep), bool) if tail is None else ~tail
    keep = np.zeros(len(ep), bool)
    keep[head] = retain_all(ep[head], sc[head], ti[head], ratio, k_min)
    missing = np.unique(ep[~found])
    if len(missing):
        keep[np.isin(ep, missing)] = True
    return keep, len(missing)


# ---------- the pass over a store ----------
def thumb(data: bytes, side: int = THUMB) -> np.ndarray:
    """A grey side x side thumbnail of a JPEG in 0 ... 1, decoded at reduced scale (PIL's draft mode)."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.draft("L", (2 * side, 2 * side))
    return np.asarray(im.convert("L").resize((side, side), Image.Resampling.BILINEAR), np.float32).ravel() / 255.0


_STORE = None


def _init_store(store):
    global _STORE
    _STORE = store


def _thumbs(jobs):
    return [thumb(_STORE.read(*j)) for j in jobs]


def score_rows(ep, actions, grip, locs, store, visual=True, workers=1, log=None) -> dict:
    """Every component per row for rows sorted by episode. actions [N, D] normalised; grip [N], [N, arms] or
    None; locs [N, 3] (shard or chunk, offset, size) of each row's JPEG in store (with .read)."""
    N = len(ep)
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    ends = np.r_[starts[1:], N]
    t0 = time.time()
    feats_of = {}
    n_dec = 0
    if visual:
        jobs, owner = [], []
        for k, (s, e) in enumerate(zip(starts, ends)):
            for j in sample_rows(int(e - s)):
                jobs.append(tuple(int(x) for x in locs[s + j]))
                owner.append(k)
        n_dec = len(jobs)
        if workers > 1 and len(jobs) > 1000:
            from concurrent.futures import ProcessPoolExecutor
            step = 2000
            with ProcessPoolExecutor(workers, initializer=_init_store, initargs=(store,)) as ex:
                parts = list(ex.map(_thumbs, [jobs[i:i + step] for i in range(0, len(jobs), step)]))
            th = [x for p in parts for x in p]
        else:
            _init_store(store)
            th = _thumbs(jobs)
        th = np.stack(th) if th else np.zeros((0, THUMB * THUMB), np.float32)
        owner = np.asarray(owner)
        for k in range(len(starts)):
            feats_of[k] = th[owner == k]
    t_dec = time.time() - t0
    out = {k: np.zeros(N, np.float32) for k in ("avi", "vac", "tpi", "grip", "score")}
    out["tier"] = np.zeros(N, np.int8)
    for k, (s, e) in enumerate(zip(starts, ends)):
        T = int(e - s)
        d = episode_scores(actions[s:e], None if grip is None else grip[s:e], sample_rows(T) if visual else None,
                           feats_of.get(k) if visual else None)
        for c in out:
            out[c][s:e] = d[c]
    out["seconds_decode"], out["seconds_score"], out["decoded"] = t_dec, time.time() - t0 - t_dec, n_dec
    return out


def write(path: Path, ep, row, out: dict, info: dict):
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pa.table(dict(episode=np.asarray(ep, np.int32), row=np.asarray(row, np.int32),
                      **{k: out[k].astype(np.float32) for k in ("avi", "vac", "tpi", "grip", "score")},
                      tier=out["tier"].astype(np.int8)))
    t = t.replace_schema_metadata({"frame_importance": json.dumps(info)})
    tmp = Path(str(path) + ".tmp")
    pq.write_table(t, tmp)
    os.replace(tmp, path)


def score_v2_source(name: str, root=None, visual=True, workers=1) -> tuple[Path, dict]:
    """A packed v2 source (V2Frames, every split, no load-time option): its stored rows' scores in
    <store>/<name>/meta/frame_importance.parquet."""
    from load_options import LoadOptions
    from sources import gripper_slots
    from v2_frames import V2Frames
    ep_l, row_l, a_l, g_l, loc_l = [], [], [], [], []
    store = None
    for split in ("train", "val"):
        try:
            fr = V2Frames(name, split, root=root, options=LoadOptions())
        except ValueError:                       # no episodes in this split
            continue
        store = fr.store
        dims = np.flatnonzero(fr.dim_mask)
        starts = np.flatnonzero(np.r_[True, fr.ep[1:] != fr.ep[:-1]])
        A = np.zeros_like(fr.action)
        for s, e in zip(starts, np.r_[starts[1:], len(fr.ep)]):
            n = fr.norm_of.get(int(fr.ep[s]))
            A[s:e] = n.action(fr.action[s:e], fr.state[s:e]) if n is not None else fr.action[s:e]
        ep_l.append(fr.ep)
        row_l.append(fr.stored_row)               # the packed row: the loader now cuts stale opening rows
        a_l.append(A[:, dims])
        g_l.append(A[:, gripper_slots(A.shape[1])])          # every robot uses its gripper slots
        loc_l.append(np.c_[fr.shard, fr.offset, fr.size])
        out_dir = fr.dir / "meta"
    if store is None:
        raise ValueError(f"{name}: no episodes")
    ep, row, A, G, loc = (np.concatenate(x) for x in (ep_l, row_l, a_l, g_l, loc_l))
    order = np.lexsort((row, ep))
    ep, row, A, G, loc = ep[order], row[order], A[order], G[order], loc[order]
    out = score_rows(ep, A, G, loc, store, visual, workers)
    info = dict(version=VERSION, source=name, rows=int(len(ep)), episodes=int(len(np.unique(ep))), visual=bool(visual),
                weights=[W_AVI, W_VAC, W_TPI], seconds_decode=round(out["seconds_decode"], 2),
                seconds_score=round(out["seconds_score"], 2), decoded=int(out["decoded"]))
    path = out_dir / FILE
    write(path, ep, row, out, info)
    return path, info


def score_bridge(data_root=None, visual=True, workers=1) -> tuple[Path, dict]:
    """Bridge (v1's frame store, every split): <bridge store>/meta/frame_importance.parquet, rows keyed by
    (episode_index, frame_index)."""
    sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
    from loader import BridgeFrames
    ep_l, row_l, a_l, loc_l = [], [], [], []
    fr = None
    for split in ("train", "val"):
        try:
            fr = BridgeFrames(split, root=data_root, wrap_turns=True)
        except (ValueError, FileNotFoundError):
            continue
        A = fr.norm.action(fr.action) if fr.norm is not None else fr.action
        ep_l.append(fr.ep)
        row_l.append(fr.frame)
        a_l.append(np.asarray(A, np.float32))
        loc_l.append(np.c_[fr.chunk, fr.offset, fr.size])
    if fr is None:
        raise ValueError("no Bridge frames")
    ep, row, A, loc = (np.concatenate(x) for x in (ep_l, row_l, a_l, loc_l))
    order = np.lexsort((row, ep))
    ep, row, A, loc = ep[order], row[order], A[order], loc[order]
    out = score_rows(ep, A, A[:, 6], loc, fr.store, visual, workers)
    info = dict(version=VERSION, source="bridge", rows=int(len(ep)), episodes=int(len(np.unique(ep))), visual=bool(visual),
                weights=[W_AVI, W_VAC, W_TPI], seconds_decode=round(out["seconds_decode"], 2),
                seconds_score=round(out["seconds_score"], 2), decoded=int(out["decoded"]))
    path = fr.paths.store_meta / FILE
    write(path, ep, row, out, info)
    return path, info


def bridge_path(data_root=None) -> Path:
    sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
    from common import Paths
    return Paths(data_root).store_meta / FILE


def estimate(rows: float, rows_per_episode: float, t_row: float, t_decode: float, workers: int) -> dict:
    """Seconds for `rows` rows: the per-row scoring (one process) plus 16 decodes an episode over workers."""
    eps = rows / rows_per_episode
    dec = eps * min(VAC_FRAMES, rows_per_episode) * t_decode / max(workers, 1)
    return dict(rows=rows, episodes=round(eps), decodes=round(eps * min(VAC_FRAMES, rows_per_episode)),
                seconds_score=round(rows * t_row), seconds_decode=round(dec), hours=round((rows * t_row + dec) / 3600, 2))


def bench(n=400, workers=1) -> dict:
    """Seconds per row of the scoring and per thumbnail decode, on made-up 256 x 256 JPEGs and actions."""
    from PIL import Image
    g = np.random.default_rng(0)
    jpgs = []
    for _ in range(32):
        im = (g.random((256, 256, 3)) * 64 + np.linspace(0, 190, 256)[None, :, None]).astype(np.uint8)
        b = io.BytesIO()
        Image.fromarray(im).save(b, "JPEG", quality=90)
        jpgs.append(b.getvalue())
    t0 = time.time()
    for i in range(n):
        thumb(jpgs[i % 32])
    t_dec = (time.time() - t0) / n
    T, E = 60, 200
    a = g.standard_normal((T * E, 7)).cumsum(0) * 0.05
    ep = np.repeat(np.arange(E), T)
    t0 = time.time()
    starts = np.arange(0, T * E, T)
    for s in starts:
        episode_scores(a[s:s + T], a[s:s + T, 6], sample_rows(T), g.random((len(sample_rows(T)), THUMB * THUMB)))
    keep = retain_all(ep, a[:, 0], np.zeros(T * E, np.int8))
    snap_forward(ep, keep)
    t_row = (time.time() - t0) / (T * E)
    return dict(seconds_per_decode=t_dec, seconds_per_row=t_row)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sources", default="all", help="comma-separated: bridge and packed v2 sources, or all")
    ap.add_argument("--root", default=None, help="the v2 store root (default $OPI_DATA/datasets/v2)")
    ap.add_argument("--data-root", default=None, help="for Bridge's frame store (default $OPI_DATA)")
    ap.add_argument("--no-visual", action="store_true", help="no thumbnails: VAC counts 0 (AVI, TPI and the gripper only)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--estimate", type=float, default=0, help="only time the pass for this many rows, then stop")
    ap.add_argument("--rows-per-episode", type=float, default=60.0, help="with --estimate: the mean episode length")
    a = ap.parse_args(argv)
    if a.estimate:
        b = bench()
        e = estimate(a.estimate, a.rows_per_episode, b["seconds_per_row"], b["seconds_per_decode"], a.workers)
        print(json.dumps(dict(bench=b, workers=a.workers, **e)))
        return e
    from sources import SOURCES
    from v2_frames import store_root
    root = Path(a.root) if a.root else store_root()
    names = [n for n, s in SOURCES.items() if s.role not in ("video_only", "human_pose")] if a.sources == "all" else a.sources.split(",")
    done = {}
    for name in names:
        t0 = time.time()
        try:
            if name == "bridge":
                path, info = score_bridge(a.data_root, not a.no_visual, a.workers)
            elif (root / name / "meta" / "stats.json").exists():
                path, info = score_v2_source(name, root, not a.no_visual, a.workers)
            else:
                print(f"{name}: not packed under {root}; skipped", flush=True)
                continue
        except (ValueError, FileNotFoundError) as e:
            print(f"{name}: skipped ({e})", flush=True)
            continue
        info["seconds"] = round(time.time() - t0, 1)
        done[name] = info
        print(f"{name}: {info['rows']:,} rows, {info['episodes']:,} episodes, {info['decoded']:,} thumbnails in "
              f"{info['seconds']} s -> {path}", flush=True)
    rows = sum(d["rows"] for d in done.values())
    secs = sum(d["seconds"] for d in done.values())
    if rows:
        print(f"all: {rows:,} rows in {secs:.0f} s ({secs / rows * 1e6:.1f} us a row)", flush=True)
    return done


if __name__ == "__main__":
    main()
