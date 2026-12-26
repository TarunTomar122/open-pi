# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0", "transformers==4.57.6", "scipy==1.18.1"]
# ///
"""A quick check of the v2 loader on the packed stores with the load-time options of the environment
(load_options.py: OPI_V2_SO100_CALIB, OPI_V2_SO100_UNSURE, OPI_V2_FILTER, OPI_V2_TRIM, OPI_V2_TAGS, OPI_V2_FAST_STEPS,
OPI_V2_SO100_RELATIVE, OPI_V2_STATE_DROPOUT, OPI_V2_IDLE, OPI_V2_VIDEO_SECONDS, OPI_V2_FUTURE_IMAGES).
No torch, no GPU: it builds each source's train split as training would, draws --samples samples with
training draws, checks every key's shape and range, and prints one line per source; with --fast-dir
(a fast_refit.py folder) also the FAST coverage report train.py stops on. Bridge is not included (it
comes through the model side's BridgeV2Source).

  uv run stages/06-v2-data/smoke_fixes.py --data <datasets/v2> [--samples 32] [--fast-dir <folder>]
Exit code 0 and "smoke check passed" at the end mean every check held.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "02-base-vla"))
sys.path.insert(0, str(HERE.parent / "00-set-the-table" / "data"))
from load_options import LoadOptions  # noqa: E402
from sources import ACTION_CLIP, SOURCES, gripper_slots  # noqa: E402
from v2_frames import FAST_MAX, V2Frames, V2Mix, V2Source  # noqa: E402


def check(s: dict, f: V2Frames) -> list[str]:
    bad = []
    D = len(f.dim_mask)
    G = gripper_slots(D)
    arm = [k for k in range(D) if k not in G]
    want = dict(image=((256, 256, 3), np.uint8), past_images=((5, 256, 256, 3), np.uint8), past_valid=((5,), bool),
                state=((D,), np.float32), state_dim_mask=((D,), bool), actions=((8, D), np.float32),
                action_mask=((8,), bool), action_dim_mask=((D,), bool), prev_action=((D,), np.float32))
    for k, (shape, dt) in want.items():
        x = s.get(k)
        if x is None or x.shape != shape or x.dtype != dt:
            bad.append(f"{k} {getattr(x, 'shape', None)} {getattr(x, 'dtype', None)}")
    if not np.isfinite(s["actions"]).all() or np.abs(s["actions"][:, arm]).max() > ACTION_CLIP + 1e-6:
        bad.append(f"actions outside +-{ACTION_CLIP:g}")
    if not np.isfinite(s["state"]).all() or np.abs(s["state"][arm]).max() > 5 + 1e-6:       # sources.STATE_CLIP
        bad.append("state outside -5 ... 5")
    if not (0 <= s["actions"][:, G].min() and s["actions"][:, G].max() <= 1):
        bad.append("gripper outside 0 ... 1")
    if s["action_mask"][f.horizon:].any():
        bad.append("a step past the horizon is valid")
    n_f = len(f.future_seconds)
    if s["future_frames"].shape != (n_f,) or s["future_valid"].shape != (n_f,):
        bad.append("future keys")
    if "future_images" in s and s["future_images"].shape != (n_f, 256, 256, 3):
        bad.append("future_images")
    v = s["value"]
    if not (0 <= v["frame"] < v["ep_len"]) or v["key"] != f"{s['embodiment']}/{f.family}":
        bad.append(f"value {v['frame']} {v['ep_len']} {v['key']}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the store root, datasets/v2")
    ap.add_argument("--sources", default=None, help="default: every packed source")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--fast-dir", default=None, help="a fast_refit.py folder, for the FAST coverage report")
    a = ap.parse_args()
    root = Path(a.data).expanduser()
    opts = LoadOptions.from_env().resolved(root)
    print(f"load-time options: {opts.describe() or 'none (the defaults)'}", flush=True)
    out = set()                                        # the sets that must not be served
    if opts.calib and Path(opts.calib).exists():
        from so100_calib import load_verdicts
        out = {k for k, v in load_verdicts(opts.calib).items() if v == "bad" or v == "unsure" and opts.so100_unsure == "drop"}
    fast = None
    if a.fast_dir:
        import fast_refit
        fast = fast_refit.MultiFast(a.fast_dir)
    names = a.sources.split(",") if a.sources else [n for n, s in SOURCES.items() if s.kind != "bridge"]
    built, failed = {}, []
    lines = []
    for name in names:
        if not (root / name / "meta" / "stats.json").exists():
            continue
        t0 = time.time()
        fr = V2Frames(name, "train", root=root, options=opts)
        src = V2Source(fr, fast=fast)
        load_s = time.time() - t0
        rng = np.random.default_rng(0)
        ks = rng.integers(0, len(src), min(a.samples, len(src)))
        t0 = time.time()
        dropped, codes, bad = 0, 0, []
        for n, k in enumerate(ks):
            s = src.get(int(k), 1000 + n)
            bad += check(s, fr)
            dropped += int(not s["state_dim_mask"].any())
            codes += int(s["codes"] is not None and len(s["codes"]) <= FAST_MAX)
        ms = 1000 * (time.time() - t0) / max(len(ks), 1)
        tags = sorted({fr.tag[int(e)] for e in fr.ep_start})
        idle = 0.0 if fr.sample_rows is None else 1 - len(fr.sample_rows) / len(fr)
        turned = sum(1 for x in {id(n_): n_ for n_ in fr.norm_of.values()}.values() if x.turn)
        rel = any(x.rel is not None for x in fr.norm_of.values())
        c = fr.calib
        left = "-" if not c else (f"{c['unsure_sets']}/{c['unsure_episodes']:,}" if opts.so100_unsure == "drop" else "kept")
        if any(fr.stats_key[e] in out for e in fr.ep_start):
            bad.append("an episode of an unsure or bad set is still in")
        lines.append(f"{name:<11} {len(fr.ep_start):>8,} {len(fr):>10,} {len(src):>10,} {idle:>6.1%} "
                     f"{','.join(tags):<24} {fr.fast_steps:>5} {turned:>7} {left:>9} {'yes' if rel else 'no':>4} "
                     f"{dropped / max(len(ks), 1):>6.1%} {format(codes / max(len(ks), 1), '.1%') if fast else '-':>6} "
                     f"{ms:>7.1f} {load_s:>6.1f}  {'ok' if not bad else 'FAIL: ' + '; '.join(sorted(set(bad))[:3])}")
        if bad:
            failed.append(name)
        built[name] = src
    if not built:
        raise SystemExit(f"no packed store with statistics under {root}")
    print(f"{'source':<11} {'episodes':>8} {'rows':>10} {'samples':>10} {'idle':>6} {'tags':<24} {'FAST':>5} "
          f"{'flipped':>7} {'unsure':>9} {'rel':>4} {'s-drop':>6} {'codes':>6} {'ms/smp':>7} {'load s':>6}  check")
    print("\n".join(lines))
    print("(idle: rows left out as near still; FAST: chunk steps encoded; flipped: sets with shoulder_lift turned over; "
          "unsure: so100_calib.py's unsure sets / their episodes left out; rel: SO-100 relative targets; s-drop: share of sampled draws with the state dropped; codes: share with "
          "FAST codes, with --fast-dir)")
    if fast is not None:
        mix = V2Mix(built, {n: 1.0 for n in built})
        rep, problems = mix.fast_report(fast)
        print("\n".join(rep))
        if problems:
            print("FAST problems (train.py would stop): " + "; ".join(problems))
            failed.append("fast")
    problems = opts.switched_off() + [p for s in built.values() for p in s.f.quality_problems]
    if problems:
        print("quality filters not all on (train.py would stop): " + "; ".join(problems))
    if failed:
        raise SystemExit(f"smoke check FAILED: {', '.join(failed)}")
    print("smoke check passed")


if __name__ == "__main__":
    main()
