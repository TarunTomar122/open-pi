"""Compare SO-100 runs on the same held-out frames (so100_eval.py's .npz files): each run's error and its paired difference
from the best run, with 95% intervals. Groups (uploaders, ArmnetBench tasks) weigh the same, as in so100_eval.py; the
intervals resample groups and the frames inside them. A run whose interval includes 0 is not told apart from the best.

  python so100_compare.py <p1/eval8.json> <p2/eval8.json> ... [--bar 0.17] [--split heldout] [--out table.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(files, split="heldout", n=5000, seed=0) -> dict:
    d = {Path(f).parent.name: np.load(Path(f).with_suffix(".npz")) for f in files}
    ids = {k: x[f"{split}_id"] for k, x in d.items()}
    first = next(iter(d))
    order = {k: np.argsort(v) for k, v in ids.items()}
    for k in d:
        if not np.array_equal(ids[k][order[k]], ids[first][order[first]]):
            raise SystemExit(f"{k} and {first} were not scored on the same frames")
    E = np.stack([d[k][f"{split}_err"][order[k]] for k in d])                        # [run, frame]
    group = d[first][f"{split}_group"][order[first]]
    rows = [np.flatnonzero(group == g) for g in sorted(set(group.tolist()))]
    each = np.stack([E[:, r].mean(1) for r in rows], 1)                              # [run, group]
    rng, boot = np.random.default_rng(seed), np.empty((n, len(d)))
    for b in range(n):
        gs = rng.integers(0, len(rows), len(rows))
        boot[b] = np.mean([E[:, rng.choice(rows[g], len(rows[g]))].mean(1) for g in gs], 0)
    mean, best = each.mean(1), int(each.mean(1).argmin())
    ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    return dict(best=list(d)[best], frames=len(group), groups=len(rows),
                runs={k: dict(error=round(float(mean[j]), 4), ci=ci(boot[:, j]), minus_best=round(float(mean[j] - mean[best]), 4),
                              minus_best_ci=ci(boot[:, j] - boot[:, best])) for j, k in enumerate(d)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--split", default="heldout", choices=["heldout", "seen"])
    ap.add_argument("--bar", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = compare(a.files, a.split)
    print(f"{a.split}: {r['frames']} frames, {r['groups']} groups; best {r['best']}")
    for k, x in sorted(r["runs"].items(), key=lambda kv: kv[1]["error"]):
        lo, hi = x["minus_best_ci"]
        note = "best" if k == r["best"] else "not told apart from the best" if lo <= 0 <= hi else "worse than the best"
        bar = "" if a.bar is None else f" | bar {a.bar:g}: {'PASS' if x['error'] <= a.bar else 'no'}"
        print(f"  {k:<18} error {x['error']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}] | minus best {x['minus_best']:+.4f} [{lo:+.4f}, {hi:+.4f}] {note}{bar}")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
