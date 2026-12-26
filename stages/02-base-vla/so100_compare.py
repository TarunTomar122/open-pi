"""Compare SO-100 runs on the same held-out frames (so100_eval.py's .npz files): each run's error and its paired difference
from the best run, with 95% intervals. Groups (uploaders, ArmnetBench tasks) weigh the same, as in so100_eval.py; the
intervals resample groups and the frames inside them. A run whose interval includes 0 is not told apart from the best.

  python so100_compare.py <p1/eval8.json> <p2/eval8.json> ... [--bar 0.17] [--split heldout] [--what err|deg] [--base p1] [--out table.json]

--what deg: degrees, on the sets that count in them. --base: differences from that run instead of the best; hold still is a run
of its own ("hold still") in files that carry it.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(files, split="heldout", n=5000, seed=0, what="err", base=None) -> dict:
    d = {Path(f).parent.name: dict(np.load(Path(f).with_suffix(".npz"))) for f in files}
    if what != "err" and any(f"{split}_{what}" not in x for x in d.values()):
        raise SystemExit(f"a file has no {what} per frame (scored before it was kept)")
    still = "deg_still" if what == "deg" else "still"
    x = next(iter(d.values()))
    if f"{split}_{still}" in x:
        d["hold still"] = {f"{split}_id": x[f"{split}_id"], f"{split}_group": x[f"{split}_group"], f"{split}_{what}": x[f"{split}_{still}"]}
    ids = {k: x[f"{split}_id"] for k, x in d.items()}
    first = next(iter(d))
    order = {k: np.argsort(v) for k, v in ids.items()}
    for k in d:
        if not np.array_equal(ids[k][order[k]], ids[first][order[first]]):
            raise SystemExit(f"{k} and {first} were not scored on the same frames")
    E = np.stack([d[k][f"{split}_{what}"][order[k]] for k in d])                     # [run, frame]
    has = np.isfinite(E).all(0)
    E, group = E[:, has], d[first][f"{split}_group"][order[first]][has]
    rows = [np.flatnonzero(group == g) for g in sorted(set(group.tolist()))]
    each = np.stack([E[:, r].mean(1) for r in rows], 1)                              # [run, group]
    rng, boot = np.random.default_rng(seed), np.empty((n, len(d)))
    for b in range(n):
        gs = rng.integers(0, len(rows), len(rows))
        boot[b] = np.mean([E[:, rng.choice(rows[g], len(rows[g]))].mean(1) for g in gs], 0)
    mean, best = each.mean(1), list(d).index(base) if base else int(each.mean(1).argmin())
    ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    return dict(best=list(d)[best], frames=len(group), groups=len(rows),
                runs={k: dict(error=round(float(mean[j]), 4), ci=ci(boot[:, j]), minus_best=round(float(mean[j] - mean[best]), 4),
                              minus_best_ci=ci(boot[:, j] - boot[:, best])) for j, k in enumerate(d)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--split", default="heldout", choices=["heldout", "seen"])
    ap.add_argument("--bar", type=float, default=None)
    ap.add_argument("--what", default="err", choices=["err", "deg"])
    ap.add_argument("--base", default=None, help="the run the others are compared with (default: the best)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = compare(a.files, a.split, what=a.what, base=a.base)
    ref = a.base or "best"
    print(f"{a.split}{', degrees' if a.what == 'deg' else ''}: {r['frames']} frames, {r['groups']} groups; {'against' if a.base else 'best'} {r['best']}")
    for k, x in sorted(r["runs"].items(), key=lambda kv: kv[1]["error"]):
        lo, hi = x["minus_best_ci"]
        note = ref if k == r["best"] else f"not told apart from the {ref}" if lo <= 0 <= hi else f"{'better' if hi < 0 else 'worse'} than the {ref}"
        bar = "" if a.bar is None else f" | bar {a.bar:g}: {'PASS' if x['error'] <= a.bar else 'no'}"
        print(f"  {k:<18} error {x['error']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}] | minus {ref} {x['minus_best']:+.4f} [{lo:+.4f}, {hi:+.4f}] {note}{bar}")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
