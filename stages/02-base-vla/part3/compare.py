"""B minus A, term by term, for the paired check of V2.md, section 5k.

  python compare.py <out folder> A=a-s0 A2=a-s0-again B=b-s0 [A@1=a-s1 B@1=b-s1] [--skip 0.33]
Each arm is a folder of arm.sh. A name with @1 belongs to another seed: it is only compared with its own seed's A.
Training: the mean over the log lines after the first --skip share of the steps, and B - A line by line (the same draws).
Noise: how far A2 (A's command run again: the same seed, draws and start) is from A in the same number. Validation: the
last one, on the same held-out frames for one seed; its video numbers are the mean over the sources, by the samples each
gave (check_samples), and arms with other sources than A get a warning. The training loss of `reason` is not comparable when the split of the
text modes differs; its validation is (always full text).
"""
import json
import sys
from pathlib import Path

import numpy as np

TERMS = ["flow", "fast", "vit", "video", "selfflow", "reason", "text", "value"]
VIDEO = ["moving_true", "moving_swapped", "moving_noise", "moving_target_swapped", "mae_clean_real", "mae_clean_hidden"]


def over_sources(per_source: dict) -> dict:
    """The VIDEO numbers of a validation as one mean each over the sources that report it, weighted by their samples."""
    out = {}
    for k in VIDEO:
        got = [(x[k], x.get("check_samples") or 1) for x in per_source.values() if x.get(k) is not None]
        if got:
            out[k] = sum(v * n for v, n in got) / sum(n for _, n in got)
    return out


def load(folder):
    f = next(Path(folder).glob("page/runs/*/metrics.jsonl"))
    train, val, sources = {}, {}, set()
    for line in open(f):
        r = json.loads(line)
        if r.get("loss"):
            train[r["step"]] = r["loss"]
        if r.get("val"):
            d = dict(r["val"])
            det = r.get("val_detail") or {}
            d["chunk_mse"] = det.get("chunk_mse")
            d.update(over_sources(det.get("per_source") or {}))
            sources |= {n for n, x in (det.get("per_source") or {}).items() if any(x.get(k) is not None for k in VIDEO)}
            val[r["step"]] = {k: v for k, v in d.items() if v is not None}
    return train, val, sources


def line_diff(a, b, k, lo):
    s = [t for t in sorted(set(a) & set(b)) if t > lo and k in a[t] and k in b[t]]
    return np.array([a[t][k] for t in s]), np.array([b[t][k] for t in s])


def main():
    skip = float(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 0.33
    root, arms = Path(sys.argv[1]), dict(x.split("=") for x in sys.argv[2:] if "=" in x)
    runs = {n: load(root / f) for n, f in arms.items()}
    last = min(max(t) for t, *_ in runs.values())
    for n, (*_, s) in runs.items():
        if s != runs["A"][2]:
            print(f"WARNING {n}'s video numbers are over {', '.join(sorted(s)) or 'no source'}, A's over {', '.join(sorted(runs['A'][2])) or 'no source'}: "
                  "not the same mean")
    print(f"training: the mean over steps {int(last * skip)} to {last}\n| arm | term | A | arm | arm - A | % | lines above A |\n|---|---|---|---|---|---|---|")
    for n, (t, *_) in runs.items():
        ref = "A" + (n[n.index("@"):] if "@" in n else "")
        if n == ref:
            continue
        for k in TERMS:
            x, y = line_diff(runs[ref][0], t, k, last * skip)
            if len(x):
                print(f"| {n} | {k} | {x.mean():.4f} | {y.mean():.4f} | {(y - x).mean():+.4f} | {100 * (y.mean() / x.mean() - 1):+.2f} | {(y > x).mean():.0%} |")
    print("\nvalidation, by step\n| arm | term | " + " | ".join(str(s) for s in sorted(runs["A"][1])) + " |")
    for k in TERMS + ["chunk_mse"] + VIDEO:
        for n, (_, v, _) in runs.items():
            if any(k in x for x in v.values()):
                print(f"| {n} | {k} | " + " | ".join(f"{v[s][k]:.4f}" if k in v[s] else "" for s in sorted(v)) + " |")


if __name__ == "__main__":
    main()
