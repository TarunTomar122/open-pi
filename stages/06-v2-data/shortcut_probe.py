# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scikit-learn==1.7.2",
# ]
# ///
"""What the value expert could read without looking: can the prefix of a training draw, its pictures and state left out, tell a
failure from a win, or a wrong-instruction negative from a true draw? (stages/02-base-vla/V2.md, section 5b)

The draws are training's own: the launch mix of v2_frames.build_mix through v2.V2Samples, with train.py's own arguments, only
every picture is the same one, so the stores' tables are enough and it runs on a CPU. Two questions:

  win or failure    in each paired domain, over the draws with value data
  negative or true  in each source (its reasoning view with it), and over all of them as the mix draws them

and per question the area under the ROC curve (AUROC; 0.5: nothing to learn) of each thing the prefix gives away by itself:

  text      the instruction as the model reads it, on held-out folds (of pairs or episodes, or of draws for negatives): TF-IDF of
            words and characters, capitals and full stops kept, with logistic regression (droid_text_check.model)
  vlen, past frames, wrist, valid steps
            the prefix's length in tokens, the past frames in it, whether it has a wrist view, and the real steps of the
            chunk Q reads: the better of "more means one of the two" and a small decision tree on held-out folds

An AUROC above LIMIT is flagged and the exit code is 1; so is a text below 1 - LIMIT (then the folds split what belongs together, and
the score says nothing) and a paired domain with one outcome only. A fold's score is of draws the fit has not seen, so chance
gives about 0.5; with few episodes it strays by 0.02 or so. vlen adds the text's tokens, the past frames and the wrist view up, so for
negatives it can sit a little above 0.5 where each part is at 0.5: a text of a set with a wrist view on a frame of one without is
a mismatch V is meant to find. Run it after any change to the mix, the stores, their texts or the prompt:

  OPI_DATA=<data root> uv run stages/06-v2-data/shortcut_probe.py [--draws 8000] [--out probe.md] [-- <train.py's flags>]

In the data root the packed stores need meta/, data/*.parquet and wrist*/*.parquet only, no tar files. It writes nothing but --out.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "02-base-vla"), str(HERE)]
LIMIT = 0.60
NUMBERS = ("vlen", "past frames", "wrist", "valid steps")
FLAGS = ["--stage", "2b", "--recipe", "v2", "--lm", "qwen3-4b", "--v2-data", "v2_frames:source", "--wrist", "1"]


def blank(*_):
    """Stripes, not one grey: a loader takes a flat wrist picture for a dead camera."""
    return np.tile(np.array([0, 255], np.uint8)[None, :, None], (8, 4, 3))


def no_pictures():
    """Every picture read from here on, in this process, is the same 8 x 8 one."""
    import v2_frames as F
    from loader import FrameStore
    F.ShardStore.image = blank
    FrameStore.image = blank
    F.WP.ready = lambda store, k: all(F.WP.paths(store, side, k)[1].exists() for side in F.WP.SIDES)        # without the tar files
    F.WP.split_stitched = lambda im: (im, im)         # an old picture of both wrists: two views of this size, not of 256


def draw(mix, prompter, settings, sets, n: int, wrong: float, seed: int = 0) -> list[dict]:
    """n training draws with value data out of the mix's sources number `sets`, as the mix draws them; `wrong` of them become
    wrong-instruction negatives. One dict a draw: the text, the numbers, win, negative, domain, group (its pair or episode), weight.
    With --demo-wrong-text-rate the demonstrations' share keeps its ratio to `wrong`, and a draw counts by its weight in the value loss."""
    import v2 as W
    demo = settings.get("demo_wrong_text_rate", -1.0)
    demo = demo * wrong / settings["wrong_instruction"] if demo > 0 and wrong > 0 else -1.0
    ds = W.V2Samples(mix, prompter, dict(settings, wrong_instruction=wrong, demo_wrong_text_rate=demo, instruction_dropout=0.0), seed=seed)
    g = np.random.default_rng((seed, *sets))
    p = np.array([mix.n[k] for k in sets], float)
    out, tried = [], 0
    while len(out) < n and tried < 20 * n:
        tried += 1
        k = sets[int(g.choice(len(sets), p=p / p.sum()))]
        i = int(mix.offsets[k]) + int(g.integers(int(mix.n[k])))
        ex = ds[(i, int(g.integers(1 << 31)))]
        if not ex["v_has"]:
            continue
        s, row = mix.sets[k], mix.locate(i)[1]
        while hasattr(s, "base"):                     # a view, or Bridge without its still rows: sample -> the base's sample
            row, s = int(s.rows[row]), s.base
        row = s.row(row) if hasattr(s, "row") else row
        ep = int(s.f.ep[row])
        pair = getattr(s.f, "pair", None) or {}
        head = prompter.tok.decode([t for t, kind in zip(ex["ids"][:ex["vlen"]], ex["kind"]) if kind == 0])
        wrist = len(ex["wrist_images"]) if "wrist_images" in ex else int(ex["has_wrist"])       # how many views, or whether one
        out.append(dict(text=head.split("Task: ", 1)[1].rstrip("\n"), win=ex["v_orig_success"], neg=ex["v_neg"], domain=ex["v_domain"],
                        group=f"{mix.names[k].removesuffix('+reason')}/{f'pair {pair[ep]}' if ep in pair else ep}",
                        numbers=(ex["vlen"], len(ex["past_images"]), wrist, int(np.sum(ex.get("action_valid", ex["action_mask"])))),
                        weight=ex.get("v_weight", 1.0)))
    return out


def auroc(y, score, w=None) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score, sample_weight=w))


def held_out(y, x, group, make, seed: int = 0, folds: int = 5, w=None) -> float:
    """The mean AUROC of make() on the held-out folds of the groups; w: what each draw counts for (None: all the same)."""
    from sklearn.model_selection import StratifiedGroupKFold
    got = []
    for a, b in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(y, y, group):
        if len(set(y[a])) == 2 and len(set(y[b])) == 2:
            m = make()
            last = f"{m.steps[-1][0]}__" if hasattr(m, "steps") else ""        # a pipeline hands the weights to its last step
            m.fit(x[a], y[a], **({} if w is None else {f"{last}sample_weight": w[a]}))
            got.append(auroc(y[b], m.predict_proba(x[b])[:, 1], None if w is None else w[b]))
    return float(np.mean(got)) if got else float("nan")


def judge(rows: list[dict], y, group) -> dict:
    """{feature: AUROC} for the labels y."""
    from sklearn.tree import DecisionTreeClassifier
    from droid_text_check import model
    y, group = np.asarray(y, int), np.unique(np.asarray(group, str), return_inverse=True)[1]
    text = np.array([r["text"] for r in rows], object)
    w = np.array([r["weight"] for r in rows], float)
    w = None if (w == 1).all() else w
    out = dict(text=0.5 if len(set(text)) == 1 else held_out(y, text, group, model, w=w))
    for k, name in enumerate(NUMBERS):
        x = np.array([r["numbers"][k] for r in rows], float)
        if len(set(x)) == 1:                          # the same for every draw
            out[name] = 0.5
            continue
        a = auroc(y, x, w)
        out[name] = max(a, 1 - a, held_out(y, x[:, None], group, lambda: DecisionTreeClassifier(min_samples_leaf=max(20, len(y) // 100), random_state=0), w=w))
    return out


def probe(mix, prompter, settings, draws: int = 8000, wrong: float = 0.5, seed: int = 0) -> list[dict]:
    """The two questions on a V2Mix: [dict(question, where, n, y, auroc={feature: AUROC})], y the share of failures or negatives."""
    base = lambda k: mix.names[k].removesuffix("+reason")
    paired, by = {}, {}
    for k, s in enumerate(mix.sets):
        f = s.f
        if getattr(f, "video_only", False) or getattr(f, "human_pose", False):
            continue
        by.setdefault(base(k), []).append(k)
        if getattr(f, "domain", "real").endswith("_paired") or getattr(f, "domain", "") == "sim":
            paired.setdefault(f.domain, []).append(k)
    out = []

    def add(question, where, rows, y, group):
        y = [bool(v) for v in y]
        few = min(sum(y), len(y) - sum(y)) < 50
        out.append(dict(question=question, where=where, n=len(rows), y=float(np.mean(y)) if y else float("nan"),
                        auroc=None if few else judge(rows, y, group)))
        print(line(out[-1]), flush=True)
    for d, sets in paired.items():
        rows = draw(mix, prompter, settings, sets, draws, 0.0, seed)
        add("win or failure", d, rows, [not r["win"] for r in rows], [r["group"] for r in rows])
    for name, sets in [*by.items(), ("all, as the mix draws them", [k for ks in by.values() for k in ks])]:
        rows = draw(mix, prompter, settings, sets, draws, wrong, seed + 1)
        add("negative or true", name, rows, [r["neg"] for r in rows], range(len(rows)))
    return out


def off(v: float) -> bool:
    return not 1 - LIMIT <= v <= LIMIT


def line(r: dict) -> str:
    cell = lambda v: f"**{v:.3f}** !" if off(v) else f"{v:.3f}"
    share = "failures" if r["question"].startswith("win") else "negatives"
    cells = ["too few of one kind"] + [""] * len(NUMBERS) if r["auroc"] is None else [cell(v) for v in r["auroc"].values()]
    return f"| {r['question']} | {r['where']} | {r['n']:,} ({100 * r['y']:.0f}% {share}) | " + " | ".join(cells) + " |"


def table(rows: list[dict]) -> str:
    head = ["question", "where", "draws", "text", *NUMBERS]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *map(line, rows)])


def flagged(rows: list[dict]) -> list[str]:
    return ([f"{r['question']}, {r['where']}: {k} {v:.3f}" for r in rows for k, v in (r["auroc"] or {}).items() if off(v)]
            + [f"{r['question']}, {r['where']}: hardly any of one kind" for r in rows if r["auroc"] is None])


def main():
    argv = sys.argv[1:]
    own, rest = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=8000, help="draws with value data per row of the table")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="write the table here too")
    a = ap.parse_args(own)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import train as T
    import v2_frames as F
    from batches import make_prompter
    t = T.parse_args(FLAGS + rest)
    t.vit_head_text = False                           # the text table of the ViT head: nothing V or Q reads
    no_pictures()
    mix = F.build_mix("train", t, weights=F.DEFAULT_MIX)
    rows = probe(mix, make_prompter(t.lm), T.v2_settings(t), a.draws, seed=a.seed)
    text, bad = table(rows), flagged(rows)
    end = f"{len(bad)} flagged (limit {LIMIT:.2f})" + "".join(f"\n- {x}" for x in bad)
    print(f"\n{text}\n\n{end}", flush=True)
    if a.out:
        a.out.write_text(f"{text}\n\n{end}\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
