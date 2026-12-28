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
  position, episode length, task + position, task + length, task + both      (win or failure only)
            how far into its episode a draw is and how long that episode is, in seconds. The prefix holds neither, but the pictures tell a tidy
            finished scene from a first look, so an outcome that goes with them is one V can read off without judging anything. From the tables
            alone, over PLACES draws: with a few thousand it does not show
              position         alone, as the numbers above
              episode length   ranked within each task, so tasks of other lengths and other shares of failures do not count, and nothing is fitted.
                               This and the two columns below with the length in them are judged only where wins and failures are matched by length
                               (raiden_paired). Elsewhere a failure that runs to a time limit is longer than a win by nature (ArmnetBench: about
                               twice), and the value's target counts the time to go anyway: the numbers are given with a "~"
              task + ...       what they ADD to the task: the AUROC of boosted trees on the task and the number, less that of the task alone. The
                               task's own share is the text's business; were it counted here, tasks that fail 40% and 60% of the time would give
                               0.60 with positions that say nothing. With few episodes the length numbers them one by one, and task + both
                               can come out lower than its parts

Where wins and failures are matched one for one (V2Frames.matched: yam_abc_mistake by task and place, raiden_paired by task and length), what one fold holds
too much of the others hold too little of, so held-out folds push a clean set far below 0.5 and hide a leak. The text's model and the trees of the
place and the length are then fitted on the training split and scored on the validation split, which is matched by itself. The text's number is that
one or the folds', whichever is higher: folds only push it down there, so a high one is a leak, also one that the validation split does not have. The
loader counts the matched cells and stops when they are not even.

An AUROC above LIMIT is flagged, a position or a length above POSITION_LIMIT, an addition above ADDS, and the exit code is 1; so is a text below 1 -
LIMIT where nothing is matched (then the folds split what belongs together, and the score says nothing) and a paired domain with one outcome only. A length (where it is
judged) or an addition counts only when it holds with the pairs or episodes drawn anew (the lowest 2.5% of REDRAWS), as a validation split may have
few of them; one over its limit that does not hold has a "?" in the table. Where under FEW are scored, or so few that the error alone passes ADDS, a
note under the table says so: no flag there is no proof. A fold's score is of draws the fit has not seen, so chance gives about 0.5; with few episodes
it strays by 0.02 or so. vlen adds the text's tokens, the past frames and the wrist view up, so for negatives it can sit a little above 0.5 where each
part is at 0.5: a text of a set with a wrist view on a frame of one without is a mismatch V is meant to find. Run it after any change to the mix, the
stores, their texts or the prompt:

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
POSITION_LIMIT, PLACES = 0.55, 100_000
ADDS, REDRAWS = 0.05, 200
FEW = 50                                          # pairs or episodes: under it nothing is said to be judged, however well the redraws agree
NUMBERS = ("vlen", "past frames", "wrist", "valid steps")
ADDITIONS = {"task + position": (0,), "task + length": (1,), "task + both": (0, 1)}        # the columns of places()'s numbers beside the task
POSITIONS = ("position", "episode length", *ADDITIONS)
LENGTHS = ("episode length", "task + length", "task + both")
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
    F.store_manifest.TARS = False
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


def judge(rows: list[dict], y, group, val: tuple[list[dict], list] | None = None) -> dict:
    """{feature: AUROC} for the labels y. val: (rows, labels) of the validation split, to score the text on too (sources whose outcomes
    are matched): the higher of the two scores counts."""
    from sklearn.tree import DecisionTreeClassifier
    from droid_text_check import model
    y, group = np.asarray(y, int), np.unique(np.asarray(group, str), return_inverse=True)[1]
    text = np.array([r["text"] for r in rows], object)
    w = np.array([r["weight"] for r in rows], float)
    w = None if (w == 1).all() else w
    if len(set(text)) == 1:
        out = dict(text=0.5)
    elif val is None:
        out = dict(text=held_out(y, text, group, model, w=w))
    else:
        m = model()
        m.fit(text, y, **({} if w is None else {f"{m.steps[-1][0]}__sample_weight": w}))
        a = auroc(np.asarray(val[1], int), m.predict_proba(np.array([r["text"] for r in val[0]], object))[:, 1], [r["weight"] for r in val[0]])
        out = dict(text=Matched(np.fmax(a, held_out(y, text, group, model, w=w))))
    for k, name in enumerate(NUMBERS):
        x = np.array([r["numbers"][k] for r in rows], float)
        if len(set(x)) == 1:                          # the same for every draw
            out[name] = 0.5
            continue
        a = auroc(y, x, w)
        out[name] = max(a, 1 - a, held_out(y, x[:, None], group, lambda: DecisionTreeClassifier(min_samples_leaf=max(20, len(y) // 100), random_state=0), w=w))
    return out


def places(mix, sets, n: int, seed: int = 0):
    """(failure, [n, 2]: place in the episode from 0 to 1 and the episode's seconds, task, group) of n draws with an outcome out of the mix's
    sources number `sets`, from the tables."""
    from v2_frames import frame_rows_of
    g = np.random.default_rng((seed, 7, *sets))
    p = np.array([mix.n[k] for k in sets], float)
    fail, number, job, group = [], [], [], []
    for k, m in zip(sets, g.multinomial(n, p / p.sum())):
        s, f = mix.sets[k], mix.sets[k].f
        at = np.array([mix.pick(k, g) for _ in range(m)]) if k in mix.first else g.integers(int(mix.L[k]), size=m)
        row = np.asarray(frame_rows_of(s, at), np.int64)
        ep, i = np.unique(np.asarray(f.ep)[row], return_inverse=True)
        pair, rated = getattr(f, "pair", None) or {}, np.array([e not in f.unrated for e in ep.tolist()], bool)[i]
        name, rows = mix.names[k].removesuffix("+reason"), np.asarray(f.row_len)[row]
        fail.append(np.array([not f.success[e] for e in ep.tolist()], bool)[i][rated])
        # anywhere within its row: row 3 of 14 is a fraction that no episode of 60 rows has, and would tell the length instead of the place
        place = (np.asarray(f.frame)[row] + g.random(m)) / rows
        number.append(np.c_[place, (rows - 1) / np.array([f.fps[e] for e in ep.tolist()], float)[i]][rated])
        job.append(np.array([str(f.task.get(e, "")) for e in ep.tolist()], object)[i][rated])
        group.append(np.array([f"{name}/pair {pair[e]}" if e in pair else f"{name}/{e}" for e in ep.tolist()], object)[i][rated])
    return tuple(np.concatenate(x) for x in (fail, number, job, group))


def redrawn(got, group, seed: int = 0) -> list[float]:
    """got(weight per draw) with whole groups drawn anew, REDRAWS times."""
    g, k = np.random.default_rng(seed), int(group.max()) + 1
    return [got(np.bincount(g.integers(k, size=k), minlength=k)[group].astype(float)) for _ in range(REDRAWS)]


def ranked(y, x, job):
    """weights -> P(a failure's number is above a win's of the same task), ties a half, over all such pairs of draws."""
    code = np.unique(np.c_[job, x], axis=0, return_inverse=True)[1].reshape(-1)              # by task, then by the number
    task, tasks = np.zeros(code.max() + 1, np.int64), int(job.max()) + 1
    task[code] = job

    def got(w):
        lost, won = np.bincount(code, w * y, len(task)), np.bincount(code, w * (1 - y), len(task))
        under = np.cumsum(won) - won
        first = np.r_[0.0, np.cumsum(np.bincount(task, won, tasks))[:-1]][task]             # the wins of the tasks before this one
        n = (np.bincount(task, lost, tasks) * np.bincount(task, won, tasks)).sum()
        return float((lost * (under - first + won / 2)).sum() / n) if n else 0.5
    return got


def by_place(fail, number, job, group, val=None, noise: dict | None = None) -> dict:
    """{POSITIONS: AUROC, or for ADDITIONS what is added to the task's}, 0 where redrawing the groups does not bear it out. val: the same four of the
    validation split, to score the trees on (sources whose outcomes are matched). noise is given {addition: its standard deviation over the redraws}."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.tree import DecisionTreeClassifier
    y, number, group = np.asarray(fail, int), np.asarray(number, float), np.unique(np.asarray(group, str), return_inverse=True)[1]
    names, code, n = np.unique(np.asarray(job, str), return_inverse=True, return_counts=True)
    rank = np.minimum(np.argsort(np.argsort(-n, kind="stable"), kind="stable"), 249)           # the trees take up to 255 categories: the rarest tasks share one
    x = np.c_[rank[code], number]
    if val is None:
        splits = [(x[a], y[a], x[b], y[b], group[b]) for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, group)]
    else:
        at = {t: r for t, r in zip(names.tolist(), rank.tolist())}
        splits = [(x, y, np.c_[[at.get(str(t), 249) for t in val[2]], np.asarray(val[1], float)], np.asarray(val[0], int),
                   np.unique(np.asarray(val[3], str), return_inverse=True)[1])]
    splits = [s for s in splits if len(set(s[1])) == 2 and len(set(s[3])) == 2]
    if not splits:
        raise ValueError("no split with both outcomes to fit and to score on")

    def scores(cols, make):                           # of the held-out draws, split by split
        return [make().fit(a[:, cols], ya).predict_proba(b[:, cols])[:, 1] for a, ya, b, _, _ in splits]
    leaf = max(20, len(y) // 1000)
    trees = lambda: HistGradientBoostingClassifier(min_samples_leaf=leaf, categorical_features=[0], early_stopping=False, random_state=0)
    one = lambda: DecisionTreeClassifier(min_samples_leaf=max(20, len(y) // 100), random_state=0)
    a = auroc(y, number[:, 0])
    out = {"position": max(a, 1 - a, float(np.mean([auroc(s[3], p) for s, p in zip(splits, scores([1], one))])))}
    got = ranked(y, number[:, 1], code)
    v = got(np.ones(len(y)))
    sign = 1 if v >= 0.5 else -1                      # a longer failure, or a shorter one
    out["episode length"] = 0.5 + max(0.0, sign * (v - 0.5))
    sure = {"episode length": float(np.quantile([sign * (z - 0.5) for z in redrawn(got, group)], 0.025)) > 0}
    alone = [ranked(s[3], p, np.zeros(len(p), int)) for s, p in zip(splits, scores([0], trees))]
    for name, cols in ADDITIONS.items():
        more = [ranked(s[3], p, np.zeros(len(p), int)) for s, p in zip(splits, scores([0, *(c + 1 for c in cols)], trees))]
        adds = [m(np.ones(len(s[3]))) - t(np.ones(len(s[3]))) for m, t, s in zip(more, alone, splits)]
        again = [redrawn(lambda w: m(w) - t(w), s[4]) for m, t, s in zip(more, alone, splits)]
        out[name] = float(np.mean(adds))
        sure[name] = float(np.quantile(np.mean(again, 0), 0.025)) > 0
        if noise is not None:
            noise[name] = float(np.std(np.mean(again, 0)))
    return out | {k: Unsure(out[k]) for k, ok in sure.items() if not ok}


class Unsure(float):
    """A number that does not hold when the groups are drawn anew: shown, never flagged."""


class NotJudged(float):
    """A length's number in a domain that is not matched by length: shown, never flagged."""


class Matched(float):
    """A text's number where wins and failures are matched: a low one is what folds do to a clean set, so only one above LIMIT is flagged."""


def matched(mix, by: str = "") -> set[str]:
    """The domains whose wins and failures are matched one for one; by: on this ("place", "length")."""
    return {s.f.domain for s in mix.sets if (m := getattr(s.f, "matched", ())) and (not by or by in m)}


def rated(s) -> bool:
    """Whether any draw of a source has value data (raiden_teleop: none, a person drove every episode)."""
    f = s.f
    return not (getattr(f, "video_only", False) or getattr(f, "human_pose", False)
                or (len(getattr(f, "unrated", None) or ()) and set(getattr(f, "ep_start", ())) <= set(f.unrated)))


def probe(mix, prompter, settings, draws: int = 8000, wrong: float = 0.5, seed: int = 0, val=None) -> list[dict]:
    """The two questions on a V2Mix: [dict(question, where, n, y, auroc={feature: AUROC})], y the share of failures or negatives. val: the
    validation mix, needed when the mix has matched() domains."""
    base = lambda k: mix.names[k].removesuffix("+reason")
    paired, by = {}, {}
    for k, s in enumerate(mix.sets):
        f = s.f
        if not rated(s):
            continue
        by.setdefault(base(k), []).append(k)
        if getattr(f, "domain", "real").endswith("_paired") or getattr(f, "domain", "") == "sim":
            paired.setdefault(f.domain, []).append(k)
    other = {d: [k for k, s in enumerate(val.sets) if getattr(s.f, "domain", "") == d] if val is not None else [] for d in matched(mix) & set(paired)}
    if gone := sorted(d for d, sets in other.items() if not sets):
        raise ValueError(f"{', '.join(gone)}: wins and failures are matched, so the text, the place and the length are scored on the validation split, and none was given")
    out, by_length = [], matched(mix, "length")

    def add(question, where, rows, y, group, sets=()):
        y = [bool(v) for v in y]
        few, split = min(sum(y), len(y) - sum(y)) < 50, None
        if sets and not few and other.get(where):
            v = draw(val, prompter, settings, other[where], draws, 0.0, seed)
            split = v, [not r["win"] for r in v]
        out.append(dict(question=question, where=where, n=len(rows), y=float(np.mean(y)) if y else float("nan"),
                        auroc=None if few else judge(rows, y, group, split)))
        if sets and not few:
            a, b, noise = places(mix, sets, PLACES, seed), places(val, other[where], PLACES, seed) if other.get(where) else None, {}
            got = by_place(*a, val=b, noise=noise)
            out[-1]["auroc"].update({k: NotJudged(v) if k in LENGTHS and where not in by_length else v for k, v in got.items()})
            out[-1].update(noise=noise, scored=(len(set((b or a)[3])), "validation pairs" if b else "pairs or episodes, on held-out folds"))
        print(line(out[-1]), flush=True)
    for d, sets in paired.items():
        rows = draw(mix, prompter, settings, sets, draws, 0.0, seed)
        add("win or failure", d, rows, [not r["win"] for r in rows], [r["group"] for r in rows], sets)
    for name, sets in [*by.items(), ("all, as the mix draws them", [k for ks in by.values() for k in ks])]:
        rows = draw(mix, prompter, settings, sets, draws, wrong, seed + 1)
        add("negative or true", name, rows, [r["neg"] for r in rows], range(len(rows)))
    return out


def off(name: str, v: float) -> bool:
    return over(name, v) and not isinstance(v, (Unsure, NotJudged))


def over(name: str, v: float) -> bool:
    return not v <= (ADDS if name in ADDITIONS else POSITION_LIMIT) if name in POSITIONS else not (0 if isinstance(v, Matched) else 1 - LIMIT) <= v <= LIMIT


def notes(rows: list[dict]) -> list[str]:
    """What the table's marks mean, and where it can say little."""
    out, cells = [], [v for r in rows for v in (r["auroc"] or {}).values()]
    if any(isinstance(v, NotJudged) for v in cells):
        where = ", ".join(r["where"] for r in rows if any(isinstance(v, NotJudged) for v in (r["auroc"] or {}).values()))
        out.append(f"~ not judged: wins and failures are not matched by length in {where}, so failures may be longer or shorter by nature")
    if any(isinstance(v, Unsure) and over(k, v) for r in rows for k, v in (r["auroc"] or {}).items()):
        out.append("? over its limit, and not flagged because it does not hold when the pairs or episodes are drawn anew")
    for r in rows:
        error = {k: 2 * v for k, v in (r.get("noise") or {}).items() if not isinstance(r["auroc"][k], NotJudged)}
        if error and (r["scored"][0] < FEW or max(error.values()) > ADDS):
            out.append(f"TOO FEW to judge what is added to the task in {r['where']}: scored on {r['scored'][0]:,} {r['scored'][1]}, with an error (2 standard deviations, "
                       "from drawing them anew) of " + ", ".join(f"{v:.2f} for {k}" for k, v in error.items()) + f", against a limit of {ADDS:.2f}. No flag "
                       "there is no proof")
    return out


def shown(name: str, v: float) -> str:
    return f"{v:+.3f}" if name in ADDITIONS else f"{v:.3f}"


def line(r: dict) -> str:
    cell = lambda k, v: ("" if v is None else f"**{shown(k, v)}** !" if off(k, v) else f"{shown(k, v)} ~" if isinstance(v, NotJudged)
                         else shown(k, v) + " ?" * over(k, v))
    names = ("text", *NUMBERS, *POSITIONS)
    share = "failures" if r["question"].startswith("win") else "negatives"
    cells = ["too few of one kind"] + [""] * (len(names) - 1) if r["auroc"] is None else [cell(k, r["auroc"].get(k)) for k in names]
    return f"| {r['question']} | {r['where']} | {r['n']:,} ({100 * r['y']:.0f}% {share}) | " + " | ".join(cells) + " |"


def table(rows: list[dict]) -> str:
    head = ["question", "where", "draws", "text", *NUMBERS, *POSITIONS]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *map(line, rows)])


def flagged(rows: list[dict]) -> list[str]:
    return ([f"{r['question']}, {r['where']}: {k} {shown(k, v)}" for r in rows for k, v in (r["auroc"] or {}).items() if off(k, v)]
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
    val = F.build_mix("val", t, weights=F.DEFAULT_MIX) if matched(mix) else None
    rows = probe(mix, make_prompter(t.lm), T.v2_settings(t), a.draws, seed=a.seed, val=val)
    text, bad = "\n".join([table(rows), "", *(f"- {n}" for n in notes(rows))]).rstrip(), flagged(rows)
    end = f"{len(bad)} flagged (limit {LIMIT:.2f}, position and length {POSITION_LIMIT:.2f}, added to the task {ADDS:+.2f})" + "".join(f"\n- {x}" for x in bad)
    print(f"\n{text}\n\n{end}", flush=True)
    if a.out:
        a.out.write_text(f"{text}\n\n{end}\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
