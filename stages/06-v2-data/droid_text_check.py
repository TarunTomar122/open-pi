# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "scikit-learn==1.7.2"]
# ///
"""Can the instruction alone tell DROID's failures from its successes? (README.md, D2)

droid_fail's texts are the operator's own notes, droid's are crowdsourced sentences. If a classifier that sees only the
text separates them, the value expert can do the same and learn the wording, not the outcome. This fits TF-IDF (words and
characters) with logistic regression on one shown phrasing per episode and reports the area under the ROC curve on
held-out episodes (0.5: nothing to learn from the text; above LIMIT: change the texts before V is used):

  by_episode     5 folds of episodes, as V meets them: a text may be in both parts
  by_text        5 folds of texts, so no held-out text was seen: the style alone
  own_split      trained on the stores' train episodes, tested on their val episodes
  fewer_words    no classifier: the shorter text is the failure

  uv run stages/06-v2-data/droid_text_check.py --root <data root>/datasets/v2 [--filter <data root>/derived/v2-quality/filter]

  ... --win-tasks <csv>     the wins with the operator's own text instead (droid_task_map.py build --outcome success)

It reads meta/episodes.parquet of the two stores and nothing else, writes nothing, and exits with 1 above LIMIT.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

LIMIT = 0.6


def episodes(root: Path, name: str, filters: Path | None = None,
             tasks: dict | None = None) -> list[tuple[list[str], str]]:
    """[(phrasings, split)] of a store's episodes that have a text and that filter_v2.py's list keeps.
    tasks: {the source's episode number: text}: these texts instead, and only the episodes that have one."""
    drop = set()
    if filters is not None:
        with open(filters / f"{name}.csv") as f:
            drop = {int(r["episode"]) for r in csv.DictReader(f) if r["keep"] == "no"}
    out = []
    for r in pq.read_table(root / name / "meta" / "episodes.parquet", columns=["episode", "instruction", "instructions", "split", "src_episode"]).to_pylist():
        texts = [t for t in (r["instructions"] or [r["instruction"]]) if (t or "").strip()]
        if tasks is not None:
            texts = [tasks[r["src_episode"]]] if texts and r["src_episode"] in tasks else []
        if texts and r["episode"] not in drop:
            out.append((texts, r["split"]))
    return out


def model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    kw = dict(min_df=2, sublinear_tf=True, lowercase=False)
    return make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", **kw),
                                    TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), **kw)),
                         LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))


def check(wins, failures, seed: int = 0, folds: int = 5) -> dict:
    """The areas under the curve (the module text) for two lists of (phrasings, split)."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    rng = np.random.default_rng(seed)
    eps = [(*e, 0) for e in wins] + [(*e, 1) for e in failures]
    text = np.array([" ".join(t[rng.integers(len(t))].lower().split()).rstrip(".").strip() for t, _, _ in eps], object)
    y, train = np.array([e[2] for e in eps]), np.array([e[1] == "train" for e in eps])

    def score(fit, held):
        return float(roc_auc_score(y[held], model().fit(text[fit], y[fit]).decision_function(text[held])))
    group = np.unique(text.astype(str), return_inverse=True)[1]
    kw = dict(n_splits=folds, shuffle=True, random_state=seed)
    out = dict(wins=len(wins), failures=len(failures),
               by_episode=np.mean([score(a, b) for a, b in StratifiedKFold(**kw).split(text, y)]),
               by_text=np.mean([score(a, b) for a, b in StratifiedGroupKFold(**kw).split(text, y, group)]),
               fewer_words=roc_auc_score(y, [-len(t.split()) for t in text]))
    if len(set(y[train])) == 2 and len(set(y[~train])) == 2:
        out["own_split"] = score(np.flatnonzero(train), np.flatnonzero(~train))
    seen = set(text[y == 0])
    out["failure_texts_also_on_a_win"] = np.mean([t in seen for t in text[y == 1]])
    return {k: v if isinstance(v, int) else round(float(v), 3) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="the packed stores (<data root>/datasets/v2)")
    ap.add_argument("--wins", default="droid")
    ap.add_argument("--failures", default="droid_fail")
    ap.add_argument("--filter", type=Path, default=None, help="filter_v2.py's lists: leave out the episodes the loader drops")
    ap.add_argument("--win-tasks", type=Path, default=None, help="CSV of episode_index, task, kind: its free texts replace the wins'")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tasks = None
    if a.win_tasks is not None:
        with open(a.win_tasks) as f:
            tasks = {int(r["episode_index"]): r["task"] for r in csv.DictReader(f) if r["kind"] == "free"}
    r = check(episodes(a.root, a.wins, a.filter, tasks), episodes(a.root, a.failures, a.filter), a.seed)
    print(json.dumps(r, indent=1))
    if r["by_episode"] > LIMIT:
        sys.exit(f"the text alone separates {a.failures} from {a.wins}: AUROC {r['by_episode']:.3f}, limit {LIMIT} (README.md, D2)")


if __name__ == "__main__":
    main()
