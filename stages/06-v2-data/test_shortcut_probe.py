# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "av==19.1.0",
#   "scikit-learn==1.7.2",
# ]
# ///
"""Tests of shortcut_probe.py on small synthetic stores; needs the language model's tokenizer, no data.

  uv run stages/06-v2-data/test_shortcut_probe.py

  clean      a paired store and a robot store whose texts, lengths and wrist views say nothing: no flag, through the loader's
             own build_mix, without one picture read
  demo_rate  the same stores with --demo-wrong-text-rate 0.03: the demonstrations are swapped five times less often than the paired
             rollouts, and no flag, as each draw counts by its weight in the value loss; without the weights the store alone tells
  planted    a text only failures have, wins with a wrist view, short wins, and negatives as they were drawn before 26 December
             (each text equally often, in lower case): each one flagged in its own column, the others not
  position   failures drawn late in their episodes, wins early: the position columns are flagged and nothing else; a place that goes
             with the outcome one way in one task and the other way in another is seen beside the task only
  length     the same for the episode's length: longer failures, and failures longer in one task and shorter in another
  natural_length   failures twice as long where nothing is matched by length: told with a "~" and not flagged; a note where too few pairs are scored
  priors     tasks that fail 40% and 60% of the time, each with episodes of its own length, and places that say nothing: no flag, although
             the task and the place together reach 0.60
  matched    wins and failures matched one for one by task and place: held-out folds miss a leak of 0.59, the validation split does not,
             and a clean set passes; a probe without that split is refused
  matched_text     one sentence a task and as many wins as failures in each: held-out folds put the text under 0.40, the validation split does not and
             nothing is flagged; a planted wording is, also in the training split alone
  two_arm_wrists   a two-arm robot's wrist pictures, old layout and new, are two views without being read
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "02-base-vla"), str(HERE)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
TASKS = ["Put the Carrot on the plate.", "open the drawer", "Fold the cloth", "push the button twice"]


def stores(root: Path, text=lambda ok, k: TASKS[k // 2 % 4], rows=lambda ok, k: 30 + 5 * (k // 2 % 3), wrist=lambda ok, k: False):
    """soar with 80 episodes, 40 pairs of a win and a failure, and droid with 48, "open the drawer" in 4 of 10 of them."""
    import test_v2_fixes as TF
    eps = [dict(success=k % 2 == 0) for k in range(80)]
    TF.make_store(root, "soar", [TF.eef_episode(rows(e["success"], k), text=text(e["success"], k), **e) for k, e in enumerate(eps)])
    d = root / "soar"
    t = pq.read_table(d / "meta" / "episodes.parquet")
    t = t.append_column("match_group", pa.array([f"g{k // 8}" for k in range(80)])).append_column("pair", pa.array([k // 2 for k in range(80)]))
    pq.write_table(t, d / "meta" / "episodes.parquet")
    info = json.loads((d / "meta" / "info.json").read_text())
    (d / "meta" / "info.json").write_text(json.dumps(dict(info, value_only=True, domain="soar_paired")))
    seen = {(k, r): TF.jpeg(90, 40, r) if wrist(e["success"], k) else None for k, e in enumerate(eps) for r in range(rows(e["success"], k))}
    TF.make_wrist(d, seen)
    TF.make_store(root, "droid", [TF.eef_episode(40, text=TASKS[(0, 1, 1, 2, 3)[k % 5]]) for k in range(48)])
    for name in ("soar", "droid"):                    # the tables are enough
        (root / name / "frames" / "shard-0000.tar").unlink()
    (d / "wrist" / "shard-0000.tar").unlink()


def run(flags=(), **kw):
    """{(question, where): {feature: AUROC}} and the flags of a probe on such stores; flags: more of train.py's."""
    import shortcut_probe as P
    import test_v2_fixes as TF
    import train as T
    import v2_frames as F
    from batches import make_prompter
    tmp = tempfile.TemporaryDirectory(prefix="opi-probe-")
    root = Path(tmp.name)
    stores(root, **kw)
    settings = T.v2_settings(T.parse_args(["--stage", "2b", "--recipe", "v2", "--wrist", "1", *flags]))
    P.no_pictures()
    with TF.clean_env(OPI_V2_IDLE="0"), redirect_stdout(io.StringIO()):
        mix = F.build_mix("train", SimpleNamespace(data_root=str(root), wrist=1), root=root, bridge=False, weights=dict(soar=0.5, droid=0.5))
        rows = P.probe(mix, make_prompter("qwen3"), settings, draws=2000)
    tmp.cleanup()
    assert P.table(rows).count("\n") == len(rows) + 1
    return {(r["question"], r["where"]): r["auroc"] for r in rows}, P.flagged(rows)


def test_clean():
    got, bad = run()
    assert set(got) == {("win or failure", "soar_paired"), *(("negative or true", x) for x in ("soar", "droid", "all, as the mix draws them"))}, got
    assert not bad, (bad, got)


def test_demo_rate():
    import shortcut_probe as P
    both = "negative or true", "all, as the mix draws them"
    seen, judge = {}, P.judge

    def keep(rows, y, group, val=None):
        seen[len(seen)] = rows
        return judge(rows, y, group, val)
    # every soar text ends in a word that no droid text has, so a text tells the store
    kw = dict(flags=("--demo-wrong-text-rate", "0.03"), text=lambda ok, k: TASKS[k // 2 % 4].rstrip(".") + " now")
    P.judge = keep
    try:
        got, bad = run(**kw)
        rows = seen[len(seen) - 1]
        P.judge = lambda rows, y, group, val=None: judge([dict(r, weight=1.0) for r in rows], y, group, val)
        plain, flagged = run(**kw)
    finally:
        P.judge = judge
    share = {d: np.mean([r["neg"] for r in rows if r["domain"] == d]) for d in ("soar_paired", "real")}
    assert not bad and abs(share["soar_paired"] - 0.5) < 0.05 and abs(share["real"] - 0.1) < 0.03, (bad, got, share)
    assert plain[both]["text"] > 0.6 and any("all, as the mix" in x for x in flagged), plain
    print(f"all draws, text: {got[both]['text']:.3f} weighted, {plain[both]['text']:.3f} not; swapped {share}")


def test_planted():
    import v2_frames as F
    wins = ("win or failure", "soar_paired")
    only = lambda bad, where, *names: bad and all(x.startswith(f"{where[0]}, {where[1]}: ") and x.split(": ")[1].rsplit(" ", 1)[0] in names for x in bad)
    # failures of one task say it in other words, a win of each wording exists, so the loader keeps both
    got, bad = run(text=lambda ok, k: TASKS[0] if (ok and k % 20) or (not ok and k % 20 == 1) else TASKS[2])
    assert got[wins]["text"] > 0.8 and only(bad, wins, "text", "vlen"), (got, bad)
    got, bad = run(wrist=lambda ok, k: ok or k % 10 == 1)
    assert got[wins]["wrist"] > 0.8 and only(bad, wins, "wrist", "vlen"), (got, bad)
    got, bad = run(rows=lambda ok, k: 14 if ok else 60)
    assert got[wins]["past frames"] > 0.7 and only(bad, wins, "past frames", "vlen", "valid steps"), (got, bad)
    assert got[wins]["episode length"] == 1.0 and got[wins]["task + length"] > 0.3, "told, and not judged: SOAR is not matched by length"
    # the wrong instructions as before 26 December
    new = F.V2Frames.other_instruction

    def old(self, i, draw=0, pick=None):
        texts = sorted(set(self.task.values()) - {self.task[int(self.ep[i])]})
        return texts[int(np.random.default_rng(draw).integers(len(texts)))]
    F.V2Frames.other_instruction = old
    try:
        got, bad = run()
    finally:
        F.V2Frames.other_instruction = new
    assert got["negative or true", "droid"]["text"] > 0.8 and got["negative or true", "soar"]["text"] > 0.6, got
    assert not [x for x in bad if x.startswith("win")], bad


def told(*x, **kw) -> set[str]:
    """The columns of by_place that would be flagged."""
    import shortcut_probe as P
    row = dict(question="win or failure", where="x", n=len(x[0]), y=0.5, auroc=dict(text=0.5, **P.by_place(*x, **kw)))
    text = P.table([row])
    assert len({line.count("|") for line in text.split("\n")}) == 1 and text.count("!") == len(P.flagged([row])), text
    return {f.removeprefix("win or failure, x: ").rsplit(" ", 1)[0] for f in P.flagged([row])}


def episodes(n=300, rows=40, seed=0):
    """(failure, place, seconds, task, pair) of n episodes in pairs of a win and a failure, `rows` draws of each."""
    g = np.random.default_rng(seed)
    ep = np.repeat(np.arange(n), rows)
    return ep % 2 == 1, g.random(len(ep)), g.normal(60, 10, n // 2)[ep // 2], np.array(TASKS, object)[ep // 2 % 4], np.array([f"pair {e // 2}" for e in ep], object)


def test_position():
    import shortcut_probe as P
    fail, place, long, job, group = episodes()
    of = lambda place: (fail, np.c_[place, long], job, group)
    turn = np.isin(job, TASKS[:2]) == fail            # late failures in two tasks, early ones in the other two
    beside = {"task + position", "task + both"}
    assert told(*of(place)) == set()
    assert told(*of(np.where(fail, place ** 0.5, place))) == {"position", *beside}
    assert told(*of(np.where(fail, 0.2 + 0.6 * place, place))) == {"position", *beside}          # no failure near either end: a rank sees nothing
    assert told(*of(np.where(turn, place ** 0.4, 1 - place ** 0.4))) == beside
    assert P.off("task + position", 0.06) and not P.off("task + position", -0.2) and P.off("text", 0.2) and P.off("position", float("nan"))
    assert not P.off("task + length", P.Unsure(0.3)) and P.shown("task + length", 0.06) == "+0.060"
    row = dict(question="win or failure", where="x", n=9, y=0.5, auroc={"text": 0.5, "task + length": P.Unsure(0.09), "task + both": P.Unsure(0.01)})
    assert "+0.090 ?" in P.line(row) and "+0.010 |" in P.line(row) and "!" not in P.line(row)
    assert [n[0] for n in P.notes([row])] == ["?"]


def test_natural_length():
    """ArmnetBench's numbers of episodes, made up: 515 wins and 1,532 failures that run twice as long. Told with a "~", no flag; matched by length they would be
    flagged. And the note about too few pairs: with 14 validation pairs, not with 2,047 episodes."""
    import shortcut_probe as P
    g = np.random.default_rng(3)
    n, rows = 515 + 1532, 20
    lost = np.arange(n) >= 515
    ep, task = np.repeat(np.arange(n), rows), g.integers(4, size=n)
    x = np.c_[g.random(len(ep)), (g.normal(30, 4, n) * (1 + lost))[ep]]
    noise = {}
    got = P.by_place(lost[ep], x, np.array(TASKS, object)[task[ep]], np.array([f"e{e}" for e in ep], object), noise=noise)
    row = dict(question="win or failure", where="armnetbench_paired", n=len(ep), y=0.75, noise=noise, scored=(2047, "pairs or episodes"))
    judged = dict(row, auroc=dict(text=0.5, **got))
    told_ = dict(row, auroc=dict(text=0.5, **{k: P.NotJudged(v) if k in P.LENGTHS else v for k, v in got.items()}))
    assert len(P.flagged([judged])) == 3 and P.notes([judged]) == [] and got["episode length"] > 0.8 and got["task + length"] > 0.2, (got, noise)
    assert P.flagged([told_]) == [] and P.line(told_).count(" ~ |") == 3 and "armnetbench_paired" in P.notes([told_])[0] and len(P.notes([told_])) == 1
    few = dict(judged, where="m", noise={"task + position": 0.01, "task + length": 0.07, "task + both": 0.06}, scored=(14, "validation pairs"))
    note = [n for n in P.notes([few]) if n.startswith("TOO FEW")]
    assert len(note) == 1 and "14 validation pairs" in note[0] and "0.14 for task + length" in note[0], note
    assert P.notes([dict(few, noise={"task + length": 0.001})]) and not P.notes([dict(few, noise={"task + length": 0.001}, scored=(50, "validation pairs"))])
    print({k: round(float(v), 3) for k, v in told_["auroc"].items()})


def test_length():
    fail, place, long, job, group = episodes()
    of = lambda long: (fail, np.c_[place, long], job, group)
    assert told(*of(long + 12 * fail)) == {"episode length", "task + length", "task + both"}
    assert told(*of(long - 12 * fail)) == {"episode length", "task + length", "task + both"}
    turn = np.isin(job, TASKS[:2]) == fail
    assert {"task + length", "task + both"} <= told(*of(long + 25 * turn))
    # in every task the same lengths for wins and failures, though the tasks' lengths are far apart
    assert told(*of(long + 100 * np.isin(job, TASKS[:2]))) == set()


def test_priors():
    """Review finding M2 of 14A-2."""
    import shortcut_probe as P
    from sklearn.ensemble import HistGradientBoostingClassifier
    g = np.random.default_rng(1)
    n, rows = 1200, 40
    ep = np.repeat(np.arange(n), rows)
    task = ep % 4
    fail = (g.random(n) < np.array([0.4, 0.6, 0.4, 0.6])[np.arange(n) % 4])[ep]
    x = np.c_[g.random(len(ep)), (np.array([30, 60, 90, 120])[np.arange(n) % 4] + g.normal(0, 8, n))[ep]]
    group = np.array([f"e{e}" for e in ep], object)
    y = fail.astype(int)
    raw = P.held_out(y, np.c_[task, x[:, 0]], ep, lambda: HistGradientBoostingClassifier(min_samples_leaf=48, categorical_features=[0], random_state=0))
    assert raw > 0.58 and P.auroc(y, x[:, 1]) > 0.52, raw                          # what would have been flagged
    got = P.by_place(fail, x, np.array(TASKS, object)[task], group)
    assert told(fail, x, np.array(TASKS, object)[task], group) == set(), got
    # a place that does say something is still seen beside such tasks
    late = np.c_[np.where(fail, x[:, 0] ** 0.6, x[:, 0]), x[:, 1]]
    assert {"position", "task + position"} <= told(fail, late, np.array(TASKS, object)[task], group)
    print(f"task and place together {raw:.3f}; the place adds {got['task + position']:+.3f}, the length {got['task + length']:+.3f}")


def matched_rows(leak: float, seed: int, tasks=25, eps=16, cell=200):
    """(failure, numbers, task, group): in every task and tenth of an episode as many failures as wins, out of a few episodes each, so that the
    episodes of one fold hold more of one kind there and the others less. leak: the share of one outcome's rows taken out of a cell afterwards, of
    the wins in five tenths of every task and of the failures in the other five, the same cells whatever the seed: the tasks stay even."""
    g, h = np.random.default_rng(seed), np.random.default_rng(99)
    sign = np.array([h.permutation(10) < 5 for _ in range(tasks)])
    out = []
    for t in range(tasks):
        for k in range(10):
            for lost in (False, True):
                n = int(round(cell * (1 - leak))) if lost == sign[t, k] else cell
                e = g.choice(eps, 2, replace=False)[g.integers(2, size=n)]                  # two episodes give this cell's rows
                out += [(lost, (k + x) / 10, f"task {t:02d}", f"{t}/{i}") for x, i in zip(g.random(n), e.tolist())]
    fail, place, job, group = zip(*out)
    seconds = np.random.default_rng((seed, 5)).normal(60, 10, (tasks, eps))                 # which say nothing
    return np.array(fail), np.c_[place, [seconds[tuple(map(int, x.split("/")))] for x in group]], np.array(job, object), np.array(group, object)


def test_matched():
    """Review finding M1 of 14A-2."""
    import shortcut_probe as P
    said = {}
    for leak in (0.0, 0.3):
        a, b = matched_rows(leak, 1), matched_rows(leak, 2)
        folds, split = P.by_place(*a), P.by_place(*a, val=b)
        # what is really there: every cell's own share of failures
        cells = np.unique([f"{t} {int(10 * p)}" for t, p in zip(a[2], a[1][:, 0])], return_inverse=True)[1]
        real = P.auroc(a[0], (np.bincount(cells, a[0]) / np.bincount(cells))[cells])
        said[leak] = dict(real=round(real, 3), folds=round(folds["task + position"], 3), validation=round(split["task + position"], 3))
        hit = {k for k, v in split.items() if P.off(k, v)}
        assert ({"task + position"} <= hit <= {"position", "task + position", "task + both"}) if leak else not hit, (leak, said, hit)
        assert folds["task + position"] < P.ADDS, said                             # held-out folds say nothing of it
    assert said[0.0]["real"] == 0.5 and 0.57 < said[0.3]["real"] < 0.62, said
    mix = SimpleNamespace(names=["m"], sets=[SimpleNamespace(f=SimpleNamespace(domain="m_paired", matched=("place",), unrated=set(), ep_start={0: 0}))])
    try:
        P.probe(mix, None, {})
    except ValueError as e:
        assert "m_paired" in str(e) and "validation" in str(e)
    else:
        raise AssertionError("matched outcomes were scored on folds")
    print(said)


def text_rows(pairs: int, leak: float, seed: int, n=4000):
    """raiden_paired's kind of set, as judge() takes it: one sentence a task, pairs of a win and a failure of the same task. A pair's two
    episodes have other lengths and the next pair has them the other way round, so a task is even and a fold is not.
    leak: the share of the failures that end in another word."""
    g = np.random.default_rng(seed)
    length = np.repeat(np.random.default_rng((seed, 1)).uniform(20, 300, (pairs // 2, 2)), 2, axis=0)
    length[1::2] = length[1::2, ::-1]
    k = g.choice(2 * pairs, n, p=(length / length.sum()).reshape(-1))
    pair, lost = k // 2, k % 2 == 1
    said = np.random.default_rng((seed, 2)).random(2 * pairs) < leak
    rows = [dict(text=TASKS[p // 2 % 4] + (" again" if f and said[e] else ""), numbers=(9, 5, 1, 8), weight=1.0) for p, f, e in zip(pair.tolist(), lost.tolist(), k.tolist())]
    return rows, lost.tolist(), [f"pair {p}" for p in pair]


def test_matched_text():
    import shortcut_probe as P
    said = {}
    for name, train, other in (("clean", 0.0, 0.0), ("leak", 0.8, 0.8), ("leak in the training split alone", 0.8, 0.0)):
        (rows, y, group), val = text_rows(24, train, 2), text_rows(16, other, 3)[:2]
        folds, both = P.judge(rows, y, group)["text"], P.judge(rows, y, group, val)["text"]
        said[name] = dict(folds=round(folds, 3), matched=round(both, 3))
        assert P.off("text", both) == (train > 0) and P.off("text", folds), said      # the clean one's folds: what was flagged on 28 December
    # a low score is no alarm where outcomes are matched, and still one elsewhere; no score at all is one in both
    assert P.off("text", 0.3) and not P.off("text", P.Matched(0.3)) and P.off("text", P.Matched(0.61)) and P.off("text", P.Matched("nan"))
    print(said)


def test_two_arm_wrists():
    """Both layouts of a two-arm robot's wrist pictures count as two views, without the pictures."""
    import shortcut_probe as P
    import test_wrist_pair as TW
    for add in (TW.add_stitched, TW.add_pair):
        root, d = TW.two_arm_store()
        add(d, (0, 1))
        for f in d.glob("*/shard-*.tar"):
            f.unlink()
        P.no_pictures()
        x = TW.source_of(TW.frames_and_text(root)[0])[0].get(7)
        assert x["has_wrist"] and x[TW.LEFT].shape == x[TW.RIGHT].shape == x["image"].shape, (add.__name__, sorted(x))
        shutil.rmtree(root)


if __name__ == "__main__":
    for f in (test_clean, test_demo_rate, test_planted, test_position, test_natural_length, test_length, test_priors, test_matched, test_matched_text, test_two_arm_wrists):
        t = time.time()
        f()
        print(f"PASS  {f.__name__}  ({time.time() - t:.1f} s)", flush=True)
