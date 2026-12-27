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
  position   failures drawn late in their episodes, wins early: the two position columns are flagged and nothing else; a place that goes
             with the outcome one way in one task and the other way in another is seen beside the task only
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

    def keep(rows, y, group):
        seen[len(seen)] = rows
        return judge(rows, y, group)
    # every soar text ends in a word that no droid text has, so a text tells the store
    kw = dict(flags=("--demo-wrong-text-rate", "0.03"), text=lambda ok, k: TASKS[k // 2 % 4].rstrip(".") + " now")
    P.judge = keep
    try:
        got, bad = run(**kw)
        rows = seen[len(seen) - 1]
        P.judge = lambda rows, y, group: judge([dict(r, weight=1.0) for r in rows], y, group)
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
    assert got[wins]["text"] > 0.8 and only(bad, wins, "text", "vlen", "task + position"), (got, bad)        # the last holds the task
    got, bad = run(wrist=lambda ok, k: ok or k % 10 == 1)
    assert got[wins]["wrist"] > 0.8 and only(bad, wins, "wrist", "vlen"), (got, bad)
    got, bad = run(rows=lambda ok, k: 14 if ok else 60)
    assert got[wins]["past frames"] > 0.7 and only(bad, wins, "past frames", "vlen", "valid steps"), (got, bad)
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


def test_position():
    import shortcut_probe as P
    g = np.random.default_rng(0)
    ep = np.repeat(np.arange(300), 40)
    fail, job, place = ep % 2 == 1, np.array(TASKS, object)[ep // 2 % 4], g.random(len(ep))
    group = np.array([f"pair {e // 2}" for e in ep], object)
    none = P.by_place(fail, place, job, group)
    late = P.by_place(fail, np.where(fail, place ** 0.5, place), job, group)
    turn = np.isin(job, TASKS[:2]) == fail            # late failures in two tasks, early ones in the other two
    both = P.by_place(fail, np.where(turn, place ** 0.4, 1 - place ** 0.4), job, group)
    ends = P.by_place(fail, np.where(fail, 0.2 + 0.6 * place, place), job, group)          # no failure near either end: a rank sees nothing
    row = lambda x: [dict(question="win or failure", where="x", n=len(ep), y=0.5, auroc=dict(text=0.5, **x))]
    assert not P.flagged(row(none)), none
    assert all(len(P.flagged(row(x))) == 2 for x in (late, ends)), (late, ends)
    assert len(P.flagged(row(both))) == 1 and both["task + position"] > 0.7, both
    assert not P.off("task + position", 0.2) and P.off("text", 0.2)
    assert P.table(row(late)).count("!") == 2 and len({x.count("|") for x in P.table(row(late)).split("\n")}) == 1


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
    for f in (test_clean, test_demo_rate, test_planted, test_position, test_two_arm_wrists):
        t = time.time()
        f()
        print(f"PASS  {f.__name__}  ({time.time() - t:.1f} s)", flush=True)
