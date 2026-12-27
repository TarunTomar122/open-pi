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
"""Tests of the value-only view yam_abc_mistake (yam_mistakes.py, v2_frames.MistakeView) on a made-up yam_abc store: no data and no GPU.
`chains`, `insulation`, `probe` and `run` need the language model's tokenizer.

  uv run stages/06-v2-data/test_yam_mistakes.py              # every test
  uv run stages/06-v2-data/test_yam_mistakes.py -k balance   # the names holding "balance" (one word)

The store has a hard task (35% of its rows are mistakes), an easy one (2%), three between, one without a mistake, one with too few mistake episodes, episodes with
a "trim" label and episodes nobody labelled. What is checked is what the built mix holds and draws, by the labels written into the store.

  balance    in the built view and in the draws (with TD partners): only the five tasks with enough of both, each half mistakes; no trim episode, no
             unlabelled one; the same rows with no matching tell the task
  chains     a partner is one TD step on, in the same segment and of the same outcome; no mistake is matched twice; a mistake without room is lost
  tasks      5 and 5 episodes count, 4 do not; another number through $OPI_V2_MISTAKE_MIN_EPS, and 1 with --smoke
  trims      a big store without one "trim" label is refused, and one packed again in part; so is a mix whose view cannot be made
  opt_in     the default mix is that of a loader that does not know the view; the ways in; $OPI_V2_FAILURES=off
  unchanged  yam_abc's rows, samples, partners and share of the other sources beside the view
  insulation the value loss alone, for mistakes and clean rows; every parameter outside the value expert has no gradient
  even       a view with one row too few in one task and tenth stops the run, in both splits
  probe      shortcut_probe.py, scored on the validation split, finds nothing; it finds the task and the place in the episode in the same store with
             no matching, and the place with matching by task alone
  decoy      with $OPI_DATA at another folder nothing there is read or written
  cache      the mix as mix_cache.py writes and reads it, --turn-boost, and the wrist views
  fixed_val  the fixed validation frames of the view's domain
  run        train.py --smoke with the view in $OPI_V2_MIX
"""
from __future__ import annotations

import collections
import contextlib
import copy
import functools
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "02-base-vla"), str(HERE)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import train as T  # noqa: E402  (first: batches.py puts the folder of another train.py on the path)
import v2 as W  # noqa: E402
import test_v2_fixes as TF  # noqa: E402
import test_yam as TY  # noqa: E402
import v2_frames as F  # noqa: E402
import yam_mistakes as M  # noqa: E402

VIEW, BASE = "yam_abc_mistake", "yam_abc"
HARD, EASY, NONE, FEW = "Fold the towel.", "Put the cup on the plate.", "Open the drawer.", "Stack the bowls."
MORE = ["Hang the mug on the hook.", "Close the box.", "Sort the forks and spoons."]
KEPT = {HARD, EASY, *MORE}
WEIGHTS = {BASE: 0.7, VIEW: 0.3}
ROWS = 300


def plan(seed=0):
    """The episodes: dict(task, split, mistakes [(first, last + 1)], trim (first, last + 1) or None, labelled)."""
    g = np.random.default_rng(seed)
    eps = []

    def add(task, n, bad=0, length=0, **kw):
        """n episodes, the first `bad` of them with `length` rows of mistakes, in two stretches if they are long; as in the real
        store many lie early and none in the last tenth"""
        for k in range(n):
            at = []
            if k < bad and length > 60:
                a, b = length // 2, length - length // 2
                x = int(g.integers(0, ROWS // 2 - a + 1))
                y = int(g.integers(ROWS // 2, ROWS * 9 // 10 - b + 1))
                at = [(x, x + a), (y, y + b)]
            elif k < bad:
                x = int(g.integers(0, ROWS * 6 // 10 - length + 1))
                at = [(x, x + length)]
            eps.append(dict(dict(task=task, split="train", mistakes=at, trim=None, labelled=True), **kw))
    add(HARD, 16, 10, 168)                            # 1,680 of 4,800 rows
    add(EASY, 50, 8, 36)                              # 288 of 15,000
    add(NONE, 12)
    for k, task in enumerate(MORE):                   # so that no task is half of anything: then a wrong instruction can be drawn as often as a true one
        add(task, 15, 8, 75 + 15 * k)
    add(FEW, 14, 4, 60)
    for task in (HARD, EASY, *MORE):
        add(task, 2, 2, 36, trim=(5, 15))             # a mistake and a trim in one episode
        add(task, 2, trim=(40, 60))
        add(task, 6, labelled=False)
        add(task, 4, 3, 48, split="val")
    return [eps[i] for i in g.permutation(len(eps))]


def write(root: Path, eps, labels=True, size=8) -> Path:
    """eps as a packed yam_abc store under root, with the label columns as yam_modal.py packs them and pictures of size x size."""
    pics = [TF.jpeg(60 + 7 * r % 120, 20, r, size=size) for r in range(ROWS)]
    TF.make_store(root, BASE, [TY.yam_episode(*TY.walk(ROWS, i), text=e["task"], split=e["split"], frames=pics) for i, e in enumerate(eps)])
    p = root / BASE / "meta" / "episodes.parquet"
    t = pq.read_table(p)
    names, starts = [], []
    for e in eps:
        cut = e["trim"]
        x = [(0, "Reach for it.")] + ([(cut[0], "trim"), (cut[1], "Put it down.")] if cut else [(ROWS // 2, "Put it down.")])
        names.append([n for _, n in x] if e["labelled"] else [])
        starts.append([r for r, _ in x] if e["labelled"] else [])
    if labels:
        t = (t.append_column("skip_rows", pa.array([[r for ab in e["mistakes"] for r in ab] for e in eps], pa.list_(pa.int64())))
             .append_column("subtask_rows", pa.array(starts, pa.list_(pa.int64())))
             .append_column("subtasks", pa.array(names, pa.list_(pa.string())))
             .append_column("has_subtasks", pa.array([e["labelled"] for e in eps])))
    pq.write_table(t, p)
    return root


@functools.lru_cache(maxsize=None)
def shared() -> tuple[Path, list]:
    root = Path(tempfile.mkdtemp(prefix="opi-abc-mistake-"))
    eps = plan()
    return write(root, eps), eps


@contextlib.contextmanager
def store(eps, **kw):
    root = Path(tempfile.mkdtemp(prefix="opi-abc-mistake-"))
    try:
        yield write(root, eps, **kw)
    finally:
        shutil.rmtree(root)


def build(root, split="train", weights=WEIGHTS, args=None, **env):
    """(the mix, what it printed) through the loader's own build_mix."""
    out = io.StringIO()
    with TF.clean_env(**env), redirect_stdout(out):
        mix = F.build_mix(split, args or SimpleNamespace(data_root=None), root=root, bridge=False, weights=weights)
    return mix, out.getvalue()


def refused(root, **kw):
    """build_mix stops and names the view and what to do."""
    try:
        build(root, **kw)
    except RuntimeError as e:
        assert f"{VIEW} cannot be made" in str(e) and "OPI_V2_MISTAKE_MIN_EPS" in str(e), e
        return
    raise AssertionError("a view that cannot be made was left out")


def truth(mix, eps, index):
    """(task, inside a labelled mistake, the episode in the store) of a draw of the mix, from the plan and the stored row, not from the view's own
    numbers."""
    k, i = mix.locate(index)                          # an index past the pool names a sample directly (row_index)
    s = mix.sets[k]
    r = s.row(i)
    e = int(s.f.ep[r]) // (2 if mix.names[k] == VIEW else 1)
    row = int(s.f.stored_row[r])
    return eps[e]["task"], any(a <= row < b for a, b in eps[e]["mistakes"]), e


def row_index(mix, i) -> int:
    """The index of the mix that names sample i of the view."""
    return len(mix) + int(mix.raw[mix.names.index(VIEW)]) + i


def auroc(y, score):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def prior(tasks, bad) -> float:
    """The AUROC of a task's own share of mistakes as the score, in sample."""
    n = collections.defaultdict(list)
    for t, b in zip(tasks, bad):
        n[t].append(b)
    share = {t: np.mean(v) for t, v in n.items()}
    return auroc(bad, [share[t] for t in tasks])


def test_balance():
    root, eps = shared()
    raw = [(e["task"], any(a <= r < b for a, b in e["mistakes"])) for e in eps if e["split"] == "train" and e["labelled"] and not e["trim"]
           and e["task"] in KEPT for r in range(ROWS)]
    by = {t: np.mean([b for x, b in raw if x == t]) for t in (HARD, EASY)}
    assert abs(by[HARD] - 0.35) < 0.001 and abs(by[EASY] - 0.02) < 0.002 and prior(*zip(*raw)) > 0.7, (by, prior(*zip(*raw)))
    said = {}
    for idle in ("0", "1"):
        for split in ("train", "val"):
            mix, text = build(root, split, OPI_V2_IDLE=idle)
            s = mix.sources[VIEW]
            k = mix.names.index(VIEW)
            assert mix.L[k] == len(s) and mix.n[k] >= len(s) and VIEW not in mix.row_weights
            # every sample of the built source
            got = [truth(mix, eps, row_index(mix, i)) for i in range(len(s))]
            wins = [s.outline(i)["value"]["success"] for i in range(len(s))]
            assert [not w for w in wins] == [b for _, b, _ in got]
            count = collections.Counter((t, b) for t, b, _ in got)
            assert {t for t, _ in count} == KEPT, count
            assert all(count[t, True] == count[t, False] > 0 for t in KEPT), count
            # and in every tenth of the episodes of every task
            tenth = [int(s.f.frame[r]) * 10 // int(s.f.row_len[r]) for r in map(s.row, range(len(s)))]
            cells = collections.Counter((t, x, b) for (t, b, _), x in zip(got, tenth))
            assert all(cells[t, x, True] == cells[t, x, False] for t, x, _ in cells), cells
            assert split == "val" or len({x for _, x, _ in cells}) >= 8, cells
            used = {e for _, _, e in got}
            assert all(eps[e]["labelled"] and not eps[e]["trim"] and eps[e]["split"] == split for e in used)
            assert prior([t for t, _, _ in got], [b for _, b, _ in got]) == 0.5
            assert len({s.row(i) for i in range(len(s))}) == len(s)
            if split == "train" and idle == "0":
                assert s.matched["rows"] + s.matched["lost"] == sum(b - a for e in eps if e["split"] == split and e["labelled"] and not e["trim"]
                                                                    and e["task"] in KEPT for a, b in e["mistakes"])
                assert f"{VIEW}: {s.matched['rows']:,} mistake rows" in text
            if split == "val":
                continue
            # and the training draws: a sample, then its TD partner, over the slots of the whole mix
            it = iter(W.PairedNumbered(range(len(mix)), 3, mix.partner))
            view = [x for x in (next(it)[0] for _ in range(200_000)) if mix.locate(x)[0] == k]
            drawn = [truth(mix, eps, x) for x in view]
            half = {t: np.mean([b for x, b, _ in drawn if x == t]) for t in sorted(KEPT)}
            # a sample without a partner gives its second draw to the whole mix, so the view, with its short chains, gets a little under its 30%
            assert 0.26 < len(view) / 200_000 < 0.305, len(view)
            assert all(abs(v - 0.5) < 0.03 for v in half.values()) and abs(prior([d[0] for d in drawn], [d[1] for d in drawn]) - 0.5) < 0.015, half
            # exactly: every sample and every partner once is even to the last draw, and so are the pool's slots but for their rounding
            each = collections.Counter(got[x][:2] for i in range(len(s)) for x in (i, s.partner(i)) if x >= 0)
            assert all(each[t, True] == each[t, False] for t in KEPT), each
            slots = np.bincount([mix.locate(j)[1] for j in range(int(mix.offsets[k]), int(mix.offsets[k + 1]))], minlength=len(s))
            assert slots.min() >= 1 and slots.max() - slots.min() <= 1
            said[f"idle {idle}"] = dict(rows=dict((f"{t} {'mistake' if b else 'clean'}", n) for (t, b), n in sorted(count.items())),
                                        drawn={t: round(float(v), 3) for t, v in half.items()})
    return said


def test_chains():
    root, eps = shared()
    mix, _ = build(root)
    s, b = mix.sources[VIEW], mix.sources[BASE]
    clean = set(b.rows.tolist())
    n = 0
    for i in range(len(s)):
        j, r = s.partner(i), s.row(i)
        e, row = int(s.f.ep[r]), int(s.f.stored_row[r])
        seg = [k for k, (x, y) in enumerate(eps[e // 2]["mistakes"]) if x <= row < y]
        assert bool(seg) == bool(e % 2) and (seg or r in clean)                 # a clean row is one that yam_abc itself draws
        assert seg or not any(y <= row < y + 25 for _, y in eps[e // 2]["mistakes"])       # and no past picture of it (5 s) shows a mistake
        if j < 0:
            continue
        n += 1
        q = s.row(j)
        assert q == r + F.VALUE_N and s.f.ep[q] == e                            # so v2.collate links them
        assert not seg or eps[e // 2]["mistakes"][seg[0]][1] > int(s.f.stored_row[q])
    assert n > 0.5 * len(s)
    # what the model side makes of a pair and of a mistake beside a clean row of the same episode one step on
    s5 = W.settings_from_args(dict(history=5, value=True, quality=True, act_dim=32, **W.STAGE5_V2))
    from batches import make_prompter
    p = make_prompter("qwen3")
    i = next(i for i in range(len(s)) if s.partner(i) >= 0 and s.f.ep[s.row(i)] % 2)
    c = W.collate([W.v2_example(p, x, s5, None) for x in (s.get(i), s.get(s.partner(i)))])
    assert c["v_next"].tolist() == [1, -1] and not np.asarray(c["v_success"]).any()
    rows = {s.row(i): i for i in range(len(s))}
    edge = [(i, rows[r + F.VALUE_N]) for r, i in rows.items() if r + F.VALUE_N in rows and s.f.ep[r] // 2 == s.f.ep[r + F.VALUE_N] // 2 != 0
            and s.f.ep[r] != s.f.ep[r + F.VALUE_N]]
    assert not edge                                   # no clean row comes 8 rows before a mistake or 25 after one
    two = [next(i for i in range(len(s)) if s.f.ep[s.row(i)] % 2 == k) for k in (0, 1)]
    assert W.collate([W.v2_example(p, s.get(x), s5, None) for x in two])["v_next"].tolist() == [-1, -1]
    # the return: the true time to go, and the penalty of a failure
    for i in two:
        v = s.get(i)["value"]
        ex = W.v2_example(p, s.get(i), s5, None)
        want = -0.4 * (v["ep_len"] - 1 - v["frame"]) / v["fps"] / v["t_ref"] - (0 if v["success"] else W.STAGE5_V2.get("fail_penalty", 0.4))
        assert v["ep_len"] == ROWS and abs(ex["v_return"] - max(-1, want)) < 1e-6, (ex["v_return"], want)
    # the matching itself: chains by step and segment, the long ones first, nothing twice, no room is a loss
    assert M.chains([0, 1, 4, 5, 8, 20, 24], [0, 0, 0, 0, 1, 1, 1], 4).tolist() == [[0, 2], [1, 2], [8, 1], [20, 2]]
    # three episodes of 1,000 rows (100 to a tenth), the third of another task
    start, length, task = {0: 0, 1: 1000, 2: 2000}, dict.fromkeys(range(3), 1000), {0: "a", 1: "a", 2: "b"}
    match = lambda bad, ep, good, ep2: [x if k else x.tolist() for k, x in enumerate(M.match(np.array(bad), ep, np.array(good), ep2, start, length, task, 4))]
    assert match([[10, 3]], [0], [[1000, 25]], [1]) == [[[10, 1008, 3]], dict(rows=3, same_episode=0, lost=0)]          # as near its own place as steps of 4 go
    assert match([[10, 3], [20, 2]], [0, 0], [[1000, 25]], [1])[0] == [[10, 1008, 3], [20, 1020, 2]]
    assert match([[10, 3], [310, 2]], [0, 0], [[1000, 4], [1300, 1]], [1, 1])[1] == dict(rows=3, same_episode=0, lost=2)       # no room
    assert match([[10, 2]], [0], [[1100, 25]], [1])[1]["lost"] == 2             # never from another tenth
    assert match([[10, 2]], [0], [[2000, 25]], [2])[1]["lost"] == 2             # nor from another task
    assert match([[10, 2]], [0], [[40, 4]], [0])[1] == dict(rows=2, same_episode=2, lost=0)
    # of two places as near, the one in the episode that is owed clean rows: episode 1 has a mistake too, though in another tenth
    start[3], length[3], task[3] = 3000, 1000, "a"
    for other, taken in ((1, 1012), (3, 3012)):
        got = match([[12, 2], [1000 * other + 500, 6]], [0, other], [[1012, 2], [3012, 2]], [1, 3])[0]
        assert [12, taken, 2] in got, got
    assert M.tenths(25).tolist() == [k * 10 // 25 for k in range(25)]
    return dict(samples=len(s), with_partner=n)


def test_tasks():
    root, eps = shared()
    seen = lambda mix: {eps[int(e) // 2]["task"] for e in np.unique(mix.sources[VIEW].f.ep[mix.sources[VIEW].rows])}
    assert M.MIN_EPISODES == 5
    assert seen(build(root)[0]) == KEPT                                 # FEW has 4 episodes with a mistake
    assert seen(build(root, OPI_V2_MISTAKE_MIN_EPS="4")[0]) == {*KEPT, FEW}
    assert seen(build(root, args=SimpleNamespace(data_root=None, smoke=True))[0]) == {*KEPT, FEW}
    refused(root, OPI_V2_MISTAKE_MIN_EPS="60")
    # the rule at its edge, on both counts
    e = lambda task, bad, good: [dict(task=task, mistakes=[(0, 4)] if k < bad else []) for k in range(bad + good)]
    some = dict(enumerate(e("a", 5, 5) + e("b", 4, 50) + e("c", 50, 4) + e("d", 1, 1) + e("e", 9, 0)))
    assert M.both_kinds(some, 5) == {"a"} and M.both_kinds(some, 4) == {"a", "b", "c"} and M.both_kinds(some, 1) == {"a", "b", "c", "d"}
    for v in ("0", "-1", "x"):
        try:
            build(root, OPI_V2_MISTAKE_MIN_EPS=v)
            raise RuntimeError(f"{v} was taken")
        except ValueError:
            pass


def test_trims():
    root, eps = shared()
    et = pq.read_table(root / BASE / "meta" / "episodes.parquet")
    got = M.marks(et)
    assert set(got) == {i for i, e in enumerate(eps) if e["labelled"] and not e["trim"]}
    assert all(got[i]["mistakes"] == eps[i]["mistakes"] for i in got)
    was = M.TRIMS_EXPECTED
    M.TRIMS_EXPECTED = 50
    try:
        M.marks(et)                                   # it has trims
        none = [None if x is None else ["Put it down." if t == "trim" else t for t in x] for x in et["subtasks"].to_pylist()]
        try:
            M.marks(et.set_column(et.column_names.index("subtasks"), "subtasks", pa.array(none)))
            raise AssertionError("a store without one trim label was taken")
        except RuntimeError as e:
            assert "trim" in str(e)
    finally:
        M.TRIMS_EXPECTED = was
    # a store of which a part was packed again: one of the 29 has lost its label, another still has it; the size does not matter
    assert len(M.TRIMMED) == 29
    old, new = sorted(M.TRIMMED)[:2]
    src, names = et["src_episode"].to_pylist(), et["subtasks"].to_pylist()
    i, j = [k for k, e in enumerate(eps) if e["trim"]][:2]
    src[i], src[j] = old, new
    put = lambda t, c, v: t.set_column(t.column_names.index(c), t.schema.field(c), pa.array(v, t.schema.field(c).type))
    part = put(et, "src_episode", src)
    assert set(M.marks(part)) == set(got)
    names[j] = [t for t in names[j] if t != "trim"]
    try:
        M.marks(put(part, "subtasks", names))
        raise AssertionError("a store that was packed again in part was taken")
    except RuntimeError as e:
        assert str(new) in str(e) and "1 of 29" in str(e), e
    with store(plan()[:40], labels=False) as bare:
        refused(bare)
        refused(bare, weights=None, OPI_V2_MIX=f"{BASE}=0.9,{VIEW}=0.1")
        assert build(bare, weights=None)[0].names == [BASE]                     # nobody asked for the view
    # rows that episode_fixes.py marks are not mistakes, and no sample's chunk touches them
    import episode_fixes as EF
    listed, real = EF.listed(), EF.listed
    e0 = next(i for i, e in enumerate(eps) if e["mistakes"] and e["task"] == HARD and e["split"] == "train" and not e["trim"])
    x, y = eps[e0]["mistakes"][0]
    row = dict(source=BASE, source_task="", src_episode=str(e0), instruction=HARD, fix="skip", why="arm", first=str(x + 4), last=str(x + 9))
    EF.listed = lambda *a: {**listed, BASE: {**listed.get(BASE, {}), ("", e0): [row]}}
    try:
        s = build(root, OPI_V2_IDLE="0")[0].sources[VIEW]
    finally:
        EF.listed = real
    rows = {int(s.f.stored_row[r]) for r in s.rows if s.f.ep[r] == 2 * e0 + 1}
    assert rows and all(not (r + 8 > x + 4 and r < x + 9) for r in rows)


@contextlib.contextmanager
def unknown():
    """A loader that does not know the view."""
    kept = {k: d.pop(VIEW) for k, d in (("s", F.SOURCES),)}
    try:
        yield
    finally:
        F.SOURCES[VIEW] = kept["s"]


def test_opt_in():
    import types
    root, _ = shared()
    assert VIEW in F.SOURCES and VIEW not in F.DEFAULT_MIX and VIEW not in F.COOLDOWN_MIX
    now, said = build(root, weights=None)
    with unknown():
        was, said_was = build(root, weights=None)
    assert VIEW not in now.sources and VIEW not in said and said == said_was
    assert now.contents() == was.contents() and now.names == was.names and now.share == was.share
    assert now.cooldown().share == was.cooldown().share
    # the ways in
    a = build(root, weights=None, OPI_V2_MIX=f"{BASE}=0.7,{VIEW}=0.3")[0]
    assert a.names == [BASE, VIEW] and a.contents() == build(root)[0].contents()
    only, said = build(root, weights=None, OPI_V2_MIX=f"{VIEW}=1", OPI_V2_SOURCES=VIEW)
    assert only.names == [VIEW] and BASE not in only.sources and np.array_equal(only.sources[VIEW].rows, a.sources[VIEW].rows)
    assert build(root, OPI_V2_SOURCES=BASE)[0].names == [BASE]
    # one line in the table of v2_frames.py is all that the final mix needs
    pool = dict(F.MIX_GROUPS[F.VALUE_POOL])
    F.DEFAULT_MIX[VIEW] = 0.01
    try:
        assert VIEW in build(root, weights=None)[0].names
        assert VIEW not in build(root, weights=None, OPI_V2_FAILURES="off")[0].names
    finally:
        del F.DEFAULT_MIX[VIEW]
    assert pool == F.MIX_GROUPS[F.VALUE_POOL] and isinstance(F, types.ModuleType)
    # a view cannot be packed
    import subprocess
    r = subprocess.run([sys.executable, str(HERE / "pack_v2.py"), "--source", VIEW], capture_output=True, text=True)
    assert r.returncode == 2 and "invalid choice" in r.stderr, r.stderr[-400:]


def same(x, y, where=""):
    if isinstance(x, dict):
        assert x.keys() == y.keys(), where
        for k in x:
            same(x[k], y[k], f"{where}/{k}")
    elif isinstance(x, np.ndarray):
        assert x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), where
    else:
        assert x == y or (x != x and y != y), (where, x, y)


def test_unchanged():
    root, _ = shared()
    alone, _ = build(root, weights={BASE: 1.0})
    both, _ = build(root)
    a, b = alone.sources[BASE], both.sources[BASE]
    assert np.array_equal(a.rows, b.rows) and a.f.success == b.f.success and a.f.unrated == b.f.unrated and a.f.t_ref == b.f.t_ref
    assert a.f.task == b.f.task and np.array_equal(a.f.ep, b.f.ep) and b.f.role == "bc" and not b.f.value_only and a.f.source == b.f.source == BASE
    assert [a.partner(i) for i in range(len(a))] == [b.partner(i) for i in range(len(b))]
    for i in range(0, len(a), 97):
        same(a.get(i, i), b.get(i, i))
    # the policy's draws: yam_abc gets the share it was given, and its own rows as before
    assert abs(both.share[BASE] - 0.7) < 1e-4 and both.sources[VIEW].f is not b.f
    assert both.sources[VIEW].f.state is b.f.state                              # no second copy of the big arrays
    drawn = set(b.rows.tolist())
    v = both.sources[VIEW]
    assert not drawn & {int(r) for r in v.rows if v.f.ep[r] % 2}                # yam_abc draws no mistake
    try:
        v.leave_out([0])
        raise AssertionError("the view lost episodes")
    except NotImplementedError:
        pass


def test_insulation():
    import torch
    import vla as V
    from batches import make_prompter
    root, _ = shared()
    mix, _ = build(root)
    s, p = mix.sources[VIEW], make_prompter("qwen3")
    full = T.v2_settings(T.parse_args(["--stage", "2b", "--recipe", "v2"]))
    x = [i for i in range(len(s)) if s.partner(i) >= 0]
    bad, ok = next(i for i in x if s.f.ep[s.row(i)] % 2), next(i for i in x if not s.f.ep[s.row(i)] % 2)
    for mode in ("bc", "none", "low_q"):              # whatever happens to other failures
        for i in (bad, ok):
            raw = dict(s.get(i), video_frames=np.zeros((3, 256, 256, 3), np.uint8), has_video=True, future_seconds=np.array([0.8, 1.6], np.float32))
            raw.update(codes=np.arange(9), reason=None)
            assert raw["value"]["value_only"] and not raw["value"]["bc"]
            assert W.policy_role(raw["value"], dict(full, fail_policy=mode)) == (False, False)
            ex = W.v2_example(p, raw, dict(full, fail_policy=mode), None)
            assert ex["v_has"] and ex["v_success"] == (i == ok) and ex["v_domain"] == "yam_abc_mistake_paired"
            assert not np.asarray(ex["action_mask"]).any() and ex["n_codes"] <= 0 and not any(t >= 0 for t in ex["reason_tgt"])
            assert mode != "none" or not ex["has_video"] and "video_frames" not in ex
    # in a run with video the loader itself gives this source no target, whatever the run does with failures
    film = copy.copy(s)
    film.latents, film.video = object(), "frames"
    assert not any(film.outline(i)["video"] or film.get(i)["has_video"] for i in (bad, ok))
    b = copy.copy(mix.sources[BASE])
    b.latents, b.video = film.latents, film.video
    assert b.outline(0)["video"] and b.get(0)["has_video"]
    st = W.settings_from_args(dict(history=5, value=True, quality=True, act_dim=32, **W.STAGE5_V2))
    torch.manual_seed(0)
    m = V.build("qwen3", "2b", weights="random", tiny=True, seed=0, v2=st).eval()
    with torch.no_grad():                             # the zero-initialised heads, awake
        for h in (m.v2.value.v_head, m.v2.value.q_head):
            h.weight.normal_(0, 0.5, generator=torch.Generator().manual_seed(1))
    big = lambda x: dict(x, **{k: x[k].repeat(32, -3).repeat(32, -2) for k in ("image", "past_images")})         # the ViT reads no 8 x 8
    b = W.collate([W.v2_example(p, big(s.get(i)), st, None) for i in (bad, s.partner(bad), ok, s.partner(ok))])
    o = W.Trainer(m, st, quality_start=0).robot_loss(b, torch.Generator().manual_seed(1), step=5)
    assert o["value_n"] == 4 and o["fast_n"] == o["flow_n"] == o["reason_n"] == 0, o
    zero = {k: float(torch.as_tensor(o[k]).detach()) for k in ("fast_sum", "flow_sum", "vit_sum", "reason_sum")}
    assert not any(zero.values()), zero
    (o["value_sum"] + o["fast_sum"] + o["flow_sum"] + o["vit_sum"] + o["reason_sum"]).backward()
    moved = [n for n, x in m.named_parameters() if x.grad is not None and float(x.grad.abs().max()) > 0]
    assert moved and all(n.startswith("v2.value") for n in moved), moved
    # its own balance domain, half and half, and no other domain's numbers change
    bal = W.OutcomeBalance(0.4, 0.5)
    g, tot = np.random.default_rng(0), [0.0, 0.0]
    for k in range(400):
        dom = ["yam_abc_mistake_paired"] * 8 + ["real"] * 56
        win = [*(g.random(8) < 0.6), *(g.random(56) < 0.9)]
        bal.update(dom, win, [True] * 64)
        w = bal.weights(dom, win, [True] * 64)
        if k > 200:
            tot[0] += sum(x for x, a in zip(w[:8], win) if not a)
            tot[1] += sum(w[:8])
    assert abs(tot[0] / tot[1] - 0.5) < 0.03, tot
    return dict(value=round(float(o["value_sum"].detach()), 3), other=zero, parameters=len(moved))


@contextlib.contextmanager
def unmatched(by_task: bool = False):
    """The view without its matching: every mistake row and every clean row of the kept tasks; by_task: as many clean rows as mistakes of each task,
    wherever they lie in the episode. The loader's own count of the cells, which would stop such a view, is off."""
    match, samples, even, all_ = M.match, M.samples, F.check_even, {}

    def keep(bad, bad_ep, good, good_ep, start, length, task, step):
        if by_task:
            left = collections.Counter()
            for (_, n), e in zip(bad.tolist(), bad_ep):
                left[task[e]] += n
            some = []
            for i in np.random.default_rng(0).permutation(len(good)).tolist():
                if left[task[good_ep[i]]] > 0:
                    left[task[good_ep[i]]] -= int(good[i, 1])
                    some.append(i)
            all_.update(bad=bad, good=good[some])
        else:
            all_.update(bad=bad, good=good)
        return match(bad, bad_ep, good, good_ep, start, length, task, step)

    def every(matches, step):
        c = np.concatenate([all_["bad"], all_["good"]])
        x = [(r + step * j, i < len(all_["bad"]), j + 1 < n) for i, (r, n) in enumerate(c.tolist()) for j in range(n)]
        return tuple(np.array(v) for v in zip(*sorted(x)))
    M.match, M.samples, F.check_even = keep, every, lambda *a, **kw: None
    try:
        yield
    finally:
        M.match, M.samples, F.check_even = match, samples, even


def test_even():
    root, _ = shared()
    samples = M.samples
    for lost in (False, True):
        def short(matches, step):
            rows, wrong, on = samples(matches, step)
            keep = np.arange(len(rows)) != np.flatnonzero(wrong == lost)[0]
            return rows[keep], wrong[keep], on[keep]
        for split in ("train", "val"):
            with mock.patch.object(M, "samples", short):
                try:
                    build(root, split=split)
                except RuntimeError as e:
                    assert "matched one for one, and 1 of" in str(e) and ", tenth " in str(e), e
                else:
                    raise AssertionError((lost, split, "an uneven view was drawn from"))
    mix, _ = build(root)
    assert mix.sources[VIEW].f.matched == ("place",)


def test_probe():
    import shortcut_probe as P
    from batches import make_prompter
    with tempfile.TemporaryDirectory(prefix="opi-abc-mistake-") as tmp:
        # as many episodes as a probe needs for its folds: each fold holds out whole pairs (here: whole episodes of yam_abc)
        # and more of the validation split, on which matched outcomes are scored
        root = write(Path(tmp), plan(1) + plan(2) + [e for k in range(3, 9) for e in plan(k) if e["split"] == "val"])
        (root / BASE / "frames" / "shard-0000.tar").unlink()                    # the tables are enough
        kept = F.ShardStore.image
        try:
            P.no_pictures()
            settings = T.v2_settings(T.parse_args(["--stage", "2b", "--recipe", "v2", "--wrist", "1"]))
            both = lambda: [build(root, split=split, args=SimpleNamespace(data_root=None, wrist=1))[0] for split in ("train", "val")]
            mixes = [both()]
            with redirect_stdout(io.StringIO()), unmatched():
                mixes.append(both())
            with unmatched(by_task=True):
                mixes.append(both())
            assert all(P.matched(m) == {"yam_abc_mistake_paired"} for m, _ in mixes)
            with redirect_stdout(io.StringIO()):
                rows, control, control2 = (P.probe(m, make_prompter("qwen3"), settings, draws=4000, val=v) for m, v in mixes)
        finally:
            F.ShardStore.image = kept
    got, bad = {(r["question"], r["where"]): r["auroc"] for r in rows}, P.flagged(rows)
    wins = got["win or failure", "yam_abc_mistake_paired"]
    assert not bad, (bad, got)
    assert abs(next(r["y"] for r in rows if r["question"].startswith("win")) - 0.5) < 0.03
    # the probe does see it when the mistakes stand beside every clean row of their tasks
    where = "win or failure, yam_abc_mistake_paired: "
    named = lambda rows: {x.removeprefix(where).rsplit(" ", 1)[0] for x in P.flagged(rows) if x.startswith(where)}
    told, told2 = (next(r["auroc"] for r in x if r["question"].startswith("win")) for x in (control, control2))
    assert told["text"] > 0.65 and {"text", "position", "task + position"} <= named(control), P.flagged(control)       # all episodes here have one length
    # with the tasks even and the places not, only the place tells
    assert {"task + position"} <= named(control2) <= set(P.POSITIONS), P.flagged(control2)
    short = lambda x: {k: round(v, 3) for k, v in x.items()}
    return dict(short(wins), flags=len(bad), unmatched=short(told), matched_by_task_alone=short(told2))


def test_decoy():
    """$OPI_DATA at a folder with a store of its own, another one: the mix comes from root alone, no file of the decoy is opened, and none changes."""
    root, _ = shared()
    want = build(root)[0].contents()
    with tempfile.TemporaryDirectory(prefix="opi-decoy-") as tmp:
        d = Path(tmp).resolve()
        write(d / "datasets" / "v2", [dict(task=NONE, split="train", mistakes=[(3, 9)], trim=None, labelled=True)] * 3)
        for x in ("derived/v2-quality", "derived/reason-v2", "derived/ivy"):
            (d / x).mkdir(parents=True)
            (d / x / "poison.parquet").write_bytes(b"not a table")
        state = lambda: {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(d.rglob("*"))}
        before, opened, on = state(), [], [True]

        def hook(event, a):
            if on[0] and event in ("open", "os.listdir", "os.scandir", "os.mkdir", "os.rename", "os.remove") and a and isinstance(a[0], (str, bytes, os.PathLike)):
                if str(d) in os.path.realpath(os.fsdecode(a[0])):
                    opened.append((event, a[0]))
        sys.addaudithook(hook)
        try:
            (d / "datasets" / "v2" / BASE / "meta" / "info.json").read_text()
            assert opened                             # the hook sees it
            opened.clear()
            mix, _ = build(root, OPI_DATA=str(d))
            s = mix.sources[VIEW]
            for i in range(0, len(s), 50):
                s.get(i, i)
            on[0] = False
        finally:
            on[0] = False
        assert mix.contents() == want and not opened, opened
        assert state() == before


def test_cache():
    import mix_cache as MC
    root, eps = shared()
    TF.make_wrist(root / BASE, {(e, r): TF.jpeg(60 + r % 120, 40, r) for e in range(len(eps)) for r in range(ROWS)}, folder="wrist_left")
    TF.make_wrist(root / BASE, {(e, r): None if e % 3 == 0 else TF.jpeg(90 + r % 120, 40, r) for e in range(len(eps)) for r in range(ROWS)}, folder="wrist_right")
    try:
        mix, _ = build(root, args=SimpleNamespace(data_root=None, wrist=1))
        s, b = mix.sources[VIEW], mix.sources[BASE]
        for i in range(0, len(s), 40):
            x, y = s.get(i), b.f[s.row(i)]
            assert x["value"]["episode"] == f"{VIEW}/{s.f.ep[s.row(i)]}" and x["fps"] == y["fps"] and x["has_wrist"]
            assert {"wrist_left_image", "wrist_right_image"} & set(x) and s.outline(i)["n_wrist"] == sum(k in x for k in ("wrist_left_image", "wrist_right_image"))
            assert all(np.array_equal(x[k], y[k]) for k in ("image", "past_images", "state", "actions"))
        with tempfile.TemporaryDirectory() as tmp:
            live = dict(fast=None, augment=None, latents=None)
            MC.save(Path(tmp) / "one.mix", mix, live, "said")
            got, _ = MC.load(Path(tmp) / "one.mix", live)
            assert got.contents() == mix.contents()
            t = got.sources[VIEW]
            assert [t.partner(i) for i in range(len(t))] == [s.partner(i) for i in range(len(s))]
            same(s.get(5, 1), t.get(5, 1))
        # --turn-boost would favour the turning rows of one outcome
        turn = F.TurnDraws(mix, 3.0, 5.0, 0)
        assert not len(turn.turning[mix.names.index(VIEW)]) and len(turn.turning[mix.names.index(BASE)])
        assert VIEW not in mix.turn_report(5.0, 3.0)
        # a wrong instruction is one of another task of the view
        assert {mix.other_instruction(row_index(mix, i), i) for i in range(0, len(s), 25)} <= KEPT
    finally:
        for side in ("left", "right"):
            shutil.rmtree(root / BASE / f"wrist_{side}")


def test_fixed_val():
    """The fixed validation frames of the view's domain: half mistakes, and found again as the same rows."""
    import fixed_val as FV
    root, eps = shared()
    mix, _ = build(root, "val")
    doc = FV.build(mix, dict(source=40, domain=60, turn=20, reason=0))
    got = [tuple(x) for x in doc["sets"]["domain"]["yam_abc_mistake_paired"][VIEW]]
    assert len(set(got)) == 60 and sum(e % 2 for e, _ in got) == 30 and VIEW not in doc["sets"]["turn"]
    assert all(any(a <= r < b for a, b in eps[e // 2]["mistakes"]) == bool(e % 2) for e, r in got)
    s, idx = mix.sources[VIEW], FV.resolve(mix, doc)["domain yam_abc_mistake_paired"]
    rows = [s.row(mix.locate(int(i))[1]) for i in idx]
    assert [(int(s.f.ep[r]), int(s.f.stored_row[r])) for r in rows] == got


def test_run():
    """train.py --smoke --recipe v2 with the view in $OPI_V2_MIX: it trains and validates, and the view's domain gets its own numbers."""
    import subprocess

    import smoke_data
    with tempfile.TemporaryDirectory(prefix="opi-abc-mistake-") as tmp:
        root = smoke_data.make_v2_root(smoke_data.make_root(Path(tmp) / "data"))
        few = [dict(task=t, split=sp, mistakes=[(20, 40)] if k % 2 else [], trim=None, labelled=True) for sp in ("train", "val") for t in (HARD, EASY)
               for k in range(4)]
        write(root / "datasets" / "v2", few, size=256)
        env = dict({k: v for k, v in os.environ.items() if not k.startswith("OPI_V2_")}, PYTHONPATH=str(HERE), OPI_V2_ALLOW_NO_FAST="1",
                   OPI_V2_LABELS="off", OPI_V2_RESEARCH_UNFILTERED="1", OPI_V2_MIX=f"{BASE}=0.3,{VIEW}=0.5,droid=0.2", PYTHONWARNINGS="ignore",
                   **dict.fromkeys(("OPI_V2_FILTER", "OPI_V2_TRIM", "OPI_V2_IDLE", "OPI_V2_SO100_CALIB", "OPI_V2_SO100_SETS", "OPI_V2_SO100_RELATIVE"), "off"))
        p = subprocess.run([sys.executable, str(HERE.parent / "02-base-vla" / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3",
                            "--quality-start", "2", "--v2-data", "v2_frames:source", "--run-id", "mistakes", "--allow-mix-drift", "--steps", "4",
                            "--val-every", "2", "--data-root", str(root), "--out", f"{tmp}/out", "--page-out", f"{tmp}/page"],
                           cwd=HERE.parent.parent, env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-4000:]
        assert p.stdout.count(f"{VIEW}: ") >= 2 and "2 tasks with at least 1 labelled" in p.stdout, p.stdout[-6000:]
        lines = [x for x in p.stdout.splitlines() if "yam_abc_mistake_paired" in x]
        assert lines, p.stdout[-6000:]
        return dict(said=lines[-1][:240])


def main():
    tests = [test_balance, test_chains, test_tasks, test_trims, test_opt_in, test_unchanged, test_insulation, test_even, test_probe, test_decoy, test_cache, test_fixed_val, test_run]
    word = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    tests = [t for t in tests if word in t.__name__]
    if not tests:
        sys.exit(f"no test has {word!r} in its name")
    bad = 0
    try:
        for t in tests:
            t0 = time.time()
            try:
                got = t()
                print(f"PASS  {t.__name__}  ({time.time() - t0:.1f} s)" + (f"  {json.dumps(got)}" if got else ""), flush=True)
            except Exception:
                bad += 1
                print(f"FAIL  {t.__name__}\n{traceback.format_exc()}", flush=True)
    finally:
        if shared.cache_info().currsize:
            shutil.rmtree(shared()[0], ignore_errors=True)
    print(f"{len(tests) - bad} of {len(tests)} passed")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
