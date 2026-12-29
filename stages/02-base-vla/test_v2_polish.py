# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
#   "pytest",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Tests of the last logs before the launch: the samples that lose their reasoning text because a field is too long (reason_trunc_drops), and
the garbage collection 100 steps after a start with the host's memory in the log. Small random models and made-up data on the CPU.

  uv run stages/02-base-vla/test_v2_polish.py

"Before" is the code of $OPI_POLISH_REF, or of the newest of REFS that this repository has: the last ones without these logs.
"""
import gc
import io
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_v2 as T2  # noqa: E402
import smoke_data  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize

REFS = [os.environ["OPI_POLISH_REF"]] if os.environ.get("OPI_POLISH_REF") else ["1755a4e", "b9c165c"]
NEW = {"reason_trunc_drops", "reason_trunc_of", "n_reason", "n_plans", "n_reason_mean", "n_plans_mean", "grad_norm_backbone_text", "grad_norm_backbone_notext"}
CLOCK = {"time", "step_s", "data_wait_s", "samples_per_s", "video_encode_s"}          # and every "..._seconds"
WRITTEN = {"task": ("effort", "think", "subtask", "memory_out", "motion"), "motion": ("motion", "latest_subtask"), "context": ()}          # the subtask in the mode "subtask"


# ---------- the count of the samples that lose their text ----------
class Long:
    """A source with one field of every reasoning dict made too long, another one from row to row, and none in some rows."""
    FIELDS = ("effort", "think", "subtask", "memory_out", "motion", None, "memory_in", "latest_subtask")

    def __init__(self, src):
        self.src = src

    @classmethod
    def field(cls, i):
        return cls.FIELDS[(i + i // 8) % 8]          # the made-up plans come at every eighth row

    def __len__(self):
        return len(self.src)

    def get(self, i, draw=None):
        x, f = self.src.get(i, draw), self.field(i)
        if not x.get("reason") or f is None or f not in x["reason"]:
            return x
        words = " ".join(f"block{k}" for k in range(300))
        return dict(x, reason=dict(x["reason"], **{f: f"<memory>\n{words}\n</memory>" if f.startswith("memory") else words}))

    def __getattr__(self, name):
        if name == "src":
            raise AttributeError(name)
        return getattr(self.src, name)


@fixture(scope="module")
def long():
    smoke_data.make_root(T2.DATA)
    return Long(T2.source())


def same_sample(x, y):
    return x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) if isinstance(x[k], np.ndarray) else x[k] == y[k] or x[k] != x[k] for k in x)


def drawn_modes(src, keys, settings, monkeypatch):
    """The mode each draw asks for: that of the same sample when no field can be too long."""
    with monkeypatch.context() as m:
        for k in W.CAPS:
            m.setitem(W.CAPS, k, 10 ** 6)
        data = W.V2Samples(src, T2.prompter(), settings)
        return [data[k]["reason_mode"] for k in keys]


@parametrize("dropped_context", [False, True])
def test_counts_only_the_too_long(long, monkeypatch, dropped_context):
    """Exactly the samples whose draw asks for text and which get none; every sample is otherwise v2.V2Samples' own. A draw without
    text, a context field that is too long and a row that NoContextText emptied do not count."""
    src, s = T.NoContextText(long) if dropped_context else long, T2.S_ALL
    keys = [(i, 1000 * d + i) for d in range(1, 4) for i in range(len(long))]
    role = [(long.get(i)["reason"] or {}).get("role") for i, _ in keys]
    field = [Long.field(i) for i, _ in keys]
    asked = drawn_modes(src, keys, s, monkeypatch)
    state = torch.get_rng_state(), np.random.get_state()[1].copy()
    plain, data = W.V2Samples(src, T2.prompter(), s), T.CountedSamples(src, T2.prompter(), s)
    seen, silent, kept_context = set(), 0, 0
    for key, r, f, want in zip(keys, role, field, asked):
        a, b = plain[key], data[key]
        cut = b.pop("reason_cut", False)
        assert same_sample(a, b), key
        assert cut == (want != "none" and a["reason_mode"] == "none"), (key, r, f, want, a["reason_mode"])
        if cut:
            seen.add((r, f))
            assert f in WRITTEN[r] and max(b["reason_tgt"]) < 0
        silent += want == "none" and r is not None and f in WRITTEN[r]
        kept_context += r == "context" and want == "full" and f in ("memory_in", "latest_subtask", "motion")
    assert seen == {(r, f) for r, fs in WRITTEN.items() for f in fs}, seen          # every written field of every role came up
    assert silent > 5 and (kept_context == 0 if dropped_context else kept_context > 5), (silent, kept_context)
    assert torch.equal(state[0], torch.get_rng_state()) and np.array_equal(state[1], np.random.get_state()[1])
    assert len(data) == len(plain)


def test_context_drops_leave_the_count(long):
    """--drop-context-text on or off, the same samples count."""
    keys = [(i, 7000 + i) for i in range(len(long))]
    on, off = (T.CountedSamples(s, T2.prompter(), T2.S_ALL) for s in (T.NoContextText(long), long))
    got = [[k for k in keys if d[k].get("reason_cut")] for d in (on, off)]
    assert got[0] == got[1] and len(got[0]) > 5


def test_human_step_texts(monkeypatch):
    """A step text (subtask_only) that is too long counts, one that fits does not."""
    src = T2.source()
    raw = src.get(next(i for i in range(len(src)) if (src.get(i)["reason"] or {}).get("role") == "task"))
    for text, want in (("pick up the cup", False), ("pick up " + "the cup and " * 40, True)):
        one = type("One", (), dict(__len__=lambda self: 1, get=lambda self, i, draw=None, text=text: dict(
            raw, value=None, reason=dict(role="task", subtask=text, subtask_only=True))))()
        d = T.CountedSamples(one, T2.prompter(), dict(T2.S_ALL, reason_split=(0.65, 0.35, 0.0), instruction_dropout=0.0))
        ex = d[(0, 1)]
        assert ex.get("reason_cut", False) is want and ex["reason_mode"] == ("none" if want else "subtask")


def test_batches(long):
    """The two plain numbers of a batch, also from worker processes; without them it is v2.collate's batch."""
    data = T.CountedSamples(long, T2.prompter(), T2.S_ALL)
    keys = [(i, d + i) for d in (1000, 2000) for i in range(48)]
    ex = [data[k] for k in keys]
    cut, writes = sum(bool(e.get("reason_cut")) for e in ex), sum(max(e["reason_tgt"]) >= 0 for e in ex)
    assert cut > 2 and writes > 5
    sampler = [keys[k:k + 8] for k in range(0, 96, 8)]
    for workers in (0, 1):
        bs = list(torch.utils.data.DataLoader(data, batch_sampler=sampler, collate_fn=T.counted_collate, num_workers=workers))
        assert all(type(b[k]) is int for b in bs for k in T.CUTS)
        assert (sum(b["reason_cut"] for b in bs), sum(b["reason_due"] for b in bs)) == (cut, cut + writes)
        want = W.collate([W.V2Samples(long, T2.prompter(), T2.S_ALL)[k] for k in sampler[0]])
        assert bs[0].keys() - want.keys() == set(T.CUTS)
        assert all(torch.equal(bs[0][k], x) if torch.is_tensor(x) else bs[0][k] == x for k, x in want.items())
    back = pickle.loads(pickle.dumps(data))
    assert back.p.n_image == data.p.n_image and not hasattr(back.p, "nothing")


# ---------- the host's memory ----------
def test_host_ram(monkeypatch):
    now = T.host_ram_gb()
    assert 0.05 < now < 200
    text = "Name:\tpython\nVmHWM:\t 9000000 kB\nVmRSS:\t 2000000 kB\nThreads:\t4\n"
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: io.StringIO(text))
    assert T.host_ram_gb() == 2.048
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: io.StringIO("Name:\tpython\n"))          # no such line: the highest so far
    assert abs(T.host_ram_gb() / now - 1) < 1


# ---------- train.py ----------
GO = """import os, sys
sys.path[:0] = [{root!r}]
import v2
v2.CAPS.update({caps})
import train as T
if hasattr(T, "FIRST_COLLECTION"):
    T.FULL_COLLECTION, T.FIRST_COLLECTION = {steps}
if __name__ == "__main__":
    T.main(sys.argv[1:])
"""
SMALL = ["--steps", "6", "--val-every", "3", "--text-ratio", "0.25", "--batch", "8"]
SHORT = dict(think=8, motion=12)          # so that many of the made-up plans are too long


@fixture(scope="module")
def before(tmp_path_factory):
    d = tmp_path_factory.mktemp("before")
    for ref in REFS:
        tar = subprocess.run(["git", "archive", ref, "stages", "tools"], cwd=V.REPO, capture_output=True)
        if tar.returncode == 0:
            subprocess.run(["tar", "-x", "-C", str(d)], input=tar.stdout, check=True)
            return d / "stages" / "02-base-vla"
    pytest.fail(f"none of {REFS} is in this repository: name the commit before these logs in OPI_POLISH_REF")


@fixture(scope="module")
def runs(tmp_path_factory, before):
    """go(name, *flags): train.py --smoke once per name, as (its output, its log lines in order, its last checkpoint)."""
    smoke_data.make_root(T2.DATA)
    d, done = tmp_path_factory.mktemp("runs"), {}

    def go(name, *flags, old=False, caps=SHORT, steps=(10 ** 9, 10 ** 9), procs=1, again=False):
        if name in done and not again:
            return done[name]
        root = before if old else HERE
        (d / f"{name}.py").write_text(GO.format(root=str(root), caps=dict(caps), steps=steps))
        cmd = [sys.executable, *(["-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", f"--nproc_per_node={procs}"] if procs > 1 else []),
               str(d / f"{name}.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--quality-start", "2", "--run-id", name, "--gpus", str(procs),
               "--out", str(d / name), "--page-out", str(d / "page"), "--data-root", str(T2.DATA), *map(str, flags)]
        p = subprocess.run(cmd, cwd=root.parents[1], env={**T2.ENV, "PYTHONPATH": str(root.parent / "06-v2-data")}, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
        ck = d / name / "ckpt" / "latest.pt"
        done[name] = (p.stdout, [json.loads(x) for x in open(d / "page" / "runs" / name / "metrics.jsonl")],
                      torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else None)
        return done[name]
    return go


def without(x, keys):
    if isinstance(x, dict):
        return {k: without(v, keys) for k, v in x.items() if k not in keys and not k.endswith("seconds")}
    return "nan" if x != x else x


def differs(x, y, at=""):
    """Where two checkpoints are not the same bit for bit."""
    if isinstance(x, dict) and isinstance(y, dict):
        assert x.keys() == y.keys(), (at, x.keys() ^ y.keys())
        return [p for k in x if k not in ("args", "saved") for p in differs(x[k], y[k], f"{at}/{k}")]
    if isinstance(x, (list, tuple)):
        assert len(x) == len(y), at
        return [p for i, (a, b) in enumerate(zip(x, y)) for p in differs(a, b, f"{at}/{i}")]
    same = torch.equal(x, y) if torch.is_tensor(x) else np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y or x != x and y != y
    return [] if same else [at]


lines = lambda rows: [r for r in rows if "reason_trunc_drops" in r]
counts = lambda rows: [(r["step"], r["reason_trunc_drops"], r["reason_trunc_of"]) for r in lines(rows)]
host = lambda rows: [r for r in rows if "host_ram_gb" in r]


def test_run_changes_nothing(runs):
    """With samples that count and collections in the run, every number of every other log line, the weights, the optimiser, the averages
    and every random stream are those of the code before, bit for bit."""
    _, was, old = runs("before", *SMALL, old=True)
    out, now, new = runs("now", *SMALL, steps=(4, 3))
    assert sum(n for _, n, _ in counts(now)) > 0 and all(0 <= n <= m for _, n, m in counts(now)) and len(counts(now)) == 6
    assert "reasoning too long, left out" in out
    assert [r["step"] for r in host(now)] == [3, 4] and all(0.05 < r["host_ram_gb"] < 200 and 0 <= r["full_gc_s"] < 60 for r in host(now))
    assert out.count("GB of host RAM after a full garbage collection") == 2
    rest = [r for r in now if "host_ram_gb" not in r]
    assert [without(r, CLOCK | NEW) for r in was] == [without(r, CLOCK | NEW) for r in rest]
    assert {"gen", "vgen", "torch_rng", "model", "opt"} <= old.keys() and differs(old, new) == []


def test_count_of_a_run(runs):
    """A line over six steps has the sum of six lines of one step; the device feed, a worker process and two processes give the same counts;
    without a field that is too long the count is 0."""
    one = counts(runs("now", *SMALL, steps=(4, 3))[1])
    whole = runs("sparse", *SMALL, "--log-every", "6")[1]
    assert counts(whole) == [(6, sum(n for _, n, _ in one), sum(m for *_, m in one))]
    assert counts(runs("feed", *SMALL, "--device-prefetch", "1", "--workers", "1", "--val-every", "0")[1]) == one
    out, two, _ = runs("two", *SMALL, "--val-every", "0", procs=2, steps=(4, 3))
    assert counts(two) == one and [r["step"] for r in host(two)] == [3, 4] and out.count("GB of host RAM") == 2
    out, none, _ = runs("fits", *SMALL, "--val-every", "0", caps={})
    assert all(n == 0 and m > 0 for _, n, m in counts(none) if m) and any(m for *_, m in counts(none)) and "reasoning too long" not in out


def test_collection_after_a_resume(runs):
    """The first collection comes so many steps after each start, and the steps of the usual ones stay; the weights are the straight run's, and
    all of the checkpoint is what the code before writes after the same stop."""
    _, first, _ = runs("half", *SMALL, "--stop-at", "3", steps=(5, 1))
    assert [r["step"] for r in host(first)] == [1]
    out, both, ck = runs("half", *SMALL, steps=(5, 1), again=True)
    assert "resumed from step 3" in out and [r["step"] for r in host(both)] == [1, 4, 5]
    straight = runs("now", *SMALL, steps=(4, 3))[2]
    assert all(differs(ck[k], straight[k]) == [] for k in ("model", "opt", "gen", "vgen"))
    runs("old-half", *SMALL, "--stop-at", "3", old=True)
    assert differs(ck, runs("old-half", *SMALL, old=True, again=True)[2]) == []
    assert (T.FULL_COLLECTION, T.FIRST_COLLECTION) == (500, 100)          # what the launch has


def test_garbage_is_collected():
    """settle_garbage's setting: no full collection by itself, and gc.collect() still finds what is new."""
    old = gc.get_threshold()
    try:
        T.settle_garbage()
        x = []
        x.append(x)
        del x
        assert gc.get_threshold()[2] >= 1 << 30 and gc.collect() >= 1
    finally:
        gc.unfreeze()
        gc.set_threshold(*old)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
