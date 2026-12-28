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
"""Laptop tests of what a run refuses when it goes on, and of the small faults that the audit of 26 December found beside it.
They use test_v2.py's helpers and the same made-up data; everything runs on the CPU.

  uv run stages/02-base-vla/test_resume.py              # every test, a few minutes
  uv run stages/02-base-vla/test_resume.py -k steps     # only tests whose name holds "steps"

  a resume refuses    another --steps, other loader options or paraphrases, other image-text records, other tokenizer files;
                      --allow-resume-changes lets each through with a warning; an older checkpoint only warns
  a stop              SIGINT saves and ends like SIGTERM, with data workers too; two signals at once save although a library has put its own
                      handlers in place (Triton does)
  a launcher's signs  a refusal's exit code and line; ckpt/step.json
  serving             a two-arm robot's 14 numbers through sim_server.py; act() leaves a missing slot at 0; room for every text
  the rest            the evaluation EMA after a left-out step; the share of too-long action codes; the reads of a longer run's
                      first steps; a sample with wrist pictures keeps its number
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "modal")]
import test_v2 as T2  # noqa: E402
import smoke_data  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

DATA, OUT, LM = T2.DATA, T2.OUT, T2.LM
sys.path.insert(0, str(smoke_data.V2_DATA))
ALLOW, MORE = "--allow-resume-changes", "--allow-more-steps"
BASE = ["--stage", "2b", "--recipe", "v2"]


def parse(*x):
    return T.parse_args(BASE + [str(y) for y in x])


def said(f, *a):
    """(what f printed, the message it stopped with or None)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            f(*a)
        except SystemExit as e:
            return out.getvalue(), str(e)
    return out.getvalue(), None


def refused(f, *a):
    msg = said(f, *a)[1]
    assert msg is not None, "let through"
    return msg


def step_of(run_id):
    return torch.load(OUT / run_id / "ckpt" / "latest.pt", map_location="cpu", weights_only=False)["step"]


# ---------- M2: the run's length ----------
def test_steps_change():
    """settle_steps: the same length goes on; another is refused with both numbers and the cool-down's new start, unless
    --allow-resume-changes, or --allow-more-steps for a larger one, which lets nothing else through; one below the checkpoint's step always is.
    The same through train.py."""
    was = vars(parse("--steps", 750_000))
    assert said(T.settle_steps, parse("--steps", 750_000), was, 400_000) == ("", None)
    msg = refused(T.settle_steps, parse("--steps", 900_000), was, 400_000)
    assert "steps=750000, not 900000" in msg and "cool-down would now start at step 792,000" in msg and MORE in msg, msg
    out, msg = said(T.settle_steps, parse("--steps", 900_000, ALLOW), was, 400_000)
    assert msg is None and "WARNING --allow-resume-changes" in out and "steps=750000, not 900000" in out, (out, msg)
    out, msg = said(T.settle_steps, parse("--steps", 900_000, MORE), was, 400_000)
    assert msg is None and "WARNING --allow-more-steps" in out and "steps=750000, not 900000" in out, (out, msg)
    msg = refused(T.settle_steps, parse("--steps", 600_000, MORE), was, 400_000)                     # fewer is another matter
    assert "steps=750000, not 600000" in msg and ALLOW in msg, msg
    assert "seed=0, not 1" in refused(T.check_resume_args, parse("--steps", 750_000, MORE, "--seed", 1), was)
    for flag in ([], [ALLOW], [MORE]):                     # forgotten: the default 5,000 of a run at step 400,000
        a = parse(*flag)
        a.steps = a.steps or 5000
        msg = refused(T.settle_steps, a, was, 400_000)
        assert "--steps 5,000 is less than the checkpoint's step 400,000" in msg and "750,000" in msg, msg
    assert said(T.settle_steps, parse("--steps", 750_000), was, 750_000)[1] is None                 # done but for final.pt
    assert said(T.settle_steps, parse("--steps", 10), None, 0) == ("", None)                         # a new run
    v1 = {k: v for k, v in was.items() if k != "steps"}
    assert said(T.settle_steps, parse("--steps", 900_000), v1, 5) == ("", None)                      # a checkpoint without it
    # train.py: 6 steps, stopped at 3
    T2._fresh("resume-steps")
    cmd = lambda n, *x: ["--steps", n, "--val-every", "0", *x]
    T2._v2_loader_run(cmd(6, "--stop-at", 3), "resume-steps")
    before = (OUT / "resume-steps" / "ckpt" / "latest.pt").read_bytes()
    said_ = T2._smoke_fail(cmd(12), "resume-steps")
    assert "steps=6, not 12" in said_ and MORE in said_, said_[-1500:]
    for x in ((), (ALLOW,), (MORE,)):
        assert "--steps 2 is less than the checkpoint's step 3" in T2._smoke_fail(cmd(2, *x), "resume-steps")
    assert (OUT / "resume-steps" / "ckpt" / "latest.pt").read_bytes() == before
    out = T2._v2_loader_run(cmd(6), "resume-steps")
    assert "resumed from step 3" in out and "WARNING --allow-resume" not in out
    assert "finished at step 6" in T2._v2_loader_run(cmd(6), "resume-steps")
    assert "steps=6, not 8" in T2._smoke_fail(cmd(8), "resume-steps")
    out = T2._v2_loader_run(cmd(8, MORE), "resume-steps")
    assert "WARNING --allow-more-steps" in out and json.loads((OUT / "resume-steps" / "results.json").read_text())["step"] == 8


# ---------- M3: the loader's options and the paraphrases ----------
def test_loader_options():
    """settle_mix: the loader's options and the paraphrase file are in the checkpoint, and a resume with others is refused, also
    when the rows are the same. A folder's place on the disk is not part of it."""
    import load_options as LO
    import v2_frames as F
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPI_V2_")}
    with mock.patch.dict(os.environ, env, clear=True):
        rec = LO.LoadOptions().record()
        every = set(LO.LoadOptions.__dataclass_fields__)
        assert set(rec) == every - {"hide_stitched_wrists"} and json.loads(json.dumps(rec)) == rec      # plain values
        off = LO.LoadOptions.from_env().record()
        os.environ["OPI_V2_HIDE_STITCHED_WRISTS"] = "1"                              # recorded only when on: older checkpoints go on as they are
        assert LO.LoadOptions.from_env().record() == dict(off, hide_stitched_wrists=True)
    at = lambda folder: LO.LoadOptions(filter_dir=Path(folder)).record()
    assert at("/a") == at("/b") and at("/a")["filter_dir"] is True
    mix = T2._v2_loader_mix()
    assert mix.load_record["paraphrases"] and set(rec) | {"paraphrases"} == set(mix.load_record)
    a = parse()
    T.settle_mix(a, mix)
    was = vars(a)
    assert was["load_record"] == mix.load_record
    assert said(T.settle_mix, parse(), T2._v2_loader_mix(), was) == ("", None)
    other = T2._v2_loader_mix(seconds=(0.4, 1.2))
    assert other.contents() == mix.contents()                                       # the rows do not show it
    msg = refused(T.settle_mix, parse(), other, was)
    assert "other options of the v2 loader (video_seconds" in msg and "0.4, 1.2" in msg and ALLOW in msg, msg
    out, msg = said(T.settle_mix, parse(ALLOW), other, was)
    assert msg is None and "WARNING --allow-resume-changes" in out
    old = {k: v for k, v in was.items() if k != "load_record"}
    out, msg = said(T.settle_mix, parse(), other, old)
    assert msg is None and "does not say which loader options" in out, (out, msg)
    # the paraphrases: another text in the file, or none
    tmp = Path(tempfile.mkdtemp(prefix="opi-para-"))
    try:
        mine = tmp / F.PARAPHRASES.name
        mine.write_bytes(F.PARAPHRASES.read_bytes())
        with mock.patch.dict(os.environ, OPI_V2_PARAPHRASES=str(mine)):
            assert T2._v2_loader_mix().load_record == mix.load_record                # a copy
            mine.write_bytes(mine.read_bytes() + b"\n")
            msg = refused(T.settle_mix, parse(), T2._v2_loader_mix(), was)
            assert "(paraphrases " in msg, msg
        with mock.patch.dict(os.environ, OPI_V2_PARAPHRASES="off"):
            assert "now None" in refused(T.settle_mix, parse(), T2._v2_loader_mix(), was)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_loader_options_run():
    """The same through train.py: OPI_V2_STATE_DROPOUT, then OPI_V2_VIDEO_SECONDS, changed between a stop and a resume."""
    T2._fresh("resume-load")
    cmd = ["--steps", 4, "--val-every", 0]
    T2._v2_loader_run(cmd + ["--stop-at", 2], "resume-load")
    for env, what in ((dict(OPI_V2_STATE_DROPOUT="0.3"), "state_dropout"), (dict(OPI_V2_VIDEO_SECONDS="0.4,1.2"), "video_seconds")):
        msg = T2._smoke_fail(cmd, "resume-load", **env)
        assert f"other options of the v2 loader ({what}" in msg and "another robot mix" not in msg, msg[-1500:]
    assert step_of("resume-load") == 2
    assert "resumed from step 2" in T2._v2_loader_run(cmd, "resume-load")


def test_text_every():
    """A run from before 28 December has image-text on every 8th step: the refusal says that its own commit goes on with it."""
    was = dict(vars(parse()), text_every=8)
    assert refused(T.check_resume_args, parse(), was) == "the checkpoint was made with text_every=8, not 4; use a new --run-id, or resume from the run's own commit"
    assert "own commit" not in refused(T.check_resume_args, parse(), dict(vars(parse()), batch=8))


# ---------- M4: the image-text records ----------
def test_text_records():
    """settle_text: the ids in their order and the count by source; a file more, a file less or another order is refused."""
    from imagetext_loader import ImageTextRecords
    recs = lambda root: ImageTextRecords("train", root)
    tmp = Path(tempfile.mkdtemp(prefix="opi-text-"))
    try:
        shutil.copytree(DATA / "derived" / "imagetext", tmp / "derived" / "imagetext", symlinks=True)
        a = parse()
        T.settle_text(a, recs(tmp))
        was = vars(a)
        assert sum(a.text_used["rows"].values()) == len(recs(tmp)) and len(a.text_used["hash"]) == len(a.text_used["turns"]) == 16, a.text_used
        assert said(T.settle_text, parse(), recs(DATA), was) == ("", None)           # the same files elsewhere
        shard = tmp / "derived" / "imagetext" / "records" / "d7" / "shard-001.parquet"
        shutil.move(shard, tmp / "away.parquet")
        msg = refused(T.settle_text, parse(), recs(tmp), was)
        assert "other image-text records (bridge " in msg and "records, now" in msg and ALLOW in msg, msg
        fewer = parse()
        T.settle_text(fewer, recs(tmp))
        shutil.move(tmp / "away.parquet", shard)
        assert "other image-text records" in refused(T.settle_text, parse(), recs(tmp), vars(fewer))
        shard.rename(shard.with_name("shard-000a.parquet"))                          # the same place in the order: the same draws
        assert said(T.settle_text, parse(), recs(tmp), was) == ("", None)
        shard.with_name("shard-000a.parquet").rename(shard.with_name("a-first.parquet"))
        assert "the same counts, other records or another order" in refused(T.settle_text, parse(), recs(tmp), was)
        out, msg = said(T.settle_text, parse(ALLOW), recs(tmp), was)
        assert msg is None and "WARNING --allow-resume-changes" in out
        out, msg = said(T.settle_text, parse(), recs(tmp), {k: v for k, v in was.items() if k != "text_used"})
        assert msg is None and "does not say which image-text records" in out
        # the mix's shares, changed under the same name; a checkpoint from before they were kept is not compared
        assert a.text_used["shares"] == T.MIXES[a.mix]
        other = dict(was, text_used=dict(was["text_used"], shares=dict(T.MIXES[a.mix], vqa=0.10)))
        msg = refused(T.settle_text, parse(), recs(DATA), other)
        assert "other shares of the image-text mix 2b-v2" in msg and "'vqa': 0.1," in msg and ALLOW in msg, msg
        out, msg = said(T.settle_text, parse(ALLOW), recs(DATA), other)
        assert msg is None and "WARNING --allow-resume-changes" in out
        out, msg = said(T.settle_text, parse(), recs(DATA), dict(was, text_used={k: v for k, v in was["text_used"].items() if k != "shares"}))
        assert msg is None and "does not say which image-text shares" in out and "not compared" in out
        # the same ids with another text, as after a change of turn_fixes.py: one word, a word moved between two answers, a turn between two records
        import pyarrow as pa
        plain = recs(DATA)
        turns = plain.turns.to_pylist()

        def told(change):
            t = json.loads(json.dumps(turns))
            change(t)
            r = recs(DATA)
            r.turns = pa.array(t, type=plain.turns.type)
            return r
        assert said(T.settle_text, parse(), told(lambda t: None), was) == ("", None)

        def word(t):
            t[3][0]["a"] += " indeed"

        def across(t):
            t[4][0]["a"], t[5][0]["q"] = t[4][0]["a"] + t[5][0]["q"][:3], t[5][0]["q"][3:]

        def moved(t):
            t[7] += t[8]
            t[8] = []
        for change in (word, across, moved):
            msg = refused(T.settle_text, parse(), told(change), was)
            assert "the same records, other questions or answers" in msg, (change.__name__, msg)
        part = recs(DATA)                                                            # a slice of a longer table, and one in pieces: the same texts
        n = len(part.ids)
        twice = pa.concat_arrays([part.turns, part.turns])
        part.turns = twice.slice(n)
        assert said(T.settle_text, parse(), part, was) == ("", None)
        part.turns = pa.chunked_array([twice.slice(0, 5), twice.slice(5, n - 5)])
        assert said(T.settle_text, parse(), part, was) == ("", None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_text_records_run():
    """The same through train.py: a shard taken away, then one added, between a stop and a resume."""
    tmp = Path(tempfile.mkdtemp(prefix="opi-textrun-"))
    try:
        shutil.copytree(DATA / "derived" / "imagetext", tmp / "derived" / "imagetext", symlinks=True)
        d7 = tmp / "derived" / "imagetext" / "records" / "d7"
        cmd = ["--steps", 4, "--val-every", 0, "--imagetext-root", tmp]
        T2._fresh("resume-text", "resume-text-more")
        T2._v2_loader_run(cmd + ["--stop-at", 2], "resume-text")
        shutil.move(d7 / "shard-001.parquet", tmp / "away.parquet")
        msg = T2._smoke_fail(cmd, "resume-text")                                     # one removed
        assert "other image-text records (bridge " in msg, msg[-1500:]
        T2._v2_loader_run(cmd + ["--stop-at", 2], "resume-text-more")
        shutil.move(tmp / "away.parquet", d7 / "shard-001.parquet")
        assert "other image-text records (bridge " in T2._smoke_fail(cmd, "resume-text-more")          # one added
        assert "resumed from step 2" in T2._v2_loader_run(cmd, "resume-text")        # as it was
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- M5: the FAST tokenizer's files ----------
def _refit(folder):
    import fast_refit as R
    argv = ["fast_refit.py", "--chunks", "bridge", "--data-root", str(DATA), "--out", str(folder), "--fit-chunks", "20000",
            "--check-chunks", "50", "--max-long", "1.1", "--max-error", "9"]
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        try:
            R.main()
        except SystemExit as e:
            assert not e.code, e.code


def test_tokenizer_files():
    """check_fast_record: a tokenizer file swapped for another, with "fitted_on" as it was, is refused; the policy server reports
    the run's files. The same through train.py."""
    import fast_record as FR
    import fast_refit as R
    from loader import BridgeFrames
    tmp = Path(tempfile.mkdtemp(prefix="opi-tokfiles-"))
    try:
        fast = tmp / "fast"
        _refit(fast)
        kept = FR.files_hash(fast)
        assert "tokenizers.json" in kept and len(kept) > 1 and FR.files_hash(None) == {}, kept
        a = types.SimpleNamespace(v2_data="bridge", data_root=DATA, action_clip=2.0, action_scale="symmetric", state_clip=5.0, reasoning=0,
                                  reasoning_parquet=None, smoke=False, seed=0, fast_dir=str(fast), allow_resume_changes=False)
        src = W.make_source(a, "train", BridgeFrames, R.MultiFast(fast), None, None, None)
        new = lambda **kw: types.SimpleNamespace(**{**vars(a), **kw})
        check = lambda b, was=None: said(T.check_fast_record, b, src, R.MultiFast(fast), was)
        first = new()
        assert check(first)[1] is None and first.fast_files == kept
        was = vars(first)
        shutil.copytree(fast, tmp / "copy")                      # another folder, the same files
        assert said(T.check_fast_record, new(), src, R.MultiFast(tmp / "copy"), was)[1] is None
        # another token for two codes, in the byte-pair table: as another fit would have it
        victim = next(f for f in sorted(fast.rglob("*.json")) if f.name == "tokenizer.json")
        whole, tok = victim.read_bytes(), json.loads(victim.read_text())
        vocab = tok["model"]["vocab"]
        x, y = list(vocab)[-2:]
        vocab[x], vocab[y] = vocab[y], vocab[x]
        cmd = ["--smoke", *BASE, "--lm", LM, "--fast-dir", fast, "--run-id", "resume-tok", "--steps", 4, "--val-every", 0]
        T2._fresh("resume-tok")
        env = dict(OPI_V2_ACTION_SCALE="symmetric")
        T2.run([*cmd, "--stop-at", 2], **env)
        victim.write_text(json.dumps(tok))
        assert json.loads((fast / "tokenizers.json").read_text())["fitted_on"] == was["fast_settings"]
        msg = check(new(), was)[1]
        name = victim.relative_to(fast).as_posix()
        assert msg and f"other FAST tokenizer files ({name} is another)" in msg and ALLOW in msg, msg
        out, msg = check(new(allow_resume_changes=True), was)
        assert msg is None and "WARNING --allow-resume-changes" in out
        out, msg = check(new(), {k: v for k, v in was.items() if k != "fast_files"})                       # an older checkpoint
        assert msg is None and "does not say which FAST tokenizer files" in out
        assert FR.changed_files(dict(a="1", b="2"), dict(b="3", c="4")) == ["a is gone", "b is another", "c is new"]
        try:
            T2.run(cmd, **env)
            raise RuntimeError("train.py went on with another tokenizer")
        except AssertionError as e:
            assert "other FAST tokenizer files" in str(e), str(e)[-1500:]
        victim.write_bytes(whole)
        assert "resumed from step 2" in T2.run(cmd, **env)
        # the policy server
        path = OUT / "resume-tok" / "final.pt"
        assert T2._policy(path).info["fast_files"] == kept
        ran = subprocess.run([sys.executable, str(HERE / "sim_server.py"), "--ckpt", str(path), "--data-root", str(DATA), "--device", "cpu",
                              "--precision", "fp32", "--flow-steps", "2", "--self-test"], cwd=V.REPO, env=T2.ENV, capture_output=True, text=True)
        assert ran.returncode == 0 and f"FAST tokenizer files {FR.digest(kept)}" in ran.stdout, ran.stdout[-2000:] + ran.stderr[-3000:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(files=len(kept))


# ---------- M1: SIGINT ----------
def _signalled(run_id, sig, *extra, twice=False):
    """train.py --smoke, sent `sig` once it has logged a step; (its exit code, its output, seconds to the end)."""
    cmd = [sys.executable, "-u", str(HERE / "train.py"), "--smoke", *BASE, "--lm", LM, "--steps", "500", "--val-every", "0", "--log-every", "1",
           "--ckpt-every-min", "100000", "--run-id", run_id, *map(str, extra)]
    p = subprocess.Popen(cmd, cwd=V.REPO, env=T2.ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    seen = []
    try:
        for line in p.stdout:
            seen.append(line)
            if line.startswith("step      3 |"):
                break
        t0 = time.time()
        # to the whole group, as Ctrl-C in a terminal does: the data workers get it too
        os.killpg(p.pid, sig)
        if twice:
            time.sleep(0.05)
            os.killpg(p.pid, sig)
        rest, _ = p.communicate(timeout=600)
        return p.returncode, "".join(seen) + rest, time.time() - t0
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)


def test_interrupt():
    """SIGINT, to the training and its data workers at once, ends the step, saves and exits 0, exactly as SIGTERM does; the
    same command goes on from there, with the numbers of a run that never stopped."""
    ids = {signal.SIGINT: "resume-int", signal.SIGTERM: "resume-term"}
    T2._fresh(*ids.values())
    got = {}
    for sig, rid in ids.items():
        code, out, secs = _signalled(rid, sig, "--workers", 2, twice=sig == signal.SIGINT)
        assert code == 0 and "KeyboardInterrupt" not in out and "Traceback" not in out, (code, out[-3000:])
        assert f"signal {int(sig)}" in out and 3 <= step_of(rid) < 500 and not (OUT / rid / "final.pt").exists(), out[-2000:]
        got[rid] = dict(step=step_of(rid), seconds=round(secs, 1))
    # what each of them logged before its stop is the same run
    a, b = (T2.metrics(OUT / "run-page", r) for r in ids.values())
    both = [s for s in a if s in b and "loss" in a[s] and "loss" in b[s]]
    assert both and all(a[s]["loss"] == b[s]["loss"] for s in both)
    n = step_of("resume-int")
    out = T2.run(["--smoke", *BASE, "--lm", LM, "--steps", 500, "--val-every", 0, "--log-every", 1, "--run-id", "resume-int",
                  "--stop-at", n + 1])
    assert f"resumed from step {n}" in out
    return got


# What Triton's signal handler does (LLVM's, seen on the cluster on 26 December): installed behind Python's back, it puts the default action in place while it
# runs, then the handler from before, and raises the signal again. A second signal in that gap ends the process. Here the gap is 50 ms, so that
# it is always hit.
FOREIGN = r"""
#include <signal.h>
#include <string.h>
#include <unistd.h>
static struct sigaction was[64];
static void on(int s) {
  struct sigaction d;
  memset(&d, 0, sizeof d);
  d.sa_handler = SIG_DFL;
  sigaction(s, &d, 0);
  sigset_t m;
  sigemptyset(&m);
  sigaddset(&m, s);
  sigprocmask(SIG_UNBLOCK, &m, 0);
  usleep(50000);
  sigaction(s, &was[s], 0);
  raise(s);
}
void take(int s) {
  struct sigaction a;
  memset(&a, 0, sizeof a);
  a.sa_handler = on;
  sigaction(s, &a, &was[s]);
}
"""
# train.py, in which something takes the signals during step 2, as the first compiled kernel does
TAKEN = r"""
import builtins, ctypes, os, signal, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
lib, say, taken = ctypes.CDLL(sys.argv[1]), builtins.print, []
def tell(*x, **kw):
    say(*x, **kw)
    if x and str(x[0]).startswith("step      2 |") and not taken:
        taken.append(1)
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            lib.take(int(s))
        Path(sys.argv[1]).with_name("taken-" + os.environ.get("RANK", "0")).write_text(str(os.getpid()))
        say("== taken", flush=True)
import train as T
builtins.print = tell
T.main(sys.argv[3:])
"""


def foreign(tmp: Path) -> bool:
    """foreign.so and go.py in tmp; False without a C compiler."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return False
    (tmp / "foreign.c").write_text(FOREIGN)
    (tmp / "go.py").write_text(TAKEN)
    subprocess.run([cc, "-shared", "-fPIC", "-o", str(tmp / "foreign.so"), str(tmp / "foreign.c")], check=True)
    return True


def test_foreign_handler():
    """A library takes the stop signals over while the run trains (Triton does, at the first kernel that torch.compile makes); then two signals come
    at once, as GNU timeout sends them. The run saves, since it sets its own handlers again at the end of every step."""
    tmp, got = Path(tempfile.mkdtemp(prefix="opi-sig-")), {}
    try:
        if not foreign(tmp):
            return dict(skipped="no C compiler")
        # the stand-in does what it should: with it, one signal gets through and two are the end
        alone = """
import ctypes, os, signal, sys, time
n = []
signal.signal(signal.SIGTERM, lambda s, f: n.append(s))
ctypes.CDLL(sys.argv[1]).take(int(signal.SIGTERM))
assert callable(signal.getsignal(signal.SIGTERM))          # Python does not see it
print("ready", flush=True)
while not n:
    time.sleep(0.01)
"""
        for times, want in ((1, 0), (2, -signal.SIGTERM)):
            p = subprocess.Popen([sys.executable, "-c", alone, str(tmp / "foreign.so")], stdout=subprocess.PIPE, text=True)
            assert p.stdout.readline() == "ready\n"
            for _ in range(times):
                p.send_signal(signal.SIGTERM)
                time.sleep(0.01)
            assert p.wait(30) == want, (times, p.returncode)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            rid = f"resume-taken-{int(sig)}"
            T2._fresh(rid)
            cmd = [sys.executable, "-u", str(tmp / "go.py"), str(tmp / "foreign.so"), str(HERE), "--smoke", *BASE, "--lm", LM, "--steps", "500",
                   "--val-every", "0", "--log-every", "1", "--ckpt-every-min", "100000", "--run-id", rid]
            p = subprocess.Popen(cmd, cwd=V.REPO, env=T2.ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            seen = []
            try:
                for line in p.stdout:
                    seen.append(line)
                    if line.startswith("step      4 |"):
                        break
                p.send_signal(sig)
                time.sleep(0.01)
                p.send_signal(sig)
                seen.append(p.communicate(timeout=600)[0])
            finally:
                p.kill()
            out = "".join(seen)
            assert "== taken\n" in out and p.returncode == 0 and f"(signal {int(sig)}); run the same command to resume" in out, (p.returncode, out[-2000:])
            got[sig.name] = step_of(rid)
            assert 4 <= got[sig.name] < 500
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return got


# Hooks for go.py: a save and a validation that take 5 s longer, and say when they begin
SLOW = dict(step="", save="""
import multigpu as MG, time
real = MG.save
def save(*a, **k):
    print("== saving", flush=True)
    time.sleep(5)
    real(*a, **k)
MG.save = save
""", val="""
import contextlib, multigpu as MG, time
real = MG.Shards.rank0
@contextlib.contextmanager
def rank0(self, *a, **k):
    with real(self, *a, **k) as mine:
        if mine:
            print("== validating", flush=True)
            time.sleep(5)
        yield mine
MG.Shards.rank0 = rank0
""")


def test_foreign_handler_two_processes():
    """The same on two processes under torch's launcher, where the library takes the signals over on both. Two SIGTERMs, to the launcher or to both
    processes, during a step, a slow save and a slow validation: the run stops with a whole checkpoint, and ckpt/step.json has its step."""
    tmp, got = Path(tempfile.mkdtemp(prefix="opi-sig-")), {}
    try:
        if not foreign(tmp):
            return dict(skipped="no C compiler")
        for mode, to, at in (("step", "launcher", "step      5 |"), ("step", "processes", "step      5 |"), ("save", "processes", "== saving"),
                             ("val", "processes", "== validating")):
            rid, name = f"resume-two-{mode}-{to}", f"{mode}, to the {to}"
            T2._fresh(rid)
            for f in tmp.glob("taken-*"):
                f.unlink()
            (tmp / "go.py").write_text(TAKEN.replace("import train as T\n", "import train as T\n" + SLOW[mode]))
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", "--nproc_per_node=2", str(tmp / "go.py"),
                   str(tmp / "foreign.so"), str(HERE), "--smoke", *BASE, "--lm", LM, "--gpus", "2", "--steps", "500", "--log-every", "1",
                   "--ckpt-every-min", "100000", "--val-every", "5" if mode == "val" else "0", *(["--ckpt-at", "5"] if mode == "save" else []), "--run-id", rid]
            p = subprocess.Popen(cmd, cwd=V.REPO, env=dict(T2.ENV, TORCH_ELASTIC_SHUTDOWN_TIMEOUT="120"), stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            seen, pids = [], []
            try:
                for line in p.stdout:
                    seen.append(line)
                    if line.startswith(at) and (mode != "val" or any(x.startswith("step      5 |") for x in seen)):      # not the validation of step 0
                        break
                pids = [int(f.read_text()) for f in sorted(tmp.glob("taken-*"))]
                assert len(pids) == 2 and p.poll() is None, (name, pids, "".join(seen)[-2000:])
                for _ in range(2):
                    for x in [p.pid] if to == "launcher" else pids:
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(x, signal.SIGTERM)
                    time.sleep(0.01)
                seen.append(p.communicate(timeout=600)[0])
            finally:
                if p.poll() is None:               # the launcher's processes have sessions of their own
                    for x in (p.pid, *pids):
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(x, signal.SIGKILL)
            out, step = "".join(seen), OUT / rid / "ckpt" / "step.json"
            assert "(signal 15); run the same command to resume" in out and step.exists(), (name, p.returncode, out[-3000:])
            assert to == "launcher" or p.returncode == 0, (name, p.returncode, out[-3000:])
            got[name] = json.loads(step.read_text())["step"]
            assert 5 <= got[name] < 500 and f"stopping at step {got[name]} (signal 15)" in out, (name, got, out[-3000:])
            assert torch.load(OUT / rid / "ckpt" / "sharded" / "meta.pt", map_location="cpu", weights_only=False)["step"] == got[name], (name, got)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return got


def test_step_file_after_a_rollback():
    """An older checkpoint put back by hand: ckpt/step.json still has the newer one's step, and the resume puts it right before it trains, so also when it
    never gets to a save. A resume that is refused leaves the file."""
    rid, ckpt = "resume-rollback", OUT / "resume-rollback" / "ckpt"
    go = lambda *x: subprocess.run([sys.executable, str(HERE / "train.py"), "--smoke", *BASE, "--lm", LM, "--val-every", "0", "--run-id", rid, *map(str, x)],
                                   cwd=V.REPO, env=T2.ENV, capture_output=True, text=True)
    at = lambda: json.loads((ckpt / "step.json").read_text())["step"]
    T2._fresh(rid)
    p = go("--steps", 8, "--stop-at", 2)
    assert p.returncode == 0 and at() == 2, p.stderr[-3000:]
    shutil.copy(ckpt / "latest.pt", ckpt / "older.pt")
    p = go("--steps", 8, "--stop-at", 5)
    assert p.returncode == 0 and at() == 5, p.stderr[-3000:]
    (ckpt / "older.pt").replace(ckpt / "latest.pt")
    assert go("--steps", 9).returncode == T.REFUSED and at() == 5
    with tempfile.TemporaryDirectory(prefix="opi-back-") as d:               # it dies on its first step
        (Path(d) / "go.py").write_text("import sys\nsys.path.insert(0, sys.argv[1])\nimport train as T\n"
                                       "def die(*a, **k):\n    raise RuntimeError('died')\n"
                                       "T.torch.optim.AdamW.step = die\nT.main(sys.argv[2:])\n")
        p = subprocess.run([sys.executable, str(Path(d) / "go.py"), str(HERE), "--smoke", *BASE, "--lm", LM, "--val-every", "0", "--run-id", rid, "--steps", "8"],
                           cwd=V.REPO, env=T2.ENV, capture_output=True, text=True)
    assert p.returncode and "resumed from step 2" in p.stdout and "died" in p.stderr and at() == 2, (p.returncode, at(), p.stderr[-3000:])


# ---------- M1, H1 of the review: what a launcher goes by ----------
def test_refused_exit():
    """A check that stops the run before its first step ends it with train.REFUSED and one line "REFUSED: ..."; on two processes torch's launcher ends with 1, and
    the line is still there. A stop on the way is none of that. ckpt/step.json has the step of the checkpoint, after every save."""
    def go(*x):
        return subprocess.run([sys.executable, str(HERE / "train.py"), "--smoke", *BASE, "--lm", LM, "--val-every", "0", *map(str, x)], cwd=V.REPO,
                              env=T2.ENV, capture_output=True, text=True)
    at = lambda rid: json.loads((OUT / rid / "ckpt" / "step.json").read_text())
    for gpus, code in ((1, T.REFUSED), (2, 1)):
        rid = f"resume-no-{gpus}"
        T2._fresh(rid)
        p = go("--run-id", rid, "--gpus", gpus, "--steps", 6, "--stop-at", 3, "--ckpt-at", 2, *(["--async-save", 1] if gpus == 2 else []))
        assert p.returncode == 0 and at(rid) == dict(step=3), p.stderr[-3000:]
        p = go("--run-id", rid, "--gpus", gpus, "--steps", 9)
        line = next((x for x in p.stderr.splitlines() if x.startswith("REFUSED: ")), "")
        assert p.returncode == code and "steps=6, not 9" in line and "Traceback" not in p.stderr.split("REFUSED")[0], (p.returncode, p.stderr[-3000:])
        assert at(rid) == dict(step=3)
        p = go("--run-id", rid, "--gpus", gpus, "--steps", 6)
        assert p.returncode == 0 and at(rid) == dict(step=6), p.stderr[-3000:]
    p = go("--run-id", "resume-no-arg", "--no-such-flag", 1)
    assert p.returncode == 2 and "train.py: error: unrecognized arguments" in p.stderr, (p.returncode, p.stderr[-2000:])       # argparse's own
    dist = types.SimpleNamespace(stepping=True)
    for stop in (SystemExit("a weight is not finite"), SystemExit(3), SystemExit()):
        try:
            with T.refusals(dist if isinstance(stop.code, str) else None):
                raise stop
        except SystemExit as e:
            assert e is stop


# ---------- M6: a two-arm robot ----------
def test_two_arm_server():
    """sim_server.py serves a robot of 14 numbers: the chunk is v2.act's for the same noise, in 14 numbers and in the store's units;
    noise of 7 or of 14 numbers a step is taken, another shape refused; --self-test passes; one arm is as before."""
    import sim_server as SS
    store = smoke_data.make_two_arm_root(T2.TWO_ARMS) / "datasets" / "v2" / "yam_abc"
    tmp = Path(tempfile.mkdtemp(prefix="opi-arms-"))
    try:
        m = T2.build()
        path = tmp / "final.pt"
        torch.save(dict(model=m.state_dict(), args=dict(lm=LM, stage="2b", tiny=True, **SS.RANDOM_V2), step=7), path)
        two = T2._policy(path, robot="yam_bimanual", robot_store=str(store))
        one = T2._policy(path)
        assert len(two.dim_mask) == 14 and len(two.info["v2"]["dim_mask"]) == 14 and len(one.dim_mask) == 7
        g = np.random.default_rng(0)
        img = g.integers(0, 256, (V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
        past = g.integers(0, 256, (W.N_PAST, V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
        ok = np.ones(W.N_PAST, bool)
        lo, hi = np.asarray(two.norm.n.s_lo), np.asarray(two.norm.n.s_hi)
        state = (lo + (hi - lo) * g.random(14)).astype(np.float32)
        nz = g.standard_normal((V.CHUNK, 14)).astype(np.float32)
        out = two.act_v2(img, state, "Fold the towel.", nz, past, ok)
        assert out["chunk_norm"].shape == out["chunk_raw"].shape == (V.CHUNK, 14) and out["state_norm"].shape == (14,)
        raw = dict(image=img, past_images=past, past_valid=ok, past_seconds=np.array(W.PAST_SECONDS, np.float32), instruction="fold the towel",
                   embodiment="yam_bimanual", state=out["state_norm"], state_dim_mask=two.dim_mask.copy(), actions=np.zeros((V.CHUNK, 14), np.float32),
                   action_mask=np.arange(V.CHUNK) < two.horizon, action_dim_mask=two.dim_mask.copy(), codes=None, reason=None, value=None, fps=two.rate)
        full = two.noises(nz)
        assert full.shape == (1, V.CHUNK, two.D) and np.array_equal(full[0, :, :14].numpy(), nz)
        want, _ = W.act(two.vla, two.p, raw, dict(two.vla.v2.s), mode="off", q=0.0, noise=full, steps=4)
        worst = float(np.abs(out["chunk_norm"] - want[:, :14].numpy()).max())
        assert worst < 1e-5 and not want[:, 14:].any(), worst
        assert np.abs(out["chunk_norm"][:, 7:]).max() > 0.05                         # the second arm has numbers of its own
        assert np.array_equal(out["chunk_raw"], two.norm.action_inverse(out["chunk_norm"], state))
        seven = two.act_v2(img, state, "Fold the towel.", nz[:, :7], past, ok)       # a client that knows of 7 numbers
        assert seven["chunk_raw"].shape == (V.CHUNK, 14) and np.array_equal(two.noises(nz[:, :7])[0, :, :7].numpy(), nz[:, :7])
        for pol, shape in ((two, (V.CHUNK, 8)), (two, (V.CHUNK + 1, 14)), (one, (V.CHUNK, 14))):
            try:
                pol.noises(np.zeros(shape, np.float32))
                raise AssertionError(f"noise of {shape} was taken")
            except ValueError as e:
                assert "noise must be" in str(e), e
        try:
            two.act_v2(img, state[:7], "Fold the towel.", nz, past, ok)
            raise AssertionError("half a state was taken")
        except ValueError:
            pass
        with contextlib.redirect_stdout(io.StringIO()):
            SS.self_test(two, n=2)
            SS.self_test(one, n=2)
        assert "14" in (SS.__doc__ or "")
        # the server itself, as it is started for such a robot
        ran = subprocess.run([sys.executable, str(HERE / "sim_server.py"), "--ckpt", str(path), "--data-root", str(DATA), "--device", "cpu", "--precision",
                              "fp32", "--flow-steps", "2", "--robot", "yam_bimanual", "--robot-store", str(store), "--self-test"],
                             cwd=V.REPO, env=T2.ENV, capture_output=True, text=True)
        assert ran.returncode == 0 and "self-test: " in ran.stdout, ran.stdout[-2000:] + ran.stderr[-3000:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(worst=worst)


# ---------- L1, L5 ----------
def test_room_for_every_text():
    """The room to write is the sum of the fields' caps, everywhere; it was 400, less than a full text may have."""
    import inspect
    assert W.MAX_NEW == sum(W.CAPS.values()) == 560
    assert [inspect.signature(f).parameters["max_new"].default for f in (W.decode, W.act, W.act_plan)] == [560] * 3
    assert "max_new" not in Path(HERE / "sim_server.py").read_text()                 # the server takes the default
    # a model that never ends its text gets that many tokens, and no error from the positions
    m = T2.build()
    p, src = T2.prompter(), T2.source()
    x = dict(src.get(3), reason=None, value=None)
    b = W.collate([W.v2_example(p, x, T2.S_ALL, None, mode="none")])
    with mock.patch.object(p.tok, "decode", lambda *a, **k: ""):
        ids = W.decode(m, p, b, "</motion>", q=torch.zeros(1))
    ends = {i for i in (p.tok.eos_token_id,) if i is not None}
    assert len(ids) == 560 or ids and int(ids[-1]) in ends, len(ids)
    return dict(written=len(ids))


def test_act_masks():
    """act() gives 0 in a slot the robot does not have, as act_plan() does, and every other number is as it was."""
    m = T2.wake(T2.build())
    p, src = T2.prompter(), T2.source()
    x = dict(src.get(3), reason=None, value=None)
    few = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    nz = torch.randn(1, V.CHUNK, 32, generator=torch.Generator().manual_seed(0))
    s = dict(m.v2.s)
    for mask in (np.ones(7, bool), few):
        raw = dict(x, action_dim_mask=mask, state_dim_mask=mask)
        a, _ = W.act(m, p, raw, s, q=0.0, noise=nz, steps=4)
        plan = W.act_plan(m, p, raw, s, q=0.0, noise=nz, steps=4)["actions"]
        on = np.concatenate([mask, np.zeros(32 - 7, bool)])
        assert not a[:, ~on].any() and a[:, on].abs().min() > 0 and torch.allclose(a, plan, atol=1e-6), a
        got, real = [], V.mask_dims
        with mock.patch.object(V, "mask_dims", lambda t, bt: got.append(t) or real(t, bt)):
            W.act(m, p, raw, s, q=0.0, noise=nz, steps=4)
        assert got[-1][0][:, ~on].abs().max() > 0.1 and torch.equal(got[-1][0][:, on], a[:, on])      # what it returned before: noise there


# ---------- L2 ----------
def test_stage_reads_run_steps():
    """v2_stage_reads.py --run-steps: the first steps of a longer run are listed under that run's schedule, so without the
    cool-down's mix that a run of only those steps would have."""
    import v2_stage_reads as R
    got = {}

    def reads(argv, steps):
        a = T.parse_args(argv)
        got.update(steps=steps, run=a.steps, cool=T.cooldown_start(a))
        raise KeyboardInterrupt                                  # far enough
    for extra, want in (([], dict(steps=260, run=260, cool=229)), (["--run-steps", "750000"], dict(steps=260, run=750_000, cool=660_000))):
        with mock.patch.object(R, "reads", reads), mock.patch.object(sys, "argv", ["v2_stage_reads.py", "pack", "--out", "x", "--steps", "260", *extra, "--",
                                                                                   *BASE, "--data-root", "y"]):
            try:
                R.main()
            except KeyboardInterrupt:
                pass
        assert got == want, got
    err = io.StringIO()
    with mock.patch.object(sys, "argv", ["v2_stage_reads.py", "pack", "--out", "x", "--steps", "260", "--run-steps", "100", "--", *BASE]), \
            contextlib.redirect_stderr(err):
        try:
            R.main()
            raise AssertionError("a run shorter than its first steps was taken")
        except SystemExit as e:
            assert e.code == 2 and "--run-steps 100 is less than --steps 260" in err.getvalue(), err.getvalue()


# ---------- L3 ----------
class OldEma(T.EvalEma):
    """The update as it was, for runs without a left-out step."""

    @torch.no_grad()
    def update(self, vla, s, bad=False):
        if (s + 1) % self.every:
            return
        d = math.prod(self.rate(j) for j in range(max(0, s + 1 - self.every), s + 1))
        for n, p in vla.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().to(torch.float32), alpha=1 - d)
        self.updates += 1


def test_eval_ema_after_a_bad_step():
    """An update of the evaluation EMA that falls on a left-out step is made by the next good one, with every decay taken once;
    without a left-out step nothing changes, bit for bit; a stop in between keeps it owed."""
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4))
            self.lm = types.SimpleNamespace(word_table=None)

    def go(cls, every, steps, bad=(), stop=None):
        m = Tiny()
        e = cls(m, 0.9, every)
        for s in range(steps):
            if s not in bad:
                with torch.no_grad():
                    m.w += torch.tensor([1.0, 0.5, 0.1, 3.0]) * (s + 1) / 7
            if stop == s:                                         # through a checkpoint
                kept = {k: (dict(v) if isinstance(v, dict) else v) for k, v in e.state_dict().items()}
                e = cls(m, 0.9, every)
                e.load_state_dict(kept)
            e.update(m, s, s in bad)
        return e, m
    for every in (1, 3, 10):
        a, b = go(T.EvalEma, every, 40)[0], go(OldEma, every, 40)[0]
        assert torch.allclose(a.shadow["w"], b.shadow["w"], atol=1e-6) and a.updates == b.updates == 40 // every and a.owed == 0
        assert set(a.state_dict()) == {"shadow", "decay", "every", "updates"}        # the file is as before
    # step 9 (the 10th) is left out: the 11th makes the update, with the decays of steps 0 to 9
    e, m = go(T.EvalEma, 10, 10, bad=(9,))
    assert e.updates == 0 and e.owed == 10 and e.state_dict()["owed"] == 10
    e, m = go(T.EvalEma, 10, 11, bad=(9,))
    d = math.prod(e.rate(j) for j in range(10))
    assert e.updates == 1 and e.owed == 0 and torch.allclose(e.shadow["w"], (1 - d) * m.w.detach(), atol=1e-6)
    # over 40 steps every decay is taken once, whatever was left out; the last two updates share a step if both were owed
    for bad, n in (((9,), 4), ((9, 10, 11), 4), ((3,), 4), (tuple(range(9, 20)), 3), ((39,), 3)):
        e, _ = go(T.EvalEma, 10, 40, bad=bad)
        seen = []
        with mock.patch.object(T.EvalEma, "rate", lambda self, j: seen.append(j) or 0.9):
            go(T.EvalEma, 10, 40, bad=bad)
        assert e.updates == n and seen == list(range(40 - e.owed)), (bad, e.updates, seen)
    # every step: a left-out one has nothing to add, and the next one's decay is its own
    e = go(T.EvalEma, 1, 12, bad=(5,))[0]
    assert e.updates == 11 and e.owed == 0
    a, b = go(T.EvalEma, 10, 25, bad=(9,), stop=10)[0], go(T.EvalEma, 10, 25, bad=(9,))[0]
    assert torch.equal(a.shadow["w"], b.shadow["w"]) and a.updates == b.updates == 2


def test_eval_ema_run():
    """The same through train.py: an update due on a left-out step, with and without a stop right after it."""
    ids = ("resume-ema", "resume-ema-stop")
    T2._fresh(*ids)
    env = dict(OPI_TEST_BAD_STEPS="4")
    base = ["--steps", 6, "--val-every", 0, "--cooldown-frac", 0, "--eval-ema", 0.999, "--eval-ema-every", 2]
    T2._v2_loader_run(base, ids[0], **env)
    T2._v2_loader_run(base + ["--stop-at", 4], ids[1], **env)
    ck = torch.load(OUT / ids[1] / "ckpt" / "latest.pt", map_location="cpu", weights_only=False)
    owed = [v for v in ck.values() if isinstance(v, dict) and "owed" in v]
    assert ck["step"] == 4 and len(owed) == 1 and owed[0]["owed"] == 2 and owed[0]["updates"] == 1, [k for k in ck]
    T2._v2_loader_run(base, ids[1], **env)
    a, b = (torch.load(OUT / r / "final.pt", map_location="cpu", weights_only=False) for r in ids)
    assert a["ema_info"]["updates"] == b["ema_info"]["updates"] == 3, (a["ema_info"], b["ema_info"])
    assert a["ema"].keys() == b["ema"].keys() and all(torch.equal(a["ema"][k], b["ema"][k]) for k in a["ema"])


# ---------- L4 ----------
def test_too_long_codes():
    """A sample whose robot has no FAST codes is not one whose codes were too long, and the log's share counts only samples that
    have codes."""
    import batches as B
    p = T2.prompter()
    src = T2.source()
    x = src.get(3)
    assert x["codes"]
    long = (list(x["codes"]) * (B.FAST_MAX + 1))[: B.FAST_MAX + 1]
    for codes, dropped, n in ((x["codes"], False, len(x["codes"])), (None, False, -1), (long, True, len(long))):
        e = W.v2_example(p, dict(x, codes=codes), T2.S_ALL, None, mode="none")
        assert (e["fast_dropped"], e["n_codes"]) == (dropped, n), (e["fast_dropped"], e["n_codes"])
        e = B.robot_example(p, x["instruction"], codes)
        assert (e["fast_dropped"], e["n_codes"]) == (dropped, n), (e["fast_dropped"], e["n_codes"])
    # the run: the made-up mix has codes on Bridge alone (no tokenizer for the others); none of them is too long
    T2._fresh("resume-codes")
    T2._v2_loader_run(["--steps", 3, "--val-every", 0, "--log-every", 1], "resume-codes")
    rows = [json.loads(line) for line in open(OUT / "run-page" / "runs" / "resume-codes" / "metrics.jsonl")]
    got = [r["fast_dropped"] for r in rows if "fast_dropped" in r]
    assert not got or max(got) == 0.0, got
    return dict(logged=got)


# ---------- L6 ----------
def test_wrist_sample_number():
    """A sample with wrist pictures keeps its own number: the loop over the pictures used the same name for its key."""
    import v2_frames as F
    from batches import ImageAug
    smoke_data.make_two_arm_root(T2.TWO_ARMS)
    args = argparse.Namespace(data_root=str(T2.TWO_ARMS), video_all=1, reasoning=0, video_augment=1, wrist=1)
    from common import Paths
    from latents import LatentCache
    env = {"OPI_V2_LABELS": "off", "OPI_V2_FAILURES": "off", **T2.NO_FILTERS}
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
        mix = F.build_mix("train", args, fast=None, augment=ImageAug(seed=0), latents=LatentCache(paths=Paths(T2.TWO_ARMS)))
    n = views = 0
    for name in ("yam_abc", "droid", "fineart"):
        s = mix.sets[mix.names.index(name)]
        for i in range(0, len(s), 7):
            x = s.get(i, 5)
            assert isinstance(x["index"], int) and not isinstance(x["index"], bool), (name, x["index"])
            n, views = n + 1, views + bool(x.get("has_wrist"))
    assert n and views, (n, views)
    return dict(samples=n, with_wrist=views)


TESTS = [test_steps_change, test_loader_options, test_loader_options_run, test_text_every, test_text_records, test_text_records_run, test_tokenizer_files,
         test_interrupt, test_foreign_handler, test_foreign_handler_two_processes, test_step_file_after_a_rollback, test_refused_exit,
         test_two_arm_server, test_room_for_every_text, test_act_masks, test_stage_reads_run_steps, test_eval_ema_after_a_bad_step,
         test_eval_ema_run, test_too_long_codes, test_wrist_sample_number]


if __name__ == "__main__":
    T2.TESTS = TESTS
    T2.main()
