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
"""Laptop tests of the launcher of the long run (modal/v2_train.py) and of what it is made of (modal/keep_running.py). They need no Modal
account and no modal package: a stand-in records what the launcher asks of Modal, a dict stands for the shared table, and the training is
a small script, or train.py --smoke in the last test.

  uv run stages/02-base-vla/test_v2_train_modal.py              # every test, about two minutes
  uv run stages/02-base-vla/test_v2_train_modal.py -k lock      # only tests whose name holds "lock"
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import traceback
import types
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "modal")]
import keep_running as K  # noqa: E402

quiet = lambda: contextlib.redirect_stdout(io.StringIO())


@contextlib.contextmanager
def folder():
    tmp = Path(tempfile.mkdtemp(prefix="opi-keep-"))
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def until(f, seconds=20.0):
    end = time.time() + seconds
    while not f():
        assert time.time() < end, "it did not happen"
        time.sleep(0.01)


class Table:
    """What the launcher uses of modal.Dict: values are copies, and put(skip_if_exists) says whether it wrote."""

    def __init__(self):
        self.d, self.lock, self.down, self.mute = {}, threading.Lock(), False, False

    def put(self, key, value, *, skip_if_exists=False):
        if self.down:
            raise ConnectionError("no network")
        with self.lock:
            if skip_if_exists and key in self.d:
                return False
            self.d[key] = copy.deepcopy(value)
            return not self.mute                             # mute: written, but the answer is lost and the client's second try finds it there

    def get(self, key, default=None):
        with self.lock:
            return copy.deepcopy(self.d.get(key, default))

    def keys(self):
        with self.lock:
            return iter(list(self.d))

    def pop(self, key, *default):
        with self.lock:
            return self.d.pop(key, *default)


class Clock:
    """A clock that only sleep() moves."""

    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


# ---------- the lock ----------
def test_lock():
    """The first one gets it, with its call id and a heartbeat; a second one is refused, and told who has it; after a release the next one
    gets it at once. Another run's lock is another lock."""
    table = Table()
    with quiet():
        a = K.Lock(table, "run", "fc-a", beat=0.02)
        assert a.acquire() and a.n == 1
        e = table.get("run#1")
        assert e["call"] == "fc-a" and e["id"] == a.id and not e["done"]
        until(lambda: table.get("run#1")["beat"] > e["beat"])
        b = K.Lock(table, "run", "fc-b", beat=0.02)
        assert not b.acquire() and "attempt 1 (fc-a) has it" in b.why and b.n is None
        b.release()                                          # nothing of its own to let go
        assert table.get("run#1")["id"] == a.id and not table.get("run#1")["done"]
        other = K.Lock(table, "run keeper", "fc-k", beat=0.02)
        assert other.acquire() and other.n == 1
        table.down = True                                    # the network goes away for a while: the heart goes on
        time.sleep(0.1)
        table.down = False
        last = table.get("run#1")["beat"]
        until(lambda: table.get("run#1")["beat"] > last)
        a.release()
        assert table.get("run#1")["done"] and not a._thread.is_alive()
        c = K.Lock(table, "run", "fc-c", beat=0.02)
        assert c.acquire() and c.n == 2 and "run#1" not in table.d and "run keeper#1" in table.d      # the old entry is cleared away
        c.release()
        other.release()


def test_lock_two_writers():
    """Two attempts that both find the lock free at the same moment: one gets it, every time."""
    for k in range(200):
        table = Table()
        gate, real = threading.Barrier(2), table.keys
        first = threading.local()

        def keys():
            out = real()
            if not getattr(first, "seen", False):            # both have looked before either writes
                first.seen = True
                gate.wait(5)
            return out
        table.keys = keys
        locks = [K.Lock(table, "run", f"fc-{i}", beat=5) for i in range(2)]
        got = [None, None]

        def go(i):
            got[i] = locks[i].acquire()
        with quiet():
            ts = [threading.Thread(target=go, args=(i,)) for i in range(2)]
            [t.start() for t in ts]
            [t.join() for t in ts]
        assert sorted(got) == [False, True], (k, got)
        loser = locks[got.index(False)]
        assert "another attempt took number 1 at the same moment" in loser.why, loser.why
        assert table.get("run#1")["id"] == locks[got.index(True)].id
        locks[got.index(True)]._end.set()


def test_lock_lost_answer():
    """The entry is written, but put says no: the entry itself decides, so this attempt has the lock. A keeper that is told of an attempt's own
    call as the holder does not wait for that call for ever."""
    table = Table()
    table.mute = True
    with quiet():
        a = K.Lock(table, "run", "fc-a", beat=30)
        assert a.holder() is None and a.acquire() and a.n == 1 and a.holder() == "fc-a", a.why
        assert not K.Lock(table, "run", "fc-b", beat=30).acquire()
        a.release()
        assert a.holder() is None
        b = K.Lock(table, "run", None, beat=30)
        assert b.acquire() and b.holder() == ""              # held, by one without a call id
        b.release()
    with folder() as tmp:
        got, r, notes, clock = go(tmp / "a", [dict(busy="attempt 1 (fc-0) has it", holder="fc-0"), "final"])
        assert got["done"] and r.started == ["fc-0", "fc-1"] and got["stuck"] == 0 and clock.t > 1_000_000, (got, r.started)


def test_lock_stale():
    """A holder without a sign of life for three minutes is dead, and not a second sooner. If it wakes up, it sees that it has lost the
    lock, and writes nothing over the new holder's entry."""
    table, clock = Table(), Clock()
    lock = lambda call, **kw: K.Lock(table, "run", call, clock=clock, sleep=clock.sleep, **{"beat": 1000, **kw})
    with quiet():
        a = lock("fc-a", beat=0.05)
        a._beat = lambda: None                               # the machine is gone
        assert a.acquire()
        clock.t += K.STALE - 1
        assert not lock("fc-b").acquire()
        clock.t += 1
        b = lock("fc-b")
        assert b.acquire() and b.n == 2
        a._end.clear()
        K.Lock._beat(a)                                      # and back again
        assert a.lost.is_set() and table.get("run#2")["id"] == b.id
        a.release()
        assert not table.get("run#2")["done"] and "run#1" not in table.d
        assert not lock("fc-c").acquire()
        b.release()
        assert lock("fc-c").acquire()


def test_lock_same_call():
    """Modal starts a preempted call again with the same id. The first container's entry may still look alive: the new one waits it out."""
    table, clock = Table(), Clock()
    with quiet():
        a = K.Lock(table, "run", "fc-a", clock=clock, sleep=clock.sleep, beat=20)
        a._beat = lambda: None
        assert a.acquire()
        clock.t += 10
        t0, b = clock.t, K.Lock(table, "run", "fc-a", clock=clock, sleep=clock.sleep, beat=20)
        assert b.acquire() and b.n == 2
        assert K.STALE - 10 <= clock.t - t0 <= K.STALE + 20, clock.t - t0
        assert not K.Lock(table, "run", None, clock=clock).acquire()           # no id of its own is not the same call


def test_lock_ended_call():
    """A holder whose call has ended, as Modal says, is dead after 45 seconds without a beat, not after three minutes. One that still beats has the
    lock whatever Modal says: a cancelled call's container may be saving. While Modal says that the call runs, or says nothing, the time decides."""
    for says, dead_at in ((True, K.SILENT), (False, K.STALE), (ConnectionError("no route"), K.STALE)):
        table, clock, asked = Table(), Clock(), []

        def ended(call):
            asked.append(call)
            if isinstance(says, Exception):
                raise says
            return says
        lock = lambda call: K.Lock(table, "run", call, beat=10_000, clock=clock, sleep=clock.sleep, ended=ended)
        with quiet():
            a = lock("fc-a")
            assert a.acquire()
            clock.t += K.SILENT - 1
            assert not lock("fc-b").acquire() and not asked, (says, asked)      # it beats, or did just now
            for _ in range(3):
                a.entry = dict(a.entry, beat=clock())                           # and it goes on: a save after the cancel
                table.put("run#1", a.entry)
                clock.t += K.BEAT
                assert not lock("fc-b").acquire() and lock(None).holder() == "fc-a" and not asked, (says, asked)
            t0 = a.entry["beat"]
            clock.t = t0 + dead_at - 1
            assert lock(None).holder() == "fc-a" and not lock("fc-b").acquire(), says
            clock.t = t0 + dead_at
            assert lock(None).holder() is None, says
            b = lock("fc-b")
            assert b.acquire() and b.n == 2 and set(asked) == {"fc-a"}, (says, asked)
            K.Lock._beat(types.SimpleNamespace(beat=0, _end=threading.Event(), numbers=a.numbers, n=1, name="run", lost=a.lost))      # the old one sees it
            assert a.lost.is_set()
            # a preempted call that starts again here is this very call: it waits for its old container by the time alone
            asked.clear()
            c, t0 = lock("fc-b"), clock.t
            c.sleep = lambda s: clock.sleep(K.BEAT)
            assert c.acquire() and c.n == 3 and clock.t - t0 >= K.STALE and not asked, (clock.t - t0, asked)
            for x in (a, b, c):
                x._end.set()


# ---------- the training process ----------
CHILD = r"""
import os, signal, sys, time
mode, out = sys.argv[1], sys.argv[2]
n = [0]
def on(sig, frame):
    n[0] += 1
    open(out, "a").write(f"{signal.Signals(sig).name}\n")
signal.signal(signal.SIGTERM, on)
signal.signal(signal.SIGINT, on)
if mode == "tree":                          # a helper of its own, which holds the output open
    import subprocess
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", out])
print("== started", flush=True)
if mode == "refuse":
    print("REFUSED: steps=6, not 9; use a new --run-id", file=sys.stderr)
    print("REFUSED: the same from another GPU", file=sys.stderr)
    sys.exit(1)
if mode == "usage":
    print("usage: train.py [-h]\ntrain.py: error: unrecognized arguments: --nonsense", file=sys.stderr)
    sys.exit(2)
for step in range(1, 100000):
    if mode != "silent" or step < 3:
        print(f"step {step:6d} | loss 1.0", flush=True)
    time.sleep(0.05)
    if n[0] and mode != "deaf":
        time.sleep(0.3)                     # the save
        print("saved", flush=True)
        sys.exit(0)
    if mode == "short" and step == 5:
        sys.exit(3)
    if mode == "late" and step == 5:
        sys.exit("REFUSED: not one of the start")
"""
PARENT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import keep_running as K
r = K.run([sys.executable, sys.argv[2], sys.argv[3], sys.argv[4]], grace=20)
print("RESULT", json.dumps(r), flush=True)
"""


def child(tmp, mode, **kw):
    (tmp / "child.py").write_text(CHILD)
    with quiet():
        return K.run([sys.executable, tmp / "child.py", mode, tmp / "signals"], **{"poll": 0.02, "grace": 20, **kw})


def test_signals_forwarded():
    """SIGINT (Modal's interrupt) and SIGTERM to the launcher's process reach the training as one SIGTERM, also when they come twice; the
    training saves and exits 0, and its last lines still come through."""
    got = {}
    with folder() as tmp:
        (tmp / "child.py").write_text(CHILD)
        for sig in (signal.SIGINT, signal.SIGTERM):
            (tmp / "signals").unlink(missing_ok=True)
            p = subprocess.Popen([sys.executable, "-u", "-c", PARENT, str(HERE / "modal"), str(tmp / "child.py"), "plain", str(tmp / "signals")],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            out = []
            for line in p.stdout:
                out.append(line)
                if line.startswith("step      4 |"):
                    p.send_signal(sig)
                    time.sleep(0.05)
                    p.send_signal(signal.SIGINT)
            assert p.wait() == 0, "".join(out)
            r = json.loads(next(x for x in out if x.startswith("RESULT"))[7:])
            assert (tmp / "signals").read_text() == "SIGTERM\n", (tmp / "signals").read_text()
            assert r["exit"] == 0 and r["why"] == f"signal {int(sig)}" and r["step"] >= 4 and "saved\n" in out, (r, out[-5:])
            assert not any("KeyboardInterrupt" in x for x in out)
            got[sig.name] = r
    return got


def test_run():
    """An ordinary end keeps its exit code and the last step; a wish to stop and a long silence end it with a save; one that does not react is
    killed after the grace time; a lost lock kills it without a save; what it started goes with it; a failing commit does not matter."""
    with folder() as tmp:
        calls = []

        def every():
            calls.append(1)
            raise OSError("the volume is away")
        r = child(tmp, "short", log=tmp / "log" / "a.log", every=every, every_s=0.05)
        assert r == dict(exit=3, why="", step=5) and calls, r
        text = (tmp / "log" / "a.log").read_text()
        assert text.startswith("== started\n") and "step      5 | loss 1.0\n" in text
        with mock.patch.object(K, "BEAT", 0.1):
            t0 = time.time()
            r = child(tmp, "plain", halt=lambda: time.time() - t0 > 0.5)
            assert r["exit"] == 0 and r["why"] == "asked to stop" and (tmp / "signals").read_text() == "SIGTERM\n", r
            (tmp / "signals").unlink()

            def broken():
                raise ConnectionError("no network")
            assert child(tmp, "short", halt=broken)["exit"] == 3
        # a check of train.py's before its first step; a word like it on the way is an ordinary end
        assert child(tmp, "refuse") == dict(exit=1, why="", step=None, refused="steps=6, not 9; use a new --run-id")
        assert child(tmp, "usage")["refused"] == "unrecognized arguments: --nonsense"
        assert child(tmp, "late") == dict(exit=1, why="", step=5)
        r = child(tmp, "silent", quiet=0.6)
        assert r["exit"] == 0 and "no output for" in r["why"] and r["step"] == 2, r
        with mock.patch.object(K, "BEAT", 0.1):
            t0 = time.time()
            r = child(tmp, "deaf", halt=lambda: True, grace=0.5)
            assert r["exit"] == -signal.SIGKILL and time.time() - t0 < 10, r
        (tmp / "signals").unlink()
        lock = types.SimpleNamespace(lost=threading.Event())
        threading.Timer(0.5, lock.lost.set).start()
        r = child(tmp, "plain", lock=lock)
        assert r["exit"] == -signal.SIGKILL and r["why"] == "the lock was lost" and not (tmp / "signals").exists(), r
        # nothing of it is left
        with mock.patch.object(K, "BEAT", 0.1):
            t0 = time.time()
            assert child(tmp, "tree", halt=lambda: time.time() - t0 > 0.4)["exit"] == 0
        left = subprocess.run(["pgrep", "-f", str(tmp)], capture_output=True, text=True).stdout
        assert not left.strip(), left
    for sig in (signal.SIGINT, signal.SIGTERM):              # the process has its own handlers again
        assert signal.getsignal(sig) in (signal.default_int_handler, signal.SIG_DFL), signal.getsignal(sig)


# ---------- attempt after attempt ----------
def write_step(out, step):
    """A checkpoint as train.py leaves it, for a reader without torch."""
    (out / "ckpt" / "sharded").mkdir(parents=True, exist_ok=True)
    (out / "ckpt" / "sharded" / "meta.pt").write_text(f"{time.time_ns()}")          # its time and its size change with every save
    (out / "ckpt" / "step.json").write_text(json.dumps(dict(step=step)))


class Runs:
    """Attempts as a list of what each one does: "save" (a checkpoint of a higher step, exit 0), "same" (the last step saved once more, then an
    error), "stuck" (exit 1), "lost" (Modal lost the call), "final" (final.pt), dict(...) (given back as it is)."""

    def __init__(self, out, plan):
        self.out, self.plan, self.started, self.waits = out, list(plan), [], 0
        (out / "ckpt" / "sharded").mkdir(parents=True, exist_ok=True)

    def start(self):
        self.started.append(f"fc-{len(self.started)}")
        self.waits = 0
        return self.started[-1]

    def wait(self, call):
        self.waits += 1
        if self.waits < 3:                                   # it runs for a while
            return None
        what = self.plan.pop(0)
        if isinstance(what, dict):
            return what
        if what in ("save", "final", "same"):
            write_step(self.out, max(K.saved(self.out), 0) + (what != "same"))
        if what == "final":
            (self.out / "final.pt").write_text("weights")
            (self.out / "results.json").write_text('{"step": 750000}')
        return dict(error="lost") if what == "lost" else dict(exit=int(what in ("stuck", "same")), why="")


def go(out, plan, **kw):
    r, notes, clock = Runs(out, plan), [], Clock()
    with quiet():
        got = K.respawn(r.start, r.wait, lambda: K.finished(out, 750_000), lambda: K.saved(out),
                        **{"note": notes.append, "clock": clock, "sleep": clock.sleep, **kw})
    return got, r, notes, clock


def test_saved():
    """The checkpoint's step, from the file beside it: -1 without a checkpoint, 0 for one from before that file, or with a file that is not whole."""
    with folder() as tmp:
        assert K.saved(tmp) == -1
        (tmp / "ckpt").mkdir()
        (tmp / "ckpt" / "latest.pt").write_text("")
        assert K.saved(tmp) == 0
        write_step(tmp, 41)
        assert K.saved(tmp) == 41
        for text in ("", '{"st', "[]", "{}", '{"step": null}'):
            (tmp / "ckpt" / "step.json").write_text(text)
            assert K.saved(tmp) == 0, text


def test_respawn():
    """It goes on until final.pt is there, whatever the attempts say: an exit code of 0 without final.pt is not the end, and an error after a
    save is not either. Three attempts in a row that do not bring the checkpoint to a higher step are, also when each of them saves; and so
    are 60 in all. The count goes on under the next keeper."""
    with folder() as tmp:
        kept = []
        got, r, notes, _ = go(tmp / "a", ["save", "save", "stuck", "lost", "save", "stuck", "final"], keep=kept.append)
        assert got == dict(done=True, why="final.pt is there", hand_over=False, attempts=7, stuck=0, step=4) and len(r.started) == 7, got
        assert notes == [x for c in r.started for x in (c, None)]             # what is under way, for a keeper that takes over
        assert kept[0] == dict(attempts=1, stuck=0, step=-1) and kept[1] == dict(attempts=1, stuck=0, step=1) and kept[-1]["attempts"] == 7, kept
        assert go(tmp / "a", [])[0]["attempts"] == 0                          # nothing left to do
        got, r, _, clock = go(tmp / "b", ["save", "stuck", "lost", "stuck", "final"])
        assert not got["done"] and got["attempts"] == 4 and "3 attempts in a row without a new step in the checkpoint (it is at 1)" in got["why"], got
        assert not got["hand_over"] and clock.t == 1_000_000 + 2 * 60         # a pause after each of the first two
        # the last step is trained, and final.pt cannot be written: every attempt saves that step again
        got, r, _, _ = go(tmp / "same", ["save", *["same"] * 50])
        assert not got["done"] and got["attempts"] == 4 and got["step"] == 1 and '"exit": 1' in got["why"], got
        # one step further each time: never stuck, and still not for ever
        got, r, _, _ = go(tmp / "slow", ["save"] * 100)
        assert not got["done"] and got["attempts"] == len(r.started) == K.MOST and "60 attempts, the most there may be" in got["why"], got
        # a new keeper goes on with the count, of all and of those in a row
        got, r, _, _ = go(tmp / "slow", ["save"] * 100, tally=dict(attempts=58, stuck=0, step=60))
        assert got["attempts"] == 60 and len(r.started) == 2 and not got["done"], got
        got, r, _, _ = go(tmp / "b", ["stuck"] * 9, tally=dict(attempts=3, stuck=2, step=1))
        assert got["attempts"] == 4 and got["stuck"] == 3 and len(r.started) == 1, got
        assert not go(tmp / "b", ["final"], tally=dict(attempts=4, stuck=3, step=1))[1].started
        # an attempt that saved before this keeper took over, and fails under it, did bring the checkpoint further
        got, r, _, _ = go(tmp / "slow", ["stuck", "stuck", "final"], tally=dict(attempts=5, stuck=2, step=K.saved(tmp / "slow") - 1), call="fc-x")
        assert got["done"] and got["attempts"] == 7 and len(r.started) == 2, got
        # a refused command is not tried again
        got, r, _, _ = go(tmp / "d", [dict(exit=78, why="", step=None, refused="steps=6, not 9"), "final"])
        assert not got["done"] and got["attempts"] == 1 and "refuses this command, and would again: steps=6, not 9" in got["why"], got
        # a shorter run's final.pt is not this run's
        (tmp / "c").mkdir()
        (tmp / "c" / "final.pt").write_text("")
        (tmp / "c" / "results.json").write_text('{"step": 5000}')
        assert not K.finished(tmp / "c", 750_000) and K.finished(tmp / "c", 5000)
        assert go(tmp / "c", ["save", "final"])[0]["attempts"] == 2


def test_respawn_rollback():
    """An older checkpoint put back by hand, with step.json still at the newer one's step (the keeper reads that before the first attempt): the count goes
    on from the lower step, so attempts that get further are never taken for ones that do not; those that do not are still three at the most."""
    with folder() as tmp:
        for name, plan, want in (("a", [100, 200, 300, 400, 500, "final"], (True, 6)), ("b", [100, 100, 100, 100, 100], (False, 4)),
                                 ("c", [900, 100, 100, 200, "final"], (True, 5))):
            write_step(tmp / name, 900)
            todo = list(plan)

            def wait(call):
                x = todo.pop(0)
                write_step(tmp / name, 600 if x == "final" else x)
                if x == "final":
                    (tmp / name / "final.pt").write_text("")
                return dict(exit=0, why="")
            clock = Clock()
            with quiet():
                got = K.respawn(lambda: "fc", wait, lambda: K.finished(tmp / name, 1), lambda: K.saved(tmp / name), clock=clock, sleep=clock.sleep)
            assert (got["done"], got["attempts"]) == want, (name, got)


class ServiceError(Exception):
    """By its name one of Modal's network errors."""


def test_respawn_network():
    """Modal out of reach: every question and every note is asked again, no attempt is lost or started twice, and none counts as a failure. A start whose
    answer got lost is found by its lock. Other errors go through, and so does an outage that lasts to the end of the keeper's time."""
    with folder() as tmp:
        def shaky(f, n=2, error=ServiceError):               # every call fails n times, then it is answered
            left = [n]

            def g(*a):
                if left[0]:
                    left[0] -= 1
                    raise error("unavailable")
                left[0] = n
                return f(*a)
            return g
        for i, error in enumerate((ServiceError, ConnectionResetError, OSError)):
            r, clock, notes, kept = Runs(tmp / str(i), ["save", "save", "final"]), Clock(), [], []
            with quiet():
                got = K.respawn(r.start, r.wait, shaky(lambda: K.finished(r.out, 1), error=error), shaky(lambda: K.saved(r.out), error=error),
                                note=shaky(notes.append, error=error), holder=shaky(lambda: None, error=error), keep=shaky(kept.append, error=error),
                                halt=shaky(lambda: False, error=error), clock=clock, sleep=clock.sleep)
            assert got["done"] and got["attempts"] == 3 and got["stuck"] == 0 and len(r.started) == 3, (error, got)
            assert notes == [x for c in r.started for x in (c, None)] and [k["attempts"] for k in kept] == [1, 1, 2, 2, 3, 3], (notes, kept)
        # the start: Modal has it, the answer does not come; the loop finds the call by its lock, and waits for it
        for name, came in (("came", True), ("lost", False)):
            r, clock, waited = Runs(tmp / name, ["final"]), Clock(), []
            tries = [0]

            def start():
                tries[0] += 1
                if tries[0] == 1:
                    if came:
                        r.start()
                    raise ServiceError("unavailable")
                return r.start()
            with quiet():
                got = K.respawn(start, lambda c: waited.append(c) or r.wait(c), lambda: K.finished(r.out, 1), lambda: K.saved(r.out),
                                holder=lambda: "fc-0" if r.started else None, clock=clock, sleep=clock.sleep)
            assert got["done"] and r.started == ["fc-0"] and set(waited) == {"fc-0"} and got["attempts"] == (1 if came else 2), (name, got, waited)
        # Modal never takes a start: the most attempts end it
        with quiet():
            got = K.respawn(shaky(lambda: "fc", 10**9), None, lambda: False, lambda: 0, most=5, clock=(clock := Clock()), sleep=clock.sleep)
        assert got["attempts"] == 5 and "5 attempts, the most there may be" in got["why"], got
        # what is not the network's, and an outage without an end
        clock = Clock()
        for f, error in ((shaky(lambda: 0, 9, ValueError), ValueError), (shaky(lambda: 0, 10**9), ServiceError)):
            try:
                with quiet():
                    K.respawn(None, None, lambda: False, f, until=clock.t + 600, clock=clock, sleep=clock.sleep)
                raise AssertionError(f"no {error.__name__}")
            except error:
                pass
        assert 1800 <= clock.t - 1_000_000 <= 1860, clock.t                   # none for the first one, 20 minutes past `until` for the other


def test_respawn_takes_over():
    """A keeper hands over before its time is up; the next one waits for the attempt under way instead of starting another, also when only the lock
    knows of it; an attempt that found the lock taken names the one that runs, and is no failure; a wish to stop starts nothing more."""
    with folder() as tmp:
        got, r, notes, _ = go(tmp / "a", ["save"], until=5.0, clock=lambda: 1.0 if not (tmp / "a" / "on").exists() else 9.0,
                              note=lambda c: (tmp / "a" / "on").write_text(""))      # the time is over while the first one runs
        assert got["hand_over"] and not got["done"] and r.started == ["fc-0"], got
        got, r, *_ = go(tmp / "a", ["save"], until=5.0)                       # or before it starts one
        assert got["hand_over"] and not r.started, got
        waited = []

        def on(name, plan, **kw):
            waited.clear()
            clock, r = Clock(), Runs(tmp / name, plan)
            with quiet():
                return K.respawn(r.start, lambda c: waited.append(c) or r.wait(c), lambda: K.finished(tmp / name, 1), lambda: K.saved(tmp / name),
                                 **{"clock": clock, "sleep": clock.sleep, **kw}), r
        got, r = on("a", ["final"], call="fc-9")
        assert got["done"] and got["attempts"] == 0 and set(waited) == {"fc-9"} and not r.started, (got, waited)
        lock = iter(["fc-9", None, None])                                     # the last keeper died before it could note the call
        got, r = on("e", [dict(error="lost"), "final"], holder=lambda: next(lock))
        assert got["done"] and list(dict.fromkeys(waited)) == ["fc-9", "fc-0"] and got["attempts"] == 1, (got, waited)
        got, r = on("b", [dict(busy="attempt 4 has it", holder="fc-9"), "final"])
        assert got["done"] and got["stuck"] == 0 and r.started == ["fc-0"] and list(dict.fromkeys(waited)) == ["fc-0", "fc-9"], (got, waited)
        wish = []
        r4 = Runs(tmp / "c", ["save", "save"])
        with quiet():
            got = K.respawn(lambda: wish.append(1) or r4.start(), r4.wait, lambda: False, lambda: K.saved(tmp / "c"), halt=lambda: bool(wish))
        assert not got["done"] and got["why"] == "stopped on request" and got["attempts"] == 1, got


def test_dead_holder():
    """The real lock and the keeper together: containers that die without letting go look alive for three minutes more. The keeper waits for that and
    starts the next attempt then, so no container starts to be sent away, and only real failures count. When Modal says that the dead one's call has
    ended, it waits for 45 seconds. Without the pause after a failure (60 s in the launch), which would hide them."""
    assert (K.STALE, K.SILENT, K.BEAT) == (180.0, 45.0, 20.0)
    dead_holder(lambda call: False, K.STALE)
    dead_holder(lambda call: True, K.SILENT)


def dead_holder(ended, wait):
    table, clock, BOOT = Table(), Clock(), 30.0
    with folder() as tmp:
        ran, plan = {}, ["die", "die", "save", "die", "final"]

        def start():
            call, what = f"fc-{len(ran) + 1}", plan[len(ran)]
            clock.t += BOOT
            lock = K.Lock(table, "run", call, beat=10_000, clock=clock, sleep=clock.sleep, ended=ended)
            if not lock.acquire():
                ran[call] = ("busy", dict(busy=lock.why, holder=(lock.last()[1] or {}).get("call")))
                return call
            clock.t += 3600.0
            lock.entry = dict(lock.entry, beat=clock())                      # its last sign of life
            table.put(f"run#{lock.n}", lock.entry)
            if what in ("save", "final"):
                write_step(tmp, len(ran) + 1)
                if what == "final":
                    (tmp / "final.pt").write_text("")
                lock.release()
            lock._end.set()
            ran[call] = (what, dict(error="RemoteError: out of memory") if what == "die" else dict(exit=0, why=""))
            return call
        with quiet():
            got = K.respawn(start, lambda c: ran[c][1], lambda: K.finished(tmp, 1), lambda: K.saved(tmp), clock=clock, sleep=clock.sleep, pause=0.0,
                            holder=K.Lock(table, "run", None, clock=clock, ended=ended).holder)
        assert got["done"] and got["attempts"] == 5 and [w for w, _ in ran.values()] == plan, (got, ran)
        took = clock.t - 1_000_000 - 5 * (3600 + BOOT)
        assert 3 * wait <= took <= 3 * (wait + K.BEAT), took                 # that long for each of the dead, not more


# ---------- the data ----------
def test_copy_local():
    """The stores behind the links come to the local disk with their times (the mix cache's name holds them), and the links point there; a full
    disk and a short copy are errors, and leave the links as they were."""
    with folder() as tmp:
        vol, root = tmp / "vol", tmp / "root"
        (vol / "droid" / "main").mkdir(parents=True)
        (vol / "index").mkdir()
        (vol / "droid" / "main" / "a.tar").write_bytes(b"a" * 1000)
        (vol / "droid" / "stats.json").write_text("{}")
        (vol / "index" / "i.parquet").write_bytes(b"i" * 10)
        (vol / "droid" / "more").symlink_to(vol / "index")                    # a folder behind a link inside a store
        os.utime(vol / "droid" / "main" / "a.tar", ns=(5, 1_700_000_000_123_456_789))
        (root / "v2").mkdir(parents=True)
        links = [root / "v2" / "droid", root / "index"]
        links[0].symlink_to(vol / "droid")
        links[1].symlink_to(vol / "index")
        usage = types.SimpleNamespace(free=100)
        with quiet(), mock.patch.object(K.shutil, "disk_usage", lambda p: usage):
            try:
                K.copy_local(links, root, tmp / "disk", threads=4)
                raise RuntimeError("it fitted")
            except RuntimeError as e:
                assert "the local disk has" in str(e), e
        with quiet(), mock.patch.object(K.shutil, "copy2", lambda s, d: Path(d).write_bytes(b"")):
            try:
                K.copy_local(links, root, tmp / "disk0", threads=4)
                raise AssertionError("an empty copy was taken")
            except RuntimeError as e:
                assert "bytes copied of" in str(e), e
        done = []

        def slow(src, dst):
            time.sleep(0.05)
            done.append(shutil.copyfile(src, dst))
        for i in range(60):
            (vol / "index" / f"x{i}").write_bytes(b"x")
        with quiet(), mock.patch.object(K.shutil, "copy2", slow), mock.patch.object(K, "BEAT", 0.05):
            try:                                                             # a wish to stop in the middle: the files under way, and no more
                K.copy_local(links, root, tmp / "disk1", threads=2, halt=lambda: len(done) > 3)
                raise AssertionError("the copy went on")
            except K.Halted:
                assert 3 < len(done) < 20, len(done)
        for i in range(60):
            (vol / "index" / f"x{i}").unlink()
        assert os.path.realpath(links[0]) == os.path.realpath(vol / "droid")
        with quiet():
            assert K.copy_local(links, root, tmp / "disk", threads=4) == 1000 + 2 + 10 + 10
        a = links[0] / "main" / "a.tar"
        assert os.path.realpath(a) == os.path.realpath(tmp / "disk" / "v2" / "droid" / "main" / "a.tar") and a.read_bytes() == b"a" * 1000
        assert a.stat().st_mtime_ns == (vol / "droid" / "main" / "a.tar").stat().st_mtime_ns
        assert (links[0] / "more" / "i.parquet").read_bytes() == b"i" * 10 and not (links[0] / "more").is_symlink()


def test_copy_pack():
    """The read packs come over whole, in blocks by many threads; a file that ends early is an error."""
    with folder() as tmp:
        src = tmp / "reads"
        for k in range(2):
            (src / f"part-{k:03d}").mkdir(parents=True)
            (src / f"part-{k:03d}" / "data.bin").write_bytes(os.urandom(1000 + k))
            (src / f"part-{k:03d}" / "files.json").write_text("[]")
        (src / "list-000.npz").write_bytes(b"not a pack")
        assert K.pack_bytes(src) == 2001 + 4 and K.pack_bytes(tmp / "none") == 0
        K.copy_pack(src, tmp / "to", threads=8, block=64)
        got = sorted(p.relative_to(tmp / "to") for p in (tmp / "to").rglob("*") if p.is_file())
        assert len(got) == 4 and all((tmp / "to" / p).read_bytes() == (src / p).read_bytes() for p in got), got
        with mock.patch.object(K.os, "pread", lambda *a: b""):
            try:
                K.copy_pack(src, tmp / "to2", threads=2)
                raise AssertionError("a short read was taken")
            except RuntimeError as e:
                assert "a short read" in str(e), e


def test_plant_times():
    """v2_stage_reads.py plant: the listed bytes at their places, zeros elsewhere, and the store file's own time, which the mix cache's name holds."""
    import numpy as np
    import v2_stage_reads as R
    with folder() as tmp:
        vol, root, pack = tmp / "vol", tmp / "root", tmp / "pack"
        (vol / "droid").mkdir(parents=True)
        whole = os.urandom(500)
        (vol / "droid" / "wrist.tar").write_bytes(whole)
        os.utime(vol / "droid" / "wrist.tar", ns=(5, 1_700_000_000_123_456_789))
        root.mkdir()
        (root / "droid").symlink_to(vol / "droid")
        pack.mkdir()
        (pack / "files.json").write_text(json.dumps([["droid/wrist.tar", 500]]))
        (pack / "data.bin").write_bytes(whole[10:30] + whole[400:450])
        np.savez(pack / "index.npz", f=np.zeros(2, np.int32), off=np.array([10, 400]), size=np.array([20, 50]))
        for job in R.plant_jobs(pack, root, tmp / "disk"):
            assert R._plant(job) == 70
        f = root / "droid" / "wrist.tar"
        assert f.read_bytes() == bytes(10) + whole[10:30] + bytes(370) + whole[400:450] + bytes(50) and f.resolve() == (tmp / "disk" / "droid" / "wrist.tar").resolve()
        assert f.stat().st_mtime_ns == 1_700_000_000_123_456_789 and (vol / "droid" / "wrist.tar").read_bytes() == whole


# ---------- the launcher ----------
class Chain:
    """A stand-in for modal.Image: every call is written down."""

    def __init__(self, calls=()):
        self.calls = list(calls)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **kw: Chain([*self.calls, (name, a, kw)])

    def commands(self):
        return [c for n, a, _ in self.calls if n == "run_commands" for c in a]


class Function:
    def __init__(self, f, kw):
        self.f, self.kw, self.spawned = f, kw, []

    def __call__(self, *a, **k):
        return self.f(*a, **k)

    def with_options(self, **kw):
        return Function(self.f, {**self.kw, **kw})

    def spawn(self, *a):
        self.spawned.append(a)
        return types.SimpleNamespace(object_id=f"fc-{len(self.spawned)}")


class App:
    def __init__(self, name):
        self.name, self.functions, self.entrypoints = name, {}, {}

    def function(self, **kw):
        def deco(f):
            self.functions[f.__name__] = Function(f, kw)
            return self.functions[f.__name__]
        return deco

    def local_entrypoint(self, **kw):
        def deco(f):
            self.entrypoints[f.__name__] = f
            return f
        return deco


def fake_modal():
    m = types.ModuleType("modal")

    class Named:
        def __init__(self, name=None, **kw):
            self.name, self.kw, self.log = name, kw, []

        @classmethod
        def from_name(cls, name, **kw):
            return cls(name, **kw)

        def read_only(self):
            return Named(self.name, read_only=True)

        def reload(self):
            self.log.append("reload")

        def commit(self):
            self.log.append("commit")

    class Dict(Table):
        @classmethod
        def from_name(cls, name, **kw):
            return cls()
    m.App, m.Volume, m.Secret, m.Dict, m.Image = App, Named, Named, Dict, Chain()
    m.is_local = lambda: True
    m.current_function_call_id = lambda: "fc-me"
    e = types.ModuleType("modal.exception")
    e.FunctionTimeoutError = type("FunctionTimeoutError", (TimeoutError,), {})
    m.exception = e
    return m, e


@contextlib.contextmanager
def launcher():
    """modal/v2_train.py, imported with the stand-in for modal."""
    names = ("v2_train", "v2_gates", "v2_preflight")
    m, e = fake_modal()
    was = {n: sys.modules.pop(n, None) for n in names}
    try:
        with mock.patch.dict(sys.modules, {"modal": m, "modal.exception": e}):
            import v2_train
            yield v2_train, m
    finally:
        for n in names:
            sys.modules.pop(n, None)
            if was[n] is not None:
                sys.modules[n] = was[n]


def test_launcher_settings():
    """What the launcher asks of Modal: 24 hours, containers of their own, H100 with the "!" that rules out a card other than the rehearsal's, a B200 function
    with the CUDA 13 build, the volumes and the secrets; and the image every other job uses is as it was."""
    with launcher() as (L, _):
        F = L.app.functions
        for name, gpu in (("train_remote", "H100!:8"), ("train_b200", "B200:8")):
            kw = F[name].kw
            assert kw["gpu"] == gpu, kw["gpu"]
            assert kw["timeout"] == 24 * 3600 and kw["single_use_containers"] is True and kw["retries"] == 0 and kw["max_containers"] == 1
            assert {v.name for v in kw["volumes"].values()} == {"opi-data", "opi-runs"}, kw["volumes"]
            assert [v.name for v in kw["volumes"].values() if v.kw.get("read_only")] == ["opi-data"]
            assert {s.name for s in kw["secrets"]} == {"opi-hf", "opi-private"}
            assert kw["ephemeral_disk"] <= 3 * 1024 * 1024
        assert "gpu" not in F["keeper"].kw and F["keeper"].kw["timeout"] == 24 * 3600 and F["keeper"].kw["single_use_containers"]
        assert set(L.app.entrypoints) == {"launch", "halt", "status"} and L.MAX_HOURS == 23.0
        a, b = F["train_remote"].kw["image"].commands(), F["train_b200"].kw["image"].commands()
        train = "stages/02-base-vla/train.py"
        old = [f"cd /root/open-pi && uv venv -q /opt/venv/train --python 3.12 && uv export -q --script {train} --no-hashes "
               "> /tmp/req.txt && uv pip install -q --python /opt/venv/train/bin/python -r /tmp/req.txt "
               "--extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match",
               "/opt/venv/train/bin/python -c 'import torch, numpy, transformers, diffusers, accelerate'"]
        assert a == old, a
        assert "cu126" in b[0].split("&&")[1] and f"s/cu126/cu130/g' {train} > /tmp/train.py" in b[0]       # the sed
        assert "--script /tmp/train.py" in b[0] and "--extra-index-url https://download.pytorch.org/whl/cu130 " in b[0]
        assert 'endswith("+cu130")' in b[1] and "diffusers, accelerate;" in b[1]
        head = lambda f: (HERE / f).read_text().split("# /// script\n")[1].split("# ///\n")[0]
        pins = [set(tomllib.loads("".join(x[2:] or "\n" for x in head(f).splitlines(True)))["dependencies"]) for f in ("train.py", "sim_server.py")]
        assert pins[0] == pins[1] and any(x.startswith("accelerate==") for x in pins[0]), pins      # the images install train.py's list
        assert "cu126" in (HERE / "train.py").read_text().split("# ///")[1]                                   # what the sed finds


def _flags(words):
    out, k = {}, None
    for w in words:
        if w.startswith("--"):
            k = w
            out[k] = []
        else:
            out[k].append(w)
    return {k: " ".join(v) for k, v in out.items()}


def test_launch_command():
    """The launcher's train.py command is V2.md's (section 6b), with a folder on the volume, no publishing and a time limit more; train.py takes
    it, and the loader's options are the ones V2.md exports."""
    import train as T
    doc = (HERE / "V2.md").read_text().split("**Commands.**")[1].split("**The schedule at")[0]
    block = doc[doc.index("# 2. run v2 from it"):].split("```")[0]
    cmd = block[block.index("train.py") + len("train.py"):].replace("\\\n", " ").split()
    want = _flags(cmd)
    with launcher() as (L, _):
        got = L.train_cmd(L.RUN_ID, "v2-train/s2a-qwen3-4b-1/final.pt", L.STEPS, L.GPUS, 22.5, "")
        mine = _flags(got[2:])
        more = {k: mine.pop(k) for k in ("--out", "--page-out", "--no-publish", "--max-hours", "--data-root")}
        assert more == {"--out": f"/runs/v2-train/{L.RUN_ID}", "--page-out": f"/runs/v2-train/{L.RUN_ID}/page", "--no-publish": "",
                        "--max-hours": "22.50", "--data-root": L.Gt.ROOT}, more
        for k in ("--init", "--fast-dir", "--reasoning-parquet"):                     # the same file, in another place
            tail = {"--init": 2, "--fast-dir": 3, "--reasoning-parquet": 4}[k]
            assert mine.pop(k).split("/")[-tail:] == want.pop(k).split("/")[-tail:], k
        assert mine == want, (mine, want)
        exports = dict(x.split("=", 1) for x in re.findall(r"\b(OPI_V2_(?:TAGS|FAST_STEPS|ACTION_SCALE)=\w+)", block))
        assert len(exports) == 3 and all(L.Gt.LOADER.get(k) == v for k, v in exports.items()), (exports, L.Gt.LOADER)
        more = L.train_cmd("drill", "none", 200, 8, 0.25, "--balance-ranks 1 --log-every 5")
        assert more[more.index("--init") + 1] == "none" and _flags(more[2:])["--balance-ranks"] == "1"
        with mock.patch.dict(os.environ, exports):
            for argv in (got, more):
                a = T.parse_args(argv[2:])
                assert a.stage == "2b" and a.recipe == "v2" and a.gpus == 8 and a.no_publish and a.max_hours > 0
                assert (a.device_prefetch, a.wan_prefetch, a.lm_checkpoint_skip, a.val_at_start, a.parallel_val) == (1, 1, 4, 0, 1), argv
                assert (a.text_weight, a.text_every, a.flow_draws, a.tau_strata) == (0.4, 4, 4, 1), argv
                assert (a.reason_denom, a.batch, a.drop_context_text) == (390, 256, 0), argv      # tokens of a whole step: the number goes with the batch
                assert (a.varlen_lm, a.two_backward, a.no_expert_checkpointing, a.pack) == (1, 1, True, 1), argv
                assert (a.async_save, a.fuse_vision) == (1, 1) and a.ckpt_every_min == 60
                assert (a.allow_stitched_wrists, a.hide_stitched_wrists, a.wrist) == (True, False, 1), argv
                # the recipe's own values, which no flag of the launch says: checks B and C of 28 December left the last two as they were
                assert (a.decay_to, a.eval_ema, a.reason_weight, a.turn_boost) == (0.02, 0.9998, 0.8, 1), argv
                assert not {"--decay-to", "--eval-ema", "--reason-weight", "--turn-boost"} & set(argv), argv
                assert T.auto_lm_skip(79.18, 36, bool(a.two_backward), bool(a.sort_buckets), a.no_expert_checkpointing, rows=a.micro_batch, encoder_gib=0.4 * a.video_encode_chunk) == 4      # as on the rehearsal's cards
        assert (a.steps, a.balance_ranks, a.log_every) == (200, 1, 5)
        with mock.patch.dict(os.environ, exports):                                    # --extra comes later, so it wins; one GPU has nobody to share with
            a = T.parse_args(L.train_cmd("drill", "none", 200, 8, 0.25, "--wan-prefetch 0 --lm-checkpoint-skip 0 --val-at-start 1 --async-save 1 --ckpt-every-min 3")[2:])
            assert (a.wan_prefetch, a.lm_checkpoint_skip, a.val_at_start, a.async_save, a.ckpt_every_min) == (0, 0, 1, 1, 3)
        assert "--parallel-val" not in L.train_cmd("one", "none", 200, 1, 0.25)
        off = L.train_cmd("drill", "none", 200, 8, 0.25, "--reasoning 0")               # train.py refuses the one without the other
        assert "--reason-denom" not in off and not L.bad_extra("--reasoning 0")
        with mock.patch.dict(os.environ, exports):
            assert T.parse_args(off[2:]).reason_denom == 0


def _here(L, root=None):
    """The launcher's paths on this machine: this Python, the checkout `root`, the made-up stores."""
    import test_v2 as T2
    root = Path(root or T2.V.REPO)
    env = {**T2.ENV, **T2.NO_FILTERS, "OPI_V2_LABELS": "off", "OPI_DATA": str(T2.DATA),
           "PYTHONPATH": os.pathsep.join(str(root / "stages" / d) for d in ("06-v2-data", "02-base-vla"))}
    L.Gt.VENV, L.Gt.ROOT, L.REPO, L.Gt.view = sys.executable, str(T2.DATA), str(root), lambda: dict(env)
    return env


def test_mix_cache_name_kept():
    """The launch's mix cache stays valid: the names of its two files are those that the code of before works out for its own launch command, on the
    same stores, and --allow-stitched-wrists is no part of them, while the settings that are change them. "Before" is $OPI_MIX_REF, or the newest
    of the two commits below that this repository has (the loader's code is the same in both). A change to the loader on purpose needs a new
    cache and a new commit here."""
    import test_v2 as T2
    T2.smoke_data.make_v2_root(T2.DATA)
    refs = [os.environ["OPI_MIX_REF"]] if os.environ.get("OPI_MIX_REF") else ["1755a4e", "b9c165c"]
    with folder() as tmp, launcher() as (L, _):
        for ref in refs:
            tar = subprocess.run(["git", "archive", ref, "stages", "tools"], cwd=T2.V.REPO, capture_output=True)
            if tar.returncode == 0:
                break
        else:
            raise AssertionError(f"none of {refs} is in this repository: name a commit with the launch's loader in OPI_MIX_REF")
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=tar.stdout, check=True)
        sys.path.insert(0, str(T2.smoke_data.V2_DATA))
        import mix_cache as MC
        code = lambda at: {str(p.relative_to(at)): p.read_bytes() for pat in MC.CODE for p in (at / "stages").glob(pat)}
        assert code(tmp) == code(T2.V.REPO) and len(code(tmp)) > 50, "a file of mix_cache.CODE changed: the launch cache is not valid any more"
        _here(L)
        cmd = L.train_cmd(L.RUN_ID, "v2-train/s2a-qwen3-4b-1/final.pt", L.STEPS, L.GPUS, 22.5, "")
        now = L.mix_names(cmd)
        assert [re.fullmatch(r"(train|val)-[0-9a-f]{24}\.mix", n)[1] for n in now] == ["train", "val"], now
        assert L.STITCHED in cmd and L.mix_names([w for w in cmd if w != L.STITCHED]) == now
        assert "allow_stitched_wrists" not in MC.ARGS and "hide_stitched_wrists" in MC.ARGS
        assert L.mix_names([*cmd, "--steps", "400", "--log-every", "5"]) == now                    # a drill reads the same files
        for x in (["--seed", "1"], ["--hide-stitched-wrists"], ["--value-step", "0.4"]):
            assert not set(L.mix_names([*cmd, *x])) & set(now), x
        _here(L, tmp)                                                                                 # its train.py, its mix_cache.py, its command
        was = L.mix_names([w for w in cmd if w != L.STITCHED])
        assert was == now, (was, now)
    return dict(names=now, before=ref)


def test_mix_names():
    """mix_names gives the very files that train.py makes and reads for the same command. The keeper starts nothing while they are missing, whatever
    other caches lie there, and says which it expected and found; with them it goes on. After a change to a store the old ones are stale. A
    command that train.py does not take, and one without the v2 loader; an attempt under way is not judged."""
    import test_v2 as T2
    T2._fresh("mix-names")
    T2.smoke_data.make_root(T2.DATA)
    T2.smoke_data.make_v2_root(T2.DATA)
    with folder() as tmp, launcher() as (L, m):
        env, cache = _here(L), tmp / "cache"
        seen = []
        flags = ["--steps", "1", "--val-every", "0", "--wrist", "1", L.STITCHED, "--data-root", str(T2.DATA)]
        with mock.patch.object(T2.subprocess, "run", lambda cmd, **kw: seen.append((cmd, kw["env"])) or types.SimpleNamespace(returncode=0, stdout="")):
            T2._v2_loader_run(flags, "mix-names", OPI_V2_MIX_CACHE=str(cache))                    # the command alone
        cmd, env = seen[0][0], dict(seen[0][1])
        L.Gt.view = lambda: {**{k: v for k, v in env.items() if k != "OPI_V2_MIX_CACHE"}, "PYTHONPATH": os.pathsep.join([str(T2.smoke_data.V2_DATA), str(HERE)])}
        want = L.mix_names(cmd)
        T2._v2_loader_run(flags, "mix-names", OPI_V2_MIX_CACHE=str(cache))
        made = sorted(p.name for p in cache.glob("*.mix"))
        assert sorted(want) == made and len(made) == 2, (want, made)
        assert L.mix_names([*cmd, "--v2-data", "bridge"]) == []
        try:
            L.mix_names([*cmd, "--nonsense", "1"])
            raise AssertionError("a flag that train.py does not know")
        except ValueError as e:
            assert "does not take the command" in str(e) and "--nonsense" in str(e), e
        with mock.patch.object(L, "MIX_NAMES", "raise OSError('the volume is away')"):
            try:
                L.mix_names(cmd)
                raise AssertionError("no names")
            except RuntimeError as e:
                assert "the volume is away" in str(e), e

        # the keeper, with the launch's own command on the same stores
        L.HOME, L.Pf.RUNS, L.Pf.LAUNCH_CACHE = str(tmp / "runs" / "v2-train"), str(tmp / "runs"), str(cache)
        names = L.mix_names(L.train_cmd("r", "none", 5, 8, 23.0))
        assert not set(names) & set(made)                                                            # another recipe: 4B, other flags
        args, started = ("r", "none", 5, "H100!", 8, 23.0, "local", "", 60), []
        keeper = L.app.functions["keeper"]

        def keep(*a):
            said = io.StringIO()
            started.clear()
            with contextlib.redirect_stdout(said), mock.patch.object(L.K, "respawn", lambda *x, **k: started.append(1) or dict(done=True, hand_over=False)):
                return keeper(*a), said.getvalue()
        r, said = keep(*args)                                                                         # the old check took these: a train-*.mix is there
        assert not r["done"] and not started and L.table.get("r args") is None, r
        for part in ("no mix cache for this launch", f"expected {names[0]}, {names[1]}", f"missing {names[0]}, {names[1]}", f"found {made[0]}, {made[1]}", "::cache"):
            assert part in r["why"] and part in said, (part, r["why"], said)
        assert L.table.get("r keeper#1")["done"]                                                     # the lock is free again
        (cache / names[0]).write_text("")
        r, _ = keep(*args)
        assert not started and f"missing {names[1]}; found" in r["why"], r
        (cache / names[1]).write_text("")
        r, said = keep(*args)
        assert r["done"] and started and "refused" not in said, (r, said)
        info = T2.DATA / "datasets" / "v2" / "droid" / "meta" / "info.json"                          # the data changes: the same files are stale
        was = info.stat()
        try:
            os.utime(info, (was.st_atime, was.st_mtime + 10))
            r, _ = keep(*args)
            assert not started and "no mix cache for this launch" in r["why"] and names[0] in r["why"].split("found ")[1], r
            L.table.put("r call", "fc-9")                                                             # an attempt under way: it has its own copy
            L.ended = lambda call: False
            assert keep(*args)[0]["done"] and started
            L.ended = lambda call: call == "fc-9"                                                     # it is over, so the next one would build the mix
            assert not keep(*args)[0]["done"] and not started
        finally:
            os.utime(info, (was.st_atime, was.st_mtime))
        assert keep(*args)[0]["done"] and started
        r, said = keep(*args[:7], "--nonsense 1", 60)
        assert not started and "does not take the command" in r["why"] and "refused: train.py does not take" in said, r
    return dict(train=want[0], val=want[1])


def _parsed(T, argv):
    """train.py's settings, or None when it refuses the command."""
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return T.parse_args(argv)
    except SystemExit:
        return None


def test_extra_clashes():
    """--extra beside the launch's flags: --two-backward 0 takes --no-expert-checkpointing away, --device-prefetch 0 takes --wan-prefetch away, however they
    are spelled. What train.py would refuse on the GPUs, launch refuses before it writes or starts anything, and what launch takes train.py takes."""
    import train as T
    expert, wan = "--no-expert-checkpointing", "--wan-prefetch"
    with launcher() as (L, m):
        cmd = lambda x, steps=750_000: L.train_cmd("r", "none", steps, 8, 1.0, x)[2:]
        for extra, two, feed in (("", 1, 1), ("--log-every 1", 1, 1), ("--two-backward 1", 1, 1), ("--two-backward 0 --two-backward 1", 1, 1), ("--two-backward 0", 0, 1),
                                 ("--two-backward=00", 0, 1), ("--two-b 0 --log-every 1", 0, 1), ("--two-backward 1 --two-backward=0", 0, 1), ("--device-prefetch 0", 1, 0),
                                 ("--device-p=0", 1, 0), ("--video-all 0 --action-latent 0", 1, 0), ("--no-video --action-latent 0", 1, 0), (f"{wan} 0", 1, 0), (expert, 1, 1),
                                 ("--pack 0 --two-backward 0 --varlen-lm 0", 0, 1), ("--quality-start 900000", 1, 1), ("--quality 0 --quality-start 5", 1, 1),
                                 ("--two-backward 0 --quality-start 5 --fail-policy low_q", 0, 1), ("--video-encode-chunk 32", 1, 1)):
            a = _parsed(T, cmd(extra))
            assert a is not None and not L.bad_extra(extra), (extra, L.bad_extra(extra))
            assert (a.two_backward, a.no_expert_checkpointing, a.wan_prefetch) == (two, bool(two), feed), (extra, a.two_backward, a.no_expert_checkpointing, a.wan_prefetch)
            assert a.lm_checkpoint_skip == 4, extra
        m.Function = types.SimpleNamespace(from_name=lambda app, name: L.app.functions[name])
        for extra, steps, said in ((f"{expert} --two-backward 0", 750_000, "with --two-backward 0"), ("--no-expert --two-b 0", 750_000, "with --two-backward 0"),
                                   (f"--device-prefetch 0 {wan} 1", 750_000, "--wan-prefetch 1 needs"), ("--pack 0", 750_000, "--pack 0 needs"),
                                   ("--pack 0 --two-backward 0", 750_000, "--pack 0 needs"), ("--fail-policy low_q", 750_000, "low_q needs"),
                                   ("--quality-start 749999", 750_000, "--quality-start 750000"), ("", 750_002, "--quality-start 750002"),
                                   ("--text-ratio 0.25", 750_000, "use --text-every"), ("--two-backward x", 750_000, "no number")):
            try:
                L.launch(init="none", run_id="r", steps=steps, extra=extra)
                raise AssertionError(extra)
            except SystemExit as e:
                assert said in str(e), (extra, e)
            if "x" not in extra.split() and expert[:11] not in extra:         # that one and the memory rule: train.py's parser has no word on the second
                assert _parsed(T, cmd(extra, steps)) is None, extra
        assert not L.table.d and not L.app.functions["keeper"].spawned
        with quiet():
            L.launch(init="none", run_id="r")
            assert L.app.functions["keeper"].spawned[0][3:5] == ("H100!", 8)
            # more steps than the quality token's start: --allow-more-steps is not enough for train.py, since --quality-start changes with them
            more = "--quality-start 800000"
            for x in (more, f"{more} --allow-more-steps"):
                try:
                    L.launch(init="none", run_id="r", steps=800_000, change=True, extra=x)
                    raise AssertionError(x)
                except SystemExit as e:
                    assert f'--change --extra="{more} --allow-resume-changes"' in str(e), e
            L.launch(init="none", run_id="r", steps=800_000, change=True, extra=f"{more} --allow-resume-changes")
            L.launch(init="none", run_id="r", steps=800_000 - 1, change=True, extra=more)
            L.launch(init="none", run_id="r", steps=800_000, change=True, extra=f"{more} --allow-more-steps")      # the start stays: only the steps change


def test_attempt():
    """One attempt: the lock, the caches, train.py with the time that is left, everything committed before the lock is let go; one that finds the lock
    taken names the holder and starts nothing; an error comes back as a dict; a wish to stop counts before and during the copy too; a mix cache
    that had to be built is kept."""
    with launcher() as (L, m), folder() as tmp:
        L.HOME, L.Pf.WORK, L.Pf.LAUNCH_CACHE = str(tmp / "runs"), str(tmp / "work"), str(tmp / "cache")
        (tmp / "cache").mkdir()
        (tmp / "cache" / "train-1.mix").write_text("mix")
        out, seen, steps = tmp / "runs" / "r", [], []
        L.Gt.view = lambda: dict(A="1")
        L.data_links = lambda root: ["a link"]
        L.runs_vol.commit = lambda: steps.append(("commit", bool(L.table.get("r#1") and not L.table.get("r#1")["done"])))

        def run(cmd, env, cwd, log, lock, halt, every):
            seen.append(dict(cmd=cmd, env=env, cwd=cwd, halt=halt()))
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("step      7 | loss\n")
            (tmp / "work" / "mix-cache" / "train-2.mix").write_text("built here")
            (tmp / "work" / "mix-cache" / "train-3.mix.tmp9").write_text("not whole")
            every()
            (out / "final.pt").write_text("w")
            return dict(exit=0, why="", step=7)
        copied = []
        with quiet(), mock.patch.object(L.K, "run", run), mock.patch.object(L.K, "copy_local", lambda *a, **kw: copied.append(a)):
            r = L.app.functions["train_remote"]("r", "none", 5, 8, 23.0, "local", "")
        assert r["exit"] == 0 and r["final"] is True and r["attempt"] == 1, r
        got = _flags(seen[0]["cmd"][2:])
        assert 22.9 < float(got["--max-hours"]) <= 23.0 and got["--steps"] == "5" and seen[0]["cwd"] == L.REPO and seen[0]["halt"] is False
        assert (tmp / "work" / "mix-cache" / "train-1.mix").exists() and seen[0]["env"]["OPI_V2_MIX_CACHE"] == str(tmp / "work" / "mix-cache")
        assert copied and copied[0][0] == ["a link"]
        assert seen[0]["env"]["TORCH_ELASTIC_SHUTDOWN_TIMEOUT"] == "1500" and L.K.GRACE > 1500
        assert sorted(p.name for p in (tmp / "cache").iterdir()) == ["train-1.mix", "train-2.mix"] and (tmp / "cache" / "train-2.mix").read_text() == "built here"
        assert steps == [("commit", True)] * 2 and L.table.get("r#1")["done"]                   # both while it held the lock
        assert (out / "log" / "attempt-0001.log").read_text() == "step      7 | loss\n"
        with quiet(), mock.patch.object(L.K, "run", run):
            assert L.app.functions["train_remote"]("r", "none", 5, 8, 23.0, "local", "")["why"] == "final.pt was there already" and len(seen) == 1
            # somebody else trains
            held = L.K.Lock(L.table, "r", "fc-other", beat=30)
            assert held.acquire()
            r = L.app.functions["train_b200"]("r", "none", 5, 8, 23.0, "volume", "")
            assert r["holder"] == "fc-other" and "has it" in r["busy"] and "refused" not in r and len(seen) == 1, r
            held.release()
            # an error, with the time limit's name: not a run that goes on
            (out / "final.pt").unlink()

            def broken(*a, **k):
                raise TimeoutError("a read took too long")
            with mock.patch.object(L.K, "run", broken), contextlib.redirect_stderr(io.StringIO()):
                r = L.app.functions["train_remote"]("r", "none", 5, 8, 23.0, "volume", "")
            assert r == dict(error="TimeoutError: a read took too long") and L.K.Lock(L.table, "r", None).last()[1]["done"], r
            # a wish to stop: before anything, while the stores are copied, and between the copy and the training
            began, wish = len(seen), lambda *a, **kw: L.table.put("r halt", True)

            def copying(*a, halt, **kw):
                wish()
                assert halt()
                raise L.K.Halted("asked to stop during the copy")
            for when, copy_ in (("during the copy", copying), ("before the training", wish), ("before the start", None)):
                if copy_ is not None:
                    L.table.put("r halt", False)
                with mock.patch.object(L.K, "copy_local", copy_):
                    r = L.app.functions["train_remote"]("r", "none", 5, 8, 23.0, "local", "")
                assert r["exit"] is None and r["why"] == f"asked to stop {when}" and L.K.Lock(L.table, "r", None).holder() is None, (when, r)
            assert len(seen) == began


def test_read_packs():
    """--data <name>/reads: the packs and the files made of them go to memory with room to spare, else to the local disk; a failed plant and an
    empty folder are errors before train.py starts; launch takes such a folder and no other word."""
    with folder() as tmp:
        src = tmp / "vol" / "x" / "reads" / "part-000"
        src.mkdir(parents=True)
        (src / "data.bin").write_bytes(b"d" * 1000)
        for free, where in ((10_000, "shm"), (2_000, "work")):
            with launcher() as (L, _):
                base = tmp / f"m{free}"
                L.SHM, L.SHM_LEFT, L.Pf.WORK, L.Pf.RUNS = str(base / "shm"), 5_000, str(base / "work"), str(tmp / "vol")
                (base / "shm").mkdir(parents=True)
                seen = []

                def plant(e, log, pack, workers):
                    seen.append(pack)
                    assert (Path(pack) / "part-000" / "data.bin").read_bytes() == b"d" * 1000
                    (Path(L.Pf.WORK) / "disk").mkdir(exist_ok=True)
                    (Path(L.Pf.WORK) / "disk" / "a.tar").write_text("planted")
                    return 0, ""
                with quiet(), mock.patch.object(L.Pf, "plant", plant), mock.patch.object(L.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=free)):
                    L.plant_pack({}, tmp / "vol" / "x" / "reads", threads=2)
                    assert seen == [str(base / where / "pack")] and not Path(seen[0]).exists(), seen
                    assert (base / where / "disk" / "a.tar").read_text() == "planted"
                    for f, plant_, want in (("none", plant, "no read packs"), ("reads", lambda *a: (1, "no room"), "no room")):
                        shutil.rmtree(base)
                        (base / "shm").mkdir(parents=True)
                        try:
                            with mock.patch.object(L.Pf, "plant", plant_):
                                L.plant_pack({}, tmp / "vol" / "x" / f, threads=2)
                            raise AssertionError(want)
                        except RuntimeError as e:
                            assert want in str(e), e
                got = []
                L.HOME, L.Pf.LAUNCH_CACHE, L.Gt.view = str(tmp / f"runs{free}"), str(tmp / "cache"), lambda: {}
                run = lambda cmd, *a, **kw: got.append(cmd) or dict(exit=0, why="", step=1)
                with quiet(), mock.patch.object(L.K, "run", run), mock.patch.object(L, "plant_pack", lambda e, f: got.append(f)):
                    L.app.functions["train_remote"]("r", "none", 5, 8, 1.0, "x/reads", "")
                assert got[0] == tmp / "vol" / "x" / "reads" and len(got) == 2, got
                for bad in ("x", "disk"):
                    try:
                        L.launch(init="a.pt", data=bad)
                        raise AssertionError(bad)
                    except SystemExit as e:
                        assert "a folder of read packs" in str(e), e


def test_keeper():
    """The keeper starts attempts on the GPUs asked for until final.pt is there; it refuses a second keeper, and a run that could not start; near
    its own end it starts the next keeper with the same arguments, and the count of the attempts goes on; a refused command ends it; launch
    takes only the arguments the run has, unless --change is there; halt and status do what they say."""
    with launcher() as (L, m), folder() as tmp:
        L.HOME, L.Pf.RUNS, L.Pf.LAUNCH_CACHE = str(tmp / "runs" / "v2-train"), str(tmp / "runs"), str(tmp / "cache")
        ended, L.mix_names = L.ended, lambda cmd: ["train-1.mix", "val-1.mix"]                    # test_mix_names has the real one
        out, F = tmp / "runs" / "v2-train" / "r", L.app.functions
        args = ("r", "a/final.pt", 5, "H100!", 8, 23.0, "local", "", 60)
        keeper = F["keeper"]
        with quiet():
            r = keeper(*args)
            assert not r["done"] and "no a/final.pt in opi-runs" in r["why"] and "no mix cache" in r["why"], r
        (tmp / "cache").mkdir()
        for name in ("train-1.mix", "val-1.mix"):
            (tmp / "cache" / name).write_text("")
        (tmp / "runs" / "a").mkdir(parents=True)
        (tmp / "runs" / "a" / "final.pt").write_text("")
        spawned, plan = [], []

        def with_options(name):
            def f(**kw):
                def spawn(*a):
                    spawned.append((name, kw["gpu"], a))
                    return types.SimpleNamespace(object_id=f"fc-{len(spawned)}")
                return types.SimpleNamespace(spawn=spawn)
            return f
        for name in ("train_remote", "train_b200"):
            F[name].with_options = with_options(name)

        def wait(call):
            what = plan.pop(0)
            if what in ("save", "final"):
                write_step(out, max(K.saved(out), 0) + 1)
            if what == "final":
                (out / "final.pt").write_text("")
            return what if what is None or isinstance(what, dict) else dict(exit=int(what == "stuck"), why="")
        with quiet(), mock.patch.object(L, "wait", wait), mock.patch.object(L.K.time, "sleep", lambda s: None):
            plan[:] = [None, "save", None, "final"]
            r = keeper(*args)
            assert r["done"] and r["attempts"] == 2, r
            assert spawned == [("train_remote", "H100!:8", ("r", "a/final.pt", 5, 8, 23.0, "local", ""))] * 2, spawned
            assert L.table.get("r call") is None and L.table.get("r keeper#2")["done"]
            assert L.table.get("r tally")["attempts"] == 2 and L.table.get("r args") == dict(zip(L.ARGS, args[1:])), L.table.d
            # the count survives a change of keeper, and a refused command is not tried again
            (out / "final.pt").unlink()
            spawned.clear()
            plan[:] = ["stuck", "stuck", None]
            real = L.K.respawn
            t = [0.0]

            def tick():                                                                   # its time is over once the third attempt runs
                t[0] = 1e12 if len(spawned) == 3 else 0.0
                return t[0]
            with mock.patch.object(L.K, "respawn", lambda *a, **k: real(*a, **{**k, "until": 1.0, "clock": tick, "sleep": lambda s: None})):
                assert keeper(*args)["hand_over"] and len(spawned) == 3
            assert L.table.get("r tally") == dict(attempts=5, stuck=2, step=2), L.table.get("r tally")
            plan[:] = ["stuck"]                                                           # the third in a row: the end, with no pause
            r = keeper(*args)
            assert r["attempts"] == 5 and r["stuck"] == 3 and "3 attempts in a row" in r["why"] and len(spawned) == 3, r
            L.table.put("r tally", None)
            plan[:] = [dict(exit=1, why="", step=None, refused="steps=5, not 6")]
            r = keeper(*args)
            assert not r["done"] and "steps=5, not 6" in r["why"] and len(spawned) == 4 and not plan, r
            keeper.spawned.clear()
            spawned.clear()
            plan[:] = ["final"]
            assert keeper(*args)["done"]
            (out / "final.pt").unlink()
            spawned.clear()
            plan[:] = ["final"]
            assert keeper("r", "a/final.pt", 5, "B200", 4, 23.0, "local", "")["done"] and spawned[0][:2] == ("train_b200", "B200:4"), spawned
            # its own 24 hours are nearly over: the next keeper gets the attempt under way
            (out / "final.pt").unlink()
            spawned.clear()
            plan[:] = [None]
            with mock.patch.object(L.K, "respawn", lambda *a, **k: real(*a, **{**k, "until": 1.0, "clock": lambda: 9.0 * len(spawned)})):
                r = keeper(*args)
            assert r["hand_over"] and keeper.spawned == [args] and L.table.get("r call") == "fc-1", (r, keeper.spawned)
            plan[:] = ["final"]
            assert keeper(*args)["done"] and len(spawned) == 1                             # waited for, not started again
            # Modal out of reach for a while, whatever the keeper asks: it goes on as if nothing was
            (out / "final.pt").unlink()
            spawned.clear()
            plan[:] = ["save", "final"]
            L.table.put("r tally", None)
            fails, real_get, real_put, real_reload = [0], L.table.get, L.table.put, L.runs_vol.reload

            def flaky(f):                                                                 # calls 2 to 4 are the lock's, which are made in one go
                def g(*a, **k):
                    fails[0] += 1
                    if fails[0] % 2 and fails[0] != 3:
                        raise ConnectionResetError("no route")
                    return f(*a, **k)
                return g
            with mock.patch.object(L.table, "get", flaky(real_get)), mock.patch.object(L.table, "put", flaky(real_put)), \
                    mock.patch.object(L.runs_vol, "reload", flaky(real_reload)):
                r = keeper(*args)
            assert r["done"] and r["attempts"] == 2 and len(spawned) == 2 and fails[0] > 20, (r, fails)
            # two keepers
            held = L.K.Lock(L.table, "r keeper", "fc-other", beat=30)
            assert held.acquire()
            L.ended = lambda call: False                                                  # what Modal says of a call: tested below
            assert "has it" in keeper(*args)["why"]
            m.Function = types.SimpleNamespace(from_name=lambda app, name: F[name] if app == L.APP else None)
            try:
                L.launch(init="a/final.pt", run_id="r")
                raise AssertionError("a second launch")
            except SystemExit as e:
                assert "has a keeper already (fc-other)" in str(e), e
            # after an app stop: its call has ended, so launch, status and the next keeper do not wait three minutes for it
            held._end.set()
            held._thread.join()
            L.table.put(f"r keeper#{held.n}", dict(held.entry, beat=time.time() - K.SILENT - 1))
            for over in (False, True):
                L.ended = lambda call: over and call == "fc-other"
                lock = L.K.Lock(L.table, "r keeper", None, ended=L.ended)
                assert (lock.holder() is None) is over
                said = io.StringIO()
                L.runs_vol.iterdir = lambda path, recursive: iter(())
                with contextlib.redirect_stdout(said):
                    L.status(run_id="r")
                assert f"({held.call}), " + ("dead" if over else "alive") in said.getvalue(), said.getvalue()
                before, n = copy.deepcopy(L.table.d), len(keeper.spawned)
                try:
                    L.launch(init="a/final.pt", run_id="r", steps=5)
                    assert over and len(keeper.spawned) == n + 1
                except SystemExit as e:
                    assert not over and "has a keeper already" in str(e), e
                keeper.spawned[n:] = []
                L.table.d = before
            assert keeper(*args)["done"] and L.table.get(f"r keeper#{held.n + 1}")["done"]      # it took over, and found final.pt
            for bad in (dict(), dict(init="a", max_attempts=-1), dict(init="a", max_hours=24.0), dict(init="a", max_hours=0.0), dict(init="a", data="x"),
                        *(dict(init="a", extra=x) for x in ("--log-every 5 --stop-at 9", "--stop-at=9", "--stop 9", "--steps 9", "--max-hours 1"))):
                try:
                    L.launch(run_id="r", **bad)
                    raise AssertionError(f"launch took {bad}")
                except SystemExit:
                    pass
            L.halt(run_id="r")
            assert L.table.get("r halt") is True
            (out / "final.pt").unlink()
            spawned.clear()
            assert keeper(*args)["why"] == "stopped on request" and not spawned
            keeper.spawned.clear()
            L.launch(init="a/final.pt", run_id="r", steps=5)
            assert L.table.get("r halt") is False and keeper.spawned == [args], keeper.spawned
            assert L.table.get("r tally") is None                                          # a launch counts from nothing
            for new, said_ in ((dict(steps=6), "--steps was 5, now 6"), (dict(steps=5, gpus=4), "--gpus was 8, now 4"),
                               (dict(steps=5, extra="--seed 1"), "--extra was '', now '--seed 1'"), (dict(steps=5, max_hours=22.0), "--max-hours was 23.0")):
                try:
                    L.launch(init="a/final.pt", run_id="r", **new)
                    raise AssertionError(f"launch took {new}")
                except SystemExit as e:
                    assert said_ in str(e) and "--change" in str(e), e
            assert keeper.spawned == [args] and L.table.get("r args")["steps"] == 5
            # more steps: train.py wants a flag of its own for it, and would say so only after the copy of the data
            before = dict(L.table.d)
            for x in ("", "--seed 1", "--allow-more"):
                try:
                    L.launch(init="a/final.pt", run_id="r", steps=6, change=True, extra=x)
                    raise AssertionError("launch took more steps")
                except SystemExit as e:
                    assert "from 5 to 6" in str(e) and f'--extra="{f"{x} --allow-more-steps".strip()}"' in str(e), e
            assert keeper.spawned == [args] and L.table.d == before                        # nothing written, nothing started
            for i, x in enumerate(L.MORE):
                L.launch(init="a/final.pt", run_id="r", steps=6 + i, change=True, extra=f"--seed 1 {x}")
                assert keeper.spawned[-1][2] == 6 + i and L.table.get("r args")["steps"] == 6 + i
            L.launch(init="a/final.pt", run_id="r", steps=6, change=True)                  # fewer: train.py's to judge
            assert keeper.spawned[-1][2] == 6 and L.table.get("r args")["steps"] == 6
            # the most attempts: by the steps and the hours, or as given; no argument of the run's, so it needs no --change
            for given, want in ((0, 60), (90, 90), (7, 7)):
                L.launch(init="a/final.pt", run_id="r", steps=6, max_attempts=given)
                assert keeper.spawned[-1][-1] == want, keeper.spawned[-1]
            L.launch(init="b", run_id="other", extra="--ckpt-every-min 3")                 # another run has its own
        said = io.StringIO()
        L.runs_vol.iterdir = lambda path, recursive: iter([types.SimpleNamespace(path=path + "/x", size=94e9, mtime=0)])
        with contextlib.redirect_stdout(said):
            L.status(run_id="r")
        assert "asked to stop: no" in said.getvalue() and "94.0 GB" in said.getvalue() and '"steps": 6' in said.getvalue(), said.getvalue()
        # what Modal says of a call
        E = m.exception
        say = lambda x: types.SimpleNamespace(from_id=lambda c: types.SimpleNamespace(get=lambda timeout: (_ for _ in ()).throw(x)))
        named = lambda name, *base: type(name, base or (Exception,), {})
        gone = [named("ServiceError")("unavailable"), named("ConnectionError")("no route"), named("StreamTerminatedError")("reset"), ConnectionResetError("reset"),
                named("RetryTimeoutError", named("TimeoutError"))("tried for long")]
        for x, want in ((TimeoutError(), None), (E.FunctionTimeoutError("24 h"), dict(error="FunctionTimeoutError: 24 h")), *((x, None) for x in gone),
                        (named("RemoteError")("out of memory"), dict(error="RemoteError: out of memory")), (named("InternalFailure")("x"), dict(error="InternalFailure: x")),
                        (named("NotFoundError")("x"), dict(error="NotFoundError: x")), (ValueError("gone"), dict(error="ValueError: gone"))):
            m.FunctionCall = say(x)
            with quiet():
                assert L.wait("fc-1", 0.01) == want, x
        L.ended = ended
        T_ = named("TimeoutError")                                                    # Modal's own, which is not Python's
        for x, over in ((TimeoutError(), False), *((x, False) for x in gone), (named("AuthError")("x"), False), (named("NotFoundError")("x"), False),
                        (ValueError("x"), False), (E.FunctionTimeoutError("24 h"), True), (named("OutputExpiredError", T_)(), True),
                        (named("RemoteError")(""), True), (named("FunctionCallError", named("RemoteError"))("x"), True), (named("InternalFailure")("x"), True)):
            m.FunctionCall = say(x)
            assert L.ended("fc-1") is over, x
        m.FunctionCall = types.SimpleNamespace(from_id=lambda c: types.SimpleNamespace(get=lambda timeout: dict(exit=0)))
        assert L.ended("fc-1") is True


def test_most_attempts():
    """The most attempts by themselves: 60, and for shorter attempts twice what the run needs, so that a run without trouble always gets to its end. The
    keeper goes by launch's number, and by this one without it."""
    with launcher() as (L, m), folder() as tmp:
        assert L.attempts_needed(750_000, 23.0) == 26 and L.most_attempts(750_000, 23.0) == 60 and L.most_attempts(100, 0.5) == 60
        for hours in (23.5, 23.0, 12.0, 9.6, 9.0, 4.0, 1.0, 0.5):
            real = 750_000 * 2.76 / 3600 / max(0.25, hours - 0.75)            # 24 days for 750,000 steps
            assert L.most_attempts(750_000, hours) > 1.5 * real, (hours, real)
        assert L.most_attempts(1_500_000, 23.0) == 104
        L.HOME, seen = str(tmp), []
        (tmp / "r").mkdir()
        L.Pf.LAUNCH_CACHE = str(tmp)
        L.mix_names = lambda cmd: []
        with quiet(), mock.patch.object(L.K, "respawn", lambda *a, most, **k: seen.append(most) or dict(hand_over=False)):
            for x in ((), (7,)):
                L.app.functions["keeper"]("r", "none", 750_000, "H100", 8, 4.0, "local", "", *x)
        assert seen == [L.most_attempts(750_000, 4.0), 7] and seen[0] > 60, seen
        said = io.StringIO()
        m.Function = types.SimpleNamespace(from_name=lambda app, name: L.app.functions[name])
        with contextlib.redirect_stdout(said):
            L.launch(init="none", run_id="new", max_attempts=20)
            assert "at most 20 attempts" in said.getvalue() and "WARNING" in said.getvalue(), said.getvalue()
            L.launch(init="none", run_id="new")
        assert "at most 60 attempts" in said.getvalue() and said.getvalue().count("WARNING") == 1, said.getvalue()


def test_shell_options():
    """A loader option set in the shell alone never stops halt and status: the file imports with it, halt writes its request and status only warns.
    launch stops before it writes or starts anything, and so does every other command whose job reads the loader's options."""
    odd = dict(OPI_V2_AGIBOT_STATIC_WEIGHT="0.25", OPI_V2_NOT_KNOWN="1")
    with mock.patch.dict(os.environ, odd), launcher() as (L, m):                             # set before the import, as modal run has it
        commands, said = L.app.entrypoints, io.StringIO()
        with contextlib.redirect_stdout(said):
            commands["halt"](run_id="r")
            commands["status"](run_id="r")
        assert L.table.get("r halt") is True and "r: asked to stop" in said.getvalue() and "asked to stop: yes" in said.getvalue(), said.getvalue()
        assert said.getvalue().count("WARNING OPI_V2_AGIBOT_STATIC_WEIGHT=0.25, OPI_V2_NOT_KNOWN=1: set in this shell alone") == 1, said.getvalue()
        m.Function = types.SimpleNamespace(from_name=lambda app, name: L.app.functions[name])
        before = copy.deepcopy(L.table.d)

        def refused(f, *a, **kw):
            try:
                f(*a, **kw)
            except SystemExit as e:
                return "OPI_V2_NOT_KNOWN=1: a Modal job would not get this" in str(e)
            except AttributeError:                                                           # the stand-in's functions have no remote(): it got that far
                return False
            return False
        assert refused(commands["launch"], init="none", run_id="r") and L.table.d == before and not L.app.functions["keeper"].spawned
        free = {n for app in (L.Gt.app, L.Pf.app) for n, f in app.entrypoints.items()
                if not refused(f, **{k: "x" for k in ("tag", "name") if k in f.__code__.co_varnames[:f.__code__.co_argcount]})}
        assert free == {"pull", "verify_clean"}, free                                        # neither reads the loader's options
        with quiet(), mock.patch.dict(os.environ, L.Gt.LOADER):
            for k in odd:
                del os.environ[k]
            commands["launch"](init="none", run_id="r")
        assert len(L.app.functions["keeper"].spawned) == 1 and L.table.get("r halt") is False


def test_whole_run():
    """The pieces together, with train.py --smoke for the training, on one process and on two under torch's launcher: an attempt that ends at
    its time limit (exit 0, no final.pt), one that is interrupted like a preempted container, and one that finishes, under one keeper and with
    the lock; final.pt equals that of a run that never stopped, bit for bit."""
    return {f"{gpus} processes": whole_run(gpus) for gpus in (1, 2)}


def whole_run(gpus):
    import torch
    import test_v2 as T2
    ids = (f"keep-run-{gpus}", f"keep-straight-{gpus}")
    T2._fresh(*ids)
    T2.smoke_data.make_root(T2.DATA)
    out, table = T2.OUT / ids[0], Table()
    cmd = lambda rid, *x: [sys.executable, "-u", str(HERE / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--gpus", str(gpus),
                           "--steps", "12", "--val-every", "0", "--log-every", "1", "--run-id", rid, *x]
    results, how = {}, []
    log = lambda n: out.parent / f"{ids[0]}-{n}.log"

    def attempt(n, call):
        lock = K.Lock(table, "keep-run", call, beat=0.5)
        assert lock.acquire(), lock.why
        log(n).unlink(missing_ok=True)
        try:
            sent = []

            def halt():                                      # the interrupt, to this very process, once the second attempt trains
                if n == 2 and not sent and log(n).exists() and re.search(r"^step +5 \|", log(n).read_text(), re.M):
                    sent.append(os.kill(os.getpid(), signal.SIGINT))
                return False
            r = K.run(cmd(ids[0], *(["--stop-at", "3"] if n == 1 else [])), T2.ENV, T2.V.REPO, log(n), lock, halt=halt, poll=0.02)
        finally:
            lock.release()
        how.append(dict(r, saved=K.saved(out), final=K.finished(out, 12)))
        return r

    def start():
        call = f"fc-{len(results) + 1}"
        results[call] = attempt(len(results) + 1, call)
        return call
    said = io.StringIO()
    with contextlib.redirect_stdout(said), mock.patch.object(K, "BEAT", 0.02):
        got = K.respawn(start, results.get, lambda: K.finished(out, 12), lambda: K.saved(out))
    try:
        assert got["done"] and got["attempts"] == 3, (got, how, said.getvalue()[-3000:])
        assert [h["exit"] for h in how] == [0, int(gpus > 1), 0] and [h["final"] for h in how] == [False, False, True], how
        assert how[0]["step"] == 3 and how[1]["why"] == "signal 2" and 5 <= how[1]["step"] < 12 and how[2]["step"] == 12, how
        assert [h["saved"] for h in how] == [h["step"] for h in how] and table.get("keep-run#3")["done"], how      # ckpt/step.json
        T2.run(cmd(ids[1])[3:])
        a, b = (torch.load(T2.OUT / r / "final.pt", map_location="cpu", weights_only=False) for r in ids)
        assert all(torch.equal(a["model"][k], b["model"][k]) for k in b["model"]) and all(torch.equal(a["ema"][k], b["ema"][k]) for k in b["ema"])
    finally:
        for n in (1, 2, 3):
            log(n).unlink(missing_ok=True)
    return [(h["exit"], h["why"], h["step"]) for h in how]


def test_launch_flags_stop_and_resume():
    """The launch's own flags and its hourly save, with the v2 loader on 2 processes. An attempt whose time is over long before the hour saves at the end
    of its step, exits with 0 and leaves no final.pt; one that gets a halt's SIGTERM while it trains saves too. The next attempt goes on from there to the
    weights of a run that never stopped, bit for bit."""
    import torch
    import test_v2 as T2
    ids = ("keep-budget", "keep-halt", "keep-flags-straight")
    T2._fresh(*ids)
    T2.smoke_data.make_v2_root(T2.DATA)
    with launcher() as (L, _):
        f = _flags(L.train_cmd("x", "none", 8, 2, 1.0)[2:])
        ours = [w for w in (*L.LEARN, *L.REASON_DENOM, *L.FASTER, *L.AHEAD, L.KEEP_EXPERT, "--parallel-val") if w.startswith("--")]
    base = ["--steps", "8", "--val-every", "2", "--batch", "16", "--micro-batch", "8", "--text-batch", "4", "--text-micro-batch", "2", "--workers", "1", "--log-every", "1",
            "--quality-start", "8", *(w for k in (*ours, "--ckpt-every-min", "--keep-ckpts", "--wrist") for w in (k, f[k]) if w),
            "--lm-checkpoint-skip", "2"]                                      # the small model has 3 layers
    final = lambda rid: torch.load(T2.OUT / rid / "final.pt", map_location="cpu", weights_only=False)
    T2._v2_loader_run(base, ids[2], gpus=2)
    want, out = final(ids[2]), T2.OUT / ids[0]

    def goes_on(rid, at):
        out = T2.OUT / rid
        assert K.saved(out) == at and not (out / "final.pt").exists() and (out / "ckpt" / "sharded" / "meta.pt").exists(), (rid, at, K.saved(out))
        said = T2._v2_loader_run([*base, "--max-hours", "1"], rid, gpus=2)
        assert f"resumed from step {at}" in said and K.saved(out) == 8 and K.finished(out, 8), said[-3000:]
        got = final(rid)
        assert all(torch.equal(got[p][k], want[p][k]) for p in ("model", "ema") for k in want[p]), rid
    said = T2._v2_loader_run([*base, "--max-hours", "0.00001"], ids[0], gpus=2)
    assert "stopping at step 1 (time budget)" in said, said[-3000:]
    for line in ("device prefetch: a thread", "encodes their video targets", "each GPU measures its share", "two backward passes", "4 noise draws a sample"):
        assert line in said, (line, said[-3000:])
    goes_on(ids[0], 1)
    seen = []
    with mock.patch.object(T2.subprocess, "run", lambda cmd, **kw: seen.append((cmd, kw["env"])) or types.SimpleNamespace(returncode=0, stdout="")):
        T2._v2_loader_run(base, ids[1], gpus=2)                               # the command alone, for K.run
    with folder() as tmp, quiet(), mock.patch.object(K, "BEAT", 0.05):
        log = tmp / "log"
        r = K.run([seen[0][0][0], "-u", *seen[0][0][1:]], seen[0][1], T2.V.REPO, log, poll=0.02,
                  halt=lambda: log.exists() and re.search(r"^step +3 \|", log.read_text(), re.M))
        text = log.read_text()
    assert r["why"] == "asked to stop" and 3 <= r["step"] < 8 and f"stopping at step {r['step']} (signal 15)" in text, (r, text[-3000:])
    goes_on(ids[1], r["step"])
    return dict(halted_at=r["step"])


def test_failure_after_the_last_step():
    """The real train.py under the real keeper, when every step is trained and final.pt cannot be written: each attempt resumes at the last step, trains
    nothing, saves that step again and fails. The keeper gives up after three of those. A resume that train.py refuses ends it at once."""
    import test_v2 as T2
    rid, n, results = "keep-no-final", [0], {}
    T2._fresh(rid)
    T2.smoke_data.make_root(T2.DATA)
    out = T2.OUT / rid
    code = ("import sys\nsys.path.insert(0, sys.argv[1])\nimport train as T\nreal = T.save_checkpoint\n"
            "def save(path, x):\n    if path.name == 'final.pt':\n        raise OSError(28, 'No space left on device')\n    return real(path, x)\n"
            "T.save_checkpoint = save\nT.main(sys.argv[2:])\n")
    with folder() as tmp, quiet(), mock.patch.object(K, "BEAT", 0.05):
        (tmp / "go.py").write_text(code)
        steps = [4]

        def start():
            n[0] += 1
            results[f"fc-{n[0]}"] = K.run([sys.executable, "-u", tmp / "go.py", HERE, "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--steps", steps[0],
                                           "--val-every", "0", "--log-every", "1", "--run-id", rid], T2.ENV, T2.V.REPO, tmp / "log", poll=0.02)
            return f"fc-{n[0]}"
        go_ = lambda: K.respawn(start, results.get, lambda: K.finished(out, steps[0]), lambda: K.saved(out), pause=0.0)
        got = go_()
        log = (tmp / "log").read_text()
        assert not got["done"] and got["attempts"] == 4 and got["step"] == 4 and "No space left" in log, (got, log[-3000:])
        assert [(r["exit"], r["step"]) for r in results.values()] == [(1, 4), (1, None), (1, None), (1, None)], results
        steps[0] = 6
        got = go_()
        assert not got["done"] and got["attempts"] == 1 and "steps=4, not 6" in got["why"] and results["fc-5"]["exit"] == 78, (got, results["fc-5"])


# The tests that import test_v2 come last: it sets a loader option for the made-up stores, with which launch refuses to start.
TESTS = [test_lock, test_lock_two_writers, test_lock_lost_answer, test_lock_stale, test_lock_same_call, test_lock_ended_call, test_signals_forwarded, test_run, test_saved,
         test_respawn, test_respawn_rollback, test_respawn_network, test_respawn_takes_over, test_dead_holder, test_copy_local, test_copy_pack, test_plant_times, test_read_packs, test_launcher_settings,
         test_launch_command, test_extra_clashes, test_attempt, test_keeper, test_most_attempts, test_shell_options, test_mix_cache_name_kept, test_mix_names, test_failure_after_the_last_step, test_launch_flags_stop_and_resume, test_whole_run]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-k", default=None, help="only tests whose name contains this")
    args = ap.parse_args()
    ok = True
    for t in [t for t in TESTS if args.k is None or args.k in t.__name__]:
        t0 = time.time()
        try:
            res = dict(pass_=True, seconds=round(time.time() - t0, 1), **(t() or {}))
            res["seconds"] = round(time.time() - t0, 1)
        except Exception as e:                             # noqa: BLE001
            ok, res = False, dict(pass_=False, error=repr(e)[:1500], at=traceback.format_exc()[-900:])
        print(t.__name__, json.dumps(res, default=str), flush=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
