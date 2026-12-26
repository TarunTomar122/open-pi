"""What keeps one long run going over many Modal containers (v2_train.py): one writer at a time for its folder, the stop signals passed
on to the training, and attempt after attempt until final.pt is there. Only the standard library, and nothing of Modal's: the shared
table, the volume and the calls are handed in, so test_v2_train_modal.py runs all of it on a laptop without an account."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BEAT = 20.0         # seconds between two signs of life of a lock's holder
STALE = 180.0       # a holder without one for this long is dead: nine missed beats, and more than Modal's 30 s after an interrupt
GRACE = 900.0       # from the stop signal to the kill: torchrun's own 600 s for the save (multigpu.relaunch), then its clean-up
QUIET = 45 * 60.0   # a training without a line for this long hangs: the longest silence is a fixed validation of about 10 minutes
STEP = re.compile(r"^step +(\d+) \|")         # train.py's log line
MARK = "OPI_RUN_MARK"


def say(*x):
    print(time.strftime("%H:%M:%S"), "keep:", *x, flush=True)


# ---------- one writer ----------
class Lock:
    """The right to write a run's folder. Every holder has an entry of its own in `table` (a modal.Dict), "<name>#<n>", with n one above
    the last holder's, and the highest n counts. It is written with skip_if_exists, so of two that start in the same second one gets the
    number and the other is refused. The holder renews `beat` from a daemon thread. The lock is free when nobody ever had it, when its
    holder let go (done), or when the last beat is older than `stale`. The clocks are those of Modal's machines, which agree to far less."""

    def __init__(self, table, name: str, call: str | None, beat=BEAT, stale=STALE, clock=time.time, sleep=time.sleep):
        self.table, self.name, self.call, self.beat, self.stale, self.clock, self.sleep = table, name, call, beat, stale, clock, sleep
        self.id, self.n, self.why = uuid.uuid4().hex, None, ""
        self.lost = threading.Event()              # another holder has a higher number: this one must not write any more
        self._end, self._thread = threading.Event(), None

    def numbers(self) -> list[int]:
        return sorted(int(k.rsplit("#", 1)[1]) for k in list(self.table.keys()) if isinstance(k, str) and k.startswith(self.name + "#"))

    def last(self) -> tuple[int, dict | None]:
        n = max(self.numbers(), default=0)
        return n, self.table.get(f"{self.name}#{n}") if n else None

    def alive(self, e: dict | None) -> bool:
        return e is not None and not e["done"] and self.clock() - e["beat"] < self.stale

    def acquire(self) -> bool:
        """True with the lock. False, and `why`, when a live holder has it. A live holder with this very call id is the container that
        Modal interrupted before it started the call again here: it is waited for, which takes `stale` seconds at most."""
        while True:
            n, e = self.last()
            if not self.alive(e):
                break
            if not self.call or e["call"] != self.call:
                self.why = f"{self.name}: attempt {n} ({e['call']}) has it, last sign of life {self.clock() - e['beat']:.0f} s ago"
                return False
            say(f"{self.name}: attempt {n} of this same call was interrupted; waiting until it is surely gone")
            self.sleep(self.beat)
        if e is not None:
            say(f"{self.name}: attempt {n} " + ("let go" if e["done"] else f"is dead (no sign of life for {self.clock() - e['beat']:.0f} s); taking over"))
        self.n, now = n + 1, self.clock()
        self.entry = dict(call=self.call, id=self.id, began=now, beat=now, done=False)
        key = f"{self.name}#{self.n}"
        if not self.table.put(key, self.entry, skip_if_exists=True) or (self.table.get(key) or {}).get("id") != self.id:
            self.why = f"{self.name}: another attempt took number {self.n} at the same moment"
            self.n = None
            return False
        for m in self.numbers():
            if m < self.n:
                self.table.pop(key.rsplit("#", 1)[0] + f"#{m}", None)
        self._thread = threading.Thread(target=self._beat, daemon=True, name="heartbeat")
        self._thread.start()
        return True

    def _beat(self):
        while not self._end.wait(self.beat):
            try:
                if max(self.numbers(), default=0) > self.n:
                    say(f"{self.name}: a later attempt holds the lock")
                    return self.lost.set()
                self.entry = dict(self.entry, beat=self.clock())
                self.table.put(f"{self.name}#{self.n}", self.entry)
            except Exception as x:                 # noqa: BLE001 (a network fault: the next beat tries again)
                say(f"{self.name}: no heartbeat this time: {type(x).__name__}: {x}")

    def release(self):
        """Let go, so that the next attempt does not have to wait. After it the folder must not be written."""
        if self.n is None:
            return
        self._end.set()
        self._thread.join(60)
        if not self.lost.is_set():
            self.table.put(f"{self.name}#{self.n}", dict(self.entry, beat=self.clock(), done=True))
        self.n = None


# ---------- the training process ----------
def sweep(mark: str):
    """Ends every process that carries this mark in its environment (Linux). torchrun's workers have sessions of their own, so a killed
    torchrun leaves them writing, and helpers of the compiler hold the output open."""
    for d in Path("/proc").iterdir() if Path("/proc").is_dir() else ():
        try:
            if d.name.isdigit() and int(d.name) != os.getpid() and f"{MARK}={mark}".encode() in (d / "environ").read_bytes():
                os.kill(int(d.name), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def run(cmd, env=None, cwd=None, log: Path | None = None, lock: Lock | None = None, halt=lambda: False, every=lambda: None, every_s=300.0,
        grace=GRACE, quiet=QUIET, poll=0.5) -> dict:
    """cmd (train.py, which becomes torchrun) to its end, its lines to the screen and `log`. SIGINT (Modal's interrupt) and SIGTERM to this
    process reach it as one SIGTERM, on which the training ends its step and saves (torchrun then exits with 1). So do halt() (asked every BEAT seconds) and
    a silence of `quiet` seconds; `grace` seconds later it is killed. A lost lock kills it at once: a save would go over another
    attempt's. every(): called every every_s seconds, for the volume's commit; an error there never stops the training.
    Returns dict(exit, why, step), why = what stopped it from outside or ""."""
    s, mark = dict(p=None, why="", at=0.0, last=time.time(), step=None), uuid.uuid4().hex

    def stop(why):
        """The first reason counts. One signal only: torchrun, told twice, leaves its wait for the save."""
        if s["why"]:
            return
        s.update(why=why, at=time.time())
        if s["p"] is not None:
            s["p"].send_signal(signal.SIGTERM)     # nothing if it has ended
        os.write(1, f"keep: {why}: SIGTERM to the training, which saves and ends\n".encode())      # not print: this runs in a signal handler

    def read(p):
        f = open(log, "a", errors="replace") if log else None
        for line in p.stdout:
            s["last"] = time.time()
            print(line, end="", flush=True)
            m = STEP.match(line)
            s["step"] = int(m[1]) if m else s["step"]
            if f:
                f.write(line)
                f.flush()
        if f:
            f.close()

    def timer():
        while not done.wait(every_s):
            try:
                every()
            except Exception as x:                 # noqa: BLE001
                say(f"the volume was not committed this time: {type(x).__name__}: {x}")
    done, was = threading.Event(), {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):      # before the start, so that no signal falls between the two
            was[sig] = signal.signal(sig, lambda n, _: stop(f"signal {n}"))
    else:
        say("WARNING not in the main thread: a stop signal does not reach the training")
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
    try:
        p = s["p"] = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env={**(os.environ if env is None else env), MARK: mark}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      errors="replace", bufsize=1, start_new_session=True)
        if s["why"]:
            p.send_signal(signal.SIGTERM)
        reader = threading.Thread(target=read, args=(p,), daemon=True)
        reader.start()
        threading.Thread(target=timer, daemon=True).start()
        asked = time.time()
        while p.poll() is None:
            now = time.time()
            if lock is not None and lock.lost.is_set():
                s["why"] = s["why"] or "the lock was lost"
                say("the lock was lost: the training is killed without a save")
                p.kill()
            elif s["why"] and now - s["at"] > grace:
                say(f"still there {grace:.0f} s after the signal: killed")
                p.kill()
            elif not s["why"] and now - s["last"] > quiet:
                stop(f"no output for {quiet / 60:.0f} minutes")
            elif not s["why"] and now - asked > BEAT:
                asked = now
                try:
                    if halt():
                        stop("asked to stop")
                except Exception as x:             # noqa: BLE001
                    say(f"could not ask for a stop: {type(x).__name__}: {x}")
            try:
                p.wait(poll)
            except subprocess.TimeoutExpired:
                pass
        sweep(mark)
        reader.join(20)
        return dict(exit=p.returncode, why=s["why"], step=s["step"])
    except BaseException as x:                     # the call was cancelled: the same end, then on with the error
        stop(type(x).__name__)
        try:
            s["p"].wait(grace)
        except (AttributeError, subprocess.TimeoutExpired):
            pass
        raise
    finally:
        done.set()
        if s["p"] is not None:                     # what it left behind
            try:
                os.killpg(s["p"].pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            sweep(mark)
        for sig, h in was.items():
            signal.signal(sig, h)


# ---------- attempt after attempt ----------
def finished(out: Path, steps: int) -> bool:
    """final.pt is there, and not a shorter run's (results.json has its step)."""
    if not (out / "final.pt").exists():
        return False
    r = out / "results.json"
    return not r.exists() or json.loads(r.read_text())["step"] >= steps


def saved(out: Path):
    """The last checkpoint, as something to compare: it changes with every save. None without one."""
    for f in (out / "ckpt" / "sharded" / "meta.pt", out / "ckpt" / "latest.pt"):
        if f.exists():
            return f.stat().st_mtime_ns, f.stat().st_size
    return None


def respawn(start, wait, is_finished, last_save, call=None, note=lambda call: None, halt=lambda: False, tries=3, until=float("inf"),
            clock=time.time, sleep=time.sleep, pause=60.0) -> dict:
    """Attempts, one after another, until is_finished(). How an attempt ended does not matter: it exits with 0 at its time limit too.
    start() -> a call's id; wait(id) -> what the attempt gave back, dict(error=...) if it failed, None while it runs. An attempt that was
    refused gives the id of the one that runs (holder), which is waited for instead. call: one already under way. note(id): told of every
    start and end, for a keeper that has to take over. halt(): the user wants it to end.
    `tries` attempts in a row without a new checkpoint end it: an error that comes back would burn GPU hours for ever.
    until: the clock's time at which this keeper has to hand over. Returns dict(done, why, attempts, hand_over)."""
    n = stuck = 0
    before = last_save()
    while not is_finished():
        if call is None:
            if halt():
                return dict(done=False, why="stopped on request", attempts=n, hand_over=False)
            before, call, n = last_save(), start(), n + 1
            note(call)
            say(f"attempt {n} started")
        while (r := wait(call)) is None:
            if clock() > until:
                return dict(done=False, why="the keeper's own time is over", attempts=n, hand_over=True)
        say(f"attempt ended: {json.dumps(r, default=str)}")
        call = r.get("holder")
        note(call)
        if call:
            continue
        if is_finished():
            break
        stuck = 0 if last_save() != before else stuck + 1
        if stuck >= tries:
            return dict(done=False, why=f"{stuck} attempts in a row without a new checkpoint; the last one: {json.dumps(r, default=str)}",
                        attempts=n, hand_over=False)
        if stuck:
            sleep(pause)
    return dict(done=True, why="final.pt is there", attempts=n, hand_over=False)


# ---------- the data ----------
def files_of(folder: Path) -> list[tuple[Path, int]]:
    out = []
    for d, _, names in os.walk(folder, followlinks=True):
        out += [(p, p.stat().st_size) for p in (Path(d) / n for n in names)]
    return out


def copy_local(links: list[Path], root: Path, disk: Path, threads=64) -> int:
    """The folders behind these links (all under root) copied to `disk`, and the links turned to the copies. The files keep their times,
    which are part of the mix cache's name. A size that differs, or a full disk, is an error. Returns the bytes."""
    t0, jobs = time.time(), []
    for at in links:
        src = Path(os.path.realpath(at))
        jobs += [(p, disk / at.relative_to(root) / p.relative_to(src), size) for p, size in files_of(src)]
    total = sum(j[2] for j in jobs)
    disk.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(disk).free
    if total * 1.02 > free:
        raise RuntimeError(f"the data is {total / 1e9:,.0f} GB and the local disk has {free / 1e9:,.0f} GB free")
    say(f"copying {len(jobs):,} files, {total / 1e9:,.1f} GB, to the local disk")
    for d in {j[1].parent for j in jobs}:
        d.mkdir(parents=True, exist_ok=True)

    def one(j):
        src, dst, size = j
        shutil.copy2(src, dst)
        if dst.stat().st_size != size:
            raise RuntimeError(f"{dst}: {dst.stat().st_size} bytes copied of {size}")
    with ThreadPoolExecutor(threads) as pool:      # the big ones first, so that no thread is left with one at the end
        for _ in pool.map(one, sorted(jobs, key=lambda j: -j[2])):
            pass
    for at in links:
        at.unlink()
        at.symlink_to(disk / at.relative_to(root))
    s = max(time.time() - t0, 1e-3)
    say(f"copied in {s / 60:.1f} minutes, {total / 1e9 / s:.2f} GB/s")
    return total
