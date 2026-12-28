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
SILENT = 45.0       # ... and one whose call has ended, as Modal says, is dead after this long: two missed beats. Not sooner: a cancelled call has
                    # ended for Modal while its container still saves (run), and that one beats on
SAVE = 1500         # what torchrun leaves its processes after the signal (TORCH_ELASTIC_SHUTDOWN_TIMEOUT; multigpu.relaunch's 600 s are not enough here):
                    # every 25,000 steps two validations together take about 14.5 minutes, and the save comes after them
GRACE = SAVE + 300.0          # from the signal to the kill: that, then torchrun's own clean-up
QUIET = 45 * 60.0   # a training without a line for this long hangs: the longest silence is a fixed validation of about 10 minutes
TRIES = 3           # attempts in a row without a new step in the checkpoint that end the run: an error that comes back
MOST = 60           # attempts in all, whatever they gave: 750,000 steps take about 26 of 23 hours (v2_train.most_attempts allows more of shorter ones)
STEP = re.compile(r"^step +(\d+) \|")         # train.py's log line
REFUSED = re.compile(r"^(?:REFUSED|\S+\.py: error): (.*)")       # a check of train.py's before its first step (train.refusals), or argparse
MARK = "OPI_RUN_MARK"


def say(*x):
    print(time.strftime("%H:%M:%S"), "keep:", *x, flush=True)


# Errors of the way to Modal, not of what was asked. By name: Modal has a ConnectionError of its own, and lets grpclib's errors through (read in
# modal 1.7.0). An attempt that Modal lost is none of them, but a RemoteError or an InternalFailure.
AWAY = {"ConnectionError", "ServiceError", "InternalError", "ResourceExhaustedError", "StreamTerminatedError", "RetryTimeoutError"}


def away(x: BaseException) -> bool:
    return bool(AWAY & {c.__name__ for c in type(x).__mro__})


def nap(seconds: float):
    time.sleep(seconds)


def patient(f, *a, until=float("inf"), clock=time.time, sleep=nap, pause=30.0):
    """f(*a), asked again while Modal or its volume cannot be reached, up to the clock's time `until`. Only for what may be done twice. Any other
    error goes through."""
    while True:
        try:
            return f(*a)
        except Exception as x:                     # noqa: BLE001
            if not (away(x) or isinstance(x, OSError)) or clock() > until:
                raise
            say(f"Modal cannot be reached, asking again in {pause:.0f} s: {type(x).__name__}: {x}")
            sleep(pause)


def wanted(halt) -> bool:
    """Whether the user asked for a stop. A question that cannot be asked now is no."""
    try:
        return bool(halt())
    except Exception as x:                         # noqa: BLE001 (a network fault: it is asked again)
        say(f"could not ask for a stop: {type(x).__name__}: {x}")
        return False


# ---------- one writer ----------
class Lock:
    """The right to write a run's folder. Every holder has an entry of its own in `table` (a modal.Dict), "<name>#<n>", with n one above
    the last holder's, and the highest n counts. It is written with skip_if_exists, so of two that start in the same second one gets the
    number and the other is refused; the entry itself says which, since put's own answer can get lost on the way. The holder renews `beat` from a daemon thread. The lock is free when nobody ever had it, when its
    holder let go (done), or when the last beat is older than `stale`. `ended`(call) asks Modal whether a call is over (finished, failed or
    cancelled): then `silent` seconds without a beat are enough, so that nobody waits three minutes after `modal app stop`. It must say no when
    it cannot tell, and then the time alone decides. The clocks are those of Modal's machines, which agree to far less."""

    def __init__(self, table, name: str, call: str | None, beat=BEAT, stale=STALE, clock=time.time, sleep=time.sleep, ended=lambda call: False,
                 silent=SILENT):
        self.table, self.name, self.call, self.beat, self.stale, self.clock, self.sleep = table, name, call, beat, stale, clock, sleep
        self.ended, self.silent = ended, silent
        self.id, self.n, self.why = uuid.uuid4().hex, None, ""
        self.lost = threading.Event()              # another holder has a higher number: this one must not write any more
        self._end, self._thread = threading.Event(), None

    def numbers(self) -> list[int]:
        return sorted(int(k.rsplit("#", 1)[1]) for k in list(self.table.keys()) if isinstance(k, str) and k.startswith(self.name + "#"))

    def last(self) -> tuple[int, dict | None]:
        n = max(self.numbers(), default=0)
        return n, self.table.get(f"{self.name}#{n}") if n else None

    def alive(self, e: dict | None) -> bool:
        if e is None or e["done"] or (age := self.clock() - e["beat"]) >= self.stale:
            return False
        if age < self.silent or not e["call"] or e["call"] == self.call:      # this very call runs: here
            return True
        try:
            return not self.ended(e["call"])
        except Exception as x:                     # noqa: BLE001 (not known: the time decides)
            say(f"{self.name}: could not ask about {e['call']}: {type(x).__name__}: {x}")
            return True

    def holder(self) -> str | None:
        """The call that has it now ("" for one without an id); None when it is free, or its holder dead."""
        e = self.last()[1]
        return (e["call"] or "") if self.alive(e) else None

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
        self.table.put(key, self.entry, skip_if_exists=True)
        if (self.table.get(key) or {}).get("id") != self.id:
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
    process reach it as one SIGTERM, on which the training ends its step and saves (torchrun then exits with 1). So do halt() (asked every
    BEAT seconds) and a silence of `quiet` seconds; `grace` seconds later it is killed. A lost lock kills it at once: a save would go over
    another attempt's. every(): called every every_s seconds, for the volume's commit; an error there never stops the training.
    Returns dict(exit, why, step), why = what stopped it from outside or "", and refused = train.py's reason when a check of its own
    stopped it before its first step: the same command would end there again."""
    s, mark = dict(p=None, why="", at=0.0, last=time.time(), step=None, no=""), uuid.uuid4().hex

    def stop(why):
        """The first reason counts, and one signal is enough."""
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
            m = REFUSED.match(line)
            s["no"] = s["no"] or (m[1] if m else "")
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
                if wanted(halt):
                    stop("asked to stop")
            try:
                p.wait(poll)
            except subprocess.TimeoutExpired:
                pass
        sweep(mark)
        reader.join(20)
        r = dict(exit=p.returncode, why=s["why"], step=s["step"])
        return dict(r, refused=s["no"]) if s["no"] and p.returncode and not s["why"] and s["step"] is None else r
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
    return not r.exists() or step_in(r) >= steps


def step_in(f: Path) -> int:
    """The step in a small file of train.py's; 0 when it cannot be understood, half written for example."""
    try:
        return int(json.loads(f.read_text())["step"])
    except (ValueError, KeyError, TypeError):
        return 0


def saved(out: Path) -> int:
    """The step of the last checkpoint, from the file that train.py writes after every save; -1 without a checkpoint. Not the checkpoint's time
    or size: every run saves its last step once more when it ends, also one that had no step left to train."""
    f = out / "ckpt" / "step.json"
    if f.exists():
        return step_in(f)
    return 0 if any((out / "ckpt" / x).exists() for x in ("sharded/meta.pt", "latest.pt")) else -1


def respawn(start, wait, is_finished, last_step, call=None, note=lambda call: None, halt=lambda: False, holder=lambda: None, tally=None,
            keep=lambda tally: None, tries=TRIES, most=MOST, until=float("inf"), clock=time.time, sleep=nap, pause=60.0) -> dict:
    """Attempts, one after another, until is_finished(). How an attempt ended does not matter, since it exits with 0 at its time limit too,
    but for one that a check of train.py's stopped before its first step (refused): that ends it at once.
    start() -> a call's id; wait(id) -> what the attempt gave back, dict(error=...) if it failed, None while it runs. call: one already under
    way. note(id): told of every start and end, for a keeper that has to take over. halt(): the user wants it to end.
    holder(): the call that has the run's lock now, None when it is free. Nothing starts before it is: a container that died without letting go
    looks alive for STALE seconds more (SILENT, once Modal says that its call has ended), and waiting here costs next to nothing. A call that this keeper does not know is waited for instead. An
    attempt that found the lock taken all the same (busy) says who has it; it counts as a start, not as a failure.
    tally: dict(attempts, stuck, step) of the keepers before this one, and keep(tally) is told of every change. `tries` attempts in a row
    that did not bring the checkpoint to a higher step end it, and so do `most` attempts in all. A lower step means that somebody put an older
    checkpoint back: it is counted from there, and that attempt neither way.
    until: the clock's time at which this keeper has to hand over. While Modal cannot be reached, it asks again, for 20 minutes more at the most.
    Returns dict(done, why, hand_over) and the tally."""
    ask = lambda f, *a: patient(f, *a, until=until + 1200, clock=clock, sleep=sleep)
    # step: the checkpoint's at the end of the last attempt, not now, so that one under way gets the credit for what it has saved already
    t, ended, last = dict(tally or dict(attempts=0, stuck=0, step=ask(last_step))), set(), "before this keeper's time"
    end = lambda why, done=False, hand_over=False: dict(done=done, why=why, hand_over=hand_over, **t)
    while not ask(is_finished):
        if call is None:
            if wanted(halt):
                return end("stopped on request")
            if t["stuck"] >= tries:
                return end(f"{t['stuck']} attempts in a row without a new step in the checkpoint (it is at {t['step']}); the last one: {last}")
            if t["attempts"] >= most:
                return end(f"{t['attempts']} attempts, the most there may be; the checkpoint is at step {t['step']}; the last one: {last}")
            if clock() > until:
                return end("the keeper's own time is over", hand_over=True)
            has = ask(holder)
            if has is None:
                t["attempts"] += 1
                ask(keep, dict(t))                 # before the start: one that is not counted could go on for ever
                try:
                    call = start()
                except Exception as x:             # noqa: BLE001
                    if not (away(x) or isinstance(x, OSError)):
                        raise
                    # not simply asked again: it may have started all the same, and then the loop finds it by its lock
                    say(f"attempt {t['attempts']} was not started, or Modal's answer got lost: {type(x).__name__}: {x}")
                    sleep(pause)
                    continue
                say(f"attempt {t['attempts']} of at most {most} started: {call}")
            elif has and has not in ended:
                call = has
                say(f"{call} has the lock: waiting for it")
            else:
                sleep(BEAT)                        # the last one, which died, or one without an id
                continue
            ask(note, call)
        while (r := wait(call)) is None:
            if clock() > until:
                return end("the keeper's own time is over", hand_over=True)
        last = json.dumps(r, default=str)
        say(f"attempt ended: {last}")
        ended.add(call)
        if "busy" in r:
            call = r.get("holder") if r.get("holder") not in ended else None
            ask(note, call)
            if call is None:
                sleep(BEAT)
            continue
        call = None
        ask(note, None)
        if r.get("refused"):
            return end(f"train.py refuses this command, and would again: {r['refused']}")
        step = ask(last_step)
        t.update(step=step, stuck=0 if step > t["step"] else t["stuck"] + (step == t["step"]))
        ask(keep, dict(t))
        if 0 < t["stuck"] < tries and not ask(is_finished):
            sleep(pause)
    return end("final.pt is there", done=True)


# ---------- the data ----------
def files_of(folder: Path) -> list[tuple[Path, int]]:
    out = []
    for d, _, names in os.walk(folder, followlinks=True):
        out += [(p, p.stat().st_size) for p in (Path(d) / n for n in names)]
    return out


class Halted(Exception):
    """The user asked for a stop before the training had begun."""


def pack_files(folder: Path) -> list[Path]:
    return [p for p in sorted(Path(folder).glob("part-*/*")) if p.is_file()]


def pack_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in pack_files(folder))


def copy_pack(src: Path, dst: Path, threads: int = 96, block: int = 1 << 25):
    """The read packs of v2_stage_reads.py (part-*/), a few big files, copied in blocks by many threads."""
    jobs = []
    for p in pack_files(src):
        q, size = Path(dst) / p.relative_to(src), p.stat().st_size
        q.parent.mkdir(parents=True, exist_ok=True)
        with open(q, "wb") as g:
            g.truncate(size)
        jobs += [(p, q, at, min(block, size - at)) for at in range(0, size, block)]

    def one(j):
        p, q, at, n = j
        a, b = os.open(p, os.O_RDONLY), os.open(q, os.O_WRONLY)
        try:
            data = os.pread(a, n, at)
            if len(data) != n or os.pwrite(b, data, at) != n:
                raise RuntimeError(f"{p}: a short read or write at byte {at:,}")
        finally:
            os.close(a)
            os.close(b)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, jobs))


def copy_local(links: list[Path], root: Path, disk: Path, threads=64, halt=lambda: False) -> int:
    """The folders behind these links (all under root) copied to `disk`, and the links turned to the copies. The files keep their times,
    which are part of the mix cache's name. A size that differs, or a full disk, is an error. halt() is asked every BEAT seconds: after a yes, as
    after an error, only the files under way are finished (Halted). Returns the bytes."""
    t0, jobs, no_more, asked = time.time(), [], threading.Event(), threading.Event()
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
        if no_more.is_set():
            return
        src, dst, size = j
        shutil.copy2(src, dst)
        if dst.stat().st_size != size:
            raise RuntimeError(f"{dst}: {dst.stat().st_size} bytes copied of {size}")

    def listen():
        while not no_more.wait(BEAT):
            if wanted(halt):
                asked.set()
                no_more.set()
    threading.Thread(target=listen, daemon=True).start()
    with ThreadPoolExecutor(threads) as pool:      # the big ones first, so that no thread is left with one at the end
        try:
            for _ in pool.map(one, sorted(jobs, key=lambda j: -j[2])):
                pass
        finally:
            no_more.set()
    if asked.is_set():
        raise Halted("asked to stop during the copy")
    for at in links:
        at.unlink()
        at.symlink_to(disk / at.relative_to(root))
    s = max(time.time() - t0, 1e-3)
    say(f"copied in {s / 60:.1f} minutes, {total / 1e9 / s:.2f} GB/s")
    return total
