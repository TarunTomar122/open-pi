"""Open file handles, kept to a few per store. Every reader of tar shards keeps the files it has opened, per process;
the v2 stores have thousands of shards, and a DataLoader worker that opened them all would pass the machine's limit
(often 1,024 open files per process)."""
from __future__ import annotations

import os

MAX_FDS = 128          # open files per store and process


def lru_open(fds: dict, key, path, limit: int = MAX_FDS) -> int:
    """The read handle of `path`, from fds (a plain dict of this process, the least recently used first), opened if it
    is not there; the least recently used one is closed when there would be more than `limit`. Not for threads that
    share fds: a handle can be closed while another thread reads from it."""
    fd = fds.pop(key, None)
    if fd is None:
        while len(fds) >= limit:
            os.close(fds.pop(next(iter(fds))))
        fd = os.open(path, os.O_RDONLY)
    fds[key] = fd
    return fd


def raise_nofile(want: int = 65_536, need: int = 8_192) -> str:
    """Raise this process's soft limit on open files to `want` (or the hard limit, if that is lower); processes started
    after it inherit it. Returns a line for the log, a WARNING if fewer than `need` are allowed."""
    try:
        import resource
    except ImportError:                      # not on Windows
        return "open files: no limit to read on this system"
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    inf = resource.RLIM_INFINITY
    if soft != inf and soft < want:
        for n in (want if hard == inf else min(want, hard), 10_240):          # macOS refuses more than OPEN_MAX
            if n > soft:
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (n, hard))
                    break
                except (ValueError, OSError):
                    continue
    now = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    line = f"open files: at most {'unlimited' if now == inf else f'{now:,}'} per process" + (f" (was {soft:,})" if now != soft else "")
    if now != inf and now < need:
        line += f"\nWARNING the limit of open files is under {need:,}: raise it (ulimit -n) or a data worker may run out"
    return line
