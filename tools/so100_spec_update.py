#!/usr/bin/env python3
"""Write docs/so100-spec-metrics.json, the numbers of the live block on run.html (the SO-100 and SO-101 run).

  OPI_STORE="<storage command>" OPI_RUN="<volume> <run folder>" python3 tools/so100_spec_update.py

OPI_STORE is the command of the storage that holds the run. The script only calls its "ls" and "get", so it
changes nothing there. It reads metrics.jsonl and status.json of the run page (see RUN_FORMAT.md), writes the
file and exits. If the storage cannot be read, it leaves the old file as it is and exits with 1.
A run without training points yet gives empty lists. Steps count from 0 within this run. Plain Python, no packages.
"""
import json, os, re, shlex, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "so100-spec-metrics.json"
TOTAL, START, KEYS, POINTS, TIMEOUT = 30000, 98500, ("flow", "fast", "jepa"), 400, 45


class Unreadable(Exception):
    pass


def call(verb, *args):
    """One read-only storage call. Its own messages are never printed: they can name hosts or accounts."""
    assert verb in ("ls", "get")
    try:
        r = subprocess.run([*shlex.split(os.environ["OPI_STORE"]), verb, *args], capture_output=True, text=True,
                           timeout=TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unreadable(f"{verb}: {type(e).__name__}") from None
    if r.returncode:
        raise Unreadable(f"{verb}: exit code {r.returncode}")
    return r.stdout


def ls(volume, folder):
    return {line.strip().rstrip("/").rsplit("/", 1)[-1] for line in call("ls", volume, folder).splitlines() if line.strip()}


def rows(text):
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:          # the last line can be half written
            continue
        if isinstance(r, dict) and isinstance(r.get("step"), int):
            yield r


def read(text):
    """{kind: {step: {key: value}}} and the time of the newest row. A restart logs earlier steps again: the
    first training row at or before the last one replaces everything from its step on."""
    got, last, when = {"loss": {}, "val": {}}, -1, ""
    for r in rows(text):
        s = r["step"]
        if "loss" in r:
            if s <= last:
                got = {kind: {k: v for k, v in d.items() if k < s} for kind, d in got.items()}
            last = s
        for kind in got:
            if kind in r:
                got[kind][s] = {k: float(r[kind][k]) for k in KEYS if isinstance(r[kind].get(k), (int, float))}
                when = str(r.get("time", when))
    return got, when


def series(by_step, key):
    """[[step, mean]], each point the mean of the same number of neighbours, so there are at most POINTS."""
    pts = [(s, by_step[s][key]) for s in sorted(by_step) if key in by_step[s]]
    n = max(1, -(-len(pts) // POINTS))
    return [[g[-1][0], round(sum(v for _, v in g) / len(g), 4)] for g in (pts[i:i + n] for i in range(0, len(pts), n))]


def main():
    if not os.environ.get("OPI_STORE") or len(os.environ.get("OPI_RUN", "").split()) != 2:
        sys.exit("set OPI_STORE and OPI_RUN first (see the top of this file)")
    volume, run = os.environ["OPI_RUN"].split()
    page = f"{run}/page/runs/{run.rsplit('/', 1)[-1]}"
    try:
        top = ls(volume, run)
        finished = "final-30000" in top and "READY" in ls(volume, f"{run}/final-30000")
        there = ls(volume, page) if "page" in top else set()
        with tempfile.TemporaryDirectory() as tmp:
            def get(name):
                if name not in there:
                    return ""
                call("get", volume, f"{page}/{name}", f"{tmp}/{name}")
                return Path(tmp, name).read_text()
            with ThreadPoolExecutor(2) as pool:
                metrics, status = pool.map(get, ("metrics.jsonl", "status.json"))
    except Unreadable as e:
        sys.exit(f"could not read the run ({e}); the old file stays")
    got, when = read(metrics)
    step = max(got["loss"], default=0)
    try:                            # status.json also knows the steps after the last logged row
        st = json.loads(status)
        if got["loss"] and str(st["updated"]) >= when:
            step, when = max(step, int(st["step"])), str(st["updated"])
    except (ValueError, KeyError, TypeError):
        pass
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", when):
        when = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {"step": TOTAL if finished else min(step, TOTAL), "total_steps": TOTAL, "start_step": START, "updated_utc": when,
           "status": "finished" if finished else "training",
           "train": {k: series(got["loss"], k) for k in KEYS}, "val": {k: series(got["val"], k) for k in KEYS}}
    part = OUT.with_suffix(".json.part")
    part.write_text(json.dumps(out) + "\n")
    os.replace(part, OUT)
    print(f"step {out['step']:,} of {TOTAL:,}, {out['status']}, {len(out['train']['flow'])} training and "
          f"{len(out['val']['flow'])} held-out points, numbers from {when}")


if __name__ == "__main__":
    main()
