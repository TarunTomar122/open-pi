# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///
"""Stage-1 filters of the packed v2 stores: per-source keep and drop lists, with the reason for every
dropped episode, and the idle starts and ends to trim. Nothing in the stores changes; the loader
reads the lists (OPI_V2_FILTER=<out>, and OPI_V2_TRIM=1 for the trims).

Rules, each one a reason in the lists (an episode can have several):
  blank_frames        more than 10% of its frames have a pixel spread (std) under 5
  frozen_video        more than 2 s of identical frames (the same JPEG bytes) while the arm moves
  no_motion           behaviour-cloning sources: the arm hardly moves (end-effector path under 2 cm;
                      SO-100 and YAM: every joint, of both arms, spans under 3 units, degrees or the
                      newer -100 ... 100)
  gripper_never_moves behaviour-cloning sources, instructions that pick, put, place, stack, grasp,
                      grab, lift or take: the gripper (command or state; on YAM both) never changes
  short               under 1.5 s
  action_spike        an action more than 8 robust SDs from its key's median (SO-100: a jump of the
                      joint target between rows); robust SD = max(1.4826 MAD, (p99 - p01) / 4.65).
                      Two arms (YAM): only a jump that the measured arm does not follow (unfollowed);
                      their fast real motions pass 8 SDs in 30% of yam_abc's long episodes.
                      Not on stores that train the value expert alone (sources.value_only): real failures
                      hold collisions and jerks, and it must see them. Their max_spike_sd is still written.
                      Measured arm poses (convert.MEASURED_TURNS: DROID, FMB, Hydra, MolmoAct, BC-Z): the three rotation
                      numbers count as one, the true angle of the turn, and only over 20 degrees a row. Roll, pitch
                      and yaw jump by 100 degrees on a small turn near pitch +-90, and until 26 Dec that threw
                      1,369 good DROID episodes away (spike_rule in the lists: turn; lists without it are old)
  label_<rule>        the community sets' instruction rules (sources.label_problem), the default
                      text "Grasp a lego block and put it in the bin" included (label_template);
                      other sources: an empty instruction only
  duplicate           the same states and actions as another episode of a community set (across so100_v1, _v2
                      and _v3), whatever the camera; one stays: the validation copy if there is one, else the first. An
                      episode that leaves for another reason never counts as the copy that stays
  fault_<name>        the episode is on episode_faults.py's lists, or its camera is no good (sources.camera_faulty).
                      The loader leaves these out by itself; here they decide which of two copies stays. So do, without
                      a reason of their own, the sets that the per-set check or so100_calib.py's verdicts leave out:
                      run so100_calib.py first
  human_done          HABIT: every step of the episode, or most of its scenario, is done by the person while the robot waits
                      (human_steps.py). Where only some steps are, the episode stays and the list's skip_rows names their rows
                      ("a0 b0 a1 b1", packed rows, each [a, b)): the loader draws no chunk that touches them
Trims (computed, not applied; the same rule on successes and failures, so the value expert cannot tell
an outcome by its idle tail): the rows before the arm first moves and after it last moves, beyond
--keep-idle seconds (default 1) at each end.

It runs beside a training job: lowest CPU and I/O priority, --workers processes (default 2), one
shard of one store per job, and it reads JPEG bytes only where two neighbouring frames have the same
size (frozen video).

  uv run stages/06-v2-data/filter_v2.py --data <datasets/v2> --out <folder> [--workers 2]
Writes <out>/<source>.csv (one row per episode: keep, reasons, trims and the measures) and
<out>/summary.json, and prints a table per source.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from convert import MEASURED_TURNS, turn_angle  # noqa: E402
import human_steps  # noqa: E402
from episode_faults import Faults  # noqa: E402
from load_options import LoadOptions  # noqa: E402
from sources import MIN_GRIPPER_SPAN, SOURCES, camera_faulty, gripper_slots, label_problem, value_only  # noqa: E402

FORMAT = "open-pi v2 filter 2"
BLANK_STD, BLANK_SHARE = 5.0, 0.10
FROZEN_S = 2.0
MIN_SECONDS = 1.5
SPIKE_SD = 8.0
SPIKE_TURN = np.radians(20)      # a true turn below this in one row is never a spike: real wrists turn that fast
KEEP_IDLE_S = 1.0
# Motion thresholds in each embodiment's own units: end-effector robots in metres and radians,
# SO-100 in joint units (degrees, or the newer -100 ... 100 range, about the same size).
EEF = dict(path=0.02, still_pos=0.002, still_rot=0.01, still_grip=0.05, grip_span=0.2, move=0.02)
JOINT = dict(path=3.0, still_joint=0.5, still_grip=1.0, grip_span=MIN_GRIPPER_SPAN, move=3.0)
GRASP = re.compile(r"\b(pick|picks|picking|put|puts|putting|place|places|placing|stack|stacks|stacking|grasp|"
                   r"grasps|grab|grabs|lift|lifts|take|takes)\b")
SAMPLE_PER_SHARD = 4000
REASONS = ("blank_frames", "frozen_video", "no_motion", "gripper_never_moves", "short", "action_spike", "label",
           "duplicate", "fault", "human_done")
SHORT_NAMES = dict(blank_frames="blank", frozen_video="frozen", no_motion="no_motion", gripper_never_moves="no_grip",
                   short="short", action_spike="spike", label="label", duplicate="duplicate", fault="fault", human_done="human")


def low_priority(nice: int = 19):
    """Lowest CPU priority, and on Linux the idle I/O class, for this process and its workers."""
    try:
        os.nice(max(0, nice - os.nice(0)))
    except OSError:
        pass
    if sys.platform.startswith("linux"):
        try:
            subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=False, capture_output=True)
        except OSError:
            pass


def joint_robot(info: dict) -> bool:
    return info.get("action") == "joint_abs"


def joint_arm(width: int) -> list[int]:
    """The arm slots of a joint robot stored at this width: 0-4 for SO-100, 0-5 and 7-12 for two arms (YAM)."""
    return [0, 1, 2, 3, 4] if width == 7 else [k for k in range(width) if k not in gripper_slots(width)]


def spike_values(state, action, joint: bool, turn: bool = False) -> np.ndarray:
    """The numbers the spike rule looks at, per row: end-effector deltas as they are, with turn=True the
    position's and the angle of the turn (4 numbers); SO-100's change of joint target from the previous
    row (its absolute targets differ from set to set)."""
    if joint:
        a = action[:, joint_arm(action.shape[1])].astype(np.float64)
        return np.diff(a, axis=0) if len(a) > 1 else np.zeros((0, a.shape[1]))
    if turn:
        return np.concatenate([action[:, :3], turn_angle(state[:, 3:6], action[:, 3:6])[:, None]], 1).astype(np.float64)
    return action[:, :6].astype(np.float64)


def turn_rule(info: dict) -> bool:
    return info.get("embodiment") in MEASURED_TURNS


def read_shard(store: Path, shard: int):
    t = pq.read_table(store / "data" / f"shard-{shard:04d}.parquet")
    cols = t.column_names
    ep = t["episode"].to_numpy()
    row = t["row"].to_numpy()
    order = np.lexsort((row, ep))
    vec = lambda name: t[name].combine_chunks().flatten().to_numpy().reshape(len(t), -1)[order]
    out = dict(ep=ep[order], state=vec("state").astype(np.float64), action=vec("action").astype(np.float64),
               offset=t["jpeg_offset"].to_numpy()[order], size=t["jpeg_size"].to_numpy()[order],
               std=t["pixel_std"].to_numpy()[order] if "pixel_std" in cols else None)
    starts = np.flatnonzero(np.r_[True, out["ep"][1:] != out["ep"][:-1]])
    out["spans"] = list(zip(out["ep"][starts].tolist(), starts.tolist(), np.r_[starts[1:], len(order)].tolist()))
    return out


# ---------- pass 1: robust statistics of the actions, per statistics key ----------
def sample_job(job):
    store, shard, key_of, joint, turn, seed = job
    low_priority()
    d = read_shard(Path(store), shard)
    rng = np.random.default_rng((seed, shard))
    by: dict[str, list] = {}
    for e, a, b in d["spans"]:
        v = spike_values(d["state"][a:b], d["action"][a:b], joint, turn)
        if len(v):
            by.setdefault(key_of.get(e, ""), []).append(v)
    out = {}
    for k, parts in by.items():
        v = np.concatenate(parts)
        if len(v) > SAMPLE_PER_SHARD:
            v = v[rng.choice(len(v), SAMPLE_PER_SHARD, replace=False)]
        out[k] = v
    return out


FOLLOW_ROWS, FOLLOW_SHARE = 3, 0.25


def unfollowed(state, action) -> np.ndarray:
    """bool [n - 1, arm slots], as spike_values of a joint robot: the measured joint makes under a quarter of the
    commanded jump within the next 3 rows, so the jump is a glitch and not a fast motion. A jump with no
    row after it to judge by does not count."""
    arm = joint_arm(action.shape[1])
    S, d = state[:, arm], np.diff(action[:, arm], axis=0)
    n = len(S)
    best = np.zeros_like(d)
    for i in range(1, FOLLOW_ROWS + 1):
        j = np.minimum(np.arange(n - 1) + i, n - 1)
        best = np.maximum(best, (S[j] - S[:-1]) / np.where(np.abs(d) > 1e-6, d, np.inf))
    out = best < FOLLOW_SHARE
    out[max(0, n - 1 - FOLLOW_ROWS + 1):] = False
    return out


def robust(v: np.ndarray) -> dict:
    med = np.median(v, 0)
    mad = np.median(np.abs(v - med), 0)
    p01, p99 = np.percentile(v, 1, 0), np.percentile(v, 99, 0)
    sd = np.maximum(np.maximum(1.4826 * mad, (p99 - p01) / 4.65), 1e-6)
    return dict(median=med.tolist(), sd=sd.tolist(), rows=int(len(v)))


# ---------- pass 2: per-episode measures ----------
def still_rows(state, action, joint: bool) -> np.ndarray:
    """still[k] for k = 1 .. n-1: True if nothing moved from row k-1 to row k (arm and gripper)."""
    ds = np.abs(np.diff(state, axis=0))
    g = gripper_slots(state.shape[1])                # one gripper, or both of a two-arm robot
    da = np.abs(np.diff(action[:, g], axis=0)).max(1)
    if joint:
        return (ds[:, joint_arm(state.shape[1])].max(1) < JOINT["still_joint"]) & (ds[:, g].max(1) < JOINT["still_grip"]) & (da < JOINT["still_grip"])
    pos = np.linalg.norm(np.diff(state[:, :3], axis=0), axis=1)
    rot = np.abs((np.diff(state[:, 3:6], axis=0) + np.pi) % (2 * np.pi) - np.pi).max(1)
    return (pos < EEF["still_pos"]) & (rot < EEF["still_rot"]) & (ds[:, 6] < EEF["still_grip"]) & (da < EEF["still_grip"])


def idle_ends(still: np.ndarray) -> tuple[int, int]:
    """Rows of idle at the start (before the first move) and at the end (after the last move)."""
    if len(still) == 0 or still.all():
        return len(still), 0
    lead = int(np.argmin(still))
    tail = int(np.argmin(still[::-1]))
    return lead, tail


def arm_motion(state, joint: bool) -> float:
    if joint:
        return float(np.ptp(state[:, joint_arm(state.shape[1])], axis=0).max()) if len(state) else 0.0
    return float(np.linalg.norm(np.diff(state[:, :3], axis=0), axis=1).sum()) if len(state) > 1 else 0.0


def frozen_seconds(store: Path, d: dict, a: int, b: int, hz: float, joint: bool, fd) -> float:
    """The longest run of identical frames (same bytes) during which the arm moves, in seconds."""
    size, off = d["size"][a:b], d["offset"][a:b]
    same = np.zeros(b - a, bool)                   # same[k]: frame k equals frame k - 1
    cand = np.flatnonzero(size[1:] == size[:-1]) + 1
    for k in cand:
        same[k] = os.pread(fd, int(size[k]), int(off[k])) == os.pread(fd, int(size[k - 1]), int(off[k - 1]))
    best, k = 0.0, 1
    n = b - a
    while k < n:
        if not same[k]:
            k += 1
            continue
        j = k
        while j < n and same[j]:
            j += 1
        run = (k - 1, j - 1)                       # rows k-1 ... j-1 show one picture
        sec = (run[1] - run[0]) / hz
        th = JOINT["move"] if joint else EEF["move"]
        if sec > best and arm_motion(d["state"][a + run[0]: a + run[1] + 1], joint) >= th:
            best = sec
        k = j
    return best


def episode_job(job):
    store, shard, meta, stats, joint, turn, community, bc, spikes, keep_idle = job
    low_priority()
    store = Path(store)
    d = read_shard(store, shard)
    fd = os.open(store / "frames" / f"shard-{shard:04d}.tar", os.O_RDONLY)
    th = JOINT if joint else EEF
    out = []
    try:
        for e, a, b in d["spans"]:
            m = meta.get(e)
            if m is None:
                continue
            S, A = d["state"][a:b], d["action"][a:b]
            n, hz = b - a, float(m["hz"])
            reasons = []
            blank = float(np.mean(d["std"][a:b] < BLANK_STD)) if d["std"] is not None else 0.0
            if blank > BLANK_SHARE:
                reasons.append("blank_frames")
            frozen = frozen_seconds(store, d, a, b, hz, joint, fd)
            if frozen > FROZEN_S:
                reasons.append("frozen_video")
            motion = arm_motion(S, joint)
            g = gripper_slots(S.shape[1])
            gspan = float(max(np.ptp(A[:, g], axis=0).max(), np.ptp(S[:, g], axis=0).max())) if n else 0.0
            if bc and motion < th["path"]:
                reasons.append("no_motion")
            if bc and GRASP.search(m["text"].lower()) and gspan < th["grip_span"]:
                reasons.append("gripper_never_moves")
            if n / hz < MIN_SECONDS:
                reasons.append("short")
            st = stats.get(m["key"]) or stats.get("")
            spike = 0.0
            v = spike_values(S, A, joint, turn)
            if st is not None and len(v):
                z = np.abs(v - np.array(st["median"])) / np.array(st["sd"])
                if turn:
                    z[v[:, 3] <= SPIKE_TURN, 3] = 0
                if joint and A.shape[1] > 7:
                    z = np.where(unfollowed(S, A), z, 0.0)
                spike = float(z.max())
                if spikes and spike > SPIKE_SD:
                    reasons.append("action_spike")
            p = label_problem(m["text"], m["set"]) if community else ("empty" if not m["text"].strip() else None)
            if p:
                reasons.append(f"label_{p}")
            lead, tail = idle_ends(still_rows(S, A, joint))
            keep_rows = int(round(keep_idle * hz))
            ts, te = max(0, lead - keep_rows), max(0, tail - keep_rows)
            if n - ts - te < 2:
                ts = te = 0
            dup = ""
            if community and motion >= th["path"]:                    # two arms at rest read alike and are not copies
                dup = hashlib.sha1(np.ascontiguousarray(S, np.float32).tobytes() + np.ascontiguousarray(A, np.float32).tobytes()).hexdigest()
            out.append(dict(episode=int(e), n_rows=int(n), seconds=round(n / hz, 3), reasons=reasons,
                            trim_start=ts, trim_end=te, idle_start_s=round(lead / hz, 3), idle_end_s=round(tail / hz, 3),
                            blank_share=round(blank, 4), frozen_s=round(frozen, 3), motion=round(motion, 4),
                            gripper_span=round(gspan, 4), max_spike_sd=round(spike, 2), hash=dup))
            if "steps" in m:
                out[-1].update(scenario=m["scenario"], screen=human_steps.screen(S, A, *m["steps"]))
    finally:
        os.close(fd)
    return out


# ---------- one source ----------
def run_source(store: Path, workers: int, keep_idle: float = KEEP_IDLE_S, seed: int = 0, log=print, calib: str = "", unsure: str = "drop") -> list[dict]:
    """calib, unsure: so100_calib.py's verdict file and LoadOptions.so100_unsure, for the community sets that the loader leaves out by it."""
    info = json.load(open(store / "meta" / "info.json"))
    name = info["source"]
    src = SOURCES[name]
    joint, turn = joint_robot(info), turn_rule(info)
    community = src.kind == "community"
    bc = info.get("role", src.role) == "bc"
    spikes = not value_only(name, info)              # every store whose actions the policy can learn keeps the spike rule
    et = pq.read_table(store / "meta" / "episodes.parquet").to_pylist()
    shards = sorted({r["shard"] for r in et})
    key_of = {r["episode"]: r["stats_key"] for r in et}
    t0 = time.time()
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    run = (lambda f, jobs: list(pool.map(f, jobs))) if pool else (lambda f, jobs: [f(j) for j in jobs])
    try:
        parts: dict[str, list] = {}
        for res in run(sample_job, [(str(store), s, key_of, joint, turn, seed) for s in shards]):
            for k, v in res.items():
                parts.setdefault(k, []).append(v)
                parts.setdefault("", []).append(v)
        stats = {k: robust(np.concatenate(v)) for k, v in parts.items() if sum(len(x) for x in v) >= 200}
        if "" not in stats and parts.get(""):
            stats[""] = robust(np.concatenate(parts[""]))
        meta_by = {}
        for r in et:
            meta_by.setdefault(r["shard"], {})[r["episode"]] = dict(
                hz=float(r["fps"]) / int(r["step"]), text=r.get("instruction") or "", set=r.get("set") or "",
                key=r["stats_key"])
            if name in human_steps.SCREENED:
                meta_by[r["shard"]][r["episode"]].update(scenario=r["source_task"], steps=(r["subtask_rows"], r["subtasks"]))
        jobs = [(str(store), s, meta_by[s], stats, joint, turn, community, bc, spikes, keep_idle) for s in shards]
        found = [x for res in run(episode_job, jobs) for x in res]
    finally:
        if pool:
            pool.shutdown()
    by_ep = {r["episode"]: r for r in et}
    listed = Faults(name, {e: r["n_rows"] for e, r in by_ep.items()}, {e: r.get("set") or "" for e, r in by_ep.items()} if community else None)
    camera = {r["episode"] for r, bad in zip(et, camera_faulty(name, [r.get("set") or "" for r in et], [r.get("src_episode") for r in et])) if bad} if community else ()
    dropped = dropped_sets(name) if community else ()
    lost = calib_lost(calib, unsure) if community else ()
    for x in found:
        r = by_ep[x["episode"]]
        st = r.get("set") or ""
        x.update(source=name, set=st, split=r["split"], success=bool(r.get("success", True)), last=st in dropped or r["stats_key"] in lost,
                 spike_rule="turn" if turn else "number")
        if x["episode"] in listed.drop or x["episode"] in camera:
            x["reasons"].append("fault_" + listed.drop.get(x["episode"], "camera"))
    if name in human_steps.SCREENED:
        human_steps.decide(found)
    log(f"{name}: {len(found)} episodes checked in {time.time() - t0:.0f} s", flush=True)
    return found


def dropped_sets(source: str) -> set[str]:
    """The community sets the per-set check leaves out (so100_ivy_sets.csv)."""
    from so100_sets import load_rules
    return {s for s, rule in load_rules("ivy", source).items() if rule == "drop"}


def calib_lost(path: str, unsure: str = "drop") -> set[str]:
    """The stats keys of the community sets that the loader leaves out by the verdict file `path` (V2Frames._calibration)."""
    if not path:
        return set()
    from so100_calib import load_verdicts
    return {k for k, v in load_verdicts(path).items() if v == "bad" or v == "unsure" and unsure == "drop"}


def mark_duplicates(rows: list[dict]):
    """All but one of the episodes with the same hash (community sets, across sources) get the reason
    duplicate and dup_of naming the kept one: one with no other reason and whose set stays (last: it does not),
    the validation split's first, then in the order source, set, episode. so100_v4 comes after every other source, whose lists stay the
    same with it there."""
    first: dict[str, str] = {}
    for x in sorted(rows, key=lambda r: (r["source"] == "so100_v4", bool(r["reasons"]), bool(r.get("last")), r.get("split") != "val", r["source"], r["set"], r["episode"])):
        x.setdefault("dup_of", "")
        h = x.get("hash")
        if not h:
            continue
        here = f"{x['source']}/{x['episode']}"
        if h in first:
            x["reasons"].append("duplicate")
            x["dup_of"] = first[h]
        else:
            first[h] = here


COLUMNS = ("episode", "set", "split", "success", "keep", "reasons", "n_rows", "seconds", "trim_start", "trim_end",
           "idle_start_s", "idle_end_s", "blank_share", "frozen_s", "motion", "gripper_span", "max_spike_sd", "dup_of", "spike_rule")


def write_lists(out: Path, name: str, rows: list[dict]):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{name}.csv.tmp"
    with open(tmp, "w", newline="") as f:
        more = ("skip_rows",) if any("screen" in x for x in rows) else ()      # human_steps.SCREENED; the other sources' lists stay as they are
        w = csv.DictWriter(f, COLUMNS + more, extrasaction="ignore")
        w.writeheader()
        for x in sorted(rows, key=lambda r: r["episode"]):
            w.writerow(dict(x, keep="no" if x["reasons"] else "yes", reasons=";".join(x["reasons"]),
                            skip_rows=" ".join(map(str, x.get("skip_rows") or ()))))
    os.replace(tmp, out / f"{name}.csv")


def read_lists(folder, source: str) -> dict[int, dict] | None:
    """{episode: dict(keep, reasons, trim_start, trim_end, skip_rows)} from <folder>/<source>.csv, or None."""
    p = Path(folder) / f"{source}.csv"
    if not p.exists():
        return None
    out = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["episode"])] = dict(keep=r["keep"] == "yes", reasons=[x for x in r["reasons"].split(";") if x],
                                          trim_start=int(r["trim_start"]), trim_end=int(r["trim_end"]),
                                          skip_rows=[int(x) for x in (r.get("skip_rows") or "").split()])   # older lists have none
    return out


def old_spike_rule(folder, source: str, turns: bool = True) -> bool:
    """Whether a list was made before 26 December: without the column spike_rule or, for a source whose spike rule counts true turns
    (turns), with another rule in it."""
    p = Path(folder) / f"{source}.csv"
    with open(p, newline="") as f:
        r = next(csv.DictReader(f), None)
    return r is not None and (r.get("spike_rule") != "turn" if turns else "spike_rule" not in r)


def summarise(rows_by: dict[str, list[dict]]) -> tuple[str, dict]:
    head = (f"{'source':<11} {'episodes':>8} {'kept':>8} {'dropped':>8} {'rows kept':>9} {'trimmed':>8}  "
            + " ".join(f"{SHORT_NAMES[r]:>9}" for r in REASONS))
    lines = [head]
    summ = {}
    for name, rows in rows_by.items():
        n = len(rows)
        kept = [x for x in rows if not x["reasons"]]
        rows_all = sum(x["n_rows"] for x in rows) or 1
        rows_kept = sum(x["n_rows"] for x in kept)
        trimmed = sum(x["trim_start"] + x["trim_end"] for x in kept)
        count = {r: 0 for r in REASONS}
        labels: dict[str, int] = {}
        for x in rows:
            for r in x["reasons"]:
                if r.startswith("label_"):
                    count["label"] += 1
                    labels[r] = labels.get(r, 0) + 1
                elif r.startswith("fault_"):
                    count["fault"] += 1
                else:
                    count[r] += 1
        summ[name] = dict(episodes=n, kept=len(kept), dropped=n - len(kept), rows=rows_all, rows_kept=rows_kept,
                          rows_trimmed_of_kept=trimmed, reasons=count, labels=labels,
                          idle_start_s_mean=round(float(np.mean([x["idle_start_s"] for x in rows])) if rows else 0, 3),
                          idle_end_s_mean=round(float(np.mean([x["idle_end_s"] for x in rows])) if rows else 0, 3))
        lines.append(f"{name:<11} {n:>8,} {len(kept):>8,} {n - len(kept):>8,} {100 * rows_kept / rows_all:>8.1f}% "
                     f"{100 * trimmed / max(rows_kept, 1):>7.1f}%  " + " ".join(f"{count[r]:>9,}" for r in REASONS))
    lines.append("(reason columns count episodes, one episode can have several; no_grip: gripper_never_moves, "
                 "spike: action_spike. trimmed: share of the kept rows the idle trims would cut, applied only "
                 "with OPI_V2_TRIM=1)")
    for name, s in summ.items():
        if s["labels"]:
            lines.append(f"{name} labels: " + ", ".join(f"{k} {v}" for k, v in sorted(s["labels"].items())))
    return "\n".join(lines), summ


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the store root, datasets/v2")
    ap.add_argument("--out", required=True, help="the folder for <source>.csv and summary.json")
    ap.add_argument("--sources", default=None, help="default: every packed source")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--test-fingerprints", help="so100_v4: the index of the test sets' episodes, default the store's meta/test_fingerprints.npz")
    ap.add_argument("--keep-idle", type=float, default=KEEP_IDLE_S, help="seconds of idle kept at each end")
    a = ap.parse_args()
    low_priority(a.nice)
    root, out = Path(a.data).expanduser(), Path(a.out).expanduser()
    names = a.sources.split(",") if a.sources else [n for n, s in SOURCES.items() if s.kind != "bridge" and s.role not in ("video_only", "human_pose")]
    o = LoadOptions.from_env().resolved(root)        # the verdict file the loader will use
    if o.calib and any(SOURCES[n].kind == "community" and (root / n).exists() for n in names):
        from so100_calib import outdated
        if not Path(o.calib).exists() or outdated(o.calib):
            raise SystemExit(f"no calibration check of today's rule at {o.calib}: run so100_calib.py first. Without it a recording's only copy left "
                             "can be one of a set that the loader leaves out (OPI_V2_SO100_CALIB=off to go on)")
    rows_by = {}
    for name in names:
        store = root / name
        if not (store / "meta" / "episodes.parquet").exists():
            print(f"{name}: not packed here, skipped", flush=True)
            continue
        rows_by[name] = run_source(store, a.workers, a.keep_idle, calib=o.calib, unsure=o.so100_unsure)
    if not rows_by:
        raise SystemExit("no packed store found")
    mark_duplicates([x for rows in rows_by.values() for x in rows])
    if "so100_v4" in rows_by:                         # no copy of a test episode may stay, under whatever name it came
        import so100_leaks
        n = so100_leaks.mark(rows_by["so100_v4"], root / "so100_v4", a.test_fingerprints)
        print(f"so100_v4: {n:,} episodes left out, in sets with a copy of a test episode (so100_leaks.py)", flush=True)
    for name, rows in rows_by.items():
        write_lists(out, name, rows)
    table, summ = summarise(rows_by)
    (out / "summary.json").write_text(json.dumps(dict(format=FORMAT, keep_idle_s=a.keep_idle, sources=summ), indent=1) + "\n")
    print(table)
    print(f"wrote {out}; use it with OPI_V2_FILTER={out} (and OPI_V2_TRIM=1 for the trims)")


if __name__ == "__main__":
    main()
