"""Collect the four per-task success rates of one pipeline-check run into one JSON file and
compare them with open-pi-zero's published fp32 numbers.

Reads, for each task, the summary that open-pi-zero's eval writes to its log ("Number of
episodes", "Success rate") and cross-checks it against the per-episode video names, which the
eval marks with "_success". Standard library only.

Usage: python collect.py RUN_DIR [--out FILE]
  RUN_DIR  the run's folder, e.g. outputs/pipeline-check/20261221-101500
  --out    default RUN_DIR/pipeline_check.json
Exit status: 0 if the check passed, 1 if it failed, is incomplete or deviates.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# open-pi-zero README at the pinned commit, Bridge-Beta, float32, visual matching.
PUBLISHED = {
    "widowx_carrot_on_plate": 55.8,
    "widowx_put_eggplant_in_basket": 85.4,
    "widowx_spoon_on_towel": 84.6,
    "widowx_stack_cube": 47.9,
}
PUBLISHED_MEAN = sum(PUBLISHED.values()) / len(PUBLISHED)  # 68.425; the authors do not state it
EPISODES = 240        # 24 starting states x 10 trials
STATES = 24           # episode i uses starting state i mod 24
PASS_POINTS = 6.0     # four-task mean within 6 points of the published mean
WARN_POINTS = 15.0    # per-task gap above this is logged and looked at, not a failure

RATE_RE = re.compile(r"Success rate:\s*([0-9.eE+-]+)")
COUNT_RE = re.compile(r"Number of episodes:\s*(\d+)")
VIDEO_RE = re.compile(r"^video_(\d+)(_success)?\.mp4$")


def latest_eval_dir(task_dir: Path, task: str) -> Path | None:
    """open-pi-zero writes to VLA_LOG_DIR/eval_bridge/<name>_ta<k>_<seed>/<task>_<HH-MM-SS>."""
    dirs = sorted(task_dir.glob(f"eval_bridge/*/{task}_*"), key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


def read_summary(paths: list[Path]) -> tuple[float | None, int | None]:
    rate = count = None
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(errors="replace")
        rates, counts = RATE_RE.findall(text), COUNT_RE.findall(text)
        if rates:
            rate, count = float(rates[-1]), int(counts[-1]) if counts else None
            break
    return rate, count


def read_videos(video_dir: Path) -> dict[int, bool]:
    outcomes = {}
    if video_dir.is_dir():
        for p in video_dir.iterdir():
            m = VIDEO_RE.match(p.name)
            if m:
                outcomes[int(m.group(1))] = m.group(2) is not None
    return outcomes


def collect_task(run_dir: Path, task: str) -> dict:
    task_dir = run_dir / task
    res: dict = {"published": PUBLISHED[task]}
    meta_path = task_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    res["deviations"] = list(meta.get("deviations", []))
    res["wall_seconds"] = meta.get("wall_seconds")
    eval_dir = latest_eval_dir(task_dir, task) if task_dir.is_dir() else None
    if eval_dir is None:
        res["status"] = "missing"
        return res
    if not meta:
        res["deviations"].append("no meta.json (not run through run_eval.sh?)")

    rate, count = read_summary(sorted(eval_dir.glob("*.log")) + [task_dir / "stdout.log"])
    videos = read_videos(eval_dir / "videos")
    res["episodes_with_video"] = len(videos)
    if rate is None:
        res["status"] = "no summary (run crashed or still running)"
        res["successes_so_far"] = sum(videos.values())
        return res

    res.update(status="done", episodes=count, success_rate=round(100 * rate, 2))
    res["gap"] = round(res["success_rate"] - res["published"], 2)
    if abs(res["gap"]) > WARN_POINTS:
        res["warning"] = f"per-task gap above {WARN_POINTS:.0f} points"
    if count != EPISODES and f"{count} episodes instead of {EPISODES}" not in res["deviations"]:
        res["deviations"].append(f"{count} episodes instead of {EPISODES}")

    # Per-episode outcomes from the video names (the eval records a video of every episode).
    if count and len(videos) == count and set(videos) == set(range(count)):
        succ = sum(videos.values())
        if abs(succ / count - rate) > 1e-6:
            res["warning_videos"] = f"video names give {succ}/{count}, log gives {rate:.4f}"
        per_state = [0] * STATES
        trials = [0] * STATES
        for i, s in videos.items():
            per_state[i % STATES] += int(s)
            trials[i % STATES] += 1
        res["successes"] = succ
        res["per_state_successes"] = per_state
        res["per_state_trials"] = trials
    else:
        res["warning_videos"] = f"{len(videos)} episode videos for {count} episodes; no per-state table"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    out = args.out or run_dir / "pipeline_check.json"

    tasks = {t: collect_task(run_dir, t) for t in PUBLISHED}
    done = [r for r in tasks.values() if r.get("status") == "done"]
    deviations = sorted({d for r in tasks.values() for d in r.get("deviations", [])})
    complete = len(done) == len(PUBLISHED)
    result: dict = {
        "check": "pipeline check, step 1: open-pi-zero Bridge-Beta with its own eval script",
        "sim": "original SimplerEnv (author's fork; ManiSkill2_real2sim on SAPIEN 2)",
        "protocol": {
            "episodes_per_task": EPISODES, "starting_states": STATES, "trials_per_state": 10,
            "success_rule": "task condition true at the last step",
            "step_limit": "60 (eggplant 120)", "seed": 42,
            "actions_predicted_executed": "4 / 4", "flow_steps": 10, "precision": "fp32",
        },
        "published": {**PUBLISHED, "mean": round(PUBLISHED_MEAN, 3)},
        "pass_rule": f"four-task mean within {PASS_POINTS:.0f} points of the published mean",
        "tasks": tasks,
        "complete": complete,
        "deviations": deviations,
    }
    if complete:
        mean = sum(r["success_rate"] for r in done) / len(done)
        result["mean"] = round(mean, 2)
        result["gap_mean"] = round(mean - PUBLISHED_MEAN, 2)
        # A run that deviates from the published settings (a smoke test, compile off) is reported
        # but is not a valid check.
        result["passed"] = None if deviations else abs(mean - PUBLISHED_MEAN) <= PASS_POINTS
    else:
        result["passed"] = None
    out.write_text(json.dumps(result, indent=2) + "\n")

    print(f"{'task':32s} {'ours':>7s} {'published':>9s} {'gap':>7s}  note")
    for t, r in tasks.items():
        ours = f"{r['success_rate']:.1f}" if "success_rate" in r else "-"
        gap = f"{r['gap']:+.1f}" if "gap" in r else ""
        note = r.get("warning") or (r["status"] if r.get("status") != "done" else "")
        print(f"{t:32s} {ours:>7s} {r['published']:>9.1f} {gap:>7s}  {note}")
    if complete:
        print(f"{'mean':32s} {result['mean']:>7.1f} {PUBLISHED_MEAN:>9.1f} {result['gap_mean']:>+7.1f}")
    if deviations:
        print("deviations from the published run:", "; ".join(deviations))
    if result["passed"] is None:
        verdict = "NOT VALID (deviations)" if complete else "INCOMPLETE"
    else:
        verdict = "PASSED" if result["passed"] else "FAILED"
    print(f"pipeline check step 1: {verdict} (bar: mean within {PASS_POINTS:.0f} points). Wrote {out}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
