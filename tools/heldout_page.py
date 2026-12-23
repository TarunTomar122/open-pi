#!/usr/bin/env python3
"""Put the newest simulator probe of a run into its run page, for the run page's "Latest checkpoint on
held-out scenes" section. The probe plays practice layouts the model never trained on.

  python3 tools/heldout_page.py --sim outputs/stage2/s2b-qwen3-1-box/sim --page <run-page folder>

It finds the newest SimplerEnv test run (step*-quick*/full*) and the newest practice run (step*-probe*,
step*-practice-dev*) under --sim with a results.json (EMA weights win over raw at the same step), then
writes <page>/heldout/index.json with one set per family and copies their small page clips (page/*.gif,
under 1 MB) next to it. When a replay of the run's successful tries sits beside it (<folder>-wins, from
sim_client.py --replay-wins), a task's clip is its replayed success; the rates always cover every layout. Plain Python, no packages; safe to run again. Prints
"heldout: step N" when it wrote something, and nothing when there is no probe yet.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

SHORT = {   # the simulator task names, in plain words
    "practice_pick_up_strawberry": "pick up the strawberry",
    "practice_strawberry_in_bowl": "put the strawberry in the bowl",
    "practice_marker_in_bowl": "put the marker in the bowl",
}


FAMILIES = (   # (key, folder pattern, heading); the official test tasks first
    ("test", r"step(\d+)-(quick|full)(.*)$", "SimplerEnv test tasks"),
    ("practice", r"step(\d+)-(probe|practice-dev)(.*)$", "Practice tasks on layouts training never sees"),
)


def newest(sim: Path, pattern: str):
    """The newest finished run of one family (EMA wins over raw at the same step); replays (-wins) only lend clips."""
    best = None
    for res in sim.glob("step*/results.json"):
        m = re.match(pattern, res.parent.name)
        if not m or m.group(3).endswith("-wins"):
            continue
        key = (int(m.group(1)), 1 if "ema" in m.group(3) else 0)
        if best is None or key > best[0]:
            best = (key, res)
    return best[1] if best else None


def one_set(res: Path, out: Path, prefix: str, heading: str):
    d = json.loads(res.read_text())
    wins = res.parent.with_name(res.parent.name + "-wins")      # a replay of the successful tries, for their clips
    w = json.loads((wins / "results.json").read_text()) if (wins / "results.json").is_file() else None
    clip = {c["task"]: (res.parent, c) for c in d.get("clips", [])}
    for c in (w or {}).get("clips", []):
        if c.get("success"):
            clip[c["task"]] = (wins, c)
    tasks = []
    for k, t in d["tasks"].items():
        g = d.get("grasp", {}).get(k, {})
        row = {
            "task": t.get("instruction") or SHORT.get(k, k),
            "episodes": t["episodes"],
            "successes": t.get("successes", round(t["success"] * t["episodes"])),
            "grasped": g.get("is_src_obj_grasped_ever"),
            "moved_target": g.get("moved_correct_obj_ever"),
        }
        folder, c = clip.get(k, (None, None))
        src = folder / "page" / c["gif"] if c else None
        if src is not None and src.is_file() and src.stat().st_size < 1_000_000:
            name = prefix + re.sub(r"[^A-Za-z0-9._-]", "-", c["gif"])
            shutil.copy(src, out / name)
            row.update(gif="heldout/" + name, layout=c.get("layout"), clip_success=bool(c.get("success")),
                       speed=c.get("speed"), pick="best" if folder == wins or c.get("pick") == "best" else "first")
        tasks.append(row)
    practice = d.get("suite") == "practice"
    lay = (d.get("protocol") or {}).get("layouts", "")
    m = re.search(r"(\d+) to (\d+)", lay)
    return {
        "heading": heading,
        "suite": "practice" if practice else "test",
        "step": int(d["checkpoint"]["step"]),
        "weights": "EMA" if "ema" in res.parent.name else "raw",
        "finished": d.get("finished"),
        "layouts": (f"practice layouts {m.group(1)} to {m.group(2)}, which training never sees" if practice and m
                    else "practice layouts training never sees" if practice
                    else "the 24 standard SimplerEnv layouts of each task"),
        "episodes": d.get("episodes_total"),
        "mean_success": d.get("mean_success"),
        "tasks": tasks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, type=Path)
    ap.add_argument("--page", required=True, type=Path)
    a = ap.parse_args()
    found = [(key, newest(a.sim, pat), head) for key, pat, head in FAMILIES]
    found = [f for f in found if f[1] is not None]
    if not found:
        return
    out = a.page / "heldout"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    sets = [one_set(res, out, key + "-", head) for key, res, head in found]
    idx = dict(sets[0], sets=sets)       # the top level repeats the first set for older pages
    (out / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    print("heldout: " + ", ".join(f"{s['suite']} step {s['step']}" for s in sets))


if __name__ == "__main__":
    main()
