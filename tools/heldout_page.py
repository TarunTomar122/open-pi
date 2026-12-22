#!/usr/bin/env python3
"""Put the newest simulator probe of a run into its run page, for the run page's "Latest checkpoint on
held-out scenes" section. The probe plays practice layouts the model never trained on.

  python3 tools/heldout_page.py --sim outputs/stage2/s2b-qwen3-1-box/sim --page <run-page folder>

It finds the newest step*-probe* folder under --sim with a results.json (EMA weights win over raw at the
same step), then writes <page>/heldout/index.json and copies that probe's small page clips (page/*.gif,
made under 1 MB for the run page) next to it. Plain Python, no packages; safe to run again. Prints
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


def newest(sim: Path):
    best = None
    for res in sim.glob("step*-probe*/results.json"):
        m = re.match(r"step(\d+)-probe(.*)$", res.parent.name)
        if not m:
            continue
        key = (int(m.group(1)), 1 if "ema" in m.group(2) else 0)    # newer step first, EMA before raw (EMA did better at 2k)
        if best is None or key > best[0]:
            best = (key, res)
    return best[1] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, type=Path)
    ap.add_argument("--page", required=True, type=Path)
    a = ap.parse_args()
    res = newest(a.sim)
    if res is None:
        return
    d = json.loads(res.read_text())
    step = int(d["checkpoint"]["step"])
    out = a.page / "heldout"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tasks = []
    clip = {c["task"]: c for c in d.get("clips", [])}
    for k, t in d["tasks"].items():
        g = d.get("grasp", {}).get(k, {})
        row = {
            "task": t.get("instruction") or SHORT.get(k, k),
            "episodes": t["episodes"],
            "successes": t.get("successes", round(t["success"] * t["episodes"])),
            "grasped": g.get("is_src_obj_grasped_ever"),
            "moved_target": g.get("moved_correct_obj_ever"),
        }
        c = clip.get(k)
        src = res.parent / "page" / c["gif"] if c else None
        if src is not None and src.is_file() and src.stat().st_size < 1_000_000:
            name = re.sub(r"[^A-Za-z0-9._-]", "-", c["gif"])
            shutil.copy(src, out / name)
            row.update(gif="heldout/" + name, layout=c.get("layout"), clip_success=bool(c.get("success")),
                       speed=c.get("speed"), pick=c.get("pick", "first"))
        tasks.append(row)
    idx = {
        "step": step,
        "weights": "EMA" if "ema" in res.parent.name else "raw",
        "finished": d.get("finished"),
        "layouts": "practice layouts 1000 to 1023, which training never sees",
        "episodes": d.get("episodes_total"),
        "mean_success": d.get("mean_success"),
        "tasks": tasks,
    }
    (out / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    print(f"heldout: step {step}")


if __name__ == "__main__":
    main()
