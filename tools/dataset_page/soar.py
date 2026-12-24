# Adds SOAR and the final failure shares to docs/dataset.json. Run last, after insights.py.
# SOAR's numbers come from docs/pilots/2026-12-24-soar.md (11,038 episodes, 1,129,253 frames at 5 Hz).
# The shares are FAILURE_MIX in stages/06-v2-data/v2_frames.py on the v2 branches.
import json, sys
from pathlib import Path

P = Path(sys.argv[1]) / "dataset.json"
D = json.load(open(P))
FAIL = {"droid_fail": 0.055, "soar": 0.035, "roboarena_fail": 0.015, "armnetbench_fail": 0.015}
D["sources"] = [s for s in D["sources"] if s["key"] != "soar"]
D["sources"].append({"key": "soar", "name": "SOAR", "robot": "WidowX", "arm": "WidowX 250", "kind": "pairs",
                     "episodes": 11038, "failures": 5519, "hours": round(1129253 / 5 / 3600, 1),
                     "licence": "used with approval, not shared"})
demo = sum(s["mix"] for s in D["sources"] if s["kind"] == "demo")
for s in D["sources"]:
    s["mix"] = FAIL.get(s["key"], s.get("mix"))
    s["training_share"] = round(s["mix"] / demo * (1 - sum(FAIL.values())) if s["kind"] == "demo" else s["mix"], 4)
D["totals_with_soar"] = {"episodes": sum(s["episodes"] for s in D["sources"]),
                         "hours": round(sum(s["hours"] for s in D["sources"]), 1),
                         "failures": D["totals"]["failures"] + 5519}
D["reasoning"] = {"bridge": {"chains": 14264, "episodes": 25209, "keyframes": 235580},
                  "droid": {"chains": 4815, "episodes": 4815, "keyframes": 101566},
                  "fractal": {"chains": 3946, "episodes": 3946, "keyframes": 82832}}
json.dump(D, open(P, "w"), ensure_ascii=False, indent=1)
print(D["totals_with_soar"], {s["key"]: s["training_share"] for s in D["sources"]})
