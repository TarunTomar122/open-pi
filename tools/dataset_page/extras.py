# Adds what each set carries (layers), the arms and the grounding pool to docs/dataset.json.
import json, sys
from pathlib import Path
import pandas as pd

P = Path(sys.argv[1]) / "dataset.json"
d = json.load(open(P))
OUT = Path("out")

# share of episodes with 2+ phrasings of the instruction
para = {}
for x in d["sources"]:
    f = OUT / f"{x['key']}.parquet"
    t = pd.read_parquet(f)
    if "instructions" in t:
        para[x["key"]] = round(float(t["instructions"].map(lambda v: 0 if v is None or isinstance(v, str) else len(v)).ge(2).mean()), 3)
    else:
        para[x["key"]] = 0.0

# tries with a new Ai2 label, per community batch
relab = {k: int((pd.read_parquet(OUT / f"{k}.parquet")["label_source"] == "molmoact2").sum()) for k in ("so100_v1", "so100_v2")}

# reasoning chains: done / planned (status of the labelling job, 23 Dec 19:20 UTC; Bridge from progress.json)
REASON = {"bridge": ["done", 14264, None], "droid": ["running", 3134, 5000], "fractal": ["running", 3205, 4000],
          "fmb": ["planned", None, None], "hydra": ["planned", None, None], "molmoact_household": ["planned", None, None],
          "molmoact_tabletop": ["planned", None, None], "armnetbench": ["planned", None, None]}
WRIST_PENDING = {"so100_v2", "roboarena_fail"}
WRIST_DONE_HF = {"droid", "droid_fail"}              # sidecars on the Hub (open-pi-v2-droid-wrist, -droid-fail-wrist)
NO_WRIST = {"fractal", "bc_z"}
ACTION = {"bridge": "end-effector steps"}
for x in d["sources"]:
    k = x["key"]
    so = k.startswith("so100") or k.startswith("armnetbench")
    if x["wrist"] is not None: wr = ["yes", x["wrist"]]
    elif k in WRIST_DONE_HF: wr = ["yes", None]
    elif k in WRIST_PENDING: wr = ["making", None]
    elif k in NO_WRIST: wr = ["none", None]
    else: wr = ["not used", None]
    x["layers"] = {
        "wrist": wr,
        "video": "stored" if k == "bridge" else "online",
        "reasoning": REASON.get(k, ["none", None, None]),
        "paraphrases": para.get(k, 0.0),
        "relabelled": relab.get(k, 0),
        "outcome": "failure" if x["kind"] == "failure" else "success",
        "action": "joint positions" if so else "end-effector steps",
    }

d["arms"] = [
    {"robot": "WidowX", "arm": "WidowX 250", "joints": "6 joints + gripper", "base": "fixed, on a toy-kitchen or table", "arms": 1, "control": "end-effector steps"},
    {"robot": "Franka", "arm": "Franka Panda", "joints": "7 joints + gripper", "base": "fixed, on a table or a movable stand (DROID)", "arms": 1, "control": "end-effector steps"},
    {"robot": "Google robot", "arm": "Everyday Robots arm", "joints": "7 joints + gripper", "base": "on a mobile base; we use only its arm and gripper actions", "arms": 1, "control": "end-effector steps"},
    {"robot": "SO-100/101", "arm": "SO-100 and SO-101", "joints": "5 joints + gripper", "base": "fixed, clamped to a desk", "arms": 1, "control": "joint positions"},
]
d["grounding"] = [
    {"set": "MolmoAct traces", "what": "where the gripper should go next, as 5 points", "images": "robot frames (RT-1, Bridge, BC-Z)", "records": 1315118},
    {"set": "Robo2VLM", "what": "multiple-choice questions about robot scenes", "images": "robot frames", "records": 678082},
    {"set": "RoboPoint", "what": "point to an object or a free spot", "images": "rendered indoor scenes", "records": 370029},
    {"set": "GQA", "what": "short questions and object boxes", "images": "photos", "records": 300886},
    {"set": "RefSpatial 2D", "what": "spatial pointing and relations", "images": "photos", "records": 457694},
    {"set": "Localized Narratives", "what": "detailed captions and points", "images": "photos", "records": 805065},
]
d["reasoning_asof"] = "23 Dec 2026, 19:20 UK"
json.dump(d, open(P, "w"), indent=1)
print(para)
for x in d["sources"]:
    if x["key"] == "droid_fail" and not x["licence"]: x["licence"] = "CC BY 4.0"
json.dump(d, open(P, "w"), indent=1)
