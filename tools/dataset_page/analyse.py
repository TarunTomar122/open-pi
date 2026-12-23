# Builds docs/dataset.json (and copies thumbnails) from the extracted v2 episode tables.
import json, re, shutil, sys, collections
from pathlib import Path
import pandas as pd

OUT = Path("out"); DOCS = Path(sys.argv[1])
summ = json.load(open(OUT / "summary.json")); summ.update(json.load(open(OUT / "summary-bridge.json")))

SRC = {  # name: (display, robot type, arm model, kind, mix share of all robot draws in the main mix)
    "bridge": ("Bridge V2", "WidowX", "WidowX 250", "demo", 0.30),
    "droid": ("DROID", "Franka", "Franka Panda", "demo", 0.19),
    "fractal": ("RT-1 (Fractal)", "Google robot", "Everyday Robots arm", "demo", 0.13),
    "bc_z": ("BC-Z", "Google robot", "Everyday Robots arm", "demo", 0.06),
    "taco_play": ("TACO Play", "Franka", "Franka Panda", "demo", 0.03),
    "so100_v1": ("SO-100 community, batch 1", "SO-100/101", "SO-100", "demo", 0.05),
    "so100_v2": ("SO-100 community, batch 2", "SO-100/101", "SO-100", "demo", 0.05),
    "molmoact_household": ("MolmoAct Household", "Franka", "Franka Panda", "demo", 0.05),
    "molmoact_tabletop": ("MolmoAct Tabletop", "Franka", "Franka Panda", "demo", 0.025),
    "fmb": ("FMB", "Franka", "Franka Panda", "demo", 0.025),
    "hydra": ("Stanford HYDRA", "Franka", "Franka Panda", "demo", 0.02),
    "armnetbench": ("ArmNetBench", "SO-100/101", "SO-101", "demo", 0.01),
    "droid_fail": ("DROID failures", "Franka", "Franka Panda", "failure", 0.075),
    "roboarena_fail": ("RoboArena failures", "Franka", "Franka Panda", "failure", 0.03),
    "armnetbench_fail": ("ArmNetBench failures", "SO-100/101", "SO-101", "failure", 0.015),
}
ROBOTS = ["WidowX", "Franka", "Google robot", "SO-100/101"]

# Skills: first rule that matches the instruction wins, so order matters (specific before generic).
SKILLS = [
    ("Fold or unfold", r"\b(un)?fold"),
    ("Pour", r"\bpour"),
    ("Wipe or clean", r"\b(wipe|clean|sweep|scrub|brush|dust)"),
    ("Stack", r"\b(stack|unstack)"),
    ("Insert or plug", r"\b(insert|plug|peg|slot)"),
    ("Open", r"\bopen"),
    ("Close", r"\b(close|shut)"),
    ("Turn, flip or rotate", r"\b(turn|flip|rotate|twist|spin|unscrew|screw)"),
    ("Press or switch", r"\b(press|push (the |a )?button|switch|toggle|click)"),
    ("Push, pull or slide", r"\b(push|pull|slide|drag|knock|move .* (left|right|forward|backward|closer|away))"),
    ("Pick and place", r"\b(put|place|move|pick|take|transfer|drop|set|bring|relocate|remove|grab|grasp|lift|get|sort|hand|throw|toss|stand|hang|raise|fetch)"),
]
STOP = set("""a an the to of in on into onto from and or with it its then at by for up down off out over under
this that these those is are be some any all side top bottom left right front back middle center centre next near
inside outside towards toward away closer far end place put move pick take grasp grab lift up set drop open close
turn push pull slide wipe stack pour fold unfold insert rotate flip press remove bring transfer get one two three
other another small big large little tiny upper lower table surface counter robot arm gripper object objects item items
it them there here area spot position location slightly back so make sure while just can should using use ceramic plastic upright wooden metal empty glass paper stuffed toy colored coloured shaped round square robotic highlighted squares pieces corner indicated first second third piece""".split())
COLOURS = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "white", "black", "brown", "grey", "gray", "silver"]

def skill(text):
    t = (text or "").lower()
    for name, pat in SKILLS:
        if re.search(pat, t): return name
    return "Other"

rows = []
for s, meta in SRC.items():
    p = OUT / f"{s}.parquet"
    if not p.exists(): print("missing", s); continue
    d = pd.read_parquet(p)
    d["source"] = s
    if s == "bridge":
        d["fps"] = 5.0; d["robot_model"] = "widowx"
    d["fps"] = pd.to_numeric(d["fps"], errors="coerce")
    d["length"] = pd.to_numeric(d["length"], errors="coerce")
    rows.append(d)
df = pd.concat(rows, ignore_index=True)
df["robot_type"] = df["source"].map(lambda s: SRC[s][1])
df["kind"] = df["source"].map(lambda s: SRC[s][3])
df["seconds"] = df["length"] / df["fps"]
df["instruction"] = df["instruction"].fillna("").astype(str).str.strip()
df["inst_l"] = df["instruction"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
df["skill"] = df["instruction"].map(skill)
df["words"] = df["inst_l"].str.split().map(len)
has = df["inst_l"] != ""

out = {"generated": pd.Timestamp.now("UTC").strftime("%d %b %Y"), "robots": ROBOTS, "skills": [n for n, _ in SKILLS] + ["Other"]}

# Totals
out["totals"] = {
    "episodes": int(len(df)), "hours": round(float(df["seconds"].sum() / 3600), 1),
    "sources": int(df["source"].nunique()), "robot_types": len(ROBOTS),
    "unique_instructions": int(df.loc[has, "inst_l"].nunique()),
    "failures": int((df["kind"] == "failure").sum()),
    "community_sets": int(df.loc[df["source"].str.startswith("so100"), "set"].nunique()),
    "days_of_robot_time": round(float(df["seconds"].sum() / 86400), 1),
}

# Per source
src = []
for s, g in df.groupby("source", sort=False):
    disp, rt, arm, kind, mix = SRC[s]
    info = summ.get(s, {}).get("info.json", {})
    wr = summ.get(s, {}).get("wrist.json")
    src.append({"key": s, "name": disp, "robot": rt, "arm": arm, "kind": kind, "mix": mix,
                "episodes": int(len(g)), "hours": round(float(g["seconds"].sum() / 3600), 1),
                "median_s": round(float(g["seconds"].median()), 1),
                "unique_instructions": int(g.loc[g["inst_l"] != "", "inst_l"].nunique()),
                "wrist": round(wr["coverage"], 2) if wr else None,
                "licence": (info.get("licence") or ("CC BY 4.0" if s == "bridge" else "")).split(" (")[0]})
tot_h = sum(x["hours"] for x in src)
for x in src: x["hours_share"] = round(x["hours"] / tot_h, 4)
out["sources"] = src

# Per robot type
rob = []
for rt in ROBOTS:
    g = df[df["robot_type"] == rt]
    rob.append({"robot": rt, "episodes": int(len(g)), "hours": round(float(g["seconds"].sum() / 3600), 1),
                "unique_instructions": int(g.loc[g["inst_l"] != "", "inst_l"].nunique()),
                "sources": int(g["source"].nunique()), "mix": round(sum(SRC[s][4] for s in g["source"].unique()), 3),
                "median_s": round(float(g["seconds"].median()), 1),
                "median_words": int(g.loc[g["inst_l"] != "", "words"].median())})
out["robot_types"] = rob

# Skills x robot type (share of episodes with an instruction, demos and failures together)
sk = df[has].groupby(["robot_type", "skill"]).size().unstack(fill_value=0)
out["skill_matrix"] = {rt: {k: int(sk.loc[rt].get(k, 0)) for k in out["skills"]} for rt in ROBOTS}
out["skill_totals"] = {k: int(df.loc[has & (df["skill"] == k)].shape[0]) for k in out["skills"]}
out["skill_unique"] = {k: int(df.loc[has & (df["skill"] == k), "inst_l"].nunique()) for k in out["skills"]}
# examples per skill (unique, readable, from different robots)
ex = {}
for k in out["skills"]:
    g = df[has & (df["skill"] == k) & df["words"].between(3, 14)].drop_duplicates("inst_l")
    picks = []
    for rt in ROBOTS:
        h = g[g["robot_type"] == rt]
        if len(h): picks += h.sample(min(2, len(h)), random_state=1)["instruction"].tolist()
    ex[k] = picks[:6]
out["skill_examples"] = ex

# Objects: noun-ish words
def words(series):
    c = collections.Counter()
    for t in series:
        seen = set()
        for w in t.split():
            if len(w) < 3 or w in STOP or w in COLOURS or w.isdigit(): continue
            if re.fullmatch(SKILLS[-1][1].replace(r"\b", "^") + ".*", w): continue
            if w in seen: continue
            seen.add(w); c[w] += 1
    return c
VERBISH = re.compile(r"^(put|place|move|pick|take|open|close|push|pull|slide|wipe|stack|pour|fold|unfold|insert|rotate|flip|press|turn|grasp|grab|lift|drop|remove|bring|transfer|knock|hang|sort|clean|picking|placing|moving|putting|grasping|reach|reaching|hold|holding|release|position|located|then|again|carefully|gently|positioned|onto|place|lifting)$")
def objs(series, n):
    c = words(series)
    return [[w, k] for w, k in c.most_common(400) if not VERBISH.match(w)][:n]
out["objects_all"] = objs(df.loc[has & (df["kind"] == "demo"), "inst_l"], 40)
out["objects_by_robot"] = {rt: objs(df.loc[has & (df["robot_type"] == rt) & (df["kind"] == "demo"), "inst_l"], 12) for rt in ROBOTS}
colc = collections.Counter()
for t in df.loc[has, "inst_l"]:
    for w in set(t.split()):
        if w in COLOURS: colc["grey" if w == "gray" else w] += 1
out["colours"] = colc.most_common()

# Episode length histograms (seconds, 2 s bins up to 60, rest in the last bin), demos only
bins = list(range(0, 62, 2))
dur = {}
for rt in ROBOTS:
    g = df[(df["robot_type"] == rt) & (df["kind"] == "demo")]["seconds"].clip(upper=60.99)
    h = pd.cut(g, bins=bins + [1e9], right=False).value_counts(sort=False)
    dur[rt] = [int(v) for v in h.values]
out["duration_bins"] = bins; out["duration"] = dur

# Instruction length
wl = {}
for rt in ROBOTS:
    g = df[has & (df["robot_type"] == rt)]["words"].clip(upper=30)
    wl[rt] = [int((g == i).sum()) for i in range(1, 31)]
out["words_hist"] = wl

# Repetition: share of episodes covered by the top 10 instructions per robot
rep = {}
for rt in ROBOTS:
    g = df[has & (df["robot_type"] == rt) & (df["kind"] == "demo")]["inst_l"].value_counts()
    rep[rt] = {"top10_share": round(float(g.head(10).sum() / g.sum()), 3),
               "once_share": round(float((g == 1).sum() / len(g)), 3),
               "top": [[k, int(v)] for k, v in g.head(5).items()]}
out["repetition"] = rep

# Failures
fail = {}
ra = df[df["source"] == "roboarena_fail"].copy()
if len(ra):
    ra["partial_success"] = pd.to_numeric(ra["partial_success"], errors="coerce")
    ps = ra["partial_success"].dropna()
    fail["roboarena_partial"] = [int(((ps >= a) & (ps < a + 0.1 if a < 0.9 else ps <= 1.0)).sum()) for a in [i / 10 for i in range(10)]]
    fail["roboarena_policies"] = int(ra["policy_name"].nunique())
    fail["roboarena_top_tasks"] = [[k, int(v)] for k, v in ra["inst_l"].value_counts().head(8).items()]
fail["by_source"] = {s: int((df["source"] == s).sum()) for s in ("droid_fail", "roboarena_fail", "armnetbench_fail")}
fail["skills"] = {k: int(((df["kind"] == "failure") & (df["skill"] == k)).sum()) for k in out["skills"]}
fail["demo_skills"] = {k: int(((df["kind"] == "demo") & has & (df["skill"] == k)).sum()) for k in out["skills"]}
out["failures"] = fail

# SO-100 community
so = df[df["source"].isin(["so100_v1", "so100_v2"])]
ls_ = so["label_source"].fillna("original").value_counts()
bad = so[(so["label_source"].fillna("original") == "original") & (so["words"] <= 2)]["instruction"].drop_duplicates().head(8).tolist()
rel = so[so["label_source"].fillna("") != "original"][["instruction_orig", "instruction"]].drop_duplicates("instruction_orig")
rel = rel[rel["instruction_orig"].str.len() < 40].sample(min(5, len(rel)), random_state=3).values.tolist() if len(rel) else []
per_set = so.groupby("set").size()
out["so100"] = {"sets": int(so["set"].nunique()), "contributors": int(so["set"].str.split("/").str[0].nunique()),
                "episodes": int(len(so)), "label_source": {k: int(v) for k, v in ls_.items()},
                "median_episodes_per_set": int(per_set.median()), "max_episodes_per_set": int(per_set.max()),
                "bad_label_examples": bad, "relabel_examples": rel}

# Bridge scenes
br = df[df["source"] == "bridge"]
out["bridge"] = {"scenes": int(br["scene_group"].nunique()), "environments": int(br["env_key"].nunique()),
                 "no_instruction": int((br["inst_l"] == "").sum())}

# Fun facts
dm = df[has & (df["kind"] == "demo")]
longest = dm.loc[dm["words"].idxmax()]
out["facts"] = {
    "longest_instruction": {"text": longest["instruction"], "words": int(longest["words"]), "source": SRC[longest["source"]][0]},
    "longest_episode_min": round(float(df["seconds"].max() / 60), 1),
    "longest_episode_source": SRC[df.loc[df["seconds"].idxmax(), "source"]][0],
    "shortest_median": min(src, key=lambda x: x["median_s"])["name"],
    "most_common": [[k, int(v)] for k, v in dm["inst_l"].value_counts().head(10).items()],
}

# Thumbnails
tdir = DOCS / "assets" / "dataset"; tdir.mkdir(parents=True, exist_ok=True)
gal = []
for s in SRC:
    for t in summ.get(s, {}).get("thumbs", [])[:4]:
        shutil.copy(OUT / "thumbs" / t["file"], tdir / t["file"])
        gal.append({"src": SRC[s][0], "robot": SRC[s][1], "kind": SRC[s][3], "img": f"assets/dataset/{t['file']}", "text": t["instruction"]})
out["gallery"] = gal

json.dump(out, open(DOCS / "dataset.json", "w"), indent=1)
print(json.dumps(out["totals"]), json.dumps(out["robot_types"]))
print(out["skill_totals"]); print(out["objects_all"][:25]); print(out["colours"][:6]); print(out["so100"]["label_source"], out["so100"]["sets"])
print(out["facts"]); print(out["repetition"])
