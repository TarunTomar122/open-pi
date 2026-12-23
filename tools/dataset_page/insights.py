# Adds the numbers behind each finding on the page to docs/dataset.json, under "insights".
# Run after analyse.py and extras.py, from the folder that holds out/.
import collections, json, math, re, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
P = Path(sys.argv[1]) / "dataset.json"
D = json.load(open(P))
# analyse.py up to its first output: the tables, the skill rules and the robot names
exec((HERE / "analyse.py").read_text().split('out = {"generated"')[0])

demo = df[df["kind"] == "demo"]
lab = demo[demo["inst_l"] != ""].copy()
I = {}

# ---------- 1. new tasks per episode watched (the expected count in a random draw, exact formula) ----------
STEPS = [0, 100, 250, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
def lchoose(n, k): return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
def expected(sizes, n):
    N = sum(sizes)
    return sum(m * (1 - (math.exp(lchoose(N - s, n) - lchoose(N, n)) if N - s >= n else 0)) for s, m in collections.Counter(sizes).items())
I["discovery"] = {"episodes": STEPS, "distinct": {}}
for rt in ROBOTS:
    sizes = lab[lab["robot_type"] == rt]["inst_l"].value_counts().tolist()
    I["discovery"]["distinct"][rt] = [round(expected(sizes, n)) if n else 0 for n in STEPS]

# ---------- 2. the four simulator tasks inside Bridge ----------
b = lab[lab["source"] == "bridge"]["inst_l"]
BLOCK = r"(?:block|cube|brick|cuboid)"
TESTS = [
    ("Put the carrot on the plate", b.str.contains(r"\b(?:put|place|move)\b.*carrot.* on (?:the )?plate")),
    ("Put the spoon on the towel", b.str.contains(r"\bspoon (?:\w+ ){0,5}?(?:on|onto)(?: top of)?(?: the| a)?(?: \w+){0,2} (?:towel|cloth|napkin|rag)\b")
        & ~b.str.contains(r"next to|near|left|right|front|behind|^remove|off")),
    ("Stack the green block on the yellow block", b.str.contains(r"\b(?:put|place|move|pick|take back)\b.*\bgreen (?:\w+ )?" + BLOCK + r"(?: and (?:put|place) it)? on (?:the )?(?:top (?:of )?)?(?:the )?yellow")),
    ("Put the eggplant in the yellow basket", b.str.contains(r"eggplant.* in(?:to)? (?:the )?(?:yellow )?basket")),
]
f = lab[lab["source"] == "fractal"]["inst_l"]
I["exam"] = {"labelled": int(len(b)), "unlabelled": int((demo[demo["source"] == "bridge"]["inst_l"] == "").sum()),
             # who collected the ones without an instruction: a script, or a person driving the arm
             "scripted": int(((demo["source"] == "bridge") & (demo["inst_l"] == "") & (demo["src"] == "bridge_scripted")).sum()),
             "teleop": int(((demo["source"] == "bridge") & (demo["inst_l"] == "") & (demo["src"] == "bridge_teleop")).sum()),
             "tasks": [{"task": n, "tries": int(m.sum()), "wordings": int(b[m].nunique()), "top": b[m].value_counts().index[:3].tolist()} for n, m in TESTS],
             "eggplant": int(b.str.contains("eggplant").sum()), "yellow_basket": int(b.str.contains("yellow basket").sum()),
             "google_coke": int((f == "pick coke can").sum()), "google_near": int(f.str.contains(r"^move .* near ").sum())}
print(I["exam"])

# ---------- 3. objects and which robots touch them ----------
OBJ = """drawer bowl cup bag bottle chips sponge pot cloth block box apple rxbar towel eraser plate tray lid bin banana marker board
redbull coke pepsi sink 7up spoon mug pan shelf cube stove fridge fork lego cabinet door container burner basket pen button microwave
carrot tape oven knife spatula pawn faucet duck peach toaster dishwasher chair cable ball broccoli eggplant candle""".split()
SING = lambda w: "chips" if w in ("chip", "chips") else w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w
per = {}
for rt in ROBOTS:
    c = collections.Counter()
    for t, n in lab[lab["robot_type"] == rt]["inst_l"].value_counts().items():
        for w in {SING(w) for w in t.split()}: c[w] += n
    per[rt] = c
N = {rt: int((lab["robot_type"] == rt).sum()) for rt in ROBOTS}
I["objects"] = {"min_per_1000": 2, "list": sorted(
    [{"w": w, "n": sum(per[rt][w] for rt in ROBOTS), "rate": [round(1000 * per[rt][w] / N[rt], 1) for rt in ROBOTS]} for w in OBJ], key=lambda x: -x["n"])}
print(len(OBJ), "objects; all four:", [x["w"] for x in I["objects"]["list"] if min(x["rate"]) >= 2])
print("sets:", collections.Counter("".join(rt[0] if r >= 2 else "-" for rt, r in zip(ROBOTS, x["rate"])) for x in I["objects"]["list"]))

# ---------- 4. sentences two robots share (we ignore "the" and "a") ----------
bare = lambda t: " ".join(w for w in t.split() if w not in ("the", "a", "an"))
S = {rt: {bare(t) for t in lab[lab["robot_type"] == rt]["inst_l"].unique()} for rt in ROBOTS}
pairs = [[a, c, len(S[a] & S[c]), sorted(S[a] & S[c], key=len)[:3]] for i, a in enumerate(ROBOTS) for c in ROBOTS[i + 1:]]
allS = collections.Counter(t for rt in ROBOTS for t in S[rt])
I["sentences"] = {"distinct": len(allS), "shared": sum(v > 1 for v in allS.values()), "per_robot": {rt: len(S[rt]) for rt in ROBOTS}, "pairs": pairs,
                  "droid_paraphrased": next(x["layers"]["paraphrases"] for x in D["sources"] if x["key"] == "droid")}
def said(rt, t): return [t, int((lab[lab["robot_type"] == rt]["instruction"].str.lower() == t).sum())]
I["sentences"]["dialects"] = {"WidowX": said("WidowX", "put pear in bowl"), "Franka": said("Franka", "put the marker in the bowl"),
    "Google robot": said("Google robot", "place the bottle in the ceramic bowl"), "SO-100/101": said("SO-100/101", "grasp tape, place in bowl")}
print(I["sentences"])

# ---------- 5. who demonstrates each skill ----------
sk = lab.groupby(["skill", "robot_type"]).size().unstack(fill_value=0)
I["teachers"] = [{"skill": k, "n": [int(sk.loc[k].get(rt, 0)) for rt in ROBOTS]} for k, _ in SKILLS]
for x in I["teachers"]: print(x["skill"], x["n"], [round(100 * v / sum(x["n"])) for v in x["n"]])

# ---------- 6. how many 1.6-second plans a job takes ----------
CHUNK_S = 8 / 5  # 8 moves at 5 a second (stages/06-v2-data/sources.py)
hy = demo[demo["source"] == "hydra"]
med = lambda g: round(float(g["seconds"].median()), 1)
I["horizon"] = {"chunk_s": CHUNK_S, "all_median": med(demo), "jobs": [
    ["WidowX", "Normal WidowX recording", med(demo[demo["robot_type"] == "WidowX"])],
    ["SO-100/101", "Normal SO-100 recording", med(demo[demo["robot_type"] == "SO-100/101"])],
    ["Google robot", "Normal Google robot recording", med(demo[demo["robot_type"] == "Google robot"])],
    ["Franka", "Normal Franka recording", med(demo[demo["robot_type"] == "Franka"])],
    ["Franka", "Pouring (Franka)", med(lab[(lab["robot_type"] == "Franka") & (lab["skill"] == "Pour")])],
    ["Franka", "Making coffee (Franka)", med(hy[hy["inst_l"].str.contains("coffee")])],
    ["Franka", "Making toast (Franka)", med(hy[hy["inst_l"].str.contains("toast")])]]}
print(I["horizon"])

# ---------- 7 and 8. failures ----------
ra = df[df["source"] == "roboarena_fail"]
dr = demo[demo["source"] == "droid"]
BINS = list(range(0, 41, 2))
def hist(g):
    c = (g["seconds"] // 2).clip(upper=20).astype(int).value_counts()
    return [round(float(c.get(i, 0)) / len(g), 4) for i in range(21)]
ps = pd.to_numeric(ra["partial_success"], errors="coerce").dropna().sort_values()
an = df[df["source"].str.startswith("armnetbench")]
at = an.groupby(["inst_l", "kind"])["seconds"].median().unstack()
I["failing"] = {"bin_s": 2, "fail": hist(ra), "demo": hist(dr), "cap_s": round(400 / 15, 1), "cap_steps": 400, "at_cap": round(float((ra["length"] == 400).mean()), 3),
                "fail_median": med(ra), "demo_median": med(dr),
                "scores": [round(float(ps.iloc[int((i + 0.5) / 100 * len(ps))]), 2) for i in range(100)],
                "zero": round(float((ps == 0).mean()), 3), "half": round(float((ps >= 0.5).mean()), 3),
                "paired_tasks": int(len(at)), "paired_longer": int((at["failure"] > at["demo"]).sum()),
                "paired_good": int((an["kind"] == "demo").sum()), "paired_bad": int((an["kind"] == "failure").sum())}
print(I["failing"])

# ---------- 9. what the relabelling did ----------
so = df[df["source"].isin(["so100_v1", "so100_v2"])]
r = so[so["label_source"] == "molmoact2"].copy()
r["old"] = r["instruction_orig"].fillna("").str.strip()
col = r"\b(?:" + "|".join(COLOURS) + r")\b"
fans = []
for o in ("stack the balls on top of each other", "grasp a lego block and put it in the bin", "pick up the cube and place it on the black circle"):
    v = r[r["old"].str.lower() == o]["instruction"].str.lower().value_counts()
    fans.append({"old": o, "tries": int(v.sum()), "new": int(v.size), "top": [[t, int(n)] for t, n in v.items() if len(t) <= 84][:9]})
I["relabel"] = {"tries": int(len(r)), "all": int(len(so)), "old": int(r["old"].str.lower().nunique()), "new": int(r["inst_l"].nunique()),
                "colour_old": round(float(r["old"].str.lower().str.contains(col).mean()), 3), "colour_new": round(float(r["inst_l"].str.contains(col).mean()), 3), "fans": fans}
print(json.dumps(I["relabel"], indent=1))

D["insights"] = I
json.dump(D, open(P, "w"), indent=1)
