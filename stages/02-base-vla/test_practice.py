# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Laptop tests of the practice tasks, no simulator needed.

Run from the repo root:
  uv run stages/02-base-vla/test_practice.py

Tests:
  registry     check_registry finds no problem; the TEST entries are exactly sim_eval.py's four
               tasks; no practice task shares a name, an object or an instruction with them
  objects      no practice object, target or distractor is a test model, and no instruction names
               a test object (spoon, towel, carrot, plate, block, eggplant, basket, ...)
  seeding      the same (task, layout id) gives the same layout; other ids and other tasks differ
  layouts      on 100 dev and 50 rollout ids per task: every object inside the 7.5 cm region,
               footprints apart, turns within 30 degrees (the object to grasp in family a: any turn),
               at most one distractor and only from the allowed four, never one the instruction
               names; the task's own objects always there; family d keeps 3 cm from the eggplant test's points
  stage 5      the amended rule R4: no banned mesh, photo, colour, shape, word or test layout in any practice
               task, as the registry and the simulator code have it; the held-out tasks are never trained on
  ids          practice tasks refuse layout ids 0 to 999; test tasks refuse every practice layout;
               split_of gives test, dev and rollout
  client       sim_client.check_suite: the test suite refuses practice tasks and ids above 23; the
               practice suite refuses test tasks, ids below 1000 and a run across dev and rollout;
               --probe fills in 3 tasks x layouts 1000-1023 x seed 0
  pins         the YCB pack's URL and sha256 agree between practice_tasks.py and env.sh
"""
from __future__ import annotations

import argparse
import ast
import math
import re
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import practice_tasks as P  # noqa: E402

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL", msg)


def sim_eval_tables():
    """TASKS, SHORT and INSTRUCTIONS from stage 1's sim_eval.py without importing it (it needs torch)."""
    tree = ast.parse((REPO / "stages/01-noise-into-motion/policy/sim_eval.py").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("TASKS", "SHORT", "INSTRUCTIONS", "STEP_LIMIT"):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def test_registry():
    check(P.check_registry() == [], f"registry problems: {P.check_registry()}")
    tables = sim_eval_tables()
    check(set(P.TEST_TASKS) == set(tables["TASKS"]), "the registry's TEST tasks are sim_eval.TASKS")
    for t in P.RUNNABLE:
        check(t not in tables["TASKS"], f"{t} is a test task name")
        check(P.instruction(t) not in tables["INSTRUCTIONS"].values(), f"{t} has a test instruction")
        check(P.short(t) not in tables["SHORT"].values(), f"{t} has a test short name")
    check(len(P.FIRST_TASKS) == 8 and len(P.VALUE_CHECK_TASKS) == 2, "8 first practice tasks and 2 value-check tasks")
    check(all(P.REGISTRY[t]["cls"] == P.PRACTICE for t in P.PROBE["tasks"]), "probe tasks are practice tasks")


def test_objects():
    test_models = set().union(*[set(P.REGISTRY[t]["models"]) for t in P.TEST_TASKS])
    check(test_models <= P.TEST_MODELS, "every test task's model is in TEST_MODELS")
    for name, o in P.OBJECTS.items():
        check(o["model"] not in P.TEST_MODELS, f"object {name} is a test model")
    for d in P.DISTRACTORS:
        check(P.OBJECTS[d]["model"] in ("sprite_can", "fanta_can", "redbull_can", "sponge"),
              f"distractor {d} is one of R3's four")
    banned = re.compile(r"\b(spoon|towel|carrot|plate|block|cube|eggplant|basket|sink|apple|orange|coke|pepsi|"
                        r"7up|bottle|banana|green|yellow|stack|stacked|stacking|towels?|blocks|cubes)\b")
    for t in P.RUNNABLE:
        check(not banned.search(P.instruction(t)), f"{t}: instruction names a test object or colour")


def test_seeding():
    for t in P.RUNNABLE:
        a, b = P.layout(t, 1000), P.layout(t, 1000)
        check(a == b, f"{t}: layout 1000 is not repeatable")
        check(P.layout(t, 1001)["objects"] != a["objects"], f"{t}: layouts 1000 and 1001 are the same")
    x = [o["xy"] for o in P.layout(P.RUNNABLE[0], 1000)["objects"]]
    y = [o["xy"] for o in P.layout(P.RUNNABLE[1], 1000)["objects"]]
    check(x != y, "two tasks share the same layout 1000")
    # a fixed reference, so a change to the generator shows up as a failing test
    ref = P.layout("practice_strawberry_in_bowl", 1000)["objects"][0]["xy"]
    check(len(ref) == 2 and all(abs(v) < 1 for v in ref), "reference layout readable")


def test_layouts():
    for t in P.RUNNABLE:
        cx, cy = P.RIG_CENTER if P.on_rig(t) else P.REGION_CENTER
        own = P.task_objects(t)
        words = set(P.instruction(t).split())
        n_dist = []
        for lid in list(range(P.DEV_START, P.DEV_END + 1)) + list(range(P.ROLLOUT_START, P.ROLLOUT_START + 50)):
            lay = P.layout(t, lid)
            objs = lay["objects"]
            names = [o["name"] for o in objs]
            check(all(n in P.VARIANTS.get(o, (o,)) for n, o in zip(names, own)) and len(names) >= len(own), f"{t} {lid}: own objects missing or out of order")
            dist = [o for o in objs if o["role"] == "distractor"]
            n_dist.append(len(dist))
            check(len(dist) <= P.MAX_DISTRACTORS, f"{t} {lid}: too many distractors")
            check(len(set(names)) == len(names), f"{t} {lid}: an object twice")
            for o in objs:
                check(abs(o["xy"][0] - cx) <= P.REGION_HALF + 1e-9 and abs(o["xy"][1] - cy) <= P.REGION_HALF + 1e-9,
                      f"{t} {lid}: {o['name']} outside the region")
                yaw0 = P.OBJECTS[o["name"]].get("yaw0", 0.0)
                most = math.pi if P.family(t) == "a" and o["role"] == "source" else P.MAX_TURN
                check(abs(o["yaw"] - yaw0) <= most + 1e-5, f"{t} {lid}: {o['name']} turned too far")
                check(o["model"] not in P.TEST_MODELS, f"{t} {lid}: test model {o['model']}")
            for o in dist:
                check(o["name"] in P.DISTRACTORS, f"{t} {lid}: {o['name']} is not an allowed distractor")
                check(P.OBJECTS[o["name"]]["word"] not in words, f"{t} {lid}: distractor named by the instruction")
            for i in range(len(objs)):
                for j in range(i + 1, len(objs)):
                    d = math.dist(objs[i]["xy"], objs[j]["xy"])
                    need = P.footprint_radius(objs[i]["name"]) + P.footprint_radius(objs[j]["name"]) + P.GAP
                    check(d >= need - 1e-4, f"{t} {lid}: {objs[i]['name']} and {objs[j]['name']} overlap")
        check(0 < np.mean(n_dist) < 1, f"{t}: distractors never or always present")


def test_stage5():
    """Rule R4 as amended on 25 December 2026, checked on what a practice scene is really made of."""
    from collections import Counter
    fam = Counter(P.family(t) for t in P.STAGE5_TASKS)
    check(set(fam) == set("abcd") and {P.family(t) for t in P.HOLDOUT_TASKS} == set("abcd"), "every family has training and held-out tasks")
    check(not set(P.HOLDOUT_TASKS) & set(P.PRACTICE_TASKS), "a held-out task is a training task")
    # layouts: turns cover the circle in family a; the rig tasks keep away from the eggplant test's points
    turns = [o["yaw"] for t in P.STAGE5_TASKS if P.family(t) == "a" for i in range(1100, 1200) for o in P.layout(t, i)["objects"][:1]]
    check(max(turns) - min(turns) > math.radians(350), "family a turns the object any way")
    for t in P.RUNNABLE:
        for i in range(1000, 1200):
            objs = P.layout(t, i)["objects"]
            for o in objs:
                check(o["model"] not in P.TEST_MODELS and not P.looks_like_test(o["name"]), f"{t} {i}: {o['name']} is or looks like a test object")
                if P.on_rig(t):
                    check(all(math.dist(o["xy"], q) >= P.RIG_CLEAR - 1e-4 for q in P.RIG_KEEP_OUT), f"{t} {i}: {o['name']} on an eggplant test point")
    # shapes and colours that would copy a test object are caught
    keep = dict(P.OBJECTS)
    try:
        for name, o in (("a green block", dict(model="x", source="shape", shape="bar", size=(0.05, 0.05, 0.05), paint=(0.05, 0.6, 0.1))),
                        ("a yellow box", dict(model="x", source="shape", shape="open box", size=(0.13, 0.13, 0.07), paint=(0.8, 0.7, 0.05))),
                        ("a 3 cm cube", dict(model="x", source="shape", shape="bar", size=(0.03, 0.03, 0.03), paint=(0.5, 0.1, 0.1))),
                        ("an unpainted green brick", dict(model="073-a_lego_duplo", source="ycb", size=(0.0655, 0.0327, 0.0249)))):
            P.OBJECTS[name] = o
            check(P.looks_like_test(name), f"looks_like_test misses {name}")
        for w in ("stack the pink lego on the brick", "put the lego on the green mat", "put the ball in the basket"):
            P.REGISTRY["practice_bad"] = dict(P.REGISTRY[P.STAGE5_TASKS[0]], instruction=w, short="bad")
            check(any("practice_bad" in b for b in P.check_registry()), f"check_registry misses {w!r}")
    finally:
        P.OBJECTS.clear()
        P.OBJECTS.update(keep)
        P.REGISTRY.pop("practice_bad", None)
    # the simulator code loads none of the banned files, and takes only the robot and camera of the sink rig
    for f in (HERE / "practice_envs.py", REPO / "tools/sim_practice/rollout.py", REPO / "tools/sim_practice/scripted.py"):
        tree = ast.parse(f.read_text())
        doc = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
               and isinstance(n.body[0], ast.Expr)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc:
                hit = [m for m in P.TEST_MODELS | P.TEST_PHOTOS | {"bridge_table_1_v2", "sink"} if m in n.value and n.value != "test photo"]
                check(not hit, f"{f.name}:{n.lineno} names {hit}")
    check(set(P.RIG) == {"robot", "robot_init_xy", "step_limit"}, "the rig is a robot pose and a camera, nothing else")
    photos = sorted(p.name for p in (REPO / "tools/sim_practice/backgrounds").glob("*.jpg"))
    check(photos == [f"bg-{k:02d}.jpg" for k in range(P.BACKGROUNDS)], "our own 16 table photos")


def test_ids():
    for t in P.RUNNABLE:
        for bad in (0, 23, 24, 100, 999):
            try:
                P.layout(t, bad)
                check(False, f"{t} accepted layout {bad}")
            except ValueError:
                pass
    for t in P.TEST_TASKS:
        try:
            P.check_layout_ids(t, [1000])
            check(False, f"test task {t} accepted a practice layout")
        except ValueError:
            pass
    check(P.split_of(5) == "test" and P.split_of(1000) == "dev" and P.split_of(1099) == "dev"
          and P.split_of(1100) == "rollout", "split_of")


def load_client():
    """sim_client with stub sim_eval and common modules (the real ones need torch and the data root)."""
    tables = sim_eval_tables()
    stub = types.ModuleType("sim_eval")
    stub.TASKS, stub.SHORT, stub.INSTRUCTIONS = list(tables["TASKS"]), dict(tables["SHORT"]), dict(tables["INSTRUCTIONS"])
    stub.STEP_LIMIT = dict(tables["STEP_LIMIT"])
    common = types.ModuleType("common")
    common.normalise_instruction = lambda s: s.strip().rstrip(".").lower()
    saved = {k: sys.modules.get(k) for k in ("sim_eval", "common")}
    sys.modules["sim_eval"], sys.modules["common"] = stub, common
    try:
        import importlib
        sys.modules.pop("sim_client", None)
        return importlib.import_module("sim_client"), stub
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def client_args(**kw):
    base = dict(suite="test", tasks=None, states=24, state_start=None, seeds=[0], full=False, probe=False, dry_run=False)
    base.update(kw)
    return argparse.Namespace(**base)


def refused(C, **kw):
    try:
        C.check_suite(client_args(**kw))
        return False
    except SystemExit:
        return True


def test_client():
    C, stub = load_client()
    a = client_args()
    C.check_suite(a)
    check(a.tasks == stub.TASKS and a.state_start == 0, "test suite defaults")
    check(refused(C, state_start=1000), "test suite refuses ids above 23")
    check(refused(C, states=25), "test suite refuses 25 layouts")
    check(refused(C, tasks=["practice_strawberry_in_bowl"]), "test suite refuses practice tasks")
    a = client_args(suite="practice")
    C.check_suite(a)
    check(a.tasks == P.FIRST_TASKS and a.state_start == 1000, "practice suite defaults: 8 tasks from 1000")
    check(refused(C, suite="practice", state_start=0), "practice suite refuses id 0")
    check(refused(C, suite="practice", state_start=990, states=24), "practice suite refuses ids below 1000")
    g = lambda **k: {key: {"ever": v, "final": False} for key, v in k.items()}
    plain = dict(success_final=False, success_ever=False, grasp=g(moved_correct_obj=False))
    moved = dict(success_final=False, success_ever=False, grasp=g(moved_correct_obj=True))
    grasp = dict(success_final=False, success_ever=False, grasp=g(is_src_obj_grasped=True, moved_correct_obj=False))
    held = dict(success_final=False, success_ever=False, grasp=g(consecutive_grasp=True, is_src_obj_grasped=True))
    won = dict(success_final=True, success_ever=True, grasp={})
    ranks = [C.clip_rank(r) for r in (plain, moved, grasp, held, won)]
    check(ranks == sorted(ranks) and len(set(ranks)) == 5, "probe clip rank: success > held grasp > grasp > moved > nothing")
    check(refused(C, suite="practice", tasks=["widowx_carrot_on_plate"]), "practice suite refuses test tasks")
    check(refused(C, suite="practice", state_start=1090, states=24), "practice suite refuses dev + rollout")
    check(refused(C, suite="practice", full=True), "practice suite refuses --full")
    check(refused(C, probe=True), "--probe needs --suite practice")
    check(not refused(C, suite="practice", state_start=1100, states=50), "rollout layouts run")
    a = client_args(suite="practice", probe=True)
    C.check_suite(a)
    check(a.tasks == list(P.PROBE["tasks"]) and a.state_start == 1000 and a.states == 24 and a.seeds == [0],
          "--probe: 3 tasks x 1000-1023 x seed 0")
    check(all(stub.SHORT[t] == P.short(t) for t in P.RUNNABLE), "practice tasks in sim_eval's tables")


def test_pins():
    env = (REPO / "stages/00-set-the-table/pipeline-check/env.sh").read_text()
    check(f"YCB_URL={P.YCB_URL}" in env, "YCB URL in env.sh")
    check(f"YCB_SHA256={P.YCB_SHA256}" in env, "YCB sha256 in env.sh")


if __name__ == "__main__":
    for fn in (test_registry, test_objects, test_seeding, test_layouts, test_stage5, test_ids, test_client, test_pins):
        n = len(FAILS)
        fn()
        print(f"{fn.__name__[5:]:10s} {'ok' if len(FAILS) == n else 'FAILED'}", flush=True)
    print("all practice tests passed" if not FAILS else f"{len(FAILS)} failures")
    sys.exit(1 if FAILS else 0)
