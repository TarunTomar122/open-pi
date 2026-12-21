"""The practice task list: WidowX tasks of our own, kept apart from the four test tasks.

The four standard SimplerEnv WidowX tasks (spoon on towel, carrot on plate, green block on
yellow block, eggplant in basket) have only 24 layouts each and those are the test layouts, so
we cannot tune or collect rollouts on them. These practice tasks give us that room. They run in
the same simulator as the test tasks (the original SimplerEnv: ManiSkill2_real2sim on SAPIEN 2),
in the same flat-table scene with the same background photo, robot, camera, control mode,
action space and 60-step limit, so a policy runs on them unchanged. Only the objects differ:
YCB scans (strawberry, marker, Duplo brick, golf ball, bowl, purple and blue cups, sponge) that no test task
uses, plus SimplerEnv's own soda cans and sponge as distractors.

This file is plain Python and numpy (no simulator), so the laptop tests can check it. It holds:
  REGISTRY      every task with its class: TEST, PRACTICE or VALUE-CHECK (docs/evaluation.md 4.8)
  layout()      the starting layout of a practice task for a layout id, from a generator seeded
                on (task, layout id) only
  check_layout_ids(), check_registry()  the rules that keep practice and test apart
practice_envs.py builds the scenes in the simulator from these entries; sim_client.py runs them
with --suite practice.

Layout ids (docs/evaluation.md, R2): test layouts are ids 0 to 999 (the four standard tasks only
have 0 to 23). Practice layouts start at 1000: ids 1000 to 1099 are the dev split (tuning, the
grasp probe, raw against EMA weights, chunk settings); ids 1100 and up are for rollouts that
training may read (stage 5). A practice task refuses any id below 1000.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

# ---------- Layout id ranges ----------
TEST_MAX_ID = 999            # test layouts: 0 ... 999 (standard tasks 0 ... 23)
DEV_START, DEV_END = 1000, 1099    # practice dev split: tuning and probes
ROLLOUT_START = 1100         # practice rollouts that training may read
LAYOUT_SALT = "open-pi1 practice layouts v1"

# ---------- Scene (the flat-table test scene, unchanged) ----------
SCENE = dict(scene_name="bridge_table_1_v1", overlay="real_inpainting/bridge_real_eval_1.png",
             robot="widowx", robot_init_xy=(0.147, 0.028), control_freq=5, sim_freq=500,
             control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos")
REGION_CENTER = (-0.16, 0.00)    # the standard tasks' layout centre
REGION_HALF = 0.075              # R4: practice position half-size at most 7.5 cm
MAX_TURN = math.radians(30)      # R4: turns at most +-30 degrees from the object's usual yaw
STEP_LIMIT = 60

# ---------- Assets ----------
# YCB object scans as converted for ManiSkill2 (haosulab/ManiSkill2 on Hugging Face, a pinned
# revision). YCB models: CC BY 4.0 (ycbbenchmarks.com; Calli et al. 2015).
YCB_URL = ("https://huggingface.co/datasets/haosulab/ManiSkill2/resolve/"
           "a1988e0918a9a1f2a9cb46ad7984efc3d422ac63/data/mani_skill2_ycb.zip")
YCB_SHA256 = "1551724fd1ac7bad9807ebcf46dd4a788caed5c9499c1225b9bfa080ffbefcb3"

# Every object a practice scene may hold. size: bounding box in metres (x, y, z) as the asset's
# info file gives it, at rest; source: "ycb" (the pinned zip) or "simpler" (ManiSkill2_real2sim's
# data/custom, Apache-2.0 as distributed in that repository); upright: a roll that stands the mesh
# up (SimplerEnv's cans lie on their side in the mesh frame); yaw0: the object's usual yaw.
OBJECTS = {
    "strawberry":  dict(model="012_strawberry", source="ycb", size=(0.0477, 0.0437, 0.0472), round=True, word="strawberry"),
    "marker":      dict(model="040_large_marker", source="ycb", size=(0.0197, 0.1220, 0.0196), word="marker",
                        yaw0=math.pi / 2),
    "pink lego":   dict(model="073-c_lego_duplo", source="ycb", size=(0.0336, 0.0656, 0.0244), word="lego",
                        yaw0=math.pi / 2),
    "golf ball":   dict(model="058_golf_ball", source="ycb", size=(0.0434, 0.0434, 0.0425), round=True, word="golf ball"),
    "bowl":        dict(model="024_bowl", source="ycb", size=(0.1623, 0.1623, 0.0553), round=True, word="bowl"),
    "purple cup":  dict(model="065-f_cups", source="ycb", size=(0.0809, 0.0838, 0.0732), round=True, word="cup"),
    "blue cup":    dict(model="065-h_cups", source="ycb", size=(0.0943, 0.0943, 0.0778), round=True, word="cup"),
    "sponge":      dict(model="026_sponge", source="ycb", size=(0.0810, 0.1122, 0.0204), word="sponge"),
    # distractors (R3 allows only these four in practice scenes)
    "sprite can":  dict(model="sprite_can", source="simpler", size=(0.066, 0.123, 0.066), word="sprite",
                        upright=True, density=1000),
    "fanta can":   dict(model="fanta_can", source="simpler", size=(0.066, 0.123, 0.066), word="fanta",
                        upright=True, density=1000),
    "redbull can": dict(model="redbull_can", source="simpler", size=(0.0585, 0.132, 0.0585), word="redbull",
                        upright=True, density=1000),
    "grey sponge": dict(model="sponge", source="simpler", size=(0.07, 0.10, 0.036), word="sponge", density=150),
}
DISTRACTORS = ("sprite can", "fanta can", "redbull can", "grey sponge")
MAX_DISTRACTORS = 1
GAP = 0.01    # the least clearance between two footprints (metres)

# Objects and words that belong to the test suites (docs/evaluation.md 4.1 to 4.4, R3). No
# practice scene may hold one, and no practice instruction may name one.
TEST_MODELS = {
    "bridge_spoon_generated_modified", "table_cloth_generated_shorter", "bridge_carrot_generated_modified",
    "bridge_plate_objaverse_larger", "green_cube_3cm", "yellow_cube_3cm", "baked_green_cube_3cm",
    "baked_yellow_cube_3cm", "eggplant", "sink", "dummy_sink_target_plane",
    # reserved for test distractors and own tasks (R3)
    "apple", "baked_apple", "baked_apple_v2", "orange", "baked_orange", "baked_orange_v2", "coke_can",
    "opened_coke_can", "pepsi_can", "opened_pepsi_can", "pepsi_can_alt", "7up_can", "opened_7up_can",
    "7up_can_alt", "blue_plastic_bottle", "baked_blue_plastic_bottle", "011_banana", "013_apple",
    "017_orange", "029_plate", "031_spoon",
}
TEST_WORDS = {"spoon", "towel", "carrot", "plate", "block", "cube", "eggplant", "basket", "sink", "apple",
              "orange", "coke", "pepsi", "7up", "bottle", "banana"}

# ---------- The registry ----------
# kind: "on" (resting on a flat target), "in" (inside a container), "lift" (grasped and lifted).
# others: objects that are part of the task (named in its identity), besides random distractors.
TEST = "TEST"
PRACTICE = "PRACTICE"
VALUE_CHECK = "VALUE-CHECK"

REGISTRY = {
    # The four standard WidowX test tasks, listed so the checks below can refer to them. They run
    # through simpler_env.make; nothing here builds or changes them.
    "widowx_spoon_on_towel": dict(cls=TEST, instruction="put the spoon on the towel",
                                  models=("bridge_spoon_generated_modified", "table_cloth_generated_shorter")),
    "widowx_carrot_on_plate": dict(cls=TEST, instruction="put carrot on plate",
                                   models=("bridge_carrot_generated_modified", "bridge_plate_objaverse_larger")),
    "widowx_stack_cube": dict(cls=TEST, instruction="stack the green block on the yellow block",
                              models=("baked_green_cube_3cm", "baked_yellow_cube_3cm")),
    "widowx_put_eggplant_in_basket": dict(cls=TEST, instruction="put eggplant into yellow basket",
                                          models=("eggplant", "dummy_sink_target_plane", "sink")),

    # Practice tasks (rollouts, tuning, probes).
    "practice_strawberry_in_bowl": dict(cls=PRACTICE, kind="in", source="strawberry", target="bowl",
                                        instruction="put the strawberry in the bowl", short="strawberry-bowl"),
    "practice_marker_in_bowl": dict(cls=PRACTICE, kind="in", source="marker", target="bowl",
                                    instruction="put the marker in the bowl", short="marker-bowl"),
    "practice_strawberry_in_purple_cup": dict(cls=PRACTICE, kind="in", source="strawberry", target="purple cup",
                                              instruction="put the strawberry in the purple cup",
                                              short="strawberry-cup"),
    "practice_strawberry_on_sponge": dict(cls=PRACTICE, kind="on", source="strawberry", target="sponge",
                                          instruction="put the strawberry on the sponge", short="strawberry-sponge"),
    "practice_golf_ball_in_blue_cup": dict(cls=PRACTICE, kind="in", source="golf ball", target="blue cup",
                                           instruction="put the golf ball in the blue cup", short="golf-cup"),
    "practice_pick_up_strawberry": dict(cls=PRACTICE, kind="lift", source="strawberry",
                                        instruction="pick up the strawberry", short="pick-strawberry"),
    "practice_lego_on_sponge": dict(cls=PRACTICE, kind="on", source="pink lego", target="sponge",
                                    instruction="put the pink lego on the sponge", short="lego-sponge"),
    "practice_golf_ball_in_bowl_choice": dict(cls=PRACTICE, kind="in", source="golf ball", target="bowl",
                                              others=("strawberry",), instruction="put the golf ball in the bowl",
                                              short="golf-bowl-choice"),

    # Value-check tasks: no rollouts and no tuning; they only check the stage-5 value model on
    # pairs it never saw (seen objects, seen targets, new pairings).
    "practice_marker_on_sponge": dict(cls=VALUE_CHECK, kind="on", source="marker", target="sponge",
                                      instruction="put the marker on the sponge", short="vc-marker-sponge"),
    "practice_lego_in_bowl": dict(cls=VALUE_CHECK, kind="in", source="pink lego", target="bowl",
                                  instruction="put the pink lego in the bowl", short="vc-lego-bowl"),
}

PRACTICE_TASKS = [k for k, v in REGISTRY.items() if v["cls"] == PRACTICE]
VALUE_CHECK_TASKS = [k for k, v in REGISTRY.items() if v["cls"] == VALUE_CHECK]
TEST_TASKS = [k for k, v in REGISTRY.items() if v["cls"] == TEST]
RUNNABLE = PRACTICE_TASKS + VALUE_CHECK_TASKS

# The stage-2b grasp probe: three grasp-heavy tasks x 24 dev layouts x 1 seed = 72 episodes,
# about 15 minutes on one GPU at the test eval's pace.
PROBE = dict(tasks=("practice_pick_up_strawberry", "practice_strawberry_in_bowl", "practice_marker_in_bowl"),
             layout_start=DEV_START, layouts=24, seeds=(0,))


def instruction(task: str) -> str:
    return REGISTRY[task]["instruction"]


def short(task: str) -> str:
    return REGISTRY[task].get("short", task)


def task_objects(task: str) -> list[str]:
    """The task's own objects in their order: source, target (if any), named others."""
    t = REGISTRY[task]
    return [t["source"]] + ([t["target"]] if t.get("target") else []) + list(t.get("others", ()))


def check_layout_ids(task: str, ids) -> None:
    """Raise ValueError if a layout id is not allowed for this task."""
    cls = REGISTRY[task]["cls"]
    for i in ids:
        i = int(i)
        if cls == TEST:
            raise ValueError(f"{task} is a test task; practice layouts never run on it")
        if i <= TEST_MAX_ID:
            raise ValueError(f"layout {i} of {task}: practice layouts start at {DEV_START}; "
                             f"ids 0 to {TEST_MAX_ID} are test layouts")


def split_of(layout_id: int) -> str:
    return "dev" if DEV_START <= layout_id <= DEV_END else "rollout" if layout_id >= ROLLOUT_START else "test"


def _rng(task: str, layout_id: int) -> np.random.Generator:
    key = hashlib.sha256(f"{LAYOUT_SALT}|{task}|{int(layout_id)}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "little"))


def footprint_radius(name: str) -> float:
    """Half the diagonal of the object's footprint on the table (upright cans: their radius)."""
    o = OBJECTS[name]
    x, y, z = o["size"]
    if o.get("upright"):
        return 0.5 * max(x, z)
    if o.get("round"):
        return 0.5 * max(x, y)
    return 0.5 * math.hypot(x, y)


def layout(task: str, layout_id: int) -> dict:
    """The starting layout of a practice task for one layout id: every object's name, model,
    position on the table (x, y in the simulator's world frame) and yaw, plus the distractors.
    The same (task, id) always gives the same layout; nothing else feeds the generator."""
    check_layout_ids(task, [layout_id])
    rng = _rng(task, layout_id)
    own = task_objects(task)
    words = set(instruction(task).split())
    pool = [d for d in DISTRACTORS if OBJECTS[d]["word"] not in words]
    n_dist = int(rng.integers(0, MAX_DISTRACTORS + 1))
    dist = [pool[i] for i in rng.permutation(len(pool))[:n_dist]]
    cx, cy = REGION_CENTER
    placed = None
    for n in range(len(dist), -1, -1):   # fewer distractors if they do not fit
        names = own + dist[:n]
        for _attempt in range(500):
            got = []
            for name in names:
                for _ in range(40):
                    p = np.array([cx, cy]) + rng.uniform(-REGION_HALF, REGION_HALF, 2)
                    if all(np.linalg.norm(p - q) >= footprint_radius(name) + footprint_radius(m) + GAP
                           for m, q in got):
                        got.append((name, p))
                        break
                else:
                    break
            if len(got) == len(names):
                placed = got
                break
        if placed:
            break
    if not placed:
        raise RuntimeError(f"{task} layout {layout_id}: the task's objects do not fit in the region")
    objs = []
    for name, p in placed:
        o = OBJECTS[name]
        yaw = o.get("yaw0", 0.0) + float(rng.uniform(-MAX_TURN, MAX_TURN))
        objs.append(dict(name=name, model=o["model"], source=o["source"], xy=[round(float(p[0]), 5), round(float(p[1]), 5)],
                         yaw=round(yaw, 5), upright=bool(o.get("upright", False)),
                         role="source" if name == own[0] else "target" if len(own) > 1 and name == own[1] and
                         REGISTRY[task].get("target") else "other" if name in own else "distractor"))
    return dict(task=task, layout_id=int(layout_id), split=split_of(layout_id), instruction=instruction(task),
                kind=REGISTRY[task]["kind"], objects=objs)


def check_registry() -> list[str]:
    """Every rule the registry must meet; returns the problems found (empty when all is well)."""
    bad = []
    names = set()
    for task, t in REGISTRY.items():
        if t["cls"] not in (TEST, PRACTICE, VALUE_CHECK):
            bad.append(f"{task}: unknown class {t['cls']}")
        if t["cls"] == TEST:
            continue
        if not task.startswith("practice_"):
            bad.append(f"{task}: practice task names start with practice_")
        objs = task_objects(task) + list(DISTRACTORS)
        for o in objs:
            if o not in OBJECTS:
                bad.append(f"{task}: unknown object {o}")
            elif OBJECTS[o]["model"] in TEST_MODELS:
                bad.append(f"{task}: {o} is a test object ({OBJECTS[o]['model']})")
        words = t["instruction"].split()
        for w in TEST_WORDS:
            if w in words or (" " in w and w in t["instruction"]):
                bad.append(f"{task}: the instruction names a test object ({w})")
        test_instr = {REGISTRY[k]["instruction"] for k in TEST_TASKS}
        if t["instruction"] in test_instr:
            bad.append(f"{task}: same instruction as a test task")
        ident = (t["kind"], t["source"], t.get("target"), tuple(t.get("others", ())), t["instruction"])
        if ident in names:
            bad.append(f"{task}: same identity as another practice task")
        names.add(ident)
        if t.get("short") in [REGISTRY[k].get("short") for k in REGISTRY if k != task]:
            bad.append(f"{task}: short name {t.get('short')} is used twice")
    for task in PROBE["tasks"]:
        if REGISTRY[task]["cls"] != PRACTICE:
            bad.append(f"probe task {task} is not a practice task")
    # Value-check tasks must not repeat a practice task's (source, target) pair.
    pairs = {(REGISTRY[k]["source"], REGISTRY[k].get("target")) for k in PRACTICE_TASKS}
    for k in VALUE_CHECK_TASKS:
        if (REGISTRY[k]["source"], REGISTRY[k].get("target")) in pairs:
            bad.append(f"{k}: value-check task repeats a practice pair")
    return bad


if __name__ == "__main__":
    import json
    import sys
    problems = check_registry()
    for task in RUNNABLE:
        print(f"{REGISTRY[task]['cls']:12s} {task:34s} '{instruction(task)}'")
    if len(sys.argv) > 2:
        print(json.dumps(layout(sys.argv[1], int(sys.argv[2])), indent=1))
    print("registry problems:", problems or "none")
    sys.exit(1 if problems else 0)
