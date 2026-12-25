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
  REGISTRY      every task with its class: TEST, PRACTICE, VALUE-CHECK or HOLDOUT (docs/evaluation.md 4.8)
  layout()      the starting layout of a practice task for a layout id, from a generator seeded
                on (task, layout id) only
  check_layout_ids(), check_registry()  the rules that keep practice and test apart
The stage-5 tasks (25 Dec 2026, rule R4 as amended that day) are the ones with a `family`: turned
grasps (a), small raised targets (b), high-rim open boxes (c), and those boxes seen from the sink rig's
camera and robot pose (d). They always show one of our own 16 table photos, never a test photo. The
HOLDOUT tasks are like them but never train: they decide whether a stage-5 round is kept.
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

# ---------- The sink rig (family d): its camera and robot pose, and nothing else of that scene ----------
# No sink, no basket, no sink photo: our own open box on the flat table, on one of our table photos.
RIG = dict(robot="widowx_sink_camera_setup", robot_init_xy=(0.127, 0.06), step_limit=120)
RIG_CENTER = (-0.125, 0.115)
RIG_KEEP_OUT = ((-0.105, 0.206), (-0.125, 0.025))    # the eggplant test's object and target points
RIG_CLEAR = 0.03             # no object's centre comes closer to them than this (metres)
BACKGROUNDS = 16             # tools/sim_practice/backgrounds/bg-00 ... bg-15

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
    # The stage-5 tasks' objects.
    # paint: a colour over the scan's own. The Duplo scans 073-a and 073-f are green and yellow, the
    # colours of the block test, so they never appear without paint.
    "white lego":  dict(model="073-a_lego_duplo", source="ycb", size=(0.0655, 0.0327, 0.0249), word="lego",
                        paint=(0.85, 0.85, 0.82)),
    "blue lego":   dict(model="073-e_lego_duplo", source="ycb", size=(0.0342, 0.0978, 0.0445), word="lego",
                        yaw0=math.pi / 2),
    "purple lego": dict(model="073-b_lego_duplo", source="ycb", size=(0.0331, 0.0331, 0.0442), word="lego", square=True),
    "red lego":    dict(model="073-f_lego_duplo", source="ycb", size=(0.0343, 0.0342, 0.0444), word="lego", square=True,
                        paint=(0.62, 0.04, 0.03)),
    # scale: the plum and the ball at 0.8 of their size; at full size the open gripper jams on them.
    "plum":        dict(model="018_plum", source="ycb", size=(0.0454, 0.0432, 0.0428), scale=0.8, round=True, word="plum"),
    "blue ball":   dict(model="057_racquetball", source="ycb", size=(0.0448, 0.0448, 0.0448), scale=0.8, round=True, word="ball"),
    "red brick":   dict(model="061_foam_brick", source="ycb", size=(0.0530, 0.0784, 0.0521), word="brick"),
    # Shapes of our own (practice_envs builds them from boxes and a cylinder), sizes in metres. The simulated
    # fingers do not close further than about 2 cm, so no stick is thinner than that.
    "stick 1":     dict(model="opi_stick_1", source="shape", shape="bar", size=(0.021, 0.090, 0.018), word="stick",
                        yaw0=math.pi / 2, paint=(0.32, 0.17, 0.07), density=600),
    "stick 2":     dict(model="opi_stick_2", source="shape", shape="bar", size=(0.024, 0.100, 0.020), word="stick",
                        yaw0=math.pi / 2, paint=(0.05, 0.12, 0.45), density=600),
    "stick 3":     dict(model="opi_stick_3", source="shape", shape="bar", size=(0.028, 0.110, 0.022), word="stick",
                        yaw0=math.pi / 2, paint=(0.45, 0.05, 0.05), density=600),
    "stick 4":     dict(model="opi_stick_4", source="shape", shape="bar", size=(0.022, 0.120, 0.020), word="stick",
                        yaw0=math.pi / 2, paint=(0.60, 0.42, 0.25), density=600),
    "blue cylinder": dict(model="opi_cylinder", source="shape", shape="cylinder", size=(0.034, 0.034, 0.035), round=True,
                          word="cylinder", paint=(0.04, 0.15, 0.50), density=600),
    "grey mat":    dict(model="opi_mat", source="shape", shape="bar", size=(0.100, 0.120, 0.006), word="mat",
                        paint=(0.16, 0.17, 0.19), density=1500),
    "white stand": dict(model="opi_stand", source="shape", shape="bar", size=(0.055, 0.055, 0.050), word="stand",
                        paint=(0.80, 0.80, 0.78), density=1000),
    "blue box":    dict(model="opi_box_blue", source="shape", shape="open box", size=(0.130, 0.130, 0.070), word="box",
                        paint=(0.03, 0.13, 0.48), density=1500),
    "white box":   dict(model="opi_box_white", source="shape", shape="open box", size=(0.120, 0.140, 0.085), word="box",
                        paint=(0.78, 0.78, 0.76), density=1500),
    "wooden box":  dict(model="opi_box_wood", source="shape", shape="open box", size=(0.125, 0.125, 0.062), word="box",
                        paint=(0.38, 0.21, 0.09), density=1500),
}
WALL = 0.005                 # the open boxes' wall and floor (metres)
VARIANTS = {"stick": ("stick 1", "stick 2", "stick 3", "stick 4")}      # one of them, by layout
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
              "orange", "coke", "pepsi", "7up", "bottle", "banana", "stack", "green", "yellow"}
# Files of the test scenes that no practice scene may load: the sink's photo, and (for the tasks with a
# family) the flat table's.
TEST_PHOTOS = {"bridge_sink.png", "bridge_real_eval_1.png"}

# ---------- The registry ----------
# kind: "on" (resting on a flat target), "in" (inside a container), "lift" (grasped and lifted).
# others: objects that are part of the task (named in its identity), besides random distractors.
TEST = "TEST"
PRACTICE = "PRACTICE"
VALUE_CHECK = "VALUE-CHECK"
HOLDOUT = "HOLDOUT"          # never trained on, no takeovers, no demos: only the check that keeps or drops a round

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


def _add(cls, family, kind, name, source, target, words, tag):
    REGISTRY["practice_" + name] = dict(cls=cls, family=family, kind=kind, source=source, target=target, instruction=words,
                                        short=tag, **(dict(turn=math.pi) if family == "a" else {}))


# Stage 5, training tasks. a: turned grasps, any direction. b: a small raised target. c: into a box
# with a high rim. d: the same boxes from the sink rig's camera and robot pose, 120 steps.
_add(PRACTICE, "a", "on", "turned_white_lego_on_sponge", "white lego", "sponge", "put the white lego on the sponge", "a-lego-sponge")
_add(PRACTICE, "a", "on", "turned_blue_lego_on_mat", "blue lego", "grey mat", "put the blue lego on the grey mat", "a-lego-mat")
_add(PRACTICE, "a", "on", "turned_marker_on_mat", "marker", "grey mat", "put the marker on the grey mat", "a-marker-mat")
_add(PRACTICE, "a", "on", "turned_stick_on_sponge", "stick", "sponge", "put the stick on the sponge", "a-stick-sponge")
_add(PRACTICE, "b", "on", "purple_lego_on_brick", "purple lego", "red brick", "put the purple lego on the red brick", "b-lego-brick")
_add(PRACTICE, "b", "on", "red_lego_on_stand", "red lego", "white stand", "put the red lego on the white stand", "b-lego-stand")
_add(PRACTICE, "b", "on", "cylinder_on_brick", "blue cylinder", "red brick", "put the blue cylinder on the red brick", "b-cyl-brick")
_add(PRACTICE, "c", "in", "strawberry_in_blue_box", "strawberry", "blue box", "put the strawberry in the blue box", "c-straw-blue")
_add(PRACTICE, "c", "in", "golf_ball_in_wooden_box", "golf ball", "wooden box", "put the golf ball in the wooden box", "c-golf-wood")
_add(PRACTICE, "c", "in", "plum_in_white_box", "plum", "white box", "put the plum in the white box", "c-plum-white")
_add(PRACTICE, "d", "in", "rig_strawberry_in_white_box", "strawberry", "white box", "put the strawberry in the white box", "d-straw-white")
_add(PRACTICE, "d", "in", "rig_plum_in_blue_box", "plum", "blue box", "put the plum in the blue box", "d-plum-blue")
_add(PRACTICE, "d", "in", "rig_golf_ball_in_blue_box", "golf ball", "blue box", "put the golf ball in the blue box", "d-golf-blue")
# Held out: pairs (and one object) that no training task has
_add(HOLDOUT, "a", "on", "hold_turned_pink_lego_on_mat", "pink lego", "grey mat", "put the pink lego on the grey mat", "ha-lego-mat")
_add(HOLDOUT, "a", "on", "hold_turned_stick_on_mat", "stick", "grey mat", "put the stick on the grey mat", "ha-stick-mat")
_add(HOLDOUT, "b", "on", "hold_cylinder_on_stand", "blue cylinder", "white stand", "put the blue cylinder on the white stand", "hb-cyl-stand")
_add(HOLDOUT, "c", "in", "hold_blue_ball_in_wooden_box", "blue ball", "wooden box", "put the blue ball in the wooden box", "hc-ball-wood")
_add(HOLDOUT, "d", "in", "hold_rig_strawberry_in_wooden_box", "strawberry", "wooden box", "put the strawberry in the wooden box", "hd-straw-wood")
_add(HOLDOUT, "d", "in", "hold_rig_blue_ball_in_white_box", "blue ball", "white box", "put the blue ball in the white box", "hd-ball-white")

PRACTICE_TASKS = [k for k, v in REGISTRY.items() if v["cls"] == PRACTICE]
VALUE_CHECK_TASKS = [k for k, v in REGISTRY.items() if v["cls"] == VALUE_CHECK]
TEST_TASKS = [k for k, v in REGISTRY.items() if v["cls"] == TEST]
HOLDOUT_TASKS = [k for k, v in REGISTRY.items() if v["cls"] == HOLDOUT]
STAGE5_TASKS = [k for k in PRACTICE_TASKS if "family" in REGISTRY[k]]
FIRST_TASKS = [k for k in PRACTICE_TASKS if "family" not in REGISTRY[k]]      # the 8 tasks of 21 December
RUNNABLE = PRACTICE_TASKS + VALUE_CHECK_TASKS + HOLDOUT_TASKS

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


def family(task: str) -> str:
    return REGISTRY[task].get("family", "")


def on_rig(task: str) -> bool:
    return family(task) == "d"


def step_limit(task: str) -> int:
    return RIG["step_limit"] if on_rig(task) else STEP_LIMIT


def background(task: str, layout_id: int) -> int:
    """Which of our table photos a layout shows (the same rule since the practice runs of 23 December)."""
    key = hashlib.sha256(f"open-pi1 practice background v1|{task}|{int(layout_id)}".encode()).digest()
    return int.from_bytes(key[:8], "little") % BACKGROUNDS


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
    spec = REGISTRY[task]
    own = [VARIANTS[o][int(rng.integers(len(VARIANTS[o])))] if o in VARIANTS else o for o in own]
    words = set(instruction(task).split())
    pool = [d for d in DISTRACTORS if OBJECTS[d]["word"] not in words]
    n_dist = int(rng.integers(0, MAX_DISTRACTORS + 1))
    dist = [pool[i] for i in rng.permutation(len(pool))[:n_dist]]
    cx, cy = RIG_CENTER if on_rig(task) else REGION_CENTER
    keep_out = [np.array(q) for q in RIG_KEEP_OUT] if on_rig(task) else []
    placed = None
    for n in range(len(dist), -1, -1):   # fewer distractors if they do not fit
        names = own + dist[:n]
        for _attempt in range(500):
            got = []
            for name in names:
                for _ in range(40):
                    p = np.array([cx, cy]) + rng.uniform(-REGION_HALF, REGION_HALF, 2)
                    if all(np.linalg.norm(p - q) >= footprint_radius(name) + footprint_radius(m) + GAP
                           for m, q in got) and all(np.linalg.norm(p - q) >= RIG_CLEAR for q in keep_out):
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
        turn = spec.get("turn", MAX_TURN) if name == own[0] else MAX_TURN      # only the object to grasp turns fully
        yaw = o.get("yaw0", 0.0) + float(rng.uniform(-turn, turn))
        objs.append(dict(name=name, model=o["model"], source=o["source"], xy=[round(float(p[0]), 5), round(float(p[1]), 5)],
                         yaw=round(yaw, 5), upright=bool(o.get("upright", False)),
                         role="source" if name == own[0] else "target" if len(own) > 1 and name == own[1] and
                         REGISTRY[task].get("target") else "other" if name in own else "distractor"))
    return dict(task=task, layout_id=int(layout_id), split=split_of(layout_id), instruction=instruction(task),
                kind=REGISTRY[task]["kind"], objects=objs, **(dict(background=background(task, layout_id)) if "family" in spec else {}))


def looks_like_test(name: str) -> str:
    """Why an object is too close to a test object, or "": a small cube, or a green or yellow block or box."""
    o = OBJECTS[name]
    if o["source"] == "simpler":
        return ""                                      # the four distractors that R3 allows
    if o.get("shape") != "open box" and not o.get("round") and max(o["size"]) < 0.040 and min(o["size"]) > 0.022:
        return "is a small cube, like the block test's"
    if o["model"][:5] in ("073-a", "073-d", "073-f", "073-g") and "paint" not in o:
        return "is a green or yellow Duplo brick"      # the colours of these scans
    if "paint" in o:
        red, green, blue = o["paint"]
        if green > 1.15 * red and green > 1.15 * blue:
            return "is painted green"
        if min(red, green) > 2.0 * blue and green > 0.75 * red:
            return "is painted yellow"
    return ""


def check_registry() -> list[str]:
    """Every rule the registry must meet; returns the problems found (empty when all is well)."""
    bad = []
    names = set()
    for task, t in REGISTRY.items():
        if t["cls"] not in (TEST, PRACTICE, VALUE_CHECK, HOLDOUT):
            bad.append(f"{task}: unknown class {t['cls']}")
        if t["cls"] == TEST:
            continue
        if not task.startswith("practice_"):
            bad.append(f"{task}: practice task names start with practice_")
        objs = [v for o in task_objects(task) for v in VARIANTS.get(o, (o,))] + list(DISTRACTORS)
        for o in objs:
            if o not in OBJECTS:
                bad.append(f"{task}: unknown object {o}")
            elif OBJECTS[o]["model"] in TEST_MODELS:
                bad.append(f"{task}: {o} is a test object ({OBJECTS[o]['model']})")
            elif looks_like_test(o):
                bad.append(f"{task}: {o} {looks_like_test(o)}")
        words = t["instruction"].split()
        for w in TEST_WORDS:
            if w in words or (" " in w and w in t["instruction"]):
                bad.append(f"{task}: the instruction names a test object ({w})")
        test_instr = {REGISTRY[k]["instruction"] for k in TEST_TASKS}
        if t["instruction"] in test_instr:
            bad.append(f"{task}: same instruction as a test task")
        ident = (on_rig(task), t["kind"], t["source"], t.get("target"), tuple(t.get("others", ())), t["instruction"])
        if ident in names:
            bad.append(f"{task}: same identity as another practice task")
        names.add(ident)
        if t.get("short") in [REGISTRY[k].get("short") for k in REGISTRY if k != task]:
            bad.append(f"{task}: short name {t.get('short')} is used twice")
    for task in PROBE["tasks"]:
        if REGISTRY[task]["cls"] != PRACTICE:
            bad.append(f"probe task {task} is not a practice task")
    trained = {(REGISTRY[k]["source"], REGISTRY[k].get("target")) for k in PRACTICE_TASKS + VALUE_CHECK_TASKS}
    said = {REGISTRY[k]["instruction"] for k in PRACTICE_TASKS + VALUE_CHECK_TASKS}
    for k in HOLDOUT_TASKS:
        if (REGISTRY[k]["source"], REGISTRY[k]["target"]) in trained or REGISTRY[k]["instruction"] in said:
            bad.append(f"{k}: a held-out task repeats a pair or an instruction of another task")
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
