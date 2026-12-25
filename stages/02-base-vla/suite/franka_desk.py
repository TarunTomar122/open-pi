"""The long task on the Franka: clear the desk. Five small objects lie on a table with an open box at one side, and
all five belong in the box. Reported as the mean number cleared (X / 5) and the share of episodes with all five in,
next to the main score and never inside it (`extra` in episodes.json).

The tables are those of MolmoSpaces' own pick-and-place episodes that have a flat clear area in front of the arm
(TABLES: rows of that benchmark file). Everything loose in the house is taken out, the box and the objects are put
in at the places written in episodes.json. An object counts when its middle is inside the box's walls, no more than
5 cm over the rim, and the gripper does not touch it.
"""
from __future__ import annotations

import numpy as np

TABLES = {110: 0.9375, 210: 0.9384, 300: 0.9384, 330: 0.9384, 350: 0.9384}
                                            # row of the "place" benchmark: height of its table top, m. The five flattest
                                            # of 37 scanned (over 97% of 42 x 76 cm in front of the arm within 6 mm)
PER_TABLE, N = 6, 5
SECONDS = 150                               # 30 s an object
TEXT = "put all the objects on the table in the box"
# kind: file under objects/thor, and a real one's weight in kg. The files' own weights are off (an egg of 7 kg), and
# most fruit in them is wider than the gripper opens (8.5 cm): these are the ones it can hold, 5 to 7 cm across
THINGS = {
    "apple": ("Kitchen Objects/Apple/Prefabs/Apple_29/Apple_29.xml", 0.17),
    "egg": ("Kitchen Objects/Egg/Prefabs/Egg_25/Egg_25.xml", 0.06),
    "sponge": ("Kitchen Objects/DishSponge/Prefabs/Dish_Sponge_1/Dish_Sponge_1.xml", 0.05),
    "salt shaker": ("Kitchen Objects/SaltShaker/Prefabs/Salt_Shaker_1/Salt_Shaker_1.xml", 0.20),
    "pepper shaker": ("Kitchen Objects/Pepper_Shaker/Prefabs/Pepper_Shaker_1/Pepper_Shaker_1.xml", 0.20),
    "remote": ("Living Room Objects/Remotes/Prefabs/Remote_2/Remote_2.xml", 0.15),
    "soap": ("Bathroom Objects/SoapBar/Prefabs/Soap_Bar_1/Soap_Bar_1.xml", 0.11),
    "candle": ("Miscellaneous Objects/Candle/Prefabs/Candle_1/Candle_1.xml", 0.16),
}
INNER, WALL, HIGH = (0.17, 0.13), 0.004, 0.10    # half length (x) and half width (y) inside, half thickness, height; m
OVER = 0.05                                 # an object lying on the others in the box may stand this far over the rim
BOX_X, BOX_Y = 0.50, 0.29


def layouts() -> list[dict]:
    """The desk's episodes: 5 of the kinds, and x, y, yaw of each in the arm's base frame. Object middles keep 11 cm
    from each other and stay off the box."""
    out = []
    for t, (row, top) in enumerate(TABLES.items()):
        for i in range(PER_TABLE):
            r = np.random.Generator(np.random.PCG64(1000 * t + i))
            side = 1 if i % 2 else -1
            kinds, spots = [list(THINGS)[j] for j in r.permutation(len(THINGS))[:N]], []
            while len(spots) < N:
                x, y = r.uniform(0.36, 0.66), r.uniform(-0.32, 0.06) * side
                if all(np.hypot(x - a, y - b) > 0.11 for a, b, _ in spots):
                    spots.append((x, y, r.uniform(-np.pi, np.pi)))
            out.append(dict(id=f"franka/desk/{row:04d}-{i}/0", robot="franka", task="desk", layout=f"{row:04d}-{i}", seed=0,
                            extra=True, cfg=dict(row=row, table_z=top, box_side=side, objects=[
                                [k, *(round(float(v), 4) for v in s)] for k, s in zip(kinds, spots)])))
    return out


def names(cfg) -> list[str]:
    return [f"desk{i}/{THINGS[o[0]][0].split('/')[-1][:-4]}" for i, o in enumerate(cfg["objects"])]


def spec_of(spec, cfg):
    """The benchmark episode turned into the desk's: same house, arm and cameras, our objects."""
    from scipy.spatial.transform import Rotation as R
    base = np.asarray(spec.task["robot_base_pose"], np.float64)
    turn = R.from_quat(base[3:7], scalar_first=True)
    # 25 cm over the table for now: Desk.settle puts each on it
    poses = {}
    for n, (_, x, y, yaw) in zip(names(cfg), cfg["objects"]):
        p = base[:3] + turn.apply([x, y, 0])
        q = (turn * R.from_euler("z", yaw) * R.from_euler("x", np.pi / 2)).as_quat(scalar_first=True)   # these files are y-up
        poses[n] = [*p[:2].tolist(), float(spec.task["pickup_obj_start_pose"][2]) + 0.25, *q.tolist()]
    s = spec.model_copy(deep=True)
    s.scene_modifications.added_objects = {n: f"objects/thor/{THINGS[o[0]][0]}" for n, o in zip(names(cfg), cfg["objects"])}
    s.scene_modifications.object_poses = poses
    s.scene_modifications.removed_objects = []
    s.task = dict(task_cls="molmo_spaces.tasks.pick_task.PickTask", task_type="pick", robot_base_pose=base.tolist(),
                  pickup_obj_name=names(cfg)[0], pickup_obj_start_pose=poses[names(cfg)[0]],
                  pickup_obj_goal_pose=poses[names(cfg)[0]])          # asked for by the simulator, not used here
    s.language.task_description = TEXT
    s.language.referral_expressions = {}
    s.language.referral_expressions_priority = {}
    return s


def sampler_class(cfg):
    import mujoco
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
    from scipy.spatial.transform import Rotation as R

    class DeskSampler(JsonEvalTaskSampler):
        def add_auxiliary_objects(self, spec):
            for b in list(spec.worldbody.bodies):
                if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in b.joints):
                    spec.delete(b)
            super().add_auxiliary_objects(spec)
            base = np.asarray(self.episode_spec.task["robot_base_pose"], np.float64)
            turn = R.from_quat(base[3:7], scalar_first=True)
            p = base[:3] + turn.apply([BOX_X, BOX_Y * cfg["box_side"], 0])
            box = spec.worldbody.add_body(name="desk_box", pos=[p[0], p[1], cfg["table_z"]], quat=base[3:7].tolist())
            (a, b), w, h = INNER, WALL, HIGH / 2
            for pos, size in (((0, 0, w), (a, b, w)), ((a + w, 0, h), (w, b + 2 * w, h)), ((-a - w, 0, h), (w, b + 2 * w, h)),
                              ((0, b + w, h), (a, w, h)), ((0, -b - w, h), (a, w, h))):
                box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=[0.16, 0.34, 0.62, 1], group=0)
    return DeskSampler


class Desk:
    """The state of the desk in a built scene."""

    def __init__(self, sim, cfg):
        from molmo_spaces.utils.mj_model_and_data_utils import body_aabb
        self.aabb, self.m, self.d = body_aabb, sim.task.env.current_model, sim.task.env.current_data
        self.ids = [self.m.body(n).id for n in names(cfg)]
        self.box, self.z = self.m.body("desk_box").id, cfg["table_z"]
        for (kind, *_), b in zip(cfg["objects"], self.ids):
            k = THINGS[kind][1] / self.m.body_subtreemass[b]
            for i in range(self.m.nbody):
                if self.m.body_rootid[i] == b:
                    self.m.body_mass[i] *= k
                    self.m.body_inertia[i] *= k
        import mujoco
        mujoco.mj_setConst(self.m, mujoco.MjData(self.m))
        grip = {i for i in range(self.m.nbody) if self.m.body(i).name.startswith("robot_0/gripper")}
        self.grip = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in grip}

    def settle(self, sim):
        import mujoco
        for b in self.ids:
            c, size = self.aabb(self.m, self.d, b)
            self.d.qpos[self.m.jnt_qposadr[self.m.body_jntadr[b]] + 2] += self.z + 0.003 - (c[2] - size[2] / 2)
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        hold = sim.arm.joints()
        for _ in range(15):                 # 1 s, the arm holding still
            sim._control(hold, False)

    def cleared(self) -> list[bool]:
        held = set()
        for i in range(self.d.ncon):
            g1, g2 = self.d.contact.geom1[i], self.d.contact.geom2[i]
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.grip:
                    held.add(int(self.m.body_rootid[self.m.geom_bodyid[b]]))
        r, out = self.d.xmat[self.box].reshape(3, 3), []
        for b in self.ids:
            c = r.T @ (self.aabb(self.m, self.d, b)[0] - self.d.xpos[self.box])
            out.append(bool(abs(c[0]) < INNER[0] and abs(c[1]) < INNER[1] and 0 < c[2] < HIGH + OVER and b not in held))
        return out
