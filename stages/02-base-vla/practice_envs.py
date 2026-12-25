"""The practice tasks of practice_tasks.py as simulator environments (original SimplerEnv:
ManiSkill2_real2sim on SAPIEN 2). Runs in the pipeline-check environment only.

One environment class, OpenPiPractice-v0, builds any practice or value-check task. It is
SimplerEnv's own flat-table WidowX environment (PutOnBridgeInSceneEnv, the class behind carrot on
plate and spoon on towel) with only the objects, the layout and the success check changed:
  scene     bridge_table_1_v1 with the bridge_real_eval_1.png background photo, the WidowX at the
            same pose, the same 3rd_view_camera, control mode, 5 Hz control and 60 steps
  objects   from practice_tasks.layout(task, layout id): YCB scans from the pinned ManiSkill2 YCB
            pack (OPI_YCB_DIR, fetched by pipeline-check setup.sh --steps ycb) and SimplerEnv's own
            cans and sponge as distractors; each falls onto the table and settles the way the
            test tasks' objects do
  success   "on": SimplerEnv's put-on rule (the source rests on the target and touches nothing but
            the target and the robot); "in": the source's centre lies within the container's
            opening and below its rim + 1 cm, and it touches the container and nothing but the
            container and the robot; "lift": the source is grasped and its centre is 4 cm or more
            above where it settled. As in the test tasks, the success that counts is the one at
            the last step.
            For the open boxes of stage 5 "in" is checked in the box's own frame (inside its walls).
  stage 5   the tasks with a family show one of our own table photos (never a test photo); family d
            takes the sink rig's camera and robot pose, and nothing else of that scene, for 120 steps
  info      the test tasks' progress flags: is_src_obj_grasped, consecutive_grasp (5 steps in a
            row), moved_correct_obj, moved_wrong_obj, plus success and episode_stats

  import practice_envs
  env = practice_envs.make("practice_strawberry_in_bowl")
  obs, info = env.reset(options={"obj_init_options": {"episode_id": 1000}})   # layout 1000
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import sapien.core as sapien
from transforms3d.euler import euler2quat

from mani_skill2_real2sim.envs.custom_scenes.put_on_in_scene import PutOnBridgeInSceneEnv
from mani_skill2_real2sim.utils.registration import register_env

sys.path.insert(0, str(Path(__file__).resolve().parent))
import practice_tasks as P  # noqa: E402

ENV_ID, RIG_ID = "OpenPiPractice-v0", "OpenPiPracticeRig-v0"      # the second has 120 steps
PHOTOS = Path(__file__).resolve().parents[2] / "tools" / "sim_practice" / "backgrounds"
LIFT_HEIGHT = 0.04
RIM_MARGIN = 0.01


def ycb_dir() -> Path:
    """The unpacked YCB pack (setup.sh --steps ycb puts it at $OPI_PC_HOME/assets/mani_skill2_ycb)."""
    d = os.environ.get("OPI_YCB_DIR") or str(Path(os.environ.get("OPI_PC_HOME", Path.home() / "open-pi-envs/openpizero"))
                                             / "assets" / "mani_skill2_ycb")
    return Path(d)


def _collision_parts(model_dir: Path, cache: Path) -> list[Path]:
    """The YCB collision mesh as one file per convex piece. The pack's collision.ply holds the
    convex pieces of a decomposition as one mesh; SAPIEN 2 would wrap it in a single convex hull
    (a solid bowl), so we split it into its connected pieces once and cache them."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = sorted(cache.glob("part_*.obj"))
    if parts:
        return parts
    import trimesh
    mesh = trimesh.load(model_dir / "collision.ply", force="mesh", process=False)
    pieces = mesh.split(only_watertight=False) or [mesh]
    for i, p in enumerate(pieces):
        if len(p.vertices) >= 4:
            p.export(cache / f"part_{i:03d}.obj")
    return sorted(cache.glob("part_*.obj"))


def photo(k: int) -> Path:
    return PHOTOS / f"bg-{k:02d}.jpg"


def _boxes(o: dict) -> list:
    """(centre, half size, tint) of the boxes a shape is made of, about the middle of its bounding box."""
    (x, y, z), w = np.asarray(o["size"], float) / 2, P.WALL / 2
    if o["shape"] == "bar":
        return [((0, 0, 0), (x, y, z), 1.0)]
    out = [((0, 0, w - z), (x, y, w), 0.8)]                     # an open box: the floor, then the walls in 3 planks each
    for k, tint in enumerate((0.88, 1.0, 1.12)):
        h = (z - w) / 3
        c = 2 * w - z + h * (2 * k + 1)
        out += [((s * (x - w), 0, c), (w, y, h), tint) for s in (-1, 1)]
        out += [((0, s * (y - w), c), (x - 2 * w, w, h), tint) for s in (-1, 1)]
    return out


def _model_db() -> dict:
    db = {}
    for o in P.OBJECTS.values():
        half = np.asarray(o["size"], float) / 2
        db[o["model"]] = dict(bbox=dict(min=(-half).tolist(), max=half.tolist()), scales=[1.0],
                              density=o.get("density", 1000), source=o["source"])
    return db


@register_env(ENV_ID, max_episode_steps=P.STEP_LIMIT)
class PracticeInScene(PutOnBridgeInSceneEnv):
    """A practice task of practice_tasks.REGISTRY in SimplerEnv's flat-table WidowX scene."""

    def __init__(self, task: str = P.PRACTICE_TASKS[0], **kwargs):
        if task not in P.RUNNABLE:
            raise ValueError(f"{task} is not a practice or value-check task")
        self.task = task
        self.task_spec = P.REGISTRY[task]
        self._layout = None
        db = _model_db()
        models = sorted({o["model"] for o in P.OBJECTS.values()})
        super().__init__(source_obj_name=None, target_obj_name=None,
                         xy_configs=[np.zeros((2, 2))], quat_configs=[np.array([[1, 0, 0, 0]] * 2)],
                         model_db_override=db, model_ids=models, **kwargs)

    # The assets live in two folders: SimplerEnv's data/custom and the YCB pack.
    def _check_assets(self):
        for m in self.model_ids:
            src = self.model_db[m]["source"]
            if src == "shape":
                continue
            d = (self.asset_root / "models" / m) if src == "simpler" else (ycb_dir() / "models" / m)
            need = "collision.obj" if src == "simpler" else "collision.ply"
            if not (d / need).exists():
                raise FileNotFoundError(f"{d / need} is missing" + (
                    " (run stages/00-set-the-table/pipeline-check/setup.sh --steps ycb, or set OPI_YCB_DIR)"
                    if src == "ycb" else ""))

    def _build_ycb(self, model_id: str, density: float, material):
        d = ycb_dir() / "models" / model_id
        builder = self._scene.create_actor_builder()
        o = next(o for o in P.OBJECTS.values() if o["model"] == model_id)
        scale, paint = [o.get("scale", 1.0)] * 3, o.get("paint")
        for part in _collision_parts(d, ycb_dir() / "collision_parts" / model_id):
            builder.add_collision_from_file(filename=str(part), scale=scale, material=material, density=density)
        builder.add_visual_from_file(filename=str(d / "textured.obj"), scale=scale, **(dict(material=self._paint(paint)) if paint else {}))
        return builder.build()

    def _paint(self, rgb, tint=1.0):
        m = self._renderer.create_material()
        m.base_color = np.hstack([np.clip(np.asarray(rgb) * tint, 0, 1), 1.0])
        m.metallic, m.roughness, m.specular = 0.0, 0.8, 0.2
        return m

    def _build_shape(self, model_id: str, density: float, material):
        o = next(o for o in P.OBJECTS.values() if o["model"] == model_id)
        builder = self._scene.create_actor_builder()
        if o["shape"] == "cylinder":
            import trimesh
            f = Path(tempfile.gettempdir()) / f"opi-shapes-{os.getuid()}" / f"{model_id}-{'-'.join(f'{1000 * v:g}' for v in o['size'])}.obj"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f"{os.getpid()}-{f.name}")
                trimesh.creation.cylinder(radius=o["size"][0] / 2, height=o["size"][2], sections=32).export(tmp)
                os.replace(tmp, f)
            builder.add_collision_from_file(filename=str(f), material=material, density=density)
            builder.add_visual_from_file(filename=str(f), material=self._paint(o["paint"]))
            return builder.build()
        for c, half, tint in _boxes(o):
            pose = sapien.Pose(c)
            builder.add_box_collision(pose=pose, half_size=half, material=material, density=density)
            builder.add_box_visual(pose=pose, half_size=half, material=self._paint(o["paint"], tint))
        return builder.build()

    def _load_model(self):
        self.episode_objs = []
        for model_id, scale in zip(self.episode_model_ids, self.episode_model_scales):
            info = self.model_db[model_id]
            material = self._scene.create_physical_material(
                static_friction=self.obj_static_friction, dynamic_friction=self.obj_dynamic_friction, restitution=0.0)
            if info["source"] == "ycb":
                obj = self._build_ycb(model_id, info.get("density", 1000), material)
            elif info["source"] == "shape":
                obj = self._build_shape(model_id, info.get("density", 1000), material)
            else:
                obj = self._build_actor_helper(model_id, self._scene, scale=scale, density=info.get("density", 1000),
                                               physical_material=material, root_dir=self.asset_root)
            obj.name = model_id
            self.episode_objs.append(obj)

    def _setup_prepackaged_env_init_config(self):
        ret = super()._setup_prepackaged_env_init_config()      # the flat table: scene, robot, camera, control
        if P.family(self.task):
            ret["rgb_overlay_path"] = str(photo(0))             # the layout's own photo comes at reset
        if P.on_rig(self.task):
            ret["robot"] = P.RIG["robot"]                       # its camera and starting joints; the scene stays the table
        return ret

    def _additional_prepackaged_config_reset(self, options):
        out = super()._additional_prepackaged_config_reset(options)
        if P.on_rig(self.task):
            options["robot_init_options"] = {"init_xy": list(P.RIG["robot_init_xy"]), "init_rot_quat": [0, 0, 0, 1]}
        return out

    def reset(self, seed=None, options=None):
        options = dict(options or {})
        oio = dict(options.get("obj_init_options", {}))
        layout_id = int(oio.get("episode_id", P.DEV_START))
        lay = P.layout(self.task, layout_id)       # refuses ids below 1000
        self._layout = lay
        if "background" in lay:
            self.rgb_overlay_img = cv2.cvtColor(cv2.imread(str(photo(lay["background"]))), cv2.COLOR_BGR2RGB) / 255
        objs = lay["objects"]
        options["model_ids"] = [o["model"] for o in objs]
        options["model_scales"] = [1.0] * len(objs)
        oio["source_obj_id"] = 0
        oio["target_obj_id"] = 1 if self.task_spec.get("target") else 0
        oio["init_xys"] = np.array([o["xy"] for o in objs])
        oio["init_rot_quats"] = np.array([euler2quat(np.pi / 2 if o["upright"] else 0.0, 0.0, o["yaw"], "sxyz")
                                          for o in objs])
        options["obj_init_options"] = oio
        # Skip PutOnBridgeInSceneEnv.reset (it picks one of the test grids) and reset with our layout;
        # the robot pose still comes from its prepackaged config.
        obs, info = super(PutOnBridgeInSceneEnv, self).reset(seed=layout_id if seed is None else seed, options=options)
        o = P.OBJECTS[objs[0]["name"]]
        half = 0.5 * float(np.abs(self.episode_source_obj.pose.to_transformation_matrix()[2, :3]) @ np.asarray(o["size"], float))
        self.table_z = float(self.episode_source_obj.pose.p[2]) - half      # for the scripted expert
        info.update(episode_id=layout_id, practice_task=self.task, practice_split=lay["split"],
                    practice_objects=[(o["name"], o["role"]) for o in objs])
        return obs, info

    def _contacts_of_source(self):
        """Names of the actors the source touches with a non-zero impulse."""
        src = self.episode_source_obj.name
        out = set()
        for c in self._scene.get_contacts():
            a0, a1 = c.actor0.name, c.actor1.name
            if src not in (a0, a1):
                continue
            if np.linalg.norm(np.sum([p.impulse for p in c.points], axis=0)) > 1e-6:
                out.add(a1 if a0 == src else a0)
        return out

    def evaluate(self, **kwargs):
        kind = self.task_spec["kind"]
        # SimplerEnv's put-on check gives the progress flags (and, for "on", the success).
        info = super().evaluate(success_require_src_completely_on_target=True, **kwargs)
        if kind == "on":
            return info
        src = self.episode_source_obj.pose.p
        if kind == "lift":
            lifted = float(src[2] - self.episode_source_obj_xyz_after_settle[2])
            success = bool(info["is_src_obj_grasped"] and lifted >= LIFT_HEIGHT)
        else:   # "in"
            tgt = self.episode_target_obj.pose.p
            spec = P.OBJECTS[self.task_spec["target"]]
            if spec.get("shape") == "open box":
                at = (self.episode_target_obj.pose.inv() * sapien.Pose(src)).p        # in the box's own frame
                half = np.asarray(spec["size"]) / 2
                inside = bool((np.abs(at[:2]) <= half[:2] - P.WALL).all() and abs(at[2]) <= half[2] + RIM_MARGIN)
                rim = tgt[2] + half[2]
            else:
                # A bowl or a cup: its own width. (Until 25 Dec the turned bounding box of SimplerEnv stood here,
                # which shrinks as the container turns: at 30 degrees only the middle third of a bowl counted.)
                inside = np.linalg.norm(src[:2] - tgt[:2]) <= 0.5 * min(spec["size"][:2]) - 0.005
                rim = tgt[2] + 0.5 * spec["size"][2]
            robot = {link.name for link in self.agent.robot.get_links()}
            touch = self._contacts_of_source()
            success = bool(inside and src[2] <= rim + RIM_MARGIN
                           and self.episode_target_obj.name in touch
                           and touch <= ({self.episode_target_obj.name} | robot))
        info["success"] = success
        info["src_on_target"] = success
        self.episode_stats["src_on_target"] = success
        return info

    def get_language_instruction(self, **kwargs):
        return P.instruction(self.task)


@register_env(RIG_ID, max_episode_steps=P.RIG["step_limit"])
class RigPracticeInScene(PracticeInScene):
    """Family d: the same, with the sink rig's step limit."""


def make(task: str):
    """The practice environment of one task, like simpler_env.make(task) for the test tasks."""
    return gym.make(RIG_ID if P.on_rig(task) else ENV_ID, obs_mode="rgbd", prepackaged_config=True, task=task)
