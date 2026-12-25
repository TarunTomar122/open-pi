"""The Google robot in SimplerEnv (the pipeline-check environment: Python 3.10, SAPIEN 2.2.2), for the suite.

The five tasks of SimplerEnv's visual-matching table on its own grids, with nothing left to chance: the
prepackaged environments draw the robot's place, the drawer's background photo and the arm's colour from
their random generator, so `episode_id` alone fixes only move near. Here every choice is written in
episodes.json and put in at reset.
  pick coke can       5 x 5 places x 3 ways the can lies                    75 episodes, 80 steps
  move near           the 60 fixed triplets                                 60, 80 steps
  open / close drawer 9 robot places x 3 drawers each                       27 + 27, 113 steps, ray tracing
  apple in drawer     3 robot places x 9 apple places, "open top drawer"    27, 200 steps, ray tracing
                      for 100 steps, then "place apple into top drawer"
The arm's four colours take turns over the episodes (SimplerEnv runs the whole grid once per colour and
averages).

State, as Fractal's in the v2 store (convert.ipec_delta): x, y, z in the base frame, roll, pitch, yaw, gripper
1 = open. Action: position change; roll, pitch, yaw change as an axis-angle vector; the gripper as SimplerEnv's
Octo and RT-1 clients send it (a change command, held for 15 steps once it is given).
"""
from __future__ import annotations

import numpy as np

COLOURS = ["", "recolor_tabletop_visual_matching_1", "recolor_tabletop_visual_matching_2",
           "recolor_cabinet_visual_matching_1"]
PLACES = {"a0": (0.644, -0.179, -0.03), "a1": (0.765, -0.182, -0.02), "a2": (0.889, -0.203, -0.06),
          "b0": (0.652, 0.009, 0.0), "b1": (0.752, 0.009, 0.0), "b2": (0.851, 0.035, 0.0),
          "c0": (0.665, 0.224, 0.0), "c1": (0.765, 0.222, -0.025), "c2": (0.865, 0.222, -0.025)}
STICKY = 15


def episodes() -> list[dict]:
    """The frozen list (freeze.py writes it to episodes.json)."""
    out = []

    def add(task, layout, **cfg):
        out.append(dict(id=f"google_robot/{task}/{layout}/0", robot="google_robot", task=task, layout=layout, seed=0,
                        cfg=dict(cfg, colour=COLOURS[len(out) % 4])))
    for way in ("lr_switch", "upright", "laid_vertically"):
        for i, x in enumerate(np.linspace(-0.35, -0.12, 5)):
            for j, y in enumerate(np.linspace(-0.02, 0.42, 5)):
                add("pick_coke_can", f"{way}-x{i}y{j}", xy=[round(float(x), 4), round(float(y), 4)], way=way)
    for k in range(60):
        add("move_near", f"{k:02d}", episode_id=k)
    for verb in ("open", "close"):
        for d in ("top", "middle", "bottom"):
            for pl in PLACES:
                add(f"{verb}_drawer", f"{d}-{pl}", drawer=d, place=pl)
    for pl in ("a0", "b0", "c0"):
        for i, x in enumerate(np.linspace(-0.08, -0.02, 3)):
            for j, y in enumerate(np.linspace(-0.02, 0.08, 3)):
                add("apple_in_drawer", f"{pl}-x{i}y{j}", place=pl, xy=[round(float(x), 4), round(float(y), 4)])
    return out


def rpy(q_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(q_wxyz, np.float64) / np.linalg.norm(q_wxyz)
    return np.array([np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
                     np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])


class Sim:
    ROBOT, HZ = "google_robot", 3.0

    def __init__(self):
        self.envs = {}                 # a worker keeps one environment per kind of scene

    def _env(self, ep):
        task, cfg = ep["task"], ep["cfg"]
        kind = {"pick_coke_can": "coke", "move_near": "near", "apple_in_drawer": "apple"}.get(
            task, f"{task.split('_')[0]}-{cfg.get('drawer')}")
        if kind in self.envs:
            return self.envs[kind]
        for e in self.envs.values():   # each holds its own renderer memory: one at a time
            e.close()
        self.envs.clear()
        import simpler_env
        name = {"coke": "google_robot_pick_coke_can", "near": "google_robot_move_near",
                "apple": "google_robot_place_apple_in_closed_top_drawer"}.get(
                    kind, f"google_robot_{kind.replace('-', '_')}_drawer")
        env = simpler_env.make(name)
        uw = env.unwrapped
        uw._additional_prepackaged_config_reset = lambda options, uw=uw: self._place(uw, options)
        self.envs[kind] = env
        return env

    def _place(self, uw, options):
        """In place of the environment's random choice of robot place, background photo and arm colour."""
        import sapien.core as sapien
        from transforms3d.euler import euler2quat
        cfg, task = self.ep["cfg"], self.ep["task"]
        if "place" in cfg:
            import cv2
            from mani_skill2_real2sim import ASSET_DIR
            x, y, rz = PLACES[cfg["place"]]
            path = str(ASSET_DIR / f"real_inpainting/open_drawer_{cfg['place']}.png")
            uw.rgb_overlay_path = path
            uw.rgb_overlay_img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB) / 255
        else:
            x, y, rz = (0.35, 0.20, 0.0) if task == "pick_coke_can" else (0.35, 0.21, -0.09)
        options["robot_init_options"] = dict(
            init_xy=[x, y], init_rot_quat=(sapien.Pose(q=euler2quat(0, 0, rz)) * sapien.Pose(q=[0, 0, 0, 1])).q)
        if cfg["colour"] != uw.urdf_version:
            uw.urdf_version = cfg["colour"]
            uw._configure_agent()
            return True
        return False

    def reset(self, ep):
        self.ep, cfg = ep, ep["cfg"]
        self.env = self._env(ep)
        init = {}
        if ep["task"] == "pick_coke_can":
            init = dict(init_xy=cfg["xy"], orientation=cfg["way"])
        elif ep["task"] == "move_near":
            init = dict(episode_id=cfg["episode_id"])
        elif ep["task"] == "apple_in_drawer":
            init = dict(init_xy=cfg["xy"])
        obs, _ = self.env.reset(seed=0, options=dict(obj_init_options=init))
        self.limit = self.env.spec.max_episode_steps
        self.held, self.hold = 0.0, 0
        self.info, self.ok, self.best_q = {}, False, None
        return self._obs(obs)

    def _obs(self, obs):
        e = np.asarray(obs["agent"]["eef_pos"], np.float64)
        return dict(image=obs["image"]["overhead_camera"]["rgb"], wrist=[],
                    state=np.concatenate([e[:3], rpy(e[3:7]), e[7:8]]).astype(np.float32))

    def instruction(self):
        return self.env.unwrapped.get_language_instruction()

    def _gripper(self, open_):
        """SimplerEnv's rule: +1 closes and -1 opens by a change of the finger target; a clear command is held for
        STICKY steps, because the robot's own gripper takes that long."""
        cmd = -(2.0 * float(open_) - 1.0)
        if abs(cmd) > 0.5 and not self.hold:
            self.held, self.hold = cmd, STICKY
        if self.hold:
            cmd = self.held
            self.hold -= 1
        return cmd

    def apply(self, row, first):
        from transforms3d.euler import euler2axangle
        axis, angle = euler2axangle(*np.asarray(row[3:6], np.float64))
        a = np.concatenate([np.asarray(row[:3], np.float64), np.asarray(axis) * angle, [self._gripper(row[6])]])
        obs, _, term, trunc, self.info = self.env.step(a)
        self.ok = bool(self.info["success"])
        return self._obs(obs), bool(trunc), self.info

    def success(self):
        return self.ok

    def progress(self):
        """Drawers: how far along the travel to the success mark. The rest: thirds of the simulator's own flags."""
        s = dict(self.info.get("episode_stats") or {})
        task = self.ep["task"]
        q = float(s["qpos"]) if "qpos" in s else 0.0
        if task == "open_drawer":
            p = q / 0.15
        elif task == "close_drawer":
            p = (0.2 - q) / 0.15 if s else 0.0
        elif task == "apple_in_drawer":
            p = 0.5 * min(1.0, q / 0.15) + 0.5 * self.ok
        elif task == "pick_coke_can":
            p = (bool(s.get("grasped")) + bool(s.get("consec_grasp")) + self.ok) / 3
        else:
            p = (bool(s.get("moved_correct_obj")) + bool(s.get("near_tgt_obj")) + self.ok) / 3
        return float(np.clip(1.0 if self.ok else p, 0, 1)), {k: (float(v) if k == "qpos" else int(v)) for k, v in s.items()}
