"""Two YAM arms in ABC-Sim (github.com/amazon-far/abc at 365761d, MuJoCo), for the suite.

Four tasks, 50 frozen seeds each; a seed fixes the objects, their number and their places, and the arms always start
from the simulator's home pose:
  handover   pass an object from the left side to the right, hand to hand
  mug        turn a mug right side up
  rack       load plates into a dish rack
  bottles    clear 2 ... 6 bottles off the table into a bin (the count cleared is in flags)
The step limit is ABC's own: 236 x 15 = 3540 control steps of 34 ms, two minutes. One model step (5 Hz) is six.

State and action, as YAM's in the v2 store (convert.yam): six joints in degrees and the gripper 0 ... 100 (100 = open)
per arm, left first; absolute targets at the end of the step, reached in a straight line over its six control steps.
The cameras are ABC's top view and the two wrists, at the 224 x 168 of its own data.

ABC's own policy is served by the same class: its server says control = "native" in /info, and a row is then one
control step in ABC's units (radians, gripper 0 ... 1).
"""
from __future__ import annotations

import os
import sys

import numpy as np

TASKS = {"handover": "inhand_transfer_item_to_other_side", "mug": "turn_mug_right_side_up",
         "rack": "load_plates_into_dish_rack", "bottles": "put_plastic_bottles_in_bin"}
EACH, SEED = 50, 20260511            # ABC's published runs start from this seed
PER_MODEL_STEP, LIMIT = 6, 3540
UNIT = np.where(np.arange(14) % 7 == 6, 100.0, 180.0 / np.pi)


def episodes() -> list[dict]:
    return [dict(id=f"yam/{t}/{i:02d}/{SEED + i}", robot="yam", task=t, layout=f"{i:02d}", seed=SEED + i, cfg={})
            for t in TASKS for i in range(EACH)]


class Sim:
    ROBOT, HZ = "yam", 5.0

    def __init__(self):
        sys.path.insert(0, os.environ["ABC_ROOT"])
        self.env, self.task, self.native, self.act, self.prompts = None, None, False, 1, {}

    def configure(self, spec):
        self.act, self.native = int(spec["act_steps"]), spec.get("control") == "native"
        self.prompts = spec.get("prompts") or {}            # a reference policy's own training prompts
        if self.native:
            self.HZ = 1000 / 34

    def reset(self, ep):
        import abc_sim
        if ep["task"] != self.task:
            if self.env is not None:
                self.env.close()
            self.task, spec = ep["task"], abc_sim.get_task_spec(TASKS[ep["task"]])
            self.env = abc_sim.make_env(task=spec.name, prompt=spec.prompt, camera_backend="mujoco", camera_height=168,
                                        camera_width=224)
        env = self.env
        env.forget_arm_state()
        try:
            env.reset(seed=ep["seed"], randomize=True)
        except Exception as e:                              # noqa: BLE001 - no room for the objects: ABC's own rule
            if type(e).__name__ != "RandomizationSamplingError":
                raise
            env.forget_arm_state()
            env.reset(seed=ep["seed"] + 100_000, randomize=True)
        self.limit = LIMIT if self.native else LIMIT // PER_MODEL_STEP
        self.k, self.target, self.n = self.act, None, 0
        self._judge()
        return self._obs()

    def _see(self, camera):
        self.env.renderer.update_scene(self.env.data, camera=camera)
        return self.env.renderer.render().copy()

    def _obs(self):
        call = self.k >= self.act
        if call:
            self.wrist = [self._see("left"), self._see("right")]
        if call or not self.native:                         # the past frames need the top view at every model step
            self.top = self._see("top")
        s = np.asarray(self.env.get_state(), np.float64)
        return dict(image=self.top, wrist=self.wrist, state=s if self.native else s * UNIT)

    def instruction(self):
        return self.prompts.get(self.task) or self.env.prompt

    def apply(self, row, first):
        self.k = 1 if first else self.k + 1
        row = np.asarray(row, np.float64)
        if self.native:
            self.env.step(row.astype(np.float32), render_obs=False)
        else:
            goal = row / UNIT
            goal[[6, 13]] = np.clip(goal[[6, 13]], 0, 1)
            start = self.env.get_state().astype(np.float64) if self.target is None else self.target
            for i in range(PER_MODEL_STEP):
                self.env.step((start + (goal - start) * (i + 1) / PER_MODEL_STEP).astype(np.float32), render_obs=False)
            self.target = goal
        self._judge()
        return self._obs(), False, {}

    def _judge(self):
        self.info = self.env.evaluate_task().to_info(squeeze=True)

    def success(self):
        return bool(self.info["success"])

    def progress(self):
        flags = {}
        for k, v in self.info.items():
            v = np.asarray(v)
            if v.dtype.kind in "biuf" and v.size == 1:
                flags[k] = round(float(v.reshape(-1)[0]), 4)
        return float(np.clip(1.0 if self.success() else flags.get("reward", 0.0), 0, 1)), flags
