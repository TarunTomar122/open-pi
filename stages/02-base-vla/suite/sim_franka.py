"""The Franka (DROID's arm, Robotiq gripper and cameras) in MolmoSpaces v0.2.9, classic MuJoCo renderer.

Four tasks from MolmoSpaces' own benchmark files (docs/ms-bench.md), 50 evenly spaced episodes of each. Every
object, camera and joint of an episode is written in those files; episodes.json holds the row numbers and the
simulator checks the files' SHA-256.
  pick   Pick-v1.1     place  PnP-v1     open   Open-v1     close  Close-v1
and one long task of our own, desk (franka_desk.py), which is reported beside them.
The step limit is the published runs': 500 control steps of 66 ms (33 s). One model step (5 Hz) is three.

State, as DROID's in the v2 store (convert.droid): the flange's x, y, z and roll, pitch, yaw in the arm's base
frame, and the gripper with 1 = open. DROID's `cartesian_position` is this model's `attachment_site` exactly
(checked on 300 real rows: 0.0 mm, 0.00 degrees). Action: the pose change over one model step, and the gripper.
A chunk's targets start from the pose measured when it starts, as the training labels do; MolmoSpaces' IK turns
each into joints, and the joint targets lead by the arm controller's own lag (kv / kp = 0.1 s).

A reference policy that speaks joint positions at 15 Hz (pi0.5-DROID) is served by the same class: its server says
control = "joint" in /info, and a row is then 7 joint targets and the gripper with 1 = closed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

import franka_desk

BENCH = {
    "pick": ("molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231", 1000),
    "place": ("molmospaces-bench-v1/procthor-10k/FrankaPickandPlaceDroidMiniBench/FrankaPickandPlaceDroidMiniBench_20260111_json_benchmark", 1000),
    "open": ("molmospaces-bench-v1/ithor/FrankaOpenDataGenConfig/FrankaOpenDataGenConfig_20260123_json_benchmark", 1000),
    "close": ("molmospaces-bench-v1/ithor/FrankaCloseDataGenConfig/FrankaCloseDataGenConfig_20260123_json_benchmark", 915),
}
SHA = {                     # of each benchmark.json (assets of 2026-04-08)
    "pick": "d9da37fc44281b86f8518783df5630c8545a05bab1c0febb16dadfea2918e170",
    "place": "a6622fc7d93c53f53745d9a6c2805a16f43fa3c4cc31400852837234fae2530e",
    "open": "8745b89f28c7199a08f64a88049a1333426f6e8320ae5e01046eb1f129fa30ef",
    "close": "efb6c8f2aa03d21d74f5fa953189f9877f99829bcfb722cc8d6a8ace85c5e559",
}
EACH = 50
CONTROL_MS, PER_MODEL_STEP, LIMIT = 66.0, 3, 500
LAG = 0.1                   # s, kv / kp of all seven joint actuators
GRIP_CLOSED = 0.824033      # rad, the driver joint when shut (MolmoSpaces' pi_policy.py)
OUTSIDE, WRIST = "exo_camera_1", "wrist_camera"


def episodes() -> list[dict]:
    out = []
    for task, (_, n) in BENCH.items():
        for i in range(EACH):
            row = i * n // EACH
            out.append(dict(id=f"franka/{task}/{row:04d}/0", robot="franka", task=task, layout=f"{row:04d}", seed=0,
                            cfg=dict(row=row)))
    return out + franka_desk.layouts()


def rpy_to_mat(a):
    from scipy.spatial.transform import Rotation as R
    return R.from_euler("xyz", a).as_matrix()


def mat_to_rpy(m):
    from scipy.spatial.transform import Rotation as R
    return R.from_matrix(m).as_euler("xyz")


class Arm:
    """The flange in the arm's base frame, and MolmoSpaces' IK to it."""

    def __init__(self, robot, model, data, ns):
        self.robot, self.model, self.data = robot, model, data
        self.base, self.site = model.body(f"{ns}fr3_link0").id, model.site(f"{ns}attachment_site").id
        self.arm = robot.robot_view.get_move_group("arm")
        self.grip = robot.robot_view.get_move_group("gripper")
        self.misses = 0
        kin = robot.kinematics
        self.eye = np.eye(4)
        q0 = robot.robot_view.get_qpos_dict()
        # MolmoSpaces solves for the grasp point, relative to the robot's root body. The root is not fr3_link0 (the arm
        # stands on a pedestal), so both fixed steps are measured in one pose of its own model.
        kin.fk(q0, self.eye)
        view, m, d = kin._robot_view, kin._mj_model, kin._mj_data
        root, link0, flange = view.base.pose, np.eye(4), np.eye(4)
        b, s = m.body(f"{ns}fr3_link0").id, m.site(f"{ns}attachment_site").id
        link0[:3, :3], link0[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
        flange[:3, :3], flange[:3, 3] = d.site_xmat[s].reshape(3, 3), d.site_xpos[s]
        leaf = root @ view.get_move_group("arm").leaf_frame_to_robot
        self.root_to_link0, self.flange_to_leaf = np.linalg.inv(root) @ link0, np.linalg.inv(flange) @ leaf
        self.lim = np.asarray(self.arm.joint_pos_limits)

    @staticmethod
    def _rel(d, b, s):
        t = np.eye(4)
        r = d.xmat[b].reshape(3, 3)
        t[:3, :3], t[:3, 3] = r.T @ d.site_xmat[s].reshape(3, 3), r.T @ (d.site_xpos[s] - d.xpos[b])
        return t

    def flange(self):
        return self._rel(self.data, self.base, self.site)

    def joints(self):
        return np.array(self.arm.joint_pos, np.float64)

    def open_(self):
        return 1.0 - float(np.clip(np.asarray(self.grip.joint_pos)[0] / GRIP_CLOSED, 0, 1))

    def solve(self, flange, q0):
        kin = self.robot.kinematics
        qs = {k: np.array(v) for k, v in self.robot.robot_view.get_qpos_dict().items()}
        qs["arm"] = np.array(q0)
        goal = self.root_to_link0 @ flange @ self.flange_to_leaf
        got = kin.ik("arm", goal, ["arm"], qs, self.eye, rel_to_base=True, eps=1e-4, max_iter=50, damping=1e-4)
        if got is None:                 # near a singular pose or out of reach: heavy damping stays close to where it was
            self.misses += 1
            got = kin.ik("arm", goal, ["arm"], qs, self.eye, rel_to_base=True, eps=1e-3, max_iter=30, damping=2e-2)
            got = got or kin._robot_view.get_qpos_dict()
        q = np.array(got["arm"], np.float64)
        step = 2.0 * PER_MODEL_STEP * CONTROL_MS / 1000     # no joint faster than 2 rad/s, the arm's rated speed
        return np.clip(np.clip(q, q0 - step, q0 + step), self.lim[:, 0], self.lim[:, 1])


class Sim:
    ROBOT, HZ = "franka", 5.0

    def __init__(self):
        self.root = Path(os.environ["MLSPACES_ASSETS_DIR"]) / "benchmarks"
        self.files, self.sampler, self.joint_mode, self.act = {}, None, False, 1

    def configure(self, spec):
        """What the policy server says about this robot; run once before the first episode."""
        self.act, self.joint_mode = int(spec["act_steps"]), spec.get("control") == "joint"
        if self.joint_mode:
            self.HZ = 1000 / CONTROL_MS

    def _spec(self, ep):
        from molmo_spaces.evaluation.benchmark_schema import load_all_episodes
        task = "place" if ep["task"] == "desk" else ep["task"]
        if task not in self.files:
            d = self.root / BENCH[task][0]
            sha = hashlib.sha256((d / "benchmark.json").read_bytes()).hexdigest()
            if SHA and sha != SHA[task]:
                raise SystemExit(f"{d.name}: benchmark.json is not the frozen one")
            self.files[task] = load_all_episodes(d.resolve())
        return self.files[task][ep["cfg"]["row"]].model_copy(deep=True)

    def _start(self, spec, kind=None):
        from molmo_spaces.evaluation.configs.evaluation_configs import DummyBenchmarkEvalConfig
        from molmo_spaces.evaluation.eval_main import EvalRuntimeParams
        from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
        from molmo_spaces.utils import grasps
        # v0.2.9 refuses an open / close episode unless it finds a planner's grasp for the handle, and its lookup
        # misses the kitchens' own cabinets. No policy here uses those grasps; the joint is set as recorded.
        grasps.get_joint_grasp_path = lambda *a, **k: Path("unused")
        if self.sampler is not None:
            self.task.close()
            self.sampler.close()
        cfg = DummyBenchmarkEvalConfig(policy_dt_ms=CONTROL_MS, task_horizon=10 ** 6, seed=0)
        cfg.eval_runtime_params = EvalRuntimeParams()
        np.random.seed(0)
        import random
        random.seed(0)
        self.sampler = (kind or JsonEvalTaskSampler)(cfg, spec)
        self.task = self.sampler.sample_task(house_index=spec.house_index)
        if self.task is None:
            raise RuntimeError("the simulator could not build the scene")
        self.task.reset()

    def reset(self, ep):
        self.ep, spec = ep, self._spec(ep)
        desk = ep["task"] == "desk"
        if desk:
            spec = franka_desk.spec_of(spec, ep["cfg"])
        self._start(spec, franka_desk.sampler_class(ep["cfg"]) if desk else None)
        self.text = spec.language.task_description
        env = self.task.env
        self.arm = Arm(env.current_robot, env.current_model, env.current_data, "robot_0/")
        self.desk = franka_desk.Desk(self, ep["cfg"]) if desk else None
        if desk:
            self.desk.settle(self)
        most = round(franka_desk.SECONDS * 1000 / CONTROL_MS) if desk else LIMIT
        self.limit = most if self.joint_mode else most // PER_MODEL_STEP
        self.k = self.act                                   # rows carried out since the last call
        return self._obs()

    def _obs(self):
        # a picture costs as much as the physics, so only those a policy sees: the wrist at a call, the outside
        # camera at every model step (the past frames), and for the 15 Hz reference at a call only
        see, call = self.task.env.render_rgb_frame, self.k >= self.act
        if call:
            self.wrist = np.asarray(see(WRIST))
        if call or not self.joint_mode:
            self.outside = np.asarray(see(OUTSIDE))
        o = dict(image=self.outside, wrist=[self.wrist])
        if self.joint_mode:
            o["state"] = np.concatenate([self.arm.joints(), [1 - self.arm.open_()]])
        else:
            f = self.arm.flange()
            o["state"] = np.concatenate([f[:3, 3], mat_to_rpy(f[:3, :3]), [self.arm.open_()]])
        return o

    def instruction(self):
        return self.text

    def apply(self, row, first):
        row = np.asarray(row, np.float64)
        self.k = 1 if first else self.k + 1
        if self.joint_mode:
            self._control(row[:7], row[7] > 0.5)
            return self._obs(), False, {}
        if first:
            f = self.arm.flange()
            self.goal, self.q = np.concatenate([f[:3, 3], mat_to_rpy(f[:3, :3])]), self.arm.joints()
        self.goal = self.goal + row[:6]                     # the labels are plain differences of x, y, z, roll, pitch, yaw
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = rpy_to_mat(self.goal[3:]), self.goal[:3]
        q1 = self.arm.solve(t, self.q)
        speed = (q1 - self.q) / (PER_MODEL_STEP * CONTROL_MS / 1000)
        for k in range(PER_MODEL_STEP):
            self._control(self.q + (q1 - self.q) * (k + 1) / PER_MODEL_STEP + LAG * speed, row[6] < 0.5)
        self.q = q1
        return self._obs(), False, {}

    def _control(self, joints, shut):
        self.task._apply_action({"arm": joints, "gripper": np.array([255.0 if shut else 0.0])})

    def success(self):
        if self.desk:
            return all(self.desk.cleared())
        return bool(self.task.judge_success())

    def progress(self):
        if self.desk:
            n = self.desk.cleared()
            return sum(n) / len(n), dict(cleared=sum(n), of=len(n), ik_misses=self.arm.misses)
        t, c = self.task, self.task.config.task_config
        r = float(t.get_reward()[0])
        if self.ep["task"] in ("open", "close"):
            p = r / c.task_success_threshold
            flags = dict(reward=round(r, 4))
        else:
            info = t.get_info()[0]
            flags = {k: (round(float(v), 4)) for k, v in info.items() if isinstance(v, (bool, int, float, np.generic))}
            p = r / c.succ_pos_threshold if self.ep["task"] == "pick" else r
        flags["ik_misses"] = self.arm.misses
        return float(np.clip(1.0 if self.success() else p, 0, 1)), flags
