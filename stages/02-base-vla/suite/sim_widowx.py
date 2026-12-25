"""The WidowX in SimplerEnv, for the suite: the four Bridge tasks on their 24 fixed layouts and three noise seeds
(288 episodes), with stage 1's conversions (sim_eval.sim_state_raw and actions_to_simpler) and the official
limits (60 steps, 120 for the eggplant). The same test as sim_client.py --full, except that the noise follows the
suite's rule, so single episodes differ from that client's.
"""
from __future__ import annotations

import numpy as np

TASKS = {"spoon_on_towel": "widowx_spoon_on_towel", "carrot_on_plate": "widowx_carrot_on_plate",
         "stack_cube": "widowx_stack_cube", "eggplant_in_basket": "widowx_put_eggplant_in_basket"}
TOP_DOWN = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
FLAGS = ("moved_correct_obj", "is_src_obj_grasped", "consecutive_grasp", "src_on_target")


def episodes() -> list[dict]:
    return [dict(id=f"widowx/{t}/{k:02d}/{s}", robot="widowx", task=t, layout=f"{k:02d}", seed=s, cfg=dict(episode_id=k))
            for t in TASKS for s in range(3) for k in range(24)]


class Sim:
    ROBOT, HZ = "widowx", 5.0

    def __init__(self):
        self.task = self.env = None

    def reset(self, ep):
        if ep["task"] != self.task:
            if self.env is not None:
                self.env.close()
            import simpler_env
            self.env, self.task = simpler_env.make(TASKS[ep["task"]]), ep["task"]
        obs, _ = self.env.reset(options=dict(obj_init_options=dict(episode_id=ep["cfg"]["episode_id"])))
        self.limit, self.ok, self.seen = self.env.spec.max_episode_steps, False, {}
        return self._obs(obs)

    def _obs(self, obs):
        from transforms3d.euler import mat2euler
        from transforms3d.quaternions import quat2mat
        e = np.asarray(obs["agent"]["eef_pos"], np.float64)
        return dict(image=obs["image"]["3rd_view_camera"]["rgb"], wrist=[],
                    state=np.concatenate([e[:3], mat2euler(quat2mat(e[3:7]) @ TOP_DOWN.T), e[7:8]]).astype(np.float32))

    def instruction(self):
        return self.env.unwrapped.get_language_instruction()

    def apply(self, row, first):
        from transforms3d.euler import euler2axangle
        axis, angle = euler2axangle(*np.asarray(row[3:6], np.float64))
        a = np.concatenate([np.asarray(row[:3], np.float64), np.asarray(axis) * angle, [2.0 * (row[6] > 0.5) - 1.0]])
        obs, _, term, trunc, info = self.env.step(a)
        self.ok = bool(term)
        for k in FLAGS:
            if k in info:
                self.seen[k] = self.seen.get(k, False) or bool(info[k])
        return self._obs(obs), bool(trunc), info

    def success(self):
        return self.ok

    def progress(self):
        n = sum(self.seen.get(k, False) for k in FLAGS[:3])
        return (1.0 if self.ok else n / 4), {k: int(v) for k, v in self.seen.items()}
