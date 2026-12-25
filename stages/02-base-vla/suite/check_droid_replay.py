"""Does the Franka in the simulator follow real DROID actions? Starts the arm at a recorded episode's first joints,
sends the pose changes the v2 store would give (one model step = 3 recorded frames, chunks of 4 from the measured
pose), and compares the flange with the recording at every step. Contacts are off: only the arm is tested.

  python check_droid_replay.py rows.npz [episodes]     (joint_position, cartesian_position, episode_index of DROID)
"""
from __future__ import annotations

import sys

import mujoco
import numpy as np

import sim_franka as F


def main():
    d = np.load(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    q, x, e = (d[k] for k in ("observation.state.joint_position", "observation.state.cartesian_position", "episode_index"))
    g = d["observation.state.gripper_position"]
    ids = [i for i in np.unique(e) if (e == i).sum() >= 90]
    ids = [ids[k] for k in np.linspace(0, len(ids) - 1, n).astype(int)]
    sim = F.Sim()
    sim.reset([v for v in F.episodes() if v["task"] == "open"][0])
    m, dat = sim.task.env.current_model, sim.task.env.current_data
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    sim._obs = lambda: {}                                # no pictures needed
    for lag in (F.LAG, 0.0):
        F.LAG, rows = lag, []
        for i in ids:
            k = np.flatnonzero(e == i)[::F.PER_MODEL_STEP][:100]
            sim.arm.arm.joint_pos = q[k[0]]
            dat.qvel[:] = 0
            mujoco.mj_forward(m, dat)
            sim.arm.misses = 0
            pos, ang = [], []
            for t in range(len(k) - 1):
                a = x[k[t + 1]] - x[k[t]]
                a[3:] = (a[3:] + np.pi) % (2 * np.pi) - np.pi
                sim.apply(np.r_[a, 1 - g[k[t + 1]]], t % 4 == 0)
                f, r = sim.arm.flange(), F.rpy_to_mat(x[k[t + 1], 3:])
                pos.append(np.linalg.norm(f[:3, 3] - x[k[t + 1], :3]) * 1000)
                ang.append(np.degrees(np.arccos(np.clip((np.trace(f[:3, :3].T @ r) - 1) / 2, -1, 1))))
            path = np.linalg.norm(np.diff(x[k, :3], axis=0), axis=1).sum() * 1000
            rows.append((np.mean(pos), pos[-1], np.max(pos), np.mean(ang), ang[-1], path, sim.arm.misses))
        r = np.array(rows)
        print(f"lead {lag} s, {len(ids)} episodes: position error mean {r[:, 0].mean():.1f} mm, at the end median "
              f"{np.median(r[:, 1]):.1f} (worst {r[:, 1].max():.1f}), path length {r[:, 5].mean():.0f} mm; rotation mean "
              f"{r[:, 3].mean():.2f} deg, end median {np.median(r[:, 4]):.2f} (worst {r[:, 4].max():.2f}); IK misses {int(r[:, 6].sum())}")


if __name__ == "__main__":
    main()
