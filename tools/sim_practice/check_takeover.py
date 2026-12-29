"""Does the scripted expert finish what a failing policy began? No model and no GPU: the "policy" here is made
up. It goes for the object as a policy does, 8 steps predicted and 4 executed, and fails in one of six ways:
it grasps beside the object, lets it fall on the way, wanders with a tilted wrist, pushes the object about, turns
the wrist half a circle, or grasps the object and never puts it down.

  $PY tools/sim_practice/check_takeover.py --layouts 1100-1104 --out DIR      # 21 tasks x 5 = 105 episodes
The takeover code, the trigger and the files are rollout.py's own. The aim is 80% of the takeovers won."""
import argparse
import json
from collections import Counter
from pathlib import Path

import sapien.core as sapien

RENDERER = sapien.SapienRenderer()      # before torch is loaded (rollout.py)
import numpy as np  # noqa: E402

import rollout as R  # noqa: E402
import practice_tasks as P  # noqa: E402

WAYS = ("beside", "drop", "wander", "push", "turned", "hold")


class Bad:
    v2 = None          # rollout.ask: no past frames

    def __init__(self, rec, way, rng):
        self.rec, self.way, self.rng = rec, way, rng
        self.u = rec.env.unwrapped
        self.base, self.arm = self.u.agent.robot.pose.inv(), self.u.agent.controller.controllers["arm"]
        a = rng.uniform(0, 2 * np.pi)
        self.off = np.array([np.cos(a), np.sin(a), 0]) * {"beside": rng.uniform(0.035, 0.06), "push": 0.03}.get(way, 0.0)
        self.tilt = rng.uniform(-0.04, 0.04, 3) if way == "wander" else np.array([0, 0, rng.choice([-1, 1]) * rng.uniform(0.09, 0.12)]) if way == "turned" else np.zeros(3)
        self.goal = np.array([rng.uniform(0.2, 0.38), rng.uniform(-0.12, 0.12), rng.uniform(0.05, 0.2)])

    def act(self, *_):
        n, out = self.rec.n, []
        p = np.array(self.arm._target_pose.p, float)
        src = np.array((self.base * self.u.episode_source_obj.pose).p, float)
        low = src + self.off + [0, 0, 0.008]
        for k in range(8):
            open_ = 1.0
            if self.way in ("wander", "turned"):
                goal = self.goal
            elif n + k < 6:
                goal = np.r_[(src + self.off)[:2], 0.14]
            elif n + k < 15:
                goal = low
            elif self.way == "push":
                goal = np.r_[(src - 2 * self.off)[:2], low[2]]
            else:
                open_ = 0.0 if self.way == "beside" or n + k < 24 or self.way == "hold" else 1.0
                goal = low if n + k < 18 else np.r_[p[:2] + [0.01, 0.01], 0.16]
            d = np.clip(goal - p, -0.024, 0.024)
            p = p + d
            out.append(np.r_[d, self.tilt, open_])
        return None, np.array(out, np.float32), None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=P.PRACTICE_TASKS)
    ap.add_argument("--layouts", default="1100-1104")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import practice_envs as E
    lo, hi = map(int, a.layouts.split("-"))
    n, won, alone, whys, by = Counter(), Counter(), 0, Counter(), Counter()
    for t, task in enumerate(a.tasks):
        env = E.make(task)
        R.set_step_limit(env, P.step_limit(task) + R.EXTRA)
        for lid in range(lo, hi + 1):
            way = WAYS[(t + lid) % len(WAYS)]
            rec = R.Recorder(env, task, lid)
            x = R.run_takeover(rec, Bad(rec, way, np.random.default_rng(R.key_of("bad policy", task, lid))), task, lid, 0)
            ok = rec.ok[-1]
            print(f"{P.short(task)} {lid} {way}: takeover at {x['takeover']} ({x.get('why')}), {'WIN' if ok else 'fail'} after {rec.n}, "
                  f"{x.get('tries')} tries", flush=True)
            c = np.stack(rec.commands)[np.array(rec.actors) == 1]
            if len(c):
                import scripted as X
                assert (c[:, :6] >= X.LO - 1e-6).all() and (c[:, :6] <= X.HI + 1e-6).all(), "outside Bridge's range"
                n[way], whys[x["why"]], by[P.short(task)] = n[way] + 1, whys[x["why"]] + 1, by[P.short(task)] + ok
                won[way] += ok
            else:
                alone += 1
        env.close()
    total = sum(n.values())
    r = dict(takeovers=total, won=sum(won.values()), rate=round(sum(won.values()) / max(total, 1), 3), by_way={w: f"{won[w]}/{n[w]}" for w in n},
             why=dict(whys), won_by_task=dict(by), no_takeover=alone)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "takeover-check.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r))


if __name__ == "__main__":
    main()
