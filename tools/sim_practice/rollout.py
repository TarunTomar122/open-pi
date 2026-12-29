"""Practice-run rollouts in the simulator, recorded for the value expert. Runs in the pipeline-check
environment (SAPIEN 2, Python 3.10), started by app.py; several of these run side by side.

  $PY tools/sim_practice/rollout.py --warm                       # split the YCB collision meshes once
  $PY tools/sim_practice/rollout.py --policy expert --layouts 1100-1109 --shard 0/8 --out DIR
  $PY tools/sim_practice/rollout.py --policy 2b --server http://127.0.0.1:20200 --layouts 1100-1124 --shard 0/8 --out DIR

Stage 5 (iterative filtered imitation; stages/02-base-vla/stage5.py reads what these write):
  $PY tools/sim_practice/rollout.py --policy clean --tasks train --layouts 1100-1249 --claims a --out DIR
  $PY tools/sim_practice/rollout.py --policy 2b --takeover --tasks train --server URL --layouts 2000-2079 --claims a --out DIR
  $PY tools/sim_practice/rollout.py --dev --policy 2b --tasks holdout --server URL --layouts 1000-1049 --claims a --out DIR

Direct mode (side run s5-direct-simpler-1, approved 27 Dec: practice on the four test tasks themselves, never on
their 24 standard start states):
  $PY tools/sim_practice/rollout.py --direct STATES --policy 2b --tasks direct --server URL --layouts 100000-100075 --claims a --out DIR
  $PY tools/sim_practice/rollout.py --direct STATES --dev --policy 2b --tasks direct --server URL --layouts 200000-200099 --claims a --out DIR
STATES is direct_states.py's folder. Layout 100000 + i is practice state i, 200000 + i dev state i; each is checked
again against the 24 standard states before it runs. The scene, objects, camera, step limit and success are
simpler_env.make(task)'s own; only the start positions differ. The policy runs as sim_client.py runs it in the test
(8 predicted, 4 executed, a fresh noise each call keyed on task, layout, seed and call). No takeovers: there is no
scripted expert for these objects, so only the policy's own wins are learnt from.

Tasks: by default the 8 first practice tasks of practice_tasks.py; "train" is all practice tasks. Never
the four test tasks or the two value-check tasks; the held-out ones only with --dev. Layout ids 1100 and
up (--dev: 1000 to 1099, and only the outcome is written, so nothing of it can be trained on). The table photo is one of backgrounds/, picked by (task, layout id),
so all policies see the same scene for the same id. Policies:
  2b       the stage-2b model behind server.py, as sim_client.py runs it: 8 predicted and 4 executed
           (default), or a call every step with the adaptive ensemble (--ensemble adaptive); the
           noise keyed on task, layout, seed and call
  expert   practice_check.py's scripted expert with mistakes: every episode draws a noise level, and
           from it a grasp offset, a turn error, a place offset, jitter on every step, and now and
           then a grip that closes too soon, a drop on the way, or the wrong object. Some episodes
           look again and retry after a missed grasp
  clean    scripted.py's expert, whose steps stay inside Bridge's action range: stage 5's demonstrations
  2b --takeover   the policy acts alone until it fails (3 closed-gripper steps in a row without the
           object, a drop, or no grasp by step 30); then the same expert takes over from there, with
           up to 60 more steps

One .npz per episode, <out>/<policy>/<task>/<layout>-<seed>[-ens].npz:
  jpeg, jpeg_size   the 256 x 256 camera frames (as the policy sees them), one before each step and
                    one after the last: steps + 1 frames
  state             float32 [steps + 1, 7]   Bridge's raw state (sim_eval.sim_state_raw)
  command           float32 [steps, 7]       the action sent: metres, radians (roll, pitch, yaw), gripper 0 or 1
  actor             uint8 [steps]            who sent it: 0 the policy (or the expert's own episode), 1 a takeover
  success           bool [steps + 1]         the task condition after each step (False at row 0)
  meta              JSON: task, instruction, policy, layout, seed, background, success (at the last step,
                    as in every eval here), first success, the grasp flags, the expert's noise
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import sapien.core as sapien

if __name__ == "__main__" and "--warm" not in sys.argv and "-h" not in sys.argv and "--help" not in sys.argv:
    # Before torch and pyarrow are loaded: after them, making the first renderer crashes now and then
    RENDERER = sapien.SapienRenderer()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
S2 = HERE.parents[1] / "stages" / "02-base-vla"
sys.path.insert(0, str(S2))
import ensemble as ENS  # noqa: E402
import sim_client as SC  # noqa: E402  (puts stage 1's simulator client on the path)
from practice_tasks import (DEV_END, DEV_START, FIRST_TASKS, HOLDOUT_TASKS, OBJECTS, PRACTICE_TASKS, REGISTRY,  # noqa: E402
                            ROLLOUT_START, background, check_layout_ids, short, step_limit)

S = SC.S
BACKGROUNDS = sorted((HERE / "backgrounds").glob("bg-*.jpg"))
STEP, TRANSIT = 0.02, 0.03       # metres per step near the objects and above them (practice_check.py)
HZ = 5.0                         # the simulator's control steps per second, as Bridge's
FLAGS = ("is_src_obj_grasped", "consecutive_grasp", "moved_correct_obj", "moved_wrong_obj")


def key_of(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def background_of(task: str, layout: int) -> Path:
    return BACKGROUNDS[background(task, layout)]


def jpeg(frame256: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(frame256).save(b, format="JPEG", quality=90, subsampling=0)     # as every v2 store
    return b.getvalue()


class Recorder:
    """The simulator with a recording of everything it shows and is told."""

    def __init__(self, env, task, layout, control=False, limit=None):
        self.limit, self.actor, self.actors = limit or step_limit(task), 0, []
        if not control:
            img = cv2.cvtColor(cv2.imread(str(background_of(task, layout))), cv2.COLOR_BGR2RGB) / 255
            env.unwrapped.rgb_overlay_img = img      # read at every camera frame
        self.env, self.done, self.info = env, False, {}
        self.obs, info = env.reset(options={"obj_init_options": {"episode_id": layout}})
        self.objects = info["practice_objects"]
        self.jpegs, self.states, self.commands, self.ok, self.frames = [], [], [], [False], []
        self.seen = {k: False for k in FLAGS}
        self._see()

    def _see(self):
        self.frame = S.resize_frame(np.ascontiguousarray(S.camera_frame(self.obs)[..., :3]).astype(np.uint8))
        self.state = S.sim_state_raw(self.obs["agent"]["eef_pos"])
        self.jpegs.append(jpeg(self.frame))
        self.frames.append(self.frame)          # for a run-v2 policy, which also sees the past 5 seconds
        self.states.append(self.state)

    @property
    def n(self):
        return len(self.commands)

    def step(self, sim_action, command):
        self.obs, _, _, truncated, self.info = self.env.step(sim_action)
        self.commands.append(np.asarray(command, np.float32))
        self.actors.append(self.actor)
        self.ok.append(bool(self.info.get("success")))
        for k in FLAGS:
            self.seen[k] |= bool(self.info.get(k))
        self._see()
        self.done = bool(truncated) or self.n >= self.limit

    def over(self):
        return self.done

    @property
    def is_open(self):
        return not self.commands or self.commands[-1][6] > 0.5

    def lasting(self, k):
        """Did the task hold after each of the last k steps?"""
        return len(self.ok) > k and all(self.ok[-k:])


def set_step_limit(env, n: int):
    """Give an environment another step limit: gymnasium's TimeLimit wrapper is the only thing that ends these episodes. The
    registered spec stays as it is."""
    w, found = env, False
    while w is not None:
        d = getattr(w, "__dict__", {})
        if "_max_episode_steps" in d:
            w._max_episode_steps, found = n, True
        if "_cached_spec" in d:      # built from the old limit if something has read it
            w._cached_spec = None
        w = d.get("env")
    if not found or env.spec.max_episode_steps != n:
        sys.exit(f"found no step limit to set to {n} on this environment")


def ask(rec, policy, text: str, task: str, layout: int, seed: int, call: int) -> np.ndarray:
    """The policy's raw chunk for what the recorder shows now, as sim_client.run_episode asks for it: a run-v2 server also gets the
    past frames, the episode and its step."""
    v2 = None
    if policy.v2:
        past, valid = SC.past_frames(rec.frames, policy.v2.get("fps") or HZ, policy.v2["past_seconds"])
        v2 = dict(past_images=past, past_valid=valid, episode=f"{task}/{layout}/{seed}", step=rec.n)
    return policy.act(rec.frame, rec.state, text, S.noise_for(task, layout, seed, call)[0].numpy(), v2)[1]


# ---------- direct mode: the test tasks from other start states ----------
DIRECT_PRACTICE, DIRECT_DEV = 100000, 200000
_DIRECT = {}


def direct_state(states: Path, task: str, lid: int):
    """(state [6], split) of a direct layout id; refuses ids outside the lists and states near a standard one."""
    import direct_states as D
    if task not in _DIRECT:
        _DIRECT[task] = json.loads((states / "states" / f"{task}.json").read_text())
    d = _DIRECT[task]
    for split, lo in (("practice", DIRECT_PRACTICE), ("dev", DIRECT_DEV)):
        if lo <= lid < lo + len(d[split]):
            st = np.asarray(d[split][lid - lo], float)
            break
    else:
        sys.exit(f"{task}: layout {lid} is no direct practice or dev state")
    if D.near(st[None], D.test_states(task), task).any():
        sys.exit(f"{task}: layout {lid} is near one of the 24 standard states")
    return st, split


class DirectRecorder(Recorder):
    """The Recorder on simpler_env.make(task), started from one state instead of one of its 24 grids."""

    def __init__(self, env, task, layout, state):
        import direct_states as D
        u = env.unwrapped
        # PutOnBridgeInSceneEnv.reset picks xy_configs[(e % (nx * nq)) // nq] and quat_configs[e % nq]: with one of each, ours
        u._xy_configs = [np.array([state[0:2], state[2:4]], float)]
        u._quat_configs = [np.array(D.quats(state), float)]
        self.limit, self.actor, self.actors = env.spec.max_episode_steps, 0, []
        self.env, self.done, self.info = env, False, {}
        self.obs, info = env.reset(options={"obj_init_options": {"episode_id": 0}})
        got = np.r_[u.episode_source_obj.pose.p[:2], u.episode_target_obj.pose.p[:2]]
        # The objects settle a little; a wrong state moves them far. The eggplant's target is an invisible plane the
        # sink scene places itself (the same in the test), so only the eggplant is checked there.
        # The eggplant rolls a few cm in the sink as it settles, in the test too. A state whose objects are thrown far
        # (a long spoon or carrot that starts inside the other object) is a bad start: no episode, a stub instead.
        egg = task == D.TASKS[3]
        n, tol = (2, 0.07) if egg else (4, 0.03)
        self.bad = None
        if np.abs(got[:n] - state[:n]).max() > tol:
            self.bad = f"the objects start at {got.round(3).tolist()}, not {np.round(state[:4], 3).tolist()}"
            return
        self.objects = [(u.episode_source_obj.name, "source"), (u.episode_target_obj.name, "target")]
        self.text = env.get_language_instruction()
        self.jpegs, self.states, self.commands, self.ok, self.frames = [], [], [], [False], []
        self.seen = {k: False for k in FLAGS}
        self._see()


def run_direct(rec: DirectRecorder, policy, task: str, layout: int, seed: int) -> dict:
    """As sim_client.run_episode in the test: 8 predicted, 4 executed, noise_for(task, layout, seed, call)."""
    text, call = SC.normalise_instruction(rec.text), 0
    while not rec.done:
        raw = ask(rec, policy, text, task, layout, seed, call)
        call += 1
        for r, a in list(zip(raw, S.actions_to_simpler(raw)))[:4]:
            rec.step(a, np.r_[r[:6], float(r[6] > 0.5)])
            if rec.done:
                break
    return dict(calls=call)


TURN_LO, TURN_HI, HOLD_OPEN = -0.1728, 0.1669, np.deg2rad(20)      # Bridge's yaw range a step (scripted.py)


def run_guided(rec: DirectRecorder, policy, task: str, layout: int, seed: int, yaw: float) -> dict:
    """Practice only: run_direct, but until the object is held the wrist angle is steered to the one that grasps it, and
    the gripper stays open and does not go down while more than 20 degrees are left. The policy sends all the rest.
    The recorded command is what was sent, so a win teaches the turn. Never in a dev check or the test."""
    import direct_states as D
    want, done, held = float(D.needed_turn(yaw)), 0.0, False
    text, call, steered = SC.normalise_instruction(rec.text), 0, 0
    while not rec.done:
        raw = ask(rec, policy, text, task, layout, seed, call)
        call += 1
        for r in np.array(raw[:4], np.float32):
            held = held or bool(rec.info.get("is_src_obj_grasped"))
            if not held:
                left = want - done
                r[5] = np.clip(left, TURN_LO, TURN_HI)
                done += float(r[5])
                steered += 1
                if abs(left) > HOLD_OPEN:
                    r[2], r[6] = max(float(r[2]), 0.0), 1.0
            rec.step(S.actions_to_simpler(r[None])[0], np.r_[r[:6], float(r[6] > 0.5)])
            if rec.done:
                break
    return dict(calls=call, guided=True, steered_steps=steered, wanted_turn=round(want, 4))


REACH_STEP, REACH_CLOSE = 0.02, 0.015       # metres a step (scripted.py's STEP) and the horizontal error that ends the steering


def reach_error(env) -> np.ndarray:
    """The source object's centre minus the gripper's tool point, x and y in the robot's base frame (the frame of the
    Bridge action's translation, arm_pd_ee_target_delta_pose_align2)."""
    u = env.unwrapped
    base = u.agent.robot.pose.to_transformation_matrix()
    inv = np.linalg.inv(base)
    obj = inv @ np.r_[u.episode_source_obj.pose.p, 1.0]
    tcp = inv @ np.r_[u.tcp.pose.p, 1.0]
    return (obj - tcp)[:2]


def run_reach(rec: DirectRecorder, policy, task: str, layout: int, seed: int) -> dict:
    """Practice only: run_direct, but until the gripper is within REACH_CLOSE of the object's centre (x, y), its x and y
    are steered there (at most REACH_STEP a step), z is held and the gripper stays open, so the hand lines up over the
    object before it goes down. From then on the policy acts alone. Never in a dev check or the test."""
    text, call, steered, aligned = SC.normalise_instruction(rec.text), 0, 0, False
    while not rec.done:
        raw = ask(rec, policy, text, task, layout, seed, call)
        call += 1
        for r in np.array(raw[:4], np.float32):
            if not aligned:
                err = reach_error(rec.env)
                if np.linalg.norm(err) < REACH_CLOSE:
                    aligned = True
                else:
                    r[0:2] = np.clip(err, -REACH_STEP, REACH_STEP)
                    r[2], r[6] = 0.0, 1.0
                    steered += 1
            rec.step(S.actions_to_simpler(r[None])[0], np.r_[r[:6], float(r[6] > 0.5)])
            if rec.done:
                break
    return dict(calls=call, guided=True, guide="reach", steered_steps=steered, aligned=aligned)


# ---------- the 2b policy ----------
def run_2b(rec: Recorder, policy, task: str, layout: int, seed: int, ensemble: str) -> dict:
    text, call = SC.normalise_instruction(REGISTRY[task]["instruction"]), 0
    if ensemble == "adaptive":           # a call every step, each action blended (ensemble.py)
        d = ENS.DEFAULTS["adaptive"]
        ens = ENS.Ensembler("adaptive", d["horizon"], alpha=d["alpha"])
        while not rec.done:
            raw = ask(rec, policy, text, task, layout, seed, rec.n)
            ens.add(rec.n, raw)
            r, _ = ens.act(rec.n)
            rec.step(S.actions_to_simpler(r[None])[0], np.r_[r[:6], float(r[6] > 0.5)])
        return dict(calls=rec.n)
    while not rec.done:
        raw = ask(rec, policy, text, task, layout, seed, call)
        call += 1
        for r, a in list(zip(raw, S.actions_to_simpler(raw)))[:4]:
            rec.step(a, np.r_[r[:6], float(r[6] > 0.5)])
            if rec.done:
                break
    return dict(calls=call)


# ---------- the expert with mistakes ----------
def draw_mistakes(rng, level: float) -> dict:
    """level 0 is the clean expert; about 1 fails half the time."""
    u = rng.random
    return dict(level=round(level, 3), grasp=(rng.normal(0, 0.014, 2) * level).tolist(),
                grasp_z=float(abs(rng.normal(0, 0.010)) * level), turn=float(rng.normal(0, 0.30) * level),
                place=(rng.normal(0, 0.028, 2) * level).tolist(), jitter=float(rng.uniform(0.001, 0.005) * level),
                drop_z=float(rng.uniform(0, 0.03) * min(level, 1)), hold=1 if u() < 0.15 * level else 3,
                slip=bool(u() < 0.08 * level), wrong=bool(u() < 0.10 * level), speed=float(rng.uniform(0.8, 1.15)),
                retry=bool(u() < 0.5))


def run_expert(rec: Recorder, task: str, m: dict, rng) -> dict:
    """practice_check.expert_episode's plan with the mistakes m."""
    u = rec.env.unwrapped
    base = u.agent.robot.pose.inv()
    spec, lay = REGISTRY[task], u._layout["objects"]
    from transforms3d.euler import quat2euler
    cur = {"p": np.array((base * u.tcp.pose).p, float), "yaw": 0.0}
    others = [k for k in range(1, len(lay)) if lay[k]["role"] != "target"]
    pick = int(rng.choice(others)) if m["wrong"] and others else 0     # the wrong object, if there is one
    m["wrong"] = bool(pick)
    obj = OBJECTS[lay[pick]["name"]]
    h = obj["size"][1 if lay[pick]["upright"] else 2]
    tall = max([OBJECTS[o["name"]]["size"][1 if o["upright"] else 2] for i, o in enumerate(lay) if i != pick] + [0.0])
    table = (base * u.episode_objs[pick].pose).p[2] - h / 2
    clear = table + tall + 0.05

    def send(d, dyaw, grip):
        if rec.done:
            return
        d = np.asarray(d, float) + (rng.normal(0, m["jitter"], 3) if np.any(d) else 0)
        cur["p"] = cur["p"] + d
        cur["yaw"] += dyaw
        rec.step(np.r_[d, 0, 0, dyaw, grip], np.r_[d, 0, 0, dyaw, (grip + 1) / 2])

    def move(to, grip, drop_at=None):
        to = np.asarray(to, float)
        for _ in range(40):
            d = to - cur["p"]
            n = np.linalg.norm(d)
            if rec.done or n < max(2e-3, 1.5 * m["jitter"]):
                return
            fast = abs(d[2]) < 5e-3 and cur["p"][2] >= clear - 5e-3
            if drop_at is not None and np.linalg.norm(d[:2]) < drop_at:
                grip = 1                                     # lets go on the way
            send(d * min(1.0, m["speed"] * (TRANSIT if fast else STEP) / n), 0.0, grip)

    def grasp(offset, z_off, turn, hold):
        pose = base * u.episode_objs[pick].pose
        p = np.array(pose.p, float)
        z = max(p[2], table + 0.012) + z_off
        want = turn
        if "yaw0" in obj:
            y = quat2euler(u.episode_objs[pick].pose.q, "sxyz")[2]
            want += float(np.arctan2(np.sin(y - obj["yaw0"]), np.cos(y - obj["yaw0"])))
        up, xy = max(clear, z + 0.07), p[:2] + offset
        move([*cur["p"][:2], max(cur["p"][2], up)], 1)
        move([*xy, up], 1)
        while abs(want - cur["yaw"]) > 1e-3 and not rec.done:
            send(np.zeros(3), float(np.clip(want - cur["yaw"], -0.25, 0.25)), 1)
        move([*xy, z], 1)
        for _ in range(hold):
            send(np.zeros(3), 0.0, -1)
        move([*xy, max(clear, z + 0.10)], -1)

    grasp(np.array(m["grasp"]), m["grasp_z"], m["turn"], m["hold"])
    held = lambda: bool(u.agent.check_grasp(u.episode_objs[pick]))
    retried = False
    if m["retry"] and not rec.done and rec.n < 34 and not held():
        retried = True
        grasp(np.array(m["grasp"]) * 0.2, 0.0, m["turn"] * 0.2, 3)
    if spec["kind"] != "lift":
        tgt = base * u.episode_target_obj.pose
        top = tgt.p[2] + OBJECTS[spec["target"]]["size"][2] / 2
        drop = top + (0.01 if spec["kind"] == "in" else 0.005) + h / 2 + m["drop_z"]
        xy = tgt.p[:2] + np.array(m["place"])
        move([*xy, max(clear, drop + 0.06)], -1, drop_at=float(rng.uniform(0.03, 0.10)) if m["slip"] else None)
        move([*xy, drop], 1 if m["slip"] else -1)
        for _ in range(4):
            send(np.zeros(3), 0.0, 1)
        move([*xy, drop + 0.06], 1)
    end = rec.n
    while not rec.done:
        send(np.zeros(3), 0.0, -1 if spec["kind"] == "lift" else 1)
    return dict(noise=m, retried=retried, plan_end=end)


# ---------- stage 5: clean demonstrations and takeovers ----------
MISSED, NO_GRASP_BY, DROP_WAIT, STUCK, EXTRA = 3, 30, 3, 25, 60
STAY = 6            # steps the success must hold before a scripted episode ends early


class Trigger:
    """When a policy's attempt has failed: MISSED closed-gripper steps in a row without the object, a drop
    (the grasp is gone and the task is not done DROP_WAIT steps later), no grasp by step NO_GRASP_BY, or (where the
    object must be put somewhere) STUCK steps in a row with the object in the fingers."""

    def __init__(self, lift=False):
        self.lift = lift
        self.empty, self.held, self.lost, self.ever = 0, 0, 0, False

    def __call__(self, step: int, grasped: bool, closed: bool, success: bool) -> str:
        self.empty = self.empty + 1 if closed and not grasped and not success and not self.lost else 0
        if grasped:
            self.held, self.lost = self.held + 1, 0
            self.ever = self.ever or self.held >= 2
        elif success:
            self.held = self.lost = 0
        elif self.held >= 2 or self.lost:
            self.held, self.lost = 0, self.lost + 1
        else:
            self.held = 0
        if self.empty >= MISSED:
            return "missed"
        if self.lost >= DROP_WAIT:
            return "drop"
        if self.held >= STUCK and not success and not self.lift:
            return "stuck"
        return "no grasp" if step >= NO_GRASP_BY and not self.ever and not success else ""


def scripted(rec: Recorder, task: str, rng, noise=1.0) -> dict:
    from scripted import Scripted
    e = Scripted(rec, task, rng, S.actions_to_simpler, noise)
    lift = REGISTRY[task]["kind"] == "lift"
    if lift:                                  # it holds the object up: over once that has lasted
        over = rec.over
        rec.over = lambda: over() or rec.lasting(STAY)
    e.run()
    while not rec.done and not rec.lasting(STAY):
        here, _ = e.target()
        e.step(here, None, not lift)
    return dict(tries=e.tries, plan_end=rec.n)


def run_takeover(rec: Recorder, policy, task: str, layout: int, seed: int) -> dict:
    """The policy, 8 predicted and 4 executed, until Trigger; then the expert, from the same state."""
    text, call, trig, why = SC.normalise_instruction(REGISTRY[task]["instruction"]), 0, Trigger(REGISTRY[task]["kind"] == "lift"), ""
    while not rec.done and not why:
        raw = ask(rec, policy, text, task, layout, seed, call)
        call += 1
        for r, a in list(zip(raw, S.actions_to_simpler(raw)))[:4]:
            rec.step(a, np.r_[r[:6], float(r[6] > 0.5)])
            why = trig(rec.n, bool(rec.info.get("is_src_obj_grasped")), not rec.is_open, rec.ok[-1])
            if rec.done or why:
                break
    out = dict(calls=call, takeover=-1)
    if why and not rec.done:
        out.update(takeover=rec.n, why=why)
        rec.actor, rec.limit = 1, rec.n + EXTRA
        out.update(scripted(rec, task, np.random.default_rng(key_of("open-pi1 takeover v1", task, layout, seed))))
    return out


# ---------- the job ----------
def claimed(jobs, folder: Path, block=6):
    """The jobs in blocks of one task, each block for the first process that asks: tasks take different times. The
    blocks go round the tasks, so a job that is cut short has every task. A file STOP in the folder ends it."""
    folder.mkdir(parents=True, exist_ok=True)
    by = {}
    for j in jobs:
        by.setdefault(j[0], []).append(j)
    blocks = sorted((i, n, js[i:i + block]) for n, js in enumerate(by.values()) for i in range(0, len(js), block))
    for i, n, b in blocks:
        if (folder / "STOP").exists():
            return
        try:
            os.close(os.open(folder / f"{n:02d}-{i:05d}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        yield from b


def save(path: Path, rec: Recorder, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, jpeg=np.frombuffer(b"".join(rec.jpegs), np.uint8), jpeg_size=np.array([len(j) for j in rec.jpegs], np.int32),
                 state=np.stack(rec.states).astype(np.float32), command=np.stack(rec.commands).astype(np.float32),
                 actor=np.array(rec.actors, np.uint8), success=np.array(rec.ok, bool), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--direct", type=Path, default=None, help="direct mode: direct_states.py's folder (see above)")
    ap.add_argument("--guide-reach", action="store_true", help="--direct practice on the eggplant: steer the hand's x, y over it until close (run_reach)")
    ap.add_argument("--guide-turn", action="store_true", help="--direct practice on the spoon and the carrot: steer the wrist angle until the grasp (run_guided)")
    ap.add_argument("--warm", action="store_true", help="split the YCB collision meshes, once, before many processes start")
    ap.add_argument("--policy", choices=["2b", "expert", "clean"])
    ap.add_argument("--takeover", action="store_true", help="2b: the scripted expert goes on where the policy fails")
    ap.add_argument("--dev", action="store_true", help="dev layouts (1000-1099), also of the held-out tasks; writes outcomes only")
    ap.add_argument("--claims", help="share the episodes with the other processes that have the same name here, not by --shard")
    ap.add_argument("--tag", default="", help="kept in every episode's meta (the round)")
    ap.add_argument("--server", default=None)
    ap.add_argument("--ensemble", default="none", choices=["none", "adaptive"], help="2b: how its chunks are executed")
    ap.add_argument("--tasks", nargs="+", default=FIRST_TASKS, help='names, or "train" (all practice tasks) and "holdout"')
    ap.add_argument("--layouts", default="1100-1109", help="first-last")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--levels", default="{}", help="expert: JSON {task: noise level scale} (default 1)")
    ap.add_argument("--control", action="store_true",
                    help="keep the test table's photo, to compare win rates; goes to control/ and is never packed")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=False)
    ap.add_argument("--seconds", type=float, default=3000, help="start no episode after this long")
    args = ap.parse_args()
    import practice_envs as E
    if args.warm:
        for o in OBJECTS.values():
            if o["source"] == "ycb":
                E._collision_parts(E.ycb_dir() / "models" / o["model"], E.ycb_dir() / "collision_parts" / o["model"])
        return
    cv2.setNumThreads(1)
    t_start = time.time()
    a, b = map(int, args.layouts.split("-"))
    if args.direct:
        return main_direct(args, a, b, t_start)
    args.tasks = [t for g in args.tasks for t in {"train": PRACTICE_TASKS, "holdout": HOLDOUT_TASKS}.get(g, [g])]
    allowed = PRACTICE_TASKS + (HOLDOUT_TASKS if args.dev else [])
    if set(args.tasks) - set(allowed):
        sys.exit(f"not allowed here: {sorted(set(args.tasks) - set(allowed))}")
    if args.dev and (a < DEV_START or b > DEV_END or args.takeover):
        sys.exit(f"--dev runs layouts {DEV_START} to {DEV_END}, without takeovers")
    if not args.dev and a < ROLLOUT_START:
        sys.exit(f"layouts start at {ROLLOUT_START}")
    k, n = map(int, args.shard.split("/"))
    levels = json.loads(args.levels)
    # each process takes a run of tasks, so it builds few environments
    jobs = [(t, lid) for t in args.tasks for lid in range(a, b + 1)]
    jobs = claimed(jobs, Path(args.out) / "claims" / args.claims) if args.claims else jobs[len(jobs) * k // n: len(jobs) * (k + 1) // n]
    policy = SC.RemotePolicy(args.server, 600) if args.policy == "2b" else None
    env, env_task = None, None
    for task, lid in jobs:
        name = f"{lid}-{args.seed}" + ("-ens" if args.policy == "2b" and args.ensemble == "adaptive" else "")
        rel = Path("control" if args.control else "dev" if args.dev else ".") / args.policy / task / f"{name}.{'json' if args.dev else 'npz'}"
        out = Path(args.out) / rel
        if out.exists():
            continue
        if time.time() - t_start > args.seconds:
            print(f"shard {k}: out of time", flush=True)
            break
        check_layout_ids(task, [lid])
        if env_task != task:
            if env is not None:
                env.close()
            env, env_task = E.make(task), task
            if args.takeover:
                set_step_limit(env, step_limit(task) + EXTRA)
        t0 = time.time()
        rec = Recorder(env, task, lid, args.control)
        if args.policy == "2b" and args.takeover:
            extra = dict(run_takeover(rec, policy, task, lid, args.seed), ckpt=policy.info["ckpt"], weights=policy.info["weights"], run_id=policy.info["run_id"])
        elif args.policy == "clean":
            extra = scripted(rec, task, np.random.default_rng(key_of("open-pi1 clean demo v1", task, lid, args.seed)))
        elif args.policy == "2b":
            extra = dict(run_2b(rec, policy, task, lid, args.seed, args.ensemble), ensemble=args.ensemble, ckpt=policy.info["ckpt"], weights=policy.info["weights"])
        else:
            rng = np.random.default_rng(key_of("open-pi1 noisy expert v1", task, lid, args.seed))
            extra = run_expert(rec, task, draw_mistakes(rng, float(rng.uniform(0, 2) * levels.get(task, 1.0))), rng)
        first = next((i for i, x in enumerate(rec.ok) if x), None)
        meta = dict(task=task, instruction=REGISTRY[task]["instruction"], policy=args.policy, layout=lid, seed=args.seed,
                    background="test photo" if args.control else background_of(task, lid).stem, objects=rec.objects, steps=rec.n, success=rec.ok[-1],
                    first_success=first, flags=rec.seen, tag=args.tag, sim_data=True, **extra)
        if args.dev:                          # the outcome alone: no frame, state or action of a dev episode is kept
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(meta) + "\n")
        else:
            save(out, rec, meta)
        print(f"{args.policy} {short(task)} {lid}: {'WIN' if rec.ok[-1] else 'fail'} first {first} of {rec.n} "
              + (f"takeover at {extra['takeover']} ({extra.get('why', 'none')}) " if args.takeover else "") +
              f"grasped {rec.seen['is_src_obj_grasped']} {time.time() - t0:.1f} s", flush=True)


def main_direct(args, a, b, t_start):
    import direct_states as D
    import simpler_env
    args.tasks = [t for g in args.tasks for t in (D.TASKS if g == "direct" else [g])]
    if set(args.tasks) - set(D.TASKS):
        sys.exit(f"--direct runs only {D.TASKS}")
    if args.policy != "2b" or args.takeover or args.control or args.ensemble != "none":
        sys.exit("--direct: --policy 2b alone, without --takeover, --control or --ensemble")
    if args.guide_turn and (args.dev or set(args.tasks) - set(D.TASKS[:2])):
        sys.exit("--guide-turn: practice on the spoon and the carrot only, never a dev check")
    if args.guide_reach and (args.dev or args.guide_turn or set(args.tasks) - {D.TASKS[3]}):
        sys.exit("--guide-reach: practice on the eggplant only, never a dev check, not with --guide-turn")
    lo = DIRECT_DEV if args.dev else DIRECT_PRACTICE
    if not lo <= a <= b < lo + 100000:
        sys.exit(f"--direct{' --dev' if args.dev else ''}: layouts {lo} and up")
    k, n = map(int, args.shard.split("/"))
    jobs = [(t, lid) for t in args.tasks for lid in range(a, b + 1)]
    jobs = claimed(jobs, Path(args.out) / "claims" / args.claims) if args.claims else jobs[len(jobs) * k // n: len(jobs) * (k + 1) // n]
    policy = SC.RemotePolicy(args.server, 600)
    env, env_task = None, None
    for task, lid in jobs:
        out = Path(args.out) / ("dev" if args.dev else ".") / "2b" / task / f"{lid}-{args.seed}.{'json' if args.dev else 'npz'}"
        if out.exists():
            continue
        if time.time() - t_start > args.seconds:
            print(f"shard {k}: out of time", flush=True)
            break
        state, split = direct_state(args.direct, task, lid)
        if split != ("dev" if args.dev else "practice"):
            sys.exit(f"{task} {lid} is a {split} state")
        if env_task != task:
            if env is not None:
                env.close()
            env, env_task = simpler_env.make(task), task
        t0 = time.time()
        rec = DirectRecorder(env, task, lid, state)
        if rec.bad:                  # a stub: the driver counts it as done, the pack and the dev score skip it
            meta = dict(task=task, layout=lid, seed=args.seed, direct=True, split=split, state=state.tolist(), skipped=rec.bad,
                        success=False, policy="2b", tag=args.tag, sim_data=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            if args.dev:
                out.write_text(json.dumps(meta) + "\n")
            else:
                tmp = out.with_suffix(".tmp")
                with open(tmp, "wb") as f:
                    np.savez(f, meta=np.array(json.dumps(meta)))
                os.replace(tmp, out)
            print(f"direct {D.TASKS.index(task)} {lid}: bad start, skipped ({rec.bad})", flush=True)
            continue
        played = (run_guided(rec, policy, task, lid, args.seed, state[4]) if args.guide_turn else
                  run_reach(rec, policy, task, lid, args.seed) if args.guide_reach else run_direct(rec, policy, task, lid, args.seed))
        extra = dict(played, ckpt=policy.info["ckpt"], weights=policy.info["weights"],
                     run_id=policy.info["run_id"], takeover=-1)
        first = next((i for i, x in enumerate(rec.ok) if x), None)
        meta = dict(task=task, instruction=rec.text, policy="2b", layout=lid, seed=args.seed, direct=True, split=split,
                    state=state.tolist(), background="simpler standard", objects=rec.objects, steps=rec.n, success=rec.ok[-1],
                    first_success=first, flags=rec.seen, tag=args.tag, sim_data=True, **extra)
        if args.dev:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(meta) + "\n")
        else:
            save(out, rec, meta)
        print(f"direct {D.TASKS.index(task)} {lid}: {'WIN' if rec.ok[-1] else 'fail'} first {first} of {rec.n} "
              f"grasped {rec.seen['is_src_obj_grasped']} {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
