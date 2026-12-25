"""Run a stage-2 policy in the original SimplerEnv on the four WidowX tasks, through sim_server.py.

The simulator half of the bridge. It runs in the pipeline-check environment (Python 3.10, torch
2.5, SAPIEN 2.2.2, the open-pi-zero authors' SimplerEnv fork) with stage 1's overlay on PYTHONPATH,
and reuses stage 1's client (stages/01-noise-into-motion/policy/sim_eval.py) for everything on the
simulator side, so stage 1 and stage 2 are scored the same way:
  image    3rd_view_camera 640 x 480 -> 256 x 256, squashed, cv2 Lanczos (sim_eval.resize_frame)
  state    the fork's eef_pos -> x y z, sxyz Euler angles in Bridge's top-down frame, gripper
           opening (sim_eval.sim_state_raw); the server normalises it
  action   the server's chunk in metres and radians -> position change as is, roll-pitch-yaw
           change as an axis-angle vector, gripper +1 open if above 0.5 else -1
           (sim_eval.actions_to_simpler, from open-pi-zero's Bridge adapter)
  chunks   8 predicted, the first 4 executed, then a new call (open-pi-zero executes 4 too). With
           --ensemble adaptive|vote: a call every step (or every --query-every steps), and the
           action of each step blended from the predictions every kept chunk made for that step
           (ensemble.py: CogACT's adaptive ensemble or VOTE's ensemble voting; the gripper is a
           majority vote). --ensemble none (the default) is the chunked execution above
  layouts  episode_id 0 ... 23 of simpler_env.make(task); success = the task condition at the last
           step (60 steps, 120 for the eggplant). These tasks take episode_id modulo 24 (24 fixed
           layouts each), so ids 24 and up only repeat the same 24 test layouts: there are no
           practice layouts on them, and the client refuses ids above 23
  grasp    the simulator's own progress flags, per episode (where its info has them): whether the
           source object was ever grasped (is_src_obj_grasped), held for 5 steps in a row
           (consecutive_grasp), and whether the right or a wrong object moved (moved_correct_obj,
           moved_wrong_obj), each as "ever" and at the last step; their shares per task go in the
           summary (results.json "grasp")
  noise    keyed on (task, layout, seed, call), the same for every model (sim_eval.noise_for).
           --noise episode: the draw of call 0 on every call of the episode; --noise zero: all zeros
  options  inference-only, all off by default, each in the output tag, results.json and the run
           page's eval line: --noise; --gripper-hysteresis LO HI (ensemble.Hysteresis: 0 closed,
           1 open); a centre crop, which is the server's (sim_server.py --center-crop, or
           sim_eval.sh CKPT --center-crop 0.9; read here from the server's /info); --max-steps N,
           another protocol than the official 60/120 steps, so it never goes on the run page
  suites   --suite test (default): the four WidowX test tasks above. --suite practice: our own
           practice tasks (practice_tasks.py, built by practice_envs.py in the same scene, robot,
           camera and control mode, with other objects), on practice layouts only: ids 1000 to
           1099 are the dev split (tuning, probes), 1100 and up are for rollouts. The practice
           suite refuses any id below 1000 and any test task; the test suite refuses practice
           tasks and, as before, ids above 23. --probe is the stage-2b grasp probe: 3 practice
           tasks x dev layouts 1000 to 1023 x seed 0 (72 episodes, about 15 minutes on one GPU).
Only the policy call differs: it goes to the server as one small HTTP request on a kept-open
connection (the frame, the raw state, the instruction text and the noise).

Run from the repo root, with the server already started (the job script starts both):
  $PY stages/02-base-vla/sim_client.py --server http://127.0.0.1:8765                  # 4 tasks x 24 layouts
  $PY stages/02-base-vla/sim_client.py --server ... --tasks widowx_carrot_on_plate --episodes 3
  $PY stages/02-base-vla/sim_client.py --server ... --full                             # 24 layouts x 3 seeds
  $PY stages/02-base-vla/sim_client.py --server ... --suite practice --probe           # the grasp probe
  $PY stages/02-base-vla/sim_client.py --server ... --suite practice --layouts 24 --seed 0   # dev 1000-1023
  $PY stages/02-base-vla/sim_client.py --server ... --ensemble adaptive              # CogACT's ensemble, a call every step
  python stages/02-base-vla/sim_client.py --server ... --dry-run   # stage 1's drawn stand-in, no simulator

It writes results.json (with per-episode times), an .npz per episode, clips of the first episode (with --probe, of the best try)
of each task, under outputs/stage2/<run id>/sim/<tag>/, and, if that run has a run page folder,
the clips and one eval line there (as sim_eval.py does); --publish then pushes the page. Practice
results stay off the run page (the page shows test scores only).
"""
from __future__ import annotations

import argparse
import http.client
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "stages" / "01-noise-into-motion" / "policy"))
import sim_eval as S  # noqa: E402  (stage 1's simulator client: conversions, clips, run page)
from common import normalise_instruction  # noqa: E402  (sim_eval put the stage-0 data folder on the path)

sys.path.insert(0, str(HERE))
import practice_tasks as P  # noqa: E402  (the practice task list; no simulator needed)
import ensemble as E  # noqa: E402  (test-time action ensembling)

# The practice tasks in sim_eval's tables, so its clips, stand-in and summary read them as they read
# the test tasks.
for _t in P.RUNNABLE:
    S.SHORT.setdefault(_t, P.short(_t))
    S.INSTRUCTIONS.setdefault(_t, P.instruction(_t))


class RemotePolicy:
    """The policy behind sim_server.py, on one kept-open HTTP connection."""

    def __init__(self, url: str, wait: float):
        u = urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.conn = None
        t0 = time.time()
        while True:
            try:
                self.info = json.loads(self._request("GET", "/info"))
                break
            except (OSError, http.client.HTTPException):
                self.conn = None
                if time.time() - t0 > wait:
                    sys.exit(f"no policy server at {url} after {wait:.0f} s")
                time.sleep(5)
        self.server_seconds, self.nonfinite = 0.0, 0
        self.where = {}      # the episode and its step, for a server that keeps text between calls (sim_reason.py)

    def _request(self, method, path, body=None):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=600)
        self.conn.request(method, path, body=body,
                          headers={"Content-Type": "application/octet-stream"} if body is not None else {})
        r = self.conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"policy server: {r.status} {data[:400].decode(errors='replace')}")
        return data

    def act(self, frame256: np.ndarray, state_raw: np.ndarray, instruction: str, noise: np.ndarray):
        buf = io.BytesIO()
        np.savez(buf, image=np.ascontiguousarray(frame256, np.uint8), state=np.asarray(state_raw, np.float32),
                 instruction=np.array(instruction), noise=np.asarray(noise, np.float32).reshape(8, 7),
                 **{k: np.array(v) for k, v in self.where.items()})
        z = np.load(io.BytesIO(self._request("POST", "/act", buf.getvalue())), allow_pickle=False)
        self.server_seconds += float(z["seconds"])
        self.nonfinite += int(z["nonfinite"]) > 0
        return z["chunk_norm"], z["chunk_raw"], z["state_norm"]


GRASP_KEYS = ("is_src_obj_grasped", "consecutive_grasp", "moved_correct_obj", "moved_wrong_obj")
N_LAYOUTS = 24     # the standard WidowX tasks wrap episode_id modulo 24


def clip_rank(rec):
    """How good one try looks, for the probe's clip: success, then a held grasp, then any grasp, then
    moving the right object; an earlier layout wins a tie (the comparison is strict)."""
    g = rec.get("grasp") or {}
    ever = lambda k: bool(g.get(k, {}).get("ever"))
    return (bool(rec.get("success_final")), bool(rec.get("success_ever")), ever("consecutive_grasp"),
            ever("is_src_obj_grasped"), ever("moved_correct_obj"))


def grasp_summary(episodes, tasks):
    """Per task: the share of episodes in which each of the simulator's progress flags was ever
    true, and true at the last step (only flags the simulator reported)."""
    out = {}
    for task in tasks:
        eps = [e for e in episodes if e["task"] == task and e.get("grasp")]
        if not eps:
            continue
        d = {"episodes": len(eps)}
        for k in GRASP_KEYS:
            got = [e["grasp"][k] for e in eps if k in e["grasp"]]
            if got:
                d[f"{k}_ever"] = round(float(np.mean([g["ever"] for g in got])), 4)
                d[f"{k}_final"] = round(float(np.mean([g["final"] for g in got])), 4)
        out[task] = d
    return out


def start_noise(mode: str, task: str, state_id: int, seed: int, call: int) -> np.ndarray:
    """The flow's starting noise [8, 7] for one call (--noise). episode is call 0's fresh draw."""
    if mode == "zero":
        return np.zeros((8, 7), np.float32)
    if mode not in NOISE_RULES:
        raise ValueError(mode)
    return S.noise_for(task, state_id, seed, 0 if mode == "episode" else call)[0].numpy()


def set_step_limit(env, n: int):
    """Give an environment another step limit (--max-steps): gymnasium's TimeLimit wrapper is the only
    thing that ends these episodes. The registered spec stays as it is."""
    w, found = env, False
    while w is not None:
        d = getattr(w, "__dict__", {})
        if "_max_episode_steps" in d:
            w._max_episode_steps, found = n, True
        if "_cached_spec" in d:      # built from the old limit if something has read it
            w._cached_spec = None
        w = d.get("env")
    if not found and isinstance(env.spec, SimpleNamespace):     # the drawn stand-in
        env.spec.max_episode_steps, found = n, True
    if not found or env.spec.max_episode_steps != n:
        sys.exit(f"--max-steps {n}: found no step limit to change on this environment")


def run_episode(env, policy: RemotePolicy, task, state_id, seed, act_steps, ens: E.Ensembler | None = None,
                query_every: int = 1, noise: str = "fresh", hyst: E.Hysteresis | None = None):
    """sim_eval.run_episode with the policy behind the server; the instruction goes as text. With
    an ensembler: a call every query_every steps, and each step's action blended from the chunks.
    noise: --noise. hyst: --gripper-hysteresis, applied to every executed step."""
    obs, _ = env.reset(options={"obj_init_options": {"episode_id": state_id}})
    instruction = normalise_instruction(env.get_language_instruction())
    limit = env.spec.max_episode_steps
    frames = [S.camera_frame(obs)]
    states, chunks, sim_actions, ever, first, step, call = [], [], [], False, None, 0, 0
    t_policy, done, terminated, info, state0_norm = 0.0, False, False, {}, None
    seen = {}
    s0, n0 = policy.server_seconds, policy.nonfinite
    blended, query_steps, n_cands, newest_won, grip_values = [], [], [], [], []
    if ens is not None:
        ens.reset()
    if hyst is not None:
        hyst.reset(S.sim_state_raw(obs["agent"]["eef_pos"])[6])
    while not done:
        raw_state = S.sim_state_raw(obs["agent"]["eef_pos"])
        policy.where = dict(episode=f"{task}/{state_id}/{seed}", step=step)
        t0 = time.time()
        _, raw_chunk, state_n = policy.act(S.resize_frame(frames[-1]), raw_state, instruction,
                                           start_noise(noise, task, state_id, seed, call))
        t_policy += time.time() - t0
        state0_norm = state_n if state0_norm is None else state0_norm
        states.append(raw_state)
        chunks.append(raw_chunk)
        query_steps.append(step)
        call += 1
        if ens is None:
            env_actions = S.actions_to_simpler(raw_chunk)[:act_steps]
        else:          # the next query_every steps, each blended when it comes (lazily, below)
            ens.add(step, raw_chunk)
            env_actions = range(query_every)
        for i, a in enumerate(env_actions):
            if ens is None:
                if hyst is not None:
                    grip_values.append(float(raw_chunk[i][6]))
                    a[6] = 2.0 * hyst.step(grip_values[-1]) - 1.0
            else:
                raw_a, how = ens.act(step)
                if hyst is not None:
                    grip_values.append(how["gripper_value"])
                    raw_a[6] = hyst.step(grip_values[-1])
                blended.append(raw_a)
                n_cands.append(how["n"])
                if "newest_set_won" in how:
                    newest_won.append(how["newest_set_won"])
                a = S.actions_to_simpler(raw_a[None])[0]
            obs, _, terminated, truncated, info = env.step(a)
            step += 1
            sim_actions.append(a)
            frames.append(S.camera_frame(obs))
            for k in GRASP_KEYS:
                if k in info:
                    seen[k] = seen.get(k, False) or bool(info[k])
            if info.get("success") and not ever:
                ever, first = True, step
            if truncated:
                done = True
                break
        instruction = normalise_instruction(env.get_language_instruction())   # fixed in these four tasks
    stats = {k: bool(v) for k, v in (info.get("episode_stats") or {}).items()}
    rec = dict(task=task, instruction=instruction, state_id=state_id, eval_seed=seed,
               success_final=bool(terminated), success_ever=ever, first_success_step=first,
               exec_steps=step, step_limit=limit, policy_calls=call, text_source="instruction text (stage 2)",
               episode_stats=stats, state0_raw=np.round(states[0], 5).tolist(),
               state0_clipped_dims=int(np.sum(np.abs(state0_norm[:6]) >= 1.0)),
               policy_seconds=round(t_policy, 2), server_seconds=round(policy.server_seconds - s0, 2),
               nonfinite_calls=policy.nonfinite - n0,
               grasp={k: dict(ever=v, final=bool(info.get(k))) for k, v in seen.items()})
    traj = dict(states_raw=np.stack(states), chunks_raw=np.stack(chunks), sim_actions=np.stack(sim_actions),
                query_steps=np.array(query_steps))
    if hyst is not None:
        traj["gripper_values"] = np.array(grip_values)     # what the hysteresis read at each step
    if ens is not None:
        traj["blended_raw"] = np.stack(blended)
        rec["ensemble"] = dict(method=ens.method, mean_candidates=round(float(np.mean(n_cands)), 3))
        if newest_won:
            rec["ensemble"]["newest_set_won"] = round(float(np.mean(newest_won)), 4)
    return rec, frames, traj


def ensemble_label(args) -> str:
    if args.ensemble == "none":
        return f"act {args.act_steps} of 8"
    knob = f"alpha {args.alpha:g}" if args.ensemble == "adaptive" else f"tau {args.vote_tau:g}"
    g = ", newest gripper" if getattr(args, "ensemble_gripper", "vote") == "newest" else ""
    return f"{args.ensemble} ensemble, a call every {args.query_every} step(s), {args.ensemble_horizon} chunks, {knob}{g}"


def ensemble_record(args, episodes) -> dict:
    """The ensemble setting for results.json and the run page's eval line (none: chunked execution)."""
    d = dict(ensemble=args.ensemble, query_every=args.query_every, alpha=args.alpha)
    if args.ensemble != "none":
        d.update(ensemble_horizon=args.ensemble_horizon, gripper_rule=E.GRIPPER_RULES[getattr(args, "ensemble_gripper", "vote")])
        if args.ensemble == "vote":
            d["vote_tau"] = args.vote_tau
            won = [e["ensemble"]["newest_set_won"] for e in episodes if "newest_set_won" in e.get("ensemble", {})]
            d["vote_newest_set_won"] = round(float(np.mean(won)), 4) if won else None
    return d


def check_ensemble(args):
    """Fill the ensemble defaults (ensemble.DEFAULTS) and refuse settings that do not go together;
    the ensembler, or None for chunked execution."""
    if args.ensemble == "none":
        if any(v is not None for v in (args.ensemble_horizon, args.alpha, args.vote_tau)) or args.query_every != 1 \
                or getattr(args, "ensemble_gripper", "vote") != "vote":
            sys.exit("--query-every, --ensemble-horizon, --alpha and --vote-tau need --ensemble adaptive or vote")
        if args.act_steps == 1:
            print("warning: --act-steps 1 without an ensemble is open-loop 1-step replanning (the known-bad "
                  "baseline); --ensemble adaptive or vote blends instead", flush=True)
        args.query_every = None
        return None
    d = E.DEFAULTS[args.ensemble]
    args.ensemble_horizon = args.ensemble_horizon or d["horizon"]
    if args.ensemble == "adaptive":
        if args.vote_tau is not None:
            sys.exit("--vote-tau is for --ensemble vote")
        args.alpha = d["alpha"] if args.alpha is None else args.alpha
    else:
        if args.alpha is not None:
            sys.exit("--alpha is for --ensemble adaptive")
        args.vote_tau = d["tau"] if args.vote_tau is None else args.vote_tau
    try:
        E.check(args.ensemble, args.query_every, args.ensemble_horizon)
    except ValueError as e:
        sys.exit(str(e))
    args.act_steps = None
    return E.Ensembler(args.ensemble, args.ensemble_horizon, alpha=args.alpha, tau=args.vote_tau,
                       gripper=getattr(args, "ensemble_gripper", "vote"))


NOISE_RULES = {"fresh": "torch.randn from a generator seeded by sha256(task|layout|seed|call)",
               "episode": "one draw per episode, reused on every call: torch.randn seeded by sha256(task|layout|seed|0)",
               "zero": "all zeros on every call"}
OPTION_DEFAULTS = {"noise": "fresh", "gripper_hysteresis": None, "center_crop": 1.0, "max_steps": None, "best_of": 1}   # as sim_eval's


def check_options(args) -> E.Hysteresis | None:
    """Refuse inference options that make no sense; the gripper hysteresis, or None."""
    if args.noise == "zero" and len(args.seeds) > 1:
        sys.exit("--noise zero makes every seed the same run: use one seed (and not --full)")
    if args.max_steps is not None and args.max_steps < 1:
        sys.exit("--max-steps needs at least 1 step")
    if args.gripper_hysteresis is None:
        return None
    try:
        return E.Hysteresis(*args.gripper_hysteresis)
    except ValueError as e:
        sys.exit(str(e))


def option_record(args, info: dict) -> dict:
    """The inference options for results.json. The crop is what the server says it does."""
    crop = float(info.get("center_crop") or 1.0)
    if not 0 < crop <= 1:
        sys.exit(f"the server's --center-crop {crop:g} is not a share of the frame (0 to 1)")
    return dict(noise=args.noise, gripper_hysteresis=list(args.gripper_hysteresis) if args.gripper_hysteresis else None,
                center_crop=crop, max_steps=args.max_steps, best_of=int(info.get("best_of") or 1))


def option_texts(opts: dict) -> tuple[str, str]:
    """(the tag's suffix, the log line's words) for the options that are not at their default."""
    tag, words = "", []
    if opts["noise"] != "fresh":
        tag += f"-n{opts['noise']}"
        words.append(f"{opts['noise']} noise")
    if opts["gripper_hysteresis"]:
        lo, hi = opts["gripper_hysteresis"]
        tag += f"-gh{lo:g}-{hi:g}"
        words.append(f"gripper hysteresis {lo:g}/{hi:g}")
    if opts["center_crop"] != 1:
        tag += f"-crop{opts['center_crop']:g}"
        words.append(f"centre crop {opts['center_crop']:g}")
    if opts["max_steps"]:
        tag += f"-steps{opts['max_steps']}"
        words.append(f"{opts['max_steps']} steps on every task (not the official limit)")
    if opts.get("best_of", 1) > 1:
        tag += f"-bo{opts['best_of']}"
        words.append(f"best of {opts['best_of']} chunks by the value expert")
    return tag, "".join(f", {w}" for w in words)


def eval_tag(args, step: int, kind: str, ema: bool, opts: dict, wins: bool = False) -> str:
    """The output folder's name: every setting that changes the result has its own part."""
    tag = f"step{step:06d}-{kind}" + ("-ema" if ema else "") + ("-dry-run" if args.dry_run else "")
    if args.ensemble != "none":   # its own folder and its own run page line, next to the chunked one
        tag += f"-{args.ensemble}" + (f"-q{args.query_every}" if args.query_every != 1 else "")
        tag += "-gnewest" if getattr(args, "ensemble_gripper", "vote") == "newest" else ""
    return tag + option_texts(opts)[0] + ("-wins" if wins else "")


def check_suite(args):
    """Fill the suite's defaults and refuse any mix of test and practice tasks or layouts."""
    if args.probe:
        if args.suite != "practice" or args.tasks is not None:
            sys.exit("--probe runs the practice suite's probe tasks: use --suite practice --probe and no --tasks")
        args.tasks, args.state_start = list(P.PROBE["tasks"]), P.PROBE["layout_start"]
        args.states, args.seeds = P.PROBE["layouts"], list(P.PROBE["seeds"])
    if args.suite == "test":
        args.tasks = args.tasks or list(S.TASKS)
        bad = [t for t in args.tasks if t not in S.TASKS]
        if bad:
            sys.exit(f"{bad} are practice tasks: run them with --suite practice")
        if args.state_start is None:
            args.state_start = 0
        if args.full:
            args.states, args.state_start, args.seeds = 24, 0, [0, 1, 2]
        if not args.dry_run and args.state_start + args.states > N_LAYOUTS:
            sys.exit(f"layouts {args.state_start} ... {args.state_start + args.states - 1}: these SimplerEnv tasks take "
                     f"episode_id modulo {N_LAYOUTS}, so ids {N_LAYOUTS} and up repeat the {N_LAYOUTS} test layouts; "
                     "practice layouts are on the practice tasks (--suite practice; docs/evaluation.md 4.7)")
        return
    if args.full:
        sys.exit("--full is the test suite's protocol; on the practice suite set --layouts and --seed")
    args.tasks = args.tasks or list(P.FIRST_TASKS)      # the 8 of 21 December; the stage-5 ones by name
    bad = [t for t in args.tasks if t not in P.RUNNABLE]
    if bad:
        sys.exit(f"{bad} are test tasks: the practice suite never runs them")
    if args.state_start is None:
        args.state_start = P.DEV_START
    ids = range(args.state_start, args.state_start + args.states)
    try:
        for t in args.tasks:
            P.check_layout_ids(t, ids)
    except ValueError as e:
        sys.exit(str(e))
    if args.state_start <= P.DEV_END < args.state_start + args.states - 1:
        sys.exit(f"layouts {args.state_start} ... {ids[-1]} cross from the dev split (to {P.DEV_END}) into the "
                 f"rollout split ({P.ROLLOUT_START} and up); run them separately")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--wait", type=float, default=1800, help="seconds to wait for the server to load its model")
    ap.add_argument("--run-id", default=None, help="default: the checkpoint's run folder, or s2-sim-random")
    ap.add_argument("--out", default=None, help="default outputs/stage2/<run id>/sim/<tag>")
    ap.add_argument("--page-out", default=None, help="run page folder (default outputs/run-page)")
    ap.add_argument("--no-page", action="store_true", help="do not touch the run page folder")
    ap.add_argument("--publish", action="store_true", help="run tools/publish_run.sh --force on the run folder at the end")
    ap.add_argument("--suite", default="test", choices=["test", "practice"],
                    help="test: the four WidowX test tasks; practice: our practice tasks on layouts 1000 and up")
    ap.add_argument("--tasks", nargs="+", default=None, choices=S.TASKS + P.RUNNABLE,
                    help="default: the four test tasks, or the practice tasks (not the value-check ones)")
    ap.add_argument("--episodes", "--states", "--layouts", dest="states", type=int, default=24)
    ap.add_argument("--state-start", "--layout-start", dest="state_start", type=int, default=None,
                    help="first layout id (default 0 on the test suite, 1000 on the practice suite)")
    ap.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--full", action="store_true", help="test suite: 24 layouts x seeds 0, 1, 2")
    ap.add_argument("--probe", action="store_true",
                    help="the stage-2b grasp probe: 3 practice tasks x dev layouts 1000-1023 x seed 0")
    ap.add_argument("--clip", choices=["first", "best"], default=None,
                    help="which try each task's clip shows: the first layout (default; the test never picks "
                         "good cases) or the best try (default with --probe; the rates still cover every layout)")
    ap.add_argument("--replay-wins", type=Path, default=None,
                    help="results.json of an earlier run: play again only its successful tries (same task, layout, "
                         "seed and noise), to record their clips; the rates of record stay those of the earlier run")
    ap.add_argument("--act-steps", type=int, default=4, help="actions executed per chunk of 8 (--ensemble none)")
    ap.add_argument("--ensemble", default="none", choices=E.METHODS,
                    help="none (default): execute --act-steps of each chunk, then call again. adaptive: CogACT's "
                         "adaptive ensemble; vote: VOTE's ensemble voting (ensemble.py); both call every "
                         "--query-every steps and blend the predictions of the kept chunks for each step")
    ap.add_argument("--query-every", type=int, default=1, help="with --ensemble: steps between policy calls (1-4)")
    ap.add_argument("--ensemble-horizon", type=int, default=None,
                    help="chunks blended per step, the newest counted (default: adaptive 7, vote 8)")
    ap.add_argument("--alpha", type=float, default=None, help="adaptive: the temperature on the cosine (default 0.1)")
    ap.add_argument("--ensemble-gripper", default="vote", choices=("vote", "newest"),
                    help="with an ensemble, the gripper: a majority vote of the candidates (default) or the newest one's")
    ap.add_argument("--vote-tau", type=float, default=None, help="vote: the cosine threshold of the majority (default 0.5)")
    ap.add_argument("--noise", default="fresh", choices=list(NOISE_RULES),
                    help="the flow's starting noise: a fresh draw every call (default), one draw per episode reused on "
                         "every call, or zeros")
    ap.add_argument("--gripper-hysteresis", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="close the gripper only below LO and open it only above HI (0 closed, 1 open), else keep its "
                         "last state, e.g. 0.4 0.6 (default off: open above 0.5)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="another step limit for every task, e.g. 120 (default: the simulator's, 60 and 120 for the "
                         "eggplant). Not the official protocol: tagged -stepsN and kept off the run page")
    ap.add_argument("--videos", default="share", choices=["all", "share", "none"],
                    help="MP4s of every episode, of the shared clip only, or none (GIFs are always made)")
    ap.add_argument("--max-gif-kb", type=int, default=S.SHARE_GIF_BYTES // 1000)
    ap.add_argument("--dry-run", action="store_true", help="stage 1's drawn stand-in instead of the simulator")
    args = ap.parse_args()
    wins = prev = None
    if args.replay_wins:       # the earlier run's successes per task, replayed with its exact noise
        prev = json.loads(args.replay_wins.read_text())
        wins = {}
        for e in prev.get("episodes", []):
            if e.get("success_final") and e.get("eval_seed") in args.seeds:
                wins.setdefault(e["task"], set()).add(int(e["state_id"]))
        if not wins:
            sys.exit(f"{args.replay_wins} has no successful try with seeds {args.seeds}")
        wins = {t: sorted(v) for t, v in wins.items()}
        args.suite = prev.get("suite", args.suite)
        args.tasks, args.clip, args.no_page = list(wins), "best", True
        args.state_start, args.states = min(min(v) for v in wins.values()), 1
    check_suite(args)
    ens = check_ensemble(args)
    hyst = check_options(args)
    import cv2
    cv2.setNumThreads(1)

    t_start = time.time()
    policy = RemotePolicy(args.server, args.wait)
    info = policy.info
    opts = option_record(args, info)
    if wins:
        was = {k: prev.get(k, v) for k, v in OPTION_DEFAULTS.items()}
        if was != opts:
            sys.exit(f"--replay-wins: that run used {was}, this one {opts}; the tries would not be the same")
    args.run_id = args.run_id or info.get("run_id") or "s2-sim-random"
    if not S.RUN_ID_RE.match(args.run_id):
        sys.exit(f"bad run id {args.run_id!r}: pass --run-id (lowercase letters, digits and dashes)")
    if args.dry_run:
        make_env = S.FakeEnv
    elif args.suite == "practice":
        import practice_envs
        make_env = practice_envs.make
    else:
        import simpler_env
        make_env = simpler_env.make
    step = int(info["step"])
    ema = str(info.get("weights", "")).startswith("EMA")
    kind = "full" if args.full else "quick"
    if args.suite == "practice":
        kind = "probe" if args.probe else f"practice-{P.split_of(args.state_start)}"
    tag = eval_tag(args, step, kind, ema, opts, bool(wins))
    out = Path(args.out or REPO / "outputs" / "stage2" / args.run_id / "sim" / tag)
    out.mkdir(parents=True, exist_ok=True)
    states = list(range(args.state_start, args.state_start + args.states))
    if wins:
        states = sorted({i for v in wins.values() for i in v})
    sim_name = ("drawn stand-in, not a simulator (dry run)" if args.dry_run else "original SimplerEnv"
                + (", open-π1 practice tasks" if args.suite == "practice" else ""))
    ck = f"{step / 1000:g}k" if step >= 1000 else str(step)
    meta = f"open-π1 · stage 2 · ckpt {ck} · layout {{sid}}" + (" · stand-in" if args.dry_run else "")
    print(f"== stage-2 sim eval | run {args.run_id} | {info['ckpt']} step {step} | server {info['device']} "
          f"{info['precision']}, warm call {info.get('warm_call_ms')} ms | {len(args.tasks)} tasks x {len(states)} "
          f"layouts x seeds {args.seeds} | {ensemble_label(args)}{option_texts(opts)[1]} | {info['flow_steps']} flow steps | {sim_name} | "
          f"out {out}", flush=True)

    episodes, clips, task_meta, best = [], [], {}, {}
    if args.clip is None:      # probes show their best try; every other run shows the first layout
        args.clip = "best" if args.probe else "first"
    for task in args.tasks:
        env = make_env(task)
        if args.max_steps:
            set_step_limit(env, args.max_steps)
        uw = env.unwrapped
        task_meta[task] = dict(step_limit=env.spec.max_episode_steps, control_mode=getattr(uw, "control_mode", None),
                               control_freq=getattr(uw, "control_freq", getattr(uw, "_control_freq", None)),
                               sim_freq=getattr(uw, "sim_freq", getattr(uw, "_sim_freq", None)))
        for seed in args.seeds:
            for sid in (wins[task] if wins else states):
                t0 = time.time()
                rec, frames, traj = run_episode(env, policy, task, sid, seed, args.act_steps, ens, args.query_every,
                                                args.noise, hyst)
                rec["suite"] = args.suite
                if args.suite == "practice":
                    rec["task_class"], rec["split"] = P.REGISTRY[task]["cls"], P.split_of(sid)
                if rec["instruction"] != S.INSTRUCTIONS[task]:
                    print(f"warning: {task} instruction is '{rec['instruction']}', expected '{S.INSTRUCTIONS[task]}'", flush=True)
                rec["sim_seconds"] = round(time.time() - t0 - rec["policy_seconds"], 2)
                name = f"{S.SHORT[task]}-s{sid:02d}-seed{seed}-{'ok' if rec['success_final'] else 'fail'}"
                m = meta.format(sid=sid)
                (out / task).mkdir(parents=True, exist_ok=True)
                if args.videos == "all":
                    S.write_mp4(S.episode_frames(frames, rec, m, 640), out / task / f"{name}.mp4")
                    rec["video"] = f"{task}/{name}.mp4"
                np.savez_compressed(out / task / f"{name}.npz", **traj)
                if args.clip == "best":      # keep the frames of the best try so far (rank: clip_rank)
                    r = clip_rank(rec)
                    if task not in best or r > best[task][0]:
                        best[task] = (r, frames, rec, m)
                elif not any(c["task"] == task for c in clips):
                    clips.append(S.make_clips(frames, rec, m, out, task, args))
                rec["seconds"] = round(time.time() - t0, 1)
                episodes.append(rec)
                print(f"{task} layout {sid:2d} seed {seed}: {'SUCCESS' if rec['success_final'] else 'fail'} "
                      f"(ever {rec['success_ever']}, first {rec['first_success_step']}) | {rec['exec_steps']} steps, "
                      f"{rec['policy_calls']} calls | policy {rec['policy_seconds']} s (model {rec['server_seconds']} s), "
                      f"simulator {rec['sim_seconds']} s, total {rec['seconds']} s", flush=True)
        env.close()
        if task in best:
            _, frames, rec, m = best.pop(task)
            c = S.make_clips(frames, rec, m, out, task, args)
            c["pick"] = "best"
            clips.append(c)

    # The summary in sim_eval's format, so the run page reads it the same way.
    pol = SimpleNamespace(ckpt_name=info["ckpt"], step=step, params=info["params"], stats_sha256=info["stats_sha256"])
    sargs = SimpleNamespace(**vars(args), flow_steps=info["flow_steps"], precision=info["precision"], device="cpu")
    summary = S.summarise(sargs, pol, episodes, task_meta, clips, tag, sim_name, time.time() - t_start)
    summary["card"] = info["device"]
    summary["protocol"]["policy"] = (f"stage-2 model behind sim_server.py on localhost ({info['lm']}, "
                                     f"{info['precision']}); the client sends the 256 x 256 frame, the raw state, "
                                     "the instruction text and the noise")
    summary["protocol"]["state"] = "eef_pos -> xyz, sxyz Euler of R @ DEFAULT_ROT.T, gripper opening; normalised by the server"
    summary["server"] = {k: info.get(k) for k in ("lm", "precision", "torch", "warm_call_ms", "load_seconds", "state_clip", "reasoning", "video",
                                                  "weights")}
    summary["nonfinite_calls"] = int(sum(e["nonfinite_calls"] for e in episodes))
    summary["weights"] = info.get("weights", "raw")
    summary["grasp"] = grasp_summary(episodes, args.tasks)
    summary.update(ensemble_record(args, episodes))
    summary.update(opts)
    summary["protocol"]["noise"] = NOISE_RULES[args.noise]
    if opts["center_crop"] != 1:
        summary["protocol"]["image"] += f"; then the middle {opts['center_crop']:g} of the area, resized back (the server)"
    if hyst is not None:
        summary["protocol"]["action"] += (f"; with hysteresis: closes below {hyst.lo:g}, opens above {hyst.hi:g}, else "
                                          "keeps its last state")
    if ens is not None:
        summary["protocol"]["executed_per_chunk"] = None
        summary["protocol"]["blending"] = (
            f"{args.ensemble} ensemble (ensemble.py): a call every {args.query_every} step(s); each step's arm "
            f"action blended from the newest {args.ensemble_horizon} chunks that cover it ("
            + (f"weights exp({args.alpha} x cosine to the newest), CogACT" if args.ensemble == "adaptive" else
               f"mean of the majority split at cosine {args.vote_tau} to the newest, VOTE")
            + f"); gripper: {summary['gripper_rule']}")
    summary["suite"] = args.suite
    if wins:
        summary["replay_of"] = args.replay_wins.parent.name
    if args.suite == "practice":
        summary["protocol"]["layouts"] = (f"practice layout ids {states[0]} to {states[-1]} "
                                          f"({P.split_of(states[0])} split), from practice_tasks.layout(task, id)")
        summary["protocol"]["step_limit"] = f"{P.STEP_LIMIT} (every practice task)"
        if not args.dry_run:
            summary["protocol"]["sim"] += "; open-π1 practice tasks (practice_envs.py), flat-table scene of the test tasks"
        summary["task_classes"] = {t: P.REGISTRY[t]["cls"] for t in args.tasks}
        summary["probe"] = bool(args.probe)
    if args.max_steps:
        summary["protocol_name"] += f"-steps{args.max_steps}"
        summary["protocol"]["step_limit"] = f"{args.max_steps} on every task (--max-steps), not the registered limits"
    if summary["nonfinite_calls"]:
        print(f"warning: {summary['nonfinite_calls']} policy calls gave infinite or missing numbers (replaced)", flush=True)
    secs = np.array([e["seconds"] for e in episodes]) if episodes else np.zeros(1)
    summary["timing"] = dict(
        seconds_per_episode_mean=round(float(secs.mean()), 2), seconds_per_episode_max=round(float(secs.max()), 2),
        policy_seconds_per_call=round(sum(e["policy_seconds"] for e in episodes) / max(1, sum(e["policy_calls"] for e in episodes)), 4),
        model_seconds_per_call=round(sum(e["server_seconds"] for e in episodes) / max(1, sum(e["policy_calls"] for e in episodes)), 4),
        simulator_seconds_per_step=round(sum(e["sim_seconds"] for e in episodes) / max(1, sum(e["exec_steps"] for e in episodes)), 4))
    S._write_json(out / "results.json", dict(summary, episodes=episodes))
    t = summary["timing"]
    print("== success at the last step: " + ", ".join(f"{S.SHORT[k]} {v['success']:.3f}" for k, v in summary["tasks"].items())
          + f" | mean {summary['mean_success']:.3f} | {summary['wall_seconds'] / 60:.1f} min | {out / 'results.json'}", flush=True)
    for task, g in summary["grasp"].items():
        print(f"== {S.SHORT[task]} progress (ever / last step): " + ", ".join(
            f"{k} {g[k + '_ever']:.3f} / {g[k + '_final']:.3f}" for k in GRASP_KEYS if k + "_ever" in g), flush=True)
    print(f"== timing: {t['seconds_per_episode_mean']} s per episode (max {t['seconds_per_episode_max']}), policy call "
          f"{t['policy_seconds_per_call'] * 1000:.0f} ms (model {t['model_seconds_per_call'] * 1000:.0f} ms), simulator "
          f"{t['simulator_seconds_per_step'] * 1000:.0f} ms per step", flush=True)

    if args.no_page or args.suite == "practice":
        if args.suite == "practice":
            print("practice results stay off the run page", flush=True)
        return
    if args.max_steps:
        print("--max-steps is not the official protocol: its results stay off the run page", flush=True)
        return
    run_dir = Path(args.page_out or REPO / "outputs" / "run-page") / "runs" / args.run_id
    if not (run_dir / "run.json").exists():
        print(f"note: no run page folder at {run_dir}; the clips stay in {out}", flush=True)
        return
    S.update_run_page(run_dir, step, summary, [c for c in clips if c.get("page_gif")], tag)
    print(f"run page updated: {sum(1 for c in clips if c.get('page_gif'))} clips, sim-eval-{tag}.json", flush=True)
    if args.publish:
        S.publish(run_dir)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
