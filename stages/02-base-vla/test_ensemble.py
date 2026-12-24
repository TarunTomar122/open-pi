# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Laptop tests of the test-time action ensemble (ensemble.py, sim_client.py --ensemble), no
simulator and no model.

Run from the repo root:
  uv run stages/02-base-vla/test_ensemble.py

Tests:
  adaptive   on random chunks: the arm action equals CogACT's AdaptiveEnsembler (its code, run on
             the 6 arm numbers); alpha 0 is the plain mean
  vote       the majority split at tau: the mean of the agreeing set; a tie goes to N (eq. 8); a
             lone newest candidate is its own action
  gripper    majority of the candidates, a tie to the newest; never a fraction
  window     which chunk gives which candidate, with a call every step and every 2 steps; the
             window keeps the newest `horizon` chunks; settings that blend fewer than 2 refused
  client     check_ensemble's defaults and refusals; run_episode with a stand-in env and policy:
             none calls every 4 steps and executes the chunk as before, adaptive calls every step
             and executes the blended action; the tag and results.json fields
  noise      --noise: episode is call 0's draw on every call, zero is zeros, fresh changes per call
  hysteresis Hysteresis' transitions; what it reads without an ensemble, with the vote and with the
             newest gripper; the executed gripper of run_episode; the start state
  options    check_options' refusals; the tag, the log words and the results.json keys of every
             option; the defaults change nothing; one tag per setting
  max_steps  set_step_limit on a TimeLimit-like wrapper; the episode runs to the new limit
  eval_sh    sim_eval.sh hands --center-crop to the server and the rest to the client (stub programs)
  page       sim_eval.update_run_page: an ensemble run adds its own eval line with the setting and
             leaves the chunked line and the clips alone; running it again replaces only its line;
             sim_app.py's MERGE does the same on a pulled run page. The same for a chunked run with
             another inference option (--noise ...), which must not replace the plain line or its clips
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ensemble as E  # noqa: E402
from test_practice import FAILS, check, load_client  # noqa: E402


class CogACTAdaptiveEnsembler:
    """microsoft/CogACT sim_cogact/adaptive_ensemble.py, as published (the reference)."""

    def __init__(self, pred_action_horizon, adaptive_ensemble_alpha=0.0):
        self.pred_action_horizon = pred_action_horizon
        self.action_history = deque(maxlen=self.pred_action_horizon)
        self.adaptive_ensemble_alpha = adaptive_ensemble_alpha

    def ensemble_action(self, cur_action):
        self.action_history.append(cur_action)
        num_actions = len(self.action_history)
        if cur_action.ndim == 1:
            curr_act_preds = np.stack(self.action_history)
        else:
            curr_act_preds = np.stack(
                [pred_actions[i] for (i, pred_actions) in zip(range(num_actions - 1, -1, -1), self.action_history)])
        ref = curr_act_preds[num_actions - 1, :]
        previous_pred = curr_act_preds
        dot_product = np.sum(previous_pred * ref, axis=1)
        norm_previous_pred = np.linalg.norm(previous_pred, axis=1)
        norm_ref = np.linalg.norm(ref)
        cos_similarity = dot_product / (norm_previous_pred * norm_ref + 1e-7)
        weights = np.exp(self.adaptive_ensemble_alpha * cos_similarity)
        weights = weights / weights.sum()
        return np.sum(weights[:, None] * curr_act_preds, axis=0)


def random_chunks(rng, n, chunk=8):
    c = rng.normal(0, 0.01, (n, chunk, 7))
    c[..., 6] = rng.uniform(0, 1, (n, chunk))
    return c


def test_adaptive():
    rng = np.random.default_rng(0)
    for alpha in (0.1, 5.0):
        chunks = random_chunks(rng, 30)
        ref = CogACTAdaptiveEnsembler(7, alpha)
        ens = E.Ensembler("adaptive", 7, alpha=alpha)
        worst = 0.0
        for t, c in enumerate(chunks):
            want = ref.ensemble_action(c[:, :6])
            ens.add(t, c)
            got, how = ens.act(t)
            worst = max(worst, float(np.abs(got[:6] - want).max()))
            check(how["n"] == min(t + 1, 7), f"adaptive: {min(t + 1, 7)} candidates at step {t}")
        check(worst < 1e-12, f"adaptive alpha {alpha}: CogACT's ensembler on the arm (max diff {worst:.2e})")
    c = rng.normal(0, 0.01, (5, 7))
    got, _ = E.blend(c, "adaptive", alpha=0.0)
    check(np.allclose(got[:6], c[:, :6].mean(0)), "adaptive alpha 0: the plain mean")


def test_vote():
    up, down = np.array([0.01, 0, 0, 0, 0, 0, 1.0]), np.array([-0.01, 0, 0, 0, 0, 0, 1.0])
    slight = np.array([0.012, 0.002, 0, 0, 0, 0, 1.0])
    got, how = E.blend(np.stack([down, slight, up]), "vote", tau=0.5)   # M = {slight, up}, N = {down}
    check(np.allclose(got[:6], (slight[:6] + up[:6]) / 2) and how["newest_set_won"], "vote: the mean of the majority")
    got, how = E.blend(np.stack([down, down, up]), "vote", tau=0.5)     # M = {up}, N = 2 downs
    check(np.allclose(got[:6], down[:6]) and not how["newest_set_won"], "vote: the majority can outvote the newest")
    got, how = E.blend(np.stack([down, up]), "vote", tau=0.5)           # 1 : 1
    check(np.allclose(got[:6], down[:6]) and not how["newest_set_won"], "vote: a tie goes to N (eq. 8)")
    got, how = E.blend(up[None], "vote", tau=0.5)
    check(np.allclose(got[:6], up[:6]) and how["newest_set_won"], "vote: a lone newest candidate")
    w = E.blend(np.stack([down, slight, up, up]), "vote", tau=0.5)[1]["weights"]
    check(np.allclose(w, [0, 1 / 3, 1 / 3, 1 / 3]), "vote: equal weights in the winning set")


def test_gripper():
    a = np.zeros((3, 7))
    for g, want, msg in (([0.9, 0.9, 0.1], 1.0, "2 of 3 open"), ([0.1, 0.2, 0.9], 0.0, "2 of 3 closed"),
                         ([0.9, 0.1], 0.0, "tie: the newest (closed)"), ([0.1, 0.9], 1.0, "tie: the newest (open)")):
        c = a[:len(g)].copy()
        c[:, 6] = g
        for m, kw in (("adaptive", dict(alpha=0.1)), ("vote", dict(tau=0.5))):
            check(E.blend(c, m, **kw)[0][6] == want, f"gripper {m}: {msg}")
    c = a.copy()
    c[:, 6] = [0.5, 0.5, 0.51]      # 0.5 is closed, as actions_to_simpler reads it
    check(E.blend(c, "adaptive", alpha=0.1)[0][6] == 0.0, "gripper: 0.5 counts as closed")


def test_window():
    chunks = np.arange(10 * 8 * 7, dtype=float).reshape(10, 8, 7)
    ens = E.Ensembler("adaptive", 7, alpha=0.1)
    for t in range(10):
        ens.add(t, chunks[t])
    got = ens.candidates(9)
    want = np.stack([chunks[s][9 - s] for s in range(3, 10)])     # the newest 7 chunks, oldest first
    check(np.array_equal(got, want), "window: step 9 takes chunks 3 ... 9 at offsets 6 ... 0")
    check(len(ens.chunks) == 7, "window: only the chunks that can still be used are kept")
    ens = E.Ensembler("vote", 8, tau=0.5)
    for t in range(0, 20, 2):
        ens.add(t, chunks[t // 2])
    got = ens.candidates(19)                                      # chunks at 12, 14, 16, 18
    want = np.stack([chunks[s // 2][19 - s] for s in (12, 14, 16, 18)])
    check(np.array_equal(got, want), "window: a call every 2 steps, step 19 from the calls at 12 ... 18")
    for m, q, h in (("adaptive", 1, 1), ("vote", 5, 8), ("adaptive", 0, 7), ("open-loop", 1, 7)):
        try:
            E.check(m, q, h)
            ok = False
        except ValueError:
            ok = True
        check(ok, f"refused: {m}, a call every {q}, horizon {h}")
    E.check("adaptive", 4, 2)
    try:
        ens.add(18, chunks[0])
        check(False, "window: a chunk older than the newest is refused")
    except ValueError:
        pass


def ens_args(**kw):
    base = dict(ensemble="none", query_every=1, ensemble_horizon=None, alpha=None, vote_tau=None, act_steps=4)
    base.update(kw)
    return argparse.Namespace(**base)


def refused(C, **kw):
    try:
        C.check_ensemble(ens_args(**kw))
        return False
    except SystemExit:
        return True


class FakeEnv:
    """A point that moves by the action's first 3 numbers; 12 steps, then truncated."""
    spec = types.SimpleNamespace(max_episode_steps=12)

    def reset(self, options=None):
        self.p, self.t = np.zeros(3), 0
        return self.obs(), {}

    def obs(self):
        eef = np.concatenate([self.p, [1, 0, 0, 0], [1.0]])
        return {"agent": {"eef_pos": eef}, "image": {"3rd_view_camera": {"rgb": np.zeros((4, 4, 3), np.uint8)}}}

    def get_language_instruction(self):
        return "put carrot on plate"

    def step(self, a):
        self.p = self.p + a[:3]
        self.t += 1
        return self.obs(), 0.0, False, self.t >= 12, {"success": False}


class FakePolicy:
    """Chunk k (0-based) is k + 0.001 * the step offset in x, gripper open until call 3."""

    def __init__(self):
        self.server_seconds, self.nonfinite, self.calls = 0.0, 0, 0

    def act(self, frame, state, instruction, noise):
        c = np.zeros((8, 7))
        c[:, 0] = self.calls + 0.001 * np.arange(8)
        c[:, 6] = 1.0 if self.calls < 3 else 0.0
        self.calls += 1
        return c, c.copy(), np.zeros(7)


def client_module():
    C, stub = load_client()
    stub.camera_frame = lambda obs: obs["image"]["3rd_view_camera"]["rgb"]
    stub.resize_frame = lambda f: f
    stub.sim_state_raw = lambda eef: np.concatenate([eef[:3], np.zeros(3), eef[7:8]]).astype(np.float32)
    stub.noise_for = lambda *a: [types.SimpleNamespace(numpy=lambda: np.zeros((8, 7)))]
    stub.actions_to_simpler = lambda raw: np.concatenate(
        [np.asarray(raw)[:, :6], 2.0 * (np.asarray(raw)[:, 6:7] > 0.5) - 1.0], axis=1)
    return C


def test_client():
    C = client_module()
    a = ens_args()
    check(C.check_ensemble(a) is None and a.query_every is None and a.act_steps == 4, "client: none by default")
    a = ens_args(ensemble="adaptive")
    e = C.check_ensemble(a)
    check(e.horizon == 7 and e.alpha == 0.1 and a.vote_tau is None and a.act_steps is None, "client: adaptive defaults")
    a = ens_args(ensemble="vote")
    e = C.check_ensemble(a)
    check(e.horizon == 8 and e.tau == 0.5 and a.alpha is None, "client: vote defaults")
    check(refused(C, query_every=2), "client: --query-every needs an ensemble")
    check(refused(C, alpha=0.2), "client: --alpha needs an ensemble")
    check(refused(C, ensemble="vote", alpha=0.2), "client: --alpha is for adaptive")
    check(refused(C, ensemble="adaptive", vote_tau=0.3), "client: --vote-tau is for vote")
    check(refused(C, ensemble="adaptive", ensemble_horizon=1), "client: horizon 1 refused")
    check(refused(C, ensemble="vote", query_every=8), "client: a call every 8 steps refused")

    env = FakeEnv()
    pol = FakePolicy()
    rec, frames, traj = C.run_episode(env, pol, "widowx_carrot_on_plate", 0, 0, 4)
    check(rec["policy_calls"] == 3 and len(frames) == 13 and "ensemble" not in rec, "client none: 3 calls, 12 steps")
    want = np.concatenate([[k + 0.001 * i for i in range(4)] for k in range(3)])
    check(np.allclose(traj["sim_actions"][:, 0], want), "client none: the first 4 of each chunk, as before")
    check(list(traj["query_steps"]) == [0, 4, 8], "client none: calls at steps 0, 4, 8")

    pol = FakePolicy()
    a = ens_args(ensemble="adaptive", alpha=0.0)
    e = C.check_ensemble(a)
    rec, frames, traj = C.run_episode(env, pol, "widowx_carrot_on_plate", 0, 0, a.act_steps, e, a.query_every)
    check(rec["policy_calls"] == 12 and traj["blended_raw"].shape == (12, 7), "client adaptive: a call every step")
    # step t blends chunk s's offset t - s for s = max(0, t - 6) ... t: x = s + 0.001 (t - s)
    want = [np.mean([s + 0.001 * (t - s) for s in range(max(0, t - 6), t + 1)]) for t in range(12)]
    check(np.allclose(traj["blended_raw"][:, 0], want), "client adaptive (alpha 0): the mean of the window")
    g = traj["sim_actions"][:, 6]
    # calls 0-2 open, 3 on closed: open while open chunks are the majority (or tie, newest)
    want_g = [1.0 if sum(s < 3 for s in range(max(0, t - 6), t + 1)) * 2 > len(range(max(0, t - 6), t + 1))
              else -1.0 for t in range(12)]
    check(np.array_equal(g, want_g), "client adaptive: the gripper follows the majority of the window")
    check(rec["ensemble"]["method"] == "adaptive", "client adaptive: the episode records its method")

    pol = FakePolicy()
    a = ens_args(ensemble="vote", query_every=2)
    e = C.check_ensemble(a)
    rec, _, traj = C.run_episode(env, pol, "widowx_carrot_on_plate", 0, 0, a.act_steps, e, a.query_every)
    check(rec["policy_calls"] == 6 and list(traj["query_steps"]) == [0, 2, 4, 6, 8, 10], "client vote: every 2 steps")
    check(0 <= rec["ensemble"]["newest_set_won"] <= 1, "client vote: the share of steps the newest's set won")
    r = C.ensemble_record(a, [rec])
    check(r["ensemble"] == "vote" and r["query_every"] == 2 and r["vote_tau"] == 0.5 and r["alpha"] is None
          and r["ensemble_horizon"] == 8, "client: results.json fields for vote")
    a = ens_args()
    C.check_ensemble(a)
    check(C.ensemble_record(a, []) == dict(ensemble="none", query_every=None, alpha=None), "client: results.json for none")


def sim_eval_page_functions():
    """update_run_page and what it uses, from sim_eval.py without importing it (it needs torch)."""
    src = (REPO / "stages/01-noise-into-motion/policy/sim_eval.py").read_text()
    tree = ast.parse(src)
    want = {"ENSEMBLE_KEYS", "OPTION_DEFAULTS", "set_options", "same_ensemble", "add_clips", "update_run_page", "_write_json", "_json_default", "_iso_now",
            "SHORT"}
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in want) or
            (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in want)]
    from datetime import datetime, timezone
    ns = {"json": json, "os": os, "shutil": shutil, "Path": Path, "np": np, "datetime": datetime, "timezone": timezone}
    exec(compile(ast.Module(body=body, type_ignores=[]), "sim_eval_page", "exec"), ns)
    return ns


def summary(ens=None, mean=0.1):
    s = dict(mean_success=mean, episodes_total=96, sim="original SimplerEnv", protocol_name="quick",
             tasks={"widowx_carrot_on_plate": dict(instruction="put carrot on plate", success=mean)})
    if ens:
        s.update(ensemble=ens, query_every=1, alpha=0.1 if ens == "adaptive" else None, ensemble_horizon=7)
    else:
        s.update(ensemble="none", query_every=None, alpha=None)
    return s


def test_page():
    ns = sim_eval_page_functions()
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        gif = Path(tmp) / "c.gif"
        gif.write_bytes(b"GIF89a")
        clip = [dict(task="widowx_carrot_on_plate", page_gif=gif, instruction="put carrot on plate", success=False)]
        (run / "metrics.jsonl").write_text(json.dumps({"step": 5000, "eval": {"sim": "original SimplerEnv",
                                                                               "protocol": "quick", "success": 0.08}}) + "\n")
        ns["update_run_page"](run, 5000, summary(None, 0.083), clip, "step005000-quick-ema")
        lines = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
        check(len(lines) == 1 and lines[0]["eval"]["success"] == 0.083 and "ensemble" not in lines[0]["eval"],
              "page: a chunked run replaces an older chunked line (one without the field)")
        idx = (run / "samples" / "index.json").read_text()
        ns["update_run_page"](run, 5000, summary("adaptive", 0.2), [], "step005000-quick-ema-adaptive")
        lines = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
        ev = lines[-1]["eval"]
        check(len(lines) == 2 and ev["ensemble"] == "adaptive" and ev["query_every"] == 1 and ev["alpha"] == 0.1,
              "page: the ensemble run adds its own line, with the setting")
        check((run / "samples" / "index.json").read_text() == idx, "page: the ensemble run leaves the clips alone")
        ns["update_run_page"](run, 5000, summary("adaptive", 0.25), [], "step005000-quick-ema-adaptive")
        ns["update_run_page"](run, 5000, summary("vote", 0.3), [], "step005000-quick-ema-vote")
        lines = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
        got = sorted((l["eval"].get("ensemble", "none"), l["eval"]["success"]) for l in lines)
        check(got == [("adaptive", 0.25), ("none", 0.083), ("vote", 0.3)], f"page: one line per setting ({got})")

        # sim_app.py's MERGE: the eval's run page (mine) into a fresh pull of the run page.
        tree = ast.parse((HERE / "modal" / "sim_app.py").read_text())
        merge = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "MERGE")
        fresh = Path(tmp) / "fresh"
        shutil.copytree(run, fresh)
        mine = Path(tmp) / "mine"
        shutil.copytree(run, mine)
        ns["update_run_page"](mine, 5000, summary("vote", 0.35), [], "step005000-quick-ema-vote")
        r = subprocess.run([sys.executable, "-c", merge, str(mine), str(fresh), "step005000-quick-ema-vote"],
                           capture_output=True, text=True)
        lines = [json.loads(l) for l in (fresh / "metrics.jsonl").read_text().splitlines()]
        got = sorted((l["eval"].get("ensemble", "none"), l["eval"]["success"]) for l in lines)
        check(r.returncode == 0 and got == [("adaptive", 0.25), ("none", 0.083), ("vote", 0.35)],
              f"page: MERGE replaces only the vote line ({got}; {r.stderr[-300:]})")
        check((fresh / "samples" / "index.json").read_text() == idx, "page: MERGE of an ensemble run keeps the clips")

        # A chunked run with another option: its own line, the plain line and the clips stay.
        opt = dict(summary(None, 0.4), noise="episode", gripper_hysteresis=[0.4, 0.6], center_crop=1.0, max_steps=None)
        for _ in range(2):
            ns["update_run_page"](mine, 5000, opt, clip, "step005000-quick-ema-nepisode-gh0.4-0.6")
        check((mine / "samples" / "index.json").read_text() == idx, "page: an option run leaves the clips alone")
        r = subprocess.run([sys.executable, "-c", merge, str(mine), str(fresh), "step005000-quick-ema-nepisode-gh0.4-0.6"],
                           capture_output=True, text=True)
        for d in (mine, fresh):
            evs = [json.loads(l)["eval"] for l in (d / "metrics.jsonl").read_text().splitlines()]
            got = sorted((e.get("ensemble", "none"), e.get("noise", "fresh"), e["success"]) for e in evs)
            check(r.returncode == 0 and got == [("adaptive", "fresh", 0.25), ("none", "episode", 0.4),
                                                ("none", "fresh", 0.083), ("vote", "fresh", 0.35)],
                  f"page: an option run has its own line in {d.name} ({got}; {r.stderr[-300:]})")
            check([e["gripper_hysteresis"] for e in evs if "gripper_hysteresis" in e] == [[0.4, 0.6]]
                  and not any("center_crop" in e for e in evs), "page: the line carries only the options that are set")
        check((fresh / "samples" / "index.json").read_text() == idx, "page: MERGE of an option run keeps the clips")
        # A plain run with the defaults written out still replaces the plain line.
        ns["update_run_page"](mine, 5000, dict(summary(None, 0.09), noise="fresh", gripper_hysteresis=None, center_crop=1.0,
                                               max_steps=None), [], "step005000-quick-ema")
        evs = [json.loads(l)["eval"] for l in (mine / "metrics.jsonl").read_text().splitlines()]
        check(len(evs) == 4 and sum(e["success"] == 0.09 for e in evs) == 1, "page: the defaults are the plain run")
        # The three copies of the defaults agree (sim_eval, sim_client, MERGE).
        m = re.search(r"^OPT = (\{.*?\})", merge, re.M)
        check(ast.literal_eval(m.group(1)) == ns["OPTION_DEFAULTS"] == client_module().OPTION_DEFAULTS,
              "page: the option defaults agree everywhere")


def test_newest_gripper():
    """--ensemble-gripper newest: the arm blend is unchanged, the gripper is the newest candidate's."""
    import numpy as np
    import ensemble as E
    c = np.zeros((5, 7)); c[:, 0] = [0.1, 0.2, 0.3, 0.4, 0.5]; c[:, 6] = [1, 1, 1, 1, 0]
    v, _ = E.blend(c, "adaptive", alpha=0.1)
    n, _ = E.blend(c, "adaptive", alpha=0.1, gripper="newest")
    assert v[6] == 1.0 and n[6] == 0.0 and np.allclose(v[:6], n[:6])
    ens = E.Ensembler("adaptive", 7, alpha=0.1, gripper="newest")
    ens.add(0, np.tile(np.r_[np.zeros(6), 1.0], (8, 1))); ens.add(1, np.zeros((8, 7)))
    assert ens.act(1)[0][6] == 0.0

def keyed_noise(task, sid, seed, call):
    """As sim_eval.noise_for: a draw keyed on all four."""
    rng = np.random.default_rng([len(task), sid, seed, call])
    x = rng.standard_normal((8, 7)).astype(np.float32)
    return [types.SimpleNamespace(numpy=lambda: x)]


class RecordingPolicy:
    """Keeps the noise of every call; the gripper opening of call k's chunk is grips[k]."""

    def __init__(self, grips):
        self.server_seconds, self.nonfinite, self.noise, self.grips = 0.0, 0, [], grips

    def act(self, frame, state, instruction, noise):
        c = np.zeros((8, 7))
        c[:, 6] = self.grips[len(self.noise) % len(self.grips)]
        self.noise.append(np.array(noise))
        return c, c.copy(), np.zeros(7)


def test_noise():
    C = client_module()
    C.S.noise_for = keyed_noise
    task = "widowx_carrot_on_plate"
    runs = {}
    for mode in ("fresh", "episode", "zero"):
        pol = RecordingPolicy([1.0])
        C.run_episode(FakeEnv(), pol, task, 3, 0, 4, noise=mode)
        runs[mode] = pol.noise
        check(len(pol.noise) == 3 and all(n.shape == (8, 7) and n.dtype == np.float32 for n in pol.noise), f"noise {mode}: shape")
    f, e, z = runs["fresh"], runs["episode"], runs["zero"]
    check(not np.array_equal(f[0], f[1]) and np.array_equal(f[2], keyed_noise(task, 3, 0, 2)[0].numpy()), "noise fresh: per call")
    check(all(np.array_equal(n, f[0]) for n in e) and np.abs(e[0]).max() > 0, "noise episode: call 0's draw on every call")
    check(not np.array_equal(e[0], C.start_noise("episode", task, 4, 0, 0))
          and not np.array_equal(e[0], C.start_noise("episode", task, 3, 1, 0)), "noise episode: another layout or seed, another draw")
    check(all(not n.any() for n in z), "noise zero: all zeros")
    pol = RecordingPolicy([1.0])
    C.run_episode(FakeEnv(), pol, task, 3, 0, 4)
    check(all(np.array_equal(a, b) for a, b in zip(pol.noise, f)), "noise: fresh is the default")


def test_hysteresis():
    h = E.Hysteresis(0.4, 0.6)
    h.reset(1.0)
    got = [h.step(v) for v in (0.5, 0.41, 0.4, 0.39, 0.5, 0.6, 0.61, 0.45, 0.0, 1.0)]
    check(got == [1, 1, 1, 0, 0, 0, 1, 1, 0, 1], f"hysteresis: transitions ({got})")
    h.reset(0.0)
    check(h.step(0.5) == 0.0, "hysteresis: starts from the measured opening")
    for lo, hi in ((0.6, 0.4), (0.0, 0.6), (0.4, 1.0)):
        try:
            E.Hysteresis(lo, hi)
            check(False, f"hysteresis: {lo} {hi} refused")
        except ValueError:
            pass
    c = np.zeros((3, 7))
    c[:, 6] = [0.9, 0.8, 0.45]
    check(E.blend(c, "adaptive", alpha=0.1)[1]["gripper_value"] == 2 / 3, "hysteresis reads the share of open votes")
    check(E.blend(c, "adaptive", alpha=0.1, gripper="newest")[1]["gripper_value"] == 0.45, "hysteresis reads the newest opening")

    C = client_module()
    env, task = FakeEnv(), "widowx_carrot_on_plate"
    # A value around 0.5 flips the gripper at every call; with hysteresis only 0.3 and 0.7 move it.
    grips = [0.55, 0.45, 0.55, 0.3, 0.55, 0.45, 0.7, 0.45, 0.55, 0.45, 0.55, 0.45]
    want = [1, 1, 1, -1, -1, -1, 1, 1, 1, 1, 1, 1]
    a = ens_args(ensemble="adaptive", ensemble_gripper="newest")
    e = C.check_ensemble(a)
    _, _, plain = C.run_episode(env, RecordingPolicy(grips), task, 0, 0, None, e, 1)
    check(np.array_equal(plain["sim_actions"][:, 6], [1 if g > 0.5 else -1 for g in grips]) and "gripper_values" not in plain,
          "hysteresis off: opens above 0.5, as before")
    _, _, t = C.run_episode(env, RecordingPolicy(grips), task, 0, 0, None, e, 1, hyst=E.Hysteresis(0.4, 0.6))
    check(np.array_equal(t["sim_actions"][:, 6], want) and np.allclose(t["gripper_values"], grips),
          "hysteresis with the newest gripper: the executed gripper")
    check(np.array_equal(t["blended_raw"][:, 6] * 2 - 1, want), "hysteresis: blended_raw is what was executed")
    check(np.allclose(t["sim_actions"][:, :6], plain["sim_actions"][:, :6]), "hysteresis leaves the arm alone")
    # Without an ensemble: calls at steps 0, 4, 8. The state carries over calls and is reset per episode.
    h = E.Hysteresis(0.4, 0.6)
    for _ in range(2):
        _, _, t = C.run_episode(env, RecordingPolicy([0.45, 0.3, 0.55]), task, 0, 0, 4, hyst=h)
        check(np.array_equal(t["sim_actions"][:, 6], [1] * 4 + [-1] * 8), "hysteresis without an ensemble, from an open start")
    # The majority vote: one open vote in two keeps the state.
    e = C.check_ensemble(ens_args(ensemble="adaptive", ensemble_horizon=2))
    _, _, t = C.run_episode(env, RecordingPolicy([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]), task, 0, 0, None, e, 1, hyst=E.Hysteresis(0.4, 0.6))
    check(np.array_equal(t["sim_actions"][:7, 6], [1, 1, -1, -1, -1, -1, 1]), "hysteresis with the vote")


def opt_args(**kw):
    base = dict(noise="fresh", gripper_hysteresis=None, max_steps=None, seeds=[0], dry_run=False, ensemble_gripper="vote")
    base.update(kw)
    return ens_args(**base)


def test_options():
    C = client_module()

    def tag(info=None, **kw):
        a = opt_args(**kw)
        C.check_ensemble(a)
        C.check_options(a)
        o = C.option_record(a, info or {})
        return C.eval_tag(a, 15000, "quick", True, o), o, C.option_texts(o)[1]

    t, o, words = tag()
    check(t == "step015000-quick-ema" and words == "" and o == C.OPTION_DEFAULTS, f"options: the defaults change nothing ({t}, {o})")
    base = dict(ensemble="adaptive", ensemble_gripper="newest")
    b = "step015000-quick-ema-adaptive-gnewest"
    cases = [(dict(), None, ""), (dict(noise="episode"), None, "-nepisode"), (dict(noise="zero"), None, "-nzero"),
             (dict(gripper_hysteresis=[0.4, 0.6]), None, "-gh0.4-0.6"), (dict(), {"center_crop": 0.9}, "-crop0.9"), (dict(), {"best_of": 8}, "-bo8"),
             (dict(max_steps=120), None, "-steps120"),
             (dict(noise="zero", gripper_hysteresis=[0.3, 0.7], max_steps=90), {"center_crop": 0.8},
              "-nzero-gh0.3-0.7-crop0.8-steps90")]
    tags = [tag(info, **base, **kw)[0] for kw, info, _ in cases]
    check(tags == [b + s for _, _, s in cases], f"options: tags ({tags})")
    check(len(set(tags)) == len(tags), "options: one tag per setting")
    _, o, words = tag({"center_crop": 0.9}, noise="episode", gripper_hysteresis=(0.4, 0.6), max_steps=120)
    check(o == dict(noise="episode", gripper_hysteresis=[0.4, 0.6], center_crop=0.9, max_steps=120, best_of=1), f"options: results keys ({o})")
    check(json.loads(json.dumps(o)) == o, "options: the keys survive JSON")
    check(all(w in words for w in ("episode noise", "gripper hysteresis 0.4/0.6", "centre crop 0.9", "120 steps", "not the official")),
          f"options: the log line ({words})")
    for kw in (dict(noise="zero", seeds=[0, 1, 2]), dict(max_steps=0), dict(gripper_hysteresis=[0.6, 0.4])):
        try:
            C.check_options(opt_args(**kw))
            check(False, f"options: {kw} refused")
        except SystemExit:
            pass
    try:
        C.option_record(opt_args(), {"center_crop": 1.5})
        check(False, "options: a crop above 1 refused")
    except SystemExit:
        pass


class TimeLimited:
    """FakeEnv without its own end, inside a wrapper like gymnasium 0.29's TimeLimit (cached spec)."""

    class Inner(FakeEnv):
        def step(self, a):
            obs, r, term, _, info = super().step(a)
            return obs, r, term, False, info

    def __init__(self, n):
        self.env, self._max_episode_steps, self._cached_spec = self.Inner(), n, None

    @property
    def spec(self):
        if self._cached_spec is None:
            self._cached_spec = types.SimpleNamespace(max_episode_steps=self._max_episode_steps)
        return self._cached_spec

    def reset(self, **kw):
        self.k = 0
        return self.env.reset(**kw)

    def step(self, a):
        self.k += 1
        obs, r, term, trunc, info = self.env.step(a)
        return obs, r, term, trunc or self.k >= self._max_episode_steps, info

    def get_language_instruction(self):
        return self.env.get_language_instruction()


def test_max_steps():
    C = client_module()
    env = TimeLimited(12)
    check(env.spec.max_episode_steps == 12, "max steps: the registered limit")
    C.set_step_limit(env, 20)
    rec, frames, _ = C.run_episode(env, FakePolicy(), "widowx_carrot_on_plate", 0, 0, 4)
    check(rec["exec_steps"] == 20 and rec["step_limit"] == 20 and len(frames) == 21, "max steps: the episode runs to the new limit")
    check(TimeLimited.Inner.spec.max_episode_steps == 12, "max steps: the registered spec stays as it is")
    bare = types.SimpleNamespace(spec=argparse.Namespace(max_episode_steps=12))
    try:
        C.set_step_limit(bare, 20)
        check(False, "max steps: an environment without a step limit is refused")
    except SystemExit:
        pass


def test_eval_sh():
    """sim_eval.sh in a small copy of the repo, with stand-ins for uv and the simulator's python."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        pc = "stages/00-set-the-table/pipeline-check"
        (t / "repo/stages/02-base-vla").mkdir(parents=True)
        (t / "repo" / pc).mkdir(parents=True)
        shutil.copy2(HERE / "sim_eval.sh", t / "repo/stages/02-base-vla/sim_eval.sh")
        for f in ("env.sh", "pins.env"):
            shutil.copy2(REPO / pc / f, t / "repo" / pc / f)
        (t / "data/datasets/bridge_jpeg/meta").mkdir(parents=True)
        (t / "data/datasets/bridge_jpeg/meta/stats.json").write_text("{}")
        (t / "bin").mkdir()
        (t / "pc/venv/bin").mkdir(parents=True)
        (t / "bin/uv").write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > {t}/server.args\necho "serving on stub"\nexec sleep 20\n')
        (t / "bin/sleep").write_text('#!/bin/bash\nexec /bin/sleep 1\n')
        (t / "pc/venv/bin/python").write_text(
            f'#!/bin/bash\ncase "$1" in *sim_client.py) printf "%s\\n" "$@" > {t}/client.args ;; esac\n')
        for f in ("bin/uv", "bin/sleep", "pc/venv/bin/python"):
            os.chmod(t / f, 0o755)
        env = dict(os.environ, PATH=f"{t}/bin:{os.environ['PATH']}", OPI_DATA=f"{t}/data", OPI_PC_HOME=f"{t}/pc", OPI_SIM_PORT="20999")
        for args, crop, rest in ((["--no-page", "--center-crop", "0.9", "--ensemble", "adaptive"], "0.9", ["--no-page", "--ensemble", "adaptive"]),
                                 (["--center-crop=0.8"], "0.8", []),
                                 (["--gripper-hysteresis", "0.4", "0.6"], None, ["--gripper-hysteresis", "0.4", "0.6"])):
            r = subprocess.run(["bash", str(t / "repo/stages/02-base-vla/sim_eval.sh"), "random:qwen3", *args], env=env,
                               capture_output=True, text=True, timeout=60)
            if r.returncode:
                check(False, f"eval_sh: exit {r.returncode}: {(r.stdout + r.stderr)[-500:]}")
                continue
            server, client = ((t / f).read_text().split("\n")[:-1] for f in ("server.args", "client.args"))
            got = server[server.index("--center-crop") + 1] if "--center-crop" in server else None
            check(got == crop, f"eval_sh: the server's crop for {args} is {got}")
            check(client[client.index("--wait") + 2:] == rest, f"eval_sh: the client's arguments for {args} are {client}")


if __name__ == "__main__":
    for fn in (test_adaptive, test_vote, test_gripper, test_window, test_newest_gripper, test_client, test_noise,
               test_hysteresis, test_options, test_max_steps, test_eval_sh, test_page):
        n = len(FAILS)
        fn()
        print(f"{fn.__name__[5:]:10s} {'ok' if len(FAILS) == n else 'FAILED'}", flush=True)
    print("all ensemble tests passed" if not FAILS else f"{len(FAILS)} failures")
    sys.exit(1 if FAILS else 0)
