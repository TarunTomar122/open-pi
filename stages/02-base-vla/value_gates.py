# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "numpy==2.5.5",
#   "pyarrow==26.0.1",
#   "pillow==13.0.0",
#   "scipy==1.18.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""The checks a value expert (stage4.py) passes before best-of-N is used:

  uv run stages/02-base-vla/value_gates.py --ckpt weights-step030000.pt --ema --soar <store> --practice <store>

  soar        on held-out SOAR, V tells successes from the failures that also carried something (every kept
              success did, so against all failures "it carried something" would be enough): AUROC >= 0.65
  practice    on simulated practice runs, V tells successes from failures: AUROC > 0.85
  instruction V drops when a frame gets another instruction: the mean drop is above zero by 2 standard errors
  chunks      on held-out Bridge frames, Q puts the recorded chunk above a random one of the policy's 8, and above
              the most central of the 8 (the smallest mean distance to the others): each in more than half of
              the frames, by 2 standard errors

If "chunks" fails, the policy ships with one chunk a call (N = 1). If all pass, N is picked on practice
layouts only (sim_eval.sh CKPT --suite practice --best-of N), never on the test. The numbers come from
private data, so the report stays with the run's private files.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "tools" / "soar"))
import sim_server as SV  # noqa: E402
import stage4 as S4  # noqa: E402
import vla as V  # noqa: E402
from batches import collate, robot_example, to_device  # noqa: E402
from loader import BridgeFrames  # noqa: E402


def make_batch(policy, frames, rows, texts=None):
    ex = []
    for k, i in enumerate(rows):
        s = frames[int(i)]
        e = robot_example(policy.p, texts[k] if texts else s["instruction"], None)
        e.update(image=s["image"], state=s["state"].astype(np.float32), actions=s["actions"].astype(np.float32),
                 action_mask=s["action_mask"], index=int(i), pad_id=policy.p.pad_id)
        ex.append(e)
    return to_device(collate(ex), policy.device)


@torch.no_grad()
def scores(policy, b, chunks=None):
    """E[V] and E[Q] per sample; chunks [B, N, 8, 7]: E[Q] of each of N chunks instead."""
    vla = policy.vla
    with policy.amp:
        _, kv = vla.lm(vla.lm_inputs(b, train_vision=False), b["attn"], b["pos"], capture=True)
        ctx = vla.value.context(kv, b["pos"], b["read_mask"], vla.lm.rope)
        if chunks is None:
            v, q = vla.value(ctx, b["actions"], b["prefix_len"], vla.lm.rope)
            return S4.expectation(v).cpu().numpy(), S4.expectation(q).cpu().numpy()
        B, N = chunks.shape[:2]
        rep = lambda t: t.repeat_interleave(N, 0)
        wide = dict(kv=[(rep(k), rep(v)) for k, v in ctx["kv"]], read_mask=rep(ctx["read_mask"]))
        q = vla.value(wide, chunks.flatten(0, 1), rep(b["prefix_len"]), vla.lm.rope)[1]
        return S4.expectation(q).reshape(B, N).cpu().numpy()


def outcome_auroc(policy, frames, keep, per_episode, batch):
    """V on per_episode frames spread over each kept episode; AUROC over all of them and half-way through."""
    starts = np.flatnonzero(np.r_[True, frames.ep[1:] != frames.ep[:-1]])
    rows = np.concatenate([s + np.linspace(0, frames.row_len[s] - 1, per_episode).round().astype(int)
                           for s in starts if keep(int(frames.ep[s]), s, int(frames.row_len[s]))])
    v = np.concatenate([scores(policy, make_batch(policy, frames, rows[i:i + batch]))[0] for i in range(0, len(rows), batch)])
    ok = np.array([bool(frames.success[int(e)]) for e in frames.ep[rows]])
    at = frames.frame[rows] / np.maximum(frames.row_len[rows] - 1, 1)
    mid = (at >= 0.4) & (at <= 0.6)
    eps = lambda m: len(set(frames.ep[rows][m].tolist()))
    return dict(auroc=S4.auroc(v, ok), auroc_mid=S4.auroc(v[mid], ok[mid]), successes=eps(ok), failures=eps(~ok))


def above(x, level):
    """Mean, standard error, and whether the mean is above the level by 2 standard errors."""
    x = np.asarray(x, np.float64)
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("inf")
    return dict(mean=float(x.mean()), standard_error=se, n=len(x)), bool(x.mean() - 2 * se > level)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--soar", required=True, help="the packed SOAR store")
    ap.add_argument("--practice", default=None, help="the packed practice runs; without them that gate stays open")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--per-episode", type=int, default=9)
    ap.add_argument("--frames", type=int, default=1024, help="held-out Bridge frames for the last two checks")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="value-gates.json")
    a = ap.parse_args()
    from soar_select import carried
    policy = SV.Policy(argparse.Namespace(ckpt=a.ckpt, random=None, tiny=False, ema=a.ema, device=a.device, precision="auto",
                                          flow_steps=10, stats=None, data_root=a.data_root, center_crop=1.0, best_of=1))
    if policy.vla.value is None:
        sys.exit("this checkpoint has no value expert")
    bridge = BridgeFrames("val", root=a.data_root)
    soar = S4.SoarFrames(a.soar, "val", bridge.norm)
    gates, report = {}, dict(ckpt=policy.info["ckpt"], step=policy.info["step"], weights=policy.info["weights"])
    fair = lambda ep, s, L: soar.success[ep] or carried(soar.state[s:s + L])
    r = report["soar"] = outcome_auroc(policy, soar, fair, a.per_episode, a.batch)
    r["against_all_failures"] = outcome_auroc(policy, soar, lambda *x: True, a.per_episode, a.batch)["auroc"]
    gates["soar"] = r["auroc"] >= 0.65
    if a.practice:
        runs = S4.SoarFrames(a.practice, "val", bridge.norm, source="sim_practice")
        r = report["practice"] = outcome_auroc(policy, runs, lambda *x: True, a.per_episode, a.batch)
        gates["practice"] = r["auroc"] > 0.85
    rng = np.random.default_rng(0)
    rows = rng.choice(len(bridge), min(a.frames, len(bridge)), replace=False)
    texts = sorted(set(bridge.episode_instruction[int(e)] for e in np.unique(bridge.ep)))
    drop, beats_random, beats_central, err = [], [], [], dict(pick=[], random=[], central=[])
    for i in range(0, len(rows), a.batch):
        rs = rows[i:i + a.batch]
        right = [bridge.episode_instruction[int(bridge.ep[k])] for k in rs]
        wrong = [next(t for t in rng.permutation(texts) if S4.task_text(t) != S4.task_text(x)) for x in right]
        b = make_batch(policy, bridge, rs)
        drop += (scores(policy, b)[0] - scores(policy, make_batch(policy, bridge, rs, wrong))[0]).tolist()
        g = torch.Generator().manual_seed(1000 + i)
        got = []
        with torch.no_grad(), policy.amp:
            for _ in range(a.n):
                x = policy.vla.sample_actions(b, torch.randn(len(rs), V.CHUNK, V.ACT_DIM, generator=g).to(policy.device)).float()
                got.append(torch.cat([x[..., :6].clamp(-1, 1), x[..., 6:].clamp(0, 1)], -1))
        x = torch.stack(got, 1)                                            # [B, N, 8, 7]
        true, m = b["actions"].float(), b["action_mask"].float()[:, None, :, None]
        # after the end of an episode the recorded chunk repeats its last action, so only its valid steps count
        q = scores(policy, b, torch.cat([true[:, None], x], 1))
        apart = ((x[:, :, None] - x[:, None]) ** 2).mean((-1, -2)).sqrt().sum(-1)
        mae = (((x - true[:, None]).abs() * m).sum((-1, -2)) / (m.sum((-1, -2)) * V.ACT_DIM)).cpu().numpy()
        k = np.arange(len(rs))
        central, pick = apart.argmin(1).cpu().numpy(), q[:, 1:].argmax(1)
        beats_random += (q[k, 0] > q[k, 1]).tolist()                      # the first of the 8 is a random one
        beats_central += (q[k, 0] > q[k, 1 + central]).tolist()
        for name, j in (("pick", pick), ("random", np.zeros_like(pick)), ("central", central)):
            err[name] += mae[k, j].tolist()
    report["instruction_drop"], gates["instruction"] = above(drop, 0.0)
    report["recorded_above_random"], ok1 = above(beats_random, 0.5)
    report["recorded_above_central"], ok2 = above(beats_central, 0.5)
    gates["chunks"] = ok1 and ok2
    report["error_against_the_recorded_chunk"] = {k: float(np.mean(v)) for k, v in err.items()}
    report["gates"] = gates
    report["verdict"] = ("one chunk a call (N = 1)" if not all(gates.values()) else "all run gates pass: pick N on practice layouts"
                         ) + ("" if a.practice else "; the practice gate has not run")
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
