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
"""Laptop checks of the stage-2 code, on small random models of the same classes and a made-up
data root (smoke_data.py). Nothing large is downloaded: only the two tokenizers, the model
configs and the FAST processor code, which are small.

Run from the repo root:
  uv run stages/02-base-vla/smoke_test.py            # every check, both language models
  uv run stages/02-base-vla/smoke_test.py --lm qwen3 # one language model

Checks (architecture.md, sections 3.5 and 6.6, where they can run without the real weights):
  build      both language models build at full size (shapes only) and as small models, for 2a and 2b
  insulation a backward pass of the flow loss alone gives no gradient to any language-model,
             projector, vision, state-token or FAST parameter; one of the FAST loss alone gives
             none to the action expert. Run in training mode with activations recomputed.
  masks      changing the FAST tokens leaves the action expert's velocity bit-identical; changing
             the noisy actions leaves the language model's outputs bit-identical
  overfit    the losses fall when training on 4 fixed examples (2a: answers; 2b: flow and FAST)
  resume     a run stopped at step 4 and resumed gives the same losses at steps 5 to 8, to every
             logged digit, as a run that never stopped (2a and 2b)
  continue   a finished run started again exits at once; with a larger --steps it continues
  end to end train.py --smoke for 2a, gate.py on its checkpoint, then 2b from that checkpoint
The results go to outputs/smoke/smoke_test.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402
import smoke_data  # noqa: E402

OUT = V.REPO / "outputs" / "smoke"
DATA = OUT / "data"
ENV = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONWARNINGS": "ignore"}


def run(args, check=True):
    """Run a stage-2 script in its own process; returns its output."""
    cmd = [sys.executable, str(HERE / args[0])] + [str(a) for a in args[1:]]
    p = subprocess.run(cmd, cwd=V.REPO, env=ENV, capture_output=True, text=True)
    if check and p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-5000:])
        raise SystemExit(f"failed: {' '.join(cmd)}")
    return p.stdout


def metrics(run_id):
    rows = [json.loads(l) for l in open(OUT / "run-page" / "runs" / run_id / "metrics.jsonl")]
    return {r["step"]: r["loss"] for r in rows if "loss" in r}


def fresh(run_id):
    shutil.rmtree(OUT / run_id, ignore_errors=True)
    shutil.rmtree(OUT / "run-page" / "runs" / run_id, ignore_errors=True)


# ---------- In-process checks on one small model ----------
def robot_batch(lm, n=4):
    """A real stage-2b batch from the made-up data, through the real loader, prompter and FAST."""
    from transformers import AutoTokenizer
    import fast_tokens as FT
    from batches import Prompter, RobotSamples, collate
    from common import REVISIONS, Paths
    from loader import BridgeFrames
    repo = V.LMS[lm]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), lm)
    fast = FT.Fast(FT.ensure(Paths(DATA)))
    ds = RobotSamples(BridgeFrames("train", root=DATA), p, fast)
    return collate([ds[i] for i in range(0, 40 * n, 40)])


def grads(vla):
    out = {}
    for name, ps in vla.parts().items():
        g = [p.grad for p in ps if p.grad is not None]
        out[name] = 0.0 if not g else float(sum(x.abs().sum() for x in g))
    return out


def check_insulation_and_masks(lm):
    torch.manual_seed(0)
    vla = V.build(lm, "2b", weights="random", tiny=True)
    V.enable_checkpointing(vla)
    vla.train()
    for p in vla.parameters():
        p.requires_grad_(True)          # everything trainable, so a missing gradient is the stop-gradient's doing
    vla.lm.word_table.requires_grad_(False)
    b = robot_batch(lm)
    res = {}
    for which in ("flow", "fast"):
        vla.zero_grad(set_to_none=True)
        o = vla.robot_loss(b, torch.Generator().manual_seed(1))
        (o["flow_sum"] if which == "flow" else o["fast_sum"]).backward()
        res[which + "_only_grad_abs_sum"] = {k: round(v, 6) for k, v in grads(vla).items()}
    g_flow, g_fast = res["flow_only_grad_abs_sum"], res["fast_only_grad_abs_sum"]
    res["flow_reaches_only_expert"] = all(g_flow[k] == 0 for k in g_flow if k != "expert") and g_flow["expert"] > 0
    res["fast_never_reaches_expert"] = g_fast["expert"] == 0 and g_fast["lm"] > 0 and g_fast["projector"] > 0

    # Masks, in eval mode with fixed noise
    vla.eval()
    with torch.no_grad():
        noise = torch.randn(b["actions"].shape, generator=torch.Generator().manual_seed(2))
        tau = torch.full((len(noise),), 0.7)
        def velocity(batch, x):
            ctx = vla.prefix_context(batch)
            return vla.expert(ctx, x, tau, batch["state"], batch["act_pos"], vla.lm.rope)
        v0 = velocity(b, noise)
        b2 = dict(b)
        fast = b["fast_code"].clone()
        fast[fast >= 0] = (fast[fast >= 0] + 17) % V.FAST_CODES
        b2["fast_code"] = fast
        v1 = velocity(b2, noise)
        res["fast_tokens_change_expert"] = not torch.equal(v0, v1)
        emb = vla.lm_inputs(b)
        h0, kv0 = vla.lm(emb, b["attn"], b["pos"], capture=True)
        _ = vla.expert(vla.expert.context(kv0, b["pos"], b["read_mask"], vla.lm.rope), noise * 3, tau, b["state"],
                       b["act_pos"], vla.lm.rope)
        h1, kv1 = vla.lm(emb, b["attn"], b["pos"], capture=True)
        res["noisy_actions_change_lm"] = not torch.equal(h0, h1)
        res["lm_keys_values_unchanged_by_expert"] = all(torch.equal(a[0], c[0]) and torch.equal(a[1], c[1])
                                                        for a, c in zip(kv0, kv1))
        # A sanity check that the mask test can fail: changing the prompt does change the velocity.
        b3 = dict(b)
        ids = b["ids"].clone()
        ids[:, N_TEXT_START] = (ids[:, N_TEXT_START] + 5) % 1000
        b3["ids"] = ids
        res["prompt_changes_expert"] = not torch.equal(v0, velocity(b3, noise))
    res["pass"] = (res["flow_reaches_only_expert"] and res["fast_never_reaches_expert"] and not res["fast_tokens_change_expert"]
                   and not res["noisy_actions_change_lm"] and res["lm_keys_values_unchanged_by_expert"]
                   and res["prompt_changes_expert"])
    return res


N_TEXT_START = 1 + V.N_IMAGE + 1      # the first prompt token, after the image and its two markers


def check_build():
    res = {}
    for lm in V.LMS:
        for st in ("2a", "2b"):
            res[f"{lm}_{st}_full_size"] = V.count_parts(V.build(lm, st, meta=True))
            res[f"{lm}_{st}_small"] = V.count_parts(V.build(lm, st, weights="random", tiny=True))["total"]
    return res


# ---------- Checks through train.py ----------
def check_overfit(lm, stage, steps=150):
    rid = f"s{stage}-{lm}-overfit"
    fresh(rid)
    extra = ["--init", "none"] if stage == "2b" else []
    run(["train.py", "--smoke", "--stage", stage, "--lm", lm, "--run-id", rid, "--overfit", "4", "--steps", steps,
         "--lr-new", "1e-3", "--lr-lm", "1e-3", "--lr-vision", "1e-4", "--text-every", "1", *extra])
    m = metrics(rid)
    keys = sorted(m[1])
    first = {k: sum(m[s][k] for s in range(1, 6)) / 5 for k in keys}
    last = {k: sum(m[s][k] for s in range(steps - 4, steps + 1)) / 5 for k in keys}
    return dict(first5=first, last5=last, fall={k: round(1 - last[k] / first[k], 3) for k in keys},
                pass_=all(last[k] < first[k] for k in keys))


def check_resume(lm, stage, init):
    straight, broken = f"s{stage}-{lm}-straight", f"s{stage}-{lm}-resumed"
    for r in (straight, broken):
        fresh(r)
    extra = ["--init", init] if stage == "2b" else []
    base = ["train.py", "--smoke", "--stage", stage, "--lm", lm, "--steps", 8, *extra]
    run(base + ["--run-id", straight])
    out1 = run(base + ["--run-id", broken, "--stop-at", 4])
    out2 = run(base + ["--run-id", broken])
    a, b = metrics(straight), metrics(broken)
    same = all(a[s] == b[s] for s in range(1, 9))
    return dict(straight={s: a[s] for s in (5, 8)}, resumed={s: b[s] for s in (5, 8)}, steps_compared="1-8",
                stopped="stopping at step 4" in out1, resumed_msg="resumed from step 4" in out2, pass_=same)


def check_continue(lm, init):
    """A finished run exits at once when started again; a larger --steps continues it, and the
    final checkpoint of the first length keeps its own name."""
    rid = f"s2b-{lm}-continue"
    fresh(rid)
    base = ["train.py", "--smoke", "--stage", "2b", "--lm", lm, "--run-id", rid, "--init", init]
    run(base)
    again = run(base)
    run(base + ["--steps", 10])
    m = metrics(rid)
    files = sorted(f.name for f in (OUT / rid).glob("final*.pt"))
    return dict(rerun_message=again.strip().splitlines()[-1], last_step=max(m), final_files=files,
                pass_="finished at step 8" in again and max(m) == 10 and files == ["final-step000008.pt", "final-step000010.pt", "final.pt"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lm", choices=list(V.LMS), action="append", help="default: both")
    args = ap.parse_args()
    lms = args.lm or list(V.LMS)
    smoke_data.make_root(DATA)
    t0 = time.time()
    report = {"build": check_build()}
    print("build:", json.dumps({k: v["total"] if isinstance(v, dict) else v for k, v in report["build"].items()}), flush=True)
    for lm in lms:
        r = report[lm] = {}
        r["insulation_and_masks"] = check_insulation_and_masks(lm)
        print(lm, "insulation and masks:", json.dumps(r["insulation_and_masks"]), flush=True)
        # End to end: 2a, the gate on its checkpoint, then 2b from it.
        a_id, b_id = f"s2a-{lm}-smoke", f"s2b-{lm}-smoke"
        for rid in (a_id, b_id):
            fresh(rid)
        run(["train.py", "--smoke", "--stage", "2a", "--lm", lm, "--run-id", a_id])
        ck = OUT / a_id / "final.pt"
        gate_out = run(["gate.py", "--ckpt", ck, "--data-root", DATA, "--no-fail-exit", "--device", "cpu"])
        verdict = json.loads((OUT / a_id / "gate-000008.json").read_text())
        run(["train.py", "--smoke", "--stage", "2b", "--lm", lm, "--run-id", b_id, "--init", ck])
        r["end_to_end"] = dict(stage_2a_final=metrics(a_id)[8], gate=gate_out.strip().splitlines()[-2],
                               gate_json_keys=sorted(verdict), stage_2b_final=metrics(b_id)[8])
        print(lm, "end to end:", json.dumps(r["end_to_end"]), flush=True)
        for st in ("2a", "2b"):
            r[f"overfit_{st}"] = check_overfit(lm, st)
            print(lm, f"overfit {st}:", json.dumps(r[f"overfit_{st}"]), flush=True)
            r[f"resume_{st}"] = check_resume(lm, st, str(ck))
            print(lm, f"resume {st}:", json.dumps(r[f"resume_{st}"]), flush=True)
        r["continue_2b"] = check_continue(lm, str(ck))
        print(lm, "continue 2b:", json.dumps(r["continue_2b"]), flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    ok = all(report[lm]["insulation_and_masks"]["pass"] and report[lm]["continue_2b"]["pass_"] and all(report[lm][f"{c}_{s}"]["pass_"] for c in ("overfit", "resume")
                                                               for s in ("2a", "2b")) for lm in lms)
    report["pass"] = ok
    (OUT / "smoke_test.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{'PASS' if ok else 'FAIL'} in {report['seconds']} s; wrote {OUT / 'smoke_test.json'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
