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
  uv run stages/02-base-vla/smoke_test.py                # every check, Qwen3
  uv run stages/02-base-vla/smoke_test.py --lm granite    # the Granite code path (not trained any more)

Checks (architecture.md, sections 3.5 and 6.6, where they can run without the real weights):
  build      both language models build at full size (shapes only) and as small models, for 2a and 2b
  insulation a backward pass of the flow loss alone gives no gradient to any language-model,
             projector, vision, state-token, FAST or ViT-head parameter; one of the FAST loss alone
             gives none to the action expert or the ViT head; one of the ViT head's l1 loss alone
             reaches only the ViT head and the vision encoder. Run in training mode with
             activations recomputed.
  mix        the image-text mixes: the sampler's draws match each mix's shares, Visual Genome and
             SAT get none in 2a and 2b, extra D7 shards are read (a repeated id once), and the
             Bridge grounding share does not change with the number of shards
  length     regrouping a step's image-text examples by length leaves the loss and the gradient
             the same (to float rounding) and pads less
  gate rule  the pass rule on made-up scores: a clear rise and a clear shuffled drop pass; a small
             rise, a small drop, a missing baseline or a baseline on other questions fail
  vision     2a: the vision encoder's weights after training equal the loaded ones, while the
             projector and the LM changed; 2b: they are unchanged after the warm-up steps and
             changed after; every 2b step logs the flow, FAST, image-text and ViT-head losses
  masks      changing the FAST tokens leaves the action expert's velocity bit-identical; changing
             the noisy actions leaves the language model's outputs bit-identical
  overfit    the losses fall when training on 4 fixed examples (2a: answers; 2b: flow and FAST)
  resume     a run stopped at step 4 and resumed gives the same losses at steps 5 to 8, to every
             logged digit, as a run that never stopped (2a and 2b)
  continue   a finished run started again exits at once; with a larger --steps (and --allow-resume-changes) it continues
  end to end train.py --smoke for 2a (which writes the projector-only baseline), gate.py on its
             checkpoint against that baseline, then 2b from that checkpoint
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
    for which in ("flow", "fast", "vit"):
        vla.zero_grad(set_to_none=True)
        o = vla.robot_loss(b, torch.Generator().manual_seed(1))
        o[which + "_sum"].backward()
        res[which + "_only_grad_abs_sum"] = {k: round(v, 6) for k, v in grads(vla).items()}
    g_flow, g_fast, g_vit = (res[k + "_only_grad_abs_sum"] for k in ("flow", "fast", "vit"))
    res["flow_reaches_only_expert"] = all(g_flow[k] == 0 for k in g_flow if k != "expert") and g_flow["expert"] > 0
    res["fast_never_reaches_expert"] = (g_fast["expert"] == 0 and g_fast["vit_head"] == 0 and g_fast["lm"] > 0
                                        and g_fast["projector"] > 0)
    res["vit_reaches_only_head_and_vision"] = (all(g_vit[k] == 0 for k in g_vit if k not in ("vit_head", "vision"))
                                               and g_vit["vit_head"] > 0 and g_vit["vision"] > 0)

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
        at = 1 + vla.n_image + 1          # the first prompt token, after the image and its two markers
        ids[:, at] = (ids[:, at] + 5) % 1000
        b3["ids"] = ids
        res["prompt_changes_expert"] = not torch.equal(v0, velocity(b3, noise))
    res["pass"] = (res["flow_reaches_only_expert"] and res["fast_never_reaches_expert"]
                   and res["vit_reaches_only_head_and_vision"] and not res["fast_tokens_change_expert"]
                   and not res["noisy_actions_change_lm"] and res["lm_keys_values_unchanged_by_expert"]
                   and res["prompt_changes_expert"])
    return res


def check_mix():
    """The mix table and the sampler, on the made-up root (which holds two extra D7 shards)."""
    import numpy as np
    from batches import ResumableWeighted
    from imagetext_loader import BUCKETS, MIXES, ImageTextRecords, bucket_mask, mix_weights
    with_d7 = ImageTextRecords("train", root=DATA)
    without = ImageTextRecords("train", root=DATA, d7_glob=None)
    res = dict(records=len(with_d7), records_without_d7=len(without), d7_files=len(with_d7.d7_files),
               d7_records_added=len(with_d7) - len(without))
    ok = res["d7_files"] == 2 and res["d7_records_added"] == 38          # 40 rows, two of them ids of the index
    for name in ("2a", "2b", "2b-old"):
        w = mix_weights(with_d7, name)
        draws = np.fromiter(ResumableWeighted(w, 0), np.int64, count=200_000)
        got = {}
        for bucket, share in MIXES[name].items():
            m = bucket_mask(with_d7, bucket)
            got[bucket] = dict(want=share, weight=round(float(w[m].sum()), 4), drawn=round(float(m[draws].mean()), 4))
            ok &= abs(got[bucket]["weight"] - share) < 1e-9 and abs(got[bucket]["drawn"] - share) < 0.01
        res[name] = got
        if name in ("2a", "2b"):
            for cut in ("visual_genome", "spatial_sat"):
                res[f"{name}_{cut}_weight"] = float(w[bucket_mask(with_d7, cut)].sum())
                ok &= res[f"{name}_{cut}_weight"] == 0
    a_with = float(mix_weights(with_d7, "2b")[bucket_mask(with_d7, "bridge_grounding")].sum())
    a_without = float(mix_weights(without, "2b")[bucket_mask(without, "bridge_grounding")].sum())
    res["bridge_share_with_and_without_shards"] = [round(a_with, 6), round(a_without, 6)]
    ok &= abs(a_with - a_without) < 1e-9
    res["pass"] = bool(ok)
    return res


def check_length_groups(lm):
    """regroup_by_length: the same loss and gradient as the micro-batches as drawn (folded in from
    the length-groups helper's check), on the made-up records."""
    import numpy as np
    from transformers import AutoTokenizer
    from batches import Prompter, TextSamples, collate, regroup_by_length
    from common import REVISIONS
    from imagetext_loader import ImageTextRecords
    repo = V.LMS[lm]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), lm)
    ds = TextSamples(ImageTextRecords("train", root=DATA), p, 160, seed=0)
    torch.manual_seed(0)
    m = V.build(lm, "2a", weights="random", tiny=True).train()
    idx = np.random.default_rng(1).integers(0, len(ds), 16)
    bs = [collate([ds[(int(i), k)] for k, i in enumerate(idx[s:s + 4])]) for s in range(0, 16, 4)]

    def run_(batches):
        m.zero_grad()
        n = sum(int((b["text_tgt"] >= 0).sum()) for b in batches)
        tot = 0.0
        for b in batches:
            o = m.text_loss(b)
            (o["text_sum"] / n).backward()
            tot += o["text_sum"].item()
        g = torch.cat([q.grad.flatten() for q in m.parameters() if q.grad is not None])
        return tot / n, g, sum(b["ids"].numel() for b in batches)
    l1, g1, t1 = run_(bs)
    rb = regroup_by_length(bs, 4, p.pad_id)
    l2, g2, t2 = run_(rb)
    rel = float((g1 - g2).norm() / g1.norm())
    same = sorted(torch.cat([b["index"] for b in bs]).tolist()) == sorted(torch.cat([b["index"] for b in rb]).tolist())
    return dict(loss=[round(l1, 7), round(l2, 7)], grad_rel_diff=rel, token_slots=[t1, t2], same_examples=same,
                pass_=same and abs(l1 - l2) < 1e-5 and rel < 1e-5 and t2 <= t1)


def check_gate_rule():
    import gate as G
    base = dict(vqa=0.30, box_iou50=0.05, box_miou=0.1, vqa_shuffled=0.25, box_iou50_shuffled=0.02, vqa_questions=5000,
                box_questions=1000, ckpt_step=400)
    good = dict(vqa=0.55, box_iou50=0.30, vqa_shuffled=0.35, box_iou50_shuffled=0.03, vqa_questions=5000, box_questions=1000,
                vqa_at_least_60=False, box_at_least_50=False)
    cases = {
        "clear rise and drop": (good, base, True),
        "small VQAv2 rise": ({**good, "vqa": 0.33, "vqa_shuffled": 0.20}, base, False),
        "small box rise": ({**good, "box_iou50": 0.08}, base, False),
        "shuffled not lower": ({**good, "box_iou50_shuffled": 0.29}, base, False),
        "no baseline": (good, None, False),
        "baseline on other questions": (good, {**base, "vqa_questions": 2000}, False),
    }
    out = {k: G.verdict(r, b)["pass"] for k, (r, b, _) in cases.items()}
    out["absolute rule, under 60%"] = G.verdict(good, base, absolute=True)["pass"]
    want = {k: w for k, (_, _, w) in cases.items()} | {"absolute rule, under 60%": False}
    return dict(verdicts=out, pass_=out == want)


def same_weights(a, b):
    return all(torch.equal(a[k], b[k]) for k in a) and set(a) == set(b)


def check_vision_training(lm, a_id, ck):
    """2a keeps SigLIP fixed; 2b keeps it fixed through the warm-up and trains it after."""
    torch.manual_seed(0)
    init = {k: v for k, v in V.build(lm, "2a", weights="random", tiny=True, seed=0).state_dict().items()}
    final_2a = torch.load(ck, map_location="cpu", weights_only=False)["model"]
    pick = lambda sd, pre: {k: v for k, v in sd.items() if k.startswith(pre)}
    res = dict(vision_2a_unchanged=same_weights(pick(init, "vision."), pick(final_2a, "vision.")),
               projector_2a_changed=not same_weights(pick(init, "projector."), pick(final_2a, "projector.")),
               lm_2a_changed=not same_weights(pick(init, "lm."), pick(final_2a, "lm.")),
               baseline_written=(OUT / a_id / "gate-baseline.json").exists() and (OUT / a_id / "baseline.pt").exists())
    rid = f"s2b-{lm}-vision"
    fresh(rid)
    base = ["train.py", "--smoke", "--stage", "2b", "--lm", lm, "--run-id", rid, "--init", ck]
    run(base + ["--stop-at", 3])                    # vision_freeze_steps is 3 in --smoke: steps 0-2 keep it fixed
    at3 = torch.load(OUT / rid / "ckpt" / "latest.pt", map_location="cpu", weights_only=False)
    res["vision_2b_unchanged_at_step_3"] = at3["step"] == 3 and same_weights(pick(final_2a, "vision."), pick(at3["model"], "vision."))
    out = run(base)
    final_2b = torch.load(OUT / rid / "final.pt", map_location="cpu", weights_only=False)["model"]
    res["vision_2b_changed_by_step_8"] = not same_weights(pick(final_2a, "vision."), pick(final_2b, "vision."))
    m = metrics(rid)
    res["losses_every_2b_step"] = all({"flow", "fast", "text", "vit"} <= set(m[s]) for s in range(1, 9))
    res["schedule_line"] = next((l for l in out.splitlines() if l.startswith("schedule:")), "")
    res["pass_"] = all(v for k, v in res.items() if k != "schedule_line")
    return res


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
    """A finished run exits at once when started again; a larger --steps continues it (with --allow-resume-changes), and the
    final checkpoint of the first length keeps its own name."""
    rid = f"s2b-{lm}-continue"
    fresh(rid)
    base = ["train.py", "--smoke", "--stage", "2b", "--lm", lm, "--run-id", rid, "--init", init]
    run(base)
    again = run(base)
    run(base + ["--steps", 10, "--allow-resume-changes"])
    m = metrics(rid)
    files = sorted(f.name for f in (OUT / rid).glob("final*.pt"))
    return dict(rerun_message=again.strip().splitlines()[-1], last_step=max(m), final_files=files,
                pass_="finished at step 8" in again and max(m) == 10 and files == ["final-step000008.pt", "final-step000010.pt", "final.pt"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lm", choices=list(V.LMS), action="append", help="default: qwen3 (we train Qwen3 only)")
    args = ap.parse_args()
    lms = args.lm or ["qwen3"]
    smoke_data.make_root(DATA)
    t0 = time.time()
    report = {"build": check_build()}
    print("build:", json.dumps({k: v["total"] if isinstance(v, dict) else v for k, v in report["build"].items()}), flush=True)
    report["mix"] = check_mix()
    print("mix:", json.dumps(report["mix"]), flush=True)
    report["gate_rule"] = check_gate_rule()
    print("gate rule:", json.dumps(report["gate_rule"]), flush=True)
    for lm in lms:
        r = report[lm] = {}
        r["insulation_and_masks"] = check_insulation_and_masks(lm)
        print(lm, "insulation and masks:", json.dumps(r["insulation_and_masks"]), flush=True)
        r["length_groups"] = check_length_groups(lm)
        print(lm, "length groups:", json.dumps(r["length_groups"]), flush=True)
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
                               gate_baseline_step=verdict.get("baseline", {}).get("ckpt_step"),
                               gate_json_keys=sorted(verdict), stage_2b_final=metrics(b_id)[8],
                               pass_=verdict.get("baseline_file") == "gate-baseline.json" and "rise_vqa" in verdict)
        print(lm, "end to end:", json.dumps(r["end_to_end"]), flush=True)
        r["vision_training"] = check_vision_training(lm, a_id, ck)
        print(lm, "vision training:", json.dumps(r["vision_training"]), flush=True)
        for st in ("2a", "2b"):
            r[f"overfit_{st}"] = check_overfit(lm, st)
            print(lm, f"overfit {st}:", json.dumps(r[f"overfit_{st}"]), flush=True)
            r[f"resume_{st}"] = check_resume(lm, st, str(ck))
            print(lm, f"resume {st}:", json.dumps(r[f"resume_{st}"]), flush=True)
        r["continue_2b"] = check_continue(lm, str(ck))
        print(lm, "continue 2b:", json.dumps(r["continue_2b"]), flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    ok = report["mix"]["pass"] and report["gate_rule"]["pass_"] and all(
        report[lm]["insulation_and_masks"]["pass"] and report[lm]["continue_2b"]["pass_"]
        and all(report[lm][c]["pass_"] for c in ("length_groups", "end_to_end", "vision_training"))
        and all(report[lm][f"{c}_{s}"]["pass_"] for c in ("overfit", "resume") for s in ("2a", "2b")) for lm in lms)
    report["pass"] = ok
    (OUT / "smoke_test.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{'PASS' if ok else 'FAIL'} in {report['seconds']} s; wrote {OUT / 'smoke_test.json'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
