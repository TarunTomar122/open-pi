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
"""Laptop checks of stage 3: stage 2b with --video (pi-1, section 3.3; docs/architecture.md,
section 7.5; docs/decisions.md, section 9). Small random models of the same classes and the
made-up data root of smoke_data.py, which holds a made-up latent cache of 16 training and 2
validation episodes.

Run from the repo root:
  uv run stages/02-base-vla/smoke_test_video.py                # Qwen3
  uv run stages/02-base-vla/smoke_test_video.py --lm granite    # the Granite code path

Checks:
  same start   a model built with video parts has every other weight bit-identical to a plain
               stage-2b model built with the same seed
  zero init    at step 0 every adaptive RMSNorm is the plain norm; with a non-zero shared time
               projection and zero per-layer offsets, every layer applies the same modulation
  mask         new video latents leave the action velocity bit-identical; new noisy actions change
               the video output (video tokens see actions); the language model's outputs and keys
               and values do not change when the expert runs with video
  no video     the action velocity with video tokens in the sequence equals the one without them,
               to float rounding, and sampled chunks at run time (no video) match; also with
               --action-adarms
  insulation   a backward pass of the video loss alone, and of the self-flow loss alone, gives
               gradient only to the action expert and the video parts: exactly 0 in the language
               model, projector, vision encoder, state token, FAST parts and ViT head
  weight 0     train.py --video --video-weight 0 against plain 2b from the same 2a checkpoint: the
               same flow, FAST, ViT-head and image-text losses at every step, and the same weights
               at the end, to float rounding
  resume       --video stopped at step 4 and resumed gives the same losses at steps 5 to 8, video and
               self-flow included, as a run that never stopped
  overfit      on 4 fixed examples the flow and video losses fall
  debug        --video-debug-from a stage-2b checkpoint starts every non-video weight from it
The results go to outputs/smoke/smoke_test_video.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from smoke_test import DATA, OUT, fresh, metrics, run  # noqa: E402  (puts the stage folders on the path)
import vla as V  # noqa: E402

VIDEO = dict(context=True, action_adarms=False, shift=3.0, mask_ratio=0.1)
TOL = 1e-5


def video_batch(lm, n=4):
    """A real stage-2b batch with latents, through the real loader and the made-up cache: the first
    n samples from cached episodes, then one from an episode outside the cache."""
    from transformers import AutoTokenizer
    import fast_tokens as FT
    from batches import Prompter, RobotSamples, collate
    from common import REVISIONS, Paths
    from latents import LatentCache
    from loader import BridgeFrames
    repo = V.LMS[lm]["repo"]
    p = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), lm)
    ds = RobotSamples(BridgeFrames("train", root=DATA), p, FT.Fast(FT.ensure(Paths(DATA))), latents=LatentCache(root=DATA))
    idx = [3 + 16 * k for k in range(n)] + [16 * 20 + 3]          # episodes 0..n-1 are cached, episode 20 is not
    b = collate([ds[i] for i in idx])
    assert b["has_video"].tolist() == [True] * n + [False]
    return b


def build(lm, video=VIDEO, seed=0):
    torch.manual_seed(seed)
    m = V.build(lm, "2b", weights="random", tiny=True, seed=seed, video=video)
    if video is not None:
        with torch.no_grad():
            m.video.lat_std.fill_(0.1)
    return m


def wake(m, seed=5):
    """Give the zero-initialised video parts random values, so gradients and differences can show."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for q in (m.video.time_proj[-1].weight, m.video.video_out.weight, m.video.offsets, m.video.final_offset):
            q.copy_(torch.randn(q.shape, generator=g) * 0.05)


def expert_pass(m, b, x, tau, vd=None, ctx=None):
    ctx = ctx if ctx is not None else m.prefix_context(b)
    if vd is None:
        return m.expert(ctx, x, tau, b["state"], b["act_pos"], m.lm.rope)
    return m.expert(ctx, x, tau, b["state"], b["act_pos"], m.lm.rope, video=m.video_inputs(b, vd, tau))


def check_same_start(lm):
    plain, vid = build(lm, None).state_dict(), build(lm).state_dict()
    others = {k: v for k, v in vid.items() if not k.startswith("video.")}
    same = set(others) == set(plain) and all(torch.equal(plain[k], others[k]) for k in plain)
    return dict(video_keys=sum(k.startswith("video.") for k in vid), pass_=same)


def check_zero_init(lm):
    m = build(lm).eval()
    b = video_batch(lm)
    B, A = b["act_pos"].shape
    vd = m.video_draws(b, torch.Generator().manual_seed(3), dual=True)
    tau = torch.full((B,), 0.6)
    h = torch.randn(B, A + 3 * V.N_PER_FRAME, m.video.width)
    vid = m.video_inputs(b, vd, tau)
    plain_norms = all(torch.equal(vid["mod"](i)(h, w), h) for i in range(m.video.n_layers + 1) for w in (0, 1))
    wake(m)
    with torch.no_grad():
        m.video.offsets.zero_()
    vid = m.video_inputs(b, vd, tau)
    outs = [vid["mod"](i)(h, w) for i in range(m.video.n_layers) for w in (0,)]
    shared = all(torch.equal(outs[0], o) for o in outs[1:]) and not torch.equal(outs[0], h)
    actions_untouched = torch.equal(outs[0][:, :A], h[:, :A])
    return dict(adaptive_norms_plain_at_init=plain_norms, layers_share_modulation_with_zero_offsets=shared,
                action_rows_untouched=actions_untouched, pass_=plain_norms and shared and actions_untouched)


def check_mask_and_dropping(lm, action_adarms=False):
    m = build(lm, {**VIDEO, "action_adarms": action_adarms}).eval()
    wake(m)
    b = video_batch(lm)
    B = b["actions"].shape[0]
    g = torch.Generator().manual_seed(2)
    noise = torch.randn(b["actions"].shape, generator=g)
    tau = torch.full((B,), 0.7)
    res = {}
    with torch.no_grad():
        ctx = m.prefix_context(b)
        vd = m.video_draws(b, torch.Generator().manual_seed(4), dual=True)
        v_vid, ex = expert_pass(m, b, noise, tau, vd, ctx)
        # new video latents: the action velocity must not move by a single bit
        vd2 = dict(vd, x_noisy=vd["x_noisy"] * -2 + 1, ctx=vd["ctx"] + 3)
        v_vid2, ex2 = expert_pass(m, b, noise, tau, vd2, ctx)
        res["video_changes_actions"] = not torch.equal(v_vid, v_vid2)
        res["video_output_responds_to_video"] = not torch.equal(ex["video_h"], ex2["video_h"])
        # new noisy actions: the video output must change (video tokens see actions)
        _, ex3 = expert_pass(m, b, noise * 3, tau, vd, ctx)
        res["actions_change_video"] = not torch.equal(ex["video_h"], ex3["video_h"])
        # without video tokens: the same velocity, to float rounding
        if action_adarms:
            v_plain = m.expert(ctx, noise, tau, b["state"], b["act_pos"], m.lm.rope, video=m.action_mods(tau, b))[0]
        else:
            v_plain = expert_pass(m, b, noise, tau, None, ctx)
        res["max_abs_diff_with_and_without_video"] = float((v_vid - v_plain).abs().max())
        # run time: sampled chunks from the same noise, with no video anywhere
        s1 = m.sample_actions(b, noise, steps=3, ctx=ctx)
        s2 = m.sample_actions(b, noise, steps=3)
        res["sampling_repeatable"] = torch.equal(s1, s2)
        # the language model is never touched by the expert
        emb = m.lm_inputs(b)
        h0, kv0 = m.lm(emb, b["attn"], b["pos"], capture=True)
        h1, kv1 = m.lm(emb, b["attn"], b["pos"], capture=True)
        res["lm_unchanged"] = torch.equal(h0, h1) and all(torch.equal(a[0], c[0]) for a, c in zip(kv0, kv1))
    res["pass_"] = (not res["video_changes_actions"] and res["video_output_responds_to_video"]
                    and res["actions_change_video"] and res["max_abs_diff_with_and_without_video"] < TOL
                    and res["sampling_repeatable"] and res["lm_unchanged"])
    return res


def check_insulation(lm):
    m = build(lm)
    V.enable_checkpointing(m)
    m.expert.checkpoint = True
    m.train()
    wake(m)
    for q in m.parameters():
        q.requires_grad_(True)
    m.lm.word_table.requires_grad_(False)
    teacher = V.EmaTeacher(m)
    b = video_batch(lm)
    res = {}
    for which in ("video", "selfflow", "flow"):
        m.zero_grad(set_to_none=True)
        o = m.robot_loss(b, torch.Generator().manual_seed(1), video_gen=torch.Generator().manual_seed(9), teacher=teacher)
        o[which + "_sum"].backward()
        g = {}
        for name, ps in m.parts().items():
            gs = [q.grad for q in ps if q.grad is not None]
            g[name] = 0.0 if not gs else float(sum(x.abs().sum() for x in gs))
        res[which + "_only_grad_abs_sum"] = {k: round(v, 6) for k, v in g.items()}
        res[which + "_reaches_only_expert_and_video"] = (all(g[k] == 0 for k in g if k not in ("expert", "video"))
                                                         and g["expert"] > 0 and (g["video"] > 0 or which == "flow"))
    res["flow_never_reaches_video"] = res["flow_only_grad_abs_sum"]["video"] == 0
    res["teacher_has_no_grad"] = all(q.grad is None for q in teacher.parameters())
    res["pass_"] = (res["video_reaches_only_expert_and_video"] and res["selfflow_reaches_only_expert_and_video"]
                    and res["flow_reaches_only_expert_and_video"] and res["flow_never_reaches_video"]
                    and res["teacher_has_no_grad"])
    return res


def two_a(lm):
    rid = f"s2a-{lm}-forvideo"
    fresh(rid)
    run(["train.py", "--smoke", "--stage", "2a", "--lm", lm, "--run-id", rid, "--no-baseline"])
    return str(OUT / rid / "final.pt")


def check_weight_zero(lm, ck):
    plain, vid = f"s2b-{lm}-plain-ref", f"s2b-video-{lm}-w0"
    for r in (plain, vid):
        fresh(r)
    base = ["train.py", "--smoke", "--stage", "2b", "--lm", lm, "--init", ck]
    run(base + ["--run-id", plain])
    run(base + ["--run-id", vid, "--video", "--video-weight", "0"])
    a, b = metrics(plain), metrics(vid)
    keys = ("flow", "fast", "vit", "text")
    worst = max(abs(a[s][k] - b[s][k]) / max(abs(a[s][k]), 1e-9) for s in a for k in keys)
    wa = torch.load(OUT / plain / "final.pt", map_location="cpu", weights_only=False)["model"]
    wb = torch.load(OUT / vid / "final.pt", map_location="cpu", weights_only=False)["model"]
    wdiff = max(float((wa[k] - wb[k]).abs().max()) for k in wa)
    exact = all(a[s][k] == b[s][k] for s in a for k in keys)
    return dict(steps=len(a), worst_relative_loss_diff=worst, all_logged_digits_equal=exact, max_weight_diff=wdiff,
                video_logged=all("video" in b[s] for s in b), pass_=worst < TOL and wdiff < 1e-5 and set(a) == set(b))


def check_resume(lm, ck):
    straight, broken = f"s2b-video-{lm}-straight", f"s2b-video-{lm}-resumed"
    for r in (straight, broken):
        fresh(r)
    base = ["train.py", "--smoke", "--stage", "2b", "--video", "--lm", lm, "--steps", 8, "--init", ck]
    run(base + ["--run-id", straight])
    out1 = run(base + ["--run-id", broken, "--stop-at", 4])
    out2 = run(base + ["--run-id", broken])
    a, b = metrics(straight), metrics(broken)
    same = all(a[s] == b[s] for s in range(1, 9))
    return dict(straight={s: a[s] for s in (5, 8)}, resumed={s: b[s] for s in (5, 8)}, stopped="stopping at step 4" in out1,
                resumed_msg="resumed from step 4" in out2, pass_=same and "selfflow" in a[8] and "video" in a[8])


def check_overfit(lm, steps=150):
    rid = f"s2b-video-{lm}-overfit"
    fresh(rid)
    run(["train.py", "--smoke", "--stage", "2b", "--video", "--lm", lm, "--run-id", rid, "--overfit", "4", "--steps", steps,
         "--lr-new", "1e-3", "--lr-lm", "1e-3", "--lr-vision", "1e-4", "--init", "none"])
    m = metrics(rid)
    keys = sorted(k for k in m[steps] if k in ("flow", "fast", "video", "selfflow", "vit"))
    have = [s for s in sorted(m) if all(k in m[s] for k in keys)]
    first = {k: sum(m[s][k] for s in have[:5]) / 5 for k in keys}
    last = {k: sum(m[s][k] for s in have[-5:]) / 5 for k in keys}
    return dict(first5=first, last5=last, fall={k: round(1 - last[k] / first[k], 3) for k in keys},
                pass_=all(last[k] < first[k] for k in ("flow", "video")))


def check_debug(lm, ck):
    src, rid = f"s2b-{lm}-plain-ref", f"s2b-video-{lm}-debug"
    fresh(rid)
    two_b = OUT / src / "final.pt"
    out = run(["train.py", "--smoke", "--stage", "2b", "--lm", lm, "--run-id", rid, "--video-debug-from", two_b,
               "--steps", 1, "--stop-at", 1])
    got = torch.load(OUT / rid / "ckpt" / "latest.pt", map_location="cpu", weights_only=False)
    ref = torch.load(two_b, map_location="cpu", weights_only=False)["model"]
    # After one step the LM and the vision encoder are still fixed in --smoke (they start at steps 2 and 3).
    fixed = all(torch.equal(ref[k], got["model"][k]) for k in ref if k.startswith(("lm.", "vision.")))
    return dict(starts_from=got["starts_from"], lm_and_vision_from_2b=fixed,
                has_video_parts=any(k.startswith("video.") for k in got["model"]),
                pass_=fixed and "debug run" in got["starts_from"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lm", choices=list(V.LMS), action="append", help="default: qwen3 (we train Qwen3 only)")
    args = ap.parse_args()
    lms = args.lm or ["qwen3"]
    import smoke_data
    smoke_data.make_root(DATA)
    t0 = time.time()
    report = {}
    for lm in lms:
        r = report[lm] = {}
        for name, fn in (("same_start", lambda: check_same_start(lm)), ("zero_init", lambda: check_zero_init(lm)),
                         ("mask_and_dropping", lambda: check_mask_and_dropping(lm)),
                         ("mask_and_dropping_action_adarms", lambda: check_mask_and_dropping(lm, True)),
                         ("insulation", lambda: check_insulation(lm))):
            r[name] = fn()
            print(lm, name + ":", json.dumps(r[name]), flush=True)
        ck = two_a(lm)
        for name, fn in (("weight_zero", lambda: check_weight_zero(lm, ck)), ("resume", lambda: check_resume(lm, ck)),
                         ("overfit", lambda: check_overfit(lm)), ("debug", lambda: check_debug(lm, ck))):
            r[name] = fn()
            print(lm, name + ":", json.dumps(r[name]), flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    ok = all(c["pass_"] for lm in lms for c in report[lm].values())
    report["pass"] = ok
    (OUT / "smoke_test_video.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{'PASS' if ok else 'FAIL'} in {report['seconds']} s; wrote {OUT / 'smoke_test_video.json'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
