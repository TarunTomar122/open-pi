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
"""Memory per GPU and FLOPs per sample of a stage-2b run on several GPUs (multigpu.py), from the
model's real sizes (a build on the meta device: no download, no GPU) and token counts.

  uv run stages/02-base-vla/estimate_memory.py                            # run v2: 4B, 8 GPUs, micro-batch 32
  uv run stages/02-base-vla/estimate_memory.py --micro-batch 16 --no-checkpointing
  uv run stages/02-base-vla/estimate_memory.py --expert-width 1024 --expert-mlp 3072 --action-negatives 0   # before 24 Dec
  uv run stages/02-base-vla/estimate_memory.py --wrist-share 0.57 --two-wrist-share 0.27   # run v2's wrist cameras (V2.md, section 5e)
  uv run stages/02-base-vla/train.py --stage 2b --recipe v2 --lm qwen3-4b --gpus 8 --dry-run-memory

An estimate, not a measurement: the 8 x H100 pilot (V2.md) measures both. What it counts:
  weights     float32 masters, gradients and Adam's two moments of the sharded parts, 1/N each; the
              replicated small parts whole; the word table whole (float32, no gradient); the self-flow
              teacher and the slow value copy (float32, sharded); the gathered bfloat16 weights (all of
              the model at the end of the forward pass when units stay gathered, the default; two units
              with --reshard-after-forward).
  activations per robot micro-batch: with recomputation (the default) each LM, SigLIP and expert layer
              keeps its float32 input, plus one layer's working set while it is recomputed; the LM's
              captured keys and values for the action and value experts (bfloat16). Without it each layer
              keeps about 16 H + 6 I bytes per token (H width, I MLP width). The image-text micro-batch
              is counted the same way; the larger of the two is the peak (they never coexist).
  FLOPs       8 N T for a part trained with recomputation (6 N T without), 2 N T for a pass without a
              graph, plus attention's 4 T^2 H per layer and pass.
  wrist camera (--wrist-share s, V2.md section 5e): a share s of robot samples carries the wrist block
              (its n_image tokens and 6 text tokens) in the LM, the value prefix and the vision encoder's one
              call. s = 1 is the padded worst case: a micro-batch pads every row to its longest, so one
              wrist sample makes every row as long as its own in the LM. --two-wrist-share t: of all robot samples, the
              share with a left and a right view (a two-arm robot), a second block of the same size; t is part of s.
              --worst-pad: the LM's captured keys and values at the length of a row with every block (they are padded
              even when --pack runs the LM on real tokens only).
  video encoder (--video-all 1, run v2): the frozen Wan VAE whole on every GPU in float16; its working
              memory per chunk of frames, which lives before each forward pass and so within the
              activations' room; its forward FLOPs for 3 frames of each encoded sample.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402

GB = 1e9
H100_BF16 = 989e12          # dense bfloat16 peak of an H100 SXM, FLOP/s
# The frozen Wan 2.1 VAE that encodes the video targets of every robot but Bridge in the step (V2.md,
# section 5c; video_encoder.py): its numbers (encoder and decoder; diffusers' encode path counts the
# decoder's layers, so both stay loaded), FLOPs per 256 x 256 frame on P8's 2D path (torch's FLOP
# counter on the CPU; data.md's 153), and working memory per frame in float16 (half the float32 peak
# measured on the CPU, an upper bound).
WAN_PARAMS, WAN_FLOP_PER_FRAME, WAN_GB_PER_FRAME = 126_892_531, 152.5e9, 0.42
# Share of robot samples whose targets are encoded: every source but Bridge (30% of the mix x 0.88
# after the failure sources), less the 15% wrong-instruction negatives, which carry no video.
VIDEO_ENCODE_SHARE = (1 - 0.30 * 0.88) * 0.85
# Two wrist views on one H100 (26 December, the whole 4B, micro-batch 32, forward and backward; V2.md, section 5e). The formulas
# below give only about 2.5 GiB of it: they leave out most of the padding of the captured keys and values.
TWO_WRIST_NOTE = ("WARNING two wrist views: this peak is too low. Measured on one H100 at micro-batch 32, the second views add 6.1 GiB to an "
                  "average step and 7.6 to the heaviest (about 8 and 10 with --lm-checkpoint-skip 4); the formulas here add about 2.5. Choose "
                  "the speed flags from the table in V2.md, section 5e, not from this number")
WRIST_TEXT_TOKENS = 6        # "Wrist camera:" (4 Qwen3 tokens; "Left wrist camera:" and "Right wrist camera:" too), its start and end markers


def sizes(vla, teacher_video=True):
    """Parameter counts by how multigpu.py places them, and the shapes the activation estimate needs."""
    import multigpu as MG
    table = vla.lm.word_table
    sharded_parts = MG.parts_of(vla)
    sh_ids = {id(p) for part, _ in sharded_parts for p in part.parameters() if p is not table}
    n = lambda ps: sum(p.numel() for p in ps)
    params = list(vla.parameters())
    out = dict(sharded=n(p for p in params if id(p) in sh_ids), table=table.numel(),
               replicated=n(p for p in params if id(p) not in sh_ids and p is not table))
    units = [m for part, layers in sharded_parts for m in (layers or [part])]
    out["largest_unit"] = max(n(m.parameters()) for m in units)
    out["teacher"] = n(vla.expert.parameters()) + (n(vla.video.parameters()) if vla.video is not None and teacher_video else 0) \
        if vla.action_parts else 0
    out["value"] = n(vla.v2.value.parameters()) if vla.v2 is not None and vla.v2.value is not None else 0
    c, vc = vla.lm.hf.config, vla.vision.config
    out["shape"] = dict(L=c.num_hidden_layers, H=c.hidden_size, I=c.intermediate_size, kv=vla.lm.kv_heads * vla.lm.head_dim,
                        vocab=c.vocab_size, Lv=vc.num_hidden_layers, Hv=vc.hidden_size, Iv=vc.intermediate_size,
                        Le=len(vla.expert.layers) if vla.action_parts else 0,
                        He=vla.expert.width if vla.action_parts else 0,
                        Ie=vla.expert.layers[0].gate.out_features if vla.action_parts else 0,
                        lm=n(p for p in vla.lm.parameters() if p is not table), vision=n(vla.vision.parameters()),
                        expert=n(vla.expert.parameters()) if vla.action_parts else 0,
                        Hval=vla.v2.value.width if out["value"] else 0,
                        Ival=vla.v2.value.layers[0].gate.out_features if out["value"] else 0, value=out["value"])
    return out


def state_bytes(sz, gpus, reshard_after_forward=False, video=True, value=True, video_encoder=False):
    """Bytes per GPU of weights, gradients, Adam moments, frozen copies and gathered weights.
    video_encoder: the frozen Wan VAE, whole on every GPU in float16 (no gradient, no Adam state)."""
    s = sz["sharded"]
    d = dict(master=4 * s / gpus, grads=4 * s / gpus, adam=8 * s / gpus,
             replicated=16 * sz["replicated"], word_table=4 * sz["table"],
             teacher=4 * sz["teacher"] / gpus if video else 0.0, value_copy=4 * sz["value"] / gpus if value else 0.0,
             gathered_bf16=2 * (2 * sz["largest_unit"] if reshard_after_forward else s))
    if video_encoder:
        d["video_encoder"] = 2 * WAN_PARAMS
    return d


def layer_work(b, t, h, i):
    """Bytes one transformer layer keeps for its backward pass without recomputation (bfloat16 work,
    float32 residual): about 16 H + 6 I per token."""
    return b * t * (16 * h + 6 * i)


def activation_bytes(sh, b, t_lm, t_text, b_text, ckpt=True, t_exp=200, t_val=10, vision_tokens=256, neg=0.0, views=1.0,
                     lm_skip=0, ckpt_expert=True, t_kv=None):
    """neg: perturbed-action negatives per robot sample (--action-negatives), extra rows of the value expert.
    lm_skip, ckpt_expert: LM layers that keep their activations (--lm-checkpoint-skip), and whether the action expert's are recomputed.
    views: current frames per robot sample through the vision encoder (1 + the wrist shares). t_kv: the length the
    captured keys and values are padded to (default t_lm)."""
    L, H, I = sh["L"], sh["H"], sh["I"]

    def tower(b_, t_, layers, h, i, keep=0):
        if ckpt and keep < layers:
            return (layers - keep) * b_ * t_ * h * 4 + 2 * layer_work(b_, t_, h, i) + keep * layer_work(b_, t_, h, i)
        return layers * layer_work(b_, t_, h, i)

    robot = dict(lm=tower(b, t_lm, L, H, I, lm_skip), vision=tower(b * views, vision_tokens, sh["Lv"], sh["Hv"], sh["Iv"]),
                 lm_keys_values=2 * sh["Le"] * b * (t_kv or t_lm) * sh["kv"] * 2,
                 expert=tower(b, t_exp, sh["Le"], sh["He"], sh["Ie"], 0 if ckpt_expert else sh["Le"]) if sh["Le"] else 0,
                 value=tower(b * (1 + neg), t_val, sh["Le"], sh["Hval"], sh["Ival"]) if sh["Le"] and sh["Hval"] else 0,
                 word_logits=2 * min(2048, b * 300) * sh["vocab"] * 4)
    text = dict(lm=tower(b_text, t_text, L, H, I, lm_skip), vision=tower(b_text, vision_tokens, sh["Lv"], sh["Hv"], sh["Iv"]),
                word_logits=2 * 2048 * sh["vocab"] * 4)
    return robot, text


def flops_per_sample(sh, t_lm, t_text, t_value_prefix, past_frames, ckpt=True, video=True, value=True,
                     vision_tokens=256, t_exp=200, t_val=10, neg=0.0, views=1.0):
    k = 8 if ckpt else 6
    attn = lambda t, layers, h, passes: 4 * t * t * h * layers * passes
    p = 4 if ckpt else 3          # forward, backward (2), and the recomputation
    lm, vis, exp = sh["lm"], sh["vision"], sh["expert"]
    val = sh["value"] * (1 + neg) if value else 0.0     # the value expert's own size (512 wide, 16 heads), and its negatives
    robot = (k * lm * t_lm + attn(t_lm, sh["L"], sh["H"], p) + k * vis * vision_tokens * views
             + 2 * vis * vision_tokens * past_frames
             + (2 * lm * t_value_prefix if value else 0) + k * exp * (t_exp if video else 8)
             + (2 * 0.7 * exp * t_exp if video else 0) + (k * val * t_val + 2 * val * t_val if value else 0))
    text = k * lm * t_text + attn(t_text, sh["L"], sh["H"], p) + k * vis * vision_tokens
    return robot, text


def report(sz, a):
    sh = sz["shape"]
    hist = a.history * a.history_tokens
    img = sz.get("n_image", 256)
    if a.two_wrist_share > a.wrist_share:
        raise SystemExit("--two-wrist-share is part of --wrist-share: it cannot be larger")
    n_wrist = a.wrist_share + a.two_wrist_share            # wrist views per sample, on average
    wrist = n_wrist * (img + WRIST_TEXT_TOKENS)            # and their blocks' tokens
    t_lm = 2 + img + hist + a.prompt + 1 + (1 if a.value else 0) + a.reasoning * a.reasoning_share + a.fast + wrist
    t_text = a.text_tokens or (2 + img + 200)
    t_vp = 2 + img + hist + a.prompt + 1 + 45 + wrist  # the value prefix: images, prompt, state, input memory
    venc = a.video and a.video_all
    st = state_bytes(sz, a.gpus, a.reshard_after_forward, a.video, a.value, video_encoder=venc)
    full = t_lm - wrist - a.reasoning * a.reasoning_share + a.reasoning + (2 if a.two_wrist_share else 1 if a.wrist_share else 0) * (img + WRIST_TEXT_TOKENS)
    robot, text = activation_bytes(sh, a.micro_batch, t_lm, t_text, a.text_micro_batch or a.micro_batch,
                                   not a.no_checkpointing, t_exp=200 if a.video else 8, neg=a.action_negatives,
                                   views=1 + n_wrist, lm_skip=a.lm_checkpoint_skip, ckpt_expert=not a.no_expert_checkpointing,
                                   t_kv=full if a.worst_pad else None)
    fr, ft = flops_per_sample(sh, t_lm, t_text, t_vp, min(a.history, 4.0), not a.no_checkpointing, a.video, a.value,
                              neg=a.action_negatives, views=1 + n_wrist)
    # the encoder: the current frame and 2 targets per encoded sample, a forward pass only; its working
    # set lives before each forward pass, when the activations are freed, so it counts against them
    enc_flop = 3 * WAN_FLOP_PER_FRAME * VIDEO_ENCODE_SHARE if venc else 0.0
    enc_work = a.video_encode_chunk * WAN_GB_PER_FRAME * GB if venc else 0.0
    fr += enc_flop
    peak = sum(st.values()) + max(sum(robot.values()), sum(text.values()), enc_work) + a.overhead * GB
    print(f"== {a.lm}, {a.gpus} GPUs, micro-batch {a.micro_batch} (robot) / {a.text_micro_batch or a.micro_batch} "
          f"(image-text), recomputation {'off' if a.no_checkpointing else 'on'}, gathered weights kept "
          f"{'per unit' if a.reshard_after_forward else 'through the backward pass'}")
    print(f"parameters: sharded {sz['sharded'] / 1e9:.3f}B, replicated {sz['replicated'] / 1e6:.1f}M, word table "
          f"{sz['table'] / 1e6:.1f}M, self-flow teacher {sz['teacher'] / 1e6:.1f}M, value copy {sz['value'] / 1e6:.1f}M")
    print(f"action expert: {sh['Le']} x {sh['He']} wide, MLP {sh['Ie']}, {sh['expert'] / 1e6:.1f}M; value expert "
          f"{sh['Hval']} wide, MLP {sh['Ival']}, {sh['value'] / 1e6:.1f}M")
    print(f"tokens per robot sample in the LM: {t_lm:.0f} ({img} + {hist} image, {a.prompt} prompt, "
          f"{a.reasoning * a.reasoning_share:.0f} reasoning, {a.fast} FAST"
          + (f", {wrist:.0f} wrist at share {a.wrist_share:g}, {a.two_wrist_share:g} with two" if a.wrist_share else "") + f"); image-text: {t_text}")
    print("per GPU, GB:")
    for k, v in st.items():
        print(f"  {k:<16} {v / GB:7.2f}")
    print(f"  {'robot activ.':<16} {sum(robot.values()) / GB:7.2f}  (" + ", ".join(f"{k} {v / GB:.2f}" for k, v in robot.items()) + ")")
    print(f"  {'text activ.':<16} {sum(text.values()) / GB:7.2f}  (" + ", ".join(f"{k} {v / GB:.2f}" for k, v in text.items()) + ")")
    if venc:
        print(f"  {'encoder work':<16} {enc_work / GB:7.2f}  (chunks of {a.video_encode_chunk} frames, before each "
              f"forward pass: within the activations' room, not added)")
    print(f"  {'other':<16} {a.overhead:7.2f}  (CUDA context, allocator slack, communication buffers)")
    print(f"  {'peak':<16} {peak / GB:7.2f}  of 80")
    if a.two_wrist_share:
        print(TWO_WRIST_NOTE)
    step = a.batch * (fr + ft / a.text_every)
    sec = step / (a.gpus * a.peak_tflops * 1e12 * a.mfu)
    print(f"FLOPs: robot sample {fr / 1e12:.1f} TFLOP (the video encoder {enc_flop / 1e12:.2f} of it), image-text sample "
          f"{ft / 1e12:.1f} TFLOP; step of {a.batch} + {a.batch // a.text_every}: {step / 1e15:.2f} PFLOP")
    print(f"at {a.mfu:.0%} of {a.peak_tflops:.0f} TFLOP/s per GPU: {sec:.2f} s per step, {a.batch / sec:.0f} robot samples/s "
          f"(and as many image-text samples), {a.batch / sec * 3600 * 24 / 1e6:.2f}M robot samples a day")
    return dict(peak_gb=peak / GB, robot_activ_gb=sum(robot.values()) / GB, t_lm=t_lm, state_gb=sum(st.values()) / GB, robot_tflop=fr / 1e12, text_tflop=ft / 1e12, step_s=sec, robot_per_s=a.batch / sec,
                encoder_tflop=enc_flop / 1e12, encoder_work_gb=enc_work / GB)


def build_meta(a):
    import v2 as W
    v2 = W.settings_from_args(dict(history=a.history, history_tokens=a.history_tokens, reasoning=a.reasoning > 0,
                                   value=a.value, quality=a.value, act_dim=32)) if a.v2 else None
    vla = V.build(a.lm, "2b", meta=True, video=V.video_settings(dict(video=a.video)), v2=v2, projector=a.projector,
                  expert=dict(width=a.expert_width, mlp=a.expert_mlp))
    return vla


def dry_run(a):
    """train.py --dry-run-memory: the run's own model on the meta device, its weights, gradients and
    Adam moments per GPU (activations are estimate_memory.py's)."""
    vla = V.build_from_args(vars(a), meta=True)
    sz = sizes(vla, teacher_video=a.video)
    gpus = max(1, a.gpus)
    st = state_bytes(sz, gpus, a.reshard_after_forward, bool(a.video and a.self_flow_weight > 0), bool(a.value),
                     video_encoder=bool(a.video and getattr(a, "video_all", 0) and getattr(a, "v2_data", "bridge") != "bridge"))
    print(f"== {a.lm} stage {a.stage}, {gpus} GPU(s), the model on the meta device")
    print(f"parameters: total {V.count_parts(vla)['total'] / 1e9:.3f}B; sharded {sz['sharded'] / 1e9:.3f}B, replicated "
          f"{sz['replicated'] / 1e6:.1f}M, word table {sz['table'] / 1e6:.1f}M; largest unit {sz['largest_unit'] / 1e6:.1f}M")
    for k, v in st.items():
        print(f"  {k:<16} {v / GB:7.2f} GB per GPU")
    print(f"  {'total':<16} {sum(st.values()) / GB:7.2f} GB per GPU before activations "
          f"(estimate_memory.py --micro-batch {a.micro_batch} adds them)")
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lm", default="qwen3-4b", choices=list(V.LMS))
    ap.add_argument("--projector", default=None, choices=list(V.PROJECTOR_TOKENS))
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256, help="robot samples per step (and image-text, with --text-every 1)")
    ap.add_argument("--text-every", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=32, help="robot samples per GPU and pass")
    ap.add_argument("--text-micro-batch", type=int, default=0, help="default --micro-batch")
    ap.add_argument("--history", type=int, default=5)
    ap.add_argument("--history-tokens", type=int, default=16)
    ap.add_argument("--prompt", type=int, default=40, help="prompt tokens")
    ap.add_argument("--fast", type=int, default=45, help="FAST tokens (30 to 60)")
    ap.add_argument("--reasoning", type=int, default=300, help="reasoning tokens of a labelled sample (0 = off)")
    ap.add_argument("--reasoning-share", type=float, default=1.0, help="share of robot samples with reasoning text")
    ap.add_argument("--text-tokens", type=int, default=0, help="tokens of an image-text sample (default image + 202)")
    ap.add_argument("--no-video", dest="video", action="store_false")
    ap.add_argument("--video-all", type=int, default=1, help="1: the Wan VAE encodes every robot but Bridge in the step")
    ap.add_argument("--video-encode-chunk", type=int, default=8, help="frames per encoder call")
    ap.add_argument("--no-value", dest="value", action="store_false")
    ap.add_argument("--expert-width", type=int, default=V.V2_EXPERT["expert_width"], help="the action expert's width (v2: 1,280)")
    ap.add_argument("--expert-mlp", type=int, default=V.V2_EXPERT["expert_mlp"], help="its MLP width (v2: 3,840)")
    ap.add_argument("--action-negatives", type=float, default=0.25,
                    help="perturbed-action negatives per value sample (v2: 0.25), extra value-expert rows")
    ap.add_argument("--wrist-share", type=float, default=0.0,
                    help="share of robot samples with a wrist view (V2.md, section 5e; 1 = the padded worst case)")
    ap.add_argument("--two-wrist-share", type=float, default=0.0,
                    help="share of robot samples with a left and a right wrist view, counted in --wrist-share too")
    ap.add_argument("--worst-pad", action="store_true", help="the captured keys and values padded to a row with every block")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--lm-checkpoint-skip", type=int, default=0, help="LM layers that keep their activations (train.py's flag)")
    ap.add_argument("--no-expert-checkpointing", action="store_true", help="the action expert keeps its activations (train.py's flag)")
    ap.add_argument("--reshard-after-forward", action="store_true")
    ap.add_argument("--mfu", type=float, default=0.4, help="share of the GPU's peak the run reaches")
    ap.add_argument("--peak-tflops", type=float, default=H100_BF16 / 1e12)
    ap.add_argument("--overhead", type=float, default=4.0, help="GB per GPU for the CUDA context and allocator slack")
    a = ap.parse_args(argv)
    a.v2 = True
    vla = build_meta(a)
    sz = sizes(vla, teacher_video=a.video)
    sz["n_image"] = vla.n_image
    return report(sz, a)


if __name__ == "__main__":
    main()
