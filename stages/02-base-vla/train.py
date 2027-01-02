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
#   "diffusers==0.39.0",
#   "accelerate==1.14.0",
# ]
#
# # On Linux, take torch and torchvision from the PyTorch CUDA 12.6 index. The plain PyPI wheels
# # of this torch version are built for CUDA 13, which needs a newer NVIDIA driver than many
# # shared machines have. On a Mac the plain PyPI wheels are used. scipy is for the FAST tokenizer.
# # diffusers is for run v2's video encoder (video_encoder.py, the Wan 2.1 VAE as P8 runs it): P8
# # pins 0.43.0, whose huggingface_hub cannot sit beside transformers 4.57; 0.39.0 can, and gives
# # the same latents bit for bit (test_video_encoder.py; V2.md, section 5c). It adds packages only.
# # accelerate: diffusers and transformers load weights with less memory with it, and warn without it
# # (the 4B rehearsal, 27 December). It adds itself and psutil. The Modal images are made from this list.
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Train the stage-2 base model: stage 2a (connect: image-text only, vision encoder fixed) or
stage 2b (the joint run: robot data and image-text together). docs/architecture.md, sections 6.3
and 6.4; docs/decisions.md, section 8 (stage 2 follows pi-1's joint recipe).

Run from the repo root. We train Qwen3 (--lm qwen3, Qwen3-1.7B-Base, the default and v1's model;
--lm qwen3-4b, Qwen3-4B-Base with a 256-token current frame, run v2's model); --lm granite still
builds the Granite model, which we no longer train.
  uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --fetch       # download the pinned weights, then stop
  uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --run-id s2a-qwen3-1
  uv run stages/02-base-vla/gate.py --ckpt outputs/stage2/s2a-qwen3-1/final.pt --run-id s2a-qwen3-1
  uv run stages/02-base-vla/train.py --stage 2b --lm qwen3 --run-id s2b-qwen3-1 \\
      --init outputs/stage2/s2a-qwen3-1/final.pt
  uv run stages/02-base-vla/fast_codes.py build                         # once, before 2b: the FAST codes of every chunk
  uv run stages/02-base-vla/train.py --stage 2a --lm qwen3 --smoke      # a laptop test, a minute or so

Stage 2a ("connect"), 2,000 steps. Image-text examples only, drawn with the 2a mix of
imagetext_loader.MIXES (Bridge grounding 40%, VQA 12%, captions 48%), next-token loss on the
answers at weight 1. The vision encoder stays fixed for all of 2a. Steps 0 to 399: only the
projector trains (a 50-step warm-up to 3e-4). At step 400 the script scores the gate on the
projector-only model and writes gate-baseline.json (and the weights, baseline.pt); then the LM
layers join, their rate rising over 200 steps to 2e-5 while the projector's comes down to 1e-4.
Over the last 15% every rate cools down to a tenth (--decay-frac, --decay-to; run v2's 2b: the last 12%, to 0.02 times). The word table
never trains.
Stage 2b, the joint run. Starts from a stage-2a checkpoint and adds the state token, the FAST
parts, the action expert and the ViT action head. Every step: a robot batch, loss CE_FAST +
L_flow + 0.25 x the ViT head's l1 loss (--vit-action-loss-weight; 0 turns it off), and an
image-text batch drawn with the 2b mix (Bridge grounding 60%, small spatial sets 15%, VQA 13%,
captions 12%) whose answer loss is added at weight 0.1 (0.3 with --high-text-weight;
--text-every 2 for the old every-other-step mode). The new parts and the projector train at 1e-4
from step 0. The vision encoder and the LM are fixed for 200 steps, then their rates rise over 300
steps to 5e-6 and 1e-5 (full rates from step 500). Since the 21 Dec research round 2b also has, by
default: two gradient clips at --clip (--clip-mode split: the backbone, and the action expert with
the video parts; joint = one clip); a float32 EMA of the weights for evaluation (--eval-ema 0.999, in run v2 0.9998,
every --eval-ema-every 10 steps, on the CPU), kept in checkpoints and written into final.pt as
"ema"; the ViT head's query conditioned on the instruction's cached SigLIP 2 text embedding
(--vit-head-text, a null vector without one and for --vit-text-dropout 10% of training frames);
a training crop of 80-100% of the area at shape ratio 0.9-1.1 (--crop-scale, --crop-ratio); and a
check every --grad-diag-every 100 steps of the gradient reaching the vision encoder from the
FAST, ViT-head and image-text losses (a [grad N] line; it does not change training). Validation
adds open-pi-zero's action accuracy, the share of clipped predictions and the ViT head's l1
against the average action.
Stage 2b with --video (stage 3 of the plan; pi-1, section 3.3; docs/decisions.md, section 9). The
same run as plain 2b, from the same 2a checkpoint, with the same seed, data order and steps, plus
video prediction in the action expert: in the same pass it also predicts the Wan 2.1 latents of
frames t+5 and t+10 (the P8 cache) by flow matching, video tokens see the action tokens and never
the other way round, and the loss gains --video-weight (0.1) x (L_video + --self-flow-weight (0.8)
x the self-flow term). Robot samples whose episode is not in the cache train exactly as in plain
2b and carry no video loss. Only the action expert and the video parts receive the video gradient
(knowledge insulation), so the vision encoder and the LM train as in plain 2b. --video combines
with the other 2b flags. --video-debug-from <a 2b checkpoint> instead starts every non-video
part from a finished 2b run: a short check of the video loss (a few hundred steps), not the
comparison run.
  uv run stages/02-base-vla/train.py --stage 2b --video --lm qwen3 --run-id s2b-video-qwen3-1 \\
      --init outputs/stage2/s2a-qwen3-1/final.pt
--recipe old brings back the schedule of 20 December 2026 (2a: two passes over all records, the
vision encoder joining at step 500 at 1e-5; 2b: image-text every other step with the old mix, the
vision encoder ramping with the LM, no ViT head loss, one clip, no evaluation EMA, the old crop).
--recipe v2 (run v2; docs/decisions.md, sections 10 to 14; V2.md): stage 2b from the same stage-2a
checkpoint with every v2 piece on from step 0, as pi-1 trains them: video (as --video), visual
memory (--history 5 past frames 1 s apart, --history-tokens 16 each), reasoning in the P13 format
with about half the text dropped (--reasoning, text loss at --reason-weight 0.8), the value expert
with a distributional TD loss (--value, weight 1) and the quality token (--quality, from step
--quality-start), and actions and state padded to --act-dim 32 for several robots. The robot
samples come from --v2-data: "bridge" (Bridge alone, until the v2 loader is ready) or the v2
loader's <module>:<function>. Everything else is pi1's 2b (schedule, the two clips with the value
expert in the action expert's, the evaluation EMA over every trained weight, the ViT head reading
the instruction, the crop). Each v2 flag also works on its own with --recipe pi1; with every one of
them off, a run is v1 exactly. --wrist 1 adds the wrist cameras' current frames where the v2 loader
has them (a "Wrist camera:" block, or a "Left wrist camera:" and a "Right wrist camera:" one for a
two-arm robot; --wrist-dropout 0.15 under the recipe; V2.md, section 5e);
it stays 0 by default, also under --recipe v2, until the wrist sidecars are packed.
  uv run stages/02-base-vla/train.py --stage 2b --recipe v2 --lm qwen3 --run-id v2-qwen3-1 \\
      --init outputs/stage2/s2a-qwen3-1/final.pt --v2-data <module>:<function>
Stage 5 (practice in the simulator; stage5.py, V2.md section 5m; off unless asked for). --init-weights <file> starts a new run
from every weight of another stage-2b run, at step 0 with a fresh optimiser; --practice-root mixes packed practice steps into
the robot draws, beside Bridge or the whole v2 loader; --no-video-data trains no video (only what turns the current
frame's latent into an input of the actions goes on training); --turn-share sets
Bridge's share of episodes with a large wrist turn. tools/sim_practice/stage5_driver.py has the settings of a round. Such a run is
marked sim_data and never published, and so is one with so101_sim in its mix.
Both: AdamW (0.9, 0.95), weight decay 0 (0.01 on the weight matrices in run v2's 2b), gradient clipping at 1.0, float32 weights with bfloat16
autocast, activations recomputed in the LM and the vision encoder. Losses are averaged over the
answer tokens, FAST tokens and valid chunk steps of the whole batch, so splitting a batch into
micro-batches does not change them; each step's image-text examples are sorted by length before
they are cut into micro-batches (--no-length-groups turns this off).

What it writes (as stage 1 does):
  <out>/ckpt/latest.pt   weights, optimiser, step, random state. Every --ckpt-every-min minutes,
                         at the end, and when the job is told to stop. The same command resumes.
                         About 36 to 40 GB at full size. On several GPUs <out>/ckpt/sharded/ instead.
  <out>/ckpt/step.json   the step of that checkpoint, written after every save
  <out>/final.pt         the weights alone and the settings, at the end (stage 2b starts from it),
                         and final-step<N>.pt, a second name for the same file that a later
                         continuation (a larger --steps, --allow-more-steps) does not replace. With --eval-ema also
                         "ema" (parameter name -> float32 tensor) and "ema_info"; sim_server.py
                         --ema serves those weights
  <out>/weights/step<N>.pt  run v2: the weights and the evaluation EMA every --weights-every steps, in
                         bfloat16, never deleted; the same layout as final.pt
  <out>/val-index.json   run v2: the fixed validation frames and their hash (fixed_val.py)
  <out>/results.json
  <page-out>/runs/<run id>/  the run page (tools/RUN_FORMAT.md) through tools/run_logger.py
A run that has finished exits at once when started again, unless --steps asks for more steps (with --allow-more-steps);
then it continues from its last checkpoint with the learning rate where it was.

Stage 2b also runs a swap check at each validation (--swap-check, 128 frames; 0 turns it off): the
same validation frames sampled with the same noise as recorded, with another frame's instruction
and with another episode's picture. If the chunk barely moves when the instruction or the picture
changes, the model ignores it (val_detail: instr_swap_mae, image_swap_mae and their first-action
and against-the-truth forms). It does not touch training or its random streams.

--smoke builds small random models of the same classes and a made-up data root (smoke_data.py)
and trains a few steps on the CPU, for tests on a laptop. smoke_test.py runs the checks.

Several GPUs of one machine (run v2 at 4B on 8 H100; multigpu.py; V2.md, section 6b): --gpus N
starts one process per GPU through torch.distributed.run, or start it under torchrun yourself.
The model is sharded layer by layer with FSDP2; --batch and --text-batch stay the whole step's and
--micro-batch is per GPU; each GPU takes its slice of every step's draws, so a step is the one-GPU
step on the same draws (each GPU draws its own flow noise). Validation and the gate run on GPU 0.
Checkpoints go to <out>/ckpt/sharded/ (one file per GPU; a resume needs the same number); final.pt
is gathered whole, as from one GPU. --dry-run-memory prints the weights, gradients and Adam moments
per GPU without building anything real (estimate_memory.py adds the activations).
  uv run stages/02-base-vla/train.py --stage 2b --recipe v2 --lm qwen3-4b --gpus 8 --micro-batch 32 \\
      --run-id v2-qwen3-4b-1 --init outputs/stage2/s2a-qwen3-4b-1/final.pt --v2-data <module>:<function>
  uv run stages/02-base-vla/test_multigpu.py          # two processes on the CPU against one
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
import shutil
import signal
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402  (puts the stage-0 and stage-1 folders on the path)
import fast_tokens as FT  # noqa: E402
import gate as G  # noqa: E402
import fast_codes as FC  # noqa: E402
import multigpu as MG  # noqa: E402
from batches import (DeviceFeed, Numbered, RankBalance, RankSlice, ResumableWeighted, RobotSamples, Share, SortBuckets, TextSamples, collate,  # noqa: E402
                     make_prompter, regroup_by_length, require_text_table, robot_example, to_device)
from common import Paths, n_cpus  # noqa: E402
from imagetext_loader import D7_GLOB, MIXES, ImageTextRecords, mix_counts, mix_weights, pool_sets  # noqa: E402
from loader import BridgeFrames  # noqa: E402
import data_quality as DQ  # noqa: E402
import flow_parts as FP  # noqa: E402
import frontier as FR  # noqa: E402
import jepa_future as JF  # noqa: E402
import so100_aug as SA  # noqa: E402

sys.path.insert(0, str(V.REPO / "tools"))
from run_logger import RunLogger  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _stage1_train():
    """The stage-1 training script, for its helpers (sampler, checkpoints, pictures, devices)."""
    path = V.REPO / "stages" / "01-noise-into-motion" / "policy" / "train.py"
    spec = importlib.util.spec_from_file_location("s1_train", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S1T = _stage1_train()
ResumableOrder, save_checkpoint, trim_metrics = S1T.ResumableOrder, S1T.save_checkpoint, S1T.trim_metrics
draw_example, fixed_subset, short_val, DIMS = S1T.draw_example, S1T.fixed_subset, S1T._short, S1T.DIMS

# Per recipe and stage: docs/architecture.md, section 6.4, and docs/decisions.md, section 8.
# freeze_steps / ramp_steps: the LM; vision_freeze_steps / vision_ramp_steps: the vision encoder
# (-1 = it never trains). steps 0 = --passes over the training records.
# The settings added for 2b on 21 Dec (clip_mode, eval_ema, vit_head_text, the crop) leave 2a as it
# was: 2a has no action expert, so its one clip covers the same parameters either way; no EMA, no
# ViT head, no robot frames. The old recipe keeps the joint clip and the old crop.
NEW_2A = dict(clip_mode="split", eval_ema=0.0, vit_head_text=False, crop_scale=(0.8, 1.0), crop_ratio=(0.9, 1.1))
NEW_OLD = dict(clip_mode="joint", eval_ema=0.0, vit_head_text=False, crop_scale=(0.9, 1.0), crop_ratio=(0.95, 1.05))
DEFAULTS = {
    "pi1": {
        # 2a (21 Dec research round): the projector warms up over 50 steps to 3e-4 while it trains
        # alone, comes down to 1e-4 over the LM's ramp, and every rate cools down over the last 15%.
        "2a": dict(steps=2000, lr_new=1e-4, lr_lm=2e-5, lr_vision=0.0, freeze_steps=400, ramp_steps=200,
                   vision_freeze_steps=-1, vision_ramp_steps=0, text_weight=1.0, text_every=1, mix="2a",
                   vit_action_loss_weight=0.0, lr_new_pre=3e-4, new_warmup=50, decay_frac=0.15, decay_to=0.1,
                   **NEW_2A),
        # 2b (21 Dec, second research round): the LM and the vision encoder are fixed for 200 steps
        # and reach their full rates at step 500; two gradient clips (backbone, action expert); an
        # EMA of the weights for evaluation; the ViT head reads the instruction; wider crops.
        "2b": dict(steps=5000, lr_new=1e-4, lr_lm=1e-5, lr_vision=5e-6, freeze_steps=200, ramp_steps=300,
                   vision_freeze_steps=200, vision_ramp_steps=300, text_weight=0.1, text_every=1, mix="2b",
                   vit_action_loss_weight=0.25, lr_new_pre=0.0, new_warmup=0, decay_frac=0.0, decay_to=0.1,
                   clip_mode="split", eval_ema=0.999, vit_head_text=True, crop_scale=(0.8, 1.0), crop_ratio=(0.9, 1.1)),
    },
    "old": {      # the schedule of 20 December 2026
        "2a": dict(steps=0, lr_new=1e-4, lr_lm=2e-5, lr_vision=1e-5, freeze_steps=500, ramp_steps=0,
                   vision_freeze_steps=500, vision_ramp_steps=0, text_weight=1.0, text_every=1, mix="2a-old",
                   vit_action_loss_weight=0.0, lr_new_pre=0.0, new_warmup=0, decay_frac=0.0, decay_to=0.1, **NEW_OLD),
        "2b": dict(steps=5000, lr_new=1e-4, lr_lm=1e-5, lr_vision=0.05 * 1e-4, freeze_steps=1000, ramp_steps=2000,
                   vision_freeze_steps=1000, vision_ramp_steps=2000, text_weight=0.1, text_every=2, mix="2b-old",
                   vit_action_loss_weight=0.0, lr_new_pre=0.0, new_warmup=0, decay_frac=0.0, decay_to=0.1, **NEW_OLD),
    },
}
# Run v2: 2a as pi1 (v2 starts from the same 2a checkpoint); 2b is pi1's 2b (its schedule, the two
# clips, the evaluation EMA, the instruction-conditioned ViT head, the crop) with every v2 piece on.
# The last 12% of the steps are a cool-down (24 Dec): the rates fall to 0.02 times theirs (a tenth until 28 Dec) while the robot draws keep
# the same shares per robot with fewer failures and more reasoning and wrist views (V2.md, section 5e).
# One image-text example for every 4 robot samples (--text-ratio 0.25: a batch on every 4th step) from the mix with the large
# spatial set and EO-Data's grounding, so that no image-text set is seen more than 22 times in the 750,000-step run (V2.md, section 2).
# Its loss weighs V2_TEXT_WEIGHT on those steps, so its pull over the run is v1's (0.1 on every step). From 26 to 28 Dec it was 0.6 on
# every 8th step. The box check of 27 Dec chose every 4th, at 0.3 (Bridge boxes 63.7 against 39.8 for 0.3 on every 8th after 4,000
# steps, the robot losses alike); the 4B's rehearsal passed its box floor only narrowly, so 0.4 (V2.md, section 5k). The flow loss takes four noise draws of each action chunk, their times
# spread evenly (--flow-draws 4 --tau-strata 1, the A/B of 27 Dec: V2.md, section 5l). A labelled robot sample
# trains with the full text, the subtask only or no text at 0.65 / 0.30 / 0.05 (0.5 / 0.25 / 0.25 until 26 Dec; the same check:
# about 2% lower reasoning loss).
# The evaluation EMA averages about the last 5,000 steps (0.9998; 0.999, about 1,000, until 28 Dec: V2.md, section 5k).
# The quality token stays at q = 0 for the whole 750,000-step run (25 Dec; it was on from step 3,000): Q learns to spot the
# made-up negatives, so the ranks of Q - V are not to steer the policy. Failures train the value
# expert only (--fail-policy none). Switching to an advantage of V alone, by a resume: V2.md, section 5.
V2_TEXT_WEIGHT = 0.4      # run v2's image-text loss weight, on every 4th step; the one place it is set (--text-weight overrides it)
DEFAULTS["v2"] = {"2a": dict(DEFAULTS["pi1"]["2a"]),
                  "2b": dict(DEFAULTS["pi1"]["2b"], text_weight=V2_TEXT_WEIGHT, reason_split=(0.65, 0.30, 0.05), text_ratio=0.25, text_every=None, mix="2b-v2", history=5,
                             flow_draws=4, tau_strata=1,
                             history_tokens=16, reasoning=1, value=1, quality=1, act_dim=32, quality_start=750_001, decay_frac=0.12, decay_to=0.02, cooldown_frac=0.12, eval_ema=0.9998, state_clip=5.0, action_clip=2.0,
                             val_fixed_every=5, weights_every=50_000,
                             weight_decay=0.01, new_warmup=300)}      # the new parts (and the value expert) warm up from 0
# Run v2's upgrades of 24 Dec (V2.md, section 5d), each a flag of its own; --recipe v2 turns on all
# but frame importance, which needs its offline scores (frame_importance.py). Unset outside the
# recipe: the run is as before.
V2_UPGRADES = dict(V.V2_EXPERT, value_clip=1.0, instruction_dropout=0.1, action_negatives=0.25)
# The wrist camera (V2.md, section 5e): --wrist stays 0 by default, also under --recipe v2, until the
# wrist sidecars are packed (the launch value is 1); the recipe's wrist dropout is REKI's 15%.
V2_WRIST_DROPOUT = 0.15
LM_NAMES = {k: v["name"] for k, v in V.LMS.items()}
# --smoke: settings small enough for a laptop CPU in a minute or two. The freeze and ramp steps
# are short so that the unfreezing and the ramps also run within 8 steps.
SMOKE = dict(steps=8, batch=4, micro_batch=2, freeze_steps=2, ramp_steps=2, new_warmup=2, log_every=1, val_every=4,
             val_samples=8, val_batch=4, gate_vqa=8, gate_box=8, examples=2, sample_steps=3, device="cpu")
SMOKE_2B = dict(val_fixed="4,8,4,2", vision_freeze_steps=3, vision_ramp_steps=2, val_video_samples=8, latent_stats_frames=64, grad_diag_every=2,
                grad_diag_samples=2, eval_ema_every=1)


# ---------- Hardware ----------
def card_label(device: str) -> str:
    """The hardware for the public page, by memory size only: "71 GB GPU slice" or "48 GB card"."""
    if device != "cuda":
        return "laptop (test run)"
    p = torch.cuda.get_device_properties(0)
    slice_ = "MIG" in p.name or "MIG-" in os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gb = p.total_memory / 1e9 if slice_ else p.total_memory / 2**30
    return f"{round(gb)} GB " + ("GPU slice" if slice_ else "card")


def autocast(device, precision):
    if precision == "fp32":
        return torch.autocast(device_type=device, enabled=False)
    return torch.autocast(device_type=device, dtype=torch.bfloat16)


# ---------- Schedule ----------
class Schedule:
    """Learning rate of each group at optimiser step s (0-based).
    "new": a linear warm-up over new_warmup steps; with lr_new_pre > 0 it runs at lr_new_pre while
    it trains alone (before freeze_steps) and comes down linearly to lr_new over the LM's ramp_steps;
    otherwise lr_new throughout. "lm": 0 (frozen) before freeze_steps, then a linear ramp over
    ramp_steps, then constant. "vision": the same with vision_freeze_steps and vision_ramp_steps; a
    vision_freeze_steps of -1 (or a rate of 0) keeps it fixed for the whole run.
    Cool-down: with decay_frac > 0, every rate then falls along a half cosine over the last
    decay_frac of the run's steps, to decay_to times its value at the last step.
    --freeze-backbone-at: "lm", "vision" and "new_backbone" (the new parts on the LM's side, split_groups) also
    follow backbone(): down to 0 at that step, and 0 from then on. "new" does not."""

    def __init__(self, a):
        self.a = a
        self.base = dict(new=a.lr_new, lm=a.lr_lm, vision=a.lr_vision)
        self.when = dict(lm=(a.freeze_steps, a.ramp_steps), vision=(a.vision_freeze_steps, a.vision_ramp_steps))
        self.pre = getattr(a, "lr_new_pre", 0.0) or 0.0
        self.warm = getattr(a, "new_warmup", 0) or 0
        self.frac, self.decay_to = getattr(a, "decay_frac", 0.0) or 0.0, getattr(a, "decay_to", 0.1)
        self.freeze_at, self.cool = getattr(a, "freeze_backbone_at", 0) or 0, getattr(a, "backbone_cool_steps", 0) or 0

    def backbone_done(self, s):
        """--freeze-backbone-at: whether the backbone stands still at step s (0-based) and only runs forward."""
        return bool(self.freeze_at) and s >= self.freeze_at

    def backbone(self, s):
        """The factor on the backbone's rates: 1, a half cosine over the --backbone-cool-steps steps before the freeze, then 0."""
        if self.backbone_done(s):
            return 0.0
        t = (s - self.freeze_at + self.cool) / self.cool if self.freeze_at and self.cool else 0.0
        return 0.5 * (1 + math.cos(math.pi * t)) if t > 0 else 1.0

    def cooldown(self, s):
        total = self.a.steps or 0       # read here: with --passes the step count is set after the schedule
        if self.frac <= 0 or total <= 0:
            return 1.0
        start = int(round(total * (1 - self.frac)))
        if s < start:
            return 1.0
        t = min(1.0, (s - start) / max(1, total - 1 - start))
        return self.decay_to + (1 - self.decay_to) * 0.5 * (1 + math.cos(math.pi * t))

    def factor(self, group, s):
        if group == "new":
            return min(1.0, (s + 1) / self.warm) if self.warm > 0 else 1.0
        start, ramp = self.when[group]
        if start < 0 or s < start:
            return 0.0
        if ramp > 0:
            return min(1.0, (s - start + 1) / ramp)
        return 1.0

    def lr(self, group, s):
        side = 1.0 if group == "new" else self.backbone(s)
        group = "new" if group == "new_backbone" else group
        base = self.base[group]
        if group == "new" and self.pre > 0:
            start, ramp = self.when["lm"]
            if s < start:
                base = self.pre
            elif ramp > 0 and s < start + ramp:
                base = self.pre + (self.base["new"] - self.pre) * (s - start + 1) / ramp
        return base * self.factor(group, s) * self.cooldown(s) * side

    def frozen(self, group, s):
        return self.lr(group, s) == 0.0


def groups_of(vla):
    """Optimiser groups. The word table is in none of them; the 4B's markers' own rows (a fresh start) are in "new"."""
    parts = vla.parts()
    new = (parts["projector"] + parts.get("markers", []) + parts.get("state", []) + parts.get("fast", []) + parts.get("expert", [])
           + parts.get("vit_head", []) + parts.get("video", []) + parts.get("value", []) + parts.get("quality", []) + parts.get("jepa", [])
           + parts.get("jepa_lm", []))
    return dict(new=new, lm=parts["lm"], vision=parts["vision"]), parts["word_table"]


def decay_ids(vla):
    """The ids of the weights --weight-decay shrinks: the matrices of the linear layers and of the attention
    (LM, vision encoder, projector, experts, heads). Not the norms, the biases, the embeddings (the word table with its
    tied output head, the FAST and position embeddings, the patch convolution) or learned tokens and offsets."""
    ids = set()
    for m in vla.modules():
        if isinstance(m, torch.nn.Linear):
            ids.add(id(m.weight))
        elif isinstance(m, torch.nn.MultiheadAttention) and m.in_proj_weight is not None:
            ids.add(id(m.in_proj_weight))
    return ids - {id(p) for p in vla.parts()["word_table"]}


# The second clip's parameters (--clip-mode split): the action expert, the video parts and (run v2)
# the value expert, which reads the LM behind a stop-gradient as the action expert does. v2's quality
# input feeds the LM's input like the state token, so it stays with the backbone.
EXPERT_PARTS = ("expert", "video", "value", "jepa")


def expert_ids(vla):
    parts = vla.parts()
    return {id(p) for k in EXPERT_PARTS for p in parts.get(k, [])}


# ---------- Backbone freeze-out (--freeze-backbone-at; V2.md, section 6f) ----------
# The experts read the LM's keys and values behind a stop-gradient, so no expert loss reaches the backbone: the LM, SigLIP and
# every new part that is not in EXPERT_PARTS (projector, marker rows, the LM's state token, FAST parts, ViT head, quality
# input). The action expert has a state input of its own (ActionExpert.state_in), which stays with it.
def split_groups(groups, expert):
    """groups_of's groups with "new" in two: "new", the experts' weights, and "new_backbone", the rest."""
    return dict(new=[p for p in groups["new"] if id(p) in expert], new_backbone=[p for p in groups["new"] if id(p) not in expert],
                lm=groups["lm"], vision=groups["vision"])


def split_optimizer(opt, expert):
    """The same in the optimiser, in place. Each "new" group is cut where the side changes and nothing moves, so every weight
    keeps its number in the saved state and its own moments; same_groups takes a checkpoint across in either direction."""
    out = []
    for g in opt.param_groups:
        if g["name"] != "new":
            out.append(g)
            continue
        out += [dict(g, params=list(ps), name="new" if own else "new_backbone")
                for own, ps in itertools.groupby(g["params"], lambda p: id(p) in expert)]
    opt.param_groups[:] = out


def same_groups(sd, opt):
    """An optimiser's saved state with its groups cut as opt's are (a checkpoint from a run with --freeze-backbone-at has more
    of them). The weights' numbers and moments stay as they are. Nothing to do when the groups match already."""
    lens = [len(g["params"]) for g in opt.param_groups]
    each = [(i, g) for g in sd["param_groups"] for i in g["params"]]
    if [len(g["params"]) for g in sd["param_groups"]] == lens or len(each) != sum(lens):      # other weights: load_state_dict says so
        return sd
    out, n = [], 0
    for g, k in zip(opt.param_groups, lens):
        out.append(dict(each[n][1], params=[i for i, _ in each[n:n + k]], name=g["name"]))
        n += k
    return dict(sd, param_groups=out)


def freeze_backbone(vla, backbone):
    """From here on the backbone (its parameters: backbone) runs forward only. The LM is called without a graph, as SigLIP is
    with train_vision=False: under FSDP2 a sharded layer that builds one would wait for a backward pass that never comes."""
    for p in backbone:
        p.requires_grad_(False)
        p.grad = None
    for m in (vla.lm.hf, vla.vision):
        m.gradient_checkpointing_disable()      # nothing is kept, so nothing is recomputed
    vla.lm.forward = torch.no_grad()(vla.lm.forward)


def without_words(bs):
    """Robot batches (on the CPU) without a FAST or a reasoning target: those losses train the backbone alone. The tokens stay,
    so the experts read the prefix they read before."""
    for b in bs:
        b.update({k: torch.full_like(b[k], -100) for k in ("fast_tgt", "reason_tgt") if k in b})
    return bs


def clip_grads(trainable, expert, clip, mode):
    """Gradient clipping before the optimiser step. joint: one clip over every trainable parameter.
    split (stage 2b since 21 Dec): two clips, each at `clip`: the backbone (LM, vision encoder,
    projector, state token, FAST parts, ViT head; v2's quality input) and the action expert (with the
    video parts and v2's value expert), so
    a spike in the flow loss does not shrink the backbone's step and the other way round. Both keep
    the order of `trainable`; with no expert parameters (stage 2a) split is the joint clip exactly.
    Returns the total norm before clipping and the two norms (None in joint mode)."""
    if mode == "joint":
        return torch.nn.utils.clip_grad_norm_(trainable, clip), None, None
    back = [p for p in trainable if id(p) not in expert]
    exp = [p for p in trainable if id(p) in expert]
    gb = torch.nn.utils.clip_grad_norm_(back, clip)
    if not exp:
        return gb, gb, None
    ge = torch.nn.utils.clip_grad_norm_(exp, clip)
    return torch.sqrt(gb.float() ** 2 + ge.float() ** 2), gb, ge


def value_ids(vla):
    """The value expert's parameters (run v2), for its own clip (--value-clip)."""
    return {id(p) for p in vla.parts().get("value", [])}


def clip_with_value(trainable, expert, value, clip, mode, value_clip):
    """clip_grads with the value expert clipped on its own (--value-clip, run v2's upgrade of 24 Dec):
    its gradient norm against value_clip, apart from the backbone and the action expert, so a spike
    in the value loss never shrinks the action expert's step (in clip_grads' split mode the value
    expert shares the action expert's clip). The rest is clip_grads on the other parameters, in
    their order. Returns (total norm, backbone, action expert, value expert), each before clipping."""
    vals = [p for p in trainable if id(p) in value]
    rest = [p for p in trainable if id(p) not in value]
    gv = torch.nn.utils.clip_grad_norm_(vals, value_clip) if vals else None
    total, gb, ge = clip_grads(rest, expert - value, clip, mode)
    if gv is not None:
        total = torch.sqrt(total.float() ** 2 + gv.float() ** 2)
    return total, gb, ge, gv


class EvalEma:
    """An exponential moving average of the trained weights, in float32, for evaluation (stage 2b,
    --eval-ema; not the self-flow teacher of --ema-decay). Every parameter but the word table (which
    never trains). Per optimiser step s the decay is min(d, (1 + s) / (10 + s)), so it follows the
    weights closely early on. With every > 1 it is updated after every every-th step with the
    product of those steps' decays (the same average, sampled more coarsely), so a copy held on the
    CPU costs one transfer per `every` steps. It never feeds back into training."""

    STAGE_VALUES = 64 * 2**20      # the transfer buffer: 256 MB of float32

    def __init__(self, vla, decay, every=1, device="cpu"):
        table = vla.lm.word_table
        self.names = [n for n, q in vla.named_parameters() if q is not table]
        params = dict(vla.named_parameters())
        self.decay, self.every, self.device = float(decay), max(1, int(every)), torch.device(device)
        # On several GPUs each holds the EMA of its own shards (multigpu.py gathers it for final.pt).
        self.shadow = {n: V.local(params[n].detach()).to(self.device, torch.float32, copy=True) for n in self.names}
        self.stage, self.updates, self.seconds = None, 0, 0.0
        self.owed = 0          # steps whose decays the next update still has to take

    def rate(self, s):
        return min(self.decay, (1 + s) / (10 + s))

    @torch.no_grad()
    def update(self, vla, s, bad=False):
        """After optimiser step s (0-based). bad: the step was left out, its gradient was not finite. An update that falls on such a
        step is made by the next good one, with the same decays (with every = 1 the next step has its own, and nothing is owed)."""
        if (s + 1) % self.every == 0 and not (bad and self.every == 1):
            self.owed += self.every
        if not self.owed or bad:
            return
        t0 = time.time()
        end = (s + 1) // self.every * self.every
        d = math.prod(self.rate(j) for j in range(max(0, end - self.owed), end))
        self.owed = 0
        params = dict(vla.named_parameters())
        src = [V.local(params[n].detach()) for n in self.names]
        dst = [self.shadow[n] for n in self.names]
        # The shadow's own device: "cuda" (as --eval-ema-device model passes it) is not equal to the
        # parameters' "cuda:0", and the staging path below would then lerp CPU views into GPU tensors.
        if src[0].device != dst[0].device:
            # Through one small reusable buffer, a few tensors at a time: a buffer the size of the
            # model would add about 9 GB of pinned memory, and the job would swap (21 Dec test).
            size = max(self.STAGE_VALUES, max(t.numel() for t in dst))
            cuda = src[0].is_cuda      # elsewhere (a Mac) nothing below waits for a background copy
            if self.stage is None:
                self.stage = torch.empty(size, dtype=torch.float32, pin_memory=cuda)
            i = 0
            while i < len(dst):
                views, at, first = [], 0, i
                while i < len(dst) and at + dst[i].numel() <= size:
                    n = dst[i].numel()
                    views.append(self.stage[at:at + n].view(dst[i].shape))
                    views[-1].copy_(src[i], non_blocking=cuda)
                    at, i = at + n, i + 1
                if cuda:
                    torch.cuda.synchronize()
                torch._foreach_lerp_(dst[first:i], views, 1.0 - d)
        else:
            torch._foreach_lerp_(dst, [x.float() for x in src], 1.0 - d)
        self.updates += 1
        self.seconds += time.time() - t0

    def state_dict(self):
        return dict(shadow=self.shadow, decay=self.decay, every=self.every, updates=self.updates, **({"owed": self.owed} if self.owed else {}))

    def load_state_dict(self, d):
        if set(d["shadow"]) != set(self.shadow):
            raise SystemExit("the checkpoint's evaluation EMA has other parameters than this model")
        for n, t in d["shadow"].items():
            self.shadow[n].copy_(t)
        self.updates, self.owed = int(d.get("updates", 0)), int(d.get("owed", 0))

    def info(self):
        return dict(decay=self.decay, every=self.every, updates=self.updates)


def _head(b, n):
    """The first n samples of a batch."""
    B = len(b["index"])
    return {k: (v[:n] if torch.is_tensor(v) and v.dim() and v.shape[0] == B else v) for k, v in b.items()}


def vision_grad_diag(vla, rb, tb, gen, a, device, amp, v2t=None):
    """How much gradient reaches the SigLIP vision encoder from each loss: the norm over the vision
    encoder's parameters of the gradient of the FAST term, the ViT head's term and the image-text
    term, each with its training weight and averaged over its own tokens, on the first
    --grad-diag-samples examples of one robot and one image-text micro-batch of this step. A falling
    FAST or ViT share while image-text stays up is a sign of vision starving for action signal.
    torch.autograd.grad only: no .grad is touched, the flow generator is put back and the global
    random state is forked, so the step's update is the same as without it. None while the vision
    encoder is fixed. v2t (run v2): the robot terms come from v2's policy pass at q = 0, without the
    value pass, so the advantage buffer and the quality draws stay untouched."""
    vis = [q for q in vla.vision.parameters() if q.requires_grad]
    if not vis:
        return None
    t0 = time.time()

    def norm(gs):
        gs = [g for g in gs if g is not None]
        return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in gs]))) if gs else 0.0

    out, state = {}, gen.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
            if rb is not None:
                if v2t is not None:
                    import v2 as W
                    b = to_device(W.head(rb, a.grad_diag_samples), device)
                else:
                    b = to_device(_head(rb, a.grad_diag_samples), device)
                n_fast = max(int((b["fast_tgt"] >= 0).sum()), 1)
                n_flow = max(float(b["action_mask"].float().sum()), 1.0)
                use_vit = a.vit_action_loss_weight > 0
                with amp:
                    if v2t is not None:
                        o = v2t.policy_loss(b, gen, train_vision=True, vit=use_vit, vit_text=a.vit_head_text)
                    else:
                        o = vla.robot_loss(b, gen, train_vision=True, vit=use_vit, vit_text=a.vit_head_text)
                if use_vit:
                    out["vit"] = norm(torch.autograd.grad(a.vit_action_loss_weight * o["vit_sum"] / n_flow, vis,
                                                          retain_graph=True, allow_unused=True))
                out["fast"] = norm(torch.autograd.grad(o["fast_sum"] / n_fast, vis, allow_unused=True))
                del o
            if tb is not None:
                b = to_device(_head(tb, a.grad_diag_samples), device)
                with amp:
                    o = vla.text_loss(b, train_vision=True)
                n_text = max(int((b["text_tgt"] >= 0).sum()), 1)
                out["text"] = norm(torch.autograd.grad(a.text_weight * o["text_sum"] / n_text, vis, allow_unused=True))
                del o
    finally:
        gen.set_state(state)
    out = {k: round(v, 6) for k, v in out.items()}
    out["seconds"] = round(time.time() - t0, 3)
    return out


def set_trainable(vla, groups, table, sched, s):
    table[0].requires_grad_(False)
    for name, ps in groups.items():
        on = not sched.frozen(name, s)
        for p in ps:
            p.requires_grad_(on)
    return not sched.frozen("vision", s)


# ---------- Data ----------
def stay_through_a_stop(_):
    """For every DataLoader worker: the stop signal is for the training process, which ends its step and saves. torch's
    launcher (and Slurm) send it to the workers too, and a worker that dies of it stops the run before the save. The
    workers end when their loader closes or their parent is gone. SIGINT too: Ctrl-C and Modal's preemption send that one."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def loader(ds, sampler, batch, workers, device):
    kw = dict(num_workers=workers, collate_fn=collate, pin_memory=device == "cuda", worker_init_fn=stay_through_a_stop)
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(ds, batch_size=batch, sampler=sampler, drop_last=True, **kw)


def check_balance(sampler, cost, batch, dist, steps=8) -> str:
    """--balance-ranks at the start of a stream: every GPU works out the shares of a step by itself, so they must come to the
    same costs, or samples would be drawn twice or not at all. Returns the log line: how uneven the first steps are."""
    import v2 as W
    it, t0 = iter(sampler), time.perf_counter()
    costs = [cost([next(it) for _ in range(batch)]) for _ in range(steps)]
    ms = 1000 * (time.perf_counter() - t0) / steps
    if len(set(dist.gather(zlib.crc32(np.stack(costs).tobytes())))) > 1:
        raise SystemExit("--balance-ranks: the GPUs' processes estimate different costs for the same draws")
    before, after = np.mean([W.rank_loads(c, dist.world) for c in costs], 0)
    return (f"ranks balanced by estimated cost: the slowest GPU's share is {after:.3f}x the mean over the next {steps} steps, "
            f"{before:.3f}x as consecutive slices ({ms:.1f} ms of CPU a step)")


def check_buckets(sampler, buckets, dist, steps=8) -> str:
    """--sort-buckets at the start of a stream: check_balance's check (every GPU must cut the same shares), and the log line: how
    even the first steps' shares are, and how much of the GPUs' padded tables they fill, with and without the flag."""
    it, t0 = iter(sampler), time.perf_counter()
    cut = [buckets.shares([next(it) for _ in range(buckets.per_step)]) for _ in range(steps)]
    ms = 1000 * (time.perf_counter() - t0) / steps
    if len(set(dist.gather(zlib.crc32(json.dumps([c[0] for c in cut]).encode())))) > 1:
        raise SystemExit("--sort-buckets: the GPUs' processes cut different shares from the same draws")
    said, rows = [], [len(p) for shares, *_ in cut for p in shares]
    for parts in (lambda c: c[0], lambda c: buckets.homes(c[2])):
        per = np.array([[buckets.load(p, c[2], c[3]) for p in parts(c)] for c in cut])       # [steps, GPUs, 3]
        said.append((np.mean(per[:, :, 0].max(1) / per[:, :, 0].mean(1)), per[:, :, 2].sum() / per[:, :, 1].sum(),
                     per[:, :, 0].max(1).mean()))
    (slow, full, top), (slow0, full0, top0) = said
    return (f"shares sorted by length: tokens fill {full:.0%} of the GPUs' tables over the next {steps} steps, {full0:.0%} without; the "
            f"slowest GPU's estimated cost {slow:.3f}x the mean ({slow0:.3f}x without) and {top / top0:.3f}x of what it is without; "
            f"{min(rows)} to {max(rows)} rows a GPU ({ms:.1f} ms of CPU a step)")


def end_workers(it):
    """Stop the worker processes of a DataLoader iterator now, and not whenever its last reference goes: they hold their
    copies of the mix and of open files. Nothing to do without workers."""
    stop = getattr(it, "_shutdown_workers", None)
    if stop is not None:
        stop()


@torch.no_grad()
def all_finite(tree) -> bool:
    """Whether every number of a nested dict or list of tensors (this GPU's shards) is finite."""
    found, stack = {}, [tree]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
        elif torch.is_tensor(x) and x.is_floating_point():
            x = V.local(x)
            ok = torch.isfinite(x).all()
            found[x.device] = ok if x.device not in found else found[x.device] & ok
    return all(bool(v) for v in found.values())


def bad_step_for_test(a, step) -> bool:
    """The tests' fault: --smoke with OPI_TEST_BAD_STEPS=2,3 makes one gradient number of those steps NaN."""
    return a.smoke and str(step + 1) in os.environ.get("OPI_TEST_BAD_STEPS", "").split(",")


FULL_COLLECTION, FIRST_COLLECTION = 500, 100      # steps: one every so many, and one so many after a start or a resume


def settle_garbage():
    """Python's garbage collector no longer looks at what is there now: the data sources' 3.4 million objects, which stay for the whole run. A
    full collection went through them all, 2 s and more on one GPU's process at a step of its own while the others wait. What is new since is
    still collected: the young objects as always, everything every FULL_COLLECTION steps and once FIRST_COLLECTION steps after the start, on
    all GPUs at the same step (0.25 s)."""
    gc.unfreeze()
    gc.collect()
    gc.freeze()
    gc.set_threshold(*gc.get_threshold()[:2], 1 << 30)      # no full collection by itself


def host_ram_gb() -> float:
    """This process's memory on the host now, in GB: with the parts of the mapped mix cache it has read, without its data workers. Where
    there is no /proc (a Mac), the most it ever had."""
    try:
        with open("/proc/self/status") as f:
            return next(int(x.split()[1]) for x in f if x.startswith("VmRSS:")) * 1024 / 1e9
    except (OSError, StopIteration):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e9


def take(it, n):
    return [next(it) for _ in range(n)]


def count(bs, key, fn):
    return float(sum(fn(b[key]).sum().item() for b in bs))


def plan_start(prompter) -> list[int]:
    """The tokens every full plan starts with: its <effort> tag, whatever the effort."""
    low, high = (prompter.ids(f"<effort>{x}</effort>\n") for x in ("low", "high"))
    return low[:next(i for i, (x, y) in enumerate(zip(low, high)) if x != y)]


def count_plans(bs, start) -> float:
    """The samples of the CPU batches bs that write a full plan, from the tokens they are to write. A motion line, a subtask alone
    and a sample between two labels start with something else, or write nothing."""
    n = 0
    for b in bs:
        for mode, tgt in zip(b["reason_mode"], b["reason_tgt"]):
            n += mode == "full" and tgt[tgt >= 0][:len(start)].tolist() == start
    return float(n)


class NoContextText:
    """--drop-context-text: a robot source whose samples between two reasoning labels (role "context") have no reasoning, so
    v2.v2_example builds them without text and v2.DrawCosts does not count any. For the training stream only. It stands here and not in
    v2.py because the mix cache's name holds that file's contents (mix_cache.CODE), and the mix itself is the same with and without it."""

    def __init__(self, src):
        self.src = src

    def __len__(self):
        return len(self.src)

    @staticmethod
    def drop(x):
        return dict(x, reason=None) if (x.get("reason") or {}).get("role") == "context" else x

    def get(self, i, draw=None):
        return self.drop(self.src.get(i, draw))

    def outline(self, i, draw=None):
        return self.drop(self.src.outline(i, draw))

    def __getattr__(self, name):
        if name == "src":            # not there yet while a worker unpickles it
            raise AttributeError(name)
        return getattr(self.src, name)


class FieldLengths:
    """A Prompter that notes when a reasoning field it turns into tokens is longer than v2.CAPS lets a sample write."""

    def __init__(self, p):
        import v2 as W
        self.p, self.caps, self.over = p, W.CAPS, False

    def ids(self, text):
        got = self.p.ids(text)
        if text.startswith("<") and len(got) > self.caps.get(text[1:text.find(">")], len(got)):
            self.over = True
        return got

    def __getattr__(self, name):
        if name == "p":            # not there yet while a worker unpickles it
            raise AttributeError(name)
        return getattr(self.p, name)


class CountedSamples(torch.utils.data.Dataset):
    """v2.V2Samples, the same samples from the same draws, and "reason_cut" on one that writes no reasoning because a field was
    too long (v2.v2_example leaves the whole text out then). A sample whose draw is "no text" gives v2_example no field to
    measure, and one that NoContextText emptied has none, so neither counts. A context field that is too long is cut and its sample
    keeps its mode, so that does not count either. Here and not in v2.py for the same reason as NoContextText."""

    def __init__(self, src, prompter, settings, seed=0):
        import v2 as W
        self.p = FieldLengths(prompter)
        self.data = W.V2Samples(src, self.p, settings, seed=seed)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        self.p.over = False
        ex = self.data[key]
        if self.p.over and ex["reason_mode"] == "none":
            ex["reason_cut"] = True
        return ex


CUTS = ("reason_cut", "reason_due")      # of a batch: the samples left without text by that rule, of all that were to write some


def counted_collate(samples):
    """v2.collate, and the two counts of CUTS as plain numbers, which the training loop takes out of the batch before the GPU sees it."""
    import v2 as W
    out = W.collate(samples)
    cut = sum(bool(s.get("reason_cut")) for s in samples)
    out.update(reason_cut=cut, reason_due=cut + int((out["reason_tgt"] >= 0).any(1).sum()))
    return out


# ---------- Validation ----------
@torch.no_grad()
def validate_text(vla, bs, device, amp, share=None):
    """bs: the batches; share (batches.Share, --parallel-val): this GPU's own ones, and the answer is over every GPU's."""
    s, n, c = 0.0, 0, 0
    vla.eval()

    def measure(_, b):
        b = to_device(b, device)
        with amp:
            o = vla.text_loss(b)
        return o["text_sum"].item(), o["text_n"], o["text_correct"]
    for s_, n_, c_ in (share or Share()).map(measure, bs):
        s, n, c = s + s_, n + n_, c + c_
    vla.train()
    return dict(text=s / max(n, 1), text_acc=c / max(n, 1), text_tokens=n)


ACC_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5)


@torch.no_grad()
def validate_robot(vla, val_loader, norm, mean_raw, device, amp, sample_steps, examples=(), vit_text=False):
    """As stage 1's validate(): held-out flow loss with fixed noise and times per batch, the FAST
    loss and accuracy, and the sampled chunk's error against the recorded one and against always
    predicting the average action. Errors are over valid chunk steps; norm_* in the model's units,
    raw_* in metres and radians. Also (21 Dec): the ViT head's l1 next to always predicting the
    average action (vit_l1, base_l1; with vit_text also vit_null_l1, the head with the null vector
    for every frame); open-pi-zero's action accuracy, the share of valid chunk steps whose 7
    numbers are all within t of the recorded ones (normalised units, clamped prediction), for t in
    ACC_THRESHOLDS; and clipped, the share of the first 6 predicted numbers outside +-norm.action_clip, which
    the conversion to metres and radians clips."""
    vla.eval()
    clip = norm.action_clip
    base_raw = torch.tensor(mean_raw, dtype=torch.float32)
    base_norm = torch.tensor(norm.action(mean_raw), dtype=torch.float32)
    acc = dict(flow=0.0, n_flow=0.0, fast=0.0, n_fast=0, fast_correct=0, dropped=0, n=0, vit=0.0, vit_null=0.0, clipped=0.0)
    within = torch.zeros(len(ACC_THRESHOLDS), dtype=torch.float64)
    sums = {k: torch.zeros(7, dtype=torch.float64) for k in
            ["norm_mae", "norm_mse", "raw_mae", "base_norm_mae", "base_norm_mse", "base_raw_mae"]}
    grip_ok = base_grip_ok = 0.0
    got = {}
    for bi, b in enumerate(val_loader):
        b = to_device(b, device)
        g = torch.Generator().manual_seed(10_000 + bi)
        with amp:
            o = vla.robot_loss(b, g, vit_text=vit_text, vit_null=vit_text)
            noise = torch.randn(b["actions"].shape, generator=g).to(device)
            pred = vla.sample_actions(b, noise, steps=sample_steps).float().cpu()
        acc["flow"] += o["flow_sum"].item()
        acc["vit"] += o["vit_sum"].item()
        acc["vit_null"] += o["vit_null_sum"].item() if "vit_null_sum" in o else 0.0
        acc["n_flow"] += o["flow_n"]
        acc["fast"] += o["fast_sum"].item()
        acc["n_fast"] += o["fast_n"]
        acc["fast_correct"] += o["fast_correct"]
        acc["dropped"] += int(b["fast_dropped"].sum())
        acc["n"] += len(b["actions"])
        true = b["actions"].float().cpu()
        m = b["action_mask"].float().cpu()
        w = m[..., None]
        pred_c = torch.cat([pred[..., :6].clamp(-clip, clip), pred[..., 6:].clamp(0, 1)], -1)
        to_raw = lambda a: torch.from_numpy(norm.action_inverse(a.numpy()))
        sums["norm_mae"] += ((pred_c - true).abs() * w).sum((0, 1)).double()
        sums["norm_mse"] += (((pred_c - true) ** 2) * w).sum((0, 1)).double()
        sums["raw_mae"] += ((to_raw(pred) - to_raw(true)).abs() * w).sum((0, 1)).double()
        sums["base_norm_mae"] += ((base_norm - true).abs() * w).sum((0, 1)).double()
        sums["base_norm_mse"] += (((base_norm - true) ** 2) * w).sum((0, 1)).double()
        sums["base_raw_mae"] += ((base_raw - to_raw(true)).abs() * w).sum((0, 1)).double()
        err = (pred_c - true).abs().amax(-1)                         # [B, chunk]: the worst of the 7 numbers
        within += torch.tensor([float(((err < t).float() * m).sum()) for t in ACC_THRESHOLDS], dtype=torch.float64)
        acc["clipped"] += float(((pred[..., :6].abs() > clip).float() * w).sum())
        closed = true[..., 6] < 0.5
        grip_ok += (((pred[..., 6] < 0.5) == closed).float() * m).sum().item()
        base_grip_ok += (((base_raw[6] < 0.5) == closed).float() * m).sum().item()
        for row, idx in enumerate(b["index"].tolist()):
            if idx in examples:
                got[idx] = dict(image=b["image"][row].cpu().numpy(), true=to_raw(true[row]).numpy(),
                                pred=to_raw(pred[row]).numpy())
    vla.train()
    n = max(acc["n_flow"], 1)
    per = {k: (v / n).tolist() for k, v in sums.items()}
    mean = lambda v: float(np.mean(v))
    out = dict(flow=acc["flow"] / n, vit=acc["vit"] / n, fast=acc["fast"] / max(acc["n_fast"], 1),
               fast_acc=acc["fast_correct"] / max(acc["n_fast"], 1), fast_dropped=acc["dropped"] / max(acc["n"], 1),
               norm_mse=mean(per["norm_mse"]), base_norm_mse=mean(per["base_norm_mse"]),
               norm_mae=mean(per["norm_mae"]), base_norm_mae=mean(per["base_norm_mae"]),
               gripper_accuracy=grip_ok / n, base_gripper_accuracy=base_grip_ok / n,
               per_dim={k: dict(zip(DIMS, [round(x, 6) for x in v])) for k, v in per.items()})
    # The ViT head's l1 is the mean over the 7 numbers of the absolute error; the same for the average action.
    out.update(vit_l1=out["vit"], base_l1=out["base_norm_mae"], vit_over_base=out["vit"] / max(out["base_norm_mae"], 1e-12),
               clipped=acc["clipped"] / (6 * n), action_accuracy={str(t): float(v) / n for t, v in zip(ACC_THRESHOLDS, within)})
    if vit_text:
        out["vit_null_l1"] = acc["vit_null"] / n
    return out, got


def mismatched(keys, rng):
    """A fixed permutation p of range(len(keys)) with keys[p[i]] != keys[i] for every i, or None
    when there is none (one key on more than half the items). Items are grouped by key, the groups
    put in a random order, and each item paired with the one m places on in that circle, where m
    is the largest group's size: no group spans m + 1 places, so a pair never shares a key."""
    n = len(keys)
    groups = {}
    for i in rng.permutation(n):
        groups.setdefault(keys[i], []).append(int(i))
    m = max((len(g) for g in groups.values()), default=0)
    if n == 0 or 2 * m > n:
        return None
    gs = list(groups.values())
    order = [i for g in rng.permutation(len(gs)) for i in gs[g]]
    p = np.empty(n, np.int64)
    for pos, i in enumerate(order):
        p[i] = order[(pos + m) % n]
    return p


class SwapCheck:
    """Does the action chunk depend on the instruction and on the picture? A fixed slice of the
    validation frames is sampled three times with the same starting noise per sample: as recorded
    (picture i, state i, instruction i), with another frame's instruction (one whose cleaned text
    differs), and with a picture from another episode. A model that ignores the instruction gives
    nearly the same chunk with the other instruction; with knowledge insulation the action expert
    only sees the instruction through the language model's keys and values, so this can fail
    quietly while the losses look fine. Built once; each run is three batched sampling passes on
    the validation settings. Its noise comes from its own generator, and the global random state
    is put back afterwards, so training is unchanged. Errors are in the model's (normalised) units,
    over valid chunk steps, with predictions clamped as in validate_robot."""

    def __init__(self, frames, idx, prompter, n, seed):
        from common import normalise_instruction
        self.idx, self.clip = [int(i) for i in list(idx)[:n]], frames.norm.action_clip
        ss = [frames[i] for i in self.idx]
        self.n = len(ss)
        rng = np.random.default_rng((seed, 5150))
        self.perm = dict(instr=mismatched([normalise_instruction(s["instruction"]) for s in ss], rng),
                         image=mismatched([int(s["episode"]) for s in ss], rng))

        def ex(s, instruction, image):
            e = robot_example(prompter, instruction, None)    # the expert reads the prefix only
            e.update(image=image, state=s["state"], actions=s["actions"], action_mask=s["action_mask"],
                     index=0, pad_id=prompter.pad_id)
            return e

        self.batches = dict(normal=collate([ex(s, s["instruction"], s["image"]) for s in ss]))
        if self.perm["instr"] is not None:
            self.batches["instr"] = collate([ex(s, ss[j]["instruction"], s["image"]) for s, j in zip(ss, self.perm["instr"])])
        if self.perm["image"] is not None:
            self.batches["image"] = collate([ex(s, s["instruction"], ss[k]["image"]) for s, k in zip(ss, self.perm["image"])])
        self.true = self.batches["normal"]["actions"].float()
        self.mask = self.batches["normal"]["action_mask"].float()
        self.noise = torch.randn(self.true.shape, generator=torch.Generator().manual_seed(seed + 9_000))
        self.skipped = [k for k, p in self.perm.items() if p is None]

    @torch.no_grad()
    def run(self, vla, device, amp, sample_steps):
        t0 = time.time()
        vla.eval()
        pred = {}
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
            for k, b in self.batches.items():
                b = to_device(b, device)
                with amp:
                    p = vla.sample_actions(b, self.noise.to(device), steps=sample_steps).float().cpu()
                pred[k] = torch.cat([p[..., :6].clamp(-self.clip, self.clip), p[..., 6:].clamp(0, 1)], -1)
        vla.train()
        w = self.mask[..., None]

        def mae(a, b, first=False):      # per action number, over valid chunk steps
            if first:
                a, b, ww = a[:, :1], b[:, :1], w[:, :1]
            else:
                ww = w
            return ((a - b).abs() * ww).sum((0, 1)) / ww.sum((0, 1)).clamp(min=1)

        per = dict(swap_norm_mae=mae(pred["normal"], self.true))
        for k in ("instr", "image"):
            if k in pred:
                per[f"{k}_swap_mae"] = mae(pred["normal"], pred[k])
                per[f"{k}_swap_step0_mae"] = mae(pred["normal"], pred[k], first=True)
                per[f"{k}_swap_val_mae"] = mae(pred[k], self.true)
        out = {k: round(float(v.mean()), 6) for k, v in per.items()}
        out["swap_per_dim"] = {k: dict(zip(DIMS, [round(float(x), 6) for x in v])) for k, v in per.items()}
        out["swap_samples"] = self.n
        out["swap_seconds"] = round(time.time() - t0, 2)
        return out


@torch.no_grad()
def validate_video(vla, loader_, device, amp):
    """The video part on held-out frames with cached latents, fixed draws per batch (vla.video_eval)."""
    vla.eval()
    acc = {}
    for bi, b in enumerate(loader_):
        b = to_device(b, device)
        with amp:
            o = vla.video_eval(b, torch.Generator().manual_seed(20_000 + bi))
        for k, v in o.items():
            acc[k] = acc.get(k, 0.0) + float(v)
    vla.train()
    n, nf = max(acc.get("video_n", 0), 1), max(acc.get("frames_n", 0), 1)
    return dict(video=acc["video"] / n, video_clean_actions=acc["video_clean_actions"] / n,
                video_noise_actions=acc["video_noise_actions"] / n, x0_mse=acc["x0_sum"] / nf,
                copy_current_mse=acc["copy_sum"] / nf, frames=int(nf),
                **{"video_" + k: acc[k] / max(acc["moving_n"], 1) for k in ("moving_clean", "moving_noise", "moving_other")})


def latent_stats(cache, n, seed):
    """Per-channel mean and standard deviation of the cached latents over n frames drawn from the
    training episodes of the cache (statistics come from the training split only)."""
    rng = np.random.default_rng((seed, 31))
    eps = cache.episodes("train")
    if not len(eps):
        raise SystemExit("the latent cache has no training episodes")
    pick = rng.choice(eps, size=n)
    s1 = np.zeros(16)
    s2 = np.zeros(16)
    for e in pick:
        z = cache.frames(e, [int(rng.integers(cache.length(e)))])[0].astype(np.float64)
        s1 += z.mean((1, 2))
        s2 += (z ** 2).mean((1, 2))
    mean = s1 / n
    return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))


video_settings = V.video_settings      # the VideoParts settings of vla.build, or None for a plain run


def auto_lm_skip(gib, layers, two_backward=False, sort_buckets=False, keep_expert=False, rows=32, encoder_gib=0.0):
    """--lm-checkpoint-skip auto: how many LM layers may keep their activations on a card of `gib` GiB. From the memory of the
    launch's step: the 4B, 32 rows a GPU with two wrist views, on the heaviest batch 55.5 GiB with everything recomputed, 2.7 a
    layer that is kept and 17 for the action expert (V2.md, sections 5e and 6e). Estimates, on the safe side; a smaller LM fits as
    well, and with more rows than 32 a GPU nothing is kept. two_backward: the LM's activations are gone before the experts'
    come; sort_buckets: no GPU gets the heaviest rows; keep_expert: --no-expert-checkpointing. rows: the most rows a GPU can get
    in a step (with --sort-buckets, the cap times the micro-batch); encoder_gib: memory the step does not reuse, such as the video
    encoder's working memory under --wan-prefetch, taken off the card first. With two backward passes on 80 GB it keeps 4, as
    without, until a measured peak says more fit."""
    gib = gib - encoder_gib
    if rows > 32 or gib < 75:
        n = 0
    elif gib < 130:                 # 80 GB
        n = 0 if keep_expert and not two_backward else 4
    elif gib < 170:                 # 141 GB
        n = layers if two_backward else 22 if keep_expert else 32 if sort_buckets else 28
    else:                           # 180 GB and more
        n = layers
    return min(n, layers)


def lm_skip(a, device, layers, dist):
    """The number behind --lm-checkpoint-skip, the same on every GPU (the smallest card's). A test model or the CPU: 0."""
    if a.lm_checkpoint_skip != "auto":
        return a.lm_checkpoint_skip
    gib = torch.cuda.get_device_properties(dist.local_rank if dist.on else 0).total_memory / 2**30 if device == "cuda" else 0.0
    gib = -dist.max([-gib])[0]
    rows = a.micro_batch + a.text_micro_batch if a.fuse_text_lm else max(a.micro_batch, a.text_micro_batch)
    if a.sort_buckets:              # a GPU can get up to the cap times its share of rows
        rows = math.ceil(rows * a.sort_buckets_cap)
    enc = 0.4 * a.video_encode_chunk if a.wan_prefetch else 0.0     # the encoder's working memory, about 0.4 GB a frame (section 6e)
    n = 0 if a.tiny else auto_lm_skip(gib, layers, bool(a.two_backward), bool(a.sort_buckets), a.no_expert_checkpointing,
                                      rows, enc)
    print(f"--lm-checkpoint-skip auto: the last {n} of {layers} LM layers keep their activations ("
          + (f"{gib:.0f} GiB a card" if gib else "no GPU") + f", two backward passes {'on' if a.two_backward else 'off'})", flush=True)
    return n


def v2_settings(a):
    """The v2 settings of vla.build, or None for a v1 run (every v2 flag off)."""
    import v2 as W
    return W.settings_from_args(a)


# ---------- Main ----------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=["2a", "2b"])
    ap.add_argument("--lm", default="qwen3", choices=list(V.LMS),
                    help="the language model: qwen3-4b (Qwen3-4B-Base, run v2), qwen3 (Qwen3-1.7B-Base, v1) or granite "
                         "(Granite-4.0-1B-Base, no longer trained)")
    ap.add_argument("--projector", default=None, choices=list(V.PROJECTOR_TOKENS),
                    help="image tokens of the current frame: patch (256, one per SigLIP patch) or merge (64, v1's 2 x 2 "
                         "merge); default the LM's own (qwen3-4b: patch; qwen3: merge)")
    ap.add_argument("--run-id", default=None, help="lowercase letters, digits and dashes; public")
    ap.add_argument("--init", default=None, help="2b: the stage-2a final.pt to start from ('none' = random, tests only)")
    ap.add_argument("--out", default=None, help="checkpoints and results (default outputs/stage2/<run id>)")
    ap.add_argument("--page-out", default=None, help="run page folder (default outputs/run-page)")
    ap.add_argument("--data-root", default=None, help="default $OPI_DATA (Bridge frame store and derived/imagetext)")
    ap.add_argument("--imagetext-root", default=None, help="if the image-text data is under another root")
    ap.add_argument("--recipe", default="pi1", choices=list(DEFAULTS),
                    help="pi1: the joint recipe (decisions.md, section 8); old: the schedule of 20 Dec 2026")
    ap.add_argument("--steps", type=int, default=None, help="default 2,000 in 2a and 5,000 in 2b (--recipe old 2a: --passes)")
    ap.add_argument("--passes", type=float, default=2.0, help="with --steps 0: passes over the image-text training records")
    ap.add_argument("--mix", default=None, choices=list(MIXES), help="the image-text mix (imagetext_loader.MIXES)")
    ap.add_argument("--d7-glob", default=D7_GLOB, help="extra Bridge grounding shards under derived/imagetext ('' = none)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=64, help="robot examples per forward pass")
    ap.add_argument("--text-ratio", type=float, default=None,
                    help="2b: image-text examples per robot sample, by leaving out whole image-text batches: 0.25 is one "
                         "batch every 4 steps. It sets --text-every, so give one or the other (0.25 with --recipe v2)")
    ap.add_argument("--text-batch", type=int, default=0, help="image-text examples per text step (default --batch)")
    ap.add_argument("--text-micro-batch", type=int, default=0, help="default --micro-batch")
    ap.add_argument("--text-max-len", type=int, default=None,
                    help="tokens per image-text sequence, image included (default the image tokens + 2 markers + 318: "
                         "384 with 64 image tokens, 576 with 256; 94 text tokens with --smoke)")
    for k in ["lr_new", "lr_lm", "lr_vision", "text_weight", "vit_action_loss_weight", "lr_new_pre", "decay_frac", "decay_to"]:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    for k in ["freeze_steps", "ramp_steps", "vision_freeze_steps", "vision_ramp_steps", "text_every", "new_warmup"]:
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="AdamW's weight decay on the trained weight matrices (decay_ids: no norms, biases or embeddings; the "
                         "word table never trains). Default 0.01 for stage 2b with --recipe v2, else 0")
    ap.add_argument("--freeze-backbone-at", type=int, default=0,
                    help="2b: from this step on (0-based; 0: never) the LM, SigLIP and the new parts that feed or read them stand still and "
                         "only run forward: no FAST, reasoning or ViT-head loss and no image-text batch. The action, video (or "
                         "--jepa-future) and value parts train on as before (V2.md, section 6f). To switch it on at a resume add "
                         "--allow-resume-changes")
    ap.add_argument("--backbone-cool-steps", type=int, default=0,
                    help="with --freeze-backbone-at: their learning rates fall to 0 along a half cosine over this many steps before it")
    ap.add_argument("--clip", type=float, default=1.0, help="the gradient clip (each of the two in --clip-mode split)")
    ap.add_argument("--clip-mode", default=None, choices=["joint", "split"],
                    help="joint: one clip over all trainable weights; split (default in pi1): one for the backbone "
                         "(LM, vision, projector, state, FAST, ViT head), one for the action expert (and video parts)")
    ap.add_argument("--grad-diag-every", type=int, default=100,
                    help="2b: every n steps, the gradient reaching the vision encoder from the FAST, ViT-head and "
                         "image-text losses, on a small slice (0 = off; does not change training)")
    ap.add_argument("--grad-diag-samples", type=int, default=8, help="examples per loss in that check")
    ap.add_argument("--eval-ema", type=float, default=None,
                    help="decay of a float32 EMA of the weights for evaluation, saved in checkpoints and final.pt "
                         "(default 0.999 in 2b, 0.9998 with --recipe v2, 0 = off; not the self-flow teacher's --ema-decay)")
    ap.add_argument("--eval-ema-every", type=int, default=10, help="update the evaluation EMA every n steps")
    ap.add_argument("--eval-ema-device", default="cpu", choices=["cpu", "model"],
                    help="where the evaluation EMA lives: cpu (default; no GPU memory) or next to the model")
    ap.add_argument("--vit-head-text", action=argparse.BooleanOptionalAction, default=None,
                    help="2b: condition the ViT action head on the instruction's cached SigLIP 2 text embedding "
                         "(default on in pi1 2b)")
    ap.add_argument("--vit-text-dropout", type=float, default=0.1,
                    help="share of training frames whose ViT head sees the null vector instead of the instruction")
    ap.add_argument("--crop-scale", type=float, nargs=2, default=None, help="2b training crop: area share range")
    ap.add_argument("--crop-ratio", type=float, nargs=2, default=None, help="2b training crop: shape ratio range")
    ap.add_argument("--fast-scale", type=float, default=10.0)
    ap.add_argument("--fast-dir", default=None, help="a fitted FAST tokenizer (default $OPI_DATA/derived/fast/...)")
    ap.add_argument("--fast-codes", default=None, help="precomputed FAST codes (fast_codes.py; default "
                    "$OPI_DATA/derived/fast_codes/<tokenizer folder>); 'none' encodes every chunk while loading")
    ap.add_argument("--no-image-aug", action="store_true",
                    help="2b: no crop and colour jitter on the robot training frames (validation never has them)")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile each LM and action-expert layer (dynamic shapes); checkpoints are unchanged")
    ap.add_argument("--no-checkpointing", action="store_true", help="do not recompute activations")
    ap.add_argument("--lm-checkpoint-skip", type=lambda x: x if x == "auto" else int(x), default=0,
                    help="the last n LM layers keep their activations instead of recomputing them: the same numbers, about 6 ms a step "
                         "less and 1 to 1.7 GiB more a layer at the 4B's launch batch (V2.md, section 6c). auto: n from the card's memory "
                         "at the start (auto_lm_skip), so that one command serves whichever card the job lands on")
    ap.add_argument("--lm-checkpoint-keep", type=int, default=0,
                    help="so many LM layers before those of --lm-checkpoint-skip keep the outputs of their MLP's gate and up products and recompute only the rest: "
                         "the same numbers, half of the matrix work of the second forward pass, about 0.6 GiB more a layer at the 4B's launch batch. "
                         "Compiled layers only (--fuse 1)")
    ap.add_argument("--two-backward", type=int, default=0, choices=[0, 1], help="1: a robot micro-batch's LM losses (FAST, reasoning, "
                    "ViT head) have their backward pass before the value and action experts start, so that the two sides' activations "
                    "are never in memory together (v2.Trainer.robot_loss, V2.md section 6e; the same gradients). It needs a v2 run "
                    "with --pack 1 whose quality token stays off")
    ap.add_argument("--sparse-last-lm", type=int, default=0, choices=[0, 1], help="1: in training, the last LM layer computes its "
                    "output projection and its MLP only at the tokens whose output a loss reads (needs --pack 1; the same numbers)")
    ap.add_argument("--varlen-lm", type=int, default=0, choices=[0, 1], help="1: the packed LM attends on its list of tokens without "
                    "padding (torch.nn.attention.varlen; needs --pack 1 and a GPU). The start checks it against the padded call, "
                    "and where it does not work the run says so and keeps the padded one")
    ap.add_argument("--lm-nograd-split", type=int, default=0, choices=[0, 1], help="1: the robot rows that no loss trains the LM or SigLIP on (value-only rows, "
                    "wrong instructions) run through both forward only, inside the same calls (lm_split.py, V2.md section 6h): the same gradients up to rounding. "
                    "--balance-ranks and --sort-buckets price them lower. Needs --pack 1 and a v2 run of stage 2b")
    ap.add_argument("--fuse-text-lm", type=int, default=0, choices=[0, 1], help="1: in a step with an image-text batch its rows run in the robot rows' own calls to SigLIP and "
                    "the LM, and share their backward pass, instead of a second pass through both (text_in.py, V2.md section 6i): the same losses, weights and gradients up to "
                    "rounding, one reduction less (and one gather, without --keep-gathered 1). More memory in those steps. Needs --pack 1 and a v2 run of stage 2b")
    ap.add_argument("--async-opt-sync", type=int, default=0, choices=[0, 1], help="1: nothing waits for the GPU between a step's backward pass and the optimiser: the losses and "
                    "gradient norms are read after it, a step whose gradient is not finite is left out by the fused AdamW kernel itself, on the GPU, and that kernel gets each "
                    "GPU's own shards (multigpu.LocalAdamW, V2.md section 6i). The same numbers; on several GPUs those of --fused-adamw")
    ap.add_argument("--flash-attn-impl", default="", choices=["", "FA3", "FA4"], help="the FlashAttention that PyTorch's own switch puts under every attention call "
                    "the bundled one takes (V2.md section 6h). FA4 needs the flash-attn-4 package and a Hopper or Blackwell GPU, FA3 its own build. The start checks "
                    "its outputs and gradients, and where that fails on any GPU the run says why and keeps the bundled one. Empty: nothing is touched. FA4 on several GPUs "
                    "needs OPI_ALLOW_FA4=1: in the drill of 1 January SigLIP's gradient norm was 36%% off with it, which the check at the start does not see")
    ap.add_argument("--no-length-groups", action="store_true",
                    help="keep the image-text micro-batches as drawn, not regrouped by length (same gradient, more padding)")
    ap.add_argument("--pack", type=int, default=None, choices=[0, 1], help="1: the sequences of a micro-batch run through "
                    "the LM without their padding (fast_lm.py); default 1 under --recipe v2, else 0")
    ap.add_argument("--fuse", type=int, default=None, choices=[0, 1], help="1: the LM's layers without padding and the experts' "
                    "layers as compiled functions (fast_lm.py; the start takes a minute or two longer); default: with --pack on a GPU")
    ap.add_argument("--fuse-vision", type=int, default=0, choices=[0, 1], help="1: with --fuse, SigLIP's layers compiled as "
                    "well (1.3%% of a step; the same numbers up to bf16 rounding)")
    ap.add_argument("--fast-experts", type=int, default=0, choices=[0, 1, 2], help="2: the value expert's layers are one compiled function and all else "
                    "stays, the masks too. 1: the action and value experts attend without a "
                    "mask tensor, so that FlashAttention takes the call, and with --fuse the value expert's layers are one compiled "
                    "function (fast_lm.unmask, V2.md section 6d). The same function: every token reads the same keys; bf16 rounding differs")
    ap.add_argument("--flow-draws", type=int, default=None, help="2b: K noise draws of every sample's action chunk in the one pass "
                    "of the action expert, their flow errors averaged (V2.md section 5l): the same expected gradient, less noise; "
                    "no other loss changes. May change at a resume; validation keeps one draw. Default 1, 4 under --recipe v2")
    ap.add_argument("--tau-strata", type=int, default=None, choices=[0, 1], help="1: 2b: the flow times of a micro-batch, and of a sample's "
                    "--flow-draws, are spread evenly over their distribution, which stays the same for each (vla.stratified_tau). Default 0, 1 under --recipe v2")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader workers per stream (-1: 3 on a GPU machine, 0 on a Mac)")
    ap.add_argument("--async-save", type=int, default=0, choices=[0, 1], help="1: checkpoints are copied to the CPU and written by a "
                    "thread while training goes on (multigpu.BackgroundSave; the same files). The run waits for the last one, and a "
                    "save that fails stops it at the next step's end. The copy needs the memory of one checkpoint until it is written")
    ap.add_argument("--device-prefetch", type=int, default=0, choices=[0, 1], help="1: a thread fetches the next step's batches and "
                    "copies them to the GPU while a step runs (batches.DeviceFeed; the same batches, bit for bit)")
    ap.add_argument("--wan-prefetch", type=int, default=0, choices=[0, 1], help="1: that thread also runs the frozen video encoder "
                    "on the next step's frames, on a GPU stream of its own (the same latents). Needs --device-prefetch 1; the encoder's "
                    "working memory (about 0.4 GB a frame of --video-encode-chunk) then comes on top of the step's")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--source-losses", type=int, default=0,
                    help="2b with v2 parts: every n steps, print and log the training losses of each robot source (flow, fast, vit, "
                         "value, video: means over its samples since the last time; value without the outcome weights). 0: never")
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--val-at-start", type=int, default=1, choices=[0, 1], help="0: no validation at step 0, whose model has not trained "
                    "yet (11 minutes on GPU 0 for the 4B run while 7 GPUs wait; --parallel-val 1 shares it out instead). The later ones stay")
    ap.add_argument("--val-samples", type=int, default=2048, help="2b: validation frames; 2a: held-out records")
    ap.add_argument("--val-batch", type=int, default=64)
    ap.add_argument("--val-fixed-every", type=int, default=None,
                    help="v2 loader: every n-th validation (step 0 and the last step too) also measures the fixed validation frames of "
                         "fixed_val.py, the same in every run and after a resume (0 = never; 5 with --recipe v2, so every "
                         "25,000 steps)")
    ap.add_argument("--val-fixed", default="256,500,512,64",
                    help="their numbers: frames per source, frames per value domain, wrist turns over 45 degrees in all, "
                         "frames per labelled source for the reasoning loss")
    ap.add_argument("--val-index", default=None,
                    help="take the fixed frames from this val-index.json of another run instead of choosing them")
    ap.add_argument("--gate-every", type=int, default=1, help="run the short gate check at every n-th validation (0 = never)")
    ap.add_argument("--gate-vqa", type=int, default=1000, help="questions in the short gate check during training")
    ap.add_argument("--gate-box", type=int, default=1000)
    ap.add_argument("--no-baseline", action="store_true",
                    help="2a: skip the projector-only gate scores (gate-baseline.json) at the step the LM starts")
    ap.add_argument("--swap-check", type=int, default=128,
                    help="2b: validation frames sampled again with another frame's instruction and another episode's "
                         "picture, to see whether the actions depend on them (0 = off)")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--sample-steps", type=int, default=10)
    ap.add_argument("--ckpt-every-min", type=float, default=60)
    ap.add_argument("--keep-ckpts", type=int, default=1,
                    help="several GPUs: how many checkpoints stay on the disk (1: ckpt/sharded alone; n: also the n - 1 before "
                         "it, as ckpt/sharded-step<step>; 94 GB each for the 4B run, and one more during a save)")
    ap.add_argument("--weights-every", type=int, default=None,
                    help="2b: every n steps, the weights and the evaluation EMA alone go to <out>/weights/step<step>.pt, in bfloat16, and "
                         "are never deleted (0 = never; 50000 with --recipe v2). The last step's are final.pt")
    ap.add_argument("--max-bad-steps", type=int, default=10,
                    help="a step whose gradient is not finite is left out (no optimiser step, no EMA); this many in a row stop "
                         "the run without a save, so the last checkpoint stays")
    ap.add_argument("--max-bad-samples", type=float, default=0.01,
                    help="samples that cannot be read are replaced by others of their source (batches.read_or_replace); stop "
                         "when they are more than this share of the samples of a log window (and more than 20)")
    ap.add_argument("--allow-resume-changes", action="store_true",
                    help="resume although the seed, the learning rates, the value settings or the robot mix differ from the "
                         "checkpoint's (a warning instead of a stop)")
    ap.add_argument("--allow-more-steps", action="store_true",
                    help="resume with a larger --steps than the checkpoint's run was to have, and with nothing else changed")
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--profile-from", type=int, default=0, help="time the parts of --profile-steps steps from this one on "
                    "(step_profile.py), then the waits for the GPU and one traced step; 0 = off")
    ap.add_argument("--profile-steps", type=int, default=10)
    ap.add_argument("--stop-at", type=int, default=0, help="save and stop at this step (resume tests)")
    ap.add_argument("--deterministic", action="store_true",
                    help="only operations that give the same bits on every run (slower), and an error at one that cannot: for the check that a "
                         "resumed run equals one that was not stopped. Without it two runs of the same command differ in the last digits")
    ap.add_argument("--ckpt-at", type=int, default=0, help="also save at this step and go on (resume tests)")
    ap.add_argument("--overfit", type=int, default=0, help="train on this many fixed examples per stream")
    ap.add_argument("--fetch", action="store_true", help="download the pinned weights and tokenizer (and the FAST code), "
                    "then stop; for a login node with internet before jobs on nodes without it")
    ap.add_argument("--high-text-weight", action="store_true",
                    help="2b: image-text loss weight at least 0.3 instead of 0.1 (--recipe v2 has more already), for when the gate scores drop by more than 5 points")
    ap.add_argument("--seed", type=int, default=0)
    vg = ap.add_argument_group("video prediction (stage 2b with --video; stage 3 of the plan)")
    vg.add_argument("--video", action="store_true", help="2b: also predict future Wan 2.1 latents in the action expert")
    vg.add_argument("--video-weight", type=float, default=0.1, help="weight of the video terms against the action loss")
    vg.add_argument("--video-motion-weight", type=float, default=0.0,
                    help="weigh the patches of the video loss by how much they change: 1 + this x (the patch's change from the current "
                         "frame over the sample's mean change, at most 4), then scaled to mean 1 in each sample. 0 (default): all alike. "
                         "The logged video losses and the checks stay unweighted (V2.md, section 5k)")
    vg.add_argument("--self-flow-weight", type=float, default=0.8,
                    help="gamma of the self-flow term inside the video terms (0 = off, no teacher)")
    vg.add_argument("--video-shift", type=float, default=3.0, help="shift of the video noise schedule towards noise")
    vg.add_argument("--video-mask-ratio", type=float, default=0.1, help="share of video tokens at self-flow's second time")
    vg.add_argument("--ema-decay", type=float, default=0.9999, help="the self-flow teacher's EMA decay (with a warm-up)")
    vg.add_argument("--no-video-context", action="store_true", help="no clean current-frame latent tokens")
    vg.add_argument("--action-adarms", action="store_true",
                    help="also give the action tokens the adaptive RMSNorm (pi-1 literally; changes the action path)")
    vg.add_argument("--no-expert-checkpointing", action="store_true",
                    help="with --video: keep the action expert's activations instead of recomputing them")
    vg.add_argument("--latent-stats-frames", type=int, default=4096, help="frames for the per-channel latent statistics")
    vg.add_argument("--val-video-samples", type=int, default=1024,
                    help="held-out frames with latents for the video checks (a v2 loader: shared evenly by its sources)")
    vg.add_argument("--video-debug-from", default=None,
                    help="a short debug run: start every non-video part from this stage-2b checkpoint (not the comparison run)")
    vg.add_argument("--video-all", type=int, default=None,
                    help="run v2 with a v2 loader: 1 = every robot source gets video targets, Bridge's from the latent "
                         "cache, the others' as frames encoded by the frozen Wan VAE on each GPU in the step (V2.md, "
                         "section 5c); 0 = Bridge only (default 1 with --recipe v2, else 0)")
    vg.add_argument("--video-augment", type=int, default=None, choices=[0, 1],
                    help="with --video-all 1 and a v2 loader: 1 = the clean video frame and the targets get the crop and jitter "
                         "of the picture the model sees, and Bridge comes as frames too; 0 = the stored frames, Bridge from the "
                         "latent cache (before 25 Dec; default 1 with --recipe v2, else 0)")
    vg.add_argument("--video-encoder", default="auto", choices=["auto", "wan", "tiny"],
                    help="the encoder of those frames: wan (P8's; weights from p8_latents.py --fetch) or a tiny fixed "
                         "stand-in; auto = tiny with --smoke, else wan")
    vg.add_argument("--video-encoder-dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"],
                    help="auto: float16 on a GPU, as P8 made the Bridge cache; float32 on the CPU")
    vg.add_argument("--video-encode-chunk", type=int, default=8,
                    help="frames per encoder call; bounds its working memory (0.11 GiB a frame in float16 on an H100). 32 is "
                         "10 ms a step faster than 8 and moves a latent by one rounding step of float16 at most")
    vg.add_argument("--fuse-encoder", type=int, default=0, choices=[0, 1],
                    help="1: the Wan encoder's one-frame path as one compiled channels-last function (video_encoder.FusedWan); the same "
                         "latents up to float16 rounding")
    vg.add_argument("--latent-stats", default=None, choices=["bridge", "per_source"],
                    help="the statistics the frame-borne sources' latents are normalised with: per_source = each "
                         "source's own (its store's meta/latent_stats.json, source_latent_stats.py; Bridge keeps the "
                         "latent cache's, as in stage 3), bridge = the latent cache's for every source (before 24 Dec). "
                         "Default per_source with --recipe v2, else bridge")
    vg.add_argument("--latent-check-frames", type=int, default=64,
                    help="at start, encode this many frames per source and compare their latent statistics with the "
                         "training ones (0 = off)")
    wg = ap.add_argument_group("run v2 (stage 2b; all off in v1; --recipe v2 turns them on)")
    wg.add_argument("--history", type=int, default=None, help="past frames, 1 s apart (0 = current frame only; at most 5)")
    wg.add_argument("--history-tokens", type=int, default=None, help="image tokens per past frame: 64, 16 or 4")
    wg.add_argument("--history-grad", action="store_true", help="train the vision encoder on past frames too (default: no graph)")
    wg.add_argument("--history-dropout", type=float, default=0.2, help="share of samples that see 0 to 4 past frames")
    wg.add_argument("--frame-dropout", type=float, default=0.1, help="chance of dropping each past frame")
    wg.add_argument("--wrist", type=int, default=0, choices=[0, 1],
                    help="1: the wrist camera's current frame as its own 'Wrist camera:' block of image tokens after "
                         "the external one, where the v2 loader has a wrist view, and for a two-arm robot a left and a right "
                         "block of full size (V2.md, section 5e); 0 (default, also "
                         "under --recipe v2 until the wrist sidecars are packed): no wrist view, the run of before")
    wg.add_argument("--wrist-dropout", type=float, default=None,
                    help="with --wrist 1: share of training samples whose wrist views are left out, all at once (never the external "
                         "view; 0.15 with --recipe v2, else 0)")
    wg.add_argument("--reasoning", type=int, default=None, help="1: reasoning text in the robot sequences (P13 format)")
    wg.add_argument("--reason-weight", type=float, default=0.8, help="weight of the reasoning text loss")
    wg.add_argument("--reason-denom", type=float, default=0.0,
                    help="divide the reasoning text loss by this fixed number of written tokens (about a step's mean, over all GPUs: "
                         "n_reason_mean in the log), so that a step with little text does not weigh each token more; 0 (default): by the step's own number")
    wg.add_argument("--drop-context-text", type=int, default=0, choices=[0, 1],
                    help="1: a training sample between two reasoning labels, which writes nothing, trains without the older label's text "
                         "(NoContextText), as the robot acts with reasoning off; 0 (default): it reads that text")
    wg.add_argument("--so100-state-jitter", type=float, default=0.0,
                    help="move and stretch the arm joints of an SO-100/101 training sample's state by so many times the spread between public arms "
                         "(so100_aug.py; 1 is the measured size); the targets stay exact. 0 (default): as recorded")
    wg.add_argument("--so100-mirror", type=float, default=0.0,
                    help="mirror an SO-100/101 training sample left to right with this probability: every picture, and the sign of shoulder_pan and "
                         "wrist_roll (so100_aug.py; 0.5 is the setting to try); 0 (default): as recorded")
    wg.add_argument("--so100-cam-drop", type=float, default=0.0,
                    help="black out the main camera of an SO-100/101 training sample that has a wrist view with this probability, so that the policy also learns to "
                         "act by the wrist camera alone (so100_aug.py; try 0.2; needs --wrist 1); 0 (default): as recorded")
    wg.add_argument("--reason-split", type=float, nargs=3, default=None, metavar=("FULL", "SUBTASK", "NONE"),
                    help="how a labelled robot sample trains: shares with the full text, the subtask only and no text (default 0.5 0.25 0.25; 0.65 0.30 0.05 with --recipe v2 at stage 2b)")
    wg.add_argument("--corrupt-memory", type=float, default=0.15, help="share of task steps with a corrupted input memory")
    wg.add_argument("--reasoning-parquet", default=None, help="P13's reasoning.parquet (with --v2-data bridge)")
    wg.add_argument("--value", type=int, default=None, help="1: the value expert (V and Q, distributional TD)")
    wg.add_argument("--value-weight", type=float, default=1.0)
    wg.add_argument("--value-width", type=int, default=512, help="the value expert's width (512: about 0.15B)")
    wg.add_argument("--value-mlp", type=int, default=1536)
    wg.add_argument("--value-ema", type=float, default=0.999, help="decay of the value expert's slow copy")
    wg.add_argument("--value-step", type=float, default=0.8, help="the TD step in seconds (4 actions at 5 Hz)")
    wg.add_argument("--value-scale", type=float, default=50.0,
                    help="seconds: returns (-1 per second left) are divided by this and clipped to [-1, 0]")
    wg.add_argument("--fail-penalty", type=float, default=25.0, help="seconds added to the time to go at a failed end")
    # Stage 5's guards against shortcuts (V2.md, section 5b). Unset: v2's behaviour before 21 Dec
    # (v2.STAGE5_OLD); --recipe v2 sets v2.STAGE5_V2.
    wg.add_argument("--value-fail-share", type=float, default=None,
                    help="share of the value weight on real failures among real samples (0 = no reweighting)")
    wg.add_argument("--value-sim-fail-share", type=float, default=None,
                    help="the same for simulated practice runs (0.5: as many failures as successes)")
    wg.add_argument("--wrong-instruction", type=float, default=None,
                    help="share of value samples given another instruction of their source, trained towards failure")
    wg.add_argument("--demo-wrong-text-rate", type=float, default=-1.0,
                    help="the same share for ordinary robot demonstrations alone, whose swapped samples train no policy; the value loss "
                         "weighs them so that it expects what it does at --wrong-instruction (-1: no share of their own)")
    wg.add_argument("--return-norm", default=None, choices=["fixed", "per_key"],
                    help="fixed: returns in seconds / --value-scale; per_key: time to go in units of the typical "
                         "successful episode of the same source and task")
    wg.add_argument("--return-alpha", type=float, default=None, help="per_key: the return of a typical success at its start")
    wg.add_argument("--return-fail", type=float, default=None, help="per_key: the extra return at a failed end")
    wg.add_argument("--adv-key", default=None, choices=["source", "source_task"],
                    help="rank advantages within their source, or within (source, task) once a task has 32 of them")
    wg.add_argument("--fail-policy", default=None, choices=["bc", "none", "low_q"],
                    help="failures and value-only sources: bc (train the policy as any sample), none (value only), "
                         "low_q (the policy only at q in (0, --fail-q-max]; only with the quality token on). Default none with --recipe v2")
    wg.add_argument("--fail-q-max", type=float, default=None)
    wg.add_argument("--value-memory", type=int, default=None, choices=[0, 1],
                    help="1: the value expert also reads the input memory (before 26 Dec). Only demonstrations have one, so it tells "
                         "V the outcome (default 0 with --recipe v2, else 1)")
    wg.add_argument("--quality", type=int, default=None, help="1: the quality token (the advantage quantile q)")
    wg.add_argument("--quality-start", type=int, default=None,
                    help="q stays 0 before this step (with --fail-policy low_q failures keep their low q; default 750001 with --recipe v2, so never in the launch run, else 1000)")
    wg.add_argument("--act-dim", type=int, default=None, help="shared action and state size (7 = Bridge, v1)")
    wg.add_argument("--pad-mask", type=int, default=None,
                    help="1: padded action steps are no attention key (action and value experts) and video "
                         "targets past the episode's end weigh 0 (default 1 with --recipe v2, else 0)")
    wg.add_argument("--action-latent", type=int, default=None, choices=[0, 1],
                    help="1: the action tokens read the clean latent of the current frame, never a noisy or future one "
                         "(V2.md, section 5g; default 1 with --recipe v2 and video on every robot, else 0)")
    wg.add_argument("--clean-latent-dropout", type=float, default=None,
                    help="share of the samples with an action loss whose actions do not see that latent, by the draw number "
                         "(default 0.15 with --recipe v2 and --action-latent 1, else 0)")
    wg.add_argument("--video-clean-actions", type=float, default=None,
                    help="share of video samples whose video tokens read the true actions instead of the noisy ones "
                         "(default 0.5 with --action-latent 1, else 0)")
    wg.add_argument("--video-blind-text", type=float, default=None,
                    help="share of those whose video tokens see neither the instruction nor any text (default 0.5, same)")
    wg.add_argument("--state-clip", type=float, default=None,
                    help="clip the scaled state (p01 ... p99 is -1 ... 1) at this size; saved in the checkpoint, and sim_server.py "
                         "serves with it (default 5 with --recipe v2, else 1)")
    wg.add_argument("--action-clip", type=float, default=None,
                    help="the same for the scaled arm actions; the FAST tokenizer must be fitted with the same value "
                         "(default 2 with --recipe v2, else 1)")
    wg.add_argument("--v2-data", default="bridge", help="robot samples for v2: bridge, or <module>:<function>")
    wg.add_argument("--no-video", action="store_true", help="--recipe v2 without video prediction")
    ug = ap.add_argument_group("run v2's upgrades of 24 Dec (V2.md, section 5d; each off outside --recipe v2, "
                               "on in it but --frame-importance)")
    ug.add_argument("--expert-width", type=int, default=None,
                    help="the action expert's width (default 1,024; 1,280 with --recipe v2, VLAFlow's)")
    ug.add_argument("--expert-mlp", type=int, default=None,
                    help="the action expert's MLP width (default the LM's own; 3,840 with --recipe v2)")
    ug.add_argument("--value-clip", type=float, default=None,
                    help="clip the value expert's gradient on its own at this norm, apart from the action expert's "
                         "(0 = in the action expert's clip, as before; 1 with --recipe v2)")
    ug.add_argument("--instruction-dropout", type=float, default=None,
                    help="share of demonstration samples trained with an empty instruction, for language "
                         "classifier-free guidance (no value or reasoning target on them; 0.1 with --recipe v2)")
    ug.add_argument("--action-negatives", type=float, default=None,
                    help="share of value samples that also bring a perturbed copy of their action chunk, trained "
                         "as a failure in Q only (0.25 with --recipe v2)")
    ug.add_argument("--action-noise", type=float, default=None,
                    help="scale of those perturbations in normalised action units (default v2.NEG_NOISE)")
    ug.add_argument("--frame-importance", action="store_true",
                    help="FrameSkip (arXiv 2605.13757) on behaviour-cloning sources: after --fi-warmup steps on every "
                         "frame, 5 of each 6 steps draw only the top --fi-ratio frames of each episode (scores from "
                         "stages/06-v2-data/frame_importance.py); never SOAR or practice runs, the last chunk of an episode, TD partners or reasoning steps")
    ug.add_argument("--fi-ratio", type=float, default=0.2, help="share of each episode's frames kept (FrameSkip's r)")
    ug.add_argument("--fi-warmup", type=int, default=5000, help="steps on every frame first (FrameSkip: 5,000)")
    ug.add_argument("--fi-cycle", type=int, default=6, help="one full-frame step in every n (FrameSkip: 1 in 6)")
    ug.add_argument("--fi-draw", default="snap", choices=["snap", "uniform"],
                    help="snap: a drawn frame moves forward to the next kept frame of its episode (FrameSkip); "
                         "uniform: every kept frame equally often")
    ug.add_argument("--turn-boost", type=float, default=1.0,
                    help="chunks in which the wrist turns more than --turn-deg are drawn this many times as often as the "
                         "others of their source; the sources' shares stay (v2_frames.TurnDraws). 1: off")
    ug.add_argument("--turn-deg", type=float, default=45.0, help="a large wrist turn, in degrees (--turn-boost, and the start-up log)")
    ug.add_argument("--cooldown-frac", type=float, default=None,
                    help="the last part of the run (of --steps) on the v2 loader's cool-down mix: the same robot shares, "
                         "value pool at 4%%, human video at 4.5%%, more reasoning (v2_frames.V2Mix.cooldown); the learning rates fall over the same "
                         "steps unless --decay-frac says otherwise. 0: none. 0.12 under --recipe v2")
    ug.add_argument("--cooldown-wrist-dropout", type=float, default=0.05, help="--wrist-dropout during the cool-down")
    ug.add_argument("--allow-mix-drift", action="store_true",
                    help="start although the v2 loader's shares have drifted from the approved mix (a source above 1.5 "
                         "times its share or a group above 1.25 times: stores missing; v2_frames.check_drift)")
    ug.add_argument("--allow-stitched-wrists", action="store_true",
                    help="with --wrist 1: start although some two-arm stores still have both wrist views in one old picture, 128 "
                         "columns each (v2_frames.check_stitched)")
    ug.add_argument("--hide-stitched-wrists", action="store_true",
                    help="with --wrist 1: train those stores without a wrist view until they have their wrist pairs, instead of on the "
                         "stretched halves of that picture (or OPI_V2_HIDE_STITCHED_WRISTS=1; load_options.py). Rows with a pair keep both views")
    JF.add_arguments(ap)
    DQ.add_arguments(ap)
    FP.add_arguments(ap)
    FR.add_arguments(ap)
    pg = ap.add_argument_group("practice in the simulator (stage 5; stage5.py, V2.md section 5m)")
    pg.add_argument("--init-weights", default=None,
                    help="2b: start a new run (step 0, a fresh optimiser) from every weight of this stage-2b final.pt, weights/step<N>.pt or "
                         "ckpt/latest.pt: its evaluation EMA if it has one. The settings that shape the model must be the same")
    pg.add_argument("--init-raw", action="store_true", help="with --init-weights: its raw weights, not its evaluation EMA")
    pg.add_argument("--practice-root", default=None, help="packed practice data (stage5.py pack); the run is then marked sim_data and not published")
    pg.add_argument("--practice-share", type=float, default=0.5, help="share of the robot draws that are practice steps")
    pg.add_argument("--practice-demo-share", type=float, default=0.4,
                    help="share of those that are scripted demonstrations (all of them, as long as there is nothing else, and none without any)")
    pg.add_argument("--practice-rounds", type=int, default=2, help="how many of the latest rounds to train on")
    pg.add_argument("--no-video-data", action="store_true",
                    help="with --video and --init-weights: keep the video parts, but no latent cache, no teacher and no video loss. Actions that "
                         "read the clean current frame (--action-latent) still get it, from the frozen encoder, and its input parts still train")
    pg.add_argument("--turn-share", type=float, default=0.0,
                    help="this share of Bridge's draws comes from episodes whose wrist turns by more than 45 degrees before the grasp (0: as the "
                         "data has them). Bridge alone or Bridge in the v2 loader; not with --turn-boost")
    pg.add_argument("--merged-final", action="store_true",
                    help="final.pt holds the evaluation EMA as the weights too, and the last full checkpoint goes: a short run's files take a quarter of the disk")
    pg.add_argument("--keep-free-gb", type=float, default=0,
                    help="with --merged-final on one GPU: a full checkpoint that would leave less than this free on the disk is not written (0: always)")
    ap.add_argument("--smoke", action="store_true",
                    help="laptop test: small random models of the same classes, a made-up data root, a few short steps")
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--publish-every-min", type=float, default=60)
    mg = ap.add_argument_group("several GPUs (multigpu.py; FSDP2)")
    mg.add_argument("--gpus", type=int, default=1,
                    help="GPUs of this machine: the script starts one process per GPU (torch.distributed.run). --batch "
                         "and --text-batch stay the whole step's; --micro-batch is per GPU")
    mg.add_argument("--balance-ranks", type=int, default=0, choices=[0, 1],
                    help="1 (a v2 loader): each step's draws are shared out by their estimated cost, so that the GPUs finish together "
                         "(batches.RankBalance, V2.md section 6c); 0: consecutive slices. The step's samples are the same")
    mg.add_argument("--sort-buckets", type=int, default=0, choices=[0, 1],
                    help="1 (a v2 loader, one micro-batch a GPU): each step's draws are shared out by length, so that a GPU pads less, "
                         "with as many rows a GPU as make the shares cost the same (batches.SortBuckets, V2.md section 6d). The step's "
                         "samples, their weights, their action negatives and outcome weights are those of the same command without it")
    mg.add_argument("--sort-buckets-cap", type=float, default=1.5,
                    help="with --sort-buckets 1: no GPU gets more than this many times the rows of an even share (1.5: 48 at 32 a GPU), "
                         "which bounds its memory. The step's samples and its gradient do not depend on it. OPI_TEST_FULL_BUCKET=1 gives "
                         "one GPU that many of the longest rows in every step, to try the memory before a run")
    mg.add_argument("--keep-gathered", type=int, default=0, choices=[0, 1],
                    help="1: in a step that runs the LM and the vision encoder more than once (an image-text step), their gathered weights stay until the last "
                         "backward pass, so they are gathered once (multigpu.Shards.hold; the same numbers). About 7.4 GiB more at the 4B while the experts of such a step run")
    mg.add_argument("--prefetch-fsdp", type=int, default=0, choices=[0, 1],
                    help="1: the weights' gathers start ahead of the layers that need them: two units ahead in the forward pass, and "
                         "all of them right after the optimiser step (multigpu.Shards; the same numbers bit for bit)")
    mg.add_argument("--fused-adamw", action="store_true",
                    help="AdamW in one kernel a group on several GPUs too, as on one GPU (the same update up to rounding)")
    mg.add_argument("--parallel-val", type=int, default=0, choices=[0, 1],
                    help="1: every GPU measures its share of the validation batches and of the gate check's questions, where GPU 0 "
                         "measures them all while the others wait (batches.Share, V2.md section 6e). The same numbers bit for bit")
    mg.add_argument("--reshard-after-forward", action="store_true",
                    help="free each layer's gathered weights after its forward pass (less memory, one more gather)")
    mg.add_argument("--dist-timeout-min", type=float, default=180,
                    help="how long a GPU waits for the others (GPU 0 validates alone while they wait)")
    mg.add_argument("--dry-run-memory", action="store_true",
                    help="build the full-size model on the meta device, print the weights, gradients and Adam moments "
                         "per GPU for --gpus, then stop (no download, no GPU)")
    a = ap.parse_args(argv)
    a.tiny = a.smoke or bool(os.environ.get("OPI_SYSPROBE")) and os.environ.get("OPI_SYSPROBE_TINY") == "1"      # sysprobe.py's trial: a tiny model on the real batches
    a.projector = a.projector or V.LMS[a.lm]["projector"]
    if a.text_max_len is None:      # the same room for text whatever the image takes
        a.text_max_len = 2 + V.PROJECTOR_TOKENS[a.projector] + (94 if a.smoke else 318)
    if (a.init_weights or a.practice_root or a.turn_share) and a.stage != "2b":
        ap.error("--init-weights, --practice-root and --turn-share belong to stage 2b")
    if a.init_weights and (a.init or a.video_debug_from):
        ap.error("--init-weights does not go with --init or --video-debug-from")
    if a.init_raw and not a.init_weights:
        ap.error("--init-raw belongs to --init-weights")
    if a.practice_root and (a.overfit or a.frame_importance):
        ap.error("--practice-root does not go with --overfit or --frame-importance")
    if a.practice_root and not (0.01 <= a.practice_share <= 0.99 and 0 <= a.practice_demo_share <= 1 and a.practice_rounds >= 0):
        ap.error("--practice-share lies between 0.01 and 0.99, --practice-demo-share between 0 and 1, --practice-rounds is 0 or more")
    if a.turn_share and (not 0.01 <= a.turn_share <= 0.99 or a.overfit or a.frame_importance or a.turn_boost != 1):
        ap.error("--turn-share is 0 (off) or between 0.01 and 0.99, without --overfit, --frame-importance or --turn-boost")
    a.sim_data = bool(a.practice_root)      # also from the weights it starts from (stage5.load_weights) or its own checkpoint
    if a.practice_root:
        a.no_publish = True
    DQ.settle_sim(a)                        # so101_sim in the mix
    if (a.video or a.video_debug_from) and a.stage != "2b":
        ap.error("--video belongs to stage 2b")
    if a.video_debug_from:
        a.video = True
    if a.smoke:      # small settings, unless given on the command line
        for k, v in {**SMOKE, **(SMOKE_2B if a.stage == "2b" else {})}.items():
            if getattr(a, k) == ap.get_default(k):
                setattr(a, k, v)
        a.no_publish = True
        a.data_root = a.data_root or str(V.REPO / "outputs" / "smoke" / "data")
        a.page_out = a.page_out or str(V.REPO / "outputs" / "smoke" / "run-page")
        if a.stage == "2b" and a.init is None and not a.init_weights:
            a.init = "none"
    if a.cooldown_frac is not None and a.decay_frac is None:
        a.decay_frac = a.cooldown_frac
    if a.text_ratio is not None and (a.text_every is not None or a.stage != "2b"):
        ap.error("--text-ratio sets --text-every: give one of them" if a.stage == "2b" else "--text-ratio belongs to stage 2b")
    given_every = a.text_every is not None
    for k, v in DEFAULTS[a.recipe][a.stage].items():
        if getattr(a, k) is None and not (k == "text_ratio" and given_every) and not (k == "text_every" and a.text_ratio is not None):
            setattr(a, k, v)
    a.cooldown_frac = a.cooldown_frac or 0.0
    if not 0.0 <= a.cooldown_frac < 1.0 or not 0.0 <= a.cooldown_wrist_dropout < 1.0:
        ap.error("--cooldown-frac and --cooldown-wrist-dropout must be in [0, 1)")
    if a.recipe == "v2" and a.stage == "2b":      # stage 5's guards (v2.STAGE5_V2; V2.md, section 5b)
        import v2 as W
        for k, v in W.STAGE5_V2.items():
            if getattr(a, k) is None:
                setattr(a, k, v)
        if a.pad_mask is None:
            a.pad_mask = 1
        if a.video_all is None:
            a.video_all = 1
        for k, v in V2_UPGRADES.items():
            if getattr(a, k) is None:
                setattr(a, k, v)
        if a.wrist_dropout is None:
            a.wrist_dropout = V2_WRIST_DROPOUT
    if a.demo_wrong_text_rate != -1 and not (0 < a.demo_wrong_text_rate <= (a.wrong_instruction or 0) and a.stage == "2b" and a.value):
        ap.error("--demo-wrong-text-rate is -1 (off), or above 0 and at most --wrong-instruction, at stage 2b with --value 1")
    if a.reason_split is not None or a.reasoning:
        import v2 as W
        try:
            a.reason_split = W.reason_split(a.reason_split)
        except ValueError as e:
            ap.error(f"--reason-split: {e}")
    if not (math.isfinite(a.reason_denom) and a.reason_denom >= 0):
        ap.error("--reason-denom is 0 (off) or a number of tokens above 0")
    if (a.reason_denom or a.drop_context_text) and not (a.stage == "2b" and a.reasoning):
        ap.error("--reason-denom and --drop-context-text need stage 2b with --reasoning 1")
    if a.video_motion_weight < 0:
        ap.error("--video-motion-weight must be 0 or more")
    if a.freeze_backbone_at < 0 or a.backbone_cool_steps < 0:
        ap.error("--freeze-backbone-at and --backbone-cool-steps are 0 (off) or a number of steps")
    if a.freeze_backbone_at and a.stage != "2b":
        ap.error("--freeze-backbone-at belongs to stage 2b (2a trains nothing but the backbone)")
    if a.backbone_cool_steps > a.freeze_backbone_at:
        ap.error("--backbone-cool-steps needs --freeze-backbone-at, and at most as many steps as there are before it")
    a.weight_decay = a.weight_decay or 0.0
    a.val_fixed_every, a.weights_every = a.val_fixed_every or 0, a.weights_every or 0
    if a.weight_decay < 0:
        ap.error("--weight-decay must be 0 or more")
    if a.turn_boost < 1 or not 0 < a.turn_deg < 180:
        ap.error("--turn-boost is 1 (off) or more, --turn-deg between 0 and 180")
    if a.turn_boost > 1 and (a.stage != "2b" or a.v2_data == "bridge" or a.frame_importance or a.overfit):
        ap.error("--turn-boost needs stage 2b on the v2 loader, without --frame-importance or --overfit")
    a.state_clip = 1.0 if a.state_clip is None else a.state_clip
    if a.state_clip < 1:
        ap.error("--state-clip must be at least 1")
    a.action_scale = "range"          # not a flag: how the arm's movements are scaled, $OPI_V2_ACTION_SCALE as the v2 loader reads it
    if a.stage == "2b" and (a.recipe == "v2" or a.v2_data != "bridge" or a.init_weights and v2_settings(a) is not None):          # a v1 run never reads it
        sys.path.append(str(HERE.parent / "06-v2-data"))
        import load_options
        try:
            a.action_scale = load_options.action_scale(os.environ.get("OPI_V2_ACTION_SCALE"))
        except ValueError as e:
            ap.error(str(e))
    a.action_clip = 1.0 if a.action_clip is None else a.action_clip
    if a.action_clip < 1:
        ap.error("--action-clip must be at least 1")
    if a.wrist_dropout is None:
        a.wrist_dropout = 0.0
    if not 0.0 <= a.wrist_dropout < 1.0:
        ap.error("--wrist-dropout must be in [0, 1)")
    if a.wrist:                      # not a flag: how this code shows the wrist cameras, for the checkpoint
        import v2 as W
        a.wrist_layout = W.WRIST_LAYOUT
    if a.wrist and a.stage != "2b":
        ap.error("--wrist belongs to stage 2b (stage 2a stays single-image)")
    if a.video_all is None:
        a.video_all = 0
    if a.latent_stats is None:
        a.latent_stats = "per_source" if a.recipe == "v2" and a.stage == "2b" else "bridge"
    for k in ("value_clip", "instruction_dropout", "action_negatives"):      # off outside --recipe v2
        if getattr(a, k) is None:
            setattr(a, k, 0.0)
    if a.frame_importance and a.stage != "2b":
        ap.error("--frame-importance belongs to stage 2b")
    if a.quality_start is None:      # recipe v2 sets 750,001, never (V2.md, section 5); 1000 outside it
        a.quality_start = 1000
    if a.freeze_backbone_at and a.quality and a.freeze_backbone_at <= a.quality_start < (a.steps or 5000):
        ap.error("--quality-start falls after --freeze-backbone-at: the quality input would never train")
    if a.recipe == "v2" and a.stage == "2b" and not a.no_video:
        a.video = True
    JF.settle_arguments(a, ap.error)
    # The clean current-frame latent as an input of the actions (V2.md, section 5g): it needs the video
    # parts' clean tokens, and a latent for every robot, as the policy server gives it one.
    coupled = bool((a.video or a.jepa_future) and a.video_all) and a.v2_data != "bridge"
    if a.no_video_data and not (a.video and a.init_weights):
        ap.error("--no-video-data needs --video and --init-weights")
    if a.video_augment and not coupled and not a.no_video_data:
        ap.error("--video-augment 1 needs --video, --video-all 1 and a v2 loader")
    if a.video_augment is None:
        a.video_augment = int(a.recipe == "v2" and coupled)
    can = (bool(a.video) and not a.no_video_context and a.stage == "2b" and v2_settings(a) is not None and (a.v2_data == "bridge" or bool(a.video_all)))
    if a.action_latent is None:
        a.action_latent = int(a.recipe == "v2" and can)
    if a.action_latent and not can:
        ap.error("--action-latent 1 needs a run-v2 stage 2b with --video, its clean current-frame tokens (no "
                 "--no-video-context) and, with a v2 loader, --video-all 1")
    if a.clean_latent_dropout is None:
        a.clean_latent_dropout = 0.15 if a.recipe == "v2" and a.action_latent else 0.0
    if not 0.0 <= a.clean_latent_dropout < 1.0 or (a.clean_latent_dropout and not a.action_latent):
        ap.error("--clean-latent-dropout must be in [0, 1), and above 0 only with --action-latent 1")
    for k in ("video_clean_actions", "video_blind_text"):
        if getattr(a, k) is None:
            setattr(a, k, 0.5 if a.action_latent else 0.0)
    SA.settle_arguments(a, ap.error)
    DQ.settle_arguments(a, ap.error)
    FP.settle_arguments(a, ap.error)
    FR.settle_arguments(a, ap.error)
    if a.stage == "2a" and any(getattr(a, k) for k in ("history", "reasoning", "value", "quality", "act_dim")):
        ap.error("the v2 flags belong to stage 2b")
    if a.pack is None:
        a.pack = int(a.recipe == "v2")
    a.crop_scale, a.crop_ratio = tuple(a.crop_scale), tuple(a.crop_ratio)
    if a.vit_head_text and a.stage != "2b":
        ap.error("--vit-head-text belongs to stage 2b")
    a.flow_draws = 1 if a.flow_draws is None else a.flow_draws
    a.tau_strata = a.tau_strata or 0
    if a.flow_draws < 1:
        ap.error("--flow-draws must be 1 or more")
    if (a.flow_draws > 1 or a.tau_strata) and a.stage != "2b":
        ap.error("--flow-draws and --tau-strata belong to stage 2b (2a has no flow loss)")
    if a.flow_draws > 1 and a.action_adarms:
        ap.error(f"--flow-draws {a.flow_draws} with --action-adarms is not built: add --flow-draws 1")
    if a.flow_draws > 5 and a.fast_experts == 1:
        ap.error(f"--fast-experts tells 8 groups of tokens apart, and 3 are the video's: --flow-draws 5 at most, not {a.flow_draws}")
    if a.merged_final and not a.eval_ema:
        ap.error("--merged-final needs --eval-ema")
    if a.high_text_weight:
        a.text_weight = max(a.text_weight, 0.3)
    a.text_batch = a.text_batch or a.batch
    if a.text_ratio is not None:
        every = a.text_batch / (a.batch * a.text_ratio) if a.text_ratio > 0 else 0
        a.text_every = round(every)
        if a.text_every < 1 or abs(every - a.text_every) > 1e-6 * every:
            ap.error(f"--text-ratio {a.text_ratio:g} with batches of {a.batch} robot and {a.text_batch} image-text samples is an "
                     f"image-text batch every {every:g} steps, which must be a whole number (1, 0.5, 0.25, 0.2, ...)")
    if a.text_every < 1:
        ap.error("--text-every must be at least 1")
    # Crop and colour jitter on the robot training frames: 2b only, and not in the overfitting check.
    a.image_aug = a.stage == "2b" and not a.no_image_aug and not a.overfit
    a.text_micro_batch = a.text_micro_batch or a.micro_batch
    a.run_id = a.run_id or (f"s{a.stage}{'-v2' if a.recipe == 'v2' else ''}{'-video' if a.video else '-jepa' if a.jepa_future else ''}-{a.lm}-"
                            f"{'smoke' if a.smoke else 'test'}")
    a.world = MG.world_size(a.gpus)
    if a.flash_attn_impl == "FA4" and max(a.world, a.gpus) > 1 and os.environ.get("OPI_ALLOW_FA4") != "1":
        ap.error("--flash-attn-impl FA4 on several GPUs: on 8 H100s SigLIP's gradient norm at step 1 was 54.8 with it and about 40.3 without (1 January), and nobody "
                 "knows why. Leave it out, or set OPI_ALLOW_FA4=1 for a test")
    if a.overfit:      # on several GPUs each takes its share of the fixed examples
        a.batch = a.text_batch = a.overfit
        a.micro_batch = a.text_micro_batch = max(1, a.overfit // a.world)
    for big, small in ((a.batch, a.micro_batch), (a.text_batch, a.text_micro_batch)):
        if big % small:
            ap.error("a batch must be a whole number of micro-batches")
    if "WORLD_SIZE" in os.environ and a.gpus > 1 and a.world != a.gpus:
        ap.error(f"--gpus {a.gpus} in a job of {a.world} processes")
    if a.world > 1:
        for big, small in ((a.batch, a.micro_batch), (a.text_batch, a.text_micro_batch)):
            if big % (small * a.world):
                ap.error(f"on {a.world} GPUs a batch of {big} gives {big / a.world:g} samples per GPU, not a whole "
                         f"number of micro-batches of {small} (--micro-batch and --text-micro-batch are per GPU)")
        if a.value and (a.batch // a.world) % 2:
            ap.error("with --value each GPU's share of the batch must be even (TD pairs stay on one GPU)")
        a.grad_diag_every = 0      # the vision-gradient check runs on one GPU only
    for k in ("two_backward", "sparse_last_lm", "varlen_lm", "lm_nograd_split", "fuse_text_lm"):
        if getattr(a, k) and not a.pack:
            ap.error(f"--{k.replace('_', '-')} needs the packed LM (--pack 1)")
    if a.lm_nograd_split and (a.stage != "2b" or v2_settings(a) is None):
        ap.error("--lm-nograd-split belongs to a v2 run of stage 2b: only there do the experts read the LM behind a stop-gradient on rows without its losses")
    if a.fuse_text_lm and (a.stage != "2b" or v2_settings(a) is None):
        ap.error("--fuse-text-lm belongs to a v2 run of stage 2b: only there is a robot batch whose LM pass the image-text rows can join")
    if a.two_backward:
        s = v2_settings(a) if a.stage == "2b" else None
        if s is None:
            ap.error("--two-backward belongs to a v2 run of stage 2b: only there do the experts read a finished LM pass")
        if a.quality and (a.quality_start < (a.steps or 5000) or s.get("fail_policy", "bc") == "low_q"):
            ap.error(f"--two-backward needs the quality token off all run (--quality-start at or past --steps, and no low_q failures): "
                     f"from step {a.quality_start} on the LM's input depends on the advantages, so the value expert has to run before it")
    if a.parallel_val and (a.world < 2 or a.stage == "2b" and v2_settings(a) is None):
        ap.error("--parallel-val belongs to several GPUs (--gpus), in stage 2a or a v2 run of stage 2b")
    if a.wan_prefetch and not (a.device_prefetch and a.stage == "2b" and v2_settings(a) is not None and a.video and a.video_all
                               and a.v2_data != "bridge"):
        ap.error("--wan-prefetch needs --device-prefetch 1 and a v2 run whose video targets come as frames (--video, any source "
                 "but Bridge, --video-all 1): otherwise there is nothing to encode ahead")
    if a.lm_checkpoint_skip != "auto" and a.lm_checkpoint_skip < 0:
        ap.error("--lm-checkpoint-skip is 0 or more, or auto")
    if not (math.isfinite(a.sort_buckets_cap) and a.sort_buckets_cap >= 1):
        ap.error("--sort-buckets-cap is a number of even shares, 1 or more")
    if a.fast_experts and a.stage != "2b":
        ap.error("--fast-experts belongs to stage 2b (2a has no expert)")
    if a.sort_buckets:
        if a.world < 2 or a.batch != a.micro_batch * a.world:
            ap.error(f"--sort-buckets cuts a step into one micro-batch a GPU: it needs several GPUs and --micro-batch {a.batch // max(a.world, 1)} "
                     f"(--batch {a.batch} over {a.world} GPUs), not {a.micro_batch}")
        if a.stage != "2b" or a.recipe != "v2" and not a.v2_data:
            ap.error("--sort-buckets needs a v2 loader (stage 2b, --recipe v2)")
        if a.overfit:
            ap.error("--sort-buckets does not go with --overfit")
    if a.lm_checkpoint_keep < 0 or a.lm_checkpoint_keep and (a.fuse == 0 or not a.pack):
        ap.error("--lm-checkpoint-keep is 0 or more, and needs the compiled LM (--pack 1, --fuse 1)")
    if a.keep_gathered and (a.world < 2 or a.reshard_after_forward):
        ap.error("--keep-gathered belongs to several GPUs (--gpus), without --reshard-after-forward")
    if a.prefetch_fsdp and a.world < 2:
        ap.error("--prefetch-fsdp belongs to several GPUs (--gpus)")
    if a.prefetch_fsdp and a.reshard_after_forward:
        ap.error("--prefetch-fsdp gathers every unit at the start of the step, which undoes --reshard-after-forward's memory saving: pick one")
    return a


def build_model(a, device):
    """The model at step 0: 2a from the pretrained LM and vision encoder; 2b from a stage-2a
    checkpoint (vision encoder, projector, LM) with new action parts."""
    stage_weights = "random" if a.tiny else "hub"
    if a.stage == "2a":
        what = ("small random stand-ins of the same classes (a laptop test)" if a.tiny else
                f"the pretrained {LM_NAMES[a.lm]} and SigLIP 2; a new projector")
        return V.build(a.lm, "2a", weights=stage_weights, tiny=a.tiny, seed=a.seed, projector=a.projector), what
    vla = V.build(a.lm, "2b", weights="random", tiny=a.tiny, seed=a.seed, video=video_settings(a), v2=v2_settings(a),
                  projector=a.projector, expert=V.expert_settings(a), jepa=V.jepa_settings(a))
    if a.video_debug_from:
        ck = torch.load(a.video_debug_from, map_location="cpu", weights_only=False, mmap=True)
        if ck["args"]["lm"] != a.lm or ck["args"]["tiny"] != a.tiny or ck["args"]["stage"] != "2b":
            raise SystemExit("--video-debug-from needs a stage-2b checkpoint of the same language model")
        own = vla.state_dict()
        got = {k: v for k, v in ck["model"].items() if not k.startswith("video.")}
        wanted = {k for k in own if not k.startswith("video.") and (k in got or k not in (*V.OPTIONAL_KEYS, V.MARKERS_KEY))}
        if wanted != set(got):
            raise SystemExit(f"--video-debug-from does not match: missing {sorted(wanted - set(got))[:5]}, "
                             f"unexpected {sorted(set(got) - wanted)[:5]}")
        vla.load_state_dict({**own, **got}, strict=True)
        if V.MARKERS_KEY not in got:
            vla.lm.init_markers()        # from the loaded word table
        return vla, f"the stage-2b checkpoint {Path(a.video_debug_from).name} (step {ck['step']}); new video parts (a debug run)"
    if a.init_weights:
        import stage5 as S5
        return vla, S5.load_weights(vla, a)
    if a.init in (None, ""):
        raise SystemExit("stage 2b needs --init <stage-2a final.pt> (or --init none for a test)")
    if a.init == "none":
        return vla, "random weights (a test)"
    ck = torch.load(a.init, map_location="cpu", weights_only=False, mmap=True)
    if ck["args"]["lm"] != a.lm or ck["args"]["tiny"] != a.tiny:
        raise SystemExit(f"--init was trained with {ck['args']['lm']} (tiny={ck['args']['tiny']}), not {a.lm}")
    if V.projector_of(ck["args"]) != a.projector:
        raise SystemExit(f"--init has the {V.projector_of(ck['args'])} projector, this run the {a.projector} one "
                         "(--projector); a 4B run starts from a 4B stage 2a with the same projector")
    own = vla.state_dict()
    wanted = {k for k in own if k.startswith(("vision.", "projector.", "lm."))}
    got = {k: v for k, v in ck["model"].items() if k.startswith(("vision.", "projector.", "lm."))}
    missing, extra = wanted - set(got) - {V.MARKERS_KEY}, set(got) - wanted
    if missing or extra:
        raise SystemExit(f"--init does not match: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")
    if V.MARKERS_KEY in wanted and V.MARKERS_KEY not in got and a.recipe == "v2":
        raise SystemExit(f"--init {a.init} has no {V.MARKERS_KEY}: it is a stage 2a from before commit 122966c (25 December), which "
                         "never trained the markers' own rows. Run v2 starts from a newer one (V2.md, section 6b)")
    vla.load_state_dict({**own, **got}, strict=True)
    if V.MARKERS_KEY not in got:
        vla.lm.init_markers()            # a stage 2a from before the markers had their own rows
    torch.manual_seed(a.seed + 1)
    vla.match_input_scale(which=("state", "fast"))   # at the size of the (loaded) word table
    return vla, f"the stage-2a checkpoint (step {ck['step']}); new action expert, state token and FAST parts"


# The exit code of a run that a check stopped before its first step (sysexits.h, EX_CONFIG): the same command would stop there again.
REFUSED = 78


@contextlib.contextmanager
def refusals(dist=None):
    """A check that stops the run before its first step ends it with REFUSED, not 1, and with its reason on a line that starts with
    "REFUSED: ". torch's launcher ends with 1 whatever its processes gave, so modal/keep_running.py goes by the line."""
    try:
        yield
    except SystemExit as e:
        if not isinstance(e.code, str) or (dist is not None and dist.stepping):
            raise
        print(f"REFUSED: {e.code}", file=sys.stderr, flush=True)
        raise SystemExit(REFUSED) from None


def main(argv=None):
    with refusals():
        a = parse_args(argv)
    if a.fetch:
        V.fetch(a.lm)
        if a.jepa_future:
            JF.fetch(a.jepa_model)
        FT.fast_class()
        print(f"fetched the pinned files for {a.lm}", flush=True)
        return
    if a.dry_run_memory:
        import estimate_memory
        estimate_memory.dry_run(a)
        return
    MG.relaunch(a.gpus, Path(__file__).resolve(), sys.argv[1:] if argv is None else argv)
    dist = MG.Dist()
    from fd_lru import raise_nofile
    files = raise_nofile()              # before the data workers start: they inherit it
    if dist.main:
        print(files, flush=True)
    try:
        with refusals(dist):
            train(a, dist)
    finally:
        dist.close()


def settle_latent_stats(a, src, vsrc, on, enc_id, was_args=None):
    """--latent-stats per_source: every frame-borne source of the train and validation mixes must have
    its own statistics (meta/latent_stats.json from source_latent_stats.py) made by this run's encoder.
    A missing or mismatched file stops the run, or with --smoke falls back to the training statistics
    with a warning. The statistics used go into the run's arguments (a.latent_stats_used, so into every
    checkpoint) and a resume with others is refused. Returns {source: (mean, std)}."""
    from video_encoder import stats_hash
    own, bad = {}, []
    for mix in (src, vsrc):
        for name, s_ in zip(getattr(mix, "names", []), getattr(mix, "sets", [])):
            if name not in on:
                continue
            info = getattr(s_, "latent_info", None)
            why = (f"no meta/latent_stats.json" if info is None else
                   f"made by {info.get('encoder')}, this run encodes with {enc_id}" if info.get("encoder") != enc_id else None)
            if why:
                bad.append(f"{name}: {why}")
                s_.latent_src = None
            elif mix is src:
                own[name] = (np.asarray(info["mean"], np.float64), np.asarray(info["std"], np.float64))
    bad = sorted(set(bad))
    if bad:
        msg = ("per-source latent statistics: " + "; ".join(bad) + ". Make them with stages/02-base-vla/"
               "source_latent_stats.py, or train with --latent-stats bridge")
        if not a.smoke:
            sys.exit(msg)
        print(f"WARNING {msg}; those sources use the training statistics (--smoke)", flush=True)
    used = {n: stats_hash(m, s_) for n, (m, s_) in sorted(own.items())}
    if was_args is not None and "latent_stats_used" in was_args and was_args["latent_stats_used"] != used:
        sys.exit(f"the checkpoint was made with other per-source latent statistics ({was_args['latent_stats_used']}, "
                 f"now {used}); use a new --run-id")
    a.latent_stats_used = used
    for n, (m, s_) in sorted(own.items()):
        print(f"latent statistics {n}: its own, std {s_.min():.3f}-{s_.max():.3f}, mean {m.min():.3f}-{m.max():.3f} ({used[n]})",
              flush=True)
    return own


def text_steps(step: int, every: int) -> int:
    """How many of a run's first `step` steps have an image-text batch: every `every`-th one, the last of each group."""
    return step // every


def text_records(a, root):
    """every_text_record's records, with --drop-dirty-captions 1 without the captions of dirty_captions.csv and with --drop-libero-grounding 1 without
    LIBERO's (data_quality.py). The shares that go with the second are data_quality.text_mix's."""
    recs = every_text_record(a, root)
    if getattr(a, "drop_dirty_captions", 0):
        recs, n = DQ.drop_captions(recs)
        print(f"image-text records: {n} captions with adult words left out (--drop-dirty-captions, {DQ.CAPTIONS.name})", flush=True)
    if getattr(a, "drop_libero_grounding", 0):
        recs, n = DQ.drop_libero(recs)
        print(f"image-text records: {n:,} on LIBERO's scenes left out (--drop-libero-grounding); {DQ.LIBERO_BUCKET} at {MIXES[a.mix][DQ.LIBERO_BUCKET]:g} -> "
              f"{DQ.text_mix(a)[DQ.LIBERO_BUCKET]:g} of the image-text draws", flush=True)
    return recs


def every_text_record(a, root):
    """The training image-text records of the run's mix, with the sets of the grounding pool it draws on. A missing set
    stops the run (with --smoke, whose made-up data has none, it warns). Run v2 leaves out the questions about a frozen gripper point
    (grip_frozen.py) and the other faulty ones (record_fixes.py); v1's records and draws stay as they were."""
    pool = pool_sets(a.mix)
    try:
        return ImageTextRecords("train", root=root, d7_glob=a.d7_glob or None, pool=pool, frozen_grip=(a.recipe == "v2"), fixes=(a.recipe == "v2"))
    except FileNotFoundError as e:
        if not pool or not str(e).startswith("the image-text mix needs"):
            raise
        if not a.smoke:
            raise SystemExit(f"--mix {a.mix}: {e}")
        print(f"WARNING --mix {a.mix}: {e}; without it here (--smoke)", flush=True)
    return ImageTextRecords("train", root=root, d7_glob=a.d7_glob or None, frozen_grip=(a.recipe == "v2"), fixes=(a.recipe == "v2"))


def add_rows(acc, sources, o):
    """One micro-batch into the losses by source: acc[source] = {"n": samples, term: [sum, count]}, from the per-sample
    sums in o ("rows_<term>": 2 x B numbers, vla.keep_rows). They leave o."""
    for s in sources:
        acc.setdefault(s, {"n": 0})["n"] += 1
    for k in [k for k in o if k.startswith("rows_")]:
        v, B = o.pop(k), len(sources)
        for i, s in enumerate(sources):
            t = acc[s].setdefault(k[5:], [0.0, 0.0])
            t[0], t[1] = t[0] + v[i], t[1] + v[B + i]


VALUE_PARTS = ("value_direct_sum", "value_direct_n", "value_boot_sum", "value_boot_n")       # v2.value_loss, for the log alone


def value_parts(sums) -> dict:
    """The value loss for the log by where its target comes from: value_direct (the sample's own return) and value_bootstrapped
    (the slow copy's V one TD step on), each V and Q together as in "value" and without the action negatives, and
    value_bootstrapped_share, the second kind's share of the weight. A kind that no sample had is left out."""
    d, b = sums["value_direct_n"], sums["value_boot_n"]
    return {**({"value_direct": round(sums["value_direct_sum"] / d, 5)} if d else {}),
            **({"value_bootstrapped": round(sums["value_boot_sum"] / b, 5)} if b else {}),
            **({"value_bootstrapped_share": round(b / (d + b), 4)} if d + b else {})}


def source_means(parts) -> dict:
    """{source: {n, term: mean}} over every GPU's sums; a term that no sample of the source has is left out."""
    acc = {}
    for part in parts:
        for s, d in part.items():
            to = acc.setdefault(s, {"n": 0})
            for k, v in d.items():
                to[k] = to["n"] + v if k == "n" else [x + y for x, y in zip(to.get(k, (0.0, 0.0)), v)]
    return {s: {"n": d["n"], **{k: round(v[0] / v[1], 5) for k, v in d.items() if k != "n" and v[1]}} for s, d in sorted(acc.items())}


def cooldown_start(a) -> int | None:
    """The first step (0-based) of the cool-down phase (Schedule.cooldown's rounding), or None without one
    (an overfitting check keeps its fixed samples)."""
    return int(round(a.steps * (1 - a.cooldown_frac))) if a.cooldown_frac > 0 and a.steps and not a.overfit else None


def vit_text_report(*mixes, smoke=False) -> str:
    """For --vit-head-text: which sources of the robot mixes give the ViT head their instruction's cached embedding, and
    their share of the draws. SystemExit if a source that has instructions came without its embeddings, or (a v2 store)
    without a row for one of its texts: the loader dropped them. --smoke only warns about missing rows, in the loader."""
    def texts(name, s):      # the instructions of a source; Bridge always has some
        f = getattr(s, "f", None)
        if hasattr(f, "instructions"):
            return f.shown_texts()
        return ["(Bridge's)"] if name.split("+")[0] == "bridge" else []
    lines = []
    for mix in mixes:
        names, sets = getattr(mix, "names", ["bridge"]), getattr(mix, "sets", [mix])
        has = [n for n, s in zip(names, sets) if getattr(getattr(s, "base", s), "text", None) is not None]
        lost = [n for n, s in zip(names, sets) if n not in has and texts(n, s)]
        for n, s in zip(names, sets):
            row = getattr(getattr(s, "base", s), "text_row", None)
            if n in has and row is not None and not smoke and any(t not in row for t in texts(n, s)):
                lost.append(n)
        if lost:
            raise SystemExit(f"--vit-head-text: {', '.join(lost)} came from the loader without the cached instruction embeddings "
                             "(meta/text_siglip2_base.npy), so the ViT head would train on its null vector there. Hand them to "
                             "the source as v2_frames.build_mix does, or pass --no-vit-head-text")
        share = getattr(mix, "share", {"bridge": 1.0})
        rest = [n for n in names if n not in has]
        lines.append(f"cached embeddings on {', '.join(has) or 'no source'} ({100 * sum(share[n] for n in has):.1f}% of the draws)"
                     + (f"; the null vector on {', '.join(rest)}, which have no instruction" if rest else ""))
    return "ViT head instruction: " + lines[0]


def check_v4(a, src):
    """A run without $OPI_V2_MIX trains on the mix from before so100_v4 and every other check passes: the store on the disk and no share for it stops the run,
    unless --allow-mix-drift says that it is meant."""
    from v2_frames import REASON_SUFFIX, store_root
    at = Path(store_root(a)) / "so100_v4" / "meta" / "stats.json"
    if not at.exists() or any(v > 0 and n.removesuffix(REASON_SUFFIX) == "so100_v4" for n, v in src.share.items()):
        return
    what = f"so100_v4 is on the disk ({at.parents[1]}) and not in the mix"
    if not a.allow_mix_drift:
        raise SystemExit(f"v2: {what}: this is the older mix. Set OPI_V2_MIX to the approved one (v2_frames.MIX_WITH_V4), or pass --allow-mix-drift to train without it "
                         "on purpose")
    print(f"WARNING --allow-mix-drift: {what}", flush=True)


# --reason-denom is counted before the run and stays for all of it: every so many steps the log says so when they wrote another number of tokens than that. A step of 256
# writes 137 to 729 (5th to 95th percentile, V2.md, section 6b), so the mean of one log line's 25 steps is only known to 9%, and that of 500 to 2%
REASON_DRIFT_OVER, REASON_DRIFT = 500, 0.10


def reason_drift(seen, denom, step) -> str | None:
    """What to say when the steps since the last look wrote another number of reasoning tokens than `denom`, by which the loss is divided (--reason-denom; 0: by each step's own).
    seen: [their tokens, their number], emptied here at each look, once there are REASON_DRIFT_OVER of them."""
    tokens, steps = seen
    if not denom or steps < REASON_DRIFT_OVER:
        return None
    seen[:] = 0, 0
    mean = tokens / steps
    if abs(mean / denom - 1) <= REASON_DRIFT:
        return None
    return (f"WARNING step {step}: the last {steps} steps wrote {mean:.1f} reasoning tokens each and --reason-denom is {denom:g}, so the reasoning loss weighs {mean / denom:.2f} "
            "times what --reason-weight says. Was it counted on another mix?")


# What a resume may not change by accident (--allow-resume-changes): the draws, the schedule, the value expert's targets.
RESUME_ALWAYS = ("seed", "lr_new", "lr_lm", "lr_vision", "lr_new_pre", "freeze_steps", "ramp_steps", "vision_freeze_steps",
                 "vision_ramp_steps", "new_warmup", "decay_frac", "decay_to")
RESUME_VALUE = ("value_weight", "value_width", "value_mlp", "value_ema", "value_step", "value_scale", "fail_penalty",
                "value_fail_share", "value_sim_fail_share", "wrong_instruction", "return_norm", "return_alpha", "return_fail",
                "adv_key", "fail_policy", "fail_q_max", "quality_start", "value_clip", "action_noise")
# With --recipe v2 also what a sample holds and what each loss weighs, but for --text-weight, which is made to be changed on the way.
RESUME_V2 = ("history_tokens", "history_grad", "history_dropout", "frame_dropout", "corrupt_memory", "reason_weight", "pad_mask", "text_max_len",
             "vit_action_loss_weight", "no_video_context", "video_weight",
             "video_motion_weight", "video_shift", "video_mask_ratio", "self_flow_weight", "ema_decay", "eval_ema", "eval_ema_every", "clip", "clip_mode",
             "no_image_aug", "crop_scale", "crop_ratio", "vit_text_dropout", "cooldown_wrist_dropout")


def refuse_change(a, what, flag="--allow-resume-changes"):
    """Stop a resume that differs from its checkpoint in `what`, or warn with --allow-resume-changes. flag: the one to name."""
    if not a.allow_resume_changes:
        sys.exit(f"the checkpoint was made with {what}; use a new --run-id, or {flag} to go on with the new "
                 "setting on purpose")
    print(f"WARNING --allow-resume-changes: the checkpoint was made with {what}", flush=True)


def settle_labels(a, src, was_args=None):
    """The hashes of the reasoning label files the source was built from go into the run's arguments; a resume on changed,
    added or missing label files is refused (the mix's hash sees only which rows have labels, not their text)."""
    a.label_files = dict(getattr(src, "label_files", None) or {})
    if was_args is None:
        return
    was = was_args.get("label_files")
    if was is None:
        if a.label_files:
            print("WARNING the checkpoint does not say which reasoning labels it was made on (before 25 Dec): not compared", flush=True)
    elif was != a.label_files:
        diff = [f"{n} {was.get(n, 'none')}, now {a.label_files.get(n, 'none')}" for n in dict.fromkeys([*was, *a.label_files])
                if was.get(n) != a.label_files.get(n)]
        refuse_change(a, "other reasoning label files (" + "; ".join(diff) + ")")


def settle_mix(a, src, was_args=None):
    """What the robot draws come from (v2_frames.V2Mix.contents) goes into the run's arguments, so into every checkpoint;
    a resume on another mix is refused: the draws after it would not be the run's."""
    if not hasattr(src, "contents"):
        return
    a.mix_used = src.contents()
    a.load_record = dict(getattr(src, "load_record", None) or {})
    if was_args is None:
        return
    was = was_args.get("mix_used")
    if was is None:
        print("WARNING the checkpoint does not say which mix it was made on (before 25 Dec): not compared", flush=True)
    elif was["hash"] != a.mix_used["hash"]:
        rows, now = was["rows"], a.mix_used["rows"]
        diff = [f"{n} {rows.get(n, 0):,} rows, now {now.get(n, 0):,}" for n in dict.fromkeys([*rows, *now]) if rows.get(n) != now.get(n)]
        say = lambda m: " ".join(f"{k}={v}" for k, v in (m.get("draw_options") or {}).items()) or "none"
        if say(was) != say(a.mix_used):
            diff.append(f"draw weights {say(was)}, now {say(a.mix_used)}")
        refuse_change(a, "another robot mix (" + ("; ".join(diff) or "the same row counts, other rows or shares") + ")")
    # what a row becomes when it is drawn (state dropout, the video targets' times, paraphrases): the rows above do not show it
    now, was = getattr(src, "load_record", None) or {}, was_args.get("load_record")
    if was is None:
        print("WARNING the checkpoint does not say which loader options (OPI_V2_*) it was made with (an older one): not compared", flush=True)
    elif was != now:
        diff = [f"{k} {was.get(k, 'none')}, now {now.get(k, 'none')}" for k in dict.fromkeys([*was, *now]) if was.get(k) != now.get(k)]
        refuse_change(a, "other options of the v2 loader (" + "; ".join(diff) + ")")


def settle_so100(a, src, was_args=None):
    """Which way the run takes the community SO-100 sets (v2_frames.V2Mix.so100_record) and how it scales the targets of the
    SO-100 family (so100_settings, so100_scales) go into its arguments, so into every checkpoint, where the policy
    server reads them; a resume that turns another set or joint over, or scales the targets another way, is refused."""
    if not hasattr(src, "so100_record"):
        return
    now = a.so100_record = src.so100_record()
    a.so100_scales = src.so100_scales()        # of relative targets, per source and set, in its own units: the policy server undoes these; {} with absolute ones
    for k, v in src.so100_settings().items():  # so100_relative, so100_scale (the five degrees that count as 1), so100_degrees, so100_arm
        setattr(a, k, v)
    if was_args is None:
        return
    say = lambda relative, how: "absolute targets" if not relative else f"relative targets, {'each set its own scale' if how == 'symmetric' else f'{how} degrees'}"
    was, new = ((x.get("so100_relative"), x.get("so100_scale")) for x in (was_args, vars(a)))
    if was[0] is not None and new[0] is not None and was != new:
        refuse_change(a, f"other SO-100 targets ({say(*was)}; now {say(*new)})")
    elif was_args.get("so100_scales") is not None and was_args["so100_scales"] != a.so100_scales:
        refuse_change(a, "other scales of the relative SO-100 targets")
    elif was_args.get("so100_degrees") and was_args["so100_degrees"] != a.so100_degrees:
        refuse_change(a, f"other degrees per unit of the SO-100 sets in -100 ... 100 ({was_args['so100_degrees']}; now {a.so100_degrees})")
    was = was_args.get("so100_record")
    if was is None:
        if now["sources"]:
            print("WARNING the checkpoint does not say which SO-100 calibration file it was made with (before 26 Dec): not compared", flush=True)
        return
    diff = [f"{k} {was['turned'].get(k, 'as recorded')}, now {now['turned'].get(k, 'as recorded')}" for k in sorted({*was["turned"], *now["turned"]})
            if was["turned"].get(k) != now["turned"].get(k)]
    if was["gripper_low_open"] != now["gripper_low_open"]:
        diff.insert(0, f"grippers turned over {was['gripper_low_open']}, now {now['gripper_low_open']}")
    if diff:
        refuse_change(a, f"SO-100 joints turned over another way ({'; '.join(diff[:5])}{f'; {len(diff) - 5} more' if len(diff) > 5 else ''})")
    elif was["calib"] != now["calib"]:
        print(f"WARNING another so100_calib.json than the checkpoint's ({was['calib']}, now {now['calib']}); it turns the same joints over", flush=True)


def check_fast_record(a, src, fast, was_args=None):
    """Refuse a FAST tokenizer that was fitted under other settings than this run's (fast_record.py). No switch turns it
    off: the codes would look fine and mean other motion. The run's side goes into its arguments, so into every
    checkpoint, where a policy server reads the tags; a resume with other settings is refused too."""
    import fast_record
    if hasattr(src, "fast_settings"):
        run = src.fast_settings()
    else:                                                      # Bridge alone, or a loader that cannot say
        norm = getattr(getattr(src, "f", None), "norm", None)
        run = dict(action_clip=float(a.action_clip), action_scale=a.action_scale, stats=dict(bridge=fast_record.bridge_hash(norm)) if norm is not None else {})
    later = DQ.fast_later(fast.manifest.get("fitted_on"), run)
    bad = fast_record.problems(fast.manifest.get("fitted_on"), dict(run, stats={k: v for k, v in run["stats"].items() if k not in later}))
    if bad:
        raise SystemExit(f"v2: the FAST tokenizer {a.fast_dir} does not fit this run: " + "; ".join(bad) +
                         ". Refit it with the run's settings (V2.md, section 2)")
    if later:
        print(f"FAST: {', '.join(later)} came after the tokenizer's fit and is coded by it: SO-100 targets on the same scale ({run['so100_scale']} degrees)", flush=True)
    a.fast_settings = run
    a.key_stats = src.key_stats() if hasattr(src, "key_stats") else {}      # for sim_server.py, by statistics entry
    was = (was_args or {}).get("fast_settings")
    if was is not None and {**fast_record.BEFORE, **was} != run:
        refuse_change(a, "other FAST settings (" + "; ".join(fast_record.problems(was, run) or ["fewer sources"]) + ")")
    a.fast_files = fast_record.files_hash(getattr(fast, "folder", None))
    files = (was_args or {}).get("fast_files")
    if was_args is not None and files is None:
        print("WARNING the checkpoint does not say which FAST tokenizer files it was made with (an older one): not compared", flush=True)
    elif was_args is not None and files != a.fast_files:
        refuse_change(a, "other FAST tokenizer files (" + ", ".join(fast_record.changed_files(files, a.fast_files)) + ")")
    print(f"FAST: the tokenizer was fitted on this run's settings: {json.dumps({k: v for k, v in run.items() if k != 'stats'})}, "
          f"action statistics of {len(run['stats'])} sources", flush=True)


def settle_steps(a, was_args, step):
    """The run's length on a resume: the learning rates, the cool-down and the end all follow it, and without --steps it is the
    default, which a long run is past. Another length is refused (refuse_change), but for a larger one with --allow-more-steps; one below the
    checkpoint's step always."""
    if was_args is None:
        return
    if a.steps < step:
        sys.exit(f"--steps {a.steps:,} is less than the checkpoint's step {step:,} (its run was to have {was_args.get('steps') or 0:,}): "
                 "there is nothing left to train. Pass the run's own --steps")
    if was_args.get("steps") not in (None, a.steps):
        cool = f"; the cool-down would now start at step {cooldown_start(a):,}" if cooldown_start(a) is not None else ""
        what, more = f"steps={was_args['steps']}, not {a.steps}{cool}", a.steps > was_args["steps"]
        if more and a.allow_more_steps:
            print(f"WARNING --allow-more-steps: the checkpoint was made with {what}", flush=True)
        else:
            refuse_change(a, what, "--allow-more-steps" if more else "--allow-resume-changes")


def text_hash(strings) -> bytes:
    """A hash of an Arrow column of texts, in order: their lengths, then all of them in one piece. No Python string is made, so millions of
    questions take about a second."""
    h, lengths = hashlib.sha256(), hashlib.sha256()
    for part in strings.chunks if hasattr(strings, "chunks") else [strings]:
        part = part.fill_null("").cast("large_string")
        if len(part):
            at = np.frombuffer(part.buffers()[1], np.int64)[part.offset:part.offset + len(part) + 1]
            lengths.update(np.diff(at).tobytes())
            h.update(memoryview(part.buffers()[2] or b"")[int(at[0]):int(at[-1])])
    return lengths.digest() + h.digest()


def settle_text(a, recs, was_args=None):
    """The training image-text records go into the run's arguments, so into every checkpoint: their ids in order (a draw is a position in that
    list, so with a file more or less the same position is another question) and their questions and answers (record_fixes.py and turn_fixes.py
    rewrite some under the same id), and the mix's shares (imagetext_loader.MIXES), which can change under the same name. A resume on others is refused."""
    turns = recs.turns.combine_chunks() if hasattr(recs.turns, "chunks") else recs.turns
    said, per = turns.flatten(), np.asarray(turns.value_lengths().fill_null(0), np.int64)
    short = lambda *parts: hashlib.sha256(b"".join(parts)).hexdigest()[:16]
    names, n = np.unique(np.asarray(recs.source, dtype=str), return_counts=True)
    a.text_used = dict(hash=short(text_hash(recs.ids)), turns=short(per.tobytes(), *(text_hash(said.field(k)) for k in ("q", "a"))),
                       rows=dict(zip(names.tolist(), n.tolist())), shares=copy.deepcopy(DQ.text_mix(a)))
    if was_args is None:
        return
    was = was_args.get("text_used")
    if was is None:
        print("WARNING the checkpoint does not say which image-text records it was made on (an older one): not compared", flush=True)
        return
    if was.get("shares") is None:
        print("WARNING the checkpoint does not say which image-text shares it was made with (an older one): not compared", flush=True)
    elif was["shares"] != a.text_used["shares"]:
        refuse_change(a, f"other shares of the image-text mix {a.mix} ({was['shares']}, now {a.text_used['shares']})")
    if any(was[k] != a.text_used[k] for k in ("hash", "turns", "rows")):
        rows, now = was["rows"], a.text_used["rows"]
        diff = [f"{k} {rows.get(k, 0):,} records, now {now.get(k, 0):,}" for k in dict.fromkeys([*rows, *now]) if rows.get(k) != now.get(k)]
        same = "the same records, other questions or answers" if was["hash"] == a.text_used["hash"] else "the same counts, other records or another order"
        refuse_change(a, "other image-text records (" + ("; ".join(diff) or same) + ")")


# Stage 5's settings and what a checkpoint without them had. The practice data itself is compared by its contents (practice_used).
PRACTICE_OFF = dict(init_weights=None, practice_root=None, no_video_data=False, turn_share=0.0, merged_final=False)


def check_practice_args(a, was_args):
    """A resume that turns one of stage 5's settings on, off or over is refused; a file or folder may lie elsewhere."""
    for k, off in PRACTICE_OFF.items():
        was, now = was_args.get(k, off), getattr(a, k, off)
        if k in ("init_weights", "practice_root"):
            was, now = bool(was), bool(now)
        if was != now:
            sys.exit(f"the checkpoint was made with {k}={was}, not {now}; use a new --run-id")
    if getattr(a, "practice_root", None):
        for k in ("practice_share", "practice_demo_share"):
            if was_args[k] != getattr(a, k):
                sys.exit(f"the checkpoint was made with {k}={was_args[k]}, not {getattr(a, k)}; use a new --run-id")
    if was_args.get("sim_data"):
        a.sim_data = a.no_publish = True
        DQ.settle_sim(a, was_args)
        if was_args.get("practice_weights"):
            a.practice_weights = True


def practice_frames(a, norm, chunk_len, future, was_args):
    """The packed practice steps of a stage-5 run (stage5.PracticeFrames), with their hash in the run's arguments; a resume on
    other ones is refused."""
    import stage5 as S5
    f = S5.PracticeFrames(a.practice_root, norm, chunk_len, a.practice_rounds, future)
    a.practice_used = f.contents()
    if was_args is not None and was_args.get("practice_used") != a.practice_used:
        refuse_change(a, f"other practice data ({was_args.get('practice_used')}, now {a.practice_used})")
    return f


def check_resume_args(a, was_args):
    check_practice_args(a, was_args)
    try:
        fixed, free = JF.check_resume(a, was_args)
    except ValueError as e:
        sys.exit(f"{e}, or use a new --run-id")
    if fixed:
        sys.exit(f"the checkpoint was made with {'; '.join(fixed)}; use a new --run-id")
    free += SA.check_resume(a, was_args) + DQ.check_resume(a, was_args) + FR.check_resume(a, was_args)
    if free:
        refuse_change(a, "; ".join(free))
    for k in ("lm", "stage", "batch", "text_batch", "overfit", "tiny", "text_every", "mix", "recipe", "video",
              "vit_head_text", "history", "reasoning", "value", "quality", "act_dim", "projector", "expert_width",
              "expert_mlp", "instruction_dropout", "action_negatives", "frame_importance", "action_latent",
              "video_clean_actions", "video_blind_text", "state_clip", "action_clip", "action_scale", "turn_boost", "video_augment",
              "clean_latent_dropout"):
        # A checkpoint from before 21 Dec 2026 has no recipe: it was made with the old one; nor
        # a video setting: it was made without video; nor an instruction for the ViT head; nor
        # (before 23 Dec) a projector: it had the 2 x 2 merge.
        # Nor (before 24 Dec) an expert width: it had the default one; nor action_latent: it was off.
        # Nor (before 25 Dec) a state or action clip: they were 1. Nor (before 26 Dec) an action scale: it was p01 ... p99.
        was = was_args.get(k, {"recipe": "old", "video": False, "vit_head_text": False,
                               "projector": "merge", "expert_width": None, "expert_mlp": None, "instruction_dropout": 0.0,
                               "action_negatives": 0.0, "frame_importance": False, "action_latent": 0,
                               "video_clean_actions": 0.0, "video_blind_text": 0.0, "state_clip": 1.0, "action_clip": 1.0, "action_scale": "range",
                               "turn_boost": 1.0, "video_augment": 0, "clean_latent_dropout": 0.0}.get(k, getattr(a, k)))
        if was != getattr(a, k):
            sys.exit(f"the checkpoint was made with {k}={was}, not {getattr(a, k)}; use a new --run-id"
                     + (f", or OPI_V2_ACTION_SCALE={was}" if k == "action_scale" else
                        ", or resume from the run's own commit" if k == "text_every" else ""))
    same = lambda x, y: (tuple(x) if isinstance(x, list) else x) == (tuple(y) if isinstance(y, list) else y)
    changed = [f"{k}={was_args[k]}, not {getattr(a, k)}" for k in RESUME_ALWAYS + (RESUME_VALUE if a.stage == "2b" and a.value else ())
               + (RESUME_V2 if a.stage == "2b" and a.recipe == "v2" else ()) if k in was_args and not same(was_args[k], getattr(a, k))]
    for k in ("freeze_backbone_at", "backbone_cool_steps"):
        was, now = was_args.get(k) or 0, getattr(a, k)          # none: off, as before 29 Dec
        if was != now:
            changed.append(f"{k}={was}, not {now}")
    if a.stage == "2b" and a.value:
        import v2 as W
        was, now = (W.STAGE5_OLD["value_memory"] if x is None else x for x in (was_args.get("value_memory"), a.value_memory))       # none: before 26 Dec
        if was != now:
            changed.append(f"value_memory={was}, not {now}")
        was = was_args.get("demo_wrong_text_rate", W.STAGE5_OLD["demo_wrong_text_rate"])        # none: before 26 Dec
        if was != a.demo_wrong_text_rate:
            changed.append(f"demo_wrong_text_rate={was:g}, not {a.demo_wrong_text_rate:g}")
    if a.reasoning:
        import v2 as W
        was, now = W.reason_split(was_args.get("reason_split")), W.reason_split(a.reason_split)      # none: before 26 Dec
        if was != now:
            changed.append(f"reason_split={was}, not {now} (--reason-split {' '.join(f'{x:g}' for x in was)} keeps the checkpoint's)")
        for k in ("reason_denom", "drop_context_text"):
            was, now = was_args.get(k) or 0, getattr(a, k)      # none: off, as before 29 Dec
            if was != now:
                changed.append(f"{k}={was:g}, not {now:g}")
    was = was_args.get("flash_attn_impl") or ""                # none: a checkpoint from before the flag
    if was != a.flash_attn_impl:
        changed.append(f"flash_attn_impl={was or 'none'}, not {a.flash_attn_impl or 'none'} (the attention kernels of every step)")
    if "text_weight" in was_args and was_args["text_weight"] is not None and not same(was_args["text_weight"], a.text_weight):
        print(f"WARNING text_weight was {was_args['text_weight']:g} in the checkpoint, now {a.text_weight:g} "     # allowed: made to change
              f"(--text-weight {was_args['text_weight']:g} keeps it)", flush=True)
    if changed:
        refuse_change(a, "; ".join(changed))
    if a.turn_boost > 1 and was_args.get("turn_deg") != a.turn_deg:
        sys.exit(f"the checkpoint was made with turn_deg={was_args.get('turn_deg')}, not {a.turn_deg}; use a new --run-id")
    wd = float(was_args.get("weight_decay") or 0.0)            # before 25 Dec there was none
    if bool(wd) != bool(a.weight_decay):                       # the optimiser's groups differ, so its state does not fit
        sys.exit(f"the checkpoint was made with weight_decay={wd:g}, not {a.weight_decay:g}; use a new --run-id, or "
                 f"--weight-decay {wd:g}")
    if wd != a.weight_decay:
        refuse_change(a, f"weight_decay={wd:g}, not {a.weight_decay:g}")
    if float(was_args.get("cooldown_frac") or 0.0) != float(a.cooldown_frac):
        sys.exit(f"the checkpoint was made with cooldown_frac={was_args.get('cooldown_frac') or 0}, not {a.cooldown_frac}; "
                 "use a new --run-id")
    # the wrist camera (24 Dec): a checkpoint without the setting had none; its dropout only matters with it
    if int(was_args.get("wrist") or 0) != int(a.wrist or 0) or (
            a.wrist and float(was_args.get("wrist_dropout") or 0.0) != float(a.wrist_dropout)):
        sys.exit(f"the checkpoint was made with wrist={was_args.get('wrist') or 0} (dropout "
                 f"{was_args.get('wrist_dropout') or 0}), not wrist={a.wrist} (dropout {a.wrist_dropout}); use a new --run-id")
    if a.wrist:
        import v2 as W
        if W.wrist_layout_problem(was_args):
            sys.exit(f"{W.wrist_layout_problem(was_args)}; use a new --run-id")
    if a.frame_importance:      # the draws of every pruned step follow these
        for k in ("fi_ratio", "fi_warmup", "fi_cycle", "fi_draw"):
            if k in was_args and was_args[k] != getattr(a, k):
                sys.exit(f"the checkpoint was made with {k}={was_args[k]}, not {getattr(a, k)}; use a new --run-id")
    if a.video and a.v2_data != "bridge" and a.video_all and was_args.get("latent_stats", "bridge") != a.latent_stats:
        # how the frame-borne sources' latents are normalised (before 24 Dec: with the cache's statistics)
        sys.exit(f"the checkpoint was made with latent_stats={was_args.get('latent_stats', 'bridge')}, not "
                 f"{a.latent_stats}; use a new --run-id")
    if a.video and a.v2_data != "bridge" and int(was_args.get("video_all") or 0) != int(a.video_all or 0):
        # which robot samples carry video (before 23 Dec: Bridge only)
        sys.exit(f"the checkpoint was made with video_all={was_args.get('video_all') or 0}, not {a.video_all}; "
                 "use a new --run-id")


def train(a, dist):
    t_start = time.time()
    device = S1T.pick_device(a.device)
    dist.start(device, a.dist_timeout_min)
    precision = a.precision if a.precision != "auto" else ("bf16" if device == "cuda" else "fp32")
    if device == "cuda" and precision == "bf16" and torch.cuda.get_device_capability()[0] < 8:
        sys.exit("this card has no native bfloat16; stage 2 trains in bf16 only")
    amp = autocast(device, precision)
    workers = a.workers if a.workers >= 0 else (max(1, min(3, (n_cpus() - 1) // 2)) if device == "cuda" else 0)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        if a.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)      # not warn_only: that leaves the attention's backward pass as it was
            torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    if a.flash_attn_impl:      # before anything is built or compiled; one implementation on every GPU
        got = dist.gather(V.FL.turn_on_flash(a.flash_attn_impl, device, compiled=bool(a.pack and (a.fuse if a.fuse is not None else device == "cuda")),
                                             varlen=bool(a.varlen_lm), joined=bool(a.jepa_lm_fast), experts=a.fast_experts == 1))
        if all(ok for ok, _ in got):
            print(f"FlashAttention: {a.flash_attn_impl} (--flash-attn-impl; {got[0][1]})", flush=True)
        else:
            V.FL.turn_off_flash()
            print(f"WARNING --flash-attn-impl {a.flash_attn_impl}: {next(why for ok, why in got if not ok)}; FlashAttention: PyTorch's bundled one, as without the flag", flush=True)

    out = Path(a.out or V.REPO / "outputs" / ("smoke" if a.smoke else "stage2") / a.run_id)
    page_out = Path(a.page_out or V.REPO / "outputs" / "run-page")
    ckpt_path = out / "ckpt" / "latest.pt"
    shard_dir = out / "ckpt" / "sharded"       # several GPUs: one file per GPU (multigpu.py)
    if dist.on:
        if dist.main:
            MG.repair(shard_dir)
        dist.barrier()
    have_ckpt = (shard_dir / "meta.pt").exists() if dist.on else ckpt_path.exists()
    if (out / "results.json").exists() and (have_ckpt or a.merged_final and (out / "final.pt").exists()):
        last = json.loads((out / "results.json").read_text())["step"]
        if a.steps <= last:      # 0 = the default length, which the finished run reached
            print(f"run {a.run_id} finished at step {last}; pass a larger --steps (and --allow-more-steps) to continue it", flush=True)
            return
    if a.smoke:
        import smoke_data
        if dist.main:
            smoke_data.make_root(a.data_root)
        dist.barrier()
    paths = Paths(a.data_root)
    it_root = Paths(a.imagetext_root or a.data_root).root
    prompter = make_prompter(a.lm, V.PROJECTOR_TOKENS[a.projector])

    # ---- model
    resume = have_ckpt
    full = None
    if dist.on:      # every rank builds the shapes; rank 0 also the weights, which it hands out below
        full, starts_from = build_model(a, device) if dist.main and not resume else (None, None)
        starts_from = dist.broadcast(starts_from)
        vla = V.build(a.lm, a.stage, weights="random", tiny=a.tiny, seed=a.seed, video=video_settings(a),
                      v2=v2_settings(a) if a.stage == "2b" else None, projector=a.projector, empty=True,
                      expert=V.expert_settings(a), jepa=V.jepa_settings(a))
    elif resume:
        vla = V.build(a.lm, a.stage, weights="random", tiny=a.tiny, seed=a.seed, video=video_settings(a),
                      v2=v2_settings(a) if a.stage == "2b" else None, projector=a.projector,
                      expert=V.expert_settings(a), jepa=V.jepa_settings(a))
        starts_from = None
    else:
        vla, starts_from = build_model(a, device)
    if a.init_weights and starts_from and dist.main:
        print(f"starts from {starts_from}", flush=True)
    cache = None
    with_video = a.video and not a.no_video_data      # --no-video-data: the video parts are there, but no video is trained
    if a.video:
        if with_video:
            from latents import LatentCache
            cache = LatentCache(paths=paths)
        if not resume and not a.init_weights and (full is not None or not dist.on):     # on a resume and from --init-weights the statistics come with the weights
            mean, std = latent_stats(cache, a.latent_stats_frames, a.seed)
            for m in (vla, full):
                if m is not None:
                    m.video.lat_mean.copy_(torch.from_numpy(mean).float())
                    m.video.lat_std.copy_(torch.from_numpy(std).float())
        vla.expert.checkpoint = not a.no_expert_checkpointing
    if not resume and (full is not None or not dist.on):
        V.check_markers(full if full is not None else vla)
    counts = V.count_parts(vla)
    if not a.no_checkpointing:
        V.enable_checkpointing(vla, lm_skip(a, device, len(vla.lm.hf.model.layers), dist), a.lm_checkpoint_keep)
    v2s = v2_settings(a) if a.stage == "2b" else None
    rs = MG.SEED_STEP * dist.rank          # each GPU's own random streams; GPU 0's are the one-GPU ones
    shards = None
    if dist.on:
        vla.uniform_video = bool(with_video)      # every rank runs the same layers (multigpu.py)
        teacher = V.EmaTeacher(vla) if with_video and a.self_flow_weight > 0 else None
        v2t = None
        if v2s is not None:
            import v2 as W
            v2t = W.Trainer(vla, v2s, seed=a.seed + rs, quality_start=a.quality_start, ema_decay=a.value_ema,
                            gather=dist.gather)
        shards = MG.Shards(vla, teacher, v2t.ema if v2t is not None else None, dist, precision, a.reshard_after_forward,
                           prefetch=bool(a.prefetch_fsdp))
        if not resume:
            shards.load_full(vla, full.state_dict() if full is not None else None)
            if teacher is not None:
                MG.copy_module(teacher.expert, vla.expert)
                MG.copy_module(teacher.video, vla.video)
            if v2t is not None and v2t.ema is not None:
                MG.copy_module(v2t.ema.value, vla.v2.value)
            torch.manual_seed(a.seed + rs)
        del full
        vla.train()
    else:
        vla.to(device).train()
    sched = Schedule(a)
    groups, table = groups_of(vla)
    decay = decay_ids(vla) if a.weight_decay else set()
    if decay:
        named = [(n, p) for n, p in vla.named_parameters() if p is not table[0]]
        print(f"weight decay {a.weight_decay:g} on {sum(id(p) in decay for _, p in named)} weight matrices; none on the word table "
              f"and {sum(id(p) not in decay for _, p in named)} norms, biases, embeddings and learned tokens", flush=True)
    if dist.on:      # frozen groups train at rate 0 instead (their gradients are dropped)
        for ps in groups.values():
            for p in ps:
                p.requires_grad_(True)
        table[0].requires_grad_(False)
        opt = MG.optimizer(groups, decay, a.weight_decay, fused=a.fused_adamw, **(dict(local=True) if a.async_opt_sync else {}))
    elif a.async_opt_sync:
        opt = MG.optimizer(groups, decay, a.weight_decay, local=True)
    else:
        opt = torch.optim.AdamW(MG.optimizer_groups(groups, decay, a.weight_decay), betas=(0.9, 0.95),
                                weight_decay=0.0, **({"fused": True} if device == "cuda" else {}))
    gen = torch.Generator().manual_seed(a.seed + 1 + rs)          # flow noise and times (CPU, so resumes match)
    vgen = torch.Generator().manual_seed(a.seed + 7 + rs)         # video noise, times and self-flow tokens: their own stream
    if not dist.on:
        teacher = V.EmaTeacher(vla).to(device) if with_video and a.self_flow_weight > 0 else None
        v2t = None
        if v2s is not None:        # run v2: the value expert's slow copy, the advantage buffer and the quality draws
            import v2 as W
            v2t = W.Trainer(vla, v2s, seed=a.seed, quality_start=a.quality_start, ema_decay=a.value_ema).to(device)
    venc = None
    if a.video and v2s is not None and (a.video_all and a.v2_data != "bridge"
                                        or a.action_latent and (a.practice_root or a.no_video_data)):      # their current frames
        # every v2 loader source but Bridge brings its video targets as frames; a frozen encoder outside
        # the model makes their latents on this GPU (V2.md, section 5c)
        import video_encoder as VE
        venc = VE.VideoEncoder(a.video_encoder if a.video_encoder != "auto" else ("tiny" if a.tiny else "wan"), device,
                               paths=paths, dtype=a.video_encoder_dtype, chunk=a.video_encode_chunk,
                               fuse=bool(a.fuse_encoder))
        vla.latent_encoder = venc      # validation's action passes need the clean latent too (v2.clean_ready)
    jenc = None
    if a.jepa_future:              # outside the model as well
        jenc = JF.JepaEncoder(a.jepa_model, a.jepa_tokens, device, tiny=a.tiny, layer=a.jepa_target_layer, side=a.jepa_side, compiled=bool(a.jepa_compile), **(dict(chunk=160) if a.jepa_joint else {}))      # five clips of 32 samples at once
        jepa_beside = None if a.jepa_prefetch else JF.beside(a, device)      # --jepa-prefetch runs it on the feed's stream already
        vla.expert.checkpoint = not a.no_expert_checkpointing      # as with the video part
    step, ema_state, was_args = 0, None, None
    if resume and dist.on:
        meta, ck, first = MG.load(shard_dir, dist)
        check_resume_args(a, meta["args"])
        was_args = meta["args"]
        if JF.starts_again(a, was_args):
            sys.exit("--jepa-look 1 on a checkpoint without it is built for one GPU only; use a new --run-id")
        if a.jepa_future:
            ck, said = JF.fit_parts(ck, vla, opt, first["model"]["lm.hf.model.embed_tokens.weight"])
            if said:
                print(f"at step {meta['step']}, {said}", flush=True)
        MG.load_local(vla, {**{k: first["model"][k] for k in MG.table_keys(vla)}, **ck["model"]})
        MG.load_optimizer(opt, same_groups(ck["opt"], opt))
        gen.set_state(ck["gen"])
        if a.video:
            vgen.set_state(ck["vgen"])
            if teacher is not None:
                MG.load_local(teacher, ck["ema"])
        if v2t is not None:
            d = dict(ck["v2"])
            value_ema = d.pop("ema", None)
            v2t.load_state_dict(dict(d, ema=None))
            if value_ema is not None:
                MG.load_local(v2t.ema, value_ema)
        torch.set_rng_state(ck["torch_rng"])
        step, starts_from = meta["step"], meta["starts_from"]
        ema_state = ck.get("eval_ema")
        del ck, first
        print(f"resumed from step {step} ({dist.world} GPUs)", flush=True)
    elif resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        check_resume_args(a, ck["args"])
        was_args = ck["args"]
        if JF.starts_again(a, was_args):
            ck = JF.new_rows(ck, vla, opt)
            print(f"the rows that predict the future start again at step {ck['step']}, each from its own cell of the picture (--jepa-look 1); every other "
                  "weight, average and optimiser state goes on", flush=True)
        if a.jepa_future:
            ck, said = JF.fit_parts(ck, vla, opt)
            if said:
                print(f"at step {ck['step']}, {said}", flush=True)
        V.load_weights(vla, ck["model"])
        ema_state = ck.get("eval_ema")
        set_trainable(vla, groups, table, sched, ck["step"])
        MG.load_opt(opt, same_groups(ck["opt"], opt))
        gen.set_state(ck["gen"])
        if a.video:
            vgen.set_state(ck["vgen"])
            if teacher is not None:
                teacher.load_state_dict(ck["ema"])
        if v2t is not None:
            v2t.load_state_dict(ck["v2"])
        torch.set_rng_state(ck["torch_rng"])
        step, starts_from = ck["step"], ck["starts_from"]
        del ck
        print(f"resumed from step {step}", flush=True)
    if a.sim_data and dist.main:
        import stage5 as S5
        out.mkdir(parents=True, exist_ok=True)
        (out / "PRIVATE").write_text(DQ.private_note(a, S5.PRIVATE_NOTE))
    if a.jepa_future:              # the open share of the actions' route counts from here
        a.jepa_from = JF.first_step(a, was_args or {}, step)
        if a.jepa_joint:           # and those of the parts that may come later
            a.jepa_joint_from = JF.part_clock("jepa_joint", "jepa_joint_from", a, was_args or {}, step)
        if a.jepa_lm_queries:
            a.jepa_lm_from = JF.part_clock("jepa_lm_queries", "jepa_lm_from", a, was_args or {}, step)
    if (was_args is not None and a.freeze_backbone_at and sched.backbone(step) < 1
            and (was_args.get("freeze_backbone_at", 0), was_args.get("backbone_cool_steps", 0)) != (a.freeze_backbone_at, a.backbone_cool_steps)):
        print(f"WARNING the backbone's rates jump to {sched.backbone(step):.2f}x at this resume: its cool-down began at step "
              f"{a.freeze_backbone_at - a.backbone_cool_steps}; resume at or before that step for a smooth one (V2.md, section 6f)", flush=True)
    ema = None
    if a.eval_ema > 0:
        ema = EvalEma(vla, a.eval_ema, a.eval_ema_every, "cpu" if a.eval_ema_device == "cpu" else device)
        if ema_state is not None:
            ema.load_state_dict(ema_state)
        elif resume:
            print("note: the checkpoint has no evaluation EMA; it starts again from the current weights", flush=True)
        del ema_state
    expert = expert_ids(vla)
    train_groups, frozen = groups, False      # frozen: the backbone stands still (--freeze-backbone-at)
    if a.freeze_backbone_at:
        train_groups = split_groups(groups, expert)
        split_optimizer(opt, expert)
    vids = value_ids(vla) if a.stage == "2b" else set()
    if a.pack and (a.fuse if a.fuse is not None else device == "cuda"):
        import fast_lm
        eyes = bool(a.fuse_vision) and fast_lm.attach_vision(vla.vision)
        fast_lm.turn_on_compile(vision=eyes, stack=bool(a.fast_experts))
        print(f"compiled: the LM's layer{', ' if eyes else ' and '}the experts' layer{' and SigLIP' + chr(39) + 's layer' if eyes else ''} "
              "(fast_lm.py)" + ("; the value expert's layers as one function" if a.fast_experts else ""), flush=True)
    if a.two_backward:
        if not vla.lm.flat:
            raise SystemExit(f"--two-backward needs the packed LM (fast_lm.py), which {a.lm} does not have")
        print("two backward passes a robot micro-batch: the LM's losses first, then the experts' (--two-backward)", flush=True)
    if a.lm_nograd_split:
        if not vla.lm.flat:
            raise SystemExit(f"--lm-nograd-split needs the packed LM (fast_lm.py), which {a.lm} does not have")
        import lm_split as LS
        LS.install()
        print("robot rows without a loss on the LM or SigLIP run through both forward only (--lm-nograd-split)", flush=True)
    if a.fuse_text_lm:
        if not vla.lm.flat:
            raise SystemExit(f"--fuse-text-lm needs the packed LM (fast_lm.py), which {a.lm} does not have")
        import lm_split as LS
        import text_in as TI
        LS.install()
        print("image-text rows run in the robot rows' calls to SigLIP and the LM (--fuse-text-lm)", flush=True)
    late = bool(a.async_opt_sync)
    if late:
        print("no wait for the GPU between the backward pass and the optimiser: numbers are read after it, and "
              + ("its fused kernel leaves out a step without a finite gradient" if all(g["fused"] for g in opt.param_groups) else
                 "WARNING but for the gradient norm: there is no fused AdamW here") + " (--async-opt-sync)", flush=True)
    if a.sparse_last_lm:
        print("the last LM layer's output only where a loss reads it (--sparse-last-lm)", flush=True)
    if a.varlen_lm:
        got = dist.gather(V.FL.turn_on_varlen(device, compiled=bool(V.FL.COMPILED)))
        if all(ok for ok, _ in got):
            print(f"varlen LM: attention on the list of tokens, without padding (--varlen-lm; {got[0][1]})", flush=True)
        else:                          # one layout on every GPU
            V.FL.VARLEN.clear()
            print(f"WARNING --varlen-lm: {next(why for ok, why in got if not ok)}; the packed LM keeps its padded attention, the same "
                  "function", flush=True)
    asked_fast = False                     # --jepa-lm-fast, if this machine can
    if a.jepa_lm_fast:
        got = dist.gather(V.FL.can_join(device, compiled=bool(V.FL.COMPILED)))
        asked_fast = not any(got)
        print("the LM's queries run in one list with the tokens, behind the sequences with a target (--jepa-lm-fast)" if asked_fast else
              f"WARNING --jepa-lm-fast: {next(filter(None, got))}; the queries run beside the LM, as without it", flush=True)
    if a.fast_experts == 2:
        n = V.fast_experts(teacher, vla, v2t.ema if v2t is not None else None, masked=True)
        print(f"the layers of {n} value experts (the slow copy too) run as one function each, under their mask (--fast-experts 2)", flush=True)
    elif a.fast_experts:
        far, flash = V.FL.check_unmask(device)
        n = V.fast_experts(vla, teacher, v2t.ema if v2t is not None else None)
        print(f"fast experts: {n} experts and copies attend without a mask tensor (--fast-experts; {far:.1g} off the masked call on random numbers"
              + ("" if flash is None else ", FlashAttention takes it" if flash else "") + ")"
              + ("\nWARNING --fast-experts: FlashAttention refuses the call on this GPU: the same numbers, but no time saved" if flash is False else ""),
              flush=True)
    if a.stage == "2b":
        vla.flow_draws, vla.tau_strata = a.flow_draws, bool(a.tau_strata)
        if a.flow_draws > 1 or a.tau_strata:
            print(f"flow loss: {a.flow_draws} noise draw{'s' if a.flow_draws > 1 else ''} a sample, times "
                  f"{'spread evenly over their distribution' if a.tau_strata else 'drawn independently'}", flush=True)
        if was_args is not None:          # allowed on a resume, but never silent (a requeue that lost its flags)
            was = (int(was_args.get("flow_draws", 1) or 1), int(was_args.get("tau_strata", 0) or 0))
            if was != (a.flow_draws, int(a.tau_strata)):
                print(f"WARNING flow loss changed on this resume: --flow-draws {was[0]} -> {a.flow_draws}, "
                      f"--tau-strata {was[1]} -> {int(a.tau_strata)}", flush=True)
    parts = FP.FlowParts(vla) if a.diag_breakdown else None
    if a.compile:
        # In place, after the weights, the optimiser and the teacher are set up: parameter names and
        # checkpoints are the same with and without it, so a run may resume either way.
        print(f"torch.compile: {V.compile_layers(vla)} layers (dynamic shapes)", flush=True)

    # ---- data
    fast = None
    if a.stage == "2b" and a.fast_dir and (Path(a.fast_dir) / "tokenizers.json").exists():
        import fast_refit       # run v2: the shared tokenizer of fast_refit.py, encoding by robot in the v2 loader
        fast = fast_refit.MultiFast(a.fast_dir)
        print(f"FAST: shared v2 tokenizers {json.dumps({k: v['tokenizer'] for k, v in fast.manifest['robots'].items()})}",
              flush=True)
        codes_dir = None
    elif a.stage == "2b":
        folder = FT.ensure(paths, a.fast_scale, a.fast_dir, a.action_clip, a.action_scale)
        fast = FT.Fast(folder)
        fit_info = json.loads((folder / "fit.json").read_text())
        print(f"FAST: {folder.name}, round trip on validation chunks: {json.dumps(fit_info['check'])}", flush=True)
        codes_dir = None if a.fast_codes == "none" else Path(a.fast_codes or FC.default_dir(paths, folder))
    text_recs = text_records(a, it_root)
    print(f"image-text records: {len(text_recs)} (Bridge boxes checked by a second detector: {text_recs.bridge_verified}; "
          f"extra D7 shards: {len(text_recs.d7_files)}; grounding pool shards: {len(text_recs.pool_files)})", flush=True)
    print(f"image-text mix {a.mix}: {json.dumps(mix_counts(text_recs, DQ.text_mix(a)))}", flush=True)
    text_ds = TextSamples(text_recs, prompter, a.text_max_len, seed=a.seed, shuffle_turns=not a.overfit)
    if a.stage == "2a" and not a.steps:
        a.steps = max(1, math.ceil(a.passes * len(text_recs) / a.batch))
    a.steps = a.steps or 5000
    settle_steps(a, was_args, step)
    settle_text(a, text_recs, was_args)
    if a.drop_libero_grounding:
        print("\n".join(DQ.text_passes(text_recs, DQ.text_mix(a), text_steps(a.steps, a.text_every) * a.text_batch)), flush=True)
    if v2t is not None:
        v2t.last_step = a.steps      # with --quality-start past it, no advantage is kept (v2.Trainer.ranks_needed)
    if a.overfit:
        text_pool = np.array(fixed_subset(len(text_recs), a.overfit, a.seed))
        text_inner = lambda start: ResumableOrder(text_pool, a.seed, start)
    elif MIXES[a.mix] == "records":
        text_inner = lambda start: ResumableOrder(np.arange(len(text_recs)), a.seed, start)
    else:
        w = mix_weights(text_recs, DQ.text_mix(a))
        text_inner = lambda start: ResumableWeighted(w, a.seed, start)
    text_steps_done = text_steps(step, a.text_every)
    tpos = text_steps_done * a.text_batch
    text_loader = loader(text_ds, RankSlice(Numbered(text_inner(tpos), tpos), a.text_batch, dist.rank, dist.world),
                         a.text_micro_batch, workers, device)
    text_it = iter(text_loader)
    share = Share(dist if a.parallel_val else None)      # who measures which validation batch
    if a.parallel_val:
        print(f"validation: each GPU measures its share of the batches, 1 in {dist.world} (--parallel-val)", flush=True)
    cool_at, cooling = None, False          # run v2's cool-down phase: its first step, and whether it has begun
    robot_it, train_frames, val_loader, norm, mean_raw, example_idx = None, None, None, None, None, set()
    swap = None
    video_val_loader = None
    v2_val_raws, v2_view_raws, v2_source_loader = [], None, None
    fixed_loaders = {}
    if v2t is not None:       # run v2: the robot samples come from the v2 source (V2.md)
        import v2 as W
        aug = SA.make_aug(a.seed, a.crop_scale, a.crop_ratio) if a.image_aug else None
        tf_ = BridgeFrames("train", root=a.data_root, state_clip=a.state_clip, action_clip=a.action_clip, action_scale=a.action_scale)
        train_codes = FC.load_checked(codes_dir, tf_, fast, "train", seed=a.seed) if codes_dir and a.v2_data == "bridge" else None
        # The ViT head's instruction (--vit-head-text): every sample gets the cached SigLIP 2 text embedding
        # of its instruction, Bridge's here or in the v2 loader, the others' in the loader (v2_frames.build_mix).
        # A cache that is missing or lacks an instruction stops the run. Only a source without any instruction
        # gets the head's null vector (v2.collate).
        text_table = require_text_table(tf_, a.smoke) if a.vit_head_text and a.v2_data == "bridge" else None
        lat = cache
        if a.no_video_data:
            import stage5 as S5
            lat = S5.NoLatents()
        if a.jepa_future:             # no latent cache: the loader brings the future frames themselves
            lat = JF.FrameTargets()
        src = W.make_source(a, "train", BridgeFrames, fast, train_codes, aug, lat, text=text_table)
        vsrc = W.make_source(a, "val", BridgeFrames, fast, None, None, lat, text=text_table)
        src = DQ.training_mix(a, src)
        if a.no_video_data:
            src, vsrc = (S5.NowOnly(s_, a.action_latent, a.video_augment) for s_ in (src, vsrc))
        if a.jepa_future:
            src, vsrc = (JF.as_frames(s_, JF.steps_of(a.jepa_steps)) for s_ in (src, vsrc))
            if a.jepa_steps:
                print(f"future, frames: the loader's are now {src.f.future} steps ahead, in validation {vsrc.f.future} (--jepa-steps)", flush=True)
        if a.vit_head_text:
            print(vit_text_report(src, vsrc, smoke=a.smoke) + f"; text dropout {a.vit_text_dropout:g} in training", flush=True)
        if hasattr(src, "quality_problems"):
            # The v2 loader's quality filters must all be on (load_options.py): stop here if one is off or
            # its file is missing. OPI_V2_RESEARCH_UNFILTERED=1 (research only) prints a loud warning instead.
            from load_options import check_quality
            warned = check_quality(src.quality_problems + vsrc.quality_problems)
            print(warned or "v2 quality filters: all on", flush=True)
        if hasattr(src, "drift"):
            # Missing stores hand their shares to the ones that are here: refuse a mix far from the approved one.
            from v2_frames import check_drift
            phases = {"main mix": src, **({"cool-down": src.cooldown()} if cooldown_start(a) is not None else {})}
            check_v4(a, src)
            print(check_drift(phases, a.allow_mix_drift), flush=True)
            if a.wrist:
                from v2_frames import check_stitched
                print(check_stitched({"train": src, "val": vsrc}, a.allow_stitched_wrists), flush=True)
            print("\n".join(src.reason_table(a.steps, a.batch, a.cooldown_frac)), flush=True)
            for line in src.pass_report(a.steps, a.batch, a.cooldown_frac, a.turn_boost, a.turn_deg):
                print(line, flush=True)
        settle_labels(a, src, was_args)
        settle_so100(a, src, was_args)
        settle_mix(a, src, was_args)
        if hasattr(fast, "manifest"):
            check_fast_record(a, src, fast, was_args)
        if hasattr(src, "turn_report"):
            print(src.turn_report(a.turn_deg, a.turn_boost), flush=True)
        if hasattr(src, "fast_report"):
            # Every behaviour-cloning source needs FAST codes: without them the LM gets no action signal
            # there (the action expert reads it behind a stop-gradient). OPI_V2_ALLOW_NO_FAST=1 only warns.
            fast_lines, fast_problems = src.fast_report(fast)
            print("\n".join(fast_lines), flush=True)
            if fast_problems and os.environ.get("OPI_V2_ALLOW_NO_FAST") != "1":
                raise SystemExit("v2: FAST check failed: " + "; ".join(fast_problems) + ". Run fast_refit.py on every "
                                 "source and pass its folder with --fast-dir (V2.md, section 2)")
        mix = src
        practice = None
        if a.practice_root:
            import stage5 as S5
            future = S5.video_future(src)
            pf = practice_frames(a, tf_.norm, tf_.chunk_len, future, was_args)
            practice = S5.PracticeSource(pf, fast, aug, a.vit_head_text, len(future) if with_video else 0, a.action_latent, a.video_augment, with_video)

        def robot_stream(src, at, settings):
            """(the source the draws come from, a batch iterator over it from step `at` on)."""
            pool = range(len(src)) if not a.overfit else np.array(fixed_subset(len(src), a.overfit, a.seed))
            if a.frame_importance:
                # FrameSkip (V2.md, section 5d): every frame for --fi-warmup steps, then 5 of each 6 steps draw
                # each behaviour-cloning episode's kept frames (v2.Pruned's second index range)
                src, fi_lines = W.importance_view(src, a.fi_ratio, a.fi_draw)
                print("\n".join(fi_lines) + f"\nframe importance: every frame for {a.fi_warmup} steps, then 1 full-frame step "
                      f"in each {a.fi_cycle}", flush=True)
                if a.fi_warmup >= a.steps:
                    print(f"WARNING frame importance: --fi-warmup {a.fi_warmup} >= --steps {a.steps}: no step is pruned", flush=True)
                sampler = W.PairedImportance(pool, a.seed, src.partner, at * a.batch, a.batch, a.fi_warmup, a.fi_cycle, N=src.N)
            else:
                turn = src.turn_draws(a.turn_boost, a.turn_deg, a.seed) if a.turn_boost > 1 else None
                if a.turn_share or practice is not None:
                    import stage5 as S5
                if a.turn_share:
                    turn = S5.TurnShare(src, a.turn_share, a.seed)
                    print("turn share: " + "; ".join(turn.lines), flush=True)
                sampler = W.PairedNumbered(pool, a.seed, src.partner, at * a.batch, turn=turn)
                if practice is not None:
                    partner, src = src.partner, S5.MixedSource(src, practice)
                    sampler = S5.MixPairs(lambda start: W.PairedNumbered(pool, a.seed, partner, start, turn=turn), practice.f, src.first,
                                          a.practice_share, a.practice_demo_share, a.seed, at * a.batch)
                    print(f"practice: {practice.f.summary()}; {sampler.k}% of the robot draws, {sampler.demos:.0%} of those demonstrations; the "
                          "run is private (sim_data)", flush=True)
            mine = RankSlice(sampler, a.batch, dist.rank, dist.world)
            read = NoContextText(src) if a.drop_context_text else src          # what the samples and their costs are read from
            if FR.on(a):
                read = FR.Tagged(read, a)
                if a.offline_recap_frac:
                    print(read.labels.report(a.offline_recap_frac, a.offline_recap_drop, a.offline_recap_min_eps), flush=True)
                if a.grasp_event_weight:
                    print(read.events(), flush=True)
            read = SA.StateJitter(read, a.so100_state_jitter, a.seed, a.state_clip) if a.so100_state_jitter else read
            if a.so100_mirror:
                import v2_frames as VF
                read = SA.Mirror(read, a.so100_mirror, a.seed, functools.partial(VF.fast_codes, fast))
            if a.so100_cam_drop:
                read = SA.CamDrop(read, a.so100_cam_drop, a.seed, settings.get("wrist_dropout", 0.0))
            read = FR.Last(read) if FR.on(a) else read
            per = dict(batch_size=a.micro_batch, drop_last=True)
            prices = functools.partial(LS.Costs, ask=bool(a.jepa_lm_queries)) if a.lm_nograd_split else W.DrawCosts
            if a.sort_buckets:                   # the same draws again, by length; as many rows a GPU as cost the same
                mine = SortBuckets(sampler, a.batch, dist.rank, dist.world, prices(read, settings, a.seed, vla.n_image), src.partner,
                                   balance=bool(a.balance_ranks), most=a.sort_buckets_cap, base=getattr(src, "base", None),
                                   forced=os.environ.get("OPI_TEST_FULL_BUCKET") == "1")
                if mine.forced:
                    print(f"WARNING OPI_TEST_FULL_BUCKET=1: a memory test and not a run: GPU {dist.world - 1} gets {mine.most} rows in every "
                          "step, the longest ones", flush=True)
                print(check_buckets(sampler, mine, dist), flush=True)
                per = {}
            elif a.balance_ranks and dist.on:      # the same draws, TD pairs together; which GPU takes which differs
                cost = prices(read, settings, a.seed, vla.n_image)
                mine = RankBalance(sampler, a.batch, dist.rank, dist.world, cost)
                print(check_balance(sampler, cost, a.batch, dist), flush=True)
            data, join = ((CountedSamples(read, prompter, settings, a.seed), counted_collate) if settings.get("reasoning") else
                          (W.V2Samples(read, prompter, settings, seed=a.seed), W.collate))
            if FR.on(a):
                data, join = FR.Samples(data, read, a, settings.get("act_dim") or V.ACT_DIM), FR.Collate(join)
            return src, iter(DataLoader(data, **per, **{"sampler" if per else "batch_sampler": mine},
                                        collate_fn=join, num_workers=workers, worker_init_fn=stay_through_a_stop,
                                        pin_memory=device == "cuda",
                                        **({"persistent_workers": True, "prefetch_factor": 2} if workers > 0 else {})))

        cool_at = cooldown_start(a)
        if cool_at is not None and not hasattr(mix, "cooldown"):
            print(f"cool-down: from step {cool_at}, the learning rates only (--v2-data {a.v2_data} has no cool-down mix)",
                  flush=True)
            cool_at = None

        def cooldown_stream(at):
            """The cool-down phase (V2.md, section 5e): the same sources reweighted, fewer wrist views dropped."""
            cool = mix.cooldown()
            print(f"== cool-down from step {cool_at} of {a.steps}: " + "\n   ".join(cool.describe())
                  + (f"\n   wrist dropout {a.cooldown_wrist_dropout:g}" if a.wrist else ""), flush=True)
            return robot_stream(cool, at, dict(v2s, wrist_dropout=a.cooldown_wrist_dropout) if a.wrist else v2s)

        cooling = cool_at is not None and step >= cool_at          # a run resumed inside the phase
        src, robot_it = cooldown_stream(step) if cooling else robot_stream(src, step, v2s)
        val_idx = fixed_subset(len(vsrc), a.val_samples, a.seed + 2)
        val_batches = lambda idx: DataLoader(torch.utils.data.Subset(W.V2Samples(vsrc, prompter, v2s, train=False), idx),
                                             **(dict(batch_size=a.val_batch) if not a.parallel_val else dict(batch_sampler=share.mine(
                                                 [list(range(k, min(k + a.val_batch, len(idx)))) for k in range(0, len(idx), a.val_batch)]))),
                                             collate_fn=W.collate, num_workers=workers, worker_init_fn=stay_through_a_stop)
        fixed_idx = {}
        if a.val_fixed_every and hasattr(vsrc, "locate") and dist.main:      # GPU 0 validates and writes the checkpoint's arguments
            import fixed_val as FV
            fixed_doc, fixed_idx = FV.settle(vsrc, out / FV.FILE, FV.parse_sizes(a.val_fixed), 45.0, val_idx if a.val_samples > 0 else (),
                                             a.val_index, resume, (was_args or {}).get("val_index_used"), lambda what: refuse_change(a, what))
            a.val_index_used = fixed_doc["hash"]
            print(FV.describe(fixed_doc), flush=True)
            drawn = fixed_idx.pop("mix")
            val_idx = drawn.tolist() if len(drawn) else val_idx
        if a.parallel_val:             # every GPU validates, on GPU 0's frames
            val_idx, fixed_idx = dist.broadcast((val_idx, fixed_idx))
        fixed_loaders = {k: val_batches(v.tolist()) for k, v in fixed_idx.items() if len(v)}
        val_loader = val_batches(val_idx)
        if with_video or a.jepa_future:      # the video checks per source (v2.source_checks), or those of the predicted future
            v2_source_loader = DataLoader(W.V2Samples(vsrc, prompter, v2s, train=False), collate_fn=W.collate, num_workers=workers,
                                          batch_sampler=share.mine(W.source_batches(vsrc, a.val_video_samples, a.val_batch, a.seed + 4)),
                                          worker_init_fn=stay_through_a_stop)
        v2_val_raws = [r for r in (W.read_sample(vsrc, i, seed=a.seed)[1] for i in val_idx[:: max(1, len(val_idx) // 32)][:32]) if W.shown_right(r)]
        if a.wrist:
            # the view checks (v2.view_report): the copycat samples plus up to 32 held-out samples with a
            # wrist view, the first ones found among the validation draws, at least 8 of them with two (a two-arm robot)
            two = lambda rs: sum(len(W.wrist_views(r)) == 2 for r in rs)
            picked = {int(i) for i in val_idx[:: max(1, len(val_idx) // 32)][:32]}
            wr = [r for r in v2_val_raws if r.get("has_wrist")]
            for i in val_idx[:512]:
                if len(wr) >= 32 and two(wr) >= 8:
                    break
                if int(i) not in picked:
                    r_ = W.read_sample(vsrc, int(i), seed=a.seed)[1]
                    if r_.get("has_wrist") and W.shown_right(r_) and (len(wr) < 32 or len(W.wrist_views(r_)) == 2):
                        wr.append(r_)
            v2_view_raws = [r for r in v2_val_raws if not r.get("has_wrist")] + wr
            print(f"wrist camera: on, dropout {a.wrist_dropout:g} in training; view checks on {len(v2_view_raws)} held-out "
                  f"samples, {len(wr)} with a wrist view ({two(wr)} with a left and a right one)", flush=True)
            if not wr:
                print("WARNING wrist camera: no held-out sample has a wrist view (no wrist sidecar under the v2 stores, "
                      "or --v2-data bridge): the run trains as without it", flush=True)
        train_frames = getattr(src, "f", tf_)
        if venc is not None and a.v2_data == "bridge":
            print(f"the clean current frame: encoded in each step by {venc.describe()}, outside the model, for the practice samples"
                  + (" and Bridge's (--no-video-data)" if a.no_video_data else "; Bridge's latents from the cache"), flush=True)
        elif venc is not None:
            on = [n for n, s_ in zip(getattr(src, "names", []), getattr(src, "sets", [])) if getattr(s_, "video", "") == "frames"]
            # Bridge as frames keeps the training statistics: they are of its own latents by the same encoder
            own = settle_latent_stats(a, src, vsrc, [n for n in on if n != "bridge"], VE.encoder_id(venc), was_args) if a.latent_stats == "per_source" else {}
            print(f"video targets: {'' if 'bridge' in on else 'Bridge from the latent cache; '}{', '.join(on) or 'no other source'} "
                  + ("cropped and jittered like the model's picture, " if a.video_augment and aug else "") + "as frames, encoded in "
                  f"each step by {venc.describe()}, outside the model (no gradient, no optimiser state, not sharded); "
                  + ("normalised with the training statistics, as Bridge's" if not own else
                     f"normalised with each source's own statistics ({', '.join(sorted(own))}; Bridge with the training statistics)"),
                  flush=True)
            if a.latent_check_frames > 0 and on and dist.main:
                sets = {n: s_ for n, s_ in zip(src.names, src.sets) if n in on}
                lines, warns = VE.latent_check(venc, sets, vla.video.lat_mean.float().cpu().numpy(),
                                               vla.video.lat_std.float().cpu().numpy(), n=a.latent_check_frames, seed=a.seed,
                                               own=own)
                print("\n".join(lines) + "".join(f"\nWARNING {w}" for w in warns), flush=True)
                venc.frames, venc.seconds = 0, 0.0
        print(f"v2: {len(src):,} robot training samples from {a.v2_data}; history {a.history} x {a.history_tokens} tokens "
              f"(vision graph on past frames: {'yes' if a.history_grad else 'no'}); reasoning "
              f"{'on' if a.reasoning else 'off'} (weight {a.reason_weight:g}{f', over a fixed {a.reason_denom:g} tokens a step' if a.reason_denom else ''}"
              f"{', no text between two labels' if a.drop_context_text else ''}); value expert {'on' if a.value else 'off'} "
              f"(weight {a.value_weight:g}); quality token {'off' if not a.quality else 'at q = 0 all run' if a.quality_start >= a.steps else 'on from step ' + str(a.quality_start)}; "
              + ("the value expert reads the policy's LM pass; " if v2t.one_lm_pass({"lengths": []} if a.pack else {}, step) else "")
              + f"action and state size {a.act_dim}", flush=True)
    elif a.stage == "2b":
        train_frames = BridgeFrames("train", root=a.data_root, state_clip=a.state_clip, action_clip=a.action_clip, action_scale=a.action_scale)
        val_frames = BridgeFrames("val", root=a.data_root, state_clip=a.state_clip, action_clip=a.action_clip, action_scale=a.action_scale)
        norm = train_frames.norm
        mean_raw = np.array(json.load(open(paths.store_meta / "stats.json"))["action"]["mean"], np.float32)
        pool = np.arange(len(train_frames)) if not a.overfit else np.array(fixed_subset(len(train_frames), a.overfit, a.seed))
        if a.overfit and a.video:     # the overfitting check with video: fixed frames of cached episodes
            have = np.flatnonzero(np.isin(train_frames.ep, cache.episodes("train")))
            pool = have[np.array(fixed_subset(len(have), a.overfit, a.seed))]
        aug = SA.make_aug(a.seed, a.crop_scale, a.crop_ratio) if a.image_aug else None
        text_table = require_text_table(train_frames, a.smoke) if a.vit_head_text else None
        if a.vit_head_text:
            require_text_table(val_frames, a.smoke)
            print(f"ViT head instruction: {len(text_table):,} cached text embeddings; text dropout {a.vit_text_dropout:g} in "
                  "training", flush=True)
        text_kw = dict(text=text_table, text_seed=a.seed)
        train_codes = FC.load_checked(codes_dir, train_frames, fast, "train", seed=a.seed) if codes_dir else None
        # Numbered: each draw carries its number, which seeds its crop and colour jitter, so a resumed
        # run sees the same pictures.
        bridge_order = lambda start: ResumableOrder(pool, a.seed, start)
        if a.turn_share:
            import stage5 as S5
            turned = S5.turned_rows(train_frames)
            bridge_order = lambda start: S5.TurnOrder(ResumableOrder, turned, a.turn_share, a.seed, start)
            print(f"turn share: {turned.mean():.1%} of Bridge's rows are in episodes with a wrist turn above 45 degrees; they get "
                  f"{a.turn_share:.0%} of its draws", flush=True)
        robot_frames, robot_codes, order = train_frames, train_codes, bridge_order(step * a.batch)
        if a.practice_root:
            import stage5 as S5
            practice = practice_frames(a, norm, train_frames.chunk_len, train_frames.future, was_args)
            robot_frames = S5.MixedFrames(train_frames, practice)
            robot_codes = S5.MixedCodes(train_codes, practice, fast) if train_codes is not None else None
            order = S5.MixOrder(bridge_order, practice, len(train_frames), a.practice_share, a.practice_demo_share, a.seed, step * a.batch)
            print(f"practice: {practice.summary()}; {order.k}% of the robot draws, {order.demos:.0%} of those demonstrations; the "
                  "run is private (sim_data)", flush=True)
        robot_loader = loader(RobotSamples(robot_frames, prompter, fast, latents=cache, codes=robot_codes, augment=aug,
                                           text_dropout=a.vit_text_dropout, **text_kw),
                              RankSlice(Numbered(order, step * a.batch), a.batch,
                                        dist.rank, dist.world), a.micro_batch, workers, device)
        print(f"robot frames: crop and colour jitter {'on' if aug else 'off'} in training, off in validation | FAST codes "
              f"{'precomputed' if train_codes is not None else 'encoded while loading'}", flush=True)
        robot_it = iter(robot_loader)
        val_idx = fixed_subset(len(val_frames), a.val_samples, a.seed + 2)
        example_idx = set(val_idx[:: max(1, len(val_idx) // max(1, a.examples))][: a.examples])
        val_codes = FC.load_checked(codes_dir, val_frames, fast, "val", seed=a.seed) if codes_dir else None
        val_loader = DataLoader(torch.utils.data.Subset(RobotSamples(val_frames, prompter, fast, codes=val_codes, **text_kw),
                                                        val_idx),
                                batch_size=a.val_batch, collate_fn=collate, num_workers=workers, worker_init_fn=stay_through_a_stop)
        if a.swap_check > 0:
            swap = SwapCheck(val_frames, val_idx, prompter, a.swap_check, a.seed)
            print(f"swap check: {swap.n} validation frames"
                  + (f"; no {' or '.join(swap.skipped)} swap (one value on more than half the frames)" if swap.skipped else ""),
                  flush=True)
        if with_video:      # the video checks: held-out frames of the cached validation episodes
            vval = BridgeFrames("val", root=a.data_root, latents=True, state_clip=a.state_clip, action_clip=a.action_clip, action_scale=a.action_scale)
            vidx = fixed_subset(len(vval), min(a.val_video_samples, len(vval)), a.seed + 4)
            vval_codes = FC.load_checked(codes_dir, vval, fast, "val", seed=a.seed) if codes_dir else None
            video_val_loader = DataLoader(torch.utils.data.Subset(RobotSamples(vval, prompter, fast, latents=cache,
                                                                               codes=vval_codes), vidx),
                                          batch_size=a.val_batch, collate_fn=collate, num_workers=workers, worker_init_fn=stay_through_a_stop)
            cached = np.isin(train_frames.ep, cache.episodes("train"))
            print(f"video: {int(cached.sum()):,} of {len(train_frames):,} training frames ({cached.mean():.1%}) have "
                  f"cached latents; latent mean {vla.video.lat_mean.cpu().numpy().round(3).tolist()}, std "
                  f"{vla.video.lat_std.cpu().numpy().round(3).tolist()}; {len(vidx)} held-out frames for the video checks",
                  flush=True)
    heldout = ImageTextRecords("heldout", root=it_root, d7_glob=None)   # fixed for the whole run
    held_idx = fixed_subset(len(heldout), min(a.val_samples, len(heldout)), a.seed + 3)
    held_ds = TextSamples(heldout, prompter, a.text_max_len, shuffle_turns=False)
    held_batches = lambda: (collate([held_ds[i] for i in held_idx[s:s + a.val_batch]]) for s in share.mine(range(0, len(held_idx), a.val_batch)))

    # ---- run page
    run_dir = page_out / "runs" / a.run_id
    if step > 0 and dist.main:
        trim_metrics(run_dir, step)
    lm_name = LM_NAMES[a.lm]
    every = {1: "every step", 2: "every other step"}.get(a.text_every, f"every {a.text_every}th step")
    if a.stage == "2a":
        data_text = (f"{len(text_recs):,} image-text training records, {a.steps * a.batch:,} draws"
                     + (f" with the {a.mix} mix" if MIXES[a.mix] != "records" else ""))
        losses = [{"key": "text", "label": "Answers to image questions (language model)"}]
        title = f"Stage 2a: {lm_name} connects to the image"
        highlight = ["projector", "lm"] if a.vision_freeze_steps < 0 else ["vision", "projector", "lm"]
        vis = ("The SigLIP 2 vision encoder stays fixed throughout." if a.vision_freeze_steps < 0 else
               f"The vision encoder joins at step {a.vision_freeze_steps}.")
        notes = (f"The text-only language model {lm_name} learns to read the image tokens that a new projector makes "
                 "from SigLIP 2 features. This short part uses image-text examples only, with the loss on the answers. "
                 f"For the first {a.freeze_steps} steps only the projector trains; then the language model joins. {vis} "
                 "We score the gate on the projector-only model first, so the final gate can show how much the language "
                 "model's training added. The learning-rate chart shows the language model's rate.")
    else:
        n_eps = len(np.unique(train_frames.ep)) if train_frames is not None else 0
        data_text = (f"the Bridge training split ({n_eps:,} episodes, {len(train_frames):,} frames), with image-text "
                     f"examples on {every}")
        losses = [{"key": "flow", "label": "Flow matching (action expert)"},
                  {"key": "fast", "label": "FAST action tokens (language model)"},
                  {"key": "text", "label": "Image-text answers (language model)"}]
        if a.vit_action_loss_weight > 0:
            losses.append({"key": "vit", "label": "Actions from the vision encoder alone (l1)"})
        title = f"Stage 2b: {lm_name} learns to act"
        highlight = ["vision", "projector", "lm", "fast", "expert"]
        if v2t is not None:
            if a.reasoning:
                losses.append({"key": "reason", "label": "Reasoning text (language model)"})
            if a.value:
                losses.append({"key": "value", "label": "Value, distributional TD (value expert)"})
        if with_video:
            losses.append({"key": "video", "label": "Future video latents (action expert)"})
            if a.self_flow_weight > 0:
                losses.append({"key": "selfflow", "label": "Self-flow, 1 - cosine (action expert)"})
            title = f"Stage 2b with video: {lm_name} learns to act and to predict the next 2 seconds"
            highlight = highlight + ["video"]
        if a.jepa_future:
            losses.append({"key": "jepa", "label": "What changes in the next 2 frames, as V-JEPA 2 sees it (1: no better than a copy of now)"})
        vit = (f" A small head on the vision encoder also predicts the action chunk (an l1 loss at weight "
               f"{a.vit_action_loss_weight:g}), as in π1, so the vision encoder learns from actions directly."
               if a.vit_action_loss_weight > 0 else "")
        notes = ("The joint run: robot actions and image-text train together from the first step. Knowledge insulation "
                 "keeps the action expert's gradient out of the language model, which learns about actions only from "
                 f"FAST action tokens. The vision encoder starts training at step {a.vision_freeze_steps}, the language "
                 f"model at step {a.freeze_steps}; then their learning rates rise. Image-text examples come in on {every} "
                 f"at a loss weight of {a.text_weight:g}.{vit} The learning-rate chart shows the language model's rate.")
        if a.video:
            ahead = (1, 2)
            if a.v2_data != "bridge" and hasattr(src, "quality_problems"):      # the v2 loader's own targets
                from load_options import LoadOptions
                ahead = LoadOptions.from_env().video_seconds
            notes += (" Video prediction (π1, section 3.3): in the same pass the action expert also predicts the Wan 2.1 "
                      f"latents of the frames {' and '.join(f'{x:g}' for x in ahead)} seconds ahead, by flow matching, at a loss weight of "
                      f"{a.video_weight:g}. Video tokens see the action tokens, never the other way round, so the robot "
                      + ("runs without them; the actions read only the clean latent of the current frame. "
                         if a.action_latent else "runs without them. ")
                      + (f"On {a.video_clean_actions:.0%} of the samples the video tokens read the true actions, not the noisy ones. "
                         if a.video_clean_actions else "") + "Everything else is the plain stage-2b run, step for step.")
    if a.overfit:
        data_text = f"{a.overfit} fixed examples (an overfitting check)"
    log = MG.Quiet() if not dist.main else RunLogger(page_out, a.run_id, a.steps, publish=not a.no_publish, publish_every_hours=a.publish_every_min / 60, info={
        "stage": 3 if a.video else 2, "stage_name": "Imagining the future" if a.video else "The base model", "title": title,
        "model": f"{lm_name} with SigLIP 2" + (" and an action expert" if a.stage == "2b" else ""),
        "params": f"{counts['total'] / 1e9:.2f}B", "cards": dist.world, "card": card_label(device), "batch_size": a.batch,
        "data": data_text, "starts_from": starts_from or "", "losses": losses, "architecture": "base",
        "highlight": highlight, "notes": notes, "lm_name": lm_name,
        "lm_params": f"about {counts['lm'] / 1e9 + counts['word_table'] / 1e9:.2f}B",
    })

    stop = {"why": None}

    def listen():
        """The stop signals only mark the stop. Several GPUs: they agree on it at the end of a step. Set again at the end of every step: the
        first kernel that torch.compile makes with Triton puts Triton's own handlers in their place, and those let a second signal kill the
        run without a save (GNU timeout sends two)."""
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(sig, lambda s, f: stop.update(**{"sig" if dist.on else "why": f"signal {s}"}))
    listen()

    saver = MG.BackgroundSave(dist, a.dist_timeout_min) if a.async_save else None
    if saver is not None:
        print("checkpoints: written by a thread while training goes on (--async-save)", flush=True)
        log.disk_busy = saver.writing            # on a Modal volume a new file waited up to 17 s for the checkpoint, and every GPU with it

    def saved_at(at):
        """<out>/ckpt/step.json, once the checkpoint is whole. For modal/keep_running.py, which has no torch to read the checkpoint with."""
        if dist.main:
            f = out / "ckpt" / "step.json"
            try:
                f.with_name("step.json.tmp").write_text(json.dumps(dict(step=at)) + "\n")
                os.replace(f.with_name("step.json.tmp"), f)
            except OSError as e:
                print(f"WARNING step {at}: the checkpoint is written, but not {f.name}: {e}", flush=True)

    def checkpoint(at):
        if saver is not None:
            saver.join()                  # one at a time: the save before this one, or what it failed of
        shadows = [m.state_dict() for m in (teacher, getattr(v2t, "ema", None)) if m is not None]
        ok = all_finite([vla.state_dict(), opt.state_dict()["state"], *shadows, ema.shadow if ema is not None else None])
        if dist.max([not ok])[0]:      # every GPU stops here together
            raise SystemExit(f"step {at}: a weight, an optimiser moment or an EMA is not finite, so nothing is saved: the "
                             f"last checkpoint stays as it is")
        if dist.on:
            st = dict(step=at, model=MG.local_state(vla, skip=() if dist.main else MG.table_keys(vla)),
                      opt=MG.local_tree(opt.state_dict()), gen=gen.get_state(), torch_rng=torch.get_rng_state())
            if a.video:
                st["vgen"] = vgen.get_state()
            if teacher is not None:
                st["ema"] = MG.local_state(teacher)       # the self-flow teacher, as in latest.pt
            if v2t is not None:
                st["v2"] = MG.local_tree(v2t.state_dict())
            if ema is not None:
                st["eval_ema"] = ema.state_dict()        # this GPU's share of the evaluation EMA
            meta = dict(step=at, args=vars(a), params=counts, starts_from=starts_from, saved=datetime.now(timezone.utc).isoformat())
            if saver is None:
                MG.save(shard_dir, dist, st, meta, keep=a.keep_ckpts)
                saved_at(at)
                return
            if ema is not None:                          # the tensors above are copies; this one is the EMA itself
                st["eval_ema"] = MG.snapshot(st["eval_ema"])
            saver.start(f"the checkpoint of step {at}", [*MG.save_steps(shard_dir, dist, st, MG.snapshot(meta), keep=a.keep_ckpts), lambda: saved_at(at)])
            return
        extra = dict(vgen=vgen.get_state()) if a.video else {}
        if teacher is not None:
            extra["ema"] = teacher.state_dict()
        if v2t is not None:
            extra["v2"] = v2t.state_dict()
        if ema is not None:
            extra["eval_ema"] = ema.state_dict()
        if a.merged_final and a.keep_free_gb:      # the new file stands beside the old one until it is whole
            size = 1.2 * sum(p.numel() for p in vla.parameters()) * 4 * 4       # weights, two moments, the evaluation EMA
            free = shutil.disk_usage(out).free
            if free - size < a.keep_free_gb * 1e9:
                print(f"NOT saved at step {at}: {free / 1e9:.0f} GB free on the disk, {size / 1e9:.0f} needed and {a.keep_free_gb:.0f} to be left", flush=True)
                return
        whole = dict(model=vla.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                     torch_rng=torch.get_rng_state(), step=at, args=vars(a), params=counts,
                     starts_from=starts_from, saved=datetime.now(timezone.utc).isoformat(), **extra)
        if saver is None:
            save_checkpoint(ckpt_path, whole)
            saved_at(at)
            return
        whole = MG.snapshot(whole)
        saver.start(f"the checkpoint of step {at}", [lambda: save_checkpoint(ckpt_path, whole), lambda: saved_at(at)])

    def keep_weights(at):
        """<out>/weights/step<at>.pt: final.pt's layout, the parameters in bfloat16 (buffers as they are). Every GPU calls it."""
        t0, path = time.time(), out / "weights" / f"step{at:07d}.pt"
        if dist.max([not all_finite([vla.state_dict(), ema.shadow if ema is not None else None])])[0]:
            raise SystemExit(f"step {at}: a weight or an EMA is not finite, so nothing is saved: the last checkpoint stays as it is")
        names = {n for n, _ in vla.named_parameters()}
        small = lambda sd: {k: v.detach().to("cpu", torch.bfloat16 if k in names and v.is_floating_point() else v.dtype, copy=True)
                            for k, v in sd.items()} if dist.main else {}
        obj = dict(model=small(shards.full(vla.state_dict()) if shards else vla.state_dict()))
        if ema is not None:
            obj.update(ema=small(shards.full_shadow(ema.shadow) if shards else ema.shadow), ema_info=ema.info())
        if dist.main:
            try:
                save_checkpoint(path, dict(obj, step=at, args=vars(a), params=counts, starts_from=starts_from,
                                           note="weights stored in bfloat16; they load into the float32 model as usual"))
                print(f"kept the weights of step {at}: {path} ({path.stat().st_size / 1e9:.1f} GB, {time.time() - t0:.0f} s)", flush=True)
            except (OSError, RuntimeError) as e:      # a full disk: torch.save raises RuntimeError. The run goes on
                path.with_name(path.name + f".tmp{os.getpid()}").unlink(missing_ok=True)
                print(f"WARNING step {at}: the weights could not be kept in {path}: {e}", flush=True)

    def run_validation(at):
        log.status(at, "evaluating", message=f"validating at step {at}")
        t0 = time.time()
        row = {}
        tv = validate_text(vla, held_batches(), device, amp, share)
        row["val"] = {"text": round(tv["text"], 5)}
        detail = dict(weights="raw", text_acc=round(tv["text_acc"], 4), text_seconds=round(time.time() - t0, 1))
        t1 = time.time()
        if v2t is not None:
            import v2 as W
            spent = (venc.frames, venc.seconds) if venc is not None else None      # the log's encoder time is the steps' alone
            if parts is not None:
                parts.on = True
            res = W.validate(vla, v2s, val_loader, v2_val_raws, prompter, device, amp, a.sample_steps,
                             view_raws=v2_view_raws, source_loader=None if a.jepa_future else v2_source_loader, one_lm_pass=bool(a.pack), share=share,
                             turns=getattr(vsrc, "chunk_turns", None))
            if parts is not None:
                parts.on, mine = False, parts.take()
                detail["flow_parts"] = FP.means(share.dist.sum(mine) if share.dist else mine)
                print(f"[val {at}] {FP.line(detail['flow_parts'])}", flush=True)
            row["val"].update({k: round(res[k], 5) for k in ("flow", "fast", "reason", "value") if k in res})
            detail.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()
                           if k not in ("flow", "fast", "reason", "value")})
            print(f"[val {at}] v2: " + " | ".join(f"{k} {v:.4f}" for k, v in res.items() if isinstance(v, float))
                  + (f" | copycat {res['copycat']}" if "copycat" in res else "")
                  + (f" | views {res['views']}" if "views" in res else ""), flush=True)
            for name, ps in [*res["per_source"].items(), *((f"robot {n}", x) for n, x in res["per_robot"].items())]:
                print(f"[val {at}] v2 {name}: " + " | ".join(f"{k} {v}" for k, v in ps.items() if v is not None), flush=True)
            for line in W.value_lines(res):
                print(f"[val {at}] {line}", flush=True)
            if jenc is not None:
                detail["jepa"] = JF.validate(vla, v2_source_loader, jenc, device, amp, share, steps=a.sample_steps, bidir=bool(a.jepa_bidir),
                                             joint=JF.joint_share(a, at), clean=bool(a.jepa_clean_action), gradients=not dist.on)
                if "jepa_fvu" in detail["jepa"]:
                    row["val"]["jepa"] = detail["jepa"]["jepa_fvu"]
                for name, ps in [("all", {k: v for k, v in detail["jepa"].items() if k != "per_source"}), *detail["jepa"].get("per_source", {}).items()]:
                    print(f"[val {at}] predicted future, {name}: " + " | ".join(f"{k} {v}" for k, v in ps.items()), flush=True)
            if fixed_loaders and (at == a.steps or not a.val_every or (at % a.val_every == 0 and at // a.val_every % a.val_fixed_every == 0)):
                import fixed_val as FV
                t2 = time.time()
                detail["fixed"] = FV.evaluate(vla, v2s, fixed_loaders, prompter, device, amp, a.sample_steps, one_lm_pass=bool(a.pack), share=share,
                                              turns=getattr(vsrc, "chunk_turns", None))
                detail["fixed_seconds"] = round(time.time() - t2, 1)
                for name, ps in detail["fixed"].items():
                    for sub, x in (ps.items() if name in ("source", "domain") else [("", ps)]):
                        print(f"[fixed {at}] {name} {sub}".rstrip() + ": " + " | ".join(
                            f"{k} {v}" for k, v in x.items() if v is not None and not isinstance(v, dict)), flush=True)
                for line in W.value_lines(FV.domain_numbers(detail["fixed"])):
                    print(f"[fixed {at}] {line}", flush=True)
            if venc is not None:      # after the fixed frames, which are encoded too
                venc.frames, venc.seconds = spent
        elif a.stage == "2b":
            res, got = validate_robot(vla, val_loader, norm, mean_raw, device, amp, a.sample_steps, example_idx,
                                      vit_text=a.vit_head_text)
            row["val"].update(flow=round(res["flow"], 5), fast=round(res["fast"], 5))
            if a.vit_action_loss_weight > 0:
                row["val"]["vit"] = round(res["vit"], 5)
            detail.update(short_val(res), fast_acc=round(res["fast_acc"], 4), fast_dropped=round(res["fast_dropped"], 4),
                          vit_l1=round(res["vit_l1"], 5), base_l1=round(res["base_l1"], 5),
                          vit_over_base=round(res["vit_over_base"], 4), clipped=round(res["clipped"], 5),
                          action_accuracy={k: round(v, 4) for k, v in res["action_accuracy"].items()})
            if "vit_null_l1" in res:
                detail["vit_null_l1"] = round(res["vit_null_l1"], 5)
            print(f"[val {at}] flow {res['flow']:.4f} | FAST {res['fast']:.3f} (acc {res['fast_acc']:.3f}) | chunk MSE "
                  f"{res['norm_mse']:.4f} (average action {res['base_norm_mse']:.4f}) | MAE {res['norm_mae']:.4f} "
                  f"({res['base_norm_mae']:.4f}) | gripper {res['gripper_accuracy']:.3f} | ViT head l1 {res['vit']:.4f}",
                  flush=True)
            print(f"[val {at}] action accuracy (all 7 within t) " + ", ".join(
                f"{k} {v:.3f}" for k, v in res["action_accuracy"].items()) + f" | clipped {res['clipped']:.4f} | ViT head "
                f"l1 / average action {res['vit_l1']:.4f} / {res['base_l1']:.4f} = {res['vit_over_base']:.3f}"
                + (f", with the null vector {res['vit_null_l1']:.4f}" if "vit_null_l1" in res else ""), flush=True)
            if swap is not None:
                sw = swap.run(vla, device, amp, a.sample_steps)
                detail.update(sw)
                fmt = lambda k: f"{sw[k]:.4f}" if k in sw else "n/a"
                print(f"[val {at}] swap check ({sw['swap_samples']} frames): another instruction moves the chunk by "
                      f"{fmt('instr_swap_mae')} (first action {fmt('instr_swap_step0_mae')}), another picture by "
                      f"{fmt('image_swap_mae')} ({fmt('image_swap_step0_mae')}) | MAE against the truth {fmt('swap_norm_mae')}, "
                      f"with another instruction {fmt('instr_swap_val_mae')}, with another picture {fmt('image_swap_val_mae')} "
                      f"| {sw['swap_seconds']:.1f} s", flush=True)
            if got:
                folder = log.sample_dir(at)
                exs = []
                for k, idx in enumerate(sorted(got)):
                    g = got[idx]
                    draw_example(g["image"], g["true"], g["pred"], folder / f"example-{k}.jpg")
                    exs.append({"image": f"{folder.name}/example-{k}.jpg",
                                "instruction": val_frames.episode_instruction[int(val_frames.ep[idx])], "dims": DIMS,
                                "true": np.round(g["true"], 5).tolist(), "pred": np.round(g["pred"], 5).tolist()})
                log.add_checkpoint(at, examples=exs)
            if video_val_loader is not None:
                rv = validate_video(vla, video_val_loader, device, amp)
                row["val"]["video"] = round(rv["video"], 5)
                detail.update({k: round(v, 5) for k, v in rv.items() if k != "video"})
                print(f"[val {at}] video {rv['video']:.4f} | with clean actions {rv['video_clean_actions']:.4f}, with "
                      f"pure-noise actions {rv['video_noise_actions']:.4f} | one-step future MSE {rv['x0_mse']:.4f} against "
                      f"copying the current frame {rv['copy_current_mse']:.4f} ({rv['frames']} frames)", flush=True)
        detail["robot_seconds"] = round(time.time() - t1, 1)
        n_val = getattr(run_validation, "n", 0)
        run_validation.n = n_val + 1
        if a.gate_every and n_val % a.gate_every == 0 and not a.overfit:
            gr = G.run_gate(vla, prompter, it_root, device, amp, a.gate_vqa, a.gate_box, shuffled=False,
                            batch=a.val_batch // 2 or 1, share=share)
            row["gate"] = G.gate_metrics(gr)
            detail["gate_seconds"] = gr["seconds"]
        print(f"[val {at}] held-out answers: loss {tv['text']:.4f}, token accuracy {tv['text_acc']:.3f}"
              + (f" | gate check: {row['gate']}" if "gate" in row else "") + f" | {time.time() - t0:.0f} s (answers {detail['text_seconds']:.0f}, robot "
              f"{detail['robot_seconds']:.0f}, gate check {detail.get('gate_seconds', 0):.0f})", flush=True)
        log.log(at, val_detail=detail, **row)
        return row

    baseline_json = out / "gate-baseline.json"

    def gate_baseline(at):
        """2a: the gate's scores on the projector-only model (LM and vision encoder as loaded), on
        the same held-out questions the final gate uses, and its weights (baseline.pt), so that the
        comparison can be made again later with gate.py --as-baseline."""
        log.status(at, "evaluating", message=f"scoring the projector-only baseline at step {at}")
        sd = shards.full(vla.state_dict()) if shards else vla.state_dict()
        if dist.main:
            save_checkpoint(out / "baseline.pt", dict(model=sd, step=at, args=vars(a), params=counts,
                                                      starts_from=starts_from))
        del sd
        if feed is not None:
            feed.idle()
        with shards.rank0() if shards else contextlib.nullcontext(True) as go:
            if go:
                gr = G.run_gate(vla, prompter, it_root, device, amp, 0, 0, shuffled=True, batch=a.val_batch // 2 or 1)
                gr.update(ckpt_step=at, lm=a.lm, stage=a.stage, what="projector-only baseline")
                baseline_json.write_text(json.dumps(gr, indent=1) + "\n")
                log.log(at, gate_baseline=G.gate_metrics(gr))
                print(f"[baseline {at}] {G.summary(gr)} | wrote {baseline_json}", flush=True)

    def validate(at):
        """run_validation; on several GPUs on GPU 0 alone (multigpu.Shards.rank0), or on each its share (--parallel-val)."""
        if feed is not None:      # validation reads samples and starts processes in this one: not beside the feed's thread
            feed.idle()
        if saver is not None:     # nor beside the thread that writes a checkpoint
            saver.join()
        if shards is None:
            return run_validation(at)
        with shards.rank0(every=bool(a.parallel_val)) as go:
            if go:
                rng = torch.get_rng_state()
                run_validation(at)
                if not dist.main:      # a DataLoader draws a seed from torch's own stream: this GPU's goes on as if it had waited
                    torch.set_rng_state(rng)

    print(f"== stage {a.stage} | {a.lm} | run {a.run_id} | {device}, {precision}, batch {a.batch} "
          f"({a.batch // a.micro_batch} x {a.micro_batch}), text batch {a.text_batch} ({a.text_batch // a.text_micro_batch} x "
          f"{a.text_micro_batch}) every {a.text_every} step(s), weight {a.text_weight:g}, mix {a.mix} | ViT head weight "
          f"{a.vit_action_loss_weight:g} | recipe {a.recipe} | {a.steps} steps | {workers} workers", flush=True)
    print("schedule: LM from step %d (ramp %d) to %.1e; vision %s; new parts %.1e" % (
        a.freeze_steps, a.ramp_steps, a.lr_lm,
        "fixed" if a.vision_freeze_steps < 0 or a.lr_vision == 0 else
        f"from step {a.vision_freeze_steps} (ramp {a.vision_ramp_steps}) to {a.lr_vision:.1e}", a.lr_new)
          + (f" (warm-up {a.new_warmup})" if a.new_warmup else "")
          + (f", {a.lr_new_pre:.1e} before the LM joins" if a.lr_new_pre else "")
          + (f"; cool-down over the last {a.decay_frac:.0%} to {a.decay_to:g}x" if a.decay_frac else ""), flush=True)
    if a.freeze_backbone_at:
        print(f"backbone: stands still from step {a.freeze_backbone_at}"
              + (f", its rates down to 0 over the {a.backbone_cool_steps} steps before it" if a.backbone_cool_steps else "")
              + ("" if a.freeze_backbone_at < a.steps else f"; WARNING this run ends at step {a.steps}, before that"), flush=True)
    if a.stage == "2b":
        print(f"2b: clip {a.clip:g} ({'backbone and action expert apart' if a.clip_mode == 'split' else 'one for all'}) | "
              + (f"evaluation EMA {a.eval_ema:g} every {a.eval_ema_every} step(s) on the "
                 f"{'CPU' if a.eval_ema_device == 'cpu' else 'model device'}" if ema else "no evaluation EMA")
              + f" | ViT head {'reads the instruction' if a.vit_head_text else 'sees the image only'} | crop area "
              f"{a.crop_scale[0]:g}-{a.crop_scale[1]:g}, ratio {a.crop_ratio[0]:g}-{a.crop_ratio[1]:g} | vision gradient "
              f"check {'every ' + str(a.grad_diag_every) + ' steps' if a.grad_diag_every else 'off'}", flush=True)
    print("parameters: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)
    if a.no_video_data:
        print("video: no target, no teacher, no video loss; " + ("only the input parts train, through which the actions read the clean current frame"
              if a.action_latent else "its parts stay as they are"), flush=True)
    elif a.video:
        print(f"video: weight {a.video_weight:g}, motion weight {a.video_motion_weight:g}, self-flow {a.self_flow_weight:g} (student layer {vla.video.student_layer}, "
              f"teacher layer {vla.video.teacher_layer}, EMA {a.ema_decay}), schedule shift {a.video_shift:g}, second-time "
              f"share {a.video_mask_ratio:g}, clean current frame {'on' if not a.no_video_context else 'off'}, adaptive norm "
              f"on actions {'on' if a.action_adarms else 'off'}, actions read the clean current frame "
              f"{'yes' if a.action_latent else 'no'}, expert recomputed {'yes' if vla.expert.checkpoint else 'no'}",
              flush=True)

    if jenc is not None:
        print(f"future: {a.jepa_tokens} rows in the action expert, {'each from its own cell of the current picture,' if a.jepa_look else 'all alike at the start (--jepa-look 0),'} predict the change of {JF.N_FUTURE} frames after its layer {vla.jepa.layer} of {len(vla.expert.layers)}, against {jenc.describe()}, "
              f"weight {a.jepa_weight:g}; the actions of a growing share of the samples read them, {JF.open_share(10 ** 9, 0):g} from step {a.jepa_from + a.jepa_action_warm_steps}; "
              + (f"in {a.jepa_bidir:g} of the samples with actions the rows read the actions too (--jepa-bidir); " if a.jepa_bidir else "") + "no Wan encoder, "
              f"expert recomputed {'yes' if vla.expert.checkpoint else 'no'}" + ("; the frozen encoder runs on a CUDA stream of its own (--jepa-async-stream)" if jepa_beside else ""), flush=True)
        if a.jepa_global_denom:
            print("future, ratios: over the samples of the whole step on every GPU, so the same however the draws are shared out (--jepa-global-denom)", flush=True)
        if a.jepa_joint:
            print(f"future, joint target: a second head on these rows predicts now and each future frame encoded as one clip; {a.jepa_joint:g} of the weight, "
                  f"in full from step {a.jepa_joint_from + a.jepa_action_warm_steps} (--jepa-joint)", flush=True)
        if a.jepa_lm_queries:
            print(f"future, LM: {vla.jepa_lm.tokens} rows behind the LM's sequence predict the same after its layer {vla.jepa_lm.layer} of {vla.lm.n_layers}, weight "
                  f"{a.jepa_lm_queries:g}, in full from step {a.jepa_lm_from + a.jepa_lm_warmup}; {a.jepa_lm_hide_fast:g} of the samples hide their FAST tokens from them; no token "
                  "and no expert reads them, and no server makes them (--jepa-lm-queries)", flush=True)
        if a.jepa_clean_action:
            print(f"future, clean actions: in {a.jepa_clean_action:g} of the samples with actions the rows read a clean copy of them and the actions read no row; "
                  f"{a.jepa_blind_text:g} of those hide the instruction from the rows (--jepa-clean-action). After the warm-up {JF.OPEN:g} of the other samples' actions read "
                  f"the rows, as without the flag, so {JF.OPEN * (1 - a.jepa_clean_action):.4g} of all samples with actions", flush=True)

    import step_profile as SP
    prof = SP.Off()
    if a.profile_from > 0:
        prof = SP.StepProfile(out, a.profile_from, a.profile_steps, device, dist.main, dist.world)
        prof.attach(vla, v2t, venc, teacher)

    # ---- training
    feed = DeviceFeed(device) if a.device_prefetch else None
    probe = None
    if os.environ.get("OPI_SYSPROBE"):      # a systems measurement (modal/v2_sysprobe.py), never a real run
        import sysprobe
        probe = sysprobe.Probe(os.environ["OPI_SYSPROBE"], dist, vla, opt, shards, teacher, v2t, ema, feed, saver)

    def on_the_way(bs, group=False):
        """The feed's part of a step's work: (the batches for the counts and the log, the same ones for the GPU)."""
        lost = {k: sum(b.pop(k, 0) for b in bs) for k in ("substituted", *CUTS)}
        if group:
            bs = regroup_by_length(bs, a.text_micro_batch, prompter.pad_id)
        gpu = [dict(b, **(V.host_parts(b, bool(a.sparse_last_lm)) if a.pack else {})) for b in bs]
        bs[0].update({k: n for k, n in lost.items() if n})
        return bs, gpu

    encode_ahead = None
    if a.wan_prefetch:      # W.encode_video without the profiler's clock, which is the step's
        plain_encode = getattr(W.encode_video, "__wrapped__", W.encode_video)

        def encode_ahead(b):
            """The latents of a batch that is on the GPU already, on the feed's stream, and what they took (for the log)."""
            work = []
            b = plain_encode(b, lambda frames: venc.encode(frames, work), (vla.video.lat_mean, vla.video.lat_std))
            return dict(b, encoder_work=work)
        venc.warm()
    if a.jepa_prefetch:
        def encode_ahead(b):  # noqa: F811: --wan-prefetch and V-JEPA 2 are never together
            return JF.with_targets(b, jenc, joint=bool(a.jepa_joint))

    def feed_robot():
        at = itertools.count(step)         # the step that each fetch is for: they run a step ahead of the loop
        feed.line("robot", lambda it=robot_it: take(it, a.batch // dist.world // a.micro_batch),
                  lambda bs: on_the_way(without_words(bs) if sched.backbone_done(next(at)) else bs), encode_ahead)

    if feed is not None:
        if a.stage == "2b":
            feed_robot()
        feed.line("text", lambda: take(text_it, a.text_batch // dist.world // a.text_micro_batch),
                  lambda bs: on_the_way(bs, group=not a.no_length_groups))
        print("device prefetch: a thread fetches and copies the next step's batches while a step runs"
              + (", and encodes their video targets" if a.wan_prefetch or a.jepa_prefetch else ""), flush=True)
    last_ckpt, t_log = time.time(), time.time()
    agg = dict(n=0, samples=0, gnorm=0.0, wait=0.0)
    sums = {k: 0.0 for k in ("flow", "fast", "vit", "text", "n_text_steps", "fast_tok", "fast_ok", "text_tok", "text_ok",
                             "dropped", "coded", "robot", "video", "selfflow", "with_video")}
    if v2t is not None:
        sums.update({k: 0.0 for k in ("reason", "value", "reason_tok", "reason_ok", "adv", "adv_sq", "value_samples", "q",
                                      "n_reason_steps", "n_value_steps", "neg_n", "neg_gap", "instr_dropped", *VALUE_PARTS)})
        sums["n_plans"], plan = 0.0, plan_start(prompter)
    if jenc is not None:
        jepa_keys = JF.keys(a)
        sums.update({k: 0.0 for k in ("jepa", "n_jepa_steps", *jepa_keys)})
    sums.update({k: 0.0 for k in FR.keys(a)})
    v2acc, by_source = {}, {}
    n_bad = bad_run = replaced = n_replaced = 0      # steps left out (in all, in a row); unreadable samples replaced
    written = [0, 0]                                 # reason_drift's: the reasoning tokens of the steps since it last looked, and their number
    cuts = [0, 0]                                    # CUTS since the last log line
    NBINS = 4
    vbins = np.zeros((2, NBINS))      # the video loss by action noise level: sums, token counts
    status = "done"
    first = {}
    if a.stage == "2a" and step > a.freeze_steps and not baseline_json.exists() and not a.no_baseline and not a.overfit:
        print(f"warning: no {baseline_json.name}; make it with gate.py --as-baseline on a projector-only checkpoint, "
              "or the final gate cannot compare", flush=True)
    # A step's numbers for the log. read: each loss dict's, on the spot, or with --async-opt-sync once the optimiser has its work (V.Reading); the two functions below add them up.
    read = functools.partial(V.Reading, send=True) if late else V.numbers
    there = lambda o: o.get() if late else o

    def next_text():
        """The step's image-text micro-batches: (on the CPU, on the GPU if they are there already, the answer tokens of the whole step)."""
        nonlocal replaced
        t_wait = time.time()
        with prof.span("data wait"):
            if feed is not None:
                tb, tb_gpu = feed.next("text")
            else:
                tb, tb_gpu = take(text_it, a.text_batch // dist.world // a.text_micro_batch), None
        agg["wait"] += time.time() - t_wait
        if probe is not None:
            probe.batch(tb, "text_batch")
        replaced += sum(b.pop("substituted", 0) for b in tb)
        if not a.no_length_groups and tb_gpu is None:
            tb = regroup_by_length(tb, a.text_micro_batch, prompter.pad_id)
        n_text = count(tb, "text_tgt", lambda t: t >= 0)
        return tb, tb_gpu, dist.sum([n_text])[0] if dist.on else n_text

    def text_on_gpu(k_b):
        if tb_gpu is not None:
            return tb_gpu[k_b]
        return to_device(dict(tb[k_b], **V.host_parts(tb[k_b], bool(a.sparse_last_lm))) if a.pack else tb[k_b], device)

    def robot_numbers():
        nonlocal jacc, gacc
        f_sum = fl_sum = v_sum = vid_sum = sf_sum = 0.0
        ok0, dr0, vb0 = sums["fast_ok"], sums["dropped"], vbins.copy()
        for o, sources, n_fast_dropped in robot_got:
            o = there(o)
            if sources is not None:
                add_rows(by_source, sources, o)
            if v2t is not None:
                for k in ("reason_sum", "value_sum", "adv_sum", "adv_sq", "q_sum", "neg_n", "neg_gap_sum", *VALUE_PARTS):
                    if k in o:
                        v2acc[k] = v2acc.get(k, 0.0) + float(o[k])
                v2acc["reason_ok"] = v2acc.get("reason_ok", 0.0) + o["reason_correct"]
            if "video_sum" in o:
                vid_sum += o["video_sum"]
                sf_sum += o.get("selfflow_sum", 0.0)
                vbins[0] += o["video_bin_sum"]
                vbins[1] += o["video_bin_n"]
            if jenc is not None:
                jacc = {k: v + (o[k] if k in o or not frozen else 0.0) for k, v in jacc.items()}      # frozen: no LM_KEYS
            if a.grasp_event_weight:
                gacc = {k: v + o[k] for k, v in gacc.items()}
            f_sum += o["fast_sum"]
            fl_sum += o["flow_sum"]
            v_sum += o["vit_sum"]
            sums["fast_ok"] += int(o["fast_correct"])
            sums["dropped"] += n_fast_dropped
        if dist.on:      # the step's sums over every GPU, for the logs
            v2k = (("reason_sum", "value_sum", "adv_sum", "adv_sq", "q_sum", "reason_ok", "neg_n", "neg_gap_sum", *VALUE_PARTS)
                   if v2t is not None else ())
            got = dist.sum([f_sum, fl_sum, v_sum, vid_sum, sf_sum, sums["fast_ok"] - ok0, sums["dropped"] - dr0,
                            *(vbins - vb0).ravel(), *(v2acc.get(k, 0.0) for k in v2k)])
            f_sum, fl_sum, v_sum, vid_sum, sf_sum = got[:5]
            sums["fast_ok"], sums["dropped"] = ok0 + got[5], dr0 + got[6]
            vbins[:] = vb0 + np.array(got[7:7 + vbins.size]).reshape(vbins.shape)
            v2acc.update(zip(v2k, got[7 + vbins.size:]))
        losses_now.update(**({} if frozen else dict(fast=f_sum / max(n_fast, 1))), flow=fl_sum / max(n_flow, 1))
        if jenc is not None:
            jacc = dict(zip(jepa_keys, dist.sum([jacc[k] for k in jepa_keys])))
            for k, v in jacc.items():
                sums[k] += v
            if n_jepa:
                losses_now["jepa"] = jacc["jepa_sum"] / n_jepa
                sums["n_jepa_steps"] += 1
        if a.grasp_event_weight:
            for k, v in zip(gacc, dist.sum(list(gacc.values()))):
                sums[k] += v
        if v2t is not None:
            if n_reason:
                losses_now["reason"] = v2acc.pop("reason_sum", 0.0) / n_reason
                sums["reason_tok"] += n_reason
                sums["n_reason_steps"] += 1
                sums["reason_ok"] += v2acc.pop("reason_ok", 0.0)
            if n_value:
                losses_now["value"] = v2acc.pop("value_sum", 0.0) / n_value
                sums["adv"] += v2acc.pop("adv_sum", 0.0)
                sums["adv_sq"] += v2acc.pop("adv_sq", 0.0)
                sums["value_samples"] += n_value
                sums["n_value_steps"] += 1
                sums["neg_n"] += v2acc.pop("neg_n", 0.0)
                sums["neg_gap"] += v2acc.pop("neg_gap_sum", 0.0)
                for k in VALUE_PARTS:
                    sums[k] += v2acc.pop(k, 0.0)
            sums["q"] += v2acc.pop("q_sum", 0.0)
            v2acc.clear()
        if use_vit:
            losses_now["vit"] = v_sum / max(n_flow, 1)
        if a.video and n_vid:
            losses_now["video"] = vid_sum / n_vid
            if teacher is not None:
                losses_now["selfflow"] = sf_sum / n_vid
        if a.video:
            sums["with_video"] += n_vid / (V.N_PER_FRAME * len(V.VIDEO_OFFSETS))
        sums["fast_tok"] += n_fast
        sums["robot"] += a.batch
        sums["coded"] += n_coded
        agg["samples"] += a.batch

    def text_numbers():
        t_sum, tok0 = 0.0, sums["text_ok"]
        for o in text_got:
            o = there(o)
            t_sum += o["text_sum"]
            sums["text_ok"] += int(o["text_correct"])
        if dist.on:
            t_sum, d_ok = dist.sum([t_sum, sums["text_ok"] - tok0])
            sums["text_ok"] = tok0 + d_ok
        losses_now["text"] = t_sum / max(n_text, 1)
        sums["text_tok"] += n_text
        sums["n_text_steps"] += 1
        agg["samples"] += a.text_batch

    dist.stepping = True
    settle_garbage()
    began = step
    if resume:
        saved_at(step)      # an older checkpoint may have been put back by hand: the file still had the newer one's step
    try:
        if step == 0 and not a.overfit and a.val_every and a.val_at_start:
            validate(0)
            log.publish()
            t_log = time.time()      # the first log line's step time is the steps' alone
        while step < a.steps:
            if (a.stage == "2a" and step == a.freeze_steps and not a.no_baseline and not a.overfit
                    and not baseline_json.exists()):
                gate_baseline(step)
                t_log = time.time()
            prof.step_begin(step)
            if sched.backbone_done(step) and not frozen:
                frozen = True
                freeze_backbone(vla, [p for k in ("new_backbone", "lm", "vision") for p in train_groups[k]])
                if feed is not None:
                    feed.drop("text")
                    feed.idle()
                end_workers(text_it)
                text_it = None
                print(f"[backbone {step}] the LM, SigLIP and {len(train_groups['new_backbone'])} weights on their side stand still from here: "
                      "forward only, no FAST, reasoning or ViT-head loss, no image-text batch (--freeze-backbone-at)", flush=True)
            text_step = not frozen and text_steps(step + 1, a.text_every) > text_steps(step, a.text_every)
            if probe is not None:
                probe.step_begin(step, text_step)
            vision_on = set_trainable(vla, train_groups, table, sched, step) if not dist.on else not sched.frozen("vision", step)
            for g in opt.param_groups:
                g["lr"] = sched.lr(g["name"], step)
            opt.zero_grad(set_to_none=True)
            # the log's sums as they were, for a step that is left out because its gradient is not finite
            kept = dict(sums), dict(agg), vbins.copy(), copy.deepcopy(by_source)
            losses_now, robot_got, text_got, fused = {}, [], [], 0      # fused: how many image-text micro-batches run with a robot one (--fuse-text-lm)
            if parts is not None:      # read on the steps that write a line, and only in the loss's own passes
                parts.on = (step + 1) % a.log_every == 0 or step + 1 == a.steps
            if a.stage == "2b":
                if cool_at is not None and step >= cool_at and not cooling:
                    if feed is not None:
                        feed.drop("robot")
                        feed.idle()                      # the text line's fetch: the new stream starts processes
                    if saver is not None:
                        saver.join()
                    end_workers(robot_it)                # the main mix's, before the cool-down's start
                    robot_it = None
                    gc.unfreeze()                        # settle_garbage's: what is frozen is never freed
                    gc.set_threshold(*gc.get_threshold()[:2], 10)   # Python's own, so the cool-down's forked workers collect
                    gc.collect()
                    cooling, (_, robot_it) = True, cooldown_stream(step)
                    settle_garbage()                     # the cool-down's sources are new
                    if feed is not None:
                        feed_robot()
                t_wait = time.time()
                with prof.span("data wait"):
                    if feed is not None:
                        rb, rb_gpu = feed.next("robot")
                    else:
                        rb, rb_gpu = take(robot_it, a.batch // dist.world // a.micro_batch), None
                        rb = without_words(rb) if frozen else rb
                agg["wait"] += time.time() - t_wait
                if probe is not None:
                    probe.batch(rb)
                replaced += sum(b.pop("substituted", 0) for b in rb)
                cuts = [n + sum(b.pop(k, 0) for b in rb) for k, n in zip(CUTS, cuts)]
                n_fast = count(rb, "fast_tgt", lambda t: t >= 0)
                n_coded = count(rb, "n_codes", lambda t: t >= 0)      # the rows that have FAST codes at all
                n_flow = count(rb, "action_mask", lambda t: t.float())
                use_vit = a.vit_action_loss_weight > 0 and not frozen
                n_vid = float(sum(V.video_tokens(b) for b in rb)) if with_video else 0     # frames past the end do not count
                if v2t is not None:
                    n_reason = count(rb, "reason_tgt", lambda t: t >= 0)
                    n_plans = count_plans(rb, plan)
                    n_value = count(rb, "v_has", lambda t: t.float())
                    n_drop = count(rb, "instr_dropped", lambda t: t.float()) if "instr_dropped" in rb[0] else 0
                if dist.on:      # the whole step's counts: every GPU divides its sums by them
                    n_fast, n_flow, n_vid, n_coded = dist.sum([n_fast, n_flow, n_vid, n_coded])
                    if v2t is not None:
                        n_reason, n_value, n_drop, n_plans = dist.sum([n_reason, n_value, n_drop, n_plans])
                if v2t is not None:
                    reason_denom = a.reason_denom or max(n_reason, 1)
                    sums["instr_dropped"] += n_drop
                    sums["n_plans"] += n_plans
                    v2t.balance_step(rb)      # the outcome weights: mean 1 over the whole step, on every GPU
                    if a.sort_buckets:
                        rb = [v2t.ready(b) for b in rb]
                if jenc is not None:
                    joint, ask_lm = JF.joint_share(a, step), bool(a.jepa_lm_queries) and not frozen      # the LM stands still after --freeze-backbone-at
                    if a.jepa_global_denom:      # every micro-batch's targets first: the step's ratios divide by all of them, on every GPU
                        k = 2 * JF.N_FUTURE
                        got = dist.sum([x for ok in (JF.frame_ok, *([JF.lm_ok] if ask_lm else [])) for x in JF.frames_by_kind(rb, ok)])
                        n_jepa, *n_lm = (JF.whole_count(got[i:i + k], a.jepa_human_weight) for i in range(0, len(got), k))
                        if rb_gpu is None:
                            rb_gpu = [to_device(dict(b, **V.host_parts(b, bool(a.sparse_last_lm))) if a.pack else b, device) for b in rb]
                        rb_gpu = [b if "jepa_delta" in b else JF.with_targets(b, jenc, joint=bool(a.jepa_joint), stream=jepa_beside) for b in rb_gpu]
                        whole = JF.over_step(rb_gpu, dist, a.batch, a.jepa_sample_cap)
                    else:
                        n_jepa, *n_lm = dist.sum([JF.count(rb, human=a.jepa_human_weight), *([JF.count(rb, JF.lm_ok, a.jepa_human_weight)] if ask_lm else [])])
                    jacc = dict.fromkeys(jepa_keys, 0.0)
                if a.offline_recap_frac:
                    for k, v in zip(FR.RECAP_KEYS, dist.sum(FR.counts(rb))):
                        sums[k] += v
                if a.grasp_event_weight:
                    grasp_use = [FR.use_rows(b, step, a) for b in rb]
                    n_grasp, gacc = dist.sum([float(sum(u.sum() for u in grasp_use))])[0], dict.fromkeys(FR.GRASP_KEYS, 0.0)

                def lm_future(b, o):
                    """--jepa-lm-queries: what this micro-batch's rows behind the LM add to the loss. Their terms go into o, without a graph."""
                    terms = JF.lm_terms(b, joint)
                    o.update({k: v.detach() for k, v in terms.items()})
                    return JF.lm_weight(a, step) * terms["jepa_lm_sum"] / max(n_lm[0], 1)

                def text_term(b, o):
                    """--fuse-text-lm: what the image-text rows of this micro-batch add to the loss, as in the pass of their own. Their terms go into o, without a graph."""
                    terms = b["text_in"].take()
                    o.update({k: v.detach() if torch.is_tensor(v) else v for k, v in terms.items()})
                    return a.text_weight * terms["text_sum"] / max(n_text, 1)
                if text_step and a.fuse_text_lm:
                    tb, tb_gpu, n_text = next_text()
                    fused = min(len(rb), len(tb))
                for k_b, b in enumerate(rb):
                    if a.keep_gathered and shards is not None:
                        shards.hold(text_step and (not fused or fused < len(tb)) or k_b < len(rb) - 1)
                    on_cpu = b
                    n_fast_dropped = int(b["fast_dropped"].sum())
                    back, asked = {}, {}
                    if a.two_backward and not frozen:       # the LM's losses, as they stand in `loss` below, which then holds them without a gradient

                        def lm_back(o):
                            with prof.span("backward, rest"):
                                first = (o["fast_sum"] / max(n_fast, 1) + a.vit_action_loss_weight * o["vit_sum"] / max(n_flow, 1)
                                         + a.reason_weight * o["reason_sum"] / reason_denom)
                                first = first + lm_future(b, asked) if "jepa_lm" in b else first
                                (first + text_term(b, asked) if "text_in" in b else first).backward()
                        back = dict(lm_back=lm_back)
                    if rb_gpu is not None:      # copied already; what the lines above added came later
                        b = {**{k: v for k, v in b.items() if k == "neg_ready"}, **rb_gpu[k_b]}
                    elif a.pack:      # what the step needs as numbers, taken before the batch leaves the CPU
                        b = to_device(dict(b, **V.host_parts(b, bool(a.sparse_last_lm))), device)
                    else:
                        b = to_device(b, device)
                    if a.wan_prefetch:       # encoded already; the work counts for the step that trains on it
                        venc.count(b.pop("encoder_work"))
                    if venc is not None:     # the latents of the frame-borne video targets (no graph)
                        b = W.encode_video(b, venc, (vla.video.lat_mean, vla.video.lat_std))
                    if jenc is not None:     # what V-JEPA 2 sees in the future frames, for the loss alone (no graph)
                        b = dict(b if "jepa_delta" in b else JF.with_targets(b, jenc, joint=bool(a.jepa_joint), stream=jepa_beside), jepa_open=JF.open_rows(b, step, a.jepa_action_warm_steps, a.seed, a.jepa_from))
                        if a.jepa_global_denom:
                            b.update(whole)
                        if a.jepa_human_weight is not None:
                            b.update(jepa_human=V.up(JF.human_rows(b), device), jepa_human_weight=a.jepa_human_weight)
                        if a.jepa_sample_cap:
                            b.update(jepa_cap=a.jepa_sample_cap, jepa_cap_human=V.up(JF.human_rows(b), device))
                        if a.jepa_bidir:
                            b["jepa_bidir"] = JF.bidir_rows(b, step, a.jepa_bidir, a.seed)
                        if a.jepa_clean_action:
                            b.update(JF.clean_rows(b, step, a.jepa_clean_action, a.jepa_blind_text, a.seed))
                        if ask_lm:
                            hidden = JF.hidden_fast(on_cpu, step, a.jepa_lm_hide_fast, a.seed)
                            b["jepa_lm"] = vla.jepa_lm.ask(b, vla.n_image, V.up(hidden, device), vla.expert.fast, (on_cpu, hidden) if asked_fast else None)
                    if a.grasp_event_weight:
                        b = dict(b, grasp_use=V.up(grasp_use[k_b], device))
                    if a.lm_nograd_split and not frozen:
                        b = dict(b, lm_split=LS.Split(on_cpu, use_vit, b.get("jepa_lm"), bool(a.sparse_last_lm), device))
                        agg["quiet"], agg["split"] = agg.get("quiet", 0) + b["lm_split"].none, agg.get("split", 0) + len(b["lm_split"].want)
                    if k_b < fused:
                        b = dict(b, text_in=TI.TextRows(text_on_gpu(k_b)))
                    if late:
                        b = dict(b, late=True)
                    if v2t is not None and a.source_losses:
                        b = dict(b, rows={})
                    with amp, FR.conditioned(vla, b):          # conditioned: --offline-recap-frac's labels, if b has any
                        if v2t is not None:
                            o = v2t.robot_loss(b, gen, step, train_vision=vision_on, vit=use_vit,
                                               video_gen=vgen if with_video else None, teacher=teacher,
                                               vit_text=a.vit_head_text, **back)
                        else:
                            o = vla.robot_loss(b, gen, train_vision=vision_on, vit=use_vit,
                                               video_gen=vgen if with_video else None, teacher=teacher,
                                               vit_text=a.vit_head_text)
                        loss = (o["fast_sum"] / max(n_fast, 1) + o["flow_sum"] / max(n_flow, 1)
                                + a.vit_action_loss_weight * o["vit_sum"] / max(n_flow, 1))
                        if v2t is not None:
                            loss = loss + a.reason_weight * o["reason_sum"] / reason_denom
                            if "value_sum" in o:
                                loss = loss + a.value_weight * o["value_sum"] / max(n_value, 1)
                        if "video_sum" in o:
                            vterm = o["video_sum"] + (a.self_flow_weight * o["selfflow_sum"] if "selfflow_sum" in o else 0)
                            loss = loss + a.video_weight * vterm / max(n_vid, 1)
                        if "jepa_joint_sum" in o:
                            loss = loss + a.jepa_weight * ((1 - joint) * o["jepa_sum"] + joint * o["jepa_joint_sum"]) / max(n_jepa, 1)
                        elif "jepa_sum" in o:
                            loss = loss + a.jepa_weight * o["jepa_sum"] / max(n_jepa, 1)
                        if "grasp_sum" in o:
                            loss = loss + a.grasp_event_weight * o["grasp_sum"] / max(n_grasp, 1)
                        if "jepa_lm" in b and not back:
                            loss = loss + lm_future(b, asked)
                        if "text_in" in b and not back:
                            loss = loss + text_term(b, asked)
                    o.update(asked)
                    with prof.span("backward, rest"):
                        loss.backward()
                    o.update({f"rows_{k}": v for k, v in b.get("rows", {}).items()})
                    robot_got.append((read(o), b["source"] if "rows" in b else None, n_fast_dropped))
                    if "text_in" in b:
                        text_got.append(robot_got[-1][0])
                if parts is not None:
                    parts.on = False
                if not late:
                    robot_numbers()
            if text_step:
                if not fused:
                    tb, tb_gpu, n_text = next_text()
                prof.phase = "image-text: "
                for k_b in range(fused, len(tb)):
                    if a.keep_gathered and shards is not None:
                        shards.hold(k_b < len(tb) - 1)
                    with amp:
                        o = vla.text_loss(text_on_gpu(k_b), train_vision=vision_on)
                        loss = a.text_weight * o["text_sum"] / max(n_text, 1)
                    with prof.span("backward, rest"):
                        loss.backward()
                    text_got.append(read(o))
                prof.phase = ""
                if not late:
                    text_numbers()
            prof.begin("optimizer, clip, EMAs")
            if dist.on:
                shards.finish_grads(opt)
                trainable = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
            else:
                trainable = [p for ps in groups.values() for p in ps if p.requires_grad]
            if bad_step_for_test(a, step) and dist.main:
                V.local(next(p.grad for p in trainable if p.grad is not None and V.local(p.grad).numel())).view(-1)[0] = float("nan")
            gn_vid = None
            if a.video:      # the video parts' share of the gradient, before the clip (one clip for all losses)
                vg = [p.grad for p in vla.video.parameters() if p.grad is not None]
                gn_vid = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(vg))) if vg else torch.zeros(())
            diag = None
            if a.stage == "2b" and a.grad_diag_every and step % a.grad_diag_every == 0 and vision_on:
                diag = vision_grad_diag(vla, rb[0], tb[0] if text_step else None, gen, a, device, amp, v2t=v2t)
            gn_val = None
            if a.value_clip > 0 and vids:      # the value expert clipped on its own (V2.md, section 5d)
                gnorm, gn_back, gn_exp, gn_val = (
                    shards.clip(trainable, expert, a.clip, a.clip_mode, value=vids, value_clip=a.value_clip) if shards
                    else clip_with_value(trainable, expert, vids, a.clip, a.clip_mode, a.value_clip))
            else:
                gnorm, gn_back, gn_exp = (shards.clip(trainable, expert, a.clip, a.clip_mode) if shards
                                          else clip_grads(trainable, expert, a.clip, a.clip_mode))
            # every norm in one read from the GPU (each read waits until it has done all it was given)
            gn = {k: v.to(gnorm.device) for k, v in dict(total=gnorm, video=gn_vid, value=gn_val, expert=gn_exp, backbone=gn_back).items() if v is not None}
            # One NaN or infinite number in a gradient would reach every weight through the clip. Such a step is left
            # out on every GPU: no optimiser step, no EMA, not in the logged means.
            if late:
                found = MG.not_finite(gnorm, dist)
                gn = read(dict(gn, bad=found))      # its copy starts before the optimiser, so that get() below does not wait for that
                opt.step(found)                     # decides on the GPU
            else:
                gn = V.numbers(gn)
                bad = bool(dist.max([not math.isfinite(gn["total"])])[0])
                if bad:
                    opt.zero_grad(set_to_none=True)
                else:
                    opt.step()
            if shards is not None:
                if frozen:      # FSDP2 counts a unit's forward passes until its part's next backward pass, which these two no longer have
                    for r in (vla.vision, vla.lm.hf.model):
                        r.reset_iter_state()
                shards.reshard(ahead=step + 1 < a.steps)
            if late:                # the first wait of the step, beside the optimiser's work and the gathers
                if a.stage == "2b":
                    robot_numbers()
                if text_step:
                    text_numbers()
                gn = gn.get()
                bad = gn.pop("bad") != 0            # the very flag that the kernel had
                if bad:
                    opt.zero_grad(set_to_none=True)
            gnorm = gn["total"]
            for k in ("video", "value") + (("backbone", "expert") if "expert" in gn else ()):
                if k in gn:
                    agg[f"gnorm_{k}"] = agg.get(f"gnorm_{k}", 0.0) + gn[k]
            if "expert" in gn:       # the backbone's again, apart for the steps with an image-text batch and those without
                k = "backbone_text" if text_step else "backbone_notext"
                agg[f"gnorm_{k}"], agg[f"n_{k}"] = agg.get(f"gnorm_{k}", 0.0) + gn["backbone"], agg.get(f"n_{k}", 0) + 1
            if "value" in gn:
                agg["value_clipped"] = agg.get("value_clipped", 0) + int(gn["value"] > a.value_clip)
            if teacher is not None and not bad:      # an EMA with a warm-up, so the teacher follows a short run too
                teacher.update(vla, min(a.ema_decay, (1 + step) / (10 + step)))
            if v2t is not None and not bad:
                v2t.after_step(step)
            if ema is not None:
                ema.update(vla, step, bad)
            prof.end("optimizer, clip, EMAs")
            prof.step_end(dict(text=bool(text_step), rows=sum(b["ids"].shape[0] for b in rb) if a.stage == "2b" else 0,
                               tokens=int(sum(b["attn"].sum() for b in rb)) if a.stage == "2b" else 0,
                               padded=sum(b["ids"].numel() for b in rb) if a.stage == "2b" else 0) if prof.on else None)
            step += 1
            if diag is not None:
                print(f"[grad {step}] gradient reaching the vision encoder ({a.grad_diag_samples} examples per loss): "
                      + " | ".join(f"{k} {v:.3e}" for k, v in diag.items() if k != "seconds") + f" | {diag['seconds']:.2f} s",
                      flush=True)
                log.log(step, grad_vision=diag)
            if bad:
                n_bad, bad_run = n_bad + 1, bad_run + 1
                sums, vbins[:], by_source = kept[0], kept[2], kept[3]
                agg = dict(kept[1], wait=agg["wait"], samples=agg["samples"], left_out=kept[1].get("left_out", 0) + 1)
                v2acc.clear()
                if parts is not None:
                    parts.take()
                odd = [k for k, v in losses_now.items() if not math.isfinite(v)]
                print(f"WARNING step {step}: the gradient is not finite (losses not finite: {', '.join(odd) or 'none'}); the step is "
                      f"left out, {bad_run} in a row, {n_bad} since the start", flush=True)
                log.log(step, steps_left_out=n_bad)
                if bad_run >= a.max_bad_steps:
                    raise SystemExit(f"step {step}: {bad_run} steps in a row without a finite gradient (--max-bad-steps); stopped "
                                     "without a save, so the last checkpoint stays as it is")
            else:
                bad_run = 0
                for k, v in losses_now.items():
                    sums[k] += v
                    first.setdefault(k, v)
                agg["gnorm"] += gnorm
                agg["n"] += 1
                if frozen:
                    agg["frozen"] = agg.get("frozen", 0) + 1
            log_now = step % a.log_every == 0 or step == a.steps
            if log_now:
                new, n_cut, n_due = map(int, dist.sum([replaced, *cuts]))
                replaced, n_replaced, cuts = 0, n_replaced + new, [0, 0]
                if new:
                    print(f"WARNING {new} samples up to step {step} could not be read and were replaced ({n_replaced} since the "
                          "start; the lines above name them)", flush=True)
                    log.log(step, samples_replaced=n_replaced)
                    if new > max(20, a.max_bad_samples * agg["samples"]):
                        raise SystemExit(f"step {step}: {new} of the last {agg['samples']} samples could not be read "
                                         "(--max-bad-samples): is a store or its disk gone? Stopped without a save")
            if log_now and not agg["n"]:      # every step since the last line was left out: no means to show
                t_log, agg, sums = time.time(), dict(n=0, samples=0, gnorm=0.0, wait=0.0), {k: 0.0 for k in sums}
            elif log_now:
                dt = time.time() - t_log
                n_all = agg["n"] + agg.get("left_out", 0)
                loss_row = {}
                if a.stage == "2b":
                    loss_row["flow"] = round(sums["flow"] / agg["n"], 5)
                    n_words = agg["n"] - agg.get("frozen", 0)      # the steps that had the backbone's losses
                    if n_words:
                        loss_row["fast"] = round(sums["fast"] / n_words, 5)
                    if a.vit_action_loss_weight > 0 and n_words:
                        loss_row["vit"] = round(sums["vit"] / n_words, 5)
                    if v2t is not None:
                        for k in ("reason", "value"):
                            if sums[f"n_{k}_steps"]:
                                loss_row[k] = round(sums[k] / sums[f"n_{k}_steps"], 5)
                    if a.video and vbins[1].sum():
                        loss_row["video"] = round(float(vbins[0].sum() / vbins[1].sum()), 5)
                        if teacher is not None:
                            loss_row["selfflow"] = round(sums["selfflow"] / agg["n"], 5)
                    if jenc is not None and sums["n_jepa_steps"]:
                        loss_row["jepa"] = round(sums["jepa"] / sums["n_jepa_steps"], 5)
                if sums["n_text_steps"]:
                    loss_row["text"] = round(sums["text"] / sums["n_text_steps"], 5)
                lrs = {g["name"]: g["lr"] for g in opt.param_groups}
                extra = dict(lrs=lrs, grad_norm=round(agg["gnorm"] / agg["n"], 4), samples_per_s=round(agg["samples"] / dt, 1))
                if sums["fast_tok"]:
                    extra.update(fast_acc=round(sums["fast_ok"] / sums["fast_tok"], 4),
                                 fast_dropped=round(sums["dropped"] / max(sums["coded"], 1), 4))
                if sums["text_tok"]:
                    extra["text_acc"] = round(sums["text_ok"] / sums["text_tok"], 4)
                if agg.get("split"):           # --lm-nograd-split: the share of this GPU's robot rows without a loss on the LM
                    extra["lm_nograd_rows"] = round(agg["quiet"] / agg["split"], 4)
                if "gnorm_expert" in agg:
                    extra.update(grad_norm_backbone=round(agg["gnorm_backbone"] / agg["n"], 4),
                                 grad_norm_expert=round(agg["gnorm_expert"] / agg["n"], 4))
                    extra.update({f"grad_norm_{k}": round(agg[f"gnorm_{k}"] / agg[f"n_{k}"], 4)
                                  for k in ("backbone_text", "backbone_notext") if f"n_{k}" in agg})
                if "gnorm_value" in agg:       # --value-clip: the value expert's own norm, and how often it clipped
                    extra.update(grad_norm_value=round(agg["gnorm_value"] / agg["n"], 4),
                                 value_clip_share=round(agg["value_clipped"] / agg["n"], 4))
                if ema is not None:
                    extra["ema_seconds"] = round(ema.seconds, 3)
                    ema.seconds = 0.0
                if v2t is not None:
                    # the written reasoning tokens and the full plans of this step's batch (all GPUs), and their means since the last line
                    extra.update(n_reason=int(n_reason), n_plans=int(n_plans), n_reason_mean=round(sums["reason_tok"] / agg["n"], 1),
                                 n_plans_mean=round(sums["n_plans"] / agg["n"], 2))
                    if v2s.get("reasoning"):      # since the last line, all GPUs: samples left without text as a field was too long, of all that were to write
                        extra.update(reason_trunc_drops=n_cut, reason_trunc_of=n_due)
                    if sums["reason_tok"]:
                        extra["reason_acc"] = round(sums["reason_ok"] / sums["reason_tok"], 4)
                    if sums["value_samples"]:
                        m_ = sums["adv"] / sums["value_samples"]
                        extra["advantage_std"] = round(max(sums["adv_sq"] / sums["value_samples"] - m_ * m_, 0.0) ** 0.5, 5)
                        extra.update(value_parts(sums))
                    extra["quality_mean"] = round(sums["q"] / max(sums["robot"], 1), 4)
                    if a.instruction_dropout > 0:      # the share of the robot samples trained without an instruction
                        extra["instruction_dropped"] = round(sums["instr_dropped"] / max(sums["robot"], 1), 4)
                    if sums["neg_n"]:      # perturbed-action negatives: how many, and E[Q(s, a)] - E[Q(s, a~)]
                        extra.update(action_negatives=round(sums["neg_n"] / max(sums["value_samples"], 1), 4),
                                     action_neg_q_gap=round(sums["neg_gap"] / sums["neg_n"], 5))
                    if not agg.get("frozen"):      # a backbone that stands still writes nothing
                        written[:] = written[0] + sums["reason_tok"], written[1] + agg["n"]
                    if said := reason_drift(written, a.reason_denom, step):
                        print(said, flush=True)
                if a.video:
                    extra["grad_norm_video_parts"] = round(agg.get("gnorm_video", 0.0) / agg["n"], 4)
                    extra["video_share"] = round(sums["with_video"] / max(sums["robot"], 1), 4)
                    # the video loss by the action noise level tau_a, in bins 0-0.25, ..., 0.75-1 (None: no sample)
                    extra["video_by_action_noise"] = [round(float(s_ / n_), 5) if n_ else None for s_, n_ in zip(*vbins)]
                    vbins[:] = 0
                if jenc is not None:     # 1 is what a copy of the current frame scores
                    extra.update(JF.shares(sums), jepa_open=round(JF.open_share(step - 1 - a.jepa_from, a.jepa_action_warm_steps), 4))
                    if a.jepa_clean_action:      # jepa_open is the share of the others; this one that of all samples with actions
                        extra["jepa_open_all"] = round(JF.open_share(step - 1 - a.jepa_from, a.jepa_action_warm_steps) * (1 - a.jepa_clean_action), 4)
                    if a.jepa_joint:
                        extra["jepa_joint_share"] = round(JF.joint_share(a, step - 1), 5)
                    if a.jepa_lm_queries:
                        extra["jepa_lm_weight"] = 0.0 if frozen else round(JF.lm_weight(a, step - 1), 6)
                extra.update(FR.shares(sums))
                if venc is not None:     # the encoder's share of the step (it runs before each forward pass)
                    extra.update(video_encode_s=round(venc.seconds / agg["n"], 4),
                                 video_encoded_frames=round(venc.frames / agg["n"], 1), video_fallbacks=venc.fallbacks)
                    venc.frames, venc.seconds = 0, 0.0
                # The slowest GPU's wait for its batches, which every other GPU then waits for, and the highest peak.
                wait, peak = dist.max([agg["wait"] / n_all, torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0])
                extra.update(step_s=round(dt / n_all, 3), data_wait_s=round(wait, 3))
                if device == "cuda":
                    extra["peak_gib"] = round(peak, 1)
                print(f"step {step:6d} | " + " | ".join(f"{k} {v:.4f}" for k, v in loss_row.items())
                      + f" | grad norm {extra['grad_norm']:.3f}"
                      + (f" (backbone {extra['grad_norm_backbone']:.3f}, expert {extra['grad_norm_expert']:.3f})"
                         if "grad_norm_expert" in extra else "")
                      + (f" (value {extra['grad_norm_value']:.3f})" if "grad_norm_value" in extra else "") + f" | lr lm {lrs['lm']:.2e} vision {lrs['vision']:.2e} new "
                      f"{lrs['new']:.2e} | {extra['samples_per_s']:.1f} samples/s, {extra['step_s']:.2f} s a step, {extra['data_wait_s']:.2f} s of it waiting for data"
                      + (f" | FAST acc {extra['fast_acc']:.3f}, dropped {extra['fast_dropped']:.3f}" if "fast_acc" in extra else "")
                      + "".join(f" | {k.replace('_', ' ')} {extra[k]:.3f}" for k in ("value_direct", "value_bootstrapped") if k in extra)
                      + (f" | reasoning too long, left out {n_cut} of {n_due}" if n_cut else "")
                      + (f" | video by action noise {extra['video_by_action_noise']}" if "video_by_action_noise" in extra else "")
                      + (f" | future: {extra['jepa_fvu']:.4f} of the change unexplained (a copy: 1), {extra['jepa_fvu_moving']:.4f} where it moves; better than a copy on "
                         f"{extra['jepa_beat_copy']:.3f} of the frames; read by {extra['jepa_open']:.3f}" if "jepa_fvu" in extra else "")
                      + (f"; {extra['jepa_fvu_bidir']:.4f} unexplained where they read the action" if "jepa_fvu_bidir" in extra else "")
                      + (f"; {extra['jepa_fvu_clean']:.4f} where they read the clean action" if "jepa_fvu_clean" in extra else "")
                      + (f"; now and then as one clip: cosine {extra['jepa_joint_cos']:.4f} (now alone: {extra['jepa_joint_copy_cos']:.4f})" if "jepa_joint_cos" in extra else "")
                      + (f"; from the LM: {extra['jepa_lm_fvu']:.4f} unexplained, weight {extra['jepa_lm_weight']:.4g}" if "jepa_lm_fvu" in extra else "")
                      + FR.line(extra)
                      + (f" | encoder {extra['video_encode_s']:.3f} s, {extra['video_encoded_frames']:.0f} frames a step on GPU 0"
                         if "video_encode_s" in extra else "")
                      + (f" | peak {extra['peak_gib']} GiB" if "peak_gib" in extra else ""), flush=True)
                if parts is not None:
                    by_part = FP.means(dist.sum(parts.take()))
                    if by_part:
                        extra["flow_parts"] = by_part
                        print(f"[parts {step}] {FP.line(by_part)}", flush=True)
                log.log(step, loss=loss_row, lr=lrs["lm"], **extra)
                t_log = time.time()
                agg = dict(n=0, samples=0, gnorm=0.0, wait=0.0)
                sums = {k: 0.0 for k in sums}
            if by_source and (step % a.source_losses == 0 or step == a.steps):
                all_sums = dist.gather(by_source)
                means, by_source = source_means(all_sums), {}
                for name, d in means.items():
                    print(f"[source {step}] {name}: " + " | ".join(f"{k} {v}" for k, v in d.items()), flush=True)
                log.log(step, by_source=means)
                if jenc is not None:
                    by_kind, too_bad = JF.by_source(all_sums, warm=step > a.jepa_from + 2 * a.jepa_action_warm_steps)
                    if by_kind:
                        print(f"[source {step}] future: " + "; ".join(f"{k} {g['jepa_fvu']:.4f} unexplained, {g['jepa_energy']:.1%} of the change" for k, g in by_kind.items()), flush=True)
                        log.log(step, jepa_groups=by_kind, **(dict(jepa_worse_than_copy=too_bad) if too_bad else {}))
                    for w in too_bad:
                        print(f"WARNING [source {step}] future: {w}", flush=True)
            if not a.overfit and a.val_every and (step % a.val_every == 0 or step == a.steps):
                validate(step)
                t_log = time.time()
            listen()
            if step % FULL_COLLECTION == 0 or step == began + FIRST_COLLECTION:
                t_gc = time.time()
                gc.collect()
                ram, t_gc = dist.max([host_ram_gb(), time.time() - t_gc])
                print(f"[host {step}] {ram:.2f} GB of host RAM after a full garbage collection of {t_gc:.2f} s (the highest of the GPUs' processes)",
                      flush=True)
                log.log(step, host_ram_gb=round(ram, 3), full_gc_s=round(t_gc, 3))
            due = time.time() - last_ckpt > a.ckpt_every_min * 60 or step == a.ckpt_at
            over = bool(a.max_hours and time.time() - t_start > a.max_hours * 3600)
            lost = [saver.failed()] if saver is not None else []
            if dist.on:      # GPU 0's clock decides; a signal on any GPU stops them all
                due, over, sig, *lost = dist.max([due and dist.main, over and dist.main, bool(stop.get("sig")), *lost])
                if sig:
                    stop["why"] = stop.get("sig") or "a signal on another GPU"
            if any(lost):      # a checkpoint could not be written: every GPU stops here, as when a save on the spot fails
                saver.join()
                raise RuntimeError("a checkpoint could not be written")
            if a.weights_every and step % a.weights_every == 0 and step < a.steps:      # before the checkpoint: a resume from it is past this step
                keep_weights(step)
                t_log = time.time()
            if due:
                checkpoint(step)
                last_ckpt = time.time()
            if over:
                stop["why"] = "time budget"
            if a.stop_at and a.stop_at <= step < a.steps:
                stop["why"] = f"--stop-at {a.stop_at}"
            if stop["why"]:
                break

        if stop["why"] or not a.merged_final:
            checkpoint(step)
        if saver is not None:
            saver.join()                  # the run ends with its last checkpoint on the disk
        if stop["why"]:
            print(f"stopping at step {step} ({stop['why']}); run the same command to resume", flush=True)
            log.status(step, "training", message=f"paused at step {step}; resumes in the next job")
            log.publish(force=True, wait=True)
            return
        final = out / "final.pt"
        # With --eval-ema, final.pt also holds the EMA weights ("ema": parameter name -> float32
        # tensor, every parameter but the word table); sim_server.py --ema evaluates them. On
        # several GPUs both are gathered whole first: final.pt is the same as from one GPU.
        model_sd = shards.full(vla.state_dict()) if shards else vla.state_dict()
        ema_extra = {}
        if ema is not None:
            ema_extra = dict(ema=shards.full_shadow(ema.shadow) if shards else ema.shadow, ema_info=ema.info())
        if dist.main and a.merged_final:      # the same tensors twice in the dict, once in the file
            model_sd = {k: ema_extra["ema"].get(k, v) for k, v in model_sd.items()}
        if dist.main:
            save_checkpoint(final, dict(model=model_sd, step=step, args=vars(a), params=counts, starts_from=starts_from,
                                        **ema_extra))
            named = out / f"final-step{step:06d}.pt"
            if not a.merged_final and not named.exists():    # a hard link: no extra disk; save_checkpoint replaces final.pt, never writes into it
                try:
                    os.link(final, named)
                except OSError as e:
                    print(f"could not link {named.name}: {e}", flush=True)
            results = dict(run_id=a.run_id, stage=a.stage, lm=a.lm, step=step, params=counts, first_losses=first,
                           hours=round((time.time() - t_start) / 3600, 3))
            (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
            print(f"wrote {out / 'final.pt'} and results.json", flush=True)
            if a.merged_final:
                ckpt_path.unlink(missing_ok=True)
                shutil.rmtree(shard_dir, ignore_errors=True)
        del model_sd, ema_extra
        dist.barrier()
    except BaseException:
        status = "failed"
        raise
    finally:
        if saver is not None:     # after an error elsewhere: a save that is under way still ends (all GPUs' threads are at it)
            try:
                saver.join()
            except RuntimeError as e:
                print(f"WARNING {e}", file=sys.stderr, flush=True)
        if feed is not None:      # first the thread, then the loaders it reads from
            feed.close()
            for it in (robot_it, text_it):
                end_workers(it)
        if status == "failed" or not stop["why"]:
            log.close(status, message="stopped by an error; see the job log" if status == "failed" else None)


if __name__ == "__main__":
    main()
