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
# # On Linux, take torch and torchvision from the PyTorch CUDA 12.6 index. The plain PyPI wheels
# # of this torch version are built for CUDA 13, which needs a newer NVIDIA driver than many
# # shared machines have. On a Mac the plain PyPI wheels are used. scipy is for the FAST tokenizer.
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

Run from the repo root. We train Qwen3 (--lm qwen3, the default); --lm granite still builds the Granite
model, which we no longer train.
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
Over the last 15% every rate cools down to a tenth (--decay-frac, --decay-to). The word table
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
the video parts; joint = one clip); a float32 EMA of the weights for evaluation (--eval-ema 0.999,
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
Stage 4 on a stage-3 run (stage4.py; off unless asked for). --reasoning <folder> adds the written
reasoning of the labelled Bridge frames to the robot sequences, with a text loss at --reason-weight.
--value with --value-soar <store> trains a value expert beside the policy, from its own batch of
Bridge and SOAR frames, in its own optimiser group (--value-lr, --value-warmup) and with its own clip;
nothing of it reaches another weight. --branch-from <another run's ckpt/latest.pt> starts a new run
from that full checkpoint: weights, optimiser state, step, data position, random states and both EMAs
carry over; the value expert is new. The rates then follow this run's own --steps and --decay-frac.
  uv run stages/02-base-vla/train.py --stage 2b --video --run-id s4-qwen3-1 --steps 35000 --decay-frac 0.2 \\
      --branch-from outputs/stage2/s3-qwen3-1/ckpt/latest.pt --reasoning <labels> --value --value-soar <store>
Stage 5 (stage5.py; off unless asked for). --init-weights <final.pt> starts a new run from every weight of
another one, at step 0 with a fresh optimiser; --practice-root mixes practice steps from the simulator into the
robot draws; --no-video-data keeps the video parts as they are. tools/sim_practice/stage5_driver.py has the
settings of a round. Such a run is private and marked sim_data.
--recipe old brings back the schedule of 20 December 2026 (2a: two passes over all records, the
vision encoder joining at step 500 at 1e-5; 2b: image-text every other step with the old mix, the
vision encoder ramping with the LM, no ViT head loss, one clip, no evaluation EMA, the old crop).
Both: AdamW (0.9, 0.95), weight decay 0, gradient clipping at 1.0, float32 weights with bfloat16
autocast, activations recomputed in the LM and the vision encoder. Losses are averaged over the
answer tokens, FAST tokens and valid chunk steps of the whole batch, so splitting a batch into
micro-batches does not change them; each step's image-text examples are sorted by length before
they are cut into micro-batches (--no-length-groups turns this off).

What it writes (as stage 1 does):
  <out>/ckpt/latest.pt   weights, optimiser, step, random state. Every --ckpt-every-min minutes,
                         at the end, and when the job is told to stop. The same command resumes.
                         About 36 to 40 GB at full size.
  <out>/final.pt         the weights alone and the settings, at the end (stage 2b starts from it),
                         and final-step<N>.pt, a second name for the same file that a later
                         continuation (a larger --steps) does not replace. With --eval-ema also
                         "ema" (parameter name -> float32 tensor) and "ema_info"; sim_server.py
                         --ema serves those weights
  <out>/results.json
  <page-out>/runs/<run id>/  the run page (tools/RUN_FORMAT.md) through tools/run_logger.py
A run that has finished exits at once when started again, unless --steps asks for more steps;
then it continues from its last checkpoint with the learning rate where it was.

Stage 2b also runs a swap check at each validation (--swap-check, 128 frames; 0 turns it off): the
same validation frames sampled with the same noise as recorded, with another frame's instruction
and with another episode's picture. If the chunk barely moves when the instruction or the picture
changes, the model ignores it (val_detail: instr_swap_mae, image_swap_mae and their first-action
and against-the-truth forms). It does not touch training or its random streams.

--smoke builds small random models of the same classes and a made-up data root (smoke_data.py)
and trains a few steps on the CPU, for tests on a laptop. smoke_test.py runs the checks.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import time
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
import ranks as RK  # noqa: E402
import stage4 as S4  # noqa: E402
import stage5 as S5  # noqa: E402
from batches import (ImageAug, Numbered, Prompter, ResumableWeighted, RobotSamples, TextSamples, collate,  # noqa: E402
                     load_text_table, regroup_by_length, robot_example, to_device)
from common import REVISIONS, Paths, n_cpus  # noqa: E402
from imagetext_loader import D7_GLOB, MIXES, ImageTextRecords, mix_counts, mix_weights  # noqa: E402
from loader import BridgeFrames  # noqa: E402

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
LM_NAMES = {k: v["name"] for k, v in V.LMS.items()}
# --smoke: settings small enough for a laptop CPU in a minute or two. The freeze and ramp steps
# are short so that the unfreezing and the ramps also run within 8 steps.
SMOKE = dict(steps=8, batch=4, micro_batch=2, text_max_len=160, freeze_steps=2, ramp_steps=2, new_warmup=2, log_every=1, val_every=4,
             val_samples=8, val_batch=4, gate_vqa=8, gate_box=8, examples=2, sample_steps=3, device="cpu")
SMOKE_2B = dict(vision_freeze_steps=3, vision_ramp_steps=2, val_video_samples=8, latent_stats_frames=64, grad_diag_every=2,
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
    "value" (stage 4): the value expert's own warm-up over value_warmup steps, counted from the step the
    run branched at (branch_step), then value_lr; the cool-down is the same as for the others."""

    def __init__(self, a):
        self.a = a
        self.base = dict(new=a.lr_new, lm=a.lr_lm, vision=a.lr_vision, value=getattr(a, "value_lr", 0.0))
        self.when = dict(lm=(a.freeze_steps, a.ramp_steps), vision=(a.vision_freeze_steps, a.vision_ramp_steps))
        self.pre = getattr(a, "lr_new_pre", 0.0) or 0.0
        self.warm = getattr(a, "new_warmup", 0) or 0
        self.frac, self.decay_to = getattr(a, "decay_frac", 0.0) or 0.0, getattr(a, "decay_to", 0.1)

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
        if group == "value":
            return min(1.0, max(0, s - self.a.branch_step + 1) / max(1, self.a.value_warmup))
        start, ramp = self.when[group]
        if start < 0 or s < start:
            return 0.0
        if ramp > 0:
            return min(1.0, (s - start + 1) / ramp)
        return 1.0

    def lr(self, group, s):
        base = self.base[group]
        if group == "new" and self.pre > 0:
            start, ramp = self.when["lm"]
            if s < start:
                base = self.pre
            elif ramp > 0 and s < start + ramp:
                base = self.pre + (self.base["new"] - self.pre) * (s - start + 1) / ramp
        return base * self.factor(group, s) * self.cooldown(s)

    def frozen(self, group, s):
        return self.lr(group, s) == 0.0


def groups_of(vla):
    """Optimiser groups. The word table is in none of them; its few own rows (--think-rows) are in "new"."""
    parts = vla.parts()
    new = (parts["projector"] + parts.get("state", []) + parts.get("fast", []) + parts.get("expert", [])
           + parts.get("vit_head", []) + parts.get("video", []) + parts.get("markers", []))
    groups = dict(new=new, lm=parts["lm"], vision=parts["vision"])
    if "value" in parts:      # last, so the other groups keep their places in a checkpoint's optimiser state
        groups["value"] = parts["value"]
    return groups, parts["word_table"]


EXPERT_PARTS = ("expert", "video")      # the second clip's parameters (--clip-mode split)


def expert_ids(vla):
    parts = vla.parts()
    return {id(p) for k in EXPERT_PARTS for p in parts.get(k, [])}


def clip_grads(trainable, expert, clip, mode):
    """Gradient clipping before the optimiser step. joint: one clip over every trainable parameter.
    split (stage 2b since 21 Dec): two clips, each at `clip`: the backbone (LM, vision encoder,
    projector, state token, FAST parts, ViT head) and the action expert (with the video parts), so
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


class EvalEma:
    """An exponential moving average of the trained weights, in float32, for evaluation (stage 2b,
    --eval-ema; not the self-flow teacher of --ema-decay). Every parameter but the word table (which
    never trains). Per optimiser step s the decay is min(d, (1 + s) / (10 + s)), so it follows the
    weights closely early on. With every > 1 it is updated after every every-th step with the
    product of those steps' decays (the same average, sampled more coarsely), so a copy held on the
    CPU costs one transfer per `every` steps. It never feeds back into training."""

    STAGE_VALUES = 64 * 2**20      # the transfer buffer: 256 MB of float32

    def __init__(self, vla, decay, every=1, device="cpu", start=0):
        # start: the step at which the value expert's parameters began (stage 4); their decay counts from it
        self.start = start
        table = vla.lm.word_table
        self.names = [n for n, q in vla.named_parameters() if q is not table]
        params = dict(vla.named_parameters())
        self.decay, self.every, self.device = float(decay), max(1, int(every)), torch.device(device)
        self.shadow = {n: params[n].detach().to(self.device, torch.float32, copy=True) for n in self.names}
        self.stage, self.updates, self.seconds = None, 0, 0.0

    def rate(self, s):
        return min(self.decay, (1 + s) / (10 + s))

    @torch.no_grad()
    def update(self, vla, s):
        """After optimiser step s (0-based)."""
        if (s + 1) % self.every:
            return
        t0 = time.time()
        d = math.prod(self.rate(j) for j in range(max(0, s + 1 - self.every), s + 1))
        if self.start:      # the value expert's own, faster average first; its turn below then changes nothing
            v = [n for n in self.names if n.startswith("value.")]
            dv = math.prod(self.rate(j - self.start) for j in range(max(self.start, s + 1 - self.every), s + 1))
            own = dict(vla.named_parameters())
            fresh = [self.shadow[n] + (1.0 - dv) * (own[n].detach().to(self.device, torch.float32) - self.shadow[n]) for n in v]
        params = dict(vla.named_parameters())
        src = [params[n].detach() for n in self.names]
        dst = [self.shadow[n] for n in self.names]
        if src[0].device.type != self.device.type:      # "cuda" and "cuda:0" are not equal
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
        if self.start:
            for n, t in zip(v, fresh):
                self.shadow[n].copy_(t)
        self.updates += 1
        self.seconds += time.time() - t0

    def state_dict(self):
        return dict(shadow=self.shadow, decay=self.decay, every=self.every, updates=self.updates)

    def load_state_dict(self, d):
        if set(d["shadow"]) != set(self.shadow):
            raise SystemExit("the checkpoint's evaluation EMA has other parameters than this model")
        for n, t in d["shadow"].items():
            self.shadow[n].copy_(t)
        self.updates = int(d.get("updates", 0))

    def info(self):
        return dict(decay=self.decay, every=self.every, updates=self.updates)


def _head(b, n):
    """The first n samples of a batch."""
    B = len(b["index"])
    return {k: (v[:n] if torch.is_tensor(v) and v.dim() and v.shape[0] == B else v) for k, v in b.items()}


def vision_grad_diag(vla, rb, tb, gen, a, device, amp):
    """How much gradient reaches the SigLIP vision encoder from each loss: the norm over the vision
    encoder's parameters of the gradient of the FAST term, the ViT head's term and the image-text
    term, each with its training weight and averaged over its own tokens, on the first
    --grad-diag-samples examples of one robot and one image-text micro-batch of this step. A falling
    FAST or ViT share while image-text stays up is a sign of vision starving for action signal.
    torch.autograd.grad only: no .grad is touched, the flow generator is put back and the global
    random state is forked, so the step's update is the same as without it. None while the vision
    encoder is fixed."""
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
                b = to_device(_head(rb, a.grad_diag_samples), device)
                n_fast = max(int((b["fast_tgt"] >= 0).sum()), 1)
                n_flow = max(float(b["action_mask"].float().sum()), 1.0)
                use_vit = a.vit_action_loss_weight > 0
                with amp:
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
def loader(ds, sampler, batch, workers, device, collate_fn=collate):
    kw = dict(num_workers=workers, collate_fn=collate_fn, pin_memory=device == "cuda")
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(ds, batch_size=batch, sampler=sampler, drop_last=True, **kw)


def take(it, n):
    return [next(it) for _ in range(n)]


def count(bs, key, fn):
    return float(sum(fn(b[key]).sum().item() for b in bs))


# ---------- Validation ----------
@torch.no_grad()
def validate_text(vla, bs, device, amp):
    s, n, c = 0.0, 0, 0
    vla.eval()
    for b in bs:
        b = to_device(b, device)
        with amp:
            o = vla.text_loss(b)
        s, n, c = s + o["text_sum"].item(), n + o["text_n"], c + o["text_correct"]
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
    ACC_THRESHOLDS; and clipped, the share of the first 6 predicted numbers outside -1 ... 1, which
    the conversion to metres and radians clips."""
    vla.eval()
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
        pred_c = torch.cat([pred[..., :6].clamp(-1, 1), pred[..., 6:].clamp(0, 1)], -1)
        to_raw = lambda a: torch.from_numpy(norm.action_inverse(a.numpy()))
        sums["norm_mae"] += ((pred_c - true).abs() * w).sum((0, 1)).double()
        sums["norm_mse"] += (((pred_c - true) ** 2) * w).sum((0, 1)).double()
        sums["raw_mae"] += ((to_raw(pred) - to_raw(true)).abs() * w).sum((0, 1)).double()
        sums["base_norm_mae"] += ((base_norm - true).abs() * w).sum((0, 1)).double()
        sums["base_norm_mse"] += (((base_norm - true) ** 2) * w).sum((0, 1)).double()
        sums["base_raw_mae"] += ((base_raw - to_raw(true)).abs() * w).sum((0, 1)).double()
        err = (pred_c - true).abs().amax(-1)                         # [B, chunk]: the worst of the 7 numbers
        within += torch.tensor([float(((err < t).float() * m).sum()) for t in ACC_THRESHOLDS], dtype=torch.float64)
        acc["clipped"] += float(((pred[..., :6].abs() > 1).float() * w).sum())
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
        self.idx = [int(i) for i in list(idx)[:n]]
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
                pred[k] = torch.cat([p[..., :6].clamp(-1, 1), p[..., 6:].clamp(0, 1)], -1)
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
                copy_current_mse=acc["copy_sum"] / nf, frames=int(nf))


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


def optimiser_names(vla, groups):
    """The parameter names behind each group of the optimiser, in its order."""
    name = {id(p): n for n, p in vla.named_parameters()}
    return {g: [name[id(p)] for p in ps] for g, ps in groups.items()}


# The settings that a run keeps once it has started, with the value of a checkpoint from before them.
FIXES = dict(think_rows=False, reason_done_last=False, still_pad=False, state_clip=1.0, turn_share=0.0, weight_decay=0.0)
is_new = lambda name: name.startswith("value.") or name == V.MARKERS_KEY      # what a branch may add


def decay_groups(vla, groups, table):
    """{group: the weights that --weight-decay shrinks}: the matrices of linear and convolution layers. Not
    norms, biases, embeddings, single learned vectors, the frozen word table (the output head), or the value expert."""
    own = {id(m.weight) for m in vla.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))} - {id(table[0])}
    own |= {id(m.in_proj_weight) for m in vla.modules() if isinstance(m, torch.nn.MultiheadAttention)}
    return {g: [p for p in ps if id(p) in own] for g, ps in groups.items() if g != "value"}


@torch.no_grad()
def decay_weights(decayed, lrs, wd):
    """The decay step of AdamW (weight *= 1 - lr x wd, before the update), outside the optimiser, so its groups
    and states stay as they are in every checkpoint."""
    for g, ps in decayed.items():
        ps = [p for p in ps if p.requires_grad and p.grad is not None]
        if ps and lrs[g]:
            torch._foreach_mul_(ps, 1.0 - lrs[g] * wd)


class TurnOrder(torch.utils.data.Sampler):
    """Robot draws for --turn-share: of every 100 draws, in an order of their own, `share` come from the rows
    of `turns` and the rest from the other rows. Each side is a ResumableOrder: every row once per pass.
    It can start at any draw."""

    def __init__(self, turns, share, seed, start=0):
        turns = np.asarray(turns, bool)
        self.pools, self.k = (np.flatnonzero(turns), np.flatnonzero(~turns)), int(round(100 * share))
        if not len(self.pools[0]) or not 0 < self.k < 100:
            raise SystemExit("--turn-share needs episodes with a large wrist turn, and a share between 0.01 and 0.99")
        self.seed, self.start = seed, int(start)

    def __iter__(self):
        b, at = divmod(self.start, 100)
        side = lambda b: np.random.default_rng((self.seed, 31, b)).permutation(100) < self.k      # True: a turn
        head = side(b)[:at]
        its = [iter(ResumableOrder(p, self.seed + 17 * n, b * m + h)) for n, (p, m, h) in enumerate(
            ((self.pools[0], self.k, int(head.sum())), (self.pools[1], 100 - self.k, int((~head).sum()))))]
        while True:
            for t in side(b)[at:]:
                yield next(its[0] if t else its[1])
            b, at = b + 1, 0


def graft_value(ck, vla, groups):
    """Make another run's full checkpoint fit this run (--branch-from), in place. The parameters it lacks,
    the value expert's and the own rows of --think-rows, keep their start and get no optimiser state. An optimiser state is stored by
    position, so each one is moved by its parameter's name: the names of the old positions are those of
    the same groups without those, and every moment must have its parameter's shape.
    Returns {name: its exp_avg in the checkpoint}, for the check after loading."""
    own, params = vla.state_dict(), dict(vla.named_parameters())
    lacks = sorted(set(own) - set(ck["model"]))
    extra = sorted(set(ck["model"]) - set(own))
    if extra or any(not is_new(k) for k in lacks):
        raise SystemExit(f"--branch-from: the checkpoint is not this model's (lacks {[k for k in lacks if not is_new(k)][:3]}, "
                         f"has {extra[:3]} on top)")
    wrong = [k for k, v in ck["model"].items() if v.shape != own[k].shape]
    if wrong:
        raise SystemExit(f"--branch-from: other shapes in the checkpoint: {wrong[:3]}")
    ck["model"] = {**{k: own[k] for k in lacks}, **ck["model"]}
    new = optimiser_names(vla, groups)
    old = ck.get("opt_names") or {g: [n for n in ns if n != V.MARKERS_KEY] for g, ns in new.items() if g != "value"}
    place = {n: i for i, n in enumerate(n for ns in new.values() for n in ns)}
    pg, state, mapped = [], {}, {}
    if [g.get("name") for g in ck["opt"]["param_groups"]] != list(old) or \
            [len(g["params"]) for g in ck["opt"]["param_groups"]] != [len(ns) for ns in old.values()]:
        raise SystemExit("--branch-from: the checkpoint's optimiser groups are not this model's")
    for g in ck["opt"]["param_groups"]:
        ns = old[g["name"]]
        for i, n in zip(g["params"], ns):
            st = ck["opt"]["state"].get(i)
            if st is None:
                continue
            if st["exp_avg"].shape != params[n].shape or st["exp_avg_sq"].shape != params[n].shape:
                raise SystemExit(f"--branch-from: the optimiser state of {n} has another shape")
            state[place[n]], mapped[n] = st, st["exp_avg"]
        pg.append(dict(g, params=[place[n] for n in new[g["name"]]]))
    if len(state) != len(ck["opt"]["state"]):
        raise SystemExit("--branch-from: some optimiser states belong to no parameter")
    for g in new:
        if g not in old:
            pg.append(dict(pg[0], name=g, lr=0.0, params=[place[n] for n in new[g]]))
    ck["opt"] = dict(state=state, param_groups=pg)
    return mapped


def check_graft(path, vla, opt, mapped, frames, prompter, a, device, amp):
    """Right after the graft, before any step: (1) every carried optimiser moment sits on the parameter
    of its name; (2) without reasoning and with one chunk, the model gives what the other run gives at
    this step: the same action chunks and the same losses on held-out frames, as the checkpoint alone
    loaded into a model without a value expert. Stops the run if either fails."""
    params = dict(vla.named_parameters())
    bad = [n for n, m in mapped.items() if not torch.equal(opt.state[params[n]]["exp_avg"], m.to(params[n].device))]
    fresh = [n for n in params if n not in mapped and is_new(n) and params[n] in opt.state and len(opt.state[params[n]])]
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    rng = torch.get_rng_state()                # build() seeds torch
    ref = V.build(a.lm, a.stage, weights="random", tiny=a.tiny, seed=a.seed, video=video_settings(a))
    ref.load_state_dict(ck["model"])
    ref.to(device).eval()
    vla.eval()
    rows = fixed_subset(len(frames), min(16, len(frames)), a.seed + 9)
    b = to_device(collate([RobotSamples(frames, prompter, None)[i] for i in rows]), device)
    noise = torch.randn(len(rows), V.CHUNK, V.ACT_DIM, generator=torch.Generator().manual_seed(9)).to(device)
    out = []
    with torch.no_grad(), amp:
        for m in (ref, vla):
            o = m.robot_loss(b, torch.Generator().manual_seed(9), vit=False)
            out.append((m.sample_actions(b, noise).float().cpu(), {k: float(v) for k, v in o.items() if k.endswith("_sum")}))
    vla.train()
    diff = float((out[0][0] - out[1][0]).abs().max())
    loss = max((abs(v - out[1][1][k]) / max(abs(v), 1e-9) for k, v in out[0][1].items()), default=0.0)
    weights = sum(not torch.equal(p, params[n]) for n, p in ref.named_parameters())
    del ref, ck
    torch.set_rng_state(rng)
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"[graft] {len(mapped):,} optimiser states moved by name, {len(bad)} wrong, {len(fresh)} on new parameters | "
          f"{weights} old weights differ | against the other run at this step, reasoning off, one chunk, {len(rows)} held-out "
          f"frames: largest action difference {diff:.3g}, largest relative loss difference {loss:.3g}", flush=True)
    if bad or fresh or weights or not diff <= 1e-5 or not loss <= 1e-5:
        raise SystemExit("[graft] the check failed; nothing was trained")


video_settings = V.video_settings      # the VideoParts settings of vla.build, or None for a plain run


# ---------- Main ----------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=["2a", "2b"])
    ap.add_argument("--lm", default="qwen3", choices=list(V.LMS), help="the language model: qwen3 (Qwen3-1.7B-Base, the one we train) or granite (Granite-4.0-1B-Base, no longer trained)")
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
    ap.add_argument("--text-batch", type=int, default=0, help="image-text examples per text step (default --batch)")
    ap.add_argument("--text-micro-batch", type=int, default=0, help="default --micro-batch")
    ap.add_argument("--text-max-len", type=int, default=384, help="tokens per image-text sequence, image included")
    for k in ["lr_new", "lr_lm", "lr_vision", "text_weight", "vit_action_loss_weight", "lr_new_pre", "decay_frac", "decay_to"]:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    for k in ["freeze_steps", "ramp_steps", "vision_freeze_steps", "vision_ramp_steps", "text_every", "new_warmup"]:
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=None)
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
                         "(default 0.999 in 2b, 0 = off; not the self-flow teacher's --ema-decay)")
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
    ap.add_argument("--no-length-groups", action="store_true",
                    help="keep the image-text micro-batches as drawn, not regrouped by length (same gradient, more padding)")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gpus", type=int, default=1, help="train on this many GPUs of the machine; the batch stays the same (ranks.py)")
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader workers per stream (-1: 3 on a GPU machine, 0 on a Mac)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-samples", type=int, default=2048, help="2b: validation frames; 2a: held-out records")
    ap.add_argument("--val-batch", type=int, default=64)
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
    ap.add_argument("--keep-free-gb", type=float, default=0, help="with --merged-final: no full checkpoint that would leave less than this")
    ap.add_argument("--ckpt-every-min", type=float, default=60)
    ap.add_argument("--keep-weights-at", type=int, nargs="*", default=[],
                    help="also keep the weights of these steps (weights-stepNNNNNN.pt), for simulator checks during the run")
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--stop-at", type=int, default=0, help="save and stop at this step (resume tests)")
    ap.add_argument("--overfit", type=int, default=0, help="train on this many fixed examples per stream")
    ap.add_argument("--fetch", action="store_true", help="download the pinned weights and tokenizer (and the FAST code), "
                    "then stop; for a login node with internet before jobs on nodes without it")
    ap.add_argument("--high-text-weight", action="store_true",
                    help="2b: image-text loss weight 0.3 instead of 0.1, for when the gate scores drop by more than 5 points")
    ap.add_argument("--seed", type=int, default=0)
    vg = ap.add_argument_group("video prediction (stage 2b with --video; stage 3 of the plan)")
    vg.add_argument("--video", action="store_true", help="2b: also predict future Wan 2.1 latents in the action expert")
    vg.add_argument("--video-weight", type=float, default=0.1, help="weight of the video terms against the action loss")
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
    vg.add_argument("--val-video-samples", type=int, default=1024, help="held-out frames with latents for the video checks")
    vg.add_argument("--video-debug-from", default=None,
                    help="a short debug run: start every non-video part from this stage-2b checkpoint (not the comparison run)")
    sg = ap.add_argument_group("reasoning and the value expert (stage 4 of the plan; stage4.py)")
    sg.add_argument("--branch-from", default=None,
                    help="start this new run from another run's full checkpoint (its ckpt/latest.pt): weights, optimiser, "
                         "step, data position, random states and EMAs; ignored once this run has its own checkpoint")
    fg = ap.add_argument_group("fixes of 25 Dec 2026 (stage 2b; each is off by default, as v1 was trained)")
    fg.add_argument("--still-pad", action="store_true",
                    help="no arm motion past an episode's end, also in the FAST codes (loader.delta_chunk; the codes are built "
                         "by fast_codes.py build --still-pad)")
    fg.add_argument("--state-clip", type=float, default=1.0,
                    help="bound of the normalised state (1 = the 1st to 99th percentile); the policy server reads it from the checkpoint")
    fg.add_argument("--turn-share", type=float, default=0.0,
                    help="share of the robot draws from episodes whose wrist turns by more than 45 degrees before the first grasp "
                         "(0 = as recorded)")
    fg.add_argument("--weight-decay", type=float, default=0.0,
                    help="AdamW's decoupled decay, on the weight matrices of trained linear and convolution layers only")
    sg.add_argument("--think-rows", action="store_true",
                    help="<think> and </think> get word-table rows of their own, which train (vla.THINK_ROWS)")
    sg.add_argument("--reason-done-last", action="store_true",
                    help="only an episode's last task keyframe may say that the task is over (stage4.Reasoning)")
    sg.add_argument("--reasoning", default=None, help="the Bridge reasoning labels (a folder of parquet files)")
    sg.add_argument("--reason-share", type=float, default=0.225, help="share of the robot draws that carry labels")
    sg.add_argument("--reason-weight", type=float, default=0.8, help="weight of the reasoning text loss")
    sg.add_argument("--val-reason-samples", type=int, default=256, help="held-out keyframes for the reasoning check")
    sg.add_argument("--value", action="store_true", help="train a value expert beside the policy (needs --value-soar)")
    sg.add_argument("--value-soar", default=None, help="the packed SOAR store (private: the run may not go public)")
    sg.add_argument("--value-batch", type=int, default=0, help="Bridge frames per step for the value expert (default: --batch)")
    sg.add_argument("--value-soar-share", type=float, default=0.15,
                    help="SOAR frames on top, as a share of the Bridge ones, rounded to a multiple of 4")
    sg.add_argument("--value-weight", type=float, default=1.0)
    sg.add_argument("--value-clip", type=float, default=1.0, help="the value expert's own gradient clip")
    sg.add_argument("--value-lr", type=float, default=1e-4)
    sg.add_argument("--value-warmup", type=int, default=1000, help="steps of the value expert's own warm-up")
    sg.add_argument("--value-ema", type=float, default=0.999, help="decay of the slow copy that gives the TD targets")
    sg.add_argument("--value-wrong-instruction", type=float, default=0.15,
                    help="share of value samples with another instruction, trained to the failure return")
    sg.add_argument("--value-negatives", type=float, default=0.25,
                    help="share of value samples whose perturbed action chunk Q learns as a failure")
    sg.add_argument("--val-value-samples", type=int, default=1024, help="held-out value samples for the value checks")
    pg = ap.add_argument_group("practice in the simulator (stage 5 of the plan; stage5.py)")
    pg.add_argument("--init-weights", default=None,
                    help="2b: start every weight from this run's final.pt or weights-step*.pt, its evaluation EMA if it has one, "
                         "with a fresh optimiser at step 0")
    pg.add_argument("--practice-root", default=None, help="packed practice data (stage5.py pack); the run is then private")
    pg.add_argument("--practice-share", type=float, default=0.5, help="share of the robot draws that are practice steps")
    pg.add_argument("--practice-demo-share", type=float, default=0.4,
                    help="share of those from the clean demonstrations (all of them while there is no round yet)")
    pg.add_argument("--practice-rounds", type=int, default=2, help="how many of the latest rounds to train on")
    pg.add_argument("--no-video-data", action="store_true",
                    help="with --video: build the video parts, so a checkpoint that has them loads, but read no latents, train "
                         "nothing on video and keep no teacher")
    pg.add_argument("--merged-final", action="store_true",
                    help="final.pt holds the evaluation EMA alone, as the weights, and the last full checkpoint is deleted")
    ap.add_argument("--smoke", action="store_true",
                    help="laptop test: small random models of the same classes, a made-up data root, a few short steps")
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--publish-every-min", type=float, default=60)
    a = ap.parse_args(argv)
    a.tiny, a.branch_step = a.smoke, 0
    if (a.init_weights or a.practice_root) and a.stage != "2b":
        ap.error("--init-weights and --practice-root belong to stage 2b")
    if a.init_weights and (a.init or a.branch_from or a.video_debug_from or a.value):
        ap.error("--init-weights does not go with --init, --branch-from, --video-debug-from or --value")
    if a.no_video_data and (not a.video or not a.init_weights):
        ap.error("--no-video-data needs --video and --init-weights")
    if a.practice_root:
        if a.overfit or a.gpus > 1:
            ap.error("--practice-root does not go with --overfit or --gpus")
        a.no_publish = True
    a.sim_data = bool(a.practice_root)
    if (a.reasoning or a.value or a.branch_from) and a.stage != "2b":
        ap.error("--reasoning, --value and --branch-from belong to stage 2b")
    if a.think_rows and (a.stage != "2b" or a.lm != "qwen3"):
        ap.error("--think-rows belongs to stage 2b with --lm qwen3")
    if (a.still_pad or a.state_clip != 1 or a.turn_share or a.weight_decay) and a.stage != "2b":
        ap.error("--still-pad, --state-clip, --turn-share and --weight-decay belong to stage 2b")
    if a.turn_share and a.overfit:
        ap.error("--turn-share does not go with --overfit")
    if a.reason_done_last and not a.reasoning:
        ap.error("--reason-done-last needs --reasoning")
    if a.value and not a.value_soar:
        ap.error("--value needs --value-soar")
    if a.value and a.overfit:
        ap.error("--value does not go with --overfit")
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
        if a.stage == "2b" and a.init is None:
            a.init = "none"
    for k, v in DEFAULTS[a.recipe][a.stage].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    a.crop_scale, a.crop_ratio = tuple(a.crop_scale), tuple(a.crop_ratio)
    if a.vit_head_text and a.stage != "2b":
        ap.error("--vit-head-text belongs to stage 2b")
    if a.high_text_weight:
        a.text_weight = 0.3
    a.text_batch = a.text_batch or a.batch
    # Crop and colour jitter on the robot training frames: 2b only, and not in the overfitting check.
    a.image_aug = a.stage == "2b" and not a.no_image_aug and not a.overfit
    a.text_micro_batch = a.text_micro_batch or a.micro_batch
    a.run_id = a.run_id or f"s{a.stage}{'-video' if a.video else ''}-{a.lm}-{'smoke' if a.smoke else 'test'}"
    if a.overfit:
        a.batch = a.micro_batch = a.text_batch = a.text_micro_batch = a.overfit
    for big, small in ((a.batch, a.micro_batch), (a.text_batch, a.text_micro_batch)):
        if big % small:
            ap.error("a batch must be a whole number of micro-batches")
    return a


def load_all(vla, a):
    """--init-weights: every weight and buffer of another run, strictly, then its evaluation EMA on top."""
    ck = torch.load(a.init_weights, map_location="cpu", weights_only=False, mmap=True)
    was = ck["args"]
    for k, off in dict(lm=None, stage=None, tiny=None, video=False, think_rows=False, state_clip=1.0, still_pad=False,
                       vit_head_text=False).items():
        if was.get(k, off) != getattr(a, k):
            raise SystemExit(f"--init-weights was trained with {k}={was.get(k, off)}, not {getattr(a, k)}")
    vla.load_state_dict(ck["model"], strict=True)
    ema = ck.get("ema") if "ema_info" in ck else None
    if ema:
        V.apply_ema(vla, ema)
    a.sim_data = a.sim_data or bool(was.get("sim_data"))
    return (f"run {was['run_id']} at step {ck['step']:,} ({'its evaluation EMA' if ema else 'its weights as they were, no EMA'}), "
            "with a fresh optimiser")


def build_model(a, device):
    """The model at step 0: 2a from the pretrained LM and vision encoder; 2b from a stage-2a
    checkpoint (vision encoder, projector, LM) with new action parts."""
    stage_weights = "random" if a.tiny else "hub"
    if a.stage == "2a":
        what = ("small random stand-ins of the same classes (a laptop test)" if a.tiny else
                f"the pretrained {LM_NAMES[a.lm]} and SigLIP 2; a new projector")
        return V.build(a.lm, "2a", weights=stage_weights, tiny=a.tiny, seed=a.seed), what
    vla = V.build(a.lm, "2b", weights="random", tiny=a.tiny, seed=a.seed, video=video_settings(a),
                  value=V.value_settings(a), think_rows=a.think_rows)
    if a.video_debug_from:
        ck = torch.load(a.video_debug_from, map_location="cpu", weights_only=False, mmap=True)
        if ck["args"]["lm"] != a.lm or ck["args"]["tiny"] != a.tiny or ck["args"]["stage"] != "2b":
            raise SystemExit("--video-debug-from needs a stage-2b checkpoint of the same language model")
        own = vla.state_dict()
        got = {k: v for k, v in ck["model"].items() if not k.startswith("video.")}
        wanted = {k for k in own if not k.startswith("video.") and (k in got or k not in V.OPTIONAL_KEYS)}
        if wanted != set(got):
            raise SystemExit(f"--video-debug-from does not match: missing {sorted(wanted - set(got))[:5]}, "
                             f"unexpected {sorted(set(got) - wanted)[:5]}")
        vla.load_state_dict({**own, **got}, strict=True)
        return vla, f"the stage-2b checkpoint {Path(a.video_debug_from).name} (step {ck['step']}); new video parts (a debug run)"
    if a.init_weights:
        return vla, load_all(vla, a)
    if a.init in (None, ""):
        raise SystemExit("stage 2b needs --init <stage-2a final.pt> (or --init none for a test)")
    if a.init == "none":
        return vla, "random weights (a test)"
    ck = torch.load(a.init, map_location="cpu", weights_only=False, mmap=True)
    if ck["args"]["lm"] != a.lm or ck["args"]["tiny"] != a.tiny:
        raise SystemExit(f"--init was trained with {ck['args']['lm']} (tiny={ck['args']['tiny']}), not {a.lm}")
    own = vla.state_dict()
    wanted = {k for k in own if k.startswith(("vision.", "projector.", "lm."))}
    got = {k: v for k, v in ck["model"].items() if k.startswith(("vision.", "projector.", "lm."))}
    missing, extra = wanted - set(got), set(got) - wanted
    if missing or extra:
        raise SystemExit(f"--init does not match: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")
    vla.load_state_dict({**own, **got}, strict=True)
    torch.manual_seed(a.seed + 1)
    vla.match_input_scale(which=("state", "fast"))   # at the size of the (loaded) word table
    return vla, f"the stage-2a checkpoint (step {ck['step']}); new action expert, state token and FAST parts"


def main(argv=None):
    a = parse_args(argv)
    if a.fetch:
        V.fetch(a.lm)
        FT.fast_class()
        print(f"fetched the pinned files for {a.lm}", flush=True)
        return
    t_start = time.time()
    device = S1T.pick_device(a.device)
    if a.gpus > 1 and (a.stage != "2b" or a.overfit or (a.batch // a.micro_batch) % a.gpus or (a.text_batch // a.text_micro_batch) % a.gpus):
        sys.exit("--gpus needs stage 2b and a number of micro-batches (robot and image-text) that divides evenly")
    R = RK.Ranks(a.gpus, device)
    if R.rank:      # rank 0 writes every file and the log; the others compute
        a.page_out, a.no_publish = tempfile.mkdtemp(prefix="opi-rank-"), True
    precision = a.precision if a.precision != "auto" else ("bf16" if device == "cuda" else "fp32")
    if device == "cuda" and precision == "bf16" and torch.cuda.get_device_capability()[0] < 8:
        sys.exit("this card has no native bfloat16; stage 2 trains in bf16 only")
    amp = autocast(device, precision)
    workers = a.workers if a.workers >= 0 else (max(1, min(3, (n_cpus() // a.gpus - 1) // 2)) if device == "cuda" else 0)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)

    out = Path(a.out or V.REPO / "outputs" / ("smoke" if a.smoke else "stage2") / a.run_id)
    page_out = Path(a.page_out or V.REPO / "outputs" / "run-page")
    ckpt_path = out / "ckpt" / "latest.pt"
    if (out / "results.json").exists() and (ckpt_path.exists() or a.merged_final):
        last = json.loads((out / "results.json").read_text())["step"]
        if a.steps <= last:      # 0 = the default length, which the finished run reached
            print(f"run {a.run_id} finished at step {last}; pass a larger --steps to continue it", flush=True)
            return
    if a.smoke:
        import smoke_data
        smoke_data.make_root(a.data_root)
    paths = Paths(a.data_root)
    it_root = Paths(a.imagetext_root or a.data_root).root
    from transformers import AutoTokenizer
    repo = V.LMS[a.lm]["repo"]
    prompter = Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), a.lm)

    # ---- model
    resume = ckpt_path.exists()
    branching = bool(a.branch_from) and not resume
    if resume or branching:
        vla = V.build(a.lm, a.stage, weights="random", tiny=a.tiny, seed=a.seed, video=video_settings(a),
                      value=V.value_settings(a), think_rows=a.think_rows)
        starts_from = None
    else:
        vla, starts_from = build_model(a, device)
        print(f"starts from {starts_from}", flush=True)
    cache = None
    with_video = a.video and not a.no_video_data
    if a.video:
        if with_video:
            from latents import LatentCache
            cache = LatentCache(paths=paths)
        if with_video and not (resume or branching or a.init_weights):     # on a resume the statistics come back with the weights
            mean, std = latent_stats(cache, a.latent_stats_frames, a.seed)
            vla.video.lat_mean.copy_(torch.from_numpy(mean).float())
            vla.video.lat_std.copy_(torch.from_numpy(std).float())
        vla.expert.checkpoint = not a.no_expert_checkpointing
    counts = V.count_parts(vla)
    if not a.no_checkpointing:
        V.enable_checkpointing(vla)
    vla.to(device).train()
    sched = Schedule(a)
    groups, table = groups_of(vla)
    frames_kw = dict(still_pad=a.still_pad, state_clip=a.state_clip)
    decayed = decay_groups(vla, groups, table) if a.weight_decay else None
    if decayed:
        print(f"weight decay {a.weight_decay:g} on {sum(map(len, decayed.values())):,} of "
              f"{sum(map(len, groups.values())):,} trained tensors", flush=True)
    opt = torch.optim.AdamW([dict(params=ps, lr=0.0, name=n) for n, ps in groups.items()], betas=(0.9, 0.95),
                            weight_decay=0.0, **({"fused": True} if device == "cuda" else {}))
    gen = torch.Generator().manual_seed(a.seed + 1)          # flow noise and times (CPU, so resumes match)
    vgen = torch.Generator().manual_seed(a.seed + 7)         # video noise, times and self-flow tokens: their own stream
    teacher = V.EmaTeacher(vla).to(device) if with_video and a.self_flow_weight > 0 else None
    slow = S4.SlowValue(vla.value).to(device) if a.value else None      # the value expert's slow copy
    step, ema_state, branch = 0, None, None
    if resume or branching:
        ck = torch.load(ckpt_path if resume else a.branch_from, map_location="cpu", weights_only=False, mmap=True)
        if resume:
            branch = ck.get("branch")
            for k in ("reasoning", "value", "practice_root", "no_video_data"):
                if bool(ck["args"].get(k)) != bool(getattr(a, k)):
                    sys.exit(f"the checkpoint was made {'with' if ck['args'].get(k) else 'without'} --{k}; use a new --run-id")
        else:
            branch = dict(run_id=ck["args"]["run_id"], step=ck["step"], saved=ck.get("saved"))
            if branch["run_id"] == a.run_id or "opt" not in ck:
                sys.exit("--branch-from needs another run's full checkpoint (ckpt/latest.pt), and a new --run-id")
            fresh_rows = V.MARKERS_KEY not in ck["model"]
            mapped = graft_value(ck, vla, groups)
        a.branch_step = branch["step"] if branch else 0
        for k in ("lm", "stage", "batch", "text_batch", "overfit", "tiny", "text_every", "mix", "recipe", "video",
                  "vit_head_text"):
            # A checkpoint from before 21 Dec 2026 has no recipe: it was made with the old one; nor
            # a video setting: it was made without video; nor an instruction for the ViT head.
            was = ck["args"].get(k, {"recipe": "old", "video": False, "vit_head_text": False}.get(k, getattr(a, k)))
            if was != getattr(a, k):
                sys.exit(f"the checkpoint was made with {k}={was}, not {getattr(a, k)}; use a new --run-id")
        for k, off in FIXES.items():       # a branch may turn them on; a resumed run keeps them
            if resume and ck["args"].get(k, off) != getattr(a, k):
                sys.exit(f"the checkpoint was made with {k}={ck['args'].get(k, off)}, not {getattr(a, k)}; use a new --run-id")
        V.load_weights(vla, ck["model"])
        if branching and a.think_rows and fresh_rows:
            vla.lm.init_markers()          # from the loaded word table
            V.check_markers(vla)
            w = vla.lm.markers
            print(f"own rows for {', '.join(V.THINK_ROWS)}: norms {[round(float(x), 3) for x in w.norm(dim=-1)]}, cosine to each "
                  f"other {float(torch.nn.functional.cosine_similarity(w[0], w[1], dim=0)):.3f}", flush=True)
        ema_state = ck.get("eval_ema")
        set_trainable(vla, groups, table, sched, ck["step"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        if a.video:
            vgen.set_state(ck["vgen"])
            if teacher is not None:
                teacher.load_state_dict(ck["ema"])
        torch.set_rng_state(ck["torch_rng"])
        step, starts_from = ck["step"], ck["starts_from"]
        if slow is not None and resume:
            slow.load_state_dict(ck["value_slow"])
        del ck
        if branching:
            starts_from = f"the full checkpoint of run {branch['run_id']} at step {step:,}" + (
                ", with a new value expert" if a.value else "")
            print(f"branched from run {branch['run_id']} at step {step} (saved {branch['saved']})", flush=True)
        else:
            print(f"resumed from step {step}", flush=True)
    ema = None
    if a.eval_ema > 0 and not R.rank:
        ema = EvalEma(vla, a.eval_ema, a.eval_ema_every, "cpu" if a.eval_ema_device == "cpu" else device,
                      start=a.branch_step if a.value else 0)
        if ema_state is not None:
            if branching:      # the new value expert starts its average from its own start
                ema_state = dict(ema_state, shadow={**{n: t for n, t in ema.shadow.items() if n.startswith("value.")},
                                                    **ema_state["shadow"]})
                if V.MARKERS_KEY in ema.shadow:        # and so do the new own rows
                    ema_state["shadow"].setdefault(V.MARKERS_KEY, ema.shadow[V.MARKERS_KEY])
            ema.load_state_dict(ema_state)
        elif resume:
            print("note: the checkpoint has no evaluation EMA; it starts again from the current weights", flush=True)
        del ema_state
    expert = expert_ids(vla)
    value_params = {id(p) for p in vla.parts().get("value", [])}
    if branching:
        check_graft(a.branch_from, vla, opt, mapped, BridgeFrames("val", root=a.data_root, **frames_kw), prompter, a, device, amp)
        del mapped
    if a.compile:
        # In place, after the weights, the optimiser and the teacher are set up: parameter names and
        # checkpoints are the same with and without it, so a run may resume either way.
        print(f"torch.compile: {V.compile_layers(vla)} layers (dynamic shapes)", flush=True)

    # ---- data
    fast = None
    if a.stage == "2b":
        folder = FT.ensure(paths, a.fast_scale, a.fast_dir)
        fast = FT.Fast(folder)
        fit_info = json.loads((folder / "fit.json").read_text())
        print(f"FAST: {folder.name}, round trip on validation chunks: {json.dumps(fit_info['check'])}", flush=True)
        codes_dir = None if a.fast_codes == "none" else Path(a.fast_codes or FC.default_dir(paths, folder, a.still_pad))
    text_recs = ImageTextRecords("train", root=it_root, d7_glob=a.d7_glob or None)
    print(f"image-text records: {len(text_recs)} (Bridge boxes checked by a second detector: {text_recs.bridge_verified}; "
          f"extra D7 shards: {len(text_recs.d7_files)})", flush=True)
    print(f"image-text mix {a.mix}: {json.dumps(mix_counts(text_recs, a.mix))}", flush=True)
    text_ds = TextSamples(text_recs, prompter, a.text_max_len, seed=a.seed, shuffle_turns=not a.overfit)
    if a.stage == "2a" and not a.steps:
        a.steps = max(1, math.ceil(a.passes * len(text_recs) / a.batch))
    a.steps = a.steps or 5000
    if a.overfit:
        text_pool = np.array(fixed_subset(len(text_recs), a.overfit, a.seed))
        text_inner = lambda start: ResumableOrder(text_pool, a.seed, start)
    elif MIXES[a.mix] == "records":
        text_inner = lambda start: ResumableOrder(np.arange(len(text_recs)), a.seed, start)
    else:
        w = mix_weights(text_recs, a.mix)
        text_inner = lambda start: ResumableWeighted(w, a.seed, start)
    text_steps_done = step // a.text_every
    tpos = text_steps_done * a.text_batch
    deal = lambda sampler, block: RK.Dealt(sampler, block, R.rank, R.world) if R.world > 1 else sampler
    text_loader = loader(text_ds, deal(Numbered(text_inner(tpos), tpos), a.text_micro_batch), a.text_micro_batch, workers, device)
    text_it = iter(text_loader)
    robot_it, train_frames, val_loader, norm, mean_raw, example_idx = None, None, None, None, None, set()
    swap = None
    video_val_loader = None
    if a.stage == "2b":
        train_frames = BridgeFrames("train", root=a.data_root, **frames_kw)
        val_frames = BridgeFrames("val", root=a.data_root, **frames_kw)
        norm = train_frames.norm
        mean_raw = np.array(json.load(open(paths.store_meta / "stats.json"))["action"]["mean"], np.float32)
        pool = np.arange(len(train_frames)) if not a.overfit else np.array(fixed_subset(len(train_frames), a.overfit, a.seed))
        if a.overfit and a.video:     # the overfitting check with video: fixed frames of cached episodes
            have = np.flatnonzero(np.isin(train_frames.ep, cache.episodes("train")))
            pool = have[np.array(fixed_subset(len(have), a.overfit, a.seed))]
        aug = ImageAug(seed=a.seed, scale=a.crop_scale, ratio=a.crop_ratio) if a.image_aug else None
        text_table = load_text_table(paths) if a.vit_head_text else None
        text_kw = dict(text=text_table, text_seed=a.seed)
        if a.vit_head_text:
            if text_table is None:
                print("WARNING: no instruction text embeddings (stage 0, P7: meta/text_siglip2_base.npy); the ViT head "
                      "gets its null vector for every frame", flush=True)
            else:
                eps_u, first = np.unique(train_frames.ep, return_index=True)
                row = np.array([train_frames.text_row.get(train_frames.episode_instruction[int(e)], -1) for e in eps_u])
                ok = (row >= 0) & (row < len(text_table))
                share = float(np.repeat(ok, np.diff(np.r_[first, len(train_frames.ep)])).mean())
                print(f"ViT head instruction: {len(text_table):,} cached text embeddings; {share:.2%} of the training "
                      f"frames have one (the rest get the null vector); text dropout {a.vit_text_dropout:g} in training",
                      flush=True)
        train_codes = FC.load_checked(codes_dir, train_frames, fast, "train", seed=a.seed) if codes_dir else None
        turns = train_frames.turns() if a.turn_share else None
        if a.turn_share:
            print(f"wrist turns above 45 degrees before the first grasp: {turns.mean():.1%} of the training frames, "
                  f"{len(np.unique(train_frames.ep[turns])):,} episodes; they get {a.turn_share:.0%} of the robot draws", flush=True)
        # Numbered: each draw carries its number, which seeds its crop and colour jitter, so a resumed
        # run sees the same pictures.
        reasoning = S4.Reasoning(a.reasoning, "train", a.seed, a.reason_done_last) if a.reasoning else None
        if a.reasoning:
            w = np.where(turns, a.turn_share / turns.mean(), (1 - a.turn_share) / (1 - turns.mean())) if a.turn_share else None
            have, writes, gate = reasoning.set_share(train_frames, a.reason_share, w)
            print(f"reasoning: {len(reasoning.by):,} labelled training episodes; label rows {dict(reasoning.stats)}; {have:.1%} of "
                  f"the {'drawn' if a.turn_share else 'training'} frames have labels ({writes:.1%} write text); {gate:.1%} of their draws pass, so "
                  f"{have * gate:.1%} of the robot draws carry them; text loss weight {a.reason_weight:g}", flush=True)
        bridge_order = lambda start: (TurnOrder(turns, a.turn_share, a.seed, start) if a.turn_share else
                                      ResumableOrder(pool, a.seed, start))
        robot_frames, robot_codes = train_frames, train_codes
        if a.practice_root:
            practice = S5.PracticeFrames(a.practice_root, norm, a.still_pad, train_frames.chunk_len, a.practice_rounds)
            robot_frames = S5.MixedFrames(train_frames, practice)
            robot_codes = S5.MixedCodes(train_codes, practice, fast) if train_codes is not None else None
            order = S5.MixOrder(bridge_order, practice, len(train_frames), a.practice_share, a.practice_demo_share, a.seed,
                                step * a.batch)
            print(f"practice: {practice.summary()}; {order.k}% of the robot draws, {order.demos:.0%} of those demonstrations; the "
                  "turn and reasoning shares are those of the Bridge draws", flush=True)
            out.mkdir(parents=True, exist_ok=True)
            (out / "PRIVATE").write_text(S5.PRIVATE_NOTE)
        else:
            order = bridge_order(step * a.batch)
        robot_loader = loader(RobotSamples(robot_frames, prompter, fast, latents=cache, codes=robot_codes, augment=aug,
                                           text_dropout=a.vit_text_dropout, reasoning=reasoning, **text_kw),
                              deal(Numbered(order, step * a.batch), a.micro_batch), a.micro_batch,
                              workers, device)
        print(f"robot frames: crop and colour jitter {'on' if aug else 'off'} in training, off in validation | FAST codes "
              f"{'precomputed' if train_codes is not None else 'encoded while loading'}", flush=True)
        robot_it = iter(robot_loader)
        val_idx = fixed_subset(len(val_frames), a.val_samples, a.seed + 2)
        example_idx = set(val_idx[:: max(1, len(val_idx) // max(1, a.examples))][: a.examples])
        val_codes = FC.load_checked(codes_dir, val_frames, fast, "val", seed=a.seed) if codes_dir else None
        val_loader = DataLoader(torch.utils.data.Subset(RobotSamples(val_frames, prompter, fast, codes=val_codes, **text_kw),
                                                        val_idx),
                                batch_size=a.val_batch, collate_fn=collate, num_workers=workers)
        if a.swap_check > 0:
            swap = SwapCheck(val_frames, val_idx, prompter, a.swap_check, a.seed)
            print(f"swap check: {swap.n} validation frames"
                  + (f"; no {' or '.join(swap.skipped)} swap (one value on more than half the frames)" if swap.skipped else ""),
                  flush=True)
        reason_val_loader = value_val_loader = None
        if a.reasoning:      # held-out keyframes, with the full text
            rv = S4.Reasoning(a.reasoning, "val", a.seed, a.reason_done_last)
            kf = rv.keyframes(val_frames)
            kf = kf[np.array(fixed_subset(len(kf), min(a.val_reason_samples, len(kf)), a.seed + 5))]
            reason_val_loader = DataLoader(torch.utils.data.Subset(RobotSamples(val_frames, prompter, fast, codes=val_codes,
                                                                                reasoning=rv), kf.tolist()),
                                           batch_size=a.val_batch // 2 or 1, collate_fn=collate, num_workers=workers)
        if a.value:
            soar = S4.SoarFrames(a.value_soar, "train", norm)
            vkw = dict(wrong=a.value_wrong_instruction, negatives=a.value_negatives)
            nb = a.value_batch or a.batch
            ns = max(4, 4 * round(nb * a.value_soar_share / 4))
            value_order = S4.ValueOrder(train_frames, soar, a.seed, nb, ns, step - a.branch_step, R.rank, R.world)
            value_it = iter(loader(S4.ValueSamples(train_frames, soar, prompter, aug, seed=a.seed, **vkw), value_order,
                                   (nb + ns) // R.world, min(workers, 2), device, S4.value_collate))
            soar_val = S4.SoarFrames(a.value_soar, "val", norm)
            vds = S4.ValueSamples(val_frames, soar_val, prompter, None, seed=a.seed + 6, **vkw)
            vkeys = list(itertools.islice(iter(S4.ValueOrder(val_frames, soar_val, a.seed + 6, 8, 24)), a.val_value_samples))
            value_val_loader = DataLoader(vds, batch_size=a.val_batch, sampler=vkeys, collate_fn=S4.value_collate,
                                          num_workers=workers)
            print(f"value: {nb} Bridge frames a step with the plain return, and {ns} SOAR frames on top ({ns / nb:.1%}) in pairs, "
                  f"half from {len(value_order.wins):,} frames of successes, half from {len(value_order.fails):,} of failures in "
                  f"{len(value_order.by_group)} match groups; from value step {value_order.step:,}", flush=True)
            out.mkdir(parents=True, exist_ok=True)
            if not R.rank:
                (out / "PRIVATE").write_text(S4.PRIVATE_NOTE)
        if with_video:      # the video checks: held-out frames of the cached validation episodes
            vval = BridgeFrames("val", root=a.data_root, latents=True, **frames_kw)
            vidx = fixed_subset(len(vval), min(a.val_video_samples, len(vval)), a.seed + 4)
            vval_codes = FC.load_checked(codes_dir, vval, fast, "val", seed=a.seed) if codes_dir else None
            video_val_loader = DataLoader(torch.utils.data.Subset(RobotSamples(vval, prompter, fast, latents=cache,
                                                                               codes=vval_codes), vidx),
                                          batch_size=a.val_batch, collate_fn=collate, num_workers=workers)
            cached = np.isin(train_frames.ep, cache.episodes("train"))
            print(f"video: {int(cached.sum()):,} of {len(train_frames):,} training frames ({cached.mean():.1%}) have "
                  f"cached latents; latent mean {vla.video.lat_mean.cpu().numpy().round(3).tolist()}, std "
                  f"{vla.video.lat_std.cpu().numpy().round(3).tolist()}; {len(vidx)} held-out frames for the video checks",
                  flush=True)
    heldout = ImageTextRecords("heldout", root=it_root, d7_glob=None)   # fixed for the whole run
    held_idx = fixed_subset(len(heldout), min(a.val_samples, len(heldout)), a.seed + 3)
    held_ds = TextSamples(heldout, prompter, a.text_max_len, shuffle_turns=False)
    held_batches = lambda: (collate([held_ds[i] for i in held_idx[s:s + a.val_batch]]) for s in range(0, len(held_idx), a.val_batch))

    # ---- run page
    run_dir = page_out / "runs" / a.run_id
    if step > 0:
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
        n_eps = len(np.unique(train_frames.ep))
        data_text = (f"the Bridge training split ({n_eps:,} episodes, {len(train_frames):,} frames), with image-text "
                     f"examples on {every}")
        losses = [{"key": "flow", "label": "Flow matching (action expert)"},
                  {"key": "fast", "label": "FAST action tokens (language model)"},
                  {"key": "text", "label": "Image-text answers (language model)"}]
        if a.vit_action_loss_weight > 0:
            losses.append({"key": "vit", "label": "Actions from the vision encoder alone (l1)"})
        title = f"Stage 2b: {lm_name} learns to act"
        highlight = ["vision", "projector", "lm", "fast", "expert"]
        if a.video:
            losses.append({"key": "video", "label": "Future video latents (action expert)"})
            if a.self_flow_weight > 0:
                losses.append({"key": "selfflow", "label": "Self-flow, 1 - cosine (action expert)"})
            title = f"Stage 2b with video: {lm_name} learns to act and to predict the next 2 seconds"
            highlight = highlight + ["video"]
        vit = (f" A small head on the vision encoder also predicts the action chunk (an l1 loss at weight "
               f"{a.vit_action_loss_weight:g}), as in π1, so the vision encoder learns from actions directly."
               if a.vit_action_loss_weight > 0 else "")
        notes = ("The joint run: robot actions and image-text train together from the first step. Knowledge insulation "
                 "keeps the action expert's gradient out of the language model, which learns about actions only from "
                 f"FAST action tokens. The vision encoder starts training at step {a.vision_freeze_steps}, the language "
                 f"model at step {a.freeze_steps}; then their learning rates rise. Image-text examples come in on {every} "
                 f"at a loss weight of {a.text_weight:g}.{vit} The learning-rate chart shows the language model's rate.")
        if a.video:
            notes += (" Video prediction (π1, section 3.3): in the same pass the action expert also predicts the Wan 2.1 "
                      "latents of the frames 1 and 2 seconds ahead, by flow matching, at a loss weight of "
                      f"{a.video_weight:g}. Video tokens see the action tokens, never the other way round, so the robot "
                      "runs without them. Everything else is the plain stage-2b run, step for step.")
        if a.reasoning:
            losses.append({"key": "reason", "label": "Reasoning text (language model)"})
            title = f"Stage 4: {lm_name} writes its reasoning before it acts" + (", with a value expert" if a.value else "")
            notes += (" On the Bridge frames we have labels for, the language model also writes a memory, what to do next "
                      f"and how to move, at a loss weight of {a.reason_weight:g}; the action expert reads that text.")
            highlight = highlight + ["subtask"]
        if a.value:
            notes += (" A value expert learns beside the policy to tell good attempts from bad ones. It changes no other "
                      "weight, and its numbers are not on this page.")
            highlight = highlight + ["value"]
        if branch:
            notes = (f"This run continues run {branch['run_id']} from step {branch['step']:,}, with its optimiser state and "
                     "data order. ") + notes
    if a.overfit:
        data_text = f"{a.overfit} fixed examples (an overfitting check)"
    log = RunLogger(page_out, a.run_id, a.steps, publish=not a.no_publish, publish_every_hours=a.publish_every_min / 60, info={
        "stage": 4 if a.reasoning else 3 if a.video else 2, "title": title,
        "stage_name": ("Saying what you are about to do" if a.reasoning else "Imagining the future" if a.video else
                       "The base model"),
        "model": f"{lm_name} with SigLIP 2" + (" and an action expert" if a.stage == "2b" else ""),
        "params": f"{counts['total'] / 1e9:.2f}B", "cards": R.world, "card": card_label(device), "batch_size": a.batch,
        "data": data_text, "starts_from": starts_from or "", "losses": losses, "architecture": "base",
        "highlight": highlight, "notes": notes, "lm_name": lm_name,
        "lm_params": f"about {counts['lm'] / 1e9 + counts['word_table'] / 1e9:.2f}B",
    })

    stop = {"why": None}
    stop_file = out / "STOP"          # the same request as a file (modal/app.py)
    if not R.rank:
        stop_file.unlink(missing_ok=True)

    def arm():      # again at every step: on the 2-GPU machine something replaced the handlers after the start
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, lambda s, f: stop.update(why=f"signal {s}"))
    arm()

    def checkpoint(at):
        R.same_weights(vla)
        if R.rank:
            return
        extra = dict(vgen=vgen.get_state()) if a.video else {}
        if teacher is not None:
            extra["ema"] = teacher.state_dict()
        if ema is not None:
            extra["eval_ema"] = ema.state_dict()
        if branch is not None:
            extra["branch"], extra["opt_names"] = branch, optimiser_names(vla, groups)
        if slow is not None:
            extra["value_slow"] = slow.state_dict()
        if a.merged_final:      # a short run on a disk others fill too: the new file stands beside the old one until it is whole
            size = 1.2 * sum(p.numel() for p in vla.parameters()) * 4 * 4       # weights, two moments, the evaluation EMA
            free = shutil.disk_usage(out).free
            if free - size < a.keep_free_gb * 1e9:
                print(f"NOT saved at step {at}: {free / 1e9:.0f} GB free on the disk, {size / 1e9:.0f} needed and {a.keep_free_gb:.0f} to be left", flush=True)
                return
        save_checkpoint(ckpt_path, dict(model=vla.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                                        torch_rng=torch.get_rng_state(), step=at, args=vars(a), params=counts,
                                        starts_from=starts_from, saved=datetime.now(timezone.utc).isoformat(), **extra))

    def run_validation(at):
        if R.rank:      # it waits for rank 0 at the next step
            return
        log.status(at, "evaluating", message=f"validating at step {at}")
        t0 = time.time()
        row = {}
        tv = validate_text(vla, held_batches(), device, amp)
        row["val"] = {"text": round(tv["text"], 5)}
        detail = dict(text_acc=round(tv["text_acc"], 4))
        if a.stage == "2b":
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
            if reason_val_loader is not None:
                rr = S4.validate_reasoning(vla, reason_val_loader, device, amp)
                row["val"]["reason"] = round(rr["reason"], 5)
                detail["reason_acc"] = round(rr["reason_acc"], 4)
                print(f"[val {at}] reasoning text: loss {rr['reason']:.4f}, token accuracy {rr['reason_acc']:.3f}", flush=True)
            if value_val_loader is not None:
                vr = S4.validate_value(vla, value_val_loader, device, amp)
                value_log(at, val={k: round(v, 5) for k, v in vr.items()})
                print(f"[val {at}] value {vr['value']:.4f} | SOAR success against failure, AUROC: V {vr['v_auroc']:.3f}, Q "
                      f"{vr['q_auroc']:.3f} | Q prefers the recorded chunk by {vr['q_gap']:.4f}", flush=True)
            if video_val_loader is not None:
                rv = validate_video(vla, video_val_loader, device, amp)
                row["val"]["video"] = round(rv["video"], 5)
                detail.update({k: round(v, 5) for k, v in rv.items() if k != "video"})
                print(f"[val {at}] video {rv['video']:.4f} | with clean actions {rv['video_clean_actions']:.4f}, with "
                      f"pure-noise actions {rv['video_noise_actions']:.4f} | one-step future MSE {rv['x0_mse']:.4f} against "
                      f"copying the current frame {rv['copy_current_mse']:.4f} ({rv['frames']} frames)", flush=True)
        n_val = getattr(run_validation, "n", 0)
        run_validation.n = n_val + 1
        if a.gate_every and n_val % a.gate_every == 0 and not a.overfit:
            gr = G.run_gate(vla, prompter, it_root, device, amp, a.gate_vqa, a.gate_box, shuffled=False,
                            batch=a.val_batch // 2 or 1)
            row["gate"] = G.gate_metrics(gr)
            detail["gate_seconds"] = gr["seconds"]
        print(f"[val {at}] held-out answers: loss {tv['text']:.4f}, token accuracy {tv['text_acc']:.3f}"
              + (f" | gate check: {row['gate']}" if "gate" in row else "") + f" | {time.time() - t0:.0f} s", flush=True)
        log.log(at, val_detail=detail, **row)
        return row

    baseline_json = out / "gate-baseline.json"

    def value_log(at, **row):
        """The value expert's numbers stay in the run's own folder, off the run page (stage4.py)."""
        if R.rank:
            return
        with open(out / "value-metrics.jsonl", "a") as f:
            f.write(json.dumps(dict(step=at, **row)) + "\n")

    def gate_baseline(at):
        """2a: the gate's scores on the projector-only model (LM and vision encoder as loaded), on
        the same held-out questions the final gate uses, and its weights (baseline.pt), so that the
        comparison can be made again later with gate.py --as-baseline."""
        log.status(at, "evaluating", message=f"scoring the projector-only baseline at step {at}")
        save_checkpoint(out / "baseline.pt", dict(model=vla.state_dict(), step=at, args=vars(a), params=counts,
                                                  starts_from=starts_from))
        gr = G.run_gate(vla, prompter, it_root, device, amp, 0, 0, shuffled=True, batch=a.val_batch // 2 or 1)
        gr.update(ckpt_step=at, lm=a.lm, stage=a.stage, what="projector-only baseline")
        baseline_json.write_text(json.dumps(gr, indent=1) + "\n")
        log.log(at, gate_baseline=G.gate_metrics(gr))
        print(f"[baseline {at}] {G.summary(gr)} | wrote {baseline_json}", flush=True)

    def keep_weights(at):
        """Weights only (with the evaluation EMA), as in final.pt, for sim_server.py: latest.pt is overwritten."""
        if R.rank:
            return
        path = out / f"weights-step{at:06d}.pt"
        save_checkpoint(path, dict(model=vla.state_dict(), step=at, args=vars(a), params=counts, starts_from=starts_from,
                                   **(dict(ema=ema.shadow, ema_info=ema.info()) if ema is not None else {})))
        print(f"kept the weights of step {at} in {path}", flush=True)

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
    if a.stage == "2b":
        print(f"2b: clip {a.clip:g} ({'backbone and action expert apart' if a.clip_mode == 'split' else 'one for all'}) | "
              + (f"evaluation EMA {a.eval_ema:g} every {a.eval_ema_every} step(s) on the "
                 f"{'CPU' if a.eval_ema_device == 'cpu' else 'model device'}" if ema else "no evaluation EMA")
              + f" | ViT head {'reads the instruction' if a.vit_head_text else 'sees the image only'} | crop area "
              f"{a.crop_scale[0]:g}-{a.crop_scale[1]:g}, ratio {a.crop_ratio[0]:g}-{a.crop_ratio[1]:g} | vision gradient "
              f"check {'every ' + str(a.grad_diag_every) + ' steps' if a.grad_diag_every else 'off'}", flush=True)
        if R.world > 1:
            print(f"{R.world} GPUs: each takes {a.batch // a.micro_batch // R.world} of the {a.batch // a.micro_batch} robot "
                  f"micro-batches; the batch, the data order and the noise stay those of one", flush=True)
    print("parameters: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)
    if a.no_video_data:
        print("video: the parts are there but do not train: no latents, no teacher, no video loss", flush=True)
    elif a.video:
        print(f"video: weight {a.video_weight:g}, self-flow {a.self_flow_weight:g} (student layer {vla.video.student_layer}, "
              f"teacher layer {vla.video.teacher_layer}, EMA {a.ema_decay}), schedule shift {a.video_shift:g}, second-time "
              f"share {a.video_mask_ratio:g}, clean current frame {'on' if not a.no_video_context else 'off'}, adaptive norm "
              f"on actions {'on' if a.action_adarms else 'off'}, expert recomputed {'yes' if vla.expert.checkpoint else 'no'}",
              flush=True)

    if branch:
        at = lambda f: int(round(a.steps * (1 - (a.decay_frac or 0) * f)))
        for s in sorted({step, a.branch_step + a.value_warmup // 2, a.branch_step + a.value_warmup, at(1), at(0.5), a.steps - 1}):
            print(f"[lr] step {s:6d} | " + " | ".join(f"{g} {sched.lr(g, s):.3e}" for g in groups), flush=True)
        firsts = list(itertools.islice(iter(ResumableOrder(pool, a.seed, step * a.batch)), 4))
        print(f"[data] robot draw {step * a.batch:,}: frames {firsts} ... | image-text draw {tpos:,}", flush=True)

    # ---- training
    last_ckpt, t_log = time.time(), time.time()
    agg = dict(n=0, samples=0, gnorm=0.0)
    sums = {k: 0.0 for k in ("flow", "fast", "vit", "text", "n_text_steps", "fast_tok", "fast_ok", "text_tok", "text_ok",
                             "dropped", "robot", "video", "selfflow", "with_video", "reason", "reason_tok", "reason_ok",
                             "n_reason_steps", "value", "value_neg", "value_gap", "value_td", "value_gnorm")}
    NBINS = 4
    sum_s, parts = 0.0, {}

    def lap(name, start=[0.0]):       # the parts of one step per log line, timed; --gpus above 1 only
        if R.world > 1 and device == "cuda" and (step + 1) % a.log_every == 0:
            torch.cuda.synchronize()
            now = time.time()
            if name:
                parts[name] = now - start[0]
            start[0] = now
    waited = [0.0, 0.0]               # seconds waiting for data (robot and image-text; value), --value or --gpus only
    vbins = np.zeros((2, NBINS))      # the video loss by action noise level: sums, token counts
    status = "done"
    first = {}
    if a.stage == "2a" and step > a.freeze_steps and not baseline_json.exists() and not a.no_baseline and not a.overfit:
        print(f"warning: no {baseline_json.name}; make it with gate.py --as-baseline on a projector-only checkpoint, "
              "or the final gate cannot compare", flush=True)
    try:
        if step == 0 and not a.overfit and a.val_every:
            run_validation(0)
            log.publish()
        while step < a.steps:
            if (a.stage == "2a" and step == a.freeze_steps and not a.no_baseline and not a.overfit
                    and not baseline_json.exists()):
                gate_baseline(step)
                t_log = time.time()
            vision_on = set_trainable(vla, groups, table, sched, step)
            for g in opt.param_groups:
                g["lr"] = sched.lr(g["name"], step)
            opt.zero_grad(set_to_none=True)
            text_step = (step + 1) % a.text_every == 0
            losses_now = {}
            lap("")
            if a.stage == "2b":
                t_w = time.time()
                rb = take(robot_it, a.batch // a.micro_batch // R.world)
                waited[0] += time.time() - t_w
                n_reason = 0
                if a.reasoning:      # the long texts share a micro-batch
                    rb = S4.regroup_robot(rb, a.micro_batch, prompter.pad_id)
                    slots, rb = len(rb), [b for b in rb if b is not None]
                    n_reason, r_sum = R.sum(count(rb, "reason_tgt", lambda t: t >= 0))[0], 0.0
                n_fast, n_flow = R.sum(count(rb, "fast_tgt", lambda t: t >= 0), count(rb, "action_mask", lambda t: t.float()))
                f_sum = fl_sum = v_sum = vid_sum = sf_sum = 0.0
                use_vit = a.vit_action_loss_weight > 0
                n_cached = [int(count([b], "has_video", lambda t: t.float())) if with_video else 0 for b in rb]
                more = [0] * ((slots if a.reasoning else len(rb)) - len(rb))
                sizes = R.gather([len(b["ids"]) for b in rb] + more)          # the micro-batches of every rank
                cached = R.gather(n_cached + more)
                n_vid = float(sum(map(sum, cached))) * V.N_PER_FRAME * len(V.VIDEO_OFFSETS)
                for k, b in enumerate(rb):
                    for r in range(R.rank if R.world > 1 else 0):       # the noise of the micro-batches before this one
                        RK.skip_noise(sizes[r][k], cached[r][k], gen, vgen if with_video else None)
                    b = to_device(b, device)
                    with amp:
                        o = vla.robot_loss(b, gen, train_vision=vision_on, vit=use_vit, video_gen=vgen if with_video else None,
                                           teacher=teacher, vit_text=a.vit_head_text)
                        loss = (o["fast_sum"] / max(n_fast, 1) + o["flow_sum"] / max(n_flow, 1)
                                + a.vit_action_loss_weight * o["vit_sum"] / max(n_flow, 1))
                        if n_reason:
                            loss = loss + a.reason_weight * o["reason_sum"] / n_reason
                            r_sum += o["reason_sum"].item()
                            sums["reason_ok"] += o["reason_correct"]
                        if "video_sum" in o:
                            vterm = o["video_sum"] + (a.self_flow_weight * o["selfflow_sum"] if "selfflow_sum" in o else 0)
                            loss = loss + a.video_weight * vterm / max(n_vid, 1)
                            vid_sum += o["video_sum"].item()
                            sf_sum += o["selfflow_sum"].item() if "selfflow_sum" in o else 0.0
                            vbins[0] += o["video_bin_sum"].cpu().numpy()
                            vbins[1] += o["video_bin_n"].cpu().numpy()
                    loss.backward()
                    f_sum += o["fast_sum"].item()
                    fl_sum += o["flow_sum"].item()
                    v_sum += o["vit_sum"].item()
                    sums["fast_ok"] += o["fast_correct"]
                    sums["dropped"] += int(b["fast_dropped"].sum())
                    for r in range(R.rank + 1, R.world):                # and of those after it, before this rank's next
                        RK.skip_noise(sizes[r][k], cached[r][k], gen, vgen if with_video else None)
                for k in range(len(rb), len(sizes[0])):       # a rank without a long micro-batch: the others' noise
                    for r in range(R.world):
                        RK.skip_noise(sizes[r][k], cached[r][k], gen, vgen if with_video else None)
                f_sum, fl_sum, v_sum, vid_sum, sf_sum = R.sum(f_sum, fl_sum, v_sum, vid_sum, sf_sum)
                losses_now.update(fast=f_sum / max(n_fast, 1), flow=fl_sum / max(n_flow, 1))
                if use_vit:
                    losses_now["vit"] = v_sum / max(n_flow, 1)
                if n_reason:
                    losses_now["reason"] = R.sum(r_sum)[0] / n_reason
                    sums["reason_tok"] += n_reason
                    sums["n_reason_steps"] += 1
                if with_video and n_vid:
                    losses_now["video"] = vid_sum / n_vid
                    if teacher is not None:
                        losses_now["selfflow"] = sf_sum / n_vid
                if a.video:
                    sums["with_video"] += n_vid / (V.N_PER_FRAME * len(V.VIDEO_OFFSETS))
                sums["fast_tok"] += n_fast
                sums["robot"] += a.batch
                agg["samples"] += a.batch
                lap("robot")
            if text_step:
                t_w = time.time()
                tb = take(text_it, a.text_batch // a.text_micro_batch // R.world)
                waited[0] += time.time() - t_w
                if not a.no_length_groups:
                    tb = regroup_by_length(tb, a.text_micro_batch, prompter.pad_id)
                n_text = R.sum(count(tb, "text_tgt", lambda t: t >= 0))[0]
                t_sum = 0.0
                for b in tb:
                    b = to_device(b, device)
                    with amp:
                        o = vla.text_loss(b, train_vision=vision_on)
                        loss = a.text_weight * o["text_sum"] / max(n_text, 1)
                    loss.backward()
                    t_sum += o["text_sum"].item()
                    sums["text_ok"] += o["text_correct"]
                losses_now["text"] = R.sum(t_sum)[0] / max(n_text, 1)
                sums["text_tok"] += n_text
                sums["n_text_steps"] += 1
                agg["samples"] += a.text_batch
                lap("image-text")
            if a.value:      # the value expert's own batch; no other weight gets a gradient from it
                t_w = time.time()
                b = next(value_it)
                waited[1] += time.time() - t_w
                b = to_device(b, device)
                with amp:
                    o = S4.value_loss(vla, b, slow)
                n_value = nb + ns
                (a.value_weight * o["value_sum"] / n_value).backward()
                losses_now["value"] = R.sum(o["value_sum"].item())[0] / n_value
                sums["value_neg"] += o["neg_n"]
                sums["value_gap"] += o["neg_gap"]
                sums["value_td"] += o["td_n"] / n_value
                lap("value")
            if R.world > 1:
                if device == "cuda" and (step + 1) % a.log_every == 0:      # one step per log line, timed: compute, then the sum
                    torch.cuda.synchronize()
                    t_w = time.time()
                R.add_gradients([p for ps in groups.values() for p in ps if p.requires_grad])
                if device == "cuda" and (step + 1) % a.log_every == 0:
                    torch.cuda.synchronize()
                    sum_s = time.time() - t_w
            if a.value:
                sums["value_gnorm"] += float(torch.nn.utils.clip_grad_norm_(vla.value.parameters(), a.value_clip))
            trainable = [p for ps in groups.values() for p in ps if p.requires_grad and id(p) not in value_params]
            if a.video:      # the video parts' share of the gradient, before the clip (one clip for all losses)
                vg = [p.grad for p in vla.video.parameters() if p.grad is not None]
                agg["gnorm_video"] = agg.get("gnorm_video", 0.0) + (float(torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(g) for g in vg]))) if vg else 0.0)
            diag = None
            if a.stage == "2b" and a.grad_diag_every and step % a.grad_diag_every == 0 and vision_on:
                diag = vision_grad_diag(vla, rb[0], tb[0] if text_step else None, gen, a, device, amp)
            gnorm, gn_back, gn_exp = clip_grads(trainable, expert, a.clip, a.clip_mode)
            if gn_exp is not None:
                agg["gnorm_backbone"] = agg.get("gnorm_backbone", 0.0) + float(gn_back)
                agg["gnorm_expert"] = agg.get("gnorm_expert", 0.0) + float(gn_exp)
            if decayed:
                decay_weights(decayed, {g["name"]: g["lr"] for g in opt.param_groups}, a.weight_decay)
            opt.step()
            if teacher is not None:      # an EMA with a warm-up, so the teacher follows a short run too
                teacher.update(vla, min(a.ema_decay, (1 + step) / (10 + step)))
            if slow is not None:
                k = step - a.branch_step
                slow.update(vla.value, min(a.value_ema, (1 + k) / (10 + k)))
            if ema is not None:
                ema.update(vla, step)
            step += 1
            if diag is not None:
                print(f"[grad {step}] gradient reaching the vision encoder ({a.grad_diag_samples} examples per loss): "
                      + " | ".join(f"{k} {v:.3e}" for k, v in diag.items() if k != "seconds") + f" | {diag['seconds']:.2f} s",
                      flush=True)
                log.log(step, grad_vision=diag)
            for k, v in losses_now.items():
                sums[k] += v
                first.setdefault(k, v)
            agg["gnorm"] += float(gnorm)
            agg["n"] += 1
            if step % a.log_every == 0 or step == a.steps:
                dt = time.time() - t_log
                if R.world > 1:      # these were counted rank by rank
                    own = ("fast_ok", "dropped", "reason_ok", "text_ok", "value_neg", "value_gap", "value_td")
                    tot = R.sum(*(sums[k] for k in own), *vbins.ravel())
                    sums.update(zip(own, tot))
                    vbins = np.array(tot[len(own):]).reshape(vbins.shape)
                loss_row = {}
                if a.stage == "2b":
                    loss_row.update(flow=round(sums["flow"] / agg["n"], 5), fast=round(sums["fast"] / agg["n"], 5))
                    if a.vit_action_loss_weight > 0:
                        loss_row["vit"] = round(sums["vit"] / agg["n"], 5)
                    if a.video and vbins[1].sum():
                        loss_row["video"] = round(float(vbins[0].sum() / vbins[1].sum()), 5)
                        if teacher is not None:
                            loss_row["selfflow"] = round(sums["selfflow"] / agg["n"], 5)
                if sums["n_reason_steps"]:
                    loss_row["reason"] = round(sums["reason"] / sums["n_reason_steps"], 5)
                if sums["n_text_steps"]:
                    loss_row["text"] = round(sums["text"] / sums["n_text_steps"], 5)
                lrs = {g["name"]: g["lr"] for g in opt.param_groups}
                extra = dict(lrs=lrs, grad_norm=round(agg["gnorm"] / agg["n"], 4), samples_per_s=round(agg["samples"] / dt, 1))
                if sums["fast_tok"]:
                    extra.update(fast_acc=round(sums["fast_ok"] / sums["fast_tok"], 4),
                                 fast_dropped=round(sums["dropped"] / max(sums["robot"], 1), 4))
                if sums["text_tok"]:
                    extra["text_acc"] = round(sums["text_ok"] / sums["text_tok"], 4)
                if sums["reason_tok"]:
                    extra["reason_acc"] = round(sums["reason_ok"] / sums["reason_tok"], 4)
                value_text = ""
                if a.value:
                    vnow = dict(value=round(sums["value"] / agg["n"], 5), q_gap=round(sums["value_gap"] / max(sums["value_neg"], 1), 5),
                                td_share=round(sums["value_td"] / agg["n"], 4), grad_norm=round(sums["value_gnorm"] / agg["n"], 4),
                                lr=lrs["value"])
                    value_log(step, train=vnow)
                    value_text = (f" | value {vnow['value']:.4f} (Q gap {vnow['q_gap']:.4f}, TD share {vnow['td_share']:.2f}, grad "
                                  f"norm {vnow['grad_norm']:.3f}, lr {lrs['value']:.2e})")
                if "gnorm_expert" in agg:
                    extra.update(grad_norm_backbone=round(agg["gnorm_backbone"] / agg["n"], 4),
                                 grad_norm_expert=round(agg["gnorm_expert"] / agg["n"], 4))
                if ema is not None:
                    extra["ema_seconds"] = round(ema.seconds, 3)
                    ema.seconds = 0.0
                if a.video:
                    extra["grad_norm_video_parts"] = round(agg.get("gnorm_video", 0.0) / agg["n"], 4)
                    extra["video_share"] = round(sums["with_video"] / max(sums["robot"], 1), 4)
                    # the video loss by the action noise level tau_a, in bins 0-0.25, ..., 0.75-1 (None: no sample)
                    extra["video_by_action_noise"] = [round(float(s_ / n_), 5) if n_ else None for s_, n_ in zip(*vbins)]
                    vbins[:] = 0
                if device == "cuda":
                    extra["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                print(f"step {step:6d} | " + " | ".join(f"{k} {v:.4f}" for k, v in loss_row.items())
                      + f" | grad norm {extra['grad_norm']:.3f}"
                      + (f" (backbone {extra['grad_norm_backbone']:.3f}, expert {extra['grad_norm_expert']:.3f})"
                         if "grad_norm_expert" in extra else "") + f" | lr lm {lrs['lm']:.2e} vision {lrs['vision']:.2e} new "
                      f"{lrs['new']:.2e} | {extra['samples_per_s']:.1f} samples/s"
                      + (f" | FAST acc {extra['fast_acc']:.3f}, dropped {extra['fast_dropped']:.3f}" if "fast_acc" in extra else "")
                      + (f" | video by action noise {extra['video_by_action_noise']}" if "video_by_action_noise" in extra else "")
                      + (f" | reasoning acc {extra['reason_acc']:.3f}" if "reason_acc" in extra else "") + value_text
                      + (f" | waiting for data {waited[0] / dt:.0%}, for value data {waited[1] / dt:.0%}" if a.value or R.world > 1 else "")
                      + (f" | adding gradients {sum_s:.2f} s of {dt / agg['n']:.2f} s a step (" + ", ".join(f"{k} {v:.2f}" for k, v in parts.items())
                         + ")" if sum_s else "")
                      + (f" | peak {extra['peak_gib']} GiB" if "peak_gib" in extra else ""), flush=True)
                waited = [0.0, 0.0]
                log.log(step, loss=loss_row, lr=lrs["lm"], **extra)
                t_log = time.time()
                agg = dict(n=0, samples=0, gnorm=0.0)
                sums = {k: 0.0 for k in sums}
            if not a.overfit and a.val_every and (step % a.val_every == 0 or step == a.steps):
                run_validation(step)
                t_log = time.time()
            if step in a.keep_weights_at and step < a.steps:
                keep_weights(step)
                t_log = time.time()
            if R.agree("due" if time.time() - last_ckpt > a.ckpt_every_min * 60 and not R.rank else None):
                checkpoint(step)
                last_ckpt = time.time()
            if a.max_hours and time.time() - t_start > a.max_hours * 3600:
                stop["why"] = "time budget"
            if a.stop_at and a.stop_at <= step < a.steps:
                stop["why"] = f"--stop-at {a.stop_at}"
            arm()
            if not R.rank and not stop["why"] and stop_file.exists():
                stop["why"] = "the STOP file"
            why = R.agree(stop["why"])      # a signal that arrives while the ranks agree counts at the next step
            if why:
                stop["why"] = why
                break

        if stop["why"] or not a.merged_final:
            checkpoint(step)
        R.close()
        if R.rank:
            return
        if stop["why"]:
            print(f"stopping at step {step} ({stop['why']}); run the same command to resume", flush=True)
            stop_file.unlink(missing_ok=True)
            log.status(step, "training", message=f"paused at step {step}; resumes in the next job")
            log.publish(force=True, wait=True)
            return
        final = out / "final.pt"
        # With --eval-ema, final.pt also holds the EMA weights ("ema": parameter name -> float32
        # tensor, every parameter but the word table); sim_server.py --ema evaluates them.
        ema_extra = dict(ema=ema.shadow, ema_info=ema.info()) if ema is not None else {}
        weights = vla.state_dict()
        if a.merged_final and ema is not None:      # the same tensors twice in the dict, once in the file
            weights = {k: ema.shadow.get(k, v) for k, v in weights.items()}
        save_checkpoint(final, dict(model=weights, step=step, args=vars(a), params=counts, starts_from=starts_from, **ema_extra))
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
    except BaseException:
        status = "failed"
        raise
    finally:
        if status == "failed" or not stop["why"]:
            log.close(status, message="stopped by an error; see the job log" if status == "failed" else None)


if __name__ == "__main__":
    main()
