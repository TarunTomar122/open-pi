# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch==2.14.1",
#   "torchvision==0.29.1",
#   "transformers==4.57.6",
#   "bitsandbytes==0.51.0",
#   "pillow",
#   "numpy",
# ]
#
# # On Linux, take torch from the PyTorch CUDA 12.6 index. The plain PyPI wheels of this torch
# # version are built for CUDA 13, which needs a newer NVIDIA driver than many shared machines
# # have. On a Mac the plain PyPI wheel (CPU only) is used. torchvision is needed because the
# # image processors in transformers 4.57 will not load without it. bitsandbytes 0.51.0 asks for
# # torch >= 2.6 and < 3, and its Linux wheel carries a CUDA 12.6 library (checked by listing it).
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Stage 0 pilot: does the stage-2 model fit and how fast does it train?

THE ACTION NETWORK IN THIS FILE IS A STAND-IN FOR MEASURING COST. IT IS NOT THE FINAL DESIGN.
It has the planned size and shape (28 layers, width 1,024, 16 heads, one layer per brain layer),
so its memory and time should be close to the real one. Each layer has its own projection from
the brain's width 2,048 to 1,024 and a SwiGLU MLP with a hidden size of 3,072 (three times the
width). That gives 442.6M parameters in all, of which 58.7M are the projections; the plan says
about 0.45B. Its details (how it reads the brain, how time is given, the loss weights) will
change in stage 2.

Two designs can be measured.
  --design base (the default). The brain is Qwen3-1.7B-Base, a language model that reads only
    text. The eyes are a ready-made SigLIP 2 image encoder (--eyes large, the default, or --eyes
    so400m). A new projector, shaped like Qwen3-VL's merger, joins each 2 x 2 group of
    neighbouring patch features into one vector, so the 16 x 16 grid of 256 patch features
    becomes 64 vectors of 4 x the eyes' width. It applies a LayerNorm over the eyes' width to
    each patch feature before the merge, then Linear(4w -> 4w), GELU, Linear(4w -> 2,048). With
    the large eyes (w = 1,024) that is 25,174,016 parameters. The 64 tokens take the place of 64
    placeholder tokens in the prompt. The eyes train from the first step at a lower learning
    rate (--eyes-lr-mult, 0.1 by default).
  --design vl2b. The earlier design: the brain is Qwen3-VL-2B, whose own image encoder and
    merger play the part of eyes and projector. Kept so that its numbers can be compared.
In both, the hands are the stand-in above, and the brain learns from its own next-token loss on
30 action tokens. With knowledge insulation the hands read the brain through a stop-gradient,
so the only path from the losses to the eyes is the brain's own loss, back through the brain.

Settings for --design base:
  A. brain weights frozen; eyes, projector and hands train. The brain's loss still runs back
     through the frozen brain to reach the projector and the eyes;
  B. everything trains, with knowledge insulation;
  C. as B, with gradient checkpointing in the brain and the eyes;
  D. as B, with an 8-bit AdamW from bitsandbytes for the brain's parameters only;
  E. inference only: batch 1, one pass of eyes and brain, then 10 flow steps of the hands.
Settings for --design vl2b (unchanged from the first version of this script):
  A. brain and its image encoder frozen (no gradient at all), hands train;
  B. everything trains, with knowledge insulation;  C. as B, with gradient checkpointing;
  D. as B, but the image encoder is frozen;  E. inference only, as above.
Training uses fp32 weights, bf16 autocast and AdamW. No dataset is needed: the data are random
tensors of the right shapes. Every (setting, batch size) runs in a fresh Python process, so that
the peak memory of one run is not affected by the runs before it. An out-of-memory error is
recorded as a result, and larger batches of that setting are then skipped.

Several cards. With --gpus N, settings B and C run on N cards of one machine with PyTorch FSDP
(`fully_shard`, full sharding of weights, gradients and optimizer state). The script starts
torchrun itself. The batch size is then per card, and samples per second are for all cards.
The PyTorch 2.14 documentation (https://docs.pytorch.org/docs/2.14/distributed.fsdp.fully_shard.html)
tells users of the older FullyShardedDataParallel to move to `fully_shard`, and says the
optimizer must be built after sharding, from the sharded parameters. That is what is done here.

The device is whatever torch.cuda sees as device 0, so a slice of a larger GPU (NVIDIA MIG)
works like a whole card. Nothing reads the card's total memory to decide anything; each record
stores the device name, its total and free memory as torch sees them, and whether it is a slice.

Run from the repo root, for example:
  uv run stages/00-set-the-table/pilot.py                          # base design, large eyes, A to E
  uv run stages/00-set-the-table/pilot.py --eyes so400m
  uv run stages/00-set-the-table/pilot.py --only B,C --gpus 4
  uv run stages/00-set-the-table/pilot.py --only E --precisions fp16
  uv run stages/00-set-the-table/pilot.py --design vl2b            # the earlier design
  uv run stages/00-set-the-table/pilot.py --tiny                   # small random model, CPU is fine

What was checked for --design base (fetched on 20 December 2026):
  * https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/main/config.json : class Qwen3ForCausalLM,
    28 layers, width 2,048, 16 attention heads with 8 key-value heads, head size 128, MLP 6,144,
    vocabulary 151,936, tied input and output embeddings. Built with transformers 4.57.6 the
    model has 1,720,574,976 parameters (the shared table counted once), the same as Qwen3-1.7B
    and as the language part of Qwen3-VL-2B.
  * The Qwen3-1.7B-Base tokenizer has <|vision_start|> (151652), <|image_pad|> (151655) and
    <|vision_end|> (151653). The base model has no chat format, so the prompt is the layout of
    docs/architecture.md, section 1.3, without the state token:
    "<|vision_start|>" + 64 x "<|image_pad|>" + "<|vision_end|>Task: " + task sentence + "\n".
    The prompt is 86 tokens: 64 image tokens, the 2 markers, and 20 for "Task: ...\n" (17 of
    them the task sentence). With 30 target tokens the brain reads 116 tokens. (Run with
    transformers 4.57.6.) A text-only model has never seen these three tokens; here they only
    mark places.
  * The SigLIP 2 list (https://huggingface.co/models?search=google/siglip2) has 256-pixel
    versions of both encoders:
      https://huggingface.co/google/siglip2-large-patch16-256   (the ViT-L/16 one)
      https://huggingface.co/google/siglip2-so400m-patch16-256  (the so400m one)
    So frames are used at their own 256 x 256 size: no resizing and no interpolated position
    table. Their config.json says model_type "siglip" (the Siglip2 classes in transformers are
    for the NaFlex versions only), so the image tower is SiglipVisionModel with
    SiglipVisionConfig. image_size is 256; the patch size is not written in config.json, so the
    class default of 16 applies, and the position table in the weights has 256 rows (16 x 16),
    which agrees. One 256 x 256 frame gives a 16 x 16 grid of 256 patch features in both
    encoders, and the projector's 2 x 2 merge makes them 64 image tokens. (The projector checks
    that the grid side is even and refuses to build otherwise.)
      large:  24 layers, width 1,024, MLP 4,096, 16 heads; 303,361,024 parameters.
              Projector: merged width 4,096; 25,174,016 parameters.
      so400m: 27 layers, width 1,152, MLP 4,304, 16 heads; 412,649,712 parameters.
              Projector: merged width 4,608, same rule; 30,679,808 parameters.
    Both counts leave out the pooling head (about 12.6M and 15.2M), which is not used here, and
    they match the "vision_model." tensors listed in the header of each model.safetensors
    (read without downloading the weights). Each file holds both the image and the text tower
    in fp32, 3.5 GB and 4.5 GB, and is downloaded in full; only the image tower is loaded, so
    loading warns about the unused text and head weights.
  * preprocessor_config.json of both: SiglipImageProcessor, resize to 256 x 256, scale to 0..1,
    then mean 0.5 and standard deviation 0.5, so pixel values lie between -1 and 1 (checked by
    running it on a 256 x 256 frame: output shape 1 x 3 x 256 x 256).
  * Per-layer hidden states: calling the inner model with output_hidden_states=True returns 29
    tensors, the embeddings and then the output of each of the 28 layers; with transformers
    4.57.6 the last one is the output after the final norm. Hands layer i reads entry i + 1.
What was checked for --design vl2b (fetched on 20 December 2026):
  * https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct (model card) loads the model with
    `Qwen3VLForConditionalGeneration` and `AutoProcessor`; support arrived in transformers 4.57.0.
  * https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json : 28 language
    layers, width 2,048, 16 attention heads with 8 key-value heads, vocabulary 151,936, tied
    embeddings. Image encoder: 24 layers, width 1,024, patch 16, 2x2 patch merge, output width
    2,048. 2,127,532,032 parameters in all: language part 1,720,574,976, image encoder
    306,242,560, merger and deepstack mergers (counted here as its projector) 100,714,496.
  * https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/preprocessor_config.json : one
    image token covers 32 x 32 pixels, so a 256 x 256 frame gives 64 image tokens. The script
    pins the pixel limits to 256 x 256 and checks the count when it runs.
Checked on a CPU: the smoke test (--tiny) runs settings A to E, and setting E runs at full size
with --random-weights (real configs, tokenizer and image processor; 2,491,729,927 parameters with
the large eyes, prompt of 86 tokens with 64 image tokens). A test that replaces the projector's
norm and layers with identities confirmed that each of the 64 tokens holds one 2 x 2 block of
neighbouring patches.
Not verified here: that the real weights load cleanly (the full files were not downloaded on
the machine where this was written), any speed or memory number on a GPU or a GPU slice, the
8-bit optimizer and FSDP on a GPU, and whether flash-attention would change the results (this
script uses PyTorch's built-in attention).
"""
import argparse, contextlib, json, math, os, platform, resource, signal, subprocess, sys, tempfile, time, traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BRAINS = {"base": "Qwen/Qwen3-1.7B-Base", "vl2b": "Qwen/Qwen3-VL-2B-Instruct"}
EYES = {"large": "google/siglip2-large-patch16-256", "so400m": "google/siglip2-so400m-patch16-256"}
IMAGE_PAD, VISION_START, VISION_END = "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"
TINY_IMAGE, TINY_VIDEO, TINY_START, TINY_END = 2001, 2002, 2003, 2004  # token ids of the tiny models
IMAGE_SIDE = 256          # frames are used at their own 256 pixels
MERGE = 2                 # the projector joins each MERGE x MERGE group of patch features
ACTION_DIM, CHUNK = 7, 8  # 8 future moves of 7 numbers each
STATE_DIM = 7
N_TARGET = 30             # text-like action tokens the brain predicts itself
FLOW_STEPS = 10           # flow steps at inference time
TASK = "put the small green spoon into the metal pot on the left side of the wooden table"  # 16 words
SAMPLES_FOR_RUN = 1_280_000  # 5,000 steps at a batch of 256
# With 64 image tokens the base design's sequence (about 115 tokens with the targets) is close
# to vl2b's (about 120), so its batches go as high; the first out-of-memory stops a setting.
DEFAULT_BATCHES = {"base": "4,8,16,32,64,128", "vl2b": "8,16,32,64"}
TINY_BATCHES = "2,4"  # the CPU is slow at bf16 gradients, so the smoke test stays small

_S = dict(checkpointing=False, insulate=True, brain_8bit=False)
SETTINGS = {
    "base": {
        "A": dict(_S, train_brain=False, train_eyes=True, train_projector=True),
        "B": dict(_S, train_brain=True, train_eyes=True, train_projector=True),
        "C": dict(_S, train_brain=True, train_eyes=True, train_projector=True, checkpointing=True),
        "D": dict(_S, train_brain=True, train_eyes=True, train_projector=True, brain_8bit=True),
    },
    # In vl2b the merger is part of the image encoder and trains when the encoder trains.
    "vl2b": {
        "A": dict(_S, train_brain=False, train_eyes=False, train_projector=False),
        "B": dict(_S, train_brain=True, train_eyes=True, train_projector=True),
        "C": dict(_S, train_brain=True, train_eyes=True, train_projector=True, checkpointing=True),
        "D": dict(_S, train_brain=True, train_eyes=False, train_projector=False),
    },
}
MULTI_CARD_SETTINGS = "BC"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


# ---------- 1. The stand-in hands ----------
class HandsLayer(nn.Module):
    """One stand-in layer. Its own tokens (state, 8 noisy actions, time) attend over themselves
    and over the hidden states of one brain layer, projected from the brain width to ours.
    Then a SwiGLU MLP. Pre-norm, residual connections."""

    def __init__(self, width, heads, brain_width, mlp_hidden):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm_brain, self.norm2 = nn.RMSNorm(width), nn.RMSNorm(width), nn.RMSNorm(width)
        self.brain_proj = nn.Linear(brain_width, width, bias=False)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, mlp_hidden, bias=False)
        self.up = nn.Linear(width, mlp_hidden, bias=False)
        self.down = nn.Linear(mlp_hidden, width, bias=False)

    def project_brain(self, h):
        return self.norm_brain(self.brain_proj(h))

    def forward(self, x, brain, projected=False):  # x: (B, T, W), brain: (B, L, brain width or W)
        # In training the projection is done here, inside forward, because FSDP gathers a
        # layer's weights only when the layer itself is called. At inference it is done once
        # before the flow steps and passed in with projected=True.
        if not projected:
            brain = self.project_brain(brain)
        B, T, W = x.shape
        hx = self.norm1(x)
        kv = torch.cat([hx, brain], dim=1)
        split = lambda t: t.view(B, t.shape[1], self.heads, W // self.heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(split(self.q(hx)), split(self.k(kv)), split(self.v(kv)))
        x = x + self.o(a.transpose(1, 2).reshape(B, T, W))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Hands(nn.Module):
    """Stand-in action network: predicts the flow-matching velocity for an 8 x 7 action chunk."""

    def __init__(self, n_layers, width, heads, brain_width, mlp_hidden):
        super().__init__()
        self.width = width
        self.state_in = nn.Linear(STATE_DIM, width)
        self.action_in = nn.Linear(ACTION_DIM, width)
        self.action_pos = nn.Parameter(torch.zeros(CHUNK, width))
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.layers = nn.ModuleList([HandsLayer(width, heads, brain_width, mlp_hidden) for _ in range(n_layers)])
        self.norm_out = nn.RMSNorm(width)
        self.action_out = nn.Linear(width, ACTION_DIM)

    def time_embedding(self, t):  # t: (B,), sinusoidal features, then an MLP
        half = self.width // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        ang = t.float()[:, None] * 1000.0 * freqs[None]
        emb = torch.cat([ang.sin(), ang.cos()], dim=-1).to(self.time_mlp[0].weight.dtype)
        return self.time_mlp(emb)

    def project_brain(self, brain_states):  # list of n_layers tensors (B, L, brain_width)
        return [layer.project_brain(h) for layer, h in zip(self.layers, brain_states)]

    def forward(self, brain_states, state, noisy_actions, t, projected=False):
        x = torch.cat([self.state_in(state)[:, None],
                       self.action_in(noisy_actions) + self.action_pos,
                       self.time_embedding(t)[:, None]], dim=1)  # (B, 1 + 8 + 1, W)
        for layer, b in zip(self.layers, brain_states):
            x = layer(x, b, projected)
        return self.action_out(self.norm_out(x[:, 1:1 + CHUNK]))


class MergeProjector(nn.Module):
    """The new projector of the base design, shaped like Qwen3-VL's merger: a LayerNorm over the
    eyes' width on each patch feature, then each MERGE x MERGE group of neighbouring patches in
    the grid is joined into one vector (space-to-depth), then Linear, GELU, Linear to the
    brain's width. The hidden size equals the merged width, as in Qwen3-VL."""

    def __init__(self, eye_width, grid, out_width, merge=MERGE):
        super().__init__()
        if grid % merge:
            raise ValueError(f"the eyes give a {grid} x {grid} grid of patches, which cannot be "
                             f"split into {merge} x {merge} groups; use eyes with an even grid side")
        self.grid, self.merge = grid, merge
        self.n_tokens = (grid // merge) ** 2
        merged = eye_width * merge * merge
        self.norm = nn.LayerNorm(eye_width, eps=1e-6)
        self.fc1 = nn.Linear(merged, merged)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(merged, out_width)

    def forward(self, x):  # x: (B, grid * grid, eye width), patches in row-major order
        B, N, C = x.shape
        g, m = self.grid, self.merge
        assert N == g * g, f"expected {g * g} patch features, got {N}"
        x = self.norm(x).view(B, g // m, m, g // m, m, C)          # (B, row block, dy, col block, dx, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, self.n_tokens, m * m * C)
        return self.fc2(self.act(self.fc1(x)))                    # (B, 64, brain width)


def count(params):
    return sum(p.numel() for p in params)


def hands_for(args, brain_cfg):
    t = brain_cfg.get_text_config()
    if args.tiny:
        return Hands(t.num_hidden_layers, 64, 4, t.hidden_size, 192)
    return Hands(t.num_hidden_layers, 1024, 16, t.hidden_size, args.hands_mlp)


def flow_loss(hands, brain_states, b):
    """Flow matching: x_t = (1 - t) noise + t actions, and the target velocity is actions - noise."""
    B = b["actions"].shape[0]
    t = torch.rand(B, device=b["actions"].device)
    noise = torch.randn_like(b["actions"])
    xt = (1 - t)[:, None, None] * noise + t[:, None, None] * b["actions"]
    v = hands(brain_states, b["state"], xt, t)
    return F.mse_loss(v.float(), b["actions"] - noise)


def brain_ce(brain, hidden_last, targets):
    """Usual next-token loss on the 30 target tokens only. The output head is applied only to the
    30 positions that predict them, not the whole sequence, which saves a lot of memory."""
    h = hidden_last[:, -N_TARGET - 1:-1]
    logits = brain.lm_head(h).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


# ---------- 2. The whole model, one class per design ----------
class Policy(nn.Module):
    """Brain, eyes, projector and hands in one module whose forward() returns the two training
    losses. One module with one forward is what FSDP needs. The two designs differ only in how
    the brain's hidden states are made and in which parameters count as eyes and projector."""

    def __init__(self, brain, hands):
        super().__init__()
        self.brain, self.hands = brain, hands
        self.image_token_id = None  # set from the prompt, see make_sample

    def forward(self, b, grad_through_brain, insulate):
        if grad_through_brain:
            hs = self.brain_states(b)
            ce = brain_ce(self.brain, hs[-1], b["targets"])
        else:
            with torch.no_grad():
                hs = self.brain_states(b)
            ce = torch.zeros((), device=hs[-1].device)
        layer_states = [h.detach() if insulate else h for h in hs[1:]]
        return flow_loss(self.hands, layer_states, b), ce

    def check_hidden(self, out):
        n = self.brain.config.get_text_config().num_hidden_layers
        assert len(out.hidden_states) == n + 1, f"expected {n + 1} hidden states, got {len(out.hidden_states)}"
        return out.hidden_states  # embeddings, then one entry per layer


class BasePolicy(Policy):
    """Qwen3-1.7B-Base brain, SigLIP 2 eyes, a new 2 x 2 merging projector."""

    def __init__(self, brain, eyes, projector, hands):
        super().__init__(brain, hands)
        self.eyes, self.projector = eyes, projector

    def parts(self):
        return dict(brain=list(self.brain.parameters()), eyes=list(self.eyes.parameters()),
                    projector=list(self.projector.parameters()), hands=list(self.hands.parameters()))

    def brain_states(self, b, with_targets=True):
        ids = b["input_ids"] if with_targets else b["input_ids"][:, :-N_TARGET]
        pv = b["pixel_values"].to(next(self.eyes.parameters()).dtype)
        feats = self.eyes(pixel_values=pv).last_hidden_state  # (B, 256, eye width), after the final norm
        image_tokens = self.projector(feats)                  # (B, 64, 2048) after the 2 x 2 merge
        emb = self.brain.model.embed_tokens(ids)
        mask = (ids == self.image_token_id).unsqueeze(-1)     # the count was checked in describe_sample
        emb = emb.masked_scatter(mask, image_tokens.to(emb.dtype))
        out = self.brain.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids),
                               output_hidden_states=True, use_cache=False)
        return self.check_hidden(out)

    def set_modes(self, s):
        self.brain.train(s["train_brain"])
        self.eyes.train(s["train_eyes"])
        self.projector.train(True)
        self.hands.train(True)

    def enable_checkpointing(self):
        kw = dict(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.brain.gradient_checkpointing_enable(**kw)
        self.eyes.gradient_checkpointing_enable(**kw)

    def shard_units(self):
        return list(self.brain.model.layers) + list(self.eyes.vision_model.encoder.layers) + list(self.hands.layers)


class VL2BPolicy(Policy):
    """Qwen3-VL-2B brain with its own image encoder (the earlier design)."""

    def parts(self):
        v = self.brain.model.visual
        projector = list(v.merger.parameters()) + list(v.deepstack_merger_list.parameters())
        in_proj, in_visual = {id(p) for p in projector}, {id(p) for p in v.parameters()}
        return dict(brain=[p for p in self.brain.parameters() if id(p) not in in_visual],
                    eyes=[p for p in v.parameters() if id(p) not in in_proj],
                    projector=projector, hands=list(self.hands.parameters()))

    def brain_states(self, b, with_targets=True):
        ids = b["input_ids"] if with_targets else b["input_ids"][:, :-N_TARGET]
        pv = b["pixel_values"].to(next(self.brain.model.visual.parameters()).dtype)
        out = self.brain.model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv,
                               image_grid_thw=b["image_grid_thw"], output_hidden_states=True, use_cache=False)
        return self.check_hidden(out)

    def set_modes(self, s):
        self.brain.train(s["train_brain"])  # as in the first version: the image encoder follows the brain
        self.hands.train(True)

    def enable_checkpointing(self):
        self.brain.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def shard_units(self):
        m = self.brain.model
        return list(m.language_model.layers) + list(m.visual.blocks) + list(self.hands.layers)


# ---------- 3. Building the model and one sample ----------
def brain_id(args):
    return args.model_id or BRAINS[args.design]


def eyes_id(args):
    return EYES.get(args.eyes, args.eyes)  # a short name from EYES, or any repo id


def tiny_vl2b_config():
    """A very small random Qwen3-VL (no download): 4 language layers, and a small vocabulary,
    because the CPU is very slow at the bf16 gradient of a 151,936-word table."""
    from transformers import Qwen3VLConfig
    return Qwen3VLConfig(
        text_config=dict(hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                         vocab_size=2048, tie_word_embeddings=True, rope_theta=5000000,
                         rope_scaling=dict(rope_type="default", mrope_section=[6, 5, 5], mrope_interleaved=True)),
        vision_config=dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2,
                           out_hidden_size=128, patch_size=16, spatial_merge_size=2,
                           temporal_patch_size=2, num_position_embeddings=2304,
                           deepstack_visual_indexes=[0, 1]),
        image_token_id=TINY_IMAGE, video_token_id=TINY_VIDEO,
        vision_start_token_id=TINY_START, vision_end_token_id=TINY_END, tie_word_embeddings=True)


def configs(args):
    """Brain config and eyes config (None for vl2b). Only small config files are downloaded."""
    from transformers import AutoConfig, Qwen3Config, SiglipVisionConfig
    if args.design == "vl2b":
        return (tiny_vl2b_config() if args.tiny else AutoConfig.from_pretrained(brain_id(args))), None
    if args.tiny:
        brain_cfg = Qwen3Config(hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                                vocab_size=2048, tie_word_embeddings=True)
        eyes_cfg = SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                      num_attention_heads=2, image_size=IMAGE_SIDE, patch_size=16)
    else:
        brain_cfg = AutoConfig.from_pretrained(brain_id(args))
        eyes_cfg = SiglipVisionConfig.from_pretrained(eyes_id(args))  # takes vision_config from the full config
    # Leave out SigLIP's pooling head: the projector reads all patch features, not one pooled vector.
    # Passing this to from_pretrained as a keyword did not stick (checked), so it is set here.
    eyes_cfg.vision_use_head = False
    return brain_cfg, eyes_cfg


def build_policy(args, dtype, meta=False):
    """meta=True builds the shapes only, with no memory and no download, to count parameters."""
    from transformers import Qwen3ForCausalLM, Qwen3VLForConditionalGeneration, SiglipVisionModel
    brain_cfg, eyes_cfg = configs(args)
    from_hub = not (args.tiny or args.random_weights or meta)
    torch.manual_seed(0)
    with torch.device("meta") if meta else contextlib.nullcontext():
        Brain = Qwen3VLForConditionalGeneration if args.design == "vl2b" else Qwen3ForCausalLM
        brain = Brain.from_pretrained(brain_id(args), dtype=dtype) if from_hub else Brain._from_config(brain_cfg, dtype=dtype)
        hands = hands_for(args, brain_cfg)
        if args.design == "vl2b":
            policy = VL2BPolicy(brain, hands)
        else:
            if from_hub:
                eyes = SiglipVisionModel.from_pretrained(eyes_id(args), config=eyes_cfg, dtype=dtype)
            else:
                eyes = SiglipVisionModel._from_config(eyes_cfg, dtype=dtype)
            projector = MergeProjector(eyes_cfg.hidden_size, eyes_cfg.image_size // eyes_cfg.patch_size,
                                       brain_cfg.hidden_size)
            policy = BasePolicy(brain, eyes, projector, hands)
    if meta:
        return policy
    # The Qwen config files store dtype "bfloat16". With transformers 4.57.6, building
    # Qwen3-VL from its config with dtype=float32 still gave a bf16 language model (checked).
    # So the dtype is forced here, and checked, rather than trusted.
    policy = policy.to(dtype)
    found = {p.dtype for p in policy.parameters()}
    assert found == {dtype}, f"parameters are {found}, wanted {dtype}"
    return policy


def make_sample(args, policy):
    """One prompt (one frame plus the task sentence) as the chat template lays it out. Real mode
    goes through the real tokenizer and image processor once; tiny mode builds the same layout
    by hand. Returns the prompt, the pixels, and what is needed to check them."""
    import numpy as np
    from PIL import Image
    cfg = policy.brain.config
    g = torch.Generator().manual_seed(0)
    words = torch.randint(0, 1000, (22,), generator=g).tolist()
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (IMAGE_SIDE, IMAGE_SIDE, 3), dtype=np.uint8))

    if args.design == "vl2b":
        n_side = IMAGE_SIDE // cfg.vision_config.patch_size
        specials = [cfg.image_token_id, cfg.video_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id]
        if args.tiny:
            c = cfg.vision_config
            n_img = (n_side // c.spatial_merge_size) ** 2
            ids = words[:3] + [cfg.vision_start_token_id] + [cfg.image_token_id] * n_img + [cfg.vision_end_token_id] + words[3:]
            return dict(input_ids=torch.tensor([ids]),
                        pixel_values=torch.randn(n_side ** 2, 3 * c.temporal_patch_size * c.patch_size ** 2, generator=g),
                        image_grid_thw=torch.tensor([[1, n_side, n_side]]), image_token_id=cfg.image_token_id,
                        image_tokens_expected=n_img, specials=specials, note="tiny: layout built by hand, no processor")
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(brain_id(args))
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": TASK}]}]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        px = IMAGE_SIDE * IMAGE_SIDE  # pin the pixel limits so a 256 x 256 frame is never resized
        out = proc(text=[text], images=[image], return_tensors="pt",
                   images_kwargs=dict(size={"shortest_edge": px, "longest_edge": px}))
        grid = out["image_grid_thw"][0].tolist()
        return dict(input_ids=out["input_ids"], pixel_values=out["pixel_values"], image_grid_thw=out["image_grid_thw"],
                    image_token_id=cfg.image_token_id, specials=specials,
                    image_tokens_expected=grid[0] * grid[1] * grid[2] // cfg.vision_config.spatial_merge_size ** 2,
                    note="real processor", task_tokens=len(proc.tokenizer(TASK)["input_ids"]), text=text)

    ec = policy.eyes.config
    n_img = policy.projector.n_tokens  # 256 patches merged 2 x 2: 64 tokens for a 256 x 256 frame
    if args.tiny:
        ids = words[:3] + [TINY_START] + [TINY_IMAGE] * n_img + [TINY_END] + words[3:]
        return dict(input_ids=torch.tensor([ids]), pixel_values=torch.randn(1, 3, IMAGE_SIDE, IMAGE_SIDE, generator=g),
                    image_token_id=TINY_IMAGE, image_tokens_expected=n_img, specials=[TINY_IMAGE, TINY_START, TINY_END],
                    note="tiny: layout built by hand, no tokenizer or image processor")
    from transformers import AutoImageProcessor, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(brain_id(args))
    proc = AutoImageProcessor.from_pretrained(eyes_id(args))
    pixel_values = proc(images=image, return_tensors="pt")["pixel_values"]
    assert tuple(pixel_values.shape) == (1, 3, ec.image_size, ec.image_size), pixel_values.shape
    # The base model has no chat format; this is the layout of docs/architecture.md, section 1.3.
    text = VISION_START + IMAGE_PAD * n_img + VISION_END + "Task: " + TASK + "\n"
    ids = tok(text, return_tensors="pt")["input_ids"]
    specials = [tok.convert_tokens_to_ids(t) for t in (IMAGE_PAD, VISION_START, VISION_END)]
    return dict(input_ids=ids, pixel_values=pixel_values, image_token_id=specials[0], image_tokens_expected=n_img,
                specials=specials, note="real tokenizer and image processor",
                task_tokens=len(tok(TASK)["input_ids"]), text=text)


def describe_sample(sample):
    ids = sample["input_ids"][0]
    n_img = int((ids == sample["image_token_id"]).sum())
    assert n_img == sample["image_tokens_expected"], f"{n_img} image tokens, expected {sample['image_tokens_expected']}"
    d = dict(prompt_tokens=int(ids.numel()), image_tokens=n_img, pixel_values_shape=list(sample["pixel_values"].shape),
             target_tokens=N_TARGET, brain_sequence=int(ids.numel()) + N_TARGET, how=sample["note"])
    if "image_grid_thw" in sample:
        d["image_grid_thw"] = sample["image_grid_thw"][0].tolist()
    if "task_tokens" in sample:
        d["task_sentence_tokens"] = sample["task_tokens"]
    return d


def target_vocab(policy, sample):
    """Random targets are drawn below the first special token id. Otherwise a target could be the
    image token, and the model would then find more image tokens than image features."""
    t = policy.brain.config.get_text_config()
    return min([t.vocab_size, getattr(t, "bos_token_id", None) or t.vocab_size] + sample["specials"])


def batch_of(sample, B, device, vocab, gen):
    """Repeat the cached prompt B times and add fresh random targets, state and actions."""
    ids = sample["input_ids"].to(device).repeat(B, 1)
    pv = sample["pixel_values"].to(device)
    targets = torch.randint(0, vocab, (B, N_TARGET), device=device, generator=gen)
    b = dict(input_ids=torch.cat([ids, targets], 1), targets=targets,
             pixel_values=pv.repeat(B, *[1] * (pv.dim() - 1)),
             state=torch.randn(B, STATE_DIM, device=device, generator=gen),
             actions=torch.randn(B, CHUNK, ACTION_DIM, device=device, generator=gen))
    if "image_grid_thw" in sample:
        b["image_grid_thw"] = sample["image_grid_thw"].to(device).repeat(B, 1)
    return b


def part_counts(parts):
    d = {f"{k}_params": count(v) for k, v in parts.items()}
    d["total_params"] = sum(d.values())
    return d


def make_optimizers(args, parts, s, device, world):
    """AdamW with one parameter group per part, so the eyes can have a lower learning rate. The
    projector is new and uses the full rate. The learning rate does not change memory or time.
    In setting D the brain's parameters go to bitsandbytes' 8-bit AdamW instead (bitsandbytes
    keeps tensors under 4,096 numbers, such as norms, in 32 bits)."""
    lrs = dict(brain=args.lr, eyes=args.lr * args.eyes_lr_mult, projector=args.lr, hands=args.lr)
    groups, opts = [], []
    for name, lr in lrs.items():
        ps = [p for p in parts[name] if p.requires_grad]
        if not ps:
            continue
        if name == "brain" and s["brain_8bit"]:
            import bitsandbytes as bnb
            opts.append(bnb.optim.AdamW8bit(ps, lr=lr))
        else:
            groups.append(dict(params=ps, lr=lr, name=name))
    # The fused kernel is used on one card only; with FSDP the default (foreach) one is used.
    opts.insert(0, torch.optim.AdamW(groups, lr=args.lr, fused=(device == "cuda" and world == 1)))
    return opts


# ---------- 4. One measurement, run inside a fresh process ----------
def env_info(device):
    import transformers
    info = dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                python=platform.python_version(), device=device)
    try:
        import bitsandbytes
        info["bitsandbytes"] = bitsandbytes.__version__
    except Exception as e:
        info["bitsandbytes"] = f"not importable: {type(e).__name__}"
    if device == "cuda":
        # Only recorded, never used to decide anything, so a slice of a GPU (MIG) works like a
        # whole card. On a slice, torch reports the slice's own memory, and the name holds "MIG"
        # and the slice profile.
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info()
        info.update(gpu_name=p.name, gpu_total_gb=round(p.total_memory / 1e9, 2),
                    gpu_free_gb_at_start=round(free / 1e9, 2), gpu_count_visible=torch.cuda.device_count(),
                    gpu_is_mig_slice="MIG" in p.name or "MIG-" in os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    gpu_capability=".".join(map(str, torch.cuda.get_device_capability())),
                    native_bf16=torch.cuda.get_device_capability() >= (8, 0))
    return info


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1e9 if sys.platform == "darwin" else 1e6), 2)  # bytes on macOS, KB on Linux


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def mem(device):
    if device != "cuda":
        return dict(cpu_peak_rss_gb=peak_rss_gb())
    return dict(peak_allocated_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2))


def names(args):
    d = dict(design=args.design, brain=brain_id(args))
    if args.design == "base":
        d["eyes"] = eyes_id(args)
    return d


def run_train(args, job, device, rank, world):
    s = SETTINGS[args.design][job["setting"]]
    B = job["batch"]
    rec = dict(setting=job["setting"], batch=B, cards=world, global_batch=B * world,
               precision="fp32 weights, bf16 autocast", **names(args), **s)
    policy = build_policy(args, torch.float32)
    sample = make_sample(args, policy)
    policy.image_token_id = sample["image_token_id"]
    rec["sample"] = describe_sample(sample)
    flags = dict(brain=s["train_brain"], eyes=s["train_eyes"], projector=s["train_projector"], hands=True)
    parts = policy.parts()
    for name, ps in parts.items():
        for p in ps:
            p.requires_grad_(flags[name])
    rec.update(part_counts(parts), trainable_params=sum(count(ps) for n, ps in parts.items() if flags[n]))
    policy.set_modes(s)
    if s["checkpointing"]:
        policy.enable_checkpointing()
    policy.to(device)
    if world > 1:
        # FSDP2: one group per brain layer, eye layer and hands layer, then the rest (embeddings,
        # projector, final norms, small hands parts) as one group at the top.
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        mesh = init_device_mesh(device, (world,))
        for m in policy.shard_units():
            fully_shard(m, mesh=mesh)
        fully_shard(policy, mesh=mesh)
        if device == "cuda":
            torch.cuda.empty_cache()
    opts = make_optimizers(args, policy.parts(), s, device, world)  # after sharding, as the docs ask
    if device == "cuda":
        rec["after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device=device).manual_seed(rank)  # each card gets different random data
    vocab = target_vocab(policy, sample)
    grad_through_brain = s["train_brain"] or s["train_eyes"] or s["train_projector"]
    times, losses = [], []
    for step in range(args.warmup + args.steps):
        b = batch_of(sample, B, device, vocab, gen)
        sync(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            fm, ce = policy(b, grad_through_brain, s["insulate"])
            loss = fm + ce
        loss.backward()
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        sync(device)
        if step >= args.warmup:
            times.append(time.perf_counter() - t0)
        losses.append([round(fm.item(), 4), round(ce.item(), 4)])
    sps = sorted(times)[len(times) // 2]  # median seconds per step
    rec.update(mem(device), status="ok", sec_per_step=round(sps, 4), sec_per_step_mean=round(sum(times) / len(times), 4),
               samples_per_sec=round(B * world / sps, 2), hours_for_1_28M=round(SAMPLES_FOR_RUN / (B * world / sps) / 3600, 1),
               losses_first_last=[losses[0], losses[-1]], losses_finite=all(math.isfinite(x) for l in losses for x in l))
    return rec


def run_infer(args, job, device):
    name = job["precision"]
    dtype = DTYPES[name]
    rec = dict(setting="E", batch=1, cards=1, precision=name, **names(args))
    if device == "cuda" and name == "bf16" and torch.cuda.get_device_capability() < (8, 0):
        rec.update(status="skipped", error="this card has no native bf16 support")
        return rec
    policy = build_policy(args, dtype).to(device).eval()
    sample = make_sample(args, policy)
    policy.image_token_id = sample["image_token_id"]
    rec.update(part_counts(policy.parts()), sample=describe_sample(sample))
    if device == "cuda":
        rec["after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device=device).manual_seed(0)
    hands = policy.hands
    t_brain, t_total, finite = [], [], True
    with torch.inference_mode():
        for step in range(args.warmup + args.steps):
            b = batch_of(sample, 1, device, target_vocab(policy, sample), gen)
            state = b["state"].to(dtype)
            sync(device)
            t0 = time.perf_counter()
            hs = policy.brain_states(b, with_targets=False)  # eyes, projector and brain
            projected = hands.project_brain(list(hs[1:]))  # computed once, reused by all flow steps
            sync(device)
            t1 = time.perf_counter()
            x = torch.randn(1, CHUNK, ACTION_DIM, device=device, generator=gen).to(dtype)
            for k in range(FLOW_STEPS):  # Euler steps from noise (t = 0) to actions (t = 1)
                t = torch.full((1,), k / FLOW_STEPS, device=device)
                x = x + hands(projected, state, x, t, projected=True) / FLOW_STEPS
            sync(device)
            t2 = time.perf_counter()
            finite = finite and bool(torch.isfinite(x).all()) and all(bool(torch.isfinite(h).all()) for h in hs)
            if step >= args.warmup:
                t_brain.append(t1 - t0)
                t_total.append(t2 - t0)
    med = lambda v: sorted(v)[len(v) // 2]
    rec.update(mem(device), status="ok", ms_per_chunk=round(1000 * med(t_total), 1),
               ms_brain_pass=round(1000 * med(t_brain), 1),
               ms_flow_steps=round(1000 * (med(t_total) - med(t_brain)), 1), outputs_finite=finite)
    return rec


def worker(args):
    job = json.loads(args.worker)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    result_file = args.result_file + (f".rank{rank}" if world > 1 else "")
    if world > 1:
        import torch.distributed as dist
        if device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
    torch.manual_seed(rank)
    rec = dict(env=env_info(device), rank=rank)
    try:
        rec.update(run_train(args, job, device, rank, world) if job["setting"] != "E" else run_infer(args, job, device))
    except torch.OutOfMemoryError as e:
        rec.update(job, status="oom", error=str(e).splitlines()[0], **mem(device))
    except Exception as e:
        rec.update(job, status="error", error=f"{type(e).__name__}: {e}"[:2000], trace=traceback.format_exc()[-3000:])
    Path(result_file).write_text(json.dumps(rec))
    if world > 1:
        if rec["status"] != "ok":
            # The other cards may be waiting for this one in a collective. Exiting with an error
            # makes torchrun stop them, instead of letting them wait until the timeout.
            sys.stdout.flush()
            os._exit(1)
        torch.distributed.destroy_process_group()


# ---------- 5. The parent process: run each job in a fresh process, collect, print ----------
def merge_cards(job, recs, n):
    """One record from the per-card records of an FSDP run: peak memory per card, rank 0's times."""
    bad = [r for r in recs if r.get("status") != "ok"]
    if len(recs) == n and not bad:
        rec = dict(recs[0])
        for k in ("peak_allocated_gb", "peak_reserved_gb", "cpu_peak_rss_gb", "after_load_gb"):
            if k in rec:
                rec[k + "_per_card"] = [r.get(k) for r in recs]
                rec[k] = max(r.get(k, 0) for r in recs)
        return rec
    oom = [r for r in bad if r.get("status") == "oom"]
    rec = dict(oom[0] if oom else bad[0] if bad else dict(job, status="error"))
    if not bad:
        rec["error"] = f"only {len(recs)} of {n} cards wrote a result"
    rec["statuses_per_card"] = [r.get("status") for r in recs]
    return rec


def run_job(args, job):
    n = job.get("cards", 1)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        result_file = f.name
    launcher = [sys.executable] if n == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                                 f"--nproc-per-node={n}"]
    cmd = launcher + [__file__, "--worker", json.dumps(job), "--result-file", result_file,
                      "--design", args.design, "--eyes", args.eyes, "--model-id", brain_id(args),
                      "--steps", str(args.steps), "--warmup", str(args.warmup), "--hands-mlp", str(args.hands_mlp),
                      "--lr", str(args.lr), "--eyes-lr-mult", str(args.eyes_lr_mult)]
    cmd += ["--tiny"] if args.tiny else []
    cmd += ["--random-weights"] if args.random_weights else []
    files = [Path(result_file)] if n == 1 else [Path(f"{result_file}.rank{r}") for r in range(n)]
    t0 = time.time()
    # A new session, so that on a timeout the whole group (torchrun and its workers) is stopped.
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        _, stderr = p.communicate(timeout=args.timeout)
        recs = [json.loads(f.read_text()) for f in files if f.exists() and f.stat().st_size]
        if n > 1:
            rec = merge_cards(job, recs, n)
        else:
            rec = recs[0] if recs else dict(job, status="error", error=f"worker exited with code {p.returncode}")
        if rec["status"] == "error" and "trace" not in rec:
            rec["stderr"] = stderr[-3000:]
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        rec = dict(job, status="error", error=f"timed out after {args.timeout} s")
    finally:
        for f in [Path(result_file)] + files:
            f.unlink(missing_ok=True)
    rec["wall_seconds"] = round(time.time() - t0, 1)
    rec.setdefault("batch", job.get("batch", 1))
    rec.setdefault("cards", n)
    return rec


def short(r):
    if r["status"] != "ok":
        return f"{r['status']}: {r.get('error', '')[:120]}"
    m = r.get("peak_allocated_gb", r.get("cpu_peak_rss_gb"))
    key = ("peak alloc" if "peak_allocated_gb" in r else "cpu rss") + (" per card" if r.get("cards", 1) > 1 else "")
    if r["setting"] == "E":
        return f"{key} {m} GB, {r['ms_per_chunk']} ms per chunk, finite={r['outputs_finite']}"
    return f"{key} {m} GB, {r['sec_per_step']} s/step, {r['samples_per_sec']} samples/s, {r['hours_for_1_28M']} h for 1.28M"


def table(records):
    head = ["set", "cards", "batch/card", "prec", "status", "alloc GB", "resv GB", "s/step", "samp/s", "h 1.28M", "ms/chunk"]
    rows = [head]
    for r in records:
        ok = r["status"] == "ok"
        g = lambda k: str(r.get(k, "")) if ok else ""
        rows.append([r["setting"], str(r.get("cards", 1)), str(r["batch"]),
                     "fp32+bf16" if r["setting"] != "E" else r.get("precision", ""),
                     r["status"], str(r.get("peak_allocated_gb", r.get("cpu_peak_rss_gb", ""))) if ok else "",
                     g("peak_reserved_gb"), g("sec_per_step"), g("samples_per_sec"), g("hours_for_1_28M"),
                     g("ms_per_chunk")])
    widths = [max(len(row[i]) for row in rows) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--design", choices=["base", "vl2b"], default="base",
                    help="base: Qwen3-1.7B with SigLIP 2 eyes (default); vl2b: the earlier Qwen3-VL-2B design")
    ap.add_argument("--eyes", default="large", help=f"base design only: {', '.join(EYES)}, or a SigLIP repo id")
    ap.add_argument("--only", default="A,B,C,D,E", help="settings to run, for example A,B or E")
    ap.add_argument("--batches", default=None, help="batch sizes for A to D (per card), raised in this order; "
                    f"default {DEFAULT_BATCHES['base']} for base, {DEFAULT_BATCHES['vl2b']} for vl2b, {TINY_BATCHES} with --tiny")
    ap.add_argument("--gpus", type=int, default=1, help="cards for settings B and C, with FSDP (one machine)")
    ap.add_argument("--precisions", default="fp32,fp16,bf16", help="precisions for E")
    ap.add_argument("--steps", type=int, default=10, help="timed steps (after the warm-up)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5, help="learning rate of brain, projector and hands")
    ap.add_argument("--eyes-lr-mult", type=float, default=0.1, help="the eyes' learning rate is lr times this")
    ap.add_argument("--model-id", default=None, help="brain repo id (default depends on --design)")
    ap.add_argument("--hands-mlp", type=int, default=3072, help="hidden size of each stand-in MLP")
    ap.add_argument("--tiny", "--smoke", dest="tiny", action="store_true",
                    help="small random models, no download, for a smoke test on any computer")
    ap.add_argument("--random-weights", action="store_true",
                    help="full-size models from the real configs but random weights (no weight download)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds allowed for one job")
    ap.add_argument("--out", default=None, help="JSON output path (default outputs/pilot-<design>-<time>.json)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--result-file", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    only = [s.strip().upper() for s in args.only.split(",") if s.strip()]
    batches = [int(x) for x in (args.batches or (TINY_BATCHES if args.tiny else DEFAULT_BATCHES[args.design])).split(",")]
    precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    bad = [p for p in precisions if p not in DTYPES] + [s for s in only if s not in "ABCDE"]
    if bad:
        sys.exit(f"unknown setting or precision: {bad}")
    if args.gpus > 1 and any(s not in MULTI_CARD_SETTINGS for s in only):
        sys.exit(f"--gpus {args.gpus} is for settings {','.join(MULTI_CARD_SETTINGS)} only; add --only B,C")
    tag = args.design + (f"-{args.eyes.split('/')[-1]}" if args.design == "base" else "")
    tag += f"-{args.gpus}cards" if args.gpus > 1 else ""
    out = Path(args.out or Path("outputs") / f"pilot-{tag}-{time.strftime('%Y%m%d-%H%M%S')}{'-tiny' if args.tiny else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    # Parameter counts need only the configs, not the weights or a GPU.
    policy = build_policy(args, torch.float32, meta=True)
    c = {k: v / 1e6 for k, v in part_counts(policy.parts()).items()}
    print(f"Design {args.design}{' (tiny random models)' if args.tiny else ''}, parameters in millions:")
    tiny = " (tiny random stand-in for it)" if args.tiny else ""
    print(f"  brain {brain_id(args)}{tiny}: {c['brain_params']:.1f}")
    print(f"  eyes {eyes_id(args) + tiny if args.design == 'base' else '(inside the brain)'}: {c['eyes_params']:.1f}")
    if args.design == "base":
        pj = policy.projector
        print(f"  projector (new: {pj.merge} x {pj.merge} merge of a {pj.grid} x {pj.grid} grid into {pj.n_tokens} tokens, "
              f"LayerNorm, Linear, GELU, Linear): {c['projector_params']:.3f} ({count(pj.parameters()):,})")
    else:
        print(f"  projector (merger and deepstack mergers): {c['projector_params']:.1f}")
    print(f"  stand-in hands: {c['hands_params']:.1f} (of which "
          f"{count(p for l in policy.hands.layers for p in l.brain_proj.parameters()) / 1e6:.1f} are the projections from the brain)")
    print(f"  total: {c['total_params']:.1f}")
    del policy

    records = []
    def save(rec):
        records.append(rec)
        out.write_text(json.dumps(records, indent=1))
        print(f"[{rec['setting']} {rec.get('cards', 1)} card(s) batch {rec['batch']}"
              f"{' ' + rec.get('precision', '') if rec['setting'] == 'E' else ''}] {short(rec)}  ({rec['wall_seconds']} s)", flush=True)

    for s in only:
        if s == "E":
            for p in precisions:
                save(run_job(args, dict(setting="E", precision=p)))
            continue
        for B in batches:
            rec = run_job(args, dict(setting=s, batch=B, cards=args.gpus))
            save(rec)
            if rec["status"] != "ok":
                print(f"  stopping setting {s} here: larger batches are not tried after a failure", flush=True)
                break
    print("\n" + table(records))
    print(f"\nWrote {len(records)} records to {out}")


if __name__ == "__main__":
    main()
