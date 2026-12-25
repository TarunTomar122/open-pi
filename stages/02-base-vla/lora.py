"""LoRA on the language model, to fine-tune a finished checkpoint on one's own arm with a 24 GB card.

add() freezes the vision encoder, the projector and the language model, puts a low-rank pair beside every linear layer of
the language model's blocks, and leaves the action expert and the action and state layers to train whole. The frozen
weights can be held in bfloat16. The pairs sit on the layers themselves, so the hooks that hand the keys and values to the
action expert see their output. merge() adds the trained pairs into the full-precision checkpoint, which then loads
everywhere a normal one does.

Not with the packed language model (train.py --pack 1): fast_lm.py reads the weights past the layers.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
WHOLE = ("expert.", "state_lm.", "fast_embed.", "fast_head.")


def _forward(m, x):
    y = nn.functional.linear(x, m.weight, m.bias)
    return y + nn.functional.linear(nn.functional.linear(x, m.lora_a), m.lora_b).to(y.dtype) * m.lora_scale


def add(vla, rank=32, alpha=32, dtype=torch.bfloat16, whole=WHOLE) -> list[str]:
    """Returns the names of the layers that got a pair. dtype: of the frozen weights."""
    names = []
    for k, p in vla.named_parameters():
        p.requires_grad_(k.startswith(whole))
        if not p.requires_grad:
            p.data = p.data.to(dtype)
    for k, m in vla.lm.named_modules():
        if isinstance(m, nn.Linear) and k.split(".")[-1] in LAYERS:
            dev = m.weight.device
            m.lora_a = nn.Parameter(torch.empty(rank, m.in_features, device=dev))
            m.lora_b = nn.Parameter(torch.zeros(m.out_features, rank, device=dev))
            nn.init.kaiming_uniform_(m.lora_a, a=math.sqrt(5))
            m.lora_scale = alpha / rank
            m.forward = _forward.__get__(m)
            names.append("lm." + k)
    if not names:
        raise ValueError("no language-model layer found")
    return names


def trained(vla) -> dict:
    """What a fine-tune has to save: every weight that trains."""
    return {k: p.detach().cpu().clone() for k, p in vla.named_parameters() if p.requires_grad}


def merge(model: dict, small: dict, alpha=32) -> dict:
    """The full state dict: the starting checkpoint's with the trained weights put in and the pairs added."""
    out = dict(model)
    for k, v in small.items():
        if k.endswith(".lora_b"):
            continue
        if k.endswith(".lora_a"):
            base = k[: -len("lora_a")]
            b, w = small[base + "lora_b"].float(), model[base + "weight"]
            out[base + "weight"] = (w.float() + b @ v.float() * (alpha / v.shape[0])).to(w.dtype)
        elif k in model:
            out[k] = v.to(model[k].dtype)
        else:
            raise KeyError(f"{k} is not in the starting checkpoint")
    return out
