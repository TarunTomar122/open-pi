"""The encoder of V-JEPA 2.1 (Meta, March 2026), for the frozen targets of --jepa-future (jepa_future.JepaEncoder; V2.md, section 5q). transformers has no
class for it, and V-JEPA 2's does not fit. Written after app/vjepa_2_1/models in github.com/facebookresearch/vjepa2 (MIT licence), and with the real ViT-L
weights it gives that code's features (V2.md has the numbers). It differs from V-JEPA 2 in three things that no shape shows:

  rotary places   each angle turns two neighbouring features. V-JEPA 2's code lays the angles out once and then once more, so a pair gets two different ones
  their scale     rows and columns are counted on a grid of 16 whatever the picture's: at 384 pixels the 24 rows stand at 0, 15/23, ..., 15
  kind of input   a learned vector is added to every patch of a clip (another one to those of a single picture, which has a patch layer of its own too)

A clip only: we give each picture twice, as with V-JEPA 2. The single-picture path, Meta's predictor and the norms of three earlier layers are not here.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = 16                                 # the grid on which places are counted (Meta's pretrained_grid_size)
UNUSED = ("embeddings.img_mod_embed", "embeddings.patch_embeddings_img.", "norms_block.0.", "norms_block.1.", "norms_block.2.")


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.proj = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, cos, sin):
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in (self.query, self.key, self.value))
        return self.proj(F.scaled_dot_product_attention(turn(q, cos, sin), turn(k, cos, sin), v).transpose(1, 2).flatten(2))


class Layer(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attention = Attention(dim, heads)
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(dim, int(dim * mlp_ratio)), fc2=nn.Linear(int(dim * mlp_ratio), dim)))

    def forward(self, x, cos, sin):
        x = x + self.attention(self.norm1(x), cos, sin)
        return x + self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


def turn(x, cos, sin):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return x * cos + torch.stack((-b, a), -1).flatten(-2) * sin


def places(frames, rows, cols, size, device):
    """(cos, sin) [frames x rows x cols, size], for heads of that size: a third of it, rounded down to an even number, for each of time, row and column. What is left
    of a head does not turn. In float32, whatever the encoder runs in."""
    n = 2 * (size // 3 // 2)
    speed = 1.0 / 10000 ** (torch.arange(n // 2, dtype=torch.float32, device=device) / (n / 2))
    count = lambda k, scale=1.0: torch.arange(k, dtype=torch.float32, device=device) * scale
    at = torch.meshgrid(count(frames), count(rows, (BASE - 1) / (rows - 1)), count(cols, (BASE - 1) / (cols - 1)), indexing="ij")
    angle = torch.cat([(t.flatten()[:, None] * speed).repeat_interleave(2, dim=-1) for t in at], -1)
    angle = F.pad(angle, (0, size - 3 * n))
    return angle.cos(), angle.sin()


class Encoder(nn.Module):
    """encoder(pixel_values_videos=[N, frames, 3, H, W]).last_hidden_state -> [N, frames / 2 x H / 16 x W / 16, dim], as transformers' VJEPA2Encoder is called."""

    def __init__(self, dim=1024, heads=16, layers=24, mlp_ratio=4.0, patch=16):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.proj = nn.Conv3d(3, dim, (2, patch, patch), stride=(2, patch, patch))
        self.kind = nn.Parameter(torch.zeros(1, 1, dim))
        self.layer = nn.ModuleList(Layer(dim, heads, mlp_ratio) for _ in range(layers))
        self.layernorm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, pixel_values_videos):
        from transformers.modeling_outputs import BaseModelOutput
        x = self.proj(pixel_values_videos.transpose(1, 2))
        cos, sin = (t.to(x.dtype) for t in places(*x.shape[2:], self.dim // self.heads, x.device))
        x = x.flatten(2).transpose(1, 2) + self.kind
        for layer in self.layer:
            x = layer(x, cos, sin)
        return BaseModelOutput(last_hidden_state=self.layernorm(x))


def ours(name) -> str | None:
    """Our name for a weight of the file, None for one that we do not use."""
    if not name.startswith("encoder.") or name.removeprefix("encoder.").startswith(UNUSED):
        return None
    name = name.removeprefix("encoder.")
    for old, new in (("embeddings.patch_embeddings.proj.", "proj."), ("embeddings.video_mod_embed", "kind"), ("norms_block.3.", "layernorm.")):
        name = name.replace(old, new)
    return name


def load(model, revision, dtype, **shape) -> Encoder:
    """The encoder with the weights of a repository on the Hub (or a folder), all of them: one that is missing, left over or of another shape is an error."""
    from safetensors import safe_open
    if (Path(model) / "model.safetensors").is_file():
        path = Path(model) / "model.safetensors"
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(model, "model.safetensors", revision=revision)
    with torch.device("meta"):
        net = Encoder(**shape)
    with safe_open(path, "pt") as f:
        net.load_state_dict({ours(k): f.get_tensor(k).to(dtype) for k in f.keys() if ours(k)}, strict=True, assign=True)
    return net
