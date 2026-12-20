"""The stage-1 tiny policy: a flow-matching policy of about 36M parameters (docs/architecture.md, section 5).

Inputs for one frame:
  image   the 256 x 256 camera frame (uint8). A ResNet-18 with ImageNet weights turns it into an
          8 x 8 grid of 512-number features, so 64 image tokens, each with a learned position.
  text    the cached SigLIP 2 base text embedding of the instruction (768 numbers, frozen, made by
          stage 0, step P7). A LayerNorm and a Linear(768 -> 512) make it one token.
  state   the 7 normalised state numbers. A Linear(7 -> 512) makes it one token.
  actions the noisy action chunk, 8 steps of 7 numbers, and the flow time tau. Each step becomes one
          token: Linear(7 -> 512) of the step, joined with a sine embedding of tau, then an
          MLP(1,024 -> 512 -> 512), plus a learned position for the step.
A transformer of 8 layers (width 512, 8 heads, MLP 2,048, LayerNorm before each part) reads the
74 tokens. The 66 conditioning tokens see each other but never the action tokens; the action
tokens see everything. A LayerNorm and a Linear(512 -> 7) on the 8 action tokens give the velocity.

Flow-matching convention (docs/architecture.md, section 0.3, the LeRobot NOISE_AT_ONE convention):
tau = 1 is pure noise and tau = 0 is data; x_tau = tau * noise + (1 - tau) * x; the network is
trained to output u = noise - x; at run time it starts from noise at tau = 1 and takes K Euler
steps of size -1/K down to tau = 0. Training times are tau = 0.999 * Beta(1.5, 1) + 0.001, which
favours the noisy end. The stage-1 toy (toy.py) writes time the other way round, t = 1 - tau;
the two are the same process.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

WIDTH, LAYERS, HEADS, MLP = 512, 8, 8, 2048
CHUNK, ACT_DIM, STATE_DIM, TEXT_DIM = 8, 7, 7, 768
N_IMAGE = 64                  # 8 x 8 ResNet-18 features of a 256 x 256 frame
N_PREFIX = N_IMAGE + 2        # image tokens, one text token, one state token
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RESNET18_FILE = "resnet18-f37072fd.pth"   # torchvision's ImageNet weights (IMAGENET1K_V1)
BETA_A, TAU_SCALE, TAU_MIN = 1.5, 0.999, 0.001


def prepare_image(images: torch.Tensor) -> torch.Tensor:
    """The one image function for training, validation and the simulator client: uint8 frames
    [B, 256, 256, 3] to ImageNet-normalised floats [B, 3, 256, 256], with no resizing."""
    x = images.permute(0, 3, 1, 2).float().div_(255)
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


class ImageEncoder(nn.Module):
    """ResNet-18 without its pooling and classifier: [B, 3, 256, 256] -> [B, 64, 512]."""

    def __init__(self, weights: str | Path | None = "imagenet"):
        super().__init__()
        net = torchvision.models.resnet18(weights=None)
        if weights == "imagenet":
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        elif weights is not None:
            net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)

    def forward(self, x):
        return self.trunk(x).flatten(2).transpose(1, 2)


def time_embedding(tau: torch.Tensor, dim: int = WIDTH, min_period: float = 4e-3, max_period: float = 4.0):
    """Sine and cosine features of tau in [0, 1], with periods spread from 4e-3 to 4 (as in pi-0)."""
    frac = torch.linspace(0, 1, dim // 2, device=tau.device, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** frac
    angle = tau.float()[:, None] * (2 * math.pi / period)[None]
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv, self.proj = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.fc1, self.fc2 = nn.Linear(WIDTH, MLP), nn.Linear(MLP, WIDTH)

    def forward(self, x, mask):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, WIDTH))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class TinyPolicy(nn.Module):
    def __init__(self, resnet_weights: str | Path | None = "imagenet"):
        super().__init__()
        self.image = ImageEncoder(resnet_weights)
        self.image_pos = nn.Parameter(torch.randn(1, N_IMAGE, WIDTH) * 0.02)
        self.text_in = nn.Sequential(nn.LayerNorm(TEXT_DIM), nn.Linear(TEXT_DIM, WIDTH))
        self.state_in = nn.Linear(STATE_DIM, WIDTH)
        self.action_in = nn.Linear(ACT_DIM, WIDTH)
        self.action_time = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.action_pos = nn.Parameter(torch.randn(1, CHUNK, WIDTH) * 0.02)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.out = nn.Linear(WIDTH, ACT_DIM)
        for m in [*self.blocks.modules(), self.text_in[1], self.state_in, self.action_in, *self.action_time, self.out]:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        # True means "may look at". Rows look, columns are looked at. The conditioning tokens
        # never look at the action tokens; the action tokens look at everything.
        n = N_PREFIX + CHUNK
        mask = torch.ones(n, n, dtype=torch.bool)
        mask[:N_PREFIX, N_PREFIX:] = False
        self.register_buffer("mask", mask, persistent=False)

    def encode(self, images: torch.Tensor, text: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """The 66 conditioning tokens. images are uint8 [B, 256, 256, 3]; text [B, 768]; state [B, 7]."""
        img = self.image(prepare_image(images)) + self.image_pos
        return torch.cat([img, self.text_in(text)[:, None], self.state_in(state)[:, None]], dim=1)

    def velocity(self, prefix: torch.Tensor, x_tau: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """The predicted velocity [B, 8, 7] for a noisy chunk x_tau [B, 8, 7] at times tau [B]."""
        a = self.action_in(x_tau)
        t = time_embedding(tau).to(a.dtype)[:, None].expand(-1, CHUNK, -1)
        h = self.action_time(torch.cat([a, t], dim=-1)) + self.action_pos
        x = torch.cat([prefix.to(h.dtype), h], dim=1)
        for blk in self.blocks:
            x = blk(x, self.mask)
        return self.out(self.norm(x[:, N_PREFIX:]))

    def param_groups(self):
        """The ResNet-18 trunk (its own learning rate) and everything else."""
        image = list(self.image.parameters())
        ids = {id(p) for p in image}
        return image, [p for p in self.parameters() if id(p) not in ids]


def count_parameters(model: TinyPolicy) -> dict:
    n = lambda mod: sum(p.numel() for p in mod.parameters())
    image = n(model.image)
    transformer = sum(n(b) for b in model.blocks) + n(model.norm)
    total = n(model)
    return dict(total=total, image_resnet18=image, transformer=transformer, inputs_and_output=total - image - transformer)


# ---------- Flow matching ----------
def sample_tau(n: int, generator: torch.Generator) -> torch.Tensor:
    """tau = 0.999 * Beta(1.5, 1) + 0.001. Beta(a, 1) has CDF x^a, so U^(1/a) draws from it."""
    u = torch.rand(n, generator=generator) ** (1.0 / BETA_A)
    return TAU_SCALE * u + TAU_MIN


def flow_loss(model: TinyPolicy, prefix, actions, mask, generator: torch.Generator) -> torch.Tensor:
    """Masked MSE between the predicted velocity and noise - actions, over the valid chunk steps.
    The noise and times come from a CPU generator, so a resumed run draws the same numbers."""
    B = actions.shape[0]
    noise = torch.randn(actions.shape, generator=generator).to(actions.device, non_blocking=True)
    tau = sample_tau(B, generator).to(actions.device, non_blocking=True)
    t = tau[:, None, None]
    x_tau = t * noise + (1 - t) * actions
    v = model.velocity(prefix, x_tau, tau).float()
    err = ((v - (noise - actions)) ** 2).mean(-1)
    m = mask.float()
    return (err * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def sample_actions(model: TinyPolicy, prefix, noise: torch.Tensor, steps: int = 10, keep_all: bool = False):
    """Start from noise at tau = 1 and take `steps` Euler steps of size -1/steps down to tau = 0."""
    x, dt = noise, 1.0 / steps
    states = [x]
    for k in range(steps):
        tau = torch.full((x.shape[0],), 1.0 - k * dt, device=x.device)
        x = x - dt * model.velocity(prefix, x, tau).float()
        states.append(x)
    return states if keep_all else x
