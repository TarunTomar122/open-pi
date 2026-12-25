"""The stage-2 model (docs/architecture.md, sections 1 and 6): vision encoder, projector, language
model, state token, FAST action-token parts and the action expert.

Parts and how they connect:
  vision encoder  SigLIP 2 (google/siglip2-large-patch16-256) without its pooling head. A 256 x 256
                  frame gives a 16 x 16 grid of 256 patch features of width 1,024.
  projector       MergeProjector from the stage-0 pilot: LayerNorm, then each 2 x 2 group of patches
                  joined into one vector of 4,096 numbers, then Linear(4,096 -> 4,096), GELU,
                  Linear(4,096 -> LM width). 64 image tokens per frame.
  language model  Qwen3-1.7B-Base or Granite-4.0-1B-Base, loaded by its Hugging Face id. Its word
                  table (shared with its output head) never trains.
  state token     Linear(7 -> LM width), one token after the prompt (stage 2b).
  FAST parts      an input embedding of 1,025 rows (1,024 codes and an end token) and a head
                  Linear(LM width -> 1,025) on the LM's last layer (stage 2b, training only).
  ViT action head stage 2b: attention pooling over the vision encoder's patch features, then an
                  MLP, predicting the normalised 8 x 7 action chunk with an l1 loss (pi-1,
                  section 3.1: an action loss on the vision encoder itself). Its query can be
                  conditioned on the instruction (train.py --vit-head-text): the cached SigLIP 2
                  text embedding of the instruction (stage 0, P7), through Linear(768 -> width),
                  is added to the query; a learned null vector stands in when there is none.
                  Its gradient reaches the vision encoder and nothing else.
  action expert   one layer per LM layer (28 for Qwen3, 40 for Granite), width 1,024, 16 query
                  heads of size 128 and as many key-value heads as the LM. Each layer's attention
                  reads the keys and values of the LM layer at the same depth, side by side with
                  its own, as in pi-0. Its 8 action tokens see the LM's prefix (image, prompt,
                  state token) and each other, never the FAST tokens. Its output is the
                  flow-matching velocity of the 8 x 7 action chunk.

  video parts     stage 3 (2b with --video; pi-1, section 3.3): the expert also predicts the Wan 2.1
                  latents of frames t+5 and t+10 in the same pass, with adaptive RMSNorm from one
                  shared time projection and a self-flow loss. Video tokens see the action tokens,
                  never the other way round. See VideoParts below and docs/architecture.md, section 7.

Knowledge insulation. The LM's keys and values are taken from inside its attention by forward
hooks and detached before the action expert reads them, so the flow loss never reaches the LM,
the projector or the vision encoder. The LM learns about actions only from the FAST loss. The ViT
action head sits beside the LM, on the vision encoder's output, so it leaves this untouched.

What the action expert reads, exactly. For each LM layer it takes the keys after the LM's own
key norm (Qwen3 has one; Granite has none) and before the position rotation, and the values.
Both go through a per-layer RMSNorm over the head dimension (learned, one for keys and one for
values), and the keys are then rotated with the LM's own rotary embedding at their positions.
The norm is there because the two LMs scale their internals differently: Granite multiplies its
embeddings by 12, scales each residual update by 0.22, uses an attention scale of 1/128 instead
of 1/sqrt(128) and has no key norm, so its raw keys and values are on another scale than Qwen3's.
The same norm is used for both LMs so that the comparison is fair. The expert's own queries and
keys are normalised per head too, and its attention uses the scale 1/sqrt(128).

Positions (architecture.md, section 1.6): LM token t has position t. With p the last prefix
position, action k has position p + 1 + k.

Flow matching follows stage 1 (architecture.md, section 0.3): tau = 1 is noise, x_tau = tau *
noise + (1 - tau) * x, the target velocity is noise - x, tau = 0.999 * Beta(1.5, 1) + 0.001 in
training, and 10 Euler steps from tau = 1 down to 0 at run time. The helpers are the stage-1 ones.
"""
from __future__ import annotations

import contextlib
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "stages" / "01-noise-into-motion" / "policy", REPO / "stages" / "00-set-the-table",
          REPO / "stages" / "00-set-the-table" / "data"):
    if str(p) not in sys.path:
        sys.path.insert(1, str(p))
from common import REVISIONS  # noqa: E402
from pilot import MergeProjector  # noqa: E402
import model as S1  # noqa: E402  (stage-1 policy: sample_tau, time_embedding, sample_actions)

IMAGE_SIDE, N_IMAGE = 256, 64
CHUNK, ACT_DIM, STATE_DIM = 8, 7, 7
FAST_CODES = 1024
FAST_END = FAST_CODES            # the end token is the last of the 1,025 FAST classes
FAST_CLASSES = FAST_CODES + 1
FAST_MAX = 32                    # chunks with more codes are left out of the FAST loss
VISION_REPO = "google/siglip2-large-patch16-256"
TEXT_DIM = 768                   # the cached SigLIP 2 base text embedding of an instruction (stage 0, P7)
EXPERT_WIDTH, EXPERT_HEADS = 1024, 16

# The two language models. expert_mlp keeps the action expert near 0.44B parameters for both:
# 28 layers with an MLP of 3,072 for Qwen3, 40 layers with an MLP of 1,856 for Granite
# (see README.md for the counts).
LMS = {
    "qwen3": dict(repo="Qwen/Qwen3-1.7B-Base", name="Qwen3-1.7B-Base",
                  markers=("<|vision_start|>", "<|vision_end|>"), expert_mlp=3072),
    "granite": dict(repo="ibm-granite/granite-4.0-1b-base", name="Granite-4.0-1B-Base",
                    markers=("<|unused_15|>", "<|unused_16|>"), expert_mlp=1856),
}


def prepare_image(images: torch.Tensor) -> torch.Tensor:
    """The one image function for training, evaluation and the simulator client: uint8 frames
    [B, 256, 256, 3] to [B, 3, 256, 256] floats, as SigLIP 2's processor does it (scale to 0 ... 1,
    then mean 0.5 and standard deviation 0.5, no resizing: preprocessor_config.json)."""
    x = images.permute(0, 3, 1, 2).float().div(255.0)
    return (x - 0.5) / 0.5


def rotate(x, cos, sin):
    """Rotary position embedding, in the form of the transformers Qwen3 and Granite code.
    x: [B, heads, T, D]; cos, sin: [B, T, D]."""
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


# Qwen3-1.7B-Base never trained the rows of <think> and </think>: both are copies of one row that 90
# other tokens share, so the model cannot tell them apart, nor write them. build(think_rows=True)
# gives the two rows of their own, which train. Off by default: v1 was trained without.
THINK_ROWS = {"<think>": 151667, "</think>": 151668}
QWEN_WORDS = 151_643             # Qwen3's ordinary tokens; the special ones come after them


# ---------- The language model, with read access to each layer's keys and values ----------
class LanguageModel(nn.Module):
    """A Hugging Face causal LM with forward hooks that hand out each layer's keys (after the key
    norm if there is one, before the rotation) and values, as [B, L, kv heads, head size]."""

    def __init__(self, hf, own_rows=()):
        """own_rows: token ids that get rows of their own in place of the frozen word table's, for the
        input and the output alike (THINK_ROWS). They are one small parameter outside hf, so they
        train while the table stays frozen, and are saved and averaged like any other weight."""
        super().__init__()
        self.hf = hf
        c = hf.config
        self.markers = None
        if len(own_rows):
            self.register_buffer("marker_ids", torch.tensor(list(own_rows), dtype=torch.long), persistent=False)
            self.markers = nn.Parameter(torch.zeros(len(own_rows), c.hidden_size))
        self.n_layers, self.width = c.num_hidden_layers, c.hidden_size
        self.heads, self.kv_heads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.logits_scaling = float(getattr(c, "logits_scaling", 1.0))   # Granite divides its logits by 8
        self._capture = False
        self._read = []          # per layer, the two modules whose outputs are the keys and the values
        for i, layer in enumerate(hf.model.layers):
            attn = layer.self_attn
            if attn is None:
                raise ValueError(f"layer {i} has no attention (a Mamba layer); only attention layers can be read")
            key = attn.k_norm if hasattr(attn, "k_norm") else attn.k_proj
            for m in (key, attn.v_proj):
                m.register_forward_hook(self._hook)
            self._read.append((key, attn.v_proj))

    @torch.compiler.disable
    def _hook(self, module, inputs, out):
        # Only during the forward pass that asked for it: gradient checkpointing runs each layer
        # again during the backward pass, and those calls must not overwrite anything. The output
        # is kept on the module itself, so the hook holds no layer number and no list. With
        # train.py --compile the hook runs outside the compiled graphs, so the forward pass (which
        # captures) and its recomputation in the backward pass (which does not) run the same graphs,
        # as recomputation requires.
        if self._capture:
            module._opi_out = out.reshape(out.shape[0], out.shape[1], self.kv_heads, self.head_dim)

    @property
    def word_table(self):
        return self.hf.model.embed_tokens.weight

    def embed(self, ids):
        emb = self.hf.model.embed_tokens(ids)
        if self.markers is None:
            return emb
        hit = ids[..., None] == self.marker_ids
        return torch.where(hit.any(-1, keepdim=True), self.markers[hit.int().argmax(-1)].to(emb.dtype), emb)

    @torch.no_grad()
    def init_markers(self, seed=0):
        """Start each own row at the mean of the word table's ordinary rows (those before the first
        special token) plus a seeded random offset of their spread, number by number: about the size of
        a real row and unlike every other one. Its own random stream, so nothing else changes."""
        if self.markers is None:
            return
        rows = self.word_table[:QWEN_WORDS].float()
        z = torch.randn(self.markers.shape, generator=torch.Generator().manual_seed(seed)).to(rows.device)
        self.markers.copy_(rows.mean(0) + rows.std(0) * z)

    @torch.no_grad()
    def rows(self):
        """The word table as the model uses it, with the own rows in place."""
        t = self.word_table.detach().float().clone()
        if self.markers is not None:
            t[self.marker_ids] = self.markers.detach().float()
        return t

    def forward(self, embeds, attention_mask, position_ids, capture=False):
        """Returns the last layer's output after the final norm, and (if capture) a list of
        (keys, values) per layer. Granite multiplies embeds by its embedding multiplier inside."""
        for pair in self._read:
            for m in pair:
                m._opi_out = None
        self._capture = capture
        try:
            out = self.hf.model(inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids,
                                use_cache=False)
        finally:
            self._capture = False
        kv = None
        if capture:
            kv = [[k._opi_out, v._opi_out] for k, v in self._read]
            for pair in self._read:
                for m in pair:
                    m._opi_out = None
            assert all(k is not None and v is not None for k, v in kv), "a layer's keys or values were not captured"
        return out.last_hidden_state, kv

    def new_cache(self, batch, device):
        """An empty key-value cache for step(). Granite's hybrid model needs its own cache class
        (all its layers here are attention layers, so it holds keys and values only)."""
        if type(self.hf.model).__name__.startswith("GraniteMoeHybrid"):
            from transformers.models.granitemoehybrid.modeling_granitemoehybrid import HybridMambaAttentionDynamicCache
            return HybridMambaAttentionDynamicCache(self.hf.config, batch, dtype=torch.float32, device=device)
        from transformers import DynamicCache
        return DynamicCache(config=self.hf.config)

    def step(self, embeds, attention_mask, position_ids, cache):
        """A forward pass that reads and extends a key-value cache (the gate's greedy decoding).
        attention_mask covers the cached tokens and the new ones; position_ids only the new ones.
        Returns the last layer's output after the final norm; the cache is extended in place."""
        out = self.hf.model(inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=cache, use_cache=True)
        return out.last_hidden_state

    def logits(self, h):
        """Word logits through the LM's own (tied, frozen) output head, with Granite's scaling."""
        out = self.hf.lm_head(h)
        if self.markers is not None:
            out = out.index_copy(-1, self.marker_ids, F.linear(h, self.markers.to(h.dtype)).to(out.dtype))
        return out / self.logits_scaling

    def rope(self, ref, position_ids):
        return self.hf.model.rotary_emb(ref, position_ids)


# ---------- The action expert ----------
class ExpertLayer(nn.Module):
    def __init__(self, width, heads, kv_heads, head_dim, mlp):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.attn_norm, self.mlp_norm = nn.RMSNorm(width, eps=1e-6), nn.RMSNorm(width, eps=1e-6)
        self.q = nn.Linear(width, heads * head_dim, bias=False)
        self.k = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.v = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.o = nn.Linear(heads * head_dim, width, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(head_dim, eps=1e-6), nn.RMSNorm(head_dim, eps=1e-6)
        # The norms on what is read from the LM layer (section "What the action expert reads").
        self.read_k_norm, self.read_v_norm = nn.RMSNorm(head_dim, eps=1e-6), nn.RMSNorm(head_dim, eps=1e-6)
        self.gate = nn.Linear(width, mlp, bias=False)
        self.up = nn.Linear(width, mlp, bias=False)
        self.down = nn.Linear(mlp, width, bias=False)

    def read(self, k_lm, v_lm, cos, sin):
        """LM keys and values [B, L, kv, D] -> normalised, keys rotated, [B, kv, L, D]."""
        k = rotate(self.read_k_norm(k_lm).transpose(1, 2), cos, sin)
        return k, self.read_v_norm(v_lm).transpose(1, 2)

    def forward(self, x, k_lm, v_lm, cos, sin, mask, mod=None):
        """mod: None (plain stage 2b), or a callable mod(h, which) that applies the adaptive
        RMSNorm scale and shift to the rows it covers (which: 0 = attention norm, 1 = MLP norm)."""
        B, T, _ = x.shape
        h = self.attn_norm(x)
        if mod is not None:
            h = mod(h, 0)
        v = self.v(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        dt = v.dtype     # under autocast the norms may return float32; attention needs one dtype
        q = rotate(self.q_norm(self.q(h).view(B, T, self.heads, self.head_dim)).transpose(1, 2), cos, sin).to(dt)
        k = rotate(self.k_norm(self.k(h).view(B, T, self.kv_heads, self.head_dim)).transpose(1, 2), cos, sin).to(dt)
        k = torch.cat([k_lm.to(dt), k], dim=2)
        v = torch.cat([v_lm.to(dt), v], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.heads != self.kv_heads)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, self.heads * self.head_dim))
        h = self.mlp_norm(x)
        if mod is not None:
            h = mod(h, 1)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class ActionExpert(nn.Module):
    def __init__(self, n_layers, width, heads, kv_heads, head_dim, mlp):
        super().__init__()
        self.width = width
        self.action_in = nn.Linear(ACT_DIM, width)
        self.action_time = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.state_in = nn.Linear(STATE_DIM, width)    # the state is also added to every action token
        self.layers = nn.ModuleList(ExpertLayer(width, heads, kv_heads, head_dim, mlp) for _ in range(n_layers))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.action_out = nn.Linear(width, ACT_DIM)
        self.checkpoint = False     # recompute each layer in the backward pass (stage 3: 200 tokens, not 8)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def context(self, kv, positions, read_mask, rope, insulate=True):
        """What every Euler step reuses: each layer's normalised, rotated LM keys and values, and
        the part of the attention mask over them. kv is the LM's list of (keys, values)."""
        cos, sin = rope(kv[0][0], positions)
        out = []
        for layer, (k, v) in zip(self.layers, kv):
            if insulate:                       # knowledge insulation: the stop-gradient
                k, v = k.detach(), v.detach()
            out.append(layer.read(k, v, cos, sin))
        return dict(kv=out, read_mask=read_mask)

    def forward(self, ctx, x_tau, tau, state, act_pos, rope, video=None):
        """Velocity [B, chunk, 7] for noisy chunks x_tau at times tau [B].

        video (stage 3): a dict from VideoParts.tokens(): the video tokens, their positions and
        their adaptive-RMSNorm conditioning. They go after the action tokens. Action tokens never
        look at them, so the action velocity does not depend on them; they look at the prefix,
        the action tokens and each other. Then the return value is (velocity, extras), with the
        video rows' final hidden states and the residual stream of the video rows after the
        layers named in video["keep"]. video["stop_after"] ends the pass early (the self-flow
        teacher needs only its first layers)."""
        a = self.action_in(x_tau)
        t = S1.time_embedding(tau, self.width).to(a.dtype)[:, None].expand(-1, a.shape[1], -1)
        x = self.action_time(torch.cat([a, t], dim=-1)) + self.state_in(state)[:, None]
        B, A = x.shape[:2]
        rm = ctx["read_mask"]
        pos = act_pos
        if video is not None:
            x = torch.cat([x, video["x"].to(x.dtype)], dim=1)
            pos = torch.cat([act_pos, video["pos"]], dim=1)
        cos, sin = rope(x, pos)
        T = x.shape[1]
        # True = may look. Action tokens see the LM prefix (never FAST tokens or padding) and
        # every action token (bidirectional), never a video token. Video tokens see the prefix,
        # the action tokens and every video token.
        own = torch.ones(T, T, dtype=torch.bool, device=x.device)
        own[:A, A:] = False
        mask = torch.cat([rm[:, None, None, :].expand(B, 1, T, rm.shape[1]), own.expand(B, 1, T, T)], dim=-1)
        keep, feats = (video or {}).get("keep", ()), {}
        stop = (video or {}).get("stop_after", len(self.layers))
        for i, (layer, (k, v)) in enumerate(zip(self.layers, ctx["kv"])):
            if i == stop:
                break
            mod = video["mod"](i) if video is not None else None
            if self.checkpoint and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(layer, x, k, v, cos, sin, mask, mod, use_reentrant=False)
            else:
                x = layer(x, k, v, cos, sin, mask, mod)
            if i + 1 in keep:
                feats[i + 1] = x[:, A:]
        if video is None:
            return self.action_out(self.norm(x))
        if stop < len(self.layers):
            return None, dict(feats=feats)
        h = video["mod"](len(self.layers))(self.norm(x), 0)
        return self.action_out(h[:, :A]), dict(video_h=h[:, A:], feats=feats)


# ---------- Video prediction in the action expert (stage 3; pi-1, section 3.3) ----------
LAT_C, LAT_SIDE, LAT_PATCH = 16, 32, 4              # Wan 2.1 latent of one 256 x 256 frame: 16 x 32 x 32
N_PER_FRAME = (LAT_SIDE // LAT_PATCH) ** 2          # 64 tokens per frame, an 8 x 8 grid of 4 x 4 patches
PATCH_DIM = LAT_C * LAT_PATCH ** 2                  # 256 numbers per token
VIDEO_OFFSETS = (5, 10)                             # the predicted frames: t + 5 and t + 10 (1 and 2 s)
# Segments of the expert's sequence, each with its own time for the adaptive RMSNorm.
SEG_ACTION, SEG_CONTEXT, SEG_T, SEG_S = 0, 1, 2, 3


def patchify(z):
    """[B, F, 16, 32, 32] -> [B, F * 64, 256]: each frame cut into an 8 x 8 grid of 4 x 4 patches."""
    B, Fr, C, H, W = z.shape
    g, p = H // LAT_PATCH, LAT_PATCH
    return z.reshape(B, Fr, C, g, p, g, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, Fr * g * g, C * p * p)


def unpatchify(x, frames):
    B = x.shape[0]
    g, p = LAT_SIDE // LAT_PATCH, LAT_PATCH
    return x.reshape(B, frames, g, g, LAT_C, p, p).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, frames, LAT_C, LAT_SIDE, LAT_SIDE)


def sample_video_tau(n, generator, shift):
    """The video noise schedule: logit-normal(0, 1) shifted towards noise by `shift`,
    tau = sigmoid(N(0, 1) + log shift), the same as t -> shift t / (1 + (shift - 1) t).
    tau = 1 is noise. shift 3: median 0.75, 86% of draws above 0.5."""
    return torch.sigmoid(torch.randn(n, generator=generator) + math.log(shift))


class VideoParts(nn.Module):
    """What stage 3 adds to the action expert; nothing in it touches the action tokens unless
    action_adarms is on.

    video_in      Linear(256 -> width) on each 4 x 4 latent patch, plus a learned 8 x 8 spatial
                  embedding. Positions carry time: the clean current frame sits at p + 1 (with action
                  0), frame t + 5 at p + 6 and t + 10 at p + 11, so actions and video share one time axis.
    time_proj     one shared time projection, sinusoidal(tau) -> Linear -> SiLU -> Linear(width ->
                  6 width): a scale and a shift for the attention norm, the MLP norm and the final
                  norm. Each layer adds its own offsets (zero-initialised, pi-1). The last Linear is
                  zero-initialised too (adaLN-Zero, as in DiT), so at step 0 every adaptive norm is
                  the plain norm. Each token takes the scale and shift of its own time.
    video_out     Linear(width -> 256) after the expert's final norm, zero-initialised.
    rep_head      the self-flow projection head, MLP(width -> 2 width -> 2 width -> width), in REPA's shape
                  and with PyTorch's default init (a 0.02 init shrinks its output, and the cosine
                  loss's gradient grows as the output shrinks).
    lat_mean/std  per-channel statistics of the cached latents on the training split; the targets are
                  (z - mean) / std, so they have unit scale like the noise.
    """

    def __init__(self, width, n_layers, context=True, action_adarms=False, shift=3.0, mask_ratio=0.1):
        super().__init__()
        self.width, self.n_layers = width, n_layers
        self.context, self.action_adarms, self.shift, self.mask_ratio = context, action_adarms, shift, mask_ratio
        self.student_layer, self.teacher_layer = max(1, round(0.3 * n_layers)), max(1, round(0.7 * n_layers))
        self.video_in = nn.Linear(PATCH_DIM, width)
        self.spatial = nn.Parameter(torch.randn(N_PER_FRAME, width) * 0.02)
        self.time_proj = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 6 * width))
        self.offsets = nn.Parameter(torch.zeros(n_layers, 4, width))
        self.final_offset = nn.Parameter(torch.zeros(2, width))
        self.video_out = nn.Linear(width, PATCH_DIM)
        self.rep_head = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, 2 * width), nn.SiLU(),
                                      nn.Linear(2 * width, width))
        self.register_buffer("lat_mean", torch.zeros(LAT_C))
        self.register_buffer("lat_std", torch.ones(LAT_C))
        head = set(self.rep_head.modules())
        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in head:     # the head keeps PyTorch's own init, as REPA's does
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        for m in (self.time_proj[-1], self.video_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def normalise(self, z):
        """Cached latents (already scaled with Wan's constants) -> unit scale per channel."""
        sh = (1,) * (z.dim() - 3) + (LAT_C, 1, 1)
        return (z.float() - self.lat_mean.view(sh)) / self.lat_std.view(sh)

    def tokens(self, z_ctx, z_noisy, tau_seg, seg, act_pos, keep=(), stop_after=None):
        """The video part of the expert's sequence.
        z_ctx [B, 16, 32, 32] the clean current frame (or None); z_noisy [B, F, 16, 32, 32];
        tau_seg [B, 4] the time of each segment; seg [B, rows] the segment of each modulated row
        (the action rows first if action_adarms, then the video rows); act_pos [B, chunk]."""
        B = act_pos.shape[0]
        p = act_pos[:, :1]                     # = p + 1, the position of action 0
        xs, pos = [], []
        if z_ctx is not None:
            xs.append(self.video_in(patchify(z_ctx[:, None])) + self.spatial)
            pos.append(p.expand(B, N_PER_FRAME))
        if z_noisy is not None:
            Fr = z_noisy.shape[1]
            xs.append(self.video_in(patchify(z_noisy)) + self.spatial.repeat(Fr, 1))
            pos += [(p + o).expand(B, N_PER_FRAME) for o in VIDEO_OFFSETS[:Fr]]
        x = torch.cat(xs, 1) if xs else act_pos.new_zeros(B, 0, self.width, dtype=torch.float32)
        pos = torch.cat(pos, 1) if pos else act_pos[:, :0]
        temb = S1.time_embedding(tau_seg.reshape(-1), self.width).to(self.time_proj[0].weight.dtype)
        base = self.time_proj(temb).view(B, tau_seg.shape[1], 6, self.width)
        A = act_pos.shape[1]
        start = 0 if self.action_adarms else A
        idx = seg[:, :, None, None].expand(-1, -1, 2, self.width)

        def mod(i):
            if i < self.n_layers:
                off, lay = self.offsets[i], base[:, :, :4]
            else:
                off, lay = self.final_offset, base[:, :, 4:]

            def apply(h, which):
                j = 2 * which if i < self.n_layers else 0
                m = torch.gather(lay[:, :, j:j + 2] + off[j:j + 2], 1, idx).to(h.dtype)     # [B, rows, 2, width]
                hm = h[:, start:] * (1 + m[:, :, 0]) + m[:, :, 1]
                return torch.cat([h[:, :start], hm], 1) if start else hm
            return apply

        out = dict(x=x, pos=pos, mod=mod, keep=tuple(keep))
        if stop_after is not None:
            out["stop_after"] = stop_after
        return out


class EmaTeacher(nn.Module):
    """The self-flow teacher: an exponential moving average of the action expert and the video
    parts (Self-Flow keeps an EMA copy as the teacher). Never trained by the optimiser."""

    def __init__(self, vla):
        super().__init__()
        import copy
        self.expert, self.video = copy.deepcopy(vla.expert), copy.deepcopy(vla.video)
        self.expert.checkpoint = False
        for q in self.parameters():
            q.requires_grad_(False)

    def pairs(self, vla):
        return [(t, s) for m_t, m_s in ((self.expert, vla.expert), (self.video, vla.video))
                for t, s in zip(m_t.parameters(), m_s.parameters())]

    @torch.no_grad()
    def update(self, vla, decay):
        t, s = zip(*self.pairs(vla))
        torch._foreach_lerp_(list(t), list(s), 1.0 - decay)


# ---------- The direct action loss on the vision encoder (pi-1, section 3.1) ----------
class VitActionHead(nn.Module):
    """Predicts the normalised action chunk from the vision encoder's patch features: one learned
    query attends over the 256 patch features (attention pooling, as in SigLIP's own pooling head),
    then LayerNorm and an MLP give CHUNK x ACT_DIM numbers.

    Instruction conditioning (21 Dec 2026; train.py --vit-head-text). Without the instruction the
    head can only guess which object a frame's actions go for, so part of its loss is noise. With
    text, the query becomes query + text_in(the instruction's SigLIP 2 text embedding); a sample
    without an embedding (none cached, or dropped in training) gets query + null_text. text_in and
    null_text start at zero, so a fresh or an older head (load_weights) works exactly as before
    until they train; they are made under their own random state, so every other part starts as
    without them. forward(feats) with no text is the unconditioned head."""

    def __init__(self, width, heads=8, hidden=1024, text_dim=TEXT_DIM):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, CHUNK * ACT_DIM))
        # Start near the zero action, the middle of the normalised range. Small, not zero, weights:
        # a zero last layer would pass no gradient back to the pooling or the vision encoder.
        nn.init.normal_(self.mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)
        with torch.random.fork_rng(devices=[]):
            self.text_in = nn.Linear(text_dim, width)
        nn.init.zeros_(self.text_in.weight)
        nn.init.zeros_(self.text_in.bias)
        self.null_text = nn.Parameter(torch.zeros(width))

    def forward(self, feats, text=None, has_text=None):
        """text: None (no conditioning), or [B, 768] embeddings with has_text [B] (False: use the
        null vector for that sample)."""
        q = self.query.expand(feats.shape[0], -1, -1)
        if text is not None:
            t = self.text_in(text.to(self.text_in.weight.dtype))
            if has_text is not None:
                t = torch.where(has_text.to(t.device).bool()[:, None], t, self.null_text.to(t.dtype).expand_as(t))
            q = q + t[:, None].to(q.dtype)
        pooled, _ = self.attn(q.to(feats.dtype), feats, feats, need_weights=False)
        return self.mlp(self.norm(pooled[:, 0])).view(-1, CHUNK, ACT_DIM)


# ---------- The whole model ----------
class VLA(nn.Module):
    """stage "2a": vision encoder, projector, LM. stage "2b": also the state token, the FAST parts
    and the action expert."""

    def __init__(self, vision, projector, lm, expert_mlp=None, expert_width=EXPERT_WIDTH,
                 expert_heads=EXPERT_HEADS, action_parts=False, video=None, value=None):
        super().__init__()
        self.vision, self.projector, self.lm = vision, projector, lm
        self.action_parts = action_parts
        self.video = self.value = None
        if action_parts:
            H = lm.width
            self.state_lm = nn.Linear(STATE_DIM, H)
            self.fast_embed = nn.Embedding(FAST_CLASSES, H)
            self.fast_head = nn.Linear(H, FAST_CLASSES)
            self.expert = ActionExpert(lm.n_layers, expert_width, expert_heads, lm.kv_heads, lm.head_dim, expert_mlp)
            vw = vision.config.hidden_size
            self.vit_head = VitActionHead(vw, heads=8 if vw % 8 == 0 else 1)
            if video is not None:
                # Drawn from its own seed, and the global random state is put back afterwards, so
                # every other part starts exactly as in a plain stage-2b run with the same seed.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(1234)
                    self.video = VideoParts(expert_width, lm.n_layers, **video)
            if value is not None:      # stage 4's value expert (stage4.py), from its own seed too
                import stage4
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(4321)
                    self.value = stage4.build_value(lm, value)

    # -- parameter groups
    def parts(self) -> dict:
        """Every parameter in exactly one group. word_table never trains; markers (--think-rows) are the
        rows that stand in for a few of its rows, and do."""
        table, marks = self.lm.word_table, self.lm.markers
        d = dict(word_table=[table],
                 lm=[p for p in self.lm.parameters() if p is not table and p is not marks],
                 vision=list(self.vision.parameters()),
                 projector=list(self.projector.parameters()))
        if marks is not None:
            d["markers"] = [marks]
        if self.action_parts:
            d.update(state=list(self.state_lm.parameters()),
                     fast=list(self.fast_embed.parameters()) + list(self.fast_head.parameters()),
                     expert=list(self.expert.parameters()),
                     vit_head=list(self.vit_head.parameters()))
        if self.video is not None:
            d["video"] = list(self.video.parameters())
        if self.value is not None:
            d["value"] = list(self.value.parameters())
        n_all = sum(1 for _ in self.parameters())
        assert sum(len(v) for v in d.values()) == n_all, "a parameter is in no group, or in two"
        return d

    # -- initialisation of the new parts that sit in the LM's input
    @torch.no_grad()
    def match_input_scale(self, which=("projector", "state", "fast")):
        """Start the new tokens in the LM's input at the size of its word vectors: the root mean
        square of the word table. The projector's last layer is rescaled so its output has that
        size (its input is LayerNorm-ed, so this does not depend on the data); the state token and
        FAST embedding are drawn at that size. Granite then multiplies every input vector by 12."""
        rms = self.lm.word_table.float().pow(2).mean().sqrt().item()
        if "projector" in which:
            g = torch.Generator().manual_seed(0)
            x = torch.randn(8, self.projector.grid ** 2, self.projector.norm.normalized_shape[0], generator=g)
            x = x.to(self.projector.fc1.weight.device, self.projector.fc1.weight.dtype)
            got = self.projector(x).float().pow(2).mean().sqrt().item()
            self.projector.fc2.weight.mul_(rms / got)
            self.projector.fc2.bias.mul_(rms / got)
        if self.action_parts and "state" in which:
            nn.init.normal_(self.state_lm.weight, std=rms / STATE_DIM ** 0.5)
            nn.init.zeros_(self.state_lm.bias)
        if self.action_parts and "fast" in which:
            nn.init.normal_(self.fast_embed.weight, std=rms)
            nn.init.normal_(self.fast_head.weight, std=0.02)
            nn.init.zeros_(self.fast_head.bias)
        return rms

    # -- the LM's input
    def vision_features(self, images, train_vision=True):
        """SigLIP's patch features [B, 256, width]. train_vision=False runs it without a graph, so
        nothing reaches it and its activations are not kept."""
        ctx = contextlib.nullcontext() if train_vision else torch.no_grad()
        with ctx:
            return self.vision(pixel_values=prepare_image(images)).last_hidden_state

    def image_tokens(self, images, train_vision=True):
        return self.projector(self.vision_features(images, train_vision))

    def lm_inputs(self, b, train_vision=True, img=None):
        """Word vectors, with the 64 image tokens at positions 1 ... 64, the state token and the
        FAST tokens put in at their slots (batches.py builds the slots). img: image tokens already
        made (the gate's word-by-word decoding reuses them)."""
        emb = self.lm.embed(b["ids"])
        img = (img if img is not None else self.image_tokens(b["image"], train_vision)).to(emb.dtype)
        emb = torch.cat([emb[:, :1], img, emb[:, 1 + N_IMAGE:]], dim=1)
        kind = b["kind"][..., None]
        if self.action_parts and "state" in b:
            emb = torch.where(kind == KIND_STATE, self.state_lm(b["state"]).to(emb.dtype)[:, None], emb)
        if self.action_parts and "fast_code" in b:
            emb = torch.where(kind == KIND_FAST, self.fast_embed(b["fast_code"].clamp(min=0)).to(emb.dtype), emb)
        return emb

    # -- losses. Each returns sums and counts; the caller divides by the counts of the whole batch,
    #    so the result does not depend on how a batch is split into micro-batches.
    def text_loss(self, b, train_vision=True):
        emb = self.lm_inputs(b, train_vision)
        h, _ = self.lm(emb, b["attn"], b["pos"])
        sel = b["text_tgt"] >= 0
        s, correct = word_ce(self.lm, h[sel], b["text_tgt"][sel])
        return dict(text_sum=s, text_n=int(sel.sum()), text_correct=correct)

    def vit_text(self, b, null=False):
        """The ViT head's text inputs for a batch: (embeddings, has_text). A batch without them
        (or null=True) gets the null vector for every sample."""
        B = b["image"].shape[0]
        dev = self.vit_head.text_in.weight.device
        if null or "text_emb" not in b:
            return torch.zeros(B, self.vit_head.text_in.in_features, device=dev), torch.zeros(B, dtype=torch.bool, device=dev)
        return b["text_emb"].float(), b["has_text"].bool()

    def robot_loss(self, b, generator, train_vision=True, insulate=True, vit=True, video_gen=None, teacher=None,
                   self_flow=True, vit_text=False, vit_null=False):
        """FAST and flow terms, and (vit=True) the ViT action head's l1 term: the summed absolute
        error over the valid chunk steps, averaged over the 7 action numbers (vit_sum; its count
        is flow_n). One vision pass feeds both the projector and the head. vit_text: condition the
        head on the batch's instruction embeddings (text_emb, has_text); vit_null (validation): also
        the head's error with the null vector for every sample (vit_null_sum).
        With video parts and a batch that carries latents (stage 3), the same expert pass also
        predicts the future latents: video_sum / video_n, its split by action noise level
        (video_bin_sum / video_bin_n), and with a teacher and self_flow the self-flow term
        (selfflow_sum, over the same video_n). The action terms come out the same as without video:
        the action tokens never see the video tokens, and the video draws use video_gen."""
        feats = self.vision_features(b["image"], train_vision)
        emb = self.lm_inputs(b, img=self.projector(feats))
        h, kv = self.lm(emb, b["attn"], b["pos"], capture=True)
        sel = b["fast_tgt"] >= 0
        out = dict(fast_n=int(sel.sum()))
        logits = self.fast_head(h[sel]).float()
        tgt = b["fast_tgt"][sel]
        out["fast_sum"] = F.cross_entropy(logits, tgt, reduction="sum") if out["fast_n"] else h.sum() * 0
        out["fast_correct"] = int((logits.argmax(-1) == tgt).sum())
        if "reason_tgt" in b:      # stage 4: the written reasoning text, as the image-text answers
            rsel = b["reason_tgt"] >= 0
            out["reason_n"] = int(rsel.sum())
            out["reason_sum"], out["reason_correct"] = word_ce(self.lm, h[rsel], b["reason_tgt"][rsel])
        ctx = self.expert.context(kv, b["pos"], b["read_mask"], self.lm.rope, insulate=insulate)
        use_video = self.video is not None and "latents" in b and video_gen is not None
        out.update(self.flow_terms(ctx, b, generator, video_gen if use_video else None,
                                   teacher=teacher if self_flow else None, kv=kv))
        if vit:
            vit_err = lambda pred: ((pred.float() - b["actions"].float()).abs().mean(-1) * b["action_mask"].float()).sum()
            out["vit_sum"] = vit_err(self.vit_head(feats, *self.vit_text(b)) if vit_text else self.vit_head(feats))
            if vit_text and vit_null:
                out["vit_null_sum"] = vit_err(self.vit_head(feats, *self.vit_text(b, null=True)))
        else:
            out["vit_sum"] = h.sum() * 0
        return out

    def flow_terms(self, ctx, b, generator, video_gen=None, teacher=None, kv=None, tau=None, noise=None):
        actions, mask = b["actions"], b["action_mask"].float()
        B = actions.shape[0]
        if noise is None:
            noise = torch.randn(actions.shape, generator=generator).to(actions.device)
        if tau is None:
            tau = S1.sample_tau(B, generator).to(actions.device)
        t = tau[:, None, None]
        x_tau = t * noise + (1 - t) * actions
        # Only the samples with latents (has_video) run the video tokens and the teacher; the others
        # take the plain action pass. A micro-batch with no such sample is plain 2b exactly, bit for bit.
        has = b["has_video"].to(actions.device).bool() if video_gen is not None else None
        if video_gen is None or not bool(has.any()):
            v = self.action_velocity(ctx, x_tau, tau, b)
            err = ((v.float() - (noise - actions)) ** 2).mean(-1)
            return dict(flow_sum=(err * mask).sum(), flow_n=float(mask.sum()))
        if bool(has.all()):
            v, vl = self.video_pass(ctx, x_tau, tau, b, video_gen, teacher, kv)
        else:
            iv, ip = has.nonzero().squeeze(1), (~has).nonzero().squeeze(1)
            v_p = self.action_velocity(_ctx_rows(ctx, ip), x_tau[ip], tau[ip], _rows(b, ip))
            v_v, vl = self.video_pass(_ctx_rows(ctx, iv), x_tau[iv], tau[iv], _rows(b, iv), video_gen, teacher,
                                      None if kv is None else [(k[iv], w[iv]) for k, w in kv])
            v = torch.cat([v_p, v_v.to(v_p.dtype)])[torch.argsort(torch.cat([ip, iv]))]
        err = ((v.float() - (noise - actions)) ** 2).mean(-1)
        out = dict(flow_sum=(err * mask).sum(), flow_n=float(mask.sum()))
        out.update(vl)
        return out

    def action_velocity(self, ctx, x_tau, tau, b):
        """The action expert's velocity with no video tokens (plain 2b, or the action rows' adaptive
        norms alone with --action-adarms)."""
        if self.video is not None and self.video.action_adarms:
            return self.expert(ctx, x_tau, tau, b["state"], b["act_pos"], self.lm.rope, video=self.action_mods(tau, b))[0]
        return self.expert(ctx, x_tau, tau, b["state"], b["act_pos"], self.lm.rope)

    def video_pass(self, ctx, x_tau, tau, b, video_gen, teacher=None, kv=None):
        """One expert pass over the action and video tokens of samples that all have latents.
        Returns the action velocity and the video terms (and the self-flow term with a teacher)."""
        vd = self.video_draws(b, video_gen, dual=teacher is not None)
        vid = self.video_inputs(b, vd, tau, keep=(self.video.student_layer,) if teacher is not None else ())
        v, extra = self.expert(ctx, x_tau, tau, b["state"], b["act_pos"], self.lm.rope, video=vid)
        vl = self.video_loss(extra, vd, tau)
        vl.pop("video_pred")
        if teacher is not None:
            vl["selfflow_sum"] = self.self_flow(teacher, kv, b, vd, tau, x_tau, extra)
        return v, vl

    # -- stage 3: the video part of the expert's pass
    def action_mods(self, tau, b):
        """With --action-adarms and no video tokens: only the action rows' adaptive norms."""
        B, A = b["act_pos"].shape
        tau_seg = torch.stack([tau, tau.new_zeros(B), tau, tau], 1)
        seg = torch.full((B, A), SEG_ACTION, dtype=torch.long, device=tau.device)
        return self.video.tokens(None, None, tau_seg, seg, b["act_pos"])

    def video_draws(self, b, gen, dual=False, tau_t=None):
        """The video noise, times and (dual=True, for self-flow) the tokens that take the second
        time, all from the video generator. Each sample has its own times, independent of the
        action time. Latents are normalised here: ctx is the current frame, x the targets."""
        z = self.video.normalise(b["latents"])          # [B, 1 + F, 16, 32, 32]
        x = z[:, 1:]
        B, Fr = x.shape[:2]
        dev = x.device
        noise = torch.randn(x.shape, generator=gen).to(dev)
        t = sample_video_tau(B, gen, self.video.shift).to(dev) if tau_t is None else tau_t
        s = sample_video_tau(B, gen, self.video.shift).to(dev)
        n_tok = Fr * N_PER_FRAME
        second = (torch.rand(B, n_tok, generator=gen) < self.video.mask_ratio).to(dev)
        if not dual:
            second = torch.zeros_like(second)
        tau_tok = torch.where(second, s[:, None], t[:, None])                     # [B, tokens]
        tau_px = unpatchify(tau_tok[:, :, None].expand(-1, -1, PATCH_DIM), Fr)    # each token's time on its patch
        x_noisy = tau_px * noise + (1 - tau_px) * x
        return dict(ctx=z[:, 0] if self.video.context else None, x=x, noise=noise, t=t, s=s, second=second,
                    x_noisy=x_noisy, has=b["has_video"].to(dev).float())

    def video_inputs(self, b, vd, tau_a, keep=(), stop_after=None, x_noisy=None, second=None, t=None, parts=None):
        parts = parts if parts is not None else self.video
        B, A = b["act_pos"].shape
        second = vd["second"] if second is None else second
        t = vd["t"] if t is None else t
        tau_seg = torch.stack([tau_a, tau_a.new_zeros(B), t, vd["s"]], 1)
        rows = [torch.full((B, A), SEG_ACTION, dtype=torch.long, device=tau_a.device)] if parts.action_adarms else []
        if vd["ctx"] is not None:
            rows.append(torch.full((B, N_PER_FRAME), SEG_CONTEXT, dtype=torch.long, device=tau_a.device))
        rows.append(torch.where(second, SEG_S, SEG_T).long())
        return parts.tokens(vd["ctx"], vd["x_noisy"] if x_noisy is None else x_noisy, tau_seg, torch.cat(rows, 1),
                            b["act_pos"], keep=keep, stop_after=stop_after)

    def video_target_rows(self, h, vd):
        """The rows of the predicted frames (not the clean context frame)."""
        return h[:, N_PER_FRAME:] if vd["ctx"] is not None else h

    def video_loss(self, extra, vd, tau_a, edges=(0.25, 0.5, 0.75)):
        pred = self.video.video_out(self.video_target_rows(extra["video_h"], vd)).float()   # [B, tokens, 256]
        target = patchify(vd["noise"] - vd["x"])
        per_tok = ((pred - target) ** 2).mean(-1)                                           # [B, tokens]
        has = vd["has"]
        tok = per_tok.shape[1]
        out = dict(video_sum=(per_tok.sum(1) * has).sum(), video_n=float(has.sum()) * tok)
        bins = torch.bucketize(tau_a.float(), torch.tensor(edges, device=tau_a.device))
        per_sample = per_tok.detach().sum(1) * has
        out["video_bin_sum"] = torch.zeros(len(edges) + 1, device=has.device).index_add_(0, bins, per_sample)
        out["video_bin_n"] = torch.zeros(len(edges) + 1, device=has.device).index_add_(0, bins, has * tok)
        out["video_pred"] = pred
        return out

    def self_flow(self, teacher, kv, b, vd, tau_a, x_tau, extra):
        """Self-Flow (Chefer et al. 2026): the student sees the video tokens at two noise levels
        (a share of them at s, the rest at t); the EMA teacher sees every video token at the
        cleaner level, min(t, s). The student's residual stream after layer 0.3 L, through the
        projection head, is pulled towards the teacher's after layer 0.7 L by cosine similarity,
        on the predicted frames' tokens. Returns the summed (1 - cosine), over the same tokens as
        video_sum; the 1 does not change the gradient and keeps the logged number above zero."""
        tmin = torch.minimum(vd["t"], vd["s"])
        x_clean = tmin[:, None, None, None, None] * vd["noise"] + (1 - tmin[:, None, None, None, None]) * vd["x"]
        with torch.no_grad():
            t_ctx = teacher.expert.context(kv, b["pos"], b["read_mask"], self.lm.rope, insulate=True)
            vid = self.video_inputs(b, vd, tau_a, keep=(teacher.video.teacher_layer,), stop_after=teacher.video.teacher_layer,
                                    x_noisy=x_clean, second=torch.zeros_like(vd["second"]), t=tmin, parts=teacher.video)
            _, ex_t = teacher.expert(t_ctx, x_tau, tau_a, b["state"], b["act_pos"], self.lm.rope, video=vid)
            target = self.video_target_rows(ex_t["feats"][teacher.video.teacher_layer], vd).float()
        student = self.video.rep_head(self.video_target_rows(extra["feats"][self.video.student_layer], vd)).float()
        cos = F.cosine_similarity(student, target, dim=-1)                                  # [B, tokens]
        return ((1 - cos).sum(1) * vd["has"]).sum()

    @torch.no_grad()
    def video_eval(self, b, gen):
        """Validation of the video part, on samples with latents, with fixed draws from gen: the
        video loss with the actions noised as in training, with clean actions (tau = 0) and with
        pure-noise actions (tau = 1), all at the same video noise; and the one-step estimate of
        the clean future, x_hat = z_tau - tau * v_hat, against x, next to the error of copying
        the current frame (architecture.md 7.5, checks 5 and 6). Sums and token counts."""
        emb = self.lm_inputs(b)
        _, kv = self.lm(emb, b["attn"], b["pos"], capture=True)
        ctx = self.expert.context(kv, b["pos"], b["read_mask"], self.lm.rope)
        actions = b["actions"]
        B = actions.shape[0]
        noise = torch.randn(actions.shape, generator=gen).to(actions.device)
        tau = S1.sample_tau(B, gen).to(actions.device)
        vd = self.video_draws(b, gen)
        out = {}
        for name, ta in (("video", tau), ("video_clean_actions", torch.zeros_like(tau)),
                         ("video_noise_actions", torch.ones_like(tau))):
            t = ta[:, None, None]
            x_tau = t * noise + (1 - t) * actions
            _, extra = self.expert(ctx, x_tau, ta, b["state"], b["act_pos"], self.lm.rope,
                                   video=self.video_inputs(b, vd, ta))
            o = self.video_loss(extra, vd, ta)
            out[name] = o["video_sum"]
            if name == "video":
                out["video_n"] = o["video_n"]
                tv = vd["t"][:, None, None, None, None]
                x_hat = vd["x_noisy"] - tv * unpatchify(o["video_pred"], vd["x"].shape[1])
                has = vd["has"][:, None]
                out["x0_sum"] = (((x_hat - vd["x"]) ** 2).flatten(2).mean(-1) * has).sum()
                z_now = self.video.normalise(b["latents"])[:, :1]
                out["copy_sum"] = (((z_now - vd["x"]) ** 2).flatten(2).mean(-1) * has).sum()
                out["frames_n"] = float(vd["has"].sum()) * vd["x"].shape[1]
        return out

    # -- run time
    @torch.no_grad()
    def prefix_context(self, b):
        """One LM pass over the prefix; returns what the Euler steps reuse. b may hold FAST
        tokens; the read mask keeps the expert on the prefix either way."""
        emb = self.lm_inputs(b)
        _, kv = self.lm(emb, b["attn"], b["pos"], capture=True)
        return self.expert.context(kv, b["pos"], b["read_mask"], self.lm.rope)

    @torch.no_grad()
    def sample_actions(self, b, noise, steps=10, ctx=None):
        ctx = ctx if ctx is not None else self.prefix_context(b)
        vel = _Velocity(self, b)
        return S1.sample_actions(vel, ctx, noise, steps=steps)


class _Velocity:
    """Lets the stage-1 Euler sampler call the action expert: S1.sample_actions(model, prefix,
    noise, steps) calls model.velocity(prefix, x, tau)."""

    def __init__(self, vla, b):
        self.vla, self.b = vla, b

    def velocity(self, ctx, x, tau):
        """No video tokens at run time (pi-1, section 3.3)."""
        return self.vla.action_velocity(ctx, x, tau, self.b)


KIND_TEXT, KIND_IMAGE, KIND_STATE, KIND_FAST, KIND_PAD = 0, 1, 2, 3, 4
_ROW_KEYS = ("state", "act_pos", "latents", "has_video", "pos", "read_mask", "actions", "action_mask")


def _rows(b, idx):
    """The given samples of a robot batch (the keys the expert and the video parts read)."""
    return {k: b[k][idx] for k in _ROW_KEYS if k in b}


def _ctx_rows(ctx, idx):
    return dict(kv=[(k[idx], v[idx]) for k, v in ctx["kv"]], read_mask=ctx["read_mask"][idx])


def _ce_piece(lm, h, tgt):
    logits = lm.logits(h).float()
    return torch.stack([F.cross_entropy(logits, tgt, reduction="sum"), (logits.argmax(-1) == tgt).sum().float()])


def word_ce(lm, h, tgt, piece=2048):
    """Summed cross-entropy over the word vocabulary at the selected positions, and the number of
    correct top-1 guesses. Done in pieces of 2,048 positions, each recomputed in the backward pass,
    so a batch of long captions never holds all its 152k-wide logits at once."""
    from torch.utils.checkpoint import checkpoint
    total, correct = h.sum() * 0, 0
    for i in range(0, h.shape[0], piece):
        hi, ti = h[i:i + piece], tgt[i:i + piece]
        out = checkpoint(_ce_piece, lm, hi, ti, use_reentrant=False) if torch.is_grad_enabled() else _ce_piece(lm, hi, ti)
        total = total + out[0]
        correct += int(out[1].item())
    return total, correct


# ---------- Building ----------
def tiny_configs(lm_key):
    """Small random configs of the same classes, for tests on a laptop. The vocabulary stays at
    full size so the real tokenizer can be used."""
    from transformers import GraniteMoeHybridConfig, Qwen3Config, SiglipVisionConfig
    if lm_key == "qwen3":
        lm = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=151936, tie_word_embeddings=True,
                         rope_theta=1_000_000, max_position_embeddings=2048)
    else:
        lm = GraniteMoeHybridConfig(hidden_size=64, intermediate_size=128, shared_intermediate_size=128,
                                    num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                    vocab_size=100352, tie_word_embeddings=True, num_local_experts=0,
                                    num_experts_per_tok=0, layer_types=["attention"] * 4,
                                    embedding_multiplier=12.0, residual_multiplier=0.22,
                                    attention_multiplier=1 / 16, logits_scaling=8.0, rope_theta=10_000_000,
                                    position_embedding_type="rope", max_position_embeddings=2048)
    vision = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                image_size=IMAGE_SIDE, patch_size=16)
    return lm, vision


def configs(lm_key, tiny=False):
    from transformers import AutoConfig, SiglipVisionConfig
    if tiny:
        lm, vision = tiny_configs(lm_key)
    else:
        repo = LMS[lm_key]["repo"]
        lm = AutoConfig.from_pretrained(repo, revision=REVISIONS[repo])
        vision = SiglipVisionConfig.from_pretrained(VISION_REPO, revision=REVISIONS[VISION_REPO])
    vision.vision_use_head = False     # the pooling head is not used (pilot: set on the config, not as a keyword)
    lm.use_cache = False
    return lm, vision


def build(lm_key, stage, weights="hub", tiny=False, meta=False, seed=0, video=None, value=None, think_rows=False):
    """think_rows: <think> and </think> get trainable rows of their own (THINK_ROWS; Qwen3 only).
    weights: "hub" (pretrained LM and vision encoder, strictly checked), or "random".
    meta=True builds shapes only (to count parameters without memory or downloads).
    video: None, or the VideoParts settings (stage 2b only; stage 3 of the plan).
    value: None, or the value expert's settings (value_settings; stage 4 of the plan)."""
    from transformers import AutoModelForCausalLM, SiglipVisionModel
    if lm_key not in LMS:
        raise ValueError(f"unknown --lm {lm_key}; choose from {', '.join(LMS)}")
    lm_cfg, v_cfg = configs(lm_key, tiny)
    hub = weights == "hub" and not tiny and not meta
    torch.manual_seed(seed)
    with torch.device("meta") if meta else contextlib.nullcontext():
        if hub:
            repo = LMS[lm_key]["repo"]
            hf, info = AutoModelForCausalLM.from_pretrained(repo, revision=REVISIONS[repo], dtype=torch.float32,
                                                            attn_implementation="sdpa", output_loading_info=True)
            bad = {k: v for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
            if bad:
                raise RuntimeError(f"the LM did not load cleanly: {bad}")
            vision, info = SiglipVisionModel.from_pretrained(VISION_REPO, revision=REVISIONS[VISION_REPO], config=v_cfg,
                                                             dtype=torch.float32, attn_implementation="sdpa",
                                                             output_loading_info=True)
            # The file also holds the text tower and the pooling head, which are not used.
            unexpected = [k for k in info["unexpected_keys"] if not k.startswith(("text_model.", "vision_model.head.", "logit_"))]
            if info["missing_keys"] or unexpected or info.get("mismatched_keys"):
                raise RuntimeError(f"the vision encoder did not load cleanly: missing {info['missing_keys']}, "
                                   f"unexpected {unexpected}, mismatched {info.get('mismatched_keys')}")
        else:
            hf = AutoModelForCausalLM.from_config(lm_cfg, dtype=torch.float32, attn_implementation="sdpa")
            vision = SiglipVisionModel._from_config(v_cfg, dtype=torch.float32, attn_implementation="sdpa")
        hf.config.use_cache = False
        lm = LanguageModel(hf, THINK_ROWS.values() if think_rows else ())
        projector = MergeProjector(v_cfg.hidden_size, v_cfg.image_size // v_cfg.patch_size, lm.width)
        if tiny:
            ew, eh, emlp = 32, lm.heads, 64
        else:
            ew, eh, emlp = EXPERT_WIDTH, EXPERT_HEADS, LMS[lm_key]["expert_mlp"]
        vla = VLA(vision, projector, lm, expert_mlp=emlp, expert_width=ew, expert_heads=eh,
                  action_parts=stage == "2b", video=video if stage == "2b" else None,
                  value=value if stage == "2b" else None)
    if meta:
        return vla
    if tiny:
        # The word table is also the output head and never trains. Drawn at the usual 0.02, a small
        # random model's logits barely move and the text loss can hardly fall in a laptop test, so
        # we draw it at a scale that gives logits of about unit size. The real tables are trained.
        with torch.no_grad():
            lm.word_table.normal_(0, lm.logits_scaling / lm.width ** 0.5)
    vla.float()
    lm.init_markers()
    vla.match_input_scale()
    assert lm.word_table.data_ptr() == hf.lm_head.weight.data_ptr(), "the word table and output head should be one tensor"
    return vla


def fetch(lm_key):
    """Download the pinned files that build(weights="hub") and the tokenizer read, into the
    Hugging Face cache, without loading them. For a machine with internet, before jobs that run
    with HF_HUB_OFFLINE=1."""
    from huggingface_hub import snapshot_download
    for repo in (LMS[lm_key]["repo"], VISION_REPO):
        snapshot_download(repo, revision=REVISIONS[repo], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


# Keys a checkpoint from before 21 Dec 2026 lacks: the ViT head's instruction parts.
OPTIONAL_KEYS = ("vit_head.text_in.weight", "vit_head.text_in.bias", "vit_head.null_text")
MARKERS_KEY = "lm.markers"       # only in a run with --think-rows


def check_markers(vla, limit=0.999):
    """Stops a run whose model cannot tell one of its own rows from another token's."""
    if vla.lm.markers is None:
        return
    u = F.normalize(vla.lm.rows(), dim=-1)
    for i in vla.lm.marker_ids.tolist():
        near = int((u @ u[i] > limit).sum())
        if near != 1:
            raise SystemExit(f"token {i} has the same word vector as {near - 1} others")


def load_weights(vla, state_dict) -> list:
    """load_state_dict, strictly, except for OPTIONAL_KEYS: an older checkpoint has no
    instruction parts in its ViT head, and those keep their zero start, with which the head works
    exactly as the unconditioned one. Every other missing or unexpected key is still an error.
    Returns the keys that were filled in."""
    own = vla.state_dict()
    filled = [k for k in OPTIONAL_KEYS if k in own and k not in state_dict]
    if filled:
        state_dict = {**state_dict, **{k: own[k] for k in filled}}
    vla.load_state_dict(state_dict, strict=True)
    return filled


def apply_ema(vla, ema: dict) -> int:
    """Put the evaluation EMA weights that train.py --eval-ema saves in final.pt ("ema": parameter
    name -> tensor) into the model, in place of the raw weights. Every name must be one of the
    model's; the rest (the word table, buffers) stay as loaded. Returns the number of tensors."""
    own = vla.state_dict()
    unknown = [k for k in ema if k not in own]
    if unknown:
        raise ValueError(f"EMA weights the model does not have: {unknown[:5]}")
    vla.load_state_dict({**own, **{k: v.to(own[k].dtype) for k, v in ema.items()}}, strict=True)
    return len(ema)


def count_parts(vla) -> dict:
    n = lambda ps: sum(p.numel() for p in ps)
    d = {k: n(v) for k, v in vla.parts().items()}
    d["total"] = sum(d.values())
    return d


def video_settings(a):
    """The VideoParts settings of build() from a run's settings (train.py's arguments, or the
    "args" dict a checkpoint holds), or None for a run without video."""
    a = a if isinstance(a, dict) else vars(a)
    if not a.get("video"):
        return None
    return dict(context=not a.get("no_video_context", False), action_adarms=bool(a.get("action_adarms", False)),
                shift=a.get("video_shift", 3.0), mask_ratio=a.get("video_mask_ratio", 0.1))


def value_settings(a):
    """The value expert's settings of build() from a run's settings, or None for a run without one."""
    a = a if isinstance(a, dict) else vars(a)
    return dict(width=a.get("value_width", 512), mlp=a.get("value_mlp", 1536)) if a.get("value") else None


def compile_layers(vla, dynamic=True):
    """torch.compile every LM layer and every action-expert layer, each on its own and in place
    (Module.compile), so parameter names, state_dict and checkpoints stay exactly as without it.
    dynamic=True: one graph for every sequence length (image-text batches vary in length)."""
    # Each layer is compiled again, once, per state it meets: with and without gradients, before and
    # after its group starts training, with and without an attention mask. That can pass the default
    # limit of 8 graphs per function, after which it would run uncompiled.
    cfg = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(cfg, name):
            setattr(cfg, name, max(getattr(cfg, name), 64))
    # A setting holds for this thread only, and the backward pass recomputes the checkpointed layers in
    # autograd's own thread: there the limit was still 8, and a layer past it ran uncompiled, which no
    # longer matches its forward pass (CheckpointError). So raise the default, which every thread reads.
    entry = getattr(cfg, "_config", {}).get("recompile_limit")
    if entry is not None and isinstance(getattr(entry, "default", None), int):
        entry.default = max(entry.default, 64)
    mods = list(vla.lm.hf.model.layers)
    if vla.action_parts:
        mods += list(vla.expert.layers)
    for m in mods:
        m.compile(dynamic=dynamic)
    return len(mods)


def enable_checkpointing(vla):
    """Recompute activations in the LM and the vision encoder (the pilot's setting)."""
    kw = dict(gradient_checkpointing_kwargs={"use_reentrant": False})
    vla.lm.hf.gradient_checkpointing_enable(**kw)
    vla.vision.gradient_checkpointing_enable(**kw)
