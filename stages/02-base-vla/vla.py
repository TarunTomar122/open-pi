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
                  section 3.1: an action loss on the vision encoder itself). It sees the image
                  only, and its gradient reaches the vision encoder and nothing else.
  action expert   one layer per LM layer (28 for Qwen3, 40 for Granite), width 1,024, 16 query
                  heads of size 128 and as many key-value heads as the LM. Each layer's attention
                  reads the keys and values of the LM layer at the same depth, side by side with
                  its own, as in pi-0. Its 8 action tokens see the LM's prefix (image, prompt,
                  state token) and each other, never the FAST tokens. Its output is the
                  flow-matching velocity of the 8 x 7 action chunk.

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


# ---------- The language model, with read access to each layer's keys and values ----------
class LanguageModel(nn.Module):
    """A Hugging Face causal LM with forward hooks that hand out each layer's keys (after the key
    norm if there is one, before the rotation) and values, as [B, L, kv heads, head size]."""

    def __init__(self, hf):
        super().__init__()
        self.hf = hf
        c = hf.config
        self.n_layers, self.width = c.num_hidden_layers, c.hidden_size
        self.heads, self.kv_heads = c.num_attention_heads, c.num_key_value_heads
        self.head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.logits_scaling = float(getattr(c, "logits_scaling", 1.0))   # Granite divides its logits by 8
        self._kv = None
        for i, layer in enumerate(hf.model.layers):
            attn = layer.self_attn
            if attn is None:
                raise ValueError(f"layer {i} has no attention (a Mamba layer); only attention layers can be read")
            key = attn.k_norm if hasattr(attn, "k_norm") else attn.k_proj
            key.register_forward_hook(self._hook(i, 0))
            attn.v_proj.register_forward_hook(self._hook(i, 1))

    def _hook(self, i, which):
        def hook(module, inputs, out):
            # Only during the forward pass that asked for it: gradient checkpointing runs each
            # layer again during the backward pass, and those calls must not overwrite anything.
            if self._kv is not None:
                self._kv[i][which] = out.reshape(out.shape[0], out.shape[1], self.kv_heads, self.head_dim)
        return hook

    @property
    def word_table(self):
        return self.hf.model.embed_tokens.weight

    def embed(self, ids):
        return self.hf.model.embed_tokens(ids)

    def forward(self, embeds, attention_mask, position_ids, capture=False):
        """Returns the last layer's output after the final norm, and (if capture) a list of
        (keys, values) per layer. Granite multiplies embeds by its embedding multiplier inside."""
        self._kv = [[None, None] for _ in range(self.n_layers)] if capture else None
        try:
            out = self.hf.model(inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids,
                                use_cache=False)
        finally:
            kv, self._kv = self._kv, None
        if capture:
            assert all(k is not None and v is not None for k, v in kv), "a layer's keys or values were not captured"
        return out.last_hidden_state, kv

    def logits(self, h):
        """Word logits through the LM's own (tied, frozen) output head, with Granite's scaling."""
        return self.hf.lm_head(h) / self.logits_scaling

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

    def forward(self, x, k_lm, v_lm, cos, sin, mask):
        B, T, _ = x.shape
        h = self.attn_norm(x)
        v = self.v(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        dt = v.dtype     # under autocast the norms may return float32; attention needs one dtype
        q = rotate(self.q_norm(self.q(h).view(B, T, self.heads, self.head_dim)).transpose(1, 2), cos, sin).to(dt)
        k = rotate(self.k_norm(self.k(h).view(B, T, self.kv_heads, self.head_dim)).transpose(1, 2), cos, sin).to(dt)
        k = torch.cat([k_lm.to(dt), k], dim=2)
        v = torch.cat([v_lm.to(dt), v], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.heads != self.kv_heads)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, self.heads * self.head_dim))
        h = self.mlp_norm(x)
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

    def forward(self, ctx, x_tau, tau, state, act_pos, rope):
        """Velocity [B, chunk, 7] for noisy chunks x_tau at times tau [B]."""
        a = self.action_in(x_tau)
        t = S1.time_embedding(tau, self.width).to(a.dtype)[:, None].expand(-1, a.shape[1], -1)
        x = self.action_time(torch.cat([a, t], dim=-1)) + self.state_in(state)[:, None]
        cos, sin = rope(x, act_pos)
        B, T = x.shape[:2]
        rm = ctx["read_mask"]
        # True = may look. Action tokens see the LM prefix (never FAST tokens or padding) and
        # every action token (bidirectional).
        mask = torch.cat([rm[:, None, None, :].expand(B, 1, T, rm.shape[1]),
                          torch.ones(B, 1, T, T, dtype=torch.bool, device=x.device)], dim=-1)
        for layer, (k, v) in zip(self.layers, ctx["kv"]):
            x = layer(x, k, v, cos, sin, mask)
        return self.action_out(self.norm(x))


# ---------- The direct action loss on the vision encoder (pi-1, section 3.1) ----------
class VitActionHead(nn.Module):
    """Predicts the normalised action chunk from the vision encoder's patch features alone: one
    learned query attends over the 256 patch features (attention pooling, as in SigLIP's own
    pooling head), then LayerNorm and an MLP give CHUNK x ACT_DIM numbers."""

    def __init__(self, width, heads=8, hidden=1024):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, CHUNK * ACT_DIM))
        # Start near the zero action, the middle of the normalised range. Small, not zero, weights:
        # a zero last layer would pass no gradient back to the pooling or the vision encoder.
        nn.init.normal_(self.mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feats):
        q = self.query.expand(feats.shape[0], -1, -1).to(feats.dtype)
        pooled, _ = self.attn(q, feats, feats, need_weights=False)
        return self.mlp(self.norm(pooled[:, 0])).view(-1, CHUNK, ACT_DIM)


# ---------- The whole model ----------
class VLA(nn.Module):
    """stage "2a": vision encoder, projector, LM. stage "2b": also the state token, the FAST parts
    and the action expert."""

    def __init__(self, vision, projector, lm, expert_mlp=None, expert_width=EXPERT_WIDTH,
                 expert_heads=EXPERT_HEADS, action_parts=False):
        super().__init__()
        self.vision, self.projector, self.lm = vision, projector, lm
        self.action_parts = action_parts
        if action_parts:
            H = lm.width
            self.state_lm = nn.Linear(STATE_DIM, H)
            self.fast_embed = nn.Embedding(FAST_CLASSES, H)
            self.fast_head = nn.Linear(H, FAST_CLASSES)
            self.expert = ActionExpert(lm.n_layers, expert_width, expert_heads, lm.kv_heads, lm.head_dim, expert_mlp)
            vw = vision.config.hidden_size
            self.vit_head = VitActionHead(vw, heads=8 if vw % 8 == 0 else 1)

    # -- parameter groups
    def parts(self) -> dict:
        """Every parameter in exactly one group. word_table never trains."""
        table = self.lm.word_table
        d = dict(word_table=[table],
                 lm=[p for p in self.lm.parameters() if p is not table],
                 vision=list(self.vision.parameters()),
                 projector=list(self.projector.parameters()))
        if self.action_parts:
            d.update(state=list(self.state_lm.parameters()),
                     fast=list(self.fast_embed.parameters()) + list(self.fast_head.parameters()),
                     expert=list(self.expert.parameters()),
                     vit_head=list(self.vit_head.parameters()))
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

    def robot_loss(self, b, generator, train_vision=True, insulate=True, vit=True):
        """FAST and flow terms, and (vit=True) the ViT action head's l1 term: the summed absolute
        error over the valid chunk steps, averaged over the 7 action numbers (vit_sum; its count
        is flow_n). One vision pass feeds both the projector and the head."""
        feats = self.vision_features(b["image"], train_vision)
        emb = self.lm_inputs(b, img=self.projector(feats))
        h, kv = self.lm(emb, b["attn"], b["pos"], capture=True)
        sel = b["fast_tgt"] >= 0
        out = dict(fast_n=int(sel.sum()))
        logits = self.fast_head(h[sel]).float()
        tgt = b["fast_tgt"][sel]
        out["fast_sum"] = F.cross_entropy(logits, tgt, reduction="sum") if out["fast_n"] else h.sum() * 0
        out["fast_correct"] = int((logits.argmax(-1) == tgt).sum())
        ctx = self.expert.context(kv, b["pos"], b["read_mask"], self.lm.rope, insulate=insulate)
        out.update(self.flow_terms(ctx, b, generator))
        if vit:
            pred = self.vit_head(feats).float()
            err = (pred - b["actions"].float()).abs().mean(-1)
            out["vit_sum"] = (err * b["action_mask"].float()).sum()
        else:
            out["vit_sum"] = h.sum() * 0
        return out

    def flow_terms(self, ctx, b, generator):
        actions, mask = b["actions"], b["action_mask"].float()
        B = actions.shape[0]
        noise = torch.randn(actions.shape, generator=generator).to(actions.device)
        tau = S1.sample_tau(B, generator).to(actions.device)
        t = tau[:, None, None]
        x_tau = t * noise + (1 - t) * actions
        v = self.expert(ctx, x_tau, tau, b["state"], b["act_pos"], self.lm.rope).float()
        err = ((v - (noise - actions)) ** 2).mean(-1)
        return dict(flow_sum=(err * mask).sum(), flow_n=float(mask.sum()))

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
        return self.vla.expert(ctx, x, tau, self.b["state"], self.b["act_pos"], self.vla.lm.rope)


KIND_TEXT, KIND_IMAGE, KIND_STATE, KIND_FAST, KIND_PAD = 0, 1, 2, 3, 4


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


def build(lm_key, stage, weights="hub", tiny=False, meta=False, seed=0):
    """weights: "hub" (pretrained LM and vision encoder, strictly checked), or "random".
    meta=True builds shapes only (to count parameters without memory or downloads)."""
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
        lm = LanguageModel(hf)
        projector = MergeProjector(v_cfg.hidden_size, v_cfg.image_size // v_cfg.patch_size, lm.width)
        if tiny:
            ew, eh, emlp = 32, lm.heads, 64
        else:
            ew, eh, emlp = EXPERT_WIDTH, EXPERT_HEADS, LMS[lm_key]["expert_mlp"]
        vla = VLA(vision, projector, lm, expert_mlp=emlp, expert_width=ew, expert_heads=eh,
                  action_parts=stage == "2b")
    if meta:
        return vla
    if tiny:
        # The word table is also the output head and never trains. Drawn at the usual 0.02, a small
        # random model's logits barely move and the text loss can hardly fall in a laptop test, so
        # we draw it at a scale that gives logits of about unit size. The real tables are trained.
        with torch.no_grad():
            lm.word_table.normal_(0, lm.logits_scaling / lm.width ** 0.5)
    vla.float()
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


def count_parts(vla) -> dict:
    n = lambda ps: sum(p.numel() for p in ps)
    d = {k: n(v) for k, v in vla.parts().items()}
    d["total"] = sum(d.values())
    return d


def enable_checkpointing(vla):
    """Recompute activations in the LM and the vision encoder (the pilot's setting)."""
    kw = dict(gradient_checkpointing_kwargs={"use_reentrant": False})
    vla.lm.hf.gradient_checkpointing_enable(**kw)
    vla.vision.gradient_checkpointing_enable(**kw)
