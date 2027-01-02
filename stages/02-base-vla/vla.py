"""The stage-2 model (docs/architecture.md, sections 1 and 6): vision encoder, projector, language
model, state token, FAST action-token parts and the action expert.

Parts and how they connect:
  vision encoder  SigLIP 2 (google/siglip2-large-patch16-256) without its pooling head. A 256 x 256
                  frame gives a 16 x 16 grid of 256 patch features of width 1,024.
  projector       "patch" (PatchProjector, run v2 and the 4B model): LayerNorm, then Linear(1,024 ->
                  LM width), GELU, Linear(LM width -> LM width) on each patch feature on its own:
                  N_IMAGE = 256 image tokens per frame, the native 16 x 16 grid.
                  "merge" (v1, MergeProjector from the stage-0 pilot): LayerNorm, then each 2 x 2
                  group of patches joined into one vector of 4,096 numbers, then Linear(4,096 ->
                  4,096), GELU, Linear(4,096 -> LM width): N_IMAGE_MERGE = 64 tokens per frame.
                  The model's n_image (and the Prompter's) says which; nothing else assumes a count.
  language model  Qwen3-4B-Base (--lm qwen3-4b, run v2), Qwen3-1.7B-Base (--lm qwen3, v1) or
                  Granite-4.0-1B-Base, loaded by its Hugging Face id. Its word table (shared with
                  its output head) never trains.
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
  action expert   one layer per LM layer (36 for Qwen3-4B, 28 for Qwen3-1.7B, 40 for Granite),
                  width 1,024, 16 query heads of size 128 and as many key-value heads as the LM
                  (expert_shape gives the rules; about 0.57B for Qwen3-4B). Each layer's attention
                  reads the keys and values of the LM layer at the same depth, side by side with
                  its own, as in pi-0. Its 8 action tokens see the LM's prefix (image, prompt,
                  state token) and each other, never the FAST tokens. Its output is the
                  flow-matching velocity of the 8 x 7 action chunk.

  video parts     stage 3 (2b with --video; pi-1, section 3.3): the expert also predicts the Wan 2.1
                  latents of frames t+5 and t+10 in the same pass, with adaptive RMSNorm from one
                  shared time projection and a self-flow loss. Video tokens see the action tokens,
                  never the other way round. See VideoParts below and docs/architecture.md, section 7.
  future rows     --jepa-future 1 (run v2, in the place of the video parts): learned rows in the action expert that predict what
                  changes in the next frames as V-JEPA 2 sees it, and that the action tokens read (jepa_future.py). With
                  --jepa-bidir they read the action tokens too, on a share of the samples; with --jepa-clean-action a clean copy of them.
  LM queries      --jepa-lm-queries (training only): learned rows behind the LM's sequence that predict the same, so that this loss trains the
                  LM and SigLIP 2. No token and no expert reads them (jepa_future.LmQueries).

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

import numpy as np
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
import fast_lm as FL  # noqa: E402
import model as S1  # noqa: E402  (stage-1 policy: sample_tau, time_embedding, sample_actions)

IMAGE_SIDE = 256
# Image tokens per frame. Each count has one constant; a model's own count is VLA.n_image (and
# Prompter.n_image), which follows from its projector.
N_IMAGE = 256                    # the current frame: SigLIP 2's native 16 x 16 grid, one token per patch
N_IMAGE_MERGE = 64               # v1: the 2 x 2 merge of that grid (MergeProjector)
PROJECTOR_TOKENS = {"patch": N_IMAGE, "merge": N_IMAGE_MERGE}
CHUNK, ACT_DIM, STATE_DIM = 8, 7, 7
FAST_CODES = 1024
FAST_END = FAST_CODES            # the end token is the last of the 1,025 FAST classes
FAST_CLASSES = FAST_CODES + 1
FAST_MAX = 48                    # chunks with more codes are left out of the FAST loss (32 before the two-arm YAM)
VISION_REPO = "google/siglip2-large-patch16-256"
TEXT_DIM = 768                   # the cached SigLIP 2 base text embedding of an instruction (stage 0, P7)
EXPERT_WIDTH, EXPERT_HEADS = 1024, 16
# Run v2's wider action expert (--recipe v2; train.py --expert-width, --expert-mlp): VLAFlow's 1,280
# with an MLP of 3 x 1,280, the same 16 query heads; about 0.82B with Qwen3-4B's 36 layers.
V2_EXPERT = dict(expert_width=1280, expert_mlp=3840)
VALUE_HEADS = 16                 # the value expert's query heads, pinned (run v2): about 0.20B with Qwen3-4B

# The language models. The action expert has one layer per LM layer, width 1,024 and 16 query heads
# of the LM's head size (expert_shape). expert_mlp: the expert's MLP width; "auto" = 3 x width.
# Qwen3-1.7B: 28 x 1,024 with an MLP of 3,072, about 0.44B; Qwen3-4B: 36 x 1,024, the same MLP,
# about 0.57B (36 x 1,280 with an MLP of 3,840 under --recipe v2, V2_EXPERT: 0.82B); Granite: 40 layers with an MLP of 1,856 (README.md has the counts). projector: the
# default image tokens of a new run (a checkpoint records its own). tokenizer: the repo the
# tokenizer is read from (Qwen3-4B-Base's tokenizer files are byte for byte those of
# Qwen3-1.7B-Base, so both read the same pinned copy). shape: the config numbers, used when the hub
# config is not cached (a meta build for the memory dry run). own_rows: the special tokens our text
# uses whose rows in the pretrained word table are copies of one never-trained row (all four in
# Qwen3-4B-Base), with their ids: they get rows of their own, which train (LanguageModel.markers).
# The 1.7B's have the same fault, but v1 was trained with it and stays as it is.
LMS = {
    "qwen3": dict(repo="Qwen/Qwen3-1.7B-Base", name="Qwen3-1.7B-Base",
                  markers=("<|vision_start|>", "<|vision_end|>"), expert_mlp=3072, projector="merge"),
    "qwen3-4b": dict(repo="Qwen/Qwen3-4B-Base", name="Qwen3-4B-Base", tokenizer="Qwen/Qwen3-1.7B-Base",
                     markers=("<|vision_start|>", "<|vision_end|>"), expert_mlp="auto", projector="patch",
                     own_rows={"<|vision_start|>": 151652, "<|vision_end|>": 151653, "<think>": 151667, "</think>": 151668},
                     shape=dict(hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
                                num_key_value_heads=8, head_dim=128, vocab_size=151936, tie_word_embeddings=True,
                                rope_theta=1_000_000, max_position_embeddings=32768, rms_norm_eps=1e-6)),
    "granite": dict(repo="ibm-granite/granite-4.0-1b-base", name="Granite-4.0-1B-Base",
                    markers=("<|unused_15|>", "<|unused_16|>"), expert_mlp=1856, projector="merge"),
}


QWEN_WORDS = 151_643             # Qwen3's ordinary tokens; the special ones come after them


def tokenizer_repo(lm_key) -> str:
    """The Hugging Face repo the LM's tokenizer is read from."""
    return LMS[lm_key].get("tokenizer", LMS[lm_key]["repo"])


def expert_shape(lm, lm_key, tiny=False, width=None, mlp=None) -> dict:
    """The action expert's layout for a language model (the width rules): one layer per LM layer,
    width 1,024, 16 query heads of the LM's head size, the LM's key-value heads (so each layer reads
    its LM layer's keys and values as they are), and an MLP of expert_mlp ("auto": 3 x width).
    width, mlp (run v2's --expert-width and --expert-mlp; None = these defaults): another width and
    MLP, the heads unchanged (V2_EXPERT: 1,280 and 3,840 under --recipe v2). Small random models
    (tiny) get width 32 and an MLP of 64 whatever is asked."""
    if tiny:
        return dict(n_layers=lm.n_layers, width=32, heads=lm.heads, kv_heads=lm.kv_heads, head_dim=lm.head_dim, mlp=64)
    w = int(width) if width else EXPERT_WIDTH
    if mlp:
        mlp = int(mlp)
    else:
        mlp = LMS[lm_key]["expert_mlp"]
        mlp = 3 * w if mlp == "auto" or width else int(mlp)
    if EXPERT_HEADS % lm.kv_heads:
        raise ValueError(f"{EXPERT_HEADS} expert heads cannot share {lm.kv_heads} key-value heads evenly")
    return dict(n_layers=lm.n_layers, width=w, heads=EXPERT_HEADS, kv_heads=lm.kv_heads,
                head_dim=lm.head_dim, mlp=mlp)


def expert_settings(a) -> dict | None:
    """The action expert's width and MLP a run asked for (train.py's arguments or a checkpoint's
    "args": expert_width, expert_mlp), or None for the default layout (v1, and every checkpoint from
    before 24 Dec 2026, which record neither)."""
    a = a if isinstance(a, dict) else vars(a)
    w, m = a.get("expert_width"), a.get("expert_mlp")
    if not w and not m:
        return None
    return dict(width=int(w) if w else None, mlp=int(m) if m else None)


def prepare_image(images: torch.Tensor) -> torch.Tensor:
    """The one image function for training, evaluation and the simulator client: uint8 frames
    [B, 256, 256, 3] to [B, 3, 256, 256] floats, as SigLIP 2's processor does it (scale to 0 ... 1,
    then mean 0.5 and standard deviation 0.5, no resizing: preprocessor_config.json)."""
    x = images.permute(0, 3, 1, 2).float().div(255.0)
    return (x - 0.5) / 0.5


def local(t):
    """This rank's part of a tensor: the local shard of a parameter sharded by train.py's FSDP path
    (a DTensor), or the tensor itself."""
    return t.to_local() if hasattr(t, "to_local") else t


def rotate(x, cos, sin):
    """Rotary position embedding, in the form of the transformers Qwen3 and Granite code.
    x: [B, heads, T, D]; cos, sin: [B, T, D]."""
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class PatchProjector(nn.Module):
    """One image token per SigLIP patch (run v2): LayerNorm over the vision width, then Linear(vision
    width -> LM width), GELU, Linear(LM width -> LM width), on each patch feature on its own, so a
    256 x 256 frame gives the 16 x 16 grid's 256 tokens. The attribute names follow MergeProjector
    (grid, n_tokens, norm, fc1, fc2), so match_input_scale works on both."""

    def __init__(self, eye_width, grid, out_width):
        super().__init__()
        self.grid, self.n_tokens = grid, grid * grid
        self.norm = nn.LayerNorm(eye_width, eps=1e-6)
        self.fc1 = nn.Linear(eye_width, out_width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(out_width, out_width)

    def forward(self, x):  # x: (B, grid * grid, vision width)
        assert x.shape[1] == self.n_tokens, f"expected {self.n_tokens} patch features, got {x.shape[1]}"
        return self.fc2(self.act(self.fc1(self.norm(x))))


def make_projector(kind, eye_width, grid, out_width):
    """kind "patch" (256 tokens per frame) or "merge" (v1's 2 x 2 merge, 64 tokens)."""
    if kind == "patch":
        return PatchProjector(eye_width, grid, out_width)
    if kind == "merge":
        return MergeProjector(eye_width, grid, out_width)
    raise ValueError(f"unknown projector {kind!r}: patch or merge")


# ---------- The language model, with read access to each layer's keys and values ----------
class LanguageModel(nn.Module):
    """A Hugging Face causal LM with forward hooks that hand out each layer's keys (after the key
    norm if there is one, before the rotation) and values, as [B, L, kv heads, head size]."""

    def __init__(self, hf, own_rows=()):
        """own_rows: token ids that get rows of their own (LMS), in place of the frozen word table's,
        for the input and the output alike. They are one small parameter outside hf, so they train
        while the table stays frozen, are whole on every GPU under FSDP2 (multigpu.py's replicated
        parts), and are saved, resumed and averaged like any other weight."""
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
        self.flat = FL.supported(hf)        # Qwen3: forward(lengths=...) runs without padding
        if self.flat:
            FL.attach(hf)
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
        """Start each marker's own row as a draw from a Gaussian with the mean and spread, number by
        number, of the word table's ordinary rows (those before the first special token). It uses its
        own random stream, so nothing else in the model changes."""
        if self.markers is None:
            return
        rows = self.word_table[:QWEN_WORDS].float()
        z = torch.randn(self.markers.shape, generator=torch.Generator().manual_seed(seed)).to(rows.device)
        self.markers.copy_(rows.mean(0) + rows.std(0) * z)

    @torch.no_grad()
    def rows(self):
        """The word table as the model uses it, input and output: with the markers' own rows."""
        t = self.word_table.detach().float().clone()
        if self.markers is not None:
            t[self.marker_ids] = self.markers.detach().float()
        return t

    def forward(self, embeds, attention_mask, position_ids, capture=False, lengths=None, reads=None):
        """Returns the last layer's output after the final norm, and (if capture) a list of
        (keys, values) per layer. Granite multiplies embeds by its embedding multiplier inside.
        lengths: the real tokens of each right-padded row, as numbers: the LM then computes those only
        (fast_lm.py) and gives them back in the padded layout, with zeros at the padding.
        reads (with lengths; read_places): the last output is needed at these tokens alone. The last layer then computes
        nothing else after its attention, and the output holds zeros everywhere else; the keys and values are whole.
        reads may have a third part (lm_reads): the rows of --jepa-lm-queries, which read the sequences in the same pass. What comes
        back is the pass without them. And a fourth: --lm-nograd-split's lm_split.Split, whose quiet rows then run without a graph. And a fifth:
        --fuse-text-lm's text_in.TextRows, whose sequences then stand in the same list; what comes back is again the pass without them."""
        ask = text = None
        if reads is not None and len(reads) == 5:
            *reads, text = reads
            if lengths is None or not self.flat:
                raise RuntimeError("--fuse-text-lm needs the packed LM (fast_lm.py) and a packed batch")
            reads = reads[:3] if reads[3] is None else reads
        if reads is not None and len(reads) == 4:
            *reads, ask, split = reads
            if lengths is None or not self.flat:
                raise RuntimeError("--lm-nograd-split needs the packed LM (fast_lm.py) and a packed batch")
            if len(split.quiet):
                return split.lm(self, embeds, lengths, capture, reads[0] is not None, ask, text)
            reads = (*reads, ask) if ask is not None else reads if reads[0] is not None else None
        if reads is not None and len(reads) == 3:
            *reads, ask = reads
            reads = None if reads[0] is None else reads
            if not self.flat:
                raise RuntimeError("--jepa-lm-queries needs the packed LM (fast_lm.py), which this language model does not have")
            lengths = attention_mask.sum(1).tolist() if lengths is None else lengths
        if lengths is not None and self.flat:
            f, L = FL.Flat(lengths, embeds.device), embeds.shape[1]
            if text is not None:
                h, kv = text.run(self, f.take(embeds), lengths, None if reads is None else reads[1],
                                 start=None if ask is None else lambda more: ask.start(embeds, lengths, more=more))
            else:
                if ask is not None:
                    f.behind = ask.start(embeds, lengths)
                if reads is not None:
                    f.reads = reads[1]
                h, kv = self.hf.model(inputs_embeds=f.take(embeds), flat=f)
            h = f.pad(h, L) if reads is None else FL.Put.apply(h, reads[0], embeds.shape[0] * L).unflatten(0, embeds.shape[:2])
            return h, [[f.pad(k, L), f.pad(v, L)] for k, v in kv] if capture else None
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
        if self.markers is not None:      # written in place: a copy is 152k numbers a position, 0.6 GB a piece of word_ce
            out = out.index_copy_(-1, self.marker_ids, F.linear(h, self.markers.to(h.dtype)).to(out.dtype))
        return out if self.logits_scaling == 1.0 else out / self.logits_scaling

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

    @staticmethod
    def compiled(mod, lm_rope):
        """Whether forward takes the compiled path (train.py --fuse), which recomputes itself when asked to."""
        return FL.expert_layer in FL.COMPILED and lm_rope is not None and (mod is None or hasattr(mod, "parts"))

    def forward(self, x, k_lm, v_lm, cos, sin, mask, mod=None, lm_rope=None, recompute=False):
        """mod: None (plain stage 2b), or a callable mod(h, which) that applies the adaptive
        RMSNorm scale and shift to the rows it covers (which: 0 = attention norm, 1 = MLP norm).
        lm_rope: (cos, sin) at the LM's positions when k_lm, v_lm are the LM's raw keys and values
        [B, L, kv, D] (ActionExpert.context); they are read (normalised, keys rotated) here, inside
        the layer's own forward, so a sharded layer (train.py's FSDP path) holds its weights while
        it reads. None: k_lm, v_lm were read already ([B, kv, L, D])."""
        if self.compiled(mod, lm_rope):
            return FL.run_expert(self, x, k_lm, v_lm, cos, sin, mask, lm_rope, None if mod is None else mod.parts, recompute)
        if lm_rope is not None:
            k_lm, v_lm = self.read(k_lm, v_lm, *lm_rope)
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
        a = FL.attend(q, k, v, mask, self.heads != self.kv_heads)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, self.heads * self.head_dim))
        h = self.mlp_norm(x)
        if mod is not None:
            h = mod(h, 1)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class ActionExpert(nn.Module):
    def __init__(self, n_layers, width, heads, kv_heads, head_dim, mlp, act_dim=ACT_DIM, state_dim=STATE_DIM):
        super().__init__()
        self.width = width
        self.action_in = nn.Linear(act_dim, width)
        self.action_time = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.state_in = nn.Linear(state_dim, width)    # the state is also added to every action token
        self.layers = nn.ModuleList(ExpertLayer(width, heads, kv_heads, head_dim, mlp) for _ in range(n_layers))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.action_out = nn.Linear(width, act_dim)
        self.checkpoint = False     # recompute each layer in the backward pass (stage 3: 200 tokens, not 8)
        self.fast = False           # train.py --fast-experts: the attention without a mask tensor (fast_lm.unmask)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def context(self, kv, positions, read_mask, rope, insulate=True):
        """What every Euler step reuses: each layer's LM keys and values (behind the stop-gradient),
        the rotary angles at the LM's positions, and the part of the attention mask over them. kv is
        the LM's list of (keys, values). Each layer normalises and rotates what it reads in its own
        forward (ExpertLayer.read), so this touches no expert weight."""
        cos, sin = rope(kv[0][0], positions)
        out = []
        for k, v in kv[:len(self.layers)]:
            if insulate:                       # knowledge insulation: the stop-gradient
                k, v = k.detach(), v.detach()
            out.append((k, v))
        return dict(kv=out, rope=(cos, sin), read_mask=read_mask)

    def forward(self, ctx, x_tau, tau, state, act_pos, rope, video=None, act_keys=None):
        """Velocity [B, chunk, 7] for noisy chunks x_tau at times tau [B].

        act_keys [B, chunk] (v2's action_valid; None in v1): False marks a padded step (past the
        episode's end, or past a robot's horizon). No token looks at a padded action token, so what
        the padding holds never changes the other rows; the padded rows still look at the rest.

        tau [B, K] and x_tau [B, K * chunk, 7] (train.py --flow-draws): K noisy versions of the same chunk, one after the
        other, and as many velocities. Each reads the prefix, itself and the clean current frame, as it would alone, and no
        other version. No other row reads versions 2 to K, so every other output is the one of version 1 alone.

        video (stage 3): a dict from VideoParts.tokens(): the video tokens, their positions and
        their adaptive-RMSNorm conditioning. They go after the action tokens and look at the prefix,
        the action tokens and each other. Action tokens never look at a noisy (future) token.
        video["n_clean"] = 0: nor at the clean current-frame tokens, so the action velocity does not
        depend on any video token. video["given"] (jepa_future.validate): {layer: states} that take the place of the video rows'
        own after that layer. video["n_clean"] = 64 (--action-latent, V2.md section 5g; --jepa-future's rows sit there too): the
        first 64 video rows are the clean current frame, and the action tokens read them, except in
        samples whose video["clean_ok"] [B] is False (no latent). The clean rows then read only the
        prefix and each other: if they read the noisy rows, the future would reach the actions
        through them from the second layer on. Then the return value is (velocity, extras), with the
        video rows' final hidden states and the residual stream of the video rows after the
        layers named in video["keep"]. video["stop_after"] ends the pass early (the self-flow
        teacher needs only its first layers).
        video["reads_actions"] [B] (--jepa-bidir; None: no sample): in these samples the n_clean rows also read version 1 of the
        chunk, and versions 2 to K do not read the rows, or version 1 would reach them through the rows.
        video["reads_copy"] (--jepa-clean-action; with video["copy"], whose actions are the clean ones): dict(on [B], blind [B], pictures
        [B, L]). In the samples of `on` the n_clean rows read the copy, and no version of the chunk reads the rows, or the clean actions
        would reach the velocity through them. In those of `blind` the rows and the copy read the prefix's `pictures` alone. Nothing else
        reads the copy, and the copy reads no row."""
        a = self.action_in(x_tau)
        B, A = act_pos.shape
        P = a.shape[1]                       # the policy's action rows: K times A
        K = P // A
        t = S1.time_embedding(tau.reshape(-1), self.width).to(a.dtype).view(B, K, 1, -1).expand(-1, -1, A, -1).flatten(1, 2)
        x = self.action_time(torch.cat([a, t], dim=-1)) + self.state_in(state)[:, None]
        rm = ctx["read_mask"]
        pos = act_pos if K == 1 else act_pos.repeat(1, K)
        cp = (video or {}).get("copy")       # the actions as the video tokens see them (--video-clean-actions)
        if cp is not None:
            t2 = S1.time_embedding(cp["tau"], self.width).to(a.dtype)[:, None].expand(-1, A, -1)
            x2 = self.action_time(torch.cat([self.action_in(cp["x"]), t2], dim=-1)) + self.state_in(state)[:, None]
            x, pos = torch.cat([x, x2], dim=1), torch.cat([pos, act_pos], dim=1)
        V0 = x.shape[1]                      # the first video row: P, or P + A with the copy
        if video is not None:
            x = torch.cat([x, video["x"].to(x.dtype)], dim=1)
            pos = torch.cat([pos, video["pos"]], dim=1)
        cos, sin = rope(x, pos)
        T = x.shape[1]
        # True = may look. Action tokens see the LM prefix (never FAST tokens or padding) and
        # every action token (bidirectional), never a video token (but the clean ones, below). Video
        # tokens see the prefix, the action tokens and every video token.
        own = torch.ones(T, T, dtype=torch.bool, device=x.device)
        own[:V0, V0:] = False
        if K > 1:                            # each noise draw reads itself alone, and only the first is read by the video
            own[:P, :P] = torch.eye(K, dtype=torch.bool, device=x.device).repeat_interleave(A, 0).repeat_interleave(A, 1)
            own[P:, A:P] = False
        if cp is not None:                   # the two action streams never meet; the video reads the copy only
            own[:P, P:V0] = own[P:, :P] = False
        C = (video or {}).get("n_clean", 0)
        if C:
            own[:V0, V0:V0 + C] = True       # actions (and their copy) -> the clean current frame
            own[V0:V0 + C, :V0] = False      # the clean frame -> neither the actions
            own[V0:V0 + C, V0 + C:] = False  # nor a noisy frame (no two-step route to the actions)
        own = own.expand(B, 1, T, T)
        if C and video.get("clean_ok") is not None:      # a sample without a latent: its zeros stay hidden
            own = own.clone()
            own[:, :, :V0, V0:V0 + C] &= video["clean_ok"].to(own.device, torch.bool)[:, None, None, None]
        if C and video.get("reads_actions") is not None:
            two = video["reads_actions"].to(own.device, torch.bool)[:, None, None, None]
            own = own.clone()
            own[:, :, V0:V0 + C, :A] |= two
            own[:, :, A:V0, V0:V0 + C] &= ~two
        truth = (video or {}).get("reads_copy")
        if truth is not None:
            on = truth["on"].to(own.device, torch.bool)[:, None, None, None]
            own = own.clone()
            own[:, :, V0:V0 + C, P:V0] = on
            own[:, :, :P, V0:V0 + C] &= ~on
            own[:, :, P:V0, V0:V0 + C] = False
        if act_keys is not None:
            ak = act_keys.to(x.device, torch.bool)
            cols = torch.cat([ak] * (V0 // A) + [ak.new_ones(B, T - V0)], 1)
            own = own & cols[:, None, None, :]
        pre = rm[:, None, None, :].expand(B, 1, T, rm.shape[1])
        img = (video or {}).get("img")       # [B, L] the prefix up to its last picture token: no word, no state
        if img is not None:
            pre = pre.clone()
            pre[:, :, V0:V0 + C] &= img[:, None, None]       # the clean frame never reads the task (C = 0: no row)
            if cp is not None:                                # blind samples: nor do the copy and the video
                pre[:, :, P:] &= (img | ~cp["blind"][:, None])[:, None, None]
        if truth is not None:
            pre = pre.clone()
            pre[:, :, P:] &= (truth["pictures"] | ~truth["blind"].to(rm.device, torch.bool)[:, None])[:, None, None]
        mask = torch.cat([pre, own], dim=-1)
        if self.fast:                        # the rows that read the same keys: actions (each draw), their copy, clean frame, the rest
            mask = FL.unmask(mask, [n for n in (*[A] * K, V0 - P, C, T - V0 - C) if n])
        keep, feats = (video or {}).get("keep", ()), {}
        stop = (video or {}).get("stop_after", len(self.layers))
        given = (video or {}).get("given") or {}
        for i, (layer, (k, v)) in enumerate(zip(self.layers, ctx["kv"])):
            if i == stop:
                break
            mod = video["mod"](i, P - A) if video is not None else None
            lr = ctx.get("rope")
            again = self.checkpoint and torch.is_grad_enabled()
            if again and layer.compiled(mod, lr):
                x = layer(x, k, v, cos, sin, mask, mod, lr, recompute=True)
            elif again:
                x = torch.utils.checkpoint.checkpoint(layer, x, k, v, cos, sin, mask, mod, lr, use_reentrant=False)
            else:
                x = layer(x, k, v, cos, sin, mask, mod, lr)
            if i + 1 in given:
                x = torch.cat([x[:, :V0], given[i + 1].to(x.dtype)], 1)
            if i + 1 in keep:
                feats[i + 1] = x[:, V0:]
        if video is None:
            return self.action_out(self.norm(x))
        if stop < len(self.layers):
            return None, dict(feats=feats)
        h, mod = self.norm(x), video["mod"](len(self.layers), P - A)
        h = h if mod is None else mod(h, 0)            # None: --jepa-future, whose rows have no noise time
        return self.action_out(h[:, :P]), dict(video_h=h[:, V0:], feats=feats)


# ---------- Video prediction in the action expert (stage 3; pi-1, section 3.3) ----------
LAT_C, LAT_SIDE, LAT_PATCH = 16, 32, 4              # Wan 2.1 latent of one 256 x 256 frame: 16 x 32 x 32
N_PER_FRAME = (LAT_SIDE // LAT_PATCH) ** 2          # 64 tokens per frame, an 8 x 8 grid of 4 x 4 patches
PATCH_DIM = LAT_C * LAT_PATCH ** 2                  # 256 numbers per token
VIDEO_OFFSETS = (5, 10)                             # the predicted frames: t + 5 and t + 10 (1 and 2 s at 5 Hz)
# A v2 sample with future_seconds carries its own (batch key video_offsets, v2.v2_example): the
# seconds at its source's rate, e.g. 4 and 8 steps for 0.8 and 1.6 s at 5 Hz, 3 and 6 for 1 and 2 s at 3 Hz.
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


def stratified_tau(n, k, generator):
    """[n, k] times for k noise draws of each of n action chunks (train.py --tau-strata). Each time alone has exactly the
    distribution of S1.sample_tau, scale * u^(1 / 1.5) + min with u uniform on [0, 1), the inverse of Beta(1.5, 1)'s CDF
    u = x^1.5. Together they cover it evenly: the n k values of u lie one in each of n k equal bins, the k values of a chunk one
    in each of k equal parts, and the first draws (those the video reads) are spread over the k parts as evenly as n allows."""
    uniform = lambda *size: torch.rand(*size, generator=generator, dtype=torch.float64)
    first = ((torch.randperm(n, generator=generator) + uniform(n)) * k / n).long()        # uniform on 0 ... k - 1 for any n
    part = (first[:, None] + torch.arange(k)) % k
    place = torch.stack([torch.randperm(n, generator=generator) for _ in range(k)])       # in each part, a bin for every chunk
    u = (part * n + place[part, torch.arange(n)[:, None]] + uniform(n, k)) / (n * k)
    return (S1.TAU_SCALE * u ** (1.0 / S1.BETA_A) + S1.TAU_MIN).float()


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

    def __init__(self, width, n_layers, context=True, action_adarms=False, shift=3.0, mask_ratio=0.1,
                 action_latent=False, clean_p=0.0, blind_p=0.0, motion=0.0):
        super().__init__()
        if clean_p and action_adarms:
            raise ValueError("--video-clean-actions with --action-adarms is not built")
        self.clean_p, self.blind_p = float(clean_p), float(blind_p)
        self.motion = float(motion)      # --video-motion-weight: VLA.motion_weight in the training loss
        if action_latent and not context:
            raise ValueError("action_latent needs the clean current-frame tokens (not --no-video-context)")
        self.action_latent = bool(action_latent)      # the action tokens read the clean tokens (V2.md, section 5g)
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

    def tokens(self, z_ctx, z_noisy, tau_seg, seg, act_pos, keep=(), stop_after=None, offsets=None, clean_ok=None,
               copy=None, img=None):
        """The video part of the expert's sequence.
        z_ctx [B, 16, 32, 32] the clean current frame (or None); z_noisy [B, F, 16, 32, 32];
        tau_seg [B, 4] the time of each segment; seg [B, rows] the segment of each modulated row
        (the action rows first if action_adarms, then the video rows); act_pos [B, chunk];
        offsets [B, F] each target frame's steps after now (None: VIDEO_OFFSETS for every sample);
        clean_ok [B] (action_latent only) False where z_ctx is a placeholder the actions must not read."""
        B = act_pos.shape[0]
        p = act_pos[:, :1]                     # = p + 1, the position of action 0
        xs, pos = [], []
        if z_ctx is not None:
            xs.append(self.video_in(patchify(z_ctx[:, None])) + self.spatial)
            pos.append(p.expand(B, N_PER_FRAME))
        if z_noisy is not None:
            Fr = z_noisy.shape[1]
            xs.append(self.video_in(patchify(z_noisy)) + self.spatial.repeat(Fr, 1))
            if offsets is None:
                pos += [(p + o).expand(B, N_PER_FRAME) for o in VIDEO_OFFSETS[:Fr]]
            else:
                off = offsets.to(p.device, p.dtype)
                pos += [(p + off[:, k:k + 1]).expand(B, N_PER_FRAME) for k in range(Fr)]
        x = torch.cat(xs, 1) if xs else act_pos.new_zeros(B, 0, self.width, dtype=torch.float32)
        pos = torch.cat(pos, 1) if pos else act_pos[:, :0]
        temb = S1.time_embedding(tau_seg.reshape(-1), self.width).to(self.time_proj[0].weight.dtype)
        base = self.time_proj(temb).view(B, tau_seg.shape[1], 6, self.width)
        A = act_pos.shape[1]
        first = 0 if self.action_adarms else A * (1 if copy is None else 2)
        idx = seg[:, :, None, None].expand(-1, -1, 2, self.width)

        def mod(i, more=0):
            """more: the rows of further noise draws of the actions (ActionExpert.forward), ahead of these."""
            if more and self.action_adarms:
                raise ValueError("several noise draws of the actions with --action-adarms are not built")
            start = first + more
            if i < self.n_layers:
                off, lay = self.offsets[i], base[:, :, :4]
            else:
                off, lay = self.final_offset, base[:, :, 4:]

            def apply(h, which):
                j = 2 * which if i < self.n_layers else 0
                m = torch.gather(lay[:, :, j:j + 2] + off[j:j + 2], 1, idx).to(h.dtype)     # [B, rows, 2, width]
                hm = h[:, start:] * (1 + m[:, :, 0]) + m[:, :, 1]
                return torch.cat([h[:, :start], hm], 1) if start else hm
            if i < self.n_layers:
                apply.parts = (lay, off, idx, start)       # the same as tensors, for fast_lm.expert_layer
            return apply

        out = dict(x=x, pos=pos, mod=mod, keep=tuple(keep), copy=copy, img=img)
        if self.action_latent and z_ctx is not None:
            out.update(n_clean=N_PER_FRAME, clean_ok=clean_ok)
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
        torch._foreach_lerp_([local(x) for x in t], [local(x) for x in s], 1.0 - decay)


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

    def __init__(self, width, heads=8, hidden=1024, act_dim=ACT_DIM, text_dim=TEXT_DIM):
        super().__init__()
        self.act_dim = act_dim
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, CHUNK * act_dim))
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
        return self.mlp(self.norm(pooled[:, 0])).view(-1, CHUNK, self.act_dim)


# ---------- The whole model ----------
class VLA(nn.Module):
    """stage "2a": vision encoder, projector, LM. stage "2b": also the state token, the FAST parts
    and the action expert. v2 (run v2 only; None in v1): the settings of v2.V2Parts (visual memory,
    reasoning, value expert, quality input, padded multi-robot action and state); see V2.md."""

    def __init__(self, vision, projector, lm, expert_mlp=None, expert_width=EXPERT_WIDTH,
                 expert_heads=EXPERT_HEADS, action_parts=False, video=None, v2=None, jepa=None):
        super().__init__()
        self.vision, self.projector, self.lm = vision, projector, lm
        self.n_image = projector.n_tokens          # image tokens of the current frame (N_IMAGE or N_IMAGE_MERGE)
        self.action_parts = action_parts
        # Several GPUs (train.py's FSDP path): every micro-batch takes the same path through the
        # sharded layers on every rank, or the ranks wait on each other for ever. With video parts,
        # every sample then runs the video tokens (and the self-flow teacher), with the video terms
        # of samples without latents weighted 0 (flow_terms). The action terms are unchanged: the
        # action tokens never see a noisy video token, and with action_latent they read the clean
        # tokens on either path.
        self.uniform_video = False
        # The noise of the flow loss in training (train.py --flow-draws, --tau-strata; flow_noise). No part of the model.
        self.flow_draws, self.tau_strata = 1, False
        self.flow_parts = None      # train.py --diag-breakdown: a flow_parts.FlowParts that reads every velocity of flow_terms. No part of the model
        # action_latent only. latent_encoder: the frozen video_encoder.VideoEncoder that makes the clean
        # latent of a batch that still holds frames (v2.clean_ready); not a module, so no parameter of it
        # is the model's. skip_clean_latent: run time without the latent (sim_server.py --clean-latent skip).
        self.latent_encoder = None
        self.skip_clean_latent = False
        self.video = None
        self.v2 = None
        self.jepa = self.jepa_lm = None
        self.jepa_two_way = False   # sim_server.py --jepa-bidir-serve 1: the future rows read the actions where a batch does not say
        # v2 pads actions and state to a shared size; v1 keeps Bridge's 7 (the same shapes, so the
        # same random draws as before).
        act_dim = (v2 or {}).get("act_dim", ACT_DIM)
        state_dim = (v2 or {}).get("state_dim", STATE_DIM)
        if action_parts:
            H = lm.width
            self.state_lm = nn.Linear(state_dim, H)
            self.fast_embed = nn.Embedding(FAST_CLASSES, H)
            self.fast_head = nn.Linear(H, FAST_CLASSES)
            self.expert = ActionExpert(lm.n_layers, expert_width, expert_heads, lm.kv_heads, lm.head_dim, expert_mlp,
                                       act_dim=act_dim, state_dim=state_dim)
            vw = vision.config.hidden_size
            self.vit_head = VitActionHead(vw, heads=8 if vw % 8 == 0 else 1, act_dim=act_dim)
            if video is not None:
                # Drawn from its own seed, and the global random state is put back afterwards, so
                # every other part starts exactly as in a plain stage-2b run with the same seed.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(1234)
                    self.video = VideoParts(expert_width, lm.n_layers, **video)
            if v2 is not None:
                from v2 import V2Parts     # here, not at the top: v2 imports this module
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(4321)
                    self.v2 = V2Parts(lm, v2, act_dim)
            if jepa is not None:
                if video is not None:
                    raise ValueError("the rows that predict V-JEPA 2's features take the place of the video parts: not both")
                from jepa_future import make_parts     # here, not at the top: only a run with the flag needs it
                self.jepa_args = dict(jepa, width=expert_width, n_layers=lm.n_layers, look_dim=lm.kv_heads * lm.head_dim, lm_width=lm.width)
                self.jepa, self.jepa_lm = make_parts(**self.jepa_args)

    # -- parameter groups
    def parts(self) -> dict:
        """Every parameter in exactly one group. word_table never trains; markers (its few rows that
        do, LanguageModel.markers) is there only for an LM with own_rows."""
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
        if self.jepa is not None:
            d["jepa"] = list(self.jepa.parameters())
        if self.jepa_lm is not None:
            d["jepa_lm"] = list(self.jepa_lm.parameters())
        if self.v2 is not None:
            d.update(self.v2.groups())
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
            nn.init.normal_(self.state_lm.weight, std=rms / self.state_lm.in_features ** 0.5)
            nn.init.zeros_(self.state_lm.bias)
        if self.action_parts and "fast" in which:
            nn.init.normal_(self.fast_embed.weight, std=rms)
            nn.init.normal_(self.fast_head.weight, std=0.02)
            nn.init.zeros_(self.fast_head.bias)
        if self.v2 is not None:
            self.v2.word_rms.fill_(rms)       # the scale of the history time embedding (no random draws)
        if self.jepa_lm is not None:
            self.jepa_lm.set_size(rms)        # no random draws either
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
        """Word vectors, with the n_image image tokens at positions 1 ... n_image, the state token and the
        FAST tokens put in at their slots (batches.py builds the slots). img: image tokens already
        made (the gate's word-by-word decoding reuses them)."""
        emb = self.lm.embed(b["ids"])
        img = (img if img is not None else self.image_tokens(b["image"], train_vision)).to(emb.dtype)
        emb = torch.cat([emb[:, :1], img, emb[:, 1 + self.n_image:]], dim=1)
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
        h, _ = self.lm(emb, b["attn"], b["pos"], lengths=b.get("lengths"), reads=lm_reads(b))
        return text_terms(self.lm, b, h)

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
        the action tokens never see the (noisy) video tokens, and the video draws use video_gen."""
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
        use_video = self.use_video(b, video_gen)
        out.update(self.flow_terms(ctx, b, generator, video_gen if use_video else None,
                                   teacher=teacher if self_flow else None, kv=kv))
        if vit:
            out["vit_sum"] = self.vit_terms(feats, b, self.vit_text(b) if vit_text else None)
            if vit_text and vit_null:
                out["vit_null_sum"] = self.vit_terms(feats, b, self.vit_text(b, null=True))
        else:
            out["vit_sum"] = h.sum() * 0
        return out

    def use_video(self, b, video_gen):
        """Whether this micro-batch runs the video part of the expert's pass."""
        if self.video is None or video_gen is None:
            return False
        if self.uniform_video and "latents" not in b:
            raise ValueError("on several GPUs every robot sample of a run with video needs latents (zeros and "
                             "has_video False where there are none), so every rank takes the same path")
        return "latents" in b

    def vit_terms(self, feats, b, text=None):
        """The ViT action head's summed l1 error over the valid chunk steps, averaged over the
        action numbers (v2: over the valid ones only). text: None (the unconditioned head) or the
        (embeddings, has_text) pair of vit_text."""
        pred = (self.vit_head(feats) if text is None else self.vit_head(feats, *text)).float()
        err = dim_mean((pred - b["actions"].float()).abs(), b)
        keep_rows(b, "vit", (err * b["action_mask"].float()).sum(1), b["action_mask"].float().sum(1))
        return (err * b["action_mask"].float()).sum()

    def flow_noise(self, actions, generator):
        """The noise [B, chunk, dims] and times [B] of the flow loss. In training with flow_draws = K > 1, K of them for each
        sample, [B, K, chunk, dims] and [B, K]; without tau_strata the first is the one that K = 1 draws. Without gradients
        (validation) always one, drawn as ever, so that its numbers compare across settings."""
        B, train = len(actions), torch.is_grad_enabled()
        K, strata = (self.flow_draws, self.tau_strata) if train else (1, False)
        noise = torch.randn(actions.shape, generator=generator)
        tau = stratified_tau(B, K, generator) if strata else S1.sample_tau(B, generator)[:, None]
        if K > 1:
            noise = torch.cat([noise[:, None], torch.randn(B, K - 1, *actions.shape[1:], generator=generator)], 1)
            if not strata:
                tau = torch.cat([tau, S1.sample_tau(B * (K - 1), generator).view(B, K - 1)], 1)
        return up(noise, actions.device), up(tau if K > 1 else tau[:, 0], actions.device)

    def flow_terms(self, ctx, b, generator, video_gen=None, teacher=None, kv=None, tau=None, noise=None):
        """tau, noise: fixed ones, in the shapes of flow_noise. With K draws a sample its error is their mean, so flow_sum and
        flow_n keep the size they have with one."""
        actions, mask = b["actions"], b["action_mask"].float()
        if noise is None and tau is None:
            noise, tau = self.flow_noise(actions, generator)
        many = tau.dim() == 2
        t, x = tau[..., None, None], actions[:, None] if many else actions
        x_tau, target = t * noise + (1 - t) * x, noise - x
        if many:                             # the draws one after the other: [B, K * chunk, dims]
            x_tau, target = x_tau.flatten(1, 2), target.flatten(1, 2)

        def error(v):                        # [B, chunk]
            if self.flow_parts is not None and self.flow_parts.on:
                self.flow_parts.add(v, target, b, noise.shape[1] if many else 1)
            err = dim_mean((v.float() - target) ** 2, b)
            return err.unflatten(1, noise.shape[1:3]).mean(1) if many else err
        # Only the samples with latents (has_video) run the video tokens and the teacher; the others
        # take the plain action pass. A micro-batch with no such sample is plain 2b exactly, bit for bit.
        has = b["has_video"].to(actions.device).bool() if video_gen is not None else None
        if video_gen is not None and self.uniform_video:
            v, vl = self.video_pass(ctx, x_tau, tau, b, video_gen, teacher, kv)
            err = error(v)
            out = dict(flow_sum=(err * mask).sum(), flow_n=number(mask.sum(), b))
            keep_rows(b, "flow", (err * mask).sum(1), mask.sum(1))
            keep_rows(b, "video", *vl.pop("video_rows"))
            out.update(vl)
            return out
        if video_gen is None or not bool(has.any()):
            v, feats = self.jepa_pass(ctx, x_tau, tau, b) if self.jepa is not None else (self.action_velocity(ctx, x_tau, tau, b), None)
            err = error(v)
            keep_rows(b, "flow", (err * mask).sum(1), mask.sum(1))
            out = dict(flow_sum=(err * mask).sum(), flow_n=number(mask.sum(), b) if "late" in b else float(mask.sum()))      # late: --async-opt-sync 1
            if "jepa_delta" in b:            # the one place where a future frame meets the model: the loss of the finished prediction
                out.update(self.jepa.terms(self.jepa.predict(feats), b, (err.detach() * mask).sum(1), mask.sum(1)))
                if "jepa_both" in b:         # --jepa-joint
                    from jepa_future import joint_terms
                    out.update(joint_terms(self.jepa.predict_joint(feats), b, b["jepa_ok"], b.get("jepa_whole")))
            if "grasp_use" in b:            # --grasp-event-weight: training batches alone have it
                from frontier import grasp_terms
                out.update(grasp_terms(self.jepa.predict_grasp(feats), b))
            return out
        iv = None
        if bool(has.all()):
            v, vl = self.video_pass(ctx, x_tau, tau, b, video_gen, teacher, kv)
        else:
            iv, ip = has.nonzero().squeeze(1), (~has).nonzero().squeeze(1)
            v_p = self.action_velocity(_ctx_rows(ctx, ip), x_tau[ip], tau[ip], _rows(b, ip))
            v_v, vl = self.video_pass(_ctx_rows(ctx, iv), x_tau[iv], tau[iv], _rows(b, iv), video_gen, teacher,
                                      None if kv is None else [(k[iv], w[iv]) for k, w in kv])
            v = torch.cat([v_p, v_v.to(v_p.dtype)])[torch.argsort(torch.cat([ip, iv]))]
        err = error(v)
        out = dict(flow_sum=(err * mask).sum(), flow_n=number(mask.sum(), b) if "late" in b else float(mask.sum()))
        keep_rows(b, "flow", (err * mask).sum(1), mask.sum(1))
        keep_rows(b, "video", *vl.pop("video_rows"), at=iv)
        out.update(vl)
        return out

    def action_velocity(self, ctx, x_tau, tau, b):
        """The action expert's velocity with no video tokens (plain 2b, or the action rows' adaptive
        norms alone with --action-adarms), or with --action-latent the clean current-frame tokens
        alone: never a noisy token, so nothing of the future is needed or denoised. A v2 batch zeroes
        the padded action numbers of the input, so they never reach the robot's own numbers."""
        if self.jepa is not None:
            return self.jepa_pass(ctx, x_tau, tau, b)[0]
        x_tau = mask_dims(x_tau, b)
        if self.clean_route():               # with K draws tau is [B, K]; the clean rows have a time of their own, 0
            vid = self.clean_inputs(tau if tau.dim() == 1 else tau[:, 0], b)
            return self.expert(ctx, x_tau, tau, b["state"], b["act_pos"], self.lm.rope, video=vid,
                               act_keys=b.get("action_valid"))[0]
        if self.video is not None and self.video.action_adarms:
            return self.expert(ctx, x_tau, tau, b["state"], b["act_pos"], self.lm.rope, video=self.action_mods(tau, b),
                               act_keys=b.get("action_valid"))[0]
        return self.expert(ctx, x_tau, tau, b["state"], b["act_pos"], self.lm.rope, act_keys=b.get("action_valid"))

    def jepa_pass(self, ctx, x_tau, tau, b, keep=None):
        """--jepa-future: the actions' velocity beside the rows that predict the future, in training, validation and serving alike,
        and the rows' states after the layers of keep (default: the one the prediction is read from). b["jepa_open"] [B]: the
        samples whose actions read the rows (without it: all). b["jepa_bidir"] [B] (--jepa-bidir): those whose rows read the first
        noise draw's actions, and whose other draws then read no row (without it: none, or all with jepa_two_way). b["jepa_clean"] [B]
        (--jepa-clean-action; only training and validation have it): those whose rows read a clean copy of the chunk (b["jepa_copy"], else b["actions"])
        and whose actions then read no row; b["jepa_blind"] [B]: those of them whose rows and copy read the pictures alone. With --jepa-look 1 each row starts from its own cell of the current picture, as the
        LM's first layer holds it (behind the stop-gradient, as all that the expert reads). Nothing here looks at a target."""
        cells = None
        if self.jepa.look is not None:
            from jepa_future import own_cells
            v0 = ctx["raw_v0"] if "raw_v0" in ctx else ctx["kv"][0][1]          # raw_v0: fast_serve.py's kv are read already
            cells = own_cells(v0, b["kind"] == KIND_IMAGE, self.n_image, math.isqrt(self.jepa.tokens))
        two = b.get("jepa_bidir")
        if two is None and self.jepa_two_way:
            two = torch.ones(len(b["act_pos"]), dtype=torch.bool, device=b["act_pos"].device)
        rows = self.jepa.rows(b["act_pos"], b.get("jepa_open"), keep=keep, given=b.get("jepa_given"), cells=cells, two_way=two)
        if "jepa_clean" in b:
            if two is not None:
                raise ValueError("--jepa-clean-action with --jepa-bidir: the rows read a clean copy of the actions or the noisy ones, not both")
            on, clean = b["jepa_clean"].bool(), b.get("jepa_copy", b["actions"]).to(x_tau.dtype)
            # zeros where no row reads the copy; its noise time is 0 everywhere
            rows["copy"] = dict(x=mask_dims(clean * on[:, None, None], b), tau=torch.zeros(len(on), device=clean.device, dtype=tau.dtype))
            rows["reads_copy"] = dict(on=on, blind=b["jepa_blind"].bool() & on, pictures=self.pictures(b))
        v, extra = self.expert(ctx, mask_dims(x_tau, b), tau, b["state"], b["act_pos"], self.lm.rope, video=rows, act_keys=b.get("action_valid"))
        return v, extra["feats"]

    def video_pass(self, ctx, x_tau, tau, b, video_gen, teacher=None, kv=None):
        """One expert pass over the action and video tokens of samples that all have latents.
        Returns the action velocity and the video terms (and the self-flow term with a teacher)."""
        x_all, tau_all = mask_dims(x_tau, b), tau
        # the video tokens, their copy of the actions and the teacher go by the first noise draw, whatever --flow-draws is
        x_tau, tau = (x_all, tau) if tau.dim() == 1 else (x_all[:, :b["act_pos"].shape[1]], tau[:, 0])
        vd = self.video_draws(b, video_gen, dual=teacher is not None)
        tau_v = tau
        if self.video.clean_p > 0:           # the video tokens' own copy of the actions: clean, or as noisy as the policy's
            tau_v = torch.where(vd["clean"], torch.zeros_like(tau), tau)
            vd["copy"] = dict(x=mask_dims(torch.where(vd["clean"][:, None, None], b["actions"].to(x_tau.dtype), x_tau), b),
                              tau=tau_v, blind=vd["blind"])
        vid = self.video_inputs(b, vd, tau, keep=(self.video.student_layer,) if teacher is not None else ())
        v, extra = self.expert(ctx, x_all, tau_all, b["state"], b["act_pos"], self.lm.rope, video=vid,
                               act_keys=b.get("action_valid"))
        vl = self.video_loss(extra, vd, tau_v, motion=self.motion_weight(b, vd))
        vl.pop("video_pred")
        if teacher is not None:
            vl["selfflow_sum"] = self.self_flow(teacher, kv, b, vd, tau, x_tau, extra)
        return v, vl

    # -- the clean current-frame latent as an input of the actions (--action-latent; V2.md, section 5g)
    def clean_route(self) -> bool:
        return self.video is not None and self.video.action_latent and not self.skip_clean_latent

    @staticmethod
    def clean_ok(b):
        """[B] which samples hold a real current-frame latent: has_clean (v2_example), else has_video."""
        return b["has_clean"] if "has_clean" in b else b["has_video"]

    def clean_inputs(self, tau, b):
        """The expert's video rows when only the clean current frame is there: b["latents"][:, 0], the
        frozen encoder's latent of the current picture. Targets behind it, if any, are not read."""
        if "video_frames" in b or "latents" not in b:
            raise RuntimeError("the actions of this model read the current frame's latent (--action-latent), and this "
                               "batch has none: run v2.clean_ready on it first, or set skip_clean_latent")
        B, A = b["act_pos"].shape
        z = self.video.normalise(b["latents"][:, 0])
        rows = [torch.full((B, A), SEG_ACTION, dtype=torch.long, device=tau.device)] if self.video.action_adarms else []
        rows.append(torch.full((B, N_PER_FRAME), SEG_CONTEXT, dtype=torch.long, device=tau.device))
        tau_seg = torch.stack([tau, tau.new_zeros(B), tau, tau], 1)       # the last two segments have no row
        return self.video.tokens(z, None, tau_seg, torch.cat(rows, 1), b["act_pos"], clean_ok=self.clean_ok(b),
                                 img=self.picture_mask(b))

    def picture_mask(self, b):
        """[B, L] the prefix up to the last picture token (causal, so its keys and values hold no word of the
        task and no state); None unless --video-blind-text."""
        return self.pictures(b) if self.video.blind_p else None

    @staticmethod
    def pictures(b):
        """[B, L] the prefix up to the last picture token."""
        is_img = (b["kind"] == KIND_IMAGE).long()
        return is_img.flip(1).cummax(1).values.flip(1).bool() & b["read_mask"].bool()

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
        noise = up(torch.randn(x.shape, generator=gen), dev)
        t = up(sample_video_tau(B, gen, self.video.shift), dev) if tau_t is None else tau_t
        s = up(sample_video_tau(B, gen, self.video.shift), dev)
        n_tok = Fr * N_PER_FRAME
        second = up(torch.rand(B, n_tok, generator=gen) < self.video.mask_ratio, dev)
        if not dual:
            second = torch.zeros_like(second)
        tau_tok = torch.where(second, s[:, None], t[:, None])                     # [B, tokens]
        tau_px = unpatchify(tau_tok[:, :, None].expand(-1, -1, PATCH_DIM), Fr)    # each token's time on its patch
        x_noisy = tau_px * noise + (1 - tau_px) * x
        vv = b.get("video_valid")       # [B, F]: False for a target past the episode's end (v2); None: all count
        cb = {}
        if self.video.clean_p > 0:           # last, so clean_p = 0 leaves every other draw as it was
            u = up(torch.rand(2, B, generator=gen), dev)
            real = b["action_valid"].any(1).to(dev) if "action_valid" in b else torch.ones(B, dtype=torch.bool, device=dev)
            clean = (u[0] < self.video.clean_p) & real       # human video has no action: it keeps its text
            cb = dict(clean=clean, blind=clean & (u[1] < self.video.blind_p))
        return dict(cb, ctx=z[:, 0] if self.video.context else None, x=x, noise=noise, t=t, s=s, second=second,
                    x_noisy=x_noisy, has=b["has_video"].to(dev).float(),
                    valid=None if vv is None else vv.to(dev).float(), **({"host": True} if "host" in b else {}))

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
                            b["act_pos"], keep=keep, stop_after=stop_after, offsets=b.get("video_offsets"),
                            clean_ok=self.clean_ok(b) if parts.action_latent else None,
                            copy=vd.get("copy"), img=self.picture_mask(b))

    def video_target_rows(self, h, vd):
        """The rows of the predicted frames (not the clean context frame)."""
        return h[:, N_PER_FRAME:] if vd["ctx"] is not None else h

    @staticmethod
    def video_token_weight(vd):
        """[B, tokens] 1 for a predicted frame's token that counts, 0 past the episode's end (v2's
        video_valid); None when every frame counts (v1)."""
        return None if vd.get("valid") is None else vd["valid"].repeat_interleave(N_PER_FRAME, 1)

    @torch.no_grad()
    def motion_weight(self, b, vd, cap=4.0):
        """[B, tokens] the training weight of each predicted patch under --video-motion-weight m, else None: 1 + m x
        min(d, cap), where d is the patch's mean absolute change from the current frame (normalised latents) over the mean
        of the sample's patches that count. Scaled to mean 1 over those patches, so every sample, and with it the loss and
        its counts, weighs what it did; a sample in which nothing changes keeps weight 1 everywhere."""
        m = self.video.motion
        if not m:
            return None
        now = self.video.normalise(b["latents"][:, :1])
        d = patchify(vd["x"] - now).abs().mean(-1).float()
        w = self.video_token_weight(vd)
        w = torch.ones_like(d) if w is None else w
        mean = lambda x: (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
        x = 1 + m * (d / mean(d).clamp(min=1e-6)).clamp(max=cap)
        return x / mean(x).clamp(min=1e-6)

    def video_loss(self, extra, vd, tau_a, edges=(0.25, 0.5, 0.75), motion=None):
        """motion: motion_weight's, on video_sum alone. The sums for the logs (by noise level, by sample) stay unweighted, so
        runs with and without it can be compared."""
        pred = self.video.video_out(self.video_target_rows(extra["video_h"], vd)).float()   # [B, tokens, 256]
        target = patchify(vd["noise"] - vd["x"])
        per_tok = ((pred - target) ** 2).mean(-1)                                           # [B, tokens]
        has = vd["has"]
        w = self.video_token_weight(vd)
        if w is None:
            tok = per_tok.shape[1]
            n_tok = has * tok
            out = dict(video_sum=(per_tok.sum(1) * has).sum(), video_n=number(has.sum(), vd) * tok)
        else:
            per_tok = per_tok * w
            n_tok = has * w.sum(1)
            out = dict(video_sum=(per_tok.sum(1) * has).sum(), video_n=number(n_tok.sum(), vd))
        if motion is not None:
            out["video_sum"] = ((per_tok * motion).sum(1) * has).sum()
        bins = torch.bucketize(tau_a.float(), up(torch.tensor(edges), tau_a.device))
        per_sample = per_tok.detach().sum(1) * has
        out["video_bin_sum"] = torch.zeros(len(edges) + 1, device=has.device).index_add_(0, bins, per_sample)
        out["video_bin_n"] = torch.zeros(len(edges) + 1, device=has.device).index_add_(0, bins, n_tok)
        out["video_rows"] = (per_sample, n_tok)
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
            _, ex_t = teacher.expert(t_ctx, x_tau, tau_a, b["state"], b["act_pos"], self.lm.rope, video=vid,
                                     act_keys=b.get("action_valid"))
            target = self.video_target_rows(ex_t["feats"][teacher.video.teacher_layer], vd).float()
        student = self.video.rep_head(self.video_target_rows(extra["feats"][self.video.student_layer], vd)).float()
        cos = F.cosine_similarity(student, target, dim=-1)                                  # [B, tokens]
        w = self.video_token_weight(vd)
        return ((1 - cos if w is None else (1 - cos) * w).sum(1) * vd["has"]).sum()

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
                                   video=self.video_inputs(b, vd, ta), act_keys=b.get("action_valid"))
            o = self.video_loss(extra, vd, ta)
            out[name] = o["video_sum"]
            if name == "video":
                out["video_n"] = o["video_n"]
                tv = vd["t"][:, None, None, None, None]
                x_hat = vd["x_noisy"] - tv * unpatchify(o["video_pred"], vd["x"].shape[1])
                has = vd["has"][:, None]
                if vd.get("valid") is not None:     # frames past the episode's end do not count
                    has = has * vd["valid"]
                out["x0_sum"] = (((x_hat - vd["x"]) ** 2).flatten(2).mean(-1) * has).sum()
                z_now = self.video.normalise(b["latents"])[:, :1]
                out["copy_sum"] = (((z_now - vd["x"]) ** 2).flatten(2).mean(-1) * has).sum()
                out["frames_n"] = (float(vd["has"].sum()) * vd["x"].shape[1] if vd.get("valid") is None
                                   else float(has.sum()))
        # The sharp check: nearly pure video noise (0.95), only the fifth of the tokens that change most, and
        # a third arm with another sample's true actions (one robot per batch: the Bridge validation frames)
        hi = self.video_draws(b, gen, tau_t=torch.full((B,), 0.95, device=actions.device))
        change = (patchify(hi["x"]) - patchify(self.video.normalise(b["latents"])[:, :1]).repeat(1, hi["x"].shape[1], 1)).pow(2).mean(-1)
        w = (change >= change.quantile(0.8, dim=1, keepdim=True)).float() * hi["has"][:, None]
        tw = self.video_token_weight(hi)
        w = w if tw is None else w * tw
        zero = torch.zeros_like(tau)
        for name, x_a, ta in (("clean", actions, zero), ("noise", noise, zero + 1), ("other", actions.roll(1, 0), zero)):
            _, extra = self.expert(ctx, x_a, ta, b["state"], b["act_pos"], self.lm.rope,
                                   video=self.video_inputs(b, hi, ta), act_keys=b.get("action_valid"))
            pred = self.video.video_out(self.video_target_rows(extra["video_h"], hi)).float()
            err = (pred - patchify(hi["noise"] - hi["x"])).pow(2).mean(-1)
            out["moving_" + name] = (err * w).sum()
        out["moving_n"] = float(w.sum())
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
        """No noisy video tokens at run time (pi-1, section 3.3)."""
        return self.vla.action_velocity(ctx, x, tau, self.b)


# ---------- Fewer waits for the GPU ----------
# Reading a number from the GPU (int(), .item(), a mask as an index) makes the CPU wait until the GPU has done all it was
# given, and the GPU then waits for the CPU. train.py --pack hands over what the CPU already knows: b["host"], the small
# tensors of the batch as they are on the CPU, and <name>_at, the places of the chosen tokens in [B * L]. A batch without
# them (validation, checks, run time, v1) takes the paths of before.
def host_parts(b, reads=False):
    """The extra keys of a robot or image-text batch that is still on the CPU. reads: read_places too (--sparse-last-lm)."""
    out = dict(host={k: v for k, v in b.items() if torch.is_tensor(v) and v.dim() <= 1})
    out["host"].update({k: b[k] for k in ("actions", "action_dim_mask", "action_valid") if k in b})
    out["lengths"] = b["attn"].sum(1).tolist()
    if "vlen" in b:
        out["vlengths"] = b["vlen"].tolist()
    masks = {f"{k}_at": b[f"{k}_tgt"] >= 0 for k in ("fast", "reason", "text") if f"{k}_tgt" in b}
    if "past_count" in b:
        masks["image_at"] = b["kind"] == KIND_IMAGE
    places = {k: m.flatten().nonzero().squeeze(1) for k, m in masks.items()}
    if reads:
        places.update(read_places(b, out["lengths"]))
    pin = torch.cuda.is_available()
    for k, at in places.items():
        out[k] = at.pin_memory() if pin else at
    return out


def read_places(b, lengths):
    """--sparse-last-lm: the tokens whose last LM output some loss reads (those with a FAST, reasoning or text target; the
    experts read keys and values), as reads_at, their places in [B * L], and reads_in, their places in the list of real
    tokens. Two at least, so that a batch without a target still goes through every weight, as it does without the flag
    (with gradients of zero). {} when every token is read: then there is nothing to leave out."""
    want = torch.stack([b[k] >= 0 for k in ("fast_tgt", "reason_tgt", "text_tgt") if k in b]).any(0)
    n = torch.tensor(lengths)
    real = torch.arange(want.shape[1]) < n[:, None]
    assert not bool((want & ~real).any()), "a target on a padding token"
    if int(want.sum()) < 2:
        want = want.flatten()
        want[real.flatten().nonzero().squeeze(1)[:2]] = True
        want = want.view_as(real)
    if bool((want == real).all()):
        return {}
    row, col = want.nonzero(as_tuple=True)
    return dict(reads_at=row * want.shape[1] + col, reads_in=(n.cumsum(0) - n)[row] + col)


def lm_reads(b):
    """The pair LanguageModel.forward takes, or None: the whole last output. With b["jepa_lm"] (--jepa-lm-queries; training and
    validation) its rows are a third part. With b["lm_split"] (--lm-nograd-split; training only): four parts, each None where there is nothing.
    With b["text_in"] (--fuse-text-lm; training only): five."""
    pair = (b["reads_at"], b["reads_in"]) if "reads_at" in b else None
    if "text_in" in b:
        return (*(pair or (None, None)), b.get("jepa_lm"), b.get("lm_split"), b["text_in"])
    if "lm_split" in b:
        return (*(pair or (None, None)), b.get("jepa_lm"), b["lm_split"])
    return (*(pair or (None, None)), b["jepa_lm"]) if "jepa_lm" in b else pair


def on_cpu(b):
    """The batch with its small tensors from the CPU copy, if it brought one."""
    return {**b, **b["host"]} if "host" in b else b


def keep_rows(b, name, total, n, at=None):
    """For the losses by source (train.py --source-losses): each sample's loss sum and count of one term, detached, in
    b["rows"][name] as [2, B], when the caller put a dict there. at: the samples they belong to (None: all, in order)."""
    if "rows" not in b:
        return
    r = torch.stack([total.detach().float(), n.detach().float()])
    if at is not None:
        r = r.new_zeros(2, b["ids"].shape[0]).index_copy(1, at, r)
    b["rows"][name] = r


def number(t, b):
    """A sum or count for the logs: a number, or, in a batch with a CPU copy, still a GPU tensor (numbers() reads all
    of a step's at once)."""
    return t.detach() if "host" in b else t.item()


class Later:
    """A float32 tensor in a loss dict whose log entries are worked out on the CPU: numbers() reads it with the rest and
    puts fn(its numpy array)'s entries in its place, the same numbers as reading it at once would give."""

    def __init__(self, t, fn):
        self.t, self.fn = t.detach(), fn


def numbers(out):
    """Every tensor of a loss dict as numbers (a list for a vector), in one read from the GPU."""
    return Reading(out).get()


class Reading:
    """numbers() in two halves. send (--async-opt-sync 1): the copy to the CPU starts now, behind the work that the GPU was given so far, and nothing waits; get()
    waits for that copy alone, not for what the GPU was given after it. It holds the numbers and no graph."""

    def __init__(self, out, send=False):
        ts = {k: v.t if isinstance(v, Later) else v for k, v in out.items() if torch.is_tensor(v) or isinstance(v, Later)}
        self.shapes, self.fns = {k: t.shape for k, t in ts.items()}, {k: v.fn for k, v in out.items() if isinstance(v, Later)}
        self.res = {k: None if k in ts else v for k, v in out.items()}
        self.flat, self.copied = torch.cat([t.detach().double().reshape(-1) for t in ts.values()]) if ts else None, None
        if send and self.flat is not None and self.flat.is_cuda:
            there = torch.empty(self.flat.shape, dtype=self.flat.dtype, pin_memory=True).copy_(self.flat, non_blocking=True)
            self.copied, self.flat = torch.cuda.current_stream(self.flat.device).record_event(), there

    def get(self):
        if self.shapes:
            if self.copied is not None:
                self.copied.synchronize()
            got, i = self.flat.tolist(), 0
            for k, shape in self.shapes.items():
                x, i = got[i:i + shape.numel()], i + shape.numel()
                if k in self.fns:
                    self.res.pop(k)
                    self.res.update(self.fns[k](np.asarray(x, np.float32).reshape(tuple(shape))))
                else:
                    self.res[k] = x[0] if not shape else x
            self.shapes, self.flat = {}, None
        return self.res


def up(t, device):
    """A small CPU tensor to the GPU without waiting for the copy."""
    if torch.device(device).type != "cuda" or t.device.type != "cpu":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


def chosen(h, b, name):
    """(h and the targets at the positions that have one, how many): name fast, reason or text."""
    tgt, at = b[f"{name}_tgt"], b.get(f"{name}_at")
    if at is None:
        sel = tgt >= 0
        return h[sel], tgt[sel], int(sel.sum())
    return FL.Take.apply(h.flatten(0, 1), at), tgt.flatten()[at], len(at)


KIND_TEXT, KIND_IMAGE, KIND_STATE, KIND_FAST, KIND_PAD = 0, 1, 2, 3, 4
_ROW_KEYS = ("kind", "state", "act_pos", "latents", "has_video", "pos", "read_mask", "actions", "action_mask", "action_dim_mask",
             "action_valid", "video_valid", "video_offsets", "has_clean")


def video_tokens(b) -> float:
    """The predicted frames' tokens that count in a robot batch: v1 every frame of a sample with
    video (VIDEO_OFFSETS of them); v2 with video_valid only the frames inside the episode."""
    has = b["has_video"].float()
    vv = b.get("video_valid")
    if vv is None:
        return float(has.sum().item()) * N_PER_FRAME * len(VIDEO_OFFSETS)
    return float((has[:, None] * vv.float()).sum().item()) * N_PER_FRAME


def mask_dims(x, b):
    """v2: zero the padded action numbers ([B, chunk, dims] x); v1 batches pass through untouched."""
    dm = b.get("action_dim_mask")
    return x if dm is None else x * dm.to(x.device, x.dtype)[:, None]


def dim_mean(err, b):
    """The mean over the last axis (the action numbers). A v2 batch pads actions from several robots
    to one size and carries action_dim_mask [B, dims]: then only the robot's own numbers count.
    Without it (v1), the plain mean, exactly as before."""
    dm = b.get("action_dim_mask")
    if dm is None:
        return err.mean(-1)
    dm = dm.to(err.device, err.dtype)[:, None]
    return (err * dm).sum(-1) / dm.sum(-1).clamp(min=1)


def _rows(b, idx):
    """The given samples of a robot batch (the keys the expert and the video parts read)."""
    return {k: b[k][idx] for k in _ROW_KEYS if k in b}


def _ctx_rows(ctx, idx):
    out = dict(kv=[(k[idx], v[idx]) for k, v in ctx["kv"]], read_mask=ctx["read_mask"][idx])
    if ctx.get("rope") is not None:
        out["rope"] = tuple(t[idx] for t in ctx["rope"])
    return out


def text_terms(lm, b, h):
    """The image-text loss of a batch from the LM's last output h [B, L, width]."""
    hs, tgt, n = chosen(h, b, "text")
    s, correct = word_ce(lm, hs, tgt)
    return dict(text_sum=s, text_n=n, text_correct=number(correct, b))


def _ce_piece(lm, h, tgt):
    logits = lm.logits(h).float()
    return torch.stack([F.cross_entropy(logits, tgt, reduction="sum"), (logits.argmax(-1) == tgt).sum().float()])


def word_ce(lm, h, tgt, piece=2048):
    """Summed cross-entropy over the word vocabulary at the selected positions, and the number of
    correct top-1 guesses (a tensor). Done in pieces of 2,048 positions, each recomputed in the backward pass,
    so a batch of long captions never holds all its 152k-wide logits at once."""
    from torch.utils.checkpoint import checkpoint
    total, correct = h.sum() * 0, torch.zeros((), device=h.device)
    for i in range(0, h.shape[0], piece):
        hi, ti = h[i:i + piece], tgt[i:i + piece]
        out = checkpoint(_ce_piece, lm, hi, ti, use_reentrant=False) if torch.is_grad_enabled() else _ce_piece(lm, hi, ti)
        total = total + out[0]
        correct = correct + out[1].detach()
    return total, correct


# ---------- Building ----------
def tiny_configs(lm_key):
    """Small random configs of the same classes, for tests on a laptop. The vocabulary stays at
    full size so the real tokenizer can be used. Both Qwen3 sizes get the same small Qwen3."""
    from transformers import GraniteMoeHybridConfig, Qwen3Config, SiglipVisionConfig
    if lm_key in ("qwen3", "qwen3-4b"):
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
        try:
            lm = AutoConfig.from_pretrained(repo, revision=REVISIONS[repo])
        except OSError:
            if "shape" not in LMS[lm_key]:
                raise
            from transformers import Qwen3Config     # not cached and offline: the recorded shape (meta builds)
            lm = Qwen3Config(**LMS[lm_key]["shape"])
        try:
            vision = SiglipVisionConfig.from_pretrained(VISION_REPO, revision=REVISIONS[VISION_REPO])
        except OSError:
            vision = SiglipVisionConfig(**SIGLIP_SHAPE)
    vision.vision_use_head = False     # the pooling head is not used (pilot: set on the config, not as a keyword)
    lm.use_cache = False
    return lm, vision


# google/siglip2-large-patch16-256's vision config, for a meta build when it is not cached.
SIGLIP_SHAPE = dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16,
                    image_size=256, patch_size=16, num_channels=3)


@contextlib.contextmanager
def params_on_meta():
    """Parameters are made on the meta device, buffers as usual (on the CPU). For train.py's FSDP
    path: every rank builds the model's shapes and its buffers (rotary tables, position ids) without
    allocating the weights, which then arrive sharded."""
    old = nn.Module.register_parameter

    def register(self, name, param):
        if param is not None and param.device.type != "meta":
            param = nn.Parameter(param.to("meta"), requires_grad=param.requires_grad)
        old(self, name, param)

    nn.Module.register_parameter = register
    try:
        yield
    finally:
        nn.Module.register_parameter = old


def build(lm_key, stage, weights="hub", tiny=False, meta=False, seed=0, video=None, v2=None, projector=None,
          empty=False, expert=None, jepa=None):
    """weights: "hub" (pretrained LM and vision encoder, strictly checked), or "random".
    meta=True builds shapes only (to count parameters without memory or downloads); empty=True
    builds the parameters on the meta device and the buffers on the CPU (train.py's FSDP path).
    video: None, or the VideoParts settings (stage 2b only; stage 3 of the plan).
    v2: None (v1), or the v2.V2Parts settings (stage 2b only; v2.settings_from_args).
    projector: "patch" (256 image tokens) or "merge" (64); default the LM's own (LMS).
    expert: None (the default layout), or expert_settings(): the action expert's width and MLP.
    jepa: None, or jepa_future.settings(): the rows that predict the future, which the actions read (stage 2b only)."""
    from transformers import AutoModelForCausalLM, SiglipVisionModel
    if lm_key not in LMS:
        raise ValueError(f"unknown --lm {lm_key}; choose from {', '.join(LMS)}")
    projector = projector or LMS[lm_key]["projector"]
    lm_cfg, v_cfg = configs(lm_key, tiny)
    hub = weights == "hub" and not tiny and not meta and not empty
    torch.manual_seed(seed)
    with torch.device("meta") if meta else (params_on_meta() if empty else contextlib.nullcontext()):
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
        lm = LanguageModel(hf, LMS[lm_key].get("own_rows", {}).values())
        proj = make_projector(projector, v_cfg.hidden_size, v_cfg.image_size // v_cfg.patch_size, lm.width)
        es = expert_shape(lm, lm_key, tiny, **(expert or {}))
        if v2 is not None and tiny:
            v2 = dict(v2, tiny=True)
        vla = VLA(vision, proj, lm, expert_mlp=es["mlp"], expert_width=es["width"], expert_heads=es["heads"],
                  action_parts=stage == "2b", video=video if stage == "2b" else None,
                  v2=v2 if stage == "2b" else None, jepa=jepa if stage == "2b" else None)
    if meta or empty:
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
    for repo in dict.fromkeys((LMS[lm_key]["repo"], tokenizer_repo(lm_key), VISION_REPO)):
        snapshot_download(repo, revision=REVISIONS[repo], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


# Keys a checkpoint from before 21 Dec 2026 lacks: the ViT head's instruction parts.
OPTIONAL_KEYS = ("vit_head.text_in.weight", "vit_head.text_in.bias", "vit_head.null_text")
MARKERS_KEY = "lm.markers"       # a 4B checkpoint from before 25 Dec 2026 lacks the markers' own rows


def marker_collisions(rows, ids, limit=0.999) -> dict:
    """{token id: the other ids whose row has a cosine above limit with its row}, for those of ids
    that have any. rows: the word table as the model uses it (LanguageModel.rows)."""
    u = F.normalize(rows.float(), dim=-1)
    out = {}
    for i in ids:
        near = (u @ u[i] > limit).nonzero().flatten().tolist()
        if near != [i]:
            out[int(i)] = [j for j in near if j != i]
    return out


def check_markers(vla):
    """Stops a new run whose model cannot tell one of its own markers from another token."""
    if vla.lm.markers is None:
        return
    bad = marker_collisions(vla.lm.rows(), vla.lm.marker_ids.tolist())
    if bad:
        raise SystemExit("marker tokens with the same word vector as other tokens: "
                         + ", ".join(f"{i} ({len(v)} others)" for i, v in bad.items()))


def load_weights(vla, state_dict) -> list:
    """load_state_dict, strictly, except for OPTIONAL_KEYS: an older checkpoint has no
    instruction parts in its ViT head, and those keep their zero start, with which the head works
    exactly as the unconditioned one. An older 4B checkpoint has no rows for its markers: they get
    the word table's, with which it was trained. Every other missing or unexpected key is still an error.
    Returns the keys that were filled in."""
    own = vla.state_dict()
    filled = [k for k in OPTIONAL_KEYS if k in own and k not in state_dict]
    if filled:
        state_dict = {**state_dict, **{k: own[k] for k in filled}}
    if MARKERS_KEY in own and MARKERS_KEY not in state_dict:
        filled.append(MARKERS_KEY)
        table = state_dict["lm.hf.model.embed_tokens.weight"]
        state_dict = {**state_dict, MARKERS_KEY: table[vla.lm.marker_ids.to(table.device)]}
    vla.load_state_dict(state_dict, strict=True)
    return filled


def read_checkpoint(path) -> dict:
    """One whole checkpoint file: final.pt, ckpt/latest.pt or weights/step<N>.pt. The sharded checkpoint of a run on several
    GPUs (ckpt/sharded, or an older ckpt/sharded-step<N>: one file per GPU and meta.pt) holds only pieces: the folder and
    everything in it are refused by name."""
    p = Path(path)
    if p.is_dir() or p.resolve().parent.name.startswith("sharded"):
        raise SystemExit(f"{path} is the sharded checkpoint of a run on several GPUs, which only a resume can read: every file holds one "
                         "GPU's piece. Give a weights/step<N>.pt (train.py --weights-every) or the final.pt of that run")
    return torch.load(p, map_location="cpu", weights_only=False, mmap=True)


def ema_weights(ck: dict, what="this checkpoint") -> tuple[dict, dict]:
    """(name -> tensor, info) of the evaluation EMA that train.py --eval-ema keeps. The one place that says where it is:
      ckpt/latest.pt                  "eval_ema": its "shadow", beside decay, every and updates
      final.pt and weights/step<N>.pt "ema", always with "ema_info"
    An "ema" without "ema_info" is the self-flow teacher of a video run (--ema-decay), under the same parameter names: it
    would load without a word and is another model, so it is never used and the checkpoint is refused."""
    kept = ck.get("eval_ema")
    if isinstance(kept, dict) and kept.get("shadow"):
        return kept["shadow"], {k: v for k, v in kept.items() if k != "shadow"}
    if ck.get("ema") and ck.get("ema_info"):
        return ck["ema"], dict(ck["ema_info"])
    raise SystemExit(f"{what} holds no evaluation EMA, which train.py --eval-ema writes"
                     + (". Its \"ema\" is the self-flow teacher that training resumes with, not weights to evaluate" if ck.get("ema") else ""))


def has_eval_ema(ck: dict) -> bool:
    """Whether ema_weights finds one."""
    try:
        return bool(ema_weights(ck))
    except SystemExit:
        return False


def apply_ema(vla, ema: dict, filled=()) -> int:
    """Put the evaluation EMA (ema_weights: parameter name -> tensor) into the model, in place of the raw weights. Every
    name must be one of the model's, and every weight that trains must be there: what is missing would stay raw, and the
    model would be neither the one nor the other. Two kinds may be missing: the word table, which never trains, and `filled`
    (what load_weights filled in, because the checkpoint is older than those parts). Returns the number of tensors."""
    own = vla.state_dict()
    unknown = [k for k in ema if k not in own]
    if unknown:
        raise ValueError(f"EMA weights the model does not have: {unknown[:5]}")
    table = getattr(getattr(vla, "lm", None), "word_table", None)
    missing = [n for n, q in vla.named_parameters() if q is not table and n not in ema and n not in set(filled)]
    if missing:
        raise ValueError(f"the EMA lacks {len(missing)} of the model's trained weights: {missing[:5]}")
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
                shift=a.get("video_shift", 3.0), mask_ratio=a.get("video_mask_ratio", 0.1),
                clean_p=a.get("video_clean_actions") or 0.0, blind_p=a.get("video_blind_text") or 0.0,
                motion=a.get("video_motion_weight") or 0.0,      # the training loss only: the model is the same
                action_latent=bool(a.get("action_latent")))      # missing (before 24 Dec): the actions read no latent


def jepa_settings(a):
    """The future rows' settings of build() (jepa_future.settings), or None for a run without --jepa-future."""
    if not (a if isinstance(a, dict) else vars(a)).get("jepa_future"):
        return None
    import jepa_future
    return jepa_future.settings(a)


def projector_of(a) -> str:
    """The projector a run used (train.py's arguments or a checkpoint's "args"). A checkpoint from
    before the 256-token projector records none: it used the 2 x 2 merge."""
    a = a if isinstance(a, dict) else vars(a)
    return a.get("projector") or "merge"


def build_from_args(a, stage=None, tiny=None, **kw):
    """The model a run's settings describe (train.py's arguments or a checkpoint's "args"), with
    random weights: the LM, the projector, the video parts and the v2 parts. kw goes to build()."""
    a = a if isinstance(a, dict) else vars(a)
    stage = stage or a["stage"]
    v2 = None
    if stage == "2b" and (any(a.get(k) for k in ("history", "reasoning", "value", "quality"))
                          or int(a.get("act_dim") or ACT_DIM) != ACT_DIM):
        import v2 as W                           # a run-v2 checkpoint also holds the v2 parts
        v2 = W.settings_from_args(a)
    kw.setdefault("weights", "random")
    kw.setdefault("expert", expert_settings(a))
    kw.setdefault("jepa", jepa_settings(a))
    return build(a["lm"], stage, tiny=a.get("tiny", False) if tiny is None else tiny,
                 video=video_settings(a) if stage == "2b" else None, v2=v2, projector=projector_of(a), **kw)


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
    mods = list(vla.lm.hf.model.layers)
    if vla.action_parts:
        mods += list(vla.expert.layers)
    for m in mods:
        m.compile(dynamic=dynamic)
    return len(mods)


def fast_experts(*mods, masked=False):
    """train.py --fast-experts: the action expert, the value expert and their copies (every ActionExpert and v2.ValueExpert in
    mods) attend without a mask tensor, and the value expert runs its layers as one function. The same functions of the same
    weights; nothing in a checkpoint changes. masked (--fast-experts 2): the value expert and its copy alone, and they keep their mask. Returns how
    many it found."""
    found = [m for x in mods if x is not None for m in x.modules() if isinstance(getattr(m, "fast", None), bool) and not (masked and isinstance(m, ActionExpert))]
    FL.MASKED[0] = masked
    for m in found:
        m.fast = True
    return len(found)


def enable_checkpointing(vla, lm_skip=0, lm_keep=0):
    """Recompute activations in the LM and the vision encoder (the pilot's setting). lm_skip: the last so many LM layers
    keep theirs (train.py --lm-checkpoint-skip): the same losses and gradients without their second forward pass, for
    more memory. The last ones, because the backward pass frees them first. lm_keep: the so many layers before those keep their MLP's
    two wide products and recompute the rest (train.py --lm-checkpoint-keep, fast_lm.keep_wide; compiled layers only)."""
    n = len(vla.lm.hf.model.layers)
    if lm_keep < 0 or lm_keep and lm_skip + lm_keep > n:
        raise ValueError(f"{lm_keep} LM layers that keep a part beside {lm_skip} that keep everything: the LM has {n}")
    if not 0 <= lm_skip <= n:
        raise ValueError(f"{lm_skip} LM layers without recomputation: the LM has {n}")
    kw = dict(gradient_checkpointing_kwargs={"use_reentrant": False})
    vla.lm.hf.gradient_checkpointing_enable(**kw)
    vla.vision.gradient_checkpointing_enable(**kw)
    for layer in vla.lm.hf.model.layers[n - lm_skip:]:
        layer.gradient_checkpointing = False
    for layer in vla.lm.hf.model.layers[n - lm_skip - lm_keep:n - lm_skip]:
        layer.keep_wide = True
