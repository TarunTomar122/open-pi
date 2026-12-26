"""The training step's fast paths (V2_PREFLIGHT.md, part 2b): the same functions as transformers' Qwen3 layers and vla's
expert layers, computed without padding and written as plain functions of tensors, so that torch.compile can fuse
their many small steps (norms, rotations, gates, dtype casts), which took as long as the matrix products.

LM layer. The real tokens of a micro-batch run end to end as one list [T, width]: no padding in the norms, the matrix
products and the residual stream. Only the attention itself puts queries, keys and values back into the right-padded
layout [B, L]. There the plain causal mask is enough: padding stands after a sequence's last token, and no token looks
ahead. A plain causal mask is what the FlashAttention kernel takes; with a padding mask, PyTorch uses a slower one.
Parameters, their names, FSDP's units and gradient checkpointing stay transformers' own: attach() only gives the model
and its layers a second way through forward, taken when a Flat is handed over. Every other call is as before.

FP8 (train.py --fp8-lm 1, off by default). The seven matrix products of each LM layer (q, k, v, o, gate, up, down) run
in float8 with one dynamic scale per tensor, computed from the tensor itself at each call. Nothing else changes: the
weights, their gradients, the optimiser, the EMAs and the checkpoints stay bf16/fp32, so a checkpoint made with FP8
loads and runs without it. Only passes with gradients use it; validation, the teacher and serving stay in bf16.
"""
from __future__ import annotations

import functools
import os
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ---------- rows of different lengths as one list of tokens ----------
class Flat:
    """The real tokens of a right-padded batch [B, L] as one list of T tokens. lengths: numbers, not a GPU tensor."""

    def __init__(self, lengths, device):
        n = np.asarray(lengths, np.int64)
        self.B, self.L, self.T = len(n), int(n.max()), int(n.sum())
        at = np.concatenate([i * self.L + np.arange(k) for i, k in enumerate(n)])
        pos = np.concatenate([np.arange(k) for k in n])
        put = lambda x: (torch.from_numpy(x).pin_memory() if torch.device(device).type == "cuda" else
                         torch.from_numpy(x)).to(device, non_blocking=True)
        self.at, self.pos = put(at), put(pos)            # each token's place in the padded batch, and in its sequence
        self.room = torch.empty((), device=device).expand(self.B, self.L)       # only its size matters

    def take(self, x):
        """[B, L or more, ...] -> [T, ...]"""
        return Take.apply(x[:, :self.L].flatten(0, 1), self.at)

    def pad(self, x, L=None):
        """[T, ...] -> [B, L, ...] with zeros at the padding (L: at least the longest sequence)."""
        out = Put.apply(x, self.at, self.B * self.L).unflatten(0, (self.B, self.L))
        if L is not None and L > self.L:
            out = torch.cat([out, out.new_zeros(self.B, L - self.L, *x.shape[1:])], 1)
        return out


class Take(torch.autograd.Function):
    """x[at] for places that are all different: the backward pass writes instead of adding (index_add is slow)."""

    @staticmethod
    def forward(ctx, x, at):
        ctx.save_for_backward(at)
        ctx.n = x.shape[0]
        return x.index_select(0, at)

    @staticmethod
    def backward(ctx, g):
        at, = ctx.saved_tensors
        return g.new_zeros((ctx.n, *g.shape[1:])).index_copy(0, at, g), None


class Put(torch.autograd.Function):
    """The other way round: a zero tensor of n rows with x at the places `at`."""

    @staticmethod
    def forward(ctx, x, at, n):
        ctx.save_for_backward(at)
        return x.new_zeros((n, *x.shape[1:])).index_copy(0, at, x)

    @staticmethod
    def backward(ctx, g):
        at, = ctx.saved_tensors
        return g.index_select(0, at), None, None


# ---------- the LM layer ----------
def rms(x, w, eps):
    """Qwen3RMSNorm: in float32, back to x's dtype, times the weight."""
    h = x.float()
    return w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def turn(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def lm_layer(x, cos, sin, at, room, w, shape):
    """One Qwen3 layer on T tokens [T, width]. room: any tensor [B, L], for the padded layout's size; w: the layer's eleven
    weights; shape: (eps, heads, kv heads, head size, the matrix products' dtype, FP8 or not). Returns the residual stream
    and the keys (after their norm, before the rotation) and values that the experts read, [T, kv heads, dim]."""
    (B, L), (eps, heads, kv_heads, dim, dt, fp8) = room.shape, shape
    n1, wq, wk, wv, qn, kn, wo, n2, wg, wu, wd = w
    lin = fp8_linear if fp8 else F.linear
    h = rms(x, n1, eps).to(dt)
    q = rms(lin(h, wq.to(dt)).unflatten(-1, (heads, dim)), qn, eps)
    k = rms(lin(h, wk.to(dt)).unflatten(-1, (kv_heads, dim)), kn, eps)
    v = lin(h, wv.to(dt)).unflatten(-1, (kv_heads, dim))
    grid = lambda t: Put.apply(t.to(dt), at, B * L).unflatten(0, (B, L)).transpose(1, 2)
    a = F.scaled_dot_product_attention(grid(turn(q, cos, sin)), grid(turn(k, cos, sin)), grid(v), is_causal=True,
                                       enable_gqa=heads != kv_heads)
    a = Take.apply(a.transpose(1, 2).flatten(2).flatten(0, 1), at)
    x = x + lin(a, wo.to(dt))
    h = rms(x, n2, eps).to(dt)
    return x + lin(F.silu(lin(h, wg.to(dt))) * lin(h, wu.to(dt)), wd.to(dt)), k, v


# ---------- FP8 matrix products for the LM layer (--fp8-lm 1) ----------
FP8 = {"on": False}      # set by turn_on_fp8(); read at each LM layer call, outside the compiled function
ALIGN = 16               # the float8 GEMMs want every dimension a multiple of 16 (rows are padded to it, then cut)
LM_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def to_fp8(x, dtype):
    """Dynamic per-tensor scaling: x times s inside the float8 type's range, s = the type's largest number over |x|'s
    largest (in float32). Returns the float8 tensor and 1 / s, which the product multiplies back in."""
    big = torch.finfo(dtype).max
    s = big / x.abs().amax().float().clamp(min=1e-12)
    return (x.float() * s).clamp(-big, big).to(dtype), s.reciprocal()


def pad_rows(x, n):
    """x [n, d] with zero rows up to the next multiple of ALIGN (zeros do not change the scale)."""
    return F.pad(x, (0, 0, 0, (-n) % ALIGN))


class Fp8Linear(torch.autograd.Function):
    """F.linear(x, w) for x [N, in] and w [out, in] (no bias), as torchao's "tensorwise" float8 recipe computes it: input
    and weight in e4m3 for the forward pass; the output's gradient in e5m2 for both products of the backward pass.
    Output and gradients come back in x's and w's own dtypes. Any N: the rows are padded to a multiple of 16 and cut."""

    @staticmethod
    def forward(ctx, x, w):
        n = x.shape[0]
        x8, sx = to_fp8(pad_rows(x, n), torch.float8_e4m3fn)
        w8, sw = to_fp8(w, torch.float8_e4m3fn)
        y = torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=x.dtype, use_fast_accum=True)
        ctx.save_for_backward(x8, sx, w8, sw)          # float8: half the bytes of the bf16 input
        ctx.n, ctx.x_dtype, ctx.w_dtype = n, x.dtype, w.dtype
        return y[:n]

    @staticmethod
    def backward(ctx, g):
        x8, sx, w8, sw = ctx.saved_tensors
        g8, sg = to_fp8(pad_rows(g, ctx.n), torch.float8_e5m2)
        # The second operand of _scaled_mm is column-major: .t().contiguous().t() gives that layout.
        gx = torch._scaled_mm(g8, w8.t().contiguous().t(), scale_a=sg, scale_b=sw, out_dtype=ctx.x_dtype)
        gw = torch._scaled_mm(g8.t().contiguous(), x8.t().contiguous().t(), scale_a=sg, scale_b=sx, out_dtype=ctx.w_dtype)
        return gx[:ctx.n], gw


def fp8_linear(x, w):
    return Fp8Linear.apply(x, w)


def fp8_refusal(device) -> str | None:
    """None if this device can run the float8 products, else why not. OPI_TEST_FP8_CPU=1 lets the laptop tests run them on
    the CPU (torch's CPU kernel: slow, but the same arithmetic)."""
    if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        return f"torch {torch.__version__} has no float8 matrix product (torch._scaled_mm)"
    dev = torch.device(device)
    if dev.type == "cpu" and os.environ.get("OPI_TEST_FP8_CPU") == "1":
        return None
    if dev.type != "cuda":
        return f"FP8 needs an NVIDIA GPU of compute capability 8.9 or newer (Ada or Hopper); this run is on the {dev.type}"
    if not torch.cuda.is_available():
        return "FP8 needs CUDA, which this torch cannot use"
    cc = torch.cuda.get_device_capability(dev)
    if cc < (8, 9):
        return (f"the {torch.cuda.get_device_name(dev)} has compute capability {cc[0]}.{cc[1]}; FP8 matrix products need "
                "8.9 or newer (L4, L40S, RTX 4090, H100, B200)")
    try:                     # the driver and cuBLAS must take it too
        fp8_probe(dev)
    except Exception as e:   # noqa: BLE001: whatever the kernel says is the reason
        return f"a test float8 product failed on {torch.cuda.get_device_name(dev)}: {type(e).__name__}: {e}"
    return None


def fp8_probe(dev):
    """One small float8 product on the device, forward and backward; raises if the kernel is missing."""
    x = torch.ones(ALIGN + 1, ALIGN, device=dev, dtype=torch.bfloat16, requires_grad=True)
    fp8_linear(x, torch.ones(ALIGN, ALIGN, device=dev, dtype=torch.bfloat16)).sum().backward()


def fp8_shapes_refusal(hf) -> str | None:
    """None if every LM matrix the products touch has both sizes a multiple of 16, else which one has not."""
    for i, layer in enumerate(hf.model.layers):
        for name in LM_LINEARS:
            m = getattr(layer.self_attn, name, None) or getattr(layer.mlp, name)
            if m.bias is not None or any(d % ALIGN for d in m.weight.shape):
                return f"layer {i}'s {name} is {tuple(m.weight.shape)}{' with a bias' if m.bias is not None else ''}; FP8 " \
                       f"needs sizes that are multiples of {ALIGN} and no bias"
    return None


def turn_on_fp8(on=True):
    """From now on, every LM layer pass on the flat path that records gradients uses fp8_linear for its seven products."""
    FP8["on"] = bool(on)


def layer_weights(m):
    s, p = m.self_attn, m.mlp
    return (m.input_layernorm.weight, s.q_proj.weight, s.k_proj.weight, s.v_proj.weight, s.q_norm.weight, s.k_norm.weight,
            s.o_proj.weight, m.post_attention_layernorm.weight, p.gate_proj.weight, p.up_proj.weight, p.down_proj.weight)


def mult_dtype(x):
    """The dtype matrix products run in: autocast's, or the input's own."""
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


COMPILED = {}


def own_name(g, name):
    return types.FunctionType(g.__code__.replace(co_name=name, co_qualname=name), g.__globals__, name, None, g.__closure__)


def call(f, args, shape, sizes, recompute=False):
    """f(*args, shape), through torch.compile once turn_on_compile() asked for it. sizes: (tensor, its dimensions that
    change from batch to batch); every other size, and shape, is a constant of the compiled function.
    recompute (compiled only): keep the inputs alone and compute the rest again in the backward pass. The checkpoint
    stands inside the compiled function, so one compiled pair of passes belongs together. Around it, the second pass
    can pick another compiled version than the first (another batch's), and torch stops with a CheckpointError."""
    if f not in COMPILED:
        return f(*args, shape)
    key = (shape, recompute)
    if key not in COMPILED[f]:
        g = lambda *a: f(*a, shape)
        # A name of its own: Dynamo remembers a function's numbers by its name and place in the file, and a number that
        # differed between two shapes (the experts' head counts) would become a variable, which the attention refuses.
        h = (lambda *a: checkpoint(g, *a, use_reentrant=False)) if recompute else g
        h = own_name(h, f"{f.__name__}_{sum(map(len, COMPILED.values()))}")
        COMPILED[f][key] = torch.compile(h, fullgraph=True)       # an error instead of a silent return to the slow path
    for t, dims in sizes:
        torch._dynamo.maybe_mark_dynamic(t, dims)
    return COMPILED[f][key](*args)


def turn_on_compile(vision=False):
    """Compile the two layer functions (vision: and SigLIP's), each at its first use (about a minute in all; torch keeps the result in
    TORCHINDUCTOR_CACHE_DIR, and a later start that finds it there takes seconds)."""
    cfg = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):       # with and without gradients, each dtype, each part
        if hasattr(cfg, name):
            setattr(cfg, name, max(getattr(cfg, name), 64))
    for f in (lm_layer, expert_layer) + ((vision_layer,) if vision else ()):
        COMPILED.setdefault(f, {})


def supported(hf) -> bool:
    c = hf.config
    return (type(hf.model).__name__ == "Qwen3Model" and not c.attention_bias and c.hidden_act == "silu"
            and set(getattr(c, "layer_types", None) or ["full_attention"]) == {"full_attention"} and not c.attention_dropout)


def attach(hf):
    """Gives a transformers Qwen3 model the flat path: hf.model(inputs_embeds=[T, width], flat=Flat) returns the last
    output after the final norm and every layer's (keys, values), each [T, ...]."""
    c = hf.config
    heads, kv_heads = c.num_attention_heads, c.num_key_value_heads
    dim = getattr(c, "head_dim", None) or c.hidden_size // heads

    def layer_forward(m, old, x, *a, flat=None, rope=None, recompute=False, **k):
        if flat is None:
            return old(x, *a, **k)
        dt = mult_dtype(x)
        fp8 = FP8["on"] and torch.is_grad_enabled()       # validation, the teacher and serving: always bf16
        with torch.autocast(x.device.type, enabled=False):
            return call(lm_layer, (x, *rope, flat.at, flat.room, layer_weights(m)), (c.rms_norm_eps, heads, kv_heads, dim, dt, fp8),
                        [(t, 0) for t in (x, *rope, flat.at)] + [(flat.room, 1)], recompute)

    def model_forward(m, old, *a, inputs_embeds=None, flat=None, **k):
        if flat is None:
            return old(*a, inputs_embeds=inputs_embeds, **k)
        x = inputs_embeds
        cos, sin = m.rotary_emb(x, flat.pos[None])
        rope, kv = (cos[0][:, None], sin[0][:, None]), []
        for layer in m.layers:
            ck = bool(COMPILED) and layer.training and torch.is_grad_enabled() and getattr(layer, "gradient_checkpointing", False)
            if ck:           # transformers' own checkpoint around the layer steps aside for the one in call()
                layer.gradient_checkpointing = False
            try:
                x, key, val = layer(x, flat=flat, rope=rope, recompute=ck)
            finally:
                if ck:
                    layer.gradient_checkpointing = True
            kv.append((key, val))
        return m.norm(x), kv

    for layer in hf.model.layers:
        layer.forward = functools.partial(layer_forward, layer, layer.forward)
    hf.model.forward = functools.partial(model_forward, hf.model, hf.model.forward)


# ---------- the vision encoder's layer (SigLIP) ----------
def vision_layer(x, w, shape):
    """One SigLIP encoder layer as transformers computes it, as a function of its sixteen weights and biases (under the
    caller's autocast)."""
    heads, eps = shape
    n1, b1, wq, bq, wk, bk, wv, bv, wo, bo, n2, b2, w1, c1, w2, c2 = w
    h = F.layer_norm(x, (x.shape[-1],), n1, b1, eps)
    q, k, v = (F.linear(h, a, b).unflatten(-1, (heads, -1)).transpose(1, 2) for a, b in ((wq, bq), (wk, bk), (wv, bv)))
    x = x + F.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2), wo, bo)
    h = F.layer_norm(x, (x.shape[-1],), n2, b2, eps)
    return x + F.linear(F.gelu(F.linear(h, w1, c1), approximate="tanh"), w2, c2)


def vision_weights(m):
    s, p = m.self_attn, m.mlp
    return tuple(t for l in (m.layer_norm1, s.q_proj, s.k_proj, s.v_proj, s.out_proj, m.layer_norm2, p.fc1, p.fc2)
                 for t in (l.weight, l.bias))


def attach_vision(vision):
    """Gives a transformers SigLIP the compiled layer, taken once turn_on_compile(vision=True) asked for it; every other
    call is transformers' own. Parameters, names, FSDP's units and checkpoints stay as they are."""
    enc = vision.vision_model.encoder
    c = enc.config
    if c.hidden_act != "gelu_pytorch_tanh" or c.attention_dropout:
        return False

    def layer_forward(m, old, x, *a, recompute=None, **k):
        if recompute is None:
            return old(x, *a, **k)
        return call(vision_layer, (x, vision_weights(m)), (c.num_attention_heads, c.layer_norm_eps), [(x, 0)], recompute)

    def encoder_forward(m, old, inputs_embeds, attention_mask=None, **k):
        if vision_layer not in COMPILED or attention_mask is not None:
            return old(inputs_embeds, attention_mask, **k)
        from transformers.modeling_outputs import BaseModelOutput
        x = inputs_embeds
        for layer in m.layers:
            ck = layer.training and torch.is_grad_enabled() and getattr(layer, "gradient_checkpointing", False)
            if ck:           # as in the LM: the checkpoint stands inside the compiled function
                layer.gradient_checkpointing = False
            try:
                x = layer(x, recompute=ck)
            finally:
                if ck:
                    layer.gradient_checkpointing = True
        return BaseModelOutput(last_hidden_state=x)

    for layer in enc.layers:
        layer.forward = functools.partial(layer_forward, layer, layer.forward)
    enc.forward = functools.partial(encoder_forward, enc, enc.forward)
    return True


# ---------- the experts' layer (vla.ExpertLayer) ----------
def modulate(h, mod, start: int, j: int):
    """VideoParts' adaptive norm on the rows from `start` on: j = 0 the attention norm's scale and shift, 2 the MLP norm's."""
    lay, off, idx = mod
    m = torch.gather(lay[:, :, j:j + 2] + off[j:j + 2], 1, idx).to(h.dtype)
    hm = h[:, start:] * (1 + m[:, :, 0]) + m[:, :, 1]
    return torch.cat([h[:, :start], hm], 1) if start else hm


def expert_layer(x, k_lm, v_lm, cos, sin, mask, rope, mod, w, shape):
    """vla.ExpertLayer.forward as a function of its thirteen weights, step for step (under the caller's autocast)."""
    (eps, heads, kv_heads, dim), start = shape[:4], shape[4]
    n1, n2, wq, wk, wv, wo, qn, kn, rk, rv, wg, wu, wd = w
    norm = lambda t, g: F.rms_norm(t, (t.shape[-1],), g, eps)

    def rotate(t, c, s):
        return turn(t, c[:, None].to(t.dtype), s[:, None].to(t.dtype))
    k_lm, v_lm = rotate(norm(k_lm, rk).transpose(1, 2), *rope), norm(v_lm, rv).transpose(1, 2)
    h = norm(x, n1)
    if mod is not None:
        h = modulate(h, mod, start, 0)
    v = F.linear(h, wv).unflatten(-1, (kv_heads, dim)).transpose(1, 2)
    dt = v.dtype
    q = rotate(norm(F.linear(h, wq).unflatten(-1, (heads, dim)), qn).transpose(1, 2), cos, sin).to(dt)
    k = rotate(norm(F.linear(h, wk).unflatten(-1, (kv_heads, dim)), kn).transpose(1, 2), cos, sin).to(dt)
    a = F.scaled_dot_product_attention(q, torch.cat([k_lm.to(dt), k], 2), torch.cat([v_lm.to(dt), v], 2), attn_mask=mask,
                                       enable_gqa=heads != kv_heads)
    x = x + F.linear(a.transpose(1, 2).flatten(2), wo)
    h = norm(x, n2)
    if mod is not None:
        h = modulate(h, mod, start, 2)
    return x + F.linear(F.silu(F.linear(h, wg)) * F.linear(h, wu), wd)


def expert_weights(m):
    return tuple(p.weight for p in (m.attn_norm, m.mlp_norm, m.q, m.k, m.v, m.o, m.q_norm, m.k_norm, m.read_k_norm,
                                    m.read_v_norm, m.gate, m.up, m.down))


def run_expert(m, x, k_lm, v_lm, cos, sin, mask, rope, mod, recompute=False):
    """m: a vla.ExpertLayer; mod: None, or VideoParts' (scales and shifts per segment, the layer's offsets, each row's
    segment, the first row they apply to)."""
    start = 0 if mod is None else mod[3]
    sizes = [(x, 0), (k_lm, (0, 1)), (v_lm, (0, 1)), (cos, 0), (sin, 0), (mask, (0, 3)), (rope[0], (0, 1)), (rope[1], (0, 1))]
    if mod is not None:
        sizes += [(mod[0], 0), (mod[2], 0)]
    return call(expert_layer, (x, k_lm, v_lm, cos, sin, mask, tuple(rope), None if mod is None else mod[:3], expert_weights(m)),
                (1e-6, m.heads, m.kv_heads, m.head_dim, start), sizes, recompute)
