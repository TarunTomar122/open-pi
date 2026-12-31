"""The training step's fast paths (V2_PREFLIGHT.md, part 2b): the same functions as transformers' Qwen3 layers and vla's
expert layers, computed without padding and written as plain functions of tensors, so that torch.compile can fuse
their many small steps (norms, rotations, gates, dtype casts), which took as long as the matrix products.

LM layer. The real tokens of a micro-batch run end to end as one list [T, width]: no padding in the norms, the matrix
products and the residual stream. Only the attention itself puts queries, keys and values back into the right-padded
layout [B, L]. There the plain causal mask is enough: padding stands after a sequence's last token, and no token looks
ahead. A plain causal mask is what the FlashAttention kernel takes; with a padding mask, PyTorch uses a slower one.
Parameters, their names, FSDP's units and gradient checkpointing stay transformers' own: attach() only gives the model
and its layers a second way through forward, taken when a Flat is handed over. Every other call is as before.

Two options on top (V2.md section 6e). --varlen-lm: the attention takes the list of tokens as it is, with each sequence's
first place in it, so nothing goes back to [B, L] (varlen()). --sparse-last-lm: the last layer computes what comes after
its attention, and the final norm, only where a loss reads them (Flat.reads).

Rows behind the sequences (Behind; train.py --jepa-lm-queries): learned rows that stand after each sequence's last token and read it, layer
by layer, through the LM's own weights (lm_behind). No token reads them, so every number of the pass above is the one without them.

Sequences without a loss (Quiet; train.py --lm-nograd-split): each layer runs them in the same call, after the others and without a graph.
"""
from __future__ import annotations

import functools
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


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
        self.reads = None        # --sparse-last-lm: which of the T tokens the last layer's output is needed at
        self.behind = None       # --jepa-lm-queries: rows that read the sequences and that no token reads (Behind)
        self.quiet = None        # --lm-nograd-split: the micro-batch's other sequences, which no loss trains the LM on (Quiet)
        self.front = None        # --fuse-text-lm: the Flat of the sequences that a Behind's rows stand behind, the first of this list (None: all of it)
        self.own_size = False    # True: the number of sequences, B, changes from batch to batch, so the compiled layer may not fix it
        self.cu = put(np.concatenate([[0], np.cumsum(n)]).astype(np.int32)) if VARLEN else None      # --varlen-lm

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


class Quiet:
    """The sequences of a micro-batch from which no loss reaches the LM (train.py --lm-nograd-split; lm_split.Split), beside the Flat of the others. The experts
    read their keys and values, detached, so they need the forward pass alone. Each layer runs them inside its own call, right after the others, without a
    graph: under FSDP2 the layer's weights are there already, so nothing is gathered and nothing is sent that would not be without them.
    x [T, width]: their tokens' word vectors, then their states; flat: their Flat; kv: each layer's keys and values, as lm_layer gives them."""

    def __init__(self, x, flat):
        self.x, self.flat, self.rope, self.kv, self.done = x.detach(), flat, None, [], 0

    def step(self, i, run):
        """Layer i: run(states) -> (states, keys, values). Once: a layer that is recomputed in the backward pass comes here again, and has nothing to do."""
        if i < self.done:
            return
        with torch.no_grad():
            self.x, k, v = run(self.x)
        self.kv.append((k, v))
        self.done += 1

    def take(self):
        """(the last states, the keys and values of every layer), and lets go of them: the graph of the others' pass holds on to this object."""
        out = self.x, self.kv
        self.x, self.kv = None, []
        return out


# ---------- the LM layer ----------
def rms(x, w, eps):
    """Qwen3RMSNorm: in float32, back to x's dtype, times the weight."""
    h = x.float()
    return w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def turn(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def lm_layer(x, cos, sin, at, room, w, shape, cu=None, reads=None):
    """One Qwen3 layer on T tokens [T, width]. room: any tensor [B, L], for the padded layout's size; w: the layer's eleven
    weights; shape: (eps, heads, kv heads, head size, the matrix products' dtype). Returns the residual stream and the
    keys (after their norm, before the rotation) and values that the experts read, [T, kv heads, dim].
    cu (--varlen-lm): each sequence's first place in the list, and T; room is then [1, L] and `at` is not read.
    reads (--sparse-last-lm, the last layer only): the R places of the list at which the residual stream is needed; it comes
    back as [R, width]. The keys and values are made before that, for all T tokens."""
    (B, L), (eps, heads, kv_heads, dim, dt) = room.shape, shape
    n1, wq, wk, wv, qn, kn, wo, n2, wg, wu, wd = w
    h = rms(x, n1, eps).to(dt)
    q = rms(F.linear(h, wq.to(dt)).unflatten(-1, (heads, dim)), qn, eps)
    k = rms(F.linear(h, wk.to(dt)).unflatten(-1, (kv_heads, dim)), kn, eps)
    v = F.linear(h, wv.to(dt)).unflatten(-1, (kv_heads, dim))
    if cu is None:
        grid = lambda t: Put.apply(t.to(dt), at, B * L).unflatten(0, (B, L)).transpose(1, 2)
        a = F.scaled_dot_product_attention(grid(turn(q, cos, sin)), grid(turn(k, cos, sin)), grid(v), is_causal=True,
                                           enable_gqa=heads != kv_heads)
        a = Take.apply(a.transpose(1, 2).flatten(2).flatten(0, 1), at)
    else:
        a = varlen(turn(q, cos, sin).to(dt), turn(k, cos, sin).to(dt), v.to(dt), cu, L).flatten(1)
    if reads is not None:
        a, x = Take.apply(a, reads), Take.apply(x, reads)
    x = x + F.linear(a, wo.to(dt))
    h = rms(x, n2, eps).to(dt)
    return x + F.linear(F.silu(F.linear(h, wg.to(dt))) * F.linear(h, wu.to(dt)), wd.to(dt)), k, v


def lm_layer_more(x, cos, sin, at, room, cu, reads, w, shape):
    """lm_layer with --varlen-lm or --sparse-last-lm: a function of its own, so that a run without them compiles what it did."""
    return lm_layer(x, cos, sin, at, room, w, shape, cu, reads)


class Behind:
    """R rows a sequence that stand behind its last token: x [B, R, width], at the places n, n + 1, ... of a sequence of n tokens (lengths). They read
    the tokens of `sees` [B, L] and each other, both ways. They run through the first `layers` layers; out: their states after those. fast:
    no mask tensor (unmask), so that FlashAttention takes the call."""

    def __init__(self, x, lengths, sees, layers, fast=False):
        (B, R), L = x.shape[:2], int(max(lengths))
        self.x, self.layers, self.out = x, int(layers), None
        put = lambda t: (t.pin_memory() if x.is_cuda else t).to(x.device, non_blocking=True)      # a plain .to() waits until the GPU has done all it was given
        self.places = put(torch.as_tensor(np.asarray(lengths, np.int64)[:, None] + np.arange(R)))
        real = torch.arange(L)[None] < torch.as_tensor(np.asarray(lengths, np.int64))[:, None]
        sees = torch.cat([sees[:, :L].to(x.device, torch.bool) & put(real), torch.ones(B, R, dtype=torch.bool, device=x.device)], 1)
        self.mask = sees[:, None, None].expand(B, 1, R, L + R)
        if fast:
            self.mask = unmask(self.mask, [R])
        self.rope = None                  # the angles at their places (attach)


def lm_behind(x, k, v, cos, sin, at, room, own_cos, own_sin, mask, w, shape):
    """The same Qwen3 layer on the rows of a Behind, x [B, R, width]. k, v: what lm_layer gave for the T tokens, [T, kv heads, dim], with their
    gradient. The rows read them and their own keys and values under `mask` (attend). Nothing of x goes back to a token."""
    (B, L), (eps, heads, kv_heads, dim, dt) = room.shape, shape
    n1, wq, wk, wv, qn, kn, wo, n2, wg, wu, wd = w
    h = rms(x, n1, eps).to(dt)
    split = lambda t, n: t.unflatten(-1, (n, dim)).transpose(1, 2)
    q = turn(rms(split(F.linear(h, wq.to(dt)), heads), qn, eps), own_cos, own_sin).to(dt)
    mine = turn(rms(split(F.linear(h, wk.to(dt)), kv_heads), kn, eps), own_cos, own_sin).to(dt)
    grid = lambda t: Put.apply(t.to(dt), at, B * L).unflatten(0, (B, L)).transpose(1, 2)
    a = attend(q, torch.cat([grid(turn(k, cos, sin)), mine], 2), torch.cat([grid(v), split(F.linear(h, wv.to(dt)), kv_heads)], 2), mask, heads != kv_heads)
    x = x + F.linear(a.transpose(1, 2).flatten(2), wo.to(dt))
    h = rms(x, n2, eps).to(dt)
    return x + F.linear(F.silu(F.linear(h, wg.to(dt))) * F.linear(h, wu.to(dt)), wd.to(dt))


class Joined:
    """Behind's rows in one list with the tokens (train.py --jepa-lm-fast; needs --varlen-lm): every matrix product, norm and rotation runs once, on the
    T tokens and the rows together, and only the attention is called twice. x [n, R, width]: the rows of n of the sequences, those numbered
    `which`. reads: for each of them the places in the sequence that its rows read, numbers on the CPU; they also read each other, both ways. out: as Behind's."""

    def __init__(self, x, lengths, which, reads, layers):
        (n, R), lengths = x.shape[:2], np.asarray(lengths, np.int64)
        start, T = np.concatenate([[0], np.cumsum(lengths)]), int(lengths.sum())
        self.x, self.layers, self.out, self.rope = x, int(layers), None, None
        put = lambda a: (torch.from_numpy(a).pin_memory() if x.is_cuda else torch.from_numpy(a)).to(x.device, non_blocking=True)
        self.places = put((lengths[which][:, None] + np.arange(R)).reshape(1, -1))
        self.at = put(np.concatenate([np.concatenate([start[i] + np.asarray(r, np.int64), T + j * R + np.arange(R)]) for j, (i, r) in enumerate(zip(which, reads))]))
        self.cu_q = put((np.arange(n + 1) * R).astype(np.int32))
        self.cu_k = put(np.concatenate([[0], np.cumsum([len(r) + R for r in reads])]).astype(np.int32))


def lm_layer_joined(x, rows, cos, sin, own_cos, own_sin, room, cu, reads, at_k, cu_q, cu_k, w, shape):
    """lm_layer with --varlen-lm on the T tokens x and lm_behind on the rows [n, R, width], in one list. cos, sin: the tokens' angles; own_*: the
    rows', [n R, 1, dim]. at_k, cu_q, cu_k: Joined's. Returns lm_layer's three and the rows."""
    (n, R), T, L, (eps, heads, kv_heads, dim, dt) = rows.shape[:2], x.shape[0], room.shape[1], shape
    n1, wq, wk, wv, qn, kn, wo, n2, wg, wu, wd = w
    y, c, s = torch.cat([x, rows.flatten(0, 1)]), torch.cat([cos, own_cos]), torch.cat([sin, own_sin])
    h = rms(y, n1, eps).to(dt)
    q = turn(rms(F.linear(h, wq.to(dt)).unflatten(-1, (heads, dim)), qn, eps), c, s).to(dt)
    k = rms(F.linear(h, wk.to(dt)).unflatten(-1, (kv_heads, dim)), kn, eps)
    v = F.linear(h, wv.to(dt)).unflatten(-1, (kv_heads, dim))
    kr = turn(k, c, s).to(dt)
    a = varlen(q[:T], kr[:T], v[:T].to(dt), cu, L)
    b = across(q[T:], Take.apply(kr, at_k), Take.apply(v.to(dt), at_k), cu_q, cu_k, R, L + R)
    y = y + F.linear(torch.cat([a, b]).flatten(1), wo.to(dt))
    h = rms(y, n2, eps).to(dt)
    y = y + F.linear(F.silu(F.linear(h, wg.to(dt))) * F.linear(h, wu.to(dt)), wd.to(dt))
    x = y[:T] if reads is None else Take.apply(y[:T], reads)
    return x, k[:T], v[:T], y[T:].unflatten(0, (n, R))


def layer_weights(m):
    s, p = m.self_attn, m.mlp
    return (m.input_layernorm.weight, s.q_proj.weight, s.k_proj.weight, s.v_proj.weight, s.q_norm.weight, s.k_norm.weight,
            s.o_proj.weight, m.post_attention_layernorm.weight, p.gate_proj.weight, p.up_proj.weight, p.down_proj.weight)


def mult_dtype(x):
    """The dtype matrix products run in: autocast's, or the input's own."""
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


# ---------- attention on the list of tokens itself (train.py --varlen-lm) ----------
VARLEN = []              # what varlen() runs: empty (the padded layout, as before), ["flash"] or ["reference"]


def varlen(q, k, v, cu, longest):
    """Causal attention inside each sequence of a list of T tokens: q [T, heads, dim], k and v [T, kv heads, dim]. cu: int32
    [B + 1], each sequence's first place in the list, and T; longest: the longest one's length. Token t of a sequence that starts
    at s reads the places s ... t, so no token reads another sequence. The same function as lm_layer's padded call, without its
    padding. "flash": PyTorch's own FlashAttention entry point for such lists (torch.nn.attention.varlen; a GPU, bf16);
    window (-1, 0) is its causal mask. "reference": the same thing in plain PyTorch, for tests (it reads cu on the CPU)."""
    if VARLEN == ["reference"]:
        return varlen_reference(q, k, v, cu)
    from torch.nn.attention.varlen import varlen_attn
    return varlen_attn(q, k, v, cu, cu, longest, longest, window_size=(-1, 0), enable_gqa=q.shape[1] != k.shape[1])


def varlen_reference(q, k, v, cu):
    """varlen() written out: one sequence after the other, every key head shared by its group of query heads."""
    n, out = q.shape[1] // k.shape[1], []
    for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
        a, b, c = q[s:e].transpose(0, 1), k[s:e].transpose(0, 1), v[s:e].transpose(0, 1)
        score = a.float() @ b.float().repeat_interleave(n, 0).transpose(1, 2) / q.shape[2] ** 0.5
        score = score.masked_fill(torch.ones(e - s, e - s, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
        out.append((score.softmax(-1) @ c.float().repeat_interleave(n, 0)).transpose(0, 1))
    return torch.cat(out).to(q.dtype)


def across(q, k, v, cu_q, cu_k, most_q, most_k):
    """Attention without a causal mask from one list to another: the queries cu_q[i] ... cu_q[i + 1] read all the keys cu_k[i] ... cu_k[i + 1] and no
    other. q [Tq, heads, dim], k and v [Tk, kv heads, dim]; most_q, most_k: no group is longer. As varlen(): the GPU's kernel or the reference."""
    if VARLEN == ["reference"]:
        n, out, (cq, ck) = q.shape[1] // k.shape[1], [], (cu_q.tolist(), cu_k.tolist())
        for i in range(len(cq) - 1):
            a, b, c = q[cq[i]:cq[i + 1]].transpose(0, 1), k[ck[i]:ck[i + 1]].transpose(0, 1), v[ck[i]:ck[i + 1]].transpose(0, 1)
            score = a.float() @ b.float().repeat_interleave(n, 0).transpose(1, 2) / q.shape[2] ** 0.5
            out.append((score.softmax(-1) @ c.float().repeat_interleave(n, 0)).transpose(0, 1))
        return torch.cat(out).to(q.dtype)
    from torch.nn.attention.varlen import varlen_attn
    return varlen_attn(q, k, v, cu_q, cu_k, most_q, most_k, window_size=(-1, -1), enable_gqa=q.shape[1] != k.shape[1])


def check_across(device, dt=torch.bfloat16, compiled=False):
    """across() on this machine against the padded call with a mask, once before a run relies on it, on random numbers of its own generator: the
    outputs and gradients agree up to rounding. compiled: through torch.compile, with the sizes that change marked as call() marks them for
    lm_layer_joined. Raises if not. Returns the largest differences, as check_varlen."""
    g, dev, R, n_k = torch.Generator().manual_seed(1), torch.device(device), 64, [700, 65, 333, 64]
    B, cu_q, cu_k = len(n_k), torch.arange(5, dtype=torch.int32) * R, torch.tensor([0, *np.cumsum(n_k)], dtype=torch.int32)
    q, k, v, back = (torch.randn(t, h, 128, generator=g).to(dev, dt) for t, h in ((B * R, 32), (sum(n_k), 8), (sum(n_k), 8), (B * R, 32)))
    f = Flat(n_k, dev)
    mask = (torch.arange(f.L)[None] < torch.tensor(n_k)[:, None]).to(dev)[:, None, None]
    fun = lambda q, k, v, cu_q, cu_k, room: across(q, k, v, cu_q, cu_k, R, room.shape[1] + R)          # the longest group as lm_layer_joined has it
    if compiled:
        fun = torch.compile(fun, fullgraph=True)

    def both(listed):
        xs = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
        if listed:
            args = (*xs, cu_q.to(dev), cu_k.to(dev), f.room[:1, R:])
            if compiled:
                for t, d in zip(args, (0, 0, 0, 0, 0, 1)):
                    torch._dynamo.maybe_mark_dynamic(t, d)
            y = fun(*args)
        else:
            grid = lambda t: Put.apply(t, f.at, B * f.L).unflatten(0, (B, f.L)).transpose(1, 2)
            y = F.scaled_dot_product_attention(xs[0].unflatten(0, (B, R)).transpose(1, 2), grid(xs[1]), grid(xs[2]), attn_mask=mask, enable_gqa=True).transpose(1, 2).flatten(0, 1)
        return [y.detach().float()] + [t.float() for t in torch.autograd.grad(y, xs, back)]
    a, b = both(True), both(False)
    far, slope = float((a[0] - b[0]).abs().max()), max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(a[1:], b[1:]))
    if not (far < 0.05 and slope < 0.05):
        raise RuntimeError(f"attention from one list to another is {far:.3g} off the padded call, {slope:.3g} in its gradients")
    return far, slope


def can_join(device, compiled=False) -> str:
    """--jepa-lm-fast on this machine, after turn_on_varlen(): "" when Joined's attention works here, else why not. compiled: as the layers will call it."""
    if not VARLEN:
        return "--varlen-lm does not work here"
    try:
        if VARLEN != ["reference"]:
            check_across(device, compiled=compiled)
        return ""
    except Exception as e:              # as turn_on_varlen: the run goes on without
        return f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else 'no message'}"


def turn_on_varlen(device, compiled=False, reference=False):
    """--varlen-lm: from here on the packed LM attends on the list of tokens. A run asks once at its start, and this machine
    has to show that it can: check_varlen(). If it cannot (no GPU, a PyTorch without the kernel, numbers that are off), the
    padded layout stays, which is the same function. Returns what the start-up line says: (on or not, why)."""
    VARLEN.clear()
    if reference:
        VARLEN.append("reference")
        return True, "the reference in plain PyTorch"
    if torch.device(device).type != "cuda":
        return False, "FlashAttention's kernel for lists of tokens needs an NVIDIA GPU"
    VARLEN.append("flash")
    try:
        far, slope = check_varlen(device, compiled)
        return True, f"{far:.1g} off the padded call on random numbers, {slope:.1g} in its gradients"
    except Exception as e:              # whatever this PyTorch or this GPU lacks: the run goes on with the padded layout
        VARLEN.clear()
        return False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else 'no message'}"


def check_varlen(device, compiled=False, dt=torch.bfloat16):
    """varlen() on this machine against the padded call, at the LM's head counts, on sequences of 1 to 700 tokens from its own
    generator. The outputs and the gradients agree up to rounding, and a sequence's output stays the same bit for bit when all
    the others' numbers change. compiled: through torch.compile, as the layers will call it. Raises if not. Returns the largest
    differences (of the output, of a gradient over that gradient's largest number)."""
    g, dev, lengths = torch.Generator().manual_seed(0), torch.device(device), [700, 1, 333, 2, 64]
    f, heads, kv_heads, dim = Flat(lengths, dev), 32, 8, 128
    q, k, v, back = (torch.randn(f.T, h, dim, generator=g).to(dev, dt) for h in (heads, kv_heads, kv_heads, heads))
    fun = lambda q, k, v, cu, room: varlen(q, k, v, cu, room.shape[1])
    if compiled:
        fun = torch.compile(fun, fullgraph=True, dynamic=True)

    def both(which):
        xs = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
        if which == "list":
            y = fun(*xs, f.cu, f.room[:1])
        else:
            grid = lambda t: Put.apply(t, f.at, f.B * f.L).unflatten(0, (f.B, f.L)).transpose(1, 2)
            y = Take.apply(F.scaled_dot_product_attention(*map(grid, xs), is_causal=True, enable_gqa=True).transpose(1, 2).flatten(0, 1), f.at)
        return [y.detach().float()] + [t.float() for t in torch.autograd.grad(y, xs, back)]
    a, b = both("list"), both("padded")
    far = float((a[0] - b[0]).abs().max())
    slope = max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(a[1:], b[1:]))
    if not (far < 0.05 and slope < 0.05):
        raise RuntimeError(f"attention on the list of tokens is {far:.3g} off the padded call, {slope:.3g} in its gradients")
    s, e = int(f.cu[2]), int(f.cu[3])               # the sequence of 333: every other token's numbers change
    with torch.no_grad():
        own = lambda t: torch.cat([-3 * t[:s], t[s:e], 5 * t[e:]])
        if not torch.equal(fun(q, k, v, f.cu, f.room[:1])[s:e], fun(own(q), own(k), own(v), f.cu, f.room[:1])[s:e]):
            raise RuntimeError("attention on the list of tokens lets one sequence read another")
    return far, slope


# ---------- which FlashAttention runs (train.py --flash-attn-impl) ----------
FLASH_ON = ("cuda",)     # the devices whose attention PyTorch's switch replaces (the tests add the CPU, with kernels of their own)


def flash_calls(device, experts=False):
    """The run's attention calls without a mask tensor, but for the lists of tokens (check_varlen, check_across), on random numbers of an own generator, forward and backward:
    the vision encoders', the LM's padded one, one token that reads a sequence (the gate's word by word decoding), and with experts (--fast-experts 1) the experts'.
    Returns {name: [the output, the gradients]}."""
    g, dev, out = torch.Generator().manual_seed(2), torch.device(device), {}
    shapes = dict(vision=(4, 16, 16, 256, 256, 64, {}), padded=(3, 32, 8, 300, 300, 128, dict(is_causal=True)), one_token=(1, 32, 8, 1, 300, 128, {}))
    if experts:              # with unmask()'s 8 more numbers a head
        shapes["experts"] = (4, 16, 8, 264, 1164, 136, dict(scale=128 ** -0.5))
    for name, (B, heads, kv_heads, n, m, dim, how) in shapes.items():
        q, k, v, back = (torch.randn(B, h, t, dim, generator=g).to(dev, torch.bfloat16) for h, t in ((heads, n), (kv_heads, m), (kv_heads, m), (heads, n)))
        xs = [t.requires_grad_(True) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(*xs, enable_gqa=heads != kv_heads, **how)
        out[name] = [t.detach().float() for t in (y, *torch.autograd.grad(y, xs, back))]
    return out


def turn_on_flash(name, device, compiled=False, varlen=False, joined=False, experts=False):
    """--flash-attn-impl: PyTorch's own switch (torch.nn.attention.activate_flash_attention_impl) puts another FlashAttention, "FA4" or "FA3", under every call that the bundled
    one takes. This machine has to show at the start that it can: every kind of call the run makes gives the bundled kernel's outputs and gradients up to rounding
    (flash_calls; varlen, joined: check_varlen and check_across too, compiled as the layers are). If anything fails, the bundled one is back before this returns.
    Returns (on or not, why), as turn_on_varlen."""
    if torch.device(device).type not in FLASH_ON:
        return False, "it needs an NVIDIA GPU"
    held = list(VARLEN)
    try:
        import torch.nn.attention as A
        if not all(callable(getattr(A, f"{f}_flash_attention_impl", None)) for f in ("activate", "restore", "current")):
            return False, f"PyTorch {torch.__version__} has no switch for it (torch.nn.attention.activate_flash_attention_impl)"
        turn_off_flash()
        want = flash_calls(device, experts)
        A.activate_flash_attention_impl(name)
        if A.current_flash_attention_impl() != name:
            raise RuntimeError(f"PyTorch did not take {name}")
        far = 0.0
        for call, got in flash_calls(device, experts).items():
            off = max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(got, want[call]))
            if not off < 0.05:           # NaN too
                raise RuntimeError(f"its {call} call is {off:.3g} off the bundled kernel's")
            far = max(far, off)
        VARLEN[:] = ["flash"]
        if varlen:
            check_varlen(device, compiled)
        if joined:
            check_across(device, compiled=compiled)
        return True, f"{far:.1g} off the bundled kernel on random numbers, outputs and gradients"
    except Exception as e:               # a package that is not there, a driver or a GPU that refuses the kernels, numbers that are off
        turn_off_flash()
        return False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else 'no message'}"
    finally:
        VARLEN[:] = held


def turn_off_flash():
    """Back to PyTorch's bundled FlashAttention, if another one is on."""
    import torch.nn.attention as A
    if getattr(A, "current_flash_attention_impl", lambda: None)() is not None:
        A.restore_flash_attention_impl()


# ---------- a mask without a mask (train.py --fast-experts) ----------
RULE_OUT = 4096.0        # the two factors of the number that rules a key out: exact in bf16, and 4,096^2 / sqrt(128) = 1.5 million


MASKED = [False]         # --fast-experts 2: the value expert's layers run as one function, but under their mask


def unmask(mask, groups):
    """The experts' boolean mask [B, 1, T, S] (True: may look) in a form that needs no mask, so that FlashAttention takes the
    call: with a mask PyTorch leaves that kernel and writes every score to memory (223 MiB a layer at the launch's batch).

    groups: the numbers of the query rows, in order, that read the same keys (the actions, their copy, the clean frame, the noisy
    frames): the mask's rows are the same inside a group, so one row of each says it all, whatever the sample's case is (a
    latent or none, padded steps, a blind sample, padding). Each query gets 8 more numbers, RULE_OUT at its group's place and 0
    elsewhere; each key -RULE_OUT at the place of every group that must not read it and 0 elsewhere. A score is the product of
    the two, so an allowed one gains exactly 0 and a ruled-out one -4,096^2: after the softmax its weight is e^-1,480,000,
    which is 0 in float32, not a small number. So its value and its gradients count exactly nothing, as under the mask.
    Returns (query part [T, 8], key part [B, S, 8]), both boolean; the mask itself with --fast-experts 2 (MASKED)."""
    if MASKED[0]:
        return mask
    if sum(groups) != mask.shape[2] or not 0 < len(groups) <= 8 or min(groups) < 1:
        raise ValueError(f"query groups {groups} for {mask.shape[2]} rows")
    first = [sum(groups[:i]) for i in range(len(groups))]
    q = torch.zeros(mask.shape[2], 8, dtype=torch.bool)
    for i, (at, n) in enumerate(zip(first, groups)):
        q[at:at + n, i] = True
    k = torch.stack([~mask[:, 0, at] for at in first] + [torch.zeros_like(mask[:, 0, 0])] * (8 - len(groups)), -1)
    return (q.pin_memory() if mask.is_cuda else q).to(mask.device, non_blocking=True), k


def attend(q, k, v, mask, gqa):
    """The experts' attention, [B, heads, T or S, dim] each. mask: a tensor for the call as it always was, or unmask()'s pair."""
    if torch.is_tensor(mask):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
    dim, (qx, kx) = q.shape[-1], mask
    more = lambda x, sign: x.to(q.dtype)[:, None] * (sign * RULE_OUT)
    q = torch.cat([q, more(qx[None], 1.0).expand(q.shape[0], q.shape[1], -1, -1)], -1)
    k = torch.cat([k, more(kx, -1.0).expand(-1, k.shape[1], -1, -1)], -1)
    return F.scaled_dot_product_attention(q, k, F.pad(v, (0, 8)), scale=dim ** -0.5, enable_gqa=gqa)[..., :dim]


@torch.no_grad()
def check_unmask(device):
    """unmask() and attend() on this machine's own kernels, at the launch's shapes, before a run relies on them (a second; it
    draws from its own generator). What a group may not read must count exactly nothing: replaced by numbers a hundred times
    as large, the output stays the same bit for bit. And the output is the boolean mask's up to rounding. Raises if not.
    Returns (the largest difference from the mask's output, whether FlashAttention takes the call: None without a GPU)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    g, dev, groups, S = torch.Generator().manual_seed(0), torch.device(device), [8, 8, 64, 128], 900
    dt, n = torch.bfloat16 if dev.type == "cuda" else torch.float32, sum(groups)
    q, k, v = (torch.randn(4, h, t, 128, generator=g).to(dev, dt) for h, t in ((16, n), (8, S + n), (8, S + n)))
    allowed = torch.rand(4, len(groups), S + n, generator=g) < 0.6
    allowed[:, :, :300], allowed[:, :, 700:800] = True, False          # what every group reads, and what none does (a whole block of it)
    mask = torch.repeat_interleave(allowed, torch.tensor(groups), 1)[:, None].to(dev)
    rule = unmask(mask, groups)
    y, none = attend(q, k, v, rule, True), ~allowed.any(1)[:, None, :, None].to(dev)
    if not torch.equal(y, attend(q, torch.where(none, 100 * k.flip(2), k), torch.where(none, 100 * v.flip(2), v), rule, True)):
        raise RuntimeError("--fast-experts: on this machine a key that no token may read changes the attention's output")
    far = float((y.float() - attend(q.float(), k.float(), v.float(), mask, True)).abs().max())
    if not far < (0.05 if dt == torch.bfloat16 else 1e-4):
        raise RuntimeError(f"--fast-experts: on this machine the attention without a mask tensor is {far:.3g} off the one with it")
    if dev.type != "cuda":
        return far, None
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            attend(q, k, v, rule, True)
        return far, True
    except RuntimeError:
        return far, False


COMPILED = {}


def keep_wide(ctx, op, *args, **kwargs):
    """--lm-checkpoint-keep: of all that a recomputed layer computes, keep the MLP's gate and up products, the two that make at least twice as many
    numbers as they read (4B: 2,560 -> 9,728). They are half of the layer's matrix work and a quarter of what the whole layer would keep."""
    wide = op in (torch.ops.aten.mm.default, torch.ops.aten.linear.default) and (
        args[1].shape[1] >= 2 * args[1].shape[0] if op is torch.ops.aten.mm.default else args[1].shape[0] >= 2 * args[1].shape[1])
    return CheckpointPolicy.MUST_SAVE if wide else CheckpointPolicy.PREFER_RECOMPUTE


WIDE = functools.partial(create_selective_checkpoint_contexts, keep_wide)


def own_name(g, name):
    return types.FunctionType(g.__code__.replace(co_name=name, co_qualname=name), g.__globals__, name, None, g.__closure__)


def call(f, args, shape, sizes, recompute=False):
    """f(*args, shape), through torch.compile once turn_on_compile() asked for it. sizes: (tensor, its dimensions that
    change from batch to batch); every other size, and shape, is a constant of the compiled function.
    recompute "wide" (--lm-checkpoint-keep): as True, but the products that widen their input (WIDE) are kept as well.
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
        if recompute == "wide":
            h = lambda *a: checkpoint(g, *a, use_reentrant=False, context_fn=WIDE)
        else:
            h = (lambda *a: checkpoint(g, *a, use_reentrant=False)) if recompute else g
        h = own_name(h, f"{f.__name__}_{sum(map(len, COMPILED.values()))}")
        COMPILED[f][key] = torch.compile(h, fullgraph=True)       # an error instead of a silent return to the slow path
    for t, dims in sizes:
        torch._dynamo.maybe_mark_dynamic(t, dims)
    return COMPILED[f][key](*args)


def turn_on_compile(vision=False, stack=False):
    """Compile the two layer functions (vision: and SigLIP's; stack: and the value expert's layers as one), each at its first use (about a minute in all; torch keeps the result in
    TORCHINDUCTOR_CACHE_DIR, and a later start that finds it there takes seconds)."""
    cfg = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):       # with and without gradients, each dtype, each part
        if hasattr(cfg, name):
            setattr(cfg, name, max(getattr(cfg, name), 64))
    for f in (lm_layer, expert_layer) + ((vision_layer,) if vision else ()) + ((expert_stack,) if stack else ()):
        COMPILED.setdefault(f, {})


def supported(hf) -> bool:
    c = hf.config
    return (type(hf.model).__name__ == "Qwen3Model" and not c.attention_bias and c.hidden_act == "silu"
            and set(getattr(c, "layer_types", None) or ["full_attention"]) == {"full_attention"} and not c.attention_dropout)


def attach(hf):
    """Gives a transformers Qwen3 model the flat path: hf.model(inputs_embeds=[T, width], flat=Flat) returns the last
    output after the final norm and every layer's (keys, values), each [T, ...]. With flat.reads the output holds those places
    alone, [R, width]."""
    c = hf.config
    heads, kv_heads = c.num_attention_heads, c.num_key_value_heads
    dim = getattr(c, "head_dim", None) or c.hidden_size // heads

    def layer_forward(m, old, x, *a, flat=None, rope=None, recompute=False, reads=None, behind=None, quiet=None, **k):
        if flat is None:
            return old(x, *a, **k)
        if quiet is not None:            # (this layer's number, the places at which the others' states are needed after it): theirs first, with their graph
            got, (i, few), q = layer_forward(m, old, x, flat=flat, rope=rope, recompute=recompute, reads=reads, behind=behind), quiet, flat.quiet
            q.step(i, lambda y: layer_forward(m, old, y, flat=q.flat, rope=q.rope, reads=few))
            return got
        dt = mult_dtype(x)
        if behind is not None and isinstance(flat.behind, Joined):
            if flat.cu is None:
                raise RuntimeError("fast_lm.Joined needs --varlen-lm")
            if lm_layer in COMPILED:
                COMPILED.setdefault(lm_layer_joined, {})
            b, room = flat.behind, flat.room[:1]
            with torch.autocast(x.device.type, enabled=False):
                return call(lm_layer_joined, (x, behind, *rope, *b.rope, room, flat.cu, reads, b.at, b.cu_q, b.cu_k, layer_weights(m)), (c.rms_norm_eps, heads, kv_heads, dim, dt),
                            [(t, 0) for t in (x, behind, *rope, *b.rope, flat.cu, reads, b.at, b.cu_q, b.cu_k) if t is not None] + [(room, 1)], recompute)
        if behind is not None:           # in this same call, so that a sharded layer (FSDP) holds its weights once for both
            got, b, own = layer_forward(m, old, x, flat=flat, rope=rope, recompute=recompute, reads=reads), flat.behind, flat.front or flat
            seen = (*got[1:3], *rope) if own is flat else tuple(t[:own.T] for t in (*got[1:3], *rope))
            if lm_layer in COMPILED:
                COMPILED.setdefault(lm_behind, {})
            with torch.autocast(x.device.type, enabled=False):
                return (*got, call(lm_behind, (behind, *seen, own.at, own.room, *b.rope, b.mask, layer_weights(m)),
                                   (c.rms_norm_eps, heads, kv_heads, dim, dt), [(t, 0) for t in (behind, *seen, own.at, *b.rope)]
                                   + [(own.room, (0, 1)), mask_sizes(b.mask)], recompute))
        with torch.autocast(x.device.type, enabled=False):
            if flat.cu is None and reads is None:
                return call(lm_layer, (x, *rope, flat.at, flat.room, layer_weights(m)), (c.rms_norm_eps, heads, kv_heads, dim, dt),
                            [(t, 0) for t in (x, *rope, flat.at)] + [(flat.room, (0, 1) if flat.own_size else 1)], recompute)
            if lm_layer in COMPILED:
                COMPILED.setdefault(lm_layer_more, {})
            at, room = (flat.at, flat.room) if flat.cu is None else (None, flat.room[:1])
            return call(lm_layer_more, (x, *rope, at, room, flat.cu, reads, layer_weights(m)), (c.rms_norm_eps, heads, kv_heads, dim, dt),
                        [(t, 0) for t in (x, *rope, at, flat.cu, reads) if t is not None] + [(room, (0, 1) if flat.own_size and at is not None else 1)], recompute)

    def model_forward(m, old, *a, inputs_embeds=None, flat=None, **k):
        if flat is None:
            return old(*a, inputs_embeds=inputs_embeds, **k)
        x = inputs_embeds
        cos, sin = m.rotary_emb(x, flat.pos[None])
        rope, kv = (cos[0][:, None], sin[0][:, None]), []
        b, rows = flat.behind, None
        if b is not None:
            rows, b.rope = b.x, tuple(t[0][:, None] if isinstance(b, Joined) else t[:, None] for t in m.rotary_emb(x, b.places))
        q, few = flat.quiet, None
        if q is not None:
            q.rope = tuple(t[0][:, None] for t in m.rotary_emb(q.x, q.flat.pos[None]))
            if flat.reads is not None:   # no loss reads their last states: two tokens' stand for them all
                few = torch.arange(2, device=x.device)
        for i, layer in enumerate(m.layers):
            ck = bool(COMPILED) and layer.training and torch.is_grad_enabled() and getattr(layer, "gradient_checkpointing", False)
            if ck:           # transformers' own checkpoint around the layer steps aside for the one in call()
                layer.gradient_checkpointing = False
            try:
                x, key, val, *more = layer(x, flat=flat, rope=rope, recompute="wide" if ck and getattr(layer, "keep_wide", False) else ck, **(
                    dict(reads=flat.reads) if flat.reads is not None and i == len(m.layers) - 1 else {}),
                    **(dict(behind=rows) if b is not None and i < b.layers else {}),
                    **(dict(quiet=(i, few if i == len(m.layers) - 1 else None)) if q is not None else {}))
            finally:
                if ck:
                    layer.gradient_checkpointing = True
            kv.append((key, val))
            if more:
                rows, = more
        if b is not None:
            b.out = rows
        x = m.norm(x)
        if q is not None and few is None:
            with torch.no_grad():
                q.x = m.norm(q.x)
        return x, kv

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
    a = attend(q, torch.cat([k_lm.to(dt), k], 2), torch.cat([v_lm.to(dt), v], 2), mask, heads != kv_heads)
    x = x + F.linear(a.transpose(1, 2).flatten(2), wo)
    h = norm(x, n2)
    if mod is not None:
        h = modulate(h, mod, start, 2)
    return x + F.linear(F.silu(F.linear(h, wg)) * F.linear(h, wu), wd)


def expert_weights(m):
    return tuple(p.weight for p in (m.attn_norm, m.mlp_norm, m.q, m.k, m.v, m.o, m.q_norm, m.k_norm, m.read_k_norm,
                                    m.read_v_norm, m.gate, m.up, m.down))


def mask_sizes(mask):
    return (mask, (0, 3)) if torch.is_tensor(mask) else (mask[1], (0, 1))


WHOLE = [True]           # False: whole() leaves a view alone (modal/v2_sysprobe.py measures what that costs)


def whole(t):
    """In training, the LM's keys or values as a block of their own when they are a view of a longer one. The compiled layer fixes
    whether its input has gaps. The value expert reads copies as long as a GPU's batch has action negatives, and a cut view when it has
    none (v2.value_pass): the first such batch made that GPU compile the layer again, about 12 s in which all the others wait."""
    return t.contiguous() if WHOLE[0] and torch.is_grad_enabled() else t


def run_expert(m, x, k_lm, v_lm, cos, sin, mask, rope, mod, recompute=False):
    """m: a vla.ExpertLayer; mod: None, or VideoParts' (scales and shifts per segment, the layer's offsets, each row's
    segment, the first row they apply to)."""
    start, k_lm, v_lm = 0 if mod is None else mod[3], whole(k_lm), whole(v_lm)
    sizes = [(x, 0), (k_lm, (0, 1)), (v_lm, (0, 1)), (cos, 0), (sin, 0), mask_sizes(mask), (rope[0], (0, 1)), (rope[1], (0, 1))]
    if mod is not None:
        sizes += [(mod[0], 0), (mod[2], 0)]
    return call(expert_layer, (x, k_lm, v_lm, cos, sin, mask, tuple(rope), None if mod is None else mod[:3], expert_weights(m)),
                (1e-6, m.heads, m.kv_heads, m.head_dim, start), sizes, recompute)


def expert_stack(x, kv, cos, sin, mask, rope, ws, shape):
    """Several expert layers in a row, layer i on the LM's keys and values kv[i] with the weights ws[i]: expert_layer again and
    again, but one compiled function, so that Python starts it once and not once a layer (the value expert's layers are so
    small that starting them took longer than computing them)."""
    for (k_lm, v_lm), w in zip(kv, ws):
        x = expert_layer(x, k_lm, v_lm, cos, sin, mask, rope, None, w, shape)
    return x


def run_stack(layers, x, kv, cos, sin, mask, rope):
    """layers: vla.ExpertLayers of one shape, without an adaptive norm; kv: a (keys, values) pair of the LM for each."""
    m, kv = layers[0], tuple((whole(k), whole(v)) for k, v in kv)
    sizes = [(x, 0), (cos, 0), (sin, 0), mask_sizes(mask), (rope[0], (0, 1)), (rope[1], (0, 1))] + [(t, (0, 1)) for p in kv for t in p]
    return call(expert_stack, (x, kv, cos, sin, mask, tuple(rope), tuple(expert_weights(l) for l in layers)),
                (1e-6, m.heads, m.kv_heads, m.head_dim, 0), sizes)
