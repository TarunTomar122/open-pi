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
#   "pytest",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux'" }]
# ///
"""Tests of the lossless speed flags for 8 GPUs: --jepa-lm-fast, --jepa-prefetch, --lm-checkpoint-keep, --keep-gathered and --fast-experts 2 (stages/02-base-vla/V2.md, section
6g). Small random models and made-up data on the CPU; no GPU kernel runs here.

  uv run tests/test_h100_speed.py
"""
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(REPO / "tests")]
import fast_lm as FL  # noqa: E402
import jepa_future as J  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_v2_upgrades as TU  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402
from test_jepa_future import before, collate, differs, enc, gen, runs, without  # noqa: E402, F401
from test_jepa_v2_upgrades import ALL, JEPA, V2, build, raws  # noqa: E402, F401

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
HIDE = torch.tensor([True, False, True, False])
UNSEEN = 2                               # the sample that is given no target


@fixture(autouse=True)
def clean():
    yield
    FL.COMPILED.clear()
    FL.VARLEN.clear()


def batch(raws, enc, drop=(UNSEEN,)):
    """Four samples with future targets, those of drop without one, as a wrong instruction has it."""
    b = collate(raws)
    b["has_video"] = b["has_video"].clone()
    b["has_video"][list(drop)] = False
    b["lengths"] = b["attn"].sum(1).tolist()
    return J.with_targets(b, enc, joint=True)


def step(m, b, fast, share=0.5, layer=None):
    """The LM's pass with its other losses and the queries' loss: (the log's terms, the gradients, the last output, the keys and values)."""
    m.zero_grad(set_to_none=True)
    _, img = W.image_tokens(m, b, True)
    c = dict(b, jepa_lm=m.jepa_lm.ask(b, m.n_image, HIDE, True, (b, HIDE) if fast else None))
    h, kv = W.policy_lm(m, c, W.lm_inputs(m, c, img, torch.zeros(4)))
    words, o = W.word_terms(m, c, h), J.lm_terms(c, share)
    (words["fast_sum"] + words["reason_sum"] + 3 * o["jepa_lm_sum"]).backward()
    g = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    return {k: float(v) for k, v in {**o, "fast": words["fast_sum"], "reason": words["reason_sum"]}.items()}, g, h.detach(), [t.detach() for p in kv for t in p], c["jepa_lm"]


def recomputing(m, skip=0, keep=0):
    m.train()
    V.enable_checkpointing(m, skip, keep)
    return m


def close(a, b):
    """The largest difference of a gradient over its largest number. The bias of a SigLIP key has none (a shift of every key changes no attention): what it
    holds is rounding, below 1e-6."""
    assert a.keys() == b.keys(), a.keys() ^ b.keys()
    none = [k for k in a if k.startswith("vision.") and k.endswith("k_proj.bias")]
    assert none and all(float(x[k].abs().max()) < 1e-6 for x in (a, b) for k in none)
    return max(float((a[k] - b[k]).abs().max() / b[k].abs().max().clamp(min=1e-12)) for k in a if k not in none)


@parametrize("way", ["plain", "compiled", "kept"])
def test_queries_in_one_list(raws, enc, way):
    """--jepa-lm-fast 1: the same loss, the same numbers for the log and the same gradient in every weight as the rows beside the LM, up to rounding; the
    text's, FAST's and the experts' inputs too. The rows behind the sequence without a target are not made. Also compiled and recomputed."""
    b, FL.VARLEN[:] = batch(raws, enc), ["reference"]
    want = step(build(), b, False)
    m = build()
    if way != "plain":                   # the reference reads its marks as numbers, which a compiled function cannot
        cpu_kernels([])
        FL.VARLEN[:] = ["flash"]
        FL.turn_on_compile()
        recomputing(m, *((1, 1) if way == "kept" else ()))
    got = step(m, b, True)
    assert got[4].which.tolist() == [i for i in range(4) if i != UNSEEN]
    assert got[0].keys() == want[0].keys() and all(abs(got[0][k] - want[0][k]) <= 1e-4 * max(1, abs(want[0][k])) for k in want[0]), (got[0], want[0])
    assert want[0]["jepa_lm_sum"] > 0 and want[0]["jepa_lm_num_hidden0"] > 0 and want[0]["jepa_lm_num_seen0"] > 0
    assert close(got[1], want[1]) < 1e-5
    assert torch.allclose(got[2], want[2], atol=2e-5) and all(torch.allclose(x, y, atol=2e-5) for x, y in zip(got[3], want[3], strict=True))
    assert way == "plain" or set(FL.COMPILED[FL.lm_layer_joined])


def test_one_list_with_human_weight(raws, enc):
    """--jepa-lm-fast 1 beside --jepa-human-weight and --source-losses: the two ratios and each sample's own sums are those of the rows beside the LM."""
    b, FL.VARLEN[:] = batch(raws, enc), ["reference"]
    b.update(jepa_human=torch.tensor([True, False, True, False]), jepa_human_weight=0.5)
    out = []
    for fast in (False, True):
        b["rows"] = {}
        out.append((step(build(), b, fast), b["rows"]))
    (want, rows), (got, same) = out
    assert all(abs(got[0][k] - want[0][k]) <= 1e-4 * max(1, abs(want[0][k])) for k in want[0]), (got[0], want[0])
    assert close(got[1], want[1]) < 1e-5 and {"jepa_lm_fvu0", "jepa_lm_fvu1"} <= rows.keys() == same.keys()
    assert all(torch.allclose(same[k], rows[k], rtol=1e-4) for k in rows) and not rows["jepa_lm_fvu0"][:, UNSEEN].any() and rows["jepa_lm_fvu0"][1].count_nonzero() == 3


@parametrize("drop", [(0, 1, 2), (0, 1, 2, 3)])
def test_few_targets(raws, enc, drop):
    """A GPU whose batch has one target, or none, makes two rows' worth (a list of one would compile apart); the samples without a target add exactly 0."""
    b, FL.VARLEN[:] = batch(raws, enc, drop), ["reference"]
    want, got = step(build(), b, False), step(build(), b, True)
    assert len(got[4].which) == 2 and all(abs(got[0][k] - want[0][k]) <= 1e-4 * max(1, abs(want[0][k])) for k in want[0])
    if len(drop) == 4:
        assert got[0]["jepa_lm_sum"] == 0.0 and float(got[1]["jepa_lm.trunk.weight"].abs().max()) == 0.0


def test_hidden_tokens_and_other_samples_stay_unseen(raws, enc):
    """STRICT ZERO LEAK. In one list too: no token's state, key or value follows the rows; a hidden FAST token and every other sample change a row by exactly 0.0."""
    m, b, FL.VARLEN[:] = build(), batch(raws, enc), ["reference"]
    at = b["kind"] == V.KIND_FAST

    def states(change=lambda e: e):
        _, img = W.image_tokens(m, b, False)
        c = dict(b, jepa_lm=m.jepa_lm.ask(b, m.n_image, HIDE, True, (b, HIDE)))
        h, kv = W.policy_lm(m, c, change(W.lm_inputs(m, c, img, torch.zeros(4))))
        return h, [t for p in kv for t in p], c["jepa_lm"].take()
    with torch.no_grad():
        h, kv, rows = states()
        moved = (states(lambda e: torch.where(at[..., None], -50 * e + 3, e))[2] - rows).abs().amax((1, 2))      # samples 0, 1 and 3
        assert float(moved[0]) == 0.0 and float(moved[1:].min()) > 1e-4
        other = states(lambda e: torch.cat([e[:1], e[1:] * -9 + 1]))[2]
        assert torch.equal(other[0], rows[0]) and not torch.equal(other[1], rows[1])
        m.jepa_lm.query.copy_(100 * torch.randn(m.jepa_lm.query.shape, generator=gen(11)))
        g, kw, others = states()
        assert not torch.equal(others, rows) and torch.equal(h, g) and all(torch.equal(x, y) for x, y in zip(kv, kw))


def cpu_kernels(seen):
    """PyTorch's own varlen entry point with kernels written out for the CPU, any window and any two lists."""
    from torch.nn.attention import varlen as TV

    def groups(q, k, v, cq, ck, window):
        assert cq.dtype == ck.dtype == torch.int32 and cq[-1] == len(q) and ck[-1] == len(k) == len(v)
        n = q.shape[1] // k.shape[1]
        for s, e, x, y in zip(cq[:-1].tolist(), cq[1:].tolist(), ck[:-1].tolist(), ck[1:].tolist()):
            a, b, c = q[s:e].transpose(0, 1).double(), *(t[x:y].transpose(0, 1).double() for t in (k, v))
            score = a @ b.repeat_interleave(n, 0).transpose(1, 2) / q.shape[2] ** 0.5
            if list(window) == [-1, 0]:
                score = score.masked_fill(torch.ones(e - s, y - x, dtype=torch.bool).triu(1), float("-inf"))
            yield n, a, b, c, score.softmax(-1), (s, e)

    def forward(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal=False, scale=None, window_size=None, enable_gqa=False, seqused_k=None,
                block_table=None, num_splits=None):
        assert int(cu_seq_q.diff().max()) <= max_q and int(cu_seq_k.diff().max()) <= max_k and enable_gqa
        seen.append(tuple(window_size))
        y = torch.cat([(w @ c.repeat_interleave(n, 0)).transpose(0, 1) for n, _, _, c, w, _ in groups(query, key, value, cu_seq_q, cu_seq_k, window_size)])
        return y.to(query.dtype), torch.zeros(query.shape[1], query.shape[0]), torch.zeros(2, dtype=torch.uint64)

    def backward(grad_out, query, key, value, out, lse, cu_seq_q, cu_seq_k, max_q, max_k, is_causal, rng_state, scale=None, window_size=None):
        got = []
        for n, a, b, c, w, (s, e) in groups(query, key, value, cu_seq_q, cu_seq_k, window_size):
            g = grad_out[s:e].transpose(0, 1).double()
            u = g @ c.repeat_interleave(n, 0).transpose(1, 2)
            d = w * (u - (w * u).sum(-1, keepdim=True)) / query.shape[2] ** 0.5
            group = lambda t: t.unflatten(0, (-1, n)).sum(1)
            got.append([x.transpose(0, 1) for x in (d @ b.repeat_interleave(n, 0), group(d.transpose(1, 2) @ a), group(w.transpose(1, 2) @ g))])
        return tuple(torch.cat(x).to(query.dtype) for x in zip(*got))
    TV._varlen_attn.register_kernel("cpu")(forward)
    TV._varlen_attn_backward.register_kernel("cpu")(backward)


def test_through_pytorchs_own_entry_point(raws, enc):
    """The call as a GPU gets it (torch.nn.attention.varlen, its kernels written out for the CPU): the start's check passes, the compiled step has the reference's
    numbers, and batches of other lengths and another number of rows compile nothing new."""
    seen, b = [], batch(raws, enc)
    FL.VARLEN[:] = ["reference"]
    want = step(build(), b, True)
    cpu_kernels(seen)
    FL.VARLEN[:] = ["flash"]
    assert max(FL.check_across("cpu", torch.float32)) < 1e-4 and FL.can_join("cpu") == "" or FL.can_join("cpu").startswith("RuntimeError")
    FL.turn_on_compile()
    m = recomputing(build())
    seen.clear()
    got = step(m, b, True)
    assert set(seen) == {(-1, 0), (-1, -1)} and close(got[1], want[1]) < 1e-5
    stats, graphs = torch._dynamo.utils.counters["stats"], []
    for i, drop in enumerate(((0,), (1, 3), (), (2,))):
        step(m, batch([raws[j] for j in np.random.default_rng(i).permutation(4)], enc, drop), True)
        graphs.append(stats["unique_graphs"])
    assert graphs[0] == graphs[-1], graphs
    FL.VARLEN.clear()
    assert FL.can_join("cpu") == "--varlen-lm does not work here"


def test_the_check_is_compiled_as_the_layers_are(monkeypatch):
    """can_join(compiled=True) runs the attention through torch.compile. One that fails or is off in its compiled form alone passes the plain check, and is refused by this one."""
    cpu_kernels([])
    FL.VARLEN[:] = ["flash"]
    right, real, stats = FL.across, FL.check_across, torch._dynamo.utils.counters["stats"]
    monkeypatch.setattr(FL, "check_across", lambda device, compiled: real(device, torch.float32, compiled))          # the CPU's padded call is coarse in bf16
    n = stats["unique_graphs"]
    assert FL.can_join("cpu") == "" and stats["unique_graphs"] == n
    assert FL.can_join("cpu", compiled=True) == "" and stats["unique_graphs"] > n
    assert max(real("cpu", torch.float32, True)) < 1e-4

    def off(q, k, v, *a):
        return right(q, k, v.flip(1) if torch.compiler.is_compiling() else v, *a)

    def fails(*a):
        if torch.compiler.is_compiling():
            torch._dynamo.graph_break()          # what fullgraph=True refuses
        return right(*a)
    for wrong, why in ((off, "RuntimeError: attention from one list to another is"), (fails, "Unsupported: ")):
        monkeypatch.setattr(FL, "across", wrong)
        assert FL.can_join("cpu") == "" and FL.can_join("cpu", compiled=True).startswith(why), FL.can_join("cpu", compiled=True)


def products(f):
    """(f(), the matrix products that ran in it by the shape of their weight)."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as p:
        out = f()
    shapes = [tuple(e.input_shapes[1]) for e in p.events() if e.name == "aten::mm"]
    return out, {k: shapes.count(k) for k in set(shapes)}


@parametrize("how", ["plain", "compiled"])
def test_value_expert_as_one_function(how):
    """--fast-experts 2: the value expert and its slow copy run their layers as one function under the boolean mask, the action expert and its teacher as before;
    every loss and gradient is the one without it, bit for bit when plain."""
    import test_v2 as T2
    b, terms, stacks = T2.expert_batch(), ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "video_sum", "selfflow_sum"), []
    real = FL.run_stack

    def go(on):
        FL.COMPILED.clear()
        m = T2.clean_model(0.5, 0.5)
        tr, teacher = W.Trainer(m, dict(T2.S_LAT, action_negatives=0.5), quality_start=0), V.EmaTeacher(m)
        if on:
            assert V.fast_experts(teacher, m, tr.ema, masked=True) == 2 and not m.expert.fast
        if how == "compiled":
            FL.turn_on_compile(stack=on)
        o = tr.robot_loss(dict(b, **V.host_parts(b)), gen(1), 5, video_gen=gen(2), teacher=teacher, vit_text=True)
        sum(o[k] for k in terms).backward()
        return V.numbers(o), {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}
    FL.run_stack = lambda layers, x, kv, cos, sin, mask, rope: (stacks.append(torch.is_tensor(mask)), real(layers, x, kv, cos, sin, mask, rope))[1]
    try:
        (o0, g0), n = go(False), len(stacks)
        o1, g1 = go(True)
    finally:
        FL.run_stack, FL.MASKED[0] = real, False
    assert n == 0 and stacks and all(stacks) and o0.keys() == o1.keys() and g0.keys() == g1.keys()
    if how == "plain":
        assert all(np.array_equal(o0[k], o1[k]) for k in o0) and all(torch.equal(g0[k], g1[k]) for k in g0)
    else:
        assert all(np.allclose(o0[k], o1[k], rtol=1e-4, atol=1e-5) for k in terms) and close(g1, g0) < 1e-4


def test_wide_products_are_kept(monkeypatch):
    """--lm-checkpoint-keep: the same output and gradients bit for bit; the gate and up products run once and not twice, everything else as in a layer
    that is recomputed whole."""
    make, got = torch.compile, {}
    monkeypatch.setattr(torch, "compile", lambda f, **k: make(f, backend="aot_eager_decomp_partition", **k))      # its graph run op by op, so that they can be counted
    w, inner = 16, 64
    lin = torch.nn.functional.linear

    def layer(x, w1, wg, wu, wd, shape):
        h = lin(x, w1)
        return x + lin(torch.nn.functional.silu(lin(h, wg)) * lin(h, wu), wd)
    for how in (False, True, "wide"):
        FL.COMPILED.clear()
        FL.COMPILED[layer] = {}
        ws = [torch.randn(s, generator=gen(i)).requires_grad_() for i, s in enumerate(((w, w), (inner, w), (inner, w), (w, inner)))]
        x = torch.randn(40, w, generator=gen(9)).requires_grad_()
        FL.call(layer, (x, *ws), (), [(x, 0)], how).sum().backward()          # the compiler runs the products too: not counted
        for t in (x, *ws):
            t.grad = None
        y, first = products(lambda: FL.call(layer, (x, *ws), (), [(x, 0)], how))
        _, then = products(lambda: y.square().sum().backward())
        got[how] = y.detach(), [t.grad for t in (x, *ws)], then.get((w, inner), 0), then.get((w, w), 0), first
    for how in (True, "wide"):
        assert torch.equal(got[how][0], got[False][0]) and all(torch.equal(a, b) for a, b in zip(got[how][1], got[False][1])) and got[how][4] == got[False][4]
    wide = {how: x[2] for how, x in got.items()}
    small = {how: x[3] for how, x in got.items()}
    assert wide[True] == wide[False] + 2 and wide["wide"] == wide[False] and small["wide"] == small[True] == small[False] + 1, (wide, small)


def test_which_layers_keep(raws):
    m = build()
    V.enable_checkpointing(m, 1, 1)
    layers = m.lm.hf.model.layers
    assert [getattr(x, "keep_wide", False) for x in layers] == [False, True, False] and [x.gradient_checkpointing for x in layers] == [True, True, False]
    with pytest.raises(ValueError):
        V.enable_checkpointing(m, 2, 2)


# ---------- whole runs ----------
WRAP = """
import json, os, runpy, sys
sys.path.insert(0, os.path.dirname(sys.argv[1]))
import fast_lm as FL
if os.environ.get("OPI_T_REFERENCE"):
    real = FL.turn_on_varlen
    FL.turn_on_varlen = lambda device, compiled=False: real(device, reference=True)
if os.environ.get("OPI_T_JOIN"):
    FL.can_join = lambda device, compiled=False: f"asked with compiled={compiled}"
n = []
if os.environ.get("OPI_T_GATHERS"):
    import torch.distributed.fsdp._fully_shard._fsdp_param_group as P
    whole = P.foreach_all_gather
    def counted(*a, **k):
        n.append(a[0][0]._param_fqn)
        return whole(*a, **k)
    P.foreach_all_gather = counted
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    if os.environ.get("OPI_T_GATHERS") and os.environ.get("RANK", "0") == "0":
        open(os.environ["OPI_T_GATHERS"], "w").write(json.dumps(n))
"""


@fixture
def wrapped(runs, tmp_path, monkeypatch):
    """runs, with train.py started through WRAP."""
    (tmp_path / "wrap.py").write_text(WRAP)
    plain = subprocess.run

    def run(cmd, *a, **k):
        at = next((i for i, x in enumerate(cmd) if str(x).endswith("train.py")), None)
        if at is not None:
            cmd = [*cmd[:at], str(tmp_path / "wrap.py"), *cmd[at:]]
            k["env"] = {**k["env"], **{x: v for x, v in os.environ.items() if x.startswith("OPI_T_")}}
        return plain(cmd, *a, **k)
    monkeypatch.setattr(subprocess, "run", run)
    return runs


BASE = ("--steps", "4", "--val-every", "0", "--quality-start", "99", "--two-backward", "1")
trained = lambda a, b: max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) for k in a["model"])


@parametrize("procs", [1, 2])
def test_a_run_with_the_queries_in_one_list(wrapped, monkeypatch, procs):
    """train.py --jepa-lm-fast 1 --jepa-prefetch 1 on the mix's loader, on one process and two: the losses and the weights of the run without them, up to rounding."""
    monkeypatch.setenv("OPI_T_REFERENCE", "1")
    flags = (*BASE, *JEPA, *ALL, "--varlen-lm", "1", "--device-prefetch", "1")
    out, rows, a = wrapped(f"list-off-{procs}", *flags, procs=procs, **V2)
    said, fast, b = wrapped(f"list-on-{procs}", *flags, "--jepa-lm-fast", "1", "--jepa-prefetch", "1", procs=procs, **V2)
    assert "in one list with the tokens" in said and "and encodes their video targets" in said and "in one list" not in out
    x, y = ([r for r in z if "jepa_lm_loss" in r] for z in (rows, fast))
    assert len(x) == len(y) == 4 and all(abs(p[k] - q[k]) < 2e-4 for p, q in zip(x, y) for k in p if k.startswith("jepa_lm"))
    assert trained(a, b) < 2e-5


def test_where_the_kernel_is_missing(runs):
    """No GPU: the run says so and goes on with the rows beside the LM, the same bit for bit."""
    flags = (*BASE, *JEPA, *ALL, "--varlen-lm", "1")
    _, _, a = runs("no-kernel-off", *flags, **V2)
    out, _, b = runs("no-kernel-on", *flags, "--jepa-lm-fast", "1", **V2)
    assert "WARNING --jepa-lm-fast: --varlen-lm does not work here" in out and differs(a, b) == []


@parametrize("fuse", [0, 1])
def test_a_run_asks_for_what_it_runs(wrapped, monkeypatch, fuse):
    """train.py has the attention checked compiled exactly when its layers are, and a refusal is a warning: the run goes on beside the LM."""
    monkeypatch.setenv("OPI_T_JOIN", "1")
    out, _, _ = wrapped(f"asks-{fuse}", *BASE, "--steps", "1", *JEPA, *ALL, "--varlen-lm", "1", "--jepa-lm-fast", "1", "--fuse", str(fuse), **V2)
    assert ("compiled: the LM's layer" in out) == bool(fuse) and f"WARNING --jepa-lm-fast: asked with compiled={bool(fuse)}; the queries run beside the LM" in out


def test_encoder_a_step_ahead(runs):
    """--jepa-prefetch 1, and --fast-experts 2 beside it: the run without them, bit for bit."""
    flags = ("--steps", "4", "--val-every", "2", "--quality-start", "99", *JEPA, *ALL, "--device-prefetch", "1")
    _, rows, a = runs("ahead-off", *flags, **V2)
    out, same, b = runs("ahead-on", *flags, "--jepa-prefetch", "1", "--fast-experts", "2", **V2)
    assert "the layers of 2 value experts" in out
    assert differs(a, b) == [] and [without(r) for r in rows] == [without(r) for r in same]


def test_gathered_once(wrapped, tmp_path, monkeypatch):
    """--keep-gathered 1 on two processes with an image-text batch in every second step: the same run bit for bit, with fewer gathers; with --prefetch-fsdp 1
    beside it too."""
    n = {}
    flags = (*BASE, *JEPA, *ALL, "--text-ratio", "0.5")
    for name, more in (("off", ()), ("on", ("--keep-gathered", "1")), ("ahead", ("--keep-gathered", "1", "--prefetch-fsdp", "1"))):
        monkeypatch.setenv("OPI_T_GATHERS", str(tmp_path / name))
        n[name] = wrapped(f"gather-{name}", *flags, *more, procs=2, **V2), json.loads((tmp_path / name).read_text())
    (_, rows, a), many = n["off"]
    (_, same, b), few = n["on"]
    (_, also, c), _ = n["ahead"]
    assert trained(a, c) == 0.0 and [without(r) for r in rows] == [without(r) for r in also]
    text = sum("text" in r.get("loss", {}) for r in rows)
    many, few = ({k: n for k, n in collections.Counter(x).items() if k.startswith(("layers.", "norm.", "vision_model."))} for x in (many, few))      # the LM's and the encoder's units
    assert text == 2 and trained(a, b) == 0.0 and [without(r) for r in rows] == [without(r) for r in same]
    assert set(few.values()) == {4} and sum(many.values()) > sum(few.values()) and all(many[k] == 6 for k in many if not k.startswith("vision")), (many, few)


@parametrize("flags,why", [(("--jepa-lm-fast", "1", "--jepa-lm-queries", "0.1"), "--varlen-lm 1"), (("--jepa-lm-fast", "1", "--varlen-lm", "1"), "needs --jepa-lm-queries"),
                           (("--jepa-prefetch", "1"), "--device-prefetch 1"), (("--lm-checkpoint-keep", "2", "--fuse", "0"), "needs the compiled LM"),
                           (("--lm-checkpoint-keep", "-1"), "0 or more"), (("--keep-gathered", "1"), "several GPUs")])
def test_refused(flags, why, capsys):
    import train as T
    with pytest.raises(SystemExit):
        T.parse_args(["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--run-id", "x", *JEPA, *flags])
    assert why in capsys.readouterr().err


def test_the_mix_cache_keeps_its_name():
    """No file that the mix cache's name is made from differs from the commit these flags stand on."""
    sys.path.insert(0, str(REPO / "stages" / "06-v2-data"))
    import mix_cache
    names = {str(p.relative_to(REPO)) for pat in mix_cache.CODE for p in (REPO / "stages").glob(pat)}
    changed = subprocess.run(["git", "diff", "--name-only", os.environ.get("OPI_SPEED_REF", "4736279")], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    assert len(names) > 100 and not names & set(changed)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-x", "-p", "no:cacheprovider", *sys.argv[1:]]))
