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
"""Tests of --lm-nograd-split and --flash-attn-impl (stages/02-base-vla/lm_split.py and fast_lm.turn_on_flash; V2.md, section 6h). Small random models and made-up data
on the CPU; no GPU kernel runs here.

  uv run tests/test_lm_nograd_split.py

"Before" is the code of $OPI_SPLIT_REF (default REF), the last one without the two flags.
"""
import contextlib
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
import lm_split as LS  # noqa: E402
import test_h100_speed as TH  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_v2_upgrades as TU  # noqa: E402
import test_v2 as T2  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402
from test_h100_speed import wrapped  # noqa: E402, F401
from test_jepa_future import differs, enc, gen, runs, without  # noqa: E402, F401
from test_jepa_v2_upgrades import ALL, JEPA, V2, build, raws  # noqa: E402, F401

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_SPLIT_REF", "8bdb044")
S = dict(TJ.S, fail_policy="none", action_negatives=0.5)
FAR = {}                                 # the largest differences that the tests below measured, printed at the end


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before"), "the last commit without --lm-nograd-split in OPI_SPLIT_REF")


@fixture(autouse=True)
def clean():
    yield
    FL.COMPILED.clear()
    FL.VARLEN.clear()


@fixture(scope="module", autouse=True)
def installed():
    LS.install()
    yield
    W.image_tokens = LS.PLAIN[0]
    for k, v in FAR.items():
        print(f"\n[parity] {k}: {v}", end="")


# ---------- rows of every kind ----------
def rows(raws):
    """{name: raw sample}: the four with every loss, and for each way of having fewer one more."""
    a, b, c, d = raws
    rated = next(r for r in raws if r.get("value"))
    still = np.zeros_like(np.asarray(a["action_mask"]))
    return dict(full0=a, full1=b, full2=c, full3=d,
                wrong=W.wrong_instruction(rated, "Open the top drawer and put the red block into it."),
                value_only=dict(rated, value=dict(rated["value"], value_only=True)),
                failure=dict(rated, value=dict(rated["value"], success=False)),
                vit_alone=dict(b, codes=None, reason=None, has_video=False),
                text_alone=dict(c, codes=None, action_mask=still, has_video=False),
                future_alone=dict(d, codes=None, reason=None, action_mask=still, value=None),
                nothing=dict(a, codes=None, reason=None, action_mask=still, value=None, has_video=False))


QUIET = {"wrong", "value_only", "failure", "nothing"}
MIXES = dict(some=["wrong", "full0", "value_only", "full1", "failure", "vit_alone", "full2", "nothing", "text_alone", "future_alone", "full3", "wrong"],
             one=["full0", "wrong", "full1", "full2"], single=["wrong", "value_only", "failure", "full3"], every=["wrong", "value_only", "failure", "nothing"],
             none=["full0", "full1", "vit_alone", "full3"])


def batch(raws, names):
    kinds, exs = rows(raws), []
    for k, n in enumerate(names):
        x = W.v2_example(T2.prompter(), kinds[n], S, None, keep_past=[(k + j) % 3 > 0 for j in range(5)] if k % 4 != 3 else [False] * 5)
        x.update(neg_pick=k % 2 == 0, neg_seed=100 + k)
        exs.append(x)
    return W.collate(exs)


TERMS = ("fast_sum", "reason_sum", "flow_sum", "vit_sum", "value_sum", "jepa_sum", "jepa_joint_sum")
WEIGHT = dict(fast_sum=1 / 40, reason_sum=1 / 200, flow_sum=1 / 60, vit_sum=1 / 60, value_sum=1 / 8, jepa_sum=1 / 2, jepa_joint_sum=1 / 2, jepa_lm_sum=1 / 2)


def one_step(m, tr, c, enc, on, two=True, sparse=False, fast=None, vit=True, bf16=False, terms=TERMS, train_vision=True):
    """A micro-batch as train.py runs it: (every number for the log, the summed loss backwards). c: the batch on the CPU; fast: --jepa-lm-queries 1 with --jepa-lm-fast
    fast, None: without the queries."""
    b = dict(c, **V.host_parts(c, sparse))
    b = dict(J.with_targets(b, enc, joint=True), jepa_open=torch.arange(len(c["ids"])) % 2 == 0)
    if fast is not None:
        hidden = torch.arange(len(c["ids"])) % 3 == 0
        b["jepa_lm"] = m.jepa_lm.ask(b, m.n_image, hidden, m.expert.fast, (c, hidden) if fast else None)
    if on:
        b["lm_split"] = LS.Split(c, vit, b.get("jepa_lm"), sparse, "cpu")
    asked, lm = {}, ("fast_sum", "reason_sum", "vit_sum")
    add = lambda o, ks: sum(WEIGHT[k] * o[k] for k in ks if k in o)

    def queries():
        asked.update(J.lm_terms(b, 0.5))
        return WEIGHT["jepa_lm_sum"] * asked["jepa_lm_sum"] if "jepa_lm_sum" in terms or terms is TERMS else 0.0
    back = dict(lm_back=lambda o: (add(o, [k for k in lm if k in terms]) + (queries() if fast is not None else 0.0)).backward()) if two else {}
    with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        o = tr.robot_loss(b, gen(5), 0, train_vision=train_vision, vit=vit, vit_text=False, **back)
        loss = add(o, terms) + (queries() if fast is not None and not two else 0.0)
    loss.backward()
    return V.numbers({**o, **asked}), b


def go(raws, enc, mix, on, compiled=False, ck=False, draws=1, seed=0, **how):
    """one_step on a fresh model: (the log's numbers, the gradients, the batch)."""
    FL.COMPILED.clear()
    m = build(seed=seed)
    m.flow_draws = draws
    if compiled:
        FL.attach_vision(m.vision)
        FL.turn_on_compile(vision=True)
    if ck:
        TH.recomputing(m, 1)
    m.lm.word_table.requires_grad_(False)
    o, b = one_step(m, W.Trainer(m, S, quality_start=99), batch(raws, MIXES[mix]), enc, on, **how)
    return o, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, b


PART = ("vision", "projector", "lm", "v2.value", "v2", "state_lm", "fast_embed", "fast_head", "vit_head", "expert", "jepa_lm", "jepa")


def far(a, b):
    """({part of the model: the largest difference of a weight's gradient over that gradient's largest number}, the largest relative difference of a logged number). A SigLIP key's bias
    has no gradient (a shift of every key changes no attention): its rounding is held to the largest gradient of all."""
    (o, g, _), (p, h, _) = a, b
    assert o.keys() == p.keys() and g.keys() == h.keys(), (o.keys() ^ p.keys(), g.keys() ^ h.keys())
    top, out = max(float(x.abs().max()) for x in g.values()), {}
    for k in g:
        size = top if k.startswith("vision.") and k.endswith("k_proj.bias") else float(g[k].abs().max())
        part = next(x for x in PART if k.startswith(x + "."))
        d = float((g[k] - h[k]).abs().max())
        out[part] = max(out.get(part, 0.0), d / size if size else d)
    num = lambda x: np.atleast_1d(np.asarray(x, float))
    return out, max(float(np.abs(num(o[k]) - num(p[k])).max() / max(np.abs(num(o[k])).max(), 1.0)) for k in o)


def note(name, parts, loss):
    FAR[name] = f"losses {loss:.1e}; gradients " + ", ".join(f"{k} {v:.1e}" for k, v in parts.items())


# ---------- 1. which rows ----------
@parametrize("queries", [False, True])
@parametrize("vit", [False, True])
def test_quiet_rows_are_those_without_a_gradient(raws, enc, queries, vit):
    """with_loss, read from the targets, against the gradient itself: without the flag, every loss of the step on, the rows whose word vectors or picture features get a number that is
    not exactly 0. No row that has one is quiet; and here none is kept that has none."""
    m, names = build(), MIXES["some"]
    c, got = batch(raws, names), {}
    real, seen = W.lm_inputs, LS.PLAIN[0]

    def inputs(*a):
        x = real(*a)
        x.register_hook(lambda g: got.update(words=g.flatten(1).abs().amax(1)))
        return x

    def tokens(*a):
        f, t = seen(*a)
        f.register_hook(lambda g: got.update(eyes=g.flatten(1).abs().amax(1)))
        return f, t
    W.lm_inputs, W.image_tokens = inputs, tokens
    try:
        _, b = one_step(m, W.Trainer(m, S, quality_start=99), c, enc, False, fast=False if queries else None, vit=vit)
    finally:
        W.lm_inputs, W.image_tokens = real, LS.image_tokens
    reached = ((got["words"] > 0) | (got["eyes"] > 0 if "eyes" in got else False)).numpy()
    want = LS.with_loss(c, vit, b.get("jepa_lm"))
    quiet = QUIET | (set() if queries else {"future_alone"}) | (set() if vit else {"vit_alone"})
    assert reached.tolist() == want.tolist() == [n not in quiet for n in names], (names, reached, want)


def test_a_new_target_counts():
    """A batch with a target this file does not know, under the usual name, keeps its rows in the graph."""
    b = dict(ids=torch.zeros(3, 4), action_mask=torch.zeros(3, 8), fast_tgt=torch.full((3, 4), -100), reason_tgt=torch.full((3, 4), -100), other_tgt=torch.full((3, 4), -100))
    b["other_tgt"][1, 2] = 7
    assert LS.with_loss(b, True).tolist() == [False, True, False]


# ---------- 2. the same losses and gradients ----------
HOW = dict(one_pass=dict(two=False), two_passes=dict(), queries_beside=dict(fast=False), sparse=dict(sparse=True, fast=False), varlen=dict(varlen=True, sparse=True),
           queries_in_the_list=dict(varlen=True, sparse=True, fast=True), recomputed=dict(ck=True, fast=False, sparse=True), four_draws=dict(draws=4, two=False, fast=False),
           no_vit=dict(vit=False, fast=False))


@parametrize("mix", list(MIXES))
@parametrize("how", list(HOW))
def test_same_numbers(raws, enc, mix, how):
    """Every loss and count of the log and the gradient of every weight (SigLIP, projector, LM, the action and the value expert, the heads) with the flag and without, on batches with some
    quiet rows, one, all but one, all and none, in every way the step can run. In a batch without a quiet row the LM's pass is the same bit for bit."""
    kw = dict(HOW[how])
    FL.VARLEN[:] = ["reference"] if kw.pop("varlen", False) else []
    a, b = (go(raws, enc, mix, on, **kw) for on in (False, True))
    parts, loss = far(a, b)
    note(f"{mix}, {how}", parts, loss)
    split = b[2]["lm_split"]
    none = {"every": 4, "single": 3, "one": 1, "none": 0 if kw.get("vit", True) else 1}
    if kw.get("fast"):                   # --jepa-lm-fast makes rows behind two sequences at least: what fills it up stays in the graph
        none.update(every=2, single=2)
    assert mix not in none or split.none == none[mix]
    assert len(split.loss) >= 2 and len(split.quiet) == len(MIXES[mix]) - max(2, len(MIXES[mix]) - split.none)
    assert loss < 2e-6 and max(parts.values()) < 2e-5, (parts, loss)
    assert {"vision", "projector", "lm", "v2.value", "v2", "state_lm", "expert", "jepa"} <= parts.keys() and ("jepa_lm" in parts) == ("fast" in kw)
    if mix == "none" and kw.get("vit", True):
        assert loss == 0.0 and max(parts.values()) == 0.0
    if mix == "every":                   # nothing trains the LM: the two rows that stand in the graph give it exactly 0, on every weight
        assert all(float(g.abs().max()) == 0.0 for x in (a, b) for k, g in x[1].items() if k.startswith(("lm.", "vision.", "projector.")))


@parametrize("mix", ["some", "every"])
def test_bf16(raws, enc, mix):
    """Under autocast too, up to what bf16 rounds. A weight that autocast meets without a graph first would lose its gradient: every weight has one."""
    a, b = (go(raws, enc, mix, on, bf16=True, fast=False) for on in (False, True))
    parts, loss = far(a, b)
    note(f"{mix}, bf16", parts, loss)
    whole = lambda x: torch.cat([g.flatten().double() for g in x[1].values()])
    assert loss < 2e-2 and float((whole(a) - whole(b)).norm() / whole(a).norm()) < 2e-2
    if mix == "some":
        assert all(float(b[1][k].abs().max()) > 0 for k, g in a[1].items() if float(g.abs().max()) > 1e-6)


def test_compiled(raws, enc):
    """Compiled and recomputed as on a GPU, the queries in the list too; batches of other lengths and other numbers of quiet rows compile nothing new after the first few."""
    TH.cpu_kernels([])
    FL.VARLEN[:] = ["reference"]
    want = go(raws, enc, "some", False, sparse=True, fast=True)
    FL.VARLEN[:] = ["flash"]
    got = go(raws, enc, "some", True, sparse=True, fast=True, compiled=True, ck=True)
    parts, loss = far(want, got)
    note("some, compiled and recomputed", parts, loss)
    assert loss < 1e-5 and max(parts.values()) < 5e-5, (parts, loss)
    m = TH.recomputing(build(), 1)
    m.lm.word_table.requires_grad_(False)
    tr, stats, graphs = W.Trainer(m, S, quality_start=99), torch._dynamo.utils.counters["stats"], []
    names = MIXES["some"]
    for n in range(7):
        pick = np.random.default_rng(n).permutation(names).tolist() if n % 3 else names[:6]
        one_step(m, tr, batch(raws, pick), enc, True, sparse=True, fast=True)
        graphs.append(stats["unique_graphs"])
    assert graphs[3] == graphs[-1], graphs


def test_the_padded_layout_compiled(raws, enc, monkeypatch):
    """Without --varlen-lm the number of rows is a size of the padded table: it may change from batch to batch without a new compile. A batch with one quiet row alone
    compiles once more, the first time (torch.compile fixes a size of 1); with --varlen-lm that size is not there."""
    want, got = go(raws, enc, "some", False), go(raws, enc, "some", True, compiled=True, ck=True)
    parts, loss = far(want, got)
    assert loss < 1e-5 and max(parts.values()) < 5e-5, (parts, loss)
    real = torch.compile                 # what is counted below: Dynamo's own reasons, without those of the CPU's code generator (numbers of threads)
    monkeypatch.setattr(torch, "compile", lambda f, **k: real(f, backend="aot_eager", **k))
    FL.COMPILED.clear()
    m, stats, graphs = build(), torch._dynamo.utils.counters["stats"], []
    FL.attach_vision(m.vision)
    FL.turn_on_compile(vision=True)
    TH.recomputing(m)
    tr, some, sizes = W.Trainer(m, S, quality_start=99), MIXES["some"], []
    for names in (some, some[:7], some[2:], some[:5], some[1:9], some[3:], some[:9], MIXES["one"], MIXES["one"], some):
        _, b = one_step(m, tr, batch(raws, names), enc, True)
        sizes.append((len(b["lm_split"].loss), len(b["lm_split"].quiet)))
        graphs.append(stats["unique_graphs"])
    assert len(set(sizes[:7])) >= 5 and sizes[7][1] == 1 and all(q > 1 for _, q in sizes[:7]), sizes
    assert graphs[1] == graphs[6] and graphs[7] <= graphs[6] + 1 and graphs[9] == graphs[7], (graphs, sizes)


def test_the_work_it_saves(raws, enc):
    """In the backward pass the LM's and SigLIP's matrix products hold the rows with a loss alone; without the flag all of them. Counted in what the profiler sees of recomputed layers."""
    seen = {}
    for on in (False, True):
        m = TH.recomputing(build())
        m.lm.word_table.requires_grad_(False)
        tokens, pics = [], []
        real, eye = FL.lm_layer, m.vision_features
        FL.lm_layer = lambda x, *a, **k: (tokens.append((len(x), torch.is_grad_enabled())), real(x, *a, **k))[1]
        m.vision_features = lambda x, t=True: (pics.append(len(x)), eye(x, t))[1]
        try:
            c = batch(raws, MIXES["some"])
            _, b = one_step(m, W.Trainer(m, S, quality_start=99), c, enc, on)
        finally:
            FL.lm_layer = real
        seen[on] = tokens, pics, c, b
    (plain, all_pics, c, _), (split, some, _, b) = seen[False], seen[True]
    n, s = c["attn"].sum(1).numpy(), b["lm_split"]
    layers = 3
    assert plain == [(int(n.sum()), True)] * layers * 2                       # forward, and again in the backward pass
    here, away = int(n[s.loss].sum()), int(n[s.quiet].sum())
    assert sorted(split) == sorted([(here, True)] * layers * 2 + [(away, False)] * layers), split
    views = 1 + c["wrist_count"].numpy()
    assert all_pics == [int(views.sum())] and some == [int(views[s.loss].sum())]


def test_a_row_wrongly_quiet_would_show(raws, enc):
    """The comparison can fail: with one row that has a loss among the quiet ones, whichever loss it is, the gradients differ."""
    real = LS.with_loss
    base = go(raws, enc, "some", False, fast=False)
    for name in ("full1", "vit_alone", "text_alone", "future_alone"):
        def wrong(*a):
            w = real(*a)
            w[MIXES["some"].index(name)] = False
            return w
        LS.with_loss = wrong
        try:
            parts, _ = far(base, go(raws, enc, "some", True, fast=False))
        finally:
            LS.with_loss = real
        assert max(parts["vision"], parts["lm"]) > 1e-3, (name, parts)


def test_steps_without_a_vision_gradient(raws, enc):
    """While SigLIP stands still (--vision-freeze-steps) its pictures take v2's own way, and the LM is split as ever."""
    a, b = (go(raws, enc, "some", on, train_vision=False) for on in (False, True))
    parts, loss = far(a, b)
    assert loss < 2e-6 and max(parts.values()) < 2e-5 and "vision" not in parts, (parts, loss)


def test_a_split_belongs_to_its_batch(raws, enc):
    c = batch(raws, MIXES["one"])
    split, m = LS.Split(c, True), build()
    e = torch.zeros(4, c["ids"].shape[1] + 1, m.lm.width)
    with pytest.raises(RuntimeError, match="not the one its split was made from"):
        m.lm(e, c["attn"], c["pos"], capture=True, lengths=split.all.tolist(), reads=(None, None, None, split))
    with pytest.raises(RuntimeError, match="needs the packed LM"):
        m.lm(e, c["attn"], c["pos"], capture=True, reads=(None, None, None, split))


# ---------- 3. several GPUs ----------
CASES = dict(mixed=(["wrong", "full0", "value_only", "full1"], ["full2", "failure", "full3", "vit_alone"]), first_all_quiet=(["wrong", "value_only", "failure", "nothing"], ["full0", "full1", "full2", "full3"]),
             second_all_quiet=(["full0", "full1", "full2", "full3"], ["wrong", "value_only", "failure", "nothing"]), all_quiet=(["wrong", "value_only", "failure", "wrong"], ["failure", "nothing", "wrong", "value_only"]),
             none_quiet=(["full0", "full1", "full2", "full3"], ["full3", "full2", "vit_alone", "full0"]))


def worker(path):
    """Run under torch.distributed.run with 2 processes: each case's step, sharded with FSDP2 as train.py does it, without the flag and with it. Every collective call is written down."""
    import multigpu as MG
    import torch.distributed as D
    dist = MG.Dist().start("cpu", 3)             # a process that waits for ever fails the test in 3 minutes
    LS.install()
    raws, out = torch.load(path, weights_only=False), {}
    enc, ref, calls = J.JepaEncoder(J.DEFAULT_MODEL, 64, "cpu", tiny=True), build(), []

    class Calls(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, f, types, args=(), kwargs=None):
            if f.namespace == "c10d":
                calls.append(f.__name__)
            return f(*args, **(kwargs or {}))
    ends, real = [], {}
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as P
    for name in ("foreach_all_gather", "foreach_reduce"):          # FSDP2's own two collectives, whichever way they are sent
        real[name] = getattr(P, name)

        def counted(*a, _f=real[name], _n=name, **k):
            ends.append((_n, a[0][0]._param_fqn))
            return _f(*a, **k)
        setattr(P, name, counted)
    settings = [("fp32", False, False, dict(sparse=True, fast=True)), ("fp32", True, False, dict(fast=False)), ("bf16", False, True, dict(sparse=True, fast=True)), ("fp32", False, False, dict(two=False)),
                ("fp32", False, False, dict(no_past=True))]
    for precision, raf, ahead, how in settings:
        how, FL.VARLEN[:] = dict(how), ["reference"] if how.get("fast") else []
        no_past = how.pop("no_past", False)
        for case, names in CASES.items():
            got, c = {}, batch(raws, names[dist.rank])
            if no_past:                    # a run without memory (--history 0): v2.image_tokens then calls SigLIP once
                exs = [W.v2_example(T2.prompter(), rows(raws)[n], dict(S, history=0), None) for n in names[dist.rank]]
                for i, x in enumerate(exs):
                    x.update(neg_pick=i % 2 == 0, neg_seed=100 + i)
                c = W.collate(exs)
                assert len(c["past_images"]) == 0
            ran, step_, honest = [], FL.Quiet.step, LS.with_loss
            FL.Quiet.step = lambda q, i, run: (ran.append(len(q.flat.at)), step_(q, i, run))[1]
            control = (False, True, "wrong") if case == "mixed" and how.get("fast") is False else (False, True)
            for on in control:
                if on == "wrong":          # one row with every loss among the second process's quiet ones: the comparison has to see it
                    LS.with_loss = lambda *a: np.where(np.arange(len(a[0]["ids"])) == 0, False, honest(*a))
                m = V.build(T2.LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=TJ.S, jepa=dict(tokens=TU.ROWS, dim=J.TINY_DIM, look=True, joint=True, lm=dict(layer=2)))
                if no_past:
                    m.v2.s = dict(m.v2.s, history=0)
                tr = W.Trainer(m, S, quality_start=99, gather=dist.gather)
                sh = MG.Shards(m, None, tr.ema, dist, precision, raf, prefetch=ahead)
                sh.load_full(m, ref.state_dict() if dist.main else None)
                MG.copy_module(tr.ema.value, m.v2.value)
                TH.recomputing(m, 1)
                m.lm.word_table.requires_grad_(False)
                ends.clear()
                o, b = one_step(m, tr, c, enc, on, bf16=precision == "bf16", **how)
                sent = list(ends)
                opt = MG.optimizer({"all": [q for q in m.parameters() if q.requires_grad]})
                for g in opt.param_groups:
                    g["lr"] = 1.0
                sh.finish_grads(opt)
                grads = sh.full({k: q.grad for k, q in m.named_parameters() if q.grad is not None})
                sh.reshard()
                keys = [k for k in (*TERMS, "jepa_lm_sum") if k in o]
                every = dist.gather((sent, len(b["lm_split"].quiet) if on else 0))
                LS.with_loss = honest
                got[on] = {k: float(x) for k, x in zip(keys, dist.sum([float(o[k]) for k in keys]))}, grads, every
            FL.Quiet.step = step_
            ran = dist.gather(len(ran))
            if dist.main:
                (la, ga, ea), (lb, gb, eb) = got[False], got[True]
                parts, loss = far((la, ga, None), (lb, gb, None))
                norm = lambda gs: float(torch.stack([g.double().pow(2).sum() for g in gs]).sum().sqrt())
                kind = lambda e, n: sorted(k for what, k in e if what == n)
                out[f"{precision}{', freed after the forward pass' if raf else ''}{', gathered ahead' if ahead else ''}{', no past frames' if no_past else ''}{', one pass' if how.get('two') is False else ''}: {case}"] = dict(
                    ran=ran, smallest=min(max(float(g.abs().max()) for k, g in gb.items() if k.startswith(x)) for x in ("vision.", "projector.", "lm.", "v2.value.", "expert.", "jepa.")),
                    wrong={x: norm([ga[k] - got["wrong"][1][k] for k in ga if k.startswith(x)]) / norm([ga[k] for k in ga if k.startswith(x)])
                           for x in ("vision.", "lm.", "expert.", "v2.value.", "jepa_lm.")} if "wrong" in got else None,
                    parts=parts, loss=loss, whole=norm([ga[k] - gb[k] for k in ga]) / norm(ga.values()), quiet=[q for _, q in eb], ranks_agree=all(e == es[0][0] for es in (ea, eb) for e, _ in es),
                    reduced_as_before=kind(ea[0][0], "foreach_reduce") == kind(eb[0][0], "foreach_reduce"), reduced=len(kind(eb[0][0], "foreach_reduce")),
                    gathers=(len(kind(ea[0][0], "foreach_all_gather")), len(kind(eb[0][0], "foreach_all_gather"))))
    if dist.main:
        print(json.dumps(out), flush=True)
    dist.close()


def test_two_processes(raws, tmp_path):
    """FSDP2 on two processes, against the same step without the flag: a GPU whose rows are all quiet beside one without any, the other way round, all, none and some; also with the weights
    freed after each forward pass, with the gathers ahead, in bf16, with one backward pass and without past frames. No case waits for ever, every process sends the same
    collective calls in the same order, each unit's gradient is sent exactly as often as without the flag, nothing is gathered more often, and every gradient, summed over the processes, is the same."""
    torch.save(raws, tmp_path / "raws.pt")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "localhost", "--nproc_per_node=2", str(Path(__file__)), "--worker", str(tmp_path / "raws.pt")]
    p = subprocess.run(cmd, cwd=REPO, env=T2.ENV, capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    res = json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])
    assert len(res) == 5 * len(CASES)
    for name, r in res.items():
        note(f"2 processes, {name}", r["parts"], r["loss"])
        assert r["ranks_agree"] and r["reduced_as_before"] and r["reduced"] > 8, (name, r)
        assert r["gathers"][1] <= r["gathers"][0] or "freed" in name and "no past" in name, (name, r["gathers"])
        assert (r["loss"], r["whole"], max(r["parts"].values())) < ((2e-6, 2e-6, 2e-5) if name.startswith("fp32") else (3e-2, 5e-2, 1.0)), (name, r)
        assert all((n > 0) == (q > 0) for n, q in zip(r["ran"], r["quiet"])) and (r["smallest"] > 0) == (not name.endswith(": all_quiet")), (name, r["ran"], r["smallest"])
        assert r["wrong"] is None or 1.5 > min(r["wrong"]["vision."], r["wrong"]["lm."]) > 1e-2, (name, r["wrong"])
        if "bf16" not in name:
            assert r["whole"] < 2e-6 and max(r["parts"].values()) < 2e-5, (name, r)
    assert sum(r["wrong"] is not None for r in res.values()) == 1
    FAR["2 processes, control"] = f"a row wrongly quiet, off by of each part's gradient: {next(r['wrong'] for r in res.values() if r['wrong'] is not None)}"
    quiet = lambda case: res[f"fp32, one pass: {case}"]["quiet"]
    assert quiet("first_all_quiet") == [2, 0] and quiet("second_all_quiet") == [0, 2] and quiet("all_quiet") == [2, 2] and quiet("none_quiet") == [0, 0] and quiet("mixed") == [2, 1]


# ---------- 4. prices ----------
def test_prices():
    """Costs calls a draw quiet exactly when the sample built from it has no loss on the LM or SigLIP (but for the rare reasons it names), keeps every other price and every length
    bit for bit, prices a quiet draw at its forward pass, and reads no picture."""
    import argparse
    import io
    from unittest import mock
    sys.path.insert(0, str(T2.smoke_data.V2_DATA))
    import v2_frames as F
    import test_v2_fixes as TF
    from common import Paths
    from latents import LatentCache
    T2.smoke_data.make_two_arm_root(T2.TWO_ARMS)
    args = argparse.Namespace(data_root=str(T2.TWO_ARMS), video_all=1, reasoning=0, video_augment=1, wrist=1)
    with mock.patch.dict(os.environ, {"OPI_V2_LABELS": "off", "OPI_V2_FAILURES": "off", **T2.NO_FILTERS}), contextlib.redirect_stdout(io.StringIO()):
        mix = F.build_mix("train", args, fast=T2.source(fps=5).fast, augment=None, latents=LatentCache(paths=Paths(T2.TWO_ARMS)))
    sets = dict(zip(mix.names, mix.sets))
    sets["droid+reason"] = F.ReasonView(sets["droid"], [r for k in range(5) for r in TF.reason_rows({k: 30}, 4, 2, "Pick up the red block.")])
    mix = F.V2Mix(sets, {n: 1.0 for n in sets})
    src = W.Pruned(mix, np.arange(len(mix))[::-1])
    p, g = T2.prompter(), np.random.default_rng(0)
    draws = [(int(i), k) for k, i in enumerate(g.integers(0, len(mix), 200))]
    for policy in ("none", "bc"):
        s = dict(T2.S_ALL, wrist=1, wrist_dropout=0.3, wrong_instruction=0.1, demo_wrong_text_rate=0.3, instruction_dropout=0.1, fail_policy=policy)
        data = W.V2Samples(src, p, s, seed=3)
        with mock.patch.object(F.ShardStore, "image", side_effect=AssertionError("a picture was read")), mock.patch.object(W.BridgeV2Source, "image", side_effect=AssertionError("a picture was read")):
            was, now = W.DrawCosts(src, s, seed=3, n_image=p.n_image), LS.Costs(src, s, seed=3, n_image=p.n_image, ask=True)
            (a, la), (b, lb) = was.both(draws), now.both(draws)
        quiet, exs = np.array([now.quiet(*d) for d in draws]), [data[d] for d in draws]
        real = np.array([LS.with_loss(W.collate([x]), True, ask=True)[0] for x in exs])
        coded = np.array([x["n_codes"] >= 0 and not x["fast_dropped"] for x in exs])
        # "droid+reason" has one instruction here, so a draw for a wrong one leaves the sample as it is: the one way to be priced as quiet and have a loss
        alone = np.array([x["source"] == "droid+reason" and not x["v_neg"] for x in exs])
        assert not (quiet & real & ~alone).any() and (quiet & ~alone).sum() > 40 and (~quiet & ~real & coded).sum() == 0, (quiet.sum(), (~quiet & ~real).sum())
        assert np.array_equal(la, lb) and np.array_equal(a[~quiet], b[~quiet])
        views = np.array([len(x["wrist_images"]) for x in exs])
        moved = (a - b - (1 - LS.Costs.FORWARD) * la - (1 + views) * (now.PICTURE - now.PAST))[quiet]
        assert np.abs(moved).max() < 1e-9 and set(views[quiet]) == {0, 1, 2}
    a, b = (C(src, s, seed=3, n_image=256, **k).both(draws)[0] for C, k in ((W.DrawCosts, {}), (LS.Costs, dict(ask=True))))       # a real run's picture tokens
    assert b.min() > 0 and (b[quiet] < 0.7 * a[quiet]).all()
    FAR["prices"] = f"{quiet.mean():.3f} of 200 made-up draws quiet; at 256 tokens a picture a quiet draw costs {b[quiet].mean() / a[quiet].mean():.2f} of its old price"


def test_price_balance():
    """Shares cut by the new prices are more even on the new work than shares cut by the old ones: two in ten rows quiet, 256 draws, 8 GPUs, as in the audit's simulation."""
    from batches import even_shares
    g, worst = np.random.default_rng(0), dict(old=[], new=[], slices=[])
    for _ in range(300):
        n = g.gamma(9, 60, 256) + 256
        q = np.repeat(g.random(128) < 0.2, 2)
        n[q] *= 0.7
        work = np.where(q, n * LS.Costs.FORWARD, n)
        for name, price in (("old", n), ("new", work)):
            worst[name].append(max(work[x].sum() for x in even_shares(price, 8, 2)) / n.sum() * 8)
        worst["slices"].append(work.reshape(8, 32).sum(1).max() / n.sum() * 8)
    old, new, slices = (float(np.mean(worst[k])) for k in ("old", "new", "slices"))
    FAR["balance"] = f"the slowest GPU's LM work over the mean without the flag: consecutive slices {slices:.3f}, old prices {old:.3f}, new prices {new:.3f}"
    assert new < old - 0.03 and new < slices


# ---------- 5. FlashAttention's switch ----------
def flash(name, off=0.0, fails=None):
    """Registers a FlashAttention for the CPU under PyTorch's own registry: the bundled kernel's numbers written out, plus `off`; fails: it raises on calls of this many queries."""
    import torch.nn.attention as A

    def forward(query, key, value, dropout_p=0.0, is_causal=False, *, attn_mask=None, scale=None):
        if fails == query.shape[2]:
            raise RuntimeError("FA4 SDPA forward unsupported: made up")
        n = query.shape[1] // key.shape[1]
        s = query.float() @ key.float().repeat_interleave(n, 1).transpose(2, 3) * (scale or query.shape[3] ** -0.5)
        if is_causal:
            s = s.masked_fill(torch.ones(s.shape[2:], dtype=torch.bool).triu(1), float("-inf"))
        CALLS.append(tuple(query.shape))
        return (s.softmax(-1) @ value.float().repeat_interleave(n, 1) + off).to(query.dtype), torch.zeros(*query.shape[:3])

    class Handle:
        def __init__(self):
            import torch.nn.functional as F
            self.real = F.scaled_dot_product_attention

            def call(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
                y = self.real(q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
                return y + (forward(q, k, v, is_causal=is_causal, scale=scale)[0] - y).detach()
            F.scaled_dot_product_attention = call

        def remove(self):
            import torch.nn.functional as F
            F.scaled_dot_product_attention = self.real
    A.register_flash_attention_impl(name, register_fn=Handle)


CALLS = []


@fixture
def switch(monkeypatch):
    import torch.nn.attention as A
    from torch.nn.attention import _registry
    monkeypatch.setattr(FL, "FLASH_ON", ("cpu",))
    monkeypatch.setattr(_registry, "_FLASH_ATTENTION_IMPLS", dict(_registry._FLASH_ATTENTION_IMPLS))
    CALLS.clear()
    real = torch.nn.functional.scaled_dot_product_attention
    yield A
    FL.turn_off_flash()
    assert A.current_flash_attention_impl() is None and torch.nn.functional.scaled_dot_product_attention is real


def test_flash_on(switch):
    """An implementation with the bundled one's numbers is taken and stays on; every kind of call was tried, the experts' only when the run makes it."""
    flash("FA4")
    ok, why = FL.turn_on_flash("FA4", "cpu")
    assert ok and "off the bundled kernel" in why and switch.current_flash_attention_impl() == "FA4" and len(CALLS) == 3
    assert FL.turn_on_flash("FA4", "cpu", experts=True)[0] and len(CALLS) == 7 and FL.VARLEN == []
    FL.turn_off_flash()
    assert switch.current_flash_attention_impl() is None


@parametrize("how,why", [(dict(off=0.7), "off the bundled kernel's"), (dict(off=float("nan")), "nan off the bundled kernel's"), (dict(fails=1), "its one_token|made up"), (dict(fails=256), "made up")])
def test_flash_refused(switch, how, why):
    """Numbers that are off, NaN, a call that raises: the bundled kernel is back, and the reason comes with it."""
    flash("FA4", **how)
    ok, said = FL.turn_on_flash("FA4", "cpu")
    assert not ok and any(w in said for w in why.split("|")) and switch.current_flash_attention_impl() is None


def test_flash_lists_of_tokens(switch, monkeypatch):
    """With --varlen-lm and --jepa-lm-fast the start also needs their calls, compiled as the layers are; one that fails there refuses the implementation, not the flags."""
    flash("FA4")
    asked = []
    monkeypatch.setattr(FL, "check_varlen", lambda device, compiled: asked.append(("varlen", compiled, list(FL.VARLEN))))
    monkeypatch.setattr(FL, "check_across", lambda device, compiled: asked.append(("across", compiled, list(FL.VARLEN))))
    assert FL.turn_on_flash("FA4", "cpu", compiled=True, varlen=True, joined=True)[0]
    assert asked == [("varlen", True, ["flash"]), ("across", True, ["flash"])] and FL.VARLEN == []

    def bad(device, compiled):
        raise RuntimeError("attention on the list of tokens is 0.3 off the padded call")
    monkeypatch.setattr(FL, "check_varlen", bad)
    ok, why = FL.turn_on_flash("FA4", "cpu", varlen=True)
    assert not ok and "0.3 off" in why and switch.current_flash_attention_impl() is None and FL.VARLEN == []


def test_flash_not_there(switch, monkeypatch):
    """The real FA4 without its package, a name PyTorch does not know, a PyTorch without the switch, and no GPU: each a reason, never an exception."""
    ok, why = FL.turn_on_flash("FA4", "cpu")
    assert not ok and why.startswith("ModuleNotFoundError: No module named 'flash_attn")
    assert FL.turn_on_flash("FA9", "cpu") == (False, "ValueError: Unknown flash attention impl 'FA9'. Available implementations: ['FA3', 'FA4']")
    monkeypatch.delattr(switch, "activate_flash_attention_impl")
    ok, why = FL.turn_on_flash("FA4", "cpu")
    assert not ok and "has no switch for it" in why
    monkeypatch.setattr(FL, "FLASH_ON", ("cuda",))
    assert FL.turn_on_flash("FA4", "cpu") == (False, "it needs an NVIDIA GPU")


# ---------- 6. whole runs ----------
BASE = ("--steps", "4", "--val-every", "2", "--quality-start", "99", "--wrist", "1", "--wrong-instruction", "0.4", "--fail-policy", "none", *JEPA)
BIG = ("--batch", "16", "--micro-batch", "8")          # the smoke run's own micro-batches of 2 rows would all stay in the graph
trained = TH.trained


@parametrize("procs", [1, 2])
def test_off_is_before(runs, before, procs):
    """Without the flags: every log line, validation number, weight, optimiser state, average and random stream of the code before them, bit for bit, with the launch's other flags."""
    flags = (*BASE, *ALL, "--two-backward", "1", "--sparse-last-lm", "1", "--varlen-lm", "1", "--device-prefetch", "1", *(("--balance-ranks", "1", "--prefetch-fsdp", "1") if procs > 1 else ()))
    _, was, old = runs(f"split-before-{procs}", *flags, old=before, procs=procs, **V2)
    out, now, new = runs(f"split-now-{procs}", *flags, procs=procs, **V2)
    assert [without(r) for r in was] == [without(r) for r in now] and differs(old, new) == [] and len(new["model"]) > 100
    assert "lm_nograd_rows" not in json.dumps(now) and "FlashAttention:" not in out and "forward only" not in out
    assert new["args"]["lm_nograd_split"] == 0 and new["args"]["flash_attn_impl"] == ""
    assert set(new["args"]) - set(old["args"]) == {"lm_nograd_split", "flash_attn_impl", "drop_libero_grounding", "diag_breakdown", "fuse_text_lm", "async_opt_sync", "offline_recap_frac",
                                                   "offline_recap_drop", "offline_recap_min_eps", "grasp_event_weight", "grasp_event_horizon"}
    FAR[f"off against {REF}, {procs} process(es)"] = f"{len(new['model'])} tensors and {len(now)} log lines the same bit for bit"


@parametrize("procs", [1, 2])
def test_a_run_with_it(wrapped, monkeypatch, procs):
    """train.py --lm-nograd-split 1 on one process and on two, with the launch's flags, half of the demonstrations under a wrong instruction: the losses and weights of the run without
    it up to rounding; the log has the share of rows it is about."""
    monkeypatch.setenv("OPI_T_REFERENCE", "1")
    flags = (*BASE, *ALL, "--two-backward", "1", "--sparse-last-lm", "1", "--varlen-lm", "1", "--jepa-lm-fast", "1", "--device-prefetch", "1", *BIG,
             *(("--keep-gathered", "1", "--prefetch-fsdp", "1") if procs > 1 else ()))
    _, rows_, a = wrapped(f"nograd-off-{procs}", *flags, procs=procs, **V2)
    out, same, b = wrapped(f"nograd-on-{procs}", *flags, "--lm-nograd-split", "1", procs=procs, **V2)
    assert "run through both forward only (--lm-nograd-split)" in out
    x, y = ([r for r in z if "flow" in r.get("loss", {})] for z in (rows_, same))
    share = [r.pop("lm_nograd_rows") for r in y]
    assert len(x) == len(y) == 4 and 0 < np.mean(share) < 1, share
    d = max(abs(p["loss"][k] - q["loss"][k]) / max(1, abs(p["loss"][k])) for p, q in zip(x, y) for k in p["loss"])
    FAR[f"a run, {procs} process(es)"] = f"losses {d:.1e}, weights {trained(a, b):.1e} after 4 steps; quiet rows {np.mean(share):.2f}"
    assert all(p["loss"].keys() == q["loss"].keys() for p, q in zip(x, y)) and d < 2e-4 and trained(a, b) < 3e-5


def test_a_run_with_prices(runs):
    """--balance-ranks 1 and --sort-buckets 1 beside it on two processes: the start says how even the shares are, and the run trains on the same draws (step 1's losses without a noise draw)."""
    flags = (*BASE, *ALL, "--two-backward", "1", *BIG, "--balance-ranks", "1", "--val-every", "0")
    _, a, _ = runs("prices-off", *flags, procs=2, **V2)
    for name, more in (("on", ()), ("buckets", ("--sort-buckets", "1"))):
        out, b, end = runs(f"prices-{name}", *flags, *more, "--lm-nograd-split", "1", procs=2, **V2)
        x, y = (next(r for r in z if "flow" in r.get("loss", {})) for z in (a, b))
        assert ("shares sorted by length" if more else "ranks balanced by estimated cost") in out, [x for x in out.splitlines() if "cost" in x]
        assert all(abs(x["loss"][k] - y["loss"][k]) < 1e-3 * max(1, abs(x["loss"][k])) for k in ("fast", "vit"))
        assert all(torch.isfinite(v).all() for v in end["model"].values() if v.is_floating_point())


def test_a_run_takes_it_up_and_freezes(runs):
    """It may come and go at a resume without --allow-resume-changes, and stops with the backbone (--freeze-backbone-at)."""
    flags = (*BASE, *ALL, *BIG, "--two-backward", "1", "--val-every", "0")
    runs("later-half", *flags, "--stop-at", "2", **V2)
    out, rows_, _ = runs("later-on", *flags, "--lm-nograd-split", "1", copy="later-half", **V2)
    assert "resumed from step 2" in out and [r["step"] for r in rows_ if "lm_nograd_rows" in r] == [3, 4]
    _, rows_, c = runs("later-frozen", *flags, "--lm-nograd-split", "1", "--freeze-backbone-at", "2", **V2)
    assert [r["step"] for r in rows_ if "lm_nograd_rows" in r] == [1, 2] and c["step"] == 4


@parametrize("procs", [1, 2])
def test_a_run_asks_for_fa4(runs, procs):
    """No GPU: a warning that says why, and the run without the flag, bit for bit."""
    flags = (*BASE, "--val-every", "0")
    _, rows_, a = runs(f"fa4-off-{procs}", *flags, procs=procs, **V2)
    out, same, b = runs(f"fa4-on-{procs}", *flags, "--flash-attn-impl", "FA4", procs=procs, **V2)
    assert "WARNING --flash-attn-impl FA4: it needs an NVIDIA GPU; FlashAttention: PyTorch's bundled one" in out
    assert differs(a, b) == [] and [without(r) for r in rows_] == [without(r) for r in same]


@parametrize("flags,why", [(("--lm-nograd-split", "1", "--pack", "0"), "needs the packed LM"), (("--lm-nograd-split", "1", "--recipe", "v1"), "--lm-nograd-split"),
                           (("--flash-attn-impl", "FA5"), "invalid choice")])
def test_refused(flags, why, capsys):
    import train as T
    with pytest.raises(SystemExit):
        T.parse_args(["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--run-id", "x", *flags])
    assert why in capsys.readouterr().err


# ---------- 7. the mix cache ----------
KEY = """
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import mix_cache as M
a = argparse.Namespace(**json.loads(sys.argv[3]))
root = Path(sys.argv[2])
print(json.dumps([[M.fingerprint(s, a, root) for s in ("train", "val")], sum(len(list(M.STAGES.glob(p))) for p in M.CODE)]))
"""


def test_the_mix_cache_keeps_its_name(before):
    """mix_cache.fingerprint itself, run by the code before and by this one on the same data and settings: the same names. No file it hashes differs."""
    T2.smoke_data.make_v2_root(T2.DATA)
    got = []
    for stage in (before, HERE):
        p = subprocess.run([sys.executable, "-c", KEY, str(stage.parent / "06-v2-data"), str(T2.DATA / "datasets" / "v2"), json.dumps(dict(data_root=str(T2.DATA), seed=0, wrist=1))],
                           env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        got.append(json.loads(p.stdout))
    assert got[0] == got[1] and got[0][1] > 100
    FAR["mix cache"] = f"{got[0][1]} hashed files; {REF} {got[0][0]}, this code {got[1][0]}"
    sys.path.insert(0, str(REPO / "stages" / "06-v2-data"))
    import mix_cache
    names = {str(p.relative_to(REPO)) for pat in mix_cache.CODE for p in (REPO / "stages").glob(pat)}
    changed = subprocess.run(["git", "diff", "--name-only", REF], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    assert not names & set(changed) and "stages/02-base-vla/v2.py" in names


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
    else:
        sys.exit(pytest.main([__file__, "-q", "-s", "-p", "no:cacheprovider", *sys.argv[1:]]))
