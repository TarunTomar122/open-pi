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
"""Tests of --fuse-text-lm and --async-opt-sync (stages/02-base-vla/text_in.py, multigpu.LocalAdamW and train.py's loop; V2.md, section 6i) and of q_clamp in sim_server.py's
/info. Small random models and made-up data on the CPU; no GPU runs here.

  uv run tests/test_h100_fuse_async.py

"Before" is the code of $OPI_FUSE_REF (default REF), the last one without the two flags.
"""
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
import multigpu as MG  # noqa: E402
import test_h100_speed as TH  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_v2_upgrades as TU  # noqa: E402
import test_lm_nograd_split as TS  # noqa: E402
import test_v2 as T2  # noqa: E402
import text_in as TI  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402
from batches import collate, text_example  # noqa: E402
from test_h100_speed import wrapped  # noqa: E402, F401
from test_jepa_future import differs, enc, gen, runs, without  # noqa: E402, F401
from test_jepa_v2_upgrades import ALL, JEPA, V2, build, raws  # noqa: E402, F401
from test_lm_nograd_split import MIXES, S, TERMS, WEIGHT, batch, far, installed  # noqa: E402, F401

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_FUSE_REF", "59cdfc5")
NEW = {"fuse_text_lm", "async_opt_sync"}
LATER = {"offline_recap_frac", "offline_recap_drop", "offline_recap_min_eps", "grasp_event_weight", "grasp_event_horizon"}      # frontier.py's, which came after REF too
FAR = {}                                 # the largest differences that the tests below measured, printed at the end


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before"), "the last commit without --fuse-text-lm in OPI_FUSE_REF")


@fixture(autouse=True)
def clean():
    yield
    FL.COMPILED.clear()
    FL.VARLEN.clear()


@fixture(scope="module", autouse=True)
def report():
    yield
    for k, v in FAR.items():
        print(f"\n[parity] {k}: {v}", end="")


# ---------- one micro-batch of each kind ----------
TURNS = ([("Where is the cup? Give a box.", "[12, 30, 400, 500]"), ("Point to it.", "(206, 265)")], [("What is on the table?", "A red block and a yellow cup on a wooden table.")],
         [("How many blocks are there?", "Three."), ("Which one is nearest?", "The green one."), ("Is the drawer open?", "No, it is closed.")], [("Is it raining?", "No.")])
TEXT_WEIGHT = 0.4                        # train.V2_TEXT_WEIGHT


def words(raws, n=4, seed=0):
    """An image-text micro-batch of n samples of different lengths, on the CPU."""
    g, size, out = np.random.default_rng(seed), np.asarray(raws[0]["image"]).shape, []
    for i in range(n):
        x = text_example(T2.prompter(), TURNS[(i + seed) % len(TURNS)], 200, None)
        x.update(image=g.integers(0, 256, size, dtype=np.uint8), index=i, pad_id=T2.prompter().pad_id)
        out.append(x)
    return collate(out)


def one_step(m, tr, c, t, enc, fuse, split=False, two=True, sparse=False, fast=None, vit=True, bf16=False, train_vision=True, weight=TEXT_WEIGHT):
    """A robot micro-batch c and an image-text one t (both on the CPU) as train.py runs them: apart, or t's rows inside c's pass. Every number for the log; the gradients are in m.
    fast: --jepa-lm-queries 1 with --jepa-lm-fast fast, None: without the queries."""
    b = dict(c, **V.host_parts(c, sparse))
    b = dict(J.with_targets(b, enc, joint=True), jepa_open=torch.arange(len(c["ids"])) % 2 == 0)
    if fast is not None:
        hidden = torch.arange(len(c["ids"])) % 3 == 0
        b["jepa_lm"] = m.jepa_lm.ask(b, m.n_image, hidden, m.expert.fast, (c, hidden) if fast else None)
    if split:
        b["lm_split"] = LS.Split(c, vit, b.get("jepa_lm"), sparse, "cpu")
    t, n_text = dict(t, **V.host_parts(t, sparse)), float((t["text_tgt"] >= 0).sum())
    if fuse:
        b["text_in"] = TI.TextRows(t)
    asked, lm = {}, ("fast_sum", "reason_sum", "vit_sum")
    add = lambda o, ks: sum(WEIGHT[k] * o[k] for k in ks if k in o)

    def more():                          # train.py's lm_future and text_term
        x = 0.0
        if fast is not None:
            asked.update(J.lm_terms(b, 0.5))
            x = WEIGHT["jepa_lm_sum"] * asked["jepa_lm_sum"]
        if fuse:
            got = b["text_in"].take()
            asked.update(got)
            x = x + weight * got["text_sum"] / n_text
        return x
    back = dict(lm_back=lambda o: (add(o, lm) + more()).backward()) if two else {}
    with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        o = tr.robot_loss(b, gen(5), 0, train_vision=train_vision, vit=vit, vit_text=False, **back)
        loss = add(o, TERMS) + (0.0 if two else more())
    loss.backward()
    if not fuse:
        with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
            x = m.text_loss(t, train_vision=train_vision)
            loss = weight * x["text_sum"] / n_text
        loss.backward()
        asked.update(x)
    return V.numbers({**o, **asked}), b


def go(raws, enc, mix, fuse, compiled=False, ck=False, draws=1, n_text=4, **how):
    """one_step on a fresh model: (the log's numbers, the gradients, the batch)."""
    FL.COMPILED.clear()
    m = build(seed=0)
    m.flow_draws = draws
    if compiled:
        FL.attach_vision(m.vision)
        FL.turn_on_compile(vision=True)
    if ck:
        TH.recomputing(m, 1)
    m.lm.word_table.requires_grad_(False)
    o, b = one_step(m, W.Trainer(m, S, quality_start=99), batch(raws, MIXES[mix]), words(raws, n_text), enc, fuse, **how)
    return o, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, b


def note(name, parts, loss):
    FAR[name] = f"losses {loss:.1e}; gradients " + ", ".join(f"{k} {v:.1e}" for k, v in parts.items())


# ---------- 1. --fuse-text-lm: the same losses and gradients ----------
HOW = dict(TS.HOW, queries_in_the_list_one_pass=dict(varlen=True, sparse=True, fast=True, two=False), still_vision=dict(train_vision=False, fast=False))
EVERY = {"vision", "projector", "lm", "v2.value", "v2", "state_lm", "expert", "jepa"}


@parametrize("split", [False, True])
@parametrize("mix", ["some", "every", "none"])
@parametrize("how", list(HOW))
def test_same_numbers(raws, enc, mix, how, split):
    """Every loss and count of the log and the gradient of every weight (SigLIP, projector, LM, the action and the value expert, the V-JEPA heads) with the image-text rows in the robot rows'
    pass, against their own pass, in every way the step can run; alone and with --lm-nograd-split 1, on batches with some quiet rows, only quiet ones and none."""
    kw = dict(HOW[how])
    FL.VARLEN[:] = ["reference"] if kw.pop("varlen", False) else []
    a, b = go(raws, enc, mix, False, **kw), go(raws, enc, mix, True, split=split, **kw)
    parts, loss = far(a, b)
    note(f"{mix}, {how}{', with the split' if split else ''}", parts, loss)
    assert loss < 2e-6 and max(parts.values()) < 3e-5, (parts, loss)
    assert EVERY - ({"vision"} if how == "still_vision" else set()) <= parts.keys() and ("jepa_lm" in parts) == ("fast" in kw)
    assert a[0]["text_sum"] > 0 and a[0]["text_n"] == b[0]["text_n"] and a[0]["text_correct"] == b[0]["text_correct"]
    if mix == "every":                   # no robot row trains the LM: what it gets is the image-text rows' alone, and with the split too
        assert all(any(float(g.abs().max()) > 0 for k, g in x[1].items() if k.startswith(p)) for x in (a, b) for p in ("lm.", "projector."))


@parametrize("split", [False, True])
def test_bf16(raws, enc, split):
    """Under autocast, up to what bf16 rounds. A weight that autocast meets without a graph first would lose its gradient: every weight has one."""
    a, b = go(raws, enc, "some", False, bf16=True, fast=False), go(raws, enc, "some", True, split=split, bf16=True, fast=False)
    parts, loss = far(a, b)
    whole = lambda x: torch.cat([g.flatten().double() for g in x[1].values()])
    off = float((whole(a) - whole(b)).norm() / whole(a).norm())
    FAR[f"bf16{', with the split' if split else ''}"] = f"losses {loss:.1e}; the whole gradient {off:.1e}"
    assert loss < 2e-2 and off < 2e-2
    assert all(float(b[1][k].abs().max()) > 0 for k, g in a[1].items() if float(g.abs().max()) > 1e-6)


@parametrize("split", [False, True])
def test_compiled(raws, enc, split):
    """Compiled and recomputed as on a GPU, through PyTorch's own varlen entry point, the queries in the list too. Steps with and without image-text rows compile nothing new after the first few."""
    TH.cpu_kernels([])
    FL.VARLEN[:] = ["reference"]
    want = go(raws, enc, "some", False, sparse=True, fast=True)
    FL.VARLEN[:] = ["flash"]
    got = go(raws, enc, "some", True, split=split, sparse=True, fast=True, compiled=True, ck=True)
    parts, loss = far(want, got)
    note(f"some, compiled and recomputed{', with the split' if split else ''}", parts, loss)
    assert loss < 1e-5 and max(parts.values()) < 5e-5, (parts, loss)
    m = TH.recomputing(build(), 1)
    m.lm.word_table.requires_grad_(False)
    tr, stats, graphs = W.Trainer(m, S, quality_start=99), torch._dynamo.utils.counters["stats"], []
    names = MIXES["some"]
    for n in range(8):
        pick = np.random.default_rng(n).permutation(names).tolist() if n % 3 else names[:6]
        one_step(m, tr, batch(raws, pick), words(raws, 2 + n % 3, n), enc, n % 4 == 0 or n in (1, 6), split=split, sparse=True, fast=True)
        graphs.append(stats["unique_graphs"])
    assert graphs[3] == graphs[-1], graphs


def test_the_text_weight(raws, enc):
    """--text-weight scales the image-text rows' share and nothing else: the fused gradient at 1.0 less that at 0 is their own pass's, and at 0 it is the robot rows' alone."""
    a, b = (go(raws, enc, "some", True, split=True, fast=False, weight=w)[1] for w in (0.0, 1.0))
    m = build(seed=0)
    m.lm.word_table.requires_grad_(False)
    t = words(raws)
    x = m.text_loss(dict(t, **V.host_parts(t)))
    (x["text_sum"] / float((t["text_tgt"] >= 0).sum())).backward()
    own = {k: p.grad for k, p in m.named_parameters() if p.grad is not None}
    norm = lambda gs: float(torch.stack([g.double().pow(2).sum() for g in gs]).sum().sqrt())
    zero = {k: torch.zeros_like(g) for k, g in b.items()}
    assert norm([b[k] - a[k] - own.get(k, zero[k]) for k in b]) < 1e-5 * norm(own.values())
    assert all(torch.equal(a[k], b[k]) for k in b if k.startswith(("expert.", "v2.value.", "jepa.")))       # no expert or head sees them, whatever their weight


@parametrize("split", [False, True])
@parametrize("fast", [False, True])
def test_no_robot_row_reads_a_text_row(raws, enc, split, fast):
    """Other pictures and other words of the same lengths in the image-text rows: every robot number and every gradient of the experts and the V-JEPA heads is the same bit for bit.
    A gradient of the robot losses alone does not reach the image-text pictures or words."""
    FL.VARLEN[:] = ["reference"] if fast else []
    got = []
    for other in (False, True):
        m = build(seed=0)
        m.lm.word_table.requires_grad_(False)
        t = words(raws)
        if other:
            t = dict(t, image=t["image"].flip(1), ids=torch.where(t["kind"] == V.KIND_TEXT, t["ids"].flip(0).clamp(max=900), t["ids"]))
        o, _ = one_step(m, W.Trainer(m, S, quality_start=99), batch(raws, MIXES["some"]), t, enc, True, split=split, sparse=True, fast=fast)
        got.append((o, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None and k.startswith(("expert.", "v2.value.", "jepa.", "jepa_lm.", "vit_head."))}))
    (o, g), (p, h) = got
    assert o["text_sum"] != p["text_sum"] and {k: v for k, v in o.items() if not k.startswith("text")} == {k: v for k, v in p.items() if not k.startswith("text")}
    assert len(g) > 20 and all(torch.equal(g[k], h[k]) for k in g)


def test_a_wrong_pass_would_show(raws, enc, monkeypatch):
    """The comparison can fail: with the image-text rows' positions among the robot's last row (one sequence instead of two), or their pictures without a graph, the gradients differ."""
    base, Flat = go(raws, enc, "some", False), FL.Flat

    def joined(lengths, device=None, *a, **k):
        n = np.asarray(lengths).tolist()
        return Flat(n[:11] + [n[11] + n[12]] + n[13:], device, *a, **k) if len(n) == 16 else Flat(lengths, device, *a, **k)
    monkeypatch.setattr(FL, "Flat", joined)
    parts, loss = far(base, go(raws, enc, "some", True))
    assert max(parts["lm"], loss) > 1e-3, (parts, loss)
    monkeypatch.setattr(FL, "Flat", Flat)
    real = V.VLA.lm_inputs
    monkeypatch.setattr(V.VLA, "lm_inputs", lambda self, b, tv=True, img=None: real(self, b, tv, img if img is None else img.detach()))
    parts, _ = far(base, go(raws, enc, "some", True))
    assert parts["vision"] > 1e-3 and parts["projector"] > 1e-3 and parts["lm"] < 3e-5, parts


def test_one_pass_through_each(raws, enc):
    """What it saves: SigLIP and every LM layer are called once in the graph, with both kinds of rows, where they were called twice; and the quiet rows' own calls hold no image-text row."""
    seen = {}
    for name, fuse, split in (("apart", False, False), ("fused", True, False), ("both", True, True)):
        m = build()
        m.lm.word_table.requires_grad_(False)
        tokens, pics, real, eye = [], [], FL.lm_layer, m.vision_features
        FL.lm_layer = lambda x, *a, **k: (tokens.append((len(x), torch.is_grad_enabled())), real(x, *a, **k))[1]
        m.vision_features = lambda x, t=True: (pics.append(len(x)), eye(x, t))[1]
        try:
            c, t = batch(raws, MIXES["some"]), words(raws)
            _, b = one_step(m, W.Trainer(m, S, quality_start=99), c, t, enc, fuse, split=split)
        finally:
            FL.lm_layer = real
        seen[name] = tokens, pics
    n, text, views, layers = c["attn"].sum(1).numpy(), int(t["attn"].sum()), 1 + c["wrist_count"].numpy(), 3
    robot = int(n.sum())
    assert seen["apart"] == ([(robot, True)] * layers + [(text, True)] * layers, [int(views.sum()), 4])
    assert seen["fused"] == ([(robot + text, True)] * layers, [int(views.sum()) + 4])
    s = b["lm_split"]
    assert sorted(seen["both"][0]) == sorted([(int(n[s.loss].sum()) + text, True)] * layers + [(int(n[s.quiet].sum()), False)] * layers)
    assert seen["both"][1] == [int(views[s.loss].sum()) + 4]


def test_no_wrist_pictures_and_a_quiet_last_row(raws, enc):
    """A robot batch without a wrist view, and one whose last sample is quiet (its views are out of the graph, the image-text pictures behind them are not)."""
    assert MIXES["some"][-1] == "wrong"
    names = ["full0", "full1", "value_only", "wrong"]
    exs = [W.v2_example(T2.prompter(), TS.rows(raws)[n], dict(S, wrist=0), None) for n in names]
    for i, x in enumerate(exs):
        x.update(neg_pick=i % 2 == 0, neg_seed=100 + i)
    c, got = W.collate(exs), []
    assert "wrist_images" not in c or len(c["wrist_images"]) == 0
    for fuse, split in ((False, False), (True, False), (True, True)):
        m = build(seed=0)
        m.v2.s = dict(m.v2.s, wrist=0)
        m.lm.word_table.requires_grad_(False)
        o, b = one_step(m, W.Trainer(m, dict(S, wrist=0), quality_start=99), c, words(raws, 3), enc, fuse, split=split)
        got.append((o, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, b))
    for x in got[1:]:
        parts, loss = far(got[0], x)
        assert loss < 2e-6 and max(parts.values()) < 3e-5, (parts, loss)


def test_it_says_what_is_missing(raws, enc):
    t = words(raws)
    x = TI.TextRows(dict(t, **V.host_parts(t)))
    m, c = build(), batch(raws, MIXES["one"])
    e = torch.zeros(4, c["ids"].shape[1], m.lm.width)
    with pytest.raises(RuntimeError, match="have not been through SigLIP"):
        m.lm(e, c["attn"], c["pos"], capture=True, lengths=c["attn"].sum(1).tolist(), reads=(None, None, None, None, x))
    with pytest.raises(RuntimeError, match="needs the packed LM"):
        m.lm(e, c["attn"], c["pos"], capture=True, reads=(None, None, None, None, x))
    with pytest.raises(RuntimeError, match="the LM has not run"):
        x.take()


# ---------- 2. --async-opt-sync: the optimiser ----------
ONE = MG.Dist()                          # this process alone


def weights(seed=0):
    g = gen(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g)) for s in ((7, 5), (3,), (1,), (4, 2, 3))]


def feed(ps, k, scale=1.0):
    for i, p in enumerate(ps):
        p.grad = torch.randn(p.shape, generator=gen(100 * k + i)) * scale * 10.0 ** (i - 2)


def state(opt, ps):
    return [t.clone() for p in ps for t in (p.detach(), *(opt.state[p][k] for k in ("step", "exp_avg", "exp_avg_sq") if k in opt.state[p]))]


same = lambda x, y: len(x) == len(y) and all(torch.equal(a, b) for a, b in zip(x, y))


@parametrize("kernel", [dict(fused=True), dict(foreach=True), dict(foreach=False)])
def test_local_adamw_is_adamw(kernel):
    """torch's own AdamW step for step, bit for bit, weights, moments and step counts, with two groups, a rate that changes, a weight without a gradient and a weight decay; no flag, one at 0."""
    runs = []
    for make, flag in ((torch.optim.AdamW, None), (MG.LocalAdamW, None), (MG.LocalAdamW, 0.0)):
        ps = weights()
        opt = make([dict(params=ps[:2], weight_decay=0.01), dict(params=ps[2:], weight_decay=0.0)], lr=1e-3, betas=(0.9, 0.95), **kernel)
        for k in range(6):
            feed(ps, k)
            if k == 2:
                ps[1].grad = None
            opt.param_groups[0]["lr"] = 1e-3 * (k + 1)
            opt.step() if flag is None else opt.step(torch.tensor(flag))
        runs.append(state(opt, ps))
    assert same(runs[0], runs[1]) and same(runs[0], runs[2]) and len(runs[0]) == 16


@parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@parametrize("kernel", [dict(fused=True), dict(foreach=True)])
def test_a_bad_step_changes_nothing(kernel, bad):
    """A NaN or an infinite number in one gradient, through not_finite and the clip as in training: no weight, moment or step count moves, in the fused kernel and in the fallback; the next
    good step is the one the run would have made without the bad one. The same with a bad very first step."""
    ends = []
    for at in (None, 0, 3):
        ps, k = weights(), 0
        opt = MG.LocalAdamW(ps, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.01, **kernel)
        for s in range(6 if at is None else 7):
            if s == at:
                feed(ps, 50)
                ps[0].grad.view(-1)[3] = bad
                was = state(opt, ps)
            else:
                feed(ps, k)
                k += 1
            norm = torch.nn.utils.clip_grad_norm_(ps, 1.0)
            found = MG.not_finite(norm, ONE)
            assert found.dtype == torch.float32 and found.item() == float(s == at)
            opt.step(found)
            if s == at:
                now = state(opt, ps)
                assert same(was, now) if at else all(torch.equal(p, q) for p, q in zip(weights(), ps)) and all(float(opt.state[p][x].abs().max()) == 0 for p in ps for x in opt.state[p])
        ends.append(state(opt, ps))
    assert same(ends[0], ends[1]) and same(ends[0], ends[2])


def test_without_the_flag_a_nan_would_spread():
    """The control: the same bad gradient without `found` reaches every weight through the clip."""
    ps = weights()
    opt = MG.LocalAdamW(ps, lr=1e-2, fused=True)
    feed(ps, 0)
    ps[0].grad.view(-1)[3] = float("nan")
    torch.nn.utils.clip_grad_norm_(ps, 1.0)
    opt.step()
    assert all(bool(torch.isnan(p).all()) for p in ps)


def test_reading():
    """vla.Reading is vla.numbers in two halves: the same numbers, and those of the moment it was made, whatever happens to the tensors after it. It keeps no graph."""
    x = torch.randn(3, requires_grad=True)
    mine = lambda: dict(a=x.sum() * 2, v=x * 1.0, n=3.0, big=torch.tensor(2**40 + 1), late=V.Later(torch.arange(6.0).view(2, 3), lambda t: dict(late_sum=float(t.sum()), late_n=t.shape[1])))
    want, r = V.numbers(mine()), V.Reading(mine(), send=True)
    assert "grad_fn" not in repr(r.__dict__)
    with torch.no_grad():
        x.zero_()
    assert r.get() == want == r.get() and want["big"] == 2**40 + 1 and want["late_n"] == 3 and "late" not in want and isinstance(want["v"], list)
    assert V.Reading(dict(n=1.0), send=True).get() == dict(n=1.0)


# ---------- 3. several GPUs ----------
CASES = dict(mixed=TS.CASES["mixed"], first_all_quiet=TS.CASES["first_all_quiet"], none_quiet=TS.CASES["none_quiet"])
WAYS = [("fp32", dict(sparse=True, fast=True)), ("fp32", dict(fast=False)), ("fp32", dict(two=False)), ("fp32", dict(ahead=True, sparse=True, fast=True)), ("bf16", dict(sparse=True, fast=True))]


def plain_norm(real, x, size, w, b, eps):
    """torch's layer norm with its scale and shift written out. The CPU's bf16 kernel adds up the gradient of the shift token by token in bf16, where a long sum stops growing
    (test_the_cpus_layer_norm_in_bf16), so more pictures in a call would look like an error of the flag; written out, the sum is torch.sum's, with a float32 total."""
    y = real(x, size, None, None, eps)
    y = y if w is None else y * w
    return y if b is None else y + b


def test_the_cpus_layer_norm_in_bf16():
    """Why fuse_worker writes the layer norm out in bf16: the CPU kernel's shift gradient drifts with the number of tokens in a call, plain_norm's does not."""
    import torch.nn.functional as F
    off = {}
    for n in (4, 256):
        x, dy = (torch.randn(n * 196, 64, generator=gen(k)) for k in (0, 1))
        x, dy = x.bfloat16(), (dy * 0.1 + 0.02).bfloat16()
        for name, f in (("kernel", F.layer_norm), ("written out", lambda *a: plain_norm(F.layer_norm, *a, 1e-5))):
            w, b = torch.ones(64, dtype=torch.bfloat16, requires_grad=True), torch.zeros(64, dtype=torch.bfloat16, requires_grad=True)
            f(x, (64,), w, b).backward(dy)
            off[name, n] = float((b.grad - dy.double().sum(0)).norm() / dy.double().sum(0).norm())
    FAR["the CPU's bf16 layer norm, its shift's gradient off by"] = {f"{k}, {n} pictures": f"{x:.1e}" for (k, n), x in off.items()}
    assert off["kernel", 256] > 0.05 and max(off["written out", n] for n in (4, 256)) < 5e-3, off


def fuse_worker(path):
    """Under torch.distributed.run with 2 processes: a robot and an image-text micro-batch of each process, sharded with FSDP2 as train.py does it: apart, in one pass, and in one pass with
    --lm-nograd-split 1. FSDP2's gathers and reductions are written down."""
    dist = MG.Dist().start("cpu", 3)             # a process that waits for ever fails the test in 3 minutes
    LS.install()
    raws, out = torch.load(path, weights_only=False), {}
    enc, ref, ends, exact = J.JepaEncoder(J.DEFAULT_MODEL, 64, "cpu", tiny=True), build(), [], {}
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as P
    for name in ("foreach_all_gather", "foreach_reduce"):
        def counted(*a, _f=getattr(P, name), _n=name, **k):
            ends.append((_n, a[0][0]._param_fqn))
            return _f(*a, **k)
        setattr(P, name, counted)
    norm = lambda gs: float(torch.stack([g.double().pow(2).sum() for g in gs]).sum().sqrt())
    norm_of = torch.nn.functional.layer_norm
    for precision, how in WAYS:
        how = dict(how)
        if precision == "bf16":      # see plain_norm
            torch.nn.functional.layer_norm = lambda x, size, w=None, b=None, eps=1e-5: plain_norm(norm_of, x, size, w, b, eps)
        ahead, FL.VARLEN[:] = how.pop("ahead", False), ["reference"] if how.get("fast") else []
        for case, names in CASES.items():
            got, c, t = {}, batch(raws, names[dist.rank]), words(raws, 3 + dist.rank, dist.rank)
            for way, fuse, split in (("apart", False, False), ("fused", True, False), ("both", True, True)):
                m = V.build(T2.LM, "2b", weights="random", tiny=True, seed=0, empty=True, v2=TJ.S, jepa=dict(tokens=TU.ROWS, dim=J.TINY_DIM, look=True, joint=True, lm=dict(layer=2)))
                tr = W.Trainer(m, S, quality_start=99, gather=dist.gather)
                sh = MG.Shards(m, None, tr.ema, dist, precision, False, prefetch=ahead)
                sh.load_full(m, ref.state_dict() if dist.main else None)
                MG.copy_module(tr.ema.value, m.v2.value)
                TH.recomputing(m, 1)
                m.lm.word_table.requires_grad_(False)
                ends.clear()
                o, _ = one_step(m, tr, c, t, enc, fuse, split=split, bf16=precision == "bf16", **how)
                sent = list(ends)
                opt = MG.optimizer({"all": [q for q in m.parameters() if q.requires_grad]})
                for g in opt.param_groups:
                    g["lr"] = 1.0
                sh.finish_grads(opt)
                grads = sh.full({k: q.grad for k, q in m.named_parameters() if q.grad is not None})
                sh.reshard()
                keys = [k for k in (*TERMS, "jepa_lm_sum", "text_sum", "text_n", "text_correct") if k in o]
                got[way] = dict(zip(keys, dist.sum([float(o[k]) for k in keys]))), grads, dist.gather(sent)
            if dist.main:
                if precision == "fp32" and how == dict(sparse=True, fast=True) and not ahead:
                    exact[case] = got["apart"][1]
                for way in ("fused", "both"):
                    (la, ga, ea), (lb, gb, eb) = got["apart"], got[way]
                    parts, loss = far((la, ga, None), (lb, gb, None))
                    calls = lambda e, what, k: sum(w == what and x.startswith(k) for w, x in e)          # FSDP2 names a weight from its unit's part on
                    out[f"{precision}, {', '.join(k if v is True else f'{k} {v}' for k, v in dict(how, ahead=ahead).items() if v or k == 'two' or k == 'fast')}, {way}: {case}"] = dict(
                        off_exact=None if precision == "fp32" else {k: [norm([exact[case][x] - g[x] for x in ga if x.startswith(k + ".")]) / norm([exact[case][x] for x in ga if x.startswith(k + ".")])
                                                                       for g in (ga, gb)] for k in ("vision", "projector", "lm")},
                        parts=parts, loss=loss, whole=norm([ga[k] - gb[k] for k in ga]) / norm(ga.values()), ranks_agree=all(e[0] == e[1] for e in (ea, eb)),
                        **{what[8:]: {name: (calls(ea[0], what, k), calls(eb[0], what, k)) for name, k in dict(vision="vision_model.", lm=("layers.", "norm."), experts="action_in.").items()} for what in ("foreach_all_gather", "foreach_reduce")})
    if dist.main:
        print(json.dumps(out), flush=True)
    dist.close()


def two(worker, *args):
    """What `worker` prints on two processes, a JSON line."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "localhost", "--nproc_per_node=2", str(Path(__file__)), "--worker", worker, *map(str, args)]
    p = subprocess.run(cmd, cwd=REPO, env=T2.ENV, capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
    return json.loads([line for line in p.stdout.splitlines() if line.startswith("{")][-1])


def test_two_processes(raws, tmp_path):
    """FSDP2 on two processes: every loss and every gradient, summed over them, is that of the two passes; both processes make the same calls; the LM's and SigLIP's units are gathered and
    their gradients sent half as often, the experts' as before. Also where one process has quiet rows alone."""
    torch.save(raws, tmp_path / "raws.pt")
    res = two("fuse_worker", tmp_path / "raws.pt")
    assert len(res) == 2 * len(WAYS) * len(CASES)
    for name, r in res.items():
        note(f"2 processes, {name}", r["parts"], r["loss"])
        assert r["ranks_agree"], (name, r)
        assert (r["loss"], r["whole"], max(r["parts"].values())) < ((2e-6, 2e-6, 3e-5) if name.startswith("fp32") else (3e-2, 5e-2, 1.0)), (name, r)
        if name.startswith("fp32"):
            assert r["whole"] < 2e-6 and max(r["parts"].values()) < 3e-5, (name, r)
        else:                            # bf16 rounds one pass as it rounds two: neither is further from the float32 gradient than the other
            FAR[f"2 processes, {name}, off the float32 gradient, apart and fused"] = {k: [f"{x:.1e}" for x in v] for k, v in r["off_exact"].items()}
            assert all(b < 1.25 * a + 1e-4 for a, b in r["off_exact"].values()), (name, r["off_exact"])
        for part in ("vision", "lm"):
            a, b = r["reduce"][part]
            assert a == 2 * b > 0, (name, part, r["reduce"])
            assert r["all_gather"][part][1] < r["all_gather"][part][0], (name, part, r["all_gather"])
        assert all(r[k]["experts"][0] == r[k]["experts"][1] > 0 for k in ("reduce", "all_gather")), (name, r)
    one = next(r for n, r in res.items() if n.endswith("fused: mixed"))
    FAR["2 processes, FSDP2's calls apart and fused"] = {k: one[k] for k in ("all_gather", "reduce")}


def adam_worker():
    """Under torch.distributed.run with 2 processes: LocalAdamW over FSDP2's shards against --fused-adamw's and the foreach optimiser; a gradient that is bad on one process, on the other and on both."""
    from torch.distributed.fsdp import fully_shard
    dist = MG.Dist().start("cpu", 3)
    full = V.build(T2.LM, "2b", weights="random", tiny=True, seed=0).state_dict()

    def make(**how):
        m = V.build(T2.LM, "2b", weights="random", tiny=True, seed=0, empty=True)
        sh = MG.Shards(m, None, None, dist, "fp32")
        sh.load_full(m, full if dist.main else None)
        m.lm.word_table.requires_grad_(False)
        small = torch.nn.Linear(3, 1)            # one row over two processes: nothing of it on the second
        torch.nn.init.ones_(small.weight), torch.nn.init.zeros_(small.bias)
        fully_shard(small, mesh=sh.mesh)
        ps = [p for p in m.parameters() if p is not m.lm.word_table] + list(small.parameters())
        opt = MG.optimizer({"all": ps}, {id(p) for p in ps if p.dim() > 1}, 0.01, **how)
        for g in opt.param_groups:
            g["lr"] = 1e-3
        return m, sh, small, ps, opt

    def grads(ps, s, bad=()):
        for k, p in enumerate(ps):
            x = V.local(p)
            g = torch.randn(x.shape, generator=gen(1000 * s + k + 500 * dist.rank * MG.is_sharded(p))) * 10.0 ** (k % 5 - 3)
            if k == 0 and dist.rank in bad:      # a sharded weight: the other process does not see it
                g.view(-1)[0] = float("nan") if dist.rank else float("inf")
            p.grad = type(p.data).from_local(g, p.device_mesh, p.placements, run_check=False, shape=p.shape, stride=p.stride()) if MG.is_sharded(p) else g
        assert MG.is_sharded(ps[0])

    snap = lambda ps, opt: [V.local(t).clone() for p in ps for t in (p.detach(), *(opt.state[p][k] for k in ("step", "exp_avg", "exp_avg_sq") if opt.state[p]))]
    ends, out = {}, {}
    plan = [(s, ()) for s in range(3)] + [(90, (0,)), (91, (1,)), (92, (0, 1))] + [(s, ()) for s in range(3, 6)]
    for name, how in dict(foreach={}, fused=dict(fused=True), local=dict(local=True), skipping=dict(local=True)).items():
        m, sh, small, ps, opt = make(**how)
        assert isinstance(opt, MG.LocalAdamW) == ("local" in how) and all(bool(g["fused"]) == bool(how) for g in opt.param_groups)
        for s, bad in plan if name == "skipping" else [x for x in plan if not x[1]]:
            grads(ps, s, bad)
            norm = sh.clip(ps, set(), 1.0, "joint")[0]
            if "local" in how:
                found, was = MG.not_finite(norm, dist), snap(ps, opt)
                assert found.item() == float(bool(bad)), (found, bad)
                opt.step(found)
                assert not bad or same(was, snap(ps, opt)), "a bad step moved something"
            else:
                opt.step()
        ends[name] = snap(ps, opt)
        opt.zero_grad(set_to_none=True)
        out[f"{name}_dtensors"] = all(MG.is_sharded(opt.state[p]["exp_avg"]) == MG.is_sharded(p) for p in ps)       # the checkpoint's layout
    # bad on one process alone, after the norm's own sum: the flag still agrees (a value only this process sees)
    alone = MG.not_finite(torch.tensor(float("nan") if dist.rank else 1.0), dist).item()
    out.update(local_is_fused=same(ends["local"], ends["fused"]), skipping_is_fused=same(ends["skipping"], ends["fused"]), alone=alone, numbers=len(ends["local"]),
               foreach=max(float((a - b).abs().max()) for a, b in zip(ends["local"], ends["foreach"]) if a.numel()))
    every = dist.gather(out)
    if dist.main:
        print(json.dumps({k: (max if k == "foreach" else min)(e[k] for e in every) for k in out}), flush=True)
    dist.close()


def test_local_adamw_over_shards():
    """FSDP2 on two processes, an empty shard among them: weights, moments and step counts of --fused-adamw bit for bit, also with three bad steps in between (on the first process, the second
    and both), which leave everything as it is on both; the foreach update up to rounding."""
    r = two("adam_worker")
    assert r["local_is_fused"] and r["skipping_is_fused"] and r["alone"] == 1.0 and r["numbers"] > 100 and r["foreach"] < 2e-6, r
    assert all(v for k, v in r.items() if k.endswith("_dtensors")), r
    FAR["2 processes, AdamW"] = f"{r['numbers']} tensors: 0 off --fused-adamw, also with 3 bad steps in between; {r['foreach']:.1e} off the foreach update"


# ---------- 4. whole runs ----------
BASE = (*TS.BASE, "--batch", "16", "--micro-batch", "8", "--text-ratio", "0.5")          # an image-text batch on every second step
FAST = (*ALL, "--two-backward", "1", "--sparse-last-lm", "1", "--varlen-lm", "1", "--jepa-lm-fast", "1", "--device-prefetch", "1")
SHARDED = ("--keep-gathered", "1", "--prefetch-fsdp", "1", "--balance-ranks", "1")
steps = lambda rows: [r for r in rows if "flow" in r.get("loss", {})]
moved = lambda a, b: max(abs(p["loss"][k] - q["loss"][k]) / max(1, abs(p["loss"][k])) for p, q in zip(steps(a), steps(b), strict=True) for k in p["loss"])
SPY = """
import json, os, runpy, sys, traceback
from pathlib import Path
import torch
sys.path.insert(0, os.path.dirname(sys.argv[1]))
if os.environ.get("OPI_T_FUSED"):            # one process on the CPU: torch's fused kernel, as a run on one GPU has it
    init = torch.optim.AdamW.__init__
    torch.optim.AdamW.__init__ = lambda self, ps, **k: init(self, ps, **{"fused": True, **k})
events = []
def note(name):
    f = getattr(torch.Tensor, name)
    def spied(self, *a, **k):
        if torch.compiler.is_compiling():
            return f(self, *a, **k)
        s = sys._getframe(1)
        while s and "stages" not in s.f_code.co_filename:
            s = s.f_back
        events.append(("read", s.f_code.co_name if s else "?"))
        return f(self, *a, **k)
    setattr(torch.Tensor, name, spied)
for name in ("item", "tolist", "cpu", "numpy", "__bool__", "__float__", "__int__", "__index__"):
    note(name)
back = torch.Tensor.backward
def backward(self, *a, **k):
    x = back(self, *a, **k)
    events.append(("backward", ""))
    return x
torch.Tensor.backward = backward
step = torch.optim.AdamW.step
def stepped(self, *a, **k):
    events.append(("step", ""))
    return step(self, *a, **k)
torch.optim.AdamW.step = stepped
import multigpu as MG
if hasattr(MG, "LocalAdamW"):
    own = MG.LocalAdamW.step
    def local(self, *a, **k):
        events.append(("step", ""))
        return own(self, *a, **k)
    MG.LocalAdamW.step = local
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    if os.environ.get("RANK", "0") == "0":
        open(os.environ["OPI_T_SPY"], "w").write(json.dumps(events))
"""


@fixture
def spied(runs, tmp_path, monkeypatch):
    """runs through SPY: what reads a tensor's numbers between the step's last backward pass and the optimiser, by the function that asks."""
    (tmp_path / "spy.py").write_text(SPY)
    monkeypatch.setenv("OPI_T_SPY", str(tmp_path / "events.json"))
    plain = subprocess.run

    def run(cmd, *a, **k):
        at = next((i for i, x in enumerate(cmd) if str(x).endswith("train.py")), None)
        if at is not None:
            cmd = [*cmd[:at], str(tmp_path / "spy.py"), *cmd[at:]]
            k["env"] = {**k["env"], **{x: v for x, v in os.environ.items() if x.startswith("OPI_T")}}
        return plain(cmd, *a, **k)
    monkeypatch.setattr(subprocess, "run", run)

    def go(*a, **k):
        x = runs(*a, **k)
        events, waits, since = json.loads((tmp_path / "events.json").read_text()), [], None
        for what, who in events:
            if what == "backward":
                since = []
            elif what == "step":
                waits.append(since)
                since = None
            elif since is not None:
                since.append(who)
        return (*x, waits)
    return go


def test_off_is_before(runs, before, tmp_path):
    """Without the flags, on one process and on two, with image-text batches on every second step and a step without a finite gradient: every log line, validation number, weight, optimiser
    state, average and random stream of the code before them, bit for bit; the launch's other flags on."""
    for procs in (1, 2):
        flags = (*BASE, *FAST[:-4], "--lm-nograd-split", "1", *(SHARDED if procs > 1 else ()))
        with pytest.MonkeyPatch.context() as p:
            p.setitem(T2.ENV, "OPI_TEST_BAD_STEPS", "3")
            _, was, old = runs(f"was-{procs}", *flags, old=before, procs=procs, **V2)
            out, now, new = runs(f"now-{procs}", *flags, procs=procs, **V2)
        assert [without(r) for r in was] == [without(r) for r in now] and differs(old, new) == [] and len(new["model"]) > 100
        assert "the step is left out" in out and sum("text" in r["loss"] for r in steps(now)) >= 1 and "--async-opt-sync" not in out and "--fuse-text-lm" not in out
        assert NEW | LATER == set(new["args"]) - set(old["args"]) and not any(new["args"][k] for k in NEW)
        FAR[f"off against {REF}, {procs} process(es)"] = f"{len(new['model'])} tensors and {len(now)} log lines the same bit for bit"


@parametrize("procs", [1, 2])
@parametrize("split", ["0", "1"])
def test_a_run_fused(wrapped, monkeypatch, tmp_path, procs, split):
    """train.py --fuse-text-lm 1 with the launch's flags, alone and with the split: the losses and weights of the run without it up to rounding; a step without an image-text batch (the first)
    the same bit for bit. On two processes fewer gathers in the steps that have one, but with --keep-gathered 1 (here beside the split), which holds the weights for the second pass anyway."""
    monkeypatch.setenv("OPI_T_REFERENCE", "1")
    kept = split == "1"
    flags = (*BASE, *FAST, "--lm-nograd-split", split, *((SHARDED if kept else SHARDED[2:]) if procs > 1 else ()))
    gathers = []
    for on in ("0", "1"):
        monkeypatch.setenv("OPI_T_GATHERS", str(tmp_path / f"gathers-{on}"))
        out, rows, end = wrapped(f"fuse-{on}-{split}-{procs}", *flags, "--fuse-text-lm", on, procs=procs, **V2)
        gathers.append(json.loads((tmp_path / f"gathers-{on}").read_text()))
        if on == "0":
            a, was = end, rows
    assert "image-text rows run in the robot rows' calls to SigLIP and the LM (--fuse-text-lm)" in out
    x, y = steps(was), steps(rows)
    assert len(x) == len(y) == 4 and [("text" in r["loss"]) for r in y] == [False, True, False, True] and all(p["loss"].keys() == q["loss"].keys() for p, q in zip(x, y))
    assert without(x[0]) == without(y[0])
    d = moved(was, rows)
    FAR[f"a fused run, split {split}, {procs} process(es)"] = f"losses {d:.1e}, weights {TH.trained(a, end):.1e} after 4 steps"
    assert d < 2e-4 and TH.trained(a, end) < 3e-5
    if procs > 1:
        assert len(gathers[1]) == len(gathers[0]) if kept else len(gathers[1]) < len(gathers[0]), (len(gathers[0]), len(gathers[1]))
        FAR[f"a fused run, split {split}, 2 processes, gathers{', --keep-gathered 1' if kept else ''}"] = f"{len(gathers[0])} -> {len(gathers[1])} in 4 steps and 2 validations"


def test_a_run_with_more_text_than_robot_batches(runs):
    """Image-text micro-batches smaller than the robot's: what does not find a robot micro-batch runs alone as before. And fewer of them than robot micro-batches."""
    flags = (*TS.BASE, *ALL, "--batch", "16", "--micro-batch", "8", "--two-backward", "1", "--val-every", "0")
    for name, more in (("more", ("--text-micro-batch", "4", "--text-ratio", "0.5")), ("fewer", ("--text-batch", "8", "--text-micro-batch", "8", "--text-ratio", "0.5"))):
        _, a, x = runs(f"{name}-off", *flags, *more, **V2)
        _, b, y = runs(f"{name}-on", *flags, *more, "--fuse-text-lm", "1", "--lm-nograd-split", "1", **V2)
        assert any("text" in r["loss"] for r in steps(b)) and moved(a, b) < 2e-4 and TH.trained(x, y) < 3e-5, name


@parametrize("procs", [1, 2])
@parametrize("fuse", ["0", "1"])
def test_a_run_with_late_reads(spied, monkeypatch, procs, fuse):
    """train.py --async-opt-sync 1, a bad step among the four, against the same kernel without it (--fused-adamw; on one process torch's fused AdamW, as on one GPU): every log line, weight,
    moment, average and random stream bit for bit, the bad step left out with the same words. Between the last backward pass and the optimiser nothing reads a tensor but the sums of plain CPU
    numbers over the processes."""
    monkeypatch.setenv("OPI_T_FUSED", "1")
    monkeypatch.setitem(T2.ENV, "OPI_TEST_BAD_STEPS", "3")
    flags = (*BASE, *FAST[:-4], "--fuse-text-lm", fuse, *((*SHARDED, "--fused-adamw") if procs > 1 else ()))
    out, rows, a, waits = spied(f"late-0-{fuse}-{procs}", *flags, procs=procs, **V2)
    said, late, b, none = spied(f"late-1-{fuse}-{procs}", *flags, "--async-opt-sync", "1", procs=procs, **V2)
    assert "its fused kernel leaves out a step without a finite gradient (--async-opt-sync)" in said and "WARNING but" not in said
    left = [[x for x in o.splitlines() if "the step is left out" in x] for o in (out, said)]
    assert len(left[0]) == 1 and left[0] == left[1] and "step 3" in left[0][0]
    assert [without(r) for r in rows] == [without(r) for r in late] and differs(a, b) == []
    assert all(torch.isfinite(v).all() for v in b["model"].values() if v.is_floating_point())
    assert len(waits) == 3 and all({"get"} <= set(w) for w in waits)               # the control: without the flag the losses are read there (vla.Reading.get)
    assert len(none) == 4 and all(set(w) <= {"_reduce"} for w in none), [sorted(set(w)) for w in none]
    FAR[f"late reads, fuse {fuse}, {procs} process(es)"] = f"{len(b['model'])} tensors and {len(late)} log lines the same bit for bit; reads before the optimiser {sum(map(len, waits)) / 3:.0f} -> {sum(map(len, none)) / 4:.0f} a step"


def test_too_many_bad_steps_stop_the_run(runs, monkeypatch):
    """--max-bad-steps counts them as before."""
    monkeypatch.setitem(T2.ENV, "OPI_TEST_BAD_STEPS", "2,3")
    said = runs("bad-run", *BASE, *ALL, "--async-opt-sync", "1", "--max-bad-steps", "2", "--val-every", "0", fail=True, **V2)
    assert "2 steps in a row without a finite gradient" in said


def test_a_run_against_the_default_kernel(runs):
    """On two processes without --fused-adamw the default is the foreach kernel: --async-opt-sync 1 is that up to rounding, both flags and the split on.
    Without --balance-ranks, under which the split's prices deal the same draws to other processes, and so to other noise (V2.md, section 6h)."""
    flags = (*BASE, *FAST[:-4], *SHARDED[:4], "--val-every", "0")
    _, a, x = runs("default-0", *flags, procs=2, **V2)
    _, b, y = runs("default-1", *flags, "--async-opt-sync", "1", "--fuse-text-lm", "1", "--lm-nograd-split", "1", procs=2, **V2)
    FAR["all three flags against none, 2 processes"] = f"losses {moved(a, b):.1e}, weights {TH.trained(x, y):.1e} after 4 steps"
    assert moved(a, b) < 2e-4 and TH.trained(x, y) < 3e-5


def test_they_come_and_go(runs):
    """At a resume without --allow-resume-changes, both ways, with the optimiser's state kept; and the image-text rows stop with the backbone (--freeze-backbone-at)."""
    flags, on = (*BASE, *ALL, "--two-backward", "1", "--val-every", "0"), ("--fuse-text-lm", "1", "--async-opt-sync", "1")
    _, a, whole = runs("stay", *flags, **V2)
    for name, x, y in (("taken-up", (), on), ("dropped", on, ())):
        runs(f"{name}-half", *flags, *x, "--stop-at", "2", **V2)
        out, b, end = runs(name, *flags, *y, copy=f"{name}-half", **V2)
        assert "resumed from step 2" in out and end["step"] == 4 and TH.trained(whole, end) < 3e-5
    _, b, end = runs("frozen", *flags, *on, "--lm-nograd-split", "1", "--freeze-backbone-at", "2", **V2)
    assert end["step"] == 4 and [("text" in r["loss"]) for r in steps(b)] == [False, True, False, False]


@parametrize("bad", ["", "2"])
def test_stage_2a(runs, monkeypatch, tmp_path, bad):
    """--async-opt-sync 1 in stage 2a, whose every step is an image-text batch alone, on one process: the run without it up to the fused kernel's rounding, with a bad step and without."""
    monkeypatch.setitem(T2.ENV, "OPI_TEST_BAD_STEPS", bad)
    flags = ("--stage", "2a", "--steps", "4", "--val-every", "2")
    _, a, x = runs(f"2a-0{bad}", *flags)
    out, b, y = runs(f"2a-1{bad}", *flags, "--async-opt-sync", "1")
    assert "(--async-opt-sync)" in out and ("the step is left out" in out) == bool(bad)
    assert any("text" in r.get("loss", {}) for r in b) and max(abs(p["loss"]["text"] - q["loss"]["text"]) for p, q in zip(a, b, strict=True) if "loss" in p) < 2e-4 and TH.trained(x, y) < 3e-5


@parametrize("flags,why", [(("--fuse-text-lm", "1", "--pack", "0"), "--fuse-text-lm needs the packed LM"), (("--fuse-text-lm", "1", "--recipe", "v1"), "--fuse-text-lm"),
                           (("--fuse-text-lm", "2"), "invalid choice"), (("--async-opt-sync", "2"), "invalid choice")])
def test_refused(flags, why, capsys):
    import train as T
    with pytest.raises(SystemExit):
        T.parse_args(["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--run-id", "x", *flags])
    assert why in capsys.readouterr().err
    a = T.parse_args(["--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--run-id", "x"])
    assert a.fuse_text_lm == a.async_opt_sync == 0


# ---------- 5. /info, the mix cache ----------
def test_info_says_q_clamp(tmp_path):
    """GET /info has q_clamp: true beside every field it had; the server's own record of the checkpoint has not changed."""
    import threading
    import urllib.request
    import sim_server as SS
    T2.smoke_data.make_root(T2.DATA)
    torch.save(dict(model=T2.wake(T2.build()).state_dict(), args=dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2), step=7), tmp_path / "v2.pt")
    p = T2._policy(tmp_path / "v2.pt")
    srv = SS.Server(("localhost", 0), SS.make_handler(p))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://localhost:{srv.server_address[1]}/info", timeout=60) as f:
            got = json.loads(f.read())
    finally:
        srv.shutdown()
    assert got["q_clamp"] is True and "q_clamp" not in p.info and set(p.info) | {"q_clamp", "calls", "nonfinite_calls"} == set(got)


def test_the_mix_cache_keeps_its_name(before):
    """mix_cache.fingerprint, run by the code before and by this one on the same data and settings: the same names. No file it hashes differs."""
    T2.smoke_data.make_v2_root(T2.DATA)
    got = []
    for stage in (before, HERE):
        p = subprocess.run([sys.executable, "-c", TS.KEY, str(stage.parent / "06-v2-data"), str(T2.DATA / "datasets" / "v2"), json.dumps(dict(data_root=str(T2.DATA), seed=0, wrist=1))],
                           env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        got.append(json.loads(p.stdout))
    sys.path.insert(0, str(REPO / "stages" / "06-v2-data"))
    import mix_cache
    files = lambda root: {str(p.relative_to(root)): p.read_bytes() for pat in mix_cache.CODE for p in root.glob(pat)}
    assert got[0] == got[1] and got[0][1] > 100 and files(before.parent) == files(HERE.parent)
    FAR["mix cache"] = f"{got[0][1]} hashed files; {REF} {got[0][0]}, this code {got[1][0]}"


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        globals()[sys.argv[2]](*sys.argv[3:])
    else:
        sys.exit(pytest.main([__file__, "-q", "-s", "-p", "no:cacheprovider", *sys.argv[1:]]))
