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
"""Tests of --jepa-joint, --jepa-lm-queries, --jepa-clean-action, --jepa-target-layer and --jepa-steps (stages/02-base-vla/jepa_future.py; V2.md, section 5p). Small random models
and made-up data on the CPU; no weights of V-JEPA 2 are read.

  uv run tests/test_jepa_v2_upgrades.py

"Before" is the code of $OPI_JEPA2_REF (default REF), the last one without these flags; "live" that of $OPI_JEPA2_LIVE_REF (default LIVE), whose
checkpoints a run may still go on from: it has no --jepa-bidir either.
"""
import contextlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path.insert(0, str(HERE))
import fast_lm as FL  # noqa: E402
import jepa_future as J  # noqa: E402
import smoke_data  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_v2 as T2  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402
from test_jepa_future import collate, differs, enc, gen, grads, prefix, runs, without  # noqa: E402, F401
from batches import Share  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF, LIVE = os.environ.get("OPI_JEPA2_REF", "4736279"), os.environ.get("OPI_JEPA2_LIVE_REF", "731a415")
LAYERS, ROWS = TJ.LAYERS, 64
BACKBONE = ("lm.", "vision.", "projector.", "state_lm.", "fast_embed.", "fast_head.")          # what the flow loss may never reach
yes = lambda n=4: torch.ones(n, dtype=torch.bool)


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before"), "the last commit before --jepa-joint in OPI_JEPA2_REF")


@fixture(scope="module")
def live(tmp_path_factory):
    return TJ.code_of(LIVE, tmp_path_factory.mktemp("live"), "the live run's commit in OPI_JEPA2_LIVE_REF")


@fixture(scope="module")
def raws():
    """test_jepa_future.py's four samples (Bridge, Fractal, DROID, SO-100, the last with one future frame past its end), each with FAST tokens and a written plan
    of its own length, and future frames that do move."""
    smoke_data.make_root(T2.DATA)          # a fresh checkout has none
    src, out = T2.source(), []
    plans = W.index_reasoning(W.synthetic_reasoning(src.f))
    plan = W.reason_at(plans[int(src.f.ep[0])], 0)
    for i, r in enumerate(TJ.raws.__wrapped__() if hasattr(TJ.raws, "__wrapped__") else TJ.raws._get_wrapped_function()()):
        frames = np.random.default_rng(i).integers(0, 256, np.shape(r["video_frames"]), np.uint8)
        frames[0] = r["video_frames"][0]
        out.append(dict(r, codes=np.random.default_rng(90 + i).integers(0, 100, 5 + 3 * i).tolist(), reason=dict(plan, subtask=plan["subtask"] + " now" * i), video_frames=frames))
    return out


def forward(m, b, enc=None, seed=3):
    """test_jepa_future.forward with a gradient in SigLIP 2, as in the steps that train it."""
    keep, m_tokens = W.image_tokens, lambda vla, b, _: whole(vla, b, True)
    whole = keep
    W.image_tokens = m_tokens
    try:
        return TJ.forward(m, b, enc, seed)
    finally:
        W.image_tokens = keep


def build(joint=True, lm=2, seed=0, awake=True):
    """The tiny model with the joint head and the LM's queries (lm: the LM layer they are read after, 0: none); awake: no last layer is zero."""
    torch.manual_seed(seed)
    m = V.build(T2.LM, "2b", weights="random", tiny=True, seed=seed, v2=TJ.S, jepa=dict(
        tokens=ROWS, dim=J.TINY_DIM, look=True, **(dict(joint=True) if joint else {}), **(dict(lm=dict(layer=lm)) if lm else {}))).eval()
    if awake:
        with torch.no_grad():
            for x in (m.jepa.head[2], *([m.jepa_lm.change] if lm else [])):
                x.weight.copy_(torch.randn(x.weight.shape, generator=gen()) * 0.1)
    return m


def ask(m, b, hide=None):
    return dict(b, jepa_lm=m.jepa_lm.ask(b, m.n_image, hide, m.expert.fast))


def lm_pass(m, b, change=lambda emb: emb):
    """The policy's LM pass: (its last output, its keys and values), its input changed by `change`."""
    _, img = W.image_tokens(m, b, True)
    return W.policy_lm(m, b, change(W.lm_inputs(m, b, img, torch.zeros(len(b["ids"])))))


# ---------- 1. off: the code before ----------
PROBE = """
import sys, torch
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import jepa_future as J, test_jepa_future as TJ
raws, out = torch.load(sys.argv[3], weights_only=False), {}
enc = J.JepaEncoder(J.DEFAULT_MODEL, 64, "cpu", tiny=True)
for draws in (1, 4):
    for two in (False, True):
        for fast in (False, True):
            m, b = TJ.build(awake=True), TJ.collate(raws)
            m.flow_draws, m.expert.fast = draws, fast
            if two:
                b["jepa_bidir"] = torch.tensor([True, False, True, False])
            o, pred, v = TJ.forward(m, b, enc)
            got = dict(terms={k: torch.as_tensor(x).detach() for k, x in o.items()}, pred=pred, v=v)
            loss = sum(o[k] for k in ("fast_sum", "reason_sum", "flow_sum", "vit_sum")) + 0.1 * o["jepa_sum"]
            got["grads"] = TJ.grads(m, loss)
            out[draws, two, fast] = dict(got, weights=m.state_dict())
torch.save(out, sys.argv[4])
"""


def test_off_is_before_forward_and_backward(raws, before, tmp_path):
    """--jepa-future without the three flags, on one batch: every weight at the start, term, prediction, velocity and gradient of the code before them, bit for
    bit, with one and four noise draws, with and without --jepa-bidir and --fast-experts."""
    torch.save(raws, tmp_path / "raws.pt")
    got = []
    for name, root in (("was", before), ("now", HERE)):
        p = subprocess.run([sys.executable, "-c", PROBE, str(root), str(root.parent / "06-v2-data"), str(tmp_path / "raws.pt"), str(tmp_path / name)],
                           env=T2.ENV, cwd=root.parents[1], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-4000:]
        got.append(torch.load(tmp_path / name, weights_only=False))
    was, now = got
    assert was.keys() == now.keys() and len(was) == 8
    for k in was:
        assert differs(was[k], now[k]) == [], k
        assert len(was[k]["grads"]) > 100 and any(n.startswith("jepa.") for n in was[k]["grads"]) and any(n.startswith("lm.") for n in was[k]["grads"])
    assert not torch.equal(was[1, False, False]["v"], was[1, True, False]["v"])          # the settings do differ


JEPA, V2 = TJ.JEPA, TJ.V2
SHORT = ("--steps", "4", "--val-every", "2", "--quality-start", "9", *JEPA)
NEW = ("--jepa-lm-layer", "2")          # of the tiny LM's three


@parametrize("flags", [("--flow-draws", "4", "--two-backward", "1"), ("--jepa-bidir", "0.5", "--wrist", "1")])
def test_off_run_is_before(runs, before, flags):
    """train.py --jepa-future 1 without the three flags, or with each at 0: every log line, validation number, weight, optimiser state, average and random
    stream of the code before them, and a checkpoint of that code goes on here to the same end without --allow-resume-changes."""
    name = flags[0].strip("-")
    _, was, old = runs(f"off-was-{name}", *SHORT, *flags, old=before, **V2)
    out, now, new = runs(f"off-now-{name}", *SHORT, *flags, "--jepa-joint", "0", "--jepa-lm-queries", "0", "--jepa-clean-action", "0", **V2)
    assert [without(r) for r in was] == [without(r) for r in now] and differs(old, new) == []
    assert not TJ.LATER & set(old["args"]) and TJ.LATER <= set(new["args"]) and not any(x in json.dumps(now) for x in ("joint", "jepa_lm", "clean"))
    runs(f"off-half-{name}", *SHORT, *flags, "--stop-at", "2", old=before, **V2)
    _, _, on = runs(f"off-on-{name}", *SHORT, *flags, copy=f"off-half-{name}", **V2)
    assert differs({k: v for k, v in old.items() if k != "secs"}, {k: v for k, v in on.items() if k != "secs"}) == [] or (
        differs(old["model"], on["model"]) == [] and differs(old["opt"], on["opt"]) == [] and differs(old["eval_ema"], on["eval_ema"]) == [])


def test_nothing_moves_the_mix_cache(before):
    """Not one file that names the mix cache has changed, so its name has not either, with the flags too."""
    import mix_cache as MC
    files = lambda root: {str(p.relative_to(root.parent)): p.read_bytes() for pat in MC.CODE for p in root.parent.glob(pat)}
    assert files(before) == files(HERE) and len(files(HERE)) > 10
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)

    def name(root, *flags):
        p = subprocess.run([sys.executable, "-c", TJ.NAME, str(root), str(root.parent / "06-v2-data"), str(T2.DATA), "--v2-data", "v2_frames:source", "--no-video", "--jepa-future", "1", *flags],
                           env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    assert name(before) == name(HERE) == name(HERE, "--jepa-joint", "0.5", "--jepa-lm-queries", "0.1", "--jepa-clean-action", "0.25", "--jepa-target-layer", "12")


# ---------- 2. --jepa-joint ----------
def test_joint_targets(raws, enc):
    """One call of the encoder for five clips a sample. The change is the one without the flag; the joint target is the clip [now, future] alone; a future frame
    that equals now gives now's own features; samples without frames get zeros."""
    b, calls = collate([*raws[:3], dict(raws[3], has_video=False)]), []
    was, whole = J.with_targets(b, enc), type(enc).__call__
    frames = b["video_frames"].clone()
    frames[0, 1] = frames[0, 0]
    try:
        type(enc).__call__ = lambda self, x: calls.append(tuple(x.shape)) or whole(self, x)
        enc.features = lambda x: calls.append(len(x)) or type(enc).features(enc, x)
        t, same = J.with_targets(b, enc, joint=True), J.with_targets(dict(b, video_frames=frames), enc, joint=True)
    finally:
        type(enc).__call__ = whole
        del enc.features
    assert calls == [(15, 2, 256, 256, 3), 15] * 2 and torch.equal(was["jepa_ok"], t["jepa_ok"]) and set(t) - set(was) == {"jepa_both", "jepa_now"}
    assert torch.allclose(was["jepa_delta"], t["jepa_delta"], atol=1e-5) and t["jepa_both"].shape == (4, 2, ROWS, J.TINY_DIM) and not t["jepa_both"].requires_grad
    f = b["video_frames"]
    for i in range(3):
        for k in (1, 2):
            assert torch.allclose(enc(f[i:i + 1][:, [0, k]])[0], t["jepa_both"][i, k - 1], atol=1e-5)
        assert torch.allclose(enc(f[i:i + 1, 0])[0], t["jepa_now"][i, 0], atol=1e-5)
    assert float((t["jepa_both"][0] - t["jepa_now"][0]).abs().max()) > 1e-3 and torch.allclose(same["jepa_both"][0, 0], same["jepa_now"][0, 0], atol=1e-5)
    assert float(t["jepa_both"][3].abs().max()) == float(t["jepa_now"][3].abs().max()) == 0.0
    with pytest.raises(ValueError, match="uint8 frames"):
        enc.features(f[:1])          # a clip of three frames would lose the third without an error


def test_joint_loss():
    """1 for a prediction that says nothing, 0 for the target itself, the written formula in between; only the frames of jepa_ok count, and a prediction of
    exactly 0 has a finite gradient."""
    z, now = (F.layer_norm(torch.randn(3, n, ROWS, 32, generator=gen(n)), (32,)) for n in (2, 1))
    ok = torch.tensor([[True, True], [True, False], [False, False]])
    b, loss = dict(jepa_both=z, jepa_now=now), lambda p, ok=ok: J.joint_terms(p, b, ok)
    for p, want in ((z, 0.0), (torch.zeros_like(z), 2.0)):
        assert abs(float(loss(p)["jepa_joint_sum"]) - want) < 1e-5
    o = loss(3 * z)
    assert float(o["jepa_joint_n"]) == 2 and abs(float(o["jepa_joint_cos"]) - 3) < 1e-4 and float(o["jepa_joint_sum"]) > 0.5          # the direction is right, the size is not
    p = (z + torch.randn(z.shape, generator=gen(9))).requires_grad_()
    want = 0.0
    for f in (0, 1):
        x, y = p[ok[:, f], f], z[ok[:, f], f]
        want += 0.5 * (1 - F.cosine_similarity(x, y, dim=-1).mean()) + 0.5 * F.smooth_l1_loss(x, y) / F.smooth_l1_loss(torch.zeros_like(y), y)
    o = loss(p)
    assert abs(float((o["jepa_joint_sum"] - want).detach())) < 1e-5
    o["jepa_joint_sum"].backward()
    assert (p.grad.abs().sum((2, 3)) > 0).tolist() == ok.tolist()
    copy = sum(F.cosine_similarity(now[i, 0], z[i, f], dim=-1).mean() for i, f in ok.nonzero().tolist())
    assert abs(float(o["jepa_joint_copy_cos"] - copy)) < 1e-4
    p = torch.zeros_like(z, requires_grad=True)
    loss(p)["jepa_joint_sum"].backward()
    assert torch.isfinite(p.grad).all()
    p = torch.randn(z.shape, generator=gen(), requires_grad=True)
    o = loss(p, torch.zeros_like(ok))
    o["jepa_joint_sum"].backward()
    assert all(float(v.detach()) == 0.0 for v in o.values()) and float(p.grad.abs().max()) == 0.0


def test_joint_head_changes_nothing_else(raws, enc):
    """The head and the queries start apart from every other weight; with them the change's prediction, its FVU, the velocities and the action loss are the
    same to the last bit. The joint loss trains the rows and the expert, never the LM or SigLIP 2."""
    m, plain, b = build(), TJ.build(awake=True), collate(raws)
    own = m.state_dict()
    assert all(torch.equal(v, own[k]) for k, v in plain.state_dict().items()) and all(k.startswith(J.LATER) for k in set(own) - set(plain.state_dict()))
    (o, p, v), (w, q, u) = (forward(x, J.with_targets(b, enc, joint=True) if x is m else J.with_targets(b, enc)) for x in (m, plain))
    assert torch.equal(p, q) and torch.equal(v, u) and torch.equal(o["flow_sum"], w["flow_sum"]) and abs(float(o["jepa_sum"].detach() - w["jepa_sum"].detach())) < 1e-5
    got = set(grads(m, o["jepa_joint_sum"]))
    assert {"jepa.query", "jepa.joint.1.weight", "jepa.joint.3.weight", "expert.layers.0.o_proj.weight"} <= got | {"expert.layers.0.o_proj.weight"}
    assert all(k.startswith(("jepa.", "expert.")) for k in got) and not any(k.startswith("jepa.head") for k in got) and any(k.startswith("expert.layers.0") for k in got)


# ---------- 3. --jepa-lm-queries ----------
def reference(m, b, emb, x, hide, layers):
    """The rows' states and the tokens' from transformers' own Qwen3: the rows are real tokens at the end of the input, under a written-out mask."""
    B, L, R = *b["ids"].shape, x.shape[1]
    n = b["attn"].sum(1)
    see = torch.zeros(B, L + R, L + R, dtype=torch.bool)
    for i in range(B):
        see[i, :n[i], :n[i]] = torch.ones(int(n[i]), int(n[i]), dtype=torch.bool).tril()
        see[i, range(int(n[i]), L), range(int(n[i]), L)] = True                          # padding reads itself, or the softmax has nothing
        see[i, L:, :n[i]] = ~((b["kind"][i, :n[i]] == V.KIND_FAST) & hide[i])
        see[i, L:, L:] = True
    places = torch.cat([torch.arange(L).expand(B, -1), n[:, None] + torch.arange(R)], 1)
    out = m.lm.hf.model(inputs_embeds=torch.cat([emb, x], 1), attention_mask={"full_attention": see[:, None]}, position_ids=places, output_hidden_states=True, use_cache=False)
    real = b["attn"].bool()
    return out.hidden_states[layers][:, L:], out.last_hidden_state[:, :L][real], real


@parametrize("way", ["mask", "fast", "compiled", "varlen"])
def test_rows_behind_are_the_lms_own(raws, way):
    """The queries run beside the packed LM as they would as real tokens behind each sequence in transformers' Qwen3: the same states, and the same gradients
    in the LM and in its input, with sequences of different lengths and the FAST tokens hidden in half of them; also with the attention without a mask
    tensor (--fast-experts), compiled and recomputed, and with --varlen-lm."""
    m, b, hide = build(), collate(raws), torch.tensor([True, False, True, False])
    m.expert.fast = way != "mask"
    lengths = b["attn"].sum(1).tolist()
    assert len(set(lengths)) > 1 and bool((b["kind"] == V.KIND_FAST).any(1).all())
    with torch.no_grad():
        _, img = W.image_tokens(m, b, False)
        emb = W.lm_inputs(m, b, img, torch.zeros(4))
    weights, back = dict(m.lm.hf.model.named_parameters()), torch.randn(4, ROWS, m.lm.width, generator=gen(5))

    def slopes(out, e):
        m.zero_grad(set_to_none=True)
        (out * back).sum().backward()
        return {**{k: p.grad.clone() for k, p in weights.items() if p.grad is not None}, "input": e.grad * b["attn"][..., None], **{f"rows.{k}": p.grad.clone() for k, p in m.jepa_lm.named_parameters() if p.grad is not None}}
    try:
        if way == "compiled":
            FL.turn_on_compile()
            m.train()
            m.lm.hf.gradient_checkpointing_enable(dict(use_reentrant=False))
            m.lm.hf.model.layers[1].gradient_checkpointing = False                  # as --lm-checkpoint-skip leaves some layers
        if way == "varlen":
            FL.VARLEN[:] = ["reference"]
        e = emb.clone().requires_grad_()
        q = ask(m, b, hide)
        h, _ = m.lm(e, b["attn"], b["pos"], capture=True, reads=V.lm_reads(q))
        rows = q["jepa_lm"].take()
        got = slopes(rows, e)
        assert way != "compiled" or {k[1] for k in FL.COMPILED[FL.lm_behind]} == {False, True}
    finally:
        FL.COMPILED.clear()
        FL.VARLEN.clear()
        m.lm.hf.gradient_checkpointing_disable()
        m.eval()
    e = emb.clone().requires_grad_()
    first = ask(m, b, hide)["jepa_lm"].start(e, lengths).x
    want, tokens, real = reference(m, b, e, first, hide, 2)
    want_g = slopes(want, e)
    assert torch.allclose(rows, want, atol=1e-5) and torch.allclose(h[real], tokens, atol=1e-5)
    assert got.keys() == want_g.keys() and {"input", "rows.query", "rows.look", "layers.1.mlp.down_proj.weight"} <= got.keys() and not any(k.startswith("layers.2") for k in got)
    assert max(float((got[k] - want_g[k]).abs().max() / want_g[k].abs().max()) for k in got) < 1e-4


@parametrize("fast", [False, True])
def test_queries_compile_once(fast):
    """Compiled: batches of other lengths, another number of sequences and another longest one take the same graphs, so a long run compiles the rows' layer once
    (with a mask tensor twice)."""
    m = build().train()

    class Rows:
        def start(self, embeds, lengths):
            self.b = FL.Behind(torch.randn(len(embeds), ROWS, m.lm.width, requires_grad=True), lengths, torch.rand(embeds.shape[:2]) < 0.8, 2, fast)
            return self.b
    try:
        FL.turn_on_compile()
        for layer in m.lm.hf.model.layers:
            layer.gradient_checkpointing = False
        graphs, stats = [], torch._dynamo.utils.counters["stats"]
        for lengths in ([9, 5, 3], [40, 1, 7, 7], [6, 11], [30] * 9, [2, 90, 14, 5, 5]):
            r = Rows()
            h, _ = m.lm(torch.randn(len(lengths), max(lengths), m.lm.width, requires_grad=True), None, None, capture=True, lengths=lengths, reads=(None, None, r))
            (h.sum() + r.b.out.sum()).backward()
            assert torch.isfinite(r.b.x.grad).all() and float(r.b.x.grad.abs().max()) > 0
            graphs.append(stats["unique_graphs"])
        assert len(set(graphs)) == 1 if fast else len(set(graphs[1:])) == 1 and graphs[-1] - graphs[0] <= 1, graphs
    finally:
        FL.COMPILED.clear()


def test_queries_in_bfloat16(raws, enc):
    """Under autocast, as a GPU runs it: the tokens' numbers are those without the queries bit for bit, the queries' near float32's, the loss itself in float32 and
    every gradient finite."""
    m, b = build(), J.with_targets(collate(raws), enc, joint=True)
    m.expert.fast, b["lengths"] = True, b["attn"].sum(1).tolist()
    with torch.autocast("cpu", torch.bfloat16):
        h, kv = lm_pass(m, b)
        c = ask(m, b, torch.tensor([True, False, True, False]))
        g, kw = lm_pass(m, c)
        half = c["jepa_lm"].rows.out.detach().clone()
        o = J.lm_terms(c, 0.5)
    assert torch.equal(h, g) and all(torch.equal(x, y) for p, q in zip(kv, kw) for x, y in zip(p, q)) and kv[0][1].dtype == torch.bfloat16
    assert o["jepa_lm_sum"].dtype == torch.float32 and all(torch.isfinite(x).all() for x in grads(m, o["jepa_lm_sum"]).values())
    c = ask(m, b, torch.tensor([True, False, True, False]))
    lm_pass(m, c)
    full = c["jepa_lm"].take().detach()
    assert float((half - full).abs().mean() / full.abs().mean()) < 0.03


def test_no_token_reads_a_query(raws, enc):
    """STRICT ZERO LEAK. With the queries, with others of a hundred times the size, and with none at all: the LM's last output, every layer's keys and
    values, and so the FAST, text and box logits, the prediction of the rows in the expert and the velocities differ by exactly 0.0."""
    m, b = build(), J.with_targets(collate(raws), enc, joint=True)
    b["lengths"] = b["attn"].sum(1).tolist()                       # as train.py's batches have it (batches.py): the packed LM with and without the queries
    m.expert.fast, seen = True, {}
    for name in ("none", "queries", "others"):
        if name == "others":
            with torch.no_grad():
                m.jepa_lm.query.copy_(100 * torch.randn(m.jepa_lm.query.shape, generator=gen(11)))
                m.jepa_lm.look.mul_(-7)
        c = b if name == "none" else ask(m, b, torch.tensor([True, False, True, False]))
        with torch.no_grad():
            h, kv = lm_pass(m, c)
            words = m.lm.hf.lm_head(h)
            ctx = m.expert.context(kv, c["pos"], c["read_mask"], m.lm.rope)
            v, f = m.jepa_pass(ctx, torch.randn(b["actions"].shape, generator=gen()), torch.full((4,), 0.7), c)
            seen[name] = [h, words, m.fast_head(h), v, m.jepa.predict(f), m.jepa.predict_joint(f), *(x for pair in kv for x in pair)]
        seen[name, "loss"] = None if name == "none" else float(J.lm_terms(c, 0.5)["jepa_lm_sum"])
    assert int((b["reason_tgt"] >= 0).sum()) + int((b["fast_tgt"] >= 0).sum()) > 0 and seen["queries", "loss"] != seen["others", "loss"]
    for name in ("queries", "others"):
        assert max(float((x - y).abs().max()) for x, y in zip(seen["none"], seen[name], strict=True)) == 0.0, name
    g = {}
    for name, c in (("none", b), ("queries", ask(m, b))):          # and the slopes: the other losses train the LM as without them
        g[name] = grads(m, sum(forward(m, c)[0][k] for k in ("fast_sum", "reason_sum", "flow_sum", "jepa_sum", "jepa_joint_sum")))
    assert g["none"].keys() == g["queries"].keys() and all(torch.equal(g["none"][k], g["queries"][k]) for k in g["none"]) and not any(k.startswith("jepa_lm") for k in g["queries"])


def test_hidden_fast_tokens(raws, enc):
    """STRICT ZERO LEAK. Where the FAST tokens are hidden from the queries, other codes, and other input vectors in their places, change the queries' states by
    exactly 0.0, and the loss has no slope there; where they are not, both do. No token stands behind the FAST tokens that could carry them over."""
    for fast in (False, True):
        m, b, hide = build(), J.with_targets(collate(raws), enc), torch.tensor([True, False, True, False])
        m.expert.fast, at = fast, b["kind"] == V.KIND_FAST
        assert at.any(1).all() and all(bool(at[i, int(at[i].long().argmax()):int(b["attn"][i].sum())].all()) for i in range(4))
        state = lambda c, change=lambda e: e: (lm_pass(m, c, change), c["jepa_lm"].take())[1]
        with torch.no_grad():
            one = state(ask(m, b, hide))
            codes = dict(b, fast_code=torch.where(at, (b["fast_code"] + 7) % 100, b["fast_code"]))
            for two in (state(ask(m, codes, hide)), state(ask(m, b, hide), lambda e: torch.where(at[..., None], -50 * e + 3, e))):
                moved = (two - one).abs().amax((1, 2))
                assert float(moved[hide].max()) == 0.0 and float(moved[~hide].min()) > 1e-4
        kept = {}
        c = ask(m, b, hide)
        lm_pass(m, c, lambda e: kept.setdefault("e", e.detach().requires_grad_()))
        J.lm_terms(c)["jepa_lm_sum"].backward()
        slope = kept["e"].grad.abs().amax(-1)
        assert float(slope[hide][at[hide]].max()) == 0.0 and float(slope[~hide][at[~hide]].min()) > 0 and float(slope[(b["kind"] == V.KIND_IMAGE)].min()) > 0


def test_who_trains_what(raws, enc):
    """The queries' loss reaches Qwen3, the projector and SigLIP 2, and no weight of either expert; every loss of the action expert, with all three flags on,
    reaches none of the LM's side, by a slope of exactly 0; the LM above the queries' layer gets nothing from them."""
    m, b = build(), J.with_targets(collate(raws), enc, joint=True)
    b.update(jepa_open=torch.tensor([False, True, False, True]), jepa_clean=torch.tensor([True, False, True, False]), jepa_blind=torch.tensor([True, False, False, False]))
    c = ask(m, b)
    o = forward(m, c)[0]
    g = grads(m, J.lm_terms(c, 0.5)["jepa_lm_sum"])
    assert any(k.startswith("lm.hf.model.layers.0") for k in g) and any(k.startswith("lm.hf.model.layers.1") for k in g) and not any(k.startswith("lm.hf.model.layers.2") for k in g)
    assert any(k.startswith("vision.") for k in g) and any(k.startswith("projector.") for k in g) and all(torch.isfinite(x).all() for x in g.values())
    assert {k for k in g if k.startswith("jepa_lm.")} == {f"jepa_lm.{k}" for k, _ in m.jepa_lm.named_parameters()}
    assert not any(k.startswith(("expert.", "jepa.", "v2.value.", "vit_head.", "fast_head.")) for k in g), [k for k in g if not k.startswith((*BACKBONE, "jepa_lm."))]
    o = forward(m, ask(m, b))[0]
    m.zero_grad(set_to_none=True)
    (o["flow_sum"] + o["jepa_sum"] + o["jepa_joint_sum"]).backward()
    left = {k: 0.0 if p.grad is None else float(p.grad.abs().max()) for k, p in m.named_parameters() if k.startswith((*BACKBONE, "jepa_lm."))}
    assert len(left) > 50 and max(left.values()) == 0.0 and m.expert.action_in.weight.grad.abs().max() > 0
    # and in the optimiser: the queries are clipped and frozen with the backbone, the joint head with the expert, each at the end of its part
    import train as T
    parts, new = m.parts(), T.groups_of(m)[0]["new"]
    assert "jepa_lm" not in T.EXPERT_PARTS and [id(p) for p in new[-len(parts["jepa_lm"]):]] == [id(p) for p in m.jepa_lm.parameters()]
    assert not {id(p) for p in m.jepa_lm.parameters()} & T.expert_ids(m) if hasattr(T, "expert_ids") else True


def test_whose_targets_count(raws, enc):
    """No target for the queries under a wrong instruction, in a failure or past the episode's end; human video, which has no FAST token and no action, counts."""
    human = dict(raws[1], action_mask=np.zeros(V.CHUNK, bool), codes=None)
    rows = [raws[0], human, W.wrong_instruction(raws[2], "put the cup in the sink"), raws[3]]
    m, b = build(), J.with_targets(collate(rows), enc, joint=True)
    assert J.lm_ok(b).tolist() == [[True, True], [True, True], [False, False], [True, False]] and J.count([b], J.lm_ok) == 2
    assert J.lm_ok(dict(b, v_neg=torch.tensor([True, False, True, False]))).tolist() == [[False] * 2, [True] * 2, [False] * 2, [True, False]]
    assert not bool((b["kind"][1] == V.KIND_FAST).any()) and not J.clean_rows(dict(b, jepa_open=yes()), 5, 1.0, 0.5, 0)["jepa_clean"][1]
    c = ask(m, b, torch.tensor([True, False, False, False]))
    kept = {}
    lm_pass(m, c, lambda e: kept.setdefault("e", e.detach().requires_grad_()))
    o = J.lm_terms(c, 0.5)
    o["jepa_lm_sum"].backward()
    assert (kept["e"].grad.abs().amax((1, 2)) > 0).tolist() == [True, True, False, True] and float(o["jepa_lm_frames"]) == 5 and float(o["jepa_lm_n"]) == 2
    assert float(o["jepa_lm_den0"]) > float(o["jepa_lm_den_hidden0"]) + float(o["jepa_lm_den_seen0"]) > 0          # human video is in neither of the two
    alone = J.with_targets(collate([human, dict(human, index=5)]), enc)
    c = ask(m, alone)
    o = forward(m, c)[0]
    g = grads(m, J.lm_terms(c)["jepa_lm_sum"])
    assert any(k.startswith("vision.") for k in g) and any(k.startswith("lm.") for k in g) and float(o["flow_n"]) == 0
    none = J.with_targets(collate([rows[2], dict(rows[2], index=6)]), enc, joint=True)
    c = ask(m, none)
    lm_pass(m, c)
    o = J.lm_terms(c, 0.5)
    assert J.count([none], J.lm_ok) == 0 and all(float(v) == 0.0 for v in o.values()) and not grads(m, o["jepa_lm_sum"])


def test_draws_and_ramps():
    """Shares drawn from the sample's own number and the step; a clean sample's actions read no row; the ramps count from the step that switched them on."""
    from types import SimpleNamespace as NS
    many = dict(ids=torch.zeros(4000, 1), index=torch.arange(4000), action_mask=torch.ones(4000, 8, dtype=torch.bool))
    many["jepa_open"] = J.open_rows(many, 5000, 1000, 0)
    d = J.clean_rows(many, 5000, 0.25, 0.5, 0)
    on, blind = d["jepa_clean"], d["jepa_blind"]
    assert abs(float(on.float().mean()) - 0.25) < 0.03 and abs(float(blind[on].float().mean()) - 0.5) < 0.06 and not bool((blind & ~on).any())
    assert torch.equal(d["jepa_open"], many["jepa_open"] & ~on) and abs(float(many["jepa_open"][on].float().mean()) - J.OPEN) < 0.04
    # the flag takes nothing from the samples it leaves alone: 85% of them read the rows, each as it was drawn without the flag; all together 0.85 x 0.75
    assert abs(float(d["jepa_open"][~on].float().mean()) - J.OPEN) < 0.02 and abs(float(d["jepa_open"].float().mean()) - J.OPEN * 0.75) < 0.02
    part = {k: v[100:150] for k, v in many.items()}
    again = J.clean_rows(dict(ids=part["ids"], action_mask=part["action_mask"], jepa_open=part["jepa_open"], host=dict(index=part["index"])), 5000, 0.25, 0.5, 0)
    assert all(torch.equal(again[k], d[k][100:150]) for k in d) and not torch.equal(J.clean_rows(many, 5001, 0.25, 0.5, 0)["jepa_clean"], on)
    many["action_mask"][::2] = False
    assert torch.equal(J.clean_rows(many, 5000, 0.25, 0.5, 0)["jepa_clean"], on & (torch.arange(4000) % 2 == 1))
    hide = J.hidden_fast(many, 5000, 0.5, 0)
    assert abs(float(hide.float().mean()) - 0.5) < 0.03 and J.hidden_fast(many, 5000, 1.0, 0).all() and not J.hidden_fast(many, 5000, 0.0, 0).any()
    a = NS(jepa_lm_queries=0.1, jepa_lm_warmup=1000, jepa_lm_from=20_000, jepa_joint=0.5, jepa_joint_from=20_000, jepa_action_warm_steps=100)
    assert [round(J.lm_weight(a, s), 6) for s in (20_000, 20_499, 20_999, 50_000)] == [0.0001, 0.05, 0.1, 0.1]
    assert [round(J.joint_share(a, s), 6) for s in (20_000, 20_099, 30_000)] == [0.005, 0.5, 0.5]
    assert J.lm_weight(NS(jepa_lm_queries=0.0), 7) == J.joint_share(NS(jepa_joint=0.0), 7) == 0.0 and J.lm_weight(NS(jepa_lm_queries=0.1, jepa_lm_warmup=0, jepa_lm_from=0), 0) == 0.1
    assert [J.lm_depth(-6, n) for n in (28, 36, 3)] == [22, 30, 1] and J.lm_depth(20, 28) == 20 and J.lm_depth(99, 28) == 28


def test_gradient_cosine(raws, enc):
    """The cosine of the queries' and the FAST tokens' gradients in the LM is that of two backward passes; asking for it leaves no gradient and no weight changed."""
    m, b = build(), J.with_targets(collate(raws), enc)
    was = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        cos, ratio = J.lm_gradients(m, b)
    assert all(p.grad is None for p in m.parameters()) and all(torch.equal(was[k], v) for k, v in m.state_dict().items())
    c = ask(m, W.head(b, 2), torch.tensor([False, True]))
    h, _ = lm_pass(m, c)
    o, t = W.word_terms(m, c, h), J.lm_terms(c)
    names = [f"lm.hf.model.layers.{i}.{x}.weight" for i in (0, 1) for x in ("self_attn.o_proj", "mlp.down_proj")]
    m.zero_grad(set_to_none=True)
    (o["fast_sum"] / o["fast_n"]).backward(retain_graph=True)
    own = dict(m.named_parameters())
    x = torch.cat([own[k].grad.flatten() for k in names]).clone()
    m.zero_grad(set_to_none=True)
    (t["jepa_lm_sum"] / t["jepa_lm_n"]).backward()
    y = torch.cat([own[k].grad.flatten() for k in names])
    assert abs(float(F.cosine_similarity(x, y, dim=0)) - cos) < 1e-4 and abs(float(y.norm() / x.norm()) / ratio - 1) < 1e-4 and -1 < cos < 1
    m.zero_grad(set_to_none=True)
    assert J.lm_gradients(m, dict(b, fast_tgt=torch.full_like(b["fast_tgt"], -100))) is None and J.lm_gradients(build(awake=False), b) is None


# ---------- 4. --jepa-clean-action ----------
@parametrize("fast", [False, True])
@parametrize("draws", [1, 4])
def test_clean_actions_reach_no_velocity(raws, draws, fast):
    """STRICT ZERO LEAK. Another clean chunk, near or a thousand times as large: the velocities of every draw change by exactly 0.0, and their slope on the clean
    chunk is exactly 0, while the rows of the samples that read it change. The noisy actions still reach no row."""
    m, b = build(), collate(raws)
    m.expert.fast = fast
    B, A, D = b["actions"].shape
    b.update(jepa_clean=torch.tensor([True, True, False, True]), jepa_blind=torch.tensor([True, False, False, False]), jepa_open=torch.tensor([False, False, True, False]))
    x, t = torch.randn(B, draws * A, D, generator=gen(1)), torch.rand(*((B, draws) if draws > 1 else (B,)), generator=gen(2))
    with torch.no_grad():
        ctx = prefix(m, b)
        v, f = m.jepa_pass(ctx, x, t, b, keep=LAYERS(m))
        for other in (b["actions"] + 0.5, 1000 * torch.randn(B, A, D, generator=gen(3))):
            w, g = m.jepa_pass(ctx, x, t, dict(b, jepa_copy=other), keep=LAYERS(m))
            assert float((w - v).abs().max()) == 0.0
            moved = torch.stack([(f[k] - g[k]).abs().amax((1, 2)) for k in f])
            assert float(moved[:, 2].max()) == 0.0 and float(moved[:, [0, 1, 3]].min()) > 1e-5
        w, g = m.jepa_pass(ctx, 5 * x + 1, t * 0.5, b, keep=LAYERS(m))
        assert all(torch.equal(f[k], g[k]) for k in f) and not torch.equal(v, w)
        # the actions of a clean sample are those of one whose route is closed, and another sample is what it is without the flag
        shut = {k: y for k, y in b.items() if k not in ("jepa_clean", "jepa_blind")}
        w, g = m.jepa_pass(ctx, x, t, shut, keep=LAYERS(m))
        assert torch.allclose(v, w, atol=1e-5) and all(torch.allclose(f[k][2], g[k][2], atol=1e-5) for k in f)
        # a clean sample's actions read no row, even when nobody closed its route
        w, _ = m.jepa_pass(ctx, x, t, dict(b, jepa_open=yes()), keep=LAYERS(m))
        assert torch.equal(w, v)
    copy = b["actions"].clone().requires_grad_()
    v, f = m.jepa_pass(ctx, x, t, dict(b, jepa_copy=copy))
    slope, = torch.autograd.grad(v.pow(2).sum(), copy, retain_graph=True, allow_unused=True)
    assert slope is None or float(slope.abs().max()) == 0.0
    slope, = torch.autograd.grad(m.jepa.predict(f).pow(2).sum(), copy)
    assert (slope.abs().amax((1, 2)) > 0).tolist() == [True, True, False, True]


def test_clean_training_step(raws, enc):
    """A whole step: the sample's own chunk is the clean one; other recorded chunks (with the noise and target held) leave the velocity where it is; the
    prediction's loss reaches the actions' input weights; a padded step's action reaches no row; the log keeps the clean samples apart."""
    m, b = build(), J.with_targets(collate(raws), enc)
    b.update(jepa_open=torch.tensor([False, True, False, False]), jepa_clean=torch.tensor([True, False, False, True]), jepa_blind=torch.zeros(4, dtype=torch.bool))
    o, p, v = forward(m, b)
    q, w = forward(m, dict(b, jepa_copy=b["actions"].flip(0)))[1:]
    assert torch.equal(v, w) and (p - q).abs().amax((1, 2)).gt(0).tolist() == [True, False, False, True]
    assert torch.equal(forward(m, dict(b, jepa_copy=b["actions"]))[1], p)
    g = grads(m, o["jepa_sum"])
    assert "expert.action_in.weight" in g and all(k.startswith(("jepa.", "expert.")) for k in g)
    n = b["action_mask"].sum(1).float()
    assert [float(o[f"jepa_n_{k}"]) for k in ("open", "closed", "bidir")] == [float(n[1]), float(n[0] + n[2] + n[3]), 0.0]
    log = J.shares({k: float(torch.as_tensor(x).detach()) for k, x in o.items() if k in J.KEYS + J.CLEAN_KEYS})
    assert {"jepa_fvu_clean", "jepa_fvu_no_action"} <= log.keys() and "jepa_fvu_bidir" not in log
    c = dict(b, action_valid=torch.ones(b["actions"].shape[:2], dtype=torch.bool))
    c["action_valid"][:, -2:] = False
    late = b["actions"].clone()
    late[:, -2:] += 3
    assert torch.equal(forward(m, dict(c, jepa_copy=late))[1], forward(m, c)[1])


@parametrize("fast", [False, True])
def test_blind_rows_see_no_word(raws, fast):
    """On a blind sample another instruction, plan and state token change the rows by exactly 0.0; on the other clean samples they do not. The policy's
    velocities still follow the instruction in every sample. What stays is the pictures, the clean chunk and the expert's own state input."""
    m, b = build(), collate(raws)
    m.expert.fast = fast
    b.update(jepa_clean=yes(), jepa_blind=torch.tensor([True, False, True, False]), jepa_open=torch.zeros(4, dtype=torch.bool))
    see, first = m.pictures(b), b["kind"] != V.KIND_IMAGE
    assert see.any(1).all() and not bool(see[:, 1:][(b["kind"][:, 1:] == V.KIND_STATE)].any()) and bool((see <= b["read_mask"].bool()).all())
    words = first & ~see & b["attn"].bool() & (b["kind"] == V.KIND_TEXT)
    other = dict(b, ids=torch.where(words, (b["ids"] + 11) % 200, b["ids"]))
    x, t = torch.randn(b["actions"].shape, generator=gen(1)), torch.rand(4, generator=gen(2))
    with torch.no_grad():
        (v, f), (w, g) = (m.jepa_pass(prefix(m, c), x, t, c, keep=LAYERS(m)) for c in (b, other))
    moved = torch.stack([(f[k] - g[k]).abs().amax((1, 2)) for k in f])
    assert float(moved[:, [0, 2]].max()) == 0.0 and float(moved[:, [1, 3]].min()) > 1e-6 and float((v - w).abs().amax((1, 2)).min()) > 1e-6


# ---------- 5. validation ----------
def test_validate(raws, enc):
    """With all three on: every number that was there before stays the same, the new ones are there, and the joint head's cosine against another sample's future
    comes with it. Rows that do not read the action have no gap; the model and its mode stay."""
    m, b = T2.wake(build()), collate([raws[0], raws[0], raws[2], raws[2]])
    b["source"], b["embodiment"] = ["x"] * 4, ["franka"] * 4
    b["actions"] = b["actions"] + torch.arange(4)[:, None, None]
    plain = T2.wake(TJ.build(awake=True))
    plain.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith(J.LATER)})
    was = {k: v.clone() for k, v in m.state_dict().items()}
    go = lambda m, **kw: J.validate(m, [b], enc, "cpu", contextlib.nullcontext(), Share(), steps=2, **kw)
    off, on = go(plain), go(m, joint=0.5, clean=True, gradients=True)
    new = {"jepa_joint_loss", "jepa_joint_cos", "jepa_joint_copy_cos", "jepa_joint_swap_cos", "jepa_lm_loss", "jepa_lm_fvu", "jepa_lm_fvu_moving", "jepa_lm_fvu_hidden", "jepa_lm_grad_cos",
           "jepa_lm_grad_ratio", "jepa_fvu_clean_own", "jepa_fvu_clean_other", "jepa_action_cond_gap", "jepa_fvu_blind_own", "jepa_fvu_blind_other", "jepa_action_cond_gap_blind"}
    print({k: on[k] for k in sorted(new)})
    assert set(on) - set(off) - {"jepa_action_cond_share"} == new and all(abs(on[k] - off[k]) < 2e-5 for k in off if k != "per_source")
    assert abs(on["jepa_action_cond_gap"] - (on["jepa_fvu_clean_other"] - on["jepa_fvu_clean_own"])) < 2e-5
    # what "own" is: the training pass on a sample whose rows read its recorded chunk
    with torch.no_grad():
        t = J.with_targets(b, enc)
        _, f = m.jepa_pass(prefix(m, b), torch.randn(b["actions"].shape), torch.ones(4), dict(b, jepa_clean=yes(), jepa_blind=~yes()))
        assert abs(J.fvu({k: float(v) for k, v in m.jepa.terms(m.jepa.predict(f), t).items()}) - on["jepa_fvu_clean_own"]) < 2e-5
    assert all(torch.equal(was[k], v) for k, v in m.state_dict().items()) and all(p.grad is None for p in m.parameters())


def test_rows_learn_what_the_action_does(raws, enc, monkeypatch):
    """A made-up world in which the action alone makes the change. Rows that read the clean copy in half of the samples learn it, blind to the text or not, and
    validation says so: a small error with the sample's own chunk, a large one with another's. In the other samples they read no action and cannot know."""
    b, mix, N = collate([raws[0], raws[0], raws[2], raws[2]]), torch.randn(2, 2 * J.TINY_DIM, generator=gen(6)), 8
    b["source"], b["embodiment"], (B, A, D) = ["x"] * 4, ["franka"] * 4, b["actions"].shape
    b["action_mask"], b["action_valid"] = torch.ones(B, A, dtype=torch.bool), torch.ones(B, A, dtype=torch.bool)
    monkeypatch.setattr(J, "with_targets", lambda b, enc: dict(b, jepa_ok=torch.ones(len(b["actions"]), 2, dtype=torch.bool),
                                                               jepa_delta=(b["actions"][:, 0, :2] @ mix).view(-1, 2, 1, J.TINY_DIM).expand(-1, -1, ROWS, -1)))
    chunks = lambda b, g: V.mask_dims(torch.randn(len(b["state"]), 1, D, generator=g).expand(-1, A, -1), b)          # one motion a chunk
    b["actions"], rep = chunks(b, gen(5)), lambda x: x.repeat_interleave(N, 0)
    many = {k: rep(b[k]) for k in ("state", "act_pos", "action_valid", "action_mask", "action_dim_mask", "kind", "read_mask")}
    m, g = build(joint=False, lm=0, awake=False), gen(7)
    with torch.no_grad():
        ctx = prefix(m, b)
    ctx = dict(kv=[(rep(x), rep(y)) for x, y in ctx["kv"]], rope=tuple(rep(x) for x in ctx["rope"]), read_mask=rep(ctx["read_mask"]))
    opt, on = torch.optim.AdamW([*m.jepa.parameters(), *m.expert.parameters()], lr=1e-2), torch.arange(B * N) % 2 == 0
    for _ in range(400):
        c = dict(many, actions=chunks(many, g), jepa_open=~on, jepa_clean=on, jepa_blind=on & (torch.arange(B * N) % 4 == 0))
        o = m.flow_terms(ctx, J.with_targets(c, None), g)
        opt.zero_grad()
        o["jepa_sum"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    got = J.validate(m, [b], enc, "cpu", contextlib.nullcontext(), Share(), steps=2, clean=True)
    print({k: got[k] for k in got if "clean" in k or "blind" in k or "cond" in k or k == "jepa_fvu"})
    assert got["jepa_action_cond_gap"] > 0.5 and got["jepa_action_cond_gap_blind"] > 0.5 and got["jepa_fvu_clean_own"] < 0.9 and got["jepa_fvu_blind_own"] < 0.9 and got["jepa_fvu"] > 0.9
    assert abs(got["jepa_action_cond_share"] - got["jepa_action_cond_gap"] / (1 - got["jepa_fvu_clean_own"])) < 1e-3


def test_all_three_learn(raws, enc):
    """120 steps on four samples: the queries and the rows explain most of the change, and the joint prediction is nearer to its own future than a copy of now is."""
    m, b = build(awake=False).train(), J.with_targets(collate(raws), enc, joint=True)
    b.update(jepa_open=torch.tensor([False, True, False, True]), jepa_clean=torch.tensor([True, False, True, False]), jepa_blind=torch.tensor([True, False, False, False]))
    opt, log = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0), []
    for _ in range(120):
        c = ask(m, b, torch.tensor([True, False, True, False]))
        o = forward(m, c)[0]
        o.update(J.lm_terms(c, 0.5))
        log.append(J.shares({k: float(torch.as_tensor(o[k]).detach()) for k in J.KEYS + J.JOINT_KEYS + J.CLEAN_KEYS + J.LM_KEYS}))
        opt.zero_grad()
        (o["jepa_sum"] + o["jepa_joint_sum"] + o["jepa_lm_sum"]).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    a, z = log[0], log[-1]
    print({k: (a[k], z[k]) for k in z if k in a})
    assert a["jepa_fvu"] == a["jepa_lm_fvu"] == 1.0 and abs(a["jepa_joint_loss"] - 1) < 0.1 and z["jepa_fvu"] < 0.5 and z["jepa_lm_fvu"] < 0.5
    assert z["jepa_joint_loss"] < 0.5 * a["jepa_joint_loss"] and all(math.isfinite(v) for r in log for v in r.values())


# ---------- 6. serving ----------
ARM = dict(state=[[-100.0] * 5, [100.0] * 5], gripper_state=[0.0, 100.0], gripper_action=[0.0, 100.0])


@parametrize("flags", [{}, dict(skip_unused_value=1), dict(compile_flow=1)])
def test_serving_is_the_same(raws, tmp_path, monkeypatch, flags):
    """sim_server.py on a checkpoint trained with the three flags and on one with the same policy weights trained without: every field of the answer to the last
    bit, plain and with fast_serve.py's faster calls. No query, joint head, clean copy or V-JEPA 2 runs, and no pass has a token more."""
    import sim_server as SS
    import test_fast_serve as TF

    def never(*a, **k):
        raise AssertionError("the policy server ran a part that only trains")
    for at, name in ((J.JepaEncoder, "__init__"), (J.LmQueries, "ask"), (J.Ask, "start"), (FL.Behind, "__init__"), (J.JepaRows, "predict_joint"), (J.JepaRows, "terms")):
        monkeypatch.setattr(at, name, never)
    for name in ("with_targets", "joint_terms", "lm_terms", "clean_rows", "lm_gradients"):
        monkeypatch.setattr(J, name, never)
    args = dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2, wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT, jepa_future=1, jepa_tokens=ROWS, jepa_look=1,
                jepa_model=J.DEFAULT_MODEL, video=False, no_video=True, video_all=1, so100_relative=True, so100_scale=[58, 98.2, 94.1, 67.9, 61.5], so100_degrees=[1.1, 1.0, 0.968, 0.95, 1.6],
                so100_arm=dict(old=ARM, new=ARM), fast_settings=None)
    more = dict(jepa_joint=0.5, jepa_lm_queries=0.1, jepa_lm_layer=2, jepa_clean_action=0.25, jepa_blind_text=0.5)
    m, got = T2.wake(build()), {}
    for name, a, w in (("with", args | more, m.state_dict()), ("without", args, {k: v for k, v in m.state_dict().items() if not k.startswith(J.LATER)})):
        torch.save(dict(model=w, args=a, step=7), tmp_path / f"{name}.pt")
        p = T2._policy(tmp_path / f"{name}.pt", robot="so101", so100_arm="degrees", **flags)
        assert (p.vla.jepa_lm is None, p.vla.jepa.joint is None) == ((name == "without",) * 2)
        sizes = []
        hooks = [p.vla.expert.register_forward_pre_hook(lambda _, i, k: sizes.append(("expert", i[1].shape[1])), with_kwargs=True),
                 p.vla.lm.register_forward_pre_hook(lambda _, i, k: sizes.append(("lm", i[0].shape[1], len(k.get("reads") or ()))), with_kwargs=True)]
        got[name] = (TF.answers(p), sizes, {k: v for k, v in p.info.items() if k not in ("load_seconds", "ckpt")})
        [h.remove() for h in hooks]
    (x, n, i), (y, k, j) = got["with"], got["without"]
    TF.same(x, y)
    assert n == k and len(n) >= 3 and TF.apart(x, y) == 0.0
    print({q: (i.get(q), j.get(q)) for q in set(i) | set(j) if i.get(q) != j.get(q)})


def test_no_future_frame_reaches_a_served_action(raws, enc):
    """The served chunk (the Euler steps of the training forward) with one set of future frames in the batch, with another and with none: exactly the same."""
    m, b = T2.wake(build()), collate(raws)
    other = dict(b, video_frames=torch.randint(0, 256, b["video_frames"].shape, dtype=torch.uint8, generator=gen()))
    noise, out = torch.randn(b["actions"].shape, generator=gen(4)), []
    with torch.no_grad():
        for c in (J.with_targets(b, enc, joint=True), J.with_targets(other, enc, joint=True), {k: v for k, v in b.items() if not k.startswith("video_") and k != "has_video"}):
            out.append(V.S1.sample_actions(V._Velocity(m, c), prefix(m, c), noise, steps=4))
    assert float((out[0] - out[1]).abs().max()) == float((out[0] - out[2]).abs().max()) == 0.0


# ---------- 7. a run that switches them on halfway ----------
def handed_over(half, args, weight_decay):
    """fit_parts() alone, without a step: a model, an optimiser and an average filled from the checkpoint. Checks that all that both have is the checkpoint's
    and that AdamW steps on."""
    import train as T
    m = V.build_from_args(args, weights="random")
    opt = torch.optim.AdamW(T.MG.optimizer_groups(T.groups_of(m)[0], T.decay_ids(m), weight_decay), betas=(0.9, 0.95))
    ck, said = J.fit_parts(half, m, opt)
    assert ck["model"].keys() == m.state_dict().keys()
    V.load_weights(m, ck["model"])
    T.MG.load_opt(opt, ck["opt"])
    now, was = m.state_dict(), half["model"]
    assert all(torch.equal(now[k], was[k]) for k in now if k in was) and all(torch.equal(ck["eval_ema"]["shadow"][k], half["eval_ema"]["shadow"][k]) for k in ck["eval_ema"]["shadow"] if k in was)
    new = {k for k in now if k not in was}
    assert all(torch.equal(ck["eval_ema"]["shadow"][k], now[k].float()) for k in new)
    old = V.build_from_args(half["args"], weights="random")
    o = torch.optim.AdamW(T.MG.optimizer_groups(T.groups_of(old)[0], T.decay_ids(old), weight_decay), betas=(0.9, 0.95))
    T.MG.load_opt(o, half["opt"])
    a, b = ({n: x.state[p] for n, p in y.named_parameters() if p in x.state} for x, y in ((o, old), (opt, m)))
    assert set(b) == {k for k in a if k in now} and all(torch.equal(a[k][x], b[k][x]) for k in b for x in ("step", "exp_avg", "exp_avg_sq")) and not new & set(b)
    assert [(g["name"], g["weight_decay"], g["lr"]) for g in opt.param_groups] == [(g["name"], g["weight_decay"], g["lr"]) for g in o.param_groups]
    for g in opt.param_groups:
        g["lr"] = 1e-4
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    own = dict(m.named_parameters())
    assert all(float(opt.state[own[k]]["step"]) == 1 for k in new & set(own)) and float(opt.state[own["expert.action_in.weight"]]["step"]) > 1
    return m, new, said


@parametrize("ref", ["before", "live"])
def test_joint_and_queries_start_halfway(runs, request, ref):
    """A checkpoint of the code before the flags, and one of the live run's code, goes on with --jepa-joint 0.5 --jepa-lm-queries 0.1. Refused without
    --allow-resume-changes; with it only the new parts are new, their weights grow from 0 from that step, every number is finite, the new parts and the LM train,
    and the same command later is a plain resume: stopped and gone on is the run in one piece, bit for bit. Switched off again, the parts go and the rest stays."""
    old, flags = request.getfixturevalue(ref), ("--steps", "8", "--val-every", "4", "--quality-start", "9", "--jepa-lm-warmup", "4", *NEW, *JEPA)
    base = ("--steps", "8", "--val-every", "4", "--quality-start", "9", *JEPA)
    add = ("--jepa-joint", "0.5", "--jepa-lm-queries", "0.1")
    _, _, half = runs(f"{ref}-half", *base, "--stop-at", "3", old=old, **V2)
    assert not TJ.LATER & set(half["args"]) and ("jepa_bidir" in half["args"]) == (ref == "before") and not any(k.startswith(J.LATER) for k in half["model"])
    said = runs(f"{ref}-refused", *flags, *add, copy=f"{ref}-half", fail=True, **V2)
    assert "jepa_joint=0, not 0.5, which starts here" in said and "jepa_lm_queries=0, not 0.1, which starts here" in said and "--allow-resume-changes" in said and "Traceback" not in said
    out, rows, on = runs(f"{ref}-on", *flags, *add, "--allow-resume-changes", copy=f"{ref}-half", **V2)
    assert "resumed from step 3" in out and "at step 3, the joint target's head and the LM's queries start new" in out and "start again" not in out
    a, log = on["args"], {r["step"]: r for r in rows if "jepa_fvu" in r}
    assert (on["step"], a["jepa_joint"], a["jepa_lm_queries"], a["jepa_joint_from"], a["jepa_lm_from"], a["jepa_from"]) == (8, 0.5, 0.1, 3, 3, 0)
    assert [log[k].get("jepa_lm_weight") for k in range(1, 9)] == [None] * 3 + [0.025, 0.05, 0.075, 0.1, 0.1]
    assert [log[k].get("jepa_joint_share") for k in range(1, 9)] == [None] * 3 + [0.25, 0.5, 0.5, 0.5, 0.5] and [log[k]["jepa_open"] for k in (3, 4, 8)] == [0.85] * 3
    assert all({"jepa_joint_loss", "jepa_joint_cos", "jepa_joint_copy_cos", "jepa_lm_loss", "jepa_lm_fvu"} <= log[k].keys() for k in range(4, 9)) and log[4]["jepa_lm_fvu"] == 1.0
    assert all(x in out for x in ("jepa_joint_swap_cos", "jepa_lm_grad_cos", "from the LM:"))
    lost = lambda x, at="": [p for k, v in (x.items() if isinstance(x, dict) else enumerate(x)) for p in lost(v, f"{at}/{k}")] if isinstance(x, (dict, list)) else [at] * (isinstance(x, float) and not math.isfinite(x))
    print("not finite:", lost(rows))
    assert not [p for p in lost(rows) if "jepa" in p or "loss" in p]
    assert all(torch.isfinite(v).all() for v in on["model"].values() if v.is_floating_point()) and on["model"]["jepa_lm.change.weight"].abs().max() > 0
    # the first step after the resume is, for every old part's loss, the one of a run that went on without them
    _, plain, _ = runs(f"{ref}-plain", *base, copy=f"{ref}-half", **V2)
    first = {r["step"]: r for r in plain if "jepa_fvu" in r}[4]
    assert all(first["loss"][k] == log[4]["loss"][k] for k in first["loss"]) and first["jepa_fvu"] == log[4]["jepa_fvu"]
    runs(f"{ref}-part", *flags, *add, "--allow-resume-changes", "--stop-at", "5", copy=f"{ref}-half", **V2)
    out, _, again = runs(f"{ref}-again", *flags, *add, copy=f"{ref}-part", **V2)
    assert "resumed from step 5" in out and "start new" not in out and again["args"]["jepa_lm_from"] == 3
    assert all(differs(again[k], on[k]) == [] for k in ("model", "opt", "eval_ema"))
    for wd in (0.0, a["weight_decay"] or 0.01):
        if wd == a["weight_decay"]:
            m, new, _ = handed_over(half, a, wd)
            assert new == {k for k in m.state_dict() if k.startswith(J.LATER)} and len(new) == 14
    if ref == "before":
        said = runs("drop-refused", *base, copy="before-part", fail=True, **V2)
        assert "jepa_lm_queries=0.1, not 0, which ends here" in said
        out, _, off = runs("drop", *base, "--allow-resume-changes", copy="before-part", **V2)
        assert "the joint target's head and the LM's queries end here (14 weights)" in out and not any(k.startswith(J.LATER) for k in [*off["model"], *off["eval_ema"]["shadow"]]) and off["step"] == 8
        out, _, one = runs("drop-one", *flags, "--jepa-joint", "0.5", "--allow-resume-changes", copy="before-part", **V2)
        assert "the LM's queries end here" in out and {k for k in one["model"] if k.startswith(J.LATER)} == {f"jepa.joint.{k}" for k in ("0.weight", "1.weight", "1.bias", "3.weight", "3.bias")}


@parametrize("ref", ["before", "live"])
def test_clean_actions_start_halfway(runs, request, ref):
    """--jepa-clean-action 0.25 from a checkpoint of the code before: no weight is new, the log and validation have the clean samples, and a stop and a resume are
    the run in one piece."""
    old, base = request.getfixturevalue(ref), ("--steps", "6", "--val-every", "3", "--quality-start", "9", "--flow-draws", "4", *JEPA)
    add = ("--jepa-clean-action", "0.25")
    _, _, half = runs(f"clean-{ref}-half", *base, "--stop-at", "2", old=old, **V2)
    said = runs(f"clean-{ref}-refused", *base, *add, copy=f"clean-{ref}-half", fail=True, **V2)
    assert "jepa_clean_action=0, not 0.25, which starts here" in said and "--allow-resume-changes" in said
    out, rows, on = runs(f"clean-{ref}-on", *base, *add, "--allow-resume-changes", copy=f"clean-{ref}-half", **V2)
    assert "resumed from step 2" in out and "start new" not in out and on["model"].keys() == half["model"].keys() and on["step"] == 6
    steps = [r for r in rows if r.get("step", 0) > 2 and "jepa_fvu" in r]
    assert len(steps) == 4 and any("jepa_fvu_clean" in r for r in steps) and all(x in out for x in ("jepa_fvu_clean_own", "jepa_action_cond_gap", "jepa_fvu_blind_own"))
    assert all(torch.isfinite(v).all() for v in on["model"].values() if v.is_floating_point())
    runs(f"clean-{ref}-part", *base, *add, "--allow-resume-changes", "--stop-at", "4", copy=f"clean-{ref}-half", **V2)
    _, _, again = runs(f"clean-{ref}-again", *base, *add, copy=f"clean-{ref}-part", **V2)
    assert all(differs(again[k], on[k]) == [] for k in ("model", "opt", "eval_ema"))


def test_the_live_command(runs, live):
    """A checkpoint of the live run's code with the live run's own options (wrist views, four draws, two backward passes, no recomputed layer, the attention without a
    mask tensor or padding) goes on here with the joint target and the queries, and from there with the clean actions too."""
    flags = ("--steps", "7", "--val-every", "3", "--quality-start", "9", "--wrist", "1", "--wrist-dropout", "0.05", "--flow-draws", "4", "--tau-strata", "1", "--two-backward", "1",
             "--fast-experts", "1", "--fuse-vision", "1", "--no-expert-checkpointing", "--lm-checkpoint-skip", "3", "--device-prefetch", "1", "--sparse-last-lm", "1", "--varlen-lm", "1",
             "--wan-prefetch", "0", "--reasoning", "0", "--eval-ema-every", "50", "--so100-state-jitter", "1", "--demo-wrong-text-rate", "0.03", "--grad-diag-every", "0", *JEPA)
    add = ("--jepa-joint", "0.5", "--jepa-lm-queries", "0.1")
    runs("cmd-half", *flags, "--stop-at", "2", old=live, **V2)
    out, rows, on = runs("cmd-on", *flags, *add, "--allow-resume-changes", "--stop-at", "5", copy="cmd-half", **V2)
    assert "resumed from step 2" in out and "start new" in out and on["step"] == 5 and all("jepa_lm_loss" in r for r in rows if "jepa_fvu" in r and r["step"] > 2)
    said = runs("cmd-more-refused", *flags, *add, "--jepa-clean-action", "0.5", copy="cmd-on", fail=True, **V2)
    assert "jepa_clean_action=0, not 0.5, which starts here" in said
    out, rows, end = runs("cmd-more", *flags, *add, "--jepa-clean-action", "0.5", "--allow-resume-changes", copy="cmd-on", **V2)
    assert "start new" not in out and end["step"] == 7 and end["args"]["jepa_lm_from"] == 2 and "jepa_action_cond_gap_blind" in out
    assert all(torch.isfinite(v).all() for v in end["model"].values() if v.is_floating_point())


ALL = ("--jepa-joint", "0.5", "--jepa-lm-queries", "0.1", "--jepa-lm-warmup", "2", *NEW, "--jepa-clean-action", "0.5")


def test_two_backward_and_two_gpus(runs):
    """All three in a new run: --two-backward 1 is the same run up to rounding, and two processes give one's losses. A checkpoint of two processes without the flags
    goes on with them there."""
    flags = ("--steps", "4", "--val-every", "0", "--quality-start", "99", *JEPA)
    _, one, a = runs("all-one", *flags, *ALL, **V2)
    _, two, b = runs("all-two", *flags, *ALL, "--two-backward", "1", **V2)
    _, dist, c = runs("all-ranks", *flags, *ALL, "--two-backward", "1", procs=2, **V2)
    log = lambda rows: [r for r in rows if "jepa_fvu" in r]
    for other in (two, dist):
        assert len(log(one)) == len(log(other)) == 4
        for x, y in zip(log(one), log(other)):
            assert all(abs(x["loss"][k] - y["loss"][k]) < 1e-3 * max(1, abs(x["loss"][k])) for k in x["loss"] if k != "flow" or other is two)
            assert all(abs(x[k] - y[k]) < 2e-4 for k in ("jepa_fvu", "jepa_lm_loss", "jepa_lm_fvu", "jepa_lm_weight")), (x, y)
            assert all(abs(x[k] - y[k]) < (2e-4 if other is two or x["step"] == 1 else 5e-3) for k in ("jepa_joint_loss", "jepa_joint_cos")), (x, y)          # the flow noise moves the expert
    assert max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) for k in a["model"]) < 1e-5
    assert c["model"].keys() == a["model"].keys() and c["model"]["jepa_lm.change.weight"].abs().sum() > 0
    with pytest.raises(AssertionError):          # and it does train the LM: without its loss the LM ends elsewhere
        _, _, d = runs("all-but", *flags, *[x for i, x in enumerate(ALL) if i not in (2, 3, 4, 5, 6, 7)], **V2)
        assert torch.equal(a["model"]["lm.hf.model.layers.0.mlp.down_proj.weight"], d["model"]["lm.hf.model.layers.0.mlp.down_proj.weight"])
    with pytest.raises(FileNotFoundError):          # it stops as told, with its checkpoint (a folder of shards) and no final.pt
        runs("ranks-half", *flags, "--stop-at", "2", procs=2, **V2)
    out, rows, on = runs("ranks-on", *flags, *ALL, "--allow-resume-changes", copy="ranks-half", procs=2, **V2)
    assert "resumed from step 2" in out and "at step 2, the joint target's head and the LM's queries start new" in out and {k for k in on["model"] if k.startswith(J.LATER)}
    assert [r.get("jepa_lm_weight") for r in log(rows)] == [None, None, 0.05, 0.1]


def test_with_the_faster_paths(runs):
    """All three with the options a long run has: recomputed layers, --sparse-last-lm, --fast-experts, four draws; and with a backbone that freezes halfway, after which
    the queries stop with it."""
    flags = ("--steps", "4", "--val-every", "0", "--quality-start", "99", "--flow-draws", "4", "--two-backward", "1", *JEPA, *ALL)
    _, plain, a = runs("paths-plain", *flags, **V2)
    _, fast, b = runs("paths-fast", *flags, "--sparse-last-lm", "1", "--fast-experts", "1", **V2)
    assert max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) for k in a["model"]) < 1e-5
    out, rows, c = runs("paths-freeze", *flags, "--freeze-backbone-at", "2", **V2)
    log = [r for r in rows if "jepa_fvu" in r]
    assert [r["jepa_lm_weight"] for r in log] == [0.05, 0.1, 0.0, 0.0] and ["jepa_lm_loss" in r for r in log] == [True, True, False, False] and all("jepa_joint_loss" in r for r in log)


@parametrize("flags,why", [(("--jepa-clean-action", "0.25", "--jepa-bidir", "0.5"), "--jepa-clean-action with --jepa-bidir"), (("--jepa-joint", "1.5"), "a share, 0 to 1"),
                           (("--jepa-clean-action", "nan"), "a share, 0 to 1"), (("--jepa-blind-text", "-1"), "a share, 0 to 1"), (("--jepa-lm-hide-fast", "2"), "a share, 0 to 1"),
                           (("--jepa-lm-queries", "-0.1"), "0 or more"), (("--jepa-lm-queries", "nan"), "0 or more"), (("--jepa-lm-warmup", "-1"), "0 or more"), (("--jepa-lm-layer", "0"), "a layer's number"),
                           (("--jepa-future", "0", "--jepa-joint", "0.5"), "--jepa-joint needs --jepa-future 1"), (("--jepa-future", "0", "--jepa-lm-queries", "0.1"), "--jepa-lm-queries needs --jepa-future 1"),
                           (("--jepa-future", "0", "--jepa-clean-action", "0.1"), "--jepa-clean-action needs --jepa-future 1"), (("--jepa-lm-queries", "0.1", "--lm", "granite"), "needs a Qwen3 LM"),
                           (("--jepa-target-layer", "24"), "1 to 23, or 0"), (("--jepa-target-layer", "-1"), "1 to 23, or 0"),
                           (("--jepa-future", "0", "--jepa-target-layer", "12"), "--jepa-target-layer needs --jepa-future 1"), (("--jepa-future", "0", "--jepa-steps", "4,8"), "--jepa-steps needs --jepa-future 1"),
                           *[(("--jepa-steps", x), "growing whole numbers of steps") for x in ("4", "4,8,12", "0,8", "8,4", "4,4", "4.5,8", "a,b", ",")],
                           (("--jepa-steps", "4,8", "--v2-data", "v2_frames:source"), "OPI_V2_VIDEO_SECONDS")])
def test_refused(flags, why, capsys):
    import train as T
    with pytest.raises(SystemExit):
        T.parse_args(["--stage", "2b", "--recipe", "v2", "--no-video", "--jepa-future", "1", *flags])
    assert why in capsys.readouterr().err


def test_guards_in_the_model(raws):
    """Both ways of reading actions at once stop in the model too; so does a loss asked for before the LM ran. All flags are off by default."""
    import train as T
    m, b = build(), dict(collate(raws), jepa_clean=yes(), jepa_blind=yes(), jepa_bidir=yes())
    with torch.no_grad(), pytest.raises(ValueError, match="not both"):
        m.jepa_pass(prefix(m, b), b["actions"], torch.ones(4), b)
    with pytest.raises(RuntimeError, match="has not run"):
        ask(m, b)["jepa_lm"].take()
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--no-video", "--jepa-future", "1"])
    assert (a.jepa_joint, a.jepa_lm_queries, a.jepa_clean_action) == (0.0, 0.0, 0.0) and set(J.settings(a)) == {"tokens", "dim", "look"} and J.keys(a) == J.KEYS
    assert (a.jepa_target_layer, a.jepa_steps) == (0, "")
    assert re.fullmatch(r"\(.*\)", str(J.check_resume(a, {**vars(a)})[0:2]).replace("[", "(").replace("]", ")")) and J.check_resume(a, vars(a)) == ([], [])


# ---------- 8. --jepa-target-layer and --jepa-steps ----------
def at_layer(n):
    return J.JepaEncoder(J.DEFAULT_MODEL, 64, "cpu", tiny=True, layer=n)


def test_target_layer(raws, tmp_path, monkeypatch):
    """--jepa-target-layer 12: the state after the encoder's 12th layer, from 12 layers' work, for single frames and for the clips of --jepa-joint alike."""
    import time
    from transformers import VJEPA2Model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        whole = VJEPA2Model._from_config(J.tiny_config(J.LAYERS), attn_implementation="sdpa").encoder.eval().requires_grad_(False)
    e = at_layer(12)
    assert len(whole.layer) == 24 and len(e.net.layer) == 12 and isinstance(e.net.layernorm, torch.nn.Identity) and "layer 12 of 24" in e.describe()
    kept = lambda net: sum(p.numel() for p in net.layer.parameters())
    assert kept(e.net) * 2 == kept(whole) and e.params == sum(p.numel() for p in e.net.parameters())
    b = collate(raws)
    f = b["video_frames"]
    clips = f[:, torch.tensor(J.CLIPS)].flatten(0, 1)
    x = clips.movedim(-1, -3).float() / 255
    x = (x - torch.tensor(J.MEAN)[:, None, None]) / torch.tensor(J.STD)[:, None, None]
    states = whole(pixel_values_videos=x, output_hidden_states=True).hidden_states
    assert torch.equal(e.features(clips), states[12]) and not torch.equal(states[12], states[24])
    z = F.layer_norm(states[12], (J.TINY_DIM,)).unflatten(1, (8, 2, 8, 2)).mean((2, 4)).flatten(1, 2).unflatten(0, (len(f), 5))
    one, t = J.with_targets(b, e), J.with_targets(b, e, joint=True)
    rows = b["video_rows"]
    assert t["jepa_delta"].shape == t["jepa_both"].shape == (4, 2, ROWS, J.TINY_DIM) and torch.allclose(one["jepa_delta"], t["jepa_delta"], atol=1e-5)
    assert all(torch.allclose(got[rows], want, atol=1e-5) for got, want in ((t["jepa_delta"], z[:, 1:3] - z[:, :1]), (t["jepa_both"], z[:, 3:]), (t["jepa_now"], z[:, :1])))
    # half the layers run, and the clock says so too
    ran = []
    for net in (whole, e.net):
        for m in net.layer:
            m.register_forward_hook(lambda *_: ran.append(1))
        net(pixel_values_videos=x[:4])
        ran.append(0)
    assert ran == [1] * 24 + [0] + [1] * 12 + [0]

    def least(net, n=5):
        out = []
        for _ in range(n):
            t0 = time.perf_counter()
            net(pixel_values_videos=x)
            out.append(time.perf_counter() - t0)
        return min(out)
    slow, quick = least(whole), least(e.net)
    print(f"24 layers {slow:.3f} s, 12 layers {quick:.3f} s")
    assert quick < 0.8 * slow
    for n in (-1, 24, 30):
        with pytest.raises(ValueError, match="1 to 23, or 0 for the last"):
            at_layer(n)
    assert len(at_layer(0).net.layer) == 2 and isinstance(at_layer(0).net.layernorm, torch.nn.LayerNorm)
    # from a file, as the real weights come in
    torch.manual_seed(5)
    net = VJEPA2Model._from_config(J.tiny_config(J.LAYERS), attn_implementation="sdpa").eval()
    net.save_pretrained(tmp_path / "v")
    monkeypatch.setitem(J.MODELS, str(tmp_path / "v"), dict(revision="main", dim=J.TINY_DIM, licence="mit"))
    with torch.no_grad():
        want = net.encoder(pixel_values_videos=x, output_hidden_states=True).hidden_states[12]
    assert torch.equal(J.JepaEncoder(str(tmp_path / "v"), 64, "cpu", layer=12).features(clips), want)


def test_target_layer_trains_every_part(raws):
    """With --jepa-joint and --jepa-lm-queries: both heads and the queries learn from layer 12, and the action loss still stops at the LM."""
    m, b = build(), J.with_targets(collate(raws), at_layer(12), joint=True)
    c = ask(m, b)
    o, _, _ = forward(m, c)
    o.update(J.lm_terms(c, 0.5))
    assert all(math.isfinite(float(o[k].detach())) and float(o[k].detach()) > 0 for k in ("jepa_sum", "jepa_joint_sum", "jepa_lm_sum"))
    g = grads(m, 0.5 * o["jepa_sum"] + 0.5 * o["jepa_joint_sum"] + o["jepa_lm_sum"])
    assert all(any(k.startswith(x) and float(v.abs().max()) > 0 for k, v in g.items()) for x in ("jepa.head.", "jepa.joint.", "jepa_lm.query", "jepa_lm.change", "jepa_lm.joint", "lm.", "vision."))


def test_target_layer_in_a_run(runs, before):
    """The checkpoint keeps the layer. The same command goes on, bit for bit; another layer is refused, with --allow-resume-changes too, and also from a checkpoint of the
    code before the flag, whose targets were the last layer's."""
    import stage5 as S5
    import train as T
    flags = ("--steps", "4", "--val-every", "2", "--quality-start", "9", "--jepa-joint", "0.5", "--jepa-lm-queries", "0.1", "--jepa-clean-action", "0.25", *NEW, *JEPA)
    out, rows, on = runs("layer", *flags, "--jepa-target-layer", "12", **V2)
    log = [r for r in rows if "jepa_fvu" in r]
    assert "layer 12 of 24" in out and on["args"]["jepa_target_layer"] == 12 and len(log) == 4 and all({"jepa_joint_loss", "jepa_lm_fvu"} <= r.keys() for r in log)
    assert all(torch.isfinite(v).all() for v in on["model"].values() if v.is_floating_point())
    assert "0.6375 of all samples with actions" in out and [(r["jepa_open"], r["jepa_open_all"]) for r in log] == [(0.0, 0.0), (0.425, 0.3187), (0.85, 0.6375), (0.85, 0.6375)]
    runs("layer-half", *flags, "--jepa-target-layer", "12", "--stop-at", "2", **V2)
    _, _, again = runs("layer-on", *flags, "--jepa-target-layer", "12", copy="layer-half", **V2)
    assert all(differs(again[k], on[k]) == [] for k in ("model", "opt", "eval_ema"))
    for name, more in (("last", ()), ("other", ("--jepa-target-layer", "14", "--allow-resume-changes"))):
        said = runs(f"layer-{name}", *flags, *more, copy="layer-half", fail=True, **V2)
        assert "jepa_target_layer=12 (layer 12 of V-JEPA 2), not" in said and "another size" in said and "use a new --run-id" in said and "Traceback" not in said
    short = ("--steps", "4", "--val-every", "2", "--quality-start", "9", *JEPA)
    runs("layer-old", *short, "--stop-at", "2", old=before, **V2)
    said = runs("layer-old-12", *short, "--jepa-target-layer", "12", "--allow-resume-changes", copy="layer-old", fail=True, **V2)
    assert "jepa_target_layer=0 (the last layer of V-JEPA 2), not 12" in said and "Traceback" not in said
    # an older checkpoint and the last layer still, with the two parts that have weights
    out, _, more = runs("layer-old-0", *flags[:6], *flags[6:10], *NEW, *JEPA, "--allow-resume-changes", copy="layer-old", **V2)
    assert "start new" in out and more["args"]["jepa_target_layer"] == 0 and more["step"] == 4
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--no-video", "--jepa-future", "1", "--jepa-target-layer", "12"])
    was = {k: v for k, v in vars(a).items() if k != "jepa_target_layer"}
    with pytest.raises(ValueError, match="another layer's changes have another size"):
        J.check_resume(a, was)
    assert J.check_resume(a, vars(a)) == ([], [])
    # nor by the other door, --init-weights
    assert S5.settings_problems(was, vars(a)) == ["jepa_target_layer=0, not 12"] and S5.settings_problems(vars(a), vars(a)) == []


def test_steps(raws, enc):
    """--jepa-steps 4,8 on --v2-data bridge: the frames, times and episode ends of steps 4 and 8; without it the loader's 5 and 10; the mix is left alone."""
    assert J.steps_of("") == () and J.steps_of("4,8") == J.steps_of(" 4, 8") == (4, 8)
    for steps, want in (((), (5, 10)), ((4, 8), (4, 8))):
        s = J.as_frames(T2.source(), steps)
        s.latents, s.augment = J.FrameTargets(), None
        s.image = lambda i: np.full((256, 256, 3), int(i) % 251, np.uint8)          # the smoke episodes stand still: a picture that says its own row
        f, n = s.f, 0
        for i in range(0, len(f.ep), 7):
            r, at = s.get(i), np.flatnonzero(f.ep == f.ep[i])
            j, end = i - at[0], len(at) - 1
            assert np.allclose(r["future_seconds"], np.array(want) / s.fps) and r["video_valid"].tolist() == [j + k <= end for k in want]
            assert [int(x[0, 0, 0]) for x in r["video_frames"][1:]] == [int(at[min(j + k, end)]) % 251 for k in want]
            n += bool(r["video_valid"].all())
        assert n > 0
    mix = T2._v2_loader_mix()
    i = T2._first_rows(mix, "bridge", lambda r: r["has_video"])[0]
    was = mix.get(i, 5)["future_seconds"]
    assert J.as_frames(mix, (1, 2)) is mix and np.array_equal(mix.get(i, 5)["future_seconds"], was)


def test_steps_in_a_run(runs, before):
    """--v2-data bridge without the flag is the run of the code before, bit for bit; with 4,8 the prediction has other frames, the checkpoint keeps the steps, and a resume
    with others needs --allow-resume-changes."""
    flags = ("--steps", "4", "--val-every", "2", "--quality-start", "9", *JEPA)
    _, was, old = runs("steps-was", *flags, old=before)
    plain, now, new = runs("steps-now", *flags)
    assert [without(r) for r in was] == [without(r) for r in now] and differs(old, new) == []
    out, rows, on = runs("steps-on", *flags, "--jepa-steps", "4, 8", "--jepa-target-layer", "12")
    assert "the loader's are now (4, 8) steps ahead, in validation (4, 8)" in out and "future, frames" not in plain and on["args"]["jepa_steps"] == "4,8" and "jepa_steps_" not in on["args"]
    runs("steps-half", *flags, "--stop-at", "2")
    said = runs("steps-refused", *flags, "--jepa-steps", "4,8", copy="steps-half", fail=True)
    assert "jepa_steps=none, not 4,8" in said and "--allow-resume-changes" in said
    _, _, end = runs("steps-switch", *flags, "--jepa-steps", "4,8", "--allow-resume-changes", copy="steps-half")
    assert end["step"] == 4 and end["args"]["jepa_steps"] == "4,8"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
