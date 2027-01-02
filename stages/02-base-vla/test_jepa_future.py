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
"""Tests of --jepa-future (jepa_future.py; V2.md, section 5n): the rows that predict what changes next as a frozen V-JEPA 2 sees it, and the
action tokens that read them. Small random models and made-up data on the CPU; no weights of V-JEPA 2 or Wan are read.

  uv run stages/02-base-vla/test_jepa_future.py

"Before" is the code of $OPI_JEPA_REF (default REF), the last one without the flag; "blind" that of $OPI_JEPA_BLIND_REF (default BLIND), the last
one whose rows do not look at the picture (--jepa-look 0); "oneway" that of $OPI_JEPA_ONEWAY_REF (default ONEWAY), the last one whose rows never read an
action (--jepa-bidir 0).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jepa_future as J  # noqa: E402
import test_v2 as T2  # noqa: E402
import smoke_data  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402
from common import normalise_instruction  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF, BLIND = os.environ.get("OPI_JEPA_REF", "207608b"), os.environ.get("OPI_JEPA_BLIND_REF", "d4e3beb")
ONEWAY = os.environ.get("OPI_JEPA_ONEWAY_REF", "45918d7")
CLOCK = {"time", "step_s", "data_wait_s", "samples_per_s", "video_encode_s", "host_ram_gb"}          # and every "..._seconds"
S = T2.S_WRIST
gen = lambda s=3: torch.Generator().manual_seed(s)


# ---------- models and batches ----------
def build(on=True, seed=0, awake=False, look=True):
    """The tiny model; awake: the prediction's last layer has left its zeros."""
    torch.manual_seed(seed)
    m = V.build(T2.LM, "2b", weights="random", tiny=True, seed=seed, v2=S, jepa=dict(tokens=64, dim=J.TINY_DIM, look=look) if on else None).eval()
    if awake:
        with torch.no_grad():
            m.jepa.head[2].weight.copy_(torch.randn(m.jepa.head[2].weight.shape, generator=gen()) * 0.1)
    return m


@fixture(scope="module")
def enc():
    return J.JepaEncoder(J.DEFAULT_MODEL, 64, "cpu", tiny=True)


@fixture(scope="module")
def raws():
    """Four samples of the v2 loader (Bridge, Fractal, DROID, SO-100) with their future frames, one of them past its episode's end."""
    smoke_data.make_root(T2.DATA)                   # a fresh checkout has no smoke data yet: make it here, not only in a later fixture
    smoke_data.make_v2_root(T2.DATA)
    mix = T2._v2_loader_mix()
    out = [mix.get(T2._first_rows(mix, n, lambda r: r["has_video"] and r["video_valid"].all())[0]) for n in ("bridge", "fractal", "droid")]
    out.append(mix.get(T2._first_rows(mix, "so100_v1", lambda r: r["has_video"] and r["video_valid"].tolist() == [True, False])[0]))
    return [T2.with_wrist(r, i) for i, r in enumerate(out)]


def collate(raws, rng=None):
    return W.collate([W.v2_example(T2.prompter(), r, S, rng) for r in raws])


def forward(m, b, enc=None, seed=3):
    """A training step's policy side: its terms, the prediction and the action tokens' velocities."""
    kept = {}
    hooks = [m.expert.register_forward_hook(lambda _, i, o: kept.update(v=(o[0] if isinstance(o, tuple) else o).detach()))]
    if m.jepa is not None:
        hooks.append(m.jepa.head.register_forward_hook(lambda _, i, o: kept.update(pred=o.detach())))
    try:
        b = J.with_targets(b, enc) if enc is not None else b
        feats, img = W.image_tokens(m, b, False)
        emb = W.lm_inputs(m, b, img, torch.zeros(len(b["ids"])))
        return W.policy_terms(m, b, emb, feats, gen(seed)), kept.get("pred"), kept["v"]
    finally:
        for h in hooks:
            h.remove()


def prefix(m, b):
    _, img = W.image_tokens(m, b, False)
    _, kv = m.lm(W.lm_inputs(m, b, img, torch.zeros(len(b["ids"]))), b["attn"], b["pos"], capture=True)
    return m.expert.context(kv, b["pos"], b["read_mask"], m.lm.rope)


LAYERS = lambda m: tuple(range(1, len(m.expert.layers) + 1))


def grads(m, loss):
    m.zero_grad(set_to_none=True)
    loss.backward()
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}


# ---------- 1. nothing of the future reaches an action ----------
@parametrize("two_way", [False, True])
def test_no_leak(raws, enc, two_way):
    """Other future frames: another loss and other gradients of the predictor, and the prediction and the velocities to the last bit; with rows that read
    the actions too (--jepa-bidir 1, four noise draws)."""
    m, b = build(awake=True), collate(raws)
    if two_way:
        m.flow_draws, b = 4, dict(b, jepa_bidir=torch.ones(4, dtype=torch.bool))
    other = dict(b, video_frames=b["video_frames"].clone())
    other["video_frames"][:, 1:] = torch.randint(0, 256, other["video_frames"][:, 1:].shape, dtype=torch.uint8, generator=gen())
    assert torch.equal(b["video_frames"][:, 0], other["video_frames"][:, 0])
    (o1, p1, v1), (o2, p2, v2) = forward(m, b, enc), forward(m, other, enc)
    assert float((p1 - p2).abs().max()) == 0.0 and float((v1 - v2).abs().max()) == 0.0 and torch.equal(o1["flow_sum"], o2["flow_sum"])
    assert float(o1["jepa_sum"].detach()) != float(o2["jepa_sum"].detach()) and float(o1["jepa_den0"]) != float(o2["jepa_den0"])
    g1, g2 = grads(m, o1["jepa_sum"]), grads(m, o2["jepa_sum"])
    assert g1.keys() == g2.keys() and any(not torch.equal(g1[k], g2[k]) for k in g1)
    g1, g2 = (grads(m, forward(m, x, enc)[0]["flow_sum"]) for x in (b, other))
    assert g1.keys() == g2.keys() and all(torch.equal(g1[k], g2[k]) for k in g1)


def test_rows_never_read_actions(raws):
    """Other noisy actions and times: the rows' states after every layer to the last bit, with one noise draw and with four; and no draw's
    velocity changes with another draw's actions, which the rows would carry over if they read one."""
    m, b = build(awake=True), collate(raws)
    B, A, D = b["actions"].shape
    with torch.no_grad():
        ctx = prefix(m, b)
        for K in (1, 4):
            x, y = (torch.randn(B, K * A, D, generator=gen(k)) for k in (1, 2))
            t, u = (torch.rand(*((B, K) if K > 1 else (B,)), generator=gen(k)) for k in (3, 4))
            (v, f), (w, g) = (m.jepa_pass(ctx, *z, b, keep=LAYERS(m)) for z in ((x, t), (y, u)))
            assert set(f) == set(LAYERS(m)) and all(torch.equal(f[k], g[k]) for k in f) and not torch.equal(v, w)
        x[:, :A], t[:, 0] = b["actions"], 0.0                      # the first draw is nearly the answer
        z, _ = m.jepa_pass(ctx, x, t, b)
        assert torch.equal(z[:, A:], v[:, A:]) and not torch.equal(z[:, :A], v[:, :A])


def test_actions_read_the_rows(raws):
    """The velocity changes with the states of the rows, given from another sample as validation does, where the route is open and nowhere else;
    the states given back are the pass itself."""
    m, b = build(awake=True), collate(raws)
    x, t = torch.randn(b["actions"].shape, generator=gen()), torch.full((4,), 0.7)
    with torch.no_grad():
        ctx = prefix(m, b)
        v, f = m.jepa_pass(ctx, x, t, b, keep=LAYERS(m))
        same, _ = m.jepa_pass(ctx, x, t, dict(b, jepa_given=f))
        half = dict(b, jepa_open=torch.tensor([True, False, True, False]))
        o, _ = m.jepa_pass(ctx, x, t, half)
        w, _ = m.jepa_pass(ctx, x, t, dict(half, jepa_given={k: z.flip(0) for k, z in f.items()}))
    assert torch.equal(v, same) and torch.equal(o[::2], v[::2]) and not torch.equal(o[1::2], v[1::2])
    moved = (w - o).abs().amax((1, 2))
    assert moved[0] > 1e-5 and moved[2] > 1e-5 and moved[1] == moved[3] == 0


# ---------- 1b. --jepa-bidir: rows that read the first draw's actions ----------
@parametrize("fast", [False, True])
def test_no_draw_reaches_another(raws, fast):
    """--jepa-bidir 1 with four draws, with the attention's mask and without a mask tensor (--fast-experts). Other actions and another time in the first draw:
    other states of the rows, and the velocities of draws 2 to 4 to the last bit. Other actions in draws 2 to 4: the rows and the first draw's velocity to
    the last bit. The gradients say the same: exactly 0 from one to the other."""
    m, b = build(awake=True), dict(collate(raws), jepa_bidir=torch.ones(4, dtype=torch.bool))
    m.expert.fast = fast
    B, A, D = b["actions"].shape
    x, t = torch.randn(B, 4 * A, D, generator=gen(1)), torch.rand(B, 4, generator=gen(2))
    with torch.no_grad():
        ctx = prefix(m, b)
        v, f = m.jepa_pass(ctx, x, t, b, keep=LAYERS(m))
        y, u = x.clone(), t.clone()
        y[:, :A], u[:, 0] = b["actions"], 0.001                  # nearly the answer, which the other draws must not see
        w, g = m.jepa_pass(ctx, y, u, b, keep=LAYERS(m))
        assert float((w[:, A:] - v[:, A:]).abs().max()) == 0.0 and bool(((w[:, :A] - v[:, :A]).abs().amax((1, 2)) > 1e-4).all())
        assert all(bool(((f[k] - g[k]).abs().amax((1, 2)) > 1e-5).all()) for k in f) and float((m.jepa.predict(f) - m.jepa.predict(g)).abs().max()) > 1e-5
        y, u = torch.randn(x.shape, generator=gen(3)), torch.rand(B, 4, generator=gen(4))
        y[:, :A], u[:, 0] = x[:, :A], t[:, 0]
        w, g = m.jepa_pass(ctx, y, u, b, keep=LAYERS(m))
        assert float((w[:, :A] - v[:, :A]).abs().max()) == 0.0 and all(float((f[k] - g[k]).abs().max()) == 0.0 for k in f)
        assert float((w[:, A:] - v[:, A:]).abs().max()) > 1e-4
        # the first draw and its rows are the server's: one draw alone; the others are those of a sample whose route is closed
        one, h = m.jepa_pass(ctx, x[:, :A], t[:, 0], b, keep=LAYERS(m))
        shut = m.jepa_pass(ctx, x, t, {**{k: z for k, z in b.items() if k != "jepa_bidir"}, "jepa_open": torch.zeros(4, dtype=torch.bool)})[0]
        assert torch.allclose(one, v[:, :A], atol=1e-5) and all(torch.allclose(h[k], f[k], atol=1e-5) for k in f) and torch.equal(shut[:, A:], v[:, A:])
    x, t = x.requires_grad_(), t.requires_grad_()

    def back(pick):
        v, f = m.jepa_pass(ctx, x, t, b)
        gx, gt = torch.autograd.grad(pick(v, m.jepa.predict(f)).pow(2).sum(), (x, t))
        return [float(z.abs().max()) for z in (gx[:, :A], gt[:, :1], gx[:, A:], gt[:, 1:])]
    first, others, rows = back(lambda v, p: v[:, :A]), back(lambda v, p: v[:, A:]), back(lambda v, p: p)
    assert others[:2] == [0.0, 0.0] and min(others[2:]) > 0 and first[2:] == [0.0, 0.0] and min(first[:2]) > 0
    assert rows[2:] == [0.0, 0.0] and min(rows[:2]) > 0


def test_only_its_samples(raws):
    """In a mixed batch the samples without --jepa-bidir are those of a batch without any, to the last bit; a closed route stays closed for the actions while
    the rows read them; and a padded step's action reaches no row."""
    m, b = build(awake=True), collate(raws)
    B, A, D = b["actions"].shape
    b = dict(b, jepa_open=torch.tensor([True, True, False, False]), action_valid=torch.ones(B, A, dtype=torch.bool))
    b["action_valid"][:, A - 2:] = False
    two = dict(b, jepa_bidir=torch.tensor([True, False, True, False]))
    for K in (1, 4):
        x, t = torch.randn(B, K * A, D, generator=gen(1)), torch.rand(*((B, K) if K > 1 else (B,)), generator=gen(2))
        with torch.no_grad():
            ctx = prefix(m, b)
            (v, f), (w, g) = (m.jepa_pass(ctx, x, t, c, keep=LAYERS(m)) for c in (b, two))
            assert torch.equal(v[1::2], w[1::2]) and all(torch.equal(f[k][1::2], g[k][1::2]) for k in f)
            assert all(float((f[k][i] - g[k][i]).abs().max()) > 1e-5 for k in f for i in (0, 2))
            assert float((v[0, :A] - w[0, :A]).abs().max()) > 1e-6 and torch.equal(v[2], w[2])          # sample 2: its rows read, its actions do not
            y = x.clone()
            y[:, A - 2:A] += 1
            z, h = m.jepa_pass(ctx, y, t, two, keep=LAYERS(m))
            assert all(torch.equal(g[k], h[k]) for k in g) and torch.equal(z[:, :A - 2], w[:, :A - 2])


def test_two_way_losses(raws, enc):
    """The prediction's loss reaches the actions' own input weights where the rows read them and nowhere else, never the LM or the vision encoder; the action
    loss of draws 2 to K does not train the rows; the log keeps the two kinds of samples apart."""
    m, b = build(awake=True), collate(raws)
    m.flow_draws, inputs = 4, {"expert.action_in.weight", "expert.action_time.0.weight", "expert.state_in.weight"}
    for two in (None, torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool)):
        o = forward(m, b if two is None else dict(b, jepa_bidir=two), enc)[0]
        got = set(grads(m, o["jepa_sum"]))
        assert (inputs <= got) == bool(two is not None and two.any()) and (inputs & got in (set(), inputs))
        assert all(k.startswith(("jepa.", "expert.")) for k in got)
    s = lambda two, is_open: {k: float(torch.as_tensor(v).detach()) for k, v in forward(m, dict(b, jepa_bidir=torch.tensor(two), jepa_open=torch.tensor(is_open)), enc)[0].items() if k in J.KEYS}
    o = s([True, False, False, True], [True, True, False, False])
    log = J.shares(o)
    assert o["jepa_n_open"] > 0 and o["jepa_n_closed"] > 0 and o["jepa_n_bidir"] > 0 and {"flow_jepa_open", "flow_jepa_closed", "flow_jepa_bidir", "jepa_fvu_bidir", "jepa_fvu_oneway"} <= log.keys()
    n = b["action_mask"].sum(1).float()
    assert [o[f"jepa_n_{k}"] for k in ("open", "closed", "bidir")] == [float(n[1]), float(n[2]), float(n[0] + n[3])]
    o = s([True] * 4, [True] * 4)
    assert "jepa_fvu_oneway" not in J.shares(o) and J.shares(o)["jepa_fvu_bidir"] == J.shares(o)["jepa_fvu"] and "flow_jepa_open" not in J.shares(o)
    o = s([False] * 4, [True] * 4)
    assert not any("bidir" in k or "oneway" in k for k in J.shares(o))


def test_bidir_draws():
    """The share of two-way samples, of those with an action alone; from the sample's number and the step, apart from the draw of the open route."""
    many = dict(ids=torch.zeros(4000, 1), index=torch.arange(4000), action_mask=torch.ones(4000, 8, dtype=torch.bool))
    half = J.bidir_rows(many, 5000, 0.5, 0)
    assert abs(float(half.float().mean()) - 0.5) < 0.03 and J.bidir_rows(many, 5000, 1.0, 0).all() and not J.bidir_rows(many, 5000, 0.0, 0).any()
    part = {k: v[100:150] for k, v in many.items()}
    assert torch.equal(J.bidir_rows(dict(ids=part["ids"], action_mask=part["action_mask"], host=dict(index=part["index"])), 5000, 0.5, 0), half[100:150])
    assert not torch.equal(J.bidir_rows(many, 5001, 0.5, 0), half)
    is_open = J.open_rows(many, 5000, 1000, 0)
    assert abs(float(half[is_open].float().mean()) - float(half[~is_open].float().mean())) < 0.07
    many["action_mask"][::2] = False
    assert torch.equal(J.bidir_rows(many, 5000, 0.5, 0), half & (torch.arange(4000) % 2 == 1))


# ---------- 2. the rows look at the picture ----------
def test_own_cell(raws):
    """Each row starts from its own cell of the current picture: other content at one of its tokens moves that cell and no other, whatever the number of
    past frames before it, and other content at any other token (past frames, wrist view, words, state) moves none."""
    m, b = build(), collate(raws)
    is_img, n = b["kind"] == V.KIND_IMAGE, m.n_image
    side = int(n ** 0.5)
    v = torch.randn(*b["kind"].shape, 2, 8, generator=gen())
    cells = J.own_cells(v, is_img, n, 8)
    assert cells.shape == (4, 64, 16) and torch.allclose(cells.pow(2).mean(-1), torch.ones(4, 64), atol=1e-4)
    past = b["past_count"].tolist()
    now = [range(1 + k * int(S["history_tokens"]), 1 + k * int(S["history_tokens"]) + n) for k in past]
    assert all(is_img[i, list(r)].all() and not is_img[i, r.stop] for i, r in enumerate(now)) and int(b["wrist_count"].sum()) > 0
    for t in (0, 5, n - 1):
        w = v.clone()
        for i, r in enumerate(now):
            w[i, r[t]] += 1
        moved = (J.own_cells(w, is_img, n, 8) - cells).abs().amax(-1) > 0
        k = 8 * (t // side * 8 // side) + t % side * 8 // side
        assert moved[:, k].all() and int(moved.sum()) == 4
    w = torch.randn(v.shape, generator=gen(9))
    for i, r in enumerate(now):
        w[i, list(r)] = v[i, list(r)]
    assert torch.equal(J.own_cells(w, is_img, n, 8), cells)
    # and in the model: only the current picture reaches a row's start, with no gradient to the LM or the vision encoder
    seen = []
    m.jepa.look.register_forward_hook(lambda _, i, o: seen.append(i[0]))
    with torch.no_grad():
        ctx, x, t = prefix(m, b), torch.randn(b["actions"].shape, generator=gen()), torch.full((4,), 0.7)
        m.jepa_pass(ctx, x, t, b)
        other = dict(b, state=b["state"] + 1, past_images=255 - b["past_images"], wrist_images=255 - b["wrist_images"])
        m.jepa_pass(prefix(m, other), x, t, other)
        other = dict(b, image=255 - b["image"])
        m.jepa_pass(prefix(m, other), x, t, other)
    assert torch.equal(seen[0], seen[1]) and not torch.equal(seen[0], seen[2]) and not seen[0].requires_grad
    # 256 tokens for the picture (--projector patch), rows of 8 x 8 and of 16 x 16
    kind = torch.tensor([[0] + [1] * 256 + [0, 2], [0] + [1] * 256 + [0, 2]])
    v = torch.arange(259.0)[None, :, None, None].expand(2, -1, 1, 4) + torch.randn(1, 1, 1, 4)
    raw = v[0, 1:257, 0].reshape(16, 16, 4)
    unit = lambda x: x / x.pow(2).mean(-1, keepdim=True).sqrt()
    assert torch.allclose(J.own_cells(v, kind == 1, 256, 8)[1], unit(raw.reshape(8, 2, 8, 2, 4).mean((1, 3)).reshape(64, 4)), atol=1e-4)
    assert torch.allclose(J.own_cells(v, kind == 1, 256, 16)[1], unit(raw.reshape(256, 4)), atol=1e-4)


class World:
    """A made-up robot: an arm that looks different in each of 48 set-ups moves over a table, and the change of the picture's 64 cells is what it covers and
    uncovers, plus as much noise that nothing can predict (mean square 0.16 together, jepa_copy_mse of the A100 run). The LM's keys and values are
    made from the picture, the joints and what all tokens share, in the proportions measured on Qwen3-1.7B (V2.md, 5n)."""
    P, N, C, KV, HD = 64, 77, 48, 8, 64

    def __init__(self, layers, dim, seed=123):
        g = gen(seed)
        self.draw = lambda *n: torch.randn(*n, generator=g)
        y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
        self.grid = torch.stack([y.flatten(), x.flatten()], -1)
        at = self.pool(self.grid[None])[0] / 16 * math.pi
        self.place = torch.cat([fn(at[:, k:k + 1] * torch.tensor([1.0, 2.0, 4.0, 8.0])) for k in (0, 1) for fn in (torch.sin, torch.cos)], -1)
        D = self.C + 16 + 24
        self.mix = [[(self.draw(D, self.KV * self.HD) / D ** 0.5 * 1.2, self.draw(self.KV * self.HD)) for _ in "kv"] for _ in range(layers)]
        self.arm, self.table, self.name, self.Z = self.draw(1, self.C) * 0.8 + self.draw(48, self.C), self.draw(48, self.C) * 0.7, self.draw(48, 16), self.draw(self.C, dim) / self.C ** 0.5
        self.size = 1.0
        self.size = (0.08 / float(self.batch(256, gen(9))["jepa_delta"].var() - 0.08)) ** 0.5

    @staticmethod
    def pool(x):
        return torch.nn.functional.avg_pool2d(x.transpose(1, 2).unflatten(2, (16, 16)), 2).flatten(2).transpose(1, 2)

    def batch(self, B, g):
        rand = lambda *n: torch.randn(*n, generator=g)
        k, C, P = torch.randint(0, 48, (B,), generator=g), self.C, self.P
        blob = lambda p, r: torch.exp(-((self.grid[None] - p[:, None]) ** 2).sum(-1) / (2 * r * r))[..., None]
        soft = torch.nn.functional.interpolate(rand(B, C, 5, 5), size=(16, 16), mode="bilinear").flatten(2).transpose(1, 2)
        p, q = torch.rand(B, 2, generator=g) * 11 + 2.5, torch.rand(B, 2, generator=g) * 12 + 2
        v = (q - p) / (q - p).norm(dim=-1, keepdim=True).clamp(min=1) * (0.8 + 1.6 * torch.rand(B, 1, generator=g)) + 0.35 * rand(B, 2)
        still = (self.table[k][:, None] + 0.8 * soft) * (1 - blob(q, 1.2)) + 1.3 * rand(B, 1, C) * blob(q, 1.2)
        scene = lambda p: self.pool(still * (1 - blob(p, 1.8)) + self.arm[k][:, None] * blob(p, 1.8))
        now, joints = scene(p), torch.cat([(p - 8) / 5, v / 2], -1)
        delta = torch.stack([scene(p + v * j) - now for j in (1, 2)], 1) @ self.Z * self.size
        f = torch.zeros(B, self.N, C + 40)
        f[:, :P, :C], f[:, :P, C:C + 16], f[:, P:-1, :C] = now, self.place, 0.5 * rand(B, self.N - P - 1, C)
        f[:, -1, C + 16:C + 32], f[:, -1, C + 32:C + 36] = self.name[k], 2 * joints
        kv = [tuple((f @ w + c).view(B, self.N, self.KV, self.HD) for w, c in layer) for layer in self.mix]
        act = torch.cat([joints[:, None].expand(-1, V.CHUNK, -1), torch.zeros(B, V.CHUNK, V.ACT_DIM - 4)], -1) + 0.15 * rand(B, V.CHUNK, V.ACT_DIM)
        state = torch.cat([joints[:, :2], torch.zeros(B, V.STATE_DIM - 2)], -1)
        return dict(kv=kv, now=now, actions=act, state=state, jepa_delta=delta + 0.08 ** 0.5 * rand(*delta.shape), jepa_ok=torch.ones(B, 2, dtype=torch.bool))


def learn(look, steps, width=512, layers=4, B=24, weight=0.1, dim=256):
    """The training step's own parts on World: ActionExpert, JepaRows, terms(), the action expert's clip, AdamW as in run v2. Returns the log's numbers."""
    import train as T
    torch.manual_seed(0)
    w = World(layers, dim)
    ex = V.ActionExpert(layers, width, 8, w.KV, w.HD, width)
    torch.manual_seed(1)
    rows = J.JepaRows(width, layers, 64, dim, look=look, look_dim=w.KV * w.HD)
    both = torch.nn.ModuleList([ex, rows])
    decay = {id(m.weight) for m in both.modules() if isinstance(m, torch.nn.Linear)}
    opt = torch.optim.AdamW(T.MG.optimizer_groups(dict(new=list(both.parameters())), decay, 0.01), betas=(0.9, 0.95), weight_decay=0.0)
    inv = 1e6 ** (-torch.arange(0, w.HD, 2) / w.HD)

    def rope(_, pos):
        e = (pos[..., None] * inv).repeat(1, 1, 2)
        return e.cos(), e.sin()
    pos, act_pos = torch.arange(w.N)[None].expand(B, -1), torch.arange(w.N, w.N + V.CHUNK)[None].expand(B, -1)
    is_img = (pos >= 1) & (pos <= w.P)
    g, log = gen(1000), []
    for step in range(steps):
        for q in opt.param_groups:
            q["lr"] = 2e-4 * min(1.0, (step + 1) / 30)          # twice the run's rate at half its width: the same step of a layer's output
        b = w.batch(B, g)
        kv = [tuple(torch.cat([x[:, -1:], x[:, :-1]], 1) for x in layer) for layer in b["kv"]]          # the picture's tokens at places 1 ... 64
        ctx = ex.context(kv, pos, torch.ones(B, w.N, dtype=torch.bool), rope)
        noise, tau = torch.randn(b["actions"].shape, generator=g), V.S1.sample_tau(B, g)
        t = tau[:, None, None]
        is_open = torch.rand(B, generator=g) < J.open_share(step, 300)
        x = rows.rows(act_pos, is_open, cells=J.own_cells(kv[0][1], is_img, w.P, 8) if look else None)
        v, extra = ex(ctx, t * noise + (1 - t) * b["actions"], tau, b["state"], act_pos, rope, video=x)
        o, flow = rows.terms(rows.predict(extra["feats"]), b), (v - (noise - b["actions"])).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        (weight * o["jepa_sum"] / 2 + flow).backward()
        ps = list(both.parameters())
        ge = float(T.clip_grads(ps, {id(p) for p in ps}, 1.0, "split")[2])
        mine = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in rows.parameters() if p.grad is not None))
        opt.step()
        f = torch.nn.functional.normalize(extra["feats"][rows.layer].detach(), dim=-1)
        log.append(dict({k: float(x.detach()) for k, x in o.items()}, flow=float(flow.detach()), clip=ge, share=mine / min(ge, 1.0), alike=float((f @ f.transpose(1, 2)).mean())))
    mean = lambda part: {k: sum(r[k] for r in part) / len(part) for k in part[0]}
    end = mean(log[-25:])
    return dict(J.shares(end), flow=end["flow"], clip=end["clip"], share=end["share"], alike=end["alike"], alike_at_start=log[0]["alike"], start=J.fvu(log[0]))


def test_learns_in_the_policys_shadow():
    """The A100 run's regime: a prediction of weight 0.1 beside an action loss that fills the shared clip. Blind rows stay copies of each other, and what
    copies can say explains nothing of a change that differs from cell to cell. Rows that look at their own cell beat a copy within 300 steps, and the
    actions learn as well. What the best prediction of each kind could reach, in this world: the same for every sample and row 1.00, the same for all
    64 rows of a sample 0.99, any 0.50."""
    w = World(2, 256)
    d = torch.cat([w.batch(256, gen(50 + i))["jepa_delta"] for i in range(4)])
    left = lambda x, n: 1 - float(x.pow(2).mean() - d.pow(2).mean() / (2 * n)) / float(d.pow(2).mean())          # without what the noise's mean over n adds
    assert left(d.mean((0, 2)), 4 * 256 * 64) > 0.995 and left(d.mean(2), 64) > 0.98 and abs(float(d.pow(2).mean()) - 0.16) < 0.01
    old, new = learn(False, 300), learn(True, 300)
    print("blind rows", old, "\nrows that look", new)
    assert old["start"] == new["start"] == 1.0 and min(old["clip"], new["clip"]) > 1 and max(old["share"], new["share"]) < 0.1
    assert old["alike_at_start"] > 0.95 and 1 - new["alike_at_start"] > 3 * (1 - old["alike_at_start"])
    assert old["jepa_fvu"] > 0.99 and old["jepa_fvu_moving"] > 0.98
    assert new["jepa_fvu"] < 0.96 and new["jepa_fvu_moving"] < 0.92 and new["jepa_beat_copy"] > 0.7
    assert new["flow"] < 1.05 * old["flow"]


# ---------- 2b. training and the server ----------
@parametrize("two_way", [0, 1])
def test_serving_is_training(raws, tmp_path, monkeypatch, two_way):
    """sim_server.py on a --jepa-future --jepa-bidir 0.5 --wrist SO-100 checkpoint: the training forward's prediction and velocity to the last bit, and its chunk
    is the same Euler steps of the training forward; as it serves by default (rows that read no action) and with --jepa-bidir-serve 1. Neither V-JEPA 2 nor
    the Wan encoder is made."""
    import sim_server as SS
    import video_encoder as VE

    def never(*a, **k):
        raise AssertionError("the policy server made a frozen video encoder")
    monkeypatch.setattr(J.JepaEncoder, "__init__", never)
    monkeypatch.setattr(VE.VideoEncoder, "__init__", never)
    monkeypatch.setattr(J.JepaRows, "terms", never)
    m = T2.wake(build(awake=True))
    arm = dict(state=[[-100.0] * 5, [100.0] * 5], gripper_state=[0.0, 100.0], gripper_action=[0.0, 100.0])
    args = dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2, wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT, jepa_future=1, jepa_tokens=64,
                jepa_look=1, jepa_bidir=0.5, jepa_model=J.DEFAULT_MODEL, video=False, no_video=True, video_all=1, so100_relative=True, so100_scale=[58, 98.2, 94.1, 67.9, 61.5],
                so100_degrees=[1.1, 1.0, 0.968, 0.95, 1.6], so100_arm=dict(old=arm, new=arm), fast_settings=None)
    torch.save(dict(model=m.state_dict(), args=args, step=7), tmp_path / "final.pt")
    ps = T2._policy(tmp_path / "final.pt", robot="so101", so100_arm="degrees", **(dict(jepa_bidir_serve=1) if two_way else {}))
    assert ps.vla.jepa_two_way is bool(two_way) and ps.info["jepa_bidir"] == 0.5 and ps.info["v2"].get("jepa_bidir_serve", 0) == two_way
    assert ps.info["v2"]["jepa_future"] == 64 and ps.vla.video is None and ps.vla.jepa is not None
    assert all(torch.equal(x, y) for x, y in zip(m.state_dict().values(), ps.vla.state_dict().values()))
    x, wrist = raws[3], T2.wrist_view(9)
    noise = np.random.default_rng(0).standard_normal((V.CHUNK, V.ACT_DIM)).astype(np.float32)
    seen = {}

    def watch(which, model):
        """Keeps every velocity and the state of the rows after the last layer."""
        seen[which] = dict(rows=[], v=[])
        return [model.expert.norm.register_forward_hook(lambda _, i, o: seen[which]["rows"].append(o[:, V.CHUNK:].detach().clone())),
                model.expert.register_forward_hook(lambda _, i, o: seen[which]["v"].append(o[0].detach().clone()))]
    hs = watch("server", ps.vla)
    st = np.array([3, 40, 60, 50, -20, 0, 10], np.float32)
    out = ps.act_v2(x["image"], st, x["instruction"], noise, x["past_images"], x["past_valid"], "e", 0, wrist)
    [h.remove() for h in hs]
    # the same moment as a training sample, through the training code: collate, one LM pass, ActionExpert.context, the flow
    row = dict(x, instruction=normalise_instruction(x["instruction"]), embodiment="so101", state=out["state_norm"], has_wrist=True, wrist_image=wrist, reason=None, value=None, codes=None,
               action_mask=np.ones(V.CHUNK, bool), has_video=False)
    for k in ("video_frames", "latents"):
        row.pop(k, None)
    row.update(state_dim_mask=np.asarray(ps.info["v2"]["dim_mask"], bool), action_dim_mask=np.asarray(ps.info["v2"]["dim_mask"], bool))
    b = W.collate([W.v2_example(ps.p, row, dict(ps.vla.v2.s), None, mode="none")])
    if two_way:                                        # what a --jepa-bidir sample of training has
        b["jepa_bidir"] = torch.ones(1, dtype=torch.bool)
    hs = watch("training", m)
    ctx = prefix(m, b)
    chunk = V.mask_dims(V.S1.sample_actions(V._Velocity(m, b), ctx, ps.noises(noise)[:1], steps=4), b)[0].detach()
    [h.remove() for h in hs]
    assert len(seen["server"]["v"]) == len(seen["training"]["v"]) == 4 and seen["server"]["rows"][0].shape[1] == 64
    # one prediction, whatever the Euler step; or another one at every step, as the actions they read are others
    assert all(torch.equal(r, seen["server"]["rows"][0]) != bool(two_way) for r in seen["server"]["rows"][1:])
    worst = max(float((a - c).abs().max()) for k in ("rows", "v") for a, c in zip(seen["server"][k], seen["training"][k], strict=True))
    assert worst == 0.0 and float(np.abs(out["chunk_norm"] - chunk[:, :V.ACT_DIM].numpy()).max()) == 0.0
    # and the training step's own pass, every sample's route open: the first Euler step's velocity
    hs = watch("step", m)
    m.flow_terms(ctx, dict(b, jepa_open=torch.ones(1, dtype=torch.bool), actions=torch.zeros_like(b["actions"])), None, noise=ps.noises(noise)[:1], tau=torch.ones(1))
    [h.remove() for h in hs]
    assert float((seen["step"]["v"][0] - seen["server"]["v"][0]).abs().max()) == 0.0
    # best of three, and guidance: every candidate has its own rows, and the first is the single chunk
    raw = ps.raw_v2(x["image"], st, x["instruction"], x["past_images"], x["past_valid"], wrist, None, None)[0]
    three = torch.cat([ps.noises(noise)[:1], torch.randn(2, V.CHUNK, ps.D, generator=gen())])
    many = W.act_plan(ps.vla, ps.p, raw, ps.s, noise=three, steps=4)["chunks"]
    assert many.shape[0] == 3 and np.allclose(many[0, :, :V.ACT_DIM].numpy(), out["chunk_norm"], atol=1e-5)
    assert torch.isfinite(W.act_plan(ps.vla, ps.p, raw, ps.s, noise=three[:1], steps=4, cfg=1.5)["actions"]).all()
    ps.vla.jepa.query.data.add_(torch.randn(ps.vla.jepa.query.shape, generator=gen()))          # and the served actions do read the rows
    again = ps.act_v2(x["image"], st, x["instruction"], noise, x["past_images"], x["past_valid"], "e", 0, wrist)
    assert np.abs(again["chunk_norm"] - out["chunk_norm"]).max() > 1e-4


def test_serving_refusals(tmp_path, capsys):
    """--jepa-bidir-serve 1 needs rows that read actions in training; a run with nothing else (--jepa-bidir 1) warns when it is served the other way."""
    import sim_server as SS
    args = dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2, video=False, no_video=True)
    on = dict(jepa_future=1, jepa_tokens=64, jepa_look=1, jepa_model=J.DEFAULT_MODEL)

    def serve(more, **kw):
        torch.save(dict(model=V.build_from_args(args | more, weights="random").state_dict(), args=args | more, step=7), tmp_path / "f.pt")
        return T2._policy(tmp_path / "f.pt", **kw)
    for more, why in (({}, "--jepa-future 1"), (on, "never read an action"), (on | dict(jepa_bidir=0.0), "never read an action")):
        with pytest.raises(SystemExit, match=why):
            serve(more, jepa_bidir_serve=1)
        p = serve(more)
        assert not p.vla.jepa_two_way and "jepa_bidir" not in p.info and "jepa_bidir_serve" not in p.info["v2"]
    capsys.readouterr()
    assert serve(on, jepa_bidir_serve=1, allow_mismatch=True).vla.jepa_two_way and "WARNING --jepa-bidir-serve 1" in capsys.readouterr().out
    assert not serve(on | dict(jepa_bidir=1.0)).vla.jepa_two_way and "in every training sample" in capsys.readouterr().out
    assert serve(on | dict(jepa_bidir=1.0), jepa_bidir_serve=1).vla.jepa_two_way and "WARNING" not in capsys.readouterr().out


# ---------- 3. off by default ----------
def code_of(ref, d, what):
    tar = subprocess.run(["git", "archive", ref, "stages", "tools"], cwd=V.REPO, capture_output=True)
    if tar.returncode:
        pytest.fail(f"{ref} is not in this repository: name {what}")
    subprocess.run(["tar", "-x", "-C", str(d)], input=tar.stdout, check=True)
    return d / "stages" / "02-base-vla"


@fixture(scope="module")
def before(tmp_path_factory):
    return code_of(REF, tmp_path_factory.mktemp("before"), "the commit before --jepa-future in OPI_JEPA_REF")


@fixture(scope="module")
def blind(tmp_path_factory):
    return code_of(BLIND, tmp_path_factory.mktemp("blind"), "the last commit before --jepa-look in OPI_JEPA_BLIND_REF")


@fixture(scope="module")
def oneway(tmp_path_factory):
    return code_of(ONEWAY, tmp_path_factory.mktemp("oneway"), "the last commit before --jepa-bidir in OPI_JEPA_ONEWAY_REF")


@fixture(scope="module")
def runs(tmp_path_factory, before):
    """go(name, *flags): train.py --smoke, as (its output, its log lines, its last checkpoint). old: with the code before (or in the folder given); copy:
    from that run's checkpoint; fail: it must stop, and the output is all that comes back."""
    smoke_data.make_root(T2.DATA)
    d = tmp_path_factory.mktemp("runs")

    def go(name, *flags, old=False, copy=None, fail=False, procs=1, data="bridge"):
        root = (before if old is True else old) if old else HERE
        if copy:
            subprocess.run(["cp", "-R", str(d / copy), str(d / name)], check=True)
            (d / "page" / "runs").mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-R", str(d / "page" / "runs" / copy), str(d / "page" / "runs" / name)], check=True)
        env = {**T2.ENV, "PYTHONPATH": str(root.parent / "06-v2-data")}
        if data != "bridge":
            smoke_data.make_v2_root(T2.DATA)
            env.update(OPI_V2_ALLOW_NO_FAST="1", OPI_V2_LABELS="off", OPI_V2_RESEARCH_UNFILTERED="1", **T2.NO_FILTERS)
            flags = ("--v2-data", data, "--allow-mix-drift", *flags)
        cmd = [sys.executable, *(["-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", f"--nproc_per_node={procs}"] if procs > 1 else []),
               str(root / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--run-id", name, "--gpus", str(procs), "--out", str(d / name),
               "--page-out", str(d / "page"), "--data-root", str(T2.DATA), *map(str, flags)]
        p = subprocess.run(cmd, cwd=root.parents[1], env=env, capture_output=True, text=True)
        if fail:
            assert p.returncode != 0, p.stdout[-3000:]
            return p.stdout + p.stderr
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
        return (p.stdout, [json.loads(x) for x in open(d / "page" / "runs" / name / "metrics.jsonl")],
                torch.load(d / name / ("ckpt/latest.pt" if procs == 1 else "final.pt"), map_location="cpu", weights_only=False))          # several GPUs: a folder of shards
    return go


def without(x, keys=CLOCK):
    if isinstance(x, dict):
        return {k: without(v, keys) for k, v in x.items() if k not in keys and not k.endswith("seconds")}
    return "nan" if x != x else x


def differs(x, y, at=""):
    """Where two checkpoints are not the same bit for bit."""
    if isinstance(x, dict) and isinstance(y, dict):
        assert x.keys() == y.keys(), (at, x.keys() ^ y.keys())
        return [p for k in x if k not in ("args", "saved") for p in differs(x[k], y[k], f"{at}/{k}")]
    if isinstance(x, (list, tuple)):
        assert len(x) == len(y), at
        return [p for i, (a, b) in enumerate(zip(x, y)) for p in differs(a, b, f"{at}/{i}")]
    same = torch.equal(x, y) if torch.is_tensor(x) else np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y or x != x and y != y
    return [] if same else [at]


SMALL = ("--steps", "4", "--val-every", "2", "--quality-start", "2", "--text-ratio", "0.25")
LATER = {"jepa_joint", "jepa_lm_queries", "jepa_lm_warmup", "jepa_lm_layer", "jepa_lm_hide_fast", "jepa_clean_action", "jepa_blind_text",
         "jepa_target_layer", "jepa_steps", "jepa_side", "jepa_compile", "jepa_async_stream", "jepa_human_weight", "jepa_sample_cap", "jepa_global_denom"}          # after all three


@parametrize("video", [True, False])
@parametrize("ref", ["before", "blind", "oneway"])
def test_off_is_before(runs, request, video, ref):
    """Without the flag: every log line, weight, optimiser state, average and random stream of the code before it, and of the codes before --jepa-look and --jepa-bidir,
    with the Wan video part and without."""
    more = () if video else ("--no-video",)
    _, was, old = runs(f"off-{ref}-{video}", *SMALL, *more, old=request.getfixturevalue(ref))
    _, now, new = runs(f"off-now-{ref}-{video}", *SMALL, *more)
    assert [without(r) for r in was] == [without(r) for r in now] and not any("jepa" in k for k in new["model"])
    assert {"gen", "torch_rng", "model", "opt"} <= old.keys() and differs(old, new) == []
    had = set(J.OFF) & set(old["args"])
    assert {k: v for k, v in new["args"].items() if k in J.OFF} == J.OFF and had == dict(
        before=set(), blind=set(J.OFF) - LATER - {"jepa_look", "jepa_bidir"}, oneway=set(J.OFF) - LATER - {"jepa_bidir"})[ref]


@parametrize("draws", [1, 4])
def test_oneway_is_before(runs, oneway, draws):
    """--jepa-future 1 without --jepa-bidir: every log line, validation number, weight, optimiser state, average and random stream of the code before the flag,
    with one noise draw and with four. Its checkpoint goes on here as it would there, without --allow-resume-changes; with --jepa-bidir 0.5 it needs that,
    and then goes on with every weight it had."""
    flags = ("--steps", "4", "--val-every", "2", "--quality-start", "9", "--flow-draws", str(draws), *JEPA)
    _, was, old = runs(f"oneway-before-{draws}", *flags, old=oneway, **V2)
    out, now, new = runs(f"oneway-now-{draws}", *flags, *(("--jepa-bidir", "0") if draws == 4 else ()), **V2)
    assert [without(r) for r in was] == [without(r) for r in now] and differs(old, new) == [] and any("jepa" in r.get("val", {}) for r in now)
    assert "jepa_bidir" not in old["args"] and new["args"]["jepa_bidir"] == 0.0 and "bidir" not in json.dumps(now) and "--jepa-bidir" not in out
    if draws == 1:
        return
    _, _, half = runs("oneway-half", *flags, "--stop-at", "2", old=oneway, **V2)
    _, _, on = runs("oneway-on", *flags, copy="oneway-half", **V2)
    assert differs(old["model"], on["model"]) == [] and differs(old["opt"], on["opt"]) == []
    said = runs("oneway-refused", *flags, "--jepa-bidir", "0.5", copy="oneway-half", fail=True, **V2)
    assert "jepa_bidir=0, not 0.5" in said and "--allow-resume-changes" in said
    out, rows, two = runs("oneway-two", *flags, "--jepa-bidir", "0.5", "--allow-resume-changes", copy="oneway-half", **V2)
    assert "resumed from step 2" in out and "start again" not in out and two["step"] == 4 and two["args"]["jepa_bidir"] == 0.5 and two["args"]["jepa_from"] == 0
    assert two["model"].keys() == half["model"].keys() and all(two["model"][k].shape == half["model"][k].shape for k in two["model"])
    name = "expert.action_in.weight"
    assert not torch.equal(two["model"][name], on["model"][name]) and "jepa_action_cond_gap" in out


def test_bidir_run(runs):
    """train.py --jepa-bidir on the v2 loader: its log and validation; a stop and a resume are the run without one, bit for bit; another share needs
    --allow-resume-changes."""
    flags = ("--steps", "4", "--val-every", "2", "--wrist", "1", "--quality-start", "9", *JEPA, "--jepa-bidir")
    out, rows, ck = runs("two", *flags, "1", **V2)
    steps = [r for r in rows if "jepa_fvu" in r]
    assert "the rows read the actions too" in out and len(steps) == 4 and all("jepa_fvu_bidir" in r and "flow_jepa_bidir" in r for r in steps)
    assert ck["args"]["jepa_bidir"] == 1.0 and all(k in out for k in ("jepa_fvu_bidir_own", "jepa_fvu_bidir_other", "jepa_action_cond_gap", "jepa_use_bidir"))
    runs("two-half", *flags, "1", "--stop-at", "3", **V2)
    _, _, back = runs("two-on", *flags, "1", copy="two-half", **V2)
    assert differs(back["model"], ck["model"]) == [] and differs(back["opt"], ck["opt"]) == []
    assert "jepa_bidir=1, not 0.5" in runs("two-refused", *flags, "0.5", copy="two-half", fail=True, **V2)


def test_blind_is_before(runs, blind):
    """--jepa-future 1 --jepa-look 0: the run of the code before --jepa-look bit for bit, and its checkpoint goes on here to the same weights; it builds the
    model it was, for a policy server too."""
    flags = ("--steps", "4", "--val-every", "2", "--quality-start", "9", *JEPA)
    _, was, old = runs("blind-before", *flags, old=blind, **V2)
    _, now, new = runs("blind-now", *flags, "--jepa-look", "0", **V2)
    assert [without(r) for r in was] == [without(r) for r in now] and differs(old, new) == []
    runs("blind-half", *flags, "--stop-at", "2", old=blind, **V2)
    _, _, there = runs("blind-there", *flags, old=blind, copy="blind-half", **V2)
    _, _, on = runs("blind-on", *flags, "--jepa-look", "0", copy="blind-half", **V2)
    assert differs(there, on) == [] and differs(old["model"], on["model"]) == [] and "jepa_look" not in old["args"]
    assert V.jepa_settings(old["args"])["look"] is False and V.build_from_args(old["args"], weights=None).jepa.look is None


def test_blind_checkpoint_starts_to_look(runs, blind):
    """A checkpoint of the code before goes on with --jepa-look 1: refused without --allow-resume-changes; with it the rows alone start again. Nothing else
    changes: with the optimiser standing still, every other weight, average, optimiser state and random stream is the checkpoint's. The actions'
    route opens from 0 again, and the same command a second time is a plain resume."""
    flags = ("--steps", "6", "--val-every", "0", "--quality-start", "9", *JEPA)
    _, _, half = runs("look-half", *flags, "--stop-at", "3", old=blind, **V2)
    said = runs("look-refused", *flags, copy="look-half", fail=True, **V2)
    assert "jepa_look=0, not 1" in said and "--allow-resume-changes" in said
    out, rows, on = runs("look-on", *flags, "--allow-resume-changes", "--stop-at", "5", copy="look-half", **V2)
    assert "resumed from step 3" in out and "the rows that predict the future start again at step 3" in out
    a = on["args"]
    assert (on["step"], a["jepa_look"], a["jepa_from"]) == (5, 1, 3)
    log = {r["step"]: r for r in rows if "jepa_open" in r}
    assert [log[k]["jepa_open"] for k in (1, 2, 3, 4, 5)] == [0.0, 0.425, 0.85, 0.0, 0.425] and log[4]["jepa_fvu"] == 1.0
    out, rows, end = runs("look-again", *flags, "--allow-resume-changes", copy="look-on", **V2)
    assert "resumed from step 5" in out and "start again" not in out and end["args"]["jepa_from"] == 3 and end["step"] == 6
    assert [r["jepa_open"] for r in rows if r.get("step") == 6 and "jepa_open" in r] == [0.85]
    _, _, straight = runs("look-straight", *flags, "--allow-resume-changes", copy="look-half", **V2)
    assert differs(straight["model"], end["model"]) == [] and differs(straight["opt"], end["opt"]) == [] and differs(straight["eval_ema"], end["eval_ema"]) == []
    # the hand-over itself, without a step: a model, an optimiser and an average filled from the old checkpoint
    import train as T
    m = V.build_from_args(a, weights="random")
    opt = torch.optim.AdamW(T.MG.optimizer_groups(T.groups_of(m)[0], T.decay_ids(m), a["weight_decay"]), betas=(0.9, 0.95))
    fresh = {k: v.clone() for k, v in m.state_dict().items() if k.startswith("jepa.")}
    ck = J.new_rows(half, m, opt)
    V.load_weights(m, ck["model"])
    T.MG.load_opt(opt, ck["opt"])
    now, name = m.state_dict(), {id(p): n for n, p in m.named_parameters()}
    assert set(now) - set(half["model"]) == {"jepa.look.weight", "jepa.look.bias"} and any(k.startswith("jepa.") for k in half["model"])
    assert all(torch.equal(now[k], fresh[k] if k.startswith("jepa.") else half["model"][k]) for k in now)
    assert all(torch.equal(ck["eval_ema"]["shadow"][k].float(), now[k].float() if k.startswith("jepa.") else half["eval_ema"]["shadow"][k].float()) for k in ck["eval_ema"]["shadow"])
    old = V.build_from_args(half["args"], weights="random")
    was = torch.optim.AdamW(T.MG.optimizer_groups(T.groups_of(old)[0], T.decay_ids(old), a["weight_decay"]), betas=(0.9, 0.95))
    T.MG.load_opt(was, half["opt"])
    state = {n: was.state[p] for n, p in old.named_parameters() if p in was.state}
    mine = {n: opt.state[p] for n, p in m.named_parameters() if p in opt.state}
    assert {k for k in state if not k.startswith("jepa.")} == set(mine) and any(k.startswith("jepa.") for k in state) and len(mine) > 50
    assert all(torch.equal(mine[k][x], state[k][x]) for k in mine for x in ("step", "exp_avg", "exp_avg_sq"))
    assert [(g["name"], g["weight_decay"]) for g in opt.param_groups] == [(g["name"], g["weight_decay"]) for g in was.param_groups] and len(name) == len(list(m.parameters()))
    for g in opt.param_groups:
        g["lr"] = 1e-4
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.step()                                         # weights with a history and weights without one in the same group
    assert float(opt.state[m.jepa.look.weight]["step"]) == 1 and float(opt.state[m.expert.action_in.weight]["step"]) == 4


def test_old_checkpoint(runs):
    """A checkpoint of the code before goes on here to the same weights, and is refused with the flag on; it builds the same model."""
    _, _, half = runs("old-half", *SMALL, "--no-video", "--stop-at", "2", old=True)
    _, _, a = runs("old-on-old", *SMALL, "--no-video", old=True, copy="old-half")
    out, _, b = runs("old-on-new", *SMALL, "--no-video", copy="old-half")
    assert half["step"] == 2 and "resumed from step 2" in out and differs(a, b) == []
    said = runs("old-refused", *SMALL, "--no-video", "--jepa-future", "1", copy="old-half", fail=True)
    assert "jepa_future=0, not 1" in said and "use a new --run-id" in said
    assert V.jepa_settings(half["args"]) is None and V.build_from_args(half["args"], weights=None).jepa is None


NAME = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import train as T, mix_cache as MC, v2_frames as VF
a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--data-root", sys.argv[3], *sys.argv[4:]])
print(json.dumps([MC.fingerprint(s, a, VF.store_root(a), [a.reasoning_parquet]) for s in ("train", "val")]))
"""


def test_mix_cache_name(before):
    """The cache file's name from the code before and from this one, with the flag off; and a run with the flag reads the Wan run's cache."""
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)

    def name(root, *flags):
        p = subprocess.run([sys.executable, "-c", NAME, str(root), str(root.parent / "06-v2-data"), str(T2.DATA), *flags], env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    v2 = ("--v2-data", "v2_frames:source", "--wrist", "1")
    was = name(before, *v2)
    assert was == name(HERE, *v2) == name(HERE, *v2, "--no-video", "--jepa-future", "1") and was[0] != was[1]
    assert name(before, "--no-video") == name(HERE, "--no-video")


# ---------- 4. masks, the warm-up and the start ----------
def test_masks(raws, enc):
    """Only real future frames of samples that train the policy count: not one past the episode's end, a failure or a wrong instruction."""
    fail = dict(raws[1], value=dict(raws[1].get("value") or {}, success=False)) if raws[1].get("value") else dict(raws[1], has_video=False)
    rows = [raws[0], fail, W.wrong_instruction(raws[2], "put the cup in the sink"), raws[3]]
    b = collate(rows)
    if raws[1].get("value"):
        b = W.collate([W.v2_example(T2.prompter(), r, dict(S, fail_policy="none"), None) for r in rows])
    t = J.with_targets(b, enc)
    assert t["jepa_ok"].tolist() == [[True, True], [False, False], [False, False], [True, False]] and J.count([b]) == 2 and J.count([b, b]) == 4
    assert not {"video_frames", "video_rows", "latents"} & set(t) and not t["jepa_delta"].requires_grad and t["jepa_delta"].shape == (4, 2, 64, J.TINY_DIM)
    m = build(awake=True)
    pred = torch.randn(4, 2, 64, J.TINY_DIM, requires_grad=True, generator=gen())
    o = m.jepa.terms(pred, t)
    o["jepa_sum"].backward()
    assert (pred.grad.abs().sum((2, 3)) > 0).tolist() == t["jepa_ok"].tolist() and float(o["jepa_frames"]) == 3
    # the loss as written in V2.md: squared error over squared change, for each of the two frames
    d, w, pred = t["jepa_delta"], t["jepa_ok"][:, :, None, None], pred.detach()
    want = [float((((pred - d) ** 2) * w)[:, f].sum() / ((d ** 2) * w)[:, f].sum()) if ((d ** 2) * w)[:, f].sum() > 0.1 else None for f in (0, 1)]
    assert abs(float(o["jepa_num0"] / o["jepa_den0"]) / want[0] - 1) < 1e-5
    # a batch in which nothing counts: zeros, and no gradient
    none = W.collate([W.v2_example(T2.prompter(), W.wrong_instruction(r, "put the cup in the sink"), S, None) for r in raws[:2]])
    o, _, _ = forward(m, none, enc)
    assert J.count([none]) == 0 and all(float(o[k]) == 0.0 for k in J.KEYS if "flow" not in k and "_n_" not in k) and not grads(m, o["jepa_sum"])


@parametrize("jitter", [None, "0.3,0.4,0.4,0.05,5"])
def test_same_view_as_now(enc, monkeypatch, jitter):
    """The future frames get the current picture's own crop, colours (and turn), on every source: with the same frame now and later the change is
    exactly 0, in a training draw and without one. The flag turns this on by itself, although it goes with --no-video, and the run refuses to do
    without."""
    import so100_aug as SA
    import train as T
    a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--no-video", "--jepa-future", "1", "--v2-data", "v2_frames:source"])
    assert (a.video, a.video_all, a.video_augment, a.image_aug, a.action_latent) == (False, 1, 1, True, 0)
    if jitter:
        monkeypatch.setenv(SA.JITTER, jitter)
    mix, aug = T2._v2_loader_mix(video_augment=a.video_augment), SA.make_aug(0, a.crop_scale, a.crop_ratio)
    for name, src in zip(mix.names, mix.sets):
        src.augment = aug
        i = T2._first_rows(mix, name, lambda r: r["video_valid"].all())[0]
        f, row = src.f, mix.locate(i)[1] if name == "bridge" else src.row(mix.locate(i)[1])
        real = mix.get(i, draw=11)["video_frames"]
        still = (src if name == "bridge" else f).image(row)
        with monkeypatch.context() as m:
            if name == "bridge":
                m.setattr(src, "image", lambda j: still)
            else:
                m.setattr(f, "future_images", lambda j: np.stack([still] * 2))
            for draw in (11, 12, None):
                r = mix.get(i, draw=draw)
                assert np.array_equal(r["video_frames"][0], r["image"]) and all(np.array_equal(x, r["image"]) for x in r["video_frames"][1:]), (name, draw)
                assert draw is None or not np.array_equal(r["image"], still)
                t = J.with_targets(collate([r]), enc)
                assert t["jepa_ok"].all() and float(t["jepa_delta"].abs().max()) == 0.0, (name, draw)
        assert np.array_equal(mix.get(i, draw=11)["video_frames"], real)
    # another crop and jitter for the future alone would be a change where nothing moved
    now = torch.from_numpy(np.stack([aug(still, 11), aug(still, 12)]))
    z = enc(now)
    assert float((z[1] - z[0]).pow(2).mean()) > 1e-3
    b = J.as_frames(T2.source())          # --v2-data bridge
    assert b.video == "frames"


def test_wrong_text_has_no_target(enc):
    """Every sample that the loader gives another instruction, by --wrong-instruction or --demo-wrong-text-rate, has no future to predict: nothing
    is encoded for it and no loss counts, while the same draw under its own instruction has one."""
    from unittest import mock
    mix, p = T2._v2_loader_mix(), T2.prompter()
    rows = [T2._first_rows(mix, n, lambda r: r["video_valid"].all() and r.get("value"))[0] for n in ("bridge", "fractal", "droid", "so100_v1")]
    keys = [(i, 300 + k) for k, i in enumerate(rows)]
    more = dict(S, reasoning=False, instruction_dropout=0.0)
    with mock.patch.object(type(mix), "other_instruction", lambda self, i, draw=0: "put the lid on the pot"):
        for swapped in (dict(wrong_instruction=1.0, demo_wrong_text_rate=-1.0), dict(wrong_instruction=1.0, demo_wrong_text_rate=0.999)):
            bad = W.collate([W.V2Samples(mix, p, dict(more, **swapped))[k] for k in keys])
            good = W.collate([W.V2Samples(mix, p, dict(more, wrong_instruction=0.0, demo_wrong_text_rate=-1.0))[k] for k in keys])
            assert bad["v_neg"].all() and not good["v_neg"].any() and "video_frames" not in bad and good["video_frames"].shape[0] == 4
            t = J.with_targets(bad, enc)
            assert J.count([bad]) == 0 and not t["jepa_ok"].any() and float(t["jepa_delta"].abs().max()) == 0.0 and J.count([good]) == 2
    half = W.collate([W.v2_example(p, W.wrong_instruction(mix.get(rows[0], 5), "put the lid on the pot"), S, None),
                      W.v2_example(p, mix.get(rows[2], 5), S, None)])
    assert J.with_targets(half, enc)["jepa_ok"].tolist() == [[False, False], [True, True]]


def test_loss_against_a_copy(enc):
    """A prediction of 0, which is a copy of the current frame, scores exactly 1, the change itself 0, half of it a quarter; frames that stand
    still have nothing to beat. The gradient at 0 is in proportion to the change."""
    m = build()
    f = torch.randint(0, 256, (3, 256, 256, 3), dtype=torch.uint8, generator=gen())
    f[1:, 128:] = f[0, 128:]          # only the upper half moves
    b = dict(ids=torch.zeros(2, 1), video_frames=torch.stack([f[:1].expand(3, -1, -1, -1), f]), video_rows=torch.arange(2), has_video=torch.ones(2, dtype=torch.bool),
             video_valid=torch.ones(2, 2, dtype=torch.bool))
    t = J.with_targets(b, enc)
    d = t["jepa_delta"]
    z = enc(f)
    assert torch.allclose(d[1], z[1:] - z[:1], atol=1e-5) and float(d[0].abs().max()) < 1e-5 and J.count([b]) == 2
    for share, want in ((0.0, 1.0), (0.5, 0.25), (1.0, 0.0)):
        o = {k: float(v) for k, v in m.jepa.terms(share * d, t).items()}
        log = J.shares(o)
        assert abs(o["jepa_sum"] / 2 - want) < 1e-6 and abs(log["jepa_fvu"] - want) < 1e-5 and abs(log["jepa_fvu_moving"] - want) < 1e-5
        assert (o["jepa_frames"], o["jepa_beat"]) == (4, o["jepa_beat"]) and (o["jepa_beat"] == 0 if not share else o["jepa_beat"] >= 2)
    p = torch.zeros_like(d, requires_grad=True)
    m.jepa.terms(p, t)["jepa_sum"].backward()
    for k in (0, 1):
        assert torch.allclose(p.grad[1, k] * (d[:, k] ** 2).sum(), -2 * d[1, k], atol=1e-4)
    still = dict(b, video_frames=b["video_frames"][:1].expand(2, -1, -1, -1, -1))
    o = m.jepa.terms(torch.zeros_like(d), J.with_targets(still, enc))
    assert float(o["jepa_sum"]) < 1e-6 and float(o["jepa_beat"]) == 0


def test_starts_as_no_route(raws, enc):
    """At step 0 every route is closed: the shared weights, the velocities, the losses and their gradients are those of the model without the
    flag up to rounding, and the prediction is 0, which scores 1."""
    on, off, b = build(), build(on=False), collate(raws)
    a, c = on.state_dict(), off.state_dict()
    assert {k for k in a if k not in c} == {k for k in a if k.startswith("jepa.")} and all(torch.equal(a[k], c[k]) for k in c)
    route = J.open_rows(b, 0, 1000, 0)
    assert not route.any()
    o, pred, v = forward(on, dict(b, jepa_open=route), enc)
    assert float(pred.abs().max()) == 0.0 and float(o["jepa_num0"]) == float(o["jepa_den0"]) > 0 and float(o["jepa_num1"]) == float(o["jepa_den1"])
    plain = {k: x for k, x in b.items() if k not in ("video_frames", "video_rows", "latents")}
    p, _, w = forward(off, plain)
    assert float((v - w).abs().max()) < 1e-6 and abs(float(o["flow_sum"] / p["flow_sum"]) - 1) < 1e-6          # rounding: the attention has 64 more keys, of weight 0
    assert all(torch.equal(o[k], p[k]) for k in ("fast_sum", "vit_sum", "reason_sum"))
    total = lambda t: t["flow_sum"] + t["fast_sum"] + t["vit_sum"] + t["reason_sum"]
    g, h = grads(on, total(o)), grads(off, total(p))
    assert g.keys() == h.keys() and max(float((g[k] - h[k]).abs().max() / h[k].abs().max()) for k in h) < 1e-5


def test_route(raws, enc):
    """The share of open routes grows to 85% and stays; a sample's draw depends on its number and the step alone. An open route lets the action
    loss train the rows, a closed one does not; the rows' own loss reaches the expert and never the LM or the vision encoder."""
    assert [J.open_share(k, 1000) for k in (0, 500, 1000, 9000)] == [0.0, 0.425, 0.85, 0.85] and J.open_share(0, 0) == 0.85
    many = dict(ids=torch.zeros(4000, 1), index=torch.arange(4000))
    for step, want in ((0, 0.0), (500, 0.425), (5000, 0.85)):
        got = J.open_rows(many, step, 1000, 0)
        assert abs(float(got.float().mean()) - want) < 0.03
        part = J.open_rows(dict(ids=many["ids"][:50], host=dict(index=many["index"][100:150])), step, 1000, 0)
        assert torch.equal(part, got[100:150])
    assert not torch.equal(J.open_rows(many, 5000, 1000, 0), J.open_rows(many, 5001, 1000, 0))
    m, b = build(awake=True), collate(raws)
    for is_open in (True, False):
        r = dict(b, jepa_open=torch.full((4,), is_open))
        o = forward(m, r, enc)[0]
        assert (float(o["jepa_n_open"]), float(o["jepa_n_closed"])) == ((o["flow_n"], 0) if is_open else (0, o["flow_n"]))
        ks = set(grads(m, o["flow_sum"]))
        assert ({"jepa.query", "jepa.place"} <= ks) == is_open and not any(k.startswith("jepa.head") for k in ks)
        ks = set(grads(m, forward(m, r, enc)[0]["jepa_sum"]))
        assert {"jepa.query", "jepa.place", "jepa.head.2.weight"} <= ks and any(k.startswith("expert.layers.0") for k in ks)
        assert all(k.startswith(("jepa.", "expert.layers.")) for k in ks) and not any(k.startswith(f"expert.layers.{m.jepa.layer}.") for k in ks)


def test_fast_path(raws):
    """--fast-experts: the attention without a mask tensor gives the masked one's velocities, with open and closed routes and four draws."""
    m, b = build(awake=True), dict(collate(raws), jepa_open=torch.tensor([True, False, True, False]))
    x, t = torch.randn(4, 4 * V.CHUNK, b["actions"].shape[2], generator=gen()), torch.rand(4, 4, generator=gen(1))
    with torch.no_grad():
        ctx = prefix(m, b)
        v, f = m.jepa_pass(ctx, x, t, b, keep=LAYERS(m))
        m.expert.fast = True
        w, g = m.jepa_pass(ctx, x, t, b, keep=LAYERS(m))
    assert torch.allclose(v, w, atol=1e-5) and all(torch.allclose(f[k], g[k], atol=1e-5) for k in f)


def test_validate(raws, enc):
    """The checks of a batch: at the start FVU 1 and no pair gap; a closed route is the hidden pass; the weights and the training mode stay."""
    import contextlib
    from batches import Share
    m, b = build(), collate([raws[0], raws[0], raws[2], raws[2]])
    b["source"], b["embodiment"] = ["x"] * 4, ["franka"] * 4
    was = {k: v.clone() for k, v in m.state_dict().items()}
    out = J.validate(m, [b], enc, "cpu", contextlib.nullcontext(), Share(), steps=2)
    assert out["jepa_fvu"] == out["jepa_fvu_moving"] == 1.0 and out["jepa_pair_gap"] == 0.0 and set(out["per_source"]) == {"x"}
    assert out["jepa_mae_hidden"] != out["jepa_mae_real"] != out["jepa_mae_swapped"]
    assert abs(out["jepa_use_hide"] - (out["jepa_mae_hidden"] / out["jepa_mae_real"] - 1)) < 1e-3
    assert all(torch.equal(was[k], v) for k, v in m.state_dict().items())


def test_validate_two_way(raws, enc, monkeypatch):
    """validate() with bidir: every other number as without it, the two FVUs of the action it reads and the error of the chunk served both ways. On a model
    that learned a change the action makes, the gap is large; on one whose rows never read an action it was never there to learn."""
    import contextlib
    from batches import Share
    m, b = T2.wake(build(awake=True)), collate([raws[0], raws[0], raws[2], raws[2]])
    b["source"], b["embodiment"] = ["x"] * 4, ["franka"] * 4
    B, A, D = b["actions"].shape
    b["action_mask"], b["action_valid"] = torch.ones(B, A, dtype=torch.bool), torch.ones(B, A, dtype=torch.bool)
    b["actions"] = V.mask_dims(torch.randn(B, A, D, generator=gen(5)), b)
    go = lambda m, **kw: J.validate(m, [b], enc, "cpu", contextlib.nullcontext(), Share(), steps=2, **kw)
    monkeypatch.setattr(J, "round", lambda v, n=None: round(v) if n is None else v, raising=False)      # an untrained model's effect can be smaller than the fifth decimal
    off, on = go(m), go(m, bidir=True)
    more = {"jepa_fvu_bidir_own", "jepa_fvu_bidir_other", "jepa_action_cond_gap", "jepa_mae_bidir", "jepa_use_bidir"}
    assert set(on) - set(off) == more and set(on["per_source"]["x"]) - set(off["per_source"]["x"]) == more and all(on[k] == off[k] for k in off if k != "per_source")
    assert abs(on["jepa_action_cond_gap"] - (on["jepa_fvu_bidir_other"] - on["jepa_fvu_bidir_own"])) < 2e-5 and on["jepa_mae_bidir"] != on["jepa_mae_real"]
    # what "own" is: the training pass on the clean chunk at the least noise time
    with torch.no_grad():
        t = J.with_targets(b, enc)
        _, f = m.jepa_pass(prefix(m, b), b["actions"], torch.full((B,), 0.001), dict(b, jepa_bidir=torch.ones(B, dtype=torch.bool)))
        assert abs(J.fvu({k: float(v) for k, v in m.jepa.terms(m.jepa.predict(f), t).items()}) - on["jepa_fvu_bidir_own"]) < 2e-5
    # a world in which the action alone makes the change: learned with rows that read the noisy action, and with rows that do not
    mix, gap, N = torch.randn(2, 2 * J.TINY_DIM, generator=gen(6)), {}, 8
    monkeypatch.setattr(J, "with_targets", lambda b, enc: dict(b, jepa_ok=torch.ones(len(b["actions"]), 2, dtype=torch.bool),
                                                               jepa_delta=(b["actions"][:, 0, :2] @ mix).view(-1, 2, 1, J.TINY_DIM).expand(-1, -1, 64, -1)))
    chunks = lambda b, g: V.mask_dims(torch.randn(len(b["state"]), 1, D, generator=g).expand(-1, A, -1), b)          # one motion a chunk
    b["actions"], rep = chunks(b, gen(5)), lambda x: x.repeat_interleave(N, 0)
    many = {k: rep(b[k]) for k in ("state", "act_pos", "action_valid", "action_mask", "action_dim_mask", "kind")}
    for two_way in (True, False):
        m, g = build(), gen(7)
        with torch.no_grad():
            ctx = prefix(m, b)
        ctx = dict(kv=[(rep(x), rep(y)) for x, y in ctx["kv"]], rope=tuple(rep(x) for x in ctx["rope"]), read_mask=rep(ctx["read_mask"]))
        opt = torch.optim.AdamW([*m.jepa.parameters(), *m.expert.parameters()], lr=1e-2)
        for _ in range(400):
            o = m.flow_terms(ctx, J.with_targets(dict(many, actions=chunks(many, g), jepa_bidir=torch.full((B * N,), two_way)), None), g)
            opt.zero_grad()
            o["jepa_sum"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        got = go(m, bidir=True)
        gap[two_way] = got["jepa_action_cond_gap"]
        print("two-way" if two_way else "one-way", {k: got[k] for k in sorted(more | {"jepa_fvu"})})
        assert not two_way or got["jepa_fvu_bidir_own"] < 0.9 and got["jepa_fvu_bidir_other"] > 1
    assert gap[True] > 0.5 and abs(gap[False]) < 0.3 * gap[True]


JEPA = ("--no-video", "--jepa-future", "1", "--jepa-action-warm-steps", "2")
V2 = dict(data="v2_frames:source")


def test_run(runs):
    """train.py with the flag on the v2 loader: its log and validation, no Wan encoder, a stop and a resume, and what a resume refuses."""
    flags = ("--steps", "4", "--val-every", "2", "--wrist", "1", "--quality-start", "9", *JEPA)
    out, rows, ck = runs("on", *flags, **V2)
    assert "no Wan encoder" in out and "frozen Wan" not in out and "predicted future, droid" in out
    steps = [r for r in rows if "jepa_fvu" in r]
    assert len(steps) == 4 and all({"jepa_fvu", "jepa_fvu_moving", "jepa_beat_copy", "jepa_copy_mse", "jepa_open"} <= r.keys() and "jepa" in r["loss"] for r in steps)
    assert steps[0]["jepa_fvu"] == 1.0 and [r["jepa_open"] for r in steps] == [0.0, 0.425, 0.85, 0.85] and "flow_jepa_open" not in steps[0]
    val = [r["val"]["jepa"] for r in rows if "jepa" in r.get("val", {})]
    assert len(val) == 3 and val[0] == 1.0 and all(k in out for k in ("jepa_fvu_moving", "jepa_pair_gap", "jepa_use_hide", "jepa_use_swap"))
    a = ck["args"]
    assert (a["jepa_future"], a["jepa_tokens"], a["video_all"], a["video"]) == (1, 64, 1, False)
    assert {k for k in ck["model"] if k.startswith("jepa.")} == {f"jepa.{k}" for k in ("query", "place", "norm.weight", "head.0.weight", "head.0.bias", "head.2.weight", "head.2.bias", "look.weight", "look.bias")}
    assert ck["model"]["jepa.head.2.weight"].abs().sum() > 0
    runs("half", *flags, "--stop-at", "3", **V2)
    for name, change, why in (("off", ("--jepa-future", "0"), "jepa_future=1, not 0"), ("tokens", ("--jepa-tokens", "16"), "jepa_tokens=64, not 16"),
                              ("weight", ("--jepa-weight", "0.2"), "jepa_weight=0.1, not 0.2"), ("look", ("--jepa-look", "0", "--allow-resume-changes"), "jepa_look=1, not 0")):
        assert why in runs(f"half-{name}", *flags, *change, copy="half", fail=True, **V2)
    out, _, back = runs("half-on", *flags, copy="half", **V2)
    assert "resumed from step 3" in out and differs(back["model"], ck["model"]) == [] and differs(back["opt"], ck["opt"]) == []


def test_two_backward_and_draws(runs):
    """--two-backward 1: the same run up to rounding; --flow-draws 1 for the launch's 4 also runs; two processes give one's losses."""
    flags = ("--steps", "3", "--val-every", "0", "--quality-start", "99", *JEPA)
    _, one, a = runs("one-back", *flags, **V2)
    _, two, b = runs("two-back", *flags, "--two-backward", "1", **V2)
    runs("one-draw", *flags, "--flow-draws", "1", "--tau-strata", "0", **V2)
    _, dist, c = runs("two-ranks", *flags, procs=2, **V2)
    log = lambda rows: [(r["loss"], r["jepa_fvu"], r["jepa_copy_mse"]) for r in rows if "jepa_fvu" in r]
    for other in (two, dist):          # each GPU draws its own flow noise, with the flag or without
        assert len(log(one)) == len(log(other)) == 3
        for x, y in zip(log(one), log(other)):
            assert all(abs(x[0][k] - y[0][k]) < 1e-3 * max(1, abs(x[0][k])) for k in x[0] if k != "flow" or other is two), (x, y)
            assert abs(x[1] - y[1]) < 1e-4 and abs(x[2] - y[2]) < 1e-4
    assert max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) for k in a["model"]) < 1e-5
    assert c["model"].keys() == a["model"].keys() and c["model"]["jepa.head.2.weight"].abs().sum() > 0


@parametrize("flags,why", [((), "add --no-video"), (("--no-video", "--jepa-tokens", "10"), "a square grid"), (("--no-video", "--jepa-model", "x/y"), "checked and pinned"),
                           (("--no-video", "--stage", "2a"), "stage 2b"), (("--no-video", "--v2-data", "v2_frames:source", "--video-augment", "0"), "future frames"),
                           (("--no-video", "--jepa-weight", "-1"), "0 or more"), (("--no-video", "--jepa-bidir", "1.5"), "0 to 1"), (("--no-video", "--jepa-bidir", "nan"), "0 to 1"),
                           (("--no-video", "--jepa-future", "0", "--jepa-bidir", "0.5"), "needs --jepa-future 1")])
def test_refused(flags, why, capsys):
    import train as T
    with pytest.raises(SystemExit):
        T.parse_args(["--stage", "2b", "--recipe", "v2", "--jepa-future", "1", *flags])
    assert why in capsys.readouterr().err


# ---------- 5. V-JEPA 2 itself ----------
def test_vjepa2(enc):
    """The pinned model and its real configuration, on the meta device: 1,024 numbers a patch, 303.9M encoder weights of 326.0M; a tiny one of the same
    class takes one frame a target, twice in a clip, and gives what it gives for the picture on its own."""
    from transformers import VJEPA2Config, VJEPA2Model
    pin = J.MODELS[J.DEFAULT_MODEL]
    assert J.DEFAULT_MODEL == "facebook/vjepa2-vitl-fpc64-256" and pin["licence"] == "mit" and len(pin["revision"]) == 40
    c = VJEPA2Config(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, mlp_ratio=4, crop_size=256, patch_size=16, tubelet_size=2, frames_per_clip=64)
    with torch.device("meta"):
        net = VJEPA2Model(c)
    assert c.hidden_size == pin["dim"] and sum(p.numel() for p in net.encoder.parameters()) == 303_885_312 and sum(p.numel() for p in net.parameters()) == 325_971_328
    f = torch.randint(0, 256, (3, 256, 256, 3), dtype=torch.uint8, generator=gen())
    z = enc.features(f)
    assert z.shape == (3, 256, J.TINY_DIM) and not z.requires_grad and not any(p.requires_grad for p in enc.net.parameters())
    x = ((f.permute(0, 3, 1, 2).float() / 255 - torch.tensor(J.MEAN)[:, None, None]) / torch.tensor(J.STD)[:, None, None])[:, None]
    tiny = enc.net
    assert torch.equal(z, tiny(pixel_values_videos=x.repeat(1, 2, 1, 1, 1)).last_hidden_state) and torch.allclose(z, tiny(pixel_values_videos=x).last_hidden_state)
    t = enc(f)
    assert t.shape == (3, 64, J.TINY_DIM) and t.dtype == torch.float32
    cell = torch.nn.functional.layer_norm(z, z.shape[-1:]).view(3, 16, 16, -1)[1, 2:4, 10:12].mean((0, 1))          # the token of row 1, column 5
    assert torch.allclose(t[1, 13], cell, atol=1e-5)
    assert torch.equal(torch.cat([enc(f[:1]), enc(f[1:])]), t) or torch.allclose(torch.cat([enc(f[:1]), enc(f[1:])]), t, atol=1e-5)
    with pytest.raises(ValueError):
        enc(f[:, :128])


def test_weights_from_a_file(tmp_path, monkeypatch):
    """The way the real weights come in (from_pretrained, then the encoder alone): the same features as the model that was saved, and an error
    when the file does not hold every weight."""
    from safetensors.torch import load_file, save_file
    from transformers import VJEPA2Model
    torch.manual_seed(5)
    net = VJEPA2Model._from_config(J.tiny_config(), attn_implementation="sdpa").eval()
    net.save_pretrained(tmp_path / "v")
    monkeypatch.setitem(J.MODELS, str(tmp_path / "v"), dict(revision="main", dim=J.TINY_DIM, licence="mit"))
    enc = J.JepaEncoder(str(tmp_path / "v"), 64, "cpu")
    f = torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8, generator=gen())
    x = ((f.permute(0, 3, 1, 2).float() / 255 - torch.tensor(J.MEAN)[:, None, None]) / torch.tensor(J.STD)[:, None, None])[:, None].repeat(1, 2, 1, 1, 1)
    with torch.no_grad():
        assert torch.equal(enc.features(f), net(pixel_values_videos=x, skip_predictor=True).last_hidden_state)
    assert enc.params == sum(p.numel() for p in net.encoder.parameters()) and "@ main" in enc.describe()
    w = load_file(tmp_path / "v" / "model.safetensors")
    w.pop(next(k for k in w if k.startswith("encoder.layer.1")))
    save_file(w, tmp_path / "v" / "model.safetensors", metadata=dict(format="pt"))
    with pytest.raises(RuntimeError, match="missing_keys"):
        J.JepaEncoder(str(tmp_path / "v"), 64, "cpu")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
