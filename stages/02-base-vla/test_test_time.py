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
"""Tests of test_time.py (--tts-n, --tts-pick, --jepa-hide-serve; V2.md, "Serving run v2") on small random models on the CPU.

  uv run stages/02-base-vla/test_test_time.py
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jepa_future as J  # noqa: E402
import sim_server as SS  # noqa: E402
import smoke_data  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_time as TT  # noqa: E402
import test_v2 as T2  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
SLOTS, GRIP = list(range(7)), [6]


def v2_tag(v2):
    """sim_client.v2_tag alone: the module needs the simulator's packages."""
    fn = next(n for n in ast.parse((HERE / "sim_client.py").read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "v2_tag")
    ns = {}
    exec(compile(ast.Module([fn], []), "sim_client.py", "exec"), ns)
    return ns["v2_tag"](v2)


@fixture(scope="module")
def ckpts(tmp_path_factory):
    """A plain run v2, one with --jepa-future --jepa-look --jepa-bidir 0.5 (jepa) and one without --jepa-bidir (oneway)."""
    smoke_data.make_root(T2.DATA)
    d, v2 = tmp_path_factory.mktemp("tts"), dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2)
    j = dict(wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT, jepa_future=1, jepa_tokens=64, jepa_model=J.DEFAULT_MODEL, jepa_look=1,
             video=False, no_video=True, video_all=1)
    out = {}
    for k, m, a in (("v2", T2.wake(T2.build()), v2), ("jepa", T2.wake(TJ.build(awake=True)), v2 | j | dict(jepa_bidir=0.5)), ("oneway", None, v2 | j)):
        m = m if m is not None else T2.wake(TJ.build(awake=True))
        torch.save(dict(model=m.state_dict(), args=a, step=7), d / f"{k}.pt")
        out[k] = d / f"{k}.pt"
    return out


def calls(p, n=3):
    return [SS.made_up_call(p, np.random.default_rng(k), k)() for k in range(n)]


def chooser(how, n=8, vla=None):
    return TT.Chooser(vla, n, how, SLOTS, GRIP, V.CHUNK)


def two_ways(left=5, right=3, seed=0):
    """Draws of two ways to do a task, one to each side, and the way of each draw."""
    g = torch.Generator().manual_seed(seed)
    side = torch.tensor([-1.0] * left + [1.0] * right)
    x = 0.02 * torch.randn(len(side), V.CHUNK, 32, generator=g)
    x[:, :, 1] += 0.6 * side[:, None]
    x[:, :, 6] = 0.98
    x[:, 5:, 6] = 0.02
    return x, side


# ---------- the choice ----------
def test_medoid_and_cluster_keep_to_one_way():
    """The larger group wins, the choice is a draw of it (medoid) or the mean of its draws alone (cluster), and neither is the average of both ways."""
    x, side = two_ways()
    out, best, score = chooser("medoid").pick(x, {})
    assert side[best] == -1 and torch.equal(out, x[best]) and best == int(score.argmax()) and score.shape == (8,)
    out, best, _ = chooser("cluster").pick(x, {})
    assert side[best] == -1 and torch.allclose(out[:, 1], torch.full((V.CHUNK,), -0.6), atol=0.04)
    assert abs(float(x[:, :, 1].mean())) < 0.2                      # the plain mean goes between them
    assert not any(torch.equal(out, c) for c in x)


def test_medoid_drops_a_stray_draw_and_missing_numbers():
    x, _ = two_ways(8, 0)
    x[0, :, 3] += 3
    x[1, 2, 2] = float("nan")
    for how in TT.PICKS[:3]:
        c = chooser(how)
        c.last["e"] = (0, x[0, :, :7])                   # coherent: the stray draw is nearest to the plan of its own twin
        out, best, _ = c.pick(x, {}, "f", 0)
        assert best not in (0, 1) and torch.isfinite(out).all(), how


def fake_futures(monkeypatch):
    """futures() without a model: a chunk's future is its own numbers, its mean the average chunk's. A row a draw, and no broken number may reach it."""
    def futures(vla, chunks, ctx, b):
        assert len(chunks) == ctx and torch.isfinite(chunks).all()
        return chunks[:, None], torch.zeros_like(chunks)[:, None]
    monkeypatch.setattr(TT, "futures", futures)


@parametrize("how", TT.PICKS)
@parametrize("wrong", [float("nan"), float("inf"), float("-inf")])
@parametrize("n, broken", [(4, [0]), (8, [2]), (8, [0, 2, 3, 5, 7]), (8, [0, 1, 2, 3, 4, 5]), (4, [0, 1, 3]), (2, [0])])
def test_a_broken_draw_is_never_sent(monkeypatch, how, wrong, n, broken):
    """One broken draw, most of them, all but one: the chunk is the one picked among the whole draws alone, and its number counts in all of them."""
    fake_futures(monkeypatch)
    whole = [i for i in range(n) if i not in broken]
    for seed in range(10):
        x = torch.randn(n, V.CHUNK, 32, generator=torch.Generator().manual_seed(seed))
        plan = x[broken[0], :, :7].clone()                # coherent: the plan is the broken draw's own, so that it would win
        for i, at in enumerate(broken):
            x[at, i % V.CHUNK, i % 7] = wrong
        a, b = chooser(how, n), chooser(how, len(whole))
        for c in (a, b):
            c.last["e"] = (0, torch.cat([plan[:1], plan]))
        out, best, score = a.pick(x, dict(ctx=n, b=None), "e", 1)
        want, at, scores = b.pick(x[whole], dict(ctx=len(whole), b=None), "e", 1)
        assert torch.isfinite(out).all() and torch.equal(out, want) and best == whole[at]
        assert torch.equal(score[whole], scores) and score[broken].tolist() == [-1e6] * len(broken) and score.argmax() == best


@parametrize("how", TT.PICKS)
def test_nothing_whole_stops(monkeypatch, how):
    """Every draw broken, in one number each: an error and no chunk, and the plan of the episode stays."""
    fake_futures(monkeypatch)
    x, _ = two_ways()
    x[range(8), range(8), range(8)] = float("nan")
    c = chooser(how)
    c.last["e"] = plan = (0, torch.zeros(V.CHUNK, 7))
    with pytest.raises(TT.NothingWhole, match="--tts-n 8: every draw"):
        c.pick(x, dict(ctx=8, b=None), "e", 1)
    assert c.last == dict(e=plan)


def test_unused_numbers_do_not_count():
    x, _ = two_ways(8, 0)
    y = x.clone()
    y[:, :, 7:] = torch.randn(8, V.CHUNK, 25) * 9
    assert chooser("medoid").pick(x, {})[1] == chooser("medoid").pick(y, {})[1]


def test_gripper_is_voted_not_averaged():
    g = torch.tensor([[0.99], [0.98], [0.01]])
    assert float(TT.Chooser.vote(g, g[2])) == pytest.approx(0.985)
    assert float(TT.Chooser.vote(g[1:], g[2])) == pytest.approx(0.01) and float(TT.Chooser.vote(g[1:], g[1])) == pytest.approx(0.98)


def test_coherent_follows_the_last_plan():
    """The first call takes the medoid; the next the draw that goes on as planned, although it is in the minority; another episode starts afresh."""
    c = chooser("coherent")
    x, side = two_ways()
    assert side[c.pick(x[side > 0], {}, "a", 0)[1] + 5] == 1            # an episode that went right
    assert side[c.pick(x, {}, "a", 4)[1]] == 1 and side[chooser("medoid").pick(x, {})[1]] == -1
    assert side[c.pick(x, {}, "b", 4)[1]] == -1                        # no plan of episode b
    assert side[c.pick(x, {}, "a", 40)[1]] == -1                       # nothing of the plan is left
    ramp = torch.zeros(1, V.CHUNK, 32)
    ramp[0, :, 0] = torch.arange(V.CHUNK) / 10
    c.pick(ramp, {}, "r", 0)
    again, on = ramp[0], torch.cat([ramp[0, 4:], ramp[0, 4:]])        # the plan's first half once more, or its second half
    assert c.pick(torch.stack([again, on, again]), {}, "r", 4)[1] == 1
    for k in range(200):
        c.pick(x, {}, str(k), 0)
    assert len(c.last) == 64


# ---------- the server ----------
@parametrize("kind", ["v2", "jepa"])
def test_off_is_the_server_of_before(ckpts, kind):
    """Without the flags, and with --tts-n 1: the chunk of v2.act_plan for the client's noise, /info without a new entry, and the first of N draws."""
    a, b = calls(T2._policy(ckpts[kind])), calls(T2._policy(ckpts[kind], tts_n=1))
    for x, y in zip(a, b, strict=True):
        assert all(np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f") for k in x if k != "seconds")
    p = T2._policy(ckpts[kind])
    assert p.tts is None and p.draws == 1 and not {"tts_n", "tts_pick", "jepa_hide_serve"} & p.info["v2"].keys() and "action_velocity" not in vars(p.vla)
    n = np.random.default_rng(3).standard_normal((V.CHUNK, 7)).astype(np.float32)
    assert torch.equal(T2._policy(ckpts[kind], tts_n=4).noises(n)[0], p.noises(n)[0])


@parametrize("how", TT.PICKS)
def test_served(ckpts, how):
    """The answer is the module's choice among the draws; the value expert never runs; the same call gives the same answer; the flow's step is put back."""
    p = T2._policy(ckpts["jepa"], tts_n=5, tts_pick=how)
    made, pick = [], p.tts.pick
    p.tts.pick = lambda chunks, *a: made.append((chunks, pick(chunks, *a))) or made[-1][1]
    p.v2.value.forward = lambda *a, **k: pytest.fail("the value expert ran")
    out = calls(p)
    for (chunks, (x, best, score)), o in zip(made, out, strict=True):
        assert chunks.shape[0] == 5 and len(o["scores"]) == 5 and int(o["best"]) == best and np.isnan(o["value"])
        assert np.array_equal(o["chunk_norm"], x[:, :7].numpy()) and (how in ("cluster", "mean") or torch.equal(x, chunks[best]))
        assert not torch.equal(chunks[0], chunks[1])
    again = calls(T2._policy(ckpts["jepa"], tts_n=5, tts_pick=how))
    assert all(np.array_equal(a["chunk_raw"], b["chunk_raw"]) for a, b in zip(out, again, strict=True)) and "action_velocity" not in vars(p.vla)
    assert v2_tag(p.info["v2"]).endswith(f"-tts5-{how}") and "tts" not in v2_tag(T2._policy(ckpts["jepa"]).info["v2"])


@parametrize("how", TT.PICKS)
def test_broken_draws_in_the_server(ckpts, how):
    """Four of five draws come out of the flow broken: the whole one is sent and nothing counts as replaced. All five: an error and no chunk, over HTTP a 500, and counted."""
    import threading
    import urllib.error
    import urllib.request
    p = T2._policy(ckpts["jepa"], tts_n=5, tts_pick=how)
    plain, broken = p.W.act_plan, [0, 1, 2, 4]

    def act_plan(*a, **k):
        out = plain(*a, **k)
        out["chunks"][broken, 0, 0] = float("nan")
        return out
    p.W = type("W", (), {"__getattr__": lambda _, k: act_plan if k == "act_plan" else getattr(W, k)})()
    for o in calls(p):
        assert o["best"] == 3 and o["nonfinite"] == 0 and np.isfinite(o["chunk_raw"]).all() and (o["scores"][broken] == -1e6).all()
    assert (p.calls, p.nonfinite_calls) == (3, 0)
    broken.append(3)
    with pytest.raises(TT.NothingWhole):
        calls(p, 1)
    assert (p.calls, p.nonfinite_calls) == (3, 1)
    body = SS.npz_bytes(dict(image=np.zeros((256, 256, 3), np.uint8), state=np.zeros(7, np.float32), instruction=np.array("x"), noise=np.zeros((V.CHUNK, 7), np.float32),
                             past_images=np.zeros((5, 256, 256, 3), np.uint8), past_valid=np.zeros(5, bool)))
    server = SS.Server(("localhost", 0), SS.make_handler(p))
    server.handle_error = lambda *a: None                 # it prints the error a second time
    loop = threading.Thread(target=server.serve_forever, daemon=True)
    loop.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(f"http://localhost:{server.server_port}/act", body), timeout=60)
        assert e.value.code == 500 and b"every draw" in e.value.read()
    finally:
        server.shutdown()
        loop.join()
        server.server_close()


def test_jepa_futures_are_the_two_ways_of_training(ckpts):
    """futures(): one pass a way with --jepa-bidir's flag, at the least noise time; without an action every draw has the same future, with one each has
    its own; the score is minus their squared distance."""
    p = T2._policy(ckpts["jepa"], tts_n=4, tts_pick="jepa")
    got = []
    p.tts.pick = (lambda pick: lambda chunks, seen, *a: got.append((chunks, dict(seen), pick(chunks, seen, *a))) or got[-1][2])(p.tts.pick)
    calls(p, 1)
    chunks, seen, (x, best, score) = got[0]
    with torch.no_grad():
        own, mean = TT.futures(p.vla, chunks, seen["ctx"], seen["b"])
        tau = torch.full((4,), V.S1.TAU_MIN)
        want = p.vla.jepa.predict(p.vla.jepa_pass(seen["ctx"], chunks, tau, dict(seen["b"], jepa_bidir=torch.ones(4, dtype=torch.bool)))[1])
        none = p.vla.jepa.predict(p.vla.jepa_pass(seen["ctx"], torch.randn_like(chunks), torch.ones(4), seen["b"])[1])
    assert torch.equal(own, want) and own.shape == (4, J.N_FUTURE, 64, p.vla.jepa.dim)
    assert torch.allclose(mean, none, atol=1e-5) and torch.allclose(mean, mean[:1].expand_as(mean), atol=1e-5)
    assert float((own[0] - own[1]).abs().max()) > 1e-6
    assert best == int((own - mean).pow(2).flatten(1).mean(1).argmin()) and torch.equal(x, chunks[best])


def test_hidden_rows(ckpts):
    """--jepa-hide-serve 1 is the closed route of training: b["jepa_open"] all False."""
    p, q = T2._policy(ckpts["jepa"]), T2._policy(ckpts["jepa"], jepa_hide_serve=1)
    plain = p.vla.action_velocity
    a = calls(p)
    p.vla.action_velocity = lambda ctx, x, tau, b: plain(ctx, x, tau, dict(b, jepa_open=torch.zeros(len(x), dtype=torch.bool)))
    b, c = calls(p), calls(q)
    assert all(np.array_equal(x["chunk_raw"], y["chunk_raw"]) for x, y in zip(b, c, strict=True))
    assert not np.array_equal(a[0]["chunk_raw"], c[0]["chunk_raw"]) and q.info["v2"]["jepa_hide_serve"] == 1 and v2_tag(q.info["v2"]).endswith("-hide")


def test_compiled_flow_and_the_draws(ckpts):
    """--compile-flow compiles for N rows and answers as the plain flow; watched() gives the compiled step back."""
    kw = dict(tts_n=3, tts_pick="medoid")
    a, p = calls(T2._policy(ckpts["jepa"], **kw)), T2._policy(ckpts["jepa"], compile_flow=1, **kw)
    assert p.info["compile_flow"]["on"], p.info["compile_flow"]
    b = calls(p)
    assert max(float(np.abs(x["chunk_raw"] - y["chunk_raw"]).max()) for x, y in zip(a, b, strict=True)) < 1e-3
    assert p.vla.action_velocity is p.flow and p.flow.plain_steps == 0 < p.flow.compiled_steps


@parametrize("kind, flags, why", [
    ("v2", dict(tts_n=0), "or more"), ("v2", dict(tts_pick="medoid"), "needs --tts-n"), ("v2", dict(tts_n=4, best_of=4), "both choose"),
    ("v2", dict(tts_n=4, tts_pick="jepa"), "--jepa-bidir above 0"), ("oneway", dict(tts_n=4, tts_pick="jepa"), "--jepa-bidir above 0"),
    ("jepa", dict(tts_n=4, tts_pick="jepa", cfg_scale=1.5), "--cfg-scale"), ("v2", dict(jepa_hide_serve=1), "--jepa-future 1")])
def test_refused(ckpts, kind, flags, why):
    with pytest.raises(SystemExit, match=why):
        T2._policy(ckpts[kind], **flags)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
