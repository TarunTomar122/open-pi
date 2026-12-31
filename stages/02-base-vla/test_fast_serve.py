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
"""Tests of sim_server.py's faster calls (fast_serve.py; V2.md, "Serving run v2"): --skip-unused-value, --compile-flow and --profile-latency, on
small random models on the CPU.

  uv run stages/02-base-vla/test_fast_serve.py

"Before" is the server of $OPI_FAST_REF (default REF), the last one without the flags.
"""
import gc
import http.client
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import weakref
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_serve as FS  # noqa: E402
import jepa_future as J  # noqa: E402
import sim_server as SS  # noqa: E402
import smoke_data  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_v2 as T2  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_FAST_REF", "d4e3beb")
KINDS = ("v2", "jepa", "look", "latent", "v1")
ARM = dict(state=[[-100.0] * 5, [100.0] * 5], gripper_state=[0.0, 100.0], gripper_action=[0.0, 100.0])


@fixture(scope="module")
def ckpts(tmp_path_factory):
    """Checkpoints of a plain run v2, --jepa-future --wrist ones for the SO-101 (jepa: --jepa-look 0, look: 1), an --action-latent one and a v1 one: {kind: (file, server flags)}."""
    smoke_data.make_root(T2.DATA)
    d, v2 = tmp_path_factory.mktemp("fast"), dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2)
    so = dict(wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT, jepa_future=1, jepa_tokens=64, jepa_model=J.DEFAULT_MODEL, video=False, no_video=True,
              video_all=1, so100_relative=True, so100_scale=[58, 98.2, 94.1, 67.9, 61.5], so100_degrees=[1.1, 1.0, 0.968, 0.95, 1.6],
              so100_arm=dict(old=ARM, new=ARM), fast_settings=None)
    lat = dict(video=True, action_latent=1, video_encoder="auto", video_augment=1)
    made = dict(v2=(T2.wake(T2.build()), v2, {}), **{k: (T2.wake(TJ.build(awake=True, look=k == "look")), v2 | so | dict(jepa_look=int(k == "look")), dict(robot="so101", so100_arm="degrees"))
                                                    for k in ("jepa", "look")},
                latent=(T2.wake(V.build_from_args(v2 | lat, stage="2b", weights="random")), v2 | lat, {}),
                v1=(V.build(T2.LM, "2b", weights="random", tiny=True, seed=0), dict(lm=T2.LM, stage="2b", tiny=True), {}))
    out = {}
    for k, (m, args, flags) in made.items():
        torch.save(dict(model=m.state_dict(), args=args, step=7), d / f"{k}.pt")
        out[k] = (d / f"{k}.pt", flags)
    return out


def policy(ckpts, kind, **kw):
    file, flags = ckpts[kind]
    return T2._policy(file, **{**flags, **kw})


def answers(p, n=3):
    """The answers to n made-up calls: without a past frame and with some, without a wrist view and with one."""
    return [SS.made_up_call(p, np.random.default_rng(k), k, wrist=k % 2 == 1)() for k in range(n)]


def apart(xs, ys, key="chunk_raw"):
    return max(float(np.abs(x[key] - y[key]).max()) for x, y in zip(xs, ys, strict=True))


def same(xs, ys, but=("seconds",)):
    for x, y in zip(xs, ys, strict=True):
        assert list(x) == list(y)
        for k in x:
            assert k in but or np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f"), k


class Count:
    """How often each part of a served model runs."""
    def __init__(self, p):
        self.n = dict(value=0, lm=0, flow=0)
        add = lambda k: lambda *a: self.n.__setitem__(k, self.n[k] + 1)
        self.hooks = [m.register_forward_hook(add(k)) for k, m in (("value", p.v2.value), ("lm", p.vla.lm), ("flow", p.vla.expert))]

    def take(self):
        n, self.n = self.n, dict.fromkeys(self.n, 0)
        return n


# ---------- 0. without the flags ----------
@parametrize("kind", KINDS)
def test_defaults_are_before(ckpts, tmp_path, kind, monkeypatch):
    """Every field of the answer and /info, from the server before and from this one."""
    p = subprocess.run(["git", "show", f"{REF}:stages/02-base-vla/sim_server.py"], cwd=HERE, capture_output=True, text=True)
    if p.returncode:
        pytest.skip(f"no commit {REF} here")
    file = tmp_path / "sim_server_before.py"
    file.write_text(p.stdout.replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})"))
    spec = importlib.util.spec_from_file_location("sim_server_before", file)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    ck, flags = ckpts[kind]
    a = dict(random=None, ckpt=str(ck), ema=False, tiny=False, device="cpu", precision="fp32", flow_steps=4, data_root=None, center_crop=1.0,
             stats=str(T2.DATA / "datasets" / "bridge_jpeg" / "meta" / "stats.json"), **{**dict.fromkeys(SS.V2_FLAGS), **flags})
    was, now = old.Policy(NS(**a)), SS.Policy(NS(**a))
    assert type(was).__module__ == "sim_server_before" and not hasattr(was, "flow")
    if was.v2 is not None and was.v2.value is not None:          # since 31 December Q reads the chunks inside the training range; a random model's leave it
        SS.scored_in_range(was.v2.value, was.info["action_clip"])
    with monkeypatch.context() as m:
        m.setattr(SS, "RobotNorm", old.RobotNorm)          # made_up_call asks what the robot's statistics are
        before = answers(was)
    same(before, answers(now))
    assert {k: v for k, v in was.info.items() if k != "load_seconds"} == {k: v for k, v in now.info.items() if k != "load_seconds"}


# ---------- 1. --skip-unused-value ----------
@parametrize("kind", ("v2", "jepa", "look", "latent"))
def test_skip_value(ckpts, kind):
    """One chunk a call: the same chunk to the last bit, no value expert and one pass of the language model in place of two."""
    p, q = policy(ckpts, kind), policy(ckpts, kind, skip_unused_value=1)
    cp, cq, keys = Count(p), Count(q), list(q.vla.state_dict())
    a, b = answers(p), answers(q)
    assert apart(a, b) == apart(a, b, "chunk_norm") == 0.0
    same(a, b, but=("seconds", "value", "scores"))
    assert all(np.isfinite(x["value"]) and len(x["scores"]) == 1 for x in a) and all(np.isnan(x["value"]) and len(x["scores"]) == 0 for x in b)
    assert cp.take() == dict(value=3, lm=6, flow=12) and cq.take() == dict(value=0, lm=3, flow=12)
    # the model is whole again after a call, also after one that fails
    assert q.v2.value is not None and list(q.vla.state_dict()) == keys
    call, q.pick = SS.made_up_call(q, np.random.default_rng(0)), "mean"
    q.vla.lm.register_forward_pre_hook(lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        call()
    assert q.v2.value is not None and list(q.vla.state_dict()) == keys


@parametrize("kind", ("v2", "jepa"))
def test_skip_value_best_of(ckpts, kind, capsys):
    """Several chunks a call: the value expert still picks, with the same scores; so does a server whose best_of changes later."""
    p, q = policy(ckpts, kind, best_of=3), policy(ckpts, kind, best_of=3, skip_unused_value=1)
    assert "does nothing with --best-of 3" in capsys.readouterr().out and q.info["skip_unused_value"] is False
    c = Count(q)
    a, b = answers(p), answers(q)
    same(a, b)
    assert c.take() == dict(value=3, lm=6, flow=12) and all(len(x["scores"]) == 3 for x in b)
    q.best_of = 1
    answers(q)
    assert c.take() == dict(value=0, lm=3, flow=12)


def test_skip_value_with_text(ckpts):
    """With written reasoning and with guidance too: the same text and the same chunk."""
    for kw in (dict(reasoning="on"), dict(reasoning="subtask"), dict(cfg_scale=2.0)):
        a, b = (answers(policy(ckpts, "v2", **kw, **more), 2) for more in ({}, dict(skip_unused_value=1)))
        same(a, b, but=("seconds", "value", "scores"))


def test_skip_value_without_one(ckpts):
    """A v1 checkpoint has no value expert: nothing to leave out."""
    p = policy(ckpts, "v1", skip_unused_value=1)
    assert p.skip_value is False
    same(answers(policy(ckpts, "v1")), answers(p))


# ---------- 2. --compile-flow ----------
@fixture
def graphs():
    """How many graphs torch compiled since the test began. (It would take another test's graph for a model of the same shapes: forget them.)"""
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    n = lambda: counters["stats"].get("unique_graphs", 0)
    was = n()
    return lambda: n() - was


def close_enough(a, b):
    worst = apart(a, b, "chunk_norm")
    assert worst < 1e-5, worst
    return worst


@parametrize("kind", KINDS)
def test_compiled(ckpts, kind, graphs, capsys):
    """The compiled flow gives the plain chunk, with and without past frames and a wrist view, for a short and a longer instruction, from one graph that is made
    before the first real call."""
    p, q = policy(ckpts, kind, flow_steps=10), policy(ckpts, kind, flow_steps=10, compile_flow=1)
    info = q.info["compile_flow"]
    assert info["on"] and info["max_difference"] < 1e-5 and info["room"] % FS.BLOCK == 0 and q.calls == 0 and "compile_flow" not in p.info, info
    assert graphs() == 1
    json.dumps(q.info)
    steps, plain = q.flow.compiled_steps, q.flow.plain_steps
    close_enough(answers(p), answers(q))
    assert q.flow.compiled_steps - steps == 30 and q.flow.plain_steps == plain and graphs() == 1 and q.flow.read == []

    def say(x, text):
        r = np.random.default_rng(1)
        pic, st, nz = r.integers(0, 256, (6, 256, 256, 3), dtype=np.uint8), np.array([0.3, 0.02, 0.07, 0.05, -0.1, 0.2, 1.0], np.float32), r.standard_normal((8, 7)).astype(np.float32)
        return x.act(pic[0], st, text, nz) if x.v2 is None else x.act_v2(pic[0], st, text, nz, pic[1:], np.ones(5, bool))
    close_enough([say(p, "stop")], [say(q, "stop")])
    close_enough([say(p, "put the red cube " * 8)], [say(q, "put the red cube " * 8)])
    assert q.flow.plain_steps == plain and graphs() == 1
    # longer than the room: the plain step to the last bit, no new graph
    q.flow.room = 64
    same([say(p, "put the red cube")], [say(q, "put the red cube")])
    assert q.flow.plain_steps == plain + 10 and graphs() == 1 and q.flow.step is not None and capsys.readouterr().out.count("has room for 64") == 1


def test_compiled_two_way(ckpts, tmp_path, graphs):
    """--jepa-bidir-serve 1, whose rows read the actions at every step: the compiled flow gives the plain chunk from one graph, and not the chunk of the default. A
    --jepa-bidir checkpoint served by default is the one-way server, compiled or not."""
    file, flags = ckpts["look"]
    ck = torch.load(file, weights_only=False)
    torch.save(dict(ck, args=dict(ck["args"], jepa_bidir=0.5)), tmp_path / "two.pt")
    serve = lambda **kw: T2._policy(tmp_path / "two.pt", **flags, flow_steps=10, **kw)
    one, two = answers(serve()), answers(serve(jepa_bidir_serve=1))
    same(answers(policy(ckpts, "look", flow_steps=10)), one)
    assert apart(one, two, "chunk_norm") > 1e-4
    for kw, want in ((dict(jepa_bidir_serve=1), two), ({}, one)):
        was, q = graphs(), serve(compile_flow=1, **kw)
        info, plain = q.info["compile_flow"], q.flow.plain_steps
        assert info["on"] and info["max_difference"] < 1e-5, info
        close_enough(want, answers(q))
        assert q.flow.plain_steps == plain and graphs() - was <= 1
    same(two, answers(serve(jepa_bidir_serve=1, skip_unused_value=1)), but=("seconds", "value", "scores"))


@parametrize("kw", (dict(best_of=3), dict(cfg_scale=2.0), dict(best_of=2, cfg_scale=1.5), dict(skip_unused_value=1, profile_latency=1)), ids=str)
def test_compiled_settings(ckpts, kw, graphs):
    """With several chunks a call, with guidance (two prefixes a step) and with the other flags."""
    p, q = policy(ckpts, "look", **{k: v for k, v in kw.items() if k in ("best_of", "cfg_scale")}), policy(ckpts, "look", compile_flow=1, **kw)
    plain = q.flow.plain_steps
    close_enough(answers(p), answers(q))
    assert q.flow.plain_steps == plain and graphs() == 1
    rows = q.chunks_v2([raw_of(q, k) for k in range(5)], torch.randn(5, V.CHUNK, q.D, generator=TJ.gen()))      # another number of rows: plain
    assert rows.shape[0] == 5 and q.flow.plain_steps > plain and graphs() == 1


def raw_of(p, k):
    r = np.random.default_rng(k)
    pic = r.integers(0, 256, (6, 256, 256, 3), dtype=np.uint8)
    return p.raw_v2(pic[0], (p.norm.n.s_lo + p.norm.n.s_hi) / 2, "pick up the cube", pic[1:], np.ones(5, bool))[0]


def test_compiled_with_text(ckpts, graphs):
    """The room holds the longest text the model may write, and the warm-up writes none."""
    p, q = policy(ckpts, "v2", reasoning="on"), policy(ckpts, "v2", reasoning="on", compile_flow=1)
    assert q.reasoning == "on" and q.episodes == {} and q.info["compile_flow"]["room"] >= W.MAX_NEW + W.CAPS["memory"]
    plain = q.flow.plain_steps
    close_enough(answers(p, 2), answers(q, 2))
    assert q.flow.plain_steps == plain and graphs() == 1


def test_never_compiles_again(ckpts, graphs, capsys):
    """An input that torch would compile again for: the plain flow serves from then on, to the last bit, the log says it once and /info why."""
    p, q = policy(ckpts, "v2"), policy(ckpts, "v2", compile_flow=1)
    assert q.told_info()["compile_flow"]["on"] and "why" not in q.told_info()["compile_flow"]
    p.amp = q.amp = torch.autocast("cpu", dtype=torch.bfloat16)
    capsys.readouterr()
    same(answers(p), answers(q))
    i = q.told_info()["compile_flow"]
    assert graphs() == 1 and i["on"] is False and "compile the step again" in i["why"] and (i["compiled_steps"], i["plain_steps"]) == (0, 12) and "compiled_call_ms" not in i
    assert capsys.readouterr().out.count("WARNING --compile-flow is off") == 1


def test_plain_python_is_told(ckpts, capsys):
    """If torch runs the compiled step as plain Python without a word, /info does not call it compiled."""
    p, q = policy(ckpts, "v2"), policy(ckpts, "v2", compile_flow=1)
    q.flow.step = q.flow.traced
    capsys.readouterr()
    close_enough(answers(p), answers(q))
    i = q.told_info()["compile_flow"]
    assert i["on"] is False and "plain Python" in i["why"] and (i["compiled_steps"], i["plain_steps"]) == (0, 12) and capsys.readouterr().out.count("WARNING") == 1


@parametrize("kind, kw", (("v2", {}), ("v1", {}), ("v2", dict(best_of=3)), ("look", dict(skip_unused_value=1))), ids=str)
def test_not_finite(ckpts, kind, kw, capsys):
    """Compiled steps that start to make nan halfway through a later call: that call is made again with the plain flow, and so are all later ones."""
    p, q, n = policy(ckpts, kind, **kw), policy(ckpts, kind, compile_flow=1, **kw), []
    good = q.flow.step

    def third(*a):
        n.append(1)
        return good(*a) * (float("nan") if len(n) == 7 else 1.0)
    q.flow.step = third
    capsys.readouterr()
    want, got = answers(p), answers(q)
    close_enough(want[:1], got[:1])
    same(want[1:], got[1:])
    i = q.told_info()
    assert len(n) == 8 and i["nonfinite_calls"] == 0 and i["calls"] == 3 and i["compile_flow"]["on"] is False and "not finite" in i["compile_flow"]["why"]
    assert capsys.readouterr().out.count("WARNING --compile-flow is off") == 1


# mistakes in the padded step, as (what the expert reads, its batch, the length before padding) -> the wrong pair
BUGS = dict(
    padding_seen=lambda c, b, n: (dict(c, read_mask=torch.ones_like(c["read_mask"])), b),
    positions_shifted=lambda c, b, n: (c, dict(b, act_pos=b["act_pos"] + c["read_mask"].shape[1] - n)),
    prompt_end_hidden=lambda c, b, n: (dict(c, read_mask=c["read_mask"] & (torch.arange(c["read_mask"].shape[1]) < n - 10)), b),
    state_off=lambda c, b, n: (c, dict(b, state=1.05 * b["state"] + 0.05)))
LOOK_BUG = dict(looks_elsewhere=lambda c, b, n: (dict(c, raw_v0=c["raw_v0"].roll(5, 1)), b))      # --jepa-look 1: each row at another cell


@parametrize("precision", ("fp32", "bf16"))
@parametrize("kind", ("v2", "jepa", "look"))
def test_mistakes_are_caught(ckpts, kind, precision, monkeypatch):
    """The start refuses each mistake by the check of the padding, and by the chunks in the served precision alone; not the right step."""
    real = FS.CompiledFlow.padded
    monkeypatch.setattr(torch, "compile", lambda f, **k: f)           # the mistakes are ours, not the compiler's
    q = policy(ckpts, kind, flow_steps=10, compile_flow=1, precision=precision)
    i = q.info["compile_flow"]
    assert "did not keep" in i["why"] and i["padding_difference"] < 1e-5 and i["limit"] <= (5e-4 if precision == "fp32" else 5e-3)
    for name, bug in (BUGS | (LOOK_BUG if kind == "look" else {})).items():
        monkeypatch.setattr(FS.CompiledFlow, "padded", lambda self, ctx, b, bug=bug: bug(*real(self, ctx, b), ctx["read_mask"].shape[1]))
        for exact, said in ((FS.EXACT, "the padded chunk"), (9.0, "the compiled chunk")):
            with monkeypatch.context() as m:
                m.setattr(FS, "EXACT", exact)
                why = q.warm_flow()["why"]
            assert said in why and "away from the plain one" in why, (name, why)


@parametrize("kind", ("v2", "jepa", "look"))
def test_compiled_bf16(ckpts, kind):
    """The right step passes in bfloat16 too, well inside the limit that rounding sets."""
    i = policy(ckpts, kind, flow_steps=10, compile_flow=1, precision="bf16").info["compile_flow"]
    assert i["on"] and 0 < i["rounding"] < i["max_difference"] * 4 and i["max_difference"] < 0.7 * i["limit"] and i["limit"] <= 5e-3 and i["checked_calls"] == 4, i


def test_compile_falls_back(ckpts, monkeypatch, capsys):
    """No compiler, an error halfway through an episode, or another chunk: the plain flow serves, to the last bit, and the server says so."""
    want = answers(policy(ckpts, "v2"))

    def broken(*a, **k):
        def f(*a, **k):
            raise RuntimeError("no compiler here")
        return f
    with monkeypatch.context() as m:
        m.setattr(torch, "compile", broken)
        q = policy(ckpts, "v2", compile_flow=1)
    said = capsys.readouterr().out
    assert q.info["compile_flow"]["on"] is False and "no compiler here" in q.info["compile_flow"]["why"] and "WARNING" in said and "OFF" in said
    same(want, answers(q))
    # wrong numbers
    with monkeypatch.context() as m:
        m.setattr(torch, "compile", lambda f, **k: lambda *a: f(*a) + 0.01)
        q = policy(ckpts, "v2", compile_flow=1)
    assert q.info["compile_flow"]["on"] is False and "away from the plain one" in q.info["compile_flow"]["why"]
    same(want, answers(q))
    # and nan
    with monkeypatch.context() as m:
        m.setattr(torch, "compile", lambda f, **k: lambda *a: f(*a) * float("nan"))
        q = policy(ckpts, "v2", compile_flow=1)
    assert q.info["compile_flow"]["on"] is False
    # an error in the third step of a later call
    q, n = policy(ckpts, "v2", compile_flow=1), []
    good = q.flow.step

    def third(*a):
        n.append(1)
        return broken()() if len(n) == 3 else good(*a)
    q.flow.step = third
    first = answers(q, 1)
    close_enough(want[:1], first)
    assert q.flow.step is None and len(n) == 3 and "no compiler here" in capsys.readouterr().out and q.told_info()["compile_flow"]["on"] is False
    same(want, answers(q))
    # a call that is wrong in itself keeps its own error, and the compiled flow stays
    q = policy(ckpts, "v2", compile_flow=1)
    with pytest.raises(ValueError, match="noise must be"):
        q.act_v2(np.zeros((256, 256, 3), np.uint8), np.zeros(7), "x", np.zeros((3, 3)), np.zeros((5, 256, 256, 3), np.uint8), np.zeros(5, bool))
    assert q.flow.step is not None


# ---------- 3. --profile-latency, /health ----------
@parametrize("flags", ({}, dict(skip_unused_value=1), dict(skip_unused_value=1, compile_flow=1), dict(reasoning="subtask")), ids=str)
def test_latency(ckpts, flags, capsys):
    """The same answer with the stage times on, and stages that add up."""
    p, q = policy(ckpts, "latent", **flags), policy(ckpts, "latent", profile_latency=1, **flags)
    capsys.readouterr()
    same(answers(p), answers(q))
    ms, said = q.last_ms, capsys.readouterr().out.splitlines()
    assert list(ms) == ["total_ms", "vision_ms", "lm_ms", "flow_ms", "value_ms", "other_ms"] and list(p.last_ms) == ["total_ms"]
    assert abs(ms["total_ms"] - sum(v for k, v in ms.items() if k != "total_ms")) < 0.5 and all(ms[k] > 0 for k in ("vision_ms", "lm_ms", "flow_ms"))
    assert (ms["value_ms"] > 0) == ("skip_unused_value" not in flags) and len(said) == 3 and said[0].startswith("call 1: total ")


def test_http(ckpts):
    """/act, /info and /health of a server with every flag on, over one connection, as sim_client.py and the arm's client ask."""
    q = policy(ckpts, "look", skip_unused_value=1, compile_flow=1, profile_latency=1)
    srv = HTTPServer(("127.0.0.1", 0), SS.make_handler(q))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=60)

    def ask(how, path, body=None):
        c.request(how, path, body)
        r = c.getresponse()
        return r.status, r.read()
    try:
        assert json.loads(ask("GET", "/health")[1]) == dict(ok=True, calls=0, nonfinite_calls=0, latency=q.last_ms)
        r = np.random.default_rng(0)
        pic = r.integers(0, 256, (7, 256, 256, 3), dtype=np.uint8)
        code, got = ask("POST", "/act", SS.npz_bytes(dict(image=pic[0], state=np.zeros(7, np.float32), instruction="pick up the cube", past_images=pic[1:6], wrist_image=pic[6],
                                                          noise=r.standard_normal((8, 7)).astype(np.float32), past_valid=np.ones(5, bool), episode="e", step=0)))
        z = np.load(SS.io.BytesIO(got), allow_pickle=False)
        assert code == 200 and set(z) == {"chunk_norm", "chunk_raw", "state_norm", "wrist", "seconds", "nonfinite", "text", "role", "best", "scores", "value", "cut"}
        h, info = json.loads(ask("GET", "/health")[1]), json.loads(ask("GET", "/info")[1])
        assert h["calls"] == info["calls"] == 1 and h["latency"]["total_ms"] > 0 and h["latency"]["value_ms"] == 0 and info["compile_flow"]["on"] and info["skip_unused_value"]
        assert ask("GET", "/other")[0] == 404
    finally:
        c.close()
        srv.shutdown()


class Serving:
    """A policy behind the server main() starts, on a free port; ask() opens a connection of its own unless it gets one."""
    def __init__(self, p):
        self.srv = SS.HTTPServer(("127.0.0.1", 0), SS.make_handler(p))
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.at = self.srv.server_address

    def open(self, timeout=60):
        return http.client.HTTPConnection(*self.at, timeout=timeout)

    def ask(self, how, path, body=None, c=None):
        mine = c or self.open()
        mine.request(how, path, body)
        r = mine.getresponse()
        out = r.status, r.read(), r.getheader("Connection")
        if c is None:
            mine.close()
        return out

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.srv.shutdown()
        self.thread.join(10)
        self.srv.server_close()


def body(k=0, **more):
    r = np.random.default_rng(k)
    pic = r.integers(0, 256, (6, 256, 256, 3), dtype=np.uint8)
    return SS.npz_bytes(dict(image=pic[0], state=np.array([0.3, 0.02, 0.07, 0.05, -0.1, 0.2, 1.0], np.float32), instruction="pick up the cube", past_images=pic[1:],
                             noise=r.standard_normal((8, 7)).astype(np.float32), past_valid=np.ones(5, bool), episode="e", step=0) | more)


def test_monitor_cannot_block(ckpts):
    """Monitors that hold on to a /health or /info connection, or never finish a request: the arm still gets its chunks, and /health answers
    during a call."""
    p = policy(ckpts, "v2")
    want = p.act_v2(**{k: v for k, v in np.load(SS.io.BytesIO(body())).items() if k not in ("state", "episode", "step", "instruction")},
                    state_raw=np.array([0.3, 0.02, 0.07, 0.05, -0.1, 0.2, 1.0], np.float32), instruction="pick up the cube")
    with Serving(p) as s:
        held = [socket.create_connection(s.at, timeout=10) for _ in range(4)]          # the last one never says a word
        for c, text in zip(held, (b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n\r\n", b"GET /info HTTP/1.1\r\nHost: x\r\n\r\n",
                                  b"POST /act HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\nabc")):
            c.sendall(text)
        assert held[0].recv(20).startswith(b"HTTP/1.1 200") and held[1].recv(20).startswith(b"HTTP/1.1 200")
        arm = s.open(timeout=30)
        code, got, kept = s.ask("POST", "/act", body(), arm)
        z = np.load(SS.io.BytesIO(got), allow_pickle=False)
        assert code == 200 and kept is None and np.array_equal(z["chunk_raw"], want["chunk_raw"])
        assert s.ask("GET", "/health")[2] == "close"
        while held[0].recv(4096):              # the server hangs up on the monitor
            pass
        # during a call
        real, inside, go, where = p.act_v2, threading.Event(), threading.Event(), []

        def slow(*a, **k):
            where.append(threading.get_ident())
            inside.set()
            assert go.wait(30)
            return real(*a, **k)
        p.act_v2, out = slow, []
        t = threading.Thread(target=lambda: out.append(s.ask("POST", "/act", body(), arm)))
        t.start()
        assert inside.wait(30) and json.loads(s.ask("GET", "/health")[1])["ok"] and s.ask("GET", "/info")[0] == 200 and not out
        go.set()
        t.join(30)
        assert out[0][0] == 200 and where == [s.thread.ident]            # the model runs on the thread that serves, whatever the connection
        for c in (*held, arm):
            c.close()


def test_one_call_at_a_time(ckpts):
    """Two arms at once: their calls never overlap. An error goes to its own client, and the server goes on."""
    p = policy(ckpts, "v2")
    real, now, most = p.act_v2, [], []

    def act(*a, **k):
        now.append(1)
        most.append(len(now))
        time.sleep(0.02)
        try:
            return real(*a, **k)
        finally:
            now.pop()
    p.act_v2 = act
    with Serving(p) as s:
        out = []
        ts = [threading.Thread(target=lambda k=k: out.append(s.ask("POST", "/act", body(k))[0])) for k in range(4)]
        [t.start() for t in ts]
        [t.join(60) for t in ts]
        assert out == [200] * 4 and most == [1] * 4
        code, said, _ = s.ask("POST", "/act", body(noise=np.zeros((3, 3), np.float32)))
        assert code == 500 and b"noise must be" in said and s.ask("POST", "/act", body())[0] == 200


def test_failed_call_is_forgotten(ckpts):
    """What a failed call held is free once its client has the answer, without the garbage collector: after a full card the next call may fit."""
    p, held = policy(ckpts, "v2"), []

    def fail(*a, **k):
        x = torch.zeros(1000)
        held.append(weakref.ref(x))
        raise RuntimeError("out of memory")
    p.act_v2 = fail
    with Serving(p) as s:
        gc.collect()
        gc.disable()
        try:
            for _ in range(3):
                assert s.ask("POST", "/act", body())[0] == 500
            end = time.monotonic() + 10
            while any(r() is not None for r in held) and time.monotonic() < end:       # the connection's thread ends after its answer
                time.sleep(0.05)
            assert len(held) == 3 and all(r() is None for r in held)
        finally:
            gc.enable()


def test_stand_in_without_chunks(ckpts, monkeypatch):
    """Without --compile-flow the server asks no more of act_plan's answer than before."""
    p = policy(ckpts, "v2")
    monkeypatch.setattr(W, "act_plan", lambda *a, **k: dict(actions=torch.zeros(V.CHUNK, 7), text="", best=0, scores=None, value=None))
    assert answers(p, 1)[0]["chunk_norm"].shape == (V.CHUNK, 7)


def test_one_episode_at_a_time(ckpts):
    """With written reasoning the policy remembers one episode: a second client waits until the first one closes its connection, as before."""
    p = policy(ckpts, "v2", reasoning="on")
    with Serving(p) as s:
        first, out = s.open(), []
        assert s.ask("POST", "/act", body(), first)[0] == 200
        t = threading.Thread(target=lambda: out.append(s.ask("POST", "/act", body(1, episode="other"))[0]))
        t.start()
        t.join(1)
        assert t.is_alive() and list(p.episodes) == ["e"] and s.ask("POST", "/act", body(step=4), first)[0] == 200 and s.ask("GET", "/health")[0] == 200
        first.close()
        t.join(60)
        assert out == [200] and list(p.episodes) == ["other"]


# ---------- 4. the staged data ----------
def test_mix_cache_name(tmp_path, monkeypatch):
    """The name of the staged mix does not read the server's files: from a copy of the code it reads, without them, it is the same. A change to that
    code does change it."""
    sys.path.insert(0, str(HERE.parent / "06-v2-data"))
    import mix_cache as MC
    root, copy = tmp_path / "data" / "v2", tmp_path / "stages"
    root.mkdir(parents=True)
    name = lambda: MC.fingerprint("train", NS(data_root=str(tmp_path / "data")), root)
    was, files = name(), sorted({f for pat in MC.CODE for f in MC.STAGES.glob(pat)})
    assert not {"fast_serve.py", "sim_server.py", "test_fast_serve.py"} & {f.name for f in files}
    for f in files:
        to = copy / f.relative_to(MC.STAGES)
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(f.read_bytes())
    monkeypatch.setattr(MC, "STAGES", copy)
    assert name() == was
    (copy / "02-base-vla" / "v2.py").write_bytes(b"#")
    assert name() != was


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-x", *sys.argv[1:]]))
