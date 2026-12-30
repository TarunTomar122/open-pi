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
"""Tests of V-JEPA 2.1 as the frozen encoder (--jepa-model; stages/02-base-vla/vjepa21.py), --jepa-compile and --jepa-async-stream (V2.md, section 5q). Small random encoders
on the CPU; no real weights are read. That nothing moves with the flags off against older code is in test_jepa_v2_upgrades.py and test_jepa_future.py.

  uv run tests/test_vjepa21_and_stream.py
"""
import contextlib
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_jepa_v2_upgrades as T5  # noqa: E402
from test_jepa_v2_upgrades import J, TJ, V2, ask, before, build, collate, differs, forward, gen, grads, raws, runs, without  # noqa: E402, F401
import vjepa21 as N  # noqa: E402

fixture, parametrize, skipif = pytest.fixture, pytest.mark.parametrize, pytest.mark.skipif

NEW = "apiantonio/vjepa2.1-vit-large-384"
DIM = J.TINY_DIM
FLAGS = ("--steps", "4", "--val-every", "2", "--quality-start", "9", "--jepa-joint", "0.5", "--jepa-lm-queries", "0.1", *T5.NEW, *TJ.JEPA)


def encoder(model=NEW, **k):
    return J.JepaEncoder(model, 64, "cpu", tiny=True, **k)


@fixture(scope="module")
def old():
    return encoder(J.DEFAULT_MODEL)


@fixture(scope="module")
def new():
    return encoder()


def pictures(n=3, clip=False):
    return torch.randint(0, 256, (n, *([2] if clip else []), 256, 256, 3), dtype=torch.uint8, generator=gen())


# ---------- V-JEPA 2.1 ----------
def meta_way(sd, x, heads, layers):
    """The encoder written out as Meta's code computes it (app/vjepa_2_1/models), place by place, from the same weights. x [N, frames, 3, H, W]."""
    n, t, _, h, w = x.shape
    y = F.conv3d(x.transpose(1, 2), sd["proj.weight"], sd["proj.bias"], stride=(2, 16, 16)).flatten(2).transpose(1, 2) + sd["kind"]
    size = y.shape[-1] // heads
    third, rows, cols = 2 * ((size // 3) // 2), h // 16, w // 16

    def turned(q):
        q = q.clone()
        for i in range(q.shape[2]):
            at = (i // (rows * cols), (i % (rows * cols)) // cols * 15 / (rows - 1), i % cols * 15 / (cols - 1))
            for a in range(3):
                for k in range(third // 2):
                    angle, j = at[a] / 10000 ** (k / (third / 2)), a * third + 2 * k
                    u, v = q[:, :, i, j].clone(), q[:, :, i, j + 1].clone()
                    q[:, :, i, j], q[:, :, i, j + 1] = u * math.cos(angle) - v * math.sin(angle), v * math.cos(angle) + u * math.sin(angle)
        return q
    linear = lambda at, z: F.linear(z, sd[at + ".weight"], sd[at + ".bias"])
    norm = lambda at, z: F.layer_norm(z, z.shape[-1:], sd[at + ".weight"], sd[at + ".bias"], 1e-6)
    for i in range(layers):
        z = norm(f"layer.{i}.norm1", y)
        q, k, v = (linear(f"layer.{i}.attention.{a}", z).view(n, -1, heads, size).transpose(1, 2) for a in ("query", "key", "value"))
        q, k = turned(q), turned(k)
        y = y + linear(f"layer.{i}.attention.proj", ((q @ k.transpose(-1, -2) / size ** 0.5).softmax(-1) @ v).transpose(1, 2).flatten(2))
        y = y + linear(f"layer.{i}.mlp.fc2", F.gelu(linear(f"layer.{i}.mlp.fc1", norm(f"layer.{i}.norm2", y))))
    return norm("layernorm", y)


@parametrize("shape", [(2, 48, 64), (4, 64, 64), (2, 256, 256)])
def test_encoder_is_metas(shape):
    """Each angle on a pair of neighbours, places counted on a grid of 16 at every size, the vector of a clip: the features of Meta's formulas."""
    torch.manual_seed(1)
    net = N.Encoder(32, 2, 2, 2).eval()          # heads of 16: 4 for time, row and column each, and 4 that do not turn
    torch.nn.init.normal_(net.kind)
    x = torch.randn(1, shape[0], 3, *shape[1:])
    with torch.no_grad():
        got = net(pixel_values_videos=x).last_hidden_state
        assert got.shape == (1, shape[0] // 2 * shape[1] // 16 * shape[2] // 16, 32)
        assert torch.allclose(got, meta_way(net.state_dict(), x, 2, 2), atol=2e-5)
        # each of the three things that no shape shows is in the numbers
        cos, _ = N.places(1, 24, 24, 16, "cpu")
        assert torch.equal(cos[:, 4], cos[:, 5]) and not torch.equal(cos[:, 4], cos[:, 6]) and torch.equal(cos[:, 12:], torch.ones(576, 4))
        assert math.isclose(float(cos[24 * 23, 4]), math.cos(15), abs_tol=1e-5) and math.isclose(float(cos[24, 4]), math.cos(15 / 23), abs_tol=1e-5)
        net.kind.zero_()
        assert not torch.allclose(net(pixel_values_videos=x).last_hidden_state, got, atol=1e-3)


def test_grid(new, raws):
    """At 384 pixels the 24 x 24 patches become the same 8 x 8 tokens as V-JEPA 2's 16 x 16, 3 x 3 of them each, in the same places."""
    f = pictures()
    z = new.features(f)
    assert z.shape == (3, 576, DIM) and "V-JEPA 2.1" in new.describe() and "384" in new.describe()
    t = new(f)
    assert t.shape == (3, 64, DIM) and t.dtype == torch.float32
    cell = F.layer_norm(z, (DIM,)).view(3, 24, 24, DIM)[1, 6:9, 15:18].mean((0, 1))          # row 2, column 5
    assert torch.allclose(t[1, 2 * 8 + 5], cell, atol=1e-5)
    x = F.interpolate(f.permute(0, 3, 1, 2).float() / 255, size=(384, 384), mode="bilinear", align_corners=False)
    x = ((x - torch.tensor(J.MEAN)[:, None, None]) / torch.tensor(J.STD)[:, None, None])[:, None].repeat(1, 2, 1, 1, 1)
    with torch.no_grad():
        assert torch.allclose(new.net(pixel_values_videos=x).last_hidden_state, z, atol=1e-5)
    # a frame twice is the clip of it twice, and the order in a real clip counts
    clip = pictures(2, clip=True)
    assert torch.allclose(new(f[:, None].repeat(1, 2, 1, 1, 1)), t, atol=1e-5) and not torch.allclose(new(clip), new(clip.flip(1)), atol=1e-3)
    # the batch: the same shapes, and the change is the difference of the two frames' own features
    b = collate(raws)
    d = J.with_targets(b, new, joint=True)
    assert d["jepa_delta"].shape == d["jepa_both"].shape == (4, 2, 64, DIM) and d["jepa_now"].shape == (4, 1, 64, DIM)
    z = new(b["video_frames"].flatten(0, 1)).unflatten(0, (-1, 3))
    assert torch.allclose(d["jepa_delta"][b["video_rows"]], z[:, 1:] - z[:, :1], atol=1e-5)
    # and it is another target than V-JEPA 2's, also at V-JEPA 2's own size
    small = encoder(side=256)
    assert small.features(f).shape == (3, 256, DIM) and small(f).shape == t.shape and not torch.allclose(small(f), t, atol=1e-2)


def test_layer(raws):
    """--jepa-target-layer 12 with V-JEPA 2.1: the state after its 12th layer, from 12 layers' work."""
    whole, e, seen = encoder(layer=23), encoder(layer=12), []
    whole.net.layer[11].register_forward_hook(lambda _, i, o: seen.append(o))
    f = pictures(2)
    whole.features(f)
    assert len(e.net.layer) == 12 and isinstance(e.net.layernorm, torch.nn.Identity) and torch.equal(e.features(f), seen[0]) and "layer 12 of 24" in e.describe()
    with pytest.raises(ValueError, match="1 to 23"):
        encoder(layer=24)


def test_refusals():
    assert [J.check_tokens(n, NEW) for n in (1, 4, 16, 64)] == [1, 2, 4, 8] and J.check_tokens(256, J.DEFAULT_MODEL) == 16
    with pytest.raises(ValueError, match="24 x 24"):
        J.check_tokens(256, NEW)
    with pytest.raises(ValueError, match="1, 4, 16, 64 or 256"):
        J.check_tokens(9, NEW)          # 3 x 3 divides 24 but not the 16 of the rows' own look
    assert J.check_tokens(256, NEW, 256) == 16 and [J.side_of(*x) for x in ((NEW,), (NEW, 256), (NEW, 384), (J.DEFAULT_MODEL,), (J.DEFAULT_MODEL, 256))] == [384, 256, 384, 256, 256]
    for side in (300, 320, 512):
        with pytest.raises(ValueError, match="384 or 256"):
            encoder(side=side)
    with pytest.raises(ValueError, match="256 alone"):
        encoder(J.DEFAULT_MODEL, side=384)


def test_weights_from_a_file(tmp_path, monkeypatch):
    """The names of the pinned file, with the parts of it that we leave out; a weight that is missing, unknown or of another shape is an error."""
    from safetensors.torch import save_file
    torch.manual_seed(3)
    shape = dict(dim=DIM, heads=2, layers=2, mlp_ratio=2)
    net = N.Encoder(**shape).eval()
    torch.nn.init.normal_(net.kind)
    theirs = lambda k: "encoder." + {"proj.weight": "embeddings.patch_embeddings.proj.weight", "proj.bias": "embeddings.patch_embeddings.proj.bias", "kind": "embeddings.video_mod_embed"}.get(
        k, k.replace("layernorm.", "norms_block.3."))
    w = {theirs(k): v.clone() for k, v in net.state_dict().items()}
    assert {N.ours(k) for k in w} == set(net.state_dict())
    more = {"encoder.embeddings.img_mod_embed": (1, 1, DIM), "encoder.embeddings.patch_embeddings_img.proj.weight": (DIM, 3, 1, 16, 16), "encoder.norms_block.0.weight": (DIM,),
            "encoder.norms_block.2.bias": (DIM,), "predictor.layer.0.norm1.weight": (24,)}
    w.update({k: torch.randn(s) for k, s in more.items()})
    at = tmp_path / "v"
    at.mkdir()
    save_file(w, at / "model.safetensors")
    monkeypatch.setitem(J.MODELS, str(at), dict(J.MODELS[NEW], revision="main", dim=DIM, shape=shape))
    e, f = J.JepaEncoder(str(at), 64, "cpu"), pictures(2)
    assert differs(dict(e.net.state_dict()), dict(net.state_dict())) == [] and "@ main" in e.describe() and e.dim == DIM and not any(p.requires_grad for p in e.net.parameters())
    x = F.interpolate(f.movedim(-1, 1).float() / 255, size=384, mode="bilinear", align_corners=False)
    x = ((x - torch.tensor(J.MEAN)[:, None, None]) / torch.tensor(J.STD)[:, None, None])[:, None].expand(-1, 2, -1, -1, -1)
    with torch.no_grad():
        assert torch.allclose(e.features(f), net(pixel_values_videos=x).last_hidden_state, atol=1e-5)
    name = theirs("layer.1.mlp.fc1.weight")
    for bad in ({k: v for k, v in w.items() if k != name}, {**w, "encoder.layer.2.norm1.weight": torch.ones(DIM)}, {**w, name: w[name][:, :-1].clone()}):
        save_file(bad, at / "model.safetensors")
        with pytest.raises(RuntimeError, match="[Mm]issing|[Uu]nexpected|size mismatch"):
            J.JepaEncoder(str(at), 64, "cpu")


def test_real_shape():
    """The real ViT-L's size, without its weights."""
    with torch.device("meta"):
        net = N.Encoder()
    assert sum(p.numel() for p in net.parameters()) == 303_886_336 and len(net.layer) == 24 == J.LAYERS and J.MODELS[NEW]["dim"] == 1024
    assert J.MODELS[NEW]["licence"] == J.MODELS[J.DEFAULT_MODEL]["licence"] == "mit" and J.OFF["jepa_model"] == J.DEFAULT_MODEL == "facebook/vjepa2-vitl-fpc64-256"


# ---------- with the flags off ----------
def test_off_targets_are_before(old, raws):
    """with_targets written as it was before these flags, bit for bit; and off is the default."""
    assert (J.OFF["jepa_compile"], J.OFF["jepa_async_stream"]) == (0, 0) and old.fast is None and old.side == 256 and old.patches == 16
    b = collate(raws)
    f, rows = b["video_frames"], b["video_rows"]
    for joint in (False, True):
        now = J.with_targets(b, old, joint=joint)
        n, k = f.shape[:2]
        delta = torch.zeros(len(b["ids"]), 2, 64, DIM)
        z = (old(f[:, torch.tensor(J.CLIPS)].flatten(0, 1)).unflatten(0, (n, 5)) if joint else old(f.flatten(0, 1)).unflatten(0, (n, k)))
        delta[rows] = z[:, 1:k] - z[:, :1]
        assert torch.equal(now["jepa_delta"], delta) and torch.equal(now["jepa_ok"], J.frame_ok(b)) and ("jepa_both" in now) == joint
        if joint:
            both, at = torch.zeros_like(delta), torch.zeros_like(delta[:, :1])
            both[rows], at[rows] = z[:, k:], z[:, :1]
            assert torch.equal(now["jepa_both"], both) and torch.equal(now["jepa_now"], at)
        assert not {"video_frames", "video_rows", "video_stats"} & set(now)


# ---------- --jepa-compile ----------
@parametrize("model", list(J.MODELS))
@parametrize("layer", [0, 12])
def test_compile(model, layer, raws):
    """The same features up to rounding, at the last layer and at layer 12, for single frames and clips of every number; no graph is made after the start."""
    from torch._dynamo.utils import counters
    e, c = encoder(model, layer=layer), encoder(model, layer=layer, compiled=True)
    assert c.fast is not None and "compiled" in c.describe() and "compiled" not in e.describe() and c.params == e.params
    made = counters["stats"]["unique_graphs"]
    for f in (pictures(5), pictures(4), pictures(1), pictures(3, clip=True), pictures(1, clip=True)):
        assert torch.allclose(c(f), e(f), atol=1e-5)
    b = collate(raws)
    x, y = J.with_targets(b, e, joint=True), J.with_targets(b, c, joint=True)
    assert all(torch.allclose(x[k], y[k], atol=1e-5) for k in ("jepa_delta", "jepa_both", "jepa_now")) and c.fast is not None
    assert counters["stats"]["unique_graphs"] == made


def test_compile_gives_up(old, monkeypatch, capsys):
    """An encoder that does not compile, compiles to other numbers or meets trouble later: the plain one's numbers bit for bit, and one line that says why. No memory is no
    such trouble."""
    f = pictures(2)

    def broken(*_, **__):
        raise RuntimeError("no compiler here\nand a second line")
    monkeypatch.setattr(torch, "compile", lambda net, **k: broken)
    e = encoder(J.DEFAULT_MODEL, compiled=True)
    said = capsys.readouterr().out
    assert e.fast is None and "compiled" not in e.describe() and "no compiler here" in said and "second line" not in said and torch.equal(e(f), old(f))

    def wrong(net, off):
        def run(pixel_values_videos):
            out = net(pixel_values_videos=pixel_values_videos)
            out.last_hidden_state = out.last_hidden_state * off
            return out
        return run
    for off, on in ((1.01, False), (float("nan"), False), (1.00001, True)):
        monkeypatch.setattr(torch, "compile", lambda net, **k: wrong(net, off))
        e = encoder(J.DEFAULT_MODEL, compiled=True)
        assert (e.fast is not None) == on and ("off the float32" in capsys.readouterr().out) != on
    e.fast = broken
    assert torch.equal(e(f), old(f)) and e.fast is None and "plain encoder runs" in capsys.readouterr().out

    def full(**_):
        raise torch.OutOfMemoryError("out of memory")
    e.fast = full
    with pytest.raises(torch.OutOfMemoryError):
        e(f)


# ---------- --jepa-async-stream ----------
class Late(J.Awaited):
    """What another stream is still making: NaN until somebody waits for it."""
    taken = 0

    def __init__(self, x, event=None):
        super().__init__(torch.full_like(x, float("nan")), event)
        self.real = x

    def take(self):
        Late.taken += 1
        if self.x.isnan().any():
            self.x.copy_(self.real)
        return self.x


def late(make, *reads):
    return [None if x is None else Late(x) for x in make()]


@parametrize("draws", [1, 4])
def test_stream_is_waited_for(raws, new, draws):
    """Every loss waits for the encoder: with targets that are NaN until then, the terms and every gradient are those of the plain way, bit for bit, with all the
    parts that read a target. Nothing else in the step reads one: it is no tensor."""
    got = []
    for stream in (None, late):
        m, b = build(), J.with_targets(collate(raws), new, joint=True, stream=stream)
        m.flow_draws = draws
        assert isinstance(b["jepa_delta"], J.Awaited) == (stream is late) and torch.is_tensor(b["jepa_ok"])
        Late.taken = 0
        o, pred, v = forward(m, c := ask(m, b))
        o.update(J.lm_terms(c, 0.5))
        g = grads(m, 0.1 * o["flow_sum"] + o["jepa_sum"] + o["jepa_joint_sum"] + o["jepa_lm_sum"])
        got.append(dict(o={k: torch.as_tensor(x).detach() for k, x in o.items()}, pred=pred, v=v, g=g))
    assert Late.taken >= 5 and differs(*got) == [] and all(torch.isfinite(x).all() for x in got[1]["g"].values())
    with pytest.raises((TypeError, AttributeError)):
        b["jepa_delta"] + 1


class Stream:
    """torch.cuda's streams, writing down who does what."""
    log, now = [], "step"

    def __init__(self, name="side"):
        self.name = name

    def wait_stream(self, other):
        Stream.log.append(f"{self.name} waits for {other.name}")

    def wait_event(self, event):
        Stream.log.append(f"{self.name} waits for {event}")

    def record_event(self):
        Stream.log.append(f"event on {self.name}")
        return f"event of {self.name}"


class Held:
    """A tensor on the GPU."""
    is_cuda, device = True, "cuda:0"

    def __init__(self, name):
        self.name = name

    def record_stream(self, s):
        Stream.log.append(f"{self.name} kept for {s.name}")


def test_stream_order(monkeypatch):
    """The side stream waits for the step's, works, and marks its end; the step's stream waits for that mark at the first read; and each keeps the other's memory."""
    @contextlib.contextmanager
    def on(s):
        was, Stream.now = Stream.now, s.name
        yield
        Stream.now = was
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: Stream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Stream(Stream.now))
    monkeypatch.setattr(torch.cuda, "stream", on)
    Stream.log.clear()
    s = J.Beside("cuda:0")

    def make():
        Stream.log.append(f"encoder on {Stream.now}")
        return Held("delta"), None, None
    delta, both, now = s(make, Held("frames"), Held("rows"))
    assert both is None and now is None and Stream.log == ["side waits for step", "encoder on side", "frames kept for side", "rows kept for side", "event on side"]
    Stream.log.clear()
    assert J.ready(delta).name == "delta" and Stream.log == ["step waits for event of side", "delta kept for step"]
    x = torch.ones(1)
    assert J.ready(x) is x
    on_gpu = type("A", (), dict(jepa_async_stream=1))
    assert isinstance(J.beside(on_gpu, "cuda:0"), J.Beside) and J.beside(on_gpu, "cpu") is None and J.beside(type("A", (), dict(jepa_async_stream=0)), "cuda:0") is None


@skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_stream_on_a_gpu(raws):
    from batches import to_device
    e, b = J.JepaEncoder(NEW, 64, "cuda", tiny=True), to_device(collate(raws), "cuda")
    s = J.Beside("cuda")
    for _ in range(20):
        x, y = J.with_targets(b, e, joint=True), J.with_targets(b, e, joint=True, stream=s)
        torch.randn(4096, 4096, device="cuda") @ torch.randn(4096, 4096, device="cuda")
        assert all(torch.equal(x[k], J.ready(y[k])) for k in ("jepa_delta", "jepa_both", "jepa_now"))


# ---------- whole runs ----------
def test_speed_flags_in_a_run(runs):
    """On the CPU --jepa-async-stream 1 is the run without it, bit for bit; --jepa-compile 1 the same up to rounding; a resume may switch both."""
    _, was, a = runs("speed-off", *FLAGS, **V2)
    out, now, b = runs("speed-stream", *FLAGS, "--jepa-async-stream", "1", **V2)
    assert [without(r) for r in was] == [without(r) for r in now] and differs({k: v for k, v in a.items() if k != "args"}, {k: v for k, v in b.items() if k != "args"}) == []
    assert "CUDA stream" not in out and (b["args"]["jepa_async_stream"], a["args"]["jepa_async_stream"]) == (1, 0)
    runs("speed-half", *FLAGS, "--stop-at", "2", **V2)
    out, on, c = runs("speed-both", *FLAGS, "--jepa-async-stream", "1", "--jepa-compile", "1", copy="speed-half", **V2)
    assert ", compiled" in out and "gives up" not in out and c["step"] == 4
    last = lambda rows: next(r for r in reversed(rows) if "jepa_fvu" in r)
    assert math.isclose(last(on)["jepa_fvu"], last(was)["jepa_fvu"], abs_tol=1e-3)
    assert all(torch.allclose(c["model"][k].float(), v.float(), atol=1e-3) for k, v in a["model"].items())


def test_new_encoder_in_a_run(runs):
    """A run on V-JEPA 2.1 at layer 12 with every part, its resume bit for bit, and the encoder that a run keeps: another one is refused, with --allow-resume-changes too."""
    import stage5 as S5
    import train as T
    flags = (*FLAGS, "--jepa-model", NEW)
    out, rows, on = runs("new", *flags, "--jepa-target-layer", "12", **V2)
    log = [r for r in rows if "jepa_fvu" in r]
    assert "V-JEPA 2.1, pictures of 384, layer 12 of 24" in out and on["args"]["jepa_model"] == NEW and len(log) == 4
    assert all({"jepa_joint_loss", "jepa_lm_fvu"} <= r.keys() for r in log) and all(torch.isfinite(v).all() for v in on["model"].values() if v.is_floating_point())
    runs("new-half", *flags, "--jepa-target-layer", "12", "--stop-at", "2", **V2)
    _, _, again = runs("new-on", *flags, "--jepa-target-layer", "12", copy="new-half", **V2)
    assert all(differs(again[k], on[k]) == [] for k in ("model", "opt", "eval_ema"))
    said = runs("new-other", *FLAGS, "--jepa-target-layer", "12", "--allow-resume-changes", copy="new-half", fail=True, **V2)
    assert f"jepa_model={NEW}, not {J.DEFAULT_MODEL}" in said and "Traceback" not in said
    base = ["--stage", "2b", "--recipe", "v2", "--no-video", "--jepa-future", "1"]
    a, b = T.parse_args(base), T.parse_args([*base, "--jepa-model", NEW])
    assert S5.settings_problems(vars(a), vars(b)) and J.check_resume(b, vars(a))[0] == [f"jepa_model={J.DEFAULT_MODEL}, not {NEW}"]
    small = T.parse_args([*base, "--jepa-model", NEW, "--jepa-side", "256"])
    assert J.check_resume(small, vars(b))[0] == ["jepa_side=0, not 256"] and S5.settings_problems(vars(b), vars(small)) == ["jepa_side=0, not 256"]
    assert T.parse_args([*base, "--jepa-model", NEW, "--jepa-side", "384"]).jepa_side == T.parse_args([*base, "--jepa-side", "256"]).jepa_side == 0
    was = {k: v for k, v in vars(a).items() if k not in ("jepa_side", "jepa_compile", "jepa_async_stream")}          # a checkpoint from before the three flags
    assert J.check_resume(T.parse_args([*base, "--jepa-compile", "1", "--jepa-async-stream", "1"]), was) == ([], [])


@parametrize("flags, said", [(("--jepa-compile", "1"), "--jepa-compile needs --jepa-future 1"), (("--jepa-async-stream", "1"), "--jepa-async-stream needs --jepa-future 1"),
                                         (("--jepa-side", "256"), "--jepa-side needs --jepa-future 1"),
                                         (("--jepa-future", "1", "--no-video", "--jepa-side", "384"), "256 alone"), (("--jepa-future", "1", "--no-video", "--jepa-model", NEW, "--jepa-side", "320"), "384 or 256"),
                                         (("--jepa-future", "1", "--no-video", "--jepa-model", NEW, "--jepa-tokens", "256"), "24 x 24")])
def test_flags_refused(flags, said, capsys):
    import train as T
    with pytest.raises(SystemExit):
        T.parse_args(["--stage", "2b", "--recipe", "v2", *flags])
    assert said in capsys.readouterr().err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
