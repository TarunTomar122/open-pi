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
"""Tests of so100_aug.py: --so100-state-jitter, --so100-mirror and $OPI_V2_IMAGE_JITTER (V2.md, section 5o). Made-up data on the CPU.

  uv run stages/02-base-vla/test_so100_aug.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import so100_aug as SA  # noqa: E402
import test_v2 as T2  # noqa: E402
import train as T  # noqa: E402
from batches import ImageAug  # noqa: E402

V2 = ["--stage", "2b", "--recipe", "v2", "--v2-data", "v2_frames:source"]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(SA.JITTER, raising=False)
    T2.smoke_data.make_root(T2.DATA)


def test_state_jitter():
    """Only the five arm joints of an SO-100/101 state in a training draw change, by the measured size, the same for the same draw."""
    mix = T2._v2_loader_mix()
    src = SA.StateJitter(mix, 1.0, 0)
    for name in mix.names:
        i = T2._first_rows(mix, name, lambda r: True)[0]
        a, b, again, still = mix.get(i, draw=7), src.get(i, draw=7), pickle.loads(pickle.dumps(src)).get(i, draw=7), src.get(i)
        moved = name == "so100_v1"
        assert np.array_equal(b["state"][5:], a["state"][5:]) and (not np.array_equal(a["state"][:5], b["state"][:5])) == moved and np.array_equal(b["state"], again["state"])
        assert b["state"].dtype == np.float32 and np.array_equal(still["state"], mix.get(i)["state"])
        assert all(np.array_equal(a[k], b[k]) for k in ("actions", "action_mask", "image", "prev_action", "video_frames"))
    assert len(src) == len(mix) and src.names is mix.names
    one = type("One", (), dict(__len__=lambda s: 1, get=lambda s, i, draw=None: dict(embodiment="so101", state=np.zeros(7, np.float32))))()
    x = np.stack([SA.StateJitter(one, 1.0, 0).get(0, d)["state"] for d in range(4000)])
    assert np.allclose(x[:, :5].std(0), SA.SHIFT, rtol=0.05) and np.abs(x[:, :5].mean(0)).max() < 0.05 and not x[:, 5:].any()
    assert np.abs(np.stack([SA.StateJitter(one, 40.0, 0, clip=5.0).get(0, d)["state"] for d in range(50)])).max() <= 5


def test_image_jitter(monkeypatch):
    """Without the variable it is ImageAug itself. With it, one draw turns and colours every frame alike; a wrist view keeps its frame."""
    sys.path.insert(0, str(T2.smoke_data.V2_DATA))
    import v2_frames as F
    scale, ratio = (0.8, 1.0), (0.9, 1.1)
    assert type(SA.make_aug(3, scale, ratio)) is ImageAug
    x = np.random.default_rng(0).integers(0, 256, (256, 256, 3), np.uint8)
    monkeypatch.setenv(SA.JITTER, "0.1,0.1,0.1,0.05,0")
    assert np.array_equal(SA.make_aug(3, scale, ratio)(x, 5), ImageAug(3, scale, ratio)(x, 5))          # its own strengths and no turn
    monkeypatch.setenv(SA.JITTER, "0.3,0.4,0.4,0.05,5")
    aug = SA.make_aug(3, scale, ratio)
    out = aug(np.stack([x, x, 255 - x]), 5)
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], aug(x, 5)) and not np.array_equal(out[0], out[2])
    qs = [aug.params(d, 256, 256) for d in range(300)]
    assert 4 < max(abs(q["turn"]) for q in qs) <= 5 and 0.25 < max(abs(q["brightness"] - 1) for q in qs) <= 0.3 and 0.35 < max(abs(q["contrast"] - 1) for q in qs) <= 0.4
    assert [q["box"] for q in qs] == [ImageAug(3, scale, ratio).params(d, 256, 256)["box"] for d in range(300)]
    w = F.wrist_aug(aug)
    assert all(w.params(d, 256, 256)["turn"] == 0 and w.params(d, 256, 256)["box"] == (0, 0, 256, 256) for d in range(20)) and w.contrast == 0.4


def test_arguments(monkeypatch, capsys):
    """Off by default; saved with the run; a resume that changes them is refused, --allow-resume-changes warns."""
    a = T.parse_args(V2)
    assert a.so100_state_jitter == 0 and a.image_jitter is None
    old = {k: v for k, v in vars(a).items() if k not in ("so100_state_jitter", "image_jitter")}
    T.check_resume_args(a, old)
    monkeypatch.setenv(SA.JITTER, "0.3,0.4,0.4,0.05,5")
    b = T.parse_args([*V2, "--so100-state-jitter", "1", "--reasoning", "0"])
    assert b.so100_state_jitter == 1 and b.image_jitter == [0.3, 0.4, 0.4, 0.05, 5.0]
    T.check_resume_args(b, dict(vars(b)))
    for was, now in ((dict(vars(b), so100_state_jitter=0), b), ({**old, "reasoning": b.reasoning}, b), (dict(vars(b), image_jitter=None), b)):
        with pytest.raises(SystemExit) as e:
            T.check_resume_args(now, was)
        assert "so100_state_jitter=0, not 1" in str(e.value) or "image_jitter=None, not [0.3" in str(e.value)
    for value, more, why in (("1,2", (), "five numbers"), ("0.3,0.4,0.4,0.05,5", ("--reasoning", "1"), "--reasoning 0"), ("0.3,0.4,0.4,0.05,5", ("--reasoning", "0", "--no-image-aug"), "one or the other"),
                             ("", ("--so100-state-jitter", "-1"), "0 or more"), ("", ("--so100-state-jitter", "1", "--v2-data", "bridge"), "a v2 loader")):
        monkeypatch.setenv(SA.JITTER, value)
        with pytest.raises(SystemExit):
            T.parse_args([*V2, *more])
        assert why in capsys.readouterr().err


def test_run(monkeypatch):
    """train.py with both and --jepa-future 1 trains, and says in its checkpoint what it trained with."""
    import torch
    T2.smoke_data.make_v2_root(T2.DATA)
    T2._v2_loader_run(["--steps", "2", "--val-every", "0", "--wrist", "1", "--reasoning", "0", "--so100-state-jitter", "1", "--no-video", "--jepa-future", "1"], "v2-so100aug",
                      OPI_V2_IMAGE_JITTER="0.3,0.4,0.4,0.05,5")
    a = torch.load(T2.OUT / "v2-so100aug" / "final.pt", weights_only=False)["args"]
    assert (a["so100_state_jitter"], a["image_jitter"], a["jepa_future"]) == (1.0, [0.3, 0.4, 0.4, 0.05, 5.0], 1)


PICTURES = ("image", "past_images", "video_frames", "future_images", "wrist_image")


def flipped(x):
    return x[..., ::-1, :]


class Codes:
    """A stand-in for the refit tokenizer's codes: every number of the chunk counts."""

    def __call__(self, actions, robot, used):
        assert robot in ("so100", "so101") and used.tolist() == [True] * 5 + [False, True]
        return np.round(np.asarray(actions)[:, used] * 1000).astype(int).ravel().tolist()


class Source:
    """One made-up sample a call, with every key a v2 sample can hold."""

    def __init__(self, robot="so101", text="put the cube in the bowl", **more):
        g = np.random.default_rng(0)
        pic = lambda *n: g.integers(0, 256, (*n, 16, 16, 3), np.uint8)
        a, used = g.uniform(-1, 1, (8, 7)).astype(np.float32), np.array([True] * 5 + [False, True])
        self.s = dict(embodiment=robot, instruction=text, image=pic(), past_images=pic(5), video_frames=pic(3), future_images=pic(2), wrist_image=pic(), has_wrist=True,
                      state=g.uniform(-1, 1, 7).astype(np.float32), actions=a, prev_action=a[0] / 2, action_dim_mask=used, action_mask=np.arange(8) < 6, reason=None,
                      codes=Codes()(a, "so101", used), value=dict(success=True), **more)

    def __len__(self):
        return 1

    def get(self, i, draw=None):
        return dict(self.s)


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) if isinstance(a[k], np.ndarray) else a[k] == b[k] for k in a)


def test_mirror():
    """At 1 every picture is flipped alike, pan and roll alone change sign, in the state, the targets and the last action, the codes are those of the new targets,
    twice gives the sample back; at 0 nothing changes; at 0.5 half of the draws, the same after a restart."""
    src = Source()
    was, copy = src.get(0), pickle.loads(pickle.dumps(src.get(0)))
    got = SA.Mirror(src, 1.0, 0, Codes()).get(0, 3)
    for k in PICTURES:
        assert np.array_equal(got[k], flipped(was[k])) and got[k].flags["C_CONTIGUOUS"], k
    sign = np.array([-1, 1, 1, 1, -1, 1, 1], np.float32)
    assert all(np.array_equal(got[k], was[k] * sign) and got[k].dtype == np.float32 for k in ("state", "actions", "prev_action"))
    assert got["codes"] == Codes()(got["actions"], "so101", got["action_dim_mask"]) != was["codes"]
    assert all(np.array_equal(got[k], was[k]) for k in ("action_mask", "action_dim_mask")) and got["value"] == was["value"] and same(src.s, copy)          # the source keeps its own
    assert same(SA.Mirror(SA.Mirror(src, 1.0, 0, Codes()), 1.0, 0, Codes()).get(0, 3), was)
    assert all(same(SA.Mirror(src, 0.0, 0, None).get(0, d), was) for d in range(50))
    half = SA.Mirror(src, 0.5, 0, Codes())
    hit = [not same(half.get(0, d), was) for d in range(2000)]
    assert 0.46 < np.mean(hit) < 0.54 and hit == [not same(pickle.loads(pickle.dumps(half)).get(0, d), was) for d in range(2000)]
    a = Source()
    a.s["codes"] = None
    assert SA.Mirror(a, 1.0, 0, None).get(0, 1)["codes"] is None


def test_mirror_left_alone():
    """Untouched, whole: validation, other robots, texts with a side, samples with a reasoning text (its points) or boxes, and ready latents of the future."""
    lat = np.ones((3, 16, 32, 32), np.float16)
    for src in (Source("widowx"), Source("franka_droid"), Source(text="Put it in the LEFT box"), Source(text="turn the knob clockwise"), Source(boxes=np.array([[1, 2, 3, 4]])),
                Source(points=[[3, 4]]), Source(latents=lat, has_video=True), Source(latents=lat, has_video=False, has_clean=True)):
        assert same(SA.Mirror(src, 1.0, 0, None).get(0, 3), src.get(0)), src.s["embodiment"]
    src = Source()
    assert same(SA.Mirror(src, 1.0, 0, None).get(0), src.get(0))
    src.s["reason"] = dict(role="task", think="the cube is at <point>10 20</point>")
    assert same(SA.Mirror(src, 1.0, 0, None).get(0, 3), src.get(0))
    empty = Source(latents=lat * 0, has_video=False)                  # placeholders hold no picture
    assert np.array_equal(SA.Mirror(empty, 1.0, 0, Codes()).get(0, 3)["image"], flipped(empty.s["image"]))


def test_mirror_other_languages():
    """A text that may name a side in another language is left alone: anything beyond ASCII, and the side words of six languages. An English text without a side is not."""
    sided = ("Pon el cubo en la caja izquierda", "mueve el brazo a la DERECHA", "mets le cube a gauche", "pose le cube a droite", "Lege den Block nach links", "der linke Becher",
             "in die rechte Schale", "zet het blok rechts", "coloque o cubo na esquerda", "vire para a direita", "metti il cubo a sinistra", "gira verso destra",
             "\u5de6\u306e\u7bb1\u306b\u5165\u308c\u308b", "\u043f\u043e\u043b\u043e\u0436\u0438 \u043a\u0443\u0431 \u0441\u043b\u0435\u0432\u0430", "pick up the caf\u00e9 cup")
    for text in sided:
        src = Source(text=text)
        assert same(SA.Mirror(src, 1.0, 0, None).get(0, 3), src.get(0)), text
    for text in ("put the cube in the box", "Pick up the blue link of the chain", "stack the erect cups", "grab the straight pen", "pon el cubo en la caja", "collect the block"):
        src = Source(text=text)
        assert not same(SA.Mirror(src, 1.0, 0, Codes()).get(0, 3), src.get(0)), text


def test_mirror_is_the_mirrored_arm():
    """The sign change on normalised numbers is what the loader's normaliser gives a mirrored arm: pan and roll negated in degrees, with the range -hi ... -lo."""
    sys.path.insert(0, str(T2.smoke_data.V2_DATA))
    import v2_frames as F
    lo, hi = np.array([-30.0, -100, -60, 10, -90, 0, 2]), np.array([70.0, 40, 90, 95, 20, 0, 50])
    m = np.array([-1, 1, 1, 1, -1, 1, 1.0])
    g = np.random.default_rng(1)
    state, acts = g.uniform(lo, hi), g.uniform(lo, hi, (8, 7))

    def norm(lo, hi):
        e = {q: v.tolist() for q, v in (("p01", lo), ("p99", hi))}
        n = F.Normaliser(dict(source="so100_v3", state_angles=[], gripper_state="minmax", gripper_action="minmax", keys=dict(k=dict(state=e, action=e, state_center=[0.0] * 7))), "k", (1,), 5.0, 2.0)
        F.use_scale(n, np.array([58, 98.2, 94.1, 67.9, 61.5]))
        return n
    a, b = norm(lo, hi), norm(np.minimum(lo * m, hi * m), np.maximum(lo * m, hi * m))
    assert np.allclose(b.state(state * m), a.state(state) * m, atol=1e-5) and np.allclose(b.action(acts * m, state * m), a.action(acts, state) * m, atol=1e-5)


def test_mirror_loader(tmp_path):
    """In the v2 loader's own mix, with real FAST codes: the mirrored future is the flip of the plain one, on the SO-100 alone, and V-JEPA 2's targets come from it."""
    import functools
    import fast_refit as R
    import torch
    import v2 as W
    import v2_frames as F
    R.refit(*(R.synthetic_chunks(k, n, j, dict(so100=6)) for k, n, j in (("train", 6000, 0), ("val", 600, 1))), tmp_path, n_fit=6000, log=lambda *_: None)
    fast = R.MultiFast(tmp_path)
    mix = T2._v2_loader_mix()
    for s in mix.sets:
        s.fast = fast if type(s).__name__ == "V2Source" else s.fast
    src = SA.Mirror(mix, 1.0, 0, functools.partial(F.fast_codes, fast))
    for name in mix.names:
        i = T2._first_rows(mix, name, lambda r: True)[0]
        a, b = mix.get(i, draw=7), src.get(i, draw=7)
        if name != "so100_v1":
            assert same({k: v for k, v in a.items() if k != "value"}, {k: v for k, v in b.items() if k != "value"}), name
            continue
        assert "video_frames" in a and all(np.array_equal(b[k], flipped(a[k])) for k in ("image", "past_images", "video_frames"))
        assert np.array_equal(b["video_frames"][0], b["image"])                 # the now that the future's change is counted from is the model's picture
        assert np.array_equal(b["actions"][:, 0], -a["actions"][:, 0]) and np.array_equal(b["actions"][:, 1:4], a["actions"][:, 1:4]) and a["actions"][:, [0, 4]].any()
        assert list(b["codes"]) == list(fast.encode(b["actions"][:, b["action_dim_mask"]], "so100")) != list(a["codes"])
        assert np.allclose(fast.decode([b["codes"]], "so100")[0][:, 0], b["actions"][:, 0], atol=0.1)
        assert src.outline(i, 7).keys() == mix.outline(i, 7).keys() and src.partner(i) == mix.partner(i)
        p = T2.prompter()
        ex = [W.v2_example(p, x, T2.S_ALL, None, mode="none") for x in (a, b)]
        f, g = (W.collate([x])["video_frames"] for x in ex)
        assert torch.equal(g, f.flip(-2))


def test_mirror_arguments(capsys):
    """Off by default, saved, refused outside 0 ... 1 and without an SO-100, and by a resume that changes it; an older checkpoint counts as off."""
    a, b = T.parse_args(V2), T.parse_args([*V2, "--so100-mirror", "0.5"])
    assert a.so100_mirror == 0 and b.so100_mirror == 0.5
    old = {k: v for k, v in vars(a).items() if k != "so100_mirror"}
    T.check_resume_args(a, old)
    T.check_resume_args(b, dict(vars(b)))
    with pytest.raises(SystemExit) as e:
        T.check_resume_args(b, old)
    assert "so100_mirror=0, not 0.5" in str(e.value)
    b.allow_resume_changes = True
    T.check_resume_args(b, old)
    for more, why in (("1.5",), "0 to 1"), (("-0.1",), "0 to 1"), (("nan",), "0 to 1"), (("0.5", "--v2-data", "bridge"), "a v2 loader"):
        with pytest.raises(SystemExit):
            T.parse_args([*V2, "--so100-mirror", *more])
        assert why in capsys.readouterr().err


def test_mirror_rule(capsys):
    """A run with the mirror records which rule leaves samples alone. A checkpoint with another rule, or from before there was one, stops a resume by name; without the mirror on
    both sides nothing is recorded or said."""
    off, on = T.parse_args(V2), T.parse_args([*V2, "--so100-mirror", "0.5"])
    assert not hasattr(off, "so100_mirror_rule") and on.so100_mirror_rule == SA.MIRROR_RULE == 3
    before = {k: v for k, v in vars(on).items() if k != "so100_mirror_rule"}
    for was, n in ((before, 1), (dict(before, so100_mirror_rule=1), 1), (dict(before, so100_mirror_rule=2), 2), (dict(before, so100_mirror_rule=4), 4)):
        with pytest.raises(SystemExit) as e:
            T.check_resume_args(on, was)
        assert f"so100_mirror_rule={n}, not 3 (1 mirrors texts with a chess square too" in str(e.value) and "--allow-resume-changes" in str(e.value)
    T.check_resume_args(on, dict(vars(on)))
    T.check_resume_args(off, dict(vars(off)))
    assert SA.check_resume(off, before) == ["so100_mirror=0.5, not 0"] and SA.check_resume(on, vars(off)) == ["so100_mirror=0, not 0.5"]
    on.allow_resume_changes = True
    capsys.readouterr()
    T.check_resume_args(on, before)
    assert "WARNING --allow-resume-changes: the checkpoint was made with so100_mirror_rule=1, not 3" in capsys.readouterr().out


def test_mirror_run():
    """--so100-mirror 0 trains the very weights of a run without the flag; 1 trains others, with --jepa-future 1 and written reasoning on."""
    import torch
    T2.smoke_data.make_v2_root(T2.DATA)
    got = {}
    for name, more in dict(none=(), zero=("--so100-mirror", "0"), one=("--so100-mirror", "1")).items():
        T2._fresh(f"v2-mirror-{name}")
        T2._v2_loader_run(["--steps", "2", "--val-every", "0", "--no-video", "--jepa-future", "1", *more], f"v2-mirror-{name}", OPI_V2_MIX="bridge=0.3,so100_v1=0.7")
        got[name] = torch.load(T2.OUT / f"v2-mirror-{name}" / "final.pt", weights_only=False)
    eq = lambda x, y: all(torch.equal(got[x]["model"][k], got[y]["model"][k]) for k in got[x]["model"])
    assert eq("none", "zero") and not eq("none", "one") and [got[k]["args"]["so100_mirror"] for k in got] == [0, 0, 1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
