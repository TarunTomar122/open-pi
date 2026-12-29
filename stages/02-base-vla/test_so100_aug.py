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
"""Tests of so100_aug.py: --so100-state-jitter and $OPI_V2_IMAGE_JITTER (V2.md, section 5o). Made-up data on the CPU.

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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
