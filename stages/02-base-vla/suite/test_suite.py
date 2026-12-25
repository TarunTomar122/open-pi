# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.14.1", "torchvision==0.29.1", "transformers==4.57.6", "numpy==2.5.5", "pyarrow==26.0.1",
#                 "pillow==13.0.0", "scipy==1.18.1"]
# ///
"""Laptop tests of the suite (about a minute; no simulator, random tiny weights):

  uv run stages/02-base-vla/suite/test_suite.py --model-dir <v2 checkout>/stages/02-base-vla \\
      --stores <folder with fractal/, droid/ and yam_abc/ meta> --stats <Bridge's stats.json>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suite_common as C  # noqa: E402
import freeze  # noqa: E402


def test_frozen():
    assert freeze.text(freeze.build()) == (HERE / "episodes.json").read_text(), "episodes.json changed"
    n = {}
    for e in freeze.build()["episodes"]:
        n[e["robot"]] = n.get(e["robot"], 0) + 1
    assert all(v >= 200 for v in n.values()), n
    print("frozen episodes:", n)


def test_past():
    p = C.PastFrames(3.0, side=2)
    for k in range(20):
        p.add(np.full((2, 2, 3), k, np.uint8))
        im, ok = p.get()
        want = [k - 15, k - 12, k - 9, k - 6, k - 3]
        assert ok.tolist() == [w >= 0 for w in want]
        assert [int(i[0, 0, 0]) for i in im] == [max(w, 0) for w in want]


def test_noise():
    a = C.noise("yam", "t", "0", 0, 0, 14)
    assert a.shape == (8, 14) and np.array_equal(a, C.noise("yam", "t", "0", 0, 0, 14))
    assert not np.array_equal(a, C.noise("yam", "t", "0", 0, 1, 14))


def test_wrist():
    l, r = np.zeros((10, 20, 3), np.uint8), np.full((10, 20, 3), 255, np.uint8)
    w = C.wrist_picture([l, r])
    assert w.shape == (256, 256, 3) and w[:, :120].max() == 0 and w[:, 136:].min() == 255


def test_batches(a, v2: bool):
    """A batch gives each request the answer it gets alone, also when robots of 7 and 14 numbers, with and
    without a wrist view, and with different numbers of past frames, share it."""
    import suite_server as S
    n = argparse.Namespace(ckpt=None, random="qwen3", tiny=True, v2=v2, ema=False, model_dir=a.model_dir, stores=a.stores,
                           stats=a.stats, data_root=None, robots=None, tags="plain", quality=1.0, reasoning="off",
                           flow_steps=4, device="cpu", precision="fp32")
    if v2:
        sys.path.insert(0, a.model_dir)
        import sim_server
        sim_server.RANDOM_V2["wrist"] = 1
    p = S.SuitePolicy(n)
    reqs = [p.example(r, 7 * i + j) for i, r in enumerate(p.norms) for j in range(2)]
    alone = [p.act([r])[0] for r in reqs]
    for r, x, y in zip(reqs, alone, p.act(reqs)):
        dim = C.robots()[r["robot"]]["dim"]
        assert x["chunk_raw"].shape == (8, dim) and np.isfinite(x["chunk_raw"]).all()
        d = np.abs(x["chunk_norm"] - y["chunk_norm"]).max()
        assert d < 1e-3, (r["robot"], d)
    if v2:
        y = [r for r in reqs if r["robot"] == "yam"][0]
        full = p.act([y])[0]["chunk_norm"]
        no = p.act([{k: v for k, v in y.items() if k != "wrist_image"}])[0]["chunk_norm"]
        assert np.abs(full - no).max() > 1e-6, "the wrist picture changes nothing"
        s2 = dict(y, state=y["state"] + np.where(np.arange(14) == 9, 30, 0).astype(np.float32))
        assert np.abs(p.act([s2])[0]["chunk_norm"] - full).max() > 1e-6, "the right arm's state changes nothing"
    print(f"batches {'v2' if v2 else 'v1'}: {len(reqs)} calls over {list(p.norms)} equal to one at a time")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(HERE.parent))
    ap.add_argument("--stores")
    ap.add_argument("--stats")
    a = ap.parse_args()
    test_past(), test_noise(), test_wrist()
    if a.stores:
        test_batches(a, (Path(a.model_dir) / "v2.py").exists())
    elif a.stats:
        test_batches(a, False)
    test_frozen()
    print("ok")
