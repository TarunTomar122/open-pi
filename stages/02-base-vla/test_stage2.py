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
"""Small laptop tests of the stage-2 speed and data changes, on the small random models and the
made-up data root of smoke_data.py (outputs/smoke/data). Nothing large is downloaded.

Run from the repo root:
  uv run stages/02-base-vla/test_stage2.py             # every test, Qwen3
  uv run stages/02-base-vla/test_stage2.py --lm granite
  uv run stages/02-base-vla/test_stage2.py --slow      # also --compile with a stop and a resume through train.py

Tests:
  cache        the gate's greedy answers with the key-value cache are token for token those of the
               uncached decoding, on questions of different lengths in one batch
  checkpoint   gate.load_checkpoint_model loads a stage-3 (--video) checkpoint, and a plain one
  fast codes   the precomputed FAST codes equal live encoding on every row, give the same examples,
               and are refused (live encoding instead) after a change to the statistics or a code
  augment      the crop and colour jitter are the same for the same seed and draw, differ for
               another draw, use one draw for every frame of a sample, and stay within their ranges
  video guard  a micro-batch with no latents takes the plain path bit for bit; a mixed one gives
               the same action loss as the plain path (to float rounding) and video terms for its
               latent samples only
  compile      torch.compile on the LM and expert layers gives the eager losses and gradients, with
               the same parameter names
  swap check   train.py --smoke 2b with --swap-check 0 and with the default gives the same losses,
               validation numbers and final weights bit for bit; the swap numbers are there, finite
               and above zero; the swap pairing never pairs equal instructions or episodes
  compile resume (--slow) train.py --smoke --compile stopped at step 4 and resumed gives the same
               losses as a compiled run that never stopped
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla as V  # noqa: E402
import smoke_data  # noqa: E402

DATA = V.REPO / "outputs" / "smoke" / "data"
LM = "qwen3"


def prompter(lm=None):
    from transformers import AutoTokenizer
    from batches import Prompter
    from common import REVISIONS
    repo = V.LMS[lm or LM]["repo"]
    return Prompter(AutoTokenizer.from_pretrained(repo, revision=REVISIONS[repo]), lm or LM)


def fast():
    import fast_tokens as FT
    from common import Paths
    return FT.Fast(FT.ensure(Paths(DATA)))


# ---------- the gate's key-value cache ----------
def test_cache_matches_uncached():
    import gate as G
    from imagetext_loader import ImageTextRecords
    torch.manual_seed(0)
    vla = V.build(LM, "2a", weights="random", tiny=True)
    p = prompter()
    recs = ImageTextRecords("heldout", root=DATA, d7_glob=None)
    qs, ims = [], []
    for i in range(min(6, len(recs))):
        for d in recs.turns[i].as_py()[:2]:
            qs.append(d["q"])
            ims.append(recs.image(i))
    qs[0] = qs[0] + " Please answer with one word, and look at the whole picture carefully first."   # a longer prompt
    amp = torch.autocast("cpu", enabled=False)
    t0 = time.time()
    plain, ids_plain = G.generate(vla, p, ims, qs, "cpu", amp, max_new=24, batch=8, cache=False, return_ids=True)
    t1 = time.time()
    cached, ids_cached = G.generate(vla, p, ims, qs, "cpu", amp, max_new=24, batch=8, cache=True, return_ids=True)
    t2 = time.time()
    assert ids_plain == ids_cached, [(a, b) for a, b in zip(ids_plain, ids_cached) if a != b][:2]
    assert plain == cached
    assert len({len(q) for q in qs}) > 1
    return dict(questions=len(qs), tokens=sum(map(len, ids_cached)), uncached_s=round(t1 - t0, 2),
                cached_s=round(t2 - t1, 2))


# ---------- gate.load_checkpoint_model with a stage-3 checkpoint ----------
def test_load_checkpoint_video():
    import gate as G
    args = dict(lm=LM, stage="2b", tiny=True, video=True, no_video_context=False, action_adarms=True,
                video_shift=3.0, video_mask_ratio=0.1)
    torch.manual_seed(0)
    vla = V.build(LM, "2b", weights="random", tiny=True, video=V.video_settings(args))
    with torch.no_grad():
        vla.video.lat_mean.fill_(0.25)
        vla.video.offsets.normal_()
    out = {}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "final.pt"
        torch.save(dict(model=vla.state_dict(), args=args, step=3), path)
        got, ck = G.load_checkpoint_model(path, "cpu")
        assert got.video is not None and got.video.action_adarms
        mine, theirs = vla.state_dict(), got.state_dict()
        assert set(mine) == set(theirs) and all(torch.equal(mine[k], theirs[k]) for k in mine)
        # Without the video settings the same checkpoint does not load (what the old code did).
        try:
            V.build(LM, "2b", weights="random", tiny=True).load_state_dict(ck["model"], strict=True)
            out["old_way_fails"] = False
        except RuntimeError:
            out["old_way_fails"] = True
        assert out["old_way_fails"]
        plain_args = dict(lm=LM, stage="2b", tiny=True)        # an older checkpoint has no video keys at all
        plain = V.build(LM, "2b", weights="random", tiny=True)
        torch.save(dict(model=plain.state_dict(), args=plain_args, step=3), path)
        got, _ = G.load_checkpoint_model(path, "cpu")
        assert got.video is None
    out["video_keys"] = sum(k.startswith("video.") for k in mine)
    return out


# ---------- precomputed FAST codes ----------
def test_fast_codes_match_live():
    import fast_codes as FC
    from batches import RobotSamples
    from common import Paths
    from loader import BridgeFrames
    f, p = fast(), prompter()
    out = {}
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "codes"
        for split in ("train", "val"):
            FC.build(Paths(DATA), f.folder, split, out=folder, workers=2 if split == "train" else 0, block=100)
            frames = BridgeFrames(split, root=DATA)
            codes = FC.load_checked(folder, frames, f, split, n=len(frames), quiet=True)
            assert codes is not None
            live = [f.encode(frames[i]["actions"]) for i in range(len(frames))]
            assert all(codes[i] == live[i] for i in range(len(frames)))
            a, b = RobotSamples(frames, p, f), RobotSamples(frames, p, f, codes=codes)
            for i in range(0, len(frames), 7):
                ea, eb = a[i], b[i]
                assert all(np.array_equal(np.asarray(ea[k]), np.asarray(eb[k])) for k in ea), i
            out[split] = dict(rows=len(frames), codes_mean=round(float(np.mean([len(c) for c in live])), 2))
        # a subset of the episodes (the stage-3 validation frames) finds its rows too
        sub = BridgeFrames("val", root=DATA, latents=True)
        codes = FC.load(folder, sub, f, "val", quiet=True)
        assert codes is not None and all(codes[i] == f.encode(sub[i]["actions"]) for i in range(len(sub)))
        # a changed code is caught by the sampled comparison
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pq.read_table(folder / "train.parquet")
        rows = t["codes"].to_pylist()
        rows[5] = [(rows[5][0] + 1) % 1024] + rows[5][1:] if rows[5] else [1]
        pq.write_table(t.set_column(2, "codes", pa.array(rows, pa.list_(pa.int16()))), folder / "train.parquet")
        frames = BridgeFrames("train", root=DATA)
        assert FC.load(folder, frames, f, "train", quiet=True) is not None
        assert FC.load_checked(folder, frames, f, "train", n=len(frames), quiet=True) is None
        # other statistics: refused by the fingerprint
        info = json.loads((folder / "val.json").read_text())
        info["fingerprint"] = "0" * 64
        (folder / "val.json").write_text(json.dumps(info))
        assert FC.load(folder, BridgeFrames("val", root=DATA), f, "val", quiet=True) is None
        # missing files: None
        assert FC.load(Path(d) / "nothing", frames, f, "train", quiet=True) is None
    return out


# ---------- image augmentation ----------
def test_augmentation_deterministic():
    from batches import ImageAug, RobotSamples
    from loader import BridgeFrames
    frames = BridgeFrames("train", root=DATA)
    img = frames[3]["image"]
    aug = ImageAug(seed=0)
    a1, a2, b = aug(img, 11), aug(img, 11), aug(img, 12)
    assert a1.dtype == np.uint8 and a1.shape == img.shape
    assert np.array_equal(a1, a2) and not np.array_equal(a1, b) and not np.array_equal(a1, img)
    assert not np.array_equal(ImageAug(seed=1)(img, 11), a1)
    two = aug(np.stack([img, img]), 11)            # one draw for every frame of a sample
    assert two.shape == (2, *img.shape) and np.array_equal(two[0], two[1]) and np.array_equal(two[0], a1)
    areas, ratios, shifts = [], [], []
    for k in range(300):
        q = aug.params(k, 256, 256)
        x1, y1, x2, y2 = q["box"]
        areas.append((x2 - x1) * (y2 - y1) / 256 ** 2)
        ratios.append((x2 - x1) / (y2 - y1))
        shifts += [q["brightness"], q["contrast"], q["saturation"]]
        assert abs(q["hue"]) <= 0.05
    assert 0.89 <= min(areas) and max(areas) <= 1.0 and 0.93 <= min(ratios) and max(ratios) <= 1.07
    assert 0.9 <= min(shifts) and max(shifts) <= 1.1
    p = prompter()
    plain, augd = RobotSamples(frames, p), RobotSamples(frames, p, augment=aug)
    assert np.array_equal(plain[(3, 11)]["image"], img)              # no augmentation unless asked
    assert np.array_equal(augd[(3, 11)]["image"], a1) and np.array_equal(augd[(3, 11)]["image"], augd[(3, 11)]["image"])
    mad = float(np.abs(a1.astype(np.int16) - img).mean())
    return dict(area_range=[round(min(areas), 3), round(max(areas), 3)], mean_abs_change=round(mad, 2))


# ---------- the video guard in flow_terms ----------
def video_batch(n=6):
    from batches import RobotSamples, collate
    from latents import LatentCache
    from common import Paths
    from loader import BridgeFrames
    frames = BridgeFrames("train", root=DATA)
    ds = RobotSamples(frames, prompter(), fast(), latents=LatentCache(paths=Paths(DATA)))
    cached = np.flatnonzero(np.isin(frames.ep, ds.latents.episodes("train")))
    other = np.flatnonzero(~np.isin(frames.ep, ds.latents.episodes("train")))
    pick = [int(cached[0]), int(other[0]), int(cached[40]), int(other[30]), int(cached[90]), int(other[60])][:n]
    return collate([ds[i] for i in pick])


def test_video_guard():
    from latents import LatentCache  # noqa: F401
    torch.manual_seed(0)
    vla = V.build(LM, "2b", weights="random", tiny=True, video=dict(context=True, action_adarms=False, shift=3.0,
                                                                   mask_ratio=0.1))
    vla.eval()
    teacher = V.EmaTeacher(vla)
    b = video_batch()
    assert b["has_video"].tolist() == [True, False, True, False, True, False]

    def loss(batch, video):
        g, vg = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
        with torch.no_grad():
            return vla.robot_loss(batch, g, video_gen=vg if video else None, teacher=teacher if video else None)

    plain = loss(b, False)
    none = dict(b, has_video=torch.zeros_like(b["has_video"]))
    o = loss(none, True)
    assert "video_sum" not in o and torch.equal(o["flow_sum"], plain["flow_sum"])      # bit for bit
    mixed = loss(b, True)
    tok = V.N_PER_FRAME * len(V.VIDEO_OFFSETS)
    assert mixed["video_n"] == 3 * tok and "selfflow_sum" in mixed
    assert torch.allclose(mixed["flow_sum"], plain["flow_sum"], rtol=1e-5, atol=1e-6)
    every = {k: v[[0, 2, 4]] for k, v in b.items() if torch.is_tensor(v) and v.shape[:1] == (6,)}
    o_all = loss(every, True)            # all with latents: the joint pass on the whole micro-batch
    assert o_all["video_n"] == 3 * tok
    return dict(flow_plain=float(plain["flow_sum"]), flow_mixed=float(mixed["flow_sum"]),
                video_mixed=float(mixed["video_sum"]), video_all=float(o_all["video_sum"]))


# ---------- torch.compile ----------
def test_compile_matches_eager():
    from batches import collate
    b = video_batch()
    b = {k: v for k, v in b.items() if k not in ("latents", "has_video")}
    del collate

    def make():
        torch.manual_seed(0)
        m = V.build(LM, "2b", weights="random", tiny=True)
        V.enable_checkpointing(m)
        return m.train()

    def step(m):
        m.zero_grad(set_to_none=True)
        o = m.robot_loss(b, torch.Generator().manual_seed(1))
        (o["fast_sum"] + o["flow_sum"] + o["vit_sum"]).backward()
        return float(o["fast_sum"]), float(o["flow_sum"]), {n: q.grad.clone() for n, q in m.named_parameters()
                                                             if q.grad is not None}

    eager, comp = make(), make()
    names = list(comp.state_dict())
    n = V.compile_layers(comp)
    assert list(comp.state_dict()) == names
    fe, le, ge = step(eager)
    t0 = time.time()
    fc, lc, gc = step(comp)
    secs = time.time() - t0
    assert abs(fe - fc) <= 1e-4 * abs(fe) and abs(le - lc) <= 1e-4 * abs(le)
    assert set(ge) == set(gc)
    # Relative to each parameter's own gradient, but not below 1e-4 of the largest one: the key biases
    # have a zero gradient in exact arithmetic (attention ignores a shift of every key), only noise.
    top = max(float(g.abs().max()) for g in ge.values())
    worst = max(float((ge[k] - gc[k]).abs().max()) / max(float(ge[k].abs().max()), 1e-4 * top) for k in ge)
    assert worst < 1e-3, worst
    return dict(layers=n, first_compiled_step_s=round(secs, 1), worst_relative_grad_diff=worst)


def test_compile_resume():
    import subprocess
    import os
    out = V.REPO / "outputs" / "smoke"
    env = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONWARNINGS": "ignore"}
    ids = (f"s2b-{LM}-compile-straight", f"s2b-{LM}-compile-resumed")
    for r in ids:
        shutil.rmtree(out / r, ignore_errors=True)
        shutil.rmtree(out / "run-page" / "runs" / r, ignore_errors=True)
    base = [sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--lm", LM, "--steps", "8",
            "--init", "none", "--compile"]
    for cmd in (base + ["--run-id", ids[0]], base + ["--run-id", ids[1], "--stop-at", "4"], base + ["--run-id", ids[1]]):
        r = subprocess.run(cmd, cwd=V.REPO, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    m = lambda rid: {x["step"]: x["loss"] for x in map(json.loads, open(out / "run-page" / "runs" / rid / "metrics.jsonl"))
                     if "loss" in x}
    a, b = m(ids[0]), m(ids[1])
    assert all(a[s] == b[s] for s in range(1, 9)), (a, b)
    return dict(step8=a[8])


def test_swap_check():
    import os
    import subprocess
    import train as T
    rng = np.random.default_rng(0)
    for keys in (list("aabbbccd"), [1, 1, 2, 2], list("abcdefgh"), list("aabcc")):
        p = T.mismatched(keys, rng)
        assert sorted(p.tolist()) == list(range(len(keys))) and all(keys[j] != k for k, j in zip(keys, p)), (keys, p)
    assert T.mismatched(list("aaab"), rng) is None and T.mismatched(list("aaabb"), rng) is None and T.mismatched(list("a"), rng) is None

    out = V.REPO / "outputs" / "smoke"
    env = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONWARNINGS": "ignore"}
    ids = (f"s2b-{LM}-swap-off", f"s2b-{LM}-swap-on")
    for r in ids:
        shutil.rmtree(out / r, ignore_errors=True)
        shutil.rmtree(out / "run-page" / "runs" / r, ignore_errors=True)
    base = [sys.executable, str(HERE / "train.py"), "--smoke", "--stage", "2b", "--lm", LM, "--init", "none"]
    logs = []
    for cmd in (base + ["--run-id", ids[0], "--swap-check", "0"], base + ["--run-id", ids[1]]):
        r = subprocess.run(cmd, cwd=V.REPO, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        logs.append(r.stdout)
    rows = lambda rid: [json.loads(x) for x in open(out / "run-page" / "runs" / rid / "metrics.jsonl")]
    off, on = rows(ids[0]), rows(ids[1])
    loss = lambda rs: {x["step"]: x["loss"] for x in rs if "loss" in x}
    assert loss(off) == loss(on) and len(loss(off)) == 8, (loss(off), loss(on))
    new = {"swap_norm_mae", "swap_per_dim", "swap_samples", "swap_seconds"} | {
        f"{k}_swap_{m}" for k in ("instr", "image") for m in ("mae", "step0_mae", "val_mae")}
    clocks = {"gate_seconds"}
    vals = lambda rs: [(x["step"], x["val"], {k: v for k, v in x["val_detail"].items() if k not in new | clocks})
                       for x in rs if "val" in x]
    assert vals(off) == vals(on) and len(vals(off)) == 3, (vals(off), vals(on))
    a = torch.load(out / ids[0] / "final.pt", map_location="cpu", weights_only=False)["model"]
    b = torch.load(out / ids[1] / "final.pt", map_location="cpu", weights_only=False)["model"]
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    details = [x["val_detail"] for x in on if "val" in x]
    assert all(not (new & set(x["val_detail"])) for x in off if "val" in x)
    for d in details:
        assert new <= set(d), sorted(new - set(d))
        for k in new - {"swap_per_dim", "swap_samples", "swap_seconds"}:
            assert math.isfinite(d[k]) and d[k] > 0, (k, d[k])
    swap_lines = [l for l in logs[1].splitlines() if "swap check (" in l]
    assert len(swap_lines) == 3 and "swap check" not in logs[0]
    # box/run.sh keeps the last line that starts with "[val ": still the held-out answers line
    assert [l for l in logs[1].splitlines() if l.startswith("[val ")][-1].split("] ", 1)[1].startswith("held-out answers")
    last = details[-1]
    return {k: last[k] for k in sorted(new - {"swap_per_dim"})}


TESTS = [test_cache_matches_uncached, test_load_checkpoint_video, test_fast_codes_match_live,
         test_augmentation_deterministic, test_video_guard, test_compile_matches_eager, test_swap_check]


def main():
    global LM
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lm", default="qwen3", choices=list(V.LMS))
    ap.add_argument("--slow", action="store_true", help="also the compiled stop-and-resume run through train.py")
    ap.add_argument("-k", default=None, help="only tests whose name contains this")
    args = ap.parse_args()
    LM = args.lm
    smoke_data.make_root(DATA)
    tests = TESTS + ([test_compile_resume] if args.slow else [])
    tests = [t for t in tests if args.k is None or args.k in t.__name__]
    report, ok = {}, True
    for t in tests:
        t0 = time.time()
        try:
            res = t()
            report[t.__name__] = dict(pass_=True, seconds=round(time.time() - t0, 1), **(res or {}))
        except AssertionError as e:
            ok = False
            report[t.__name__] = dict(pass_=False, error=repr(e)[:500])
        print(t.__name__, json.dumps(report[t.__name__]), flush=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
