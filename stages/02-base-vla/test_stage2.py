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
Added on 21 December 2026 (the stage-2b research round):
  schedule     the 2b defaults (LM and vision fixed for 200 steps, full rates at step 500), 2a and the
               old recipe as they were
  split clip   each of the two clips holds its group to the limit; with no action expert (2a) the
               split clip is the joint one bit for bit, also through train.py --smoke 2a
  eval EMA     the EMA's arithmetic (warm-up, every n steps); a 2b smoke run stopped at step 4 and
               resumed ends with the same weights and EMA as one that never stopped; final.pt holds
               the EMA, the bf16 copy keeps it, and sim_server --ema serves it
  vit text     the head with its zero-started text parts equals the plain head bit for bit; text and
               the null vector give other outputs once trained; text dropout is the same for the same
               draw; frames without a cached embedding get the null vector; an older checkpoint
               without the text parts loads (gate and sim_server) and other missing keys still fail
  parity       32 validation frames through sim_server's inference path and through validate_robot
               at the same noise give the same chunks
  grasp        the sim client's per-task summary of the simulator's grasp flags
  vision grad  the vision-gradient check does not change training: a 2b smoke run with it every
               step equals one with it off, bit for bit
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
    assert 0.79 <= min(areas) < 0.85 and max(areas) <= 1.0 and 0.87 <= min(ratios) and max(ratios) <= 1.13
    old = ImageAug(seed=0, scale=(0.9, 1.0), ratio=(0.95, 1.05))
    old_areas = [(lambda b: (b[2] - b[0]) * (b[3] - b[1]) / 256 ** 2)(old.params(k, 256, 256)["box"]) for k in range(300)]
    assert 0.89 <= min(old_areas) and max(old_areas) <= 1.0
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
    clocks = {"gate_seconds", "text_seconds", "robot_seconds"}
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


# ---------- 21 Dec 2026: the stage-2b research round ----------
def smoke_run(run_id, extra, stage="2b"):
    import os
    import subprocess
    out = V.REPO / "outputs" / "smoke"
    shutil.rmtree(out / run_id, ignore_errors=True)
    shutil.rmtree(out / "run-page" / "runs" / run_id, ignore_errors=True)
    env = {**os.environ, "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONWARNINGS": "ignore"}
    cmd = [sys.executable, str(HERE / "train.py"), "--smoke", "--stage", stage, "--lm", LM, "--run-id", run_id] + extra
    r = subprocess.run(cmd, cwd=V.REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout, out / run_id, out / "run-page" / "runs" / run_id


def metrics(page):
    return [json.loads(x) for x in open(page / "metrics.jsonl")]


def same_weights(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_schedule_defaults():
    import train as T
    a = T.parse_args(["--stage", "2b", "--init", "none"])
    assert (a.freeze_steps, a.ramp_steps, a.vision_freeze_steps, a.vision_ramp_steps) == (200, 300, 200, 300)
    assert (a.lr_new, a.lr_lm, a.lr_vision, a.clip, a.clip_mode, a.eval_ema, a.vit_head_text) == (1e-4, 1e-5, 5e-6, 1.0, "split", 0.999, True)
    assert (a.crop_scale, a.crop_ratio, a.decay_frac) == ((0.8, 1.0), (0.9, 1.1), 0.0)
    sc = T.Schedule(a)
    lm = {s: sc.lr("lm", s) for s in (0, 199, 200, 349, 499, 500, 4999)}
    vis = {s: sc.lr("vision", s) for s in (0, 199, 200, 499, 500)}
    assert lm[0] == lm[199] == 0 and vis[0] == vis[199] == 0
    assert math.isclose(lm[200], 1e-5 / 300) and math.isclose(lm[349], 1e-5 * 150 / 300)
    assert lm[499] == lm[500] == lm[4999] == 1e-5 and vis[499] == vis[500] == 5e-6
    assert all(sc.lr("new", s) == 1e-4 for s in (0, 200, 4999))
    # 2a and the old recipe as on 21 Dec before this round (commit 72f025c)
    b = T.parse_args(["--stage", "2a"])
    want_2a = dict(steps=2000, lr_new=1e-4, lr_lm=2e-5, lr_vision=0.0, freeze_steps=400, ramp_steps=200, vision_freeze_steps=-1,
                   vision_ramp_steps=0, text_weight=1.0, text_every=1, mix="2a", vit_action_loss_weight=0.0, lr_new_pre=3e-4,
                   new_warmup=50, decay_frac=0.15, decay_to=0.1, eval_ema=0.0, vit_head_text=False)
    assert all(getattr(b, k) == v for k, v in want_2a.items()), {k: getattr(b, k) for k in want_2a}
    o = T.parse_args(["--stage", "2b", "--recipe", "old", "--init", "none"])
    want_old = dict(freeze_steps=1000, ramp_steps=2000, vision_freeze_steps=1000, vision_ramp_steps=2000, text_every=2,
                    mix="2b-old", vit_action_loss_weight=0.0, clip_mode="joint", eval_ema=0.0, vit_head_text=False,
                    crop_scale=(0.9, 1.0), crop_ratio=(0.95, 1.05))
    assert all(getattr(o, k) == v for k, v in want_old.items()), {k: getattr(o, k) for k in want_old}
    return dict(lm_lr_at={k: f"{v:.2e}" for k, v in lm.items()}, vision_lr_at={k: f"{v:.2e}" for k, v in vis.items()})


def test_split_clip():
    import train as T
    torch.manual_seed(0)
    vla = V.build(LM, "2b", weights="random", tiny=True)
    groups, _ = T.groups_of(vla)
    params = [q for ps in groups.values() for q in ps]
    expert = T.expert_ids(vla)
    g = torch.Generator().manual_seed(3)
    for q in params:
        q.grad = torch.randn(q.shape, generator=g) * (5.0 if id(q) in expert else 0.5)
    norm = lambda ps: float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(q.grad) for q in ps])))
    back = [q for q in params if id(q) not in expert]
    exp = [q for q in params if id(q) in expert]
    nb, ne = norm(back), norm(exp)
    total, gb, ge = T.clip_grads(params, expert, 1.0, "split")
    assert math.isclose(float(gb), nb, rel_tol=1e-5) and math.isclose(float(ge), ne, rel_tol=1e-5)
    assert math.isclose(float(total), math.hypot(nb, ne), rel_tol=1e-5)
    assert math.isclose(norm(back), 1.0, rel_tol=1e-4) and math.isclose(norm(exp), 1.0, rel_tol=1e-4)
    assert {k for k in vla.parts() if k in T.EXPERT_PARTS} == {"expert"}
    # No expert parameters (stage 2a): split is the joint clip exactly
    m2a = V.build(LM, "2a", weights="random", tiny=True)
    ps = [q for q in m2a.parameters() if q is not m2a.lm.word_table]
    grads = [torch.randn(q.shape, generator=g) * 3 for q in ps]
    res = {}
    for mode in ("joint", "split"):
        for q, gr in zip(ps, grads):
            q.grad = gr.clone()
        n, _, _ = T.clip_grads(ps, T.expert_ids(m2a), 1.0, mode)
        res[mode] = (n.clone(), [q.grad.clone() for q in ps])
    assert torch.equal(res["joint"][0], res["split"][0]) and all(torch.equal(x, y) for x, y in zip(res["joint"][1], res["split"][1]))
    # and through train.py: 2a with --clip-mode joint and with the default (split), bit for bit
    _, out_j, page_j = smoke_run(f"s2a-{LM}-clip-joint", ["--clip-mode", "joint"], stage="2a")
    _, out_s, page_s = smoke_run(f"s2a-{LM}-clip-split", [], stage="2a")
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("time", "samples_per_s", "step_s", "data_wait_s", "ema_seconds", "val_detail")} for r in rs]
    assert strip(metrics(page_j)) == strip(metrics(page_s))
    load = lambda d: torch.load(d / "final.pt", map_location="cpu", weights_only=False)["model"]
    assert same_weights(load(out_j), load(out_s))
    return dict(backbone_norm=round(nb, 3), expert_norm=round(ne, 3))


def test_eval_ema_device_name():
    """--eval-ema-device model passes the device without its index ("cuda"), and the parameters are on
    "cuda:0": the shadow already sits with them, so no staging buffer (it crashed on 8 GPUs, 24 Dec).
    "cpu:0" against "cpu" is the same case on a machine without a GPU."""
    import train as T
    torch.manual_seed(0)
    vla = V.build(LM, "2b", weights="random", tiny=True)
    plain, named = T.EvalEma(vla, 0.9, every=1), T.EvalEma(vla, 0.9, every=1, device="cpu:0")
    for s in range(3):
        with torch.no_grad():
            vla.vit_head.query.add_(1.0)
        plain.update(vla, s)
        named.update(vla, s)
    assert named.stage is None and plain.stage is None
    assert all(torch.equal(plain.shadow[n], named.shadow[n]) for n in plain.names)
    return dict(updates=named.updates)


def test_eval_ema():
    import train as T
    torch.manual_seed(0)
    vla = V.build(LM, "2b", weights="random", tiny=True)
    e1, e3 = T.EvalEma(vla, 0.9, every=1), T.EvalEma(vla, 0.9, every=3)
    name = "vit_head.query"
    start = vla.vit_head.query.detach().clone()
    manual, ws = start.clone(), []
    for s in range(6):
        with torch.no_grad():
            vla.vit_head.query.add_(1.0)
        ws.append(vla.vit_head.query.detach().clone())
        d = min(0.9, (1 + s) / (10 + s))
        manual = d * manual + (1 - d) * ws[-1]
        e1.update(vla, s)
        e3.update(vla, s)
    assert torch.allclose(e1.shadow[name], manual, atol=1e-6)
    # every 3: at s = 2 and 5, with the product of those steps' decays applied to the latest weights
    m3 = start.clone()
    for s in (2, 5):
        d = math.prod(min(0.9, (1 + j) / (10 + j)) for j in range(s - 2, s + 1))
        m3 = d * m3 + (1 - d) * ws[s]
    assert torch.allclose(e3.shadow[name], m3, atol=1e-6) and e3.updates == 2
    assert "lm.hf.model.embed_tokens.weight" not in e1.shadow
    # through train.py: straight, and stopped at step 4 and resumed
    _, out_a, _ = smoke_run(f"s2b-{LM}-ema-straight", ["--init", "none", "--val-every", "0"])
    smoke_run(f"s2b-{LM}-ema-resumed", ["--init", "none", "--val-every", "0", "--stop-at", "4"])
    mid = torch.load(V.REPO / "outputs" / "smoke" / f"s2b-{LM}-ema-resumed" / "ckpt" / "latest.pt", map_location="cpu",
                     weights_only=False)
    assert mid["step"] == 4 and mid["eval_ema"]["updates"] == 4
    _, out_b, _ = smoke_run(f"s2b-{LM}-ema-resumed", ["--init", "none", "--val-every", "0"])
    ka = torch.load(out_a / "final.pt", map_location="cpu", weights_only=False)
    kb = torch.load(out_b / "final.pt", map_location="cpu", weights_only=False)
    assert same_weights(ka["model"], kb["model"]) and same_weights(ka["ema"], kb["ema"])
    assert ka["ema_info"]["updates"] == 8 and ka["ema_info"]["decay"] == 0.999
    diff = max(float((ka["ema"][k] - ka["model"][k]).abs().max()) for k in ka["ema"])
    assert diff > 0          # the EMA lags the weights
    # the bf16 eval copy keeps the EMA; sim_server --ema serves it
    import importlib.util
    spec = importlib.util.spec_from_file_location("pipeline_tools", HERE / "box" / "pipeline_tools.py")
    PT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PT)
    with tempfile.TemporaryDirectory() as d:
        PT.bf16(str(out_a / "final.pt"), f"{d}/step8.bf16.pt")
        kc = torch.load(f"{d}/step8.bf16.pt", map_location="cpu", weights_only=False)
        assert all(v.dtype == torch.bfloat16 for v in kc["ema"].values())
        import sim_server as SS
        args = argparse.Namespace(random=None, ckpt=f"{d}/step8.bf16.pt", ema=True, tiny=False)
        served, info = SS.load_model(args)
        assert info["weights"].startswith("EMA")
        sd = served.state_dict()
        assert all(torch.equal(sd[k], kc["ema"][k].float()) for k in kc["ema"])
        raw, info_raw = SS.load_model(argparse.Namespace(random=None, ckpt=str(out_a / "final.pt"), ema=False, tiny=False))
        assert info_raw["weights"] == "raw" and same_weights(raw.state_dict(), ka["model"])
    return dict(ema_minus_weights_max=round(diff, 6), ema_tensors=len(ka["ema"]))


def test_vit_text_head():
    import gate as G
    import sim_server as SS
    from batches import RobotSamples, collate, load_text_table
    from common import Paths
    from loader import BridgeFrames
    torch.manual_seed(0)
    vla = V.build(LM, "2b", weights="random", tiny=True).eval()
    head = vla.vit_head
    assert float(head.text_in.weight.abs().sum()) == 0 and float(head.null_text.abs().sum()) == 0
    feats = torch.randn(5, 256, head.query.shape[-1])
    text = torch.randn(5, V.TEXT_DIM)
    has = torch.tensor([True, False, True, True, False])
    with torch.no_grad():
        plain = head(feats)
        assert torch.equal(plain, head(feats, text, has))          # zero start: the plain head exactly
        head.text_in.weight.normal_(0, 0.05)
        head.null_text.normal_(0, 0.5)
        cond = head(feats, text, has)
        null = head(feats, text, torch.zeros(5, dtype=torch.bool))
    assert not torch.allclose(cond[0], plain[0]) and torch.equal(cond[1], null[1]) and not torch.equal(cond[0], null[0])
    # the data side: rows from the cache, the null vector without one, dropout by draw
    frames = BridgeFrames("train", root=DATA)
    table = load_text_table(Paths(DATA))
    assert table is not None and table.shape[1] == V.TEXT_DIM
    p = prompter()
    ds = RobotSamples(frames, p, text=table, text_dropout=0.5, text_seed=0)
    no_row = [i for i in range(len(frames)) if frames[i]["text_row"] < 0]
    with_row = [i for i in range(len(frames)) if frames[i]["text_row"] >= 0]
    assert no_row and with_row
    ex = ds[with_row[0]]
    assert ex["has_text"] and np.array_equal(ex["text_emb"], table[frames[with_row[0]]["text_row"]])
    assert not ds[no_row[0]]["has_text"] and not ds[no_row[0]]["text_emb"].any()
    drops = [ds[(with_row[0], k)]["has_text"] for k in range(200)]
    assert drops == [ds[(with_row[0], k)]["has_text"] for k in range(200)] and 60 < sum(drops) < 140
    b = collate([ds[(i, 0)] for i in with_row[:3] + no_row[:1]])
    assert b["text_emb"].shape == (4, V.TEXT_DIM) and b["has_text"].dtype == torch.bool and not bool(b["has_text"][3])
    assert "text_emb" not in collate([RobotSamples(frames, p)[0]])      # off: batches as before
    # the loss path: conditioning changes vit_sum, the flow and FAST terms do not move
    b = collate([RobotSamples(frames, p, fast(), text=table)[i] for i in with_row[:4]])
    with torch.no_grad():
        o_t = vla.robot_loss(b, torch.Generator().manual_seed(1), vit_text=True, vit_null=True)
        o_p = vla.robot_loss(b, torch.Generator().manual_seed(1))
    assert torch.equal(o_t["flow_sum"], o_p["flow_sum"]) and torch.equal(o_t["fast_sum"], o_p["fast_sum"])
    assert not torch.equal(o_t["vit_sum"], o_t["vit_null_sum"])
    # an older checkpoint (no text parts) loads, and works as the plain head
    old = {k: v for k, v in vla.state_dict().items() if k not in V.OPTIONAL_KEYS}
    fresh = V.build(LM, "2b", weights="random", tiny=True)
    assert sorted(V.load_weights(fresh, old)) == sorted(V.OPTIONAL_KEYS)
    assert float(fresh.vit_head.text_in.weight.abs().sum()) == 0
    try:
        V.load_weights(V.build(LM, "2b", weights="random", tiny=True), {k: v for k, v in old.items() if k != "vit_head.query"})
        raise AssertionError("a missing key other than the text parts should fail")
    except RuntimeError:
        pass
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "final.pt"
        torch.save(dict(model=old, args=dict(lm=LM, stage="2b", tiny=True), step=3), path)
        got, _ = G.load_checkpoint_model(path, "cpu")
        served, _ = SS.load_model(argparse.Namespace(random=None, ckpt=str(path), ema=False, tiny=False))
        for m in (got, served):
            assert all(torch.equal(m.state_dict()[k], old[k]) for k in old)
    return dict(rows=int(table.shape[0]), frames_without_text=len(no_row), dropped_of_200=200 - sum(drops))


def test_train_serve_parity():
    import sim_server as SS
    import train as T
    from batches import RobotSamples
    from loader import BridgeFrames
    torch.manual_seed(0)
    vla = V.build(LM, "2b", weights="random", tiny=True)
    with torch.no_grad():       # a model whose chunk depends on its inputs more than a fresh one's
        for q in vla.expert.action_out.parameters():
            q.mul_(20)
    val = BridgeFrames("val", root=DATA)
    raw = BridgeFrames("val", root=DATA, normalise=False)
    idx = list(range(0, len(val), max(1, len(val) // 32)))[:32]
    assert len(idx) == 32
    p, f = prompter(), fast()
    stats = DATA / "datasets" / "bridge_jpeg" / "meta" / "stats.json"
    mean_raw = np.array(json.load(open(stats))["action"]["mean"], np.float32)
    loader_ = torch.utils.data.DataLoader(torch.utils.data.Subset(RobotSamples(val, p, f), idx), batch_size=32,
                                          collate_fn=__import__("batches").collate)
    amp = torch.autocast("cpu", enabled=False)
    res, got = T.validate_robot(vla, loader_, val.norm, mean_raw, "cpu", amp, 10, examples=set(idx))
    # validate_robot's noise: generator 10,000 + batch number, after the flow loss's noise and times
    g = torch.Generator().manual_seed(10_000)
    shape = (32, V.CHUNK, V.ACT_DIM)
    torch.randn(shape, generator=g)
    __import__("model").sample_tau(32, g)
    noise = torch.randn(shape, generator=g)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "final.pt"
        torch.save(dict(model=vla.state_dict(), args=dict(lm=LM, stage="2b", tiny=True), step=0), path)
        pol = SS.Policy(argparse.Namespace(random=None, ckpt=str(path), ema=False, tiny=False, device="cpu", precision="fp32",
                                           flow_steps=10, stats=str(stats), data_root=None, center_crop=1.0))
        worst = 0.0
        for r, i in enumerate(idx):
            s = raw[i]
            out = pol.act(s["image"], s["state"], s["instruction"], noise[r].numpy())
            assert np.allclose(out["state_norm"], val[i]["state"], atol=1e-6)
            worst = max(worst, float(np.abs(out["chunk_raw"] - got[i]["pred"]).max()))
    assert worst < 1e-4, worst
    spread = float(np.std([got[i]["pred"] for i in idx], axis=0).mean())
    assert spread > 1e-3       # the chunks differ between frames, so the comparison means something
    return dict(frames=len(idx), max_abs_diff_raw=worst, chunk_spread=round(spread, 5))


def test_grasp_summary():
    import types
    stub = types.ModuleType("sim_eval")                    # the simulator side is not needed here
    stub.SHORT, stub.INSTRUCTIONS = {}, {}                 # the tables sim_client adds the practice tasks to
    sys.modules.setdefault("sim_eval", stub)
    import importlib.util
    spec = importlib.util.spec_from_file_location("sim_client_t", HERE / "sim_client.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    g = lambda ever, final: dict(ever=ever, final=final)
    eps = [dict(task="t1", grasp={"is_src_obj_grasped": g(True, False), "moved_wrong_obj": g(False, False)}),
           dict(task="t1", grasp={"is_src_obj_grasped": g(True, True), "moved_wrong_obj": g(True, True)}),
           dict(task="t1", grasp={"is_src_obj_grasped": g(False, False), "moved_wrong_obj": g(False, False)}),
           dict(task="t2", grasp={})]
    s = C.grasp_summary(eps, ["t1", "t2"])
    assert s == {"t1": {"episodes": 3, "is_src_obj_grasped_ever": 0.6667, "is_src_obj_grasped_final": 0.3333,
                        "moved_wrong_obj_ever": 0.3333, "moved_wrong_obj_final": 0.3333}}, s
    assert C.N_LAYOUTS == 24
    return s["t1"]


def test_vision_grad_check():
    t0 = time.time()
    _, out_off, page_off = smoke_run(f"s2b-{LM}-diag-off", ["--init", "none", "--grad-diag-every", "0", "--val-every", "0"])
    t_off = time.time() - t0
    t0 = time.time()
    log, out_on, page_on = smoke_run(f"s2b-{LM}-diag-on", ["--init", "none", "--grad-diag-every", "1", "--val-every", "0"])
    t_on = time.time() - t0
    loss = lambda rs: {x["step"]: x["loss"] for x in rs if "loss" in x}
    assert loss(metrics(page_off)) == loss(metrics(page_on))
    load = lambda d: torch.load(d / "final.pt", map_location="cpu", weights_only=False)
    a, b = load(out_off), load(out_on)
    assert same_weights(a["model"], b["model"]) and same_weights(a["ema"], b["ema"])
    diags = [x["grad_vision"] for x in metrics(page_on) if "grad_vision" in x]
    assert len(diags) >= 4 and all(d["fast"] > 0 and d["vit"] > 0 and d["text"] > 0 for d in diags), diags
    assert not any("grad_vision" in x for x in metrics(page_off))
    assert sum(l.startswith("[grad ") for l in log.splitlines()) == len(diags)
    return dict(checks=len(diags), last=diags[-1], seconds_per_check=round(float(np.mean([d["seconds"] for d in diags])), 3),
                run_seconds_off=round(t_off, 1), run_seconds_on=round(t_on, 1))


TESTS = [test_cache_matches_uncached, test_load_checkpoint_video, test_fast_codes_match_live,
         test_augmentation_deterministic, test_video_guard, test_compile_matches_eager, test_swap_check,
         test_schedule_defaults, test_split_clip, test_eval_ema_device_name, test_eval_ema, test_vit_text_head, test_train_serve_parity,
         test_grasp_summary, test_vision_grad_check]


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
