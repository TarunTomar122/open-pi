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
#   "diffusers==0.39.0",
#   "accelerate==1.14.0",
#   "av==19.1.0",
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
"""Tests of finetune.py on the CPU with a tiny model and made-up demos: no arm and no GPU. About three minutes.

  uv run --python 3.12 tools/so100_kit/test_finetune.py              # every test (-k <part of a name> for some)
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

import test_so100_kit as K  # noqa: E402  (its folder is this one; it puts the repository's folders on the path)
import finetune as FT  # noqa: E402
import replay_check as R  # noqa: E402
import sim_server as SS  # noqa: E402
import so100_client as C  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

FPS, CAMS = 30, ("observation.images.front", "observation.images.wrist")


def demos(name="demos", n=5, frames=72, kind="video"):
    """A LeRobot v3.0 dataset as lerobot-record writes one: all episodes in one Parquet file and one video a camera. The jaws open to 80."""
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = K.TMP / name
    if d.exists():
        return d
    t = np.linspace(0, 2 * np.pi, frames)
    S = np.concatenate([np.c_[25 * np.sin(t + e), -60 + 30 * np.cos(t), 50 * np.cos(t + e), 40 + 10 * np.sin(t), 0 * t + e / 10, 40 + 40 * np.sin(t)] for e in range(n)]).astype(np.float32)
    A = np.concatenate([np.roll(x, -3, 0) for x in np.split(S, n)])
    total = n * frames
    cols = {"observation.state": pa.FixedSizeListArray.from_arrays(pa.array(S.ravel()), 6), "action": pa.FixedSizeListArray.from_arrays(pa.array(A.ravel()), 6),
            "frame_index": pa.array(list(range(frames)) * n), "episode_index": pa.array(np.repeat(np.arange(n), frames))}
    (d / "data" / "chunk-000").mkdir(parents=True)
    (d / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(cols), d / "data" / "chunk-000" / "file-000.parquet")
    at = {"episode_index": range(n), "tasks": [["Pick up the red cube."]] * n, "length": [frames] * n, "data/chunk_index": [0] * n, "data/file_index": [0] * n,
          "dataset_from_index": [e * frames for e in range(n)], "dataset_to_index": [(e + 1) * frames for e in range(n)]}
    for k, c in enumerate(CAMS):
        f = d / "videos" / c / "chunk-000" / "file-000.mp4"
        f.parent.mkdir(parents=True)
        with av.open(str(f), "w") as v:
            st = v.add_stream("libx264", rate=FPS)
            st.codec_context.width = st.codec_context.height = 64
            st.codec_context.pix_fmt, st.codec_context.options = "yuv444p", {"g": "2", "crf": "1"}
            for i in range(total):
                v.mux(st.encode(av.VideoFrame.from_ndarray(np.asarray(Image.open(io.BytesIO(K.jpeg(5000 * k + i // 6, 64)))), format="rgb24")))
            v.mux(st.encode())
        at.update({f"videos/{c}/chunk_index": [0] * n, f"videos/{c}/file_index": [0] * n, f"videos/{c}/from_timestamp": [e * frames / FPS for e in range(n)],
                   f"videos/{c}/to_timestamp": [(e + 1) * frames / FPS for e in range(n)]})
    pq.write_table(pa.table({k: list(v) for k, v in at.items()}), d / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    feats = {"observation.state": dict(dtype="float32", shape=[6]), "action": dict(dtype="float32", shape=[6]), **{c: dict(dtype="video", shape=[64, 64, 3]) for c in CAMS}}
    (d / "meta" / "info.json").write_text(json.dumps(dict(codebase_version="v3.0", fps=FPS, features=feats, chunks_size=1000, data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                                                          video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")))
    return d


def base():
    """A tiny checkpoint like the one friends get: --jepa-future with rows that look, some of them both ways, a wrist camera, a value expert and averaged weights."""
    if "jepa" not in K._STORES:
        root = K.stores().parents[1]
        env = {**K.os.environ, "HF_HUB_OFFLINE": K.os.environ.get("HF_HUB_OFFLINE", "1"), "PYTHONPATH": str(K.V2_DATA), "OPI_V2_ALLOW_NO_FAST": "1", "OPI_V2_LABELS": "off",
               "OPI_V2_RESEARCH_UNFILTERED": "1", "OPI_V2_FILTER": "off", "OPI_V2_TRIM": "off", "OPI_V2_IDLE": "off", "OPI_V2_SO100_SETS": "off", "OPI_V2_REASON_PASSES": "0",
               "OPI_V2_MIX": "bridge=0.4,so100_v1=0.35,armnetbench=0.25"}
        cmd = [sys.executable, str(K.VLA / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", "qwen3", "--quality-start", "2", "--v2-data", "v2_frames:source", "--run-id", "ftbase",
               "--allow-mix-drift", "--wrist", "1", "--steps", "3", "--val-every", "0", "--reasoning", "0", "--no-video", "--jepa-future", "1", "--jepa-look", "1", "--jepa-bidir", "0.5",
               "--so100-mirror", "0.5", "--data-root", str(root), "--out", str(K.TMP / "jepa"), "--page-out", str(K.TMP / "jepa-page"), "--eval-ema", "0.5"]
        p = subprocess.run(cmd, cwd=K.REPO, env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
        K._STORES["jepa"] = K.TMP / "jepa" / "final.pt"
    return K._STORES["jepa"]


def policy(ck, **kw):
    return K.quiet(SS.Policy, argparse.Namespace(random=None, ckpt=str(ck), ema=False, tiny=False, device="cpu", precision="fp32", flow_steps=4, stats=None, data_root=None, center_crop=1.0,
                                                 **{**dict.fromkeys(SS.V2_FLAGS), "robot": "so101", "so100_arm": "degrees", **kw}))[0]


def tune(ck, out, *more):
    argv = ["--ckpt", ck, "--data", demos(), "--out", K.TMP / out, "--steps", 3, "--batch", 4, "--micro-batch", 2, "--holdout", 1, "--device", "cpu", "--flow-steps", 4, "--workers", 0, *more]
    rc, said = K.quiet(FT.main, [str(x) for x in argv])
    assert rc == 0, said
    return K.TMP / out, said


# ---------- the parts ----------
def test_samples():
    """Every 30 Hz start becomes a 5 Hz chunk: the state of its frame, the last command of each of the next eight steps, past frames whole seconds back; the
    normalised numbers are the server's, and pictures come out as the replay reads them."""
    ds, said = K.quiet(FT.read_demos, demos(), C.JointMap())
    assert len(ds) == 5 and "front camera observation.images.front, wrist camera observation.images.wrist" in said
    assert ds[1].task == "pick up the red cube" and len(ds[1].front) == len(ds[1].wrist) == 72 == len(ds[1].state) and ds[1].step == 6
    typical = dict(new=dict(sets=9, state=[[-50, -100, -60, 0, -60], [50, 40, 90, 100, 60]], gripper_state=[1, 44], gripper_action=[0, 44]))
    arm = FT.own_arm(ds[:4], typical["new"], "degrees", None)
    norm = SS.RobotNorm.new_arm("degrees", dict(new=arm), "58,98.2,94.1,67.9,61.5", 5.0, 2.0)
    data = FT.Samples(ds, norm, None, dict(wrist=1), "so101")
    assert len(data) == 5 * 6 * 11
    k = data.starts.index((1, 2, 7))
    s, a, ok = data.chunk(k)
    d = ds[1]
    assert np.allclose(s, C.to_slots(d.state[2 + 42]), atol=1e-4) and ok.sum() == 12 - 7
    assert np.allclose(a[:4], [C.to_slots(d.action[2 + 42 + 6 * j + 5]) for j in range(4)], atol=1e-4)
    r = data.raw(k)
    assert np.array_equal(r["image"], FT.picture(d.front[44])) and np.array_equal(r["wrist_image"], FT.picture(d.wrist[44]))
    assert r["past_valid"].tolist() == [False] * 4 + [True] and np.array_equal(r["past_images"][4], FT.picture(d.front[44 - 30]))
    assert np.allclose(norm.action_inverse(r["actions"], s)[:, C.USED], a[:, C.USED], atol=0.9)          # the jaws' ends are cut at the 1st and 99th percentile
    assert np.allclose(norm.action_inverse(r["actions"], s)[:, :5], a[:, :5], atol=1e-3)
    ds2 = R.lerobot_episode(__import__("lerobot_io").LeRobotSet(demos(), CAMS), 1, *CAMS, "x")
    assert np.abs(ds2.front(3).astype(int) - FT.picture(d.front[18])).mean() < 3 and np.abs(ds2.wrist(3).astype(int) - FT.picture(d.wrist[18])).mean() < 3
    aug = FT.Samples(ds, norm, None, dict(wrist=1), "so101", aug=FT.ImageAug(0))
    x, y, z = aug.raw(k, 5), aug.raw(k, 5), aug.raw(k, 6)
    assert np.array_equal(x["image"], y["image"]) and not np.array_equal(x["image"], z["image"]) and np.array_equal(x["actions"], r["actions"]) and np.array_equal(x["state"], r["state"])


def test_ranges_and_refusals():
    """The arm's own range, its floor for a joint that stands still, the jaws' choices, percent, signs, and recordings that must not be trained on."""
    ds, _ = K.quiet(FT.read_demos, demos(), C.JointMap())
    typical = dict(state=[[-50] * 5, [50] * 5], gripper_state=[1, 44], gripper_action=[0, 44])
    arm = FT.own_arm(ds, typical, "degrees", None)
    st = np.array(arm["state"])
    assert np.allclose(st[1, 4] - st[0, 4], FT.MIN_SPAN) and np.allclose(st[:, 1], np.percentile(np.concatenate([d.state[:, 1] for d in ds]), [1, 99]), atol=0.01)
    assert arm["gripper_action"][1] > 78 and FT.own_arm(ds, typical, "degrees", None, (0, 90))["gripper_state"] == [0, 90]
    assert np.allclose(FT.own_arm(ds, typical, "percent", [2.0] * 5)["state"][1][:3], 2 * st[1, :3], atol=0.01)
    for d in ds:
        d.state[:, 5], d.action[:, 5] = 3, 3
    assert K.quiet(FT.own_arm, ds, typical, "degrees", None)[0]["gripper_action"] == [0, 44]
    turned, _ = K.quiet(FT.read_demos, demos(), C.JointMap([1, -1, 1, 1, 1, 1], [0, 5, 0, 0, 0, 0]), episodes=[0])
    assert np.allclose(turned[0].state[:, 1], 5 - K.quiet(FT.read_demos, demos(), C.JointMap(), episodes=[0])[0][0].state[:, 1])
    K.raises(SystemExit, lambda: FT.read_demos(demos(), C.JointMap(offsets=[0, 0, 100, 0, 0, 0])), "present calibration", "--joint-offsets")
    K.raises(SystemExit, lambda: FT.read_demos(demos(), C.JointMap(offsets=[0, 0, 0, 0, 0, 60])), "gripper")
    K.raises(SystemExit, lambda: FT.read_demos(demos(), C.JointMap(), front="nothing"), "--front-key")
    K.raises(SystemExit, lambda: FT.read_demos(K.TMP, C.JointMap()), "no LeRobot dataset")
    assert FT.split(10, 2) == ([0, 1, 3, 4, 5, 6, 8, 9], [2, 7]) and FT.split(4, 0) == ([0, 1, 2, 3], [])
    K.raises(SystemExit, lambda: FT.split(3, 2), "at least 4")
    keys = FT.draws(10, 4, 5, 0)
    assert sorted(k for row in keys for k, _ in row) == sorted(list(range(10)) * 2) and [d for row in keys for _, d in row] == list(range(20))


def test_verdict():
    """The score is the replay's (a perfect guess gives 1 and 0, standing still 0 and the person's move), and ready needs both numbers against all three."""
    ds, _ = K.quiet(FT.read_demos, demos(), C.JointMap())
    norm = SS.RobotNorm.new_arm("degrees", dict(new=dict(state=[[-50] * 5, [50] * 5], gripper_state=[1, 44], gripper_action=[0, 44])), "58,98.2,94.1,67.9,61.5", 5.0, 2.0)
    test = FT.Samples(ds[4:], norm, None, {}, "so101", offsets=1)
    true = np.stack([test.chunk(k)[1] for k in range(len(test))])
    still = np.stack([np.tile(test.chunk(k)[0], (8, 1)) for k in range(len(test))])
    a, b = FT.score(true, test, np.ones(5)), FT.score(still, test, np.ones(5))
    assert a == dict(match=1.0, error=0.0) and b["match"] == 0 and b["error"] > 5
    table = FT.score(FT.table_moves(ds[:4], test), test, np.ones(5))
    assert 0.5 < table["match"] < 1 and table["error"] < b["error"]
    got = {"standing still": b, "before": b, "table without pictures": table, "after": a}
    assert FT.verdict(got) and not FT.verdict({**got, "after": dict(match=1.0, error=table["error"])}) and not FT.verdict({**got, "after": dict(match=table["match"], error=0.0)})


def test_gradients_and_merge():
    """Only the LoRA parts and the expert's state and action layers get a gradient, the vision encoder's among them (through the frozen language model); the
    model with its LoRA parts and the merged one give the same actions, and what was not to change did not, bit for bit."""
    (vla, a, sd, _), _ = K.quiet(FT.load, str(base()), True)
    assert not any("value" in k for k in vla.state_dict()) and vla.v2.value is None
    ds, _ = K.quiet(FT.read_demos, demos(), C.JointMap())
    norm = SS.RobotNorm.new_arm("degrees", a["so100_arm"], SS.trained_so100(a)["so100_scale"], a["state_clip"], a["action_clip"], a["action_scale"])
    s, p = dict(vla.v2.s), FT.make_prompter(a["lm"], vla.n_image)
    data = FT.Samples(ds[:2], norm, p, s, "so101", offsets=1)
    was = {k: v.clone() for k, v in vla.state_dict().items()}
    parts = FT.make_trainable(vla, torch.float32)
    noise = torch.randn(len(data), 2, 8, s["act_dim"], generator=torch.Generator().manual_seed(0))
    plain = FT.predict(vla, data, K.contextlib.nullcontext, "cpu", noise, steps=4)
    args = argparse.Namespace(batch=4, micro_batch=2, steps=3, seed=0, workers=0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    log, _ = K.quiet(FT.fit, vla, parts, data, args, K.contextlib.nullcontext, "cpu", scaler)
    assert len(log) == 3 and all(np.isfinite(log))
    assert all(m.b.abs().sum() > 0 for m in parts.values()), [n for n, m in parts.items() if not m.b.abs().sum()]
    assert any(n.startswith("vision.") for n in parts) and any(n.startswith("expert.layers.") for n in parts)
    hooked = FT.predict(vla, data, K.contextlib.nullcontext, "cpu", noise, steps=4)
    FT.merge(vla, parts, sd)
    merged = FT.predict(vla, data, K.contextlib.nullcontext, "cpu", noise, steps=4)
    assert np.abs(hooked - merged).max() < 2e-3 < np.abs(hooked - plain).max(), (np.abs(hooked - merged).max(), np.abs(hooked - plain).max())
    changed = {k for k, v in vla.state_dict().items() if not torch.equal(v, was[k])}
    assert changed == {f"{n}.weight" for n in parts} | {f"{n}.{x}" for n in FT.FULL for x in ("weight", "bias")}, changed
    # half precision: the frozen matrices alone; the word table, the norms and what trains stay
    (vla, _, _, _), _ = K.quiet(FT.load, str(base()), False)
    FT.make_trainable(vla, torch.bfloat16)
    kinds = {n: q.dtype for n, q in vla.named_parameters()}
    assert vla.lm.word_table.dtype == kinds["expert.state_in.weight"] == kinds["expert.layers.0.attn_norm.weight"] == torch.float32 and kinds["expert.layers.0.q.weight"] == torch.bfloat16


def test_learns():
    """On few samples the loss falls: the pieces fit together."""
    (vla, a, sd, _), _ = K.quiet(FT.load, str(base()), True)
    ds, _ = K.quiet(FT.read_demos, demos(), C.JointMap())
    arm = FT.own_arm(ds, a["so100_arm"]["new"], "degrees", None)
    norm = SS.RobotNorm.new_arm("degrees", dict(new=arm), SS.trained_so100(a)["so100_scale"], a["state_clip"], a["action_clip"], a["action_scale"])
    data = FT.Samples(ds[:1], norm, FT.make_prompter(a["lm"], vla.n_image), dict(vla.v2.s), "so101", offsets=1)
    was, FT.LR_LORA, FT.LR_FULL = (FT.LR_LORA, FT.LR_FULL), 5e-3, 5e-3
    try:
        log, _ = K.quiet(FT.fit, vla, FT.make_trainable(vla, torch.float32), data, argparse.Namespace(batch=8, micro_batch=8, steps=40, seed=0, workers=0), K.contextlib.nullcontext, "cpu",
                         torch.amp.GradScaler("cpu", enabled=False))
    finally:
        FT.LR_LORA, FT.LR_FULL = was
    first, last = np.mean(log[:5]), np.mean(log[-5:])
    assert last < 0.8 * first, (first, last)
    return dict(first=round(first, 3), last=round(last, 3))


# ---------- the whole way ----------
def test_end_to_end():
    """Demos -> three steps -> policy.pt -> the real server with the faster options on: it loads strictly, says what this arm is, answers the client and the
    replay, and its chunk is the one finetune.py scores, for the same pictures, state and noise."""
    out, said = tune(base(), "arm", "--ema")
    rep = json.loads((out / "report.json").read_text())
    assert set(rep["held_out"]) == {"standing still", "table without pictures", "before", "after"} and rep["ready"] in (True, False) and rep["demos"] == 4
    assert ("READY" in said) and "--so100-arm degrees" in said and str(out / "policy.pt") in rep["serve"] and not (out / "policy.tmp").exists()
    ck = torch.load(out / "policy.pt", weights_only=False)
    assert set(ck) == {"model", "args", "step"} and ck["args"]["value"] == 0 and not any("v2.value" in k or "ema" in k for k in ck["model"])
    assert ck["args"]["so100_arm"]["new"] == rep["arm"] and rep["arm"]["gripper_action"][1] > 78 and ck["args"]["so100_finetune"]["steps"] == 3
    assert str(K.TMP) not in json.dumps(ck["args"]["so100_finetune"])

    pol = policy(out / "policy.pt", jepa_bidir_serve=None)
    ds, _ = K.quiet(FT.read_demos, demos(), C.JointMap())
    data = FT.Samples(ds[2:3], pol.norm, pol.p, pol.s, "so101", offsets=1)
    x = np.random.default_rng(3).standard_normal((8, 7)).astype(np.float32)
    mine = FT.predict(pol.vla, data, K.contextlib.nullcontext, "cpu", pol.noises(x)[None].expand(len(data), -1, -1, -1), batch=1, steps=4)
    for k in (0, 8):
        r, d, row = data.raw(k), ds[2], 6 * k
        past = np.where(r["past_valid"][:, None, None, None], r["past_images"], 0).astype(np.uint8)
        got = pol.act_v2(FT.picture(d.front[row]), C.to_slots(d.state[row]), "Pick up the red cube.", x, past, r["past_valid"], "", 0, FT.picture(d.wrist[row]))
        assert np.allclose(got["chunk_raw"][:, C.USED], mine[k][:, C.USED], atol=1e-3), np.abs(got["chunk_raw"] - mine[k]).max()

    K._STORES["ckpt"] = base()                      # sim_server() names one first; the later --ckpt counts
    try:
        with K.sim_server("--ckpt", str(out / "policy.pt"), "--robot", "so101", "--so100-arm", "degrees", "--skip-unused-value", "1", "--compile-flow", "1") as (url, told):
            assert "robot so101 (new arm, degrees, horizon 8, turned slots [1]" in told and "wrist camera accepted" in told, told
            s = C.PolicyServer(url, wait=5)
            assert C.check_server(s.info)["wrist"]
            d = ds[2]
            s.rng = np.random.default_rng(9)
            a = s.act(FT.picture(d.front[0]), FT.picture(d.wrist[0]), np.zeros((5, 256, 256, 3), np.uint8), np.zeros(5, bool), d.state[0], "Pick up the red cube.", 0)
            b = pol.act_v2(FT.picture(d.front[0]), C.to_slots(d.state[0]), "Pick up the red cube.", np.random.default_rng(9).standard_normal((8, 7)).astype(np.float32),
                           np.zeros((5, 256, 256, 3), np.uint8), np.zeros(5, bool), "", 0, FT.picture(d.wrist[0]))
            assert np.allclose(a["chunk"], b["chunk_raw"][:, C.USED], atol=1e-2) and not a["nonfinite"]
            s.close()
            doc, _ = K.replay(url, "--data", demos(), "--episodes", 2)
            assert doc["episodes"] == 2 and doc["steps"] == 24 and doc["wrist_share"] == 1
    finally:
        del K._STORES["ckpt"]
    K.raises(SystemExit, lambda: tune(base(), "arm"), "there already")


def test_wan_checkpoint_and_no_holdout():
    """A checkpoint whose actions read the Wan latent trains and serves without it (--clean-latent skip), from the raw weights; all demos train with --holdout 0;
    an adapted policy can be adapted again."""
    out, said = tune(K.checkpoint(), "wan", "--holdout", 0, "--so100-gripper", "0,90", "--no-wrist")
    rep = json.loads((out / "report.json").read_text())
    assert rep["ready"] is None and "NOT CHECKED" in said and "--clean-latent skip" in rep["serve"] and rep["arm"]["gripper_state"] == [0, 90] and "raw ones" in said
    pol = policy(out / "policy.pt", clean_latent="skip")
    assert pol.info["v2"]["clean_latent"] == "skipped"
    assert policy(out / "policy.pt").info["v2"]["clean_latent"] == "skipped"          # without the flag too: the checkpoint says how it was adapted
    got = pol.act_v2(np.zeros((256, 256, 3), np.uint8), C.to_slots([0, -60, 50, 40, 0, 40]), "x", np.zeros((8, 7), np.float32), np.zeros((5, 256, 256, 3), np.uint8), np.zeros(5, bool))
    assert np.isfinite(got["chunk_raw"]).all() and got["nonfinite"] == 0
    # as a program, with worker processes, and in the half precision of a graphics card
    said = K.program("finetune.py", "--ckpt", out / "policy.pt", "--data", demos(), "--out", K.TMP / "wan2", "--steps", 2, "--batch", 4, "--holdout", 1, "--device", "cpu", "--precision", "bf16",
                     "--flow-steps", 2, "--workers", 2)
    m = torch.load(K.TMP / "wan2" / "policy.pt", weights_only=False)["model"]
    assert "on cpu in bf16" in said and m["expert.layers.0.q.weight"].dtype == torch.bfloat16 and m["lm.hf.model.embed_tokens.weight"].dtype == m["expert.action_out.weight"].dtype == torch.float32
    assert policy(K.TMP / "wan2" / "policy.pt", clean_latent="skip").info["weights"] == "raw"
    K.raises(SystemExit, lambda: tune(out / "policy.pt", "wan3", "--ema"), "no evaluation EMA")


K.TESTS = [f for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]

if __name__ == "__main__":
    K.main()
