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
"""Tests of --tts-pick mean and --tts-mirror 1 (sim_server.py, test_time.py; V2.md, "Serving run v2") and of tools/join_fsdp_shards.py (V2.md, section 6). Small random
models and made-up data on the CPU; the shards are FSDP2's own, on four processes with gloo.

  uv run tests/test_tts_mirror_and_join.py
"""
import io
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(REPO / "tools"), str(REPO / "stages" / "06-v2-data")]
import join_fsdp_shards as JS  # noqa: E402
import multigpu as MG  # noqa: E402
import sim_server as SS  # noqa: E402
import smoke_data  # noqa: E402
import so100_aug as SA  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_time as TT  # noqa: E402
import test_v2 as T2  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
ARM = dict(state=[[-100.0] * 5, [100.0] * 5], gripper_state=[0.0, 100.0], gripper_action=[0.0, 100.0])
SO101 = dict(robot="so101", so100_arm="degrees")
SIGNS = np.array([-1, 1, 1, 1, -1, 1, 1], np.float32)          # pan and roll, written out: not taken from the code under test
SIDED = ["Put the cup to the left of the plate.", "Turn the knob clockwise.", "Move the pawn from e2 to e4.", "Play Nf3."]
WORLD = 4


# ---------- the choice ----------
def chooser(how, n=8):
    return TT.Chooser(None, n, how, list(range(7)), [6], V.CHUNK)


def test_mean_of_the_draws():
    """The arm is the mean of every whole draw, the gripper the mean of the majority's, and an even vote goes to the medoid."""
    x = torch.randn(8, V.CHUNK, 32, generator=torch.Generator().manual_seed(0))
    x[:, :, 6] = torch.tensor([0.9, 0.8, 0.95, 0.99, 0.85, 0.1, 0.2, 0.0])[:, None]
    out, best, score = chooser("mean").pick(x, {})
    arm = [i for i in range(32) if i != 6]
    assert torch.equal(out[:, arm], x.mean(0)[:, arm]) and torch.allclose(out[:, 6], torch.tensor(0.898)) and best == int(score.argmax()) == chooser("medoid").pick(x, {})[1]
    x[2, 3, 1] = float("nan")
    whole = [0, 1, 3, 4, 5, 6, 7]
    assert torch.equal(chooser("mean").pick(x, {})[0][:, arm], x[whole].mean(0)[:, arm])
    two = x[[0, 5]]
    out, best, _ = chooser("mean", 2).pick(two, {})
    assert torch.equal(out[:, :6], two.mean(0)[:, :6]) and torch.equal(out[:, 6], two[best, :, 6])
    assert "mean" in TT.PICKS and TT.PICKS[:4] == ("medoid", "cluster", "coherent", "jepa")


def test_halved():
    a, b = torch.zeros(3, 7), torch.ones(3, 7)
    a[:, 6], b[:, 6] = torch.tensor([0.9, 0.9, 0.1]), torch.tensor([0.7, 0.1, 0.9])
    out = TT.halved(a, b, [6])
    assert (out[:, :6] == 0.5).all() and torch.allclose(out[:, 6], torch.tensor([0.8, 0.9, 0.1]))


# ---------- the server ----------
@fixture(scope="module")
def ckpts(tmp_path_factory):
    """{kind: (file, server flags)}: a run v2 for the WidowX, one with --jepa-look and --jepa-bidir for the SO-101 (targets relative to the state)."""
    smoke_data.make_root(T2.DATA)
    d, v2 = tmp_path_factory.mktemp("mirror"), dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2)
    so = dict(wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT, jepa_future=1, jepa_tokens=64, jepa_model=TJ.J.DEFAULT_MODEL, jepa_look=1, jepa_bidir=0.5, video=False,
              no_video=True, video_all=1, so100_relative=True, so100_scale=[58, 98.2, 94.1, 67.9, 61.5], so100_degrees=[1.1, 1.0, 0.968, 0.95, 1.6], so100_arm=dict(old=ARM, new=ARM),
              fast_settings=None)
    out = {}
    for k, m, a, flags in (("widowx", T2.wake(T2.build()), v2, {}), ("so101", T2.wake(TJ.build(awake=True)), v2 | so, SO101)):
        torch.save(dict(model=m.state_dict(), args=a, step=7), d / f"{k}.pt")
        out[k] = (d / f"{k}.pt", flags)
    return out


def policy(ckpts, kind="so101", **kw):
    file, flags = ckpts[kind]
    return T2._policy(file, **{**flags, **kw})


def made_up(p, k=0, **kw):
    rng = np.random.default_rng(k)
    pic = lambda *n: rng.integers(0, 256, (*n, V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
    s = np.array([5, -20, 30, 10, -5, 0, 40] if isinstance(p.norm, SS.RobotNorm) else [0.30, 0.02, 0.07, 0.05, -0.10, 0.20, 1.0], np.float32)
    return dict(image=pic(), state_raw=s, instruction="Put the carrot on the plate.", noise=rng.standard_normal((V.CHUNK, 7)).astype(np.float32), past_images=pic(5),
                past_valid=np.arange(5) >= 2, episode="e", step=0, **(dict(wrist_image=pic()) if p.wrist else {})) | kw


def same(x, y):
    return x.keys() == y.keys() and all(k == "seconds" or np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f") for k in x)


def spied(p, change=None):
    """Every sample, noise and answer of act_plan from here on. change(raw, chunks): other chunks."""
    seen = []

    def act_plan(vla, prompter, raw, s, **k):
        out = W.act_plan(vla, prompter, raw, s, **k)
        if change is not None:
            x = change(raw, out["chunks"])
            out = dict(out, chunks=x, actions=x[out["best"]])
        seen.append((raw, k["noise"], out, vla.v2.value))
        return out
    p.W = type("W", (), {"__getattr__": lambda _, k: act_plan if k == "act_plan" else getattr(W, k)})()
    return seen


def test_off_is_the_server_of_before(ckpts):
    """No flag and --tts-mirror 0: one call of the model and the same answer; /info names the option only when it is given."""
    for kind in ckpts:
        p, q = policy(ckpts, kind), policy(ckpts, kind, tts_mirror=0)
        n = spied(p), spied(q)
        for k in range(2):
            x, y = p.act_v2(**made_up(p, k)), q.act_v2(**made_up(q, k))
            assert same(x, y) and "mirrored" not in x
        assert len(n[0]) == len(n[1]) == 2 and "tts_mirror" not in p.info["v2"] and q.info["v2"]["tts_mirror"] is False
        assert SS.V2_FLAGS["tts_mirror"] is None


def test_the_mirrored_sample_is_trainings(ckpts):
    """The sample of the second call is what --so100-mirror makes of the first one, whichever draw turned it, and its answer is turned back by the same signs."""
    p = policy(ckpts)
    raw = p.raw_v2(**{k: v for k, v in made_up(p).items() if k not in ("noise", "episode", "step")})[0]
    raw["video_frames"] = raw["image"][None]               # as an --action-latent checkpoint has it
    train = SA.Mirror(SimpleNamespace(get=lambda i, draw: raw), 0.5, 3, None)
    turned = next(s for s in (train.get(0, d) for d in range(50)) if s is not raw)
    got = TT.mirrored(raw)
    assert got.keys() == turned.keys() and all(np.array_equal(got[k], turned[k]) for k in got if isinstance(got[k], np.ndarray))
    for k in ("image", "past_images", "wrist_image", "video_frames"):
        assert np.array_equal(got[k], np.flip(raw[k], -2)) and not np.array_equal(got[k], raw[k]), k
    assert np.array_equal(got["state"], raw["state"] * SIGNS) and got["instruction"] == raw["instruction"]
    x = torch.randn(3, V.CHUNK, 32)
    assert torch.equal(TT.turned_back(x)[..., :7], x[..., :7] * torch.from_numpy(SIGNS)) and torch.equal(TT.turned_back(TT.turned_back(x)), x)
    assert TT.mirrored(dict(raw, embodiment="so100")) is not None and TT.mirrored(dict(raw, embodiment="widowx")) is None and TT.mirrored(dict(raw, reason={})) is None
    assert all(TT.mirrored(dict(raw, instruction=t)) is None for t in SIDED)


@parametrize("flags", [dict(), dict(tts_n=3, tts_pick="mean"), dict(tts_n=3), dict(tts_n=5, tts_pick="cluster"), dict(tts_n=3, tts_pick="jepa"), dict(cfg_scale=1.5),
                       dict(tts_n=2, tts_pick="mean", cfg_scale=1.5)])
def test_served(ckpts, flags):
    """Two calls of the model, the second on the mirrored sample with noises of its own; each set of draws is picked alone, the second's pick turned back, and the
    chunk is their mean. The plain call is the server's without the flag, and the same request gets the same answer."""
    p, plain = policy(ckpts, tts_mirror=1, **flags), policy(ckpts, **flags)
    seen, picks, n = spied(p), [], flags.get("tts_n", 1)
    if n > 1:
        p.tts.pick = (lambda pick: lambda *a: (got := pick(*a), picks.append(got[0]))[0])(p.tts.pick)
    for k in range(2):
        seen.clear(), picks.clear()
        c = made_up(p, k)
        out, one = p.act_v2(**c), plain.act_v2(**c)
        (raw, z0, a, _), (turned, z1, b, value) = seen
        assert np.array_equal(turned["image"], raw["image"][:, ::-1]) and np.array_equal(turned["state"], raw["state"] * SIGNS) and value is None
        assert z0.shape == z1.shape == (n, V.CHUNK, 32) and not (z0 == z1).any() and abs(float((z0 * z1).mean())) < 0.15
        first, second = (x["chunks"].mean(0) for x in (a, b)) if flags.get("tts_pick") == "mean" else picks if n > 1 else (a["actions"], b["actions"])
        assert np.allclose(out["chunk_norm"][:, :6], (first[:, :6].numpy() + second[:, :6].numpy() * SIGNS[:6]) / 2, atol=1e-6)
        assert np.allclose(one["chunk_norm"][:, :6], first[:, :6].numpy(), atol=1e-6)
        assert out["mirrored"] and not np.array_equal(out["chunk_raw"], one["chunk_raw"]) and out["best"] == one["best"] and np.array_equal(out["scores"], one["scores"])
        assert same(out, p.act_v2(**c))
    assert p.info["v2"]["tts_mirror"] is True and p.calls == 4 and "action_velocity" not in vars(p.vla) and p.v2.value is not None


def test_a_mirrored_scene_gets_the_mirrored_motion(ckpts):
    """A made-up policy that favours one side: with --tts-mirror 1 the arm's answer to the mirrored scene is the mirrored answer, without it it is not."""
    look = lambda raw, x: torch.full_like(x, 0.3) + torch.linspace(0.1, 0.7, 32) * float(raw["image"][:, :128].mean() / 255) + float(raw["state"][0]) + 2 * float(raw["state"][4])
    c = made_up(policy(ckpts))
    c["image"][:, :128] //= 3                                          # a dark left half
    m = dict(c, image=c["image"][:, ::-1].copy(), past_images=c["past_images"][:, :, ::-1].copy(), wrist_image=c["wrist_image"][:, ::-1].copy(), state_raw=c["state_raw"] * SIGNS)
    for flags in (dict(), dict(tts_n=3, tts_pick="mean")):
        for on in (0, 1):
            p = policy(ckpts, tts_mirror=on, **flags)
            spied(p, look)
            x, y = p.act_v2(**c), p.act_v2(**m)
            apart = np.abs(x["chunk_raw"][:, :5] * SIGNS[:5] - y["chunk_raw"][:, :5]).max()
            assert apart < 1e-3 if on else apart > 1, (on, apart)


@parametrize("flags", [dict(), dict(tts_n=3, tts_pick="mean")])
def test_left_alone(ckpts, flags, capsys):
    """A text that names a side or a square, and a WidowX: one call of the model and the plain answer."""
    p, plain = policy(ckpts, tts_mirror=1, **flags), policy(ckpts, **flags)
    seen = spied(p)
    for t in SIDED:
        x, y = p.act_v2(**made_up(p, instruction=t)), plain.act_v2(**made_up(p, instruction=t))
        assert not x.pop("mirrored") and same(x, y)
    assert len(seen) == len(SIDED)
    capsys.readouterr()
    p, plain = policy(ckpts, "widowx", tts_mirror=1, **flags), policy(ckpts, "widowx", **flags)
    seen = spied(p)
    assert "does nothing for widowx" in capsys.readouterr().out and p.info["v2"]["tts_mirror"] is False
    assert same(p.act_v2(**made_up(p)), plain.act_v2(**made_up(p))) and len(seen) == 1


@parametrize("flags", [dict(), dict(tts_n=3, tts_pick="mean")])
def test_a_broken_mirrored_answer_is_not_sent(ckpts, flags):
    p, plain = policy(ckpts, tts_mirror=1, **flags), policy(ckpts, **flags)
    c, n = made_up(p), []
    spied(p, lambda raw, x: x if np.array_equal(raw["image"], c["image"]) else n.append(1) or x * float("nan"))
    x, y = p.act_v2(**c), plain.act_v2(**c)
    assert not x.pop("mirrored") and same(x, y) and len(n) == 1 and (p.calls, p.nonfinite_calls) == (1, 1)


def test_with_the_last_chunks_steps(ckpts):
    """--prefix-inpaint-steps: the mirrored flow is held on the mirrored steps, so the mean still begins with the last chunk's."""
    p = policy(ckpts, tts_mirror=1, tts_n=2, tts_pick="mean", prefix_inpaint_steps=3)
    c = made_up(p)
    tail = p.act_v2(**c)["chunk_raw"][2:]
    out = p.act_v2(**dict(c, step=2, prev_tail=tail))
    assert out["mirrored"] and out["inpainted"] == 3 and np.allclose(out["chunk_raw"][:3], tail[:3], atol=1e-3)


def test_compiled_flow(ckpts):
    kw = dict(tts_mirror=1, tts_n=2, tts_pick="mean")
    p, q = policy(ckpts, compile_flow=1, **kw), policy(ckpts, **kw)
    assert p.info["compile_flow"]["on"], p.info["compile_flow"]
    x, y = p.act_v2(**made_up(p)), q.act_v2(**made_up(q))
    assert x["mirrored"] and np.abs(x["chunk_raw"] - y["chunk_raw"]).max() < 1e-2 and p.flow.plain_steps == 0 < p.flow.compiled_steps


def test_profile_latency(ckpts):
    """--profile-latency: the second call's language model counts as lm_ms, not as the value expert's."""
    p = policy(ckpts, tts_mirror=1, tts_n=2, tts_pick="mean", profile_latency=1)
    assert p.act_v2(**made_up(p))["mirrored"] and p.last_ms["lm_ms"] > 0 and p.last_ms["value_ms"] == 0


def test_info_over_http(ckpts):
    p = policy(ckpts, tts_mirror=1, tts_n=2, tts_pick="mean")
    server = SS.Server(("localhost", 0), SS.make_handler(p))
    loop = threading.Thread(target=server.serve_forever, daemon=True)
    loop.start()
    try:
        url = f"http://localhost:{server.server_port}"
        v2 = json.load(urllib.request.urlopen(f"{url}/info", timeout=60))["v2"]
        assert (v2["tts_mirror"], v2["tts_n"], v2["tts_pick"]) == (True, 2, "mean")
        body = SS.npz_bytes({k: np.asarray(v) for k, v in made_up(p).items() if k != "state_raw"} | dict(state=made_up(p)["state_raw"]))
        out = np.load(io.BytesIO(urllib.request.urlopen(urllib.request.Request(f"{url}/act", body), timeout=120).read()))
        assert out["mirrored"] and np.isfinite(out["chunk_raw"]).all()
    finally:
        server.shutdown()
        loop.join()
        server.server_close()


@parametrize("flags, why", [(dict(best_of=3), "--best-of"), (dict(reasoning="on"), "--reasoning off"), (dict(tts_n=3, tts_pick="coherent"), "coherent")])
def test_refused(ckpts, flags, why):
    with pytest.raises(SystemExit, match=why):
        policy(ckpts, tts_mirror=1, **flags)


# ---------- tools/join_fsdp_shards.py ----------
def worker(src, dst):
    """One of WORLD processes: the one-GPU checkpoint src onto FSDP2's shards, by train.py's own parts, and those written as train.py writes them."""
    from torch.distributed.tensor import distribute_tensor
    dist = MG.Dist().start("cpu", 10)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    a, rs = ck["args"], MG.SEED_STEP * dist.rank
    vla = V.build_from_args(a, stage="2b", empty=True)
    teacher = V.EmaTeacher(vla) if "ema" in ck else None
    v2t = W.Trainer(vla, W.settings_from_args(a), seed=a["seed"] + rs, gather=dist.gather)
    shards = MG.Shards(vla, teacher, v2t.ema, dist, "fp32")
    for m, d in ((vla, ck["model"]), (teacher, ck.get("ema")), (v2t.ema, ck["v2"]["ema"])):
        if m is not None:
            shards.load_full(m, d)
    mine = lambda t, p: distribute_tensor(t, p.device_mesh, p.placements, src_data_rank=None) if MG.is_sharded(p) and t.dim() else t.clone()
    groups, table = T.groups_of(vla)
    decay = T.decay_ids(vla) if a["weight_decay"] else set()
    whole = [p for g in MG.optimizer_groups(groups, decay, a["weight_decay"]) for p in g["params"]]
    was = {id(p): (ck["opt"]["state"].get(i), g) for p, (i, g) in zip(whole, [(i, g) for g in ck["opt"]["param_groups"] for i in g["params"]], strict=True)}
    opt = MG.optimizer(groups, decay, a["weight_decay"])
    if a["freeze_backbone_at"]:
        T.split_optimizer(opt, T.expert_ids(vla))
    for g in opt.param_groups:
        g.update({k: v for k, v in was[id(g["params"][0])][1].items() if k != "params"})
        for p in g["params"]:
            if was[id(p)][0] is not None:
                opt.state[p] = {k: mine(v, p) for k, v in was[id(p)][0].items()}
    params = dict(vla.named_parameters())
    ema = dict(ck["eval_ema"], shadow={n: V.local(mine(t, params[n])).clone() for n, t in ck["eval_ema"]["shadow"].items()})
    v2t.load_state_dict(dict(ck["v2"], ema=None))
    stream = lambda state: state if dist.main else torch.Generator().manual_seed(rs).get_state()
    st = dict(step=ck["step"], model=MG.local_state(vla, skip=() if dist.main else MG.table_keys(vla)), opt=MG.local_tree(opt.state_dict()), gen=stream(ck["gen"]),
              torch_rng=stream(ck["torch_rng"]), v2=dict(MG.local_tree(v2t.state_dict()), qgen=stream(ck["v2"]["qgen"])), eval_ema=ema)
    if "vgen" in ck:
        st["vgen"] = stream(ck["vgen"])
    if teacher is not None:
        st["ema"] = MG.local_state(teacher)
    MG.save(Path(dst), dist, st, {k: ck[k] for k in ("step", "args", "params", "starts_from", "saved")})
    dist.close()


def torchrun(n, *cmd):
    p = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "localhost", f"--nproc_per_node={n}", *map(str, cmd)], cwd=REPO,
                       env={**T2.ENV, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-6000:]
    return p.stdout


@fixture(scope="module")
def go(tmp_path_factory):
    """go(name, *flags, procs=1): train.py --smoke; the run's folder and what it printed."""
    smoke_data.make_root(T2.DATA)
    d = tmp_path_factory.mktemp("join")

    def run(name, *flags, procs=1):
        cmd = [HERE / "train.py", "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--run-id", name, "--gpus", procs, "--out", d / name, "--page-out", d / "page",
               "--data-root", T2.DATA, "--steps", "6", "--val-every", "0", "--quality-start", "2", "--text-ratio", "0.25", "--freeze-steps", "0", "--vision-freeze-steps", "0", "--batch", "8", "--text-batch", "8", *flags]
        if procs > 1:
            return d / name, torchrun(procs, *cmd)
        p = subprocess.run([sys.executable, *map(str, cmd)], cwd=REPO, env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-6000:]
        return d / name, p.stdout
    return run


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


KINDS = dict(video=(), decay=("--weight-decay", "0.01", "--freeze-backbone-at", "4", "--backbone-cool-steps", "2"), jepa=(*TJ.JEPA, "--wrist", "1"))


@fixture(scope="module", params=list(KINDS))
def cut(request, go):
    """(a one-GPU run stopped at step 3, its latest.pt cut for four GPUs by FSDP2)."""
    out, _ = go(f"one-{request.param}", *KINDS[request.param], "--stop-at", "3")
    folder = out / "four" / "ckpt" / "sharded"
    torchrun(WORLD, Path(__file__).resolve(), "--worker", out / "ckpt" / "latest.pt", folder)
    return request.param, out / "ckpt" / "latest.pt", folder


def test_round_trip(cut, tmp_path, capsys):
    """One GPU -> four -> one: every weight, average, slow copy, teacher, moment, step count, group setting, random stream and argument, bit for bit, in the same order."""
    kind, src, folder = cut
    ranks = [load(folder / f"rank{r:03d}.pt") for r in range(WORLD)]
    big = "expert.layers.0.mlp.0.weight" if "expert.layers.0.mlp.0.weight" in ranks[0]["model"] else next(n for n in ranks[0]["model"] if n.startswith("expert.") and ranks[0]["model"][n].dim() == 2)
    one = load(src)
    assert len(ranks[0]["model"][big]) < len(one["model"][big]) and len(ranks[1]["model"]) < len(ranks[0]["model"])          # they are cut
    assert ranks[0]["opt"]["param_groups"] != one["opt"]["param_groups"] and not torch.equal(ranks[1]["gen"], one["gen"])
    JS.main(["--sharded", str(folder), "--out", str(tmp_path / "ckpt" / "latest.pt"), "--expect-step", "3"])
    said = json.loads(capsys.readouterr().out.split("JOINED ")[1])
    got = load(tmp_path / "ckpt" / "latest.pt")
    assert got.keys() == one.keys() and TJ.differs(one, got) == [] and got["args"] == one["args"] and got["saved"] == one["saved"]
    assert list(got["model"]) == list(one["model"]) and got["opt"]["param_groups"] == one["opt"]["param_groups"] and list(got["opt"]["state"]) == sorted(one["opt"]["state"])
    assert got["v2"]["ema"] and got["opt"]["state"] and got["eval_ema"]["shadow"] and any(float(s["exp_avg"].abs().max()) > 0 for s in got["opt"]["state"].values())
    assert all(a.dtype == b.dtype for k in ("exp_avg", "exp_avg_sq", "step") for a, b in ((got["opt"]["state"][i][k], s[k]) for i, s in one["opt"]["state"].items()))
    head = got["model"]["lm.hf.lm_head.weight"]
    assert head.data_ptr() == got["model"][JS.TABLE].data_ptr() and abs((tmp_path / "ckpt" / "latest.pt").stat().st_size / src.stat().st_size - 1) < 0.02
    assert ("ema" in got, "vgen" in got) == ((kind != "jepa"),) * 2 and {g["name"] for g in got["opt"]["param_groups"]} == {"new", "lm", "vision"} | ({"new_backbone"} if kind == "decay" else set())
    n = 1 + sum(k not in (JS.TABLE, "lm.hf.lm_head.weight") for k in one["model"]) + len(one["eval_ema"]["shadow"]) + len(one["v2"]["ema"]) + len(one.get("ema", ())) + 3 * len(one["opt"]["state"])
    assert said["tensors"] == said["read_back"] == n and (said["step"], said["gpus"]) == (3, 4) and json.loads((tmp_path / "ckpt" / "step.json").read_text()) == dict(step=3)


def test_ema_only(cut, tmp_path):
    """The file has the average in both places and nothing of the optimiser, and the server gives the same chunk from it, with --ema and without, as from latest.pt with --ema."""
    _, src, folder = cut
    path, one = tmp_path / "ema.pt", load(src)
    JS.main(["--sharded", str(folder), "--out", str(path), "--ema-only"])
    got, shadow = load(path), one["eval_ema"]["shadow"]
    assert set(got) == {"model", "ema", "ema_info", "step", "args", "params", "starts_from", "saved", "note"} and got["step"] == 3 and got["ema_info"] == {k: one["eval_ema"][k] for k in ("decay", "every", "updates")}
    assert TJ.differs(dict(shadow), got["ema"]) == [] and TJ.differs({n: shadow.get(n, t) for n, t in one["model"].items()}, got["model"]) == []
    held = sum(t.numel() * t.element_size() for n, t in got["model"].items() if n != "lm.hf.lm_head.weight")
    assert abs(path.stat().st_size / held - 1) < 0.1 and path.stat().st_size < src.stat().st_size          # every tensor is in the file once
    assert any(not torch.equal(t, one["model"][n]) for n, t in shadow.items())
    a, b, c, raw = (T2._policy(f, ema=e) for f, e in ((src, True), (path, True), (path, False), (src, False)))
    x, y, z, r = (p.act_v2(**made_up(p)) for p in (a, b, c, raw))
    assert same(x, y) and same(x, z) and not same(x, r) and b.info["weights"].startswith("EMA")
    with pytest.raises(SystemExit, match="exists already"):
        JS.main(["--sharded", str(folder), "--out", str(path), "--ema-only"])


def test_a_four_gpu_run_goes_on_on_one(go, tmp_path):
    """A real run on four processes. What it gathered itself into final.pt is what the tool joins; and its checkpoint of step 3, joined, goes on on one process: the
    losses of the next step that draw no noise are those of the four."""
    four, _ = go("four", "--ckpt-at", "3", "--keep-ckpts", "2", procs=WORLD)
    final = load(four / "final.pt")
    whole, _ = JS.join(four / "ckpt" / "sharded")
    assert final["step"] == whole["step"] == 6 and TJ.differs(final["model"], whole["model"]) == [] and TJ.differs(final["ema"], whole["eval_ema"]["shadow"]) == []
    small, _ = JS.join(four / "ckpt" / "sharded", ema_only=True)
    assert TJ.differs(final["ema"], small["ema"]) == [] and final["ema_info"] == small["ema_info"]
    d = four.parent
    JS.main(["--sharded", str(four / "ckpt" / "sharded-step0000003"), "--out", str(d / "back" / "ckpt" / "latest.pt")])
    _, said = go("back")
    assert "resumed from step 3" in said
    rows = lambda n: {r["step"]: r["loss"] for r in map(json.loads, open(d / "page" / "runs" / n / "metrics.jsonl")) if "loss" in r}
    a, b = rows("four"), rows("back")
    assert sorted(b) == [4, 5, 6] and load(d / "back" / "ckpt" / "latest.pt")["step"] == 6
    alike = [k for k in ("fast", "vit", "reason", "value", "text") if k in a[4]]
    assert len(alike) >= 3 and all(abs(a[4][k] - b[4][k]) <= 5e-4 * max(1, abs(a[4][k])) for k in alike), (a[4], b[4])


def broken(folder, to, change, rank=1):
    """A copy of the shards with one GPU's file (or meta.pt) changed."""
    to.mkdir()
    for f in folder.iterdir():
        os.symlink(f, to / f.name)
    name = "meta.pt" if rank is None else f"rank{rank:03d}.pt"
    st = load(folder / name)
    change(st)
    (to / name).unlink()
    torch.save(st, to / name)
    return to


def moment(st, k="exp_avg"):
    return next(s[k] for s in st["opt"]["state"].values() if s[k].numel())


def shorter(st):
    n = next(n for n, t in st["model"].items() if n.startswith("expert.") and t.dim() == 2 and len(t))
    st["model"][n] = st["model"][n][:-1].clone()


BROKEN = {
    "step": (lambda st: st.update(step=1), 1, "different steps"),
    "meta": (lambda st: st.update(step=1), None, "different steps"),
    "world": (lambda st: st.update(world=5), None, "a run on 5 GPUs"),
    "nan weight": (lambda st: next(t for n, t in st["model"].items() if n.startswith("expert.") and t.numel()).view(-1)[:1].fill_(float("nan")), 1, "not every number is finite"),
    "inf moment": (lambda st: moment(st).view(-1)[:1].fill_(float("inf")), 1, "finite|not the same"),
    "gone": (lambda st: st["model"].pop(next(n for n in st["model"] if n.startswith("expert."))), 1, "other names"),
    "extra": (lambda st: st["model"].update(x=torch.zeros(1)), 1, "GPU 0 lacks"),
    "shape": (shorter, 1, "not cut as FSDP2|the model has"),
    "average": (lambda st: st["eval_ema"]["shadow"].popitem(), 1, "other names"),
    "whole part": (lambda st: next(t for n, t in st["model"].items() if n.startswith("projector.")).view(-1)[:1].add_(1), 1, "not the same on all"),
    "adam step": (lambda st: moment(st, "step").add_(1), 1, "not the same on all"),
    "groups": (lambda st: st["opt"]["param_groups"][0].update(name="other"), 1, "other groups"),
    "part": (lambda st: st.update(new=1), 1, "does not know"),
    "dtype": (lambda st: st["model"].update({n: t.half() for n, t in st["model"].items() if n.startswith("expert.")}), 1, "other dtypes"),
}


def test_refusals(go, tmp_path):
    """Whatever is wrong with the shards, the tool says so and leaves no file."""
    out, _ = go("one-refused", "--stop-at", "2")
    folder = tmp_path / "ckpt" / "sharded"
    torchrun(WORLD, Path(__file__).resolve(), "--worker", out / "ckpt" / "latest.pt", folder)
    for k, (name, (change, rank, why)) in enumerate({**BROKEN, "none": (None, 1, "not 9")}.items()):
        at = folder if change is None else broken(folder, tmp_path / f"b{k}", change, rank)
        with pytest.raises(SystemExit) as e:
            JS.main(["--sharded", str(at), "--out", str(tmp_path / "out" / "latest.pt"), *(["--expect-step", "9"] if change is None else [])])
            pytest.fail(name)
        assert re.search(why, str(e.value)), (name, e.value)
        assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir()), name
    (tmp_path / "b0" / "rank003.pt").unlink()
    for args, why in ((["--sharded", str(tmp_path / "b0"), "--out", str(tmp_path / "x.pt")], "a run on 4 GPUs"), (["--sharded", str(tmp_path), "--out", str(tmp_path / "x.pt")], "no .*meta.pt"),
                      (["--sharded", str(folder), "--out", str(folder / "x.pt")], "no reader looks")):
        with pytest.raises(SystemExit, match=why):
            JS.main(args)


def test_a_bad_write_is_noticed(cut, tmp_path, monkeypatch):
    """The written file is compared with the pieces: one number that differs on the disk, and there is no file under --out."""
    _, _, folder = cut
    plain = torch.save

    def save(ck, h):
        ck = dict(ck, model={n: t.clone() for n, t in ck["model"].items()})
        next(t for n, t in ck["model"].items() if n.startswith("expert.")).view(-1)[0] += 1
        plain(ck, h)
    monkeypatch.setattr(torch, "save", save)
    with pytest.raises(SystemExit, match="is not what the GPUs held"):
        JS.main(["--sharded", str(folder), "--out", str(tmp_path / "x.pt")])
    assert not list(tmp_path.iterdir())


def test_the_mix_cache_keeps_its_name():
    """None of the files changed here names the mix cache."""
    import mix_cache as MC
    named = {p.resolve() for pat in MC.CODE for p in (REPO / "stages").glob(pat)}
    mine = [HERE / n for n in ("sim_server.py", "sim_client.py", "test_time.py", "test_test_time.py")] + [Path(JS.__file__), Path(__file__)]
    assert len(named) > 50 and not named & {p.resolve() for p in mine}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:4])
        sys.exit()
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
