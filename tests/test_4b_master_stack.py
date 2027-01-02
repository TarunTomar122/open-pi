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
"""The options of 30 December together, as the 4B's launch has them: --jepa-human-weight, --jepa-sample-cap, V-JEPA 2.1, --jepa-compile, --jepa-lm-fast, --jepa-prefetch,
--fast-experts 2 and the SO-100's draws. Each has tests of its own; here is what one does to another. Small random models and made-up data on the CPU.

  uv run tests/test_4b_master_stack.py

"Before" is the code of $OPI_4B_REF (default REF), the last one without any of them. With $OPI_4B_KIT, the folder of the scripts that start the run on a rented box, the command
that they build is compared with COMMAND below.
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent), str(REPO / "stages" / "06-v2-data")]
import fast_lm as FL  # noqa: E402
import jepa_future as J  # noqa: E402
import smoke_data  # noqa: E402
import test_h100_speed as TS  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_human_weight as TH  # noqa: E402
import test_v2 as T2  # noqa: E402
import test_vjepa21_and_stream as TN  # noqa: E402
import train as T  # noqa: E402
from batches import DeviceFeed  # noqa: E402
from test_h100_speed import clean, trained, wrapped  # noqa: E402, F401
from test_jepa_future import collate, differs, enc, runs, without  # noqa: E402, F401
from test_jepa_v2_upgrades import build, raws  # noqa: E402, F401

fixture, parametrize, skipif = pytest.fixture, pytest.mark.parametrize, pytest.mark.skipif
REF = os.environ.get("OPI_4B_REF", "abfbab7")
TEACHERS = {"vjepa21": ("--jepa-model", TN.NEW, "--jepa-side", "256"), "vjepa20-l12": ("--jepa-target-layer", "12")}
WHAT = ("--jepa-human-weight", "1", "--jepa-sample-cap", "4", "--so100-mirror", "0.5", "--so100-cam-drop", "0.2", "--so100-owner-power", "0.5")      # changes what the run learns from
FASTER = ("--jepa-lm-fast", "1", "--jepa-prefetch", "1", "--fast-experts", "2")                                                                    # and this does not
RUN = ("--steps", "4", "--val-every", "0", "--quality-start", "9", "--source-losses", "2", "--wrist", "1", "--flow-draws", "4", "--two-backward", "1", "--device-prefetch", "1",
       "--varlen-lm", "1", "--jepa-joint", "0.5", "--jepa-lm-queries", "0.1", "--jepa-lm-warmup", "2", "--jepa-lm-layer", "2", *TJ.JEPA)


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before-4b"), "the last commit without the options of 30 December in OPI_4B_REF")


def everything(ck):
    """A checkpoint without its arguments and its clock."""
    return {k: v for k, v in ck.items() if k not in ("args", "secs")}


# ---------- 1. off ----------
@parametrize("kind", ["wan", "jepa"])
def test_off_is_before(wrapped, before, monkeypatch, kind):  # noqa: F811
    """All of them off, on a mix with human video and the SO-100: every weight, average, optimiser state, random stream and log line of the code before them, with the Wan
    video part and with --jepa-future and its parts. A checkpoint of that code goes on here to the same end, and nothing has to be allowed for it but the mirror's new rule (no text
    here names a square or is in another language)."""
    monkeypatch.setenv("OPI_T_REFERENCE", "1")          # --varlen-lm on the CPU
    go = TH.humans(wrapped)
    flags = (*RUN, "--val-every", "2", "--so100-mirror", "0.5") if kind == "jepa" else (
        "--steps", "4", "--val-every", "2", "--quality-start", "9", "--source-losses", "2", "--wrist", "1", "--flow-draws", "4", "--two-backward", "1", "--text-ratio", "0.25")
    _, was, old = go(f"was-{kind}", *flags, old=before)
    _, now, new = go(f"now-{kind}", *flags)
    assert differs(everything(old), everything(new)) == [] and TH.old_log(was) == TH.old_log(now) and len(was) > 4
    more = {k: new["args"][k] for k in set(new["args"]) - set(old["args"])}
    assert more == dict(jepa_human_weight=None, jepa_sample_cap=0, jepa_global_denom=0, jepa_side=0, jepa_compile=0, jepa_async_stream=0, jepa_lm_fast=0, jepa_prefetch=0, lm_checkpoint_keep=0,
                        keep_gathered=0, so100_cam_drop=0, so100_owner_power=1, mix_shares="", drop_dirty_captions=0, lm_nograd_split=0, flash_attn_impl="", drop_libero_grounding=0, diag_breakdown=0,
                        fuse_text_lm=0, async_opt_sync=0,
                        offline_recap_frac=0, offline_recap_drop=0.3, offline_recap_min_eps=5, grasp_event_weight=0, grasp_event_horizon=3,
                        **(dict(so100_mirror_rule=3) if kind == "jepa" else {}))
    assert not set(old["args"]) - set(new["args"]) and new["args"]["fast_experts"] == 0
    go(f"half-{kind}", *flags, "--stop-at", "2", old=before)
    _, _, on = go(f"on-{kind}", *flags, *(("--allow-resume-changes",) if kind == "jepa" else ()), copy=f"half-{kind}")
    assert all(differs(old[k], on[k]) == [] for k in ("model", "opt", "eval_ema"))


def test_the_mix_cache_keeps_its_name(before):
    """Not one of the files that name it differs, and the launch's options do not change it either."""
    import mix_cache as MC
    old, new = MC.plain_hashes(before.parent), MC.code_hashes()          # an edited file counts as before where mix_cache_same.json vouches for it
    assert old == new and len(new) > 100
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)

    def name(root, *flags):
        p = subprocess.run([sys.executable, "-c", TJ.NAME, str(root), str(root.parent / "06-v2-data"), str(T2.DATA), "--v2-data", "v2_frames:source", "--no-video", "--jepa-future", "1",
                            "--jepa-lm-queries", "0.1", "--wrist", "1", "--varlen-lm", "1", "--device-prefetch", "1", *flags], env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    assert name(before) == name(HERE) == name(HERE, *TEACHERS["vjepa21"], *WHAT, *FASTER, "--jepa-compile", "1", "--mix-shares", "bc_z=0", "--drop-dirty-captions", "1")


# ---------- 2. the losses: human weight, cap and the queries in one list ----------
SOURCES = ["bridge", "human1m_real", "droid", "epic_kitchens", "so100_v1", "holoassist", "fractal", "egodex"]
HIDE = torch.tensor([True, False] * 4)
NONE = (2, 3)                            # a robot sample and one of human video without a target


def batch(raws, enc, weight=1.0, cap=4.0, stream=None):
    """Eight samples of four robots and four of human video, two of them without a target. One of each kind changes thirty times as much as it did (the cap cuts it)."""
    b = collate([*raws, *raws[::-1]])
    b["has_video"] = b["has_video"].clone()
    b["has_video"][list(NONE)] = False
    b["source"], b["lengths"] = SOURCES, b["attn"].sum(1).tolist()
    big = torch.ones(8, 1, 1, 1)
    big[4], big[5] = 30.0, 30.0
    b = J.with_targets(b, enc, joint=True)
    b["jepa_delta"] = b["jepa_delta"] * big
    if weight is not None:
        b.update(jepa_human=J.human_rows(b), jepa_human_weight=weight)
    if cap:
        b.update(jepa_cap=cap, jepa_cap_human=J.human_rows(b))
    if stream is not None:               # the targets as --jepa-async-stream has them: not there until somebody waits
        b.update({k: stream(b[k]) for k in ("jepa_delta", "jepa_both", "jepa_now")})
    return b


def step(m, b, fast, share=0.5):
    """test_h100_speed.step with eight samples, whose rows are kept for --source-losses: (the terms, the gradients, the request, the sums by sample)."""
    import v2 as W
    m.zero_grad(set_to_none=True)
    _, img = W.image_tokens(m, b, True)
    c = dict(b, rows={}, jepa_lm=m.jepa_lm.ask(b, m.n_image, HIDE, True, (b, HIDE) if fast else None))
    h, _ = W.policy_lm(m, c, W.lm_inputs(m, c, img, torch.zeros(len(b["ids"]))))
    words, o = W.word_terms(m, c, h), J.lm_terms(c, share)
    (words["fast_sum"] + words["reason_sum"] + 3 * o["jepa_lm_sum"] / J.count([b], J.lm_ok, b.get("jepa_human_weight"))).backward()
    return {k: float(v.detach()) for k, v in o.items()}, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}, c["jepa_lm"], c["rows"]


def near(a, b, tol):
    return a.keys() == b.keys() and all(abs(a[k] - b[k]) <= tol * max(1.0, abs(b[k])) for k in b)


@parametrize("weight,cap", [(1.0, 4.0), (0.5, 1.0), (1.0, 0.0), (None, 4.0), (None, 0.0)])
def test_lm_fast_is_the_same_loss(raws, enc, weight, cap):
    """--jepa-lm-fast 1 leaves the samples without a target out, and --jepa-human-weight and --jepa-sample-cap go by the sample: the loss, every number for the log, the sums by
    source and the gradient of every weight are those of --jepa-lm-fast 0, up to rounding, with both, with either and with none."""
    FL.VARLEN[:] = ["reference"]
    b = batch(raws, enc, weight, cap)
    (want, g, _, rows), (got, h, asked, same) = step(build(), b, False), step(build(), b, True)
    assert asked.which.tolist() == [i for i in range(8) if i not in NONE]
    assert near(got, want, 2e-5), {k: (got[k], want[k]) for k in want if abs(got[k] - want[k]) > 2e-5 * max(1, abs(want[k]))}
    assert TS.close(h, g) < 2e-5 and rows.keys() == same.keys() and all(torch.allclose(same[k], rows[k], rtol=1e-4) for k in rows)
    other = step(build(), batch(raws, enc, None if weight else 1.0, cap), False)[0], step(build(), batch(raws, enc, weight, 0.0 if cap else 4.0), False)[0]
    assert all(abs(x["jepa_lm_sum"] / J.count([b], J.lm_ok, w) - want["jepa_lm_sum"] / J.count([b], J.lm_ok, weight)) > 1e-3 for x, w in zip(other, (None if weight else 1.0, weight))), (want, other)


def test_the_terms_alone(raws, enc, monkeypatch):
    """The same states behind the LM, once for all samples and once for those with a target: the terms agree to float32's last digits. Without the marks of the cap's groups among
    what is taken (jepa_future.OF_SAMPLES) this stops; with targets that another stream is still making it waits for them."""
    FL.VARLEN[:] = ["reference"]
    b, m = batch(raws, enc), build()
    states = torch.randn(8, 64, m.jepa_lm.query.shape[-1], generator=TJ.gen(5))

    def terms(fast, b=b):
        ask = m.jepa_lm.ask(b, m.n_image, HIDE, True, (b, HIDE) if fast else None)
        ask.take = lambda: states.index_select(0, ask.at) if fast else states
        with torch.no_grad():
            return {k: float(v) for k, v in J.lm_terms(dict(b, jepa_lm=ask), 0.5).items()}
    want = terms(False)
    assert near(terms(True), want, 1e-6) and want["jepa_lm_n"] == want["jepa_lm_frames"] > 4
    size = b["jepa_delta"].pow(2).sum(-1) * J.lm_ok(b)[..., None]
    k = J.sample_cap(b, J.lm_ok(b), size, 64 * J.TINY_DIM)
    assert (k < 1).any(1).tolist() == [i in (4, 5) for i in range(8)]                             # one robot and one head: each is held against its own kind
    late = batch(raws, enc, stream=TN.Late)
    assert terms(True, late) == terms(True) and terms(False, batch(raws, enc, stream=TN.Late)) == want
    for gone in ("jepa_cap_human", "jepa_human"):
        monkeypatch.setattr(J, "OF_SAMPLES", tuple(x for x in J.OF_SAMPLES if x != gone))
        with pytest.raises(RuntimeError, match="size of tensor"):
            terms(True)
        monkeypatch.undo()


@parametrize("procs", [1, 2])
def test_the_launchs_step(wrapped, monkeypatch, procs):  # noqa: F811
    """train.py with the launch's options, all at once, on one process and on two: with --jepa-lm-fast, --jepa-prefetch and --fast-experts 2 it is the run without these three, in
    the losses, in every weight and in what it logs by source, while the cap cuts and human video has its own ratio."""
    monkeypatch.setenv("OPI_T_REFERENCE", "1")
    go = TH.humans(wrapped)
    flags = (*RUN, *TEACHERS["vjepa21"], *WHAT, "--jepa-sample-cap", "1", "--batch", "16", "--micro-batch", "8", *(("--keep-gathered", "1") if procs == 2 else ()))      # 4 x the median is rare in so small a batch
    out, slow, a = go(f"slow-{procs}", *flags, procs=procs)
    said, fast, b = go(f"fast-{procs}", *flags, *FASTER, procs=procs)
    assert "in one list with the tokens" in said and "in one list" not in out and "and encodes their video targets" in said and "value experts" in said and "WARNING --jepa" not in said
    assert "V-JEPA 2.1, pictures of 256" in said and "owners (--so100-owner-power 0.5): so100_v1" in said and a["args"]["jepa_sample_cap"] == 1 and b["args"]["jepa_lm_fast"] == 1
    x, y = ([r for r in z if "jepa_lm_loss" in r and "loss" in r] for z in (slow, fast))
    names = [k for k in x[0] if k.startswith("jepa_")]
    assert len(x) == len(y) == 4 and {"jepa_fvu", "jepa_joint_loss", "jepa_lm_fvu", "jepa_capped"} <= set(names)
    for p, q in zip(x, y):
        assert all(abs(p[k] - q[k]) < 2e-4 for k in p if k.startswith("jepa_") and isinstance(p[k], float)) and all(abs(p["loss"][k] - q["loss"][k]) < 2e-4 for k in p["loss"]), (p, q)
    assert any(r["jepa_capped"] > 0 for r in x) and trained(a, b) < 2e-5
    groups = [r["jepa_groups"] for r in fast if "jepa_groups" in r]
    assert len(groups) == 2 and any(set(g) == {"robots", "human"} for g in groups)
    assert not torch.equal(a["model"]["jepa.head.2.weight"], torch.zeros_like(a["model"]["jepa.head.2.weight"]))


# ---------- 3. both encoders a step ahead ----------
@parametrize("teacher", TEACHERS)
def test_encoder_a_step_ahead(runs, teacher):  # noqa: F811
    """--jepa-prefetch 1 with V-JEPA 2.1 at 256 pixels and with V-JEPA 2's layer 12, both with the joint target and the LM's queries: the run without it bit for bit. With
    --jepa-compile 1 too, where the feed's thread runs what the main thread compiled; and --jepa-async-stream 1 beside it changes nothing."""
    go = TH.humans(runs)
    flags, out = (*RUN, "--val-every", "2", *TEACHERS[teacher], "--jepa-human-weight", "1", "--jepa-sample-cap", "4"), {}
    for name, more in dict(plain=(), ahead=("--jepa-prefetch", "1", "--jepa-async-stream", "1"), compiled=("--jepa-compile", "1"), both=("--jepa-compile", "1", "--jepa-prefetch", "1")).items():
        out[name] = go(f"{teacher}-{name}", *flags, *more)
    for x, y in (("plain", "ahead"), ("compiled", "both")):
        (_, rows, a), (said, same, b) = out[x], out[y]
        assert differs(everything(a), everything(b)) == [] and [without(r) for r in rows] == [without(r) for r in same] and "and encodes their video targets" in said
    assert all(", compiled" in out[k][0] and "the plain encoder runs" not in out[k][0] for k in ("compiled", "both")) and "CUDA stream" not in out["ahead"][0]
    assert ("V-JEPA 2.1, pictures of 256" if teacher == "vjepa21" else "layer 12 of 24") in out["both"][0]
    assert max(float((out["plain"][2]["model"][k].float() - v.float()).abs().max()) for k, v in out["both"][2]["model"].items()) < 1e-3          # compiled code rounds elsewhere
    log = [r for r in out["both"][1] if "jepa_fvu" in r and "loss" in r]
    assert len(log) == 4 and all({"jepa_joint_loss", "jepa_lm_fvu", "jepa_capped"} <= r.keys() for r in log)


@parametrize("teacher", TEACHERS)
def test_compiled_encoder_in_another_thread(raws, teacher):
    """The feed's thread calls the encoder that the main thread compiled at the start, while the main thread compiles other functions, as a run's first steps do: the same
    targets bit for bit, no new graph of the encoder, and it does not give up."""
    from torch._dynamo.backends.registry import lookup_backend
    from torch._dynamo.convert_frame import compile_lock
    from torch._dynamo.utils import counters
    others = []
    compiler = lambda graph, xs: others.append(1) or lookup_backend("inductor")(graph, xs)          # PyTorch's own, counted
    flags = T.parse_args([*COMMAND.format(root="/r", gpus=8).split(), *TEACHERS[teacher], "--jepa-compile", "1"])
    e = J.JepaEncoder(flags.jepa_model, 64, "cpu", tiny=True, chunk=160, layer=flags.jepa_target_layer, side=flags.jepa_side, compiled=bool(flags.jepa_compile))
    b, stats = collate(raws), counters["stats"]
    want, made = J.with_targets(b, e, joint=True), stats["unique_graphs"]
    assert e.fast is not None
    fast, held = e.fast, []

    def watched(**x):                   # under the compiler's lock (jepa_future.compiling), or a compiler at work beside it now and then has it compiled once more
        held.append(compile_lock._is_owned())
        return fast(**x)
    e.fast = watched
    feed = DeviceFeed("cpu")
    try:
        feed.line("robot", lambda: [b], finish=lambda b: J.with_targets(b, e, joint=True))
        for i in range(6):
            _, (got,) = feed.next("robot")                                    # and the thread begins the next one
            exec(f"def other(x):\n    return (x @ x.T * {i + 2}).softmax(-1).sum()", at := {})          # a function of its own each time, or the first one's code would serve
            torch.compile(at["other"], backend=compiler)(torch.randn(16 + i, 16))
            assert all(torch.equal(got[k], want[k]) for k in ("jepa_delta", "jepa_both", "jepa_now", "jepa_ok"))
    finally:
        feed.close()
    assert e.fast is watched and "compiled" in e.describe() and len(held) >= 6 and all(held) and len(others) >= 6 and stats["unique_graphs"] == made + len(others)


# ---------- 4. the launch command ----------
COMMAND = """--stage 2b --recipe v2 --lm qwen3-4b --gpus {gpus} --batch 256 --micro-batch 32 --steps 750000 --run-id v2-jepa-4b-1 --init {root}/runs/s2a-qwen3-4b-1/final.pt
--data-root {root}/opi-data --v2-data v2_frames:source --wrist 1 --allow-stitched-wrists --fast-dir {root}/opi-data/derived/fast/v2-scale10-v1024-split-clip2-sym-n4
--reasoning-parquet {root}/opi-data/derived/reason/label-off/reasoning.parquet --eval-ema-device model --val-every 5000 --ckpt-every-min 60 --keep-ckpts 2 --source-losses 50
--log-every 25 --text-weight 0.4 --text-every 4 --flow-draws 4 --tau-strata 1 --reason-denom 390 --device-prefetch 1 --val-at-start 0 --varlen-lm 1 --two-backward 1
--fuse-vision 1 --async-save 1 --parallel-val 1 --no-video --jepa-future 1 --jepa-look 1 --jepa-joint 0.5 --jepa-lm-queries 0.1 --out {root}/runs/v2-jepa-4b-1
--page-out {root}/runs/v2-jepa-4b-1/page --no-publish"""
MEMORY = {8: ("--lm-checkpoint-skip", "4", "--no-expert-checkpointing"), 4: ("--lm-checkpoint-skip", "0")}
SPEED = (*FASTER, "--sparse-last-lm", "1")
MORE = ("--balance-ranks", "1", "--lm-checkpoint-keep", "8", "--keep-gathered", "1", "--prefetch-fsdp", "1", "--jepa-compile", "1", "--mix-shares", "bc_z=0", "--drop-dirty-captions", "1")


@parametrize("gpus", [8, 4])
@parametrize("teacher", TEACHERS)
@parametrize("extra", [(), (*SPEED, *WHAT), (*SPEED, *WHAT, *MORE)], ids=["bare", "launch", "all"])
def test_the_parser_takes_the_command(teacher, extra, gpus):
    a = T.parse_args([*COMMAND.format(root="/r", gpus=gpus).split(), *MEMORY[gpus], *TEACHERS[teacher], *extra])
    assert (a.gpus, a.batch, a.micro_batch, a.flow_draws, a.reason_denom, a.jepa_joint, a.jepa_lm_queries) == (gpus, 256, 32, 4, 390, 0.5, 0.1)
    assert (a.jepa_model, a.jepa_side, a.jepa_target_layer) == ((TN.NEW, 256, 0) if teacher == "vjepa21" else (J.DEFAULT_MODEL, 0, 12))
    on = (a.jepa_lm_fast, a.jepa_prefetch, a.fast_experts, a.jepa_human_weight, a.jepa_sample_cap, a.so100_mirror, a.so100_cam_drop, a.so100_owner_power)
    assert on == ((1, 1, 2, 1, 4, 0.5, 0.2, 0.5) if extra else (0, 0, 0, None, 0, 0, 0, 1))
    assert J.check_resume(a, vars(a)) == ([], [])
    if extra:                            # a checkpoint of the bare command: what changes the run is named, what only makes it faster is not
        bare = vars(T.parse_args([*COMMAND.format(root="/r", gpus=gpus).split(), *MEMORY[gpus], *TEACHERS[teacher]]))
        assert J.check_resume(a, bare) == ([], ["jepa_human_weight=None, not 1.0", "jepa_sample_cap=0, not 4"])


@skipif("OPI_4B_KIT" not in os.environ, reason="needs the launch scripts in OPI_4B_KIT")
@parametrize("gpus", [8, 4])
@parametrize("teacher", TEACHERS)
@parametrize("extra", [False, True])
def test_the_kits_command(teacher, extra, gpus, tmp_path):
    """02_launch_4b_jepa.sh --dry-run builds COMMAND word for word, and says itself that train.py takes it; so it does with the launch's options in SPEED and EXTRA."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPI_")}
    env.update(ROOT=str(tmp_path), REPO=str(REPO), PY=sys.executable, KIT_ENV=str(tmp_path / "none"), JEPA_TEACHER=teacher, **(dict(SPEED=" ".join(SPEED), EXTRA=" ".join(WHAT)) if extra else {}))
    p = subprocess.run(["bash", str(Path(os.environ["OPI_4B_KIT"]) / "02_launch_4b_jepa.sh"), "--dry-run", "--fresh", "--block-hours", "170", "--gpus", str(gpus)], env=env, capture_output=True, text=True)
    assert f"train.py takes the command: batch 256 = {gpus} GPUs x {8 // gpus} x 32" in p.stdout and "does not take the command" not in p.stdout, p.stdout + p.stderr
    line = shlex.split(next(x for x in p.stdout.splitlines() if x.startswith("env ")))
    got = line[line.index("stages/02-base-vla/train.py") + 1:]
    want = [*COMMAND.format(root=tmp_path, gpus=gpus).split(), *MEMORY[gpus], *TEACHERS[teacher], *((*SPEED, *WHAT) if extra else ())]
    assert sorted(got) == sorted(want) and vars(T.parse_args(got)) == vars(T.parse_args(want))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
