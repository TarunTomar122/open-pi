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
"""Tests of --freeze-backbone-at and --backbone-cool-steps (train.py; V2.md, section 6f): the backbone stands still from a step on and only
runs forward, and the experts train on. Small random models and made-up data on the CPU, one process and two.

  uv run stages/02-base-vla/test_backbone_freezeout.py

"Before" is the code of $OPI_FREEZE_REF (default REF), the last one without the flags.
"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_jepa_future as TJ  # noqa: E402
import test_v2 as T2  # noqa: E402
import smoke_data  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_FREEZE_REF", "f20f97c")
F = 5                                       # the freeze: after the smoke run's LM (step 2) and SigLIP (step 3) have joined
BACK = ("lm.", "vision.", "projector.", "state_lm.", "fast_embed.", "fast_head.", "vit_head.", "v2.quality.")
back = lambda n: n.startswith(BACK)
V2DATA = ("--v2-data", "v2_frames:source", "--allow-mix-drift", "--wrist", "1")
KINDS = {"video": (), "jepa": (*V2DATA, "--no-video", "--jepa-future", "1", "--jepa-action-warm-steps", "2")}
SPEED = ("--device-prefetch", "1", "--two-backward", "1", "--sparse-last-lm", "1", "--fuse", "1", "--fuse-vision", "1")
ON = ("--freeze-backbone-at", str(F))
LONG = ("--steps", "9", "--val-every", "0", "--text-ratio", "0.5")


# ---------- a run that notes what each step did ----------
def worker(note, argv):
    """train.py in this process, with a line in note.<rank> for every optimiser step: the backbone's and the experts' weights with a gradient,
    the calls of the image-text loss, the LM passes with a graph and without, and the longest list of FSDP2's passes."""
    rank = os.environ.get("RANK", "0")
    seen, vla = dict(text=0, graph=0, plain=0), []
    text, lm, groups, step = V.VLA.text_loss, V.LanguageModel.forward, T.groups_of, torch.optim.AdamW.step

    def text_loss(self, *a, **k):
        seen["text"] += torch.is_grad_enabled()
        return text(self, *a, **k)

    def forward(self, *a, **k):
        seen["graph" if torch.is_grad_enabled() else "plain"] += 1
        return lm(self, *a, **k)

    def groups_of(m):
        vla.append(m)
        return groups(m)

    def opt_step(self, *a, **k):
        named = [(n, p) for n, p in vla[0].named_parameters() if p is not vla[0].lm.word_table]
        order = [len(m._get_fsdp_state()._comm_ctx.post_forward_order) for m in (vla[0].vision, vla[0].lm.hf.model) if hasattr(m, "_get_fsdp_state")]
        with open(f"{note}.{rank}", "a") as f:
            f.write(json.dumps(dict(seen, back=sum(p.grad is not None for n, p in named if back(n)), own=sum(p.grad is not None for n, p in named if not back(n)),
                                    on=sum(p.requires_grad for n, p in named if back(n)), passes=max(order, default=0),
                                    recomputed=vla[0].lm.hf.is_gradient_checkpointing)) + "\n")
        seen.update(dict.fromkeys(seen, 0))
        return step(self, *a, **k)
    V.VLA.text_loss, V.LanguageModel.forward, T.groups_of, torch.optim.AdamW.step = text_loss, forward, groups_of, opt_step
    T.main(argv)


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before"), "the commit before --freeze-backbone-at in OPI_FREEZE_REF")


@fixture(scope="module")
def go(tmp_path_factory, before):
    """go(name, *flags): train.py --smoke, as a namespace: out (what it said), rows (its log), ck (its last checkpoint; several processes: final.pt),
    dir, and notes (worker's lines of rank 0). old: the code before; copy: from that run's checkpoint; fail: it must stop."""
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)
    d, done = tmp_path_factory.mktemp("runs"), {}

    def run(name, *flags, old=False, copy=None, fail=False, procs=1):
        if name in done:
            return done[name]
        if copy:
            subprocess.run(["cp", "-R", str(d / copy), str(d / name)], check=True)
            subprocess.run(["cp", "-R", str(d / "page" / "runs" / copy), str(d / "page" / "runs" / name)], check=True)
        root = before if old else HERE
        env = {**T2.ENV, "PYTHONPATH": str(root.parent / "06-v2-data"), "OPI_V2_ALLOW_NO_FAST": "1", "OPI_V2_LABELS": "off", "OPI_V2_RESEARCH_UNFILTERED": "1", **T2.NO_FILTERS}
        script = [str(root / "train.py")] if old else [str(Path(__file__).resolve()), "--worker", str(d / f"{name}.note")]
        cmd = [sys.executable, *(["-m", "torch.distributed.run", "--standalone", "--local-addr", "localhost", f"--nproc_per_node={procs}"] if procs > 1 else []), *script,
               "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", T2.LM, "--run-id", name, "--gpus", str(procs), "--out", str(d / name),
               "--page-out", str(d / "page"), "--data-root", str(T2.DATA), *map(str, flags)]
        p = subprocess.run(cmd, cwd=root.parents[1], env=env, capture_output=True, text=True)
        assert (p.returncode != 0) == fail, p.stdout[-3000:] + p.stderr[-5000:]
        if fail:
            return p.stdout + p.stderr
        ck = d / name / ("ckpt/latest.pt" if procs == 1 else "final.pt")
        done[name] = types.SimpleNamespace(
            out=p.stdout, dir=d / name, rows=[json.loads(x) for x in open(d / "page" / "runs" / name / "metrics.jsonl")],
            ck=torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else None,
            notes=[[json.loads(x) for x in open(f)] for f in sorted(d.glob(f"{name}.note.*"))])
        return done[name]
    return run


log = lambda r: [TJ.without(x) for x in r.rows]
steps = lambda r: {x["step"]: x for x in r.rows if "loss" in x}
same = lambda a, b: TJ.differs(a.ck, b.ck) == []
# torch's own stream is not that of a run without the stop, with the flags or without: a resume makes its data loaders again, which draw from it. No step reads it.
gone_on = lambda a, b: set(TJ.differs(a.ck, b.ck)) <= {"/torch_rng"}


def moved(a, b, part="model"):
    """The names of the weights that differ between two checkpoints."""
    x, y = (c.ck[part] if part == "model" else c.ck[part]["shadow"] for c in (a, b))
    return {k for k in x if not torch.equal(x[k], y[k])}


# ---------- 1. what may stand still ----------
def test_only_expert_losses_reach_the_experts():
    """Every trained weight is on one side: the FAST, reasoning, ViT-head and image-text losses reach the backbone alone, the flow, video, self-flow and
    value losses the experts alone. The LM's state token is on the backbone's side; the action expert has a state input of its own."""
    smoke_data.make_root(T2.DATA)
    for jepa in (False, True):
        torch.manual_seed(0)
        m = V.build(T2.LM, "2b", weights="random", tiny=True, v2=TJ.S, video=None if jepa else {}, jepa=dict(tokens=64, dim=TJ.J.TINY_DIM, look=True) if jepa else None)
        with torch.no_grad():                    # the last layers that start at zero would hide a route
            for p in m.parameters():
                if not p.abs().sum():
                    p.normal_(0, 0.02, generator=TJ.gen())
        smoke_data.make_v2_root(T2.DATA)
        mix = T2._v2_loader_mix()
        raws = [mix.get(T2._first_rows(mix, n, lambda r: r["has_video"] and r["video_valid"].all())[0]) for n in ("bridge", "fractal", "droid")]
        b = W.collate([W.v2_example(T2.prompter(), T2.with_wrist(r, i), TJ.S, None) for i, r in enumerate(raws)])
        for i, n in enumerate(b["attn"].sum(1).tolist()):      # FAST codes ahead of the state and the quality token, targets of both kinds on the last one
            assert b["kind"][i, n - 2:n].tolist() == [V.KIND_STATE, W.KIND_QUALITY]
            b["kind"][i, n - 4:n - 2], b["fast_code"][i, n - 4:n - 2], b["fast_tgt"][i, n - 1], b["reason_tgt"][i, n - 1] = V.KIND_FAST, 2, 3, 7
        expert = T.expert_ids(m)
        reached = lambda loss: set(TJ.grads(m, loss)) - {"lm.hf.model.embed_tokens.weight"}      # the word table never trains
        trainer = W.Trainer(m, TJ.S)
        if jepa:
            b = dict(TJ.J.with_targets(b, TJ.J.JepaEncoder(TJ.J.DEFAULT_MODEL, 64, "cpu", tiny=True)), jepa_open=torch.ones(len(b["ids"]), dtype=torch.bool))
            more, teacher = {}, None
        else:
            L = 2
            b = {k: v for k, v in b.items() if k != "video_frames"}
            b["latents"], b["has_video"] = torch.randn(len(b["ids"]), 1 + L, 16, 32, 32, generator=TJ.gen()), torch.ones(len(b["ids"]), dtype=torch.bool)
            teacher = V.EmaTeacher(m)
            more = dict(video_gen=TJ.gen(5), teacher=teacher)
        loss = lambda *ks: sum(trainer.robot_loss(b, TJ.gen(), 9, q=torch.ones(len(b["ids"])), vit_text=True, **more)[k] for k in ks)
        expert_side = reached(loss("flow_sum", "value_sum", *(("jepa_sum",) if jepa else ("video_sum", "selfflow_sum"))))
        back_side = reached(loss("fast_sum", "reason_sum", "vit_sum"))
        names = {n: p for n, p in m.named_parameters() if p is not m.lm.word_table}
        assert {n for n, p in names.items() if id(p) in expert} == {n for n in names if not back(n)} >= expert_side
        assert back_side <= {n for n in names if back(n)} and not expert_side & back_side
        part = lambda side: {k for k, ps in m.parts().items() if any(names.get(n) is p for n in side for p in ps)}
        assert part(expert_side) == {"expert", "value", "jepa" if jepa else "video"}
        assert part(back_side) == {"lm", "vision", "projector", "state", "fast", "vit_head", "quality"}
        assert "expert.state_in.weight" in expert_side and "state_lm.weight" in back_side
        g = T.split_groups(T.groups_of(m)[0], expert)
        assert {id(p) for p in g["new"]} == expert and sum(map(len, g.values())) == len(names)


# ---------- 2. the schedule, the optimiser's groups, the flags ----------
def test_schedule():
    a = types.SimpleNamespace(steps=100, lr_new=1e-4, lr_lm=1e-5, lr_vision=5e-6, freeze_steps=2, ramp_steps=2, vision_freeze_steps=3, vision_ramp_steps=2, decay_frac=0.2,
                              decay_to=0.02, freeze_backbone_at=90, backbone_cool_steps=30)
    on, off = T.Schedule(a), T.Schedule(types.SimpleNamespace(**{**vars(a), "freeze_backbone_at": 0, "backbone_cool_steps": 0}))
    for g in ("lm", "vision", "new_backbone"):
        plain = "new" if g == "new_backbone" else g
        f = [on.lr(g, s) / off.lr(plain, s) if off.lr(plain, s) else 1.0 for s in range(100)]
        assert f[:61] == [1.0] * 61 and f[90:] == [0.0] * 10 and all(0 < y < x for x, y in zip(f[60:90], f[61:90]))
        assert abs(f[75] - 0.5) < 1e-12 and max(x - y for x, y in zip(f[60:90], f[61:91])) < 0.06       # half a cosine, no jump at the end
        assert on.frozen(g, 90) and not on.frozen(g, 89)
    assert [on.lr("new", s) for s in range(100)] == [off.lr("new", s) for s in range(100)]              # the experts' own cool-down as ever
    assert [on.backbone_done(s) for s in (0, 89, 90)] == [False, False, True] and not off.backbone_done(10 ** 9)
    b = T.Schedule(types.SimpleNamespace(**{**vars(a), "backbone_cool_steps": 0}))
    assert b.lr("lm", 89) == off.lr("lm", 89) and b.lr("lm", 90) == 0.0


@parametrize("decay", [0.0, 0.01])
def test_groups_keep_every_moment(decay):
    """The cut groups number the weights as the whole ones do, so a state goes across both ways with every weight's own moments."""
    m = TJ.build()
    groups, _ = T.groups_of(m)
    make = lambda: torch.optim.AdamW(T.MG.optimizer_groups(groups, T.decay_ids(m), decay), betas=(0.9, 0.95), weight_decay=0.0)
    whole, cut, expert = make(), make(), T.expert_ids(m)
    T.split_optimizer(cut, expert)
    flat = lambda o: [id(p) for g in o.param_groups for p in g["params"]]
    assert flat(whole) == flat(cut) and len(cut.param_groups) > len(whole.param_groups)
    assert {g["name"] for g in cut.param_groups} == {"new", "new_backbone", "lm", "vision"}
    assert all((id(p) in expert) == (g["name"] == "new") for g in cut.param_groups for p in g["params"])
    for i, p in enumerate(p for g in whole.param_groups for p in g["params"]):
        p.grad = torch.full_like(p, 1.0 + i)
    for g in whole.param_groups:
        g["lr"] = 1e-4
    whole.step()
    layout = lambda o: [(g["name"], g["weight_decay"], len(g["params"])) for g in o.param_groups]
    want = layout(cut)
    T.MG.load_opt(cut, T.same_groups(whole.state_dict(), cut))
    assert layout(cut) == want
    back_again = make()
    T.MG.load_opt(back_again, T.same_groups(cut.state_dict(), back_again))
    assert layout(back_again) == layout(whole)
    for o in (cut, back_again):
        assert len(o.state) == len(whole.state) and all(torch.equal(o.state[p][k], whole.state[p][k]) for p in whole.state for k in ("step", "exp_avg", "exp_avg_sq"))
    sd = whole.state_dict()
    assert T.same_groups(sd, back_again) is sd                 # nothing to do: the very state


@parametrize("flags,why", [(("--backbone-cool-steps", "5"), "needs --freeze-backbone-at"), (("--freeze-backbone-at", "4", "--backbone-cool-steps", "5"), "at most as many"),
                                       (("--freeze-backbone-at", "-1"), "0 (off)"), (("--stage", "2a", "--freeze-backbone-at", "5"), "stage 2b")])
def test_refused(flags, why, capsys):
    with pytest.raises(SystemExit):
        T.parse_args(["--stage", "2b", "--recipe", "v2", *flags])
    assert why in capsys.readouterr().err


# ---------- 3. off by default ----------
@parametrize("kind", KINDS)
def test_off_is_before(go, kind):
    """Without the flags: every log line, weight, optimiser state and group, average and random stream of the code before them; its checkpoint goes on here."""
    flags = ("--steps", "6", "--val-every", "3", "--text-ratio", "0.5", "--quality-start", "3", *KINDS[kind])
    was, now = go(f"off-old-{kind}", *flags, old=True), go(f"off-now-{kind}", *flags)
    assert log(was) == log(now) and same(was, now) and {"gen", "torch_rng", "model", "opt", "eval_ema", "v2"} <= now.ck.keys()
    faster = {"jepa_lm_fast", "jepa_prefetch", "lm_checkpoint_keep", "keep_gathered", "lm_nograd_split", "flash_attn_impl", "fuse_text_lm", "async_opt_sync"}
    draws = {"so100_cam_drop", "so100_owner_power", "mix_shares", "drop_dirty_captions", "drop_libero_grounding", "diag_breakdown", "offline_recap_frac", "offline_recap_drop",
             "offline_recap_min_eps", "grasp_event_weight", "grasp_event_horizon"}
    assert set(now.ck["args"]) - set(was.ck["args"]) == {"freeze_backbone_at", "backbone_cool_steps", "jepa_bidir", "so100_mirror"} | TJ.LATER | faster | draws and now.ck["args"]["freeze_backbone_at"] == 0
    go(f"off-half-{kind}", *flags, "--stop-at", "3", old=True)
    old, on = (go(f"off-on-{kind}-{x}", *flags, copy=f"off-half-{kind}", old=x) for x in (True, False))
    assert same(old, on) and gone_on(was, on)


def test_mix_cache_name(before):
    """The mix cache keeps its name, with the flags too, and not one of the files that name it has changed."""
    import mix_cache as MC
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)

    def name(root, *flags):
        p = subprocess.run([sys.executable, "-c", TJ.NAME, str(root), str(root.parent / "06-v2-data"), str(T2.DATA), *V2DATA, *flags], env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    assert name(before) == name(HERE) == name(HERE, "--freeze-backbone-at", "9", "--backbone-cool-steps", "3")
    files = lambda root: {str(p.relative_to(root.parent)): p.read_bytes() for pat in MC.CODE for p in root.parent.glob(pat)}
    assert files(before) == files(HERE) and len(files(HERE)) > 10


# ---------- 4. the freeze ----------
@parametrize("kind", KINDS)
def test_freeze(go, kind):
    """Up to the freeze the run without the flag, bit for bit. From there no backbone weight moves or gets a gradient, no LM pass has a graph, no image-text
    batch is read; the experts go on, and their first step after it is bit for bit the one they take beside a training backbone."""
    k = KINDS[kind]
    plain, run = go(f"plain-{kind}", *LONG, *k), go(f"on-{kind}", *LONG, *ON, *k)
    assert f"[backbone {F}]" in run.out and "forward only" in run.out
    a, b = steps(plain), steps(run)
    assert set(b) == set(range(1, 10)) and all(TJ.without(a[s]["loss"]) == TJ.without(b[s]["loss"]) and a[s]["grad_norm"] == b[s]["grad_norm"] for s in range(1, F + 1))
    own = {"flow", "value", "jepa"} if kind == "jepa" else {"flow", "value", "video", "selfflow"}
    assert {"fast", "vit"} <= set(b[F]["loss"]) and any("text" in b[s]["loss"] for s in range(1, F + 1))
    for s in range(F + 1, 10):
        assert set(b[s]["loss"]) <= own and {"flow"} <= set(b[s]["loss"]) and all(v == v and abs(v) < 1e4 for v in b[s]["loss"].values()), b[s]
        assert b[s]["grad_norm_backbone"] == 0 and b[s]["grad_norm"] > 0 and "fast_acc" not in b[s] and b[s]["n_reason"] == 0
        assert b[s]["lrs"]["lm"] == b[s]["lrs"]["vision"] == b[s]["lrs"]["new_backbone"] == 0 and b[s]["lrs"]["new"] == a[s]["lrs"]["new"] > 0
    # the first frozen step: the experts' losses are those of the run whose backbone still trains, to the last bit
    assert {x: b[F + 1]["loss"][x] for x in b[F + 1]["loss"]} == {x: a[F + 1]["loss"][x] for x in b[F + 1]["loss"]}
    assert b[F + 1]["grad_norm_expert"] == a[F + 1]["grad_norm_expert"]
    at = {s: go(f"at-{kind}-{s}", *LONG, *ON, *k, "--stop-at", str(s)) for s in (F - 1, F, F + 1)}
    also = go(f"plain-{kind}-{F + 1}", *LONG, *k, "--stop-at", str(F + 1))
    names = lambda r: {n for n in moved(*r)}
    gone = names((at[F - 1], at[F]))
    assert any(n.startswith("lm.") for n in gone) and any(n.startswith("vision.") for n in gone) and any(n.startswith("state_lm") for n in gone)
    after = names((at[F], run))
    assert after and not any(back(n) for n in after) and {"expert", "v2", "jepa" if kind == "jepa" else "video"} <= {n.split(".")[0] for n in after}
    assert all(float((at[F].ck["model"][n] - run.ck["model"][n]).abs().max()) == 0.0 for n in run.ck["model"] if back(n))
    apart = names((at[F + 1], also))
    assert apart and all(back(n) for n in apart)                       # one step on, only the backbones differ
    # a frozen step: no gradient, no graph through the LM, no image-text loss
    for i, n in enumerate(run.notes[0]):
        if i < F:
            assert n["graph"] > 0 and n["on"] > 0 and n["recomputed"]
        else:
            assert (n["back"], n["on"], n["graph"], n["text"]) == (0, 0, 0, 0) and n["own"] > 0 and n["plain"] > 0 and not n["recomputed"], (i, n)
    assert sum(n["text"] for n in run.notes[0]) > 0 and any(n["back"] for n in run.notes[0][:F])
    # AdamW has not touched the backbone since; the evaluation average still comes nearer to its weights
    count = lambda c: [float(c["opt"]["state"][i]["step"]) for g in c["opt"]["param_groups"] if g["name"] != "new" for i in g["params"] if i in c["opt"]["state"]]
    assert count(at[F].ck) == count(run.ck) and max(count(run.ck)) <= F
    far = lambda c: sum(float((c["eval_ema"]["shadow"][n].float() - c["model"][n].float()).abs().sum()) for n in c["eval_ema"]["shadow"] if back(n))
    assert run.ck["eval_ema"]["updates"] == 9 and 0 < far(run.ck) < far(at[F].ck)
    assert any(not back(n) for n in moved(at[F], run, "eval_ema"))


def test_cool_down(go):
    """--backbone-cool-steps: the rates of the LM, SigLIP and the parts on their side fall smoothly to 0, the experts' do not."""
    plain, run = steps(go("plain-video", *LONG)), steps(go("cool", *LONG, "--freeze-backbone-at", "8", "--backbone-cool-steps", "4"))
    f = {s: {g: run[s]["lrs"][g] / plain[s]["lrs"]["new" if g == "new_backbone" else g] for g in ("lm", "vision", "new_backbone")} for s in range(5, 10)}
    for g in ("lm", "vision", "new_backbone"):
        assert all(abs(f[s][g] - x) < 1e-9 for s, x in zip(range(5, 10), (1.0, 0.8535533905932737, 0.5, 0.14644660940672627, 0.0))), (g, f)
    assert all(run[s]["lrs"]["new"] == plain[s]["lrs"]["new"] for s in run)


def test_the_experts_still_learn(go):
    """On four fixed samples the experts' losses go on falling long after the freeze."""
    r = steps(go("learn", "--steps", "90", "--val-every", "0", "--overfit", "4", "--freeze-backbone-at", "15", "--backbone-cool-steps", "5", "--lr-new", "1e-3", "--grad-diag-every", "0"))
    mean = lambda k, lo, hi: sum(r[s]["loss"][k] for s in range(lo, hi) if k in r[s]["loss"]) / max(1, sum(k in r[s]["loss"] for s in range(lo, hi)))
    for k in ("flow", "video"):
        assert mean(k, 71, 91) < 0.95 * mean(k, 16, 36), (k, mean(k, 16, 36), mean(k, 71, 91))


def test_window_across_the_freeze(go):
    """A log line over steps on both sides of the freeze: the FAST loss is the mean of the steps that had one."""
    one = steps(go("on-video", *LONG, *ON))
    r = steps(go("window", *LONG, *ON, "--log-every", "3"))
    assert abs(r[6]["loss"]["fast"] - (one[4]["loss"]["fast"] + one[5]["loss"]["fast"]) / 2) < 2e-5 and "fast" not in r[9]["loss"]


def test_speed_flags(go):
    """With the launch's faster paths (a feed that reads a step ahead, two backward passes, the sparse last LM layer, compiled layers): the same freeze, the same
    losses up to rounding, a stop and a resume bit for bit."""
    a, r = steps(go("on-video", *LONG, *ON)), go("speed", *LONG, *ON, *SPEED)
    b = steps(r)
    for s in a:
        assert set(a[s]["loss"]) == set(b[s]["loss"]) and all(abs(a[s]["loss"][k] - b[s]["loss"][k]) < 2e-3 * max(1, abs(a[s]["loss"][k])) for k in a[s]["loss"]), (s, a[s], b[s])
    assert all((n["back"], n["graph"], n["text"]) == (0, 0, 0) for n in r.notes[0][F:])
    go("speed-half", *LONG, *ON, *SPEED, "--stop-at", "4")
    assert gone_on(go("speed-on", *LONG, *ON, *SPEED, copy="speed-half"), r)


@parametrize("more", [("--quality-start", "3"), ("--no-value-here",), ("--cooldown-frac", "0.3")])
def test_other_settings(go, more):
    """The quality token in use (the value expert's LM pass and the policy's apart), no value expert, and the cool-down phase of the run begun after the freeze."""
    more = ("--value", "0", "--quality", "0", "--wrong-instruction", "0") if more[0] == "--no-value-here" else more
    data = KINDS["jepa"] if more[0] == "--cooldown-frac" else ()
    name = "other" + "".join(more).replace("--", "-")
    at, end = go(name + "-at", *LONG, *ON, *more, *data, "--stop-at", str(F)), go(name, *LONG, *ON, *more, *data)
    d = moved(at, end)
    assert d and not any(back(n) for n in d) and all((n["back"], n["graph"], n["text"]) == (0, 0, 0) for n in end.notes[0][F:])


def test_one_clip(go):
    """--clip-mode joint: one norm over every weight, in the order it had, so the steps before the freeze are the run's without the flag here too."""
    a, b = (go(f"joint-{len(x)}", *LONG, "--clip-mode", "joint", *x, "--stop-at", str(F + 1)) for x in ((), ON))
    x, y = steps(a), steps(b)
    assert all(x[s]["grad_norm"] == y[s]["grad_norm"] and x[s]["loss"] == y[s]["loss"] for s in range(1, F + 1)) and y[F + 1]["loss"]["flow"] == x[F + 1]["loss"]["flow"]


# ---------- 5. stop and resume ----------
@parametrize("kind", KINDS)
@parametrize("stop", [F - 2, F, F + 2])
def test_resume(go, kind, stop):
    """Stopped before the freeze, right at it and after it, and gone on: every weight, moment, average and random stream of the run without the stop."""
    flags = (*LONG, *ON, "--backbone-cool-steps", "3", *KINDS[kind])
    whole = go(f"cooled-{kind}", *flags)
    half = go(f"stop-{kind}-{stop}", *flags, "--stop-at", str(stop))
    assert half.ck["step"] == stop
    on = go(f"back-{kind}-{stop}", *flags, copy=f"stop-{kind}-{stop}")
    assert f"resumed from step {stop}" in on.out and f"[backbone {max(stop, F)}]" in on.out and gone_on(whole, on)
    assert TJ.without(steps(whole)[9]) == TJ.without(steps(on)[9])


def test_switched_on_at_a_resume(go):
    """A checkpoint of the code before, or of a run without the flag: refused with it, taken with --allow-resume-changes, and then the run that had the flag from
    its start. Off again the backbone trains on from its own moments."""
    go("sw-half", *LONG, "--stop-at", "4", old=True)
    said = go("sw-no", *LONG, *ON, copy="sw-half", fail=True)
    assert f"freeze_backbone_at=0, not {F}" in said and "--allow-resume-changes" in said
    on = go("sw-on", *LONG, *ON, "--allow-resume-changes", copy="sw-half")
    assert "WARNING --allow-resume-changes" in on.out and gone_on(go("on-video", *LONG, *ON), on)
    late = go("sw-late", *LONG, "--freeze-backbone-at", "2", "--allow-resume-changes", copy="sw-half")         # a step that is past: at once
    assert "[backbone 4]" in late.out and not any(back(n) for n in moved(go("sw-start", *LONG, "--stop-at", "4"), late))
    go("sw-six", *LONG, *ON, "--stop-at", "6")
    assert f"freeze_backbone_at={F}, not 0" in go("sw-off-no", *LONG, copy="sw-six", fail=True)
    off = go("sw-off", *LONG, "--allow-resume-changes", copy="sw-six")
    d = moved(go("sw-six", *LONG, *ON, "--stop-at", "6"), off)
    assert {"lm", "vision", "expert"} <= {n.split(".")[0] for n in d} and [g["name"] for g in off.ck["opt"]["param_groups"]] == ["new", "new", "lm", "lm", "vision", "vision"]


# ---------- 6. two processes (FSDP2) ----------
@parametrize("kind,more", [("video", ()), ("jepa", ()), ("video", ("--prefetch-fsdp", "1", *SPEED)), ("video", ("--reshard-after-forward",))])
def test_two_processes(go, kind, more):
    """Over the freeze on two processes: up to it the run without the flag, bit for bit; after it no gradient and no movement of the backbone on either, the
    experts go on, FSDP2 keeps no list that grows; stopped before it, at it and after it, and switched on at a resume, the same run to the last bit."""
    import compare_ckpts as CC
    k, tag = (*LONG, *KINDS[kind], *more), f"two-{kind}{len(more)}"
    plain, whole = go(f"{tag}-plain", *k, procs=2), go(tag, *k, *ON, procs=2)
    a, b = steps(plain), steps(whole)
    assert all(a[s]["loss"] == b[s]["loss"] for s in range(1, F + 1)) and all(b[F + 1]["loss"][x] == a[F + 1]["loss"][x] for x in b[F + 1]["loss"])
    assert all(b[s]["loss"]["flow"] < 1e4 and b[s]["grad_norm_backbone"] == 0 and b[s]["grad_norm"] > 0 for s in range(F + 1, 10))
    shards = lambda r: r.dir / "ckpt" / "sharded"
    halves = {s: go(f"{tag}-{s}", *k, *ON, "--stop-at", str(s), procs=2) for s in ((F - 1, F, F + 2) if not more else (F,))}
    for rank in (0, 1):
        x, y = (torch.load(shards(r) / f"rank{rank:03d}.pt", weights_only=False)["model"] for r in (halves[F], whole))
        d = {n for n in x if not torch.equal(x[n], y[n])}
        assert d and not any(back(n) for n in d) and any(n.startswith("expert.") for n in d)
        notes = whole.notes[rank]
        assert len(notes) == 9 and all((n["back"], n["graph"], n["text"]) == (0, 0, 0) and n["own"] > 0 for n in notes[F:])
        assert len({n["passes"] for n in notes[F:]}) == 1, [n["passes"] for n in notes]
    # one frozen step on, only backbone weights differ from the run whose backbone still trains (an expert weight frozen by mistake would show here)
    p1, f1 = go(f"{tag}-plain-{F + 1}", *k, "--stop-at", str(F + 1), procs=2), go(f"{tag}-{F + 1}", *k, *ON, "--stop-at", str(F + 1), procs=2)
    for rank in (0, 1):
        x, y = (torch.load(shards(r) / f"rank{rank:03d}.pt", weights_only=False)["model"] for r in (p1, f1))
        d = {n for n in x if not torch.equal(x[n], y[n])}
        assert d and all(back(n) for n in d), sorted(n for n in d if not back(n))[:5]
    for s in halves:
        on = go(f"{tag}-{s}-on", *k, *ON, copy=f"{tag}-{s}", procs=2)
        assert f"resumed from step {s} (2 GPUs)" in on.out and CC.compare(shards(whole), shards(on), 2)["same"], s
    if not more:
        go(f"{tag}-off4", *k, "--stop-at", "4", procs=2)
        assert f"freeze_backbone_at=0, not {F}" in go(f"{tag}-sw-no", *k, *ON, copy=f"{tag}-off4", fail=True, procs=2)
        on = go(f"{tag}-sw", *k, *ON, "--allow-resume-changes", copy=f"{tag}-off4", procs=2)
        assert CC.compare(shards(whole), shards(on), 2)["same"]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(pytest.main([__file__, "-q", "-x", *sys.argv[1:]]))
