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
#   "h5py==3.16.0",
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
"""Tests of --offline-recap-frac and --grasp-event-weight (frontier.py; V2.md, section 5t). Small random models and made-up data on the CPU.

  uv run tests/test_frontier_recap_grasp.py

"Before" is the code of $OPI_FRONTIER_REF (default REF), the commit before these options.
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent), str(REPO / "stages" / "06-v2-data"), str(REPO / "stages" / "00-set-the-table" / "data")]
import frontier as FR  # noqa: E402
import jepa_future as J  # noqa: E402
import sim_server as SS  # noqa: E402
import smoke_data  # noqa: E402
import so100_aug as SA  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_human_weight as TH  # noqa: E402
import test_v2 as T2  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import v2_frames as F  # noqa: E402
import vla as V  # noqa: E402
from test_jepa_future import differs, enc, runs, without  # noqa: E402, F401

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_FRONTIER_REF", "59cdfc5")
RUN = ["--stage", "2b", "--recipe", "v2"]
JEPA = ["--v2-data", "v2_frames:source", "--no-video", "--jepa-future", "1"]
RECAP, GRASP = ("--offline-recap-frac", "0.3", "--offline-recap-min-eps", "2"), ("--grasp-event-weight", "0.1")
SCALE = [58, 98.2, 94.1, 67.9, 61.5]


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before-frontier"), "the commit before --offline-recap-frac in OPI_FRONTIER_REF")


@fixture(scope="module")
def mix():
    """Bridge, DROID, Fractal and one SO-100 set, made up."""
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)
    return T2._v2_loader_mix()


@fixture(scope="module")
def arms():
    """yam_abc, made up: two arms whose targets count from the state."""
    smoke_data.make_two_arm_root(T2.TWO_ARMS)
    os.environ.update(T2.NO_FILTERS)
    try:
        return F.V2Frames("yam_abc", "train", root=T2.TWO_ARMS / "datasets" / "v2")
    finally:
        for k in T2.NO_FILTERS:
            os.environ.pop(k)


def settings(**kw):
    return argparse.Namespace(**{**FR.OFF, "seed": 0, "jepa_bidir": 0.0, "jepa_clean_action": 0.0, "jepa_blind_text": 0.5, **kw})


def frames(mix, name):
    return mix.sets[mix.names.index(name)].f


def uneven(mix, lost=()):
    """The mix with DROID's episodes of one task and of unlike lengths, and the ones of lost (0 ... 3) as failures. (the mix, their numbers)"""
    mix = copy.copy(mix)
    d, mix.sets = mix.names.index("droid"), [copy.copy(s) for s in mix.sets]
    f = mix.sets[d].f = copy.copy(mix.sets[d].f)
    e = sorted(f.ep_len)
    f.task, f.ep_len, f.success = dict.fromkeys(e, "one task"), dict(zip(e, (30, 25, 20, 28))), {x: k not in lost for k, x in enumerate(e)}
    return mix, e


@fixture(scope="module")
def root(tmp_path_factory):
    """The smoke data with human video, and with DROID episodes of unlike lengths."""
    smoke_data.make_root(T2.DATA)
    d = tmp_path_factory.mktemp("uneven") / "data"
    T2._with_human(lambda: shutil.copytree(T2.DATA, d, symlinks=True))
    import test_v2_fixes as TF
    v2, big = d / "datasets" / "v2", lambda n, seed: [TF.jpeg(40 + (seed * 37 + r * 11) % 170, 25, seed * 100 + r, size=256) for r in range(n)]
    shutil.rmtree(v2 / "droid")
    n = (30, 22, 26, 30, 30)
    TF.make_store(v2, "droid", [TF.eef_episode(n[k], frames=big(n[k], k), text="Pick up the red block.", split="val" if k == 4 else "train") for k in range(5)])
    TF.make_wrist(v2 / "droid", {(k, r): TF.jpeg(200 - (k * 29 + r * 5) % 150, 40, 9000 + k * 100 + r, size=256) for k in range(5) for r in range(n[k])}, order_seed=1)
    return d


# ---------- 1. the options ----------
def test_defaults_and_the_old_checkpoint():
    a = T.parse_args(RUN)
    assert {k: getattr(a, k) for k in FR.OFF} == FR.OFF == dict(offline_recap_frac=0.0, offline_recap_drop=0.3, offline_recap_min_eps=5, grasp_event_weight=0.0, grasp_event_horizon=3.0)
    assert not FR.on(a) and FR.keys(a) == () and FR.check_resume(a, {k: v for k, v in vars(a).items() if k not in FR.OFF}) == []
    b = T.parse_args([*RUN, *JEPA])
    assert "grasp" not in J.settings(b) and J.settings(T.parse_args([*RUN, *JEPA, *GRASP]))["grasp"] == 32


@parametrize("flags,why", [
    (("--offline-recap-frac", "1"), "below 1"), (("--offline-recap-frac", "nan"), "below 1"), (("--offline-recap-frac", "0.3", "--offline-recap-drop", "1"), "a share"),
    (("--offline-recap-frac", "0.3", "--offline-recap-min-eps", "1"), "2 or more"), (("--offline-recap-frac", "0.3", "--quality", "0"), "--quality 1"),
    (("--offline-recap-frac", "0.3", "--quality-start", "10", "--steps", "20"), "past --steps"), (("--offline-recap-frac", "0.3", "--fail-policy", "low_q"), "low_q"),
    (("--grasp-event-weight", "0.1"), "--jepa-future 1"), (("--grasp-event-weight", "-1"), "0 or more"), ((*JEPA, *GRASP, "--grasp-event-horizon", "0"), "above 0"),
    ((*JEPA, *GRASP, "--jepa-bidir", "1"), "read the actions"), ((*JEPA, *GRASP, "--jepa-clean-action", "1"), "read the actions")])
def test_refused(flags, why, capsys):
    with pytest.raises(SystemExit):
        T.parse_args([*RUN, *flags])
    assert why in capsys.readouterr().err


def test_stage_2a_refused(capsys):
    with pytest.raises(SystemExit):
        T.parse_args(["--stage", "2a", "--offline-recap-frac", "0.3"])
    assert "stage 2b" in capsys.readouterr().err


def test_resume_guard():
    was = vars(T.parse_args([*RUN, *JEPA, "--offline-recap-frac", "0.3", *GRASP]))
    same = lambda *f: FR.check_resume(T.parse_args([*RUN, *JEPA, *f]), was)
    assert same("--offline-recap-frac", "0.3", *GRASP) == []
    assert same() == ["offline_recap_frac=0.3, not 0", "grasp_event_weight=0.1, not 0"]
    assert same("--offline-recap-frac", "0.2", "--offline-recap-drop", "0.1", "--offline-recap-min-eps", "9", "--grasp-event-weight", "0.2", "--grasp-event-horizon", "2") == [
        "offline_recap_frac=0.3, not 0.2", "offline_recap_drop=0.3, not 0.1", "offline_recap_min_eps=5, not 9", "grasp_event_weight=0.1, not 0.2", "grasp_event_horizon=3, not 2"]
    off = {k: v for k, v in was.items() if k not in FR.OFF}
    assert FR.check_resume(T.parse_args([*RUN, *JEPA, *GRASP]), off) == ["grasp_event_weight=0, not 0.1"]


# ---------- 2. which demonstrations are quick ----------
def eps_of(seconds, task="t", won=True, ranked=True, first=0):
    return {first + k: (task, float(s), won, ranked) for k, s in enumerate(seconds)}


def test_the_quickest_share_of_each_task():
    a = eps_of([10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
    b = eps_of([100, 110, 120, 130, 140], "slow", first=20)
    got, n = FR.label_episodes({**a, **b}, 0.3, 5)
    assert [e for e, v in got.items() if v == 1] == [7, 8, 9, 20]          # each task against itself: 3 of 10, 1 of 5 (1.5 rounded down)
    assert all(v == -1 for e, v in got.items() if e not in (7, 8, 9, 20)) and n == dict(tasks=2, small=0, episodes=15, failures=0)
    for frac, k in ((0.1, 1), (0.05, 1), (0.5, 5), (0.7, 7), (0.99, 9)):
        assert sum(v == 1 for v in FR.label_episodes(a, frac, 5)[0].values()) == k
    many = eps_of(np.random.default_rng(0).permutation(1000) + 1.0)
    assert sum(v == 1 for v in FR.label_episodes(many, 0.3, 5)[0].values()) == 300


def test_ties_are_not_split():
    assert set(FR.label_episodes(eps_of([4] * 10), 0.3, 5)[0].values()) == {-1}
    assert [v for v in FR.label_episodes(eps_of([1, 1, 2, 2, 2, 2, 3, 3, 3, 3]), 0.3, 5)[0].values()] == [1, 1] + [-1] * 8


def test_small_tasks_failures_and_episodes_that_are_not_ranked():
    e = {**eps_of([1, 2, 3, 4]), **eps_of([0.1, 0.2], won=False, first=10), **eps_of([1, 2, 3, 4, 5, 6], "big", first=20), **eps_of([0.5], "big", won=False, first=30),
         **eps_of([0.5], "big", ranked=False, first=40), **eps_of([1] * 6, "", first=50)}
    got, n = FR.label_episodes(e, 0.3, 5)
    assert [got[k] for k in range(4)] == [0] * 4                           # four of a task: none has a label
    assert got[10] == got[11] == got[30] == -1                             # a failure is never quick, however short, in a small task too
    assert got[20] == 1 and [got[k] for k in range(21, 26)] == [-1] * 5    # and it takes no place among the quick ones
    assert got[40] == 0 and all(got[k] == 0 for k in range(50, 56))        # not ranked; no instruction to group by
    assert n == dict(tasks=1, small=1, episodes=6, failures=3)
    assert FR.label_episodes(e, 0.3, 4)[0][0] == 1
    assert FR.label_episodes({}, 0.3, 5) == ({}, dict(tasks=0, small=0, episodes=0, failures=0))


def test_labels_from_the_loaders_tables(mix):
    """Every robot row's label is the one worked out from the sample itself: its source, task, length, rate and outcome."""
    (mix, e), d = uneven(mix, lost=(2,)), mix.names.index("droid")          # the shortest one failed
    lab = FR.Labels(mix, 0.3, 2)
    assert [int(lab.of[d][x]) for x in e] == [-1, 1, -1, -1]
    t = FR.Tagged(mix, settings(offline_recap_frac=0.3, offline_recap_min_eps=2))
    for i in range(int(mix.offsets[d]), int(mix.offsets[d + 1]), 7):
        s = t.get(i, 3)
        assert s["recap"] == int(lab.of[d][s["episode"]]) and "recap" not in t.get(i)          # validation has no draw: no label
    eps = FR.episodes_of(mix.sets[mix.names.index("fractal")])
    assert all(x[1] == pytest.approx(29 / 3) for x in eps.values())                              # 30 rows at 3 Hz
    b = mix.sets[mix.names.index("bridge")]
    eps = FR.episodes_of(b)
    for i in range(0, len(b.f), 11):
        r = b.get(i)
        if r["value"] is not None:
            assert eps[int(b.f.ep[i])][:3] == (r["value"]["task"], (r["value"]["ep_len"] - 1) / 5, r["value"]["success"])
    assert sum(lab.draws.values()) == pytest.approx(1) and lab.total["failures"] == 1
    said = lab.report(0.3, 0.3, 2)
    assert "tasks with 2 or more" in said and f"{lab.draws[1] * 0.7:.1%} positive" in said and f"{(lab.draws[1] + lab.draws[-1]) * 0.3:.1%} dropped" in said


def test_bridge_failures_and_unfinished_demonstrations(mix):
    b = copy.copy(mix.sets[mix.names.index("bridge")])
    e = sorted(b.ep_task)
    b.real_failures, b.unrated = {e[0]}, {e[1]}
    got = FR.episodes_of(b)
    assert got[e[0]][2:] == (False, True) and got[e[1]][2:] == (True, False)
    assert FR.label_episodes(got, 0.3, 2)[0][e[0]] == -1 and FR.label_episodes(got, 0.3, 2)[0][e[1]] == 0


@parametrize("kind", ["video_only", "human_pose", "value_only"])
def test_human_video_and_value_sources_have_no_quick_ones(mix, kind):
    s = copy.copy(mix.sets[mix.names.index("droid")])
    s.f = copy.copy(s.f)
    setattr(s.f, kind, True)
    s.f.success = {e: k > 0 for k, e in enumerate(sorted(s.f.ep_len))}
    m = types.SimpleNamespace(locate=None, names=["droid"], sets=[s], share=dict(droid=1.0), row_weights={})
    lab = FR.Labels(m, 0.3, 2)
    assert lab.draws[1] == 0 and lab.total["tasks"] == 0 and (lab.draws[-1] > 0) == (kind == "value_only")


# ---------- 3. the dropout and the batch ----------
def test_thirty_percent_are_dropped():
    got = [FR.dropped(0, d, 0.3) for d in range(20_000)]
    assert abs(np.mean(got) - 0.3) < 0.01 and got == [FR.dropped(0, d, 0.3) for d in range(20_000)] and got[:50] != [FR.dropped(1, d, 0.3) for d in range(50)]
    assert not any(FR.dropped(0, d, 0.0) for d in range(50))


def data_of(mix, a, s=T2.S_ALL):
    last = FR.Last(FR.Tagged(mix, a))
    return FR.Samples(W.V2Samples(last, T2.prompter(), s, seed=0), last, a, 32), W.V2Samples(mix, T2.prompter(), s, seed=0)


def test_the_batch(mix):
    """Everything else in a sample and a batch is as without the options; dropped labels are 0; a wrong instruction takes the label away."""
    a = settings(offline_recap_frac=0.3, offline_recap_min_eps=2, grasp_event_weight=0.1)
    mix, _ = uneven(mix)
    mine, plain = data_of(mix, a)
    at = [(int(i), d) for d, i in enumerate(np.linspace(0, len(mix) - 1, 60).astype(int))]
    xs = [mine[k] for k in at]
    b, was = FR.Collate(W.collate)(xs), W.collate([plain[k] for k in at])
    new = {"recap_q", "recap_drop", "grasp_evt", "grasp_on"}
    assert b.keys() - was.keys() == new and not was.keys() - b.keys()
    assert all(torch.equal(b[k], was[k]) if torch.is_tensor(was[k]) else b[k] == was[k] for k in was)
    raw = torch.tensor([float(x["recap"]) for x in xs])
    assert {-1.0, 1.0} <= set(raw.tolist()) and 0 < int(b["recap_drop"].sum()) < 60
    assert torch.equal(b["recap_q"], torch.where(b["recap_drop"], 0.0, raw)) and not b["recap_drop"][raw == 0].any()
    assert b["grasp_evt"].shape == b["grasp_on"].shape == (60, 32) and b["grasp_on"].any() and not b["grasp_evt"][~b["grasp_on"]].any()
    n = FR.counts([b])
    assert sum(n) == 60 and n[2] == int(b["recap_drop"].sum())
    swapped, _ = data_of(mix, a, dict(T2.S_ALL, wrong_instruction=1.0))
    xs = [swapped[k] for k in at[:20]]
    assert any(x["v_neg"] for x in xs) and all(x["recap"] == 0 for x in xs if x["v_neg"])
    assert not FR.use_rows(FR.Collate(W.collate)(xs), 0, a)[[x["v_neg"] for x in xs]].any()


# ---------- 4. the quality token ----------
def test_the_token_holds_the_labels():
    """Under conditioned() the LM reads quality_embed(label) where the trainer puts q = 0: the loss is the one of the trainer with q = the labels, and off outside."""
    m = T2.wake(T2.build())
    b = T2.batch(T2.source(), [3, 40, 80, 120], mode="none")          # Bridge, with its FAST codes
    tr = lambda: W.Trainer(m, T2.S_ALL, quality_start=100)
    q = torch.tensor([1.0, -1.0, 0.0, 1.0])
    loss = lambda b, **k: {x: float(v.detach()) for x, v in tr().robot_loss(b, torch.Generator().manual_seed(0), 0, **k).items() if x in ("fast_sum", "flow_sum", "value_sum")}
    off, said = loss(b), loss(b, q=q)
    with FR.conditioned(m, dict(b, recap_q=q)):
        got = loss(b)
        assert "quality_embed" in m.v2.__dict__
    assert "quality_embed" not in m.v2.__dict__ and loss(b) == off
    assert got["fast_sum"] == pytest.approx(said["fast_sum"], rel=1e-5) and got["flow_sum"] == pytest.approx(said["flow_sum"], rel=1e-5)
    assert abs(got["fast_sum"] - off["fast_sum"]) > 1e-3 and abs(got["flow_sum"] - off["flow_sum"]) > 1e-6
    assert got["value_sum"] == pytest.approx(off["value_sum"], rel=1e-6)          # V and Q never read the token
    with FR.conditioned(m, dict(b, recap_q=torch.zeros(4))):
        assert loss(b) == off                     # no label: behaviour cloning to the last bit
    with pytest.raises(RuntimeError), FR.conditioned(m, dict(b, recap_q=q[:2])):
        loss(b)
    assert "quality_embed" not in m.v2.__dict__
    with FR.conditioned(m, b):
        assert "quality_embed" not in m.v2.__dict__


def test_the_three_answers_differ():
    m = T2.wake(T2.build())
    x = m.v2.quality_embed(torch.tensor([1.0, 0.0, -1.0])).detach()
    assert min(float((x[i] - x[j]).norm()) for i, j in ((0, 1), (1, 2), (0, 2))) > 1e-2


# ---------- 5. the server ----------
@fixture(scope="module")
def ckpts(tmp_path_factory):
    smoke_data.make_root(T2.DATA)
    d, base = tmp_path_factory.mktemp("frontier"), dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2, quality_start=750_001, fail_policy="none")
    j = dict(jepa_future=1, jepa_tokens=64, jepa_model=J.DEFAULT_MODEL, jepa_look=1, video=False, no_video=True, video_all=1, grasp_event_weight=0.1)
    out = {}
    for k, args in dict(plain=base, recap=base | dict(offline_recap_frac=0.3), grasp=base | j).items():
        torch.manual_seed(0)
        m = T2.wake(V.build(T2.LM, "2b", weights="random", tiny=True, seed=0, v2=W.settings_from_args(args), jepa=J.settings(args)))
        torch.save(dict(model=m.state_dict(), args=args, step=7), d / f"{k}.pt")
        out[k] = d / f"{k}.pt"
    return out


def call(p, k=0):
    rng = np.random.default_rng(k)
    pic = lambda *n: rng.integers(0, 256, (*n, V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
    return p.act_v2(image=pic(), state_raw=np.array([0.30, 0.02, 0.07, 0.05, -0.10, 0.20, 1.0], np.float32), instruction="Put the carrot on the plate.",
                    noise=rng.standard_normal((V.CHUNK, 7)).astype(np.float32), past_images=pic(5), past_valid=np.arange(5) >= 2, episode="e", step=0)["chunk_norm"]


def test_serving_asks_for_the_quick_way(ckpts):
    """--quality 1 on a run with the labels: no --allow-mismatch, the token at 1, another chunk. Without the flag q stays 0. A run without them still refuses."""
    base, asked = (T2._policy(ckpts["recap"], quality=q) for q in (None, 1.0))
    assert base.quality == 0.0 and asked.quality == 1.0 == asked.info["v2"]["quality"] and asked.info["offline_recap"] == 0.3
    assert np.abs(call(base) - call(asked)).max() > 1e-6 and np.array_equal(call(asked), call(asked))
    assert np.array_equal(call(base), call(T2._policy(ckpts["plain"])))
    seen, plain = [], asked.vla.v2.quality_embed
    asked.vla.v2.quality_embed = lambda q: (seen.append(q.tolist()), plain(q))[1]
    call(asked)
    assert seen and all(set(q) == {1.0} for q in seen)
    assert T2._policy(ckpts["recap"], quality=-1.0).quality == -1.0
    with pytest.raises(SystemExit, match="1 .the quick demonstrations., -1"):
        T2._policy(ckpts["recap"], quality=0.5)
    with pytest.raises(SystemExit, match="stayed at 0"):
        T2._policy(ckpts["plain"], quality=1.0)
    assert "offline_recap" not in T2._policy(ckpts["plain"]).info


def test_the_robot_never_runs_the_head(ckpts, monkeypatch):
    p = T2._policy(ckpts["grasp"])
    assert p.vla.jepa.grasp is not None
    x = call(p)
    monkeypatch.setattr(FR.GraspHead, "forward", lambda *_: pytest.fail("the head ran"))
    with torch.no_grad():
        for w in p.vla.jepa.grasp.parameters():
            w.fill_(float("nan"))
    assert np.array_equal(call(p), x) and np.isfinite(x).all()


# ---------- 6. the next change of the gripper ----------
def test_next_event():
    g = lambda *x: np.array(x, float)
    assert FR.next_event(g(1, 1, 1, 0, 0), 4) == 3 and FR.next_event(g(0, 0, 1, 1), 3) == 2          # closes, opens
    assert FR.next_event(g(1, 1, 1, 0), 2) is None and FR.next_event(g(1, 1, 1, 1), 3) is None        # too far, never
    assert FR.next_event(g(1, 0.45, 0.55, 0.3), 3) == 3 and FR.next_event(g(0, 0.55, 0.45, 0.7), 3) == 3          # a tremble around the middle is no change
    assert FR.next_event(g(1, 0, 1), 2) == 1 and FR.next_event(g(1), 0) is None


def by_hand(a, g, i, most):
    """The rows of one episode: (e, the sum of the arm's movements over i ... e - 1)."""
    for e in range(i + 1, min(i + most, len(g) - 1) + 1):
        if (g[i] > 0.5) != (g[e] > 0.5):
            return e, a[i:e, :6].astype(np.float64).sum(0)
    return None


@parametrize("name,most", [("bridge", 15), ("droid", 15), ("fractal", 9)])
def test_arms_that_act_in_movements(mix, name, most):
    """The sum of the recorded movements until the gripper changes, over the actions' own scale, for every row; both ways; 3 s are 15 rows at 5 Hz and 9 at 3 Hz."""
    f, seen, kinds = frames(mix, name), 0, set()
    fps = 5.0 if name == "bridge" else None
    ways = [False, True] if name != "bridge" else [False]
    for turned in ways:                    # the smoke episodes only close: once more with the gripper the other way round
        f = copy.copy(f)
        if turned:
            f.action = f.action.copy()
            f.action[:, 6] = 1 - f.action[:, 6]
        for i in range(0, len(f.ep), 1 if name != "bridge" else 3):
            s, L, j = int(f.row_start[i]), int(f.row_len[i]), int(f.frame[i])
            a = f.action[s:s + L]
            want, got = by_hand(a, a[:, 6], j, most), FR.event_target(f, i, 3.0, fps)
            assert (want is None) == (got is None), (name, i)
            if want is None:
                continue
            n = f.norm if name == "bridge" else f.norm_of[int(f.ep[i])]
            span = (n.a_hi - n.a_lo)[:6]
            span = np.where(span > 1e-8, span, 1.0)
            assert got[1].tolist() == [True] * 6 + [False] and got[0][6] == 0
            np.testing.assert_allclose(got[0][:6], np.clip(2 * want[1] / span, -30, 30), rtol=2e-3, atol=2e-3)
            kinds.add((bool(a[j, 6] > 0.5), want[0] - j > 8))
            seen += 1
    assert seen > 5 and (name == "bridge" or {far for _, far in kinds} == {False, True})          # some lie past the chunk's 8 steps; made-up Bridge changes too often for that
    assert name == "bridge" or {was for was, _ in kinds} == {False, True}   # closing and opening


def test_so100_relative_and_absolute(mix):
    """Targets that count from the state: inside the chunk it is the chunk's own number at the step before the change; further on the same formula. Absolute ones: the same
    movement on the absolute scale."""
    f = copy.copy(frames(mix, "so100_v1"))
    f.norm_of = {e: copy.deepcopy(n) for e, n in f.norm_of.items()}
    absolute = {i: FR.event_target(f, i, 3.0) for i in range(len(f.ep))}
    spans = {e: n.a_hi[:5] - n.a_lo[:5] for e, n in f.norm_of.items()}
    for n in f.norm_of.values():
        F.use_scale(n, SCALE)
    near = far = 0
    for i, old in absolute.items():
        got = FR.event_target(f, i, 3.0)
        s, L, j, ep = int(f.row_start[i]), int(f.row_len[i]), int(f.frame[i]), int(f.ep[i])
        g = f.norm_of[ep].action(f.action[s:s + L], f.state[i])[:, 6]
        e = next((e for e in range(j + 1, min(j + 15, L - 1) + 1) if (g[j] > 0.5) != (g[e] > 0.5)), None)
        assert (e is None) == (got is None) == (old is None)
        if e is None:
            continue
        assert got[1].tolist() == [True] * 5 + [False, False]          # slot 5 is empty on this arm
        move = f.action[s + e - 1, :5] - f.state[i, :5]
        np.testing.assert_allclose(got[0][:5], move / np.array(SCALE), atol=1e-4)
        np.testing.assert_allclose(old[0][:5], 2 * move / spans[ep], rtol=1e-3, atol=2e-3)
        if e - j <= 8:
            chunk, _ = f.chunk(i)
            np.testing.assert_allclose(got[0][:5], chunk[e - j - 1, :5], atol=1e-5)
            near += 1
        else:
            far += 1
    assert near and far


def test_two_arms_each_have_their_own(arms):
    """The left gripper closes half-way, the right one opens after a third: each arm's own slots, each counted from its own change."""
    kinds = set()
    for i in range(len(arms.ep)):
        s, L, j, n = int(arms.row_start[i]), int(arms.row_len[i]), int(arms.frame[i]), arms.norm_of[int(arms.ep[i])]
        got, a = FR.event_target(arms, i, 3.0), n.action(arms.action[s:s + L], arms.state[i])
        want = [next((e for e in range(j + 1, min(j + 15, L - 1) + 1) if (a[j, k] > 0.5) != (a[e, k] > 0.5)), None) for k in (6, 13)]
        kinds.add(tuple(e is not None for e in want))
        assert (got is None) == (want == [None, None])
        if got is None:
            continue
        assert got[1].tolist() == [want[0] is not None] * 6 + [False] + [want[1] is not None] * 6 + [False]
        c = copy.copy(n)
        c.action_clip = np.inf
        for e, at in zip(want, (slice(0, 6), slice(7, 13))):
            if e is not None:
                np.testing.assert_allclose(got[0][at], np.clip(c.action(arms.action[s + e - 1][None], arms.state[i])[0][at], -30, 30), atol=1e-4)
            else:
                assert not got[0][at].any()
    assert {(True, True), (False, False)} <= kinds and len(kinds) >= 3


@parametrize("kind", ["video_only", "human_pose", "value_only"])
def test_no_event_without_a_robots_demonstration(mix, kind):
    f = copy.copy(frames(mix, "droid"))
    rows = [i for i in range(len(f.ep)) if FR.event_target(f, i, 3.0) is not None]
    assert rows
    setattr(f, kind, True)
    assert all(FR.event_target(f, i, 3.0) is None for i in rows)


def test_not_across_rows_that_are_not_to_be_trained_on(mix, tmp_path):
    """skip_rows of the store and of the filter list, in packed rows: no event is taken that lies in or behind such a stretch."""
    f = copy.copy(frames(mix, "droid"))
    ep = int(f.ep[0])
    i = f.ep_start[ep] + 8          # the gripper closes at row 15
    assert FR.event_target(f, i, 3.0) is not None and FR.skipped_rows(f) == {}
    for cut, there in (((9, 11), False), ((15, 16), False), ((2, 8), True), ((16, 20), True), ((8, 9), False)):
        assert (FR.event_target(f, i, 3.0, skips={ep: [cut]}) is not None) == there, cut
    f.dir = tmp_path / "droid"
    (f.dir / "meta").mkdir(parents=True)
    t = pq.read_table(frames(mix, "droid").dir / "meta" / "episodes.parquet")
    pq.write_table(t.append_column("skip_rows", pa.array([[9, 11, 20, 22] if e == ep else [] for e in t["episode"].to_pylist()], pa.list_(pa.int64()))), f.dir / "meta" / "episodes.parquet")
    assert FR.skipped_rows(f) == {ep: [(9, 11), (20, 22)]}
    (tmp_path / "droid.csv").write_text(f"episode,keep,reasons,trim_start,trim_end,skip_rows\n{ep},yes,,0,0,3 5\n")
    f.opts = types.SimpleNamespace(filter_dir=str(tmp_path), filter_ignore=())
    assert FR.skipped_rows(f) == {ep: [(9, 11), (20, 22), (3, 5)]}
    f.opts = types.SimpleNamespace(filter_dir=str(tmp_path), filter_ignore=("human_done",))
    assert FR.skipped_rows(f) == {ep: [(9, 11), (20, 22)]}
    f.value_only = True
    assert FR.skipped_rows(f) == {}


def test_the_mirror_turns_it(mix):
    t = FR.Tagged(mix, settings(grasp_event_weight=0.1))
    k = mix.names.index("so100_v1")
    i = next(i for i in range(int(mix.offsets[k]), int(mix.offsets[k + 1])) if t.event(i) is not None)
    s, m = t.get(i, 5), SA.Mirror(t, 1.0, 0, lambda *_: None).get(i, 5)
    sign = np.array([-1, 1, 1, 1, -1, 1, 1], np.float32)
    assert np.array_equal(m["grasp_evt"], s["grasp_evt"] * sign) and np.array_equal(m["actions"], s["actions"] * sign) and np.array_equal(m["grasp_on"], s["grasp_on"])
    assert "a gripper opens or closes within 3 s" in t.events(n=32) and "grasp_evt" not in t.get(i)


# ---------- 7. the head ----------
def build(grasp=True, awake=True):
    torch.manual_seed(0)
    m = V.build(T2.LM, "2b", weights="random", tiny=True, seed=0, v2=TJ.S, jepa=dict(tokens=64, dim=J.TINY_DIM, look=True, **(dict(grasp=32) if grasp else {}))).eval()
    if awake and grasp:
        with torch.no_grad():
            m.jepa.grasp.mlp[2].weight.normal_(std=0.1, generator=torch.Generator().manual_seed(1))
            m.jepa.grasp.look.weight.normal_(std=0.1, generator=torch.Generator().manual_seed(2))
    return m


@fixture(scope="module")
def tagged(mix):
    """Four samples with an event (Bridge, Fractal, DROID, SO-100) as a batch of the model."""
    a = settings(grasp_event_weight=0.1)
    t = FR.Last(FR.Tagged(mix, a))
    data = FR.Samples(W.V2Samples(t, T2.prompter(), TJ.S, seed=0), t, a, 32)
    at = []
    for k in range(4):
        rows = range(int(mix.offsets[k]), int(mix.offsets[k + 1]))
        at.append(next(i for i in rows if t.src.event(i) is not None and mix.get(i)["has_video"]))
    return FR.Collate(W.collate)([data[(i, d)] for d, i in enumerate(at)])


def test_a_new_head_changes_no_other_weight():
    a, b = build(False).state_dict(), build(awake=False).state_dict()
    new = b.keys() - a.keys()
    assert new == {f"jepa.grasp.{k}" for k in ("norm.weight", "look.weight", "look.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias")}
    assert all(torch.equal(a[k], b[k]) for k in a) and list(b)[-7:] == sorted(new, key=list(b).index) and sum(b[k].numel() for k in new) < 0.05 * sum(v.numel() for v in b.values())


def test_the_loss_by_hand(tagged):
    pred, m = torch.randn(4, 32, generator=torch.Generator().manual_seed(0)), tagged["grasp_on"]
    use = torch.tensor([True, True, False, True])
    o = FR.grasp_terms(pred, dict(tagged, grasp_use=use, rows={}))
    each = [torch.nn.functional.smooth_l1_loss(pred[i][m[i]], tagged["grasp_evt"][i][m[i]]) for i in range(4)]
    zero = [torch.nn.functional.smooth_l1_loss(0 * pred[i][m[i]], tagged["grasp_evt"][i][m[i]]) for i in range(4)]
    assert float(o["grasp_sum"]) == pytest.approx(float(sum(each[i] for i in (0, 1, 3)))) and float(o["grasp_zero_sum"]) == pytest.approx(float(sum(zero[i] for i in (0, 1, 3)))) and o["grasp_used"] == 3


def test_gradients(tagged, enc):  # noqa: F811
    """The head's loss trains the head, the future rows and the action expert, and nothing of the LM, SigLIP, the projector, the quality token or the value expert. A sample
    that does not count, a slot without an event, and the velocities' values play no part."""
    m, b = build(), J.with_targets(tagged, enc)
    b["grasp_use"] = torch.tensor([True, True, True, False])

    def go(b):
        feats, img = W.image_tokens(m, b, True)
        return W.policy_terms(m, b, W.lm_inputs(m, b, img, torch.zeros(4)), feats, TJ.gen(3))
    g = TJ.grads(m, go(b)["grasp_sum"])
    assert {n.split(".")[0] for n in g} == {"jepa", "expert"} and {f"jepa.grasp.{k}" for k in ("look.weight", "mlp.0.weight", "mlp.2.weight")} | {"jepa.query", "jepa.place", "jepa.look.weight"} <= g.keys()
    other = dict(b, grasp_evt=b["grasp_evt"].clone())
    other["grasp_evt"][3] += 5
    other["grasp_evt"][0][~b["grasp_on"][0]] += 5
    h = TJ.grads(m, go(other)["grasp_sum"])
    assert all(torch.equal(g[k], h[k]) for k in g)
    none = go(dict(b, grasp_use=torch.zeros(4, dtype=torch.bool)))
    assert float(none["grasp_sum"].detach()) == 0 and none["grasp_used"] == 0 and TJ.grads(m, none["grasp_sum"]) == {}
    plain = go({k: v for k, v in b.items() if not k.startswith("grasp")})
    assert "grasp_sum" not in plain and all(float(plain[k]) == float(go(b)[k]) for k in ("flow_sum", "fast_sum", "jepa_sum"))


def test_it_learns(tagged, enc):  # noqa: F811
    """A few steps on one batch: far below the answer "no movement"."""
    m, b = build(awake=False).train(), dict(J.with_targets(tagged, enc), grasp_use=torch.ones(4, dtype=torch.bool))
    opt = torch.optim.AdamW([*m.jepa.parameters(), *m.expert.parameters()], lr=3e-3)
    with torch.no_grad():
        feats, img = W.image_tokens(m, b, False)
        emb = W.lm_inputs(m, b, img, torch.zeros(4))
    first = None
    for _ in range(150):
        o = W.policy_terms(m, b, emb, feats, TJ.gen(3))
        first = first or (float(o["grasp_sum"].detach()), float(o["grasp_zero_sum"]))
        opt.zero_grad()
        o["grasp_sum"].backward()
        opt.step()
    assert first[0] == pytest.approx(first[1]) and float(o["grasp_sum"].detach()) < 0.1 * first[1]


def test_samples_whose_rows_read_the_actions_are_left_out(tagged):
    b, seen = dict(tagged), dict(bidir=0, clean=0)
    for step in range(20):
        a = settings(jepa_bidir=0.5)
        two = J.bidir_rows(b, step, 0.5, 0)
        assert torch.equal(FR.use_rows(b, step, a), ~two)
        c = settings(jepa_clean_action=0.5)
        on = J.clean_rows(dict(b, jepa_open=torch.zeros(4, dtype=torch.bool)), step, 0.5, 0.5, 0)["jepa_clean"]
        assert torch.equal(FR.use_rows(b, step, c), ~on)
        seen["bidir"], seen["clean"] = seen["bidir"] + int(two.sum()), seen["clean"] + int(on.sum())
    assert all(20 < v < 60 for v in seen.values()) and FR.use_rows(b, 0, settings()).all()
    off = dict(b, action_mask=b["action_mask"] * torch.tensor([1, 0, 1, 1])[:, None])          # a failure, a wrong instruction: no action to learn
    assert FR.use_rows(off, 0, settings()).tolist() == [True, False, True, True]


# ---------- 8. whole runs ----------
SMALL = ("--steps", "4", "--val-every", "2", "--quality-start", "9", "--source-losses", "2", "--text-ratio", "0.25")
FULL = (*TJ.JEPA, *TH.ALL, "--jepa-bidir", "0", "--wrist", "1", "--two-backward", "1", "--flow-draws", "4", "--tau-strata", "1")
STATE = ("model", "opt", "eval_ema", "gen", "torch_rng", "v2")


def test_the_mix_cache_keeps_its_name(before):
    """Not one of the files that name it differs from the code before, and the options do not change it."""
    import mix_cache as MC
    files = lambda root: {str(p.relative_to(root.parent)): p.read_bytes() for pat in MC.CODE for p in root.parent.glob(pat)}
    old, new = files(before), files(HERE)
    assert old == new and len(new) > 100 and not {"02-base-vla/" + n for n in ("frontier.py", "jepa_future.py", "so100_aug.py", "sim_server.py", "train.py", "vla.py")} & set(new)
    print(f"{len(new)} files name the mix cache, all as before")
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)

    def name(root, *flags):
        p = subprocess.run([sys.executable, "-c", TJ.NAME, str(root), str(root.parent / "06-v2-data"), str(T2.DATA), "--v2-data", "v2_frames:source", *flags], env=T2.ENV,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    j = ("--no-video", "--jepa-future", "1")
    assert name(before) == name(HERE) and name(before, *j) == name(HERE, *j) == name(HERE, *j, *RECAP, *GRASP)


@parametrize("flags", [("--wrist", "1", "--two-backward", "1"), FULL])
def test_off_is_the_training_of_before(runs, before, flags):  # noqa: F811
    """Without the options, human video in the mix: every weight, average, optimiser state, random stream and log line of the code before them, and its checkpoint goes on here."""
    go, name = TH.humans(runs), str(len(flags))
    _, was, old = go(f"f-was-{name}", *SMALL, *flags, old=before)
    _, now, new = go(f"f-now-{name}", *SMALL, *flags)
    bad = differs(old, new)
    print(f"{sum(torch.is_tensor(v) for v in old['model'].values())} weights, {len(was)} log lines, {len(bad)} differences")
    assert set(STATE) <= old.keys() and bad == [] and [without(r) for r in was] == [without(r) for r in now] and len(was) > 6
    assert not set(FR.OFF) & set(old["args"]) and {k: new["args"][k] for k in FR.OFF} == FR.OFF and "recap" not in json.dumps(now) and "grasp" not in json.dumps(now)
    go(f"f-half-{name}", *SMALL, *flags, "--stop-at", "2", old=before)
    _, _, on = go(f"f-on-{name}", *SMALL, *flags, copy=f"f-half-{name}")
    assert all(differs(old[k], on[k]) == [] for k in ("model", "opt", "eval_ema"))


def test_a_run_with_both(runs, root):  # noqa: F811
    """Both options in the launch's kind of run: what it says and logs; a stop and a resume are the run without one, bit for bit; a resume does not change them silently."""
    go = TH.humans(runs)
    flags = (*SMALL, *FULL, "--data-root", root, "--batch", "8", "--text-batch", "8")
    out, rows, ck = go("both", *flags, *RECAP, *GRASP)
    assert "offline RECAP: " in out and "of the robot draws: " in out and "next grasp: a gripper opens or closes" in out and "two backward passes" in out and "| quality: " in out
    log = [r for r in rows if "recap_positive" in r]
    assert len(log) == 4 and all((r["grasp_evt_frac"] > 0) == ("grasp_evt_loss" in r) for r in log) and all(r["quality_mean"] == pytest.approx(r["recap_positive"] - r["recap_non_positive"], abs=2e-5) for r in log)
    hit = [r for r in log if "grasp_evt_loss" in r]          # a step of 8 samples may have none with an event
    assert len(hit) >= 2 and hit[0]["grasp_evt_loss"] == hit[0]["grasp_evt_zero"] and hit[-1]["grasp_evt_loss"] != hit[-1]["grasp_evt_zero"] and all(sum(r[k] for r in log) > 0 for k in ("recap_positive", "recap_non_positive", "recap_dropped"))
    assert "droid: 1 tasks, 1 quick of 4 demonstrations" in out
    by = [r["by_source"] for r in rows if "by_source" in r]
    assert by and all("grasp_evt" not in d for r in by for s, d in r.items() if s.startswith("holoassist")) and any("grasp_evt" in d for r in by for d in r.values())
    assert ck["model"]["jepa.grasp.mlp.2.weight"].abs().sum() > 0 and "jepa.grasp.mlp.2.weight" in ck["eval_ema"]["shadow"] and ck["model"]["v2.quality.2.weight"].abs().sum() > 0
    go("both-half", *flags, *RECAP, *GRASP, "--stop-at", "2")
    _, _, on = go("both-on", *flags, *RECAP, *GRASP, copy="both-half")
    bad = {k: differs(ck[k], on[k]) for k in ("model", "opt", "eval_ema", "gen")}
    assert not any(bad.values()), bad
    for kind, change, why in (("off", (), "offline_recap_frac=0.3, not 0; grasp_event_weight=0.1, not 0"), ("other", (*RECAP, "--offline-recap-drop", "0.1", *GRASP), "offline_recap_drop=0.3, not 0.1")):
        said = go(f"both-{kind}", *flags, *change, copy="both-half", fail=True)
        assert why in said and "--allow-resume-changes" in said


def test_a_checkpoint_gains_and_loses_the_head(runs):  # noqa: F811
    """With --allow-resume-changes a run without the options goes on with them, and back: every other weight is the checkpoint's, the head starts new, the optimiser fits."""
    flags = (*SMALL, *TJ.JEPA)
    _, _, half = runs("gain-half", *flags, "--stop-at", "2", **TJ.V2)
    assert "grasp_event_weight=0, not 0.1" in runs("gain-no", *flags, *GRASP, copy="gain-half", fail=True, **TJ.V2)
    out, _, on = runs("gain-on", *flags, *RECAP, *GRASP, "--allow-resume-changes", "--stop-at", "3", copy="gain-half", **TJ.V2)
    assert "the next grasp's head start new (7 weights)" in out and "WARNING --allow-resume-changes" in out and on["step"] == 3
    assert on["model"].keys() - half["model"].keys() == {k for k in on["model"] if k.startswith("jepa.grasp.")}
    out, _, back = runs("gain-back", *flags, "--allow-resume-changes", copy="gain-on", **TJ.V2)
    assert "the next grasp's head end here (7 weights)" in out and back["model"].keys() == half["model"].keys() and back["step"] == 4


def test_the_labels_alone_on_bridge_and_two_processes(runs):  # noqa: F811
    """--offline-recap-frac without --jepa-future, on Bridge alone; and both options on two processes: one process's shares, and nearly its losses."""
    out, rows, _ = runs("bridge-recap", "--steps", "2", "--val-every", "0", "--quality-start", "9", "--no-video", "--two-backward", "1", *RECAP)
    assert "offline RECAP: " in out and any("recap_positive" in r for r in rows)
    flags = ("--steps", "3", "--val-every", "0", "--quality-start", "9", *TJ.JEPA, *RECAP, *GRASP, "--jepa-bidir", "0.5", "--batch", "16", "--text-batch", "16")
    _, one, a = runs("one", *flags, **TJ.V2)
    _, two, b = runs("two", *flags, procs=2, **TJ.V2)
    keys = ("recap_positive", "recap_non_positive", "recap_dropped", "grasp_evt_frac")
    x, y = ([r for r in rows if "recap_positive" in r] for rows in (one, two))
    assert len(x) == len(y) == 3 and all(p[k] == q[k] for p, q in zip(x, y) for k in keys) and all(p["grasp_evt_loss"] == pytest.approx(q["grasp_evt_loss"], rel=1e-2) for p, q in zip(x, y))
    assert all(p["loss"]["fast"] == pytest.approx(q["loss"]["fast"], rel=1e-3) for p, q in zip(x, y)) and a["model"].keys() == b["model"].keys()


if __name__ == "__main__":
    code = pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]])
    shutil.rmtree(T2.TWO_ARMS.parent, ignore_errors=True)
    sys.exit(code)
