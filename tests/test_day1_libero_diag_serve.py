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
"""Tests of --drop-libero-grounding (data_quality.py; V2.md, section 5r), --diag-breakdown (flow_parts.py; 5s), and in sim_server.py the value expert's range and
--prefix-inpaint-steps (5d). Small random models and made-up data on the CPU.

  uv run tests/test_day1_libero_diag_serve.py

"Before" is the code of $OPI_DAY1_REF (default REF), the commit before these options.
"""
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import types
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "stages" / "02-base-vla"
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent), str(REPO / "stages" / "06-v2-data"), str(REPO / "stages" / "00-set-the-table" / "data")]
import data_quality as DQ  # noqa: E402
import flow_parts as FP  # noqa: E402
import imagetext_loader as IT  # noqa: E402
import jepa_future as J  # noqa: E402
import sim_server as SS  # noqa: E402
import smoke_data  # noqa: E402
import test_jepa_future as TJ  # noqa: E402
import test_jepa_human_weight as TH  # noqa: E402
import test_v2 as T2  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402
from test_jepa_future import differs, runs, without  # noqa: E402, F401

fixture, parametrize = pytest.fixture, pytest.mark.parametrize
REF = os.environ.get("OPI_DAY1_REF", "8bdb044")
RUN = ["--stage", "2b", "--recipe", "v2"]
DRAWS = 48_000_000          # the launch: 750,000 steps, 256 image-text samples every fourth
RECORDS = dict(bridge_grounding=2_026_540, robot_grounding=196_347, eo_grounding=91_416, spatial_large=483_613, vqa=112_426, captions=199_829)          # V2.md, section 2
KINDS = dict(bridge_grounding=("A", "bridge"), robot_grounding=("F", "robopoint"), eo_grounding=(None, None), spatial_large=("C", "clevr"), vqa=("D", "vqav2"), captions=("E", "ln"))


@fixture(scope="module")
def before(tmp_path_factory):
    return TJ.code_of(REF, tmp_path_factory.mktemp("before-day1"), "the commit before --drop-libero-grounding in OPI_DAY1_REF")


# ---------- 1. off ----------
def test_defaults():
    a = T.parse_args([*RUN])
    assert (a.drop_libero_grounding, a.diag_breakdown) == (0, 0) and "prefix_inpaint_steps" in SS.V2_FLAGS
    old = {k: v for k, v in vars(a).items() if k not in ("drop_libero_grounding", "diag_breakdown")}          # a checkpoint from before
    assert DQ.check_resume(a, old) == [] and DQ.text_mix(a) is IT.MIXES["2b-v2"] and DQ.text_mix(types.SimpleNamespace(mix="2a")) is IT.MIXES["2a"]


def test_the_mix_cache_keeps_its_name(before):
    """Not one of the files that name it differs from the code before, and the new options do not change it either."""
    import mix_cache as MC
    files = lambda root: {str(p.relative_to(root.parent)): p.read_bytes() for pat in MC.CODE for p in root.parent.glob(pat)}
    old, new = files(before), files(HERE)
    assert old == new and len(new) > 100, (len(old), len(new))
    assert not {"02-base-vla/" + n for n in ("data_quality.py", "flow_parts.py", "sim_server.py", "train.py", "vla.py")} & set(new)
    smoke_data.make_root(T2.DATA)
    smoke_data.make_v2_root(T2.DATA)

    def name(root, *flags):
        p = subprocess.run([sys.executable, "-c", TJ.NAME, str(root), str(root.parent / "06-v2-data"), str(T2.DATA), "--v2-data", "v2_frames:source", *flags], env=T2.ENV,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    assert name(before) == name(HERE) == name(HERE, "--drop-libero-grounding", "1", "--diag-breakdown", "1")


@parametrize("flags", [("--flow-draws", "4", "--tau-strata", "1", "--two-backward", "1", "--wrist", "1"), (*TJ.JEPA, *TH.ALL, "--wrist", "1", "--two-backward", "1")])
def test_off_and_the_diagnostics_are_the_training_of_before(runs, before, flags):  # noqa: F811
    """Without the options, and with --diag-breakdown 1: every weight, average, optimiser state, random stream and log line of the code before them. The second only adds flow_parts."""
    go, name = TH.humans(runs), str(len(flags))
    small = ("--steps", "4", "--val-every", "2", "--quality-start", "9", "--source-losses", "2", "--text-ratio", "0.25")
    _, was, old = go(f"d-was-{name}", *small, *flags, old=before)
    _, now, new = go(f"d-now-{name}", *small, *flags)
    out, seen, on = go(f"d-on-{name}", *small, *flags, "--diag-breakdown", "1")
    assert {"model", "opt", "gen", "torch_rng"} <= old.keys() and differs(old, new) == [] and [without(r) for r in was] == [without(r) for r in now] and len(was) > 6
    assert {k: new["args"][k] for k in ("drop_libero_grounding", "diag_breakdown")} == dict(drop_libero_grounding=0, diag_breakdown=0) and "flow_parts" not in json.dumps(now)
    assert differs(old, on) == []
    took = [r.pop("flow_parts") for r in seen if "flow_parts" in r]
    vals = [r["val_detail"].pop("flow_parts") for r in seen if "val_detail" in r]
    assert [without(r) for r in was] == [without(r) for r in seen]
    assert len(took) == 4 and len(vals) == 3 and "[parts 4] flow by part: " in out and "[val 4] flow by part: " in out
    assert all({"position", "rotation", "gripper"} <= set(v) and np.isfinite(list(v.values())).all() for v in vals)


# ---------- 2. --drop-libero-grounding ----------
class Records(IT.ImageTextRecords):
    def __init__(self, group, source):
        n = len(group)
        ids = pa.array(np.arange(n)).cast(pa.string())
        self.ids, self.turns = pa.chunked_array([ids]), pa.chunked_array([ids])
        self.group, self.source, self.task = np.array(group, object), np.array(source, object), np.array(["point"] * n, object)
        self.tar_code, self.offset, self.size = np.arange(n), np.arange(n) * 10, np.arange(n) + 1


def test_libero_records_go_and_the_others_stay_in_order():
    r = Records(["F", "F", "A", "F", "E", "F"], ["robopoint", "libero", "bridge", "libero", "ln", "refspatial"])
    r, n = DQ.drop_libero(r)
    assert n == 2 and len(r) == 4 and r.ids.to_pylist() == ["0", "2", "4", "5"] == r.turns.to_pylist() and r.offset.tolist() == [0, 20, 40, 50]
    assert r.source.tolist() == ["robopoint", "bridge", "ln", "refspatial"] and r.group.tolist() == ["F", "A", "E", "F"] and r.tar_code.tolist() == [0, 2, 4, 5]
    r2, n = DQ.drop_libero(r)
    assert n == 0 and r2 is r and len(r) == 4


def test_shares():
    """robot_grounding at exactly 0.079, the 0.006 on the others in proportion, everything still 1; MIXES itself is untouched."""
    a, was = T.parse_args([*RUN, "--drop-libero-grounding", "1"]), dict(IT.MIXES["2b-v2"])
    mix = DQ.text_mix(a)
    assert mix["robot_grounding"] == 0.079 and was["robot_grounding"] == 0.085 and list(mix) == list(was) and abs(sum(mix.values()) - 1) < 1e-12
    up = {n: mix[n] / was[n] for n in mix if n != "robot_grounding"}
    assert len(up) == 5 and max(up.values()) - min(up.values()) < 1e-12 and all(abs(u - 0.921 / 0.915) < 1e-12 for u in up.values())
    assert IT.MIXES["2b-v2"] == was


def launch_records():
    """As many records as the launch has in every bucket, LIBERO's 23,026 among them."""
    group, source = [], []
    for n, k in RECORDS.items():
        g, s = KINDS[n] if n != "eo_grounding" else (IT.POOL_GROUPS["eo_grounding"] if "eo_grounding" in IT.POOL_GROUPS else next(g for k_, g in IT.POOL_GROUPS.items() if "eo" in k_),
                                                     "eo_grounding" if "eo_grounding" in IT.POOL_GROUPS else next(k_ for k_ in IT.POOL_GROUPS if "eo" in k_))
        libero = 23_026 if n == "robot_grounding" else 0
        group += [g] * k
        source += ["libero"] * libero + [s] * (k - libero)
    return Records(group, source)


def test_no_bucket_over_22_passes_in_the_launch(capsys):
    r = launch_records()
    mix = lambda a: IT.mix_counts(r, DQ.text_mix(a))
    off, on = (T.parse_args([*RUN, "--drop-libero-grounding", x]) for x in "01")
    assert {n: c["records"] for n, c in mix(off).items()} == RECORDS
    r, n = DQ.drop_libero(r)
    assert n == 23_026 and "libero" not in set(r.source)
    w = IT.mix_weights(r, DQ.text_mix(on))
    share = {b: float(w[IT.bucket_mask(r, b)].sum()) for b in RECORDS}
    passes = {b: DRAWS * float(w[IT.bucket_mask(r, b)].max()) for b in RECORDS}
    assert abs(w.sum() - 1) < 1e-9 and abs(share["robot_grounding"] - 0.079) < 1e-9 and max(passes.values()) < 22, passes
    assert passes["robot_grounding"] == pytest.approx(21.88, abs=0.01) and passes["captions"] == pytest.approx(21.76, abs=0.01) and passes["vqa"] == pytest.approx(21.49, abs=0.01)
    said = "\n".join(DQ.text_passes(r, DQ.text_mix(on), DRAWS))
    assert "robot_grounding 0.0790 of the draws, 173,321 records, 21.9 times" in said and "WARNING" not in said
    said = "\n".join(DQ.text_passes(r, DQ.text_mix(off), DRAWS))          # the records gone and the share left as it was
    assert "WARNING robot_grounding: over the limit of 22 passes" in said and "23.5 times" in said


@parametrize("flags", [("--stage", "2a", "--recipe", "v2"), (*RUN, "--mix", "2b"), ("--stage", "2b")])
def test_libero_refused(flags, capsys):
    with pytest.raises(SystemExit):
        T.parse_args([*flags, "--drop-libero-grounding", "1"])
    assert "--drop-libero-grounding belongs to stage 2b with --mix 2b-v2" in capsys.readouterr().err


def test_everything_that_lists_the_draws_uses_the_same_shares():
    for f, n in (("train.py", 3), ("modal/v2_stage_reads.py", 1), ("modal/v2_loader_bench.py", 2)):
        s = (HERE / f).read_text()
        assert s.count("DQ.text_mix(a)") >= n and "mix_weights(recs, a.mix)" not in s and "mix_weights(text_recs, a.mix)" not in s and "mix_counts(text_recs, a.mix)" not in s, f


def test_a_run_without_libero(runs, tmp_path):  # noqa: F811
    """Whole runs on an index with LIBERO's records: the log says how many went, the checkpoint keeps the shares, and a resume that changes the flag must be meant."""
    smoke_data.make_root(T2.DATA)
    root = tmp_path / "data"
    shutil.copytree(T2.DATA, root, symlinks=True)
    f = root / "derived" / "imagetext" / "index.parquet"
    t = pq.read_table(f)
    rows = [i for i, (g, s) in enumerate(zip(t["group"].to_pylist(), t["split"].to_pylist())) if g == "F" and s == "train"]
    source, gone = t["source"].to_pylist(), rows[::2]
    for i in gone:
        source[i] = "libero"
    pq.write_table(t.set_column(t.schema.get_field_index("source"), "source", pa.array(source, t.schema.field("source").type)), f)
    small = ("--steps", "4", "--val-every", "4", "--text-ratio", "0.25", "--data-root", root)
    out, _, new = runs("l-on", *small, "--drop-libero-grounding", "1")
    line = next(x for x in out.splitlines() if x.startswith("image-text mix "))
    got = json.loads(line.split(": ", 1)[1])
    assert f"image-text records: {len(gone)} on LIBERO's scenes left out (--drop-libero-grounding); robot_grounding at 0.085 -> 0.079 of the image-text draws" in out
    assert got["robot_grounding"]["records"] == len(rows) - len(gone) and "image-text passes over " in out
    out, _, old = runs("l-off", *small)
    was = json.loads(next(x for x in out.splitlines() if x.startswith("image-text mix ")).split(": ", 1)[1])
    assert was["robot_grounding"]["records"] == len(rows) and "LIBERO" not in out and "image-text passes" not in out
    kept = lambda c: next(v["shares"] for v in c["args"].values() if isinstance(v, dict) and "shares" in v)
    assert kept(new) == DQ.text_mix(types.SimpleNamespace(mix="2b-v2", drop_libero_grounding=1)) and kept(old) == IT.MIXES["2b-v2"]
    runs("l-half", *small, "--stop-at", "2")
    said = runs("l-other", *small, "--drop-libero-grounding", "1", copy="l-half", fail=True)
    assert "drop_libero_grounding=0, not 1" in said


# ---------- 3. --diag-breakdown ----------
ROBOTS = dict(          # source: (its tag, its own slots, the slots of position, rotation, joints, gripper)
    bridge=("widowx", range(7), [0, 1, 2], [3, 4, 5], [], [6]),
    droid=("franka_droid", range(7), [0, 1, 2], [3, 4, 5], [], [6]),
    so100_v3=("so100", [0, 1, 2, 3, 4, 6], [], [], [0, 1, 2, 3, 4], [6]),
    yam_abc=("yam", range(14), [], [], [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], [6, 13]),
    agibot=("agibot_g1", range(14), [0, 1, 2, 7, 8, 9], [3, 4, 5, 10, 11, 12], [], [6, 13]),
    human1m_real=("human", [k for k in range(14) if k not in (6, 13)], [0, 1, 2, 7, 8, 9], [3, 4, 5, 10, 11, 12], [], []))


def batch(names, draws=1, seed=0, D=32):
    """(v, target, b) of samples from these sources: other movements in every arm, and masks with steps missing. The empty slots hold numbers that must not count."""
    g = torch.Generator().manual_seed(seed)
    B, C = len(names), V.CHUNK
    a, own, steps = torch.zeros(B, C, D), torch.zeros(B, D, dtype=torch.bool), torch.ones(B, C, dtype=torch.bool)
    for r, n in enumerate(names):
        own[r, list(ROBOTS[n][1])] = True
        for arm in range(2):
            a[r, :, 7 * arm:7 * arm + 6] = (0.9 if (r + arm + seed) % 2 else 0.05) * (2 * torch.rand(C, 6, generator=g) - 1)
        a[r, :, [6, 13]] = 1.0          # an open gripper is no movement
        if r % 3 == 1:
            steps[r, 5:] = False
            a[r, 5:, :6] = 1.5          # a large number in a step that does not count
    a = torch.where(own[:, None], a, torch.full_like(a, 1.9))
    if len(names) > 3:
        steps[3] = False                # a sample without actions
    v, target = (torch.randn(B, draws * C, D, generator=g) for _ in range(2))
    return v, target, dict(actions=a, action_mask=steps, action_dim_mask=own, source=list(names), embodiment=[ROBOTS[n][0] for n in names])


def by_hand(v, target, b, draws):
    """The same sums with loops, from the table of robots above."""
    out = {k: [0.0, 0.0] for k in FP.NAMES}
    err = ((v - target) ** 2).double().numpy()
    a, steps, own = b["actions"].numpy(), b["action_mask"].numpy(), b["action_dim_mask"].numpy()
    for r, n in enumerate(b["source"]):
        pos, rot, joints, grip = ROBOTS[n][2:]
        arms = [[k for k in range(7 * s, 7 * s + 6) if own[r, k]] for s in range(2)]
        for t in np.flatnonzero(steps[r]):
            e = np.mean([err[r, k * V.CHUNK + t] for k in range(draws)], 0)
            for name, slots in (("position", pos), ("rotation", rot), ("joints", joints), ("gripper", grip)):
                if len(slots):
                    out[name][0] += e[slots].mean()
                    out[name][1] += 1
            for arm in arms:
                if arm:
                    name = "moving" if np.abs(a[r][steps[r]][:, arm]).max() >= FP.MOVES else "still"
                    for k in (name, "two_arm_" + name) if arms[1] else (name,):
                        out[k][0] += e[arm].mean()
                        out[k][1] += 1
    return out


@parametrize("draws", [1, 4])
@parametrize("names", [("bridge",) * 4, ("bridge", "droid"), ("so100_v3",) * 5, ("yam_abc", "yam_abc"), ("agibot", "agibot", "agibot"), ("human1m_real",) * 2,
                       ("bridge", "so100_v3", "yam_abc", "droid", "agibot", "human1m_real", "so100_v3", "yam_abc")])
def test_parts_by_hand(names, draws):
    parts = FP.FlowParts(types.SimpleNamespace())
    want = {k: np.zeros(2) for k in FP.NAMES}
    for seed in range(3):          # three micro-batches
        v, target, b = batch(names, draws, seed)
        parts.add(v.requires_grad_(), target, b, draws)
        assert not parts.sums.requires_grad and v.grad is None
        for k, x in by_hand(v.detach(), target, b, draws).items():
            want[k] += x
    got = parts.take()
    assert parts.sums is None and parts.take() == [0.0] * (2 * len(FP.NAMES))
    for i, k in enumerate(FP.NAMES):
        assert got[2 * i:2 * i + 2] == pytest.approx(want[k].tolist(), rel=1e-5), k
    m = FP.means(got)
    single = not any(len(ROBOTS[n][1]) > 7 for n in names)
    assert {k for k in FP.NAMES if want[k][1]} == set(m) - {"moving_share"} and single == ("two_arm_moving" not in m and "two_arm_still" not in m)
    assert m["moving_share"] == pytest.approx(want["moving"][1] / (want["moving"][1] + want["still"][1]), abs=1e-4)


def test_which_robots_act_in_joints():
    from convert import ROTATIONS
    from sources import SOURCES
    joints = {n for n in SOURCES if FP.in_joints(n)}
    assert {"so100_v1", "so100_v2", "so100_v3", "armnetbench", "yam_abc", "yam_molmoact", "raiden_teleop", "fineart", "galaxea", "robocolosseum_yam"} <= joints
    assert not {"bridge", "droid", "fractal", "agibot", "habit", "human1m_real"} & joints and {SOURCES[n].embodiment for n in joints}.isdisjoint(ROTATIONS)
    assert FP.in_joints("so100_v3+reason") and not FP.in_joints("demo", "widowx") and not FP.in_joints("practice", "widowx") and FP.in_joints("a new set", "so101")


def test_an_empty_slot_is_in_no_part():
    """SO-100's slot 5 and the padding behind the arms: whatever error stands there, the parts are the same."""
    v, target, b = batch(("so100_v3", "bridge"))
    sums = []
    for add in (0.0, 1e4):
        x = v + add * ~b["action_dim_mask"][:, None]
        p = FP.FlowParts(types.SimpleNamespace())
        p.add(x, target, b)
        sums.append(p.take())
    assert sums[0] == sums[1]


@parametrize("draws,more", [(1, ()), (4, ()), (4, ("--quality-start", "9", "--two-backward", "1", "--no-video"))])
def test_the_parts_are_the_flow_loss(runs, draws, more):  # noqa: F811
    """On one arm in poses, (3 position + 3 rotation + gripper) / 7 is the logged flow loss, in training and in validation, and the moving and still arms share it out."""
    _, log, _ = runs(f"p-{draws}-{len(more)}", *TJ.SMALL, "--diag-breakdown", "1", "--flow-draws", draws, *more)
    train = [(r["loss"]["flow"], r["flow_parts"]) for r in log if "flow_parts" in r]
    vals = [(r["val"]["flow"], r["val_detail"]["flow_parts"]) for r in log if "val_detail" in r]
    assert len(train) == 4 and len(vals) == 3
    for flow, p in train + vals:
        assert "joints" not in p and (3 * p["position"] + 3 * p["rotation"] + p["gripper"]) / 7 == pytest.approx(flow, abs=3e-5)
        arm = p["moving_share"] * p.get("moving", 0) + (1 - p["moving_share"]) * p.get("still", 0)
        assert arm == pytest.approx((p["position"] + p["rotation"]) / 2, abs=3e-4)


def test_only_the_steps_with_a_line(runs):  # noqa: F811
    _, log, _ = runs("p-every", *TJ.SMALL, "--diag-breakdown", "1", "--log-every", "3")
    assert [r["step"] for r in log if "flow_parts" in r] == [r["step"] for r in log if "lrs" in r] == [3, 4]


def test_two_processes(runs):  # noqa: F811
    """The parts are summed over both, in the step and in a validation that both measure: they still make up the logged flow loss."""
    _, log, _ = runs("p-two", *TJ.SMALL, "--diag-breakdown", "1", "--parallel-val", "1", procs=2)
    got = [(r["loss"]["flow"], r["flow_parts"]) for r in log if "flow_parts" in r] + [(r["val"]["flow"], r["val_detail"]["flow_parts"]) for r in log if "val_detail" in r]
    assert len(got) >= 6
    for flow, p in got:
        assert (3 * p["position"] + 3 * p["rotation"] + p["gripper"]) / 7 == pytest.approx(flow, abs=3e-5)


def test_no_gradient_changes():
    """flow_terms with the parts on: the same loss, the same gradients, the same random numbers."""
    m = T2.wake(T2.build())
    v, target, b = batch(("bridge", "so100_v3", "yam_abc", "bridge"), 4)
    m.flow_draws = 4
    velocity = torch.nn.Linear(32, 32)
    m.jepa, m.action_velocity = None, lambda ctx, x, tau, b: velocity(x)
    out = []
    for on in (None, False, True):
        if on is not None:
            parts = FP.FlowParts(m)
            parts.on = on
        velocity.zero_grad()
        g = torch.Generator().manual_seed(3)
        o = m.flow_terms(None, dict(b), g)
        o["flow_sum"].backward()
        out.append((o["flow_sum"].detach(), o["flow_n"], velocity.weight.grad.clone(), velocity.bias.grad.clone(), g.get_state()))
        assert (m.flow_parts is not None and m.flow_parts.sums is not None) == (on is True)
    assert differs(out[0], out[1]) == [] and differs(out[0], out[2]) == []


@parametrize("flags", [("--stage", "2a", "--recipe", "v2"), ("--stage", "2b")])
def test_diag_refused(flags, capsys):
    with pytest.raises(SystemExit):
        T.parse_args([*flags, "--diag-breakdown", "1"])
    assert "--diag-breakdown belongs to stage 2b with --recipe v2" in capsys.readouterr().err


# ---------- 4. the server ----------
ARM = dict(state=[[-100.0] * 5, [100.0] * 5], gripper_state=[0.0, 100.0], gripper_action=[0.0, 100.0])
SO101 = dict(robot="so101", so100_arm="degrees")


@fixture(scope="module")
def ckpts(tmp_path_factory):
    """{kind: (file, server flags)}: a plain run v2, one with --jepa-look for the SO-101, whose targets count from the state, and a v1 one."""
    smoke_data.make_root(T2.DATA)
    d, v2 = tmp_path_factory.mktemp("day1"), dict(lm=T2.LM, stage="2b", tiny=True, **SS.RANDOM_V2)
    so = dict(wrist=1, wrist_dropout=0.15, wrist_layout=W.WRIST_LAYOUT, jepa_future=1, jepa_tokens=64, jepa_model=J.DEFAULT_MODEL, jepa_look=1, jepa_bidir=0.5, video=False,
              no_video=True, video_all=1, so100_relative=True, so100_scale=[58, 98.2, 94.1, 67.9, 61.5], so100_degrees=[1.1, 1.0, 0.968, 0.95, 1.6], so100_arm=dict(old=ARM, new=ARM),
              fast_settings=None)
    made = dict(v2=(T2.wake(T2.build()), v2, {}), so101=(T2.wake(TJ.build(awake=True)), v2 | so, SO101),
                v1=(V.build(T2.LM, "2b", weights="random", tiny=True, seed=0), dict(lm=T2.LM, stage="2b", tiny=True), {}))
    out = {}
    for k, (m, args, flags) in made.items():
        torch.save(dict(model=m.state_dict(), args=args, step=7), d / f"{k}.pt")
        out[k] = (d / f"{k}.pt", flags)
    return out


def policy(ckpts, kind, **kw):
    file, flags = ckpts[kind]
    return T2._policy(file, **{**flags, **kw})


def made_up(p, k=0, state=None):
    """act_v2's arguments for a made-up call."""
    rng = np.random.default_rng(k)
    pic = lambda *n: rng.integers(0, 256, (*n, V.IMAGE_SIDE, V.IMAGE_SIDE, 3), dtype=np.uint8)
    w = len(p.dim_mask)
    s = np.array([0.30, 0.02, 0.07, 0.05, -0.10, 0.20, 1.0], np.float32) if not isinstance(p.norm, SS.RobotNorm) else np.array([5, -20, 30, 10, -5, 0, 40], np.float32)
    return dict(image=pic(), state_raw=s if state is None else state, instruction="Put the carrot on the plate.", noise=rng.standard_normal((V.CHUNK, w)).astype(np.float32),
                past_images=pic(5), past_valid=np.arange(5) >= 2, episode="e", step=0)


@fixture
def reads(monkeypatch):
    """What score_chunks was given and what the value expert then read, for every call."""
    seen, plain, forward = dict(given=[], read=[]), W.score_chunks, W.ValueExpert.forward
    monkeypatch.setattr(W, "score_chunks", lambda vla, b, emb, x: (seen["given"].append(x.clone()), plain(vla, b, emb, x))[1])
    monkeypatch.setattr(W.ValueExpert, "forward", lambda self, ctx, x, *a, **k: (seen["read"].append(x.clone()), forward(self, ctx, x, *a, **k))[1])
    return seen


@parametrize("kind", ["v2", "so101", "v1"])
def test_the_server_of_before(ckpts, before, kind):
    """Without the options: every number sent to the robot and /info, from the server before and from this one. Q differs only where a chunk lies outside the range."""
    spec = importlib.util.spec_from_file_location("sim_server_day0", before / "sim_server.py")
    old = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    spec.loader.exec_module(old)
    sys.path[:] = path
    file, flags = ckpts[kind]
    a = dict(random=None, ckpt=str(file), ema=False, tiny=False, device="cpu", precision="fp32", flow_steps=4, data_root=None, center_crop=1.0,
             stats=str(T2.DATA / "datasets" / "bridge_jpeg" / "meta" / "stats.json"), **{**dict.fromkeys(SS.V2_FLAGS), **flags})
    was, now = old.Policy(types.SimpleNamespace(**a)), SS.Policy(types.SimpleNamespace(**a))
    assert "prefix_inpaint_steps" not in old.V2_FLAGS and {k: v for k, v in was.info.items() if k != "load_seconds"} == {k: v for k, v in now.info.items() if k != "load_seconds"}
    for k in range(3):
        c = made_up(now, k) if kind != "v1" else {x: y for x, y in made_up(types.SimpleNamespace(dim_mask=np.ones(7), norm=None), k).items()
                                                  if x in ("image", "state_raw", "instruction", "noise")}
        x, y = (p.act_v2(**c) if kind != "v1" else p.act(**c) for p in (was, now))
        assert list(x) == list(y)
        inside = np.abs(x["chunk_norm"][:, :6]).max() <= 2 and 0 <= x["chunk_norm"][:, 6].min() and x["chunk_norm"][:, 6].max() <= 1
        for f in x:
            assert f == "seconds" or (f == "scores" and not inside) or np.array_equal(x[f], y[f], equal_nan=x[f].dtype.kind == "f"), f


def test_in_range():
    x = torch.randn(3, V.CHUNK, 32, generator=torch.Generator().manual_seed(0)) * 5
    y = SS.in_range(x, 2.0)
    arm = [k for k in range(32) if k not in (6, 13)]
    assert torch.equal(y[..., arm], x[..., arm].clamp(-2, 2)) and torch.equal(y[..., [6, 13]], x[..., [6, 13]].clamp(0, 1))
    assert torch.equal(SS.in_range(y, 2.0), y) and torch.isnan(SS.in_range(torch.full((1, 7), float("nan")), 1.0)).all()
    assert SS.in_range(torch.full((2, 7), 9.0), 1.0)[0].tolist() == [1.0] * 7 and W.GRIP_SLOTS == (6, 13)


@parametrize("kind", ["v2", "so101"])
@parametrize("cfg", [1.0, 6.0])
def test_q_reads_what_would_be_executed(ckpts, reads, kind, cfg):
    """The value expert gets every draw cut to the range, the draws themselves stay as the flow made them, and the pick is the best of those."""
    p = policy(ckpts, kind, best_of=4, cfg_scale=cfg)
    plain = p.vla.action_velocity
    p.vla.action_velocity = lambda *a: 4 * plain(*a) - 3          # a model that leaves the range
    out = p.act_v2(**made_up(p))
    given, read = reads["given"][-1], reads["read"][-1]
    assert given.shape == read.shape == (4, V.CHUNK, 32) and torch.equal(read, SS.in_range(given, 2.0)) and not torch.equal(read, given)
    assert np.array_equal(out["chunk_norm"], given[int(out["best"]), :, :7].numpy()) and int(out["best"]) == int(out["scores"].argmax())
    state = made_up(p)["state_raw"]          # and it is the chunk the robot gets: cut before or after, the same units come out
    assert np.array_equal(p.chunk_v2(read[int(out["best"]), :, :7].numpy(), state), out["chunk_raw"])


def test_q_in_range_is_as_before(ckpts, reads):
    p = policy(ckpts, "v2", best_of=3)
    p.vla.action_velocity = lambda ctx, x, tau, b: (x - 0.5) / tau[:, None, None]          # every draw ends at 0.5
    p.act_v2(**made_up(p))
    assert torch.equal(reads["given"][-1], reads["read"][-1])


def steps_of(p):
    """Every (x, tau) that the served flow asks the model about, in front of the model's own step."""
    seen, plain = [], p.vla.action_velocity

    def velocity(ctx, x, tau, b):
        seen.append((x.clone(), float(tau[0])))
        return plain(ctx, x, tau, b)
    p.vla.action_velocity = velocity
    return seen


@parametrize("more", [dict(), dict(best_of=3), dict(cfg_scale=3.0), dict(tts_n=4), dict(tts_n=4, tts_pick="cluster"), dict(best_of=3, cfg_scale=2.0)])
@parametrize("k,n", [(1, 1), (3, 3), (3, 6), (4, 2)])
def test_prefix_on_the_path(ckpts, more, k, n):
    """At every Euler step the first steps are (1 - t) tail + t noise, they end on the tail, and the other steps are made anew around them."""
    p = policy(ckpts, "v2", prefix_inpaint_steps=k, **more)
    c, take = made_up(p), min(k, n)
    free = p.act_v2(**c)
    tail = p.act_v2(**made_up(p, 1))["chunk_raw"][-n:]
    seen = steps_of(p)
    out = p.act_v2(**c, prev_tail=tail)
    assert free["inpainted"] == 0 and out["inpainted"] == take and p.info["v2"]["prefix_inpaint_steps"] == k
    noise, first = p.noises(c["noise"]), torch.zeros(take, 32)
    first[:, :7] = torch.from_numpy(p.norm.action(tail[:take]))
    assert len(seen) == p.flow_steps * (2 if "cfg_scale" in more else 1) and seen[0][1] == 1
    for x, t in seen:
        assert torch.allclose(x[:, :take], (1 - t) * first + t * noise[:, :take], atol=2e-6), t
    assert np.abs(out["chunk_norm"][:take] - first[:, :7].numpy()).max() < 2e-6 and np.abs(out["chunk_raw"][:take] - tail[:take]).max() < 1e-5
    assert not np.array_equal(out["chunk_norm"][take:], free["chunk_norm"][take:])          # the others read them (a random model, so only a little)
    assert "action_velocity" in vars(p.vla)
    again = p.act_v2(**c)                                                                              # and the next call without one is an ordinary one
    assert np.array_equal(again["chunk_raw"], free["chunk_raw"]) and again["inpainted"] == 0


def test_prefix_restores_the_model(ckpts):
    p = policy(ckpts, "v2", prefix_inpaint_steps=2)
    tail = np.zeros((2, 7), np.float32)
    p.act_v2(**made_up(p), prev_tail=tail)
    assert "action_velocity" not in vars(p.vla)
    with pytest.raises(RuntimeError, match="stop"), SS.inpainted(p.vla, torch.zeros(1, 32)):
        raise RuntimeError("stop")
    assert "action_velocity" not in vars(p.vla)


def test_prefix_of_relative_targets(ckpts):
    """An SO-101 whose targets count from the state: the tail holds joint angles, so after the arm has moved the same angles come back, though their normalised numbers are others."""
    p = policy(ckpts, "so101", prefix_inpaint_steps=3)
    s0 = np.array([5, -20, 30, 10, -5, 0, 40], np.float32)
    s1 = s0 + np.array([4, 6, -5, 3, 2, 0, 10], np.float32)
    was = p.act_v2(**made_up(p, 1, s0))
    tail = was["chunk_raw"][4:]
    out = p.act_v2(**made_up(p, 2, s1), prev_tail=tail)
    on = [0, 1, 2, 3, 4, 6]
    assert np.abs(out["chunk_raw"][:3, on] - tail[:3, on]).max() < 1e-3 and np.abs(out["chunk_norm"][:3, :5] - was["chunk_norm"][4:7, :5]).max() > 0.02
    assert np.all(out["chunk_norm"][:, 5] == 0)          # the empty slot


def test_prefix_off_and_refused(ckpts):
    p, zero = policy(ckpts, "v2"), policy(ckpts, "v2", prefix_inpaint_steps=0)
    a, b = p.act_v2(**made_up(p)), zero.act_v2(**made_up(p))
    assert list(a) == list(b) and "inpainted" not in a and "prefix_inpaint_steps" not in p.info["v2"] and all(np.array_equal(a[k], b[k]) for k in a if k != "seconds")
    with pytest.raises(ValueError, match="--prefix-inpaint-steps above 0"):
        p.act_v2(**made_up(p), prev_tail=np.zeros((2, 7), np.float32))
    for k in (-1, V.CHUNK, 99):
        with pytest.raises(SystemExit, match="--prefix-inpaint-steps"):
            policy(ckpts, "v2", prefix_inpaint_steps=k)
    with pytest.raises(SystemExit, match="need a run-v2 checkpoint"):
        policy(ckpts, "v1", prefix_inpaint_steps=2)
    on = policy(ckpts, "v2", prefix_inpaint_steps=2)
    for bad in (np.zeros(7), np.zeros((2, 14)), np.full((2, 7), np.nan), np.full((1, 7), np.inf)):
        with pytest.raises(ValueError, match="prev_tail must be"):
            on.act_v2(**made_up(on), prev_tail=bad)
    empty = on.act_v2(**made_up(on), prev_tail=np.zeros((0, 7), np.float32))          # nothing was left of the last chunk
    assert empty["inpainted"] == 0 and np.array_equal(empty["chunk_raw"], a["chunk_raw"])


def test_prefix_with_the_compiled_flow(ckpts):
    tail = np.tile(np.array([0.004, -0.002, 0.003, 0.01, 0.0, -0.02, 1], np.float32), (3, 1))
    plain, fast = policy(ckpts, "v2", prefix_inpaint_steps=3), policy(ckpts, "v2", prefix_inpaint_steps=3, compile_flow=1, skip_unused_value=1)
    assert fast.info["compile_flow"]["on"]
    x, y = (p.act_v2(**made_up(plain), prev_tail=tail) for p in (plain, fast))
    assert np.abs(x["chunk_norm"] - y["chunk_norm"]).max() < 5e-4 and y["inpainted"] == 3 and np.abs(y["chunk_raw"][:3] - tail).max() < 1e-5
    assert fast.vla.action_velocity is fast.flow and fast.flow.compiled_steps >= fast.flow_steps and fast.flow.plain_steps == 0


def test_prefix_over_http(ckpts):
    p = policy(ckpts, "v2", prefix_inpaint_steps=2)
    srv = SS.Server(("localhost", 0), SS.make_handler(p))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = made_up(p)
    body = dict(image=c["image"], state=c["state_raw"], instruction=c["instruction"], noise=c["noise"], past_images=c["past_images"], past_valid=c["past_valid"], episode="e", step=0)

    def ask(**more):
        r = urllib.request.Request(f"http://localhost:{srv.server_address[1]}/act", data=SS.npz_bytes({**body, **more}))
        with urllib.request.urlopen(r, timeout=60) as f:
            return dict(np.load(io.BytesIO(f.read())))
    try:
        tail = ask()["chunk_raw"][4:]
        got = ask(prev_tail=tail)
        assert got["inpainted"] == 2 and np.abs(got["chunk_raw"][:2] - tail[:2]).max() < 1e-5
        with pytest.raises(urllib.error.HTTPError) as e:
            ask(prev_tail=tail[:, :3])
        assert e.value.code == 500 and b"prev_tail must be" in e.value.read()
    finally:
        srv.shutdown()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *sys.argv[1:]]))
