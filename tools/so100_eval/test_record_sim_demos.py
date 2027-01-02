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
#   "mujoco==4.2.0",
#   "av==19.1.0",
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
"""Tests of record_sim_demos.py on the CPU: the demos as finetune.py reads them, and the whole way from them to a score: finetune.py with a tiny random
model, the real sim_server.py as its own process, so100_sim_eval.py on layouts that were not recorded.

  uv run --python 3.12 tools/so100_eval/test_record_sim_demos.py      # needs the Qwen3 tokenizer in the Hugging Face cache, as test_so100_sim_eval.py

The MuJoCo cases are skipped when the arm's files are not there: so100_env.py --fetch gets them.
"""
import contextlib
import io
import json
import subprocess
import sys
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "so100_kit")]
import test_so100_sim_eval as T  # noqa: E402  (it puts the stages' folders on the path)
import finetune as FT  # noqa: E402
import record_sim_demos as R  # noqa: E402
import lerobot_io  # noqa: E402
import sim_server as SS  # noqa: E402
import so100_client as C  # noqa: E402
import v2 as W  # noqa: E402

fixture = pytest.fixture
E, M, backends, parametrize, ckpt = T.E, T.M, T.backends, T.parametrize, T.ckpt          # ckpt: the tiny checkpoints, a fixture
HELD = 100                                       # the first layout of the score


def record(out, *more):
    return R.main(["--out", str(out), "--backend", "stub", *map(str, more)])


def read(root, **kw):
    """(finetune.py's demos, what it printed); a warning is an error."""
    said = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(said):
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ResourceWarning)          # lerobot_io.py leaves closing its small files to Python
        return FT.read_demos(Path(root), C.JointMap(), **kw), said.getvalue()


@backends
@parametrize("units", R.UNITS)
def test_finetune_reads_what_the_arm_did(tmp_path, backend, units):
    """finetune.py's demos are the episodes, step for step: the state the arm was in, the target it was then given and the two pictures the evaluator would
    have sent, without a warning. The commands played again give the same states and do the task."""
    said = record(tmp_path / "d", "--episodes", 3, "--layout-start", 5, "--units", units, "--backend", backend)
    assert said["layouts"] == [5, 6, 7] and said["left_out"] == [] and said["next_layout"] == 8 and said == json.loads((tmp_path / "d" / "meta" / "sim_record.json").read_text())
    demos, told = read(tmp_path / "d", units=units)
    assert told == f"front camera observation.images.front, wrist camera observation.images.wrist; joints in {units}\n"
    assert len(demos) == 3 and {d.task for d in demos} == {FT.normalise_instruction(E.TASKS["cube_in_bowl"].text)} and {d.step for d in demos} == {1}
    env = E.make_env(backend, "cube_in_bowl", units=units)
    for d, lid in zip(demos, said["layouts"]):
        assert len(d.state) == len(d.action) == len(d.front) == len(d.wrist) > 40
        obs = env.reset(lid)
        script = env.units.from_degrees(E.expert("cube_in_bowl", env.layout))
        assert np.allclose(d.action, script[np.minimum(np.arange(len(d.action)), len(script) - 1)], atol=1e-4)
        for i in range(len(d.state)):
            assert not env.progress.success and np.allclose(obs["state"], d.state[i], atol=0.02), i          # the Parquet file holds float32
            if i % 10 == 0:
                for data, cam in ((d.front[i], "front"), (d.wrist[i], "wrist")):
                    assert np.abs(FT.picture(data).astype(int) - FT.picture(FT.jpeg(M.shrink(obs[cam])))).mean() < 0.2
                    assert FT.picture(data).shape == (256, 256, 3) and FT.picture(data).std() > 5
            obs = env.step(d.action[i])
        assert env.progress.success and not env.clipped
        assert not np.array_equal(d.front[0], d.wrist[0])
    env.close()


def test_pictures_are_the_evaluators_own(tmp_path):
    """Lossless in the file: bit for bit what the server gets from so100_sim_eval.py, in RGB."""
    record(tmp_path / "d", "--episodes", 1)
    ds = lerobot_io.LeRobotSet(tmp_path / "d")
    t, obs = ds.table(0, list(R.CAMERAS)), E.StubEnv("cube_in_bowl").reset(0)
    for column, cam in R.CAMERAS.items():
        im = Image.open(io.BytesIO(t[column][0].as_py()["bytes"]))
        assert im.mode == "RGB" and np.array_equal(np.asarray(im), M.shrink(obs[cam]))
    info, n = ds.info, len(t)
    assert (info["fps"], info["total_episodes"], info["total_frames"], info["codebase_version"]) == (5, 1, n, "v2.1")
    whole = R.pq.read_table(ds.data_path(0))
    assert set(whole.column_names) == set(info["features"]) and np.allclose(whole["timestamp"].to_numpy(), np.arange(n) / 5)


def test_samples_are_the_rows_the_evaluator_executes(tmp_path):
    """The training target of a step is the chunk that so100_sim_eval.py executes from that step on, no row early or late; through the policy's own numbers
    and back it is the same, and only shoulder_lift is turned over, once, on the way in and on the way out. At 20 Hz a row is its window's last command."""
    for hz in (5, 20):
        record(tmp_path / str(hz), "--episodes", 2, "--hz", hz)
        demos, _ = read(tmp_path / str(hz))
        norm = SS.RobotNorm.new_arm("degrees", dict(new=FT.own_arm(demos, T.ARM["new"], "degrees", None)), ",".join(map(str, T.SCALE)), 5.0, 2.0)
        data, step = FT.Samples(demos, norm, None, dict(wrist=1), "so101"), hz // 5
        assert list(norm.turn) == [1]
        for k in (0, len(data) // 3, len(data) - 1):
            (e, o, r), (state, want, ok) = data.starts[k], data.chunk(k)
            d = demos[e]
            at = [o + (r + j) * step + step - 1 for j in range(8)]
            assert np.allclose(state, E.wire(d.state[o + r * step]), atol=1e-5)
            assert np.allclose(want[ok], [E.wire(d.action[min(i, len(d.action) - 1)]) for i in np.array(at)[ok]], atol=1e-5)
            raw = data.raw(k)
            back = E.unwire(norm.action_inverse(raw["actions"], state))
            assert np.allclose(back[:, :5], E.unwire(want)[:, :5], atol=1e-3) and np.abs(back[:, 5] - want[:, 6]).max() < 1
            moved = np.abs(want[:, :5] - state[:5]) > 0.5
            sign = np.sign(raw["actions"][:, :5]) * np.sign(want[:, :5] - state[:5])
            assert all((sign[:, j][moved[:, j]] == (-1 if j == 1 else 1)).all() for j in range(5))
            if hz == 5:
                plan = M.Plan()
                plan.add(r, E.unwire(want))
                assert np.allclose(plan.now(r), d.action[r], atol=1e-4)


def test_failed_episodes_are_left_out(tmp_path):
    """A layout on which the hand fails is skipped and the next one tried; --no-only-success keeps it; a hand that never succeeds stops the run unfinished."""
    good = E.expert
    lazy = lambda bad: lambda task, lay, hz=5.0: np.tile(lay["arm"], (5, 1)) if lay["layout"] in bad else good(task, lay, hz)
    with mock.patch.object(E, "expert", lazy({1, 3})):
        said = record(tmp_path / "a", "--episodes", 3)
        assert said["layouts"] == [0, 2, 4] and said["left_out"] == [1, 3] and said["next_layout"] == 5 and len(read(tmp_path / "a")[0]) == 3
        said = record(tmp_path / "b", "--episodes", 2, "--no-only-success")
        assert said["layouts"] == [0, 1] and said["left_out"] == [] and len(read(tmp_path / "b")[0][1].state) == 150
    with mock.patch.object(E, "expert", lazy(range(99))), pytest.raises(SystemExit, match="not set up right"):
        record(tmp_path / "c", "--episodes", 1)
    with pytest.raises(SystemExit, match="no LeRobot dataset"):
        read(tmp_path / "c")


def test_refusals(tmp_path):
    (tmp_path / "x").write_text("mine")
    for argv in ([tmp_path], [tmp_path / "x"]):
        with pytest.raises(SystemExit, match="there already"):
            record(*argv)
    for bad in (["--hz", 30], ["--hz", 7], ["--hz", 0], ["--episodes", 0], ["--layout-start", -1], ["--units", "old"]):
        with pytest.raises(SystemExit):
            record(tmp_path / "new", *bad)
    assert not (tmp_path / "new").exists()


@fixture(scope="module")
def tuned(ckpt, tmp_path_factory):
    """(the demos' folder, finetune.py's output folder): 12 demos, three steps of a tiny random model."""
    d = tmp_path_factory.mktemp("tuned")
    record(d / "demos")
    argv = ["--ckpt", ckpt / "wrist.pt", "--data", d / "demos", "--out", d / "arm", "--steps", 3, "--batch", 4, "--device", "cpu", "--flow-steps", 2, "--workers", 0]
    assert FT.main([str(x) for x in argv]) == 0
    return d / "demos", d / "arm"


@backends
def test_tuned_policy_does_the_task(tuned, backend):
    """policy.pt in the server, its model replaced by one that answers as the demos teach: with the range of this arm that finetune.py wrote into the file the
    chunks come back whole and do the task on layouts that were not recorded. The jaws open and shut as far as they must, and the shoulder turns the right way."""
    pol = T.policy(tuned[1] / "policy.pt")
    assert pol.v2.value is None and pol.info["so100_finetune"]["demos"] == 10
    env = E.make_env(backend, "cube_in_bowl")
    with T.Serving(pol) as c, mock.patch.object(W, "act_plan", T.Oracle(pol, env)):
        assert M.server_units(c.info, "degrees") == M.server_units(c.info, None) == "degrees" and c.v2["wrist"] and c.v2["turned_slots"] == [1]
        for lid in range(HELD, HELD + 3):
            e = M.run_episode(env, c, lid, 0, T.options())
            assert e["success"] and e["clipped_steps"] == 0, e
    env.close()


def test_whole_way(tuned, tmp_path):
    """The commands of the README: so100_sim_eval.py --ckpt policy.pt starts sim_server.py itself, /info fits the arm, every chunk is finite, and results.json
    and rollouts.mp4 are of layouts that were not recorded. The chunk over HTTP is the one of the model in policy.pt, which has no averaged weights."""
    demos, arm = tuned
    used = json.loads((demos / "meta" / "sim_record.json").read_text())["layouts"]
    assert used == list(range(12)) and max(used) < HELD
    popen, seen = subprocess.Popen, []

    def here(cmd, **k):                          # this Python has the server's packages: no second environment for a test
        seen.append(cmd)
        return popen([sys.executable, *cmd[2:]], **k)
    with mock.patch.object(M.subprocess, "Popen", here):
        r = M.main(["--ckpt", str(arm / "policy.pt"), "--backend", "stub", "--tasks", "cube_in_bowl", "--layouts", "4", "--layout-start", str(HELD), "--seconds", "3",
                    "--server-args=--device cpu --flow-steps 2", "--out", str(tmp_path / "s")])
    assert seen[0][:2] == ["uv", "run"] and "--ema" not in seen[0]
    assert r["finished"] and [e["layout"] for e in r["episodes"]] == list(range(HELD, HELD + 4)) and r["nonfinite_calls"] == 0 and all(e["policy_calls"] == 4 for e in r["episodes"])
    v = r["server"]["v2"]
    assert (v["stats_key"], v["turned_slots"], v["embodiment"], v["wrist"]) == ("new arm, degrees", [1], "so101", True) and r["settings"]["wrist"] and r["settings"]["units"] == "degrees"
    assert r["server"]["weights"] == "raw" and r["server"]["so100_finetune"]["demos"] == 10 and r["server"]["step"] == 1200
    import av
    with av.open(str(tmp_path / "s" / "rollouts.mp4")) as f:
        assert [x.to_ndarray(format="rgb24").shape for x in f.decode(video=0)] == [(720, 960, 3)] * 16
    with pytest.raises(SystemExit, match="no evaluation EMA"):
        T.policy(arm / "policy.pt", ema=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
