"""Tests of stage 5's data path on made-up data (no simulator, no download beyond the tokenizer). Run from the repo root:
  uv run --with-requirements stages/02-base-vla/train.py stages/02-base-vla/test_stage5.py [data draws train v2 v2patch v2big driver farm driver2]
Everything is written to a new temporary folder."""
import contextlib
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import practice_tasks as P  # noqa: E402
import stage5 as S5  # noqa: E402


def episode(folder, task, layout, n=20, policy="clean", win=12, takeover=None, seed=0, **over):
    """A made-up rollout file. win: the first step after which the task holds to the end (None: never)."""
    rng = np.random.default_rng((seed, layout))
    jpegs = []
    for k in range(n + 1):
        b = io.BytesIO()
        Image.fromarray(np.full((256, 256, 3), (k * 9 % 256, layout % 256, 90), np.uint8)).save(b, format="JPEG", quality=90)
        jpegs.append(b.getvalue())
    success = np.zeros(n + 1, bool)
    if win is not None:
        success[win:] = True
        success[max(win - 3, 0)] = True                   # a success that does not last
    actor = np.zeros(n, np.uint8)
    if takeover is not None:
        actor[takeover:] = 1
    meta = dict(task=task, instruction=P.REGISTRY[task]["instruction"], policy=policy, layout=layout, background="bg-01", **over)
    f = Path(folder) / policy / task / f"{layout}-0.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    command = np.c_[rng.uniform(-0.02, 0.02, (n, 6)), np.arange(n) % 2].astype(np.float32)
    np.savez(f, jpeg=np.frombuffer(b"".join(jpegs), np.uint8), jpeg_size=np.array([len(j) for j in jpegs], np.int32),
             state=np.c_[np.arange(n + 1), np.zeros((n + 1, 6))].astype(np.float32), command=command, actor=actor, success=success,
             meta=np.array(json.dumps(meta)))
    return command


class Norm:
    action = staticmethod(lambda a: np.array(a, np.float32))
    state7 = staticmethod(lambda s: np.array(s, np.float32))


def refuses(fn, what):
    try:
        fn()
    except (ValueError, SystemExit):
        return
    raise AssertionError(f"accepted {what}")


def test_data(tmp):
    t0, t1 = sorted(P.PRACTICE_TASKS)[:2]         # as pack reads the folders
    c = episode(tmp / "raw0", t0, 1100)
    for k in range(1101, 1104):
        episode(tmp / "raw0", t1, k)
    episode(tmp / "raw0", t1, 1104, win=None)
    info = S5.pack(tmp / "raw0", tmp / "p" / "demos", 0)
    assert info["kept"] == 4 and info["outcomes"] == {"demo": 4, "failed": 1} and info["sim_data"], info
    episode(tmp / "raw1", t0, 2000, policy="2b", win=10)
    takeover = episode(tmp / "raw1", t0, 2001, policy="2b", win=15, takeover=8)
    episode(tmp / "raw1", t0, 2002, policy="2b", win=None, takeover=8)
    info = S5.pack(tmp / "raw1", tmp / "p" / "round-01", 1)
    assert info["outcomes"] == {"auto": 1, "takeover": 1, "failed": 1}, info
    for r in (2, 3):
        episode(tmp / f"raw{r}", t1, 2000 + r * 100, policy="2b", win=10)
        S5.pack(tmp / f"raw{r}", tmp / "p" / f"round-0{r}", r)
    f = S5.PracticeFrames(tmp / "p", Norm, rounds=None)
    assert [e["steps"] for e in f.episodes[:4]] == [17] * 4                        # won for good at 12, plus 5 steps
    assert [(e["kind"], e["steps"]) for e in f.episodes[4:6]] == [("auto", 15), ("takeover", 12)]
    s = f[0]
    assert np.allclose(s["actions"], c[:8]) and s["action_mask"].all() and s["episode"] == -1 and s["text_row"] == -1
    last = f[16]
    assert last["action_mask"].tolist() == [True] + [False] * 7 and (last["actions"][1:, :6] == 0).all()
    assert (last["actions"][:, 6] == c[16, 6]).all()
    at = 4 * 17 + 15                                                                 # the takeover starts at its own first step
    s = f[at]
    assert np.allclose(s["actions"], takeover[8:16]) and s["state"][0] == 8 and abs(int(s["image"][0, 0, 0]) - 72) < 4 and s["frame"] == 0
    assert {d.name for d in S5.PracticeFrames(tmp / "p", Norm, rounds=2).dirs} == {"demos", "round-02", "round-03"}
    # the draws: shares, and the same order after a restart anywhere
    bridge = lambda start: itertools.count(start)
    f = S5.PracticeFrames(tmp / "p", Norm, rounds=2)
    order = lambda start: S5.MixOrder(bridge, f, 10 ** 7, 0.5, 0.4, 3, start)
    full = list(itertools.islice(iter(order(0)), 20000))
    for start in (1, 99, 100, 257, 1234):
        assert list(itertools.islice(iter(order(start)), 300)) == full[start:start + 300], start
    practice = np.array([x - 10 ** 7 for x in full if x >= 10 ** 7])
    assert len(practice) == 10000 and [x for x in full if x < 10 ** 7] == list(range(10000))
    demo = np.array([f.episodes[f.of[i]]["kind"] == "demo" for i in practice]).mean()
    assert abs(demo - 0.4) < 0.02, demo
    only = S5.PracticeFrames(tmp / "p", Norm, rounds=0)
    assert S5.MixOrder(bridge, only, 0, 0.5, 0.4, 3).demos == 1.0
    # what may never be trained on
    good = dict(task=t0, layout=1100, policy="clean")
    ok, act = np.arange(6) > 2, np.zeros(5, np.uint8)
    S5.segment(good, ok, act)
    for bad in (dict(task=P.HOLDOUT_TASKS[0]), dict(task=P.VALUE_CHECK_TASKS[0]), dict(task=P.TEST_TASKS[0]), dict(layout=1099), dict(layout=5),
                dict(policy="expert"), dict(background="test photo")):
        refuses(lambda: S5.segment({**good, **bad}, ok, act), bad)
    print("PASS packing, chunks, draws and refusals")


def turn_some(root, episodes=range(4)):
    """The made-up Bridge data, with some episodes that turn the wrist by about 60 degrees before the gripper closes."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import smoke_data
    smoke_data.make_root(root)
    f = Path(root) / "datasets/bridge_jpeg/data/chunk-000.parquet"
    t = pq.read_table(f)
    x = np.stack(t["observation.state"].to_pylist()).astype(np.float32)
    ep, j = t["episode_index"].to_numpy(), t["frame_index"].to_numpy()
    x[:, 5] += np.isin(ep, list(episodes)) * np.minimum(j * 0.15, 1.05)
    pq.write_table(t.set_column(t.schema.get_field_index("observation.state"), "observation.state", pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), 8)), f)


def test_draws(tmp):
    """The run-v2 draws: pairs stay pairs, any start gives the same draws, Bridge's share of large wrist turns."""
    import v2 as W
    from types import SimpleNamespace as NS
    practice_data(tmp)
    f = S5.PracticeFrames(tmp / "pr", Norm, chunk_len=8, rounds=2)
    N, partner = 5000, lambda i: i + 1 if i % 5 else -1
    for turn in (None, lambda i, k: (i + k) % N):
        robot = lambda start: W.PairedNumbered(range(N), 3, partner, start, turn=turn)
        mix = lambda start: S5.MixPairs(robot, f, 10 ** 6, 0.5, 0.4, 3, start)
        full = list(itertools.islice(iter(mix(0)), 40000))
        assert [k for _, k in full] == list(range(40000))
        for start in (1, 2, 199, 200, 201, 1237):
            assert list(itertools.islice(iter(mix(start)), 900)) == full[start:start + 900], start
        i = np.array([x for x, _ in full]).reshape(-1, 2)
        p = i >= 10 ** 6
        assert (p[:, 0] == p[:, 1]).all() and p.mean() == 0.5                        # a pair is practice or not, half of them are
        demo = np.mean([f.episodes[f.of[x - 10 ** 6]]["kind"] == "demo" for x in i[p]])
        assert abs(demo - 0.4) < 0.02, demo
        plain = np.array([x for x, _ in itertools.islice(iter(robot(0)), 20000)]).reshape(-1, 2)
        assert (i[~p[:, 0]] == plain).all() if turn is None else True                 # the robot's own pairs, none lost
        assert all(b == a + 1 for a, b in i[~p[:, 0]] if a % 5)
    # --turn-share: 10 episodes of 20 frames, 2 of which turn
    ep = np.repeat(np.arange(10), 20)
    fr = NS(ep=ep, row_start=ep * 20, row_len=np.full(200, 20), state=np.zeros((200, 8), np.float32), action=np.ones((200, 7), np.float32))
    fr.action[np.arange(200) % 20 >= 10, 6] = 0
    fr.state[ep < 2, 5] = np.tile(np.arange(20) * 0.1, 2)
    fr.state[ep == 2, 5] = np.r_[np.zeros(11), np.full(9, 2.0)]                       # turned after the grasp: not one of them
    fr.state[ep == 3, 5] = np.r_[np.full(1, 3.1), np.full(19, -3.1)]                  # and not a turn: the angle went past half a turn
    assert set(np.unique(ep[S5.turned_rows(fr)])) == {0, 1}

    class Src:
        f = fr
        __len__ = lambda self: 200
    for share in (0.3, 0.05):
        t = S5.TurnShare(Src(), share, 1)
        got = np.array([t(k % 200, k) for k in range(20000)])
        assert abs((got < 40).mean() - share) < 0.015 and got.tolist()[:50] == [t(k % 200, k) for k in range(50)], (share, (got < 40).mean())
    refuses(lambda: S5.TurnShare(Src(), 0.0, 1), "no share")
    fr.state[:] = 0
    refuses(lambda: S5.TurnShare(Src(), 0.3, 1), "no turns")
    print("PASS run-v2 draws: practice pairs, TD pairs, restarts, the share of wrist turns")


def run(tmp, *args, ok=True):
    r = subprocess.run([sys.executable, str(HERE / "train.py"), "--stage", "2b", "--smoke", "--data-root", str(tmp / "data"), "--page-out",
                        str(tmp / "page"), "--video", "--state-clip", "5", *map(str, args)], capture_output=True, text=True)
    if (r.returncode == 0) != ok:
        raise AssertionError(r.stdout[-3000:] + r.stderr[-3000:])
    return r.stdout + r.stderr


def test_train(tmp):
    import torch
    for t in P.PRACTICE_TASKS[:3]:
        for k in range(1100, 1104):
            episode(tmp / "rawd", t, k)
        episode(tmp / "raw1", t, 2000, policy="2b", takeover=6)
    S5.pack(tmp / "rawd", tmp / "pr" / "demos", 0)
    turn_some(tmp / "data")
    run(tmp, "--run-id", "first", "--out", tmp / "first", "--steps", 4)
    kw = ["--init-weights", tmp / "first" / "final.pt", "--practice-root", tmp / "pr", "--no-video-data", "--merged-final", "--val-every", 0, "--turn-share", 0.3,
          "--weight-decay", 0.01, "--freeze-steps", 0, "--ramp-steps", 2, "--vision-freeze-steps", 0, "--vision-ramp-steps", 2, "--eval-ema", 0.9]
    log = run(tmp, "--run-id", "r1", "--out", tmp / "r1", "--steps", 4, *kw)
    assert "they get 30% of its draws" in log and "50% of the robot draws, 100% of those demonstrations" in log and "its evaluation EMA" in log, log[-2000:]
    a, b = (torch.load(tmp / d / "final.pt", weights_only=False) for d in ("first", "r1"))
    assert b["step"] == 4 and b["args"]["sim_data"] and (tmp / "r1" / "PRIVATE").exists() and not (tmp / "r1" / "ckpt" / "latest.pt").exists()
    assert all(torch.equal(b["model"][k], v) for k, v in b["ema"].items())
    start = {**a["model"], **a["ema"]}
    moved = {k for k, v in b["model"].items() if not torch.equal(v, start[k])}
    assert not any(k.startswith("video.") for k in moved) and any(k.startswith("expert.") for k in moved), sorted(moved)[:5]
    assert any(k.startswith("lm.") for k in moved) and any(k.startswith("vision.") for k in moved)
    # round 2 from round 1's file, stopped and resumed, gives the weights of one go
    S5.pack(tmp / "raw1", tmp / "pr" / "round-01", 1)
    kw[1] = tmp / "r1" / "final.pt"
    log = run(tmp, "--run-id", "r2", "--out", tmp / "r2", "--steps", 6, *kw)
    assert "40% of those demonstrations" in log
    run(tmp, "--run-id", "r2b", "--out", tmp / "r2b", "--steps", 6, "--stop-at", 3, *kw)
    assert "resumed from step 3" in run(tmp, "--run-id", "r2b", "--out", tmp / "r2b", "--steps", 6, *kw)
    x, y = (torch.load(tmp / d / "final.pt", weights_only=False)["model"] for d in ("r2", "r2b"))
    worst = max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
    assert worst < 1e-6, worst
    # a run of other settings, or without what the weights need, is refused
    log = run(tmp, "--run-id", "bad", "--out", tmp / "bad", "--steps", 2, *kw, "--state-clip", 1, ok=False)
    assert "was trained with state_clip" in log
    # the farm's file and its quick load give the model the plain server has, in half precision
    sys.path.insert(0, str(HERE.parents[1] / "tools/sim_practice"))
    import argparse
    import server
    import slim
    slim.slim(tmp / "first/final.pt", tmp / "slim.pt")
    ar = lambda f: argparse.Namespace(ckpt=str(f), ema=True, random=None)
    u, w = server._load_model(ar(tmp / "first/final.pt"))[0].half(), server.load_model(ar(tmp / "slim.pt"))[0].half()
    for x, y in ((dict(u.named_parameters()), dict(w.named_parameters())), (dict(u.named_buffers()), dict(w.named_buffers()))):
        assert set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x), "the farm's weights differ"
    assert len(dict(u.named_parameters())) > 100 and torch.randn(3).normal_().std() > 0
    print("PASS training from another run's weights with practice data, stop and resume")


V2_ENV = dict(OPI_V2_ALLOW_NO_FAST="1", OPI_V2_LABELS="off", OPI_V2_FAILURES="off", OPI_V2_RESEARCH_UNFILTERED="1", OPI_V2_REASON_PASSES="0",
              **{k: "off" for k in ("OPI_V2_FILTER", "OPI_V2_TRIM", "OPI_V2_IDLE", "OPI_V2_SO100_CALIB", "OPI_V2_SO100_SETS", "OPI_V2_SO100_RELATIVE")})
LOADER = ["--v2-data", "v2_frames:source", "--allow-mix-drift"]
SHORT = ["--practice-share", 0.5, "--merged-final", "--val-every", 0, "--weight-decay", 0.01, "--freeze-steps", 0, "--ramp-steps", 2,
         "--vision-freeze-steps", 0, "--vision-ramp-steps", 2, "--eval-ema", 0.9]


def train2(tmp, name, *args, ok=True, env=()):
    """train.py --smoke as a run-v2 run (the made-up stores have no filter lists, statistics files or FAST tokenizer of their own)."""
    import smoke_data
    r = subprocess.run([sys.executable, str(HERE / "train.py"), "--stage", "2b", "--smoke", "--data-root", str(tmp / "data"), "--page-out", str(tmp / "page"),
                        "--run-id", name, "--out", str(tmp / name), *map(str, args)], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(smoke_data.V2_DATA), **V2_ENV, **dict(env)})
    if (r.returncode == 0) != ok:
        raise AssertionError(f"{name}: " + r.stdout[-3000:] + r.stderr[-4000:])
    return r.stdout + r.stderr


def practice_data(tmp):
    for t in P.PRACTICE_TASKS[:3]:
        for k in range(1100, 1104):
            episode(tmp / "rawd", t, k)
        episode(tmp / "raw1", t, 2000, policy="2b", takeover=6)
    S5.pack(tmp / "rawd", tmp / "pr" / "demos", 0)
    S5.pack(tmp / "raw1", tmp / "pr" / "round-01", 1)


def served(tmp, ckpt, stats):
    """server.py over HTTP, as rollout.py asks it: simulators that call at the same moment get what each gets alone."""
    import socket
    from concurrent.futures import ThreadPoolExecutor
    from urllib.request import urlopen
    with socket.socket() as q:
        q.bind(("127.0.0.1", 0))
        port = q.getsockname()[1]
    log = open(tmp / "server.log", "w")
    p = subprocess.Popen([sys.executable, str(HERE.parents[1] / "tools/sim_practice/server.py"), "--ckpt", str(ckpt), "--ema", "--stats", str(stats), "--data-root", str(tmp / "data"),
                          "--device", "cpu", "--precision", "fp32", "--port", str(port)], stdout=log, stderr=log, env={**os.environ, **V2_ENV})
    try:
        while "serving on" not in (tmp / "server.log").read_text():
            assert p.poll() is None, (tmp / "server.log").read_text()[-3000:]
            time.sleep(0.5)
        info = json.loads(urlopen(f"http://127.0.0.1:{port}/info").read())
        assert info["v2"]["past_seconds"] and info["weights"].startswith("EMA"), info

        def ask(k):
            g, b = np.random.default_rng(k), io.BytesIO()
            np.savez(b, image=g.integers(0, 256, (256, 256, 3), dtype=np.uint8), state=np.array([0.3, 0.02, 0.07, 0.05, -0.1, 0.2, 1], np.float32), instruction=np.array("pick it up " * (k + 1)),
                     noise=g.standard_normal((8, 7)).astype(np.float32), past_images=g.integers(0, 256, (5, 256, 256, 3), dtype=np.uint8), past_valid=np.arange(5) >= 5 - k,
                     episode=np.array(f"t/{k}/0"), step=np.int64(5 * k))
            z = np.load(io.BytesIO(urlopen(f"http://127.0.0.1:{port}/act", b.getvalue(), timeout=120).read()))
            assert {"chunk_norm", "chunk_raw", "state_norm", "seconds", "nonfinite", "text", "role", "best", "scores", "value", "cut"} <= set(z) and int(z["nonfinite"]) == 0
            return z["chunk_raw"]
        alone = [ask(k) for k in range(6)]
        with ThreadPoolExecutor(6) as ex:
            assert all(np.allclose(a, b, atol=1e-3) for a, b in zip(alone, ex.map(ask, range(6))))
        assert not np.allclose(alone[0], alone[1], atol=1e-3)
    finally:
        p.terminate()
        p.wait()
        log.close()


def test_v2(tmp, lm="qwen3", projector="merge", loader=False):
    """A run-v2 checkpoint taken up for a round: the same model from its own settings, half practice, the video parts left alone,
    stop and resume, the raw and the averaged weights of final.pt and latest.pt, the policy server and the Bridge error."""
    import argparse
    import torch
    import smoke_data
    import vla as V
    tmp.mkdir(parents=True, exist_ok=True)
    practice_data(tmp)
    turn_some(tmp / "data")
    if loader:
        smoke_data.make_v2_root(tmp / "data")
    data = LOADER if loader else []
    first = ["--recipe", "v2", "--lm", lm, "--projector", projector, "--steps", 4, "--quality-start", 2, "--eval-ema", 0.9, *data]
    train2(tmp, "first", *first)
    train2(tmp, "half", *first, "--stop-at", 3)
    ck = V.read_checkpoint(tmp / "first/final.pt")
    m = S5.model_flags(ck["args"])
    assert m["v2"] and m["video"] and m["reasoning"] and ck["args"]["lm"] == lm and V.projector_of(ck["args"]) == projector
    kw = ["--recipe", "pi1", *m["flags"], *data, "--no-video-data", "--practice-root", tmp / "pr", "--turn-share", 0.3, *SHORT]
    log = train2(tmp, "r1", *kw, "--init-weights", tmp / "first/final.pt", "--steps", 6, env=m["env"])
    assert "they get 30% of its draws" in log and "50% of the robot draws, 40% of those demonstrations" in log and "its evaluation EMA" in log and "only the input parts train" in log, log[-3000:]
    b = V.read_checkpoint(tmp / "r1/final.pt")
    ema = V.ema_weights(ck)[0]
    start = {**ck["model"], **ema}
    assert set(b["model"]) == set(ck["model"]) and b["step"] == 6 and b["args"]["sim_data"] and (tmp / "r1/PRIVATE").exists()
    moved = {k for k, v in b["model"].items() if not torch.equal(v.float(), start[k].float())}
    video = {k.split(".")[1] for k in moved if k.startswith("video.")}        # the clean current frame's way in, nothing of the way out
    assert video == {"video_in", "time_proj", "spatial", "offsets"}, video
    assert all(any(k.startswith(x) for k in moved) for x in ("expert.", "lm.", "vision.", "projector.")), sorted(moved)[:20]
    # stopped and resumed, the weights of one go
    train2(tmp, "r1b", *kw, "--init-weights", tmp / "first/final.pt", "--steps", 6, "--stop-at", 3, env=m["env"])
    log = train2(tmp, "r1b", *kw, "--init-weights", tmp / "first/final.pt", "--steps", 6, env=m["env"])
    assert "resumed from step 3" in log
    c = V.read_checkpoint(tmp / "r1b/final.pt")["model"]
    worst = max(float((b["model"][k].float() - c[k].float()).abs().max()) for k in c)
    assert worst < 1e-6, worst
    if loader and lm == "qwen3":            # on two processes: the same draws, cut in whole pairs
        for name, n in (("one", 1), ("two", 2)):
            log = train2(tmp, name, *kw, "--init-weights", tmp / "first/final.pt", "--steps", 2, *(["--gpus", n] if n > 1 else []), env=m["env"])
            assert "50% of the robot draws" in log and "its evaluation EMA" in log, log[-2000:]
        x, y = (V.read_checkpoint(tmp / n / "final.pt") for n in ("one", "two"))
        assert y["args"]["sim_data"] and (tmp / "two/PRIVATE").exists() and set(x["model"]) == set(y["model"])
        # step 1's losses that draw no noise of their own say whether both saw the same samples
        a, b = (next(r["loss"] for r in map(json.loads, open(tmp / "page/runs" / n / "metrics.jsonl")) if "loss" in r) for n in ("one", "two"))
        assert {"fast", "vit", "text"} <= set(a) and all(abs(a[k] - b[k]) < 2e-3 for k in ("fast", "vit", "text")), (a, b)
    # what stands in latest.pt: raw weights, the evaluation EMA, and self-flow's teacher, which is never taken
    half = V.read_checkpoint(tmp / "half/ckpt/latest.pt")
    own = V.build_from_args(half["args"], stage="2b")
    for raw in (True, False):
        what = S5.load_weights(own, argparse.Namespace(**{**half["args"], "init_weights": str(tmp / "half/ckpt/latest.pt"), "init_raw": raw}))
        want = half["model"] if raw else {**half["model"], **half["eval_ema"]["shadow"]}
        assert all(torch.equal(v.float(), want[k].float()) for k, v in own.state_dict().items()) and ("raw" in what) == raw, what
    # another kind of model is refused, as is a run that would publish its practice
    log = train2(tmp, "bad", *kw, "--init-weights", tmp / "first/final.pt", "--steps", 2, "--state-clip", 1, ok=False, env=m["env"])
    assert "was trained with state_clip" in log, log[-1500:]
    log = train2(tmp, "bad", *kw, "--init-weights", tmp / "first/final.pt", "--steps", 2, "--projector", "patch" if projector == "merge" else "merge", ok=False, env=m["env"])
    assert "was trained with projector" in log, log[-1500:]
    # the practice server: its quick load, its batches against single calls; and the Bridge error, all from slim.py's file
    sys.path.insert(0, str(HERE.parents[1] / "tools/sim_practice"))
    import raw_init
    import slim
    slim.slim(tmp / "r1/final.pt", tmp / "slim.pt")
    with contextlib.redirect_stdout(io.StringIO()):
        raw_init.main(tmp / "half/ckpt/latest.pt", tmp / "raw.pt")
    stats = next((tmp / "data").glob("datasets/bridge_jpeg/meta/stats.json"))
    for f in ("slim.pt", "raw.pt", "r1/final.pt"):
        r = subprocess.run([sys.executable, str(HERE.parents[1] / "tools/sim_practice/server.py"), "--ckpt", str(tmp / f), "--ema", "--stats", str(stats),
                            "--data-root", str(tmp / "data"), "--device", "cpu", "--precision", "fp32", "--self-test"], capture_output=True, text=True, env={**os.environ, **V2_ENV})
        d = [float(x.split("difference ")[1].split()[0]) for x in r.stdout.splitlines() if x.startswith("server: batch against")]
        assert r.returncode == 0 and d and d[0] < 0.01, (f, r.stdout[-1500:] + r.stderr[-3000:])
    served(tmp, tmp / "slim.pt", stats)
    from loader import BridgeFrames
    g = BridgeFrames("val", root=tmp / "data")
    k = [[int(g.ep[i]), int(g.frame[i])] for i in range(0, len(g), 9)]
    (tmp / "index.json").write_text(json.dumps(dict(main=k, turn=k[:4])))
    r = subprocess.run([sys.executable, str(HERE / "bridge_eval.py"), "run", "--ckpt", str(tmp / "r1/final.pt"), "--ema", "--index", str(tmp / "index.json"), "--name", "x",
                        "--out", str(tmp / "b.json"), "--data-root", str(tmp / "data")], capture_output=True, text=True, env={**os.environ, **V2_ENV})
    assert r.returncode == 0 and np.isfinite(json.loads((tmp / "b.json").read_text())["main"]["mae"][0]), r.stdout[-1500:] + r.stderr[-3000:]
    print(f"PASS a round from a run-v2 checkpoint: {lm}, {V.PROJECTOR_TOKENS[projector]} image tokens, {'the v2 loader' if loader else 'Bridge'}")


FAKE = """#!{py}
# stands in for the simulator's python: makes up rollout.py's files, better each round, one crash on the way
import json, sys, time
from pathlib import Path
sys.path.insert(0, {here!r})
import practice_tasks as P
from test_stage5 import episode
v = {{a[2:]: sys.argv[i + 1] for i, a in enumerate(sys.argv) if a.startswith("--") and i + 1 < len(sys.argv)}}
i = sys.argv.index("--tasks")
tasks = [t for t in sys.argv[i + 1:] if t.startswith("practice_")]
lo, hi = map(int, v["layouts"].split("-"))
out, dev = Path(v["out"]), "--dev" in sys.argv
good = {{"start-dev": 1, "round-01-dev": 2, "round-02-dev": 1, "round-03-dev": 2}}.get(v["tag"], 2)
n = 0
for t in tasks:
    for k in range(lo, hi + 1):
        f = out / ("dev/2b" if dev else "2b") / t / f"{{k}}-0.{{'json' if dev else 'npz'}}"
        if f.exists():
            continue
        n += 1
        if n == 5 and "round-02" in v["tag"] and not (out / "crashed").exists():
            (out / "crashed").touch()
            sys.exit(139)
        f.parent.mkdir(parents=True, exist_ok=True)
        if dev:
            f.write_text(json.dumps(dict(task=t, success=(k - lo) < good)))
        else:
            episode(out, t, k, policy="2b", takeover=6 if k % 2 else None)
"""


SBATCH = """#!/bin/bash
# stands in for sbatch: runs every task of the array at once, here
[ -e {tmp}/broken ] && {{ echo "no such partition" >&2; exit 1; }}
echo "$*" >> {tmp}/sbatch.log; [ -z "${{SLURM_JOB_ID:-}}" ] || exit 9
while [ "${{1#-}}" != "$1" ]; do case $1 in --array=*) last=${{1##*-}};; -p|-c|-t) shift;; esac; shift; done
J=$(( $$ * 100 )); mkdir -p {tmp}/jobs
for k in $(seq 0 $last); do SLURM_JOB_ID=$((J + k)) SLURM_ARRAY_TASK_ID=$k "$@" > {tmp}/jobs/$J-$k.out 2>&1 & echo $! >> {tmp}/jobs/$J; done
echo "$J;cluster"
"""
SQUEUE = """#!/bin/bash
for p in $(cat {tmp}/jobs/$3); do kill -0 $p 2>/dev/null && echo RUNNING; done; exit 0
"""
SCANCEL = """#!/bin/bash
kill $(cat {tmp}/jobs/$1) 2>/dev/null; exit 0
"""
FLOCK = """#!{py}
import fcntl, sys
a = sys.argv[1:]
try:
    fcntl.flock(int(a[-1]), (fcntl.LOCK_SH if "-s" in a else fcntl.LOCK_EX) | (fcntl.LOCK_NB if "-n" in a else 0) if "-u" not in a else fcntl.LOCK_UN)
except BlockingIOError:
    sys.exit(1)
"""
SRUN = """#!/bin/bash
echo "$1" >> {tmp}/srun.log; [ "$1" = --jobid=999 ] && exit 1; while [ "${{1#-}}" != "$1" ]; do shift; done; exec "$@"
"""


def test_driver(tmp, farm=False, v2=False):
    """The rounds from start to end with small random models; the simulator is made up. farm: and so is Slurm. v2: from a run-v2
    checkpoint, 4B and 256 image tokens."""
    for t in P.PRACTICE_TASKS[:3]:
        episode(tmp / "rawd", t, 1100)
    turn_some(tmp / "data")
    if v2:
        train2(tmp, "first", "--recipe", "v2", "--lm", "qwen3-4b", "--projector", "patch", "--steps", 2, "--eval-ema", 0.9)
    else:
        run(tmp, "--run-id", "first", "--out", tmp / "first", "--steps", 2)
    fake = tmp / "fakepy"
    fake.write_text(FAKE.format(py=sys.executable, here=str(HERE)))
    fake.chmod(0o700)
    (tmp / "env.sh").write_text(f'PY="{fake}"\n')
    from loader import BridgeFrames
    f = BridgeFrames("val", root=tmp / "data")
    k = [[int(f.ep[i]), int(f.frame[i])] for i in range(0, len(f), 9)]
    (tmp / "index.json").write_text(json.dumps(dict(main=k, turn=k[:4])))
    cmd = [sys.executable, str(HERE.parents[1] / "tools/sim_practice/stage5_driver.py"), "--root", tmp / "s5", "--init", tmp / "first/final.pt",
           "--demos", tmp / "rawd", "--data-root", tmp / "data", "--train-python", sys.executable, "--sim-env", tmp / "env.sh",
           "--index", tmp / "index.json", "--backup", tmp / "home", "--deadline", "2099-01-01T00:00+00:00", "--steps", 2, "--procs", 2, "--layouts", 2,
           "--dev-holdout", 3, "--dev-train", 1, "--keep-free-gb", 0, "--no-compile", "--workers", 0, "--train-args", "--smoke", "--data-root", tmp / "data",
           "--batch", 4, "--micro-batch", 2, "--text-batch", 4, "--text-micro-batch", 2]
    cmd = [str(c) for c in cmd]
    env = dict(os.environ, SLURM_JOB_ID="1", **(V2_ENV if v2 else {}))
    if farm:
        (tmp / "bin").mkdir()
        for n, text in dict(sbatch=SBATCH, squeue=SQUEUE, scancel=SCANCEL, flock=FLOCK, srun=SRUN).items():
            (tmp / "bin" / n).write_text(text.format(tmp=tmp, py=sys.executable))
            (tmp / "bin" / n).chmod(0o700)
        env["PATH"] = f"{tmp / 'bin'}:{env['PATH']}"
        (tmp / "farm").mkdir()
        (tmp / "farm/code").symlink_to(HERE.parents[1])
        (tmp / "farm/simenv.sh").write_text((tmp / "env.sh").read_text())
        i = cmd.index("--no-compile")
        cmd[i:i] = ["--farm", str(tmp / "farm"), "--farm-gpus", "2", "--farm-sims", "2", "--farm-poll", "1", "--farm-tmp", str(tmp / "node")]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    logs = "\n".join(f"== {p}\n{p.read_text()[-1500:]}" for p in tmp.glob("s5/**/*.log")) if r.returncode else ""
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:] + logs[-6000:]
    s, final = (json.loads((tmp / "home" / n).read_text()) for n in ("state.json", "FINAL.json"))
    assert [x["kept"] for x in s["rounds"]] == [True, False, False, False], r.stdout
    assert final["name"] == "round-01" and (tmp / "home/round-01/final.pt").exists() and (tmp / "home/data/practice-02/info.json").exists()
    assert len(list((tmp / "s5").glob("**/*.pt"))) == 1 and any("rollout.py: code 139" in p.read_text() for p in (tmp / "s5/logs").glob("**/sim-*.log"))
    assert "done" in subprocess.run(cmd, capture_output=True, text=True).stdout           # again: nothing left to do
    if farm:
        sent = (tmp / "sbatch.log").read_text().splitlines()
        used = [x for x in r.stdout.splitlines() if "episodes from the farm" in x]
        assert len(used) >= 7 and "round-02-practice" in r.stdout and not list((tmp / "farm/run").glob("*")), r.stdout + str(sent)
        assert (tmp / "home/data/practice-01/info.json").exists() and "the farm failed" not in r.stdout
        time.sleep(4)
        assert not [f for f in (tmp / "node").glob("*") if f.suffix != ".lock"] and len((tmp / "srun.log").read_text().split()) >= 4, list((tmp / "node").glob("*"))
        assert "round-02: dropped" in r.stdout and "round-01-dev: " in r.stdout and "training from start" in r.stdout
        # a killed job's request for the weights does not hold up the others on its node
        sys.path.insert(0, str(HERE.parents[1] / "tools/sim_practice"))
        import argparse
        import stage5_driver as SD
        old, os.environ["PATH"] = os.environ["PATH"], env["PATH"]
        d, need = SD.Driver(argparse.Namespace(root=tmp, deadline="2099-01-01T00:00+00:00", farm_tmp=str(tmp / "node"))), tmp / "need"
        need.mkdir(), (tmp / "w.pt").write_text("weights"), (need / "n-0-1-0").write_text("999\n"), (need / "n-0-1-1").write_text("5\n")
        lock = subprocess.Popen(["bash", "-c", f"exec 8> {tmp}/node/w.pt.lock; flock -s 8; sleep 20"], env=env)
        for _ in range(40):
            d.send(tmp / "w.pt", need)
            time.sleep(0.25)
            if (tmp / "node/w.pt").exists():
                break
        lock.kill()
        assert (tmp / "node/w.pt").read_text() == "weights" and [f.name for f in need.iterdir()] == ["n-0-1-1"]
        os.environ["PATH"] = old
        # a farm that does not work: the episodes run here
        shutil.rmtree(tmp / "s5"), shutil.rmtree(tmp / "home"), (tmp / "broken").touch()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert r.returncode == 0 and "the farm failed: sbatch: no such partition" in r.stdout and "episodes from the farm" not in r.stdout, r.stdout + r.stderr[-1500:]
        print("PASS the driver with the farm, and with one that fails")
        return
    if v2:
        import vla as V
        a = V.read_checkpoint(tmp / "home/round-01/final.pt")["args"]
        assert a["lm"] == "qwen3-4b" and V.projector_of(a) == "patch" and a["history"] and a["turn_share"] == 0.3 and a["sim_data"] and "a run-v2 model" in r.stdout
    print(f"PASS the driver{', from a 4B run-v2 checkpoint' if v2 else ''}: a kept round, three flat ones, a simulator crash, the last run, the backup")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="opi-stage5-") as d:
        for n, (name, f) in enumerate(dict(data=test_data, draws=test_draws, train=test_train, v2=test_v2, v2patch=lambda t: test_v2(t, "qwen3", "patch", True),
                                           v2big=lambda t: test_v2(t, "qwen3-4b", "patch", True), driver=test_driver, farm=lambda t: test_driver(t, farm=True),
                                           driver2=lambda t: test_driver(t, v2=True)).items()):
            if len(sys.argv) < 2 or name in sys.argv[1:]:
                f(Path(d) / str(n))
