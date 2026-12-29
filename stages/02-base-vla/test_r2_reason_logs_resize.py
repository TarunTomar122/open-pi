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
#   "opencv-python-headless",
#   "transforms3d",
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
"""Tests of the round-2 audit's switches: --reason-denom (H1), --drop-context-text (H2), the reasoning and backbone lines of the
log (M4) and the simulator's --resize (M2). Small random models and made-up data on the CPU.

  uv run stages/02-base-vla/test_r2_reason_logs_resize.py

"Before" is the code of git HEAD, or of $OPI_R2_REF (b9c165c is the commit these switches were written on): run it before the
commit, or name the older one, for the comparison to say anything. The simulator tests need cv2 and transforms3d.
"""
import http.server
import importlib.util
import io
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_v2 as T2  # noqa: E402
import smoke_data  # noqa: E402
import train as T  # noqa: E402
import v2 as W  # noqa: E402
import vla as V  # noqa: E402

DATA, LM = T2.DATA, T2.LM
fixture, parametrize = pytest.fixture, pytest.mark.parametrize
NEW = {"n_reason", "n_plans", "n_reason_mean", "n_plans_mean", "grad_norm_backbone_text", "grad_norm_backbone_notext",
       "reason_trunc_drops", "reason_trunc_of"}          # the last two came later (test_v2_polish.py)
CLOCK = {"time", "step_s", "data_wait_s", "samples_per_s", "video_encode_s"}          # and every "..._seconds"
SMALL = ["--steps", "6", "--val-every", "3", "--text-ratio", "0.25", "--batch", "8"]          # an image-text batch on step 4
ONE = [*SMALL, "--stop-at", "1", "--freeze-steps", "0", "--val-every", "0", "--grad-diag-every", "0",
       "--quality-start", "1000000"]          # --two-backward wants the quality token off all run
SIM = HERE.parent / "01-noise-into-motion" / "policy" / "sim_eval.py"


@fixture(scope="module")
def head(tmp_path_factory):
    """The stages and tools of the commit before."""
    d = tmp_path_factory.mktemp("head")
    tar = subprocess.run(["git", "archive", os.environ.get("OPI_R2_REF", "HEAD"), "stages", "tools"], cwd=V.REPO, capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(d)], input=tar.stdout, check=True)
    return d / "stages" / "02-base-vla"


@fixture(scope="module")
def runs(tmp_path_factory, head):
    """go(name, *flags): train.py --smoke once per name, as (its output, its log lines by step, its last checkpoint)."""
    smoke_data.make_root(DATA)
    d, done = tmp_path_factory.mktemp("runs"), {}

    def go(name, *flags, old=False, fail=False, copy=None, again=False, **env):
        if name in done and not again:
            return done[name]
        out = d / name
        if copy:
            shutil.copytree(d / copy, out)
            shutil.copytree(d / "page" / "runs" / copy, d / "page" / "runs" / name)
        root = head if old else HERE
        cmd = [sys.executable, str(root / "train.py"), "--smoke", "--stage", "2b", "--recipe", "v2", "--lm", LM, "--quality-start", "2",
               "--run-id", name, "--out", str(out), "--page-out", str(d / "page"), "--data-root", str(DATA), *map(str, flags)]
        env = {**T2.ENV, "PYTHONPATH": str(root.parent / "06-v2-data"), **env}
        p = subprocess.run(cmd, cwd=root.parents[1], env=env, capture_output=True, text=True)
        if fail:
            assert p.returncode != 0, p.stdout[-2000:]
            return p.stderr
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-5000:]
        rows = {}
        for x in map(json.loads, open(d / "page" / "runs" / name / "metrics.jsonl")):
            rows.setdefault(x["step"], {}).update(x)
        ck = out / "ckpt" / "latest.pt"          # several processes write their shards elsewhere
        done[name] = p.stdout, rows, torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else None
        return done[name]
    return go


def same_line(was, now):
    """A log line of the code of before and one of this code: equal, except for the keys of NEW that the code of before had not yet."""
    return without(was, CLOCK) == without(now, CLOCK | (NEW - was.keys()))


def without(x, keys):
    """A log line without these keys and the clock's; its NaNs as text, which equals itself."""
    if isinstance(x, dict):
        return {k: without(v, keys) for k, v in x.items() if k not in keys and not k.endswith("seconds")}
    return "nan" if x != x else x


def differs(x, y, at=""):
    """Where two checkpoints are not the same bit for bit (weights, gradients' averages, random streams): a list of places."""
    if isinstance(x, dict) and isinstance(y, dict):
        assert x.keys() == y.keys(), (at, x.keys() ^ y.keys())
        return [p for k in x if k not in ("args", "saved") for p in differs(x[k], y[k], f"{at}/{k}")]
    if isinstance(x, (list, tuple)):
        assert len(x) == len(y), at
        return [p for i, (a, b) in enumerate(zip(x, y)) for p in differs(a, b, f"{at}/{i}")]
    same = torch.equal(x, y) if torch.is_tensor(x) else np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y or x != x and y != y
    return [] if same else [at]


# ---------- nothing changes with every switch off ----------
def test_defaults_change_nothing(runs):
    """The same command on the code of before and on this one: every number of every log line, the weights, the optimiser, the
    averages and every random stream are the same bit for bit; the log only gains NEW."""
    _, was, old = runs("before", *SMALL, old=True)
    _, now, new = runs("now", *SMALL)
    assert was.keys() == now.keys() and len([s for s in now if "loss" in now[s]]) == 6
    for s in was:
        assert same_line(was[s], now[s]), s
        assert not NEW & was[s].keys() or os.environ.get("OPI_R2_REF") is None
    assert {"gen", "vgen", "torch_rng", "model", "opt"} <= old.keys()
    assert differs(old, new) == []
    assert new["args"]["reason_denom"] == 0 and new["args"]["drop_context_text"] == 0


# ---------- H1: --reason-denom ----------
@parametrize("two", [0, 1])
def test_reason_denom(runs, two):
    """One step on the same batch. N, the step's own count, gives the default's gradients bit for bit; 2 N gives those of half
    the weight, and others than the default's. With --two-backward 1 the reasoning loss goes through lm_back, with 0 through `loss`."""
    one = lambda name, *x: runs(f"{name}-{two}", *ONE, "--two-backward", two, *x)
    _, rows, plain = one("denom-off")
    n = rows[1]["n_reason"]
    assert n > 0, "this batch writes nothing: the test needs another seed"
    assert differs(plain, one("denom-n", "--reason-denom", n)[2]) == []
    _, r2, twice = one("denom-2n", "--reason-denom", 2 * n)
    assert differs(twice, one("denom-half", "--reason-weight", 0.4)[2]) == []
    assert any("/opt/" in p for p in differs(plain, twice))
    assert r2[1]["loss"] == rows[1]["loss"] and r2[1]["n_reason"] == n          # the log's reason stays the mean of a written token


def test_reason_denom_without_text(runs):
    """Steps that write nothing: no division by zero, and nothing of the reasoning loss, with and without the switch."""
    flags = [*SMALL, "--val-every", "0", "--reason-split", "0", "0", "1"]
    _, a, x = runs("silent", *flags)
    _, b, y = runs("silent-415", *flags, "--reason-denom", "415")
    assert [r["n_reason"] for r in b.values() if "n_reason" in r] == [0] * 6 and [r["n_plans"] for r in b.values() if "n_plans" in r] == [0] * 6
    assert all(math.isfinite(v) for r in b.values() for v in r.get("loss", {}).values())
    assert differs(x, y) == [] and all(without(a[s], CLOCK) == without(b[s], CLOCK) for s in a)


def test_reason_denom_varies(runs):
    """Over steps with different counts a run goes on with the one divisor, and is not the default's."""
    out, rows, ck = runs("fixed-415", *SMALL, "--reason-denom", "415")
    assert len({r["n_reason"] for r in rows.values() if "n_reason" in r}) > 1
    assert "over a fixed 415 tokens a step" in out and ck["args"]["reason_denom"] == 415
    assert differs(ck, runs("now", *SMALL)[2])


# ---------- H2: --drop-context-text ----------
def same_sample(x, y, but=()):
    assert x.keys() == y.keys()
    return all(np.array_equal(x[k], y[k]) if isinstance(x[k], np.ndarray) else x[k] == y[k] or x[k] != x[k] for k in x if k not in but)


def roles(src):
    r = [(src.get(i)["reason"] or {}).get("role") for i in range(len(src))]
    assert {"task", "motion", "context"} <= set(r), set(r)
    return r


def test_context_text():
    """In training, a sample between two labels becomes the sample without reasoning; every other one, and all of them in
    evaluation, stay as they are. It is what the audit's line in v2.v2_example gives, for the same draws."""
    smoke_data.make_root(DATA)
    src, p, s = T2.source(), T2.prompter(), T2.S_ALL
    view, role = T.NoContextText(src), roles(src)
    line = '    r = raw.get("reason") if s.get("reasoning") and policy else None\n'
    code = (HERE / "v2.py").read_text()
    assert code.count(line) == 1
    code = code.replace(line, line + '    if rng is not None and r is not None and r.get("role") == "context":\n        r = None\n')
    audit = types.ModuleType("v2_with_the_line")
    audit.__file__ = str(HERE / "v2.py")
    exec(compile(code, "v2_with_the_line", "exec"), audit.__dict__)
    off, on, want = W.V2Samples(src, p, s), W.V2Samples(view, p, s), audit.V2Samples(src, p, s)
    had_text = 0
    for i, r in enumerate(role):
        key = (i, 1000 + i)
        a, b = off[key], on[key]
        assert same_sample(want[key], b), i
        if r == "context":
            had_text += a["reason_mode"] != "none"
            assert b["reason_mode"] == "none" and max(b["reason_tgt"]) < 0
            assert src.get(i, 1)["reason"] is not None and view.get(i, 1)["reason"] is None
        else:
            assert same_sample(a, b), i
    assert had_text > 10
    a, b = W.V2Samples(src, p, s, train=False), want       # validation reads its source itself, and the line needs an rng
    b.train = False
    assert all(same_sample(a[i], b[i]) for i in range(len(src))) and any(a[i]["reason_mode"] == "full" for i, r in enumerate(role) if r == "context")


def test_context_source():
    """The view is the source in all else, pickles for the workers, and the draws' estimated costs lose the text of context rows only."""
    smoke_data.make_root(DATA)
    src = T2.source()
    view, role = T.NoContextText(src), roles(src)
    assert len(view) == len(src) and view.partner(3) == src.partner(3) and view.f is src.f and not hasattr(view, "nothing")
    back = pickle.loads(pickle.dumps(view))
    assert back.get(role.index("context"))["reason"] is None and back.get(role.index("task"))["reason"]["role"] == "task"
    was, now = (W.DrawCosts(x, T2.S_ALL, 0, 64) for x in (src, view))
    less = 0
    for i, r in enumerate(role):
        a, b = was.measure(i, i), now.measure(i, i)
        assert a == b or r == "context" and b[0] < a[0] and b[1] < a[1], (i, r)
        less += a != b
    assert less > 10


def test_context_run(runs):
    """train.py: the draws and the written text of every step are those without the switch; what the model learns is not."""
    _, a, x = runs("now", *SMALL)
    out, b, y = runs("no-context", *SMALL, "--drop-context-text", "1")
    count = lambda rows: [(rows[s]["n_reason"], rows[s]["n_plans"]) for s in range(1, 7)]
    assert count(a) == count(b) and "no text between two labels" in out and differs(x["model"], y["model"])
    assert all(torch.equal(x[k], y[k]) for k in ("gen", "vgen", "torch_rng"))
    if 0 in a and "val" in a[0]:
        assert a[0]["val"] == b[0]["val"]          # validation before the first step: the switch does not reach it


# ---------- M4: the log ----------
def test_count_plans():
    src, p = T2.source(), T2.prompter()
    role, start = roles(src), T.plan_start(p)
    assert p.tok.decode(start) == "<effort>"
    idx = [i for r in ("task", "motion", "context") for i in [k for k, x in enumerate(role) if x == r][:3]]
    for mode, want in (("full", 3), ("subtask", 0), ("none", 0)):
        assert T.count_plans([T2.batch(src, idx, mode=mode)], start) == want, mode
    state = torch.get_rng_state(), np.random.get_state()[1].copy()
    assert T.count_plans([T2.batch(src, idx, mode="full")] * 2, start) == 6
    assert torch.equal(state[0], torch.get_rng_state()) and np.array_equal(state[1], np.random.get_state()[1])


def test_log_lines(runs):
    """The counts and the two backbone norms of every log line, one step a line; and with a line every 6 steps their means."""
    _, rows, _ = runs("now", *SMALL)
    steps = [rows[s] for s in range(1, 7)]
    assert all(isinstance(r["n_reason"], int) and isinstance(r["n_plans"], int) and r["n_reason_mean"] == r["n_reason"] for r in steps)
    assert any(r["n_reason"] for r in steps) and any(r["n_plans"] for r in steps)
    text = ["text" in r["loss"] for r in steps]
    assert any(text) and not all(text)
    for r, t in zip(steps, text):
        has, not_ = ("text", "notext") if t else ("notext", "text")
        assert r[f"grad_norm_backbone_{has}"] == r["grad_norm_backbone"] and f"grad_norm_backbone_{not_}" not in r
    _, whole, ck = runs("sparse-log", *SMALL, "--log-every", "6")
    r, mean = whole[6], lambda x: sum(x) / len(x)
    assert (r["n_reason"], r["n_plans"]) == (steps[-1]["n_reason"], steps[-1]["n_plans"])
    assert abs(r["n_reason_mean"] - mean([x["n_reason"] for x in steps])) < 0.051 and abs(r["n_plans_mean"] - mean([x["n_plans"] for x in steps])) < 0.0051
    for k, want in (("text", True), ("notext", False)):
        assert abs(r[f"grad_norm_backbone_{k}"] - mean([x["grad_norm_backbone"] for x, t in zip(steps, text) if t == want])) < 2e-4
    assert differs(ck, runs("now", *SMALL)[2]) == []


def test_counts_over_processes(runs):
    """On 2 processes each line has the whole step's counts: those of the same draws on one."""
    _, one, _ = runs("now", *SMALL)
    _, two, _ = runs("two", *SMALL, "--gpus", "2", "--val-every", "0")
    for s in range(1, 7):
        assert all(one[s][k] == two[s][k] for k in ("n_reason", "n_plans")), s


def test_bad_step(runs):
    """A step that is left out counts in no mean."""
    out, rows, _ = runs("bad", *SMALL, "--val-every", "0", "--log-every", "6", "--steps", "6", OPI_TEST_BAD_STEPS="3")
    assert "WARNING step 3: the gradient is not finite" in out
    _, ok, _ = runs("now", *SMALL)
    kept = [s for s in range(1, 7) if s != 3]
    for k, tol in (("n_reason", 0.051), ("n_plans", 0.0051)):
        assert abs(rows[6][f"{k}_mean"] - sum(ok[s][k] for s in kept) / 5) < tol, k
    assert all(math.isfinite(rows[6][f"grad_norm_backbone_{k}"]) for k in ("text", "notext"))


# ---------- the resume check ----------
def test_resume_check(capsys):
    parse = lambda *x: T.parse_args(["--stage", "2b", "--recipe", "v2", *map(str, x)])
    was = vars(parse())
    old = {k: v for k, v in was.items() if k not in ("reason_denom", "drop_context_text")}          # a checkpoint of before
    on = vars(parse("--reason-denom", 415, "--drop-context-text", 1))
    for ck in (was, old):
        T.check_resume_args(parse(), ck)
    T.check_resume_args(parse("--reason-denom", 415, "--drop-context-text", 1), on)
    for args, ck, said in ((("--reason-denom", 415), was, "reason_denom=0, not 415"), (("--reason-denom", 415), old, "reason_denom=0, not 415"),
                           (("--drop-context-text", 1), was, "drop_context_text=0, not 1"), (("--drop-context-text", 1), old, "drop_context_text=0, not 1"),
                           (("--reason-denom", 415), on, "drop_context_text=1, not 0"), (("--drop-context-text", 1), on, "reason_denom=415, not 0"),
                           (("--reason-denom", 300, "--drop-context-text", 1), on, "reason_denom=415, not 300")):
        with pytest.raises(SystemExit) as e:
            T.check_resume_args(parse(*args), ck)
        assert said in str(e.value) and "--allow-resume-changes" in str(e.value), e.value
        capsys.readouterr()
        T.check_resume_args(parse(*args, "--allow-resume-changes"), ck)
        assert said in capsys.readouterr().out
    for args in (["--reason-denom", "-1"], ["--reason-denom", "nan"], ["--reason-denom", "inf"], ["--drop-context-text", "2"],
                 ["--reason-denom", "415", "--reasoning", "0"], ["--drop-context-text", "1", "--reasoning", "0"]):
        with pytest.raises(SystemExit):
            parse(*args)


def test_resume_old_checkpoint(runs):
    """A checkpoint written by the code of before goes on here as it does there, to the straight run's weights, and is refused with a switch on."""
    _, _, half = runs("old-half", *SMALL, "--stop-at", "3", old=True)
    assert half["step"] == 3
    said = runs("old-refused", *SMALL, "--reason-denom", "415", copy="old-half", fail=True)
    assert "reason_denom=0, not 415" in said
    out, rows, ck = runs("old-on", *SMALL, copy="old-half")
    _, rows0, ck0 = runs("old-old", *SMALL, copy="old-half", old=True)
    assert "resumed from step 3" in out and differs(ck, ck0) == [] and differs(ck["model"], runs("now", *SMALL)[2]["model"]) == []
    assert all(same_line(rows0[s], rows[s]) for s in range(4, 7))


# ---------- the mix cache ----------
NAME = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import train as T, mix_cache as MC, v2_frames as VF
a = T.parse_args(["--stage", "2b", "--recipe", "v2", "--data-root", sys.argv[3], *sys.argv[4:]])
print(json.dumps([MC.fingerprint(s, a, VF.store_root(a), [a.reasoning_parquet]) for s in ("train", "val")]))
"""


def test_mix_cache_name(head):
    """The cache file's name, from the code of before and from this one, with the switches off and on."""
    smoke_data.make_root(DATA)
    smoke_data.make_v2_root(DATA)

    def name(root, *flags):
        p = subprocess.run([sys.executable, "-c", NAME, str(root), str(root.parent / "06-v2-data"), str(DATA), *flags], env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    was = name(head)
    assert was == name(HERE) == name(HERE, "--reason-denom", "415", "--drop-context-text", "1")
    assert was[0] != was[1] and was != name(HERE, "--wrist", "1")


def test_mix_cache_file(runs, tmp_path):
    """A cache that the code of before built is loaded by this one, switches off and on, and gives the same run."""
    smoke_data.make_v2_root(DATA)
    env = dict(OPI_V2_ALLOW_NO_FAST="1", OPI_V2_LABELS="off", OPI_V2_RESEARCH_UNFILTERED="1", OPI_V2_MIX_CACHE=str(tmp_path / "c"), **T2.NO_FILTERS)
    flags = ["--v2-data", "v2_frames:source", "--allow-mix-drift", "--steps", "2", "--val-every", "0"]
    out, a, x = runs("mix-before", *flags, old=True, **env)
    files = sorted(f.name for f in (tmp_path / "c").glob("*.mix"))
    assert out.count("): built in") == len(files) == 2
    for run, more in (("mix-now", ()), ("mix-on", ("--reason-denom", "415", "--drop-context-text", "1"))):
        out, b, y = runs(run, *flags, *more, **env)
        assert "): built in" not in out and out.count(" loaded in ") == 2
        assert sorted(f.name for f in (tmp_path / "c").glob("*.mix")) == files
        if not more:
            assert differs(x, y) == [] and all(same_line(a[s], b[s]) for s in a)


# ---------- M2: --resize ----------
def sim_module(path=SIM):
    pytest.importorskip("cv2")
    pytest.importorskip("transforms3d")
    spec = importlib.util.spec_from_file_location("sim_eval_" + str(abs(hash(str(path)))), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def old_sim(head):
    return head.parent / "01-noise-into-motion" / "policy" / "sim_eval.py"


def test_resize(head):
    S, B = sim_module(), sim_module(old_sim(head))
    noise = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    env = S.FakeEnv("widowx_spoon_on_towel")
    for frame in (noise, S.camera_frame(env.reset()[0])):
        before = B.resize_frame(frame)
        assert np.array_equal(before, S.resize_frame(frame)) and np.array_equal(before, S.resize_frame(frame, "cv2"))
        pil = S.resize_frame(frame, "pil")
        assert pil.shape == (256, 256, 3) and pil.dtype == np.uint8 and not np.array_equal(pil, before)
        assert np.array_equal(pil, np.asarray(Image.fromarray(frame).resize((256, 256), Image.Resampling.LANCZOS)))
    # it smooths first: of noise, which is all fine detail, far less is left
    assert S.resize_frame(noise, "pil").std() < 0.8 * S.resize_frame(noise).std()
    with pytest.raises(ValueError):
        S.resize_frame(noise, "area")


def server(v2):
    """A stand-in for sim_server.py that holds still and keeps every request."""
    got = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def answer(self, data):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.answer(json.dumps(dict(run_id="r2-stub", ckpt="stub", step=7, params=1, stats_sha256="0", flow_steps=10, precision="fp32", device="cpu", lm="stub",
                                        v2=dict(past_seconds=[5, 4, 3, 2, 1], quality=1.0) if v2 else None)).encode())

        def do_POST(self):
            z = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
            got.append({k: z[k] for k in z.files})
            buf = io.BytesIO()
            np.savez(buf, chunk_norm=np.zeros((8, 7), np.float32), chunk_raw=np.zeros((8, 7), np.float32), state_norm=np.zeros(7, np.float32), seconds=0.0, nonfinite=0)
            self.answer(buf.getvalue())

        def log_message(self, *a):
            pass
    h = http.server.ThreadingHTTPServer(("localhost", 0), Handler)
    threading.Thread(target=h.serve_forever, daemon=True).start()
    return h, got


@parametrize("v2", [False, True])
def test_client_resize(head, tmp_path, v2):
    """sim_client.py on the drawn stand-in: with the default every request is the one of before, byte for byte; with pil the
    current and the past frames are Pillow's; the summary and the folder's name say which."""
    S = sim_module()
    clips = ["--dry-run", "--no-page", "--videos", "none", "--episodes", "1", "--tasks", "widowx_spoon_on_towel"]
    res = {}
    for name, root, flags in (("before", head, []), ("cv2", HERE, []), ("pil", HERE, ["--resize", "pil"])):
        h, got = server(v2)
        try:
            p = subprocess.run([sys.executable, str(root / "sim_client.py"), "--server", f"http://localhost:{h.server_port}", "--out", str(tmp_path / name), *clips, *flags],
                               env=T2.ENV, capture_output=True, text=True)
        finally:
            h.shutdown()
            h.server_close()
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
        res[name] = got, json.loads((tmp_path / name / "results.json").read_text())
    (old, r0), (now, r1), (pil, r2) = (res[k] for k in ("before", "cv2", "pil"))
    assert len(old) == len(now) == len(pil) == 15 and ("past_images" in now[0]) == v2
    assert all(x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x) for x, y in zip(old, now))
    assert (r1["resize"], r2["resize"]) == ("cv2", "pil") and r1["protocol"] == r0["protocol"] and r2["protocol"]["image"] == r0["protocol"]["image"].replace("cv2", "pil")
    assert r1["tag"] == r0["tag"] and r2["tag"] == r0["tag"].replace("-dry-run", "-pil-dry-run")
    env, frames = S.FakeEnv("widowx_spoon_on_towel"), []
    frames.append(S.camera_frame(env.reset(options={"obj_init_options": {"episode_id": 0}})[0]))
    for _ in range(60):
        frames.append(S.camera_frame(env.step(np.r_[np.zeros(6), -1.0])[0]))      # a chunk of zeros: still, gripper closed
    small = [S.resize_frame(f, "pil") for f in frames]
    for call, x in enumerate(pil):
        assert np.array_equal(x["image"], small[4 * call]), call
        for k, back in enumerate((25, 20, 15, 10, 5)) if v2 else ():
            assert x["past_valid"][k] == (4 * call >= back) and (4 * call < back or np.array_equal(x["past_images"][k], small[4 * call - back])), (call, k)


def test_stage1_resize(head, tmp_path):
    """Stage 1's own client: the default gives the chunks and success of before, and the summary says how the frames were shrunk."""
    S, res = sim_module(), {}
    meta = tmp_path / "data" / "datasets" / "bridge_jpeg" / "meta"          # no statistics: its stand-in ones; a made-up text vector
    meta.mkdir(parents=True)
    np.savez(meta / S.TEXT_SIM, instruction=np.array(["put the spoon on the towel"]), emb=np.random.default_rng(0).normal(size=(1, 768)).astype(np.float32))
    for name, script, flags in (("before", old_sim(head), []), ("cv2", SIM, []), ("pil", SIM, ["--resize", "pil"])):
        p = subprocess.run([sys.executable, str(script), "--dry-run", "--no-page", "--videos", "none", "--episodes", "1", "--tasks", "widowx_spoon_on_towel", "--device", "cpu",
                            "--data-root", str(tmp_path / "data"), "--out", str(tmp_path / name), *flags], env=T2.ENV, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
        npz = np.load(next((tmp_path / name).glob("*/*.npz")))
        res[name] = {k: npz[k] for k in npz.files}, json.loads((tmp_path / name / "results.json").read_text())
    assert all(np.array_equal(res["before"][0][k], res["cv2"][0][k]) for k in res["before"][0])
    assert not np.array_equal(res["cv2"][0]["chunks_raw"], res["pil"][0]["chunks_raw"])
    assert [res[k][1].get("resize") for k in ("cv2", "pil")] == ["cv2", "pil"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
