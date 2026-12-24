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
#   "huggingface_hub>=0.34",
# ]
# ///
"""Laptop checks of stage 4 on a v1 run (stage4.py): small random models, the made-up data root of
smoke_data.py, and a made-up SOAR store and reasoning set written here.

  uv run stages/02-base-vla/test_stage4.py

Checks: the cleaning of the labels; which token each text position learns; the share and the draws;
the order of the value samples; the branch from a stage-3 checkpoint (weights, optimiser states by name,
the match with the old run), its schedule, a stop, a signal and a resume, and that the value expert changes no
other weight; best_of; and that hf_runs.py refuses to push such a run to a public repository.
"""
from __future__ import annotations

import io
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from smoke_test import DATA, OUT, fresh, metrics, run  # noqa: E402  (puts the stage folders on the path)
import vla as V  # noqa: E402
import stage4 as S4  # noqa: E402
import train as T  # noqa: E402
from batches import Prompter, robot_example  # noqa: E402

REASON, SOAR = OUT / "reasoning.parquet", OUT / "soar"
mem = lambda ev, steps, objs: "\n".join(["<memory>", ev, "<plan>", *steps, "</plan>", *objs, "</memory>"])


def make_reasoning():
    """Chains of two episodes: (0, 1) up to (22, 23) for training, (24, 25) for validation."""
    ep = pq.read_table(DATA / "datasets/bridge_jpeg/meta/episode_table.parquet").to_pylist()
    rows = []
    for c in range(0, 26, 2):
        texts = ["lift the red block", "open the drawer"]
        for pos in (0, 1):
            m_in = "<memory>\n</memory>" if pos == 0 else mem("The block was lifted.", ["[x] " + texts[0], "[ ] " + texts[1]],
                                                                   ["red block: on the table", "drawer: closed"])
            for fr in range(0, 16, 4):
                task = fr % 8 == 0
                done = pos == 1 and fr == 8
                m_out = mem("The gripper is near.", [("[x] " if pos == 1 else "[ ] ") + texts[0], ("[x] " if done else "[ ] ") + texts[1]],
                            ["red block: on the table", "drawer: closed"]) if task else None
                rows.append(dict(episode_index=c + pos, frame=fr, is_task=task, split=ep[c + pos]["split"].replace("val", "validation"),
                                 memory_in=m_in if task else None, effort="low" if task else None,
                                 think="The gripper is near the target. The drawer is closed. Reach down." if task else None,
                                 subtask=("done" if done else "reach down") if task else None, memory_out=m_out,
                                 motion="The gripper is open. Goal: reach the target. Move down.", latest_subtask="reach down",
                                 chain_id=f"c{c}", chain_len=2, position=pos, instruction=texts[pos],
                                 objects=["red block", "drawer"]))
                if task:
                    m_in = m_out
    rows[0] = dict(rows[0], think="Take the [redacted].")
    pq.write_table(pa.Table.from_pylist(rows), REASON)


def make_soar():
    stats = json.loads((DATA / "datasets/bridge_jpeg/meta/stats.json").read_text())
    rng = np.random.default_rng(3)
    for d in ("meta", "data", "frames"):
        (SOAR / d).mkdir(parents=True, exist_ok=True)
    eps, rows, blob = [], [], bytearray()
    for e in range(24):
        eps.append(dict(episode=e, split="train" if e < 16 else "val", shard=0, instruction=f"put the cup in bowl {e // 4 % 2}",
                        success=e % 2 == 0, match_group=f"g{e // 4 % 2}"))
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (256, 256, 3), np.uint8)).save(buf, format="JPEG")
        L = 24
        for j in range(L):
            rows.append(dict(episode=e, row=j, state=rng.normal(0, .1, 7).astype(np.float32).tolist(),
                             action=rng.normal(0, .02, 7).astype(np.float32).tolist(), jpeg_offset=len(blob), jpeg_size=len(buf.getvalue())))
        blob += buf.getvalue()
    pq.write_table(pa.Table.from_pylist(eps), SOAR / "meta/episodes.parquet")
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    f7 = lambda k: pa.FixedSizeListArray.from_arrays(pa.array(np.array(cols[k], np.float32).ravel()), 7)
    pq.write_table(pa.table({**cols, "state": f7("state"), "action": f7("action")}), SOAR / "data/shard-0000.parquet")
    (SOAR / "frames/shard-0000.tar").write_bytes(bytes(blob))
    (SOAR / "meta/info.json").write_text(json.dumps(dict(source="soar", value_only=True)))
    a, s = stats["action"], stats["state"]
    pick = lambda d: {k: d[k][:6] for k in ("p01", "p99")}
    (SOAR / "meta/stats.json").write_text(json.dumps(dict(keys=dict(soar=dict(action=pick(a), state=pick(s))))))


def test_cleaning():
    r = S4.Reasoning(REASON, "train")
    assert r.stats["redacted"] == 1 and r.stats["after a dropped one"] == 1, r.stats
    assert r.at(0, 0) is None and r.at(0, 5) is None and r.at(0, 9)["role"] == "context"
    a = r.at(2, 0)
    assert a["memory_in"] == "<memory>\n</memory>" and "drawer" not in json.dumps(a), a
    assert a["memory_out"] == mem("The gripper is near.", ["[ ] lift the red block"], ["red block: on the table"]), a
    assert "Reach down." in a["think"] and r.at(2, 4)["role"] == "motion"
    b = r.at(3, 0)
    assert b["memory_in"] == "<memory>\n</memory>" and "red block" not in json.dumps(b) and "drawer" in b["think"], b
    assert r.at(3, 8)["subtask"] == "done" and r.at(3, 12) is None          # nothing after the step is done
    everything = json.dumps([x for v in r.by.values() for _, x in v])
    assert "[redacted" not in everything
    print("cleaning:", dict(r.stats))


def prompter():
    from transformers import AutoTokenizer
    repo = V.LMS["qwen3"]["repo"]
    return Prompter(AutoTokenizer.from_pretrained(repo, revision=V.REVISIONS[repo]), "qwen3")


def test_tokens(p):
    r = S4.Reasoning(REASON, "train")
    plain, codes = robot_example(p, "lift it", [5, 6]), [5, 6]
    for j in (0, 4, 6):
        pieces = r.draw(p, 2, j)
        ex = robot_example(p, "lift it", codes, pieces)
        n = len(ex["ids"])
        assert all(len(ex[k]) == n for k in ("kind", "fast_code", "fast_tgt", "reason_tgt"))
        got = [ex["ids"][i + 1] for i, t in enumerate(ex["reason_tgt"]) if t >= 0]
        assert got == [t for t in ex["reason_tgt"] if t >= 0] == [t for ids, w in pieces if w for t in ids]
        assert ex["fast_tgt"][ex["prefix_len"] - 1] == 5 and ex["reason_tgt"][ex["prefix_len"] - 1] == -100
        assert (j == 6) == (not got)
    for k in ("ids", "kind", "fast_tgt", "prefix_len"):
        assert robot_example(p, "lift it", codes, [])[k] == plain[k]          # no text: stage 3's sequence exactly
    print("tokens: every written token is learned one position before it; without text the sequence is stage 3's")


def test_share(p):
    BridgeFrames = T.BridgeFrames
    fr = BridgeFrames("train", root=str(DATA))
    r = S4.Reasoning(REASON, "train")
    have, writes, gate = r.set_share(fr, 0.225)
    lab = r.labelled(fr)
    for i in range(len(fr)):
        at = r.at(fr.ep[i], fr.frame[i])
        assert lab[i] == (0 if at is None else 1 if at["role"] == "context" else 2)
    rows = np.random.default_rng(0).integers(0, len(fr), 6000)
    n = c = 0
    kinds = dict(full=0, sub=0, none=0)
    for d, i in enumerate(rows):
        if lab[i] == 0:
            continue
        c += 1
        t = r.draw(p, fr.ep[i], fr.frame[i], d)
        assert t == r.draw(p, fr.ep[i], fr.frame[i], d)
        kinds["none" if not t else "sub" if len(t) == 1 else "full"] += 1
    n = kinds["full"] + kinds["sub"]
    assert abs(n / 6000 - 0.225 * 0.75) < 0.02 and abs(kinds["full"] / n - 2 / 3) < 0.05, (kinds, have, gate)
    print(f"share: {have:.0%} of the frames have labels, gate {gate:.2f}; text on {n / 6000:.1%} of the draws")


def test_order():
    ep = np.repeat(np.arange(8), 12)
    soar = SimpleNamespace(ep=ep, frame=np.tile(np.arange(12), 8), row_len=np.full(96, 12),
                           success={e: e % 2 == 0 for e in range(8)}, group={e: e // 4 for e in range(8)})
    take = lambda step, n: [x for x, _ in zip(iter(S4.ValueOrder(range(50), soar, 0, 16, 4, step)), range(n))]
    a = take(0, 20 * 9)
    assert a[60:] == take(3, 20 * 6)
    for k in range(0, len(a), 20):
        assert all(s == "bridge" for s, _, _ in a[k:k + 16])
        w0, w1, f0, f1 = (i for _, i, _ in a[k + 16:k + 20])
        assert w1 == w0 + 4 and f1 == f0 + 4 and ep[w0] == ep[w1] and ep[f0] == ep[f1]
        assert soar.success[ep[w0]] and not soar.success[ep[f0]] and soar.group[ep[w0]] == soar.group[ep[f0]]
    print("value order: Bridge singles, SOAR pairs, success against failure of the same group; resumes at any step")


def test_schedule():
    a = SimpleNamespace(steps=30000, decay_frac=0.1667, decay_to=0.1, lr_new=1e-4, lr_lm=1e-5, lr_vision=5e-6, value_lr=1e-4,
                        value_warmup=1000, branch_step=21000, freeze_steps=1000, ramp_steps=1000, vision_freeze_steps=1000,
                        vision_ramp_steps=1000)
    s = T.Schedule(a)
    for g, peak in (("new", 1e-4), ("lm", 1e-5), ("vision", 5e-6)):
        assert all(math.isclose(s.lr(g, k), peak) for k in (21000, 21500, 22000, 24999))
    for k, want in ((21000, 1e-7), (21499, 5e-5), (21999, 1e-4), (24999, 1e-4)):
        assert math.isclose(s.lr("value", k), want, rel_tol=1e-9), (k, s.lr("value", k))
    for g, b in s.base.items():
        assert s.lr(g, 25100) < b and abs(s.lr(g, 29999) - 0.1 * b) < 1e-12
    print("schedule: old rates at their peak from 21,000 to 25,000, value warm-up over 1,000 steps, then down to a tenth")


def args(rid, *extra):
    return ["train.py", "--smoke", "--stage", "2b", "--video", "--lm", "qwen3", "--run-id", rid, *extra]


load = lambda rid: torch.load(OUT / rid / "ckpt" / "latest.pt", map_location="cpu", weights_only=False)


def test_branch():
    fresh("s2a-forstage4")
    run(["train.py", "--smoke", "--stage", "2a", "--lm", "qwen3", "--run-id", "s2a-forstage4", "--no-baseline"])
    init = ["--init", OUT / "s2a-forstage4" / "final.pt"]
    ids = ["s3-src", "s3-straight", "s4-plain", "s4-reason", "s4-both", "s4-cut"]
    for r in ids:
        fresh(r)
    run(args("s3-src", *init, "--steps", 10, "--stop-at", 5))
    run(args("s3-straight", *init, "--steps", 10))
    src = OUT / "s3-src" / "ckpt" / "latest.pt"
    br = ["--steps", 10, "--branch-from", src]
    out = run(args("s4-plain", *br))
    a, b = metrics("s3-straight"), metrics("s4-plain")
    assert all(a[s] == b[s] for s in range(6, 11)), (a, b)          # data, noise, optimiser and rates all carried over
    print("branch: without new parts the new run repeats the old run's steps 6 to 10 digit for digit")
    reason = ["--reasoning", REASON, "--reason-share", 0.6]
    value = ["--value", "--value-soar", SOAR, "--value-warmup", 2, "--val-value-samples", 64]
    run(args("s4-reason", *br, *reason))
    out = run(args("s4-both", *br, *reason, *value))
    print("\n".join(l for l in out.splitlines() if l.startswith(("[graft]", "[lr]", "[data]", "reasoning:", "value:", "branched", "step ")) or "AUROC" in l))
    x, y = metrics("s4-reason"), metrics("s4-both")
    assert all(x[s] == y[s] for s in x if s > 5) and any("reason" in y[s] for s in y), (x, y)
    wa, wb = load("s4-reason")["model"], load("s4-both")["model"]
    assert all(torch.equal(wa[k], wb[k]) for k in wa) and any(k.startswith("value.") for k in wb)
    print("isolation: with and without the value expert every other weight ends bit-identical")
    run(args("s4-cut", *br, *reason, *value, "--stop-at", 7))
    out = run(args("s4-cut", *reason, *value, "--steps", 10, "--branch-from", src))
    assert "resumed from step 7" in out and "branched" not in out
    c, d = load("s4-both"), load("s4-cut")
    for part in ("model", "value_slow"):
        assert all(torch.equal(c[part][k], d[part][k]) for k in c[part]), part
    assert all(torch.equal(c["eval_ema"]["shadow"][k], d["eval_ema"]["shadow"][k]) for k in c["eval_ema"]["shadow"]) if "eval_ema" in c else True
    for i, s in c["opt"]["state"].items():
        assert all(torch.equal(torch.as_tensor(s[k]), torch.as_tensor(d["opt"]["state"][i][k])) for k in s)
    names = [n for g in d["opt_names"].values() for n in g]
    steps = {n: float(d["opt"]["state"][i]["step"]) for i, n in enumerate(names) if i in d["opt"]["state"]}
    assert all((v == 5) == n.startswith("value.") for n, v in steps.items() if n.startswith(("value.", "expert."))), steps
    assert d["branch"]["step"] == 5 and (OUT / "s4-cut" / "PRIVATE").exists()
    assert (OUT / "s4-cut" / "value-metrics.jsonl").exists() and not any("value" in v for v in metrics("s4-cut").values())
    print("resume: stopped at 7 and resumed, all weights, averages and optimiser states end bit-identical")
    bad = torch.load(src, map_location="cpu", weights_only=False)
    st = bad["opt"]["state"]
    j = next(i for i in st if st[i]["exp_avg"].shape != st[0]["exp_avg"].shape)
    st[0], st[j] = st[j], st[0]
    torch.save(bad, OUT / "bad.pt")
    fresh("s4-bad")
    try:
        run(args("s4-bad", "--steps", 10, "--branch-from", OUT / "bad.pt"))
        raise AssertionError("a checkpoint with swapped states was taken")
    except SystemExit:
        print("graft: a checkpoint with an optimiser state on a parameter of another shape is refused")


def test_two_ranks():
    """--gpus 2 (two processes on the CPU) against one: the same data, noise, losses and weights."""
    src = OUT / "s3-src" / "ckpt" / "latest.pt"
    # no perturbed chunks (one may be another sample of the batch) and no reasoning (its micro-batches are
    # regrouped within a rank): then every number is the same up to rounding
    base = ["--steps", 10, "--branch-from", src, "--device", "cpu", "--value", "--value-soar", SOAR, "--value-warmup", 2,
            "--val-value-samples", 64, "--value-negatives", 0, "--value-batch", 8, "--value-soar-share", 1.0]
    for rid, extra in (("s4-one", []), ("s4-two", ["--gpus", 2])):
        fresh(rid)
        run(args(rid, *base, *extra))
    a, b = metrics("s4-one"), metrics("s4-two")
    worst = max(abs(a[s][k] - b[s][k]) / abs(a[s][k]) for s in a if s > 5 for k in a[s])
    x, y = load("s4-one"), load("s4-two")
    dw = max(float((x["model"][k].float() - y["model"][k].float()).abs().max()) for k in x["model"])
    move = max(float((x["model"][k].float() - v.float()).abs().max()) for k, v in torch.load(src, map_location="cpu", weights_only=False)["model"].items())
    # Against the parameter's own norm, but not below a millionth of the whole gradient's: some biases have a
    # gradient of zero in theory, and what is left is rounding.
    whole = math.sqrt(sum(float(s["exp_avg"].norm()) ** 2 for s in x["opt"]["state"].values()))
    dg = max(float((s["exp_avg"] - y["opt"]["state"][i]["exp_avg"]).norm() / max(float(s["exp_avg"].norm()), 1e-6 * whole))
             for i, s in x["opt"]["state"].items())
    assert set(a) == set(b) and torch.equal(x["gen"], y["gen"]) and torch.equal(x["vgen"], y["vgen"])
    print(f"2 ranks against 1 over 5 steps: losses within {worst:.1e}, gradient averages within {dg:.1e}, weights within {dw:.1e} "
          f"(they moved by up to {move:.1e}); the noise streams end in the same place")
    assert worst < 1e-4 and dg < 1e-3 and dw < 1e-3 * move, (worst, dg, dw, move)
    # everything on, with a stop and a resume on 2 ranks, and a resume on 1
    full = ["--steps", 10, "--branch-from", src, "--device", "cpu", "--gpus", 2, "--reasoning", REASON, "--reason-share", 0.6, "--value",
            "--value-soar", SOAR, "--value-warmup", 2, "--val-value-samples", 64, "--value-batch", 8, "--value-soar-share", 1.0]
    for rid in ("s4-two-a", "s4-two-b"):
        fresh(rid)
    run(args("s4-two-a", *full))
    run(args("s4-two-b", *full, "--stop-at", 7))
    out = run(args("s4-two-b", *full))
    x, y = load("s4-two-a"), load("s4-two-b")
    assert "resumed from step 7" in out and all(torch.equal(x["model"][k], y["model"][k]) for k in x["model"])
    print("2 ranks, everything on: stopped at 7 and resumed, the weights end bit-identical")
    fresh("s4-move")
    run(args("s4-move", *full, "--gpus", 1, "--stop-at", 7))
    out = run(args("s4-move", *full))
    assert "resumed from step 7" in out and "2 GPUs" in out
    print("a run that started on 1 rank resumes on 2")
    # a signal while it trains: it saves and stops within a step or two, whenever the signal comes
    fresh("s4-signal")
    cmd = [sys.executable, *map(str, args("s4-signal", *full, "--steps", 500))]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=Path(__file__).parent)
    at, seen = None, ""
    for line in pr.stdout:
        seen += line
        if line.startswith("step ") and at is None:
            at = int(line.split()[1])
            time.sleep(0.4)
            pr.send_signal(signal.SIGUSR1)
    assert pr.wait() == 0 and "(signal" in seen, seen[-3000:]
    assert at < load("s4-signal")["step"] <= at + 5
    print(f"2 ranks: a signal after step {at} saves and stops at step {load('s4-signal')['step']}")


def test_best_of(p):
    torch.manual_seed(0)
    from smoke_test import robot_batch
    m = V.build("qwen3", "2b", weights="random", tiny=True, video=None, value=dict(width=512, mlp=1536)).eval()
    b = {k: v[:1] if isinstance(v, torch.Tensor) else v for k, v in robot_batch("qwen3").items()}
    first = torch.randn(1, V.CHUNK, V.ACT_DIM)
    noise = S4.extra_noise(first, 8)
    assert noise.shape == (8, V.CHUNK, V.ACT_DIM) and torch.equal(noise, S4.extra_noise(first, 8)) and torch.equal(noise[:1], first)
    x, q, k = S4.best_of(m, b, noise)
    alone = m.sample_actions(b, noise[k:k + 1])
    assert k == int(q.argmax()) and torch.allclose(x, alone, atol=1e-4)
    print("best of 8: the pick is the chunk its own noise gives alone")


def test_gates():
    """value_gates.py reads the SOAR store and a practice store (the same layout, another source name) and
    gives a verdict on all four checks, for a small random model."""
    import shutil
    practice = OUT / "practice"
    shutil.rmtree(practice, ignore_errors=True)
    shutil.copytree(SOAR, practice)
    (practice / "meta/info.json").write_text(json.dumps(dict(source="sim_practice")))
    st = json.loads((practice / "meta/stats.json").read_text())
    (practice / "meta/stats.json").write_text(json.dumps(dict(keys=dict(sim_practice=st["keys"]["soar"]))))
    a = dict(stage="2b", lm="qwen3", tiny=True, value=True)
    m = V.build("qwen3", "2b", weights="random", tiny=True, value=V.value_settings(a))
    ck, rep = OUT / "gates.pt", OUT / "value-gates.json"
    ema = {k: v.detach().float() for k, v in m.named_parameters() if v is not m.lm.word_table}
    torch.save(dict(model=m.state_dict(), step=3, args=a, ema=ema, ema_info=dict(decay=0.999)), ck)
    rep.unlink(missing_ok=True)
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "value_gates.py"), "--ckpt", str(ck), "--ema", "--soar", str(SOAR),
                        "--practice", str(practice), "--data-root", str(DATA), "--frames", "8", "--per-episode", "3", "--n", "3",
                        "--batch", "4", "--device", "cpu", "--out", str(rep)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads(rep.read_text())
    assert set(d["gates"]) == {"soar", "practice", "instruction", "chunks"} and all(type(v) is bool for v in d["gates"].values()), d
    assert d["practice"]["successes"] == d["practice"]["failures"] == 4 and d["weights"].startswith("EMA"), d
    print("gates: value_gates.py reads both stores and gives a verdict on all four checks")


def test_private():
    """hf_runs.py stops before it touches the Hub."""
    hub = Path(__file__).parent / "box" / "hf_runs.py"
    code = ("import sys, types\nsys.path.insert(0, %r)\nimport hf_runs as H\n"
            "class Hub:\n    private = False\n    def create_repo(self, *a, **k): self.made = k\n"
            "    def model_info(self, r): return types.SimpleNamespace(private=self.private)\n"
            "    def __getattr__(self, n): raise AssertionError('touched the Hub: ' + n)\n"
            "H.api = lambda: Hub()\n"
            "H.cmd_push(types.SimpleNamespace(run_id='s4', out=%r, page=%r, log=[], log_prefix='', big=False))\n"
            % (str(hub.parent), str(OUT / "s4-cut"), str(OUT / "run-page/runs/s4-cut")))
    for private in ("0", "1"):
        env = {**os.environ, "OPI_RUNS_PRIVATE": private, "OPI_PUSH_STATE": str(OUT / "push-test.json"), "HF_TOKEN": "none"}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        assert r.returncode and "refus" in (r.stdout + r.stderr) and "touched" not in r.stderr, (private, r.stdout, r.stderr)
    print("privacy: a folder marked PRIVATE is not pushed to a public repository, whatever the settings say")


def main():
    import smoke_data
    smoke_data.make_root(DATA)
    make_reasoning()
    make_soar()
    p = prompter()
    test_cleaning()
    test_tokens(p)
    test_share(p)
    test_order()
    test_schedule()
    test_best_of(p)
    test_gates()
    test_branch()
    test_two_ranks()
    test_private()
    print("all passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["gates"]:
        import smoke_data
        smoke_data.make_root(DATA)
        make_soar()
        test_gates()
        sys.exit()
    if sys.argv[1:] == ["ranks"]:      # after a full run: only the two-rank test
        test_two_ranks()
        test_private()
    else:
        main()
