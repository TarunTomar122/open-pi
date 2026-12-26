"""Tests of reason_v2.py on a tiny made-up v2 store (no network, no GPU).

  uv run --with pytest --with numpy==2.5.5 --with pyarrow==26.0.1 --with pillow==13.0.0 \
      python -m pytest -q stages/00-set-the-table/data/test_reason_v2.py
"""
from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason_format as rf  # noqa: E402
import reason_v2 as V  # noqa: E402


def make_store(root: Path, source="droid", embodiment="franka_droid", fps=15.0, step=3, n_eps=6, rows=31):
    d = root / "datasets" / "v2" / source
    (d / "meta").mkdir(parents=True)
    (d / "data").mkdir()
    (d / "frames").mkdir()
    json.dump(dict(embodiment=embodiment, camera="observation.images.x"), open(d / "meta" / "info.json", "w"))
    from PIL import Image
    eps, cols = [], {k: [] for k in ("episode", "row", "frame", "state", "action", "jpeg_offset", "jpeg_size")}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for e in range(n_eps):
            eps.append(dict(episode=e, tag="franka", instruction=f"put the block {e} in the bowl" if e != 3 else "",
                            instructions=[f"put the block {e} in the bowl", "place the block in the bowl"],
                            fps=fps, step=step, n_rows=rows, shard=0, split="train"))
            for r in range(rows):
                im = Image.new("RGB", (256, 256), (r * 8 % 255, e * 40, 100))
                b = io.BytesIO()
                im.save(b, "JPEG")
                data = b.getvalue()
                ti = tarfile.TarInfo(f"{e}/{r}.jpg")
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
                off = tar.offset - ((len(data) + 511) // 512) * 512
                # the arm moves forward for the first half, then up; the gripper closes at row 12
                x = 0.01 * min(r, 15)
                z = 0.01 * max(0, r - 15)
                state = [x, 0.0, z, 0.0, 0.0, 0.0, 1.0 if r < 13 else 0.4]
                action = [0, 0, 0, 0, 0, 0, 1.0 if r < 12 else 0.0]
                for k, v in (("episode", e), ("row", r), ("frame", r * step), ("state", state), ("action", action),
                             ("jpeg_offset", off), ("jpeg_size", len(data))):
                    cols[k].append(v)
    (d / "frames" / "shard-0000.tar").write_bytes(buf.getvalue())
    pq.write_table(pa.table(cols), d / "data" / "shard-0000.parquet")
    pq.write_table(pa.Table.from_pylist(eps), d / "meta" / "episodes.parquet")
    return d


def args(root, **kw):
    a = dict(root=root, source="droid", sources="droid", n=None, seed=0, run="t", max_chains=None, workers=4,
             min_workers=2, chains=2, out="sheet-t")
    a.update(kw)
    return SimpleNamespace(**a)


def fake_reply(task_ids, motion_ids):
    steps = []
    for k, t in enumerate(task_ids):
        last = k == len(task_ids) - 1
        steps.append(dict(id=t, effort="high" if k == 0 else "low",
                          think="The {block} is near the {bowl}; keep going." if k else "The {block} lies left of the {bowl}. Reach it.",
                          subtask="done" if last else "pick up the block",
                          memory=dict(event="The block moves.", done=[last],
                                      objects=[dict(name="block", state="on the table"), dict(name="bowl", state="empty")])))
    return dict(chain_task="put the block in the bowl", plan=["put the block in the bowl"], objects=["block", "bowl"],
                episodes=[dict(episode=1, instruction_matches_video=True, task_done_at_end=True)], task_steps=steps,
                motion_steps=[dict(id=m, motion="The open {gripper} is above the {block}. Goal: reach it. Move forward.")
                              for m in motion_ids])


def test_words_and_gripper():
    assert V.eef_words(np.array([0.05, -0.025, -0.03, 0, 0, 0.3]), 1, 0) == ["forward", "right", "down",
                                                                             "rotate counterclockwise", "close gripper"]
    assert V.eef_words(np.array([0.005, 0, 0, 0, 0, 0]), 0, 1) == ["open gripper"]
    s = np.array([[0, 0, 0, 0, 0, 0, o] for o in (1, 1, 0.9, 0.4, 0.4, 0.4, 0.4, 0.4, 1)], float)
    a = np.array([[0, 0, 0, 0, 0, 0, c] for c in (1, 0, 0, 0, 0, 0, 1, 1, 1)], float)
    assert V.gripper_text(s, a, 0, 3.0, True) == "open"
    assert V.gripper_text(s, a, 2, 3.0, True) == V.CLOSING          # told to close, the jaws not yet shut
    assert V.gripper_text(s, a, 3, 3.0, True).startswith("closed, jaws stopped part-way")
    assert V.gripper_text(s, a, 3, 3.0, False) == "closed"
    assert V.gripper_text(s, a, 7, 3.0, False) == V.OPENING          # told to open, the jaws still shut
    assert V.gripper_text(s, a, 8, 3.0, True) == "open" and V.gripper_command(a, 7) == "open"
    assert V.holds_nothing("open") and V.holds_nothing(V.CLOSING) and not V.holds_nothing(V.OPENING)


def test_plan_parts_and_held_checks():
    assert V.instruction_parts("put the marker in the cup") == 1
    assert V.instruction_parts("move the blue and white bottle to the sink") == 1
    assert V.instruction_parts("pick blue chip bag from bottom drawer and place on counter") == 2
    assert V.instruction_parts("open then close the oven door") == 2
    assert V.instruction_parts("pick up the toy and put it on the plate, then move the other toy") == 3
    assert V.held_claims("The {gripper} holds the {pen}. It is near the {cup}.") == ["The {gripper} holds the {pen}."]
    assert V.held_claims("The open {gripper} holds nothing. It is not yet grasped; hold still.") == []
    assert V.held_claims("The {bowl} holds the soup. The {cup} is held up.") == ["The {cup} is held up."]
    assert V.held_claims("The open {gripper} still firmly holds the {lid} edge.") == ["The open {gripper} still firmly holds the {lid} edge."]
    shut = "The {gripper} is closing on the {ring}. Jaws are shut, a firm hold."
    assert V.held_claims(shut, "open") == [shut.split(". ")[0] + ".", "Jaws are shut, a firm hold."]
    assert V.held_claims(shut, V.CLOSING) == [] and V.held_claims("The {gripper} has not closed yet.", "open") == []
    assert V.held_claims("The {oven door} is closed. Close the {gripper} on the {cup}.", "open") == []
    assert V.held_claims("The {gripper} opened again after closing.", "open") == []
    assert V.held_claims("No object held. The open {gripper} presses the {drawer} shut.", "open") == []
    assert V.held_claims("The {gripper} is opening while holding the {can}.", "open") == []
    assert V.held_claims("The {gripper} holds final position.", "open") == []
    assert V.held_claims("The {gripper} still carries the {cube}. The jaws are closing.", "open") == [
        "The {gripper} still carries the {cube}.", "The jaws are closing."]
    # The prompt's example passes every check, with a plan of two steps done in order.
    ex = V.EXAMPLE
    e = dict(task_ids=[t["id"] for t in ex["task_steps"]], motion_ids=[m["id"] for m in ex["motion_steps"]],
             episodes=1, names=[], plan_range=[1, 5], ordered=True, parts=2, open_rows={"e1f00": "open", "e1f08": "open"})
    y = json.loads(json.dumps(ex))
    assert V.check(y, e) == ([], [])
    # A multi-part task with one plan step, steps done out of order, "it" in a step, and a held claim on an open row.
    y["plan"] = ["pick up the marker and put it in the cup"]
    for t in y["task_steps"]:
        t["memory"]["done"] = t["memory"]["done"][1:]
    errs = V.check(y, e)[1]
    assert any("one step per part" in x for x in errs) and any("instead of 'it'" in x for x in errs)
    y = json.loads(json.dumps(ex))
    y["task_steps"][1]["memory"]["done"] = [False, True]
    y["task_steps"][1]["think"] = "The {gripper} holds the {marker}."
    errs = V.check(y, e)[1]
    assert any("done in plan order" in x and "reorder the plan" in x for x in errs) and any("e1f08 think: the gripper hint here is 'open'" in x for x in errs)
    # A single-part task keeps its pick-up inside the one step; two objects may still be two steps.
    y = json.loads(json.dumps(ex))
    one = dict(e, parts=1)
    assert any("merge them" in x for x in V.check(y, one)[1])
    y["plan"] = ["close the left door", "close the right door"]
    assert not any("merge them" in x for x in V.check(y, one)[1])
    # Bridge's expect (no plan_range) keeps one plan step per episode.
    assert any("one step per episode" in x for x in rf.validate(json.loads(json.dumps(ex)), dict(e, plan_range=None)))


def test_chains_label_inputs_and_build(tmp_path):
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    base = tmp_path / "derived" / "reason-v2" / "droid"
    kf = pq.read_table(base / "keyframes.parquet").to_pylist()
    info = json.load(open(base / "chains.json"))
    assert info["chains"] == 5                         # episode 3 has no instruction
    assert info["cadence_rows"] == dict(motion=4, task=8, last_gap=3)
    one = [r for r in kf if r["chain_id"] == kf[0]["chain_id"]]
    assert [r["frame"] for r in one if r["is_task"]] == [0, 8, 16, 24, 30]
    assert all(r["hints"] == "none" and r["robot"] == "franka" for r in kf)
    by = {r["frame"]: r for r in one}
    assert by[0]["moves"][0] == "forward"
    assert "close gripper" in " ".join(by[8]["moves"] + by[12]["moves"])
    assert by[20]["moves"][0] == "up"
    assert by[30]["moves"] == ["end"]
    assert by[16]["gripper"].startswith("closed, jaws stopped part-way")

    # The request: system prompt, one text and one image per keyframe, the ids at the end.
    run = V.SourceRun(tmp_path, "droid", "t", None)
    cid = run.chains[0]
    msgs = V.build_messages(cid, run.by_chain[cid], run.frames, run.system)
    content = msgs[1]["content"]
    assert sum(c["type"] == "image_url" for c in content) == len(one)
    assert "Other phrasings" in content[0]["text"] and "Franka" in msgs[0]["content"]
    assert content[-1]["text"].startswith("Task-step ids, in order: e1f00, e1f08")
    assert "- gripper: open (nothing held in this frame)" in content[1]["text"]

    # A valid reply for every chain, then build: rows in v2.load_reasoning's layout, bare names.
    with open(run.dir / "attempts.jsonl", "w") as f:
        for c in run.chains:
            e = run.expects[c]
            y = fake_reply(e["task_ids"], e["motion_ids"])
            assert [x for x in V.check(y, e)[1] if V.JAWS not in x] == []
            f.write(json.dumps(dict(chain_id=c, try_=0, type="reply", raw="{}", reply=y, errors=[], usage=dict(
                prompt_tokens=1000, completion_tokens=200), seconds=1.0, finish_reason="stop") | {"try": 0}) + "\n")
    run.f.close()
    V.write_replies(run.dir, V.read_jsonl(run.dir / "attempts.jsonl"))
    V.cmd_build(args(tmp_path))
    t = pq.read_table(run.dir / "reasoning.parquet")
    for col in ("episode_index", "frame", "is_task", "memory_in", "effort", "think", "subtask", "memory_out", "motion",
                "latest_subtask", "hints", "robot", "source"):
        assert col in t.column_names
    rows = t.to_pylist()
    assert len(rows) == len(kf)
    first = rows[0]
    assert first["memory_in"] == "<memory>\n</memory>" and "{" not in first["think"] and "block" in first["think"]
    assert "(" not in first["motion"]                  # no points: hint-free
    q = json.load(open(run.dir / "quality.json"))
    assert q["valid"] == 5 and q["fail_rate"] == 0 and q["tokens_in_per_chain"] == 1000

    V.cmd_sheet(args(tmp_path))
    out = tmp_path / "derived" / "reason-v2" / "sheet-t"
    assert (out / "contact_sheet.jpg").exists() and len(list((out / "sheets").glob("*.jpg"))) == 2
    assert len(json.load(open(out / "chains.json"))) == 5


def test_quota_errors():
    assert V.is_quota(402, "")
    assert V.is_quota(429, '{"error": "You exceeded your current quota"}')
    assert V.is_quota(403, "budget exhausted for this key")
    assert not V.is_quota(429, "rate limit reached, slow down")
    assert not V.is_quota(500, "quota")


def test_pick_round_robin():
    et = [dict(episode=i, instruction=f"task {i % 3}", n_rows=20, fps=3.0, step=1) for i in range(30)]
    got = V.pick_episodes(et, dict(n=6, min_s=1, max_s=60, by="instruction"), 0)
    assert sorted(V.norm_instr(e["instruction"]) for e in got) == ["task 0"] * 2 + ["task 1"] * 2 + ["task 2"] * 2


def test_pick_match_and_all():
    et = [dict(episode=i, set="multi_object" if i % 2 else "single_object", instruction=f"task {i % 3}", n_rows=20,
               fps=3.0, step=1) for i in range(30)]
    got = V.pick_episodes(et, dict(n=None, min_s=1, max_s=60, by="random", match="multi"), 0)
    assert len(got) == 15 and all(e["set"] == "multi_object" for e in got)
    assert len(V.pick_episodes(et, dict(n=None, min_s=1, max_s=60, by="instruction"), 0)) == 30
    sel = V.SELECT
    assert sel["hydra"]["n"] is None and sel["armnetbench"]["n"] is None
    assert sel["fmb"]["n"] + sel["molmoact_household"]["n"] + sel["molmoact_tabletop"]["n"] + 570 == 2000


def test_gripper_scales_and_joint_words(tmp_path):
    (tmp_path / "meta").mkdir()
    q = lambda lo, hi: dict(p01=[0] * 6 + [lo], p99=[1] * 6 + [hi])
    json.dump(dict(gripper_state="minmax", gripper_action="none",
                   keys=dict(hydra=dict(state=q(0.0, 0.08), action=q(0.0, 1.0)))), open(tmp_path / "meta" / "stats.json", "w"))
    sc = V.gripper_scales(tmp_path)
    assert sc == {"hydra": ((0.0, 0.08), None)}
    S, A = np.zeros((3, 7)), np.zeros((3, 7))
    S[:, 6], A[:, 6] = [0.08, 0.04, 0.0], [1, 1, 0]
    V.scale_gripper(S, A, sc["hydra"])
    assert np.allclose(S[:, 6], [1, 0.5, 0]) and np.allclose(A[:, 6], [1, 1, 0])
    # SO-101 joints in degrees: 4 degrees count, 2 do not.
    assert V.joint_words(np.array([5.0, 2.0, -6.0, 0, 0, 0]), 1, 1, 4.0) == ["shoulder pan +", "elbow -"]
    long = dict(motion_ids=[f"e1f{k:02d}" for k in range(45)])
    assert V.tries_for(long) == V.LONG_TRIES and V.tries_for(dict(motion_ids=["e1f00"])) == 2
    long_text, other = ["e1f72 think: 26 words, the limit is 20", f"e1f08 subtask: 1-12 words, no braces, no digits; {rf.ONLY_LONG}: 19"], ["e1f08: the subtask is wrong"]
    short = dict(motion_ids=["e1f00"])
    assert V.tries_for(short, long_text) == 3 and V.tries_for(short, long_text + other) == V.tries_for(short, other) == V.tries_for(short, []) == 2 and V.tries_for(long, other) == V.LONG_TRIES
