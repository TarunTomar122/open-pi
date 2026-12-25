"""Tests of the second round of reasoning labels: two arms (yam_fk.py, reason_v2.TWO_ARMS), picks and joins
(reason_more.py). No network, no GPU; the command is in test_reason_v2.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reason_more as M  # noqa: E402
import reason_v2 as V  # noqa: E402
from test_reason_v2 import args, make_store  # noqa: E402
from yam_fk import gripper_pose, turned  # noqa: E402

HOME = [0, 60, 60, 0, 0, 0]


def test_yam_gripper_pose():
    p, R = gripper_pose([HOME, [15, 60, 60, 0, 0, 0], [0, 75, 60, 0, 0, 0]])
    assert np.allclose(p[0], [0.377, 0, 0.393], atol=2e-3) and np.allclose(R[0][:, 2], [1, 0, 0], atol=1e-3)
    assert p[1][1] > 0.08 and p[2][2] < p[0][2] - 0.05                  # base joint: to the left; shoulder: down
    v = turned(R[0], R[1])
    assert np.allclose(v, [0, 0, np.radians(15)], atol=1e-6) and np.allclose(turned(R[0], R[0]), 0)


def two_arm_rows():
    n = 41
    S, A = np.zeros((n, 14)), np.zeros((n, 14))
    S[:, :6] = S[:, 7:13] = HOME
    S[:, 7] += np.linspace(0, 80, n)                                     # the right arm turns to its left
    S[:, 6] = S[:, 13] = A[:, 6] = A[:, 13] = 1.0
    A[12:, 13], S[14:, 13] = 0.0, 0.3                                    # and closes at row 12
    return S, A


def test_two_arm_hints_and_checks():
    S, A = two_arm_rows()
    task, motion = V.keyframes(len(S), 5.0)
    h = V.two_arm_hints(S, A, motion, 5.0)
    assert h[0][0] == "left: open | right: open" and V.holds_nothing(h[0][0])
    assert h[24][0] == "left: open | right: closed" + V.PART_WAY and not V.holds_nothing(h[24][0])      # 0.3 open, told to shut
    assert h[0][2][0].startswith("left arm: stop; right arm: left") and h[40][2] == ["end"]
    assert "close gripper" in " / ".join(h[8][2] + h[12][2]) and "left arm: close" not in " / ".join(h[8][2] + h[12][2])
    krs = [dict(step_id=V.sid(r), frame=r, is_task=r in task, gripper=h[r][0], instruction="move the cup", instructions=["move the cup"], moves=h[r][2])
           for r in motion]
    e = V.expect_for(krs)
    assert e["grippers"] == ["left gripper", "right gripper"] and set(e["open_rows"]) == {"e1f00", "e1f08"}
    assert e["open_arms"]["e1f24"] == {"left": "open"}
    json.dumps(e)

    def reply(think24, name="right gripper"):
        steps = [dict(id=t, effort="high" if k == 0 else "low", think=think24 if t == "e1f24" else "The {cup} stands on the table.",
                      subtask="done" if k == len(task) - 1 else "move the cup",
                      memory=dict(event="The arm moves.", done=[k == len(task) - 1], objects=[dict(name="cup", state="on the table")]))
                 for k, t in enumerate(e["task_ids"])]
        return dict(chain_task="move the cup", plan=["move the cup"], objects=["cup"],
                    episodes=[dict(episode=1, instruction_matches_video=True, task_done_at_end=True)], task_steps=steps,
                    motion_steps=[dict(id=m, motion=f"The {{{name}}} is near the {{cup}}. Right arm moves left; left arm holds still.")
                                  for m in e["motion_ids"]])
    assert V.check(reply("The {right gripper} holds the {cup} while the {left gripper} is open."), e)[1] == []
    assert any("left gripper's hint" in x for x in V.check(reply("The {left gripper} holds the {cup}."), e)[1])
    assert any("left gripper's hint" in x for x in V.check(reply("The {cup} is held by the {left gripper}."), e)[1])
    early = reply("Keep going.")
    for st in early["task_steps"][1:]:
        st["subtask"], st["memory"]["done"] = "done", [True]
    assert e["busy"] == ["e1f16", "e1f24", "e1f32", "e1f40"] and any("the task goes on" in x for x in V.check(early, e)[1])
    assert any("{gripper} is not in the objects list" in x for x in V.check(reply("Keep going.", "gripper"), e)[1])


def test_aperture():
    def at(o0, o1, cmd):
        S, A = np.zeros((2, 7)), np.zeros((2, 7))
        S[:, 6], A[:, 6] = [o0, o1], cmd
        return V.aperture_text(S, A, 1)
    assert at(1, 1, 1) == "open" and at(0, 0, 0) == "closed" and at(0.5, 0.5, 0.5) == V.PARTLY
    assert at(0.45, 0.45, 0) == "closed" + V.PART_WAY and at(0.9, 0.6, 0) == V.SHUTTING and at(1, 0.9, 0) == V.CLOSING
    assert at(0, 0.05, 1) == V.OPENING and at(0.2, 0.5, 1).startswith("opening")


def test_two_arm_prompt():
    two, one = V.system_prompt("yam_bimanual"), V.system_prompt("franka_droid")
    assert "{gripper}" not in two.replace("never as {gripper}", "") and "annotated step" in two and "two arms, left and right" in two
    assert "annotated step" not in one and "Our robot has one arm" in one
    y = V.two_arm_example()
    e = dict(task_ids=[s["id"] for s in y["task_steps"]], motion_ids=[s["id"] for s in y["motion_steps"]], episodes=1,
             plan_range=[1, 5], ordered=True, parts=2, grippers=["left gripper", "right gripper"])
    assert V.check(y, e)[1] == []


def test_two_arm_scales(tmp_path):
    (tmp_path / "meta").mkdir()
    q = dict(p01=[0.0] * 14, p99=[1.0] * 6 + [100.0] + [1.0] * 6 + [50.0])
    json.dump(dict(gripper_state="minmax", gripper_action="minmax", keys=dict(k=dict(state=q, action=q))), open(tmp_path / "meta/stats.json", "w"))
    S = np.full((2, 14), 50.0)
    V.scale_gripper(S, S.copy(), V.gripper_scales(tmp_path)["k"])
    assert S[0, 6] == 0.5 and S[0, 13] == 1.0 and S[0, 5] == 50.0


def test_step_notes():
    e = dict(subtask_rows=[3, 10], subtasks=["Grab the shirt.", "Fold it"])
    assert V.step_notes(e, [0, 4, 8, 12]) == {4: "Grab the shirt", 8: "Grab the shirt", 12: "Fold it"}
    assert V.step_notes({}, [0]) == {}


def test_note_errors():
    krs = [dict(frame=f, note=n) for f, n in ((0, "Fold the trousers"), (100, "Pick up the hanger"), (150, "Place the trousers on the hanger"), (180, "reset"), (200, "reset"))]
    notes = V.note_spans(krs)
    assert notes == [("Fold the trousers", 0, 100), ("Pick up the hanger", 100, 150), ("Place the trousers on the hanger", 150, 180), ("reset", 180, 200)]
    st = lambda f, s: dict(id=f"e1f{f}", subtask=s)
    assert V.note_errors([st(8, "fold the trousers"), st(88, "pick up the hanger"), st(160, "place the trousers on the hanger"), st(168, "done"),
                          st(64, "reach for the hanger")], notes, 17.5) == []
    assert len(V.note_errors([st(64, "pick up the hanger"), st(112, "place the trousers on the hanger"), st(120, "done")], notes, 17.5)) == 3


def test_fix_number():
    r = dict(objects=["fake fruits", "bin"], plan=["a"], motion_steps=[dict(motion="lift the {fake fruit} to the {bin}, past the {cup}")],
             task_steps=[dict(id="e1f0", think="the {fake fruits}", memory=dict(objects=[dict(name="fake fruit", state="held")]))])
    assert len(V.rf.fix_number(r)) == 2
    assert r["motion_steps"][0]["motion"] == "lift the fake fruit to the {bin}, past the {cup}" and r["task_steps"][0]["think"] == "the {fake fruits}"
    assert r["task_steps"][0]["memory"]["objects"][0]["name"] == "fake fruits"


def test_pick():
    eps = [dict(episode=k, rows=10, group="ab"[k % 5 == 0]) for k in range(50)]
    got = M.pick(eps, 100, "instruction")
    assert len(got) == 10 and sum(e["group"] == "b" for e in got) == 5   # one of each group in turn
    assert len(M.pick(eps, 95, "random")) == 10 and M.pick(eps, 100, "instruction")[:4] == M.pick(eps, 40, "instruction")


def test_plan_file_chains_and_publish(tmp_path):
    d = make_store(tmp_path, source="so100_v1", embodiment="so100")
    q = dict(p01=[0.0] * 7, p99=[1.0] * 7)
    json.dump(dict(gripper_state="minmax", gripper_action="minmax", keys=dict(so100_v1=dict(state=q, action=q))), open(d / "meta/stats.json", "w"))
    plan = tmp_path / "p.json"
    text = "place the red block"
    json.dump(dict(select={}, episodes=[dict(episode=4, instructions=[text]), dict(episode=1, instructions=["b c d"])]), open(plan, "w"))
    V.cmd_chains(args(tmp_path, source="so100_v1", plan=str(plan)))
    kf = pq.read_table(tmp_path / "derived/reason-v2/so100_v1/keyframes.parquet").to_pylist()
    assert [kf[0]["episode_index"], kf[-1]["episode_index"]] == [4, 1] and kf[0]["instructions"] == [text] and kf[0]["note"] is None
    a, b = (pa.table(dict(episode_index=pa.array(e, pa.int64()), x=e)) for e in ([1, 1, 2], [2, 3]))
    t = M.join(a, b.append_column("note", pa.array([None, "n"])))
    assert t["episode_index"].to_pylist() == [1, 1, 2, 3] and t["note"].to_pylist() == [None, None, None, "n"]


def test_first_labels(tmp_path):
    d = tmp_path / "derived/reason-v2/s/label-off"
    d.mkdir(parents=True)
    t = pa.table(dict(episode_index=[1]))
    assert M.first_labels("s", tmp_path) is None
    pq.write_table(t, d / "reasoning.parquet")
    assert M.first_labels("s", tmp_path) == d / "reasoning.parquet"
    pq.write_table(t.replace_schema_metadata({M.KEY: M.JOINED}), d / "reasoning.parquet")
    assert M.first_labels("s", tmp_path) is None                         # a source that had none before the publish
    pq.write_table(t, d / "reasoning-first.parquet")
    assert M.first_labels("s", tmp_path) == d / "reasoning-first.parquet"
