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


def ended_early(n=5, ok=True, **more):
    """An episode of n task steps, a motion step between each two, called done from the third step on."""
    rows, prev = [], "<memory>\n</memory>"
    for k in range(n):
        done = k >= 2
        mem = (f"<memory>\n{'Task completed; block in the bowl.' if done else 'Moved the block.'}\n<plan>\n[{'x' if k else ' '}] pick up the block\n"
               f"[{'x' if done else ' '}] put the block in the bowl\n</plan>\nblock: {'in the bowl' if done else 'held'}\n</memory>")
        sub = "done" if done else "carry the block to the bowl"
        base = dict(episode_index=7, chain_id="s-7", chain_len=1, position=0, task_done_at_end=ok, instruction="put the block in the bowl", **more)
        rows.append(dict(base, frame=8 * k, is_task=True, memory_in=prev, effort="low", subtask=sub, latest_subtask=sub, memory_out=mem,
                         think="The block rests in the bowl; the task is complete." if done else "The first step is done. Carry the block to the bowl.",
                         motion="The block is in the bowl. Goal: remain idle. Stop." if done else "The held block moves. Goal: reach the bowl. Move left, then stop."))
        rows.append(dict(base, frame=8 * k + 4, is_task=False, memory_in=None, effort=None, think=None, subtask=None, memory_out=None, latest_subtask=sub,
                         motion="Episode complete. Goal: end task. End." if done else "The held block moves. Goal: reach the bowl. Move left."))
        prev = mem
    return rows[:-1]


def early_claims(rows, last):
    """Every early claim left in the rows, read without clean_ends' own patterns."""
    import re
    said = re.compile(r"\b(?:task|every step|episode)\b[^.;]*\b(?:done|complete|completed|over)\b|\bstops?\b|\bend\b|\bidle\b", re.I)
    out = []
    for r in rows:
        if r["frame"] < last:
            out += [(r["frame"], k, r[k]) for k in ("think", "motion", "subtask", "latest_subtask", "memory_out") if r[k] and (r[k] == "done" or said.search(r[k]))]
            if r["is_task"] and "[ ] put the block in the bowl" not in r["memory_out"]:
                out.append((r["frame"], "ticked", r["memory_out"]))
    return out


def test_clean_ends():
    import collections
    from reason_ends import claims, clean_ends
    rows = ended_early()
    keep = [dict(r) for r in rows]
    count = collections.Counter()
    new = clean_ends(rows, count)
    assert rows == keep and len(early_claims(rows, 32)) > 10 and early_claims(new, 32) == []
    assert count["episodes with an early end"] == 1 and count["rows with an early end"] == 4 and clean_ends(new) == new
    # the last step of a successful episode is as it was, but the memory it reads has the step still open
    assert {k: v for k, v in new[-1].items() if k != "memory_in"} == {k: v for k, v in rows[-1].items() if k != "memory_in"}
    tasks = [r for r in new if r["is_task"]]
    assert all(b["memory_in"] == a["memory_out"] for a, b in zip(tasks, tasks[1:])) and new[-1]["subtask"] == "done"
    # what is true stays: the step before is ticked and said to be done, the scene, the way the arm moves
    assert new[0]["think"] == rows[0]["think"] and "[x] pick up the block" in new[4]["memory_out"]
    assert new[4]["think"] == "The block rests in the bowl. Hold position." and new[4]["subtask"] == "put the block in the bowl"
    assert new[0]["motion"].endswith("Move left, then hold still.") and "\nBlock in the bowl.\n" in new[4]["memory_out"]
    # an episode that fails has no step that may say it
    failed = clean_ends(ended_early(ok=False))
    assert early_claims(failed, 1 << 30) == [] and failed[-1]["subtask"] != "done"
    # a chain of two episodes (Bridge): the first one's own step stays open until its end, and is ticked in the second
    plan = lambda a, b, e: f"<memory>\n{e}\n<plan>\n[{a}] open the drawer\n[{b}] lift the spoon\n</plan>\n</memory>"
    row = lambda e, f, a, b, sub, **k: dict(episode_index=e, chain_id="c", chain_len=2, position=e, task_done_at_end=True, frame=f, is_task=True, memory_in=None,
                                            effort="low", think="The drawer is open.", subtask=sub, latest_subtask=sub, motion="Goal: x. Move up.", memory_out=plan(a, b, "Moved."), **k)
    new = clean_ends([row(0, 0, " ", " ", "open the drawer"), row(0, 8, "x", " ", "reach for the spoon"), row(0, 12, "x", " ", "reach for the spoon"),
                      row(1, 0, "x", " ", "reach for the spoon"), row(1, 8, "x", "x", "done"), row(1, 9, "x", "x", "done")])
    assert [r["subtask"] for r in new] == ["open the drawer", "open the drawer", "reach for the spoon", "reach for the spoon", "lift the spoon", "done"]
    assert ["[x] open" in r["memory_out"] for r in new] == [False, False, True, True, True, True] and "[ ] lift" in new[4]["memory_out"]
    # no claims
    for x in ("The placement is not complete.", "The pick-up is done.", "Release it to complete the task.", "The task is not done yet.", "The can is knocked over.",
              "The open gripper holds nothing."):
        assert not claims(x), x
    for x in ("Task complete.", "Every step is done.", "The cup is on the shelf, so the task is done.", "No further action needed.", "Task goal reached.", "Task over.", "The task of placing the cup is complete.", "The task remains done."):
        assert claims(x), x


def test_no_contradiction():
    """A cleaned row says "let go and move clear" where the arm moves and "hold position" only where it is still."""
    from reason_ends import act, clean_ends, claims, moves, thing
    for x, want in (("Goal: idle. Move back, then stop.", True), ("Goal: stop. Stop.", False), ("Goal: rest. Hold still, then lift.", True),
                    ("Goal: rest. Move wrist flex +, elbow -.", True), ("Goal: x. Right arm holds still; left arm holds still.", False),
                    ("Goal: x. Right arm moves up.", True), ("The gripper is retreating. Goal: idle.", True), ("No motion. Goal: stop.", False), ("Goal: x. No motion.", False),
                    ("The gripper stops moving. Goal: stop.", False), (None, False)):
        assert moves(x) == want, x
    assert thing("put the red block in the bowl", ["bowl", "block"]) == "red block" and thing("put spoon on tray") == "spoon"
    assert thing("close the oven door", ["oven"]) == "oven door" and thing("pick up the marker and put it in the cup") == "marker"
    assert thing("stand the bottle upright on the table") == "bottle" and thing("wait") == "object"
    assert act("Goal: stop. Move up.", "pick up the can") == "keep hold of the can"                       # letting go would undo the task
    assert act("The gripper opens. Goal: stop. Move up.", "pick up the can") == act("Goal: stop. Move up.", "pick up the can and place it on the tray") \
        == "let go and move clear of the can"
    rows = ended_early()
    for r in rows:
        if 16 <= r["frame"] < 24:
            r["motion"] = "The open gripper is clear. Goal: hold position. Move backward."
        if r["frame"] == 24:
            r["think"], r["memory_out"] = "Task complete.", r["memory_out"].replace("Task completed; block in the bowl.", "Task completed.")
    new = {r["frame"]: r for r in clean_ends(rows)}
    clear = "et go and move clear of the block."
    assert new[16]["think"] == f"The block rests in the bowl. L{clear}" and new[16]["motion"] == f"The open gripper is clear. Goal: l{clear} Move backward."
    assert new[20]["motion"] == new[16]["motion"] and new[24]["motion"] == "The block is in the bowl. Goal: hold position. Hold still."
    assert new[24]["think"] == "Hold position." and "<memory>\nHold position.\n<plan>" in new[24]["memory_out"]
    assert clean_ends(list(new.values())) == list(new.values())
    text = str([{k: r[k] for k in ("think", "motion", "memory_in", "memory_out")} for f, r in new.items() if f < 32])
    assert "Keep going" not in text and "Still working" not in text and not claims(new[24]["think"], True)
    # before the first "done", a goal that only says "stop" while the arm moves names the step; a point is never cut in two
    early = clean_ends([dict(rows[0], motion="The block is near. Goal: stop. Move left.", think="The block (412, 388) is held, task done."), *rows[1:]])[0]
    assert early["motion"] == "The block is near. Goal: put the block in the bowl. Move left." and early["think"] == "The block (412, 388) is held."


def test_a_shut_gripper_does_not_let_go():
    """A shut gripper that the motion does not open has nothing to let go of: it holds the object still, or moves clear of it."""
    from reason_ends import act, clean_ends, shut
    part, step = "closed, jaws stopped part-way (probably holding something)", "insert the peg in the board"
    up = "The gripper is still. Goal: stop. Move up."
    say = lambda think, grip="closed", motion=up, step=step: act(motion, step, ["peg", "board"], think, grip)
    assert say("The closed gripper holds the peg seated in the board hole.") == "keep hold of the peg"                    # fmb 349
    assert say("The {peg} is in the {board}, held in the closed {gripper}.") == say(None, part) == say("Hold position.", part) == "keep hold of the peg"
    for x in ("Gripper closed on air.", "The peg rests in the board and the closed gripper is above it.", "The closed gripper holds still above the peg.", "The closed gripper holds position.",
              "The gripper is closed and empty after release, stay still.", "The closed gripper no longer holds the peg.", "The gripper is closed but idle, no object held.", "Final position held.", "The board holds the peg.", None):
        assert say(x) == "move clear of the peg", x
    # one text that calls it empty outweighs another; an empty box is no empty gripper; it may hold something else than the step's object
    assert say("The closed gripper is empty.", motion="The gripper still holds the peg. Goal: stop. Move up.") == "move clear of the peg"
    assert say("The peg is held in the closed gripper. The box is empty.") == "keep hold of the peg"
    assert act("The closed gripper holds bread. Goal: stop. Move left.", "open the oven door", ["oven door", "bread"], "The gripper is idle.", "closed") == "keep hold of the bread"
    assert say("The gripper holds the tongs.") == "keep hold of the object" and say("The gripper still holds it.") == "keep hold of the peg"
    assert say("The gripper is empty and clear of the peg.", part) == "move clear of the peg"
    # it opens now, it is open, or nothing is known of it (Bridge's gripper field is a point): as before
    for grip, motion in (("closed", "The gripper is above. Goal: stop. Move back, open gripper."), ("open", up), (None, up), ([412, 388], up)):
        assert say("The peg is held.", grip, motion) == "let go and move clear of the peg", (grip, motion)
    assert say(None, motion="The gripper is still. Goal: stop. Hold still.") == "hold position"
    assert say("The peg is held up.", step="pick up the peg") == "keep hold of the peg" and say("The gripper is empty.", step="pick up the peg") == "move clear of the peg"
    assert shut("left: closed | right: " + part) and not shut("left: closed | right: open") and not shut("closing (commanded to close)")
    # a row says one thing in all its texts
    rows = [dict(r, gripper="closed") for r in ended_early()]
    for r in rows:
        if 16 <= r["frame"] < 24:
            r["motion"] = "The closed gripper is above the bowl. Goal: hold position. Move backward."
    new = {r["frame"]: r for r in clean_ends(rows)}
    assert new[16]["think"] == "The block rests in the bowl. Move clear of the block." and "Goal: move clear of the block. Move backward." in new[16]["motion"] and "Goal: move clear" in new[20]["motion"]
    assert clean_ends(list(new.values())) == list(new.values())


def test_open_jaws_have_let_go():
    """Where the frame shows open jaws the cleaner says "move clear", not "let go and move clear"; not where a text says that they
    hold something, or the motion opens them now, and never for Bridge, whose gripper field is a point (run v1's records)."""
    from reason_ends import act, clean_ends, has_let_go
    up, step = "The gripper is still. Goal: stop. Move up.", "put the peg in the box"
    say = lambda think=None, motion=up, grip="open", gone=True: act(motion, step, ["peg", "box"], think, grip, gone)
    assert say() == say("The gripper is empty.") == "move clear of the peg" and say(gone=False) == "let go and move clear of the peg"
    assert say("The peg is held in the gripper.") == say(motion="The gripper holds the peg. Goal: stop. Move up.") == "let go and move clear of the peg"
    assert say(motion="The gripper is still. Goal: stop. Open gripper, then move up.") == "let go and move clear of the peg"
    jaws = lambda grip, rate=5.0: has_let_go(dict(gripper=grip, rate=rate))
    assert jaws("open") and jaws("left: open | right: open") and not jaws("open", None)
    assert not any(map(jaws, ("closed", "opening (commanded to open)", "partly open (it may be around something)", "left: open | right: closed", [412, 388], None)))

    def episode(grip, **more):
        rows = [dict(r, gripper=grip(r["frame"]), **more) for r in ended_early()]
        return [dict(r, motion="The gripper is above the bowl. Goal: hold position. Move backward.") if 16 <= r["frame"] < 32 else r for r in rows]
    new = {r["frame"]: r for r in clean_ends(episode(lambda f: "open" if f >= 16 else "closed", rate=5.0))}
    let, clear = "Let go and move clear of the block.", "Move clear of the block."
    assert all(let not in new[f]["think"] and clear in new[f]["think"] for f in (16, 24)) and f"Goal: {clear[0].lower()}{clear[1:]}" in new[20]["motion"]
    assert clean_ends(list(new.values())) == list(new.values())
    # a step that only picks up: "open" in the think does not turn the motion's "keep hold" into "let go" (so100_v3, 4394@24)
    pick = [dict(r, memory_out=(r["memory_out"] or "").replace("[x] pick up the block\n", "").replace("put the block in the bowl", "pick up the block") or None,
                 think=r["think"] and "The block is balanced on the open fingers of the gripper. Task complete.") for r in episode(lambda f: "open", rate=5.0)]
    new = {r["frame"]: r for r in clean_ends(pick)}
    assert "Goal: keep hold of the block." in new[24]["motion"] and new[24]["motion"] == {r["frame"]: r for r in clean_ends([dict(r, rate=None) for r in pick])}[24]["motion"]
    # run v1: a point for a gripper, or none, with or without a rate: the same records
    for grip in (lambda f: [500, 400], lambda f: None):
        a, b = clean_ends(episode(grip)), clean_ends(episode(grip, rate=5.0))
        assert [{k: v for k, v in r.items() if k != "rate"} for r in b] == a and let in a[4]["think"] and let in a[6]["think"]


def test_no_open_work_on_a_placed_object():
    """An early "task complete" becomes "still working on this step" only while the object is not in its place (yam_molmoact 931@200)."""
    from reason_ends import clean_ends, in_place
    say = lambda state, sub=None, step="put the red packet in the container": in_place(step, sub, f"<memory>\nX.\n<plan>\n[ ] {step}\n</plan>\nred packet: {state}\ndrawer: {state}\n</memory>")
    assert say("in container") and say("resting inside the container") and say("on the table", "move clear of the container") and say("closed", step="close the drawer")
    assert not any(map(say, ("on the table", "held above the container", "held in the container", "between the open fingers"))) and not say("half closed", step="close the drawer")
    assert not say("open", step="close the drawer") and not say("on the table", "pick up the red packet")
    from reason_ends import _LEAVE
    assert all(map(_LEAVE.search, ("return", "return to the start", "return the arm to its rest", "return the robot arm", "return the robot", "return the robot to its start"))) and not any(map(_LEAVE.search, ("return the cup to the shelf", "return the red cup", "return the robot toy to the box")))
    mem = lambda state: f"<memory>\nTask complete, waiting.\n<plan>\n[ ] put the red packet in the container\n</plan>\nred packet: {state}\n</memory>"
    row = lambda f, state, sub, **kw: dict(episode_index=0, frame=f, is_task=True, task_done_at_end=True, chain_id="x", chain_len=1, position=0, think="It rests.", subtask=sub, memory_in="<memory>\n</memory>",
                                           memory_out=mem(state), motion="It rests. Goal: wait. Hold still.", latest_subtask=sub, instruction="pack", **kw)
    event = lambda state, sub, **kw: clean_ends([row(0, state, sub, **kw), row(8, state, "done", **kw)])[0]["memory_out"].split("\n")[1]
    grip = dict(gripper="left: open | right: open", rate=5.0)
    assert event("in container", "move clear of the container", **grip) == "Hold position."
    assert event("on the table", "reach for the red packet", **grip) == "Still working on this step: put the red packet in the container."
    assert event("in container", "move clear of the container", gripper=[1, 2]).startswith("Still working")          # run v1's records stay


def chain_rows():
    """Bridge's shape: a chain of two episodes with one plan step each, called done early, and speaking of each other."""
    plan = lambda a, b, e: f"<memory>\n{e}\n<plan>\n[{a}] open the drawer\n[{b}] lift the red spoon onto the tray\n</plan>\ndrawer: open\n</memory>"
    rows, prev = [], "<memory>\n</memory>"
    for e, f, a, b, sub, event, think, motion in (
            (0, 0, " ", " ", "pull the handle", "The drawer is shut.", "The drawer (100, 200) is shut. Pull it.", "The gripper is near. Goal: pull. Move back."),
            (0, 8, "x", " ", "reach for the red spoon", "Episode one complete.", "The drawer is open, so the first step is done. The red spoon is on the table. Ready for the next episode.",
             "The open gripper is clear. Goal: go to the red spoon (5, 6). Move left."),
            (0, 16, "x", " ", "reach for the red spoon", "Drawer open; episode one done.", "The drawer is open. Episode one is complete. Next: the spoon.", "The gripper is clear. Goal: end episode. Stop."),
            (1, 0, "x", " ", "reach for the red spoon", "Starting episode two: gripper free.", "A new episode starts: the drawer stays open, so step one stays done. Reach for the spoon.",
             "The gripper is open. Goal: reach the spoon. Move left."),
            (1, 8, "x", "x", "done", "All episodes complete.", "The spoon is on the tray. All steps are done.", "The gripper is open. Goal: stop. Stop.")):
        mem = plan(a, b, event)
        rows.append(dict(episode_index=e, chain_id="c", chain_len=2, position=e, task_done_at_end=True, instruction_matches_video=True, instruction=["open the drawer", "lift the red spoon"][e],
                         frame=f, is_task=True, memory_in=prev, effort="low", think=think, subtask=sub, latest_subtask=sub, motion=motion, memory_out=mem))
        prev = mem
        rows.append(dict(rows[-1], frame=f + 4, is_task=False, memory_in=None, effort=None, think=None, subtask=None, memory_out=None, motion="The arm rests. Goal: wait. Stop."))
    return rows[:-1]


def test_own_episodes():
    import collections
    from reason_ends import clean_ends, matching, own_episodes
    rows = chain_rows()
    keep, count = [dict(r) for r in rows], collections.Counter()
    new = own_episodes(rows, count)
    assert rows == keep and own_episodes(new) == new and count["episodes cut from a chain"] == 2
    t = [r for r in new if r["is_task"]]
    assert t[0]["memory_out"] == "<memory>\nThe drawer is shut.\n<plan>\n[ ] open the drawer\n</plan>\ndrawer: open\n</memory>"
    assert t[3]["memory_in"] == "<memory>\n</memory>"                      # an episode starts with an empty memory, as at run time
    assert t[3]["memory_out"] == "<memory>\nGripper free.\n<plan>\n[ ] lift the red spoon onto the tray\n</plan>\ndrawer: open\n</memory>"
    assert all(b["memory_in"] == a["memory_out"] for a, b in ((t[0], t[1]), (t[1], t[2]), (t[3], t[4])))
    assert [r["subtask"] for r in t] == ["pull the handle", "done", "done", "reach for the red spoon", "done"]
    assert [r["latest_subtask"] for r in new if not r["is_task"]] == ["pull the handle", "done", "done", "reach for the red spoon"]
    assert t[0]["think"] == rows[0]["think"] and t[1]["think"] == "The drawer is open, so the step is done." and t[2]["think"] == "The drawer is open. Episode is complete."
    assert t[3]["think"] == "The drawer stays open. Reach for the spoon." and t[4]["think"] == "The spoon is on the tray. The task is done."
    assert t[1]["motion"] == "The open gripper is clear. Goal: let go and move clear of the drawer. Move left." and t[3]["motion"] == rows[6]["motion"]
    # with clean_ends after it: the first episode ends with "done" and says it nowhere before
    end = [r for r in clean_ends(new) if r["is_task"]]
    assert [r["subtask"] for r in end] == ["pull the handle", "open the drawer", "done", "reach for the red spoon", "done"]
    assert "[ ] open the drawer" in end[1]["memory_out"] and end[1]["memory_out"] == end[2]["memory_in"] and "[x] open the drawer" in end[2]["memory_out"]
    assert end[1]["think"] == "The drawer is open. Let go and move clear of the drawer."
    # a chain of one is left as it is; an episode whose instruction the video does not show is dropped, its neighbour stays
    one = ended_early()
    assert own_episodes(one) == one
    bad, count = [dict(r, instruction_matches_video=r["episode_index"] != 0) for r in rows], collections.Counter()
    assert {r["episode_index"] for r in matching(bad, count)} == {1} and count == dict(count, **{"episodes dropped": 1, "rows dropped": 6})
    assert matching(one) == one


def test_crop_points():
    """Points and boxes move with the crop; what falls outside goes and its name stays."""
    import collections
    from types import SimpleNamespace
    from reason_ends import crop_reason, crop_text
    n = collections.Counter()
    box = (32, 64, 224, 256)                                             # 192 x 192 of 256 x 256
    text = "The cup (500, 500) is left of the pot (100, 900). The tap (999, 999)."
    assert crop_text(text, box, 256, 256, n) == "The cup (500, 333) is left of the pot. The tap." and n == {"points": 3, "points dropped": 2}
    assert crop_text(text, (0, 0, 256, 256), 256, 256) == text and crop_text(None, box, 256, 256) is None and crop_text("No (big) point.", box, 256, 256) == "No (big) point."
    assert crop_text("cup (0, 250, 500, 750) and pot (0, 0, 100, 100)", box, 256, 256) == "cup (0, 0, 500, 667) and pot"          # boxes
    r = dict(role="task", think=text, motion="Goal: x (500, 500).", memory_in="<memory>\n</memory>", memory_out=None, subtask="s")
    aug = SimpleNamespace(params=lambda draw, H, W: dict(box=(0, 0, W // draw, H // draw)))
    assert crop_reason(r, aug, 1, 256, 256) == r and crop_reason(r, None, 2, 256, 256) is r and crop_reason(None, aug, 2, 256, 256) is None
    assert crop_reason(r, aug, 2, 256, 256)["motion"] == "Goal: x (1000, 1000)." and r["motion"] == "Goal: x (500, 500)."


def pointed(frame, spoon, gripper, motion, e=0, **more):
    """A motion row with the points of a spoon, a tray and the gripper filled in, as p13_check.build writes it."""
    p = dict(spoon=spoon, tray=(668, 660), gripper=gripper)
    text = motion.format(**{k: f"{k} ({v[0]}, {v[1]})" for k, v in p.items() if v})
    return dict(dict(episode_index=e, frame=frame, is_task=False, think=None, motion=text, gripper=list(gripper) if gripper else None,
                     points=json.dumps(dict(think=[], motion=[[k, v] for k, v in p.items() if "{%s}" % k in motion]))), **more)


def test_clear_points():
    """Bridge episode 0: the spoon's points lie on another spoon, which stays in the tray while the arm carries the right one."""
    import collections
    from reason_ends import clear_points, wrong_points
    rows = [pointed(0, (582, 582), (398, 266), "The {spoon} lies in the basket; the open {gripper} is above it, no contact. Goal: grasp."),
            pointed(4, (578, 586), (457, 340), "The open {gripper} is just above the {spoon}, no contact yet. Goal: close around the spoon."),
            pointed(12, (582, 586), (445, 336), "The held {spoon} is rising from the basket. Goal: move toward the {tray}. Move right."),
            pointed(16, (578, 586), (570, 105), "The {spoon} is held above the {tray}. Goal: position for release. Move down."),
            pointed(20, (578, 586), (641, 160), "The {spoon} is just above the {tray}. Goal: set it down."),
            pointed(24, (300, 200), (566, 367), "The {spoon} rests on the {tray}; the open {gripper} no longer touches it. Goal: clear the scene.")]
    kept, count = [dict(r) for r in rows], collections.Counter()
    new = clear_points(rows, count)
    assert rows == kept and "spoon (" not in "".join(r["motion"] for r in new[:5]) and new[5] == rows[5]             # it moved: another find
    assert new[0]["motion"] == "The spoon lies in the basket; the open gripper (398, 266) is above it, no contact. Goal: grasp."
    assert new[3]["motion"] == "The spoon is held above the tray (668, 660). Goal: position for release. Move down."
    assert json.loads(new[3]["points"]) == dict(think=[], motion=[["spoon", None], ["tray", [668, 660]]])
    assert count["points taken out: stayed"] == 4 and count["rows with a point taken out"] == 5 and clear_points(new) == new

    # near the gripper, only wished for, a wide thing, another name that starts alike: they stay
    near = pointed(0, (560, 150), (570, 105), "The {spoon} is held in the closed {gripper}.")
    wish = pointed(0, (578, 586), (570, 105), "The {spoon} is not held yet. Goal: hold the spoon.")
    lid = pointed(0, (578, 586), (570, 105), "The held spoon rest is over the {spoon}.")
    cloth = json.loads(json.dumps(rows[3]).replace("spoon", "cloth"))
    assert all(wrong_points([r]) == {} for r in (near, wish, lid, cloth))
    # one keyframe alone: the numbers of both go there, and nothing is said of the others when the arm did not move
    still = [pointed(0, (578, 586), (570, 105), "The {spoon} lies there."), pointed(4, (578, 586), (572, 105), "The {spoon} is held in the closed {gripper}.")]
    assert wrong_points(still) == {1: {"spoon", "gripper"}}
    # in a tray far away; a sink is too big to tell
    inside = pointed(0, (100, 100), (90, 90), "The {spoon} rests in the {tray}.")
    assert wrong_points([inside]) == {0: {"spoon"}} and wrong_points([json.loads(json.dumps(inside).replace("tray", "sink"))]) == {}
    # a gripper track that never moves
    frozen = [pointed(4 * k, None, (59 + k, 867), "The open {gripper} is high.", e=3) for k in range(5)]
    assert all(r["motion"] == "The open gripper is high." for r in clear_points(frozen)) and wrong_points(frozen[:3]) == {}
    # labels without points: the v2 sets' "[]", and files without the column
    assert clear_points([dict(r, points="[]") for r in rows]) == [dict(r, points="[]") for r in rows] and wrong_points([{"episode_index": 0, "frame": 0}]) == {}


def test_loaders_clean(tmp_path):
    """Both loaders give the cleaned rows, whatever the file."""
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "06-v2-data")]
    import v2_frames as F
    p = tmp_path / "reasoning.parquet"
    pq.write_table(pa.Table.from_pylist(ended_early()), p)
    rows = F.load_reasoning(p)
    assert early_claims(rows, 32) == [] and rows[-1]["subtask"] == "done" and set(rows[0]) == {*F.REASON_COLUMNS, "instruction"}
    pq.write_table(pa.Table.from_pylist([dict(r, instruction_matches_video=r["episode_index"] == 1) for r in chain_rows()]), p)
    rows = F.load_reasoning(p)
    assert {r["episode_index"] for r in rows} == {1} and set(rows[0]) == {*F.REASON_COLUMNS, "instruction"}
    assert "open the drawer" not in str(rows) and "episode" not in str(rows).replace("episode_index", "")
    more = [pointed(8 * k, (578, 586), (570, 105 + 90 * (k % 2)), "The {spoon} is held above the {tray}.", latest_subtask="s", effort=None, subtask=None,
                    memory_in=None, memory_out=None, instruction="x") for k in range(2)]
    pq.write_table(pa.Table.from_pylist(more), p)
    rows = F.load_reasoning(p)
    assert [r["motion"] for r in rows] == ["The spoon is held above the tray (668, 660)."] * 2 and set(rows[0]) == {*F.REASON_COLUMNS, "instruction"}


def test_prompt_end_rule():
    for e in ("widowx", "yam_bimanual"):
        p = V.system_prompt(e)
        assert "only the episode's LAST task step may say that the task is over" in p and "every later subtask is" not in p and "Stop." not in p
    assert V.end_errors(V.EXAMPLE) == []
    assert "up to and including e1f08" in V.end_line(["e1f00", "e1f08", "e1f16"]) and V.end_line(["e1f00"]) == ""
    y = json.loads(json.dumps(V.EXAMPLE))
    y["task_steps"][3].update(subtask="done", think="The {marker} is in the {cup}. Task complete.")
    y["task_steps"][3]["memory"]["done"] = [True, True]
    y["motion_steps"][7]["motion"] = "Goal: rest. Move up, then stop. The task is done."
    got = V.check(y, dict(task_ids=[s["id"] for s in y["task_steps"]], motion_ids=[s["id"] for s in y["motion_steps"]], episodes=1,
                                                          names=[], plan_range=[1, 5], ordered=True, parts=2))
    assert [x.split(":")[0] for x in got[1]] == ["e1f24 subtask, memory done, think", "e1f28 motion"] and "then hold still" in y["motion_steps"][7]["motion"]


def test_restart_keeps_accepted_replies():
    y = json.loads(json.dumps(V.EXAMPLE))
    y["task_steps"][3].update(subtask="done")
    y["task_steps"][3]["memory"]["done"] = [True, True]
    e = dict(task_ids=[s["id"] for s in y["task_steps"]], motion_ids=[s["id"] for s in y["motion_steps"]], episodes=1, names=[], plan_range=[1, 5],
             ordered=True, parts=2)
    copy = lambda: json.loads(json.dumps(y))
    assert V.check(copy(), e)[1] and V.stored_check(dict(reply=copy(), errors=[]), e)[1] == []
    assert V.stored_check(dict(reply=copy(), errors=["x"]), e)[1] == []            # an early end alone
    bad = dict(copy(), plan=[])
    assert V.stored_check(dict(reply=bad, errors=["x"]), e)[1]


def test_export_is_clean(tmp_path):
    """The public copy has no early end and no raw column; hf_backup refuses the raw table and takes the export."""
    import hf_backup as H
    d = tmp_path / "derived/reason-v2/s/label-off"
    d.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(ended_early(raw_reply="Task complete.", think_raw="Task complete.")), d / "reasoning.parquet")
    (d / "replies.jsonl").write_text("{}")
    f = "derived/reason-v2/s/label-off/reasoning.parquet"
    assert H.early_ends(tmp_path, [f]) == [f]
    M.cmd_export(type("A", (), dict(root=tmp_path)))
    clean = tmp_path / "derived/reason-v2-clean"
    beside = f.replace("reasoning.parquet", "mismatched.json")
    assert sorted(p.relative_to(clean).as_posix() for p in clean.rglob("*") if p.is_file()) == [beside, f] and H.early_ends(clean, [f]) == []
    assert json.loads((clean / beside).read_text()) == {}
    rows = pq.read_table(clean / f).to_pylist()
    assert early_claims(rows, 32) == [] and rows[-1]["subtask"] == "done" and not set(M.RAW_COLUMNS) & set(rows[0])


def test_export_names_mismatched(tmp_path):
    """The public copy has no rows of an episode whose instruction the video does not show, and names it in mismatched.json (number
    and instruction, nothing else), so the loaders leave out the same episodes from either copy; an export of the copy keeps it."""
    import fnmatch
    import hf_backup as H
    from reason_ends import mismatched
    d = tmp_path / "derived/reason-v2/s/label-off"
    d.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(r, instruction_matches_video=r["episode_index"] == 1, raw_reply="secret") for r in chain_rows()]),
                   d / "reasoning.parquet")
    root = tmp_path
    for _ in range(2):
        M.cmd_export(type("A", (), dict(root=root)))
        root = root / "derived/reason-v2-clean"
        out = root / "derived/reason-v2/s/label-off"
        assert set(pq.read_table(out / "reasoning.parquet")["episode_index"].to_pylist()) == {1}
        assert json.loads((out / "mismatched.json").read_text()) == {"0": "open the drawer"}
        assert mismatched(out / "reasoning.parquet") == mismatched(d / "reasoning.parquet") == {0: "open the drawer"}
    part = {s.name: s for s in H.SETS}["reasoning-v2"].parts[0]           # the public set takes the file
    assert any(fnmatch.fnmatch("s/label-off/mismatched.json", x) for x in part.include)


def moving(n=5):
    """An episode of n task steps with a motion step after each, whose memories chain."""
    mem = lambda k: f"<memory>\nEvent {k}.\n<plan>\n[ ] put the block in the bowl\n</plan>\n</memory>"
    rows = []
    for k in range(n):
        base = dict(episode_index=7, chain_id="s-7", chain_len=1, position=0, task_done_at_end=True, instruction="put the block in the bowl", latest_subtask=f"part {k}")
        rows += [dict(base, frame=8 * k, is_task=True, memory_in=mem(k - 1) if k else "<memory>\n</memory>", effort="low", think=f"The arm is at {k}. It moves.",
                      subtask=f"part {k}", memory_out=mem(k), motion=f"Task motion {k}. Goal: go on. Move left."),
                 dict(base, frame=8 * k + 4, is_task=False, memory_in=None, effort=None, think=None, subtask=None, memory_out=None, motion=f"Motion {k}. Goal: go on. Move up.")]
    return rows


def test_drop_steps():
    """A listed step goes with its motion rows; the step after it reads the memory that the dropped one read; the row before says
    where the gap begins; every other row is as it was. Labels made anew (another think) keep their reasoning."""
    import collections
    from reason_ends import drop_steps
    rows = moving()
    keep = [dict(r) for r in rows]
    say = lambda *ks: {7: {8 * k: dict(kind="lifted too early", says=f"The arm is at {k}.") for k in ks}}
    count = collections.Counter()
    new = drop_steps(rows, say(2), count)
    assert rows == keep and [r["frame"] for r in new] == [0, 4, 8, 12, 24, 28, 32, 36]
    assert new[4] == dict(rows[6], memory_in=rows[4]["memory_in"]) and rows[4]["memory_in"] == rows[2]["memory_out"]
    assert new[3] == dict(rows[3], until=16) and new[:3] == rows[:3] and new[5:] == rows[7:]
    assert count == {"steps without reasoning": 1, "motion texts that go with them": 1, "listed steps with other labels now, kept": 0}
    # two in a row, the first and the last
    new = drop_steps(rows, say(1, 2))
    assert [r["frame"] for r in new] == [0, 4, 24, 28, 32, 36] and new[1]["until"] == 8 and new[2]["memory_in"] == rows[2]["memory_in"]
    new = drop_steps(rows, say(0, 4))
    assert [r["frame"] for r in new] == [8, 12, 16, 20, 24, 28] and new[0]["memory_in"] == "<memory>\n</memory>" and new[-1]["until"] == 32 and "until" not in new[0]
    # no list, another episode's, another text, a motion row's frame: nothing goes
    for d in ({}, {8: say(2)[7]}, {7: {16: dict(kind="x", says="Something else.")}}, {7: {12: dict(kind="x", says="Motion 1.")}}):
        count = collections.Counter()
        assert drop_steps(rows, d, count) == rows and count["steps without reasoning"] == 0 and count["listed steps with other labels now, kept"] == (7 in d)


def test_export_drops_steps(tmp_path):
    """The public copy has no rows of the listed steps and names them by frame and kind; both copies load as the same rows, and run v1's
    call (no `drops`) gives the rows as if there were no list."""
    import fnmatch
    import hf_backup as H
    import reason_ends as E
    d = tmp_path / "derived/reason-v2/s/label-off"
    d.mkdir(parents=True)
    p, cols = d / "reasoning.parquet", ["episode_index", "frame", "is_task", "memory_in", "effort", "think", "subtask", "memory_out", "motion", "latest_subtask"]
    pq.write_table(pa.Table.from_pylist([*moving(), *(dict(r, episode_index=9) for r in moving())]), p)
    v1 = E.load_clean(p, cols)
    assert E.load_clean(p, cols, drops=True) == v1
    listed = {"7": {str(8 * k): dict(kind="empty, jaws hold", says=f"The arm is at {k}.") for k in (1, 2, 4)}, "rules": E.DROP_RULES, "labels": E.file_hash(p)}
    (d / E.DROPPED).write_text(json.dumps(listed))
    want = E.load_clean(p, cols, drops=True)
    assert E.load_clean(p, cols) == v1 and all("until" not in r for r in v1)
    assert [r["frame"] for r in want if r["episode_index"] == 7] == [0, 4, 24, 28] and [r.get("until") for r in want if r["episode_index"] == 7] == [None, 8, None, 32]
    assert [r for r in want if r["episode_index"] == 9] == [r for r in v1 if r["episode_index"] == 9]
    root = tmp_path
    for _ in range(2):
        M.cmd_export(type("A", (), dict(root=root)))
        root = root / "derived/reason-v2-clean"
        out = root / "derived/reason-v2/s/label-off"
        assert json.loads((out / E.DROPPED).read_text()) == {"rules": E.DROP_RULES, "labels": E.file_hash(out / "reasoning.parquet"), "7": {str(8 * k): {"kind": "empty, jaws hold"} for k in (1, 2, 4)}}
        assert E.load_clean(out / "reasoning.parquet", cols, drops=True) == want
        assert "until" not in pq.read_schema(out / "reasoning.parquet").names
    part = {s.name: s for s in H.SETS}["reasoning-v2"].parts[0]
    assert any(fnmatch.fnmatch(f"s/label-off/{E.DROPPED}", x) for x in part.include)


def test_published_kind():
    """What the delete step of a publish leaves alone: chains and keyframes, no raw file and no old table."""
    import hf_backup as H
    v2, bridge = (H.BY_NAME[n].parts[0] for n in ("reasoning-v2", "reasoning-public"))
    for f, want in (("chains.parquet", True), ("chains.json", True), ("keyframes-more.parquet", True), ("label-off/mismatched.json", True),
                    ("label-off/replies.jsonl", False), ("label-off/reasoning-first.parquet", False), ("label-off/reasoning.parquet", False),
                    ("label-off/quality.json", False), ("label-off/expect.json", False)):
        assert H.published_kind(v2, f"derived/reason-v2/droid/{f}") == want, f
    assert not H.published_kind(bridge, "data/train-00003-of-00004.parquet")
