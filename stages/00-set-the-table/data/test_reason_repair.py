"""reason_repair.py: end steps after the last release, a slow closing, and repairs that change only the word about the jaws (the pilot d26-repair4)."""
import copy
import json

import numpy as np
import pytest

import reason_ask as Q
import reason_ends as E
import reason_format as rf
import reason_repair as rr
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import args
from test_reason_look import FITS, SEEN, label, plain_reply, so100

C = "so100_x-0"
HELD = "closed" + V.PART_WAY


def freed(*hints, empty=(), shut=()):
    return rr.freed([dict(step_id=k, gripper=g, is_task=True, jaws="empty" if k in empty else "shut" if k in shut else None) for k, g in enumerate(hints)], V.arm_grippers)


def test_freed():
    assert freed("closed", "open", HELD, HELD, "open", "closed", "closed", empty=(0, 5, 6)) == [4, 5, 6]     # 21539: shut again on the way home, on nothing
    assert freed("open", "closed", "closed", V.OPENING, "open") == [3, 4] and freed("open", HELD, HELD) == [] == freed("open", "closed", "closed")
    assert freed("closed", "closed") == [] == freed("open", "open") and freed(HELD, HELD) == []               # a push, a hand that never shuts, a tool in the jaws: no release
    assert freed("closed", "open", HELD) == [] == freed("closed", "open", "open", "closed", "closed")         # it opened to take something, and still has it
    assert freed("open", HELD, "open", "open", "closed", "closed") == []                                      # a thin second object: "closed" says no more
    assert freed("open", "closed", "open", "open", "closed", "open", "open") == [5, 6]                        # Fractal 70649: a short shut early on
    assert freed("open", HELD, "open", V.SHUTTING, "closed", empty=(4,)) == [2, 3, 4] and freed("open", HELD, V.PARTLY, V.PARTLY) == []
    assert freed("open", HELD, "open", "closed", "closed", "closed", empty=(3,), shut=(4, 5)) == []           # shut on nothing, then on something thin, with no open keyframe between
    assert freed("open", HELD, "open", "closed", "closed", "closed", empty=(4,), shut=(3,)) == [2, 3, 4, 5]
    assert freed("open", HELD, "open", V.PARTLY, V.PARTLY, "open") == [5]                                    # perhaps around something
    two = lambda a, b: f"left: {a} | right: {b}"
    assert freed(two(HELD, "open"), two("open", HELD), two("open", HELD), two("open", "open")) == [3] and freed(two(HELD, "open"), two("open", HELD)) == []


def test_end_words():
    for x in ("move clear of the bin", "move grippers clear", "wait above the bin", "wait", "return to the start", "return home", "retreat", "retreat from the box", "hold still", "move the gripper away from the cup",
              "back away", "move clear", "move the left gripper clear of the plate", "lift the gripper clear of the stack", "lift clear of the cup", "move the arm back", "move back to the start position", "stay clear", "move back to its initial position", "go back to the home position", "move away and wait", "move away and hold still", "move clear and hold position", "move back to the center"):
        assert rf.END.match(x), x
    for x in ("grasp the red cube", "move the cup", "put the cup in the bin", "lift the red cube", "move to the bin", "verify the task", "lift the clear plastic cup", "move to the clear bowl", "move the cup back to the shelf",
              "move the block away from the edge", "lift the clear ring", "move the clear cup from the back of the table to the front left", "move one white object from the back bowl to the front bowl",
              "move the back left condiment bottle to the tray", "move clear cup to the shelf", "return the cup to the shelf", "return to the cup", "stop the timer", "rest the spoon on the plate", "pull back the curtain", "withdraw the key",
              "move back to the red cube", "move the gripper back to the cube", "go back to the drawer", "move away and pick up the cup", "wait for the cup and grasp it", "move clear, then grasp the lid", "retreat back to the cup", "move away and hold the cup"):
        assert not rf.END.match(x), x


@pytest.fixture
def chain(tmp_path):
    so100(tmp_path)
    e = V.SourceRun(tmp_path, "so100_x", "x", None).expects[C]
    y = plain_reply(e)
    for s in y["task_steps"]:
        s["subtask"] = "grasp the block"
        s["memory"]["done"] = [False] * len(y["plan"])
    y["task_steps"][-1].update(subtask="done", memory=dict(y["task_steps"][-1]["memory"], done=[True] * len(y["plan"])))
    return tmp_path, e, y


def test_end_steps(chain):
    root, e, y = chain
    krs = sorted(V.SourceRun(root, "so100_x", "x", None).by_chain[C], key=lambda r: r["frame"])
    for r, g in zip(krs, ["open", HELD, *["open"] * len(krs)]):
        r["gripper"] = g
    assert V.expect_for(krs, V.ask_for("so100"))["freed"] == [r["step_id"] for r in krs[2:] if r["is_task"]] and "freed" not in V.expect_for(krs)
    e, last, first = dict(e, freed=e["task_ids"][-3:]), y["task_steps"][-2], y["task_steps"][0]
    no_plan = lambda y, e: [x for x in V.check(copy.deepcopy(y), e)[1] if "shares no object" in x]
    last["subtask"] = "move clear of the bin"
    assert no_plan(y, e) == [] and no_plan(y, dict(e, freed=[]))
    last["subtask"] = "verify the task"
    assert "never name an earlier step again" in no_plan(y, e)[0]
    first["subtask"], last["subtask"] = "wait above the bin", "wait above the bin"
    assert len(no_plan(y, e)) == 1 and "earlier step" not in no_plan(y, e)[0]                 # not before the last release

    i, k = last["id"], len(y["task_steps"]) - 2
    assert rf.END.match(last["subtask"])
    last["think"], last["memory"]["event"] = "The {gripper} is clear of the {bowl}.", "Moved clear of the bowl."
    before, after = copy.deepcopy(y), copy.deepcopy(y)
    after["task_steps"][0]["subtask"] = after["task_steps"][k]["subtask"] = "grasp the block"
    false = "The {gripper} goes down to take the {block}."
    after["task_steps"][k]["think"], after["task_steps"][k]["memory"]["event"] = false, "Reached for the block."
    for m in after["motion_steps"]:
        m["motion"] = "The {gripper} is above the {block}. Goal: take it. Move forward."
    errors = lambda y: V.check(y, e)[1]
    whole = copy.deepcopy(after)
    fixes, left = rr.keep_ends(whole, before, e["freed"], (), errors)
    assert len(fixes) == 1 and left == [] and whole["task_steps"][k] == before["task_steps"][k] and whole["task_steps"][0]["subtask"] == "grasp the block"
    mine = lambda y: [m["motion"] for m in y["motion_steps"] if i <= m["id"] < y["task_steps"][k + 1]["id"]]
    assert mine(whole) == mine(before) and sum(a != b for a, b in zip(whole["motion_steps"], after["motion_steps"])) == len(mine(before)) > 0
    part = copy.deepcopy(after)                                                               # it had another fault too: the repair may have mended that one
    assert rr.keep_ends(part, before, e["freed"], {i}, errors)[1] == [i] and part["task_steps"][k]["subtask"] == before["task_steps"][k]["subtask"] and part["task_steps"][k]["think"] == false
    other = dict(copy.deepcopy(after), objects=["cube"])                                      # nor do its texts fit other objects
    assert rr.keep_ends(copy.deepcopy(other), before, e["freed"], (), errors)[1] == [i]
    assert rr.named([f"{i}: the subtask 'x' shares no object or verb with any open plan step", "e1f08 think: x", "memory done at e1f16, e1f24: y"]) == {"e1f08", "e1f16", "e1f24"}
    none = ([], [])
    for new in ("release the block", "retreat", "done", "fold the towel"):
        after["task_steps"][k]["subtask"] = new
        assert rr.keep_ends(copy.deepcopy(after), before, e["freed"]) == none == rr.keep_ends(copy.deepcopy(after), None, e["freed"])
    after["task_steps"][k].update(subtask="grasp the block", memory=dict(after["task_steps"][k]["memory"], done=[True] * len(y["plan"])))
    assert rr.keep_ends(after, before, e["freed"]) == none                                    # every step is done: "done" is its subtask


def test_slow_closing():
    """so100_v3 21539, frames 40 to 64: from open to the cube in 13 rows, the last of them slower than what counts as standing still."""
    o = np.array([2.802, 2.802, 2.802, 2.734, 2.416, 1.994, 1.776, 1.599, 1.458, 1.358, 1.308, 1.308, 1.208, 1.144, 1.085, 1.076, 1.076, 1.076, 1.076, 1.076]) / 3.333
    cmd = np.array([2.785, 2.778, 2.607, 2.239, 1.916, 1.725, 1.573, 1.459, 1.383, 1.345, 1.338, 1.167, 1.015, 0.888, 0.768, 0.717, 0.66, 0.66, 0.666, 0.672])
    cmd = np.r_[cmd[:1], cmd[:-1]]                                                      # in force: the row before
    j = R.Jaws(V, np.zeros((20, 7)), o, cmd, 3.333, "so100")
    hint = [Q.jaw_hint(V, j, cmd, r) for r in range(20)]
    assert hint[0] == "open" and hint[4] == hint[8] == hint[12] == V.SHUTTING and hint[17] == HELD
    assert j.at(0) == "open" and j.at(8) is None and j.at(12) is None and j.at(17) == "held"
    assert not V.holds_nothing(hint[12])
    assert not R.closing(np.array([.9, .89, .9, .88, .9])).any() and not R.closing(np.array([.9, .5])).any() and not R.closing(np.linspace(.2, .9, 9)).any()
    two = R.closing(np.array([.9, .8, .7, .7, .7, .5, .4, .3]))                               # it stood still between
    assert two.tolist() == [False, True, False, False, False, True, True, False]


def test_flips():
    was = [("e1f16", "think", "The open {gripper} is now near the {red cube}."), ("e1f16", "memory objects", "red cube: on the table, near the open fingers"), ("e1f16", "motion", "The {gripper} holds the {red cube}.")]
    say = lambda think, state, motion: dict(task_steps=[dict(id="e1f16", think=think, subtask="reach", memory=dict(event="x", objects=[dict(name="red cube", state=state)]))], motion_steps=[dict(id="e1f16", motion=motion)])
    got = rr.flips(say("The closed {gripper} is now near the {red cube}. Grasp it.", "on the table, near the closed fingers", "The open {gripper} is near the {red cube}."), was)
    assert [x[1] for x in got] == ["think", "memory objects"] and rr.SAME in rr.flip_errors(got)[0]
    assert rr.flips(say("The closed {gripper} is above the bin, far from the {red cube}.", "on the table", "Hold still."), was) == []
    assert rr.left_out([("e1f20", "motion", "x"), ("e1f16", "think", "x"), ("e1f32", "think", "x")], ["e1f00", "e1f16", "e1f32"], ["e1f00", "e1f04", "e1f16", "e1f20", "e1f32"]) == ["e1f16", "e1f32"]


def test_only_the_jaw_word_repaired(chain, monkeypatch):
    """Sent back twice; what is still the same goes to the drop list, and a text that was written anew does not."""
    root, e, y = chain
    i = next(s["id"] for s in y["task_steps"] if e["jaws"].get(s["id"]) not in (None, "open"))
    text = lambda x: copy.deepcopy(dict(y, task_steps=[dict(s, think=x) if s["id"] == i else s for s in y["task_steps"]]))
    wrong, flip, anew = "The open {gripper} is near the {block}.", "The closed {gripper} is near the {block}.", "The closed {gripper} is high above the {bowl}."
    ok = [SEEN, FITS("same")]
    drops = lambda name: R.drop_list(R.check(V, "so100_x", root, V.out_root(root) / f"so100_x/label-{name}/reasoning.parquet", __import__("collections").Counter()))
    for name, replies, left in (("a", [text(wrong), text(anew)], 0), ("b", [text(wrong), text(flip), text(anew)], 0), ("c", [text(wrong), text(flip), text(flip)], 1), ("d", [text(wrong), text(flip), "no"], 1), ("e", [text(wrong), text(wrong)], 0)):
        sent, run = label(root, monkeypatch, "so100_x", name, [*ok, *replies], C)
        assert len(sent) == 2 + len(replies) and run.done == {C}, name
        if len(replies) == 3:
            assert rr.SAME in sent[-1][-1]["content"] and flip in sent[-1][-1]["content"]
        V.cmd_build(args(root, sources="so100_x", run=name))
        at = V.out_root(root) / f"so100_x/label-{name}" / rr.FLIPPED
        frame = str(rf.parse_id(i)[1])
        assert (json.loads(at.read_text()) if at.exists() else {}) == ({"0": {frame: flip}} if left else {}), name
        got = {f: x["kind"] for f, x in drops(name).get("0", {}).items()}
        assert (got.get(frame) == R.FLIPS) == bool(left) and len([k for k in got.values() if k == R.FLIPS]) == left, (name, got)


def test_flip_words():
    f = lambda was, now: rr.bare(was) == rr.bare(now)
    assert f("The gripper is open.", "The gripper is not open.") and f("near the open fingers", "near the closed finger") and not f("The gripper is near the cube.", "The gripper is above the cube.")


def test_flips_with_other_errors(chain, monkeypatch):
    """A repair that flips a word and has a hard fault is told of both, once."""
    root, e, y = chain
    i = next(s["id"] for s in y["task_steps"] if e["jaws"].get(s["id"]) not in (None, "open"))
    text = lambda x, **k: copy.deepcopy(dict(y, task_steps=[dict(s, think=x) if s["id"] == i else s for s in y["task_steps"]], **k))
    wrong, flip = "The open {gripper} is near the {block}.", "The closed {gripper} is near the {block}."
    monkeypatch.setattr(V, "tries_for", lambda *a: 3)
    sent, run = label(root, monkeypatch, "so100_x", "h", [SEEN, FITS("same"), text(wrong, plan=[]), text(flip, plan=[]), text(flip)], C)
    told = sent[-1][-1]["content"]
    assert rr.SAME in told and "plan: need" in told and rr.SAME not in sent[-2][-1]["content"] and run.done == {C}
    assert json.loads((V.out_root(root) / "so100_x/label-h/replies.jsonl").read_text())["left_out"] == [i]
    monkeypatch.setattr(V, "tries_for", lambda *a: 2)                      # and such a flip buys no turn more
    sent, run = label(root, monkeypatch, "so100_x", "i", [SEEN, FITS("same"), text(wrong, plan=[]), text(flip, plan=[])], C)
    assert run.failed == {C} and not run.done


def test_what_a_repair_left_wrong_drops_no_episode():
    flag = lambda f, kind: dict(source="s", episode=1, frame=f, column="think", kind=kind, sentence="x", jaws="shut", opening=0.0, task=True)
    steps = {1: {0: "a", 8: "b", 16: "c", 24: "d", 32: "e", 40: "f", 48: "g", 56: "h"}}
    assert set(R.drop_list([flag(0, R.FLIPS), flag(8, R.FLIPS), flag(16, R.FLIPS)], steps)["1"]) == {"0", "8", "16"}
    assert len(R.drop_list([flag(f, "shut, said open") for f in (0, 8, 16)], steps)["1"]) == 8


def test_held_in_empty_jaws_is_left_out(chain, monkeypatch):
    """The chain is kept after one repair turn; the step that still says it goes to the drop list, with its own words."""
    root, e, y = chain
    i = y["task_steps"][1]["id"]
    real = V.expect_for
    monkeypatch.setattr(V, "expect_for", lambda *a, **k: dict(real(*a, **k), unheld={i: "nothing"}, jaws={}))
    y["task_steps"][1]["think"] = "The {gripper} holds the {block}."
    if (real_open := e["open_rows"].get(i)):
        monkeypatch.setattr(V, "held_claims", lambda t, g="closing", f=V.held_claims: [] if g == real_open else f(t, g))
    sent, run = label(root, monkeypatch, "so100_x", "n", [SEEN, FITS("same"), y, y], C)
    assert run.done == {C} and "shut with nothing in it here" in sent[-1][-1]["content"]
    V.cmd_build(args(root, sources="so100_x", run="n"))
    assert json.loads((V.out_root(root) / "so100_x/label-n" / rr.FLIPPED).read_text()) == {"0": {str(rf.parse_id(i)[1]): "The {gripper} holds the {block}."}}


def test_a_repaired_step_with_a_fault_of_its_own(chain, monkeypatch):
    """The first reply's end step also named an object that was not in its list, which the repair added: only its subtask comes back, and the step is left out."""
    root, e, y = chain
    real, i = V.expect_for, e["task_ids"][-2]
    monkeypatch.setattr(V, "expect_for", lambda *a, **k: dict(real(*a, **k), freed=e["task_ids"][-3:]))
    bad, worse = copy.deepcopy(y), copy.deepcopy(y)
    bad["task_steps"][-2].update(subtask="move clear of the bin", think="The {tray} is clear.")
    worse["objects"] = [*y["objects"], "tray"]
    for s in worse["task_steps"][:-1]:
        s["subtask"] = y["plan"][0]
    label(root, monkeypatch, "so100_x", "m", [SEEN, FITS("same"), bad, worse], C)
    got = json.loads((V.out_root(root) / "so100_x/label-m/replies.jsonl").read_text())
    assert got["reply"]["task_steps"][-2]["subtask"] == "move clear of the bin" and got["left_out"] == [i] and not got["errors"]


def test_a_repair_keeps_the_end_step(chain, monkeypatch):
    root, e, y = chain
    real = V.expect_for
    monkeypatch.setattr(V, "expect_for", lambda *a, **k: dict(real(*a, **k), freed=e["task_ids"][-3:]))
    bad, worse = copy.deepcopy(y), copy.deepcopy(y)
    bad["task_steps"][-2]["subtask"], bad["plan"] = "move clear of the bin", [*y["plan"], "say {no}"]
    worse["task_steps"][-2]["think"] = "The {gripper} goes down to take the {block}."
    for s in worse["task_steps"][:-1]:
        s["subtask"] = y["plan"][0]
    label(root, monkeypatch, "so100_x", "k", [SEEN, FITS("same"), bad, worse], C)
    got = json.loads((V.out_root(root) / "so100_x/label-k/replies.jsonl").read_text())
    assert got["reply"]["task_steps"][-2]["subtask"] == "move clear of the bin" and not got["errors"] and any("last release" in x for x in got["fixes"])
    think = got["reply"]["task_steps"][-2]["think"]
    assert "goes down" not in think or got["left_out"] == [e["task_ids"][-2]]
