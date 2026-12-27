"""Audit #6 of the running SO-100 relabels, 27 December: four rules for steps that lose their reasoning. The texts are those of its scored steps (reason-audit/audit6-so100/scores.csv)."""
import collections

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ends as E
import reason_sensors as R
from test_reason_audit6 import N, kinds, look, mem
from test_reason_audit7 import so_arm
from test_reason_audit9 import SO, after


# ---------- 1. Tasks, and jaws that never move ----------

@pytest.mark.parametrize("instruction, plan, out", (
    # wrong in the audit: v2-3543 (11 of 13), v1-8403 (9 of 18), v1-155 (8 of 16), v2-5941 (10 of 19), v2-2276 (3 of 4), v1-6467
    ("push the green cube to the yellow sticker", ["push the green cube to the yellow sticker"], True), ("rotate the object so it aligns with the silhouette on the table", ["rotate the object"], True),
    ("grasp the brush handle, push the duck to the right, then reposition the brush", ["grasp the brush handle"], True), ("soldering a part on an electronic board", ["grasp the soldering iron", "solder the electronic board"], True),
    ("fold tea towel into quarters", ["fold the tea towel in half lengthwise"], True), ("push red cup to pink target", ["push the red cup to the pink target"], True),
    ("grasp a sock off the floor", ["grasp the sock"], True), ("move the red cup towards the pink target using the gripper", ["push the red cup to the pink target"], True), ("grasp circuit board, insert screwdriver", ["insert the screwdriver"], True),
    ("pick up the l-shaped tool and pull the purple cube by the tool", ["x"], True), ("move the tissue bag to the right, sweeping the red cubes along with it", ["move the tissue bag to the right"], True),
    # the audit's other tasks, and words that only look like it
    ("place blue marker in the center of the table into mug with cap down", ["place blue marker in the mug"], False), ("grasp a fruit and put it in the cup", ["grasp the fruit", "put the fruit in the cup"], False), ("move tic tac toe as player 2", ["x"], False),
    ("move the coffee cap into the top drawer of the teabox", ["x"], False), ("pick up roll of tape and put it in the bin", ["pick up the roll of tape"], False), ("grasp the flipped cup and stack it on top", ["grasp the flipped cup"], False),
    ("grasp the screwdriver, and drop it in the box", ["grasp the screwdriver"], False), ("pick up the cylinder and insert it with rotation offset when grasping", ["insert the cylinder"], False), ("pull the drawer open smoothly", ["pull the drawer open"], False),
    ("pick up the black tool from box a", ["put the black tool in box b"], False), ("place the makeup brush in the container", ["grasp the makeup brush"], False),
    ("push the button", ["push the button"], False), ("push the red button then move the slider to the top", ["push the red button"], False), ("flip the switch", ["x"], False), ("flip down switch on rice cooker to turn it on", ["x"], False),
    ("push the drawer closed", ["push the drawer closed"], False), ("pick up the cube", ["align the gripper with the cube", "grasp the cube"], False), ("put the wipes in the box", ["x"], False), ("rotate the wrist and grasp the cup", ["x"], False),
    ("push the cube with the closed gripper", ["x"], True), ("wipe the table", ["x"], True), ("turn the cup upside down", ["x"], True), ("move the robotic arm to push the red cubes to the right", ["x"], True), (None, None, False)))
def test_tasks_left_out(instruction, plan, out, tmp_path):
    assert E.so100_left(instruction, plan) == out
    row = lambda e, s, i, p: dict(source=s, chain_id=str(e), chain_len=1, position=0, episode_index=e, frame=0, is_task=True, instruction=i, plan=p or [], objects=["x"], gripper="open", think="T.", subtask="s", memory_in="", memory_out="", motion="",
                                  task_done_at_end=True, instruction_matches_video=True, points="[]", rate=5.0)
    rows, count = [row(1, "so100_v1", instruction, plan), row(2, "so100_v1", "put the cup in the box", ["put the cup in the box"])], collections.Counter()
    assert [r["episode_index"] for r in E.pick_rows(rows, count)] == [2] if out else [1, 2]
    assert count["episodes that push, turn, use a tool or handle cloth"] == out
    assert len(E.pick_rows([dict(r, source="fractal") for r in rows])) == 2                                       # SO-100 alone
    p = tmp_path / "label-off" / "reasoning.parquet"
    p.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), p)
    cols = ["episode_index", "frame", "is_task", "think"]
    assert len(E.load_clean(p, cols, drops=True)) == 2 - out and len(E.load_clean(p, cols)) == 2                  # and only where run v2 asks


def test_jaws_that_never_move(tmp_path, monkeypatch):
    """8403, 6467 and 3543: every step goes, and it does not ring the alarm for whole episodes."""
    steps = {f: dict(think="The closed gripper pushes the card.") for f in (0, 8, 16)}
    for move, hit in ((0.05, True), (0.2, False)):
        S, A = so_arm()
        S[:, 6] = np.where(np.arange(N) > 30, 0.3 + move, 0.3)
        flags, drops = look(tmp_path, monkeypatch, S, A, steps, **SO)
        assert [f for f, *_ in kinds(flags, R.STILL_JAWS)] == [0, 8, 16] * hit and (not hit or sorted(map(int, drops)) == [0, 8, 16])
    still = {str(e): {"0": {"kind": R.STILL_JAWS}} for e in range(9)}
    assert R.too_many(still, {e: {0: "x"} for e in range(10)}) is None and R.too_many({e: {"0": {"kind": R.UNDONE}} for e in still}, {e: {0: "x"} for e in range(10)})
    S, A = so_arm()
    S[:, 6] = 0.3
    assert not kinds(look(tmp_path, monkeypatch, S, A, steps, source="droid", robot="franka_droid")[0], R.STILL_JAWS)


# ---------- 2. "Move clear" of an arm that stays still ----------

@pytest.mark.parametrize("subtask, moves, hit", (
    ("move the gripper clear of the mug", ["stop", "stop"], True), ("move gripper clear of the yellow bowl", ["stop", "end"], True), ("move clear of the cup", ["stop"], True),        # v2-2980@56
    ("wait clear of the cup", ["stop", "stop"], False), ("keep gripper clear of the bin", ["stop", "stop"], False), ("stay clear", ["stop"], False),                                 # v2-1123@72, right
    ("move the gripper clear of the mug", ["shoulder lift +, elbow +", "stop"], False), ("move the gripper clear of the mug", [], False), ("move the cube to the clear box", ["stop"], True)))
def test_move_clear_and_still(tmp_path, monkeypatch, subtask, moves, hit):
    S, A = so_arm()
    S[57:, 1] += 20 * ("elbow +" in " ".join(moves))                       # where the hint moves, the arm does
    flags, drops = look(tmp_path, monkeypatch, S, A, {0: {}, 8: {}, 16: {}, 24: {}, 56: dict(subtask=subtask, moves=moves)} | {f: dict(moves=["elbow +"]) for f in (0, 8, 16, 24)}, **SO)
    assert [f for f, *_ in kinds(flags, R.CLEAR_STILL)] == [56] * hit and ("56" in drops) == hit and (not hit or drops["56"]["says"] == subtask)                  # dropped, never rewritten
    assert len(drops) <= 1                                                                                                                                       # that step alone


# ---------- 3. A plan step again after the last release ----------

def test_plan_step_again(tmp_path, monkeypatch):
    """v2-5941@112 to 144 ("solder the electronic board", the iron back in its holder) and v1-155@120 ("reposition the brush")."""
    plan = ["grasp the soldering iron", "solder the electronic board", "close the drawer", "return to the start pose"]
    go = lambda **x: after(tmp_path, monkeypatch, {f: dict(x, plan=plan) for f in (32, 40, 48, 56)}, R.REPEATS)
    assert go(subtask="solder the electronic board") == [(48, "subtask"), (56, "subtask")]                       # let go at row 40
    assert go(motion="The gripper is still. Goal: solder the electronic board. Stop.") == [(48, "motion"), (56, "motion")]
    for fine in ("move the gripper clear of the electronic board", "wait beside the electronic board", "close the drawer", "return to the start pose", "done", "confirm the electronic board is soldered"):
        assert go(subtask=fine) == [], fine                                                                      # shut jaws can still close a drawer
    assert after(tmp_path, monkeypatch, {48: dict(subtask="solder the electronic board", plan=plan)}, R.REPEATS, source="droid", robot="franka_droid") == []
    assert R.plan_again("reposition the brush", ["grasp the brush handle", "push the duck to the right", "reposition the brush"]) and not R.plan_again("move gripper clear of the pink pig", ["move the pink pig to the right"])


# ---------- 4. In the cup, and the jaws still hold it ----------

def test_in_the_cup_and_held(tmp_path, monkeypatch):
    """v2-1123@48 (jaws at 32.6, 31.3 while they carried the fruit) and v2-1974@72 (16.8 of 17.0). They hold from row 20 to 40."""
    into = lambda *states: dict(memory_out=mem("Released the fruit into the cup.", *states))
    go = lambda steps, S=None, A=None, **k: after(tmp_path, monkeypatch, steps, R.IN_HELD, S, A, **k)
    there = into("fruit: in the cup", "cup: holds the fruit")
    assert go({8: into("fruit: on the table"), 32: there, 48: there}) == [(32, "memory state")]                  # at 48 it is let go
    S, A = so_arm()
    A[34:, 6] = 1.0                                                                                              # told to open, and not open yet
    assert go({8: into("fruit: on the table"), 38: there}, S, A) == [(38, "memory state")]
    S[36:40, 6] = .5                                                                                             # they have begun to open (v2-2980@40): not this rule
    assert go({8: into("fruit: on the table"), 38: there}, S, A) == []
    for fine in ("fruit: held in the cup", "fruit: held near the cup", "fruit: in the gripper", "fruit: in mid-air", "fruit: on the table", "fruit: being lowered into the cup"):
        assert go({8: into("fruit: on the table"), 32: into(fine)}) == [], fine
    assert go({8: into("cube: in the box", "fruit: on the table"), 32: into("cube: in the box", "fruit: held above the cup")}) == []          # it was there before they took the next one
    assert go({32: there}) == []                                                                                 # nothing tells what was there before
    assert go({8: into("fruit: on the table"), 32: there}, source="droid", robot="franka_droid") == []


def test_something_let_go_between_two_steps(tmp_path, monkeypatch):
    """v1-3770: two ducks in the box, the first let go after the last step and before the jaws took the second."""
    S, A = so_arm()
    S[:10, 6], A[:9, 6] = .9, 1.0
    S[10:15, 6], A[9:14, 6] = .4, 0.0
    S[15:20, 6], A[14:19, 6] = .9, 1.0
    steps = {8: dict(memory_out=mem("X.", "red duck: on the table")), 32: dict(memory_out=mem("X.", "red duck: in the box", "green duck: held above the box"))}
    assert after(tmp_path, monkeypatch, steps, R.IN_HELD, S, A) == []


def test_the_rules_take_single_steps():
    assert {R.REPEATS, R.STILL_JAWS, R.CLEAR_STILL, R.IN_HELD, R.SHUT_IN, R.UNOPENED} <= set(R.ALONE) & set(R.SERIOUS) and E.DROP_RULES == "drops-8"


# ---------- 5. A drawer called shut that a thing goes into ----------

def test_a_shut_drawer_that_takes_a_cap(tmp_path, monkeypatch):
    """v1-6546: "top drawer: closed" on all steps, and the cap goes in (let go at row 40). The task never opens it, so it was open all the time."""
    cap = lambda at, drawer: dict(memory_out=mem("X.", f"coffee cap: {at}", f"top drawer: {drawer}", "teabox: on the table"))
    task = dict(instruction="move the coffee cap into the top drawer of the teabox", plan=["move the coffee cap into the top drawer of the teabox"])
    go = lambda drawer="closed", end="in the top drawer", **k: [f for f, _ in after(tmp_path, monkeypatch, {f: {**cap("on the table" if f < 24 else "held above the drawer" if f < 40 else end, drawer), **task, **k} for f in (0, 8, 32, 48, 56)}, R.SHUT_IN)]
    assert go() == [0, 8, 32, 48, 56] and go(drawer="still closed") == [0, 8, 32, 48, 56]
    assert go(drawer="open") == []
    assert go(end="resting in the drawer") == go(end="inside the top drawer of the teabox") == [0, 8, 32, 48, 56]
    assert go(end="in the box next to the top drawer") == go(end="in the cup on the drawer") == []
    two = {f: dict(memory_out=mem("X.", "coffee cap: " + ("held above the drawer" if f < 40 else "in the top drawer"), "top drawer: open", "bottom drawer: closed"), **task) for f in (32, 48)}
    assert after(tmp_path, monkeypatch, two, R.SHUT_IN) == []                                                  # the other drawer
    assert go(end="on the table near the drawer") == []                                                       # v1-6528: nothing went in
    assert go(plan=["put the cap in the drawer", "close the drawer"]) == [0, 8, 32]                           # v1-6520: it may be shut at the end
    assert go(plan=["open the drawer", "put the cap in the drawer"]) == [] == go(instruction="pull the drawer open and put the cap in")          # shut before that
    S, A = so_arm()
    S[20:, 6], A[19:, 6] = .4, 0.0
    steps = {f: {**cap("in the top drawer", "closed"), **task} for f in (0, 48)}
    assert after(tmp_path, monkeypatch, steps, R.SHUT_IN, S, A) == []                                          # the jaws never let go of it
    assert after(tmp_path, monkeypatch, steps, R.SHUT_IN, source="droid", robot="franka_droid") == []


# ---------- 6. The read of 27 December, 20:03: put down before the jaws open, late plan steps, and an arm that goes on ----------

def test_put_down_before_the_jaws_open(tmp_path, monkeypatch):
    """v1-4708@96, 7922@48, v2-4022@32, 5733@56 and @88, 6891@48, 10090@56: "in the box", and the thing is still in the jaws. They hold from row 20 to 40."""
    box = lambda at, **k: dict(memory_out=mem("X.", f"red cube: {at}", "box: upright"), **k)
    go = lambda *steps, S=None, A=None, **k: after(tmp_path, monkeypatch, dict(steps), R.UNOPENED, S, A, **k)
    held = (24, box("held above the box"))
    for at in ("in the box", "on the table", "released into the box", "resting on the paper with numbers", "inside the box, upright"):
        assert go(held, (32, box(at))) == [(32, "memory state")], at
    assert go(held, (38, box("in the box")), (48, box("in the box"))) == [(38, "memory state")]                          # let go at row 40: true from then on
    assert go(held, (48, box("in the box"))) == [] == go((24, box("on the table")), (32, box("on the table, near the box")))
    for at in ("held in the box", "above the box", "moving toward the box", "in the gripper", "being lowered into the box"):
        assert go(held, (32, box(at))) == [], at
    assert go(held, (32, box("on the table", subtask="reach for the red cube"))) == []                                   # v1-242: it was never held, and the step says so
    S, A = so_arm()
    S[20:, 6], A[19:, 6] = 0.0, 0.0
    assert go(held, (32, box("in the box")), S=S, A=A) == []                                                             # v1-7868: the jaws never open again, the step before was the wrong one
    assert go(held, (32, box("in the box")), source="droid", robot="franka_droid") == []


def test_long_after_the_last_release(tmp_path, monkeypatch):
    """v2-7389@64 to @96: the open jaws stay where they let go, and the next step is still "place the marker on the table"; v2-5733@120: they close again."""
    plan = ["pick up the marker", "place the marker on the table"]
    S, A = so_arm()
    S[40:, :6], S[40:, 6], A[39:, 6] = S[40, :6], .9, 1.0
    late = lambda what, S, A: [f for f, _ in after(tmp_path, monkeypatch, {f: dict(subtask="place the marker on the table", plan=plan) for f in (32, 44, 48, 56)}, what, S, A)]
    assert late(R.REPEATS, S, A) == late(R.AGAIN, S, A) == [56]                                                           # 2 s at 5 rows a second
    S[46:, 6] = .5
    assert late(R.AGAIN, S, A) == [48, 56]


def test_an_arm_that_goes_on(tmp_path, monkeypatch):
    """v2-4255: "move the gripper clear of the box" from half way on, and the arm takes two more things. Every step goes."""
    say = lambda last, *more: {0: dict(subtask="reach for the tape"), 8: dict(subtask="grasp the tape"), **{f: dict(subtask=x) for f, x in ((16, last), *more)}}
    go = lambda steps, **k: look(tmp_path, monkeypatch, *so_arm(take=30, z=44), steps, **{**SO, **k})
    flags, drops = go(say("move the gripper clear of the box", (32, "wait"), (48, "hold still"), (56, "done")))
    assert [f for f, *_ in kinds(flags, R.GOES_ON)] == [16] and sorted(map(int, drops)) == [0, 8, 16, 32, 48, 56]
    assert not kinds(go(say("move the gripper clear of the box", (32, "grasp the battery"), (48, "wait")))[0], R.GOES_ON)       # it knows of the second one
    assert not kinds(go(say("lift the tape", (32, "put the tape in the box"), (48, "move clear"), (56, "done")))[0], R.GOES_ON)
    assert not kinds(go(say("move the gripper clear of the box", (32, "wait")), source="droid", robot="franka_droid")[0], R.GOES_ON)


def test_move_clear_and_hardly_moving(tmp_path, monkeypatch):
    """v2-1693@56: the hint has one small move, and the arm turns less than 2 degrees."""
    for turn, hit in ((1.0, True), (6.0, False)):
        S, A = so_arm()
        S[56:, :6] = S[55, :6]
        S[57:, 2] += turn
        assert after(tmp_path, monkeypatch, {56: dict(subtask="move the gripper clear of the bin", moves=["elbow +", "stop"])}, R.CLEAR_STILL, S, A) == [(56, "subtask")] * hit
