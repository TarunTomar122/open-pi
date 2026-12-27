"""The second read of the SO-100 pilots, 27 December: what an arm says and does after it let go for the last time."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_ends as E
import reason_more as M
import reason_sensors as R
import reason_v2 as V
from test_reason_audit6 import N, kinds, look, mem
from test_reason_audit7 import so_arm

SO = dict(source="so100_v1", robot="so100")


def chain(steps, source="so100_v2"):
    """Rows of one episode whose task is called done from the first of `steps` on: (gripper, think, motion)."""
    row = lambda k, grip, think, motion, sub: dict(source=source, chain_id="a", chain_len=1, position=0, episode_index=1, frame=8 * k, is_task=True, gripper=grip, think=think, subtask=sub, latest_subtask=sub, memory_in="",
                                                   memory_out=f"<memory>\nX.\n<plan>\n[{'x' if sub == 'done' else ' '}] place the duck on the square\n</plan>\nduck: on the square\n</memory>", motion=motion, task_done_at_end=True,
                                                   instruction_matches_video=True, points="[]", rate=5.0, instruction="place the duck on the square", plan=["place the duck on the square"], objects=["duck"])
    return [row(k, *x, "done") for k, x in enumerate((*steps, ("closed", "The task is done.", "Still. Goal: wait. Hold still.")))]


REST = "The closed gripper is still. Goal: wait. Hold still."
LEAVES = "The gripper leaves. Goal: move away. Move shoulder lift, then close gripper."


def test_done_is_no_plan_step():
    """so100_v2 3574 and 5403."""
    rows = chain([("open", "The placement is done. Move clear.", LEAVES), ("closing (the jaws are moving shut in this frame)", "The gripper is closing but holds nothing; the task is done, so stay clear.", LEAVES),
                  ("closed", "The closed gripper waits.", REST), ("opening", "The gripper opens.", "The gripper opens. Goal: rest. Move up, open gripper.")])
    got = E.clean_ends(rows)
    assert [r["subtask"] for r in got] == ["move clear of the duck", "move clear of the duck", "hold still", "move clear of the duck", "done"] == [r["latest_subtask"] for r in got]
    assert got[1]["think"] == "The gripper is closing but holds nothing, so stay clear. Move clear of the duck."
    assert not any("let go" in str(r[k]).lower() for r in got for k in ("think", "motion", "memory_out")) and all("[ ]" in r["memory_out"] for r in got[:-1])
    held = E.clean_ends(chain([("closed, jaws stopped part-way (probably holding something)", "The duck is on the square, done.", "It opens. Goal: done. Move up, open gripper.")]))
    assert held[0]["subtask"] == "let go and move clear of the duck"
    assert [r["subtask"] for r in E.clean_ends(chain([("open", "Done.", LEAVES), ("closed", "Done.", REST)], "fractal"))][:2] == ["place the duck on the square"] * 2           # the others as before


def after(tmp_path, monkeypatch, steps, what, S=None, A=None, **k):
    S, A = so_arm() if S is None else (S, A)
    return [(f, c) for f, c, *_ in kinds(look(tmp_path, monkeypatch, S, A, steps, **{**SO, **k})[0], what)]


def turned():
    """so_arm that goes to rest somewhere else than where it began, turned away from the bin."""
    S, A = so_arm()
    k = np.arange(N)
    S[:, 0], S[:, 1] = np.interp(k, [24, 36, 40, 48], [0, 45, 45, 0]), np.interp(k, [8, 16, 24, 40, 48], [0, 60, 60, 90, 40])
    return S, A


def test_above_after_the_release(tmp_path, monkeypatch):
    """v1-9504 rests elsewhere than it began, v3-1413 says it in the subtask alone."""
    waits = {f: dict(subtask="wait above the bin") for f in (32, 40, 48, 56)}
    assert after(tmp_path, monkeypatch, waits, R.RESTED, *turned()) == [(48, "subtask"), (56, "subtask")]
    event = {f: dict(memory_out=mem("Held still above the bin.")) for f in (40, 56)}
    assert after(tmp_path, monkeypatch, event, R.RESTED, *turned()) == [(56, "memory_out")]
    S, A = turned()
    S[:, 0] = 45 * (np.arange(N) >= 30)                                                                # it only went up: still above the bin
    assert after(tmp_path, monkeypatch, waits, R.RESTED, S, A) == []


@pytest.mark.parametrize("text, bad", (("hold still above the stacked cubes", True), ("Gripper holds position above the stack.", True), ("The gripper is closed and empty above the bin.", True), ("The closed gripper holds nothing above the box.", True),
                                       ("The gripper is still at its start, above the tape.", True), ("move above the bin", False), ("wait above the table", False), ("hold the pen above the paper", False)))
def test_waits_above(text, bad):
    assert (R.at_object(text) == text) == bad


def test_still_around_it(tmp_path, monkeypatch):
    """The jaws open at row 40, the arm has moved 15 degrees by row 43."""
    say = lambda x: dict(think=x)
    for text, hit in (("The open gripper is clear of the duck.", True), ("The gripper has let go.", True), ("The red cube is released into the bin.", True), ("It no longer holds the cube.", True), ("Let go and move clear.", False),
                      ("The gripper releases the cube.", False), ("Now move clear of the bin.", False)):
        assert after(tmp_path, monkeypatch, {f: say(text) for f in (32, 40, 48)}, R.STILL_THERE) == [(40, "think")] * hit, text
    assert after(tmp_path, monkeypatch, {40: dict(memory_out=mem("Released the cube."))}, R.STILL_THERE) == [(40, "memory_out")]
    assert after(tmp_path, monkeypatch, {40: say("The gripper has let go.")}, R.STILL_THERE, source="droid", robot="franka_droid") == []


def test_done_already(tmp_path, monkeypatch):
    """Nothing is left to take once it let go for the last time, nor to put down once the arm is away."""
    sub = lambda x: {f: dict(subtask=x) for f in (32, 40, 48, 56)}
    assert after(tmp_path, monkeypatch, sub("grasp the red cube"), R.AGAIN) == [(f, "subtask") for f in (40, 48, 56)]
    assert after(tmp_path, monkeypatch, sub("let go of the red cube"), R.AGAIN) == [(f, "subtask") for f in (48, 56)]
    assert after(tmp_path, monkeypatch, sub("move the gripper clear of the cube"), R.AGAIN) == []
    assert after(tmp_path, monkeypatch, {48: dict(motion="The arm is away. Goal: move up. Open gripper.")}, R.AGAIN) == []
    assert after(tmp_path, monkeypatch, {48: dict(motion="The arm is away. Goal: drop the cube. Move up.")}, R.AGAIN) == [(48, "motion")]
    assert after(tmp_path, monkeypatch, {48: dict(think="Release was successful.")}, R.AGAIN) == []


def test_the_steps_beside_them_stay(tmp_path, monkeypatch):
    """None of the three takes an episode whole."""
    S, A = so_arm()
    _, drops = look(tmp_path, monkeypatch, S, A, {0: {}, 8: {}, 16: {}, 24: {}, 40: dict(think="The gripper has let go."), 48: dict(subtask="grasp the cube"), 56: dict(subtask="wait above the bin")}, **SO)
    assert sorted(map(int, drops)) == [40, 48, 56]


def test_last_release():
    of = lambda S, A: R.last_release(R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "so100"), S)
    S, A = so_arm()
    assert of(S, A) == 40                                                                              # the last closing is of empty jaws
    S[41:, 6], A[41:, 6] = .4, 0
    S[:, 6], A[:, 6] = np.where(np.arange(N) < 20, .9, .4), np.where(np.arange(N) < 19, 1.0, 0.0)
    assert of(S, A) is None                                                                            # it never lets go


def test_limits():
    """The arm is off the thing at 15 degrees, at rest elsewhere from 30; jaws shut from the start took nothing yet."""
    assert R.OFF_IT == 15.0
    S = np.zeros((20, 7))
    S[10:, 0] = 28
    assert not R.gone_to_rest(S, 12, 5)
    S[10:, 0] = 32
    assert R.gone_to_rest(S, 12, 5) and not R.gone_to_rest(S, 4, 5) and not R.gone_to_rest(S, 7, 5) and not R.gone_to_rest(S, 12, None)
    from types import SimpleNamespace
    jaws = lambda *cs: SimpleNamespace(kind="joint", known=True, fixed=False, c=np.ones(20), cs=[dict(a=a, z=z, held=h, width=.4) for a, z, h in cs])
    assert R.last_release(jaws((0, 6, None)), S) is None and R.last_release(jaws((0, 6, True)), S) == 6 and R.last_release(jaws((2, 6, None)), S) == 6 and R.last_release(jaws((2, 6, None), (9, 12, False)), S) == 6


@pytest.mark.parametrize("instruction, plan, out", (
    ("draw a robot head", ["draw a robot head"], True), ("pouring coffee in a cup", ["grasp the pitcher", "pour coffee into the cup", "place the pitcher back"], True), ("sketch it", ["move the pen"], True),
    ("use the pen to draw a circle", ["use the pen to draw a circle"], True), ("grasp the jug, pour the water", ["grasp the jug, pour the water"], True), ("put the paint brush in the cup", ["put the paint brush in the cup"], False), ("x", ["grasp the cup", "pour cup into bowl"], True), ("x", ["pour bottle into glass", "place it"], True), ("x", ["draw box on the paper"], True), ("x", ["open the drawer"], False),
    ("x", ["grasp the paint bottle"], False), ("x", ["place the marker on the drawing"], False), ("x", ["grab the pouring jug"], False), ("x", ["pick up the red and paint tubes"], False), ("draw two eyes", ["draw the first dot", "draw the second dot"], False), ("open the drawer", ["open the drawer"], False), ("put the drawing board away", ["put the drawing board away"], False)))
def test_one_long_step(instruction, plan, out, tmp_path):
    rows = [dict(r, instruction=instruction, plan=plan) for r in chain([])]
    assert E.one_long_step(instruction, plan) == out and (E.pick_rows(rows) == []) == out
    assert E.pick_rows([dict(r, source="fractal") for r in rows]) and len(E.pick_rows(rows + [dict(rows[0], episode_index=2, instruction="x", plan=["x"])])) == (1 if out else 2)
    p = tmp_path / "label-off" / "reasoning.parquet"
    p.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), p)
    cols = [c for c in rows[0] if c != "plan"]
    assert (E.load_clean(p, cols, drops=True) == []) == out and E.load_clean(p, cols)           # the check reads them all


def test_so100_v1_is_published_from_the_new_run():
    assert "so100_v1" in E.NEW_ONLY and "so100_v2" in E.NEW_ONLY and "sensors15" in M.runs_of("so100_v1") and Q.ASKED_BY["sensors15"] == "sensors-15" in Q.BUILDS          # asked by 1d5f0c6; its requests are as today's


@pytest.mark.parametrize("text, reads", (("Place is done.", None), ("Drop succeeded.", None), ("Pick is done", None), ("Reach for the start pose.", None), ("Reach for the cube.", R.AGAIN), ("Place the cube.", R.AGAIN),
                                         ("The cube can be released now.", None), ("The path is clear of objects.", None), ("The gripper is clear of objects.", R.STILL_THERE), ("The cube is released now.", R.STILL_THERE)))
def test_reports_and_plans(text, reads):
    assert (R.done_already(text, True) == text, R.clear_early(text) == text) == (reads == R.AGAIN, reads == R.STILL_THERE)


def test_between_15_and_30_degrees(tmp_path, monkeypatch):
    """The arm is off the thing at 15 degrees, and its jaws shut again beside the thing let nothing go either."""
    S, A = so_arm()
    S[40:, :2] = S[40, :2] + np.stack([np.interp(np.arange(40, N), [40, 44], [0, -20]), np.zeros(N - 40)], 1)               # 20 degrees away, to the end
    let = {f: dict(think="The gripper has let go.") for f in (40, 48, 56)}
    assert after(tmp_path, monkeypatch, let, R.STILL_THERE, S, A) == [(40, "think")]
    S[40:, :2] = S[40, :2]                                                                                                   # it stays there
    assert [f for f, _ in after(tmp_path, monkeypatch, let, R.STILL_THERE, S, A)] == [40, 48, 56]
    assert after(tmp_path, monkeypatch, {f: dict(subtask="let go of the cube") for f in (40, 48, 56)}, R.AGAIN, S, A) == [(56, "subtask")]           # shut from row 50


def test_a_narrow_last_closing_is_of_empty_jaws():
    """Under half as wide as the hold before it, though not as good as shut."""
    from types import SimpleNamespace
    jaws = lambda end: SimpleNamespace(kind="joint", known=True, fixed=False, c=np.full(20, end), cs=[dict(a=2, z=6, held=True, width=.4), dict(a=15, z=20, held=None, width=end)])
    S = np.zeros((20, 7))
    assert R.last_release(jaws(.15), S) == 6 and R.last_release(jaws(.25), S) is None


def test_moving_jaws_that_never_let_go_are_not_clear():
    for grip in ("opening (the jaws are moving open in this frame)", "closing (the jaws are moving shut in this frame)"):
        assert E.clean_ends(chain([(grip, "The duck is on the square, done.", "It moves. Goal: done. Move up.")]))[0]["subtask"] == "let go and move clear of the duck"


def test_the_fractal_episodes_of_the_audit():
    """81825 is in no other list: its text has to be the store's."""
    from reason_look import FOUND
    assert FOUND["fractal-81825"] == "place rxbar blueberry into bottom drawer"
