"""The review of 8db975d and the SO-100 read of 27 December: an arm at rest is above nothing, pick-ups ticked in time, recaps by the thing and not the place, driving robots, and the requests' own hash."""
import copy
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_ends as E
import reason_look as L
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import args, reply_for
from test_reason_look import label, plain_reply, so100
from test_reason_audit6 import N, carried, kinds, look, mem, shape
from test_reason_v2 import make_store


# ---------- "above" and "reached" with a SO-100 arm at rest ----------

def so_arm(take=20, z=40, home=52, at_home=False):
    """Joints in degrees: rests to row 8, takes something at `take`, lets go at z, back at its start from `home` on. at_home: the thing is beside the start pose."""
    S, A, k = np.zeros((N, 7)), np.zeros((N, 7)), np.arange(N)
    S[:, 1] = np.interp(k, [8, take - 4, take + 4, z, home], [0, *[8 if at_home else 60] * 2, 90, 0])
    S[:, 0] = np.interp(k, [take + 4, z - 4, z, home], [0, 45, 45, 0])
    S[:, 6] = np.where((k >= take) & (k < z), .4, np.where((k >= 10) & (k < 50), .9, 0.0))
    A[:, 6] = np.where((k >= 9) & (k < take - 1) | (k >= z - 1) & (k < 49), 1.0, 0.0)
    return S, A


HOVER = dict(think="The gripper is above the red cube.")


def rested(tmp_path, monkeypatch, S, A, steps, **k):
    flags, drops = look(tmp_path, monkeypatch, S, A, steps, **{**dict(source="so100_v1", robot="so100"), **k})
    return [f for f, *_ in kinds(flags, R.RESTED)], drops


def test_above_at_rest(tmp_path, monkeypatch):
    """Before it leaves and after it came back; not on the way, nor of a robot whose gripper may start above the thing."""
    S, A = so_arm()
    steps = {f: HOVER for f in (0, 8, 16, 32, 48, 56)}
    got, drops = rested(tmp_path, monkeypatch, S, A, steps)
    assert got == [0, 8, 56] and [f for f, x in drops.items() if x["kind"] == R.RESTED] == ["0", "8", "56"] and "16" not in drops     # those steps alone, not the episode
    assert rested(tmp_path, monkeypatch, S, A, steps, source="droid", robot="franka_droid")[0] == []
    assert rested(tmp_path, monkeypatch, *so_arm(at_home=True), steps)[0] == [56]                       # it takes the thing at that very pose: no rest pose, until it is back there and the thing is elsewhere
    reached = {0: dict(memory_out=mem("Reached the toy.")), 8: dict(motion="The gripper is still. Goal: go above the cube. Move up."), 56: dict(memory_out=mem("Back.", "cube: the gripper is above the cube"))}
    assert rested(tmp_path, monkeypatch, S, A, reached)[0] == [0, 56]


@pytest.mark.parametrize("text, bad", (
    ("The closed gripper is above the lid handle.", True), ("Reached the yellow lego block.", True), ("The cube lies in the box and the closed gripper is clear above it.", True), ("The fingers are above the handle.", True),
    ("The task goal is reached.", False), ("Final rest position reached.", False), ("The gripper is above the table.", False), ("The arm has not reached the cube.", False), ("Nothing has been reached.", False),
    ("The gripper starts to move above the cube.", False), ("The cube is above the tray.", False), ("The arm rests beside the box.", False)))
def test_at_object(text, bad):
    assert (R.at_object(text) == text) == bad


def test_far_from_the_thing(tmp_path, monkeypatch):
    """so100_v2 7802: "the tape is under the open fingers" on the first part of the way; near the thing it may be true, and of the second thing nothing is known."""
    S, A = so_arm(take=30)
    S[:, 1] = np.interp(np.arange(N), [8, 26, 34, 40, 52], [0, 90, 90, 90, 0])                       # 5 degrees a row
    under = dict(memory_out=mem("Opened.", "red cube: on the table, under the open fingers"))
    assert rested(tmp_path, monkeypatch, S, A, {f: under for f in (12, 24, 48)})[0] == [12]
    assert rested(tmp_path, monkeypatch, S, A, {12: HOVER, 24: HOVER}, source="droid", robot="franka_droid")[0] == []
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "so100")
    assert [r for r in range(N) if R.far_off(j, S, r)] == list(range(0, 14))                          # 30 of 90 degrees at row 14
    S[:, 6], A[:, 6] = .9, 1.0
    assert not any(R.far_off(R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "so100"), S, r) for r in range(N))           # it takes nothing


@pytest.mark.parametrize("text, bad", (
    ("tape: on the board, under open fingers", True), ("bottle: in the tray, between the open fingers", True), ("Nothing is between the open fingers.", False), ("The gripper is above the board but still far from the tape.", False),
    ("Reached closer to the orange cone.", False), ("cube: under the box", False)))
def test_under_the_fingers(text, bad):
    assert (R.at_object(text) == text) == bad


# ---------- Held, after the last release ----------

def home_arm(way="sweep"):
    """Takes a thing at 20 (0.4 wide), lets go at 40, opens wide, and shuts for the last time: as it sweeps home (rows 44 to 46), or only there (home at 48)."""
    S, A, k = np.zeros((N, 7)), np.zeros((N, 7)), np.arange(N)
    S[:, 1] = np.interp(k, [8, 16, 24, 43, 48], [0, 60, 90, 90, 0])
    shut = dict(sweep=46, home=53, still=42)[way]
    S[:, 6] = np.where((k >= 20) & (k < 40), .4, np.where((k >= 10) & (k < shut), .9, 0.0))
    S[shut - 1, 6] = .5
    A[:, 6] = np.where((k >= 9) & (k < 19) | (k >= 39) & (k < shut - 1), 1.0, 0.0)
    if way == "still":                                     # shuts where it let go, then goes home
        S[:, 1] = np.interp(k, [8, 16, 24, 48, 56], [0, 60, 90, 90, 0])
    return S, A


def over(S, A):
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "so100")
    return R.done_holding(j, S, Q.way_back(j, S))


def test_done_holding():
    sweep, home, still = (home_arm(w) for w in ("sweep", "home", "still"))
    assert over(*sweep) == 44 and over(*home) == 51                                                   # from the row they begin to shut
    assert over(*still) == Q.way_back(*(lambda S, A: (R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "so100"), S))(*still)) > 50               # it may carry a pen: from home on
    S, A = sweep
    thin = S.copy()
    thin[20:40, 6] = .02
    assert Q.way_back(R.Jaws(V, thin, thin[:, 6], R.in_force(A), 1.0, "so100"), thin) is None and over(thin, A) is None        # the thing may have been thin, and so may be what it takes home
    S, A = home
    held = S.copy()
    held[53:, 6] = .3
    assert over(held, A) is None                                                                      # shut on something
    again, B = S.copy(), A.copy()
    again[58:, 6], B[57:, 6] = .9, 1.0
    assert over(again, B) is None                                                                     # not the last time
    away = S.copy()
    away[56:, 1] = 40
    assert over(away, A) is None                                                                      # it leaves with what it took there
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "franka_droid")
    assert R.done_holding(j, S, None) is None


def test_held_after_the_last_release(tmp_path, monkeypatch):
    """so100_v2 9357: "holds the block over the bin", with the arm at rest and the block in the bin."""
    S, A = home_arm("home")
    say = dict(think="The closed gripper holds the red cube above the bin.", memory_out=mem("Lifted the cube.", "red cube: held over the bin"))
    flags, drops = look(tmp_path, monkeypatch, S, A, {28: say, 56: say, 60: dict(think="The closed gripper is empty."), 62: dict(think="The red cube was held before it fell.")}, source="so100_v2", robot="so100")
    assert {f for f, *_ in kinds(flags, R.AFTER)} == {56} and drops["56"]["kind"] == R.AFTER


def test_who_is_held():
    held = lambda x, state=True: bool(V.held_claims(x)) and not R.not_the_hand(x, state)
    assert held("cube: held over the bin") and held("cube: held just above the tray") and not held("The gripper is held over the bin.", False)
    assert not held("drawer: held open") and not held("cube: held by a person near the bin") and not held("cube: held inside the drawer")


def test_facts_of_the_request(tmp_path, monkeypatch):
    """What done_holding, last_hold and lifted_since say reaches the keyframes."""
    so100(tmp_path)
    kf = pq.read_table(V.out_root(tmp_path) / "so100_x/keyframes.parquet").to_pylist()
    e = kf[0]["episode_index"]
    by = {e: sorted((r for r in kf if r["episode_index"] == e), key=lambda r: r["frame"])}
    monkeypatch.setattr(R, "done_holding", lambda j, S, back: 0)
    monkeypatch.setattr(R.Jaws, "at", lambda self, r, beside=True: "shut")
    monkeypatch.setattr(R, "last_hold", lambda j, f: 7)
    monkeypatch.setattr(R, "lifted_since", lambda j, S, f: 3)
    got = Q.facts(V, "so100_x", tmp_path, by, V.ask_for("so100", "sensors", "so100_x"))
    assert Q.OVER in {x["unheld"] for x in got} <= {Q.OVER, Q.START} and {(x["took"], x["lifted"]) for x in got} == {(7, 3)}


def test_over_in_the_request():
    """The hint of the keyframe says it, a reply that has something held there goes back once, and the memory's event may tell of the grasp before."""
    S, A = home_arm("home")
    j, cmd = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "so100"), R.in_force(A)
    assert [Q.unheld(j, cmd, r, 51) for r in (28, 45, 56)] == [None, None, "over"] and Q.unheld(j, cmd, 56) is None
    step = lambda **k: dict(dict(id="e1f56", think="The gripper is at rest.", subtask="wait", memory=dict(event="The cube was held.", objects=[])), **k)
    ask = lambda s: V.unheld_spots(dict(task_steps=[step(id="e1f0"), s], motion_steps=[]), dict(unheld={"e1f56": "over"}))
    assert not ask(step()) and not ask(step(memory=dict(event="Holds the cube, held in the gripper.", objects=[])))
    bad = ask(step(think="The closed gripper holds the cube.")) + ask(step(memory=dict(event="", objects=[dict(name="cube", state="held over the bin")])))
    assert len(bad) == 2 and all(V.JAWS in x[-1] and "for the last time" in x[-1] for x in bad)


# ---------- Pick-ups ticked in time ----------

def test_only_picks():
    yes = ("pick up the cup", "Pick up the red cup from the table", "grasp the handle", "lift the lid", "take the tongs")
    no = ("pick up the cup and put it in the bowl", "take the cup out of the box", "take the pen to the tray", "lift the lid off the pot", "put the cup down", "pick up the cup, then the pen", "turn the knob")
    assert all(V._ONLY_PICKS.search(t) for t in yes) and not any(V._ONLY_PICKS.search(t) for t in no)


def picked(done, grasps, plan=("pick up the cup", "put the cup on the tray")):
    ids = list(grasps)
    rows = {i: f for i, (f, *_) in grasps.items()} | {f"m{f}": f + 4 for f, *_ in grasps.values()}
    y = dict(plan=list(plan), task_steps=[dict(id=i, memory=dict(done=d)) for i, d in zip(ids, done)])
    return [(x[0], "still false" in x[3]) for x in V.pickup_spots(y, dict(grasps=grasps, rows=rows))]


F, T = False, True


def test_pickup_spots():
    g = dict(a=(0, -1, -1), b=(8, -1, -1), c=(16, 16, -1), d=(24, 24, 18), e=(32, 32, 18))       # shuts before 16, lifted since 18
    assert picked([[F, F], [F, F], [T, F], [T, F], [T, T]], g) == []                              # held
    assert picked([[F, F], [T, F], [T, F], [T, F], [T, T]], g) == [("b", False)]                  # on the way there
    assert picked([[F, F], [F, F], [F, F], [F, F], [T, T]], g) == []                              # 24 is one keyframe after 20, the first with it lifted
    assert picked([[F, F], [F, F], [F, F], [F, F], [F, F]], g) == [("e", True)]
    assert picked([[F], [F], [F], [F], [T]], g, plan=["pick up the cup"]) == []                     # the last plan step waits for the last task step (rule 9)
    assert picked([[F, F], [F, F], [F, F], [F, F], [F, F]], g, plan=["put the cup on the tray", "pick up the pen"]) == []
    soon = {k: (f, f, 8) if f >= 8 else (f, -1, -1) for k, (f, *_) in g.items()}
    assert picked([[F], [F], [F], [F], [T]], soon, plan=["pick up the cup"]) == []                  # also where it is held up for long
    late = dict(g, c=(16, 14, -1), d=(24, 14, -1), e=(32, 14, -1))                                # held between two task steps, and let go at 14
    assert picked([[F, F], [F, F], [T, T], [T, T], [T, T]], late) == [] == picked([[F], [F], [F], [F], [T]], {k: (f, -1, -1) for k, (f, *_) in g.items()}, plan=["pick up the cup"])
    two = ["pick up the cup", "put the cup on the tray", "pick up the pen", "put the pen on the tray"]
    assert picked([[F] * 4, [F] * 4, [T, T, F, F], [T, T, T, F], [T] * 4], late, plan=two) == [("d", False)]       # the pen: nothing held since the cup was put down
    assert V.pickup_spots(dict(plan=["pick up the cup"], task_steps=[dict(id="a", memory=dict(done=[T]))]), {}) == []


def test_hold_and_lift():
    S, A = so_arm()
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "so100")
    assert [R.last_hold(j, f) for f in (0, 8, 15, 30, 45)] == [-1, -1, -1, 30, 39]              # shut and empty since the start is no hold
    up = R.lifted_since(j, S, 36)
    assert 22 < up < 32 and [R.lifted_since(j, S, f) for f in (15, 21, up, 45)] == [-1, -1, up, -1]
    S, A = carried()
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "franka_droid")
    assert R.lifted_since(j, S, 10) == -1 and 11 <= R.lifted_since(j, S, 20) <= 13


def test_pickup_goes_back_once(tmp_path):
    """In a real request: the rule is there, the facts are, and the fault is a soft one."""
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    run = V.SourceRun(tmp_path, "droid", "p", None)
    c = next(iter(run.chains))
    e = run.expects[c]
    assert "A step that only picks something up" in run.system and set(e["grasps"]) == set(e["task_ids"]) and set(e["rows"]) == set(e["motion_ids"])
    y = reply_for(e)
    y["plan"] = ["pick up the cup", *y["plan"]]
    for s in y["task_steps"]:
        s["memory"]["done"] = [True, *s["memory"]["done"]]
    got = [x for x in V.check(copy.deepcopy(y), e)[1] if "nothing is picked up yet" in x]
    assert len(got) == 1 and got[0].startswith(e["task_ids"][0]) and V.JAWS in got[0]


# ---------- Recaps ----------

HAS = dict(memory_in=mem("Took it.", "cup: held in the closed gripper", plan=["[ ] put the cup on the tray"]))


@pytest.mark.parametrize("text, bad", (
    ("The cup is placed on the other tray.", True), ("The cup is placed on the second shelf.", True), ("The cup is released and the next step is to go home.", True), ("The gripper has already released the cup.", True),
    ("The other cup is placed on the tray.", False), ("The first cup was released.", False), ("The cup of tea is released onto the first shelf.", True), ("The cup was released earlier.", False), ("The cup was placed on the tray earlier.", False)))
def test_recap_is_of_the_thing(tmp_path, monkeypatch, text, bad):
    flags, _ = look(tmp_path, monkeypatch, *carried(), {0: {}, 8: {}, 16: dict(HAS, think=text, motion="The cup is held by the closed gripper. Goal: go on. Move right.")})
    assert bool(kinds([x for x in flags if x["column"] == "think"], R.RELEASED)) == bad


@pytest.mark.parametrize("text, bad", (("Placed wrench onto black stand.", True), ("Released wrench onto black stand.", True), ("Placed wrench in the silver holder.", False), ("Released wrench.", False)))
def test_put_away_in_another_place(tmp_path, monkeypatch, text, bad):
    """DROID 22396: "put the wrench in the silver holder" is ticked, and the wrench is in the shut jaws again."""
    was = mem("Took it.", "wrench: held in the closed gripper", plan=["[x] put the wrench in the silver holder", "[ ] put the wrench on the black stand"])
    x = dict(memory_in=was, think=text, motion="The wrench is held by the closed gripper. Goal: go on. Move right.")
    flags, _ = look(tmp_path, monkeypatch, *carried(), {0: {}, 8: {}, 16: x})
    assert bool(kinds([x for x in flags if x["column"] == "think"], R.RELEASED)) == bad


# ---------- A robot that drives ----------

@pytest.mark.parametrize("plan, done, event, one, base", (
    (["go on"], [F], "Moved closer to the counter.", "Moved closer to the counter.", None), (["go on"], [F], "Moved forward.", "Moved forward.", None), (["move to the counter"], [T], "", "[x] move to the counter", None),
    (["go on"], [F], "Moved the cup to the counter.", "Moved the cup to the counter.", "Moved the cup to the counter."), (["open the drawer"], [T], "", "[x] open the drawer", "[x] open the drawer"),
    (["go on"], [F], "Closed box on the table.", None, None), (["go on"], [F], "Folded towel on the table.", None, None), (["go on"], [F], "Stacked bowls on the counter.", None, None),
    (["go on"], [F], "Closed the box.", "Closed the box.", "Closed the box.")))
def test_progress_of_a_driving_robot(plan, done, event, one, base):
    assert R.progress_early(plan, done, event, {}) == one and R.progress_early(plan, done, event, {}, True) == base


def test_a_drive_drops_nothing(tmp_path, monkeypatch):
    S, A = carried(o=0.0)
    S[:14] = S[0]
    steps = {0: {}, 8: dict(memory_out=mem("Moved closer to the counter.")), 16: {}, 24: {}}
    for robot, bad in (("google_fractal", False), ("franka_droid", True)):
        assert bool(kinds(look(tmp_path, monkeypatch, S, A, steps, source="fractal", robot=robot)[0], R.UNDONE)) == bad
    home = dict(home=["a"], drives=True)
    y = dict(plan=["pick up the can"], task_steps=[dict(id="a", memory=dict(done=[F], event="Moved closer to the counter.", objects=[]))])
    assert V.home_errors(y, home) == [] and len(V.home_errors(y, dict(home, drives=False))) == 1


# ---------- Small ones ----------

def test_partly_open_around_a_thing():
    y = lambda state: dict(plan=["put the cup on the tray", "go home"], objects=["cup", "tray"], task_steps=[dict(id="a", memory=dict(done=[T, F], objects=[dict(name="cup", state=state)]))])
    assert len(V.tick_errors(y("held between the partly open fingers"))) == 1 and V.tick_errors(y("on the tray, between the partly open fingers")) == [] == V.tick_errors(y("on the tray, between the open fingers"))


@pytest.mark.parametrize("text", ("The plate is empty and nothing blocks it.", "The plate is empty and nothing on it moves.", "The sink is empty and moving the cup there is next."))
def test_no_broken_sentence(text):
    out = E._is_empty_and(text)
    assert "is nothing" not in out and "is moving" not in out


def test_a_missing_list_is_told(tmp_path, capsys):
    import pyarrow as pa
    p = tmp_path / "reasoning.parquet"
    row = dict(source="fractal", episode_index=1, frame=0, is_task=True, think="T.", subtask="s", memory_in="", memory_out="", motion="")
    pq.write_table(pa.Table.from_pylist([row]), p)
    E.load_clean(p, ["episode_index", "frame", "is_task", "think"], drops=True)
    assert "WARNING no dropped_steps.json" in capsys.readouterr().out
    p.with_name(E.DROPPED).write_text(json.dumps(dict(rules=E.DROP_RULES, labels=E.file_hash(p))))
    E.load_clean(p, ["episode_index", "frame", "is_task", "think"], drops=True)
    assert "WARNING" not in capsys.readouterr().out
    pq.write_table(pa.Table.from_pylist([row, dict(row, episode_index=2)]), p)                       # chains published since
    with pytest.raises(ValueError, match="other labels"):
        E.load_clean(p, ["episode_index", "frame", "is_task", "think"], drops=True)


def test_found_by_hand():
    assert {"so100_v3-7512", "droid-7371"} <= set(L.FOUND)


def test_two_arms_undone(tmp_path, monkeypatch):
    """A ticked step before either YAM arm has moved."""
    S, A = np.zeros((N, 14)), np.zeros((N, 14))
    S[12:, 1], S[:, 6], S[:, 13], A[:, 6], A[:, 13] = 30.0, 1.0, 1.0, 1.0, 1.0
    steps = {0: dict(memory_out=mem("Picked up the cup.")), 8: {}, 16: {}, 24: {}}
    flags, drops = look(tmp_path, monkeypatch, S, A, steps, source="yam_abc", robot="yam_bimanual")
    assert kinds(flags, R.UNDONE) == [(0, "memory_out", R.UNDONE)] and len(drops) == 4


def test_kinds_that_are_not_carried_on(tmp_path, monkeypatch):
    """The memory of a step whose jaws still closed is true a moment later: its sentence in the next memory is no fault."""
    S, A = carried()
    S[8:14, 6] = [1.0, .9, .75, .6, .5, .4]
    A[8:14, 6] = 0.0
    said = dict(memory_out=mem("Grasped the cup."))
    flags, _ = look(tmp_path, monkeypatch, S, A, {0: {}, 10: said, 16: said, 24: said})
    assert {k for *_, k in kinds(flags, R.CLOSES, R.CARRIED)} == {R.CLOSES}


def test_lift_note_goes_by_the_new_hint(tmp_path, monkeypatch):
    """The packed hint may still call jaws open that the readings have shut on something: the note is there all the same."""
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    kf = V.out_root(tmp_path) / "droid/keyframes.parquet"
    rows = pq.read_table(kf).to_pylist()
    by = {rows[0]["episode_index"]: sorted((r for r in rows if r["episode_index"] == rows[0]["episode_index"]), key=lambda r: r["frame"])}
    monkeypatch.setattr(R.Jaws, "closes", lambda self, r, rate: R.HALF_WAY)
    monkeypatch.setattr(R, "risen", lambda *a: 0.0)
    got = Q.facts(V, "droid", tmp_path, by, V.ask_for("franka_droid", "sensors", "droid"))
    monkeypatch.setattr(V, "holds_nothing", lambda g: g == V.SHUTTING)
    none = Q.facts(V, "droid", tmp_path, by, V.ask_for("franka_droid", "sensors", "droid"))
    assert all(x["gripper"] == V.SHUTTING for x in got) and not any(x["not_lifted"] for x in none)


def test_an_older_run_is_built_as_it_was(tmp_path, monkeypatch):
    """sensors6: a build judges its repairs by what that run was asked. The facts that came later (home, unheld, the grasps) are not in its rows, so the rules that read them change none."""
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    with monkeypatch.context() as p:
        p.setattr(Q, "RULE", "sensors-6")
        run = V.SourceRun(tmp_path, "droid", "sensors6", None)
        cid = sorted(run.chains)[0]
        label(tmp_path, monkeypatch, "droid", "sensors6", [plain_reply(run.expects[cid])], cid)
    seen, real = [], V.expect_for
    monkeypatch.setattr(V, "expect_for", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    rows, _ = V.build_rows(tmp_path, "droid", "sensors6")
    assert rows and seen and all(not e[k] for e in seen for k in ("home", "unheld", "grasps"))
    for name in ("home_errors", "unheld_errors", "pickup_spots"):
        monkeypatch.setattr(V, name, lambda *a: [])
    assert V.build_rows(tmp_path, "droid", "sensors6")[0] == rows


def test_requests_are_counted():
    """What a request says or how a reply is judged by the sensors has changed since RULE was last looked at: one more in RULE where replies to it are no longer the same, and in any case the new hash here."""
    said = "\n".join(V.system_prompt(e, V.ask_for(e, "sensors", s)) for e, s in (("franka_droid", "droid"), ("google_fractal", "fractal"), ("so100", "so100_v1"), ("yam_bimanual", "yam_abc")))
    names = ("expect_for", "build_messages", "grip_line", "start_line", "end_line", "wrist_views", "jaw_errors", "unheld_spots", "home_errors", "pickup_spots")
    sees = ("done_holding", "last_hold", "lifted_since", "first_close", "full_until", "at_start", "not_begun", "risen", "arm_still", "view_change", "itself_goes", "progress_early", "Jaws")
    code = shape(Q.__file__, ("RULE", "BUILDS", "MENDS", "ASKED_BY")) + "".join(shape(V.__file__, only=(n,)) for n in names) + shape(R.__file__, only=sees)
    assert (Q.RULE, hashlib.sha256((said + code).encode()).hexdigest()[:12]) == ("sensors-15", "d7bf540cde59")
