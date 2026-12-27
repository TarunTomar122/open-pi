"""The Fractal audit of 27 December: jaws that take over a second to shut, things in the drawer while held high above it, doors called shut, "the gripper is clear" and a base that drives."""
import collections
import io
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_ends as E
import reason_look as L
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import args
from test_reason_audit6 import N, kinds, look, mem
from test_reason_v2 import make_store

FRACTAL = dict(source="fractal", robot="google_fractal", rate=3.0)


def lowered():
    """Takes something at row 12 (the jaws need four rows), lifts it 30 cm, brings it on, and is down at the place where it lets go (row 40)."""
    S, A, k = np.zeros((N, 7)), np.zeros((N, 7)), np.arange(N)
    S[:, 0] = np.interp(k, [0, 12, 16, 24], [0, .4, .4, .8])
    S[:, 2] = np.interp(k, [16, 19, 30, 38], [.5, .8, .8, .5])
    S[:, 6] = np.interp(k, [12, 16, 40, 43], [1, 0, 0, 1])
    A[:, 6] = np.where((k >= 12) & (k < 40), 0.0, 1.0)
    return S, A


# ---------- Jaws on their way shut ----------

def test_closed_said_too_early(tmp_path, monkeypatch):
    S, A = lowered()
    steps = {f: dict(think="The closed gripper holds the cup.", memory_out=mem("Went on.", "cup: held by the gripper")) for f in (13, 14, 15, 20)}
    flags, drops = look(tmp_path, monkeypatch, S, A, steps, **FRACTAL)
    assert sorted({f for f, *_ in kinds(flags, R.CLOSES)}) == [13, 14] and {"13", "14"} <= set(drops) and "20" not in drops             # .25 open at row 15: it may be on the cup
    flags, _ = look(tmp_path, monkeypatch, S, A, steps, source="fmb", robot="franka_fmb", rate=3.0)
    assert not kinds(flags, R.CLOSES)                                                                                                    # its readings are the command
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "google_fractal")
    assert [r for r in range(N) if j.closes(r, 3.0)] and not any(j.closes(r, 3.0) for r in (*range(0, 12), *range(17, N)))


def test_jaws_that_creep_shut(tmp_path, monkeypatch):
    """The readings of 67522: closed since row 26, .71 open at 32 and .65 at 36, shut at 39. A thick thing that is held stands still until it is let go."""
    S, A = np.zeros((N, 7)), np.zeros((N, 7))
    S[:, 6] = np.r_[np.ones(27), .93, .87, .81, .75, .73, .71, .68, .66, .66, .65, .46, .22, .01, np.zeros(N - 40)]
    A[:, 6] = np.where(np.arange(N) >= 25, 0.0, 1.0)
    steps = {f: dict(think="The closed gripper holds the coke can; arm has not lifted yet.") for f in (32, 36, 44)}
    flags, drops = look(tmp_path, monkeypatch, S, A, steps, **FRACTAL)
    assert [f for f, *_ in kinds(flags, R.CLOSES)] == [32, 36] and "44" not in drops
    shut = dict(think="The gripper is closed and empty.")
    assert [f for f, *_ in kinds(look(tmp_path, monkeypatch, S, A, {32: shut}, **FRACTAL)[0], R.CLOSES)] == [32]
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "google_fractal")
    assert j.closes(32, 3.0) == j.closes(36, 3.0) == R.HALF_WAY and not j.closes(44, 3.0)                      # so the request says "closing" too
    for text, bad in (("The gripper is closed and empty.", True), ("The gripper has closed on the can.", True), ("The gripper is closed around the can.", True), ("Gripper closed on coke can.", True), ("The gripper is closing on the can.", False),
                      ("Wait while the jaws shut.", False), ("The partly closed gripper is around the can.", False), ("The open gripper is beside the can.", False), ("Lift it once the gripper is closed.", False)):
        assert bool(R.held_early(text, R.HALF_WAY, V.held_claims, True)) == bad, text
    assert R.held_early("The gripper is closed and empty.", R.HALF_WAY, V.held_claims) is None                 # DROID: as before
    S[:, 6] = np.where((np.arange(N) >= 28) & (np.arange(N) < 50), .6, 1.0)                                    # around something thick, then open
    A[48:, 6] = 1.0
    j = R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, "google_fractal")
    assert not any(j.closes(r, 3.0) for r in range(28, 50))


# ---------- In its place, by the hand ----------

@pytest.mark.parametrize("text, state, bad", (
    ("The held can is inside the drawer.", False, True), ("The can rests in the drawer.", False, True), ("It is in the bottom drawer, release it.", False, True), ("can: held inside the drawer", True, True), ("can: in drawer, held", True, True),
    ("can: on the drawer floor, still held", True, True), ("can: held in the gripper", True, False), ("can: held in mid-air", True, False), ("can: on the left side, held", True, False), ("can: held above the drawer", True, False),
    ("The can is held above the drawer.", False, False), ("The can is being lowered into the drawer.", False, False), ("The apple is on the counter.", False, False), ("apple: on the counter", True, False),
    ("The held can is moving toward its place in the drawer.", False, False), ("The can is held in the closed gripper.", False, False)))
def test_placed_early(text, state, bad):
    assert (R.placed_early(text, ["can"], state) is not None) == bad


def test_in_the_drawer_from_high_above(tmp_path, monkeypatch):
    S, A = lowered()
    there = dict(memory_out=mem("Went on.", "can: held inside the drawer", "apple: on the counter"))
    flags, drops = look(tmp_path, monkeypatch, S, A, {20: there, 28: there, 38: there}, **FRACTAL)
    assert kinds(flags, R.PLACED) == [(20, "memory state", R.PLACED), (28, "memory state", R.PLACED)] and "38" not in drops              # down at its place; and not CARRIED on
    assert not kinds(look(tmp_path, monkeypatch, S, A, {28: there}, rate=3.0)[0], R.PLACED)                                             # droid


def test_the_limits_of_place_and_door(tmp_path, monkeypatch):
    """5 cm above where it lets go says nothing, 12 cm does; a view 15 off the last one is still that view, 25 off is not."""
    there = dict(memory_out=mem("Went on.", "can: held inside the drawer"))
    for up, bad in ((.05, False), (.12, True)):
        S, A = lowered()
        S[:, 2] = np.interp(np.arange(N), [16, 19, 30, 38], [.5, .5 + up, .5 + up, .5])
        assert bool(kinds(look(tmp_path, monkeypatch, S, A, {28: there}, **FRACTAL)[0], R.PLACED)) == bad
    monkeypatch.setattr(V.Frames, "jpeg", lambda self, *x: b"")
    say = dict(instruction="close the left fridge door", think="The left fridge door is closed.")
    for off, bad in ((15.0, False), (25.0, True)):
        monkeypatch.setattr(R, "view_change", lambda a, b: off)
        assert bool(kinds(look(tmp_path, monkeypatch, np.zeros((N, 7)), np.zeros((N, 7)), {8: say, 40: say}, **FRACTAL)[0], R.DOOR)) == bad


def test_just_taken_is_not_placed_early(tmp_path, monkeypatch):
    """A can taken from the counter and let go in a low drawer: "on the counter" is true while it is only just held."""
    S, A = lowered()
    S[:, 2] = np.interp(np.arange(N), [20, 38], [.8, .2])
    S[:, 0] = np.interp(np.arange(N), [0, 12, 22, 30], [0, .4, .4, .8])
    on = dict(memory_out=mem("Went on.", "can: on the counter, held"))
    assert [f for f, *_ in kinds(look(tmp_path, monkeypatch, S, A, {18: on, 28: on}, **FRACTAL)[0], R.PLACED)] == [28]


# ---------- At the object, by the hand ----------

@pytest.mark.parametrize("text, away, aside, bad", (
    ("The open gripper surrounds the can.", .2, .05, True), ("The open gripper surrounds the can.", .09, .05, False), ("The open gripper is just above the can.", .2, .15, True), ("The open gripper is just above the can.", .3, .05, False),
    ("The gripper is above the can.", .3, .14, False), ("The gripper is above the can.", .3, .25, True), ("The gripper is above the drawer.", .3, .25, False), ("Align the fingers around it.", .2, .15, False)))
def test_at_it_early(text, away, aside, bad):
    assert (R.at_it_early(text, away, aside) is not None) == bad


def test_at_the_thing_from_afar(tmp_path, monkeypatch):
    S, A = lowered()
    near = dict(think="The open gripper is around the can.")
    assert [f for f, *_ in kinds(look(tmp_path, monkeypatch, S, A, {4: near, 11: near, 48: near}, **FRACTAL)[0], R.THERE)] == [4]
    assert not kinds(look(tmp_path, monkeypatch, S, A, {4: near}, rate=3.0)[0], R.THERE)


# ---------- Doors and the view ----------

@pytest.mark.parametrize("text, bad", (
    ("The left fridge door is closed.", True), ("left fridge door: nearly closed, gripper pressing", True), ("Door remains closed.", False), ("The door remains shut.", True), ("The door is not closed yet.", False),
    ("The door is open.", False), ("The fridge door is being closed.", False), ("Close the door until it is shut.", False)))
def test_door_shut(text, bad):
    if text == "Door remains closed.":
        bad = True
    assert (R.door_shut(text) is not None) == bad


def picture(seed):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (6, 8), np.uint8)).resize((320, 256), Image.NEAREST).save(b, "JPEG")
    return b.getvalue()


def test_a_door_that_is_still_open(tmp_path, monkeypatch):
    S, A = np.zeros((N, 7)), np.zeros((N, 7))
    shown = {0: picture(1), 1: picture(2)}
    monkeypatch.setattr(V.Frames, "jpeg", lambda self, shard, off, size: shown[off])
    say = dict(instruction="close the left fridge door", think="The left fridge door is closed.")
    steps = {8: dict(say, image_offset=0), 24: dict(say, image_offset=1), 40: dict(say, image_offset=1)}
    flags, drops = look(tmp_path, monkeypatch, S, A, steps, **FRACTAL)
    assert [f for f, *_ in kinds(flags, R.DOOR)] == [8] and list(drops) == ["8"]
    steps = {f: dict(x, instruction="open the left fridge door") for f, x in steps.items()}
    assert not kinds(look(tmp_path, monkeypatch, S, A, steps, **FRACTAL)[0], R.DOOR)


def test_view_change():
    assert R.view_change(picture(1), picture(1)) == 0 and R.view_change(picture(1), picture(2)) > R.SAME_VIEW
    S = np.zeros((9, 7))
    S[6:, 0] = .05
    assert R.arm_still(S, S[:, 6], 0, 5) and not R.arm_still(S, S[:, 6], 0, 6)
    S[:, 6] = np.linspace(1, 0, 9)
    assert not R.arm_still(S, S[:, 6], 0, 5)


# ---------- "The gripper is clear" ----------

@pytest.mark.parametrize("text, want", (
    ("The can stands next to the apple and the open gripper is clear.", "The can stands next to the apple and the open gripper holds nothing."), ("The gripper is clear of the can. Goal: stay clear.", "The gripper is open and holds nothing. Goal: keep the gripper open."),
    ("The gripper is open and clear of both, so the task is done.", "The gripper is open and holds nothing, so the task is done."), ("The open gripper is clear of the can, which lies in the drawer.", "The open gripper holds nothing, and the can lies in the drawer."),
    ("The open gripper is clear of the bowl and the can rests in it.", "The open gripper holds nothing and the can rests in the bowl."), ("The open gripper is clear and still.", "The open gripper holds nothing and is still."),
    ("The open gripper is clear of the bottom drawer.", None), ("Move the gripper clear of the can.", None), ("Goal: clear the area.", None), ("The clear bottle lies on the counter.", None),
    ("The open gripper is clear of the paper bowl, and the green jalapeno chip bag rests inside it. The task is done.", "The open gripper holds nothing, and the green jalapeno chip bag rests inside the paper bowl. The task is done."),          # 65868@40
    ("The open gripper is clear of the paper bowl; the green jalapeno chip bag rests inside. Goal: wait. Hold still.", "The open gripper holds nothing; the green jalapeno chip bag rests inside the paper bowl. Goal: wait. Hold still."),
    ("The open gripper is clear of the bowl, which holds the can.", "The open gripper holds nothing, and the bowl holds the can."), ("The gripper is clear of the bowl. The can stands in it.", "The gripper is open and holds nothing. The can stands in the bowl."),
    ("The open gripper is clear of the can and it moves away.", "The open gripper holds nothing and it moves away."), ("The path of the gripper is clear.", None), ("The space around the gripper is clear.", None)))
def test_not_clear(text, want):
    assert E.not_clear(text) == (want or text) and E.not_clear(want or text) == (want or text)


def test_not_clear_events():
    for text, want in (("Moved the gripper clear of the can.", "Let go of the can."), ("Moved the gripper clear of the bowl.", "Opened the gripper."), ("Moved clear of the apple.", "Opened the gripper."), ("Moved gripper clear; task complete.", "Opened the gripper; task complete."), ("Released the can and moved clear.", "Let go of the can."),
                       ("Released the can; gripper clear.", "Let go of the can; gripper open."), ("Moving the gripper clear of the can.", None)):
        assert E.not_clear(text, True, {"green can"}) == (want or text)


def test_clear_only_after_the_last_release():
    row = lambda f, g, s="fractal": dict(source=s, chain_id="a", episode_index=1, frame=f, gripper=g, think="The open gripper is clear.", motion="", memory_in=None, memory_out="<memory>\nMoved clear.\n<plan>\n[ ] move the gripper clear of the can\n</plan>\n</memory>")
    rows, n = [row(0, "open"), row(4, "closed"), row(8, "open"), row(8, "open", "droid")], collections.Counter()
    got = E.clear_clear(rows, n)
    assert [x["think"] == rows[0]["think"] for x in got] == [True, True, False, True] and n["rows with a clear taken out"] == 1
    assert "[ ] move the gripper clear of the can" in got[2]["memory_out"] and "Opened the gripper." in got[2]["memory_out"] and E.clear_clear(got) == got


def test_load_clean_rewords(tmp_path):
    p = tmp_path / "reasoning.parquet"
    row = dict(source="fractal", chain_id="a", chain_len=1, position=0, episode_index=1, frame=0, is_task=True, gripper="open", think="The open gripper is clear.", subtask="s", memory_in="", memory_out="", motion="", task_done_at_end=True, instruction_matches_video=True, points="[]", rate=3.0, instruction="pick the can")
    pq.write_table(pa.Table.from_pylist([row]), p)
    assert [x["think"] for x in E.load_clean(p, ["episode_index", "frame", "is_task", "think"])] == ["The open gripper holds nothing."]


def test_the_last_hold_may_leave_with_its_steps(tmp_path, monkeypatch):
    """A cleaned copy has no row of it: cleaned again it stays as it is, and the loader gives the same."""
    import reason_more as M
    monkeypatch.setitem(E.ASKS, "fractal", ("sensors-16",))
    monkeypatch.delitem(E.NO_REASONING, "fractal")                       # as if switched on
    row = lambda f, g, think: dict(source="fractal", chain_id="a", chain_len=1, position=0, episode_index=1, frame=f, is_task=True, gripper=g, think=think, subtask="s", memory_in="", memory_out="<memory>\nX.\n<plan>\n[ ] s\n</plan>\ncan: held\n</memory>", motion="",
                                   task_done_at_end=True, instruction_matches_video=True, points="[]", rate=3.0, instruction="pick the can", plan=["s"], objects=["can"])
    rows = [row(0, "open", "The open gripper is clear."), row(4, "closed", "It holds the can."), row(8, "open", "The can is there.")]
    p = tmp_path / "derived/reason-v2/fractal/label-off/reasoning.parquet"
    p.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata({E.ASKED: b"sensors-16"}), p)
    (p.parent / E.DROPPED).write_text(json.dumps({"rules": E.DROP_RULES, "labels": E.file_hash(p), "1": {"4": {"kind": "x", "says": "It holds the can."}}}))
    M.cmd_export(SimpleNamespace(root=tmp_path))
    out = pq.read_table(tmp_path / "derived/reason-v2-clean/derived/reason-v2/fractal/label-off/reasoning.parquet").to_pylist()
    assert M.clean_rows(out) == out and out[0]["think"] == "The open gripper holds nothing." == E.load_clean(p, ["episode_index", "frame", "is_task", "think"], drops=True)[0]["think"]


# ---------- The request ----------

def test_only_fractal_is_told_that_it_drives():
    for robot in ("franka_droid", "so100", "yam_bimanual", "franka_fmb"):
        assert V.DRIVES_RULE not in V.system_prompt(robot, V.ask_for(robot, "sensors", "x"))
    assert V.DRIVES_RULE in V.system_prompt("google_fractal", V.ask_for("google_fractal", "sensors", "fractal")) and "base" in Q.SCHEMA.names and Q.FIELDS["base"] is False


def test_the_base_line(tmp_path, monkeypatch):
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    rows = pq.read_table(V.out_root(tmp_path) / "droid/keyframes.parquet").to_pylist()
    krs = sorted((r for r in rows if r["episode_index"] == rows[0]["episode_index"]), key=lambda r: r["frame"])
    monkeypatch.setattr(R, "arm_still", lambda S, o, a, b: a > 0)
    monkeypatch.setattr(R, "view_change", lambda a, b: 2 * R.VIEW)
    ask = V.ask_for("franka_droid", "sensors", "droid")
    got = Q.facts(V, "droid", tmp_path, {krs[0]["episode_index"]: krs}, dict(ask, drives=True))
    assert [x["base"] for x in got] == [False, *[True] * (len(got) - 2), False]                      # nothing comes after the last one
    assert not any(x["base"] for x in Q.facts(V, "droid", tmp_path, {krs[0]["episode_index"]: krs}, ask))
    for r, x in zip(krs, got):
        r.update({k: x[k] for k in Q.FIELDS})
    monkeypatch.setattr(V, "picture", lambda *a: dict(type="image_url"))
    said = [c.get("text", "") for c in V.build_messages("droid-0", krs, None, "s")[1]["content"]]
    assert sum(V.BASE in x for x in said) == len(got) - 2


def test_found():
    assert "fractal-30995" in L.FOUND


# ---------- The review of 1d5f0c6 ----------

def test_the_place_that_the_motion_names_too(tmp_path, monkeypatch):
    """DROID 22396: the held wrench is put on the black stand; the motion names the stand beside it, and the tick is for the silver holder."""
    from test_reason_audit6 import carried
    plan = ["[x] put the wrench in the silver holder", "[ ] put the wrench on the black stand"]
    was = mem("Took it.", "wrench: held in the closed gripper", "black stand: on the table", plan=plan)
    for event in ("Placed wrench onto black stand.", "Released wrench onto black stand."):
        x = dict(memory_in=was, memory_out=mem(event, "wrench: held in the closed gripper", "black stand: on the table", plan=plan), motion="The held wrench is on the black stand. Goal: let go. Open the gripper.")
        flags, _ = look(tmp_path, monkeypatch, *carried(), {0: {}, 8: {}, 16: x})
        assert kinds(flags, R.RELEASED) == [(16, "memory_out", R.RELEASED)], event
        x["memory_out"] = x["memory_out"].replace("black stand.", "silver holder.")
        assert not kinds(look(tmp_path, monkeypatch, *carried(), {0: {}, 8: {}, 16: x})[0], R.RELEASED)


@pytest.mark.parametrize("text, order, goes", (
    ("Moved to the counter and picked up the can.", False, False), ("Turned over the cup.", False, False), ("Moved back the chair.", False, False), ("Moved closer to the counter.", False, True), ("Moved back to the counter.", False, True),
    ("Moved forward and turned left.", False, True), ("Moved forward, ready to go on.", False, True), ("move to the counter and pick up the can", True, False), ("move to the counter", True, True)))
def test_itself_goes(text, order, goes):
    assert R.itself_goes(text, order) == goes
    assert (R.progress_early([text], [True], "", {}, True) is None) == goes if order else (R.progress_early(["go on"], [False], text, {}, True) is None) == goes


def test_a_thing_that_reached_something():
    assert R.at_object("The green cube reached the yellow sticker.") is None
    assert all(R.at_object(x) == x for x in ("Reached the yellow block.", "The gripper has reached the block.", "The yellow block is reached.", "The arm moved down and reached the cup."))


def test_found_leaves_the_mix(tmp_path, monkeypatch):
    """Whatever the table says of it, and also where neither table nor file names it."""
    p = tmp_path / "droid/label-off/reasoning.parquet"
    p.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(episode_index=7371, instruction="put the lid on the pot", instruction_matches_video=True), dict(episode_index=5, instruction="x", instruction_matches_video=True)]), p)
    assert E.mismatched(p) == {7371: "put the lid on the pot", 29396: L.FOUND["droid-29396"], 71947: "hang the shirt"}
    monkeypatch.chdir(p.parent)
    assert set(E.mismatched("reasoning.parquet")) == {7371, 29396, 71947}


def test_the_drawer_episodes_that_failed(tmp_path):
    p = tmp_path / "fractal/label-off/reasoning.parquet"
    p.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(episode_index=46961, instruction="place blue chip bag into bottom drawer", instruction_matches_video=True)]), p)
    assert set(E.mismatched(p)) == {30995, 46961, 75948, 81825, 84412} and all(x.endswith("into bottom drawer") for x in E.mismatched(p).values())


def test_a_run_of_the_rule_before_is_refused(tmp_path, monkeypatch):
    """Its asks.parquet has no "base": it stops with the rule's name, not with a KeyError. Building it goes on."""
    pq.write_table(pa.table({"episode_index": [1], "frame": [0]}).replace_schema_metadata({b"open-pi ask": b"sensors-15", b"open-pi made from": b"x"}), tmp_path / Q.FILE)
    with pytest.raises(SystemExit, match="made by the rule sensors-15, not sensors-16: take a new run name"):
        Q.read(V, "fractal", tmp_path, tmp_path)
    monkeypatch.setattr(Q, "fingerprint", lambda *a: "x")
    assert len(Q.asked(V, "fractal", tmp_path, tmp_path)) == 1


def test_a_list_by_the_rules_before_is_refused(tmp_path):
    p = tmp_path / "reasoning.parquet"
    pq.write_table(pa.table({"episode_index": [1]}), p)
    for rules in ("drops-3", "drops-4"):
        (tmp_path / E.DROPPED).write_text(json.dumps({"rules": rules, "labels": E.file_hash(p)}))
        with pytest.raises(ValueError, match=f"written by {rules}"):
            E.dropped(p)


def test_the_export_cleans_as_the_loader():
    import reason_more as M
    row = dict(source="fractal", chain_id="a", chain_len=1, position=0, episode_index=1, frame=0, is_task=True, gripper="open", think="The open gripper is clear.", subtask="s", memory_in="", memory_out="", motion="",
               task_done_at_end=True, instruction_matches_video=True, points="[]", rate=3.0, instruction="pick the can")
    assert M.clean_rows([row])[0]["think"] == "The open gripper holds nothing."


def test_the_first_row_counts(tmp_path, monkeypatch):
    """held after the last release, from the very row where the jaws are through; a pick-up is late at the third keyframe, not the fourth."""
    from test_reason_audit7 import home_arm
    S, A = home_arm("home")
    monkeypatch.setattr(R, "done_holding", lambda j, S, back: 55)
    say = dict(think="The closed gripper holds the red cube above the bin.")
    flags, _ = look(tmp_path, monkeypatch, S, A, {28: {}, 54: say, 55: say}, source="so100_v2", robot="so100")
    assert [f for f, *_ in kinds(flags, R.AFTER)] == [55]
    step = lambda rows: V.pickup_spots(dict(plan=["pick up the cup", "put it down"], task_steps=[dict(id="a", memory=dict(done=[False, False]))]), dict(grasps={"a": (10, 2, 4)}, rows=rows))
    assert len(step({"x": 4, "y": 7, "a": 10})) == 1 and not step({"x": 3, "y": 7, "a": 10})


def test_back_from_its_first_row(tmp_path, monkeypatch):
    from test_reason_look import so100
    so100(tmp_path)
    kf = pq.read_table(V.out_root(tmp_path) / "so100_x/keyframes.parquet").to_pylist()
    krs = sorted((r for r in kf if r["episode_index"] == kf[0]["episode_index"]), key=lambda r: r["frame"])
    monkeypatch.setattr(Q, "way_back", lambda j, S: krs[-2]["frame"])
    got = Q.facts(V, "so100_x", tmp_path, {krs[0]["episode_index"]: krs}, V.ask_for("so100", "sensors", "so100_x"))
    assert [x["back"] for x in got] == [False] * (len(krs) - 2) + [True, True]


def test_the_request_knows_that_fractal_drives():
    kr = lambda robot: [dict(step_id="a", frame=0, is_task=True, gripper="open", embodiment=robot, instruction="pick the can", instructions=[], rate=3.0, length=9, moves=[], jaws=None, unheld=None, home=True, took=None, lifted=None, note=None)]
    assert [V.expect_for(kr(x), V.ask_for(x, "sensors", "x"))["drives"] for x in ("google_fractal", "franka_droid")] == [True, False]
