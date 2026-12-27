"""The fixes after the fourth audit of the reasoning labels (27 December): "empty", a release told while the jaws are shut, waits that move, and steps that a person read."""
import collections

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ends as E
import reason_more as M
import reason_sensors as R
import reason_v2 as V


def mem(event, *lines, plan=()):
    return "\n".join(["<memory>", event, "<plan>", *plan, "</plan>", *lines]) + "\n</memory>"


@pytest.mark.parametrize("a, b", (
    ("empty", ""), ("upright, empty", "upright"), ("open, empty", "open"), ("empty, on the table", "on the table"), ("empty on the table", "on the table"), ("on the table, now empty", "on the table"),
    ("open and empty", "open"), ("empty surface above", "surface above"), ("empty except for a bowl", ""), ("closed, empty top", "closed"), ("open, empty slots visible", "open, slots visible"),
    ("held, still empty", "held"), ("empty and dry", "dry"),
    ("empty where can was", None), ("now empty of grapes", None), ("nearly empty", None), ("emptying", None), ("on bottom shelf, gripper empty", None), ("in the empty gripper", None), ("half emptied", None)))
def test_state(a, b):
    assert E._no_empty_state(a) == (a if b is None else b)


@pytest.mark.parametrize("a, b", (
    ("The {bowl} is empty and within reach. Go on.", "The {bowl} is within reach. Go on."), ("The {black pot} is still empty. Carry the lid over it.", "Carry the lid over it."),
    ("The {cup} is still upright and empty. Drop it in.", "The {cup} is still upright. Drop it in."), ("Put it in the empty {white basket}.", "Put it in the {white basket}."),
    ("The cup sits next to an empty orange box.", "The cup sits next to an orange box."), ("The plate is to its right, empty.", "The plate is to its right."),
    ("The bowl is now empty to the left; reach for it.", "The bowl is now to the left; reach for it."),
    ("The open {gripper} is above the {box}, open and empty.", None), ("The fingers are empty and ready.", None), ("The {gripper} near the {cup} is empty.", None), ("The empty gripper is above the {cup}.", None),
    ("Empty the {cup} into the sink.", None), ("Tilt to empty the {bowl}.", None), ("The shelf is emptied.", None), ("Hold the empty {spoon}.", None)))
def test_text(a, b):
    assert E._no_empty_text(a) == (a if b is None else b)
    assert E._no_empty_text(E._no_empty_text(a)) == E._no_empty_text(a)


def test_rows():
    r = dict(source="droid", instruction="put the marker in the box", think="The {box} is empty.", motion="The open {gripper} is empty.", memory_in=mem("Reached it.", "box: empty", "cup: upright, empty"),
             memory_out=mem("The marker is held; the box is empty.", "marker: held", "box: open, empty"))
    n = collections.Counter()
    got, = E.clear_empty([r], n)
    assert got["memory_in"] == mem("Reached it.", "cup: upright") and got["memory_out"] == mem("The marker is held.", "marker: held", "box: open")
    assert got["think"] == r["think"] and got["motion"] == r["motion"] and n["rows with an empty taken out"] == 1 and "box: empty" in r["memory_in"]            # a think is never left without words
    assert E.clear_empty([got]) == [got]
    end = dict(r, memory_out="<memory>\nx.\n<plan>\n</plan>\nmarker: held\nbox: empty</memory>")
    assert E.clear_empty([end])[0]["memory_out"].endswith("marker: held\n</memory>")
    for ins in ("put the spoon in the box", "put the water bottle in the box"):
        assert E.clear_empty([dict(r, instruction=ins)])[0]["memory_out"] == got["memory_out"]
    for ins in ("empty the cup into the sink", "pour the water in the bowl", "scoop the rice"):
        assert E.clear_empty([dict(r, instruction=ins)]) == [dict(r, instruction=ins)]


def test_both_loaders(tmp_path):
    base = dict(episode_index=0, frame=0, is_task=True, instruction="put the marker in the box", think="The {marker} lies there.", subtask="reach for the marker", memory_in=mem("", "box: open, empty"),
                memory_out=mem("Lay still.", "box: open, empty"), motion="Goal: reach it. Move down.", gripper="open", rate=5.0, points="[]", chain_id="droid-0", chain_len=1, position=0, task_done_at_end=True)
    for name, x, want in (("v2", dict(base, source="droid"), "box: open\n"), ("bridge", base, "box: open, empty\n")):
        p = tmp_path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist([x]), p)
        got, = E.load_clean(p, ["episode_index", "frame", "is_task", "think", "memory_out"])
        assert want in got["memory_out"] and set(got) == {"episode_index", "frame", "is_task", "think", "memory_out"}
        assert want in M.clean_rows([x])[0]["memory_out"]


@pytest.mark.parametrize("x, n", (
    ("Released the red cup onto the tray.", "red cup"), ("The {red cup} is placed on the {tray}.", "red cup"), ("The closed gripper has released it.", ""), ("Dropped the cup in the box.", "cup"), ("Placed on the tray.", "tray"),
    ("The gripper opens to release the cup.", None), ("The cup is about to be placed.", None), ("The gripper is placed around the cup.", None), ("The cup is not released yet.", None), ("Carry the cup.", None),
    ("The cup is being released.", None), ("The cup is placed on the tray, still held.", None)))
def test_who_was_let_go(x, n):
    assert R.let_go_of(x, ["cup", "red cup", "tray"]) == n


def test_released_early():
    held, table = "cup: held above the tray", "cup: on the table"
    say = lambda think="", event="Went on.", was=held, now=held, slim=False, unsure=False, there=False, plan=((), ()), motion="", sub="go on": [c for c, _ in R.released_early(
        dict(think=think, subtask=sub, motion=motion, memory_in=mem("x.", was, "tray: on the table", plan=plan[0]), memory_out=mem(event, now, plan=plan[1])), slim, unsure, there, V.held_claims)]
    assert say("The cup is placed on the tray.") == ["think"] and say(event="Released the cup.") == ["memory_out"] and say("It was let go.") == ["think"]
    assert say("The spoon is released; the cup is held.", was=held + "\nspoon: in the tray") == []                                   # let go before
    assert say("The cup is placed on the tray.", was=table, now="cup: on the tray") == []                                             # nothing is in the gripper
    assert say("The cup is dropped.", slim=True) == [] and say("The cup is dropped.") == ["think"] and say("The cup is released.", slim=True) == ["think"]
    grips = "The closed {gripper} carries the {cup}. Goal: go on. Move up."                                                            # droid 41929: its own motion says so
    assert say("The cup is released.", was=table, now="cup: on the tray", motion=grips) == ["think"] == say("The cup is released.", unsure=True, motion=grips) and say("The cup is released.", unsure=True) == []
    assert say("The cup is released.", was=table, now="cup: on the tray", motion="The {cup} lies there. Goal: the {gripper} holds the {cup}. Move up.") == []
    assert say("The cup is placed on the tray.", sub="release the cup") == [] and say("The cup is released.", sub="release the cup") == ["think"]
    assert say("The cup is placed on the tray.", there=True) == [] and say("The cup is released.", there=True) == ["think"]
    assert say(now="cup: released on the tray") == ["memory state"] and say(was="cup: held, placed on the tray", now="cup: held, placed on the tray") == []
    open_, done = ("[ ] put the cup on the tray",), ("[x] put the cup on the tray",)
    assert say(plan=(open_, done)) == ["memory_out"] and say(plan=(done, done)) == [] and say(plan=(open_, done), there=True) == []
    assert say(plan=(("[ ] move the cup off the tray",), ("[x] move the cup off the tray",))) == []                                 # done while it is held
    assert say(plan=(("[ ] pick up the cup",), ("[x] pick up the cup",))) == [] and say(plan=(("[ ] put the lid on the cup",), ("[x] put the lid on the cup",))) == []


def test_shut_since():
    j = lambda o: R.Jaws(V, np.c_[np.zeros((len(o), 6)), o], np.array(o, float), (np.array(o) > .5).astype(float), 1.0, "franka_droid")
    o = [1.] * 10 + [.4] * 10 + [1.] * 5 + [.4] * 10
    at = lambda b, f, o=o: R.shut_since(j(o), b, f, 2.5)
    assert at(8, 14) and at(12, 16) and not at(8, 18) and not at(16, 22) and not at(16, 28) and at(27, 34)      # closed between; opens at once; open; let go and closed again; to the end
    assert not at(4, 8)


def test_waits():
    S = np.zeros((40, 7))
    S[:, 0] = np.r_[np.zeros(20), np.linspace(0, .3, 20)]
    assert R.waits(S, [(0, 8), (8, 16), (16, 24), (24, 32)]) == [16, 24] and R.waits(S, [(0, 16)]) == []
    S[:, 0] = np.linspace(0, .12, 40)                                       # 2.5 cm in each step, and it goes on
    assert R.waits(S, [(0, 8), (8, 16), (16, 24), (24, 32)]) == [0, 8, 16, 24] and R.waits(S, [(0, 8)]) == []
    for x, yes in (("wait in place", 1), ("stay near the beige cup", 1), ("hold still", 1), ("hold position clear of the box", 1), ("hold the can", 0), ("hold the lid open", 0), ("keep hold of the cup", 0), ("keep the cup steady", 0)):
        assert bool(R._WAITS.search(x)) == bool(yes), x


def store(tmp_path, robot="franka_droid"):
    """An arm that takes a cup at row 10, carries it 30 cm, lets go of it at row 34 and goes on."""
    d = tmp_path / "datasets/v2/droid"
    (d / "meta").mkdir(parents=True)
    (d / "data").mkdir()
    import json
    json.dump(dict(embodiment=robot, fps=15), open(d / "meta/info.json", "w"))
    return d


def check(tmp_path, monkeypatch, steps, source="droid"):
    """The flags of one episode of task steps {frame: (think, subtask, memory)}; the numbers come from here, not from a store."""
    d = store(tmp_path)
    pq.write_table(pa.Table.from_pylist([dict(episode=5, instructions=["put the cup on the tray"])]), d / "meta/episodes.parquet")
    n = 60
    S, A = np.zeros((n, 7)), np.zeros((n, 7))
    S[:, 0] = np.interp(np.arange(n), [0, 10, 14, 34, 40, 59], [.3, .3, .3, .6, .6, .9])
    S[:, 2] = np.interp(np.arange(n), [0, 10, 14, 30, 34, 40], [.1, .1, .3, .3, .1, .3])
    S[:, 6] = np.select([(np.arange(n) >= 10) & (np.arange(n) < 34)], [.4], 1.0)
    A[:, 6] = np.select([(np.arange(n) >= 9) & (np.arange(n) < 33)], [0.], 1.0)
    monkeypatch.setattr(V, "store", lambda *a: d)
    monkeypatch.setattr(R, "loaded", lambda *a, **k: iter([(5, dict(stats_key=None), 5.0, S, A, 1.0, {})]))
    rows, last = [], mem("")
    for f, (think, sub, memory) in steps.items():
        rows.append(dict(source=source, episode_index=5, frame=f, image_shard=0, image_offset=0, image_size=0, is_task=True, instruction="put the cup on the tray", subtask=sub, think=think, think_raw=think, memory_in=last, memory_out=memory,
                         motion="Goal: go on. Move right.", task_done_at_end=False, chain_id="droid-5", chain_len=1, position=0, points="[]", gripper="open", rate=5.0))
        last = memory
    p = tmp_path / "reasoning.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p)
    got = {}
    flags = R.check(V, source, tmp_path, p, collections.Counter(), got)
    return flags, got


def test_check_flags_a_release(tmp_path, monkeypatch):
    plan, done = ("[ ] put the cup on the tray", "[ ] go home"), ("[x] put the cup on the tray", "[ ] go home")
    held = "cup: held above the tray"
    steps = {0: ("The cup lies there.", "reach for the cup", mem("Lay still.", "cup: on the table", plan=plan)), 12: ("The cup is in the jaws.", "lift the cup", mem("Took the cup.", held, plan=plan)),
             20: ("Go on.", "carry the cup", mem("Placed the cup on the tray.", held, plan=done)), 26: ("Go on.", "carry the cup", mem("Went on.", held, plan=done)),
             38: ("The cup is placed on the tray.", "go home", mem("Released the cup.", "cup: on the tray", plan=done)), 50: ("Go on.", "wait in place", mem("Went home.", "cup: on the tray", plan=done))}
    flags, seen = check(tmp_path, monkeypatch, steps)
    got = [(x["frame"], x["column"], x["kind"], x["sentence"]) for x in flags if R.serious(x)]
    assert sorted(got) == [(20, "memory_out", R.RELEASED, "Placed the cup on the tray."), (20, "memory_out", R.RELEASED, "[x] put the cup on the tray"), (26, "memory_out", R.CARRIED, "[x] put the cup on the tray"),
                           (50, "subtask", R.WAITS, "wait in place")]
    drops = R.drop_list(flags, seen)["5"]
    assert set(drops) == {"20", "26", "50"} and drops["20"]["kind"] == R.RELEASED                 # one step of six: the others stay


def test_two_releases_take_the_episode():
    x = lambda f, kind: dict(episode=3, frame=f, column="think", kind=kind, jaws="held", sentence=f"S{f}.", task=True)
    steps = {3: {f: f"T{f}." for f in range(0, 80, 8)}}
    n = lambda *flags: len(R.drop_list(list(flags), steps)["3"])
    assert n(x(8, R.RELEASED)) == 1 and n(x(8, R.RELEASED), x(16, R.CARRIED)) == 2 and n(x(8, R.RELEASED), x(24, R.RELEASED)) == 10
    assert n(x(8, R.WAITS), x(16, R.WAITS), x(24, R.WAITS)) == 3 and n(x(8, R.BY_HAND), x(16, R.BY_HAND)) == 2


def test_read_by_a_person(tmp_path, monkeypatch):
    """Only where the labels still have the text that was read."""
    monkeypatch.setattr(R, "READ_WRONG", {"droid": {5: (12, 20, "[x] move the cup and spoon")}})
    one = lambda x: mem("Went on.", "cup: on the table", plan=(x, "[ ] go home"))
    steps = {0: ("Go.", "go on", one("[x] move the cup and spoon")), 12: ("Go.", "go on", one("[x] move the cup and spoon")), 20: ("Go.", "go on", one("[x] move the cup"))}
    flags, _ = check(tmp_path, monkeypatch, steps)
    assert [(x["frame"], x["kind"]) for x in flags if x["kind"] == R.BY_HAND] == [(12, R.BY_HAND)]


def test_request():
    for robot in ("so100", "yam_bimanual", "franka_droid", "google_fractal"):
        new, old = V.system_prompt(robot, V.ask_for(robot)), V.system_prompt(robot)
        assert V.EMPTY_RULE in new and V.MISHAP_RULE in new and V.EMPTY_RULE not in old and "upright, empty" in old and "upright, empty" not in new and "upright and empty" not in new
