"""The review of 27 December: a true recap is no early release, "empty" leaves whole sentences, a drop list by older rules is refused, run names, and the parts of reason_sensors.check that no test held."""
import ast
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_cloth as C
import reason_ends as E
import reason_modal as RM
import reason_more as M
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import args
from test_reason_audit3 import moved_store

N = 60


def mem(event, *states, plan=()):
    return "\n".join(["<memory>", event, "<plan>", *plan, "</plan>", *states, "</memory>"])


def look(tmp_path, monkeypatch, S, A, steps, source="droid", robot="franka_droid", rate=5.0):
    """(the flags of one episode of task steps {frame: columns}, its drop list), with the arm's numbers S and A."""
    d = tmp_path / "store"
    (d / "meta").mkdir(parents=True, exist_ok=True)
    (d / "meta/info.json").write_text(json.dumps(dict(embodiment=robot)))
    pq.write_table(pa.Table.from_pylist([dict(episode=5, instructions=["put the cup on the tray"])]), d / "meta/episodes.parquet")
    monkeypatch.setattr(V, "store", lambda *a: d)
    monkeypatch.setattr(R, "loaded", lambda *a, **k: iter([(5, dict(stats_key=None), rate, S, A, 1.0, {})]))
    rows, last = [], mem("")
    for f, x in steps.items():
        r = dict(source=source, episode_index=5, frame=f, image_shard=0, image_offset=0, image_size=0, is_task=True, instruction="put the cup on the tray", subtask="go on", think="Go on.", memory_in=last,
                 memory_out=mem("Went on."), motion="Goal: go on. Move right.", task_done_at_end=False, chain_id="droid-5", chain_len=1, position=0, points="[]", gripper="open", rate=rate)
        r.update(x)
        rows.append(dict(r, think_raw=r["think"]))
        last = r["memory_out"]
    p, got = tmp_path / "reasoning.parquet", {}
    pq.write_table(pa.Table.from_pylist(rows), p)
    flags = R.check(V, source, tmp_path, p, collections.Counter(), got)
    return flags, R.drop_list(flags, got).get("5", {})


def carried(o=.4, a=10, z=34, there=24):
    """An arm that takes something at row a, brings it 30 cm on by row `there`, and opens at row z."""
    S, A, k = np.zeros((N, 7)), np.zeros((N, 7)), np.arange(N)
    S[:, 0] = np.interp(k, [0, a, a + 4, there, 40, N - 1], [.3, .3, .3, .6, .6, .9])
    S[:, 2] = np.interp(k, [0, a, a + 4, there - 4, there, 40], [.1, .1, .3, .3, .1, .1])
    S[:, 6], A[:, 6] = np.where((k >= a) & (k < z), o, 1.0), np.where((k >= a - 1) & (k < z - 1), 0.0, 1.0)
    return S, A


def kinds(flags, *want):
    return sorted((x["frame"], x["column"], x["kind"]) for x in flags if x["kind"] in want)


# ---------- A recap is no release ----------
def test_a_recap_of_the_first_piece(tmp_path, monkeypatch):
    """The reviewer's episode: five steps, the second piece held, and two true thinks about the first one took all of them out."""
    S, A = carried(a=6, z=52, there=44)
    plan = ("[x] put the first piece of bread on the plate", "[ ] put the second piece of bread on the plate")
    bread = dict(memory_out=mem("Went on.", "bread: one on the plate, one held by the gripper", "plate: on the table", plan=plan))
    recap = dict(bread, think="The first piece of bread is placed on the plate. The second piece is held.")
    flags, drops = look(tmp_path, monkeypatch, S, A, {0: {}, 12: bread, 20: recap, 28: recap, 36: bread})
    assert not flags and not drops
    now = lambda think: look(tmp_path, monkeypatch, S, A, {0: {}, 12: dict(memory_out=mem("Took it.", "bread: held by the gripper")), 20: dict(think=think, memory_out=mem("Went on.", "bread: held by the gripper")), 36: {}})[0]
    assert kinds(now("The bread is placed on the plate."), R.RELEASED) == [(20, "think", R.RELEASED)] and not now("The first piece of bread is placed on the plate.")


HELD = "cup: held above the tray"


def early(think="", event="Went on.", was=HELD, now=HELD, plan=(), wrong=(), then=None):
    r = dict(think=think, subtask="go on", motion="", memory_in=mem("x.", was, "tray: on the table", plan=plan), memory_out=mem(event, now, plan=then or plan))
    return [c for c, _ in R.released_early(r, False, False, False, V.held_claims, wrong)]


@pytest.mark.parametrize("x, yes", (
    ("The cup is placed on the tray.", 1), ("It is placed on the tray.", 1), ("The closed gripper has released it.", 1), ("Released.", 1), ("The object was dropped.", 1), ("Released the handle.", 1),
    ("The held cup is placed down for the second fold.", 1), ("The cup is placed next to the tray.", 1),
    ("The first one was released in the box already.", 0), ("Placed the first toy; took the cup.", 0), ("Placed the toy, took the cup.", 0), ("Placed the toy and took the cup.", 0), ("The other cup is placed on the tray.", 0),
    ("The cup was released earlier.", 0), ("The spoon is placed on the tray.", 0), ("The lid is placed on the cup.", 0)))
def test_only_what_is_held_now(x, yes):
    assert (early(think=x), early(event=x)) == ((["think"], ["memory_out"]) if yes else ([], []))


def test_put_away_before():
    done, say = ("[x] put the cup on the tray", "[ ] move the cup to the sink"), "The cup is placed on the tray."
    assert early(think=say, plan=done) == [] == early(event=say, plan=done) and early(think=say, plan=("[ ] put the cup on the tray",)) == ["think"]
    assert early(think=say, plan=("[x] move the cup to the tray",)) == [] and early(think=say, plan=("[x] pick up the cup",)) == ["think"] == early(think=say, plan=("[x] put the lid on the cup",))
    assert early(think=say, plan=done, wrong=["[x] put the cup on the tray"]) == ["think"]                                                 # that tick was wrong itself
    assert early(think="It is placed.", plan=done) == [] and early(think=say, was="cup: one on the tray, one held", now="cup: one on the tray, one held") == []
    assert early(now="cup: one placed on the tray, one held") == [] and early(now="cup: placed on the tray") == ["memory state"]
    own = "second cup: held above the tray"
    assert early(event="Released the second cup.", was=own, now=own) == ["memory_out"]                                                     # its name in the memory


def test_a_wrong_tick_is_no_recap(tmp_path, monkeypatch):
    """The tick of step 20 is flagged; the think after it, which goes by that tick, too."""
    todo, done = ("[ ] put the cup on the tray", "[ ] go home"), ("[x] put the cup on the tray", "[ ] go home")
    S, A = carried(z=50, there=44)
    flags, _ = look(tmp_path, monkeypatch, S, A, {0: dict(memory_out=mem("Lay still.", "cup: on the table", plan=todo)), 14: dict(memory_out=mem("Took it.", HELD, plan=todo)), 20: dict(subtask="carry the cup", memory_out=mem("Went on.", HELD, plan=done)),
                                                  28: dict(subtask="carry the cup", think="The cup is placed on the tray.", memory_out=mem("Went on.", HELD, plan=done)),
                                                  54: dict(subtask="go home", memory_out=mem("Released the cup.", "cup: on the tray", plan=done))})
    assert kinds(flags, R.RELEASED) == [(20, "memory_out", R.RELEASED), (28, "think", R.RELEASED)]


# ---------- The rest of the check that no test held ----------
SAID = dict(think="The cup is placed on the tray.", memory_out=mem("Went on.", HELD), motion="The closed {gripper} holds the {cup}. Goal: go on.")


def test_placed_near_the_resting_place(tmp_path, monkeypatch):
    S, A = carried()
    flags, _ = look(tmp_path, monkeypatch, S, A, {0: {}, 14: dict(memory_out=mem("Took it.", HELD)), 18: SAID, 27: SAID})
    assert kinds(flags, R.RELEASED) == [(18, "think", R.RELEASED)]                                     # at 27 it stands where the jaws open next


@pytest.mark.parametrize("o, yes", ((.4, 1), (.03, 0)))
def test_jaws_that_never_open(tmp_path, monkeypatch, o, yes):
    S, A = carried(o, z=N + 1)
    flags, _ = look(tmp_path, monkeypatch, S, A, {0: {}, 14: dict(memory_out=mem("Took it.", HELD)), 22: SAID})
    assert len(kinds(flags, R.RELEASED)) == yes                                                        # shut on something thin, or on nothing: not sure


@pytest.mark.parametrize("source, robot, yes", (("droid", "franka_droid", 0), ("fractal", "google_fractal", 1)))
def test_jaws_as_good_as_shut(tmp_path, monkeypatch, source, robot, yes):
    """DROID's may have slipped off, so its own motion must say that they hold; Fractal's read as shut whatever they hold."""
    S, A = carried(.03)
    say = dict(SAID, think="The cup is released.")
    go = lambda x: kinds(look(tmp_path, monkeypatch, S, A, {0: {}, 14: dict(memory_out=mem("Took it.", HELD)), 18: x}, source, robot)[0], R.RELEASED)
    assert len(go(dict(say, motion="Goal: go on. Move right."))) == yes and len(go(say)) == 1


def test_shut_since_looks_back():
    """Jaws that open in the row before the step's keyframe have let go for that step: the picture shows it already."""
    o = np.array([1.] * 5 + [.4] * 14 + [1.] * 2 + [.4] * 19)
    j = R.Jaws(V, np.zeros((40, 7)), o, (o > .5).astype(float), 1.0, "franka_droid")
    assert [c["z"] for c in j.cs][0] == 19 and not R.shut_since(j, 20, 26, 2.5) and R.shut_since(j, 23, 30, 2.5)


def rests(o, robot="franka_droid", side=0, slots=7):
    """An arm at its starting pose until row 20, then 40 cm (or degrees) aside by row 32, where it shuts; its jaws at `o` with a command to shut up to row 10."""
    k = np.arange(N)
    S, A = np.zeros((N, slots)), np.zeros((N, slots))
    x = np.interp(k, [0, 20, 32], [0, 0, .4 if slots == 7 else 40.])
    for i in range(0, slots, 7):
        S[:, i + 6] = A[:, i + 6] = 1.0
    S[:, side] = x
    S[:, side + 6] = np.select([k < 10, k >= 32], [o, o], 1.0)
    A[:, side + 6] = np.select([k < 9, k >= 31], [0., 0.], 1.0)
    return S, A


@pytest.mark.parametrize("two", (False, True))
@pytest.mark.parametrize("o, text", ((.4, "The {}gripper is just above the cup."), (.03, "The cup is between the {}fingers.")))
def test_full_or_shut_jaws_at_the_start(tmp_path, monkeypatch, two, o, text):
    """full_until and shut_until reach the check, of one arm and of two: as long as the jaws may have it from the start, no step says it too early."""
    S, A = rests(o, slots=14 if two else 7)
    x = dict(think=text.format("left " if two else ""))
    flags, _ = look(tmp_path, monkeypatch, S, A, {0: {}, 8: x, 16: x, 40: {}}, *(("yam_x", "yam_bimanual") if two else ("droid", "franka_droid")))
    assert kinds(flags, R.EARLY) == [(16, "think", R.EARLY)]


def test_the_request_knows_full_jaws(tmp_path):
    d, n = moved_store(tmp_path)
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    for r in t:
        if r["episode"] == 0 and r["row"] < 10:
            r["state"], r["action"] = [*r["state"][:6], .4], [*r["action"][:6], 0.0]
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    V.cmd_chains(args(tmp_path, source="so100_x"))
    run = V.SourceRun(tmp_path, "so100_x", "s", None)
    assert not any(r["at_start"] for r in run.by_chain["so100_x-0"])                                  # test_request_says_it: with open jaws the same arm has the line


@pytest.mark.parametrize("source, robot, yes", (("droid", "franka_droid", 1), ("so100_x", "so100", 0)))
def test_only_hands_with_a_place_wait(tmp_path, monkeypatch, source, robot, yes):
    S, A = carried()
    S[:, :3] *= 1 if yes else 40                                                                       # joints in degrees: 5 cm is no measure there
    flags, _ = look(tmp_path, monkeypatch, S, A, {0: {}, 14: dict(subtask="wait in place"), 24: {}}, source, robot)
    assert len(kinds(flags, R.WAITS)) == yes


# a line of the memory of each episode of READ_WRONG, as the labels have it
READ = {42323: "[ ] move the pink and peach shirt to the top of the box", 70937: "[ ] pick up the yellow and orange rings", 43432: "[x] remove the duster and toy moose from the white basket", 69678: "[ ] wait in place",
        7000: "Staying near the upside-down cup.", 40389: "[ ] turn the knob on the right"}


def test_the_texts_a_person_read():
    assert set(R.READ_WRONG) == {"droid"} and set(R.READ_WRONG["droid"]) == set(READ)
    for e, (a, z, text) in R.READ_WRONG["droid"].items():
        assert text and text in READ[e] and a <= z, e


def test_nothing_in_another_part():
    says = lambda x: R.reached_early(x, {"": "aside"}, False) is not None
    assert says("The gripper has reached the cup and nothing blocks it.") and says("The gripper is just above the cup with nothing in the way.")
    for x in ("Nothing is between the open fingers.", "No object has been reached.", "Nothing has been reached.", "The gripper has reached nothing.", "The gripper is open, without anything between the fingers."):
        assert not says(x), x


# ---------- "Empty" ----------
@pytest.mark.parametrize("x, want", (
    ("The bowl is empty and the gripper is above it.", "The gripper is above the bowl."), ("The bowl is empty, and the cup is on the left.", "The cup is on the left."), ("The bowl is empty and sits on the table.", "The bowl sits on the table."),
    ("The box is empty and has room for the cup.", "The box has room for the cup."), ("The bowls are empty and need a wash.", "The bowls need a wash."), ("The box is empty and it sits on the mat.", "The box sits on the mat."),
    ("The {white bowl} is empty and aligned with the {cup}.", "The {white bowl} is aligned with the {cup}."), ("The box is empty but ready to take the cup.", "The box is ready to take the cup."),
    ("The bowl is still upright and empty.", "The bowl is still upright."), ("The stand is to the right, upright and empty.", "The stand is to the right, upright."), ("Put it in an empty orange box.", "Put it in an orange box."), ("Put it in an empty white box.", "Put it in a white box."),
    *((x, x) for x in ("Tilt the cup and empty.", "The bowl is empty and all yellow cubes are out.", "The box is no longer empty and is on the table.", "The sink is empty except for the mug."))))
def test_whole_sentences_without_empty(x, want):
    assert E._no_empty_text(x) == want == E._no_empty_text(want)


def test_states_without_empty():
    for x in ("no longer empty on the table", "not empty on the table"):
        assert E._no_empty_state(x) == x
    r = dict(instruction="put the cup away", memory_out=mem("Went on.", "left gripper: empty", "gripper: open, empty", "box: empty", "hand basin: empty", "metal arm: empty", "tray: empty, on the table"))
    assert E.clear_empty([r])[0]["memory_out"] == mem("Went on.", "left gripper: empty", "gripper: open, empty", "tray: on the table")


# ---------- The tick at the release ----------
@pytest.mark.parametrize("state, held", (("on the tray, between the open fingers", 0), ("in the open gripper", 0), ("on the tray, held between the gripper's open fingers", 0), ("on the tray, in the left open gripper", 0),
                                         ("on the tray, between the fingers", 1), ("in the closed gripper", 1), ("held above the open drawer", 1), ("held by the left gripper, over the tray", 1)))
def test_open_fingers_hold_nothing(state, held):
    step = lambda i, x, done: dict(id=f"e1f{i}", memory=dict(event="", done=[done], objects=[dict(name="cup", state=x)]))
    y = dict(plan=["put the cup on the tray"], objects=["cup", "tray"], task_steps=[step(0, "on the table", False), step(8, state, True)])
    assert len(V.tick_errors(y)) == held


# ---------- Drop lists ----------
@pytest.fixture
def labels(tmp_path):
    p = tmp_path / "derived/reason-v2/s/label-off/reasoning.parquet"
    p.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(episode_index=7, frame=8 * k, is_task=True, think=f"T{k}.", subtask="s", memory_in="", memory_out="", motion="") for k in range(4)]), p)
    return p, ["episode_index", "frame", "is_task", "think"], tmp_path


def test_a_list_by_older_rules(labels):
    p, cols, root = labels
    write = lambda **x: p.with_name(E.DROPPED).write_text(json.dumps(x))
    ok = {"labels": E.file_hash(p), "7": {"8": dict(kind="x", says="T1.")}}
    write(rules=E.DROP_RULES, **ok)
    assert [r["frame"] for r in E.load_clean(p, cols, drops=True)] == [0, 16, 24]
    for bad, why in ((ok, "older code"), (dict(ok, rules="drops-1"), "drops-1"), ({**ok, "7": {"8": dict(kind="x", says="Another text.")}, "rules": E.DROP_RULES}, "1 steps .* other texts now"),
                     (dict(ok, rules=E.DROP_RULES, labels="0" * 16), "other labels"), ({"7": ok["7"], "rules": E.DROP_RULES}, "other labels")):
        write(**bad)
        with pytest.raises(ValueError, match=f"{why}.*--drops.*mix cache"):
            E.load_clean(p, cols, drops=True)
        with pytest.raises(ValueError, match=why):
            M.cmd_export(type("A", (), dict(root=root)))
        assert len(E.load_clean(p, cols)) == 4                                                      # run v1 reads no list


def shape(path, leave=(), only=None) -> str:
    """A hash of a module's code (or of the functions and constants `only`), without its comments, docstrings and layout."""
    out, tree = [], ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in leave or isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in leave)]
    if only:
        tree.body = [n for n in tree.body if getattr(n, "name", None) in only or isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in only]
        assert len(tree.body) == len(only), only
    for n in ast.walk(tree):
        if isinstance(getattr(n, "body", None), list) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            n.body = n.body[1:]
    for n in ast.walk(tree):
        out.append(type(n).__name__ + "".join(repr(v) for _, v in ast.iter_fields(n) if isinstance(v, (str, int, float))))
    return hashlib.sha256("\n".join(out).encode()).hexdigest()[:12]


# what reason_sensors.check() uses of reason_v2
READS = ("held_claims", "arm_claims", "odd_words", "scaled", "aperture_text", "_HOLDS", "_NOT_HELD", "_SHUT", "_ODD")


def test_drop_rules_are_counted():
    """The code that makes the lists and the texts has changed since DROP_RULES was last looked at. Can another step be listed, or a text come out differently? Then one more in DROP_RULES;
    in any case the new hashes here."""
    assert (E.DROP_RULES, shape(R.__file__, ("main",)), shape(E.__file__, ("main", "DROP_RULES", "SWITCHES", "NO_REASONING")), shape(C.__file__), shape(V.__file__, only=READS)) == ("drops-7", "a1ef68e7994b", "62b47783c20c", "474a67ada9e6", "c028ec26219a")


# ---------- Names of runs ----------
def test_run_names():
    for x in ("sensors9/", "./sensors9", "sensors9/.", "a/../sensors9", "", "sensors9 ", "sensors9\n"):
        with pytest.raises(SystemExit, match="no run name"):
            Q.need_name(x)
    for x in ("sensors15", "sensors9", "Sensors6"):
        with pytest.raises(SystemExit, match="goes by the rule"):
            Q.need_name(x)
    for x in ("off", "d27-dr20", RM.LONG[1]):
        Q.need_name(x)


def test_the_next_run_is_by_this_rule():
    """A new RULE needs a new name in reason_modal.LONG and reason_more.NEW_RUNS, and the one before it in ASKED_BY."""
    assert RM.LONG == ("off", Q.RULE.replace("-", "")) and M.NEW_RUNS == (RM.LONG[1], *RM.OLD_RUNS) and set(RM.OLD_RUNS) == set(Q.ASKED_BY)
