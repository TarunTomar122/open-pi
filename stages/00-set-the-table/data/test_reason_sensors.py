"""reason_sensors.py: what the jaws do at a row, and which sentences go against it."""
import collections
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_sensors as R
import reason_v2 as V


def arm(o, cmd, pan=None):
    S = np.zeros((len(o), 7))
    S[:, 0], S[:, 6] = pan if pan is not None else 0, o
    return S, np.array(o, float), np.array(cmd, float)


def jaws(o, cmd, pan=None, widths=True):
    S, o, cmd = arm(o, cmd, pan)
    cs = R.stretches(S, o, cmd, "joint", widths)
    return [R.sure(cs, o, cmd, r) for r in range(len(o))]


PICK = ([0] * 4 + [.8] * 4 + [.3] * 6 + [.8] * 4 + [0] * 4, [0] * 4 + [.8] * 4 + [0] * 6 + [.8] * 4 + [0] * 4)


def test_pick_and_place():
    got = jaws(*PICK)
    assert got[1] == "empty" and got[5] == "open" and got[10] == "held" and got[15] == "open" and got[20] == "empty"
    assert got[4] is got[8] is None                                     # beside a change


def test_what_cannot_be_told():
    assert set(jaws([.02] * 6, [0] * 6)) == {"shut"}                    # shut all the time: a thin tool may be in them
    assert "held" not in jaws(*PICK, widths=False)                      # jaws that read only open or shut
    wide = jaws([.8] * 3 + [.6] * 6, [.8] * 3 + [.5] * 6)
    assert wide[6] is None                                              # the command says open, but something wide stops the jaws


@pytest.mark.parametrize("text,jaws,moved,open_s,want", [
    ("The {gripper} still holds the {cup}.", "empty", None, None, "held, jaws empty"),
    ("The closed {gripper} holds nothing.", "held", 40.0, None, "empty, jaws hold"),
    ("The open {gripper} has released the {cup}.", "held", 40.0, None, "shut, said open"),
    ("The {gripper} is closed around the {cup}.", "open", None, None, "open, said shut"),
    ("The {cup} is held in the closed {gripper} and lifted off the table.", "held", 3.0, None, "lifted too early"),
    ("Release the {cup} now.", "open", None, 2.0, "let go too late"),
    ("Let go and move clear of the cup.", "open", None, 2.0, "let go too late, cleaner's words"),
    ("The {cup} is held in the closed {gripper} and lifted off the table.", "held", 40.0, None, None),
    ("The {cup} is not lifted yet.", "held", 3.0, None, None),
    ("Open gripper, then move up.", "held", 40.0, None, None),           # an action
    ("Release done.", "open", None, 2.0, None),
    ("The closed {gripper} holds the drawer shut.", "empty", None, None, None),
    ("carrot: held by person", "empty", None, None, None),
    ("coffee cap: held inside the top drawer", "empty", None, None, None),
    ("Task complete: red cube grasped and placed.", "empty", None, None, None),
    ("Final pose held, task finished.", "empty", None, None, None),
    ("white object: held in the closed gripper", "empty", None, None, "held, jaws empty"),
    ("Close the {gripper} until the {cup} is held.", "open", None, None, None),
])
def test_sentences(text, jaws, moved, open_s, want):
    got = R.against(text, jaws, moved, open_s, "joint", V.held_claims)
    assert [k for k, _ in got] == ([want] if want else [])


def test_drop_list():
    """The task steps with a text of the serious kinds are listed; an episode with two such steps, or a quarter of its steps, is listed whole."""
    x = lambda kind, jaws, f, column="think", e=3: dict(episode=e, frame=f, column=column, kind=kind, jaws=jaws, sentence=f"S{f}.", task=True)
    flags = [x("shut, said open", "held", 16), x("shut, said open", "shut", 24), x("open, said shut", "open", 40), x("held, jaws open", "open", 48), x("lifted too early", "held", 8),
             x("held, jaws empty", "empty", 56), x("empty, jaws hold", "held", 64), x("empty, jaws hold", "held", 72, "motion"), x("let go too late, cleaner's words", "open", 80)]
    got = R.drop_list(flags)
    assert {f: v["kind"] for f, v in got["3"].items()} == {"8": "lifted too early", "16": "open, jaws hold", "24": "shut, said open", "40": "open, said shut", "56": "held, jaws empty",
                                                           "64": "empty, jaws hold", "72": "empty, jaws hold"}
    assert R.drop_list([dict(flags[7], task=False)]) == {}             # a motion step between two task steps
    many = [x("lifted too early", "held", 8, c) for c in ("think", "motion", "memory_out")]
    assert list(R.drop_list(many, {3: {8 * k: "T" for k in range(9)}})["3"]) == ["8"]                    # one frame, one hit
    assert list(got) == ["3"] and got["3"]["16"]["says"] == "S16."
    steps = lambda n: {3: {8 * k: f"T{k}" for k in range(n)}}
    one, two = flags[:1], [flags[0], flags[4]]
    assert list(R.drop_list(one, steps(5))["3"]) == ["16"] and list(R.drop_list(one, steps(4))["3"]) == ["0", "8", "16", "24"]           # 1 of 5, 1 of 4
    assert list(R.drop_list(two, steps(21))["3"]) == ["8", "16"] and len(R.drop_list([*two, flags[1]], steps(21))["3"]) == 21                   # long: a tenth
    assert [R.gone_whole(*x) for x in ((1, 21), (2, 21), (3, 21), (3, 30), (3, 31), (1, 4), (1, 5), (0, 0))] == [False, False, True, True, False, True, False, False]
    whole = R.drop_list(two, steps(20))["3"]
    assert len(whole) == 20 and whole["8"]["says"] == "S8." and whole["0"] == {"kind": "episode with other wrong steps", "says": "T0"}
    odd = [x(R.ODD, "", 0, "subtask"), x(R.ODD, "", 8)]                 # words, not sensors: only their own steps
    assert list(R.drop_list(odd, steps(4))["3"]) == ["0", "8"] and R.drop_list([dict(odd[0], task=False)]) == {}
    assert R.drop_list([x("held, jaws open", "left: open", 8)])


def test_a_wrong_memory_goes_until_it_is_gone(tmp_path, monkeypatch):
    """The sensors speak against "cup placed" at two steps; the later ones that still read it go too, and the first without it stays."""
    from test_reason_v2 import make_store
    from reason_ends import drop_steps
    make_store(tmp_path, n_eps=1, rows=200)
    wrong = "The gripper holds the cup."
    rows = [dict(episode_index=0, frame=8 * k, image_shard=0, image_offset=0, image_size=1, is_task=True, instruction="put the block 0 in the bowl", subtask="go on", think=f"Step {k}.",
                 memory_in="", memory_out=f"<memory>{'Start.' if k < 5 else wrong if k < 20 else 'Gone.'}<plan>[ ] a</plan>cup: there</memory>", motion="Go.") for k in range(24)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "r.parquet")
    seen = []
    def against(text, jaws, *a):
        if wrong in (text or "") and len(seen) < 2:
            seen.append(1)
            return [("held, jaws empty", wrong)]
        return []
    monkeypatch.setattr(R, "against", against)
    monkeypatch.setattr(R.Jaws, "at", lambda self, r, beside=True: "empty")
    steps = {}
    flags = R.check(V, "droid", tmp_path, tmp_path / "r.parquet", collections.Counter(), steps)
    got = R.drop_list(flags, steps)["0"]
    assert [int(f) // 8 for f in got] == list(range(5, 20)) and [x["kind"] for x in got.values()] == ["held, jaws empty"] * 2 + [R.CARRIED] * 13
    left = drop_steps(rows, {0: {int(f): x for f, x in got.items()}})
    assert [r["frame"] // 8 for r in left] == [*range(5), *range(20, 24)] and not any(wrong in r["memory_out"] + r["memory_in"] for r in left)


def test_a_whole_episode_goes():
    from reason_ends import drop_steps
    rows = [dict(episode_index=e, frame=8 * k, is_task=k % 2 == 0, think=f"T{e}{k}", subtask="放", memory_in="m", memory_out="n", motion="x") for e in (3, 4) for k in range(4)]
    listed = {3: {0: dict(kind="a", says="T30"), 16: dict(kind="a", says="T32")}}
    assert {r["episode_index"] for r in drop_steps(rows, listed)} == {4}
    assert len(drop_steps(rows, {3: {0: dict(kind="a", says="放")}})) == 6                 # found in another text of the step than its think


def so100(o, near):
    """Jaws of a SO-100 episode; near: the command in the opening's units."""
    S = np.zeros((len(o), 7))
    S[:, 6] = o
    wide = 0.5 / V.PROFILES["so100"]["open_at"]
    cmd = np.array(near, float) * wide
    return R.Jaws(V, S, np.array(o, float), cmd, wide, "so100"), cmd


THICK = ([0] * 4 + [.72] * 6 + [.5] * 8 + [.78] * 5 + [0] * 4, [0] * 4 + [.72] * 6 + [.34] * 8 + [.78] * 5 + [0] * 4)       # so100_v3 24386


def test_a_thick_object_is_held():
    """so100_v3 24386: the command (0.34) counts as open, and the jaws stand on a cube at 0.5."""
    import reason_ask as Q
    j, cmd = so100(*THICK)
    assert (cmd[10:18] >= 0.5).all() and j.at(13) == "held" and j.at(6) == j.at(20) == "open" and j.at(25) == "empty"
    hint = lambda r, x=(j, cmd): Q.jaw_hint(V, *x, r)
    assert hint(13) == "closed" + V.PART_WAY and hint(6) == "open" and V.grip_line(hint(6)).endswith(V.OPEN_NOTE) and hint(25) == "closed"
    assert V.OPEN_NOTE not in V.grip_line(hint(9)) and hint(9) == V.CLOSING                 # the row before the jaws close
    for shut in (.1, 0):                                                                    # off by a tenth everywhere, or only while open
        off = so100([shut] * 4 + [.7] * 6 + [.4] * 6 + [shut] * 5, [0] * 4 + [.6] * 6 + [.3] * 6 + [0] * 5)
        assert "held" not in map(off[0].at, range(21)) and hint(12, off) == hint(6, off) == V.PARTLY and hint(19, off) == "closed"
    hold = so100([.1] * 4 + [.7] * 6 + [.45] * 6 + [.7] * 4, [0] * 4 + [.6] * 6 + [0] * 6 + [.6] * 4)
    assert hold[0].at(12) == "held" and hold[0].at(2) != "held"
    pen = so100([1.0] * 9, [.97] * 9)
    assert pen[0].at(4) is None and hint(4, pen) == V.PARTLY                               # jaws that never move may have a tool fixed in them (16611)


def test_a_hold_is_not_the_offset():
    """The jaws hold a thing nearly as wide as they ever open, for most of the episode: that is no offset of the arm."""
    import reason_ask as Q
    j, cmd = so100([.5] * 3 + [.42] * 14, [.5] * 3 + [.3] * 14)
    assert {j.at(r) for r in range(5, 17)} == {"held"} and {Q.jaw_hint(V, j, cmd, r) for r in range(5, 17)} == {"closed" + V.PART_WAY}
    # held from the first row on, so the offset cannot be learned: never "open", which the request calls empty
    j, cmd = so100([.42] * 10 + [.6] * 5, [.3] * 10 + [.6] * 5)
    assert "open" not in {Q.jaw_hint(V, j, cmd, r) for r in range(9)} and Q.jaw_hint(V, j, cmd, 4) == V.PARTLY and Q.jaw_hint(V, j, cmd, 13) == "open"
    for after in ([.6] * 3, []):                                       # held for most of what comes before the first closing, or for all of it
        j, cmd = so100([.42] * 14 + after, [.3] * 14 + after)
        assert {Q.jaw_hint(V, j, cmd, r) for r in range(12)} == {V.PARTLY} and "open" not in map(j.at, range(14))
    o = np.array([.6] * 6 + [.35] * 6)
    assert R.offsets(o, o - 0.03, np.ones(12, bool)) == (pytest.approx(0.03), pytest.approx(0.03), True) and not R.offsets(o, o - 0.1, np.ones(12, bool))[2]


def test_jaws_that_trail_their_command():
    """While the jaws open they are narrower than the command: that says nothing about the arm's offset."""
    o, near = [.6] * 4 + [.8] * 6 + [.5] * 8 + [.78] * 5, [.6] * 4 + [.9] * 6 + [.34] * 8 + [.78] * 5
    j, _ = so100(o, near)
    assert {j.at(r) for r in range(11, 17)} == {"held"}
    want = np.repeat([.1, .7, .3, .7, .1], [6, 14, 14, 10, 6])          # a cube of 0.45 taken at row 20
    for lag in (0, .3, .5, .7):
        o = [want[0]]
        for x in want[1:]:
            o.append(max(o[-1] * lag + x * (1 - lag), .45 if 20 <= len(o) < 34 else 0))
        j, _ = so100(o, want)
        assert {j.at(r) for r in range(26, 32)} == {"held"}, lag


def test_upside_down():
    """An object stops jaws wider than their command. A set whose numbers fall as the jaws open shows it narrower."""
    right, wrong = so100(*THICK)[0], so100(*(1 - np.array(x) for x in THICK))[0]
    n = len(THICK[0])
    assert not R.upside_down("x", *right.gaps(), n) and R.upside_down("x", *wrong.gaps(), n) and not R.upside_down(min(R.SEEN), *wrong.gaps(), n)


def test_too_many():
    steps = {e: {0: "a", 8: "b"} for e in range(5)}
    whole = lambda k: {str(e): {"0": {}, "8": {}} for e in range(k)}
    assert R.too_many(whole(1), steps) is None and "2 of 5" in R.too_many(whole(2), steps) and R.too_many({str(e): {"0": {}} for e in range(5)}, steps) is None


def test_lifted_without_rising():
    """Fractal's jaws do not say whether they hold something, but a gripper that has not risen has lifted nothing."""
    S = np.zeros((12, 7))
    S[7:, 2] = 0.05
    c = dict(a=3, z=12)
    assert R.risen(S, c, 6) == 0 and R.risen(S, c, 8) == 0.05 and R.risen(S, dict(c, a=0), 6) is None and R.risen(S, None, 6) is None
    dip = np.zeros((12, 7))
    dip[:, 2] = [.1, .1, .1, .1, .08, .05, .05, .06, .115, .115, .115, .115]                             # told to close, and it still goes down
    assert R.risen(dip, c, 6) == 0 and R.risen(dip, c, 8) == pytest.approx(0.065)
    got = lambda x, rise, jaws="shut": [k for k, _ in R.against(x, jaws, None, None, "eef", V.held_claims, rise)]
    # droid 23273@32 and 56435@24: the jaws are still closing, so whether they hold something is not known, but the lift is wrong
    text = "The closed gripper holds the {glasses} lifted off the table."
    assert got(text, 0.003, "closing") == ["lifted too early"] and got(text, 0.05, "closing") == [] == got("The gripper holds the {glasses}.", 0.0, "closing")
    assert got("The held {can} is lifted off the counter.", 0.0) == ["lifted too early"] and got("The held {can} is lifted off the counter.", 0.05) == []
    assert got("The held {can} is carried left.", 0.0) == [] == got("The {can} is not lifted yet.", 0.0)      # it may slide
    for x in ("The {gripper} is raised above the bowl.", "The raised gripper is shut.", "white container: on a raised surface", "The closed gripper is lifted off the table."):
        assert got(x, 0.0) == [], x
    assert got("The gripper has lifted the {can}.", 0.0) == got("The gripper with the {can} is raised.", 0.0) == ["lifted too early"]


def test_yam_arms():
    n = 30
    S, A = np.zeros((n, 7)), np.zeros((n, 7))
    S[:, 6], A[:, 6] = [1] * 8 + [.4] * 12 + [1] * 10, [1] * 7 + [0] * 12 + [1] * 11
    arm = R.ArmJaws(V, S, A)
    assert arm.at(4) == "open" and arm.at(14) == "held" and arm.at(8) is None and arm.opened(14, 22) and not arm.opened(9, 18)
    got = lambda x, jaws, opened=False: [k for k, _ in R.against_arm(x, "left", jaws, opened, V.arm_claims)]
    assert got("The {left gripper} holds the {marker}.", "open") == ["held, jaws open"] and got("The {right gripper} holds the {marker}.", "open") == []
    assert got("The {left gripper} is open.", "held") == ["shut, said open"] and got("The {left gripper} is partly open.", "held") == [] == got("The {right gripper} is open.", "held")
    assert got("The {left gripper} released the {marker}.", "held") == ["released, not opened"] and got("The {left gripper} released the {marker}.", "held", True) == []
    assert got("The {left gripper} has not released the {marker}.", "held") == [] == got("The {left gripper} holds the {marker}.", None)


@pytest.mark.parametrize("listed", [True, False])
def test_gripper_list(tmp_path, monkeypatch, listed):
    """The jaws of psg777's sets are read as sources.py's list says, not as an old stats.json does, which still lists all 16."""
    from test_reason_motion import slow_store
    import reason_motion as M
    assert not M.gripper_low_open("so100_v3/psg777/redtape1")
    d = slow_store(tmp_path)
    jaws = lambda: np.concatenate([o for _, _, _, o, _, _ in R.episodes(V, "droid", tmp_path, {0: set()}, {0})])
    want = jaws()                                                       # as recorded: 1 is open
    json.dump(dict(gripper_state="none", keys={}, gripper_low_open=["droid/psg777/x"]), open(d / "meta/stats.json", "w"))
    eps = pq.read_table(d / "meta/episodes.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(e, stats_key="droid/psg777/x") for e in eps]), d / "meta/episodes.parquet")
    import sources
    if listed:
        monkeypatch.setattr(sources, "GRIPPER_LOW_OPEN_OWNERS", ("psg777",))
    assert np.ptp(want) > 0.5 and np.allclose(jaws(), 1 - want if listed else want, atol=1e-6)


def test_a_refused_list(tmp_path, monkeypatch, capsys):
    """The counts and the flags come first; the other sources get their list; a list by older rules does not stay in place."""
    import sys
    x = lambda s, e, f: dict(source=s, episode=e, frame=f, column="think", kind="shut, said open", jaws="shut", sentence="S.", task=True)
    def check(V, s, root, path, count, steps):
        steps.update({e: {0: "a", 8: "b"} for e in range(4)})
        return [x(s, e, 0) for e in range(3 if s == "bad" else 1)]
    monkeypatch.setattr(R, "check", check)
    for s in ("bad", "good"):
        (tmp_path / f"derived/reason-v2/{s}/label-off").mkdir(parents=True)
        (tmp_path / f"derived/reason-v2/{s}/label-off/dropped_steps.json").write_text('{"9": {}}')
        pq.write_table(pa.table(dict(episode_index=[0])), tmp_path / f"derived/reason-v2/{s}/label-off/reasoning.parquet")
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "--sources", "bad,good", "--out", str(tmp_path / "flags.json"), "--drops"])
    with pytest.raises(SystemExit, match="bad: 3 of 4 episodes"):
        R.main()
    at = lambda s, n="dropped_steps.json": tmp_path / f"derived/reason-v2/{s}/label-off" / n
    assert len(capsys.readouterr().out.strip().splitlines()) == 2 and len(json.loads((tmp_path / "flags.json").read_text())) == 4
    assert list(json.loads(at("bad").read_text())) == ["refused"] and list(json.loads(at("good").read_text())) == ["rules", "labels", "0"]
    with pytest.raises(SystemExit):                                     # refused again: the older list is still the one set aside
        R.main()
    assert json.loads(at("bad", "before-dropped_steps.json").read_text()) == {"9": {}}
    import reason_ends as E
    pq.write_table(pa.table(dict(episode_index=[0])), at("bad", "reasoning.parquet"))
    assert E.load_clean(at("bad", "reasoning.parquet"), ["episode_index"], drops=True) == [] and "none used" in capsys.readouterr().out
    with pytest.raises(ValueError, match="3 of 4 episodes"):
        E.dropped(at("bad", "reasoning.parquet"))
    import reason_more
    from types import SimpleNamespace
    (tmp_path / "derived/reason-v2-clean").mkdir()
    with pytest.raises(SystemExit, match="nothing exported.*bad: 3 of 4"):
        reason_more.cmd_export(SimpleNamespace(root=tmp_path))
    assert (tmp_path / "derived/reason-v2-clean").exists()              # the last export stays
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--allow-many"])
    R.main()
    assert len(E.dropped(at("bad", "reasoning.parquet"))) == 3 and not E.refused(at("bad", "reasoning.parquet"))
