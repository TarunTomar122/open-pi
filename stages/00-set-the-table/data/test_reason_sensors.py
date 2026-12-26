"""reason_sensors.py: what the jaws do at a row, and which sentences go against it."""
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
    ("Close the {gripper} until the {cup} is held.", "open", None, None, None),
])
def test_sentences(text, jaws, moved, open_s, want):
    got = R.against(text, jaws, moved, open_s, "joint", V.held_claims)
    assert [k for k, _ in got] == ([want] if want else [])


def test_drop_list():
    """Only the thinks of the four serious kinds are listed: "open" on shut jaws counts where they hold something."""
    x = lambda kind, jaws, f, column="think": dict(episode=3, frame=f, column=column, kind=kind, jaws=jaws, sentence=f"S{f}.")
    got = R.drop_list([x("shut, said open", "held", 16), x("shut, said open", "shut", 24), x("shut, said open", "empty", 32), x("open, said shut", "open", 40), x("held, jaws open", "open", 48),
                       x("lifted too early", "held", 8), x("held, jaws empty", "empty", 56), x("empty, jaws hold", "held", 64), x("empty, jaws hold", "held", 72, "motion"),
                       x("let go too late, cleaner's words", "open", 80)])
    assert {f: v["kind"] for f, v in got["3"].items()} == {"8": "lifted too early", "16": "open, jaws hold", "56": "held, jaws empty", "64": "empty, jaws hold"}
    assert list(got) == ["3"] and got["3"]["16"]["says"] == "S16."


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
