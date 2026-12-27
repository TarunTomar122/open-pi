"""The read of the Fractal pilot d27-fr24, 27 December: at the thing too early, in its place too early, released while the jaws still open, and jaws that shut part of the way."""
import numpy as np
import pytest

import reason_ask as Q
import reason_ends as E
import reason_sensors as R
import reason_v2 as V
from test_reason_audit6 import N, kinds, look, mem
from test_reason_audit8 import FRACTAL, lowered


def jaws(S, A, robot="google_fractal"):
    return R.Jaws(V, S, S[:, 6], R.in_force(A), 1.0, robot)


@pytest.mark.parametrize("text, away, aside, bad", (
    ("The open gripper surrounds the can.", .11, .1, True), ("The open gripper surrounds the can.", .08, .07, False), ("The open gripper touches the bottle.", .3, .16, True), ("The open gripper touches the bottle.", .05, .04, False),
    ("The open gripper moves close without touching the bottle.", .3, .16, False), ("The open gripper is just above the can.", .1, .08, True), ("The open gripper is just above the bag.", .11, .07, False),
    ("The open gripper is above the can.", .17, .17, True), ("The open gripper is above the bag.", .21, .15, False), ("The open gripper is beside the bag.", .74, .14, True), ("The open gripper is beside the bag.", .37, .09, False),
    ("The gripper is beside the counter.", .7, .2, False), ("Move the fingers around it.", .37, .09, False)))
def test_limits_of_at_the_thing(text, away, aside, bad):
    """3365@8 to @16, 47144@8, 60992@8 and 59674@8, and the right ones beside them (85486@8, 63157@8, 59674@16)."""
    assert (R.at_it_early(text, away, aside) is not None) == bad


@pytest.mark.parametrize("text, state, bad", (
    ("The held can touches the counter.", False, True), ("The can now touches the bowl.", False, True), ("The can touches the open fingers.", False, False), ("The closed gripper holds the soda can on the counter.", False, True),
    ("The closed gripper holds the can in the air.", False, False), ("The closed gripper holds the can above the counter.", False, False), ("counter: holds the soda can", True, True), ("counter: holds the apple", True, False),
    ("gripper: holds the can", True, False), ("can: on the counter, gripper closed", True, True), ("can: held near the counter", True, False)))
def test_on_the_counter(text, state, bad):
    assert (R.placed_early(text, ["soda can" if "soda" in text else "can"], state) is not None) == bad


def test_still_going_down(tmp_path, monkeypatch):
    """Down to where the jaws are open, not to where they begin to open: 8 cm of it (3365@52) is too early, 5 (70804@40) is not."""
    on = dict(memory_out=mem("Went on.", "can: held near the counter", "counter: holds the can"))
    for up, bad in ((.08, True), (.05, False)):
        S, A = lowered()
        S[:, 2] = np.interp(np.arange(N), [16, 19, 38, 43], [.5, .5 + up, .5 + up, .5])
        assert bool(kinds(look(tmp_path, monkeypatch, S, A, {36: on}, **FRACTAL)[0], R.PLACED)) == bad


@pytest.mark.parametrize("text, bad", (("The open gripper has released the can.", True), ("The gripper no longer holds the can.", True), ("The release is complete.", True), ("Released the can.", True), ("The gripper is opening to let go of the can.", False),
                                       ("The can is being released.", False), ("Let go of the can.", False), ("Move the gripper clear.", False), ("Wait until the release is complete.", False)))
def test_freed_early(text, bad):
    assert (R.freed_early(text) is not None) == bad


def test_released_while_they_open(tmp_path, monkeypatch):
    """2550@24, jaws at 0.64, and 81729@20, at 0.88. From 0.9 on it is let go; the jaws of the others are as before."""
    S, A = lowered()                                                                    # let go at row 40, a third more open every row
    S[:, 6] = np.interp(np.arange(N), [12, 16, 41, 45], [1, 0, 0, 1])
    steps = {f: dict(think="The open gripper has released the can.") for f in (42, 44, 46)}
    flags, drops = look(tmp_path, monkeypatch, S, A, steps, **FRACTAL)
    assert [f for f, *_ in kinds(flags, R.OPENS)] == [42, 44] == sorted(map(int, drops))                      # and no other step
    said = {f: dict(memory_out=mem("The gripper no longer holds the can.")) for f in (44, 47, 52)}
    assert list(look(tmp_path, monkeypatch, S, A, said, **FRACTAL)[1]) == ["44"]                               # true a moment later, so the memories after it stay
    assert not kinds(look(tmp_path, monkeypatch, S, A, steps)[0], R.OPENS)                                     # droid
    j = jaws(S, A)
    assert [r for r in range(N) if j.opens(r)] == [41, 42, 43, 44] and not any(jaws(S, A, "franka_droid").opens(r) for r in range(N))
    S[43:, 6] = .7
    assert not any(jaws(S, A).opens(r) for r in range(N))                                                      # they stay so: nothing tells when it is free


def part(low=.57, rows=2):
    """Jaws told to close for `rows` rows, that turn at `low` (85486)."""
    S, A = np.zeros((N, 7)), np.zeros((N, 7))
    S[:, 6], A[:, 6] = 1.0, 1.0
    A[13:13 + rows, 6] = 0.0
    S[14:14 + rows + 3, 6] = np.r_[.9, np.linspace(.8, low, rows), .7, .8]
    return S, A


def test_partly_closed(tmp_path, monkeypatch):
    S, A = part()
    j = jaws(S, A)
    at = [r for r in range(N) if j.partly(r, 3.0)]
    assert at and at == list(range(at[0], at[-1] + 1)) and min(S[at, 6]) == .57
    say = lambda x: kinds(look(tmp_path, monkeypatch, S, A, {at[1]: dict(think=x)}, **FRACTAL)[0], R.CLOSES)
    assert say("The closed gripper holds the bag briefly.") and not say("The partly closed gripper opens again beside the bag.")
    for S, A in (part(low=.3), part(rows=12)):                                         # nearly shut, and a hold of something thick
        assert not any(jaws(S, A).partly(r, 3.0) for r in range(N))


def test_the_hints(monkeypatch, tmp_path):
    """What the request says of these jaws. The hint stays "open" once they are."""
    import json
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps(dict(embodiment="google_fractal")))
    monkeypatch.setattr(V, "store", lambda *a: tmp_path)

    def hints(S, A, frames):
        monkeypatch.setattr(R, "loaded", lambda *a, **k: iter([(5, {}, 3.0, S, A, 1.0, {})]))
        krs = [dict(frame=f, step_id=f"s{f}", is_task=True, shard=0, length=N, gripper=V.gripper_text(S, A, f, 3.0, False)) for f in frames]
        return [x["gripper"] for x in Q.facts(V, "fractal", tmp_path, {5: krs}, {})]
    S, A = lowered()
    S[:, 6] = np.interp(np.arange(N), [12, 16, 41, 45], [1, 0, 0, 1])
    assert hints(S, A, (4, 30, 41, 44, 46)) == ["open", "closed", V.OPENING, Q.MOVING_OPEN, "open"]
    S, A = part()
    assert hints(S, A, (4, 16, 24)) == ["open", Q.IN_PART, "open"] and not V.holds_nothing(Q.IN_PART)


@pytest.mark.parametrize("text, event, out", (
    ("The open gripper has released the can.", False, "The open gripper has let go of the can."), ("Released the green can near the sponge.", True, "Let go of the green can near the sponge."), ("Released bag in the bowl.", True, "Let go of bag in the bowl."),
    ("The can rests there; the open gripper no longer touches it.", False, "The can rests there; the open gripper no longer holds it."), ("The can is released.", False, "The can is released."), ("Released into the bowl.", True, "Released into the bowl."),
    ("The gripper releases the can.", False, "The gripper releases the can.")))
def test_released_is_let_go(text, event, out):
    assert E.not_clear(text, event) == out == E.not_clear(out, event)


def test_the_rule_tells_it():
    for x in ("still being let go", "or touches it", "no longer touches", "off to the side"):
        assert x in V.DRIVES_RULE
