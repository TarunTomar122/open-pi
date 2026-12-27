"""The last chance of DROID's reasoning (27 December): jaws that are told as shut or holding while they still close, progress before the arm has moved, and the switch that brings DROID back."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_ends as E
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import args, reply_for, words
from test_reason_v2 import make_store

HERE = Path(__file__).resolve().parent
# the measured opening and the command in force around the keyframe (its row is `r`), as the store has them
STILL = dict(
    d33870=([1.0, 1.0, 1.0, 1.0, .91, .69, .48, .26, .15, .15, .15], [1.0, 1.0, 1.0, 1.0, .66, .46, .24, .04, .04, .04, .04], 3, R.STILL_OPEN),
    d17598=([1.0, .97, .86, .64, .44, .23, .09, .09, .09, .09, .09], [1.0, .83, .61, .39, .19, .01, .02, .02, .02, .02, .02], 3, R.HALF_WAY),
    d58912=([1.0, .92, .67, .44, .42, .43, .40, .40, .44, .43, .36, .18, .12, .12], [.98, .67, .53, .39, .45, .42, .38, .43, .45, .36, .22, .05, .05, .05], 3, R.HALF_WAY))
# jaws that stand still around something thick, and close further only when it is gone: they hold it
HOLD = dict(
    d49821=([1.0, .6, .26, .25, .22, .25, .26, .25, .12, 0, 0], [1.0, .4, .27, .23, .25, .25, .27, .15, .01, 0, 0], 5),
    d49969=([1.0, .6, .39, .39, .39, .39, .39, .40, .40, .41, .41, .41, .38, .1, .1], [1.0, .4, .39, .39, .39, .39, .40, .41, .41, .42, .41, .42, .14, .1, .1], 5))


def jaws(o, near, robot="franka_droid"):
    o = np.array(o)
    return R.Jaws(V, np.zeros((len(o), 7)), o, np.array(near), 1.0, robot)


@pytest.mark.parametrize("name", STILL)
def test_jaws_that_still_close(name):
    o, near, r, want = STILL[name]
    j = jaws(o, near)
    assert j.at(r) is None and j.closes(r, 5.0) == want                                       # at() says nothing there, so these texts were never read
    assert jaws(o, near, "google_fractal").closes(r, 5.0) in (want, None) and jaws(o, near, "franka_fmb").closes(r, 5.0) is None
    assert j.closes(0, 5.0) is None and j.closes(len(o) - 1, 5.0) is None


@pytest.mark.parametrize("name", HOLD)
def test_jaws_that_hold_something_thick(name):
    o, near, r = HOLD[name]
    assert jaws(o, near).closes(r, 5.0) is None


@pytest.mark.parametrize("text, half, still_open", (
    ("shaving stick: between closed fingers", False, True), ("Closed gripper around the shaving stick.", False, True), ("Grasped the cable on the pillow.", True, True),
    ("The closed {gripper} holds the {pen}. Goal: secure grasp. Move down.", True, True), ("The {gripper} is around the {pen}. Goal: the closed {gripper} holds it.", False, False),
    ("The cable is being grasped.", False, False), ("The fingers are closing on the {cup}.", False, False), ("The open {gripper} is around the {cup}.", False, False),
    ("Close the {gripper} until it holds the {cup}.", False, False)))
def test_held_early(text, half, still_open):
    assert [bool(R.held_early(text, w, V.held_claims)) for w in (R.HALF_WAY, R.STILL_OPEN)] == [half, still_open]


@pytest.mark.parametrize("plan, done, event, states, want", (
    (["open the top cabinet"], [True], "The cabinet is shut.", {}, "[x] open the top cabinet"),
    (["put the cup in the sink"], [False], "Opened the cabinet door.", {}, "Opened the cabinet door."),
    (["open the drawer"], [False], "", {"drawer": "open, on the right"}, "drawer: open, on the right"),
    (["open the drawer"], [False], "", {"drawer": "partly open", "blue drawer": "open"}, None), (["open the drawer"], [False], "", {"drawer": "open slightly"}, None),
    (["close the drawer"], [False], "A closed drawer sits on the left.", {"drawer": "closed"}, None),                                  # the video may open it first
    (["stack the cups"], [False], "Stacked coffee cups are to the left.", {}, None), (["wipe the pot"], [False], "Moved the gripper toward the pot.", {}, None),
    (["put the cup in the sink"], [False], "Placed on the counter are two cups.", {}, None), (["put the cup in the sink"], [], None, {}, None)))
def test_progress_early(plan, done, event, states, want):
    assert R.progress_early(plan, done, event, states) == want


def test_not_begun():
    S = np.zeros((10, 7))
    S[:, 3], S[:, 6] = [np.pi - .01, -np.pi + .01] * 5, 1.0                                      # an angle that goes round is no turn
    assert not R.not_begun([S], 0, "eef")                                                        # it never does anything: a press may move it less
    for k, by in ((0, .05), (4, .3), (6, -.5)):
        x = S.copy()
        x[5:, k] += by
        assert [R.not_begun([x], r, "eef") for r in (0, 4, 5)] == [True, True, False], k
    y = np.zeros((10, 7))
    y[6:, 1] = 8.0
    assert [R.not_begun([y], r, "joint") for r in (5, 6)] == [True, False] and not R.not_begun([y, y + np.arange(10)[:, None] * 9], 1, "joint")


@pytest.fixture
def store(tmp_path):
    """DROID chains whose first arm rests until row 9, its jaws closing slowly over the rows 14 ... 20."""
    d = make_store(tmp_path)
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    for r in t:
        k = r["row"]
        s = list(r["state"])
        if k < 9:
            s[:6] = t[0]["state"][:6]
        s[6] = 1.0 if k < 15 else max(.1, 1 - .15 * (k - 14))
        a = list(r["action"])
        a[6] = 1.0 if k < 14 else max(0.0, .45 - .1 * (k - 14))
        r["state"], r["action"] = s, a
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    V.cmd_chains(args(tmp_path))
    return tmp_path


def test_request_and_reply(store):
    """The hint no longer says "closed" or "stopped part-way" of jaws that still move; a reply that has them hold something, or something done in the first frame, goes back."""
    run = V.SourceRun(store, "droid", "s", None)
    rows, e = {r["frame"]: r for r in run.by_chain["droid-0"]}, run.expects["droid-0"]
    at = next(f for f, r in rows.items() if r["jaws"] == R.HALF_WAY and r["is_task"])
    assert rows[at]["gripper"] == V.SHUTTING and V.SHUTTING in words(V.build_messages("droid-0", run.by_chain["droid-0"], run.frames, run.system, run.wrist))
    assert rows[0]["home"] and not rows[at]["home"] and e["home"][0] == rows[0]["step_id"] and rows[at]["step_id"] not in e["home"]
    good, say = reply_for(e), lambda y: [x for x in V.check(copy.deepcopy(y), e)[1]]
    here = next(s for s in good["task_steps"] if s["id"] == rows[at]["step_id"])
    base = say(good)
    here["memory"]["event"] = "Grasped the block."
    new = [x for x in say(good) if x not in base]
    assert len(new) == 1 and "still on its way shut" in new[0] and V.JAWS in new[0]                 # sent back once, the chain stays
    here["memory"]["event"] = ""
    first = good["task_steps"][0]
    first["memory"]["done"] = [True] * len(good["plan"])
    new = [x for x in say(good) if x not in base]
    assert any("has not moved yet" in x and V.JAWS not in x for x in new)                          # no soft fault: the chain fails if it stays


def flagged(store, texts):
    """check() of labels made of {frame: columns} over an empty base."""
    run = V.SourceRun(store, "droid", "s", None)
    keep = [r for r in run.by_chain["droid-0"]]
    base = dict(instruction="put the block in the bowl", think="The {block} lies there.", subtask="reach for the block", memory_in="", memory_out="<memory>\n<plan>\n[ ] open the box\n[ ] put the block in it\n</plan>\nbox: closed\n</memory>",
                motion="Goal: reach it. Move down.", chain_id="droid-0", points="[]", task_done_at_end=True, chain_len=1, position=0, source="droid")
    p = store / "derived/reason-v2/droid/label-s/reasoning.parquet"
    pq.write_table(pa.Table.from_pylist([dict(base, episode_index=0, think_raw=base["think"], **{k: r[k] for k in ("frame", "is_task", "gripper", "rate", "image_offset", "image_size")},
                                              image_shard=r["shard"], **texts.get(r["frame"], {})) for r in keep]), p)
    steps = {}
    fl = R.check(V, "droid", store, p, __import__("collections").Counter(), steps)
    return keep, fl, R.drop_list(fl, steps), steps


def test_two_such_steps_leave_the_others():
    x = [dict(episode=1, frame=f, column="think", kind=R.CLOSES, sentence="s", jaws=R.HALF_WAY, task=True) for f in (8, 16)]
    assert set(R.drop_list(x, {1: {f: "t" for f in (0, 8, 16, 24)}})["1"]) == {"8", "16"}


def test_drop_list(store):
    keep, fl, drops, steps = flagged(store, {})
    assert not [x for x in fl if x["kind"] in (R.CLOSES, R.UNDONE)] and not drops
    at = next(r["frame"] for r in keep if r["jaws"] == R.HALF_WAY and r["is_task"])
    _, fl, drops, _ = flagged(store, {at: dict(memory_out="<memory>\nGrasped the block.\n<plan>\n[ ] open the box\n[ ] put the block in it\n</plan>\nbox: closed\n</memory>")})
    assert {x["kind"] for x in fl} == {R.CLOSES} and drops == {"0": {str(at): {"kind": R.CLOSES, "says": "Grasped the block."}}}      # that step alone: a moment later it is true
    tick = "<memory>\n<plan>\n[x] open the box\n[ ] put the block in it\n</plan>\nbox: closed\n</memory>"
    _, fl, drops, steps = flagged(store, {0: dict(memory_out=tick)})
    assert [x["kind"] for x in fl if x["task"]] == [R.UNDONE] and len(drops["0"]) == len(steps[0]) and drops["0"]["0"]["kind"] == R.UNDONE    # one is enough: every later step reads it
    _, fl, drops, _ = flagged(store, {max(steps[0]): dict(memory_out=tick)})
    assert not fl and not drops


@pytest.mark.parametrize("droid, yam, v3, fr", ((None, None, None, None), ("0", "1", None, "1"), ("1", "0", "1", "0"), ("1", "1", "1", "1"), ("pick", None, "0", None)))
def test_the_switches(droid, yam, v3, fr):
    """OPI_V2_DROID_REASONING=1, OPI_V2_YAM_REASONING=1 OPI_V2_SO100_V3_REASONING=1 and OPI_V2_FRACTAL_REASONING=1 bring a source back in every part at once; unset or 0 it is out."""
    code = ("import sys, json; sys.path[:0] = [%r, %r]\nimport reason_ends as E, reason_more as M, reason_modal as RM, v2_frames as F\n"
            "print(json.dumps([sorted(E.NO_REASONING), sorted(M.TARGET_ROWS), RM.SOURCES, RM.NO_REASONING, RM.NEW_ONLY, F.REASON_MIX, F.REASON_ROBOT, sorted(F.reason_weights(['droid', 'fractal', 'yam_abc']))]))"
            % (str(HERE), str(HERE.parents[1] / "06-v2-data")))
    given = {k: v for k, v in zip(E.SWITCHES.values(), (droid, yam, v3, fr)) if v}
    env = {k: v for k, v in os.environ.items() if k not in E.SWITCHES.values()} | given
    no, planned, src, out, new, mix, robot, weighs = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.splitlines()[-1])
    on = {s for s, x in (("droid", droid), ("yam_abc", yam), ("so100_v3", v3), ("fractal", fr)) if x in ("1", "pick")}
    assert set(no) == set(out.split(",")) == {"droid", "yam_abc", "yam_molmoact", "so100_v3", "fractal"} - on
    assert set(src.split(",")) == set(planned) == {"so100_v1", "so100_v2"} | on and set(new.split(",")) == {"so100_v2"} | on & {"droid"}
    assert abs(sum(mix.values()) - 1) < 1e-9 and set(mix) == set(robot) and set(weighs) == on - {"so100_v3"} == set(mix) & {"fractal", "droid", "yam_abc"}
    assert abs(mix["fmb"] / mix["so100_v1"] - .038 / .031) < 1e-9 and ("fractal" not in on or abs(mix["bridge"] / mix["fractal"] - .27 / .154) < 1e-9) and (len(on) < 4 or abs(mix["droid"] - .192) < 1e-9)          # the ratios stay
    all_ = .567 + .192 * ("droid" in on) + .153 * ("yam_abc" in on) + .088 * ("so100_v3" in on)
    assert abs(mix["bridge"] - .27 / all_) < 1e-9                              # with or without Fractal


def test_a_switch_takes_no_other_word():
    for s, name in E.SWITCHES.items():
        assert [E.switched_on(s, {name: x}) for x in ("", "0", "off", "1", "ON")] == [False] * 3 + [True] * 2 and not E.switched_on(s, {})
        with pytest.raises(ValueError, match="use 1(, pick)? or 0"):
            E.switched_on(s, {name: "yes"})
    droid, yam, *_ = E.SWITCHES.values()
    assert E.switched_on("droid", {droid: "Pick"}) and E.pick_only("droid", {droid: "Pick"}) and not any(E.pick_only("droid", {droid: x}) for x in ("", "0", "1"))
    with pytest.raises(ValueError, match="use 1 or 0"):
        E.switched_on("yam_abc", {yam: "pick"})


def test_40389_goes_whole():
    a, z, text = R.READ_WRONG["droid"][40389]
    assert a == 0 and z > 10_000 and text == "turn the knob on the right"                         # its only plan step: every memory has it
