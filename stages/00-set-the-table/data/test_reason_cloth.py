"""reason_cloth.py: which tasks are about cloth, the two fields that hold the plan back, and that label, build and the drop list use them."""
import copy
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_cloth as C
import reason_ends as E
import reason_sensors as R
import reason_v2 as V
import test_reason_ask
from test_reason_v2 import args, fake_reply, make_store


def test_tasks():
    for x in ("fold and stack the skirts", "Place the T-shirt on the hanger", "remove the trousers from the hanger", "fold the clothes", "zip up the jacket", "clip the socks to the hanger",
              "fold the kitchen towel", "put the pillow into the pillowcase", "hang it on the clothesline", "place the bra in the laundry bag and zip it closed", "fold the polo", "fold the tablecloth"):
        assert C.task(x), x
    for x in ("pack the container", "place and organize the paper towels onto the shelf", "fold the cardboard box", "wrap the cables", "place the top block", "change the plates", "stack the hats",
              "hang the mug on the rack", "fold the glasses", "", None):
        assert not C.task(x), x
    assert C.one("place the green t-shirt on the hanger") and C.one("fold the shorts") and not C.one("fold and stack the skirts") and not C.one("fold the clothes")


@pytest.mark.parametrize("step, want", [
    ("place the shirt on the hanger", "on the hanger"), ("hang the shirt", "on the hanger"), ("insert the hanger into the shirt", "on the hanger"), ("clip the socks to the hanger", "on the hanger"),
    ("fold the shorts", "folded"), ("fold again", "folded"), ("smooth and fold the shorts", "folded"), ("fold the pants in half", "folded once"), ("fold the pants in half again", "folded"),
    ("flatten the skirt", "flat"), ("remove the skirt from the hanger", "off the hanger"), ("hang the hanger with the t-shirt on the clothesline", "on the line"),
    # nothing the states can say
    ("fold the sleeves in", None), ("grasp the shirt on the hanger", None), ("place the hanger at the clothesline", None), ("grab the shorts from the pile", None), ("place the shirt in the bin", None),
])
def test_goals(step, want):
    assert C.goal(step) == want


HANG, LINE, FOLD = "place the shirt on the hanger", "place the hanger at the clothesline", "fold the shorts"


def reply(steps, plan):
    """steps: (cloth_state, goal_visible, done, think, subtask) of each task step, the last two as wanted."""
    return dict(plan=list(plan), task_steps=[dict(id=f"e1f{8 * k:02d}", cloth_state=c, goal_visible=g, think=(more or ["Go on."])[0], subtask=more[1] if len(more) > 1 else plan[0],
                                                  memory=dict(event="Moved.", done=list(d), objects=[])) for k, (c, g, d, *more) in enumerate(steps)])


def got(steps, plan=(HANG,), one=True, **k):
    return [x.split(": ")[0] for x in C.errors(reply(steps, plan), dict(cloth=dict(one=one), **k))]


def test_a_done_step_needs_the_state():
    assert got([("mounting_hanger", False, [False]), ("on_hanger", True, [True])]) == []
    assert got([("mounting_hanger", False, [True])]) == ["e1f00 memory done"] and got([("on_hanger", False, [True])]) == ["e1f00 memory done"]
    assert got([("mounting_hanger", True, [True])]) == ["e1f00 memory done"]
    assert got([("on_hanger", True, [False]), ("mounting_hanger", False, [True])]) == ["e1f08 memory done"]            # it was there, but it is not now
    assert got([("folding", True, [True])], (FOLD,)) == got([("folded_once", True, [True])], (FOLD,)) == ["e1f00 memory done"] and got([("folded_done", True, [True])], (FOLD,)) == []
    assert got([("folded_once", True, [True])], ("fold the pants in half",)) == []
    assert got([("mounting_hanger", True, [True])], one=False) == got([("crumpled", True, [True])], ("flatten the skirt",)) == ["e1f00 memory done"]
    # the line comes after the hanger, and only with the shirt on it
    assert got([("on_hanger", True, [True, False]), ("on_hanger", True, [True, True])], (HANG, LINE)) == ["e1f08 memory done"]
    assert got([("on_hanger", True, [True, False]), ("on_line", True, [True, True])], (HANG, LINE)) == []
    # what is done stays so for one garment; of a pile the next one is crumpled again
    steps = [("folded_done", True, [True, False]), ("crumpled", False, [True, False])]
    assert got(steps, (FOLD, "place the shorts in the bin")) == ["e1f08 memory done"] and got(steps, (FOLD, "place the shorts in the bin"), one=False) == []
    # taken off the hanger, which goes back empty
    assert got([("on_hanger", False, [False, False]), ("crumpled", True, [True, False], "Go on.", LINE), ("flat", True, [True, True], "Go on.", LINE)], ("remove the shirt from the hanger", LINE)) == []


def test_the_plan_stays():
    later = [("mounting_hanger", False, [False, False], "Go on.", "place the hanger at the clothesline")]
    assert got(later, (HANG, LINE)) == ["e1f00 subtask"] and got(later, (HANG, LINE), notes=[(0, 1, "x")]) == []
    assert got([("on_hanger", True, [True, False], "Go on.", "place the hanger at the clothesline")], (HANG, LINE)) == []


def test_missing_fields():
    for bad in (dict(cloth_state="neat"), dict(goal_visible="yes"), dict(goal_visible=None)):
        y = reply([("on_hanger", True, [True])], (HANG,))
        y["task_steps"][0].update(bad)
        assert "missing or wrong" in C.errors(y, dict(cloth=dict(one=True)))[0] and C.errors(y, {}) == []


def test_guard():
    think = lambda state, text: got([(state, False, [False], text)])
    for state in ("crumpled", "straightening", "mounting_hanger"):
        assert think(state, "The {shirt} is in place. The placement is complete.") == ["e1f00 think"], state
    for text in ("The {shorts} are neatly folded on the table.", "The trousers are fully folded; reach for the next task.", "The folding is complete."):
        assert think("straightening", text) == ["e1f00 think"] and think("folded_done", text) == think("folding", text) == [], text
    assert got([("crumpled", False, [False], "Go on.", "hold the neatly folded shorts")], (FOLD,)) == ["e1f00 subtask"]
    assert think("flat", "The cloth_state is flat.") == ["e1f00 think"]                                              # the fields' own words are not for the texts
    # never on work in progress; the first four are real replies of the pilot d26-cloth that the word list of 8e4850e refused
    for text in ("Straightening the green {t-shirt} on the {hanger}.", "Releasing the shirt onto the hanger.", "The setup for folding is complete.", "Folded one side of the blue shirt.",
                 "The right gripper pulls the shirt fully on the hanger.", "It works the shirt onto the hanger.", "Moving the shirt so that it sits fully on the hanger.", "Trying to get it neatly folded.",
                 "The shirt is not fully on the hanger yet.", "The shorts are nearly fully folded.", "The shirt must hang securely on the hanger before it goes up.", "Keep going until the fold is complete.",
                 "The shirt is on the hanger but one shoulder hangs off.", "The next one goes beside the stack of neatly folded shorts.", "One sleeve is folded in."):
        assert not any(think(s, text) for s in C.STATES), text


def store(root, cloth=1):
    """yam_x with this many cloth chains, from yam_x-0 on, and some that are not."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(test_reason_ask, "make_store", lambda *a: make_store(*a, n_eps=max(6, cloth)))
        d = test_reason_ask.yam_store(root, True)
    eps = pq.read_table(d / "meta/episodes.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(x, instruction="fold the shirt", instructions=["fold the shirt"]) if x["episode"] < cloth else x for x in eps]), d / "meta/episodes.parquet")
    V.cmd_chains(args(root, source="yam_x"))


def test_request(tmp_path):
    """Only the cloth chains have the fields, in the rules, the schema and the check."""
    store(tmp_path)
    run = V.SourceRun(tmp_path, "yam_x", "s", None)
    a, b = run.system_for("yam_x-0"), run.system_for("yam_x-1")
    assert C.RULE in a and "cloth_state" not in b and b == run.system and run.expects["yam_x-0"]["cloth"] == dict(one=True) and "cloth" not in run.expects["yam_x-1"]
    assert '"id":{"type":"string"},"cloth_state":{"type":"string","enum"' in a and '"cloth_state":"flat","goal_visible":false,"effort"' in a and "cloth_state" not in json.dumps(V.rf.REPLY_SCHEMA)
    assert all(f'"{k}" ({v})' in a for k, v in C.STATES.items())
    plain = V.SourceRun(tmp_path, "yam_x", "p", None, ask="plain")
    assert "cloth_state" not in plain.system_for("yam_x-0") and "cloth" not in plain.expects["yam_x-0"]


def right_reply(e):
    """A valid reply to the cloth chain: folded at the last task step."""
    y = json.loads(json.dumps(fake_reply(e["task_ids"], e["motion_ids"])).replace("put the block in the bowl", "fold the shirt").replace("pick up the block", "fold the shirt")
                   .replace("block", "shirt").replace("bowl", "table"))
    for s in y["motion_steps"]:
        s["motion"] = "The {left gripper} is above the {shirt}. Goal: reach it. Move forward."
    n = len(e["task_ids"])
    y["task_steps"] = [dict(s, cloth_state="folded_done" if k == n - 1 else "straightening", goal_visible=k == n - 1) for k, s in enumerate(y["task_steps"])]
    return dict(arm_obs=[dict(id=i, left="near the shirt", right="near the table") for i in e["task_ids"]], **y)


def label(root, monkeypatch, name, replies, ids="yam_x-0", **kw):
    """cmd_label itself with these replies: the requests it sent, and the run as a restart reads it."""
    left, sent = list(replies), []

    class Fake:
        def chat(self, body):
            sent.append(json.dumps(body["messages"]))
            return 200, dict(choices=[dict(message=dict(content=json.dumps(left.pop(0))), finish_reason="stop")], usage={}), 0.1
    monkeypatch.setattr(V, "Endpoint", Fake)
    V.cmd_label(args(root, sources="yam_x", run=name, ids=ids, retry_failed=False, hours=1.0, status_name=name, give_up_hours=1.0, ask="sensors", backend="elm", workers=1, min_workers=1, **kw))
    return sent, V.SourceRun(root, "yam_x", name, None, {"yam_x-0"})


def test_label_uses_the_check(tmp_path, monkeypatch):
    """The wiring: a plan step done ahead of the cloth goes back, and a chain that stays so gives no labels. It fails without cloth.errors() in V.check."""
    store(tmp_path)
    e = V.SourceRun(tmp_path, "yam_x", "x", None).expects["yam_x-0"]
    good = right_reply(e)
    assert V.check(copy.deepcopy(good), e)[1] == []
    ahead = copy.deepcopy(good)
    ahead["task_steps"][-1].update(cloth_state="straightening", goal_visible=False)
    sent, run = label(tmp_path, monkeypatch, "a", [good])
    assert (len(sent), run.done) == (1, {"yam_x-0"}) and "cloth_state" in sent[0]
    rows, _ = V.build_rows(tmp_path, "yam_x", "a")
    assert rows and not any(x in json.dumps([{k: v for k, v in r.items() if k != "raw_reply"} for r in rows], default=str) for x in (*C.FIELDS, "folded_done", "straightening"))       # stripped
    sent, run = label(tmp_path, monkeypatch, "b", [ahead, good])
    assert (len(sent), run.done) == (2, {"yam_x-0"}) and C.MARK in sent[1] and C.MARK not in sent[0]
    sent, run = label(tmp_path, monkeypatch, "c", [ahead] * 4)
    assert (len(sent), run.done, run.failed, run.cloth_failed) == (4, set(), {"yam_x-0"}, {"yam_x-0"}) and V.build_rows(tmp_path, "yam_x", "c")[0] == []


@pytest.mark.parametrize("cloth_only", [True, False])
def test_failed_cloth_does_not_stop_the_run(tmp_path, monkeypatch, cloth_only):
    """Eight failures in a row make label pause; cloth chains that only fail their own check are not a sign of a sick endpoint."""
    store(tmp_path, cloth=9)
    bad = right_reply(V.SourceRun(tmp_path, "yam_x", "x", None).expects["yam_x-0"])
    bad["task_steps"][-1]["goal_visible"] = bad["task_steps"][-2]["goal_visible"] = False
    if not cloth_only:
        bad["plan"] = []
    naps = []
    monkeypatch.setattr(V.time, "sleep", lambda s: naps.append(s))
    label(tmp_path, monkeypatch, "f", [bad] * 40, ids=None)
    run = V.SourceRun(tmp_path, "yam_x", "f", None)
    assert len(run.failed) == 9 and len(run.cloth_failed) == (9 if cloth_only else 0) and (max(naps, default=0) < 30) == cloth_only


def test_no_cloth_label(tmp_path, monkeypatch):
    """label --no-cloth asks nothing of the cloth chain, and the run's folder keeps the choice for a later pass and for build."""
    store(tmp_path)
    e = V.SourceRun(tmp_path, "yam_x", "x", None).expects["yam_x-0"]
    label(tmp_path, monkeypatch, "a", [right_reply(e)])
    assert V.build_rows(tmp_path, "yam_x", "a")[0]
    for kw in (dict(no_cloth=True), {}):
        sent, run = label(tmp_path, monkeypatch, "a", [], **kw)
        assert sent == [] and run.chains == [] and V.build_rows(tmp_path, "yam_x", "a")[0] == []
    assert set(V.SourceRun(tmp_path, "yam_x", "a", None).chains) == {f"yam_x-{k}" for k in (1, 2, 4, 5)} and "yam_x-0" in V.SourceRun(tmp_path, "yam_x", "other", None).chains


def test_no_cloth_drop_list(tmp_path, monkeypatch, capsys):
    """reason_sensors.py --drops --no-cloth: the cloth episodes neither count for the alarm nor give reasoning, and a later list without the flag keeps them out."""
    store(tmp_path)
    d = tmp_path / "derived/reason-v2/yam_x/label-off"
    d.mkdir(parents=True)
    text = lambda e: "fold the shirt" if e < 2 else "pack the box"
    rows = [dict(episode_index=e, frame=8 * k, is_task=True, instruction=text(e), think="T", subtask="s", memory_in="", memory_out="m", motion="x", latest_subtask="s") for e in range(5) for k in range(6)]
    pq.write_table(pa.Table.from_pylist(rows), d / "reasoning.parquet")

    def check(V_, s, root, path, count, steps):                 # all of both cloth episodes is wrong, and one step of another
        steps.update({e: {8 * k: "T" for k in range(6)} for e in range(5)})
        return [dict(source=s, episode=e, frame=f, column="think", kind="shut, said open", jaws="shut", sentence="S.", task=True) for e, f in [(e, 8 * k) for e in (0, 1) for k in range(6)] + [(2, 8)]]
    monkeypatch.setattr(R, "check", check)
    go = lambda *more: (monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "--sources", "yam_x", *more]), R.main())
    listed = lambda: json.loads((d / E.DROPPED).read_text())
    with pytest.raises(SystemExit, match="2 of 5 episodes"):
        go("--drops")
    go("--no-cloth")                                            # only a look: nothing is kept
    assert not (d / C.HELD).exists()
    go("--drops", "--no-cloth")
    first = listed()
    assert {k: len(v) for k, v in first.items()} == {"0": 6, "1": 6, "2": 1} and first["0"]["0"] == {"kind": R.CLOTH}
    go("--drops")
    assert listed() == first and '"episodes of cloth tasks left out": 2' in capsys.readouterr().out
    kept = E.load_clean(d / "reasoning.parquet", ["episode_index", "frame", "is_task", "think", "subtask", "memory_in", "memory_out", "motion", "latest_subtask"], drops=True)
    assert {r["episode_index"] for r in kept} == {2, 3, 4}


def test_modal_passes_no_cloth():
    from pathlib import Path
    s = (Path(__file__).parent / "reason_modal.py").read_text()
    assert s.count('["--no-cloth"] if no_cloth else []') == 2 and "ask, no_cloth)" in s and "(s, write, allow_many, no_cloth)" in s
