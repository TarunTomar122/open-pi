"""reason_look.py and the push line: the short questions before the labels, what a chain does with their answers, and that the wiring holds."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_ends as E
import reason_look as L
import reason_more
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import with_wrist, words, yam_store
from test_reason_v2 import args, fake_reply, make_store

SEEN = dict(moved=[dict(object="blue block", how="grasped and carried", end="in the red cup")], in_view=["paper", "red cup"])
FITS = lambda v: dict(better_object="none", better_place="paper" if v == "other" else "None", person=False, reached=v == "same") if v != "no" else dict(verdict="same")
A, B = dict(look="In the cup.", answer="A"), dict(look="On the paper.", answer="B")
OTHER = [SEEN, FITS("other"), A] * 2


def plain_reply(e, **more):
    y = fake_reply(e["task_ids"], e["motion_ids"])
    for s in y["motion_steps"]:
        s["motion"] = f"The {{{(e.get('grippers') or ['gripper'])[0]}}} is above the {{block}}. Goal: reach it. Move forward."
    return dict(y, **more)


def label(root, monkeypatch, source, name, replies, ids):
    left, sent = list(replies), []

    class Fake:
        def chat(self, body):
            sent.append(body["messages"])
            x = left.pop(0)
            return 200, dict(choices=[dict(message=dict(content=x if isinstance(x, str) else json.dumps(x)), finish_reason="stop")], usage=dict(prompt_tokens=len(json.dumps(body["messages"])), completion_tokens=1)), 0.1
    monkeypatch.setattr(V, "Endpoint", Fake)
    V.cmd_label(args(root, sources=source, run=name, ids=ids, retry_failed=False, hours=1.0, status_name=name, give_up_hours=1.0, ask="sensors", backend="elm", workers=1, min_workers=1))
    assert not left
    return sent, V.SourceRun(root, source, name, None, set(ids.split(",")))


def so100(root):
    d = with_wrist(make_store(root, "so100_x", "so100")) or root / "datasets/v2/so100_x"
    V.cmd_chains(args(root, source="so100_x"))
    return d


def test_the_instruction_is_another_tasks(tmp_path, monkeypatch):
    """Both looks say so: no labels, and the episode is listed where the loaders look. One look alone, or a goal not reached, changes nothing."""
    so100(tmp_path)
    c = "so100_x-0"
    good = plain_reply(V.SourceRun(tmp_path, "so100_x", "x", None).expects[c])
    sent, run = label(tmp_path, monkeypatch, "so100_x", "a", OTHER, c)
    assert run.mismatched == run.done == {c} and run.todo() == [] and not run.failed
    text = words(sent[0]) + sent[0][0]["content"]
    assert "put the block" not in text and "instruction it" not in text and "camera on the gripper" in text                       # the first look is blind
    assert "put the block 0 in the bowl" in sent[1][1]["content"] and "in the red cup" in sent[1][1]["content"] and "paper, red cup" in sent[1][1]["content"]
    assert "A: in the red cup. B: in, on or touching this: paper" in words(sent[2]) and "put the block" not in words(sent[2])
    assert label(tmp_path, monkeypatch, "so100_x", "a", [], c)[0] == []                                                               # a restart asks nothing again
    looks = [(a["step"], a["k"]) for a in map(json.loads, (tmp_path / "derived/reason-v2/so100_x/label-a/attempts.jsonl").read_text().splitlines()) if a["type"] == "look"]
    assert looks == [(x, k) for k in (0, 1) for x in ("seen", "fits", "which")] + [("verdict", 0)]                                    # a restart half way knows which look it has
    status = json.loads((tmp_path / "derived/reason-v2/so100_x/label-a/status.json").read_text())
    assert (status["chains_done"], status["chains_mismatched"], status["chains_left"]) == (1, 1, 0)
    V.cmd_build(args(tmp_path, sources="so100_x", run="a"))
    assert json.loads((tmp_path / "derived/reason-v2/so100_x/label-a" / E.MISMATCHED).read_text()) == {"0": "put the block 0 in the bowl"} and V.build_rows(tmp_path, "so100_x", "a")[0] == []
    for name, first in (("b", [SEEN, FITS("same")]), ("c", [SEEN, FITS("unfinished")]), ("d", [SEEN, FITS("other"), A, SEEN, FITS("same")]), ("g", [SEEN, FITS("other"), B]), ("u", [SEEN, FITS("other"), dict(A, answer="unclear")]), ("v", [SEEN, FITS("other"), A, SEEN, FITS("other"), dict(A, answer="unclear")]), ("t", [SEEN, FITS("other"), A, SEEN, dict(FITS("other"), better_place="tray"), A]), ("h", [SEEN, FITS("other"), A, SEEN, dict(FITS("unfinished"), better_object="red block"), A]), ("e", ["no", {}, SEEN, FITS("no"), FITS("same")]), ("f", ["no"] * 3)):
        sent, run = label(tmp_path, monkeypatch, "so100_x", name, [*first, good], c)
        assert (len(sent), run.mismatched, run.done) == (len(first) + 1, set(), {c}), name
        V.cmd_build(args(tmp_path, sources="so100_x", run=name))
        assert not (tmp_path / f"derived/reason-v2/so100_x/label-{name}" / E.MISMATCHED).exists() and V.build_rows(tmp_path, "so100_x", name)[0]


@pytest.mark.parametrize("new", (False, True))
def test_publish_lists_them_for_the_loader(tmp_path, monkeypatch, new):
    """new: a source that takes its labels from the runs of new requests (so100_v1)."""
    more = reason_more.more_root(tmp_path)
    more.mkdir(parents=True)
    (more / "datasets").symlink_to(tmp_path / "datasets")
    with_wrist(make_store(tmp_path, "so100_x", "so100"))
    V.cmd_chains(args(more, source="so100_x"))
    run = V.SourceRun(more, "so100_x", "x", None, {"so100_x-0", "so100_x-1"})
    gone, stays = run.chains                                    # in the order they are asked
    monkeypatch.setattr(V.rr, "left_out", lambda found, tasks, motions: tasks[:1])                # as if a repair had changed only the jaw word there
    monkeypatch.setattr(E, "NEW_ONLY", ("so100_x",) if new else ())
    label(more, monkeypatch, "so100_x", reason_more.NEW_RUNS[0] if new else "off", [*OTHER, SEEN, FITS("same"), plain_reply(run.expects[stays])], f"{gone},{stays}")
    dst = tmp_path / "derived/reason-v2/so100_x/label-off"
    dst.mkdir(parents=True)
    (dst / E.MISMATCHED).write_text('{"99": "older"}')
    monkeypatch.setattr(reason_more.RM, "repair_table", lambda *a, **k: {})
    with monkeypatch.context() as m, pytest.raises(SystemExit, match="another task's instruction"):
        m.setattr(L, "FEW", 1)
        reason_more.cmd_publish(SimpleNamespace(root=tmp_path, sources="so100_x"))
    assert not (dst / "reasoning.parquet").exists()
    reason_more.cmd_publish(SimpleNamespace(root=tmp_path, sources="so100_x"))
    assert list(json.loads((dst / V.rr.FLIPPED).read_text())) == [stays[-1]]
    assert E.mismatched(dst / "reasoning.parquet") == {99: "older", int(gone[-1]): f"put the block {gone[-1]} in the bowl"}


def test_chess_is_left_out(tmp_path, monkeypatch):
    assert L.unread("move white pawn to d4") and L.unread("put the piece on the chessboard") and not L.unread("pick up token, place on a1") and not L.unread("parking the car")
    so100(tmp_path)
    monkeypatch.setattr(L, "_CHESS", L.re.compile("block 1"))
    monkeypatch.setattr(L, "FOUND", {"so100_x-1": "put the block 1 in the bowl", "so100_y-0": ""})
    run = V.SourceRun(tmp_path, "so100_x", "x", None)
    assert len(run.chains) == 4 and "so100_x-1" not in run.chains and "so100_x-1" in V.SourceRun(tmp_path, "so100_x", "p", None, ask="plain").chains
    assert V.write_mismatched(tmp_path, "so100_x", run.dir, []) == {"1": "put the block 1 in the bowl"} == json.loads((run.dir / E.MISMATCHED).read_text())


def test_shut_since_the_start():
    jaws = lambda o, cmd, wide=1.0: R.Jaws(V, np.zeros((len(o), 7)), np.array(o, float), np.array(cmd, float), wide, "so100")
    say = lambda o, cmd: [Q.unheld(jaws(o, cmd), np.array(cmd, float), r) for r in range(len(o))]
    n = 12
    assert say([.01] * n, [0.] * n) == ["start"] * n                                    # 8541: a card is pushed with shut jaws
    assert set(say([.5] * n, [.45] * n)) == {None}                                      # they stand open on something, or a tool is fixed in them
    got = say([.01] * 4 + [.9] * 4 + [.3] * 6, [0.] * 4 + [1.] * 4 + [0.] * 6)          # opened, then stopped on a thing
    assert got[:3] == ["start"] * 3 and set(got[4:]) == {None}


def test_shut_on_nothing():
    o = [.9, .9, .9, .5, .01, .01, .01, .01, .9, .9]
    jaws = lambda held: SimpleNamespace(known=True, fixed=False, o=np.array(o), at=lambda r: held if 4 <= r <= 7 else "open")
    assert [Q.unheld(jaws("empty"), np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1.]), r) for r in (0, 5, 9)] == [None, "nothing", None] and Q.unheld(jaws("shut"), np.array([1.] * 10), 5) is None


def test_pictures_of_the_look(tmp_path):
    """The wrist camera at the last three keyframes alone, and a second look that is not the first one again."""
    so100(tmp_path)
    run = V.SourceRun(tmp_path, "so100_x", "s", None)
    krs = sorted(run.by_chain["so100_x-0"], key=lambda r: r["frame"])
    assert sum(r["is_task"] and r["wrist_size"] > 0 for r in krs) > L.LAST_WRIST
    left, heat = [json.dumps(x) for x in OTHER], []
    got = L.ask(V, "end", krs, run.frames, run.wrist, [], lambda m, t: heat.append((t, sum("camera on the gripper" in str(x.get("text")) for x in m[1]["content"] if isinstance(x, dict)))) or left.pop(0), lambda r: None)
    assert got == dict(verdict="other") and len({t for t, _ in heat[:3]}) == 1 and heat[3][0] > heat[0][0] and heat[0][1] == L.LAST_WRIST


def test_labels_beat_the_look(tmp_path, monkeypatch):
    """An episode with valid labels is not listed, whatever a look says; a look by another rule stops a restart."""
    so100(tmp_path)
    c = "so100_x-0"
    label(tmp_path, monkeypatch, "so100_x", "a", [SEEN, FITS("same"), plain_reply(V.SourceRun(tmp_path, "so100_x", "x", None).expects[c])], c)
    p = V.out_root(tmp_path) / "so100_x/label-a/attempts.jsonl"
    look = dict(chain_id=c, type="look", step="verdict", k=0, raw="", reply=dict(verdict="other"))
    assert V.write_mismatched(tmp_path, "so100_x", p.parent, [*V.read_jsonl(p), look]) == {} != V.write_mismatched(tmp_path, "so100_x", p.parent, [look])
    with open(p, "a") as f:
        f.write(json.dumps(dict(look, ask="sensors-1")) + "\n")
    with pytest.raises(SystemExit, match="take a new run name"):
        V.SourceRun(tmp_path, "so100_x", "a", None)


def test_push_line_and_check(tmp_path):
    d = so100(tmp_path)
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    for r in t:
        if r["episode"] == 0:
            r["state"], r["action"] = [*r["state"][:6], 0.0], [*r["action"][:6], 0.0]
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    run = V.SourceRun(tmp_path, "so100_x", "s", None)
    e, msg = run.expects["so100_x-0"], lambda c: words(V.build_messages(c, run.by_chain[c], run.frames, run.system, run.wrist))
    assert set(e["unheld"].values()) == {"start"} and msg("so100_x-0").count("- jaws: they have been shut since the episode began") == len(e["motion_ids"])
    assert V.UNHELD_RULE in run.system and V.UNHELD_RULE not in V.system_prompt("franka_droid", V.ask_for("franka_droid"))
    good = plain_reply(e)
    assert V.check(copy.deepcopy(good), e)[1] == []

    def errs(k, **texts):
        y = copy.deepcopy(good)
        y["task_steps"][k].update(texts)
        return [x for x in V.check(y, e)[1] if "have been shut since" in x]
    assert errs(1, think="The {block} is held in the closed {gripper}.") and errs(1, think="The {block} is lifted slightly off the table.")
    for text in ("The closed {gripper} pushes the {block} toward the {bowl}.", "The {gripper} holds nothing; it turns the {block}.", "The {gripper} holds its position."):
        assert errs(1, think=text) == [], text
    sent = []
    seen = L.ask(V, "end", sorted(run.by_chain["so100_x-0"], key=lambda r: r["frame"]), run.frames, run.wrist, [], lambda m, t: sent.append(m), lambda r: None)
    assert seen is None and sent[0][1]["content"][-1]["text"] == L.SHUT                 # the watcher is told too
    soft = V.check(dict(copy.deepcopy(good), task_steps=[dict(x, think="The {block} is held in the closed {gripper}.") if k == 1 else x for k, x in enumerate(copy.deepcopy(good)["task_steps"])]), e)[1]
    assert soft and all(V.JAWS in x for x in soft)                                      # sent back once, and no chain fails by it
    for text in ("The closed {gripper} pushes the {block} off the mat.", "It slides the {block} off the table."):
        assert errs(1, think=text) == [], text
    assert errs(1, subtask="push the block off the mat") == []
    y = copy.deepcopy(good)                                                             # a spoon in the jaws from the start
    for s in y["task_steps"]:
        s["think"] = "The {gripper} holds the {block} above the {bowl}."
    assert V.check(y, e)[1] == []
    late = dict(e, unheld={k: "nothing" for k in e["unheld"]})
    assert V.unheld_errors(y, late)                                                     # but not where they shut on nothing later
    y = copy.deepcopy(good)
    y["task_steps"][1]["memory"]["event"] = "Lifted the block and dropped it in the bowl."
    assert V.unheld_errors(y, e) and V.unheld_errors(y, late) == []                     # the memory may tell of the grasp before


PLATES = [dict(kind="plate", count=3, names=["yellow plate", "left blue plate", "right blue plate"])]


def test_like_objects_have_names(tmp_path, monkeypatch):
    """yam_molmoact alone: one question about the first picture, its names in the request, and no bare "the plate" in the labels."""
    d = yam_store(tmp_path, True) or tmp_path / "datasets/v2/yam_x"
    d.rename(d.with_name("yam_molmoact"))
    s = json.loads((d.with_name("yam_molmoact") / "meta/stats.json").read_text())
    (d.with_name("yam_molmoact") / "meta/stats.json").write_text(json.dumps(dict(s, keys={"yam_molmoact": s["keys"]["yam_x"]})))
    V.cmd_chains(args(tmp_path, source="yam_molmoact"))
    c = "yam_molmoact-0"
    e = V.SourceRun(tmp_path, "yam_molmoact", "x", None).expects[c]
    good = plain_reply(e, arm_obs=[dict(id=i, left="near the block", right="near the bowl") for i in e["task_ids"]])
    bad = json.loads(json.dumps(good).replace("block", "plate"))
    named = json.loads(json.dumps(good).replace("block", "yellow plate"))
    sent, run = label(tmp_path, monkeypatch, "yam_molmoact", "a", [dict(kinds=PLATES), bad, named], c)
    assert run.done == {c} and '"left blue plate"' in words(sent[1]) and "several like it" in json.dumps(sent[2][-1]) and sum(x["type"] == "image_url" for x in sent[0][1]["content"]) == 1
    assert run.expects[c]["alike"] == PLATES and label(tmp_path, monkeypatch, "yam_molmoact", "a", [], c)[0] == []
    for name, kinds in (("b", []), ("c", None)):                                                      # nothing alike, or no answer: as without the question
        sent, run = label(tmp_path, monkeypatch, "yam_molmoact", name, [*([dict(kinds=kinds)] if kinds is not None else ["no"] * 3), good], c)
        assert run.done == {c} and "more than once" not in words(sent[-1])
    assert "look" not in V.ask_for("yam_bimanual", source="yam_abc") and V.ask_for("yam_bimanual", "plain", "yam_molmoact") is None


def test_reason():
    """The false alarms of the trial on 56 chains: a better thing that is the one that was used, an end nobody saw, nothing moved."""
    def say(end="in the red cup", thing="blue block", moved=None, told="put the block on the paper", **k):
        return L.reason(dict(moved=moved if moved is not None else [dict(object=thing, how="pushed", end=end)], in_view=[]), dict(dict(better_object="none", better_place="none", person=False, reached=False), **k), told)
    assert say() is None and say(better_place="paper") == "place" and say(better_object="red marker") == "object" and say("a person holds it", person=True) == "person" and say(person=True) is None
    assert say("in the green plate", better_place="green plate") is None and say("in the green container", better_place="blue container") == "place"
    assert say(better_object="blue block") is None and say("none", better_place="green box") is None and say(moved=[], better_object="white handle") is None
    two = [dict(object="yellow nut", how="grasped", end="in the blue cup"), dict(object="gray nut", how="grasped", end="in the green cup")]
    assert say(moved=two, better_object="yellow nut", better_place="blue cup") is None
    for k in (dict(better_place="paper"), dict(better_object="red marker"), dict(end="a person holds it", person=True)):         # the goal seems reached
        assert say(**k, reached=True) is None
    parts = "put the block in the cup, then put the marker on the paper"                                                       # only its first part was done
    assert say(told=parts, better_object="marker") is None and say(told=parts, better_place="paper") is None and say(told=parts, thing="spoon", better_object="marker") == "object"
    assert say(told="grasp the block and put it in the box", better_place="box") == "place"


def test_several():
    for x in ("put the block in the cup, then put the marker on the paper", "grab a piece of tape and a battery then put them in the box", "grasp red duck, place in box. repeat for green and yellow ducks", "put all blocks in the box", "put two cubes in the box"):
        assert L.several(x), x
    for x in ("grasp the red marker, move it to the box, and place it inside", "places blue block on paper", "grasp lemon, lift, place in bowl", "move arm to blue cube, grasp it, lift, and place in box", "pick up the block and drop the block in the box", "put the block in the box"):
        assert not L.several(x), x


def test_agree():
    look = lambda obj, end, why="place", **k: (dict(moved=[dict(object=obj, how="", end=end)]), dict(dict(better_place="paper", better_object="red marker"), **k), why)
    a = look("blue square", "in the red cup")
    assert L.agree(a, look("blue block", "in the cup")) and L.agree(look("blue square", "in the red cup", "object"), look("blue block", "in the red cup", "object"))
    assert not L.agree(a, look("blue block", "in the red bowl")) and not L.agree(a, look("spoon", "in the red cup")) and not L.agree(a, look("blue block", "in the red cup", "object"))
    assert not L.agree(a, look("blue block", "in the red cup", better_place="tray")) and L.agree(look("marker", "a person holds it", "person"), look("marker", "in a hand", "person"))


def test_two_looks_at_different_things_of_one_colour():
    look = lambda obj: (dict(moved=[dict(object=obj, how="", end="in the red cup")]), dict(better_place="paper", better_object="none"), "place")
    assert not L.agree(look("red cube"), look("red ball")) and L.agree(look("red cube"), look("small red block")) and L.agree(look("red thing"), look("thing"))


def test_a_verdict_carries_no_tokens(tmp_path, monkeypatch):
    """It is no request of its own: the tokens of the last one would count twice."""
    so100(tmp_path)
    label(tmp_path, monkeypatch, "so100_x", "a", OTHER, "so100_x-0")
    got = [json.loads(x) for x in (V.out_root(tmp_path) / "so100_x/label-a/attempts.jsonl").read_text().splitlines()]
    assert [("usage" in a) for a in got] == [a["step"] != "verdict" for a in got] and got[-1]["step"] == "verdict"
    assert json.loads((V.out_root(tmp_path) / "status-a.json").read_text())["tokens_out"] == len(got) - 1


def test_too_many(tmp_path, monkeypatch):
    """More than one episode in twenty: the run stops, and neither build nor publish writes the list unasked."""
    assert L.too_many(range(6), range(100)) and not L.too_many(range(5), range(100)) and not L.too_many(range(9), range(20))
    monkeypatch.setattr(L, "FEW", 1)
    so100(tmp_path)
    more = reason_more.more_root(tmp_path)
    label(tmp_path, monkeypatch, "so100_x", "a", OTHER, "so100_x-0")
    d = V.out_root(tmp_path) / "so100_x/label-a"
    assert "another task's instruction" in json.loads((V.out_root(tmp_path) / "status-a.json").read_text())["stopped"]
    label(tmp_path, monkeypatch, "so100_x", "a", [], "so100_x-0,so100_x-1")                                    # a restart asks nothing before somebody has looked
    with pytest.raises(SystemExit, match="allow-many"):
        V.cmd_build(args(tmp_path, sources="so100_x", run="a"))
    assert not (d / E.MISMATCHED).exists()
    V.cmd_build(args(tmp_path, sources="so100_x", run="a", allow_many=True))
    assert list(json.loads((d / E.MISMATCHED).read_text())) == ["0"]
    more.mkdir(parents=True)
    (more / "derived").symlink_to(tmp_path / "derived")
    d.rename(d.with_name("label-off"))
    with pytest.raises(SystemExit, match="allow-many"):
        reason_more.cmd_publish(SimpleNamespace(root=tmp_path, sources="so100_x"))


def test_alike_words():
    y = lambda **k: dict(dict(objects=["yellow plate"], plan=["wash the yellow plate"], task_steps=[dict(id="e1f00", subtask="wash the yellow plate")]), **k)
    assert L.alike_errors(y(), PLATES) == [] and L.alike_errors(y(plan=["stack the plates"], objects=["blue plates"]), PLATES) == []
    assert len(L.alike_errors(y(objects=["plate"], plan=["wash the plate"]), PLATES)) == 2 and L.alike_errors(y(objects=["plate"]), [dict(kind="plate", count=1, names=["plate"])]) == []
    assert L.alike_errors(y(plan=["put the yellow plate in the plate rack"]), PLATES) == [] and len(L.alike_errors(y(plan=["put the plate in the rack"]), PLATES)) == 1
    assert "many" in L.alike_line([dict(kind="block", count=26, names=[])]) and L.alike_line([dict(kind="plate", count=1, names=["x plate"])]) is None and L.alike_line([]) is None
