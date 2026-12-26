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
FITS = lambda v: dict(better_object="none", better_place="paper" if v == "other" else "None", person=False, reached=v != "unfinished") if v != "no" else dict(verdict="same")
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
            return 200, dict(choices=[dict(message=dict(content=x if isinstance(x, str) else json.dumps(x)), finish_reason="stop")], usage=dict(prompt_tokens=1, completion_tokens=1)), 0.1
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
    for name, first in (("b", [SEEN, FITS("same")]), ("c", [SEEN, FITS("unfinished")]), ("d", [SEEN, FITS("other"), A, SEEN, FITS("same")]), ("g", [SEEN, FITS("other"), B]), ("h", [SEEN, FITS("other"), A, SEEN, dict(FITS("same"), better_object="red block"), A]), ("e", ["no", {}, SEEN, FITS("no"), FITS("same")]), ("f", ["no"] * 3)):
        sent, run = label(tmp_path, monkeypatch, "so100_x", name, [*first, good], c)
        assert (len(sent), run.mismatched, run.done) == (len(first) + 1, set(), {c}), name
        V.cmd_build(args(tmp_path, sources="so100_x", run=name))
        assert not (tmp_path / f"derived/reason-v2/so100_x/label-{name}" / E.MISMATCHED).exists() and V.build_rows(tmp_path, "so100_x", name)[0]


def test_publish_lists_them_for_the_loader(tmp_path, monkeypatch):
    more = reason_more.more_root(tmp_path)
    more.mkdir(parents=True)
    (more / "datasets").symlink_to(tmp_path / "datasets")
    with_wrist(make_store(tmp_path, "so100_x", "so100"))
    V.cmd_chains(args(more, source="so100_x"))
    run = V.SourceRun(more, "so100_x", "x", None, {"so100_x-0", "so100_x-1"})
    gone, stays = run.chains                                    # in the order they are asked
    monkeypatch.setattr(V.rr, "left_out", lambda found, tasks, motions: tasks[:1])                # as if a repair had changed only the jaw word there
    label(more, monkeypatch, "so100_x", "off", [*OTHER, SEEN, FITS("same"), plain_reply(run.expects[stays])], f"{gone},{stays}")
    dst = tmp_path / "derived/reason-v2/so100_x/label-off"
    dst.mkdir(parents=True)
    (dst / E.MISMATCHED).write_text('{"99": "older"}')
    monkeypatch.setattr(reason_more.RM, "repair_table", lambda *a, **k: {})
    reason_more.cmd_publish(SimpleNamespace(root=tmp_path, sources="so100_x"))
    assert list(json.loads((dst / V.rr.FLIPPED).read_text())) == [stays[-1]]
    assert E.mismatched(dst / "reasoning.parquet") == {99: "older", int(gone[-1]): f"put the block {gone[-1]} in the bowl"}


def test_chess_is_left_out(tmp_path, monkeypatch):
    assert L.unread("move white pawn to d4") and L.unread("put the piece on the chessboard") and not L.unread("pick up token, place on a1") and not L.unread("parking the car")
    so100(tmp_path)
    monkeypatch.setattr(L, "_CHESS", L.re.compile("block 1"))
    monkeypatch.setattr(L, "FOUND", ("so100_x-1", "so100_y-0"))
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
    y = copy.deepcopy(good)                                                             # a spoon in the jaws from the start
    for s in y["task_steps"]:
        s["think"] = "The {gripper} holds the {block} above the {bowl}."
    assert V.check(y, e)[1] == []
    assert V.unheld_errors(y, dict(e, unheld={k: "nothing" for k in e["unheld"]}))      # but not where they shut on nothing later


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
    say = lambda end="in the red cup", thing="blue block", moved=None, **k: L.reason(dict(moved=moved if moved is not None else [dict(object=thing, how="pushed", end=end)], in_view=[]),
                                                                                  dict(dict(better_object="none", better_place="none", person=False, reached=True), **k))
    assert say() is None and say(better_place="paper") == "place" and say(better_object="red marker") == "object" and say("a person holds it", person=True) == "person" and say(person=True) is None
    assert say("in the green plate", better_place="green plate") is None and say("in the green container", better_place="blue container") == "place"
    assert say(better_object="blue block") is None and say("none", better_place="green box") is None and say(moved=[], better_object="white handle") is None
    two = [dict(object="yellow nut", how="grasped", end="in the blue cup"), dict(object="gray nut", how="grasped", end="in the green cup")]
    assert say(moved=two, better_object="yellow nut", better_place="blue cup") is None


def test_alike_words():
    y = lambda **k: dict(dict(objects=["yellow plate"], plan=["wash the yellow plate"], task_steps=[dict(id="e1f00", subtask="wash the yellow plate")]), **k)
    assert L.alike_errors(y(), PLATES) == [] and L.alike_errors(y(plan=["stack the plates"], objects=["blue plates"]), PLATES) == []
    assert len(L.alike_errors(y(objects=["plate"], plan=["wash the plate"]), PLATES)) == 2 and L.alike_errors(y(objects=["plate"]), [dict(kind="plate", count=1, names=["plate"])]) == []
    assert "many" in L.alike_line([dict(kind="block", count=26, names=[])]) and L.alike_line([dict(kind="plate", count=1, names=["x plate"])]) is None and L.alike_line([]) is None
