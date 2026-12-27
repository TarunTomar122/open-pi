"""DROID's reasoning on pick-and-place tasks alone (27 December): the words of tasks that open, close, press or turn something, and where OPI_V2_DROID_REASONING=pick applies them."""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_articulated as A
import reason_ask as Q
import reason_ends as E
import reason_more as M
import reason_v2 as V
from test_reason_look import label
from test_reason_new_only import droid, old_code, publish  # noqa: F401

NAME = E.SWITCHES["droid"]


@pytest.fixture
def pick(monkeypatch):
    monkeypatch.setenv(NAME, "pick")
    monkeypatch.setitem(E.ASKS, "droid", ("sensors-16", "sensors-15", "sensors-10", "sensors-6"))                 # as if its labels had passed


@pytest.mark.parametrize("text", (
    "open the coffee maker then close it", "Open the tap", "close the toaster oven", "press the left button on the scale", "open the lid of the disposable plate", "close the lid on the pot",
    "press the top button on the right side of the stove", "shut the laptop", "push the button", "turn on the light", "turn the lamp off", "turn off the toaster", "toggle the light", "flip the switch",
    "switch off the kettle", "turn the tap to the left", "move the faucet", "rinse the cup under running water", "put the lid on the pot", "close the door", "push the drawer in", "take the cup out of the cabinet",
    "put the plate in the cupboard", "put milk in the fridge", "clean the refrigerator", "put the bowl in the microwave", "take the tray out of the oven", "turn the knob to the right", "turn the dial",
    "push the lever down", "plug in the charger", "unplug the cable", "pull the plug out", "closing the box", "the opened box", "unscrew the cap", "twist the cap", "unlock the phone", "zip up the bag", "draw the curtain", "push the handle down"))
def test_articulated(text):
    assert A.task(text) and A.task("put the cup on the table", ["pick up the cup", text], []) and A.task(None, [], [text])


@pytest.mark.parametrize("text", (
    "pick up the cup", "put the spoon in the bowl", "put the water bottle on the table", "move the cup close to the wall", "move the blocks close together", "put the screwdriver in the cup", "put the pen on the desktop",
    "pour the beans into the pot", "put the towel on the stovetop", "turn the cup upside down", "turn the box to the left", "move the tape to the left", "put the cloth on top of the box", "put the plush toy in the box", "move the outdoor shoe",
    "put the watermelon in the bowl", "put the oven mitt on the counter", "pick up the pan by its handle", "put the toy in the toy sink", "wipe the table with the towel", "open the gripper", "", None))
def test_not_articulated(text):
    assert A.word(text) is None and not A.task(text, [text], [text])


def test_the_jaws_do_not_hide_a_door():
    assert A.word("close the gripper on the handle") is None and A.word("close the gripper, then open the door") == "open"


def table(root, rows, ask=None):
    p = root / "derived/reason-v2/droid/label-off/reasoning.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    base = dict(source="droid", is_task=True, think="T.", subtask="s", memory_in="", memory_out="", motion="", chain_id="", chain_len=1, position=0, frame=0, task_done_at_end=True)
    t = pa.Table.from_pylist([dict(base, **r) for r in rows])
    pq.write_table(t.replace_schema_metadata({E.ASKED: ask}) if ask else t, p)
    return p


CUP = dict(instruction="pick up the cup", plan=["pick up the cup"], objects=["cup"])
FOUR = [dict(CUP, episode_index=0), dict(CUP, episode_index=1, instruction="open the box"), dict(CUP, episode_index=2, plan=["pick up the cup", "close the box"]), dict(CUP, episode_index=3, objects=["cup", "drawer"])]


def test_the_loader(tmp_path, monkeypatch, capsys):
    p, cols = table(tmp_path, FOUR), ["episode_index", "frame", "is_task", "think"]
    read = lambda **k: [r["episode_index"] for r in E.load_clean(p, cols, drops=True, **k)]
    for x in (None, "1"):
        monkeypatch.setenv(NAME, x) if x else monkeypatch.delenv(NAME, raising=False)
        assert read() == [0, 1, 2, 3]
    monkeypatch.setenv(NAME, "pick")
    assert read() == [0] and "3 episodes that open" in capsys.readouterr().out
    assert set(E.load_clean(p, cols, drops=True)[0]) == set(cols)                # what it reads for this does not come out
    table(tmp_path, [dict(r, source="fractal") for r in FOUR])
    assert read() == [0, 1, 2, 3]                                                # DROID's switch is DROID's alone


def test_no_older_labels(tmp_path, monkeypatch, pick):
    """Neither DROID's picks nor Fractal; DROID as a whole does."""
    monkeypatch.setattr(E, "NO_REASONING", {})
    assert E.PICK_ASKED == Q.RULE and M.runs_of("droid") == ("sensors16",) and M.runs_of("fractal") == ()
    for ask, ok in ((None, False), ("sensors-6", False), ("sensors-10,sensors-16", False), ("sensors-16", True)):
        p = table(tmp_path, FOUR, ask)
        assert (E.old_request("droid", p) is None) == ok and E.old_request("fractal", p)
    monkeypatch.setenv(NAME, "1")
    assert E.old_request("droid", table(tmp_path, FOUR, "sensors-6")) is None and M.runs_of("droid") == M.NEW_RUNS


def test_not_asked_about(droid, monkeypatch, pick):  # noqa: F811
    """An episode goes by any of its instructions."""
    _, more, _, (a, b, c), *_ = droid
    at = more / "derived/reason-v2/droid/keyframes.parquet"
    rows = pq.read_table(at).to_pylist()
    texts = {a: ("open the drawer", ["open the drawer"]), b: ("put the block in the bowl", ["put the block in the bowl", "close the lid"])}
    pq.write_table(pa.Table.from_pylist([dict(r, instruction=texts[r["chain_id"]][0], instructions=texts[r["chain_id"]][1]) if r["chain_id"] in texts else r for r in rows]), at)
    every = {r["chain_id"] for r in rows}
    assert set(V.SourceRun(more, "droid", "p", None).chains) == every - {a, b}
    monkeypatch.setenv(NAME, "1")
    assert set(V.SourceRun(more, "droid", "q", None).chains) == every


def test_publish_and_export(droid, monkeypatch, pick):  # noqa: F811
    """No label of sensors6; a reply whose plan names a lid is out; an instruction that did not fit still keeps its episode out."""
    monkeypatch.setattr("reason_look.FOUND", {})
    root, more, now, (a, b, c), reply, bad, _ = droid
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [reply(a, "six")], a)
    with pytest.raises(SystemExit, match="no labels that count yet for droid .it takes sensors16."):
        publish(root)
    assert E.old_request("droid", now)                                           # no label that counts yet: the old table stays, unread
    build = V.build_rows
    label(more, monkeypatch, "droid", "sensors16", [reply(b, "nine")], b)
    publish(root)
    assert set(pq.read_table(now)["chain_id"].to_pylist()) == {b} and E.old_request("droid", now) is None and list(E.mismatched(now)) == [bad]
    M.cmd_export(SimpleNamespace(root=root))
    out = root / "derived/reason-v2-clean/derived/reason-v2/droid/label-off/reasoning.parquet"
    assert len(pq.read_table(out)) and E.old_request("droid", out) is None
    monkeypatch.setattr(V, "build_rows", lambda *x: (lambda got: ([dict(r, objects=[*r["objects"], "lid"]) for r in got[0]], got[1]))(build(*x)))
    publish(root)
    assert not len(pq.read_table(now)) and list(E.mismatched(now)) == [bad]


def test_export_of_a_table_with_all_tasks(droid, monkeypatch):  # noqa: F811
    """Published with =1, exported with =pick."""
    root, more, now, (a, b, c), reply, *_ = droid
    monkeypatch.setenv(NAME, "1")
    label(more, monkeypatch, "droid", "sensors16", [reply(x, "nine") for x in V.SourceRun(more, "droid", "z", None, {a, b}).chains], f"{a},{b}")
    publish(root)
    t = pq.read_table(now)
    pq.write_table(pa.Table.from_pylist([dict(r, plan=["open the drawer"]) if r["chain_id"] == a else r for r in t.to_pylist()], schema=t.schema), now)
    monkeypatch.setenv(NAME, "pick")
    M.cmd_export(SimpleNamespace(root=root))
    assert set(pq.read_table(root / "derived/reason-v2-clean/derived/reason-v2/droid/label-off/reasoning.parquet")["episode_index"].to_pylist()) == {int(b.rsplit("-", 1)[1])}


def test_plan(droid, monkeypatch, pick):  # noqa: F811
    root, more, now, *_ = droid
    eps = [dict(episode=e, rows=10, seconds=10.0, instructions=i, group="g") for e, i in ((70, ["pick up the cup"]), (71, ["open the lid"]), (72, ["pick up the cup", "press the button"]))]
    monkeypatch.setattr(M, "loader_episodes", lambda s, split, r: (eps if split == "train" else [], set()))
    go = lambda: [x["episode"] for x in json.loads((more / "plans/droid.json").read_text())["episodes"]]
    M.cmd_plan(SimpleNamespace(root=root, sources="droid", seed=0))
    assert go() == [70]
    (more / "plans/droid.json").unlink()
    monkeypatch.setenv(NAME, "1")
    M.cmd_plan(SimpleNamespace(root=root, sources="droid", seed=0))
    assert sorted(go()) == [70, 71, 72]


@pytest.mark.parametrize("x, on, value", ((None, False, None), ("0", False, None), ("1", True, "1"), ("Pick", True, "pick")))
def test_modal_image(x, on, value):
    """The containers get the value itself, so they leave out the same tasks."""
    src = ast.parse((Path(__file__).parent / "reason_modal.py").read_text())
    names = ("SWITCHES", "ON", "SOURCES", "NO_REASONING", "NEW_ONLY")
    body = [n for n in src.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in names or isinstance(n, ast.If) and "bad" in ast.unparse(n.test)]
    env = next(ast.unparse(k.value) for n in ast.walk(src) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "env" for k in [SimpleNamespace(value=n.args[0])])
    run = lambda e: (lambda ns: (exec(ast.unparse(ast.Module(body, [])), ns), ns)[1])(dict(os=SimpleNamespace(environ=e)))
    ns = run({NAME: x} if x else {})
    assert eval(env, ns).get(NAME) == value and ("droid" in ns["SOURCES"].split(",")) == on != ("droid" in ns["NO_REASONING"].split(","))
    for k, v in ((NAME, "yes"), (E.SWITCHES["yam_abc"], "pick")):
        with pytest.raises(SystemExit, match="use 1 or 0"):
            run({k: v})
