"""reason_cloth.py: which tasks are about cloth, and which texts are ahead of the cloth's visible shape."""
import copy
import json

import pytest

import reason_cloth as C
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import yam_store
from test_reason_v2 import args


def test_tasks():
    for x in ("fold and stack the skirts", "Place the T-shirt on the hanger", "remove the trousers from the hanger", "fold the clothes", "zip up the jacket", "clip the socks to the hanger",
              "fold the kitchen towel", "put the pillow into the pillowcase", "hang it on the clothesline", "place the bra in the laundry bag and zip it closed"):
        assert C.task(x), x
    for x in ("pack the container", "place and organize the paper towels onto the shelf", "fold the cardboard box", "wrap the cables", "place the top block", "change the plates", "stack the hats", "", None):
        assert not C.task(x), x


@pytest.mark.parametrize("text, want", [
    ("Both grippers hold the {green t-shirt} on the {hanger}; adjust the fit.", ["on the hanger"]),
    ("Threaded the green t-shirt onto the hanger.", ["on the hanger"]), ("The placement is complete.", ["on the hanger"]),
    ("The green t-shirt hangs on the hanger on the clothesline.", ["on the line"]), ("The hanger with the trousers is on the clothesline.", ["on the line"]),
    ("The shorts are folded twice.", ["folded twice"]), ("Shorts folded again.", ["folded twice"]), ("The folding is complete.", ["folded"]), ("The trousers lie folded on the table.", ["folded"]),
    # not there yet, an order, or the hanger alone
    ("Place the green t-shirt on the hanger.", []), ("The t-shirt is partly on the hanger.", []), ("The robot is still working the shirt onto the hanger.", []),
    ("The shirt is not on the hanger yet.", []), ("Moved the shirt toward the hanger.", []), ("The shorts are being folded.", []), ("The shorts lie unfolded.", []), ("Fold the shorts.", []),
    ("The green t-shirt lies on the table near the hanger on the clothesline.", []), ("The hanger hangs on the clothesline.", []), ("Removed the shirt from the hanger.", []),
])
def test_claims(text, want):
    assert [k for k, _ in C.said(text.replace("{", "").replace("}", ""), hanging=True)] == want


def reply(shapes, thinks, done, plan=("place the shirt on the hanger", "place the hanger at the clothesline"), state="held by both grippers"):
    return dict(plan=list(plan), task_steps=[dict(id=f"e1f{8 * k:02d}", cloth=c, think=t, subtask="go on", memory=dict(event="Moved.", done=d, objects=[dict(name="shirt", state=state)]))
                                             for k, (c, t, d) in enumerate(zip(shapes, thinks, done))])


def test_a_text_ahead_of_the_cloth():
    e, on, no = dict(cloth=True), "The {left gripper} holds the {shirt} on the {hanger}.", [False, False]
    got = lambda *a, **k: [x.split(": ")[0] for x in C.errors(reply(*a, **k), e)]
    assert got(["partly on the hanger", "on the hanger"], [on, on], [no, no]) == ["e1f00 think"] and got(["on the hanger", "held up"], [on, on], [no, no]) == []
    assert "still working it onto the hanger" in C.errors(reply(["held up"], [on], [no]), e)[0]
    assert got(["held up", "on the hanger", "on the line"], ["Go on."] * 3, [[True, False], [True, True], [True, True]]) == ["e1f00 memory done", "e1f08 memory done"]
    assert got(["flat"], ["Go on."], [no], state="folded once") == ["e1f00 memory objects"] and got(["folded once"], ["The shirt is folded twice."], [no]) == ["e1f00 think"]
    assert "still straightening" in C.errors(reply(["flat"], ["The shirt is folded."], [no]), e)[0]
    assert got(["neat"], ["Go on."], [no]) == ["e1f00 cloth"] and C.errors(reply(["neat"], [on], [no]), {}) == []
    # off the hanger: the empty hanger goes back to the line
    assert got(["on the hanger", "flat"], ["Go on."] * 2, [no, [True, True]], plan=("remove the shirt from the hanger", "place the hanger at the clothesline")) == []
    assert got(["flat"], ["Go on."], [[True]], plan=("fold the shirt",)) == ["e1f00 memory done"]


def test_request(tmp_path):
    """Only the cloth chains of a YAM source have the field, in the rules, the schema and the check; --no-cloth leaves them out."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = yam_store(tmp_path, True) or tmp_path / "datasets/v2/yam_x"
    eps = pq.read_table(d / "meta/episodes.parquet").to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(x, instruction="fold the shirt", instructions=["fold the shirt"]) if x["episode"] == 0 else x for x in eps]), d / "meta/episodes.parquet")
    V.cmd_chains(args(tmp_path, source="yam_x"))
    run = V.SourceRun(tmp_path, "yam_x", "s", None)
    a, b = run.system_for("yam_x-0"), run.system_for("yam_x-1")
    assert C.RULE in a and '"cloth"' not in b and b == run.system and run.expects["yam_x-0"]["cloth"] and "cloth" not in run.expects["yam_x-1"]
    assert '"id":{"type":"string"},"cloth":{"type":"string","enum"' in a and '"cloth":"not visible","effort"' in a and "cloth" not in json.dumps(V.rf.REPLY_SCHEMA)
    assert "yam_x-0" not in V.SourceRun(tmp_path, "yam_x", "n", None, no_cloth=True).chains and "yam_x-1" in V.SourceRun(tmp_path, "yam_x", "n", None, no_cloth=True).chains
    # the drop list with --no-cloth: every task step of the cloth episode, and the loader has no reasoning of it
    from reason_ends import drop_steps
    rows = [dict(episode_index=e, frame=8 * k, is_task=True, instruction=i, think="T", subtask="s", memory_in="", memory_out="m", motion="x") for e, i in ((0, "fold the shirt"), (1, "pack")) for k in range(3)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "r.parquet")
    old = {"1": {"8": {"kind": "x", "says": "T"}}}
    got = R.with_cloth(V, "yam_x", tmp_path, tmp_path / "r.parquet", old)
    assert got == {**old, "0": {str(8 * k): {"kind": R.CLOTH} for k in range(3)}} and "0" not in old
    assert [(r["episode_index"], r["frame"]) for r in drop_steps(copy.deepcopy(rows), {int(e): {int(f): x for f, x in fs.items()} for e, fs in got.items()})] == [(1, 0), (1, 16)]
