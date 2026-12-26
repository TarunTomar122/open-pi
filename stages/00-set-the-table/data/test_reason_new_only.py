"""DROID and Fractal train on labels of new requests alone: what publish joins, what the export refuses, and the end steps put back in an older run."""
import contextlib
import copy
import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_ends as E
import reason_more as M
import reason_repair as rr
import reason_v2 as V
from test_reason_ask import args
from test_reason_look import label, plain_reply
from test_reason_v2 import make_store


@pytest.fixture
def droid(tmp_path, monkeypatch):
    """The old tables: first-round labels of episode 0 (whose instruction does not fit) and 9, and old-request replies in label-off."""
    make_store(tmp_path)
    more = M.more_root(tmp_path)
    more.mkdir(parents=True)
    (more / "datasets").symlink_to(tmp_path / "datasets")
    V.cmd_chains(args(more))
    run = V.SourceRun(more, "droid", "x", None)
    ids = sorted(run.chains)[:3]
    reply = lambda c, word: (lambda y: [s.update(think=f"The {{gripper}} is {word} the {{block}}.") for s in y["task_steps"]] and y)(plain_reply(run.expects[c]))
    off = more / "derived/reason-v2/droid/label-off"
    off.mkdir()
    (off / "replies.jsonl").write_text("".join(json.dumps(dict(chain_id=c, round=0, raw="{}", reply=reply(c, "old"), errors=[], fixes=[], model="m", mode="off")) + "\n" for c in run.chains))
    (off / "attempts.jsonl").write_text("")
    rows, _ = V.build_rows(more, "droid", "off")
    now = tmp_path / "derived/reason-v2/droid/label-off/reasoning.parquet"
    now.parent.mkdir(parents=True)
    first = [dict(r, instruction_matches_video=r["episode_index"] != rows[0]["episode_index"]) for r in rows]
    pq.write_table(pa.Table.from_pylist(first), now)
    return tmp_path, more, now, ids, reply, rows[0]["episode_index"], run


def publish(root):
    M.cmd_publish(SimpleNamespace(root=root, sources="droid"))


@contextlib.contextmanager
def old_code(monkeypatch):
    """Label as f843010 did: the rule sensors-6, no end steps after the last release, nothing put back."""
    with monkeypatch.context() as p:
        p.setattr(Q, "RULE", "sensors-6")
        p.setattr(rr, "keep_ends", lambda *a: ([], []))
        p.setattr(rr, "freed", lambda *a: [])
        yield


def test_no_new_label_yet(droid, capsys):
    root, _, now, *_ = droid
    was = now.read_bytes()
    publish(root)
    assert now.read_bytes() == was and "no labels of a new request yet" in capsys.readouterr().out
    assert E.old_request("droid", now) and E.old_request("fractal", now) and E.old_request("so100_v1", now) is None
    with pytest.raises(SystemExit, match="droid: labels of an older request"):
        M.cmd_export(SimpleNamespace(root=root))


def test_only_new_labels(droid, monkeypatch):
    """Two new runs: an episode goes by the newer, none by label-off or by the first table, and the first table's bad instruction still counts."""
    root, more, now, (a, b, c), reply, bad, _ = droid
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [reply(x, "six") for x in V.SourceRun(more, "droid", "y", None, {a, b}).chains], f"{a},{b}")
    label(more, monkeypatch, "droid", "sensors9", [reply(x, "nine") for x in V.SourceRun(more, "droid", "z", None, {b, c}).chains], f"{b},{c}")
    publish(root)
    t = pq.read_table(now)
    said = {(r["chain_id"], r["think"].split()[3]) for r in t.to_pylist() if r["is_task"]}
    assert said == {(a, "six"), (b, "nine"), (c, "nine")}
    assert E.old_request("droid", now) is None and t.schema.metadata[E.ASKED] == b"sensors-6,sensors-9" and t.schema.metadata[M.KEY] == M.JOINED
    have = {r["episode_index"] for r in t.to_pylist()}
    assert E.mismatched(now) == ({} if bad in have else {bad: E.mismatched(now.with_name("reasoning-first.parquet"))[bad]}) and str(bad) in json.loads(now.with_name(E.MISMATCHED).read_text())
    again = now.read_bytes()
    publish(root)
    assert now.read_bytes() == again
    M.cmd_export(SimpleNamespace(root=root))
    out = root / "derived/reason-v2-clean/derived/reason-v2/droid/label-off/reasoning.parquet"
    assert E.old_request("droid", out) is None and set(pq.read_schema(out).metadata or {}) - {b"ARROW:schema"} == {E.ASKED}


def test_old_replies_are_refused(droid):
    root, more, now, *_ = droid
    (more / "derived/reason-v2/droid/label-off").rename(more / "derived/reason-v2/droid/label-sensors6")
    was = now.read_bytes()
    with pytest.raises(SystemExit, match="old request"):
        publish(root)
    assert now.read_bytes() == was


def test_end_steps_put_back(droid, monkeypatch, capsys):
    root, more, now, (a, *_), reply, _, run = droid
    first, repaired = reply(a, "six"), reply(a, "six")
    k = len(first["task_steps"]) - 2
    for y in (first, repaired):
        for s in y["task_steps"][:-1]:
            s["subtask"], s["memory"]["done"] = "put the block in the bowl", [False] * len(y["plan"])
        y["task_steps"][-1].update(subtask="done", memory=dict(y["task_steps"][-1]["memory"], done=[True] * len(y["plan"])))
    first["task_steps"][k].update(subtask="move clear of the bin", think="The {gripper} is clear of the {bowl}.")
    repaired["task_steps"][k]["think"] = "The {gripper} goes down to take the {block}."
    with old_code(monkeypatch):
        label(more, monkeypatch, "droid", "sensors6", [first, repaired], a)
    row = lambda col="subtask": next(r[col] for r in pq.read_table(now).to_pylist() if r["step_id"] == first["task_steps"][k]["id"])
    monkeypatch.setattr(rr, "freed", lambda krs, arms: [r["step_id"] for r in krs if r["is_task"]][k:])
    publish(root)
    assert row() == "move clear of the bin" and "1 end steps" in capsys.readouterr().out and "is clear of" in row("think")
    saved = json.loads((more / "derived/reason-v2/droid/label-sensors6/replies.jsonl").read_text())
    assert saved["reply"]["task_steps"][k]["subtask"] == "put the block in the bowl"                      # the run's own files stay
    monkeypatch.setattr(rr, "freed", lambda krs, arms: [])
    publish(root)
    assert row() == "put the block in the bowl"


def test_restore_over_three_tries():
    y = lambda sub, raw, tr: dict(type="reply", raw=raw, reply=dict(plan=["grasp the cube"], task_steps=[dict(id="e1f80", subtask=sub, memory=dict(done=[False]))]), **{"try": tr})
    tried = [y("wait", "r0", 0), y("grasp the cube", "r1", 1), y("grasp the cube", "r2", 2)]
    line = lambda raw: dict(raw=raw, fixes=[], reply=copy.deepcopy(next(a["reply"] for a in tried if a["raw"] == raw)))
    none = lambda y: []
    x = line("r2")
    assert len(rr.restore(x, tried, ["e1f80"], none)) == 1 and x["reply"]["task_steps"][0]["subtask"] == "wait" and tried[2]["reply"]["task_steps"][0]["subtask"] == "grasp the cube"
    assert rr.restore(line("r2"), tried, [], none) == [] and rr.restore(line("r0"), tried, ["e1f80"], none) == []
    fresh = [tried[0], dict(tried[1], **{"try": 0})]                      # a retry that starts anew repaired nothing
    assert rr.restore(line("r1"), fresh, ["e1f80"], none) == []


def test_first_round_chess_leaves(tmp_path, monkeypatch, capsys):
    """SO-100 keeps its first round, but not the rows of chess tasks, nor those of an episode that a person found to be another task's."""
    from test_reason_look import FITS, SEEN, so100
    so100(tmp_path)
    more = M.more_root(tmp_path)
    more.mkdir(parents=True)
    (more / "datasets").symlink_to(tmp_path / "datasets")
    V.cmd_chains(args(more, source="so100_x"))
    c = "so100_x-0"
    label(more, monkeypatch, "so100_x", "off", [SEEN, FITS("same"), plain_reply(V.SourceRun(more, "so100_x", "x", None).expects[c])], c)
    rows, _ = V.build_rows(more, "so100_x", "off")
    now = V.out_root(tmp_path) / "so100_x/label-off/reasoning.parquet"
    now.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([dict(r, episode_index=e, instruction=i) for e, i in ((1, "move white pawn to d4"), (2, "put the block in the bowl"), (3, "put the block in the bowl")) for r in rows]), now)
    monkeypatch.setattr(V.lk, "FOUND", ("so100_x-2", "so100_x-77"))
    M.cmd_publish(SimpleNamespace(root=tmp_path, sources="so100_x"))
    said = capsys.readouterr().out
    assert set(pq.read_table(now)["episode_index"].to_pylist()) == {0, 3} and "so100_x-77" in said and "so100_x-2 carries" not in said
    assert E.mismatched(now) == {2: "put the block 2 in the bowl"}
